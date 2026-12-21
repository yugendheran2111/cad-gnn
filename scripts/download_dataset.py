"""Download and extract the Fusion 360 Gallery Segmentation Dataset (s2.0.1).

Official source: https://github.com/AutodeskAILab/Fusion360GalleryDataset (docs/segmentation.md)
License: Fusion 360 Gallery Dataset License, non-commercial research only (see docs/dataset.md).

Usage:
    python scripts/download_dataset.py                  # download (resumable) + verify + extract
    python scripts/download_dataset.py --info           # show source / size / disk space only
    python scripts/download_dataset.py --archive PATH   # use a manually downloaded archive
    python scripts/download_dataset.py --variant extended_step
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import threading
import time
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

from tqdm import tqdm

from cad_gnn.utils.config import load_config, resolve_path

BASE_URL = "https://fusion-360-gallery-dataset.s3.us-west-2.amazonaws.com/segmentation"
CHUNK = 1 << 20  # 1 MiB read size
S3_PART_SIZE = 8 * 1024 * 1024  # multipart part size used by the official S3 upload


@dataclass(frozen=True)
class Variant:
    filename: str
    size: int
    etag: str  # S3 multipart ETag: md5(concat(md5(part_i))) + "-" + n_parts
    top_dir: str  # top-level directory inside the zip

    @property
    def url(self) -> str:
        return f"{BASE_URL}/s2.0.1/{self.filename}"


# Values recorded from the official S3 object headers (2026-12-12).
VARIANTS: dict[str, Variant] = {
    "main": Variant("s2.0.1.zip", 3_326_258_457, "ca3f3f1fe53cee9707e6d8afeac82a4a-397", "s2.0.1"),
    "extended_step": Variant(
        "s2.0.1_extended_step.zip",
        506_333_119,
        "7230e2a962d946e0b90db0097e96bd46-61",
        "s2.0.1_extended_step",
    ),
}


def s3_multipart_etag(path: Path, part_size: int = S3_PART_SIZE) -> str:
    """Compute the S3-style multipart ETag of a local file."""
    digests: list[bytes] = []
    with path.open("rb") as fh:
        while block := fh.read(part_size):
            digests.append(hashlib.md5(block).digest())  # noqa: S324 - integrity, not security
    if len(digests) == 1:
        return digests[0].hex()
    return f"{hashlib.md5(b''.join(digests)).hexdigest()}-{len(digests)}"  # noqa: S324


def _stamp_path(path: Path) -> Path:
    return path.with_name(path.name + ".verified.json")


def verify_archive(path: Path, variant: Variant | None) -> None:
    """Check size and S3 ETag (when the variant is known) and zip CRCs.

    A successful check writes ``<archive>.verified.json``; later runs skip re-hashing while
    the archive's size and mtime are unchanged.
    """
    size = path.stat().st_size
    stamp = _stamp_path(path)
    ident = {"size": size, "mtime_ns": path.stat().st_mtime_ns,
             "etag": variant.etag if variant else None}
    if stamp.exists() and json.loads(stamp.read_text(encoding="utf-8")) == ident:
        print(f"Archive previously verified ({stamp.name}); skipping re-hash.")
        return
    if variant is not None:
        if size != variant.size:
            raise ValueError(f"Size mismatch: {size} != expected {variant.size}")
        print("Verifying S3 multipart ETag (MD5)...")
        etag = s3_multipart_etag(path)
        if etag != variant.etag:
            raise ValueError(f"ETag mismatch: {etag} != expected {variant.etag}")
        print(f"  ETag OK: {etag}")
    print("Testing zip CRCs...")
    with zipfile.ZipFile(path) as zf:
        bad = zf.testzip()
        if bad is not None:
            raise ValueError(f"Corrupt zip member: {bad}")
        print(f"  {len(zf.infolist())} members OK")
    stamp.write_text(json.dumps(ident), encoding="utf-8")


def download(variant: Variant, dest: Path, retries: int = 10) -> None:
    """Resumable HTTP download with retries (uses HTTP Range)."""
    part = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, retries + 1):
        have = part.stat().st_size if part.exists() else 0
        if have == variant.size:
            break
        req = urllib.request.Request(variant.url, headers={"Range": f"bytes={have}-"})
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                if have and resp.status != 206:
                    have = 0  # server ignored Range: restart
                mode = "ab" if have else "wb"
                with part.open(mode) as fh, tqdm(
                    total=variant.size, initial=have, unit="B", unit_scale=True,
                    desc=variant.filename,
                ) as bar:
                    while chunk := resp.read(CHUNK):
                        fh.write(chunk)
                        bar.update(len(chunk))
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
            wait = min(60, 2**attempt)
            print(f"Attempt {attempt}/{retries} failed ({exc}); retrying in {wait}s")
            time.sleep(wait)
    else:
        raise RuntimeError(f"Download failed after {retries} attempts")
    if part.stat().st_size != variant.size:
        raise RuntimeError(f"Incomplete download: {part.stat().st_size} / {variant.size}")
    part.replace(dest)


# Extraction order: what inspection needs first, bulky optional folders last.
PRIORITY_PREFIXES: tuple[str, ...] = (
    "/segment_names.json", "/train_test.json", "/timeline_info/", "/breps/seg/",
    "/breps/step/", "/meshes/", "/breps/smt/", "/point_clouds/",
)


def _priority(name: str) -> int:
    for i, prefix in enumerate(PRIORITY_PREFIXES):
        if prefix in "/" + name:
            return i
    return len(PRIORITY_PREFIXES)


def safe_extract(archive: Path, out_dir: Path, workers: int = 8) -> None:
    """Extract, refusing absolute paths and path traversal; skip files already present.

    Optimised for slow-metadata file systems (e.g. exFAT, where directory lookups are linear):
    directories are created once, existing files are listed once per directory, and files are
    written by a thread pool (one ZipFile handle per thread).
    """
    out_root = out_dir.resolve()
    root_str = os.path.normpath(str(out_root))
    with zipfile.ZipFile(archive) as zf:
        members = zf.infolist()
    for m in members:
        # Lexical check (no file-system access, which is very slow on exFAT).
        name = m.filename.replace("\\", "/")
        target = os.path.normpath(os.path.join(root_str, name))
        if (
            name.startswith("/")
            or os.path.splitdrive(name)[0]
            or os.path.commonpath([root_str, target]) != root_str
        ):
            raise ValueError(f"Unsafe path in archive: {m.filename}")

    files = [m for m in members if not m.is_dir()]
    dirs = {(out_root / m.filename).parent for m in files}
    dirs |= {out_root / m.filename for m in members if m.is_dir()}
    existing: dict[Path, dict[str, int]] = {}
    for d in sorted(dirs):
        d.mkdir(parents=True, exist_ok=True)
        with os.scandir(d) as it:
            existing[d] = {e.name: e.stat().st_size for e in it if e.is_file()}

    todo = [
        m for m in files
        if existing[(out_root / m.filename).parent].get(Path(m.filename).name) != m.file_size
    ]
    todo.sort(key=lambda m: (_priority(m.filename), m.filename))
    print(f"{len(files) - len(todo)} files already present, {len(todo)} to extract")

    local = threading.local()

    def write(m: zipfile.ZipInfo) -> None:
        if not hasattr(local, "zf"):
            local.zf = zipfile.ZipFile(archive)
        with local.zf.open(m) as src, (out_root / m.filename).open("wb") as dst:
            shutil.copyfileobj(src, dst, CHUNK)

    with ThreadPoolExecutor(max_workers=workers) as pool, tqdm(
        total=len(todo), desc="Extracting", unit="file", mininterval=5
    ) as bar:
        for fut in as_completed(pool.submit(write, m) for m in todo):
            fut.result()
            bar.update(1)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--variant", choices=sorted(VARIANTS), default="main")
    parser.add_argument("--archive", type=Path, help="Use a manually downloaded archive.")
    parser.add_argument("--info", action="store_true", help="Print source info and exit.")
    parser.add_argument("--skip-verify", action="store_true", help="Skip ETag/CRC checks.")
    parser.add_argument("--force-extract", action="store_true")
    parser.add_argument("--workers", type=int, default=8, help="Extraction threads.")
    args = parser.parse_args()

    cfg = load_config()
    raw_dir = resolve_path(cfg["dataset"]["raw_dir"])
    dl_dir = raw_dir / "downloads"
    dl_dir.mkdir(parents=True, exist_ok=True)
    variant = VARIANTS[args.variant]
    free = shutil.disk_usage(raw_dir).free

    print(f"Source : {variant.url}")
    print(f"Size   : {variant.size / 1e9:.2f} GB (archive), ETag {variant.etag}")
    print(f"Target : {raw_dir}")
    print(f"Free   : {free / 1e9:.1f} GB")
    if args.info:
        return 0
    if free < variant.size * 3:
        print("Not enough free disk space (need ~3x archive size).", file=sys.stderr)
        return 1

    marker = raw_dir / f".{variant.top_dir}.extracted.json"
    if marker.exists() and not args.force_extract:
        print(f"Already extracted ({marker.name}); nothing to do.")
        return 0

    known: Variant | None = variant
    if args.archive is not None:
        archive = args.archive.resolve()
        if not archive.exists():
            print(f"Archive not found: {archive}", file=sys.stderr)
            return 1
        if archive.stat().st_size != variant.size:
            print("Archive size differs from the official one; ETag check skipped.")
            known = None
    else:
        archive = dl_dir / variant.filename
        if not archive.exists():
            download(variant, archive)
        else:
            print(f"Archive already present: {archive}")

    if not args.skip_verify:
        verify_archive(archive, known)
    safe_extract(archive, raw_dir, workers=args.workers)
    marker.write_text(
        json.dumps(
            {"variant": args.variant, "archive": archive.name, "url": variant.url,
             "size": archive.stat().st_size, "etag_verified": known is not None
             and not args.skip_verify},
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Done. Dataset at {raw_dir / variant.top_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
