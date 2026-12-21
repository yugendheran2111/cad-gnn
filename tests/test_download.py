"""Tests for scripts/download_dataset.py helpers (no network access)."""

from __future__ import annotations

import hashlib
import importlib.util
import sys
import zipfile
from pathlib import Path

import pytest

from cad_gnn.utils.config import PROJECT_ROOT

_spec = importlib.util.spec_from_file_location(
    "download_dataset", PROJECT_ROOT / "scripts" / "download_dataset.py"
)
dl = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
sys.modules["download_dataset"] = dl  # required for @dataclass resolution
_spec.loader.exec_module(dl)


def test_multipart_etag(tmp_path: Path) -> None:
    data = bytes(range(256)) * 100  # 25,600 bytes
    f = tmp_path / "blob.bin"
    f.write_bytes(data)
    part = 10_000
    parts = [data[i:i + part] for i in range(0, len(data), part)]
    expected = hashlib.md5(b"".join(hashlib.md5(p).digest() for p in parts)).hexdigest()
    assert dl.s3_multipart_etag(f, part) == f"{expected}-3"
    assert dl.s3_multipart_etag(f, 10**6) == hashlib.md5(data).hexdigest()


def test_safe_extract_and_skip_existing(tmp_path: Path) -> None:
    archive = tmp_path / "ok.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("s2.0.1/breps/seg/a.seg", "0\n1\n")
    out = tmp_path / "out"
    dl.safe_extract(archive, out)
    dl.safe_extract(archive, out)  # idempotent
    assert (out / "s2.0.1/breps/seg/a.seg").read_text() == "0\n1\n"


def test_safe_extract_rejects_traversal(tmp_path: Path) -> None:
    archive = tmp_path / "evil.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("../escape.txt", "x")
    with pytest.raises(ValueError, match="Unsafe path"):
        dl.safe_extract(archive, tmp_path / "out")
    assert not (tmp_path / "escape.txt").exists()


def test_verify_archive_size_mismatch(tmp_path: Path) -> None:
    archive = tmp_path / "a.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("x.txt", "hello")
    variant = dl.Variant("a.zip", 1, "deadbeef-1", "a")
    with pytest.raises(ValueError, match="Size mismatch"):
        dl.verify_archive(archive, variant)
    dl.verify_archive(archive, None)  # CRC-only check passes
