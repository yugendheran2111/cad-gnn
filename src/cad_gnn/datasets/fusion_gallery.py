"""File discovery, parsing and validation for the Fusion 360 Gallery Segmentation Dataset.

Official layout (docs/segmentation.md, s2.0.x), relative to the dataset root:

    segment_names.json          class index -> class name (JSON list)
    train_test.json             official split {"train": [...], "test": [...]}
    breps/step/<id>.stp         B-Rep, STEP (scaled x10 vs. meshes)
    breps/smt/<id>.smt          B-Rep, Autodesk Shape Manager text format
    breps/seg/<id>.seg          one class index per B-Rep face (ASCII)
    meshes/<id>.obj|.seg|.fidx  mesh, per-triangle class, per-triangle B-Rep face index
    point_clouds/<id>.xyz|.seg|.fidx
    timeline_info/<id>.json     per-face feature provenance

Files can be read from the extracted directory or directly from the verified archive
(:class:`ZipSource`), which is much faster on file systems with slow per-file lookups (exFAT).
"""

from __future__ import annotations

import json
import os
import random
import zipfile
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Protocol

import numpy as np

STEP_SUFFIXES: tuple[str, ...] = (".stp", ".step")
STEP_DIR = "breps/step"
SEG_DIR = "breps/seg"
SMT_DIR = "breps/smt"
MESH_DIR = "meshes"
TIMELINE_DIR = "timeline_info"
POINT_CLOUD_DIR = "point_clouds"
SEGMENT_NAMES_FILE = "segment_names.json"
TRAIN_TEST_FILE = "train_test.json"


class SegParseError(ValueError):
    """Raised when a .seg annotation file is empty or malformed."""


# --------------------------------------------------------------------------- sources


class DatasetSource(Protocol):
    """Read-only access to dataset files by POSIX path relative to the dataset root."""

    def stems(self, rel_dir: str, suffixes: Iterable[str]) -> dict[str, list[str]]: ...

    def read_text(self, rel_path: str) -> str: ...

    def exists(self, rel_path: str) -> bool: ...


class DirectorySource:
    """Dataset files in an extracted directory tree."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)

    def stems(self, rel_dir: str, suffixes: Iterable[str]) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {}
        d = self.root / rel_dir
        if not d.is_dir():
            return out
        wanted = {s.lower() for s in suffixes}
        with os.scandir(d) as it:
            for e in it:
                p = PurePosixPath(e.name)
                if e.is_file() and p.suffix.lower() in wanted:
                    out.setdefault(p.stem, []).append(f"{rel_dir}/{e.name}")
        return out

    def read_text(self, rel_path: str) -> str:
        return (self.root / rel_path).read_text(encoding="utf-8")

    def exists(self, rel_path: str) -> bool:
        return (self.root / rel_path).is_file()


class ZipSource:
    """Dataset files read directly from the official zip archive."""

    def __init__(self, archive: Path, top_dir: str) -> None:
        self.archive = Path(archive)
        self.prefix = top_dir.strip("/") + "/"
        self._zf = zipfile.ZipFile(self.archive)
        self._names = {
            n[len(self.prefix):]
            for n in self._zf.namelist()
            if n.startswith(self.prefix) and not n.endswith("/")
        }

    def stems(self, rel_dir: str, suffixes: Iterable[str]) -> dict[str, list[str]]:
        wanted = {s.lower() for s in suffixes}
        out: dict[str, list[str]] = {}
        for n in self._names:
            p = PurePosixPath(n)
            if str(p.parent) == rel_dir and p.suffix.lower() in wanted:
                out.setdefault(p.stem, []).append(n)
        return out

    def read_text(self, rel_path: str) -> str:
        return self._zf.read(self.prefix + rel_path).decode("utf-8")

    def exists(self, rel_path: str) -> bool:
        return rel_path in self._names

    def file_sizes(self) -> dict[str, int]:
        return {
            i.filename[len(self.prefix):]: i.file_size
            for i in self._zf.infolist()
            if i.filename.startswith(self.prefix) and not i.is_dir()
        }


def find_dataset_root(search_dir: Path) -> Path:
    """Locate an extracted dataset root (the directory holding ``segment_names.json``)."""
    search_dir = Path(search_dir)
    candidates = [
        p.parent for p in search_dir.glob("*/" + SEGMENT_NAMES_FILE)
    ] or [p.parent for p in search_dir.rglob(SEGMENT_NAMES_FILE) if "downloads" not in p.parts]
    if not candidates:
        raise FileNotFoundError(f"No {SEGMENT_NAMES_FILE} found under {search_dir}")
    return min(candidates, key=lambda p: (len(p.parts), str(p)))


# --------------------------------------------------------------------------- parsers


def parse_segment_names(text: str) -> dict[int, str]:
    """Parse the official class index -> name mapping (``segment_names.json``).

    Accepts a JSON list ``["ExtrudeSide", ...]`` (official format) or an object
    ``{"0": "ExtrudeSide", ...}``. Indices must be contiguous from 0 and names unique.
    """
    raw = json.loads(text)
    if isinstance(raw, list):
        mapping = {i: str(name) for i, name in enumerate(raw)}
    elif isinstance(raw, dict):
        try:
            mapping = {int(k): str(v) for k, v in raw.items()}
        except (TypeError, ValueError) as exc:
            raise ValueError("Non-integer class index in segment names") from exc
    else:
        raise ValueError(f"Unsupported segment_names format: {type(raw).__name__}")
    if not mapping:
        raise ValueError("Empty class mapping")
    if sorted(mapping) != list(range(len(mapping))):
        raise ValueError(f"Class indices are not contiguous from 0: {sorted(mapping)}")
    if len(set(mapping.values())) != len(mapping):
        raise ValueError("Duplicate class names")
    return dict(sorted(mapping.items()))


def load_segment_names(path: Path) -> dict[int, str]:
    return parse_segment_names(Path(path).read_text(encoding="utf-8"))


def parse_seg_text(text: str, name: str = "<seg>") -> np.ndarray:
    """Parse ``.seg`` content: whitespace-separated non-negative integers, one per entity."""
    tokens = text.split()
    if not tokens:
        raise SegParseError(f"{name}: empty annotation file")
    try:
        labels = np.array([int(t) for t in tokens], dtype=np.int64)
    except ValueError as exc:
        raise SegParseError(f"{name}: non-integer token ({exc})") from exc
    if (labels < 0).any():
        raise SegParseError(f"{name}: negative label")
    return labels


def parse_seg_file(path: Path) -> np.ndarray:
    return parse_seg_text(Path(path).read_text(encoding="utf-8"), Path(path).name)


def parse_train_test(text: str) -> dict[str, list[str]]:
    raw = json.loads(text)
    if not isinstance(raw, dict) or not all(isinstance(v, list) for v in raw.values()):
        raise ValueError("Unexpected split format (expected {split: [ids]})")
    return {str(k): [str(x) for x in v] for k, v in raw.items()}


def load_train_test(path: Path) -> dict[str, list[str]]:
    return parse_train_test(Path(path).read_text(encoding="utf-8"))


def timeline_face_count_text(text: str) -> int:
    """Number of faces in a ``timeline_info`` JSON.

    s2.0.1 stores them under ``body.faces`` (with ``body.properties.face_count``); the
    documentation example shows a top-level ``faces`` list. Both are accepted, and a declared
    ``face_count`` that disagrees with the list length is an error.
    """
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError("timeline JSON is not an object")
    body = data.get("body") if isinstance(data.get("body"), dict) else {}
    faces = body.get("faces", data.get("faces"))
    if not isinstance(faces, list):
        raise ValueError("no 'faces' list")
    declared = body.get("properties", {}).get("face_count")
    if declared is not None and int(declared) != len(faces):
        raise ValueError(f"face_count {declared} != len(faces) {len(faces)}")
    return len(faces)


def timeline_face_count(path: Path) -> int:
    return timeline_face_count_text(Path(path).read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- discovery


@dataclass
class PartRecord:
    """One CAD part. Paths are POSIX paths relative to the dataset root."""

    part_id: str
    split: str | None = None
    step_path: str | None = None
    seg_path: str | None = None
    smt_path: str | None = None
    mesh_path: str | None = None
    fidx_path: str | None = None
    timeline_path: str | None = None
    num_labelled_faces: int | None = None
    timeline_faces: int | None = None
    label_counts: np.ndarray | None = None
    issues: list[str] = field(default_factory=list)

    @property
    def status(self) -> str:
        return "ok" if not self.issues else ";".join(self.issues)


def _single(found: dict[str, list[str]], stem: str, kind: str, rec: PartRecord) -> str | None:
    paths = found.get(stem)
    if not paths:
        return None
    if len(paths) > 1:
        rec.issues.append(f"duplicate_{kind}")
    return sorted(paths)[0]


def discover_parts(
    source: DatasetSource,
    splits: dict[str, list[str]] | None = None,
    num_classes: int | None = None,
    check_timeline: bool = True,
) -> list[PartRecord]:
    """Pair STEP and annotation files by part id and validate each part.

    The part universe is the union of STEP stems, B-Rep seg stems and split ids, so files
    missing on either side are reported, never silently dropped. Issues recorded:
    ``missing_step``, ``missing_seg``, ``duplicate_<kind>``, ``not_in_split``,
    ``in_multiple_splits``, ``malformed_seg``, ``label_out_of_range``,
    ``timeline_count_mismatch``, ``malformed_timeline``.
    """
    step = source.stems(STEP_DIR, STEP_SUFFIXES)
    seg = source.stems(SEG_DIR, [".seg"])
    smt = source.stems(SMT_DIR, [".smt"])
    obj = source.stems(MESH_DIR, [".obj"])
    fidx = source.stems(MESH_DIR, [".fidx"])
    timeline = source.stems(TIMELINE_DIR, [".json"])

    split_of: dict[str, str] = {}
    multi_split: set[str] = set()
    for name, ids in (splits or {}).items():
        for pid in ids:
            if pid in split_of and split_of[pid] != name:
                multi_split.add(pid)
            split_of[pid] = name

    records: list[PartRecord] = []
    pending_timeline: list[PartRecord] = []
    for pid in sorted(set(step) | set(seg) | set(split_of)):
        rec = PartRecord(part_id=pid, split=split_of.get(pid))
        rec.step_path = _single(step, pid, "step", rec)
        rec.seg_path = _single(seg, pid, "seg", rec)
        rec.smt_path = _single(smt, pid, "smt", rec)
        rec.mesh_path = _single(obj, pid, "obj", rec)
        rec.fidx_path = _single(fidx, pid, "fidx", rec)
        rec.timeline_path = _single(timeline, pid, "timeline", rec)
        if rec.step_path is None:
            rec.issues.append("missing_step")
        if rec.seg_path is None:
            rec.issues.append("missing_seg")
        if splits is not None and rec.split is None:
            rec.issues.append("not_in_split")
        if pid in multi_split:
            rec.issues.append("in_multiple_splits")
        if rec.seg_path is not None:
            try:
                labels = parse_seg_text(source.read_text(rec.seg_path), rec.seg_path)
                rec.num_labelled_faces = int(labels.size)
                if num_classes is not None:
                    if int(labels.max()) >= num_classes:
                        rec.issues.append("label_out_of_range")
                    else:
                        rec.label_counts = np.bincount(labels, minlength=num_classes)
            except (SegParseError, UnicodeDecodeError) as exc:
                rec.issues.append(f"malformed_seg({exc})")
        if check_timeline and rec.timeline_path is not None:
            pending_timeline.append(rec)
        records.append(rec)

    # Second pass: read timelines sequentially (avoids alternating seeks on spinning disks).
    for rec in pending_timeline:
        assert rec.timeline_path is not None
        try:
            rec.timeline_faces = timeline_face_count_text(source.read_text(rec.timeline_path))
            if rec.num_labelled_faces is not None and rec.timeline_faces != rec.num_labelled_faces:
                rec.issues.append("timeline_count_mismatch")
        except (ValueError, UnicodeDecodeError) as exc:
            rec.issues.append(f"malformed_timeline({exc})")
    return records


# --------------------------------------------------------------------------- helpers


def deterministic_sample(ids: Sequence[str], n: int, seed: int) -> list[str]:
    """Reproducible sample of ``n`` ids, independent of input order."""
    pool = sorted(set(ids))
    if n > len(pool):
        raise ValueError(f"Cannot sample {n} from {len(pool)} ids")
    return random.Random(seed).sample(pool, n)


def class_counts(label_arrays: Iterable[np.ndarray], num_classes: int) -> np.ndarray:
    total = np.zeros(num_classes, dtype=np.int64)
    for arr in label_arrays:
        total += np.bincount(arr, minlength=num_classes)[:num_classes]
    return total
