"""Tests for Fusion 360 Gallery dataset discovery, parsing and sampling (synthetic fixtures)."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np
import pytest

from cad_gnn.datasets.fusion_gallery import (
    DirectorySource,
    SegParseError,
    ZipSource,
    class_counts,
    deterministic_sample,
    discover_parts,
    find_dataset_root,
    load_segment_names,
    parse_seg_file,
    parse_seg_text,
    parse_segment_names,
    parse_train_test,
    timeline_face_count,
    timeline_face_count_text,
)

CLASSES = ["ExtrudeSide", "ExtrudeEnd", "CutSide", "CutEnd",
           "Fillet", "Chamfer", "RevolveSide", "RevolveEnd"]

FILES: dict[str, str] = {
    "segment_names.json": json.dumps(CLASSES),
    "train_test.json": json.dumps({"train": ["a", "b", "orphan"], "test": ["c", "d", "t"]}),
    "breps/seg/a.seg": "0\n1\n2\n",
    "breps/step/a.stp": "ISO-10303-21;",
    "breps/seg/b.seg": "4\n5\n",
    "breps/step/b.stp": "ISO-10303-21;",
    "breps/seg/c.seg": "0\nx\n",                 # malformed
    "breps/step/c.stp": "ISO-10303-21;",
    "breps/step/d.stp": "ISO-10303-21;",         # missing seg
    "breps/seg/e.seg": "9\n",                    # missing step, out of range, not in split
    "breps/seg/t.seg": "0\n0\n",                 # timeline mismatch
    "breps/step/t.stp": "ISO-10303-21;",
    "timeline_info/a.json": json.dumps(   # official s2.0.1 nesting
        {"body": {"properties": {"face_count": 3}, "faces": [{}, {}, {}]}}),
    "timeline_info/t.json": json.dumps({"faces": [{}]}),
    "meshes/a.obj": "v 0 0 0",
    "meshes/a.fidx": "0\n1\n2\n",
}


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


@pytest.fixture()
def fake_root(tmp_path: Path) -> Path:
    root = tmp_path / "raw" / "s2.0.1"
    for rel, text in FILES.items():
        _write(root / rel, text)
    return root


@pytest.fixture()
def fake_zip(tmp_path: Path) -> Path:
    archive = tmp_path / "s2.0.1.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        for rel, text in FILES.items():
            zf.writestr(f"s2.0.1/{rel}", text)
    return archive


def _sources(root: Path, archive: Path) -> list:
    return [DirectorySource(root), ZipSource(archive, "s2.0.1")]


def test_find_root(fake_root: Path, tmp_path: Path) -> None:
    assert find_dataset_root(fake_root.parent) == fake_root
    with pytest.raises(FileNotFoundError):
        find_dataset_root(tmp_path / "nowhere")


def test_class_mapping_list_and_dict(tmp_path: Path) -> None:
    as_list = parse_segment_names(json.dumps(CLASSES))
    as_dict = parse_segment_names(json.dumps({str(i): n for i, n in enumerate(CLASSES)}))
    assert as_list == as_dict == dict(enumerate(CLASSES))
    assert load_segment_names(_write(tmp_path / "s.json", json.dumps(CLASSES)))[4] == "Fillet"


@pytest.mark.parametrize("content", [
    json.dumps({"0": "A", "2": "B"}),       # non-contiguous
    json.dumps(["A", "A"]),                 # duplicate names
    json.dumps({"x": "A"}),                 # non-integer key
    json.dumps([]),                         # empty
    json.dumps("ExtrudeSide"),              # wrong type
])
def test_class_mapping_invalid(content: str) -> None:
    with pytest.raises(ValueError):
        parse_segment_names(content)


def test_parse_seg_valid(tmp_path: Path) -> None:
    np.testing.assert_array_equal(parse_seg_text("0\n3 7\n\n1\r\n"), [0, 3, 7, 1])
    np.testing.assert_array_equal(parse_seg_file(_write(tmp_path / "p.seg", "2\n")), [2])


@pytest.mark.parametrize("content", ["", "  \n", "1\nfoo\n", "1.5\n", "-1\n"])
def test_parse_seg_malformed(content: str) -> None:
    with pytest.raises(SegParseError):
        parse_seg_text(content)


def test_parse_train_test() -> None:
    assert parse_train_test('{"train": ["a"], "test": []}') == {"train": ["a"], "test": []}
    with pytest.raises(ValueError):
        parse_train_test('["a", "b"]')


def test_discover_pairs_and_issues(fake_root: Path, fake_zip: Path) -> None:
    for source in _sources(fake_root, fake_zip):
        splits = parse_train_test(source.read_text("train_test.json"))
        recs = {r.part_id: r for r in discover_parts(source, splits, num_classes=len(CLASSES))}
        assert set(recs) == {"a", "b", "c", "d", "e", "t", "orphan"}
        a = recs["a"]
        assert a.status == "ok" and a.num_labelled_faces == 3 and a.split == "train"
        assert a.step_path == "breps/step/a.stp" and a.fidx_path == "meshes/a.fidx"
        np.testing.assert_array_equal(a.label_counts, [1, 1, 1, 0, 0, 0, 0, 0])
        assert recs["b"].status == "ok" and recs["b"].timeline_path is None
        assert any(i.startswith("malformed_seg") for i in recs["c"].issues)
        assert recs["d"].issues == ["missing_seg"]
        assert {"missing_step", "not_in_split", "label_out_of_range"} <= set(recs["e"].issues)
        assert {"missing_step", "missing_seg"} <= set(recs["orphan"].issues)
        assert recs["t"].issues == ["timeline_count_mismatch"]


def test_duplicate_files_detected(fake_root: Path) -> None:
    _write(fake_root / "breps" / "step" / "a.step", "ISO-10303-21;")
    recs = {r.part_id: r for r in discover_parts(DirectorySource(fake_root))}
    assert "duplicate_step" in recs["a"].issues


def test_part_in_multiple_splits(fake_root: Path) -> None:
    source = DirectorySource(fake_root)
    recs = {r.part_id: r for r in discover_parts(source, {"train": ["a"], "test": ["a"]})}
    assert "in_multiple_splits" in recs["a"].issues


def test_zip_source_sizes_and_exists(fake_zip: Path) -> None:
    src = ZipSource(fake_zip, "s2.0.1")
    assert src.exists("breps/seg/a.seg") and not src.exists("breps/seg/zzz.seg")
    assert src.file_sizes()["breps/seg/a.seg"] == len("0\n1\n2\n")


def test_timeline_face_count(fake_root: Path) -> None:
    assert timeline_face_count(fake_root / "timeline_info" / "a.json") == 3
    assert timeline_face_count_text(json.dumps({"faces": [{}]})) == 1


@pytest.mark.parametrize("content", [
    json.dumps({"body": {"properties": {"face_count": 2}, "faces": [{}]}}),  # inconsistent
    json.dumps({"body": {}}),
    json.dumps([1, 2]),
])
def test_timeline_malformed(content: str) -> None:
    with pytest.raises(ValueError):
        timeline_face_count_text(content)


def test_class_counts() -> None:
    counts = class_counts([np.array([0, 1, 1]), np.array([2, 0])], 4)
    np.testing.assert_array_equal(counts, [2, 2, 1, 0])


def test_deterministic_sampling() -> None:
    ids = [f"part_{i:04d}" for i in range(500)]
    s1 = deterministic_sample(ids, 10, seed=42)
    s2 = deterministic_sample(list(reversed(ids)), 10, seed=42)
    assert s1 == s2 and len(set(s1)) == 10
    assert deterministic_sample(ids, 10, seed=43) != s1
    with pytest.raises(ValueError):
        deterministic_sample(ids[:5], 10, seed=42)
