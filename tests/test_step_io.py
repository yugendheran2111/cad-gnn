"""Tests for minimal STEP loading and the Fusion face-index colour code."""

from __future__ import annotations

from pathlib import Path

import pytest

from cad_gnn.cad.step_io import (
    StepReadError,
    color_to_bytes,
    count_solids,
    count_unique_faces,
    decode_face_index_candidates,
    encode_face_index,
    load_step,
)


def test_encode_matches_observed_s2_0_1_colours() -> None:
    # Values observed in s2.0.1 STEP files (bytes = stored float * 255).
    assert encode_face_index(0) == (0, 0, 0)
    assert encode_face_index(1) == (1, 0, 0)
    assert encode_face_index(128) == (128, 0, 0)
    assert encode_face_index(129) == (128, 0, 0)   # lossy collision
    assert encode_face_index(130) == (129, 0, 0)
    assert encode_face_index(255) == (254, 0, 0)
    assert encode_face_index(256) == (0, 1, 0)
    assert encode_face_index(420) == (163, 1, 0)
    with pytest.raises(ValueError):
        encode_face_index(-1)


def test_decode_roundtrip_and_ambiguity() -> None:
    for k in range(2048):
        cands = decode_face_index_candidates(encode_face_index(k))
        assert k in cands
        assert (len(cands) > 1) == (k % 256 in (128, 129))
    assert decode_face_index_candidates((128, 0, 0)) == [128, 129]
    assert decode_face_index_candidates((255, 0, 0)) == []  # byte never produced


def test_color_to_bytes() -> None:
    assert color_to_bytes((0.00392156862745098, 0.0, 0.0)) == (1, 0, 0)
    with pytest.raises(ValueError):
        color_to_bytes((1.5, 0.0, 0.0))


def test_load_step_box(tmp_path: Path) -> None:
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
    from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer

    path = tmp_path / "box.stp"
    writer = STEPControl_Writer()
    writer.Transfer(BRepPrimAPI_MakeBox(1.0, 2.0, 3.0).Shape(), STEPControl_AsIs)
    writer.Write(str(path))
    shape = load_step(path)
    assert count_unique_faces(shape) == 6
    assert count_solids(shape) == 1


def test_load_step_invalid(tmp_path: Path) -> None:
    bad = tmp_path / "bad.stp"
    bad.write_text("not a step file")
    with pytest.raises(StepReadError):
        load_step(bad)
