"""Tests for the batch topology validation (synthetic STEP files, no dataset needed)."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pytest
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer

from cad_gnn.cad import batch_validation as vt


def _write(shape, path: Path) -> None:  # noqa: ANN001
    path.parent.mkdir(parents=True, exist_ok=True)
    w = STEPControl_Writer()
    w.Transfer(shape, STEPControl_AsIs)
    assert int(w.Write(str(path))) == 1


@pytest.fixture()
def fake_root(tmp_path: Path) -> Path:
    root = tmp_path / "s2.0.1"
    _write(BRepPrimAPI_MakeBox(1, 2, 3).Shape(), root / "breps/step/box.stp")
    _write(BRepPrimAPI_MakeCylinder(1, 2).Shape(), root / "breps/step/cyl.stp")
    (root / "breps/step/bad.stp").write_text("not a step file")
    return root


def test_process_part_directory_source(fake_root: Path, tmp_path: Path) -> None:
    vt.init_worker("directory", "", str(fake_root), str(tmp_path))
    row = vt.process_part("box", "breps/step/box.stp", 6)
    assert row["status"] == "ok" and row["num_faces"] == 6 and row["face_count_match"]
    assert row["edges_manifold"] == 12 and row["brepcheck_valid"] is True
    assert row["color_uncoloured"] == 6          # synthetic file has no colours
    json.dumps(row)                               # plain data only

    row = vt.process_part("cyl", "breps/step/cyl.stp", 4)
    assert row["status"] == "invalid" and "face_count_mismatch" in row["errors"]
    assert row["edges_seam"] == 1

    row = vt.process_part("bad", "breps/step/bad.stp", 1)
    assert row["status"] == "import_failed"


def test_process_part_zip_source(fake_root: Path, tmp_path: Path) -> None:
    archive = tmp_path / "s2.0.1.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.write(fake_root / "breps/step/box.stp", "s2.0.1/breps/step/box.stp")
    work = tmp_path / "work"
    work.mkdir()
    vt.init_worker("zip", str(archive), str(fake_root), str(work))
    row = vt.process_part("box", "breps/step/box.stp", 6)
    assert row["status"] == "ok" and row["file_bytes"] > 0
    assert len(list(work.iterdir())) == 1        # one reusable worker-local temp file


def test_db_roundtrip(tmp_path: Path) -> None:
    con = vt.open_db(tmp_path / "t.sqlite")
    vt.save(con, {"part_id": "a", "status": "ok", "num_faces": 3})
    vt.save(con, {"part_id": "a", "status": "invalid", "num_faces": 3})  # replace
    con.commit()
    rows = list(con.execute("SELECT part_id, status FROM parts"))
    assert rows == [("a", "invalid")]


def flaky_task(part_id: str, rel_step: str, expected: int | None) -> dict:
    """Module-level (importable by spawned workers) task with crash/hang behaviour."""
    import os
    import time

    if part_id == "crash":
        os._exit(3)                                  # simulate a native fault
    if part_id == "hang":
        time.sleep(600)
    return {"part_id": part_id, "status": "ok"}


def test_runner_isolates_crash_and_timeout(tmp_path: Path) -> None:
    results: list[dict] = []
    runner = vt.Runner(2, ("directory", "", str(tmp_path), str(tmp_path)), timeout=20,
                       tasks_per_child=10, task_kwargs={}, func=flaky_task)
    tasks = [(p, "", None) for p in ["a", "crash", "b", "hang", "c", "d"]]
    runner.run(tasks, results.append)
    status = {r["part_id"]: r["status"] for r in results}
    assert status == {"a": "ok", "b": "ok", "c": "ok", "d": "ok",
                      "crash": "crashed", "hang": "timeout"}
    assert len(results) == len(tasks)


def test_runner_end_to_end(fake_root: Path, tmp_path: Path) -> None:
    results: list[dict] = []
    runner = vt.Runner(2, ("directory", "", str(fake_root), str(tmp_path)), timeout=120,
                       tasks_per_child=10, task_kwargs={})
    runner.run([("box", "breps/step/box.stp", 6), ("bad", "breps/step/bad.stp", 1),
                ("cyl", "breps/step/cyl.stp", 3)], results.append)
    status = {r["part_id"]: r["status"] for r in results}
    assert status == {"box": "ok", "bad": "import_failed", "cyl": "ok"}
