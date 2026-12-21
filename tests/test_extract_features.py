"""Batch feature extraction: worker task, crash-isolated runner, STEP round trip, real parts."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from OCP.BRepFilletAPI import BRepFilletAPI_MakeFillet
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer
from OCP.TopAbs import TopAbs_EDGE
from OCP.TopExp import TopExp_Explorer
from OCP.TopoDS import TopoDS

from cad_gnn.cad import batch_validation as bv
from cad_gnn.cad.topology import extract_topology
from cad_gnn.features.batch import process_features
from cad_gnn.features.bundle import FeatureBundle
from cad_gnn.features.extract import extract_features
from cad_gnn.utils.config import PROJECT_ROOT


def _write(shape, path: Path) -> None:  # noqa: ANN001
    path.parent.mkdir(parents=True, exist_ok=True)
    w = STEPControl_Writer()
    w.Transfer(shape, STEPControl_AsIs)
    assert int(w.Write(str(path))) == 1


def _fillet_block():  # noqa: ANN202
    b = BRepPrimAPI_MakeBox(2.0, 2.0, 2.0).Shape()
    mk = BRepFilletAPI_MakeFillet(b)
    mk.Add(0.5, TopoDS.Edge_s(TopExp_Explorer(b, TopAbs_EDGE).Current()))
    return mk.Shape()


@pytest.fixture()
def fake_zip(tmp_path: Path) -> tuple[Path, Path]:
    root = tmp_path / "s2.0.1"
    _write(BRepPrimAPI_MakeBox(1, 2, 3).Shape(), root / "breps/step/box.stp")
    _write(BRepPrimAPI_MakeCylinder(1, 2).Shape(), root / "breps/step/cyl.stp")
    _write(_fillet_block(), root / "breps/step/fillet.stp")
    (root / "breps/step/bad.stp").write_text("not a step file")
    archive = tmp_path / "s2.0.1.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        for p in (root / "breps/step").iterdir():
            zf.write(p, f"s2.0.1/breps/step/{p.name}")
    return archive, root


def test_process_features_task(fake_zip: tuple[Path, Path], tmp_path: Path) -> None:
    archive, root = fake_zip
    work = tmp_path / "work"
    work.mkdir()
    bv.init_worker("zip", str(archive), str(root), str(work))
    row = process_features("box", "breps/step/box.stp", 6)
    blob = row.pop("bundle")
    json.dumps(row)  # record is plain JSON-able data
    assert row["status"] == "ok" and row["face_count_match"] and row["num_shared_edges"] == 12
    assert row["brepcheck_valid"] is True and row["color_uncoloured"] == 6  # no colours
    b = FeatureBundle.from_bytes(blob)
    assert b.validate() == [] and b.part_id == "box"
    row = process_features("cyl", "breps/step/cyl.stp", 4)
    assert row["status"] == "ok" and row["face_count_match"] is False  # flagged, not dropped
    assert row["num_seam_edges"] == 1 and row["num_shared_edges"] == 2
    row = process_features("bad", "breps/step/bad.stp", 1)
    assert row["status"] == "import_failed" and "bundle" not in row
    assert len(list(work.iterdir())) == 1


def test_runner_with_feature_task(fake_zip: tuple[Path, Path], tmp_path: Path) -> None:
    archive, root = fake_zip
    rows: list[dict] = []
    tasks = [("box", "breps/step/box.stp", 6), ("bad", "breps/step/bad.stp", 1),
             ("fillet", "breps/step/fillet.stp", None)]
    bv.Runner(2, ("zip", str(archive), str(root), str(tmp_path)), 120, 10,
              {"with_colors": True, "check_geometry": True},
              func=process_features).run(tasks, rows.append)
    by_id = {r["part_id"]: r for r in rows}
    assert by_id["box"]["status"] == by_id["fillet"]["status"] == "ok"
    assert by_id["bad"]["status"] == "import_failed"
    assert FeatureBundle.from_bytes(by_id["fillet"]["bundle"]).validate() == []


def test_step_roundtrip_matches_direct_extraction(fake_zip: tuple[Path, Path],
                                                  tmp_path: Path) -> None:
    archive, root = fake_zip
    bv.init_worker("directory", "", str(root), str(tmp_path))
    row = process_features("fillet", "breps/step/fillet.stp", None)
    via_step = FeatureBundle.from_bytes(row["bundle"])
    direct = extract_features(extract_topology(_fillet_block(), "fillet"))

    def rows(a: np.ndarray) -> np.ndarray:
        return a[np.lexsort(np.round(a, 4).T[::-1])]

    np.testing.assert_allclose(rows(via_step.node_features), rows(direct.node_features),
                               atol=1e-4)
    np.testing.assert_allclose(rows(via_step.edge_features), rows(direct.edge_features),
                               atol=1e-4)


# ----------------------------------------------------------------------------- real data
ARCHIVE = PROJECT_ROOT / "data/raw/downloads/s2.0.1.zip"
MANIFEST = PROJECT_ROOT / "results/metrics/dataset_manifest.csv"
UNUSUAL = {
    "29833_0ed4880f_0": "two shells; OCP face order != label order",
    "93023_5f7a8333_0": "BRepCheck-invalid; near-tangent torus joins",
    "86386_ce62c3a1_0": "face needing the triangulation fallback sample",
    "130679_7a357a9c_10": "largest part by edges",
}


@pytest.mark.skipif(not (ARCHIVE.exists() and MANIFEST.exists()), reason="dataset not present")
@pytest.mark.parametrize("part_id", sorted(UNUSUAL))
def test_stage03_unusual_parts(part_id: str, tmp_path: Path) -> None:
    m = pd.read_csv(MANIFEST, dtype={"part_id": str}).set_index("part_id")
    rel = m.at[part_id, "step_path"].split("s2.0.1/", 1)[1]
    bv.init_worker("zip", str(ARCHIVE), "", str(tmp_path))
    row = process_features(part_id, rel, int(m.at[part_id, "num_labelled_faces"]))
    b = FeatureBundle.from_bytes(row.pop("bundle"))
    assert row["status"] == "ok" and row["face_count_match"] and b.validate() == []
    assert row["faces_normal_invalid"] == 0 and row["edges_orientation_not_opposite"] == 0
    assert row["num_shared_edges"] == row["num_edges_total"] - row["num_seam_edges"] \
        - row["num_degenerate_edges"]
    if part_id == "29833_0ed4880f_0":
        assert row["num_shells"] == 2 and row["color_order_mismatches"] > 0
    if part_id == "93023_5f7a8333_0":
        assert row["brepcheck_valid"] is False   # flagged for Stage 07, not removed
    if part_id == "86386_ce62c3a1_0":
        assert row["sample_methods"].get("2", 0) >= 1
