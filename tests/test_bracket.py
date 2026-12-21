"""Stage 12: parametric mounting bracket, CAD validity, STEP round trip and viewer demo."""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import numpy as np
import pytest

warnings.filterwarnings("ignore", category=FutureWarning)

from cad_gnn.cad.bracket import (  # noqa: E402
    BracketError,
    BracketParams,
    build_bracket,
    export_bracket,
    intent_groups,
    roundtrip_check,
    validate_bracket,
)
from cad_gnn.utils.config import resolve_path  # noqa: E402

MANIFEST = resolve_path("results/evaluation/deployment_manifest.json")
BRACKET = resolve_path("assets/cad_models/mounting_bracket.step")


@pytest.fixture(scope="module")
def build():
    return build_bracket(BracketParams())


@pytest.fixture(scope="module")
def exported(build, tmp_path_factory):
    d = tmp_path_factory.mktemp("bracket")
    return export_bracket(build, d / "b.step", d / "b.brep")


def test_bracket_generation_and_operation_log(build):
    ops = build.operations
    kinds = [o["kind"] for o in ops]
    assert kinds.count("fillet") == 4 and kinds.count("chamfer") == 2
    assert sum(1 for o in ops if o["kind"] == "boolean_cut" and "hole" in o["operation"]) == 6
    assert any(o["operation"] == "central sensor opening" for o in ops)
    assert sum(1 for o in ops if "gusset" in o["operation"] and o["kind"] ==
               "boolean_fuse") == 2
    for o in ops:
        for sel in o.get("selection", {}).values():
            assert sel["edges_selected"] > 0
    radii = {s["radius_mm"] for o in ops if o["kind"] == "fillet"
             for s in o["selection"].values()}
    assert radii and all(3.0 <= r <= 6.0 for r in radii)
    dists = {s["distance_mm"] for o in ops if o["kind"] == "chamfer"
             for s in o["selection"].values()}
    assert dists and all(1.0 <= d <= 2.0 for d in dists)


def test_bracket_validity(build):
    v = validate_bracket(build)
    assert v["valid"], v
    assert v["solids"] == 1 and v["brepcheck_valid"] and v["boolean_check_valid"]
    assert v["volume_mm3"] > 0
    assert v["bounding_box_mm"] == [120.0, 80.0, 80.0]
    assert v["base_holes_found"] == 4 and v["plate_holes_found"] == 2
    assert v["opening_found"] == 1 and v["pocket_floor_found"]
    g = v["intent_group_counts"]
    assert g["pocket corner fillet"] == 4 and g["gusset ridge fillet"] == 4
    assert g["hole chamfer"] == 6 and g["opening chamfer"] == 1


def test_parameters_are_validated():
    with pytest.raises(BracketError):
        BracketParams(pocket_corner_fillet=20.0).check()
    with pytest.raises(BracketError):
        BracketParams(opening_z=12.0).check()
    p = BracketParams(base_hole_diameter=8.0, plate_hole_diameter=10.0)
    assert validate_bracket(build_bracket(p))["valid"]   # selectors are parametric


def test_step_roundtrip_and_feature_extraction(build, exported):
    step, brep = exported
    assert step.read_bytes().startswith(b"ISO-10303-21") and brep.stat().st_size > 1000
    rt = roundtrip_check(build, step)
    assert rt["ok"], rt
    assert rt["volume_rel_diff"] < 1e-6 and rt["area_rel_diff"] < 1e-6
    assert rt["faces_reimported"] == rt["faces_built"]
    assert rt["length_scale_to_mm"] == 1.0
    assert rt["feature_shape"][0] == rt["faces_reimported"]


def test_committed_bracket_matches_generator(build):
    if not BRACKET.exists():
        pytest.skip("run scripts/create_mounting_bracket.py first")
    rt = roundtrip_check(build, BRACKET)
    assert rt["ok"] and rt["faces_reimported"] == 61
    params = json.loads(resolve_path("assets/cad_models/mounting_bracket_parameters.json")
                        .read_text(encoding="utf-8"))
    assert params["parameters"]["base_length"] == 120.0


@pytest.mark.skipif(not MANIFEST.exists(), reason="deployment manifest missing")
def test_external_prediction_without_labels(exported, monkeypatch):
    import cad_gnn.inference.examples as examples
    from cad_gnn.inference.pipeline import infer_step
    from cad_gnn.inference.predictor import FeatureRecognizer

    def forbidden(*a, **k):
        raise AssertionError("labels or dataset accessed for an external file")

    monkeypatch.setattr(examples, "verified_ground_truth", forbidden)
    monkeypatch.setattr(examples, "validation_ids", forbidden)
    monkeypatch.setattr(examples, "_archive", forbidden)
    res = infer_step(exported[0], FeatureRecognizer(device="cpu"))
    assert res.ground_truth is None and res.num_faces == 61
    p = res.predictions
    assert p.probabilities.shape == (61, 8)
    assert np.allclose(p.probabilities.sum(1), 1.0, atol=1e-5)
    res2 = infer_step(exported[0], FeatureRecognizer(device="cpu"))
    assert np.array_equal(p.predicted, res2.predictions.predicted)   # deterministic


def test_intent_groups_cover_every_face(build):
    from cad_gnn.cad.bracket import faces

    g = intent_groups(faces(build.shape), build.params)
    assert len(g) == len(faces(build.shape)) and "other" not in g


@pytest.mark.skipif(not (MANIFEST.exists() and BRACKET.exists()),
                    reason="manifest or bracket STEP missing")
def test_bracket_launch_without_dataset(tmp_path, monkeypatch):
    pytest.importorskip("PySide6")
    import cad_gnn.inference.examples as examples
    from cad_gnn.inference.predictor import FeatureRecognizer
    from cad_gnn.viewer.app import create_app
    from cad_gnn.viewer.main_window import MainWindow
    from cad_gnn.viewer.scene import DisplayMode

    missing = tmp_path / "no_archive.zip"
    monkeypatch.setattr(examples, "_archive", lambda: missing)
    monkeypatch.setattr(examples, "validation_ids", lambda: set())
    app = create_app()
    win = MainWindow(device="cpu", isolate=True, recognizer=FeatureRecognizer(device="cpu"))
    win.resize(1366, 768)
    win.show()

    def wait(cond, timeout=120.0):
        t0 = time.time()
        while not cond():
            app.processEvents()
            time.sleep(0.02)
            assert time.time() - t0 < timeout, "timed out"

    try:
        assert win.catalog[0]["key"] == "bracket"
        win.open_example("bracket")
        wait(lambda: win.current is not None and win.current.predictions is not None
             and not win.progress.isVisible())
        r = win.current
        assert r.example["key"] == "bracket" and r.ground_truth is None
        assert "no verified face-level labels" in r.ground_truth_note
        modes = win.scene.available_modes()
        assert DisplayMode.GROUND_TRUTH not in modes and DisplayMode.ERROR not in modes
        for m in (DisplayMode.ORIGINAL, DisplayMode.PREDICTION, DisplayMode.CONFIDENCE,
                  DisplayMode.ISOLATION, DisplayMode.GRAPH):
            win.set_mode(m)
            assert win.scene.mode == m
        # natural-language query through the real command bar
        win.query_bar.edit.setText("Show fillets")
        win.query_bar.btn_run.click()
        app.processEvents()
        n = r.predictions.class_counts()["Fillet"]
        assert win.query_bar.response.text().startswith(f"Highlighted {n} faces")
        assert int(win.scene.visible_face_mask().sum()) == n
        assert win.query_bar.lbl_count.text() == f"{n} faces"
        win.query_bar.run("Show ground truth")
        assert "unavailable" in win.query_bar.response.text()
        win.query_bar.clear()
        assert win.scene.visible_face_mask().all()
        win.ask("Select face 3")
        assert win.scene.selected_face == 3 and win.lbl_sel.text() == "Face: 3"
        assert win.query_bar.edit.history[-1] == "Show ground truth"
        assert win.export_report("json", str(tmp_path / "b.json"))
        assert win.export_report("csv", str(tmp_path / "b.csv"))
        assert win.export_viewport(False, str(tmp_path / "b.png"), scale=1)
        data = json.loads((tmp_path / "b.json").read_text(encoding="utf-8"))
        assert data["metadata"]["ground_truth"] is None and len(data["faces"]) == 61
        win.toggle_presentation()
        app.processEvents()
        assert win.query_bar.isVisible() and not win.left.isVisible()
        win.toggle_presentation()
    finally:
        win.close()
        app.processEvents()


def test_launchers_reference_bracket_example():
    bat = Path(resolve_path("launch_bracket_demo.bat")).read_text(encoding="utf-8")
    assert "--example bracket" in bat and ".venv" in bat


@pytest.mark.skipif(not BRACKET.exists(), reason="bracket STEP missing")
def test_demo_sequence_dry_run():
    pv = pytest.importorskip("pyvista")
    if not MANIFEST.exists():
        pytest.skip("manifest missing")
    from cad_gnn.inference.pipeline import infer_step
    from cad_gnn.inference.predictor import FeatureRecognizer
    from cad_gnn.queries import ViewerController
    from cad_gnn.viewer.demo_sequence import DemoPlayer, SequenceError, load_sequence
    from cad_gnn.viewer.scene import CadScene

    path = resolve_path("assets/animations/demo_sequence.json")
    if not path.exists():
        pytest.skip("run scripts/bracket_query_demo.py first")
    seq = load_sequence(path)
    res = infer_step(BRACKET, FeatureRecognizer(device="cpu"))
    pl = pv.Plotter(off_screen=True, window_size=(480, 270))
    sc = CadScene(pl)
    sc.load(res)
    player = DemoPlayer(ViewerController(sc))
    frames = sum(1 for _ in player.frames(seq))
    expected = sum(s.get("frames", s.get("hold_frames", 1)) for s in seq["steps"])
    assert frames == expected
    assert all(x.get("ok", True) for x in player.log)
    sel = seq["facts"]["selected_face"]
    assert res.predictions.class_names[int(res.predictions.predicted[sel["face"]])] == \
        sel["predicted"]
    with pytest.raises(SequenceError):
        DemoPlayer(ViewerController(sc)).run({"steps": [{"action": "exec", "code": "x"}]})
    pl.close()
