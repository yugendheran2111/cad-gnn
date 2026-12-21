"""Stage 11: deployment inference, face mapping, scene behaviour, exports and the Qt app."""

from __future__ import annotations

import csv
import json
import os
import time
import warnings
from pathlib import Path

import numpy as np
import pytest

warnings.filterwarnings("ignore", category=FutureWarning)

from cad_gnn.inference.cad_processing import CadProcessingError, process_step  # noqa: E402
from cad_gnn.inference.manifest import (  # noqa: E402
    ManifestError,
    check_checkpoint_meta,
    load_manifest,
)
from cad_gnn.inference.pipeline import PartResult, infer_step  # noqa: E402
from cad_gnn.inference.predictor import FeatureRecognizer  # noqa: E402
from cad_gnn.utils.config import resolve_path  # noqa: E402

pv = pytest.importorskip("pyvista")
MANIFEST = resolve_path("results/evaluation/deployment_manifest.json")
pytestmark = pytest.mark.skipif(not MANIFEST.exists(), reason="Stage 10 manifest missing")

SPEC_COLOURS = {"ExtrudeSide": "#3B82F6", "ExtrudeEnd": "#06B6D4", "CutSide": "#EF4444",
                "CutEnd": "#F97316", "Fillet": "#22C55E", "Chamfer": "#A855F7",
                "RevolveSide": "#EAB308", "RevolveEnd": "#EC4899"}


# ---------------------------------------------------------------- fixtures
def _write_step(shape, path: Path) -> Path:
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer

    w = STEPControl_Writer()
    w.Transfer(shape, STEPControl_AsIs)
    assert w.Write(str(path)) == IFSelect_RetDone
    return path


def _bracket_shape():
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
    from OCP.BRepFilletAPI import BRepFilletAPI_MakeFillet
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS

    box = BRepPrimAPI_MakeBox(40.0, 20.0, 8.0).Shape()
    fil = BRepFilletAPI_MakeFillet(box)
    exp = TopExp_Explorer(box, TopAbs_EDGE)
    fil.Add(2.0, TopoDS.Edge_s(exp.Current()))
    shape = fil.Shape()
    hole = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(25, 10, -1), gp_Dir(0, 0, 1)), 4.0,
                                    10.0).Shape()
    return BRepAlgoAPI_Cut(shape, hole).Shape()


@pytest.fixture(scope="module")
def step_dir(tmp_path_factory) -> Path:
    from OCP.gp import gp_Trsf, gp_Vec
    from OCP.TopLoc import TopLoc_Location

    d = tmp_path_factory.mktemp("steps")
    shape = _bracket_shape()
    _write_step(shape, d / "bracket.step")
    t = gp_Trsf()
    t.SetTranslation(gp_Vec(100.0, -50.0, 30.0))
    _write_step(shape.Moved(TopLoc_Location(t)), d / "placed.stp")
    (d / "empty.step").write_bytes(b"")
    (d / "garbage.step").write_text("this is not a STEP file", encoding="utf-8")
    (d / "model.obj").write_text("v 0 0 0", encoding="utf-8")
    (d / "broken.step").write_text("ISO-10303-21;\nHEADER;\nENDSEC;\nDATA;\nENDSEC;\n"
                                   "END-ISO-10303-21;\n", encoding="utf-8")
    return d


@pytest.fixture(scope="module")
def recognizer() -> FeatureRecognizer:
    return FeatureRecognizer(device="cpu")


@pytest.fixture(scope="module")
def bracket(step_dir, recognizer) -> PartResult:
    return infer_step(step_dir / "bracket.step", recognizer)


@pytest.fixture(scope="module")
def example():
    from cad_gnn.inference.examples import ExampleError, example_step_path, load_catalog

    cat = load_catalog()
    if not cat:
        pytest.skip("example catalog missing")
    try:
        return cat, {e["key"]: example_step_path(e["part_id"]) for e in cat[:3]}
    except ExampleError as exc:
        pytest.skip(str(exc))


def _scene(result: PartResult, size=(640, 480)):
    from cad_gnn.viewer.scene import CadScene

    pl = pv.Plotter(off_screen=True, window_size=size)
    sc = CadScene(pl)
    sc.load(result)
    return pl, sc


def _display(sc, point) -> tuple[float, float]:
    ren = sc.plotter.renderer
    ren.SetWorldPoint(*point, 1.0)
    ren.WorldToDisplay()
    x, y, _ = ren.GetDisplayPoint()
    return x, y


# ---------------------------------------------------------------- manifest
def test_manifest_validation(tmp_path, recognizer):
    m = load_manifest()
    assert m.class_names == list(SPEC_COLOURS)
    assert m.architecture["node_dim"] == 23 and m.architecture["edge_dim"] == 21
    check_checkpoint_meta(m, recognizer.meta)
    bad_meta = dict(recognizer.meta, preset="full")
    with pytest.raises(ManifestError):
        check_checkpoint_meta(m, bad_meta)
    raw = json.loads(MANIFEST.read_text(encoding="utf-8"))
    tampered = dict(raw, checkpoint_sha256="0" * 64)
    p = tmp_path / "m.json"
    p.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ManifestError, match="hash"):
        load_manifest(p)
    tampered = dict(raw, feature_schema={"version": "9.9.9", "fingerprint": "x"})
    p.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ManifestError, match="schema"):
        load_manifest(p)


# ---------------------------------------------------------------- inference
def test_external_step_inference_without_labels(step_dir, recognizer, monkeypatch):
    import cad_gnn.alignment.labels as labels
    import cad_gnn.inference.examples as examples

    def forbidden(*_a, **_k):
        raise AssertionError("label or dataset access during external inference")

    monkeypatch.setattr(labels.LabelReader, "get", forbidden)
    monkeypatch.setattr(examples, "verified_ground_truth", forbidden)
    monkeypatch.setattr(examples, "validation_ids", forbidden)
    res = infer_step(step_dir / "bracket.step", recognizer)
    n = res.num_faces
    assert n == 8 and res.ground_truth is None   # 6 box faces + fillet + hole
    p = res.predictions.probabilities
    assert p.shape == (n, 8) and np.allclose(p.sum(1), 1, atol=1e-5)
    assert set(np.unique(res.predictions.predicted)) <= set(range(8))
    assert res.payload.name == "bracket.step"
    for k in ("step_import", "topology_and_features", "graph_construction", "model_forward",
              "inference_total", "tessellation"):
        assert res.timings_ms[k] >= 0
    assert res.payload.info["length_scale_to_mm"] == 1.0


def test_prediction_consistency_with_stored_features(example, recognizer):
    from cad_gnn.inference.examples import read_stored_bundle, verified_ground_truth

    cat, paths = example
    store = resolve_path("data/processed/features/features_v1.1.0.sqlite")
    for e in cat[:3]:
        res = infer_step(paths[e["key"]], recognizer)
        stored = read_stored_bundle(store, e["part_id"])
        ref = recognizer.predict(stored)
        assert np.array_equal(res.predictions.predicted, ref.predicted)
        assert np.allclose(res.predictions.probabilities, ref.probabilities, atol=1e-5)
        gt, _ = verified_ground_truth(e["part_id"], res.bundle)
        acc = float((res.predictions.predicted == gt.labels).mean())
        assert abs(acc - e["validation_face_accuracy"]) < 1e-3


def test_face_triangle_correspondence(step_dir, bracket):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape
    from OCP.gp import gp_Pnt

    from cad_gnn.cad.step_reader import read_step
    from cad_gnn.cad.topology import extract_topology

    p = bracket.payload
    topo = extract_topology(read_step(step_dir / "bracket.step").shape)
    assert topo.num_faces == bracket.num_faces
    assert set(np.unique(p.tri_face)) == set(range(topo.num_faces))  # every face rendered
    pts, tri = p.points.astype(float), p.triangles
    cent = pts[tri].mean(1)
    tol = 0.02 * p.diag
    rng = np.random.default_rng(0)
    for f in range(topo.num_faces):
        idx = np.flatnonzero(p.tri_face == f)
        for t in rng.choice(idx, size=min(4, len(idx)), replace=False):
            v = BRepBuilderAPI_MakeVertex(gp_Pnt(*cent[t])).Vertex()
            d = BRepExtrema_DistShapeShape(v, topo.faces[f])
            assert d.Value() < tol, f"triangle {t} is not on face {f}"
    # Closed solid with outward normals: positive enclosed volume (orientation handled).
    a, b, c = pts[tri[:, 0]], pts[tri[:, 1]], pts[tri[:, 2]]
    vol = np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6
    expected = 40 * 20 * 8 - np.pi * 4 ** 2 * 8   # box minus hole; the fillet removes <1 %
    assert vol > 0 and abs(vol - expected) / expected < 0.02


def test_placement_transformation(step_dir, recognizer, bracket):
    placed = process_step(step_dir / "placed.stp")
    shift = placed.points.mean(0) - bracket.payload.points.mean(0)
    assert np.allclose(shift, [100, -50, 30], atol=0.05)
    res = infer_step(step_dir / "placed.stp", recognizer)
    assert np.array_equal(np.sort(res.predictions.predicted),
                          np.sort(bracket.predictions.predicted))


def test_empty_and_invalid_files(step_dir):
    with pytest.raises(CadProcessingError, match="empty"):
        process_step(step_dir / "empty.step")
    with pytest.raises(CadProcessingError, match="ISO-10303-21"):
        process_step(step_dir / "garbage.step")
    with pytest.raises(CadProcessingError, match="unsupported"):
        process_step(step_dir / "model.obj")
    with pytest.raises(CadProcessingError, match="not found"):
        process_step(step_dir / "missing.step")
    with pytest.raises(CadProcessingError):
        process_step(step_dir / "broken.step")
    with pytest.raises(CadProcessingError, match="folder"):
        process_step(step_dir)


# ---------------------------------------------------------------- colours
def test_class_colours(bracket):
    from cad_gnn.viewer.scene import DisplayMode
    from cad_gnn.visualization.operation_colours import (
        OPERATION_COLOURS,
        class_rgb_table,
        hex_to_rgb,
    )

    assert {k: v.upper() for k, v in OPERATION_COLOURS.items()} == SPEC_COLOURS
    table = class_rgb_table(load_manifest(verify_files=False).class_names)
    assert [tuple(r) for r in table] == [hex_to_rgb(c) for c in SPEC_COLOURS.values()]
    with pytest.raises(ValueError):
        class_rgb_table(list(reversed(SPEC_COLOURS)))
    _, sc = _scene(bracket)
    sc.set_display_mode(DisplayMode.PREDICTION)
    cols = sc.face_colours()
    assert np.array_equal(cols, table[bracket.predictions.predicted])
    sc.select_face(None)
    rendered = sc._actors["faces"].GetMapper().GetInput()
    from vtk.util.numpy_support import vtk_to_numpy

    rgb = vtk_to_numpy(rendered.GetCellData().GetArray("rgb"))
    fid = vtk_to_numpy(rendered.GetCellData().GetArray("cad_face_id"))
    assert np.array_equal(rgb, table[bracket.predictions.predicted[fid]])  # no interpolation


# ---------------------------------------------------------------- scene
def test_face_selection_by_picking(step_dir, bracket):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape
    from OCP.gp import gp_Pnt

    from cad_gnn.cad.step_reader import read_step
    from cad_gnn.cad.topology import extract_topology
    from cad_gnn.viewer.scene import DisplayMode

    topo = extract_topology(read_step(step_dir / "bracket.step").shape)
    pl, sc = _scene(bracket)
    sc.set_display_mode(DisplayMode.PREDICTION)

    def check_picks() -> int:
        """Every pick must name the B-Rep face that actually lies under the cursor."""
        pl.render()
        w, h = pl.window_size
        n = 0
        for x in np.linspace(0.1 * w, 0.9 * w, 9):
            for y in np.linspace(0.1 * h, 0.9 * h, 9):
                f = sc.pick(x, y)
                if f is None:
                    continue
                v = BRepBuilderAPI_MakeVertex(gp_Pnt(*sc.last_pick_position)).Vertex()
                assert BRepExtrema_DistShapeShape(v, topo.faces[f]).Value() < \
                    0.01 * bracket.payload.diag, f"pick at ({x:.0f},{y:.0f}) -> wrong face {f}"
                n += 1
        return n

    exact = sum(sc.pick(*_display(sc, sc._anchor[f])) == f for f in range(sc.num_faces))
    assert exact >= 0.5 * sc.num_faces          # visible faces pick back to themselves
    assert check_picks() > 10
    info = sc.select_face(3)
    assert info["face_id"] == 3 and "predicted" in info and len(info["top3"]) == 3
    assert sc._actors["sel_edges"].GetVisibility()
    sc.orbit(90)
    sc.set_opacity(0.5)
    sc.filter_by_classes({int(bracket.predictions.predicted[3])})
    sc.set_display_mode(DisplayMode.CONFIDENCE)
    assert sc.selected_face == 3
    assert check_picks() > 0                    # after rotation, filtering and mode change
    sc.show_all_faces()
    sc.orbit(-45)
    assert check_picks() > 10


def test_neighbour_highlighting(bracket):
    _, sc = _scene(bracket)
    b = bracket.bundle
    f = int(np.argmax(np.bincount(b.edge_faces.ravel(), minlength=b.num_faces)))
    nb, shared = sc.neighbours(f)
    expect = {int(x) for pair in b.edge_faces for x in pair if f in pair} - {f}
    assert set(nb) == expect
    assert len(shared) == int(((b.edge_faces == f).any(1)).sum())  # parallel edges kept
    sc.set_neighbour_highlight(True)
    sc.select_face(f)
    act = sc._actors["nb_edges"]
    assert act.GetVisibility()
    from vtk.util.numpy_support import vtk_to_numpy

    drawn = vtk_to_numpy(act.GetMapper().GetInput().GetCellData().GetArray("cad_edge_id"))
    assert set(drawn.tolist()) == set(shared)
    sc.set_neighbour_highlight(False)
    assert not sc._actors["nb_edges"].GetVisibility()


def test_class_and_confidence_filtering(bracket):
    from cad_gnn.viewer.scene import DisplayMode

    _, sc = _scene(bracket)
    pred = bracket.predictions
    keep_cls = {int(pred.predicted[0])}
    sc.filter_by_classes(keep_cls, ghost=True)
    assert np.array_equal(sc.visible_face_mask(), np.isin(pred.predicted, list(keep_cls)))
    shown = np.unique(np.asarray(sc._actors["faces"].GetMapper().GetInput().GetCellData()
                                 .GetArray("cad_face_id")))
    assert set(shown.tolist()) == set(np.flatnonzero(sc.visible_face_mask()).tolist())
    if (~sc.visible_face_mask()).any():
        assert sc._actors["ghost"].GetVisibility()
    sc.set_ghost_filtered(False)
    assert "ghost" not in sc._actors or not sc._actors["ghost"].GetVisibility()
    sc.set_display_mode(DisplayMode.ISOLATION)
    assert sc._actors["ghost"].GetVisibility() or sc.visible_face_mask().all()
    sc.show_all_faces()
    assert sc.visible_face_mask().all()
    thr = float(np.median(pred.top_score))
    sc.filter_by_confidence(0.0, thr)
    assert np.array_equal(sc.visible_face_mask(), pred.top_score <= thr)
    sc.filter_by_classes(["Fillet", "CutSide"])
    assert sc.visible_classes == {4, 2}
    s = sc.get_prediction_summary()
    assert s["faces"] == bracket.num_faces and sum(s["class_counts"].values()) == s["faces"]


def test_ground_truth_availability(bracket, example, recognizer):
    from cad_gnn.inference.examples import verified_ground_truth
    from cad_gnn.viewer.scene import DisplayMode

    _, sc = _scene(bracket)
    modes = sc.available_modes()
    assert DisplayMode.GROUND_TRUTH not in modes and DisplayMode.ERROR not in modes
    with pytest.raises(ValueError):
        sc.set_display_mode(DisplayMode.ERROR)
    gt, note = verified_ground_truth("not_a_part", bracket.bundle)
    assert gt is None and "validation" in note
    cat, paths = example
    e = cat[0]
    res = infer_step(paths[e["key"]], recognizer)
    res.ground_truth, _ = verified_ground_truth(e["part_id"], res.bundle)
    assert res.ground_truth is not None
    _, sc = _scene(res)
    assert DisplayMode.ERROR in sc.available_modes()
    sc.set_display_mode(DisplayMode.ERROR)
    info = sc.select_face(0)
    assert "ground_truth" in info and "correct" in info
    res.bundle.node_features[0, 11] += 0.5   # break the correspondence explicitly
    gt2, note2 = verified_ground_truth(e["part_id"], res.bundle)
    assert gt2 is None and "correspondence" in note2


def test_repeated_mode_and_device_switching(bracket, recognizer):
    import torch

    from cad_gnn.viewer.scene import DisplayMode

    pl, sc = _scene(bracket)
    sc.view("front")
    cam = sc.camera_state()
    mesh_id = id(sc._full)
    for _ in range(3):
        for m in sc.available_modes():
            sc.set_display_mode(m)
    assert id(sc._full) == mesh_id                       # no re-tessellation
    assert np.allclose(sc.camera_state().position, cam.position)  # camera preserved
    sc.set_display_mode(DisplayMode.PREDICTION)
    ref = recognizer.predict(bracket.bundle)
    devices = ["cpu", "cuda", "cpu", "cuda", "cpu"] if torch.cuda.is_available() else ["cpu"]
    for d in devices:
        recognizer.to(d)
        out = recognizer.predict(bracket.bundle)
        assert np.array_equal(out.predicted, ref.predicted)
        assert np.allclose(out.probabilities, ref.probabilities, atol=1e-4)
    recognizer.to("cpu")


def test_offscreen_rendering(bracket):
    from cad_gnn.viewer.scene import DisplayMode

    pl, sc = _scene(bracket, (400, 300))
    imgs = {}
    for m in (DisplayMode.ORIGINAL, DisplayMode.PREDICTION, DisplayMode.CONFIDENCE,
              DisplayMode.GRAPH):
        sc.set_display_mode(m)
        imgs[m] = pl.screenshot(return_img=True)
    assert all(i.shape == (300, 400, 3) for i in imgs.values())
    assert all(i.std() > 5 for i in imgs.values())   # something was drawn
    assert not np.array_equal(imgs[DisplayMode.ORIGINAL], imgs[DisplayMode.PREDICTION])
    assert sc._actors["graph_nodes"].GetVisibility() or \
        sc._actors["graph_isolated"].GetVisibility()
    pl.close()


# ---------------------------------------------------------------- exports
def test_csv_and_json_exports(tmp_path, bracket, recognizer):
    from cad_gnn.inference import report

    c = report.write_csv(bracket, tmp_path / "r.csv")
    with open(c, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == bracket.num_faces
    for k in ["face_id", "predicted_class", "top_class_score", "surface_type",
              "face_area_mm2"] + [f"score_{n}" for n in SPEC_COLOURS]:
        assert k in rows[0]
    assert "ground_truth" not in rows[0]
    assert abs(sum(float(rows[0][f"score_{n}"]) for n in SPEC_COLOURS) - 1) < 1e-4
    j = report.write_json(bracket, tmp_path / "r.json", recognizer.manifest.model_label)
    data = json.loads(j.read_text(encoding="utf-8"))
    assert data["metadata"]["faces"] == bracket.num_faces
    assert any("uncalibrated" in n for n in data["metadata"]["notes"])
    assert len(data["faces"]) == bracket.num_faces


# ---------------------------------------------------------------- Qt application
def _qt_available() -> bool:
    return os.name == "nt" or bool(os.environ.get("DISPLAY"))


@pytest.mark.skipif(not _qt_available(), reason="no desktop session")
def test_application_launch_and_clean_shutdown(step_dir, recognizer, tmp_path):
    pytest.importorskip("PySide6")
    from cad_gnn.viewer.app import create_app
    from cad_gnn.viewer.main_window import MainWindow
    from cad_gnn.viewer.scene import DisplayMode

    app = create_app()
    win = MainWindow(device="cpu", isolate=True, recognizer=recognizer)
    win.resize(1366, 768)
    win.show()

    def wait(cond, timeout=120.0):
        t0 = time.time()
        while not cond():
            app.processEvents()
            time.sleep(0.02)
            assert time.time() - t0 < timeout, "timed out"

    rid_old = win.open_file(step_dir / "placed.stp")
    rid = win.open_file(step_dir / "bracket.step")      # newer request supersedes
    assert rid > rid_old
    wait(lambda: win.current is not None and win.current.predictions is not None)
    assert win.current.payload.name == "bracket.step"   # stale result never shown
    assert win.current.payload.info["process_id"] != os.getpid()  # isolated CAD worker
    assert DisplayMode.GROUND_TRUTH not in win.scene.available_modes()
    for m in win.scene.available_modes():
        win.set_mode(m)
    # Real click path: Qt mouse press/release on the VTK widget -> observers -> pick.
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest

    win.set_mode(DisplayMode.PREDICTION)
    vp = win.plotter.interactor
    dpr = vp.devicePixelRatioF()
    h_px = win.plotter.renderer.GetSize()[1]
    target = None
    for f in range(win.scene.num_faces):
        x, y = _display(win.scene, win.scene._anchor[f])
        if win.scene.pick(x, y) == f:
            target = (f, QPoint(int(round(x / dpr)), int(round((h_px - y) / dpr))))
            break
    assert target is not None
    QTest.mouseClick(vp, Qt.LeftButton, Qt.NoModifier, target[1])
    for _ in range(10):
        app.processEvents()
    assert win.scene.selected_face == target[0]
    assert win.lbl_sel.text() == f"Face: {target[0]}"
    win.select_face(0)
    assert win.lbl_sel.text() == "Face: 0"
    pix = win.grab_application()
    assert not pix.isNull() and pix.width() > 800
    assert win.export_report("csv", str(tmp_path / "a.csv"))
    assert win.export_viewport(True, str(tmp_path / "v.png"), scale=1)
    assert (tmp_path / "v.png").stat().st_size > 1000
    win.open_file(step_dir / "garbage.step")            # error path must not crash
    from PySide6.QtWidgets import QMessageBox

    orig = QMessageBox.warning
    QMessageBox.warning = staticmethod(lambda *a, **k: None)
    try:
        wait(lambda: not win.progress.isVisible())
    finally:
        QMessageBox.warning = orig
    assert win.current.payload.name == "bracket.step"
    win.close()
    app.processEvents()
    assert win.cad._pool is None
