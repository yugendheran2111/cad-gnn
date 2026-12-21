"""Stage 12: rule-based natural-language queries (parser, validation and viewer execution)."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

warnings.filterwarnings("ignore", category=FutureWarning)

from cad_gnn.queries import Intent, QueryParser, Range, normalize  # noqa: E402
from cad_gnn.utils.config import resolve_path  # noqa: E402

P = QueryParser(0.60, 0.90)
CUT = {"CutSide", "CutEnd"}
EXT = {"ExtrudeSide", "ExtrudeEnd"}
REV = {"RevolveSide", "RevolveEnd"}


def parse(t: str):
    return P.parse(t)


# ====================================================================== parser
@pytest.mark.parametrize("text,classes", [
    ("Show cut faces", CUT), ("Show all cuts", CUT), ("Show extruded cuts", CUT),
    ("Show CutSide", {"CutSide"}), ("show cut side faces", {"CutSide"}),
    ("Show CutEnd", {"CutEnd"}), ("Show additive extrusions", EXT),
    ("Show extrusion faces", EXT), ("Show extrusion side faces", {"ExtrudeSide"}),
    ("Show extrusion end faces", {"ExtrudeEnd"}), ("Show fillets", {"Fillet"}),
    ("Show rounded faces predicted as fillets", {"Fillet"}), ("Show chamfers", {"Chamfer"}),
    ("Show revolved faces", REV), ("Show revolve side faces", {"RevolveSide"}),
    ("Show revolve end faces", {"RevolveEnd"}),
    ("Show fillets and chamfers", {"Fillet", "Chamfer"}),
])
def test_operation_queries(text, classes):
    c = parse(text)
    assert c.intent == Intent.SHOW_FACES
    assert c.filter.classes == frozenset(classes)
    assert c.filter.surfaces is None


@pytest.mark.parametrize("text", ["SHOW FILLETS", "show fillet", "Show the fillets.",
                                  "please show all fillets", "display fillet faces",
                                  "  Show   Fillets!! "])
def test_synonyms_capitalisation_and_plurals(text):
    c = parse(text)
    assert c.intent == Intent.SHOW_FACES and c.filter.classes == frozenset({"Fillet"})


def test_hide_queries():
    for t, cls in (("Hide cut faces", CUT), ("Hide fillets", {"Fillet"})):
        c = parse(t)
        assert c.intent == Intent.HIDE_FACES and c.filter.classes == frozenset(cls)


@pytest.mark.parametrize("text,surfaces", [
    ("Show planar faces", {"plane"}), ("Show cylindrical faces", {"cylinder"}),
    ("Show conical faces", {"cone"}), ("Show spherical faces", {"sphere"}),
    ("Show toroidal faces", {"torus"}), ("Show B-spline faces", {"bspline", "bezier"}),
    ("Show planar and cylindrical faces", {"plane", "cylinder"}),
])
def test_geometric_surface_queries(text, surfaces):
    c = parse(text)
    assert c.intent == Intent.SHOW_FACES
    assert c.filter.surfaces == frozenset(surfaces)
    assert c.filter.classes is None and not c.filter.needs_predictions


def test_curved_means_every_non_planar_type():
    s = parse("Show curved faces").filter.surfaces
    assert "plane" not in s and {"cylinder", "cone", "torus", "bspline"} <= s


@pytest.mark.parametrize("text,lo,hi", [
    ("Show faces larger than 100 mm²", 100.0, None),
    ("Show faces larger than 100 mm2", 100.0, None),
    ("show faces bigger than 100 square mm", 100.0, None),
    ("Show faces smaller than 50 mm²", None, 50.0),
    ("show faces smaller than 2 cm^2", None, 200.0),
    ("show faces over 1.5 cm2", 150.0, None),
])
def test_area_units(text, lo, hi):
    a = parse(text).filter.area_mm2
    assert a is not None and a.lo == lo and a.hi == hi


def test_area_without_unit_is_rejected():
    c = parse("show faces larger than 100")
    assert c.intent == Intent.UNSUPPORTED and "unit" in c.reason


@pytest.mark.parametrize("text,lo,hi", [
    ("Show faces below 70% confidence", None, 0.70),
    ("Show predictions above 90%", 0.90, None),
    ("show faces with confidence below 0.5", None, 0.5),
    ("show faces with a score under 65 percent", None, 0.65),
    ("show faces with confidence at least 80 %", 0.80, None),
])
def test_percentage_parsing(text, lo, hi):
    s = parse(text).filter.score
    assert s is not None
    assert s.lo is None if lo is None else s.lo == pytest.approx(lo)
    assert s.hi is None if hi is None else s.hi == pytest.approx(hi)


def test_uncertain_and_high_confidence_defaults():
    u = parse("Show uncertain faces").filter.score
    assert u == Range(hi=0.60, hi_inclusive=False)
    h = parse("Show high confidence faces").filter.score
    assert h == Range(lo=0.90, lo_inclusive=True)
    assert QueryParser(0.5, 0.95).parse("show uncertain faces").filter.score.hi == 0.5


def test_neighbour_count_filter():
    n = parse("Show faces with more than 4 neighbours").filter.neighbours
    assert n.lo == 4 and not n.lo_inclusive
    assert parse("show faces with more than 4 neighbors").filter.neighbours.lo == 4
    assert parse("show faces with fewer than 3 neighbours").filter.neighbours.hi == 3


def test_combined_filters_are_and():
    c = parse("Show cylindrical cut faces").filter
    assert c.classes == frozenset(CUT) and c.surfaces == frozenset({"cylinder"})
    c = parse("Show planar extrusion faces").filter
    assert c.classes == frozenset(EXT) and c.surfaces == frozenset({"plane"})
    c = parse("Show fillets below 80% confidence").filter
    assert c.classes == frozenset({"Fillet"}) and c.score.hi == pytest.approx(0.8)


@pytest.mark.parametrize("text", ["Show planar faces or fillets", "show faces not planar",
                                  "show everything except fillets", "make it blue",
                                  "Show holes", "", "x" * 400,
                                  "show fillets larger than 10 mm2 and larger than 20 mm2",
                                  "show fillets with wings", "import os; os.remove('x')"])
def test_unsupported_and_ambiguous_queries(text):
    c = parse(text)
    assert c.intent == Intent.UNSUPPORTED and c.reason


@pytest.mark.parametrize("text,intent,face", [
    ("Select face 12", Intent.SELECT_FACE, 12), ("Highlight face 12", Intent.HIGHLIGHT_FACE, 12),
    ("Show details of face 12", Intent.FACE_DETAILS, 12),
    ("Show neighbours of face 12", Intent.NEIGHBOURS, 12),
    ("Show neighbors of face 12", Intent.NEIGHBOURS, 12),
    ("Show adjacent faces of face 12", Intent.NEIGHBOURS, 12),
    ("Show shared edges of face 12", Intent.SHARED_EDGES, 12),
    ("How many neighbours does face 12 have?", Intent.COUNT_NEIGHBOURS, 12),
    ("face #7", Intent.SELECT_FACE, 7),
])
def test_face_queries(text, intent, face):
    c = parse(text)
    assert c.intent == intent and c.face == face and not c.use_selected


def test_selected_face_reference():
    c = parse("Show neighbours of the selected face")
    assert c.intent == Intent.NEIGHBOURS and c.use_selected and c.face is None


@pytest.mark.parametrize("text,intent,target", [
    ("Show confidence map", Intent.SET_MODE, "confidence"),
    ("Show original CAD", Intent.SET_MODE, "original"),
    ("Show predictions", Intent.SET_MODE, "prediction"),
    ("Show ground truth", Intent.SET_MODE, "ground_truth"),
    ("Show errors", Intent.SET_MODE, "error"), ("Show graph", Intent.SET_MODE, "graph"),
    ("Show edges", Intent.EDGES, "on"), ("Hide edges", Intent.EDGES, "off"),
    ("Reset view", Intent.RESET_VIEW, None), ("Reset everything", Intent.RESET_ALL, None),
    ("Isometric view", Intent.VIEW, "isometric"), ("Front view", Intent.VIEW, "front"),
    ("Top view", Intent.VIEW, "top"), ("Fit model", Intent.FIT, None),
    ("Start rotation", Intent.ROTATION, "on"), ("Stop rotation", Intent.ROTATION, "off"),
    ("Clear selection", Intent.CLEAR_SELECTION, None),
    ("Show all faces", Intent.SHOW_ALL, None), ("Show everything", Intent.SHOW_ALL, None),
    ("Help", Intent.HELP, None),
])
def test_viewer_control_queries(text, intent, target):
    c = parse(text)
    assert c.intent == intent and c.target == target


@pytest.mark.parametrize("text,intent", [
    ("How many faces are there?", Intent.COUNT_FACES),
    ("How many cut faces are there?", Intent.COUNT_FACES),
    ("How many fillets are there?", Intent.COUNT_FACES),
    ("How many chamfer faces are there?", Intent.COUNT_FACES),
    ("What is the average prediction score?", Intent.AVERAGE_SCORE),
    ("Show the least confident face", Intent.EXTREME_FACE),
    ("Show the most confident face", Intent.EXTREME_FACE),
    ("Show the largest face", Intent.EXTREME_FACE),
    ("Show the smallest valid face", Intent.EXTREME_FACE),
    ("What is the total surface area?", Intent.TOTAL_AREA),
])
def test_statistics_queries(text, intent):
    assert parse(text).intent == intent


def test_normalisation():
    assert normalize("Show Neighbors of Face 12?") == "show neighbours of face 12"
    assert "mm2" in normalize("larger than 100 mm²")
    assert "%" in normalize("below 70%")


def test_parser_has_no_dynamic_execution():
    import inspect

    import cad_gnn.queries.engine as e
    import cad_gnn.queries.executor as x
    import cad_gnn.queries.parser as p

    for mod in (p, x, e):
        src = inspect.getsource(mod)
        assert "eval(" not in src and "exec(" not in src and "__import__" not in src


# ====================================================================== execution
MANIFEST = resolve_path("results/evaluation/deployment_manifest.json")
BRACKET = resolve_path("assets/cad_models/mounting_bracket.step")
needs_model = pytest.mark.skipif(not (MANIFEST.exists() and BRACKET.exists()),
                                 reason="deployment manifest or bracket STEP missing")


@pytest.fixture(scope="module")
def part():
    pv = pytest.importorskip("pyvista")
    from cad_gnn.inference.pipeline import infer_step
    from cad_gnn.inference.predictor import FeatureRecognizer
    from cad_gnn.queries import QueryEngine, ViewerController
    from cad_gnn.viewer.scene import CadScene

    res = infer_step(BRACKET, FeatureRecognizer(device="cpu"))
    pl = pv.Plotter(off_screen=True, window_size=(640, 480))
    sc = CadScene(pl)
    sc.load(res)
    ctl = ViewerController(sc)
    yield res, sc, ctl, QueryEngine(ctl, 0.60, 0.90)
    pl.close()


@needs_model
def test_query_to_viewer_execution(part):
    res, sc, ctl, eng = part
    eng.ask("Reset everything")
    pred = res.predictions
    cut = np.isin(pred.predicted, [pred.class_names.index(c) for c in CUT])
    r = eng.ask("Show cut faces")
    assert r.ok and r.count == int(cut.sum()) and r.faces == np.flatnonzero(cut).tolist()
    assert np.array_equal(sc.visible_face_mask(), cut)
    assert sc.mode.value == "prediction"
    assert f"{int(cut.sum())} faces predicted as cut" in r.message
    r = eng.ask("Show everything")
    assert sc.visible_face_mask().all() and r.count == res.num_faces


@needs_model
def test_geometry_queries_use_measured_attributes(part):
    from cad_gnn.inference.predictor import face_details
    from cad_gnn.queries import FaceFacts

    res, sc, ctl, eng = part
    eng.ask("Reset everything")
    det = [face_details(res.bundle, f) for f in range(res.num_faces)]
    cyl = [f for f, d in enumerate(det) if d["surface_type"] == "cylinder"]
    r = eng.ask("Show cylindrical faces")
    assert r.faces == cyl and r.message.startswith(f"Found {len(cyl)} cylindrical faces")
    area = np.array([d["area_mm2"] for d in det])
    r = eng.ask("Show faces larger than 100 mm²")
    assert r.faces == np.flatnonzero(area > 100).tolist()
    r = eng.ask("Show the largest face")
    assert r.faces == [int(np.argmax(area))]
    # geometry differs from operation: cylindrical cut faces = intersection
    facts = FaceFacts.from_result(res)
    cut_idx = [res.predictions.class_names.index(c) for c in CUT]
    expect = [f for f in cyl if facts.predicted[f] in cut_idx]
    assert eng.ask("Show cylindrical cut faces").faces == expect
    assert eng.ask("Show cylindrical faces").count != eng.ask("Show cut faces").count


@needs_model
def test_masked_area_measurements_are_excluded(part):
    from cad_gnn.queries import FaceFacts
    from cad_gnn.queries.executor import match_faces
    from cad_gnn.queries.model import FaceFilter

    res = part[0]
    facts = FaceFacts.from_result(res)
    facts.area_mm2[0] = np.nan
    keep, excl = match_faces(facts, FaceFilter(area_mm2=Range(lo=0.0)))
    assert not keep[0] and excl["area_masked"] == 1


@needs_model
def test_face_topology_queries(part):
    res, sc, ctl, eng = part
    eng.ask("Reset everything")
    f = int(np.argmax([len(n) for n in [sc.neighbours(i)[0] for i in range(res.num_faces)]]))
    nb, edges = sc.neighbours(f)
    r = eng.ask(f"Show neighbours of face {f}")
    assert r.ok and r.faces == nb and sc.selected_face == f and sc.highlight_neighbours
    assert f"Face {f} has {len(nb)} neighbouring faces" in r.message
    assert set(np.flatnonzero(sc.visible_face_mask())) == {f, *nb}
    r = eng.ask(f"How many neighbours does face {f} have?")
    assert r.count == len(nb)
    r = eng.ask(f"Show shared edges of face {f}")
    assert r.data["shared_edges"] == edges
    assert eng.ask("Show neighbours of the selected face").faces == nb
    r = eng.ask(f"Show details of face {f}")
    assert r.ok and str(len(nb)) in r.message


@needs_model
def test_invalid_ids_and_missing_selection(part):
    res, sc, ctl, eng = part
    eng.ask("Clear selection")
    r = eng.ask(f"Select face {res.num_faces}")
    assert not r.ok and "does not exist" in r.message and sc.selected_face is None
    r = eng.ask("Show neighbours of the selected face")
    assert not r.ok and "No face is selected" in r.message


@needs_model
def test_empty_results_leave_view_unchanged(part):
    res, sc, ctl, eng = part
    eng.ask("Reset everything")
    counts = res.predictions.class_counts()
    absent = [c for c, n in counts.items() if n == 0]
    if not absent:
        pytest.skip("every class predicted")
    before = sc.visible_face_mask().copy()
    r = eng.ask(f"Show {absent[0]}")
    assert r.ok and r.count == 0 and "No faces" in r.message
    assert np.array_equal(sc.visible_face_mask(), before)


@needs_model
def test_counts_distinguish_faces_from_features(part):
    res, sc, ctl, eng = part
    r = eng.ask("How many fillets are there?")
    assert r.count == res.predictions.class_counts()["Fillet"]
    assert "not physical features" in r.message
    r = eng.ask("How many holes are there?")
    assert "not a hole count" in r.message
    assert eng.ask("How many faces are there?").count == res.num_faces


@needs_model
def test_confidence_and_statistics(part):
    res, sc, ctl, eng = part
    s = res.predictions.top_score
    r = eng.ask("Show faces below 70% confidence")
    assert r.count == int((s < 0.70).sum()) and "uncalibrated" in r.message
    assert eng.ask("Show uncertain faces").count == int((s < 0.60).sum())
    assert eng.ask("Show high confidence faces").count == int((s >= 0.90).sum())
    r = eng.ask("What is the average prediction score?")
    assert r.data["mean"] == pytest.approx(float(s.mean()))
    assert eng.ask("Show the least confident face").faces == [int(np.argmin(s))]
    assert eng.ask("Show the most confident face").faces == [int(np.argmax(s))]
    from cad_gnn.inference.predictor import face_details

    total = sum(face_details(res.bundle, f)["area_mm2"] for f in range(res.num_faces))
    assert eng.ask("What is the total surface area?").data["total_area_mm2"] == \
        pytest.approx(total)


@needs_model
def test_ground_truth_unavailable_keeps_mode(part):
    res, sc, ctl, eng = part
    eng.ask("Show predictions")
    for q in ("Show ground truth", "Show errors"):
        r = eng.ask(q)
        assert not r.ok and "unavailable" in r.message
        assert sc.mode.value == "prediction"


@needs_model
def test_repeated_filters_and_resets(part):
    res, sc, ctl, eng = part
    for _ in range(3):
        eng.ask("Show fillets")
        eng.ask("Hide fillets")
        assert not sc.visible_face_mask().any()
        eng.ask("Show everything")
        assert sc.visible_face_mask().all()
    eng.ask("Show cut faces")
    eng.ask(f"Select face {eng.ask('Show cut faces').faces[0]}")
    eng.ask("Top view")
    eng.ask("Start rotation")
    assert ctl.rotating
    r = eng.ask("Reset everything")
    assert r.ok and sc.visible_face_mask().all() and sc.selected_face is None
    assert not ctl.rotating and sc.mode.value == "prediction"


def test_missing_model_or_predictions():
    from cad_gnn.queries import QueryEngine, ViewerController

    class FakeScene:
        result = None
        selected_face = None

    eng = QueryEngine(ViewerController(FakeScene()), 0.6, 0.9)
    r = eng.ask("Show fillets")
    assert not r.ok and "No CAD model is loaded" in r.message
    assert eng.ask("help").ok
    # loaded geometry without predictions
    pv = pytest.importorskip("pyvista")
    if not BRACKET.exists():
        pytest.skip("bracket STEP missing")
    from cad_gnn.features.bundle import FeatureBundle
    from cad_gnn.inference.cad_processing import process_step
    from cad_gnn.inference.pipeline import PartResult
    from cad_gnn.viewer.scene import CadScene

    p = process_step(BRACKET)
    res = PartResult(p, FeatureBundle.from_bytes(p.bundle_bytes))
    pl = pv.Plotter(off_screen=True, window_size=(320, 240))
    sc = CadScene(pl)
    sc.load(res)
    eng = QueryEngine(ViewerController(sc), 0.6, 0.9)
    r = eng.ask("Show fillets")
    assert not r.ok and "run AI inference" in r.message
    assert eng.ask("Show planar faces").ok          # geometry works without the model
    assert not eng.ask("Show confidence map").ok
    assert "Show planar faces" in eng.suggestions()
    pl.close()
