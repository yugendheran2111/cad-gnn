"""Synthetic-geometry tests for Stage 04 face/shared-edge feature extraction."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse, BRepAlgoAPI_Splitter
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_Transform
from OCP.BRepFilletAPI import BRepFilletAPI_MakeChamfer, BRepFilletAPI_MakeFillet
from OCP.BRepPrimAPI import (
    BRepPrimAPI_MakeBox,
    BRepPrimAPI_MakeCylinder,
    BRepPrimAPI_MakeSphere,
)
from OCP.gp import gp_Ax1, gp_Ax2, gp_Dir, gp_Pln, gp_Pnt, gp_Trsf, gp_Vec
from OCP.TopAbs import TopAbs_EDGE
from OCP.TopExp import TopExp_Explorer
from OCP.TopoDS import TopoDS, TopoDS_Shape
from OCP.TopTools import TopTools_ListOfShape

from cad_gnn.cad.topology import extract_topology
from cad_gnn.features.bundle import FeatureBundle
from cad_gnn.features.extract import classify_convexity, extract_features
from cad_gnn.features.schema import (
    ANGLE_TOL_RAD,
    CONVEXITY,
    CURVE_TYPES,
    PRESETS,
    SCHEMA,
    SURFACE_TYPES,
)
from cad_gnn.features.store import FeatureStore, SchemaMismatchError

N = {f.name: i for i, f in enumerate(SCHEMA.node)}
E = {f.name: i for i, f in enumerate(SCHEMA.edge)}
DN = {k: i for i, k in enumerate(SCHEMA.node_diagnostics)}
DE = {k: i for i, k in enumerate(SCHEMA.edge_diagnostics)}
TOL = 1e-6


# ----------------------------------------------------------------------------- builders
def box(s: float = 2.0) -> TopoDS_Shape:
    return BRepPrimAPI_MakeBox(s, s, s).Shape()


def cylinder(r: float = 1.0, h: float = 2.0) -> TopoDS_Shape:
    return BRepPrimAPI_MakeCylinder(r, h).Shape()


def block_with_hole(r: float = 1.0) -> TopoDS_Shape:
    block = BRepPrimAPI_MakeBox(4.0, 4.0, 1.0).Shape()
    tool = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(2, 2, -1), gp_Dir(0, 0, 1)), r, 3.0).Shape()
    return BRepAlgoAPI_Cut(block, tool).Shape()


def _first_edge(shape: TopoDS_Shape):  # noqa: ANN202
    return TopoDS.Edge_s(TopExp_Explorer(shape, TopAbs_EDGE).Current())


def filleted_block(r: float = 0.5) -> TopoDS_Shape:
    b = box()
    mk = BRepFilletAPI_MakeFillet(b)
    mk.Add(r, _first_edge(b))
    return mk.Shape()


def chamfered_block(d: float = 0.5) -> TopoDS_Shape:
    b = box()
    mk = BRepFilletAPI_MakeChamfer(b)
    mk.Add(d, _first_edge(b))
    return mk.Shape()


def l_block() -> TopoDS_Shape:
    """L-shaped solid: one concave (re-entrant) straight edge."""
    a = BRepPrimAPI_MakeBox(4.0, 2.0, 1.0).Shape()
    b = BRepPrimAPI_MakeBox(gp_Pnt(0, 0, 1), 1.0, 2.0, 2.0).Shape()
    return BRepAlgoAPI_Fuse(a, b).Shape()


def box_with_void() -> TopoDS_Shape:
    outer = BRepPrimAPI_MakeBox(4.0, 4.0, 4.0).Shape()
    inner = BRepPrimAPI_MakeBox(gp_Pnt(1, 1, 1), 2.0, 2.0, 2.0).Shape()
    return BRepAlgoAPI_Cut(outer, inner).Shape()


def two_boxes() -> TopoDS_Shape:
    from OCP.BRep import BRep_Builder
    from OCP.TopoDS import TopoDS_Compound

    comp = TopoDS_Compound()
    bld = BRep_Builder()
    bld.MakeCompound(comp)
    bld.Add(comp, box())
    bld.Add(comp, BRepPrimAPI_MakeBox(gp_Pnt(5, 0, 0), 1.0, 1.0, 1.0).Shape())
    return comp


def split_cylinder_face() -> TopoDS_Shape:
    """Two half-cylinder faces sharing two distinct straight edges (parallel edges)."""
    lateral = next(f for f in extract_topology(cylinder()).faces
                   if extract_topology(f).num_edges == 3)
    tool = BRepBuilderAPI_MakeFace(gp_Pln(gp_Pnt(0, 0, 0), gp_Dir(0, 1, 0)),
                                   -3.0, 3.0, -1.0, 4.0).Face()
    sp = BRepAlgoAPI_Splitter()
    args, tools = TopTools_ListOfShape(), TopTools_ListOfShape()
    args.Append(lateral)
    tools.Append(tool)
    sp.SetArguments(args)
    sp.SetTools(tools)
    sp.Build()
    return sp.Shape()


def transformed(shape: TopoDS_Shape, trsf: gp_Trsf) -> TopoDS_Shape:
    return BRepBuilderAPI_Transform(shape, trsf, True).Shape()


def feats(shape: TopoDS_Shape) -> FeatureBundle:
    b = extract_features(extract_topology(shape, "synthetic"))
    assert b.validate() == []
    return b


def surface_of(b: FeatureBundle, i: int) -> str:
    return SURFACE_TYPES[int(np.argmax(b.node_features[i, :len(SURFACE_TYPES)]))]


def curve_of(b: FeatureBundle, j: int) -> str:
    return CURVE_TYPES[int(np.argmax(b.edge_features[j, :len(CURVE_TYPES)]))]


def convexity_of(b: FeatureBundle, j: int) -> str:
    return CONVEXITY[int(np.argmax(b.edge_features[j, E["convexity_convex"]:
                                                   E["convexity_convex"] + len(CONVEXITY)]))]


def theta(b: FeatureBundle, j: int) -> float:
    return float(b.edge_diagnostics[j, DE["theta_mean_rad"]])


ALL_SHAPES = {"box": box, "cylinder": cylinder, "sphere": lambda: BRepPrimAPI_MakeSphere(2.0)
              .Shape(), "hole": block_with_hole, "fillet": filleted_block,
              "chamfer": chamfered_block, "l_block": l_block, "void": box_with_void,
              "compound": two_boxes, "split": split_cylinder_face}


# ----------------------------------------------------------------------------- schema
def test_schema_columns_groups_and_categories() -> None:
    names = SCHEMA.node_names + SCHEMA.edge_names
    assert len(SCHEMA.node_names) == len(set(SCHEMA.node_names)) == SCHEMA.node_dim
    assert len(SCHEMA.edge_names) == len(set(SCHEMA.edge_names)) == SCHEMA.edge_dim
    group_names = {g.name for g in SCHEMA.groups}
    assert {f.group for f in SCHEMA.node + SCHEMA.edge} == group_names
    for g in SCHEMA.groups:
        cols = SCHEMA.columns(g.entity, [g.name])
        assert cols and cols == sorted(cols)
    assert SURFACE_TYPES[-1] == CURVE_TYPES[-1] == "other"
    assert len(SURFACE_TYPES) == 11 and len(CURVE_TYPES) == 9
    forbidden = ("label", "color", "colour", "face_id", "edge_id", "file", "segment")
    assert not [n for n in names if any(w in n for w in forbidden)]
    # strict face-only preset has no topology-derived or edge columns
    node_cols, edge_cols = SCHEMA.preset("face_only")
    assert not edge_cols
    assert all(SCHEMA.node[i].group != "face_topology" for i in node_cols)
    assert set(PRESETS["invariant"]) <= group_names
    assert SCHEMA.fingerprint() == SCHEMA.fingerprint() and len(SCHEMA.fingerprint()) == 16
    with pytest.raises(KeyError):
        SCHEMA.columns("face", ["nope"])


def test_classify_convexity_rules() -> None:
    assert classify_convexity([]) == "unknown"
    assert classify_convexity([0.0, ANGLE_TOL_RAD * 0.5]) == "smooth"
    assert classify_convexity([0.5, 0.6]) == "convex"
    assert classify_convexity([-0.5, -0.4, 0.0]) == "concave"
    assert classify_convexity([0.5, -0.5]) == "unknown"


# ----------------------------------------------------------------------------- box
def test_box_areas_normals_right_angles() -> None:
    s = 2.0
    b = feats(box(s))
    L = s * math.sqrt(3)
    assert b.num_faces == 6 and b.num_edges == 12
    assert all(surface_of(b, i) == "plane" for i in range(6))
    np.testing.assert_allclose(b.node_diagnostics[:, DN["area_mm2"]], s * s, rtol=1e-9)
    np.testing.assert_allclose(b.node_features[:, N["area_fraction"]], 1 / 6, rtol=1e-6)
    np.testing.assert_allclose(b.node_features[:, N["area_over_diag2"]], s * s / L**2,
                               rtol=1e-6)
    normals = b.node_features[:, [N["normal_x"], N["normal_y"], N["normal_z"]]]
    cents = b.node_features[:, [N["centroid_x"], N["centroid_y"], N["centroid_z"]]]
    np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1, atol=1e-6)
    # outward: the normal points from the box centre towards the face centroid
    np.testing.assert_allclose(normals, cents / np.linalg.norm(cents, axis=1)[:, None],
                               atol=1e-6)
    assert sorted(map(tuple, np.abs(normals).round().astype(int))) == sorted(
        [(1, 0, 0)] * 2 + [(0, 1, 0)] * 2 + [(0, 0, 1)] * 2)
    np.testing.assert_allclose(b.node_features[:, [N["curv_min_scaled"],
                                                   N["curv_max_scaled"]]], 0, atol=TOL)
    assert all(curve_of(b, j) == "line" and convexity_of(b, j) == "convex"
               for j in range(12))
    np.testing.assert_allclose([theta(b, j) for j in range(12)], math.pi / 2, atol=1e-9)
    np.testing.assert_allclose(b.edge_features[:, E["sin_angle"]], 1, atol=TOL)
    np.testing.assert_allclose(b.edge_features[:, E["cos_angle"]], 0, atol=TOL)
    np.testing.assert_allclose(b.edge_features[:, E["length_over_diag"]], s / L, rtol=1e-6)
    np.testing.assert_allclose(b.node_diagnostics[:, DN["num_neighbors"]], 4)
    assert b.edge_features[:, E["tangent"]].sum() == 0
    assert b.node_valid.all() and b.edge_valid.all()


# ----------------------------------------------------------------------------- curved
def test_cylinder_seam_excluded_curvature_and_circles() -> None:
    r, h = 1.0, 2.0
    b = feats(cylinder(r, h))
    L = math.sqrt((2 * r) ** 2 * 2 + h**2)
    types = [surface_of(b, i) for i in range(3)]
    assert sorted(types) == ["cylinder", "plane", "plane"]
    lat = types.index("cylinder")
    assert b.node_diagnostics[lat, DN["area_mm2"]] == pytest.approx(2 * math.pi * r * h, 1e-6)
    assert b.node_diagnostics[lat, DN["k_max_per_mm"]] == pytest.approx(1 / r, 1e-6)
    assert b.node_diagnostics[lat, DN["k_min_per_mm"]] == pytest.approx(0, abs=1e-9)
    assert b.node_features[lat, N["curv_max_scaled"]] == pytest.approx(math.asinh(L / r), 1e-5)
    assert b.node_diagnostics[lat, DN["num_seam_edges"]] == 1
    assert b.metadata["num_seam_edges"] == 1
    assert b.num_edges == 2  # seam is not a graph edge
    for j in range(2):
        assert curve_of(b, j) == "circle" and convexity_of(b, j) == "convex"
        assert theta(b, j) == pytest.approx(math.pi / 2, abs=1e-6)
        assert b.edge_features[j, E["closed_loop"]] == 1
        assert b.edge_diagnostics[j, DE["length_mm"]] == pytest.approx(2 * math.pi * r, 1e-6)


def test_sphere_isolated_face_no_shared_edges() -> None:
    R = 2.0
    b = feats(BRepPrimAPI_MakeSphere(R).Shape())
    assert b.num_faces == 1 and b.num_edges == 0
    assert b.edge_features.shape == (0, SCHEMA.edge_dim) and b.edge_faces.shape == (0, 2)
    assert surface_of(b, 0) == "sphere"
    assert b.node_diagnostics[0, DN["area_mm2"]] == pytest.approx(4 * math.pi * R**2, 1e-6)
    np.testing.assert_allclose(b.node_diagnostics[0, [DN["k_min_per_mm"],
                                                      DN["k_max_per_mm"]]], 1 / R, rtol=1e-6)
    assert b.node_features[0, N["normal_valid"]] == 1
    assert b.node_features[0, N["area_fraction"]] == pytest.approx(1.0)
    assert b.metadata["isolated_faces"] == 1 and b.metadata["num_degenerate_edges"] == 2


def test_through_hole_concave_wall_inner_loops() -> None:
    r = 1.0
    b = feats(block_with_hole(r))
    hole = [i for i in range(b.num_faces) if surface_of(b, i) == "cylinder"]
    assert len(hole) == 1
    h = hole[0]
    assert b.node_diagnostics[h, DN["k_min_per_mm"]] == pytest.approx(-1 / r, 1e-6)
    assert b.node_diagnostics[h, DN["k_max_per_mm"]] == pytest.approx(0, abs=1e-9)
    loops = b.node_diagnostics[:, DN["num_inner_loops"]]
    assert sorted(loops.tolist()) == [0] * 5 + [1, 1]  # top/bottom planes have the hole loop
    # every hole-normal points towards the hole axis (away from the material)
    p = b.node_diagnostics[h, [DN["point_x_mm"], DN["point_y_mm"]]]
    n = b.node_features[h, [N["normal_x"], N["normal_y"]]]
    assert float(np.dot(np.array([2.0, 2.0]) - p, n)) > 0
    rim = [j for j in range(b.num_edges) if h in b.edge_faces[j]]
    assert len(rim) == 2
    for j in rim:
        assert curve_of(b, j) == "circle" and convexity_of(b, j) == "convex"
        assert b.edge_diagnostics[j, DE["length_mm"]] == pytest.approx(2 * math.pi * r, 1e-6)


def test_concave_edge_l_block() -> None:
    b = feats(l_block())
    conv = [convexity_of(b, j) for j in range(b.num_edges)]
    assert conv.count("concave") == 1
    j = conv.index("concave")
    assert theta(b, j) == pytest.approx(-math.pi / 2, abs=1e-9)
    assert b.edge_features[j, E["sin_angle"]] == pytest.approx(-1, abs=TOL)
    # the fuse keeps coplanar side faces split: those joins must be smooth (theta = 0)
    for k, c in enumerate(conv):
        assert c in ("convex", "concave", "smooth")
        if c == "smooth":
            assert theta(b, k) == pytest.approx(0, abs=1e-9)


def test_inner_shell_void_orientation() -> None:
    b = feats(box_with_void())
    assert b.metadata["num_shells"] == 2
    cents = b.node_diagnostics[:, [DN["centroid_x_mm"], DN["centroid_y_mm"],
                                   DN["centroid_z_mm"]]]
    normals = b.node_features[:, [N["normal_x"], N["normal_y"], N["normal_z"]]]
    out = (cents - 2.0) * normals  # centre of outer box and of void is (2, 2, 2)
    dots = out.sum(axis=1)
    void_faces = np.abs(cents - 2.0).max(axis=1) < 1.5
    assert void_faces.sum() == 6
    assert np.all(dots[~void_faces] > 0)   # outer faces point outward
    assert np.all(dots[void_faces] < 0)    # void faces point into the void
    conv = np.array([convexity_of(b, j) for j in range(b.num_edges)])
    void_edges = np.array([void_faces[a] for a, _ in b.edge_faces])
    assert set(conv[void_edges]) == {"concave"} and set(conv[~void_edges]) == {"convex"}


def test_fillet_tangency_and_convex_fillet_surface() -> None:
    r = 0.5
    b = feats(filleted_block(r))
    fillet = [i for i in range(b.num_faces) if surface_of(b, i) == "cylinder"]
    assert len(fillet) == 1
    f = fillet[0]
    assert b.node_diagnostics[f, DN["k_max_per_mm"]] == pytest.approx(1 / r, 1e-6)
    assert b.node_diagnostics[f, DN["area_mm2"]] == pytest.approx(math.pi / 2 * r * 2.0, 1e-6)
    trans = [j for j in range(b.num_edges) if f in b.edge_faces[j]
             and curve_of(b, j) == "line"]
    assert len(trans) == 2
    for j in trans:
        assert convexity_of(b, j) == "smooth"
        assert b.edge_features[j, E["tangent"]] == 1
        assert abs(theta(b, j)) < 1e-6
        assert b.edge_features[j, E["cos_angle"]] == pytest.approx(1, abs=TOL)
    other = [j for j in range(b.num_edges) if j not in trans]
    assert all(convexity_of(b, j) == "convex" for j in other)


def test_chamfer_45_degree_edges() -> None:
    d = 0.5
    b = feats(chamfered_block(d))
    areas = b.node_diagnostics[:, DN["area_mm2"]]
    ch = int(np.argmin(np.abs(areas - d * math.sqrt(2) * 2.0)))
    assert surface_of(b, ch) == "plane"
    assert areas[ch] == pytest.approx(d * math.sqrt(2) * 2.0, 1e-6)
    long_edges = [j for j in range(b.num_edges) if ch in b.edge_faces[j]
                  and b.edge_diagnostics[j, DE["length_mm"]] == pytest.approx(2.0)]
    assert len(long_edges) == 2
    for j in long_edges:
        assert convexity_of(b, j) == "convex"
        assert theta(b, j) == pytest.approx(math.pi / 4, abs=1e-9)


def test_compound_two_solids_no_cross_edges() -> None:
    b = feats(two_boxes())
    assert b.num_faces == 12 and b.num_edges == 24
    assert b.metadata["num_solids"] == 2
    a = b.edge_faces
    assert np.all((a < 6).all(axis=1) | (a >= 6).all(axis=1))
    assert b.metadata["length_scale_mm"] == pytest.approx(math.sqrt(6**2 + 2**2 + 2**2))


def test_open_single_face() -> None:
    face = BRepBuilderAPI_MakeFace(gp_Pln(), 0.0, 1.0, 0.0, 1.0).Face()
    b = feats(face)
    assert b.num_faces == 1 and b.num_edges == 0
    assert b.metadata["num_boundary_edges"] == 4
    assert b.node_features[0, N["normal_valid"]] == 1


def test_parallel_shared_edges_preserved() -> None:
    b = feats(split_cylinder_face())
    assert b.num_faces == 2 and b.num_edges == 2
    assert b.edge_faces.tolist() == [[0, 1], [0, 1]]
    assert len(set(b.edge_ids.tolist())) == 2
    np.testing.assert_allclose(b.edge_features[:, E["log_parallel_edges"]], math.log(2))
    assert all(convexity_of(b, j) == "smooth" for j in range(2))
    assert b.metadata["multi_edge_face_pairs"] == 1


# ----------------------------------------------------------------------------- invariances
@pytest.mark.parametrize("name", ["box", "hole", "fillet", "chamfer", "l_block", "void"])
def test_edge_orientation_consistency(name: str) -> None:
    b = feats(ALL_SHAPES[name]())
    assert b.metadata["edges_orientation_not_opposite"] == 0
    np.testing.assert_array_equal(b.edge_diagnostics[:, DE["orientation_opposite"]], 1)
    assert np.nanmax(b.edge_diagnostics[:, DE["max_ref_discrepancy_rad"]]) < 1e-9


@pytest.mark.parametrize("name", ["hole", "fillet", "chamfer", "void"])
def test_translation_and_uniform_scale_invariance(name: str) -> None:
    shape = ALL_SHAPES[name]()
    ref = feats(shape)
    t = gp_Trsf()
    t.SetTranslation(gp_Vec(13.0, -7.5, 4.25))
    s = gp_Trsf()
    s.SetScale(gp_Pnt(1.0, 2.0, 3.0), 3.7)
    for trsf in (t, s):
        b = feats(transformed(shape, trsf))
        np.testing.assert_array_equal(b.edge_ids, ref.edge_ids)
        np.testing.assert_array_equal(b.edge_faces, ref.edge_faces)
        np.testing.assert_allclose(b.node_features, ref.node_features, atol=2e-5)
        np.testing.assert_allclose(b.edge_features, ref.edge_features, atol=2e-5)
    scaled = feats(transformed(shape, s))
    np.testing.assert_allclose(scaled.node_diagnostics[:, DN["area_mm2"]],
                               ref.node_diagnostics[:, DN["area_mm2"]] * 3.7**2, rtol=1e-6)


def test_rotation_behaviour_by_group() -> None:
    shape = filleted_block()
    ref = feats(shape)
    rot = gp_Trsf()
    axis = np.array([1.0, 2.0, 0.5]) / np.linalg.norm([1.0, 2.0, 0.5])
    ang = 0.7
    rot.SetRotation(gp_Ax1(gp_Pnt(0.3, -0.2, 0.1), gp_Dir(*axis)), ang)
    b = feats(transformed(shape, rot))
    # similarity-invariant + topological groups: unchanged
    for g in ("surface_type", "face_area", "face_topology"):
        c = SCHEMA.columns("face", [g])
        np.testing.assert_allclose(b.node_features[:, c], ref.node_features[:, c], atol=2e-5)
    for g in ("curve_type", "edge_dihedral", "edge_topology"):
        c = SCHEMA.columns("edge", [g])
        np.testing.assert_allclose(b.edge_features[:, c], ref.edge_features[:, c], atol=2e-5)
    # raw curvature is invariant; the bbox diagonal L (and so face_scale) is not
    np.testing.assert_allclose(b.node_diagnostics[:, DN["k_max_per_mm"]],
                               ref.node_diagnostics[:, DN["k_max_per_mm"]], atol=1e-9)
    assert b.metadata["length_scale_mm"] != pytest.approx(ref.metadata["length_scale_mm"])
    # global normals rotate with the part (equivariant, not invariant)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    R = np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K
    cols = [N["normal_x"], N["normal_y"], N["normal_z"]]
    np.testing.assert_allclose(b.node_features[:, cols], ref.node_features[:, cols] @ R.T,
                               atol=2e-5)


# ----------------------------------------------------------------------------- integrity
@pytest.mark.parametrize("name", sorted(ALL_SHAPES))
def test_finite_float32_masks_and_determinism(name: str) -> None:
    shape = ALL_SHAPES[name]()
    b1, b2 = feats(shape), feats(shape)
    for arr in ("node_features", "edge_features"):
        a = getattr(b1, arr)
        assert a.dtype == np.float32 and np.isfinite(a).all()
    assert b1.node_features.shape[1] == SCHEMA.node_dim
    assert b1.edge_features.shape[1] == SCHEMA.edge_dim
    for arr in ("node_features", "node_valid", "edge_features", "edge_valid", "edge_ids",
                "edge_faces"):
        np.testing.assert_array_equal(getattr(b1, arr), getattr(b2, arr))
    rt = FeatureBundle.from_bytes(b1.to_bytes())
    assert rt.validate() == []
    np.testing.assert_array_equal(rt.node_features, b1.node_features)
    np.testing.assert_array_equal(rt.edge_diagnostics, b1.edge_diagnostics)
    assert rt.metadata["num_shared_edges"] == b1.num_edges
    # shared edges are exactly the Stage 03 manifold edges, in canonical order
    topo = extract_topology(shape)
    expected = [e for e, k in enumerate(topo.edge_kind) if k == "manifold"]
    assert b1.edge_ids.tolist() == expected
    assert b1.edge_faces.tolist() == [topo.edge_faces[e] for e in expected]


def test_feature_store_roundtrip_and_schema_guard(tmp_path: Path) -> None:
    path = tmp_path / "f.sqlite"
    store = FeatureStore(path)
    b = feats(block_with_hole())
    store.put({"part_id": "p1", "status": "ok"}, b.to_bytes())
    store.put({"part_id": "p2", "status": "exception"}, None)
    store.commit()
    assert store.part_ids("ok") == {"p1"} and store.part_ids() == {"p1", "p2"}
    got = store.get("p1")
    assert got is not None and got.validate() == []
    assert [x.part_id for x in store.iter_bundles()] == ["synthetic"]
    store.close()
    import sqlite3

    con = sqlite3.connect(path)
    con.execute("UPDATE meta SET value = 'deadbeef' WHERE key = 'schema_fingerprint'")
    con.commit()
    con.close()
    with pytest.raises(SchemaMismatchError):
        FeatureStore(path)


def test_thin_annulus_boundary_offset_sample() -> None:
    """A 0.05 mm-wide planar ring is missed by the UV grids; the boundary-offset stage finds it."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeWire
    from OCP.gp import gp_Circ

    def wire(r: float):  # noqa: ANN202
        circ = gp_Circ(gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1)), r)
        return BRepBuilderAPI_MakeWire(BRepBuilderAPI_MakeEdge(circ).Edge()).Wire()

    mk = BRepBuilderAPI_MakeFace(wire(10.0))
    inner = wire(9.95)
    inner.Reverse()
    mk.Add(inner)
    b = feats(mk.Face())
    dn = b.node_diagnostics[0]
    assert dn[DN["area_mm2"]] == pytest.approx(math.pi * (10.0**2 - 9.95**2), rel=1e-6)
    assert dn[DN["sample_method"]] == 3 and b.node_features[0, N["normal_valid"]] == 1
    assert abs(b.node_features[0, N["normal_z"]]) == pytest.approx(1.0)
    r = math.hypot(dn[DN["point_x_mm"]], dn[DN["point_y_mm"]])
    assert 9.95 < r < 10.0  # the sample lies on the ring itself


# ----------------------------------------------------------------------------- v1.1.0 spread
@pytest.mark.parametrize(("deg", "expected"), [
    ([179.0, -179.0], 2.0),                    # wraparound: shortest covering arc
    ([-179.0, 179.0, 180.0], 2.0),             # order-independent, includes +/-180
    ([10.0, 40.0], 30.0),                      # ordinary angles
    ([25.0, 25.0, 25.0], 0.0),                 # identical samples
    ([42.0], 0.0),                             # single sample
    ([170.0, -170.0, 180.0, -175.0, 175.0], 20.0),  # multiple samples across the wrap
    ([-90.0, -30.0, 0.0, 45.0, 90.0], 180.0),  # multiple ordinary samples
    ([0.0, 120.0, 240.0], 240.0),              # spread above 180 deg stays correct
])
def test_circular_spread(deg: list[float], expected: float) -> None:
    from cad_gnn.features.extract import circular_spread

    rad = np.radians(deg)
    assert math.degrees(circular_spread(rad)) == pytest.approx(expected, abs=1e-9)
    # invariant to a common rotation and to adding full turns
    assert math.degrees(circular_spread(rad + 2.5)) == pytest.approx(expected, abs=1e-9)
    assert math.degrees(circular_spread(rad + 4 * math.pi)) == pytest.approx(expected, abs=1e-9)


def test_schema_v110_angle_variation_and_directionality() -> None:
    spec = SCHEMA.edge[E["angle_variation"]]
    assert SCHEMA.version == "1.1.0" and "circular" in spec.transform
    assert "theta_spread_rad" in SCHEMA.edge_diagnostics
    assert not any(f.directional for f in SCHEMA.edge)  # theta is reference-independent
    b = feats(filleted_block())
    np.testing.assert_allclose(b.edge_features[:, E["angle_variation"]] * math.pi,
                               b.edge_diagnostics[:, DE["theta_spread_rad"]], atol=1e-6)
