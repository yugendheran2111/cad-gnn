"""Synthetic-geometry tests for STEP import, topology extraction and validation."""

from __future__ import annotations

import math
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from OCP.BRepAlgoAPI import BRepAlgoAPI_BuilderAlgo, BRepAlgoAPI_Cut
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
from OCP.BRepPrimAPI import (
    BRepPrimAPI_MakeBox,
    BRepPrimAPI_MakeCylinder,
    BRepPrimAPI_MakeSphere,
)
from OCP.gp import gp_Ax2, gp_Dir, gp_Pln, gp_Pnt
from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer
from OCP.TopoDS import TopoDS_Compound, TopoDS_Shape
from OCP.TopTools import TopTools_ListOfShape

from cad_gnn.cad.step_io import color_order_from_colors, encode_face_index
from cad_gnn.cad.step_reader import StepReadError, read_step
from cad_gnn.cad.topology import BRepTopology, extract_topology
from cad_gnn.cad.topology_checks import validate_topology


# ----------------------------------------------------------------------------- builders
def box(x: float = 0, y: float = 0, z: float = 0, s: float = 1.0) -> TopoDS_Shape:
    return BRepPrimAPI_MakeBox(gp_Pnt(x, y, z), s, s, s).Shape()


def cylinder(angle: float = 2 * math.pi) -> TopoDS_Shape:
    return BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1)), 1.0, 2.0,
                                    angle).Shape()


def compound(*shapes: TopoDS_Shape) -> TopoDS_Compound:
    from OCP.BRep import BRep_Builder

    comp = TopoDS_Compound()
    b = BRep_Builder()
    b.MakeCompound(comp)
    for s in shapes:
        b.Add(comp, s)
    return comp


def block_with_hole() -> TopoDS_Shape:
    block = BRepPrimAPI_MakeBox(4.0, 4.0, 1.0).Shape()
    tool = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(2, 2, -1), gp_Dir(0, 0, 1)), 1.0, 3.0).Shape()
    return BRepAlgoAPI_Cut(block, tool).Shape()


def write_step(shape: TopoDS_Shape, path: Path) -> Path:
    w = STEPControl_Writer()
    w.Transfer(shape, STEPControl_AsIs)
    assert int(w.Write(str(path))) == 1  # IFSelect_RetDone
    return path


def topo_of(shape: TopoDS_Shape) -> BRepTopology:
    return extract_topology(shape, part_id="synthetic")


# ----------------------------------------------------------------------------- box
def test_box_topology() -> None:
    t = topo_of(box())
    assert (t.num_faces, t.num_edges, t.num_vertices) == (6, 12, 8)
    assert (t.num_solids, t.num_shells) == (1, 1)
    assert all(len(n) == 4 for n in t.face_neighbors)
    assert len({(a, b) for a, b, _ in t.adjacency}) == 12 == len(t.adjacency)
    assert all(len(fs) == 2 and fs[0] != fs[1] for fs in t.edge_faces)
    assert t.edge_kind_counts()["manifold"] == 12
    assert len(t.occurrences) == 24
    r = validate_topology(t, expected_face_count=6)
    assert r.ok and not r.warnings and r.flags["closed"] and r.flags["brepcheck_valid"]


def test_box_face_count_mismatch_is_error() -> None:
    r = validate_topology(topo_of(box()), expected_face_count=7)
    assert any(e.startswith("face_count_mismatch") for e in r.errors)


# ----------------------------------------------------------------------------- seams
def test_cylinder_seam_not_self_neighbour() -> None:
    t = topo_of(cylinder())
    assert (t.num_faces, t.num_edges) == (3, 3)
    kinds = t.edge_kind_counts()
    assert kinds["seam"] == 1 and kinds["manifold"] == 2
    lateral = next(i for i, fe in enumerate(t.face_edges) if len(fe) == 3)
    assert sorted(t.face_neighbors[lateral]) == sorted(set(range(3)) - {lateral})
    seam = t.edge_kind.index("seam")
    occ = [o for o in t.occurrences if o.edge == seam]
    assert len(occ) == 2 and {o.orientation for o in occ} == {0, 1}
    assert all(o.is_seam and o.face == lateral for o in occ)
    assert t.repeated_occurrences() == {"seam": 1, "non_seam": 0}
    assert all(i not in n for i, n in enumerate(t.face_neighbors))
    assert validate_topology(t).ok


def test_sphere_degenerate_and_seam() -> None:
    t = topo_of(BRepPrimAPI_MakeSphere(1.0).Shape())
    assert t.num_faces == 1
    kinds = t.edge_kind_counts()
    assert kinds["degenerate"] == 2 and kinds["seam"] == 1
    assert t.adjacency == [] and t.face_neighbors == [[]]
    r = validate_topology(t)
    assert r.ok and r.flags["closed"]


def test_split_cylinder_face_multiple_shared_edges() -> None:
    # Split the lateral cylinder face with a plane through its axis: the two half faces
    # share TWO distinct straight edges, which must not be collapsed into one.
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Splitter

    lateral = next(f for f in topo_of(cylinder()).faces if topo_of(f).num_edges == 3)
    tool = BRepBuilderAPI_MakeFace(gp_Pln(gp_Pnt(0, 0, 0), gp_Dir(0, 1, 0)),
                                   -3.0, 3.0, -1.0, 4.0).Face()
    sp = BRepAlgoAPI_Splitter()
    args, tools = TopTools_ListOfShape(), TopTools_ListOfShape()
    args.Append(lateral)
    tools.Append(tool)
    sp.SetArguments(args)
    sp.SetTools(tools)
    sp.Build()
    t = topo_of(sp.Shape())
    assert t.num_faces == 2 and t.multi_edge_face_pairs() == 1
    assert [(a, b) for a, b, _ in t.adjacency] == [(0, 1), (0, 1)]
    assert len({e for *_, e in t.adjacency}) == 2
    assert t.face_neighbors == [[1], [0]]
    assert t.edge_kind_counts()["boundary"] == 4
    r = validate_topology(t)
    assert r.ok and "no_solid" in r.warnings


# ----------------------------------------------------------------------------- holes / loops
def test_block_with_through_hole() -> None:
    t = topo_of(block_with_hole())
    assert t.num_faces == 7 and t.num_solids == 1
    wires_per_face = Counter(o.face for o in {(o.face, o.wire): o for o in t.occurrences}.values())
    assert sorted(wires_per_face.values()).count(2) == 2  # top and bottom have inner loops
    kinds = t.edge_kind_counts()
    assert kinds["seam"] >= 1 and kinds["boundary"] == 0 and kinds["non_manifold"] == 0
    hole = next(i for i, fe in enumerate(t.face_edges)
                if any(t.edge_is_seam[e] for e in fe))
    assert len(t.face_neighbors[hole]) == 2
    r = validate_topology(t, expected_face_count=7)
    assert r.ok and r.flags["closed"] and r.flags["brepcheck_valid"]


# ----------------------------------------------------------------------------- compounds / open
def test_compound_of_two_solids() -> None:
    t = topo_of(compound(box(), box(3, 0, 0)))
    assert (t.num_faces, t.num_edges, t.num_solids) == (12, 24, 2)
    for a, b, _ in t.adjacency:
        assert (a < 6) == (b < 6)                 # no adjacency across disjoint solids
    r = validate_topology(t)
    assert r.ok and "multiple_solids(2)" in r.warnings


def test_open_single_face_is_warning_not_error() -> None:
    face = BRepBuilderAPI_MakeFace(gp_Pln(), 0.0, 1.0, 0.0, 1.0).Face()
    t = topo_of(face)
    assert t.edge_kind_counts()["boundary"] == 4
    r = validate_topology(t, expected_face_count=1)
    assert r.ok and "no_solid" in r.warnings and not r.flags["closed"]


def test_non_manifold_edge() -> None:
    algo = BRepAlgoAPI_BuilderAlgo()
    args = TopTools_ListOfShape()
    args.Append(box())
    args.Append(box(1, 1, 0))                     # touches the first box along one edge
    algo.SetArguments(args)
    algo.Build()
    t = topo_of(algo.Shape())
    assert t.edge_kind_counts()["non_manifold"] == 1
    ei = t.edge_kind.index("non_manifold")
    assert len(t.edge_faces[ei]) == 4
    r = validate_topology(t)
    assert r.ok and any(w.startswith("non_manifold_edges") for w in r.warnings)


# ----------------------------------------------------------------------------- validator
def test_validator_detects_corruption() -> None:
    t = topo_of(box())
    t.face_neighbors[0] = [*t.face_neighbors[0], 0]
    assert "self_neighbour" in validate_topology(t, check_geometry=False).errors
    t = topo_of(box())
    t.face_neighbors[1] = []
    assert "asymmetric_adjacency" in validate_topology(t, check_geometry=False).errors
    t = topo_of(box())
    t.edge_faces[0] = [t.edge_faces[0][0]]
    assert "incidence_inconsistent" in validate_topology(t, check_geometry=False).errors


# ----------------------------------------------------------------------------- STEP I/O
def test_step_roundtrip_deterministic(tmp_path: Path) -> None:
    path = write_step(block_with_hole(), tmp_path / "hole.stp")
    runs = []
    for _ in range(2):
        imp = read_step(path)
        runs.append(extract_topology(imp.shape, "hole"))
    a, b = runs
    assert a.summary() == b.summary()
    for k, v in a.to_arrays().items():
        np.testing.assert_array_equal(v, b.to_arrays()[k], err_msg=k)
    assert a.num_faces == 7 and imp.file_length_units == ["millimetre"]
    assert imp.length_scale_to_mm == 1.0


def test_step_xcaf_colours_roundtrip(tmp_path: Path) -> None:
    from OCP.Quantity import Quantity_Color, Quantity_TOC_sRGB
    from OCP.STEPCAFControl import STEPCAFControl_Writer
    from OCP.TCollection import TCollection_ExtendedString
    from OCP.TDocStd import TDocStd_Document
    from OCP.XCAFDoc import XCAFDoc_ColorSurf, XCAFDoc_DocumentTool

    shape = block_with_hole()
    faces = topo_of(shape).faces
    doc = TDocStd_Document(TCollection_ExtendedString("t"))
    st = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
    ct = XCAFDoc_DocumentTool.ColorTool_s(doc.Main())
    label = st.AddShape(shape, False)
    for i, f in enumerate(faces):
        r, g, b = (x / 255 for x in encode_face_index(i))
        sub = st.AddSubShape(label, f)
        ct.SetColor(sub, Quantity_Color(r, g, b, Quantity_TOC_sRGB), XCAFDoc_ColorSurf)
    w = STEPCAFControl_Writer()
    assert w.Transfer(doc, STEPControl_AsIs)
    path = tmp_path / "coloured.stp"
    assert int(w.Write(str(path))) == 1

    imp = read_step(path, with_colors=True)
    t = extract_topology(imp.shape, "coloured", imp.face_colors)
    assert t.num_faces == 7 and imp.free_shape_count == 1
    rep = color_order_from_colors(t.face_colors or [])
    assert rep == {"faces": 7, "mismatches": 0, "ambiguous": 0, "uncoloured": 0}


def test_missing_and_invalid_step(tmp_path: Path) -> None:
    with pytest.raises(StepReadError, match="not found"):
        read_step(tmp_path / "missing.stp")
    bad = tmp_path / "bad.stp"
    bad.write_text("ISO-10303-21;\nHEADER;\nENDSEC;\nDATA;\nENDSEC;\nEND-ISO-10303-21;\n")
    with pytest.raises(StepReadError):
        read_step(bad)
    garbage = tmp_path / "garbage.stp"
    garbage.write_bytes(b"\x00\x01 not a step file")
    with pytest.raises(StepReadError):
        read_step(garbage, with_colors=True)
