"""Stage 06: ground-truth label alignment (synthetic regression tests + known real part)."""

from __future__ import annotations

import math
import zipfile
from pathlib import Path

import numpy as np
import pytest
import torch
from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
from OCP.TopoDS import TopoDS_Shape

from cad_gnn.alignment.align import align_part, colour_candidates
from cad_gnn.alignment.annotations import (
    AnnotationError,
    PartAnnotation,
    ReferenceMesh,
    parse_obj,
    validate_annotation,
)
from cad_gnn.alignment.geometry import (
    TriangleSet,
    chord_allowance,
    closest_triangles,
    tessellate_faces,
)
from cad_gnn.alignment.resolve import resolve, unique_perfect_matching
from cad_gnn.cad.step_io import encode_face_index
from cad_gnn.cad.topology import extract_topology
from cad_gnn.utils.config import PROJECT_ROOT

NUM_CLASSES = 8
ZIP = PROJECT_ROOT / "data" / "raw" / "downloads" / "s2.0.1.zip"


# ----------------------------------------------------------------------------- fixtures
def box(dx: float = 10.0, dy: float = 8.0, dz: float = 6.0) -> TopoDS_Shape:
    return BRepPrimAPI_MakeBox(dx, dy, dz).Shape()


def hollow_box() -> TopoDS_Shape:
    """Solid with an inner void: 2 shells (outer 6 faces + inner 6 faces)."""
    outer = BRepPrimAPI_MakeBox(10.0, 10.0, 10.0).Shape()
    inner = BRepPrimAPI_MakeBox(gp_Pnt(3, 3, 3), 4.0, 4.0, 4.0).Shape()
    return BRepAlgoAPI_Cut(outer, inner).Shape()


def drilled_block() -> TopoDS_Shape:
    blk = BRepPrimAPI_MakeBox(20.0, 12.0, 6.0).Shape()
    cyl = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(10, 6, -1), gp_Dir(0, 0, 1)), 3.0, 8.0).Shape()
    return BRepAlgoAPI_Cut(blk, cyl).Shape()


def colour_of(k: int) -> tuple[float, float, float]:
    return tuple(b / 255 for b in encode_face_index(k))  # type: ignore[return-value]


class Case:
    """A part with a synthetic 'Fusion' face order ``perm`` (ocp face i -> fusion perm[i]).

    The reference mesh is a coarse tessellation of the same shape in mesh units (x0.1), with
    ``.fidx`` in Fusion order, like the dataset meshes. Labels are given in Fusion order.
    """

    def __init__(self, shape: TopoDS_Shape, perm: list[int] | None = None,
                 labels_fusion: list[int] | None = None, deflection: float = 0.5) -> None:
        self.shape = shape
        self.topo = extract_topology(shape, "synthetic")
        n = self.topo.num_faces
        self.perm = np.arange(n) if perm is None else np.asarray(perm)
        coarse = tessellate_faces(shape, self.topo.faces, self.topo.face_orientations,
                                  deflection, 0.6)
        verts, tris, fidx = [], [], []
        off = 0
        for i, t in enumerate(coarse.faces):
            pts = np.concatenate([t.a, t.b, t.c])
            m = len(t)
            verts.append(pts)
            tris.append(np.stack([np.arange(m), np.arange(m) + m, np.arange(m) + 2 * m], 1)
                        + off)
            fidx.append(np.full(m, self.perm[i]))
            off += 3 * m
        self.mesh = ReferenceMesh(np.concatenate(verts) * 0.1, np.concatenate(tris),
                                  np.concatenate(fidx))
        self.labels = (np.arange(n) % NUM_CLASSES if labels_fusion is None
                       else np.asarray(labels_fusion))
        self.mesh.tri_label = self.labels[self.mesh.tri_face]
        self.colors = [colour_of(int(self.perm[i])) for i in range(n)]

    def annotation(self) -> PartAnnotation:
        return PartAnnotation("synthetic", self.labels.copy(), len(self.labels), self.mesh)

    def align(self, **kw):  # noqa: ANN003, ANN201
        ann = kw.pop("ann", None) or self.annotation()
        colors = kw.pop("colors", self.colors)
        return align_part("synthetic", self.shape, self.topo, colors, ann, NUM_CLASSES, **kw)


# ----------------------------------------------------------------------------- geometry
def test_point_triangle_distance_matches_brute_force() -> None:
    rng = np.random.default_rng(0)
    a, b, c = rng.normal(size=(3, 40, 3))
    tris = TriangleSet(a, b, c, np.concatenate([a, b, c]))
    pts = rng.normal(size=(60, 3)) * 2
    d, _ = closest_triangles(pts, tris)
    # brute force: dense barycentric sampling (upper bound) must be >= exact, close to it
    u, v = np.meshgrid(np.linspace(0, 1, 120), np.linspace(0, 1, 120))
    keep = (u + v) <= 1
    u, v = u[keep], v[keep]
    samples = (a[:, None] + u[None, :, None] * (b - a)[:, None]
               + v[None, :, None] * (c - a)[:, None]).reshape(-1, 3)
    brute = np.sqrt(((pts[:, None] - samples[None]) ** 2).sum(-1)).min(1)
    assert (d <= brute + 1e-9).all()
    assert np.allclose(d, brute, atol=0.05)


def test_degenerate_triangle_distance_is_finite() -> None:
    p = np.zeros((1, 3))
    a = np.array([[1.0, 0, 0]])
    tris = TriangleSet(a, a.copy(), np.array([[3.0, 0, 0]]), a)
    d, _ = closest_triangles(p, tris)
    assert math.isclose(float(d[0]), 1.0)


def test_chord_allowance_zero_on_planes_positive_on_cylinders() -> None:
    case = Case(drilled_block())
    from cad_gnn.alignment.geometry import reference_faces

    refs = reference_faces(case.mesh.vertices * 10, case.mesh.triangles, case.mesh.tri_face,
                           case.topo.num_faces)
    for t, face in zip(refs, case.topo.faces, strict=True):
        from OCP.BRepAdaptor import BRepAdaptor_Surface
        from OCP.GeomAbs import GeomAbs_Plane

        allow = chord_allowance(t)
        if BRepAdaptor_Surface(face).GetType() == GeomAbs_Plane:
            assert np.allclose(allow, 0.0)
        else:
            assert allow.max() > 0


# ----------------------------------------------------------------------------- structure
def test_parse_obj_and_annotation_validation() -> None:
    v, f = parse_obj("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1/1/1 2/2/2 3/3/3\n")
    assert v.shape == (3, 3) and f.tolist() == [[0, 1, 2]]
    with pytest.raises(AnnotationError):
        parse_obj("v 0 0 0\nf 1 2 3\n")
    mesh = ReferenceMesh(v, f, np.array([0]), np.array([1]))
    ann = PartAnnotation("p", np.array([1]), 1, mesh)
    assert validate_annotation(ann, NUM_CLASSES) == []
    ann.mesh.tri_label = np.array([2])
    assert validate_annotation(ann, NUM_CLASSES) == ["mesh_seg_mismatch:1"]
    ann.mesh.tri_face = np.array([3])
    assert "fidx_out_of_range" in validate_annotation(ann, NUM_CLASSES)


def test_invalid_class_id_is_rejected() -> None:
    case = Case(box())
    case.labels[2] = NUM_CLASSES  # outside the official class mapping
    case.mesh.tri_label = case.labels[case.mesh.tri_face]
    res = case.align()
    assert res.status == "invalid_annotation" and not res.verified
    assert (res.labels == -1).all()


def test_missing_annotations_count_mismatch() -> None:
    case = Case(box())
    ann = case.annotation()
    ann.labels = ann.labels[:-1]
    ann.timeline_faces = len(ann.labels)
    ann.mesh.tri_face = np.minimum(ann.mesh.tri_face, len(ann.labels) - 1)
    ann.mesh.tri_label = None
    res = case.align(ann=ann)
    assert res.status == "count_mismatch"


def test_missing_reference_mesh() -> None:
    case = Case(box())
    ann = case.annotation()
    ann.mesh = None
    assert case.align(ann=ann).status == "missing_reference"


# ----------------------------------------------------------------------------- mapping
def test_identity_mapping() -> None:
    case = Case(drilled_block())
    res = case.align()
    assert res.status == "verified_identity", res.record
    assert (res.fusion_face_id == np.arange(case.topo.num_faces)).all()
    assert (res.labels == case.labels).all()
    assert res.record["geometry_unique"] and res.record["class_histogram_preserved"]


def test_shuffled_face_order_is_recovered() -> None:
    shape = drilled_block()
    n = extract_topology(shape, "x").num_faces
    perm = list(np.random.default_rng(3).permutation(n))
    labels_fusion = [0, 1, 2, 3, 4, 5, 6, 7, 0, 1][:n]
    case = Case(shape, perm, labels_fusion)
    res = case.align()
    assert res.status == "verified_permutation"
    assert (res.fusion_face_id == np.asarray(perm)).all()
    # y[i] = original_labels[fusion_face_id[i]]
    assert (res.labels == np.asarray(labels_fusion)[perm]).all()
    naive = np.asarray(labels_fusion)[:n]
    assert res.record["label_changes"] == int((naive != res.labels).sum()) > 0
    assert res.record["index_changes"] == int((np.asarray(perm) != np.arange(n)).sum())


def test_reversed_shell_enumeration() -> None:
    shape = hollow_box()
    topo = extract_topology(shape, "x")
    assert topo.num_shells == 2 and topo.num_faces == 12
    # Fusion numbers the other shell first: rotation by 6, like 29833_0ed4880f_0
    perm = [(i + 6) % 12 for i in range(12)]
    case = Case(shape, perm, [1] * 6 + [2] * 6)
    res = case.align()
    assert res.status == "verified_permutation"
    assert (res.fusion_face_id == np.asarray(perm)).all()
    assert res.record["label_changes"] == 12  # positional labels would all be wrong


def test_colour_collision_resolved_by_geometry() -> None:
    case = Case(drilled_block())
    n = case.topo.num_faces
    cands: list[list[int] | None] = [[i] for i in range(n)]
    cands[0] = [0, 1]  # lossy colour: two compatible indices for faces 0 and 1
    cands[1] = [0, 1]
    res = case.align(candidates=cands)
    assert res.status == "verified_colour_collision_resolved"
    assert (res.fusion_face_id == np.arange(n)).all()


def test_missing_colour_metadata_uses_geometry_only() -> None:
    case = Case(drilled_block(), perm=None)
    res = case.align(colors=None)
    assert res.status == "verified_geometry_only"
    assert (res.fusion_face_id == np.arange(case.topo.num_faces)).all()
    partial = list(case.colors)
    partial[2] = None
    assert case.align(colors=partial).status == "verified_geometry_only"


def test_incorrect_mesh_scale_is_rejected() -> None:
    case = Case(box())
    res = case.align(mesh_to_mm=1.0)  # mesh left in dataset units
    assert res.status == "geometry_mismatch" and "scale_mismatch" in res.record["flags"]


def test_wrong_colour_correspondence_is_rejected() -> None:
    """Opposite box faces have identical shape: swapped colours must not be accepted."""
    case = Case(box())
    # the two faces normal to x (same size, opposite sides)
    cands: list[list[int] | None] = [[i] for i in range(6)]
    tess = tessellate_faces(case.shape, case.topo.faces, case.topo.face_orientations, 0.1)
    cx = [float(t.centroids[:, 0].mean()) for t in tess.faces]
    a, b = int(np.argmin(cx)), int(np.argmax(cx))
    cands[a], cands[b] = [b], [a]
    res = case.align(candidates=cands)
    assert res.status == "geometry_mismatch" and not res.verified


def test_thin_wall_back_faces_not_confused() -> None:
    """A 0.02 mm plate: top and bottom faces are within distance tolerance, but their
    outward normals disagree, so a swapped correspondence is rejected."""
    case = Case(box(10.0, 10.0, 0.02))
    tess = tessellate_faces(case.shape, case.topo.faces, case.topo.face_orientations, 0.05)
    cz = [float(t.centroids[:, 2].mean()) for t in tess.faces]
    nz = [float(t.unit_normals[:, 2].mean()) for t in tess.faces]
    top, bot = int(np.argmax(nz)), int(np.argmin(nz))
    assert abs(cz[top] - cz[bot]) < 0.05
    cands: list[list[int] | None] = [[i] for i in range(6)]
    cands[top], cands[bot] = [bot], [top]
    assert not case.align(candidates=cands).verified
    assert case.align().status == "verified_identity"


def test_duplicate_assignment_is_rejected() -> None:
    case = Case(drilled_block())
    cands: list[list[int] | None] = [[i] for i in range(case.topo.num_faces)]
    cands[1] = [0]  # two faces claim Fusion face 0
    res = case.align(candidates=cands)
    assert not res.verified and "colour_duplicate" in res.record["flags"]
    assert (res.fusion_face_id == -1).all()


def test_insufficiently_sampled_face() -> None:
    case = Case(drilled_block())
    keep = case.mesh.tri_face != 3  # reference has no triangles for Fusion face 3
    case.mesh = ReferenceMesh(case.mesh.vertices, case.mesh.triangles[keep],
                              case.mesh.tri_face[keep], case.mesh.tri_label[keep])
    res = case.align()
    assert res.status == "insufficient_evidence"


def test_unique_perfect_matching() -> None:
    m, amb = unique_perfect_matching(3, [{0}, {1}, {2}])
    assert m.tolist() == [0, 1, 2] and amb == []
    m, amb = unique_perfect_matching(3, [{0, 1}, {0, 1}, {2}])
    assert m is not None and sorted(amb) == [0, 1]
    m, _ = unique_perfect_matching(2, [{0}, {0}])
    assert m is None
    # a chain of options with a unique completion is accepted
    m, amb = unique_perfect_matching(3, [{0, 1}, {1, 2}, {2}])
    assert m.tolist() == [0, 1, 2] and amb == []


def test_resolve_rejects_ambiguous_and_non_mutual_best() -> None:
    ok = {"residual": 0.0, "normal_cos": 1.0}
    ev = {(0, 0): ok, (0, 1): ok, (1, 0): ok, (1, 1): ok}
    r = resolve(2, 2, [[0, 1], [0, 1]], ev)
    assert r.status == "unresolved_ambiguity" and sorted(r.ambiguous_faces) == [0, 1]
    ev = {(0, 0): {"residual": 0.01, "normal_cos": 1.0}, (0, 1): ok,
          (1, 1): ok}
    r = resolve(2, 2, [[0], [1]], ev)  # colour says 0->0, geometry prefers 0->1
    assert r.status == "geometry_mismatch"
    assert colour_candidates(None, 3) == [None, None, None]


def test_strict_tier_resolves_collision_only_with_clear_evidence() -> None:
    def e(r: float) -> dict[str, float]:
        return {"residual": r, "normal_cos": 1.0}

    # colour allows {0, 1} for both faces; swapped pairs fit only loosely (neighbours)
    ev = {(0, 0): e(0.0), (0, 1): e(0.010), (1, 0): e(0.012), (1, 1): e(0.0)}
    r = resolve(2, 2, [[0, 1], [0, 1]], ev)
    assert r.status == "verified_colour_collision_resolved"
    assert r.fusion_of_ocp.tolist() == [0, 1]
    assert r.stats["faces_narrowed_by_strict_tier"] == 2
    # all fits only loose (deviating reference): no tier narrowing, stays ambiguous
    ev = {(0, 0): e(0.005), (0, 1): e(0.010), (1, 0): e(0.012), (1, 1): e(0.006)}
    assert resolve(2, 2, [[0, 1], [0, 1]], ev).status == "unresolved_ambiguity"


# ----------------------------------------------------------------------------- real data
@pytest.mark.skipif(not ZIP.exists(), reason="dataset archive not available")
def test_known_problem_part_fails_naive_and_passes_verified(tmp_path: Path) -> None:
    from cad_gnn.alignment.annotations import load_reference_mesh, parse_int_lines
    from cad_gnn.cad.step_reader import read_step

    pid = "29833_0ed4880f_0"
    with zipfile.ZipFile(ZIP) as z:
        def r(rel: str) -> str:
            return z.read(f"s2.0.1/{rel}").decode()
        step = tmp_path / f"{pid}.stp"
        step.write_bytes(z.read(f"s2.0.1/breps/step/{pid}.stp"))
        labels = parse_int_lines(r(f"breps/seg/{pid}.seg"), "seg")
        mesh = load_reference_mesh(r(f"meshes/{pid}.obj"), r(f"meshes/{pid}.fidx"),
                                   r(f"meshes/{pid}.seg"))
    imp = read_step(step, with_colors=True)
    topo = extract_topology(imp.shape, pid)
    ann = PartAnnotation(pid, labels, len(labels), mesh)
    res = align_part(pid, imp.shape, topo, imp.face_colors, ann, NUM_CLASSES)
    n = topo.num_faces
    assert res.status == "verified_permutation"
    expected = np.array([5, 6, 7, 8, 9, 10, 11, 0, 1, 2, 3, 4])  # decoded colour order
    assert (res.fusion_face_id == expected).all()
    assert res.record["geometry_unique"]  # geometry alone yields the same mapping
    naive = labels[np.arange(n)]
    assert (naive != res.labels).sum() == res.record["label_changes"] > 0
    # naive positional alignment fails the geometric check
    ident = align_part(pid, imp.shape, topo, None, ann, NUM_CLASSES,
                       candidates=[[i] for i in range(n)])
    assert ident.status == "geometry_mismatch"


# ----------------------------------------------------------------------------- PyG labels
def test_labels_attached_and_preserved_by_batching(tmp_path: Path) -> None:
    from torch_geometric.loader import DataLoader

    from cad_gnn.alignment.store import AlignmentStore
    from cad_gnn.features.extract import extract_features
    from cad_gnn.features.store import FeatureStore
    from cad_gnn.graph.dataset import CADGraphDataset

    fstore = FeatureStore(tmp_path / "f.sqlite")
    astore = AlignmentStore(tmp_path / "a.sqlite")
    expected = {}
    shapes = {"p_box": (box(), None), "p_drill": (drilled_block(), "perm"),
              "p_hollow": (hollow_box(), "shell")}
    for pid, (shape, kind) in shapes.items():
        topo = extract_topology(shape, pid)
        n = topo.num_faces
        perm = (None if kind is None else
                list(np.random.default_rng(1).permutation(n)) if kind == "perm"
                else [(i + 6) % 12 for i in range(12)])
        case = Case(shape, perm, [int(x) for x in np.random.default_rng(2)
                                   .integers(0, NUM_CLASSES, n)])
        res = case.align()
        assert res.verified
        bundle = extract_features(topo)
        bundle.part_id = pid
        fstore.put({"part_id": pid, "status": "ok"}, bundle.to_bytes())
        astore.put(res.record | {"part_id": pid}, res.to_bytes())
        expected[pid] = (res.fusion_face_id.copy(), case.labels[res.fusion_face_id])
    # an unverified part must never be served with labels
    bad = Case(box(2, 3, 4)).align(mesh_to_mm=1.0)
    bt = extract_features(Case(box(2, 3, 4)).topo)
    bt.part_id = "p_bad"
    fstore.put({"part_id": "p_bad", "status": "ok"}, bt.to_bytes())
    astore.put(bad.record | {"part_id": "p_bad"}, bad.to_bytes())
    fstore.commit()
    fstore.close()
    astore.commit()
    astore.close()

    ds = CADGraphDataset(tmp_path / "f.sqlite", labels=tmp_path / "a.sqlite",
                         preset="face_only")
    assert sorted(ds.part_ids) == sorted(expected)
    from cad_gnn.alignment.labels import UnverifiedPartError

    with pytest.raises(UnverifiedPartError):
        CADGraphDataset(tmp_path / "f.sqlite", part_ids=["p_bad"],
                        labels=tmp_path / "a.sqlite")
    for pid, (fid, y) in expected.items():
        d = ds.get_by_part_id(pid)
        assert d.y.dtype == torch.long and d.fusion_face_id.dtype == torch.long
        assert d.y.tolist() == y.tolist() and d.fusion_face_id.tolist() == fid.tolist()
        assert d.x.shape[1] == 23  # labels / fusion ids never enter the features
    batch = next(iter(DataLoader(ds, batch_size=3, shuffle=False)))
    assert batch.y.shape[0] == batch.num_nodes
    for g, pid in enumerate(ds.part_ids):
        sel = batch.batch == g
        fid, y = expected[pid]
        assert batch.y[sel].tolist() == y.tolist()
        assert batch.fusion_face_id[sel].tolist() == fid.tolist()  # not offset
        assert batch.face_id[sel].tolist() == list(range(len(fid)))
        sub = batch.get_example(g)
        assert sub.y.tolist() == y.tolist()
        assert torch.equal(torch.bincount(sub.y, minlength=NUM_CLASSES),
                           torch.bincount(torch.from_numpy(y), minlength=NUM_CLASSES))
