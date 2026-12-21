"""Low-level OCP geometry evaluation used by feature extraction (read-only on shapes).

Conventions
-----------
* Lengths are in millimetres (OCCT converts the STEP centimetres on import).
* **Outward normal**: the surface normal ``D1U x D1V`` negated when the face orientation
  (composed through shell/solid, as stored by Stage 03) is ``REVERSED``. Inner-shell
  (void) faces therefore point into the void, i.e. away from the material.
* **Curvature sign**: OCCT's principal curvatures are measured against the parametric
  normal and are negative for a sphere with outward normal. We report
  ``k = -k_occ * (+1 FORWARD / -1 REVERSED)`` so that **convex is positive** relative to
  the outward normal (sphere ``+1/R``, through-hole wall ``-1/r`` and ``0``).
* **Signed normal-turning angle** across a shared edge between faces ``a < b``:
  ``theta = atan2(((n_a x n_b) . t_a), n_a . n_b)``, where ``t_a`` is the unit edge tangent
  oriented as the edge is traversed in face ``a``'s boundary (material on the left when
  viewed against ``n_a``). ``theta > 0`` convex, ``< 0`` concave, ``0`` tangent; the
  interior dihedral angle is ``pi - theta``. Using face ``b`` as reference gives the same
  value because ``t_b = -t_a`` on a correctly oriented manifold edge (checked per edge).
"""

from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass

import numpy as np
from OCP.Bnd import Bnd_Box
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Curve2d, BRepAdaptor_Surface
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepGProp import BRepGProp
from OCP.BRepLProp import BRepLProp_SLProps
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.BRepTools import BRepTools
from OCP.BRepTopAdaptor import BRepTopAdaptor_FClass2d
from OCP.GCPnts import GCPnts_AbscissaPoint
from OCP.GeomAbs import GeomAbs_CurveType as C
from OCP.GeomAbs import GeomAbs_SurfaceType as S
from OCP.gp import gp_Pnt, gp_Pnt2d, gp_Vec, gp_Vec2d
from OCP.GProp import GProp_GProps
from OCP.ShapeAnalysis import ShapeAnalysis_Surface
from OCP.TopAbs import TopAbs_EDGE, TopAbs_IN, TopAbs_REVERSED
from OCP.TopExp import TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS, TopoDS_Edge, TopoDS_Face, TopoDS_Shape

from cad_gnn.features.schema import (
    CURVE_TYPES,
    EDGE_SAMPLE_FRACTIONS,
    FACE_GRID_SIZES,
    SURFACE_TYPES,
)

_SURFACE_NAME = {
    S.GeomAbs_Plane: "plane", S.GeomAbs_Cylinder: "cylinder", S.GeomAbs_Cone: "cone",
    S.GeomAbs_Sphere: "sphere", S.GeomAbs_Torus: "torus",
    S.GeomAbs_BezierSurface: "bezier", S.GeomAbs_BSplineSurface: "bspline",
    S.GeomAbs_SurfaceOfRevolution: "revolution", S.GeomAbs_SurfaceOfExtrusion: "extrusion",
    S.GeomAbs_OffsetSurface: "offset",
}
_CURVE_NAME = {
    C.GeomAbs_Line: "line", C.GeomAbs_Circle: "circle", C.GeomAbs_Ellipse: "ellipse",
    C.GeomAbs_Hyperbola: "hyperbola", C.GeomAbs_Parabola: "parabola",
    C.GeomAbs_BezierCurve: "bezier", C.GeomAbs_BSplineCurve: "bspline",
    C.GeomAbs_OffsetCurve: "offset",
}
PROPS_TOL = 1e-7


def surface_type_index(adaptor: BRepAdaptor_Surface) -> int:
    return SURFACE_TYPES.index(_SURFACE_NAME.get(adaptor.GetType(), "other"))


def curve_type_index(adaptor: BRepAdaptor_Curve) -> int:
    return CURVE_TYPES.index(_CURVE_NAME.get(adaptor.GetType(), "other"))


def is_reversed(shape: TopoDS_Shape) -> bool:
    return shape.Orientation() == TopAbs_REVERSED


def _xyz(p: gp_Pnt | gp_Vec) -> np.ndarray:
    return np.array([p.X(), p.Y(), p.Z()], dtype=np.float64)


# ----------------------------------------------------------------------------- part level
def bounding_box(shape: TopoDS_Shape) -> tuple[np.ndarray, np.ndarray, bool]:
    """Tight axis-aligned box (exact geometry, no tolerance enlargement).

    Returns (min, max, optimal); falls back to the tolerance-enlarged box if needed.
    """
    box = Bnd_Box()
    optimal = True
    try:
        BRepBndLib.AddOptimal_s(shape, box, False, False)
    except Exception:  # noqa: BLE001 - fall back to the standard box
        optimal = False
    if box.IsVoid():
        optimal = False
        box = Bnd_Box()
        BRepBndLib.Add_s(shape, box, False)
    x0, y0, z0, x1, y1, z1 = box.Get()
    return np.array([x0, y0, z0]), np.array([x1, y1, z1]), optimal


def face_area_centroid(face: TopoDS_Face) -> tuple[float, np.ndarray]:
    props = GProp_GProps()
    BRepGProp.SurfaceProperties_s(face, props)
    return float(props.Mass()), _xyz(props.CentreOfMass())


def edge_length(curve: BRepAdaptor_Curve) -> float:
    return float(GCPnts_AbscissaPoint.Length_s(curve))


# ----------------------------------------------------------------------------- surfaces
@dataclass
class SurfaceSample:
    u: float
    v: float
    point: np.ndarray
    normal: np.ndarray | None        # outward unit normal
    curvature: tuple[float, float] | None  # (k_min, k_max), convex-positive, 1/mm


class OrientedSurface:
    """Evaluates outward normals and signed curvatures of one face."""

    def __init__(self, face: TopoDS_Face) -> None:
        self.face = face
        self.adaptor = BRepAdaptor_Surface(face)
        self.reversed = is_reversed(face)
        self.props = BRepLProp_SLProps(self.adaptor, 2, PROPS_TOL)
        self._classifier: BRepTopAdaptor_FClass2d | None = None
        self._projector: ShapeAnalysis_Surface | None = None

    @property
    def classifier(self) -> BRepTopAdaptor_FClass2d:
        if self._classifier is None:
            self._classifier = BRepTopAdaptor_FClass2d(self.face, BRep_Tool.Tolerance_s(self.face))
        return self._classifier

    def inside(self, u: float, v: float) -> bool:
        return self.classifier.Perform(gp_Pnt2d(u, v)) == TopAbs_IN

    def project(self, p: np.ndarray, tol: float) -> tuple[float, float]:
        if self._projector is None:
            self._projector = ShapeAnalysis_Surface(BRep_Tool.Surface_s(self.face))
        uv = self._projector.ValueOfUV(gp_Pnt(*p), tol)
        return uv.X(), uv.Y()

    def sample(self, u: float, v: float, curvature: bool = True) -> SurfaceSample:
        pr = self.props
        pr.SetParameters(u, v)
        point = _xyz(pr.Value())
        normal = None
        curv = None
        if pr.IsNormalDefined():
            n = _xyz(pr.Normal())
            norm = float(np.linalg.norm(n))
            if norm > 0 and math.isfinite(norm):
                normal = n / norm * (-1.0 if self.reversed else 1.0)
                if curvature and pr.IsCurvatureDefined():
                    s = 1.0 if self.reversed else -1.0
                    a, b = s * pr.MinCurvature(), s * pr.MaxCurvature()
                    if math.isfinite(a) and math.isfinite(b):
                        curv = (min(a, b), max(a, b))
        return SurfaceSample(u, v, point, normal, curv)


def _grid_candidates(surf: OrientedSurface, bounds: tuple[float, float, float, float],
                     n: int) -> list[tuple[float, float]]:
    """IN points of an n x n UV grid, most interior first (deterministic)."""
    u0, u1, v0, v1 = bounds
    inside = np.zeros((n, n), dtype=bool)
    fr = (np.arange(n) + 0.5) / n
    us, vs = u0 + fr * (u1 - u0), v0 + fr * (v1 - v0)
    for i in range(n):
        for j in range(n):
            inside[i, j] = surf.inside(us[i], vs[j])
    if not inside.any():
        return []
    padded = np.pad(inside, 1).astype(np.int8)
    score = sum(padded[1 + di:n + 1 + di, 1 + dj:n + 1 + dj]
                for di in (-1, 0, 1) for dj in (-1, 0, 1)) - 1
    c = (n - 1) / 2
    order = sorted((-int(score[i, j]), (i - c) ** 2 + (j - c) ** 2, i, j)
                    for i in range(n) for j in range(n) if inside[i, j])
    return [(us[i], vs[j]) for _, _, i, j in order]


def _mesh_candidates(surf: OrientedSurface, area: float) -> list[tuple[float, float]]:
    """Triangle UV centroids (largest triangles first) from a local triangulation."""
    deflection = max(math.sqrt(max(area, 0.0)) * 0.05, 1e-4)
    BRepMesh_IncrementalMesh(surf.face, deflection, False, 0.5, False)
    loc = TopLoc_Location()
    tri = BRep_Tool.Triangulation_s(surf.face, loc)
    if tri is None or not tri.HasUVNodes():
        return []
    cands = []
    for k in range(1, tri.NbTriangles() + 1):
        i1, i2, i3 = tri.Triangle(k).Get()
        p = [_xyz(tri.Node(i)) for i in (i1, i2, i3)]
        a = 0.5 * float(np.linalg.norm(np.cross(p[1] - p[0], p[2] - p[0])))
        uv = [tri.UVNode(i) for i in (i1, i2, i3)]
        cands.append((-a, k, sum(q.X() for q in uv) / 3, sum(q.Y() for q in uv) / 3))
    cands.sort()
    return [(u, v) for _, _, u, v in cands if surf.inside(u, v)]


def representative_sample(surf: OrientedSurface, area: float,
                          max_tries: int = 25) -> tuple[SurfaceSample | None, int]:
    """Valid interior sample with a defined normal (preferably curvature too).

    Never assumes the UV-box midpoint or the centroid lies on the trimmed face: points are
    accepted only if the 2D face classifier reports IN. Tries a coarse UV grid, then a fine
    grid, then triangle centroids of a local triangulation, then points just inside the
    boundary p-curves (thin slivers). Returns (sample, method).
    """
    try:
        bounds = BRepTools.UVBounds_s(surf.face)
    except Exception:  # noqa: BLE001
        bounds = None
    stages: list[tuple[int, list[tuple[float, float]]]] = []
    if bounds is not None and all(math.isfinite(b) for b in bounds):
        for method, n in enumerate(FACE_GRID_SIZES):
            stages.append((method, _grid_candidates(surf, bounds, n)))
            if stages[-1][1]:
                break
    if not any(c for _, c in stages):
        with contextlib.suppress(Exception):
            stages.append((2, _mesh_candidates(surf, area)))
    result = _first_valid(surf, stages, max_tries)
    if result is None:
        # Last resort for slivers thinner than the grids/mesh resolve (e.g. 0.05 mm rings):
        # step inward from the boundary p-curves.
        with contextlib.suppress(Exception):
            result = _first_valid(surf, [(3, _boundary_offset_candidates(surf, bounds))],
                                  max_tries)
    return result if result is not None else (None, -1)


def _first_valid(surf: OrientedSurface, stages: list[tuple[int, list[tuple[float, float]]]],
                 max_tries: int) -> tuple[SurfaceSample, int] | None:
    fallback: tuple[SurfaceSample, int] | None = None
    for method, cands in stages:
        for u, v in cands[:max_tries]:
            s = surf.sample(u, v)
            if s.normal is None:
                continue
            if s.curvature is not None:
                return s, method
            if fallback is None:
                fallback = (s, method)
    return fallback


def _boundary_offset_candidates(surf: OrientedSurface,
                                bounds: tuple[float, float, float, float] | None
                                ) -> list[tuple[float, float]]:
    """IN points offset from edge p-curves along the 2D normal, largest offset first."""
    if bounds is None:
        return []
    diag = math.hypot(bounds[1] - bounds[0], bounds[3] - bounds[2])
    if not (math.isfinite(diag) and diag > 0):
        return []
    found: list[tuple[float, int, float, float]] = []
    exp = TopExp_Explorer(surf.face, TopAbs_EDGE)
    k = 0
    p2, d2 = gp_Pnt2d(), gp_Vec2d()
    while exp.More():
        pc = BRepAdaptor_Curve2d(TopoDS.Edge_s(exp.Current()), surf.face)
        t0, t1 = pc.FirstParameter(), pc.LastParameter()
        for frac in (0.5, 0.25, 0.75):
            pc.D1(t0 + frac * (t1 - t0), p2, d2)
            norm = math.hypot(d2.X(), d2.Y())
            if not norm > 0:
                continue
            nx, ny = -d2.Y() / norm, d2.X() / norm
            for step in (1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4):
                for sgn in (1.0, -1.0):
                    u = p2.X() + sgn * step * diag * nx
                    v = p2.Y() + sgn * step * diag * ny
                    if surf.inside(u, v):
                        found.append((-step, k, u, v))
                        break
                else:
                    continue
                break
            k += 1
        exp.Next()
    found.sort()
    return [(u, v) for _, _, u, v in found]


# ----------------------------------------------------------------------------- edges
@dataclass
class DihedralResult:
    thetas: list[float]           # per valid sample, reference face a
    max_ref_discrepancy: float    # max |theta_a - theta_b| over samples (b as reference)
    num_samples: int
    uv_projection_used: bool


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def dihedral_samples(edge: TopoDS_Edge, curve: BRepAdaptor_Curve,
                     edge_a: TopoDS_Edge, surf_a: OrientedSurface,
                     edge_b: TopoDS_Edge, surf_b: OrientedSurface,
                     both_planar: bool, length_scale: float) -> DihedralResult:
    """Normal-turning angle at interior edge samples (see module docstring).

    ``edge_a``/``edge_b`` are the oriented edge instances inside faces a/b; their p-curves
    give the (u, v) of each 3D sample point on each face. If the edge is not
    SameParameter, or a p-curve point is far from the 3D point, the point is projected.
    """
    t0, t1 = curve.FirstParameter(), curve.LastParameter()
    fracs = (0.5,) if both_planar else EDGE_SAMPLE_FRACTIONS
    same_param = bool(BRep_Tool.SameParameter_s(edge))
    tol = max(BRep_Tool.Tolerance_s(edge), 1e-7)
    far = max(10.0 * tol, 1e-6 * length_scale)
    pc_a = BRepAdaptor_Curve2d(edge_a, surf_a.face)
    pc_b = BRepAdaptor_Curve2d(edge_b, surf_b.face)
    sign_a = -1.0 if is_reversed(edge_a) else 1.0
    sign_b = -1.0 if is_reversed(edge_b) else 1.0
    thetas: list[float] = []
    disc = 0.0
    projected = False
    p, d1 = gp_Pnt(), gp_Vec()
    for f in fracs:
        t = t0 + f * (t1 - t0)
        curve.D1(t, p, d1)
        tan = _xyz(d1)
        tn = float(np.linalg.norm(tan))
        if not (tn > 0 and math.isfinite(tn)):
            continue
        tan /= tn
        pt = _xyz(p)
        normals = []
        for pc, surf in ((pc_a, surf_a), (pc_b, surf_b)):
            uv = pc.Value(t)
            u, v = uv.X(), uv.Y()
            s = surf.sample(u, v, curvature=False)
            if not same_param or np.linalg.norm(s.point - pt) > far:
                u, v = surf.project(pt, tol)
                s = surf.sample(u, v, curvature=False)
                projected = True
            normals.append(s.normal)
        na, nb = normals
        if na is None or nb is None:
            continue
        cos = float(np.clip(np.dot(na, nb), -1.0, 1.0))
        cross = np.cross(na, nb)
        th_a = math.atan2(float(np.dot(cross, sign_a * tan)), cos)
        th_b = math.atan2(float(np.dot(-cross, sign_b * tan)), cos)
        disc = max(disc, abs(_wrap(th_a - th_b)))
        thetas.append(th_a)
    return DihedralResult(thetas, disc, len(fracs), projected)
