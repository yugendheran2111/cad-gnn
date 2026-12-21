"""Geometric evidence for OCP-face <-> Fusion-face correspondences.

Both sides are compared as triangle sets in OCP millimetres:

* **CAD side:** each canonical OCP face is tessellated finely (``BRepMesh``, linear
  deflection relative to the part diagonal ``L``). The tessellation covers the *trimmed*
  face only (holes and outer boundaries respected), so distances are to the bounded face,
  never to its infinite underlying surface. Nodes lie on the exact surface; triangle
  interiors deviate by at most the deflection.
* **Reference side:** the dataset mesh triangles carrying a given ``.fidx`` index, scaled by
  ``MESH_TO_MM``. Its vertices lie on the exact surface, but the mesh is coarse
  (~2,000 triangles per part), so triangle interiors deviate by a chord error that grows
  with triangle size on curved faces.

Evidence for a pair (OCP face *i*, Fusion face *k*), see :func:`pair_evidence`:

residuals of exact reference vertices, of reference-triangle centroids (minus a
curvature-based chord allowance) and of CAD-triangle centroids against the reference
triangles, plus outward-normal agreement and the area ratio.

The thresholds that turn this evidence into "supported" are in :mod:`.resolve`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

_CHUNK = 400_000  # point x triangle pairs per vectorised block (bounded memory)


# ----------------------------------------------------------------------------- triangles
@dataclass
class TriangleSet:
    """Triangles of one face (mm). ``a, b, c`` are [T, 3] corner arrays."""

    a: np.ndarray
    b: np.ndarray
    c: np.ndarray
    vertices: np.ndarray  # unique corner points [V, 3] (exact-surface points)

    @classmethod
    def from_mesh(cls, points: np.ndarray, tris: np.ndarray) -> TriangleSet:
        used = np.unique(tris.reshape(-1)) if len(tris) else np.zeros(0, np.int64)
        return cls(points[tris[:, 0]], points[tris[:, 1]], points[tris[:, 2]], points[used])

    def __len__(self) -> int:
        return int(len(self.a))

    @property
    def centroids(self) -> np.ndarray:
        return (self.a + self.b + self.c) / 3.0

    @property
    def cross(self) -> np.ndarray:
        return np.cross(self.b - self.a, self.c - self.a)

    @property
    def areas(self) -> np.ndarray:
        return 0.5 * np.linalg.norm(self.cross, axis=1)

    @property
    def unit_normals(self) -> np.ndarray:
        n = self.cross
        ln = np.linalg.norm(n, axis=1, keepdims=True)
        return np.divide(n, ln, out=np.zeros_like(n), where=ln > 0)

    @property
    def longest_edges(self) -> np.ndarray:
        e = [np.linalg.norm(self.b - self.a, axis=1), np.linalg.norm(self.c - self.b, axis=1),
             np.linalg.norm(self.a - self.c, axis=1)]
        return np.maximum(np.maximum(e[0], e[1]), e[2])

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        if not len(self.vertices):
            return np.full(3, np.inf), np.full(3, -np.inf)
        return self.vertices.min(axis=0), self.vertices.max(axis=0)


def _segment_dist2(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ab = b - a
    ap = p - a
    den = (ab * ab).sum(-1)
    t = np.clip(np.where(den > 0, (ap * ab).sum(-1) / np.where(den > 0, den, 1.0), 0.0),
                0.0, 1.0)
    d = ap - t[..., None] * ab
    return (d * d).sum(-1)


def _point_triangle_dist2(p: np.ndarray, a: np.ndarray, b: np.ndarray,
                          c: np.ndarray) -> np.ndarray:
    """Squared distances, broadcasting p [P,1,3] against triangles [1,T,3] -> [P,T].

    Robust for degenerate triangles: the interior case is used only when the projection
    falls strictly inside a non-degenerate triangle; otherwise the nearest edge wins.
    """
    n = np.cross(b - a, c - a)
    nn = (n * n).sum(-1)
    ap = p - a
    h = (ap * n).sum(-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        q = p - (h / np.where(nn > 0, nn, 1.0))[..., None] * n
        s1 = (np.cross(b - a, q - a) * n).sum(-1)
        s2 = (np.cross(c - b, q - b) * n).sum(-1)
        s3 = (np.cross(a - c, q - c) * n).sum(-1)
    inside = (nn > 1e-30) & (s1 >= 0) & (s2 >= 0) & (s3 >= 0)
    plane = np.where(nn > 0, h * h / np.where(nn > 0, nn, 1.0), np.inf)
    edge = np.minimum(np.minimum(_segment_dist2(p, a, b), _segment_dist2(p, b, c)),
                      _segment_dist2(p, c, a))
    return np.where(inside, plane, edge)


def closest_triangles(points: np.ndarray, tris: TriangleSet) -> tuple[np.ndarray, np.ndarray]:
    """Distance from each point to the nearest triangle and that triangle's index."""
    m = len(points)
    if m == 0 or len(tris) == 0:
        return np.full(m, np.inf), np.full(m, -1, np.int64)
    dist = np.empty(m)
    arg = np.empty(m, np.int64)
    step = max(1, _CHUNK // len(tris))
    a, b, c = tris.a[None], tris.b[None], tris.c[None]
    for s in range(0, m, step):
        d2 = _point_triangle_dist2(points[s:s + step, None, :], a, b, c)
        j = d2.argmin(axis=1)
        arg[s:s + step] = j
        dist[s:s + step] = np.sqrt(d2[np.arange(len(j)), j])
    return dist, arg


# ----------------------------------------------------------------------------- CAD side
@dataclass
class CadTessellation:
    faces: list[TriangleSet]
    linear_deflection_mm: float
    angular_deflection_rad: float
    empty_faces: list[int]


def tessellate_faces(shape, faces: list, orientations: list[int],  # noqa: ANN001
                     linear_deflection: float,
                     angular_deflection: float = 0.25) -> CadTessellation:
    """Tessellate the whole shape once and return per-face oriented triangle sets.

    Triangles of REVERSED faces are flipped so normals point outward. Faces without a
    triangulation (e.g. zero-area slivers) get an empty set and are listed in
    ``empty_faces``.
    """
    from OCP.BRep import BRep_Tool
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.TopLoc import TopLoc_Location

    BRepMesh_IncrementalMesh(shape, linear_deflection, False, angular_deflection, True)
    out: list[TriangleSet] = []
    empty: list[int] = []
    for fid, (face, ori) in enumerate(zip(faces, orientations, strict=True)):
        loc = TopLoc_Location()
        tri = BRep_Tool.Triangulation_s(face, loc)
        if tri is None or tri.NbTriangles() == 0:
            out.append(TriangleSet.from_mesh(np.zeros((0, 3)), np.zeros((0, 3), np.int64)))
            empty.append(fid)
            continue
        trsf = loc.Transformation()
        pts = np.array([tri.Node(i).Transformed(trsf).Coord()
                        for i in range(1, tri.NbNodes() + 1)], dtype=np.float64)
        idx = np.array([tri.Triangle(i).Get() for i in range(1, tri.NbTriangles() + 1)],
                       dtype=np.int64) - 1
        if ori == 1:  # REVERSED
            idx = idx[:, [0, 2, 1]]
        out.append(TriangleSet.from_mesh(pts, idx))
    return CadTessellation(out, linear_deflection, angular_deflection, empty)


def reference_faces(vertices_mm: np.ndarray, triangles: np.ndarray, tri_face: np.ndarray,
                    num_faces: int) -> list[TriangleSet]:
    """Split the reference mesh into one triangle set per Fusion face index."""
    order = np.argsort(tri_face, kind="stable")
    bounds = np.searchsorted(tri_face[order], np.arange(num_faces + 1))
    return [TriangleSet.from_mesh(vertices_mm, triangles[order[bounds[k]:bounds[k + 1]]])
            for k in range(num_faces)]


# ----------------------------------------------------------------------------- evidence
def chord_allowance(tris: TriangleSet, factor: float = 0.25) -> np.ndarray:
    """Per-triangle bound on the chord (sagitta) error of a coarse mesh of a curved patch.

    For a triangle with corners on a surface of curvature ``k``, the interior deviates from
    the surface by about ``k * l**2 / 8``. ``k * l`` is estimated by the largest angle
    ``phi`` between the triangle's normal and the normals of its edge neighbours within the
    same face, giving ``l * phi / 8``; ``factor = 1/4`` keeps a 2x safety margin. Planar
    patches get 0, so large flat triangles do not inflate the tolerance.
    """
    t = len(tris)
    if t == 0:
        return np.zeros(0)
    n = tris.unit_normals
    corners = np.stack([tris.a, tris.b, tris.c], axis=1)  # [T, 3, 3]
    # identify shared edges by exact corner coordinates (reference vertices are shared)
    keys: dict[tuple, list[int]] = {}
    for ti in range(t):
        for e0, e1 in ((0, 1), (1, 2), (2, 0)):
            p, q = corners[ti, e0].tobytes(), corners[ti, e1].tobytes()
            keys.setdefault((p, q) if p < q else (q, p), []).append(ti)
    phi = np.zeros(t)
    for tri_ids in keys.values():
        if len(tri_ids) < 2:
            continue
        for x in tri_ids:
            for y in tri_ids:
                if x < y:
                    ang = math.acos(float(np.clip((n[x] * n[y]).sum(), -1.0, 1.0)))
                    phi[x] = max(phi[x], ang)
                    phi[y] = max(phi[y], ang)
    return factor * tris.longest_edges * phi


def weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    """Weighted ``q``-quantile (lower interpolation); uniform weights if all are zero."""
    if len(values) == 0:
        return math.inf
    w = weights if weights.sum() > 0 else np.ones_like(values)
    order = np.argsort(values)
    cw = np.cumsum(w[order])
    j = int(np.searchsorted(cw, q * cw[-1], side="left"))
    return float(values[order][min(j, len(values) - 1)])


def subsample(n: int, cap: int) -> np.ndarray:
    """Deterministic, evenly strided subset of ``range(n)`` of size <= ``cap``."""
    if n <= cap:
        return np.arange(n)
    return np.unique(np.linspace(0, n - 1, cap).round().astype(np.int64))


QUANTILE = 0.9  # robust residual quantile (boundary chord effects stay below 10 % of area)
SAMPLE_CAP = 256  # max sampled triangles per face and direction
PRECHECK_POINTS = 16  # minimum corner points in the conservative pre-check


CHORD_FACTOR = 0.25  # sagitta ~ l * angle / 8, with a 2x safety margin


def _max_pair_angle(n0: np.ndarray, n1: np.ndarray, n2: np.ndarray) -> np.ndarray:
    c = np.minimum(np.minimum((n0 * n1).sum(-1), (n1 * n2).sum(-1)), (n2 * n0).sum(-1))
    return np.arccos(np.clip(c, -1.0, 1.0))


def pair_evidence(cad: TriangleSet, ref: TriangleSet, ref_allow: np.ndarray, length: float,
                  reject_residual: float = math.inf, quantile: float = QUANTILE,
                  cap: int = SAMPLE_CAP) -> dict[str, float]:
    """Bidirectional evidence that CAD face ``cad`` and reference face ``ref`` are the same
    trimmed surface patch. Distances are normalised by ``length`` (part diagonal, mm).

    Samples (at most ``cap`` triangles per side, evenly strided, area-weighted):

    * corners of sampled reference triangles (exact surface points) -> CAD face:
      ``vert_q``
    * centroids of sampled reference triangles -> CAD face, minus the chord allowance:
      ``fwd_q``
    * centroids of sampled CAD triangles -> reference face, minus the nearest reference
      triangle's chord allowance: ``rev_q``

    The chord allowance of a reference triangle is the larger of ``ref_allow`` (curvature
    seen by the reference mesh itself, :func:`chord_allowance`) and
    ``CHORD_FACTOR * longest_edge * psi``, where ``psi`` is the largest angle between the
    exact CAD normals at the triangle's three corners (the arc the chord spans).

    ``residual`` is the max of the three ``*_q`` values (area-weighted ``quantile``);
    ``residual_max`` the max of the three maxima (diagnostic, sensitive to boundary chord
    error). ``normal_cos`` is the area-weighted mean cosine between reference and outward
    CAD normals; ``area_ratio`` = reference area / CAD area. When ``vert_q`` already
    exceeds ``reject_residual`` the remaining terms are skipped (``early_reject = 1``).
    """
    nan = math.nan
    if len(cad) == 0 or len(ref) == 0:
        return {"vert_q": math.inf, "fwd_q": math.inf, "rev_q": math.inf,
                "residual": math.inf, "residual_max": math.inf, "normal_cos": nan,
                "area_ratio": nan, "early_reject": 0.0}
    cad_n = cad.unit_normals
    ref_l = ref.longest_edges
    allow = np.array(ref_allow, dtype=np.float64, copy=True)
    known = np.zeros(len(ref), bool)
    vert_d: list[np.ndarray] = []

    def corner_pass(ids: np.ndarray) -> None:
        ids = ids[~known[ids]]
        if not len(ids):
            return
        pts = np.concatenate([ref.a[ids], ref.b[ids], ref.c[ids]])
        upts, inv = np.unique(pts, axis=0, return_inverse=True)  # corners are shared
        ud, uj = closest_triangles(upts, cad)
        inv = inv.reshape(-1)
        j = uj[inv]
        m = len(ids)
        vert_d.append(ud)
        psi = _max_pair_angle(cad_n[j[:m]], cad_n[j[m:2 * m]], cad_n[j[2 * m:]])
        allow[ids] = np.maximum(allow[ids], CHORD_FACTOR * ref_l[ids] * psi)
        known[ids] = True

    ri = subsample(len(ref), cap)
    if math.isfinite(reject_residual):
        # Conservative pre-check on a strided subset of the same exact corner points: if
        # more than (1 - quantile) of *all* corners are already known to lie farther than
        # the threshold, the quantile must exceed it, so the pair cannot be supported.
        corners = np.unique(np.concatenate([ref.a[ri], ref.b[ri], ref.c[ri]]), axis=0)
        need = int(math.floor((1.0 - quantile) * len(corners))) + 1
        pre = corners[subsample(len(corners), max(PRECHECK_POINTS, need))]
        pd_, _ = closest_triangles(pre, cad)
        above = int((pd_ / length > reject_residual).sum())
        if above >= need:
            return {"vert_q": math.nan, "fwd_q": nan, "rev_q": nan,
                    "residual": float(np.sort(pd_)[len(pd_) - need] / length),
                    "residual_max": float(pd_.max() / length), "normal_cos": nan,
                    "area_ratio": nan, "early_reject": 1.0}
    corner_pass(ri)
    vd = np.concatenate(vert_d) / length
    vert_q = weighted_quantile(vd, np.ones(len(vd)), quantile)
    if vert_q > reject_residual:
        return {"vert_q": vert_q, "fwd_q": nan, "rev_q": nan, "residual": vert_q,
                "residual_max": float(vd.max()), "normal_cos": nan, "area_ratio": nan,
                "early_reject": 1.0}
    ra_all, ca_all = ref.areas, cad.areas
    ra = ra_all[ri]
    cd, cj = closest_triangles(ref.centroids[ri], cad)
    fe = np.maximum(cd - allow[ri], 0.0) / length
    cosv = (ref.unit_normals[ri] * cad_n[cj]).sum(axis=1)
    normal_cos = float((cosv * ra).sum() / ra.sum()) if ra.sum() > 0 else float(cosv.mean())
    ci = subsample(len(cad), cap)
    ca = ca_all[ci]
    dd, dj = closest_triangles(cad.centroids[ci], ref)
    corner_pass(np.unique(dj))
    re = np.maximum(dd - allow[dj], 0.0) / length
    fwd_q = weighted_quantile(fe, ra, quantile)
    rev_q = weighted_quantile(re, ca, quantile)
    ctot = float(ca_all.sum())
    return {"vert_q": vert_q, "fwd_q": fwd_q, "rev_q": rev_q,
            "residual": max(vert_q, fwd_q, rev_q),
            "residual_max": float(max(vd.max(), fe.max(), re.max())),
            "normal_cos": normal_cos,
            "area_ratio": float(ra_all.sum()) / ctot if ctot > 0 else nan,
            "early_reject": 0.0}


def boxes_overlap(lo1: np.ndarray, hi1: np.ndarray, lo2: np.ndarray, hi2: np.ndarray,
                  margin: float) -> bool:
    return bool(np.all(lo1 - margin <= hi2) and np.all(lo2 - margin <= hi1))
