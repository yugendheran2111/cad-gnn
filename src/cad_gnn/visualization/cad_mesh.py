"""Render tessellation of canonical B-Rep faces and edges (OCP -> numpy).

Every triangle carries the canonical id of the B-Rep face it came from (``tri_face``), and
every edge polyline the canonical id of its CAD edge, so a rendered pick always maps back
to the original topology. Faces are meshed in place (placement transforms applied,
reversed faces flipped so normals point outward); degenerate triangles are dropped.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

MESH_QUALITY: dict[str, tuple[float, float]] = {
    # name: (linear deflection relative to the bounding-box diagonal, angular deflection rad)
    "draft": (0.004, 0.5),
    "standard": (0.0015, 0.3),
    "fine": (0.0006, 0.2),
}


@dataclass
class FaceMesh:
    points: np.ndarray      # (P, 3) float64, model units
    triangles: np.ndarray   # (T, 3) int32 into points
    tri_face: np.ndarray    # (T,) int32 canonical face id per triangle
    unmeshed_faces: list[int] = field(default_factory=list)
    dropped_degenerate: int = 0


@dataclass
class EdgeLines:
    points: np.ndarray      # (Q, 3) float64
    offsets: np.ndarray     # (L + 1,) int64 polyline starts into points
    edge_ids: np.ndarray    # (L,) int32 canonical CAD edge id per polyline


def bbox_diagonal(shape) -> float:
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib

    box = Bnd_Box()
    BRepBndLib.Add_s(shape, box)
    if box.IsVoid():
        return 1.0
    xmin, ymin, zmin, xmax, ymax, zmax = box.Get()
    d = float(np.linalg.norm([xmax - xmin, ymax - ymin, zmax - zmin]))
    return d if np.isfinite(d) and d > 0 else 1.0


def tessellate_faces(shape, faces: list, quality: str = "standard",
                     diag: float | None = None) -> FaceMesh:
    """Mesh ``shape`` once, then collect each canonical face's triangles."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.TopAbs import TopAbs_REVERSED
    from OCP.TopLoc import TopLoc_Location

    rel, ang = MESH_QUALITY[quality]
    diag = diag or bbox_diagonal(shape)
    BRepMesh_IncrementalMesh(shape, rel * diag, False, ang, True)
    pts: list[np.ndarray] = []
    tris: list[np.ndarray] = []
    owner: list[np.ndarray] = []
    unmeshed: list[int] = []
    dropped = 0
    base = 0
    for fid, f in enumerate(faces):
        loc = TopLoc_Location()
        tri = BRep_Tool.Triangulation_s(f, loc)
        if tri is None or tri.NbTriangles() == 0:
            unmeshed.append(fid)
            continue
        trsf = loc.Transformation()
        v = np.array([[p.X(), p.Y(), p.Z()] for p in
                      (tri.Node(i).Transformed(trsf) for i in range(1, tri.NbNodes() + 1))],
                     dtype=np.float64)
        t = np.array([tri.Triangle(k).Get() for k in range(1, tri.NbTriangles() + 1)],
                     dtype=np.int64) - 1
        if f.Orientation() == TopAbs_REVERSED:
            t = t[:, [0, 2, 1]]
        # Degenerate triangles: repeated vertices or (near-)zero area.
        a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
        area2 = np.linalg.norm(np.cross(b - a, c - a), axis=1)
        ok = (t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2]) & \
            (area2 > (1e-12 * diag * diag))
        dropped += int((~ok).sum())
        t = t[ok]
        if len(t) == 0:
            unmeshed.append(fid)
            continue
        pts.append(v)
        tris.append(t + base)
        owner.append(np.full(len(t), fid, dtype=np.int32))
        base += len(v)
    if not tris:
        return FaceMesh(np.zeros((0, 3)), np.zeros((0, 3), np.int32), np.zeros(0, np.int32),
                        unmeshed, dropped)
    return FaceMesh(np.concatenate(pts), np.concatenate(tris).astype(np.int32),
                    np.concatenate(owner), unmeshed, dropped)


def discretize_edges(edges: list, skip: list[bool] | None = None, diag: float = 1.0,
                     quality: str = "standard") -> EdgeLines:
    """Polyline per canonical CAD edge (curve discretisation, independent of the mesh)."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.GCPnts import GCPnts_TangentialDeflection

    rel, ang = MESH_QUALITY[quality]
    pts: list[np.ndarray] = []
    offsets = [0]
    ids: list[int] = []
    for eid, e in enumerate(edges):
        if (skip is not None and skip[eid]) or BRep_Tool.Degenerated_s(e):
            continue
        try:
            curve = BRepAdaptor_Curve(e)
            disc = GCPnts_TangentialDeflection(curve, ang, rel * diag)
            n = disc.NbPoints()
            if n < 2:
                continue
            p = np.array([[q.X(), q.Y(), q.Z()] for q in
                          (disc.Value(i) for i in range(1, n + 1))])
        except Exception:  # noqa: BLE001 - an odd curve must not stop the part
            continue
        pts.append(p)
        offsets.append(offsets[-1] + len(p))
        ids.append(eid)
    if not pts:
        return EdgeLines(np.zeros((0, 3)), np.zeros(1, np.int64), np.zeros(0, np.int32))
    return EdgeLines(np.concatenate(pts), np.asarray(offsets, np.int64),
                     np.asarray(ids, np.int32))
