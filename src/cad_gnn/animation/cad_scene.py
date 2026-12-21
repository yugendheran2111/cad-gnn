"""Render-ready CAD geometry: a per-face split mesh and the CAD boundary edges.

Each B-Rep face gets its own copy of its tessellation vertices, so faces can carry their own
colour and opacity and can be moved apart ("exploded") along their own direction without
deforming their true 3-D shape. Normals are computed per face (smooth within a face, crisp
between faces). Boundary edges are the CAD edges from the B-Rep (seams excluded), never
triangulation edges.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cad_gnn.animation.data import AnimationData


@dataclass
class CadGeometry:
    points: np.ndarray        # (P, 3) split vertices
    normals: np.ndarray       # (P, 3)
    point_face: np.ndarray    # (P,) owning face
    cells: np.ndarray         # VTK cell array for triangles
    cell_face: np.ndarray     # (T,) owning face of each triangle
    explode_dir: np.ndarray   # (n, 3) unit direction per face
    edge_points: list[np.ndarray]   # CAD edge polylines
    edge_faces: np.ndarray    # (E, 2) the two faces of each polyline (for explode)
    edge_rank: np.ndarray     # (E,) reveal order in [0, 1)


def build_cad_geometry(data: AnimationData) -> CadGeometry:
    import pyvista as pv

    n = data.num_faces
    pts, cells, cell_face, point_face = [], [], [], []
    base = 0
    for f in range(n):
        tri = data.triangles[data.tri_face == f]
        uniq, inv = np.unique(tri.ravel(), return_inverse=True)
        pts.append(data.points[uniq])
        point_face.append(np.full(len(uniq), f))
        local = inv.reshape(-1, 3) + base
        cells.append(np.hstack([np.full((len(local), 1), 3), local]))
        cell_face.append(np.full(len(local), f))
        base += len(uniq)
    points = np.concatenate(pts)
    cells_arr = np.concatenate(cells).ravel()
    mesh = pv.PolyData(points, cells_arr).compute_normals(
        cell_normals=False, point_normals=True, split_vertices=False,
        consistent_normals=False, auto_orient_normals=False)
    radial = data.anchors - data.centre
    radial /= np.linalg.norm(radial, axis=1, keepdims=True) + 1e-12
    d = data.face_normals + 0.6 * radial
    d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-12
    # Each boundary polyline belongs to the two faces that share the CAD edge.
    pair_of = {int(e): data.shared_edges[i] for i, e in enumerate(data.shared_edge_ids)}
    ef = np.array([pair_of.get(int(e), (0, 0)) for e in data.edge_ids], np.int64)
    # Reveal order: a sweep along the part's long axis then height (a scanning effect).
    mids = np.array([p.mean(0) for p in data.edge_polylines])
    key = (mids[:, 0] - mids[:, 0].min()) + 0.35 * (mids[:, 2] - mids[:, 2].min())
    rank = np.empty(len(key))
    rank[np.argsort(key, kind="stable")] = np.arange(len(key)) / max(len(key), 1)
    return CadGeometry(points, np.asarray(mesh.point_data["Normals"]),
                       np.concatenate(point_face), cells_arr, np.concatenate(cell_face), d,
                       data.edge_polylines, ef, rank)


def partial_polyline(p: np.ndarray, frac: float) -> np.ndarray:
    """The first ``frac`` (by arc length) of a polyline."""
    if frac >= 1:
        return p
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    cum = np.concatenate([[0], np.cumsum(seg)])
    target = frac * cum[-1]
    k = int(np.searchsorted(cum, target, side="right"))
    if k <= 0:
        return p[:1]
    if k >= len(p):
        return p
    w = (target - cum[k - 1]) / max(seg[k - 1], 1e-12)
    return np.vstack([p[:k], p[k - 1] + w * (p[k] - p[k - 1])])
