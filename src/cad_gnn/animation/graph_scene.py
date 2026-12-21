"""Spatial face-adjacency graph: node positions, curved edges and message pulses.

Nodes sit at the viewer's graph anchors (one point on every CAD face). Every shared CAD edge
is drawn once as a quadratic Bezier arc between its two face nodes, bowed away from the part
so arcs do not cut through the solid; parallel shared edges between the same pair of faces
get separate arcs with alternating offsets, so multiplicity is preserved. Directed messaging
(two directed graph edges per shared edge) is shown by pulses travelling along these arcs.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cad_gnn.animation.data import AnimationData


@dataclass
class GraphGeometry:
    anchors: np.ndarray       # (n, 3) node positions on the faces
    expanded: np.ndarray      # (n, 3) slightly expanded layout (same topology)
    pairs: np.ndarray         # (m, 2) one row per shared CAD edge
    control: np.ndarray       # (m, 3) Bezier control points (for the anchor layout)
    multiplicity: np.ndarray  # (m,) index of this edge among parallel edges of its pair
    grow_order: np.ndarray    # (m,) reveal order in [0, 1) (breadth-first wave)


def build_graph_geometry(data: AnimationData, expand: float = 1.16,
                         lift: float = 1.2) -> GraphGeometry:
    anchors = data.anchors + lift * data.face_normals   # just above the surface
    expanded = data.centre + (anchors - data.centre) * expand
    pairs = np.asarray(data.shared_edges, np.int64)
    seen: dict[tuple[int, int], int] = {}
    mult = np.zeros(len(pairs), np.int64)
    for i, (a, b) in enumerate(pairs):
        key = (int(a), int(b))
        mult[i] = seen.get(key, 0)
        seen[key] = mult[i] + 1
    # Breadth-first growth from the largest face for a coherent wave.
    nb = data.neighbours
    root = int(np.argmax([len(x) for x in nb]))
    dist = np.full(data.num_faces, 10**6)
    dist[root] = 0
    queue = [root]
    for u in queue:
        for v in nb[u]:
            if dist[v] > dist[u] + 1:
                dist[v] = dist[u] + 1
                queue.append(v)
    key = dist[pairs].min(1) + 0.01 * np.arange(len(pairs)) / len(pairs)
    order = np.empty(len(pairs))
    order[np.argsort(key, kind="stable")] = np.arange(len(pairs)) / len(pairs)
    g = GraphGeometry(anchors, expanded, pairs, np.zeros((len(pairs), 3)), mult, order)
    g.control = control_points(g, anchors, data.centre)
    return g


def control_points(g: GraphGeometry, nodes: np.ndarray, centre: np.ndarray) -> np.ndarray:
    p0, p1 = nodes[g.pairs[:, 0]], nodes[g.pairs[:, 1]]
    mid = 0.5 * (p0 + p1)
    length = np.linalg.norm(p1 - p0, axis=1, keepdims=True)
    out = mid - centre
    out /= np.linalg.norm(out, axis=1, keepdims=True) + 1e-12
    side = np.cross(p1 - p0, out)
    side /= np.linalg.norm(side, axis=1, keepdims=True) + 1e-12
    k = g.multiplicity[:, None]
    sign = np.where(k % 2 == 1, 1.0, -1.0)
    offset = np.where(k > 0, sign * ((k + 1) // 2) * 0.22 * length, 0.0)
    return mid + 0.14 * length * out + offset * side


def bezier(p0: np.ndarray, c: np.ndarray, p1: np.ndarray, s: np.ndarray) -> np.ndarray:
    s = np.asarray(s, float)[..., None]
    return (1 - s) ** 2 * p0 + 2 * (1 - s) * s * c + s**2 * p1


def node_positions(g: GraphGeometry, expand_blend: float) -> np.ndarray:
    return g.anchors + expand_blend * (g.expanded - g.anchors)


def curve_points(g: GraphGeometry, nodes: np.ndarray, centre: np.ndarray, i: int,
                 frac: float = 1.0, samples: int = 16) -> np.ndarray:
    ctrl = control_points(g, nodes, centre)[i]
    s = np.linspace(0.0, max(frac, 1e-3), samples)
    a, b = g.pairs[i]
    return bezier(nodes[a], ctrl, nodes[b], s)


def pulse_point(g: GraphGeometry, nodes: np.ndarray, ctrl: np.ndarray, i: int,
                source: int, s: float) -> np.ndarray:
    """Position at fraction ``s`` along shared edge ``i``, travelling away from ``source``."""
    a, b = g.pairs[i]
    if int(source) == int(b):
        return bezier(nodes[b], ctrl[i], nodes[a], np.array([s]))[0]
    return bezier(nodes[a], ctrl[i], nodes[b], np.array([s]))[0]
