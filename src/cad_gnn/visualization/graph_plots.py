"""CAD geometry + face-adjacency graph figures (matplotlib, deterministic).

Left panel: the triangulated B-Rep with every face in its own colour and its canonical
face id. Right panel: the face-adjacency multigraph with the *same* node colours; every
shared CAD edge is drawn as its own connection (parallel edges as distinct arcs), coloured
by the Stage 04 convexity class. Colours encode face identity or geometric surface type
only, never operation labels.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import networkx as nx  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyArrowPatch  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Poly3DCollection  # noqa: E402
from torch_geometric.data import Data  # noqa: E402

from cad_gnn.features.bundle import FeatureBundle  # noqa: E402
from cad_gnn.features.schema import CONVEXITY, SCHEMA, SURFACE_TYPES  # noqa: E402

CONVEXITY_COLOURS = {"convex": "#c0392b", "concave": "#2471a3", "smooth": "#7f8c8d",
                     "unknown": "#b7950b"}
SURFACE_COLOURS = dict(zip(SURFACE_TYPES, plt.get_cmap("tab10").colors + ((0.5,) * 3,),
                           strict=False))


def identity_colours(n: int) -> list[tuple[float, float, float]]:
    base = (list(plt.get_cmap("tab20").colors) + list(plt.get_cmap("tab20b").colors)
            + list(plt.get_cmap("tab20c").colors))
    return [to_rgb(base[i % len(base)]) for i in range(n)]


def face_meshes(faces: list, length_scale: float) -> list[tuple[np.ndarray, np.ndarray]]:
    """Triangulate each face (in canonical order) -> list of (vertices, triangles)."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.TopLoc import TopLoc_Location

    out = []
    for f in faces:
        BRepMesh_IncrementalMesh(f, 0.004 * length_scale, False, 0.25, True)
        loc = TopLoc_Location()
        tri = BRep_Tool.Triangulation_s(f, loc)
        if tri is None:
            out.append((np.zeros((0, 3)), np.zeros((0, 3), int)))
            continue
        trsf = loc.Transformation()
        v = np.array([[p.X(), p.Y(), p.Z()] for p in
                      (tri.Node(i).Transformed(trsf) for i in range(1, tri.NbNodes() + 1))])
        t = np.array([tri.Triangle(k).Get() for k in range(1, tri.NbTriangles() + 1)]) - 1
        out.append((v, t))
    return out


def _convexity(edge_attr: np.ndarray) -> list[str]:
    c0 = SCHEMA.edge_names.index("convexity_convex")
    return [CONVEXITY[int(i)] for i in edge_attr[:, c0:c0 + len(CONVEXITY)].argmax(1)]


def _view_dir(elev: float, azim: float) -> np.ndarray:
    e, a = np.radians(elev), np.radians(azim)
    return np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])


def _project(p: np.ndarray, elev: float, azim: float) -> np.ndarray:
    d = _view_dir(elev, azim)
    right = np.cross([0, 0, 1], d)
    right /= np.linalg.norm(right)
    up = np.cross(d, right)
    return np.stack([p @ right, p @ up], 1)


def plot_cad_and_graph(meshes: list[tuple[np.ndarray, np.ndarray]], data: Data,
                       bundle: FeatureBundle, title: str, path: Path,
                       colour_by: str = "identity", elev: float = 24, azim: float = -58,
                       subtitle: str = "") -> None:
    n = int(data.num_nodes)
    if colour_by == "surface":
        st = bundle.node_features[:, :len(SURFACE_TYPES)].argmax(1)
        colours = [to_rgb(SURFACE_COLOURS[SURFACE_TYPES[i]]) for i in st]
    else:
        colours = identity_colours(n)
    dn = {k: i for i, k in enumerate(SCHEMA.node_diagnostics)}
    pts = bundle.node_diagnostics[:, [dn["point_x_mm"], dn["point_y_mm"], dn["point_z_mm"]]]
    normals = bundle.node_features[:, [SCHEMA.node_names.index(k)
                                       for k in ("normal_x", "normal_y", "normal_z")]]

    fig = plt.figure(figsize=(15, 7), dpi=200)
    ax3 = fig.add_subplot(1, 2, 1, projection="3d")
    ax3.computed_zorder = False   # draw face-id labels above the surfaces
    light = _view_dir(elev + 25, azim - 35)
    allv = []
    for i, (v, t) in enumerate(meshes):
        if not len(t):
            continue
        allv.append(v)
        tri = v[t]
        nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
        shade = 0.55 + 0.45 * np.abs(nrm @ light)          # simple two-sided Lambert
        fc = np.clip(np.array(colours[i])[None, :] * shade[:, None], 0, 1)
        poly = Poly3DCollection(tri, facecolors=fc, edgecolors=fc, linewidths=0.2)
        ax3.add_collection3d(poly)
    allv = np.concatenate(allv)
    lo, hi = allv.min(0), allv.max(0)
    c, r = (lo + hi) / 2, (hi - lo).max() / 2 * 1.05
    ax3.set_xlim(c[0] - r, c[0] + r)
    ax3.set_ylim(c[1] - r, c[1] + r)
    ax3.set_zlim(c[2] - r, c[2] + r)
    ax3.set_box_aspect((1, 1, 1))
    ax3.view_init(elev=elev, azim=azim)
    ax3.set_axis_off()
    view = _view_dir(elev, azim)
    for i in range(n):
        front = float(normals[i] @ view) > 0.05
        p = pts[i] + normals[i] * r * 0.03
        ax3.text(*p, str(i), fontsize=8 if front else 6.5, ha="center", va="center",
                 color="black" if front else "#555555", zorder=10,
                 fontweight="bold" if front else "normal",
                 bbox={"boxstyle": "round,pad=0.15", "fc": "white",
                       "ec": "none", "alpha": 0.85 if front else 0.55})
    ax3.set_title("CAD faces (canonical face id; grey = facing away)", fontsize=10)

    # ---- graph panel
    ax = fig.add_subplot(1, 2, 2)
    ei = data.edge_index.numpy()
    conv = _convexity(data.edge_attr.numpy()) if "edge_attr" in data else ["unknown"] * ei.shape[1]
    g = nx.MultiGraph()
    g.add_nodes_from(range(n))
    groups: dict[tuple[int, int], list[int]] = defaultdict(list)
    for k in range(0, ei.shape[1], 2):
        a, b = int(ei[0, k]), int(ei[1, k])
        g.add_edge(a, b)
        groups[(a, b)].append(k)
    init = _project(pts - pts.mean(0), elev, azim)
    init = {i: init[i] / (np.abs(init).max() + 1e-9) for i in range(n)}
    pos = nx.spring_layout(nx.Graph(g), pos=init, seed=0, iterations=60, k=1.6 / np.sqrt(n))
    for (a, b), ks in groups.items():
        m = len(ks)
        for j, k in enumerate(ks):
            rad = 0.0 if m == 1 else (j - (m - 1) / 2) * 0.35
            ax.add_patch(FancyArrowPatch(pos[a], pos[b], connectionstyle=f"arc3,rad={rad}",
                                         arrowstyle="-", color=CONVEXITY_COLOURS[conv[k]],
                                         lw=2.2 if m > 1 else 1.6, alpha=0.9,
                                         shrinkA=11, shrinkB=11, zorder=1))
    xy = np.array([pos[i] for i in range(n)])
    ax.scatter(xy[:, 0], xy[:, 1], s=430, c=colours, edgecolors="black", linewidths=0.8,
               zorder=2)
    for i in range(n):
        lum = np.dot(colours[i], [0.299, 0.587, 0.114])
        ax.text(*xy[i], str(i), ha="center", va="center", fontsize=8, zorder=3,
                color="white" if lum < 0.5 else "black", fontweight="bold")
    pad = 0.15
    ax.set_xlim(xy[:, 0].min() - pad, xy[:, 0].max() + pad)
    ax.set_ylim(xy[:, 1].min() - pad, xy[:, 1].max() + pad)
    ax.set_aspect("equal")
    ax.set_axis_off()
    n_par = sum(1 for ks in groups.values() if len(ks) > 1)
    ax.set_title(f"Face-adjacency graph: {n} nodes, {ei.shape[1] // 2} shared CAD edges "
                 f"({ei.shape[1]} directed), {n_par} parallel pair(s)", fontsize=10)
    handles = [Line2D([], [], color=CONVEXITY_COLOURS[c], lw=2, label=c)
               for c in CONVEXITY if c in set(conv)]
    if colour_by == "surface":
        used = sorted({SURFACE_TYPES[i] for i in
                       bundle.node_features[:, :len(SURFACE_TYPES)].argmax(1)})
        handles += [Line2D([], [], marker="o", ls="", markersize=9, markeredgecolor="black",
                           markerfacecolor=SURFACE_COLOURS[s], label=f"{s} face")
                    for s in used]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.01),
              ncol=min(len(handles), 6), fontsize=8, frameon=False,
              title="edge convexity" + (" / surface type" if colour_by == "surface" else ""),
              title_fontsize=8)
    fig.suptitle(title + (f"\n{subtitle}" if subtitle else ""), fontsize=12)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)
