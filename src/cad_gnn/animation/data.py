"""Everything the animation shows, computed once from the real pipeline and cached.

Sources (nothing is hand-assigned):
- geometry, topology, features and predictions: ``process_step`` -> ``run_predictions``
  on ``assets/cad_models/mounting_bracket.step`` with the frozen deployment model;
- graph-node positions: ``cad_gnn.viewer.scene.face_anchor_points`` (same as the viewer);
- hidden node states: forward hooks on the deployed ``FaceGINE`` (encoder + 3 blocks);
- query answers: the real rule-based ``QueryEngine`` over an off-screen viewer scene;
- experimental results: cached Stage 07/10 summaries (no evaluation is re-run).

:func:`verify` checks the facts the video states against these sources before rendering.
"""

from __future__ import annotations

import csv
import hashlib
import json
import pickle
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from cad_gnn.utils.config import resolve_path

STEP = "assets/cad_models/mounting_bracket.step"
CACHE = "data/cache/animation/bracket_animation_data.pkl"
CACHE_VERSION = 5
QUERIES = ("Show cylindrical cut faces", "Show fillets")
# Direction from the part towards the default isometric camera (viewer preset).
ISO_VIEW = np.array([1.0, -1.0, 0.85])


@dataclass
class AnimationData:
    # geometry (millimetres)
    points: np.ndarray                 # (P, 3) tessellation vertices
    triangles: np.ndarray              # (T, 3)
    tri_face: np.ndarray               # (T,) CAD face of every triangle
    edge_polylines: list[np.ndarray]   # CAD boundary edges (no seams, no triangulation)
    edge_ids: np.ndarray               # CAD edge id of every polyline
    bounds: tuple[float, ...]
    centre: np.ndarray
    # topology / graph
    num_faces: int
    shared_edges: np.ndarray           # (m, 2) face pairs, one row per shared CAD edge
    shared_edge_ids: np.ndarray        # (m,) CAD edge id of each pair
    directed_edges: int
    anchors: np.ndarray                # (n, 3) node position on each face
    face_normals: np.ndarray           # (n, 3) area-weighted mean outward normal
    surface_types: list[str]           # per face
    # model
    class_names: list[str]
    predicted: np.ndarray              # (n,) class id
    top_score: np.ndarray              # (n,)
    hidden: list[np.ndarray]           # encoder + 3 block outputs, each (n, 64)
    num_parameters: int
    node_dim: int
    edge_dim: int
    hidden_dim: int
    num_layers: int
    model_label: str
    # feature examples (real values)
    focus_node: int
    focus_edge: int                    # row in shared_edges
    node_example: dict[str, Any]
    edge_example: dict[str, Any]
    node_vector: np.ndarray            # (node_dim,) normalised model input of focus node
    edge_vector: np.ndarray            # (edge_dim,) normalised model input of focus edge
    # message passing
    mp_centre: int
    hops: list[list[int]]              # hop 1..3 neighbourhoods of mp_centre (new nodes)
    # queries (real engine)
    queries: list[dict[str, Any]]
    # results (cached Stage 07/10)
    results: dict[str, Any]
    provenance: dict[str, Any] = field(default_factory=dict)

    @property
    def neighbours(self) -> list[list[int]]:
        nb: list[set[int]] = [set() for _ in range(self.num_faces)]
        for a, b in self.shared_edges:
            nb[int(a)].add(int(b))
            nb[int(b)].add(int(a))
        return [sorted(s) for s in nb]


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def bfs_hops(neighbours: list[list[int]], centre: int, depth: int = 3) -> list[list[int]]:
    """Nodes first reached at hop 1..depth from ``centre`` (the k-layer receptive field)."""
    seen = {centre}
    frontier = deque([centre])
    hops: list[list[int]] = []
    for _ in range(depth):
        nxt: list[int] = []
        for _i in range(len(frontier)):
            u = frontier.popleft()
            for v in neighbours[u]:
                if v not in seen:
                    seen.add(v)
                    nxt.append(v)
        hops.append(sorted(nxt))
        frontier.extend(nxt)
    return hops


def _metrics() -> dict[str, Any]:
    rows = list(csv.DictReader(resolve_path("results/evaluation/test_summary.csv").open(
        encoding="utf-8")))
    get = {(r["subset"], r["experiment"]): r for r in rows}
    off = {k: get[("official", k)] for k in ("A", "C", "D")}
    prep = json.loads(resolve_path("results/metrics/dataset_preparation_summary.json")
                      .read_text(encoding="utf-8"))
    abl = json.loads(resolve_path("results/ablation/ablation_summary.json")
                     .read_text(encoding="utf-8"))
    mlp, gin, gine = (float(off[k]["macro_f1_mean"]) for k in ("A", "C", "D"))
    return {
        "source": "results/evaluation/test_summary.csv (official eligible test split, "
                  "mean of 3 seeds)",
        "test_parts": int(off["D"]["parts"]),
        "test_faces": int(off["D"]["faces"]),
        "seeds": int(off["D"]["seeds"]),
        "macro_f1": {"Face-only MLP": mlp, "Adjacency-only GIN": gin, "Edge-aware GINE": gine},
        "gine_accuracy": float(off["D"]["accuracy_mean"]),
        "relative_improvement_vs_mlp": (gine - mlp) / mlp,
        "unseen_design_macro_f1": float(get[("unseen_design", "D")]["macro_f1_mean"]),
        "unseen_design_parts": int(get[("unseen_design", "D")]["parts"]),
        "eligible_parts": int(prep["totals"]["eligible_parts"]),
        "eligible_faces": int(prep["totals"]["eligible_faces"]),
        "experiments": len(abl["experiments"]) * len(abl["seeds"]),
    }


def _hidden_states(rec: Any, bundle: Any) -> tuple[list[np.ndarray], Any]:
    import torch

    x, ei, ea = rec.graph_inputs(bundle)
    states: list[np.ndarray] = []
    hooks = [rec.model.encoder.register_forward_hook(
        lambda _m, _i, o: states.append(o.detach().cpu().numpy().copy()))]
    for blk in rec.model.blocks:
        hooks.append(blk.register_forward_hook(
            lambda _m, _i, o: states.append(o.detach().cpu().numpy().copy())))
    with torch.no_grad():
        rec.model(x, ei, ea)
    for h in hooks:
        h.remove()
    return states, (x, ei, ea)


def _real_queries(res: Any) -> list[dict[str, Any]]:
    import pyvista as pv

    from cad_gnn.queries import QueryEngine, ViewerController
    from cad_gnn.viewer.scene import CadScene

    pl = pv.Plotter(off_screen=True, window_size=(640, 360))
    try:
        scene = CadScene(pl)
        scene.load(res)
        eng = QueryEngine(ViewerController(scene))
        out = []
        for q in QUERIES:
            r = eng.ask(q)
            out.append({"query": q, "ok": bool(r.ok), "count": r.count,
                        "faces": [int(f) for f in r.faces], "message": r.message})
            eng.ask("Reset everything")
        return out
    finally:
        pl.close()


def build(step: str | Path = STEP, device: str = "cpu") -> AnimationData:
    import pyvista as pv

    from cad_gnn.features.schema import SCHEMA
    from cad_gnn.inference.pipeline import infer_step
    from cad_gnn.inference.predictor import FeatureRecognizer
    from cad_gnn.viewer.scene import face_anchor_points

    rec = FeatureRecognizer(device=device)
    res = infer_step(resolve_path(step), rec)
    p, b, pred = res.payload, res.bundle, res.predictions
    n = res.num_faces
    tri = p.triangles.astype(np.int64)
    mesh = pv.PolyData(p.points.astype(np.float64),
                       np.hstack([np.full((len(tri), 1), 3), tri]).ravel())
    owner = np.asarray(p.tri_face)
    order = np.argsort(owner, kind="stable")
    cuts = np.searchsorted(owner[order], np.arange(n + 1))
    face_tris = [order[cuts[i]:cuts[i + 1]] for i in range(n)]
    anchors = face_anchor_points(mesh, face_tris, n)
    # Area-weighted mean outward normal per face (triangle winding is outward).
    v = mesh.points[tri]
    cross = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
    fn = np.zeros((n, 3))
    np.add.at(fn, owner, cross)
    fn /= np.linalg.norm(fn, axis=1, keepdims=True) + 1e-12
    # CAD boundary edges as polylines, seams excluded (they are not face boundaries).
    seam = np.asarray(p.edge_is_seam, bool)
    polys, pids = [], []
    for i, eid in enumerate(p.edge_ids):
        if seam[int(eid)]:
            continue
        a, c = int(p.edge_offsets[i]), int(p.edge_offsets[i + 1])
        polys.append(np.asarray(p.edge_points[a:c], float))
        pids.append(int(eid))
    names_n = SCHEMA.node_names
    names_e = SCHEMA.edge_names
    surf_cols = [i for i, s in enumerate(names_n) if s.startswith("surf_")]
    surface_types = [names_n[surf_cols[int(np.argmax(b.node_features[f, surf_cols]))]][5:]
                     for f in range(n)]
    hidden, (x, ei, ea) = _hidden_states(rec, b)
    nb: list[set[int]] = [set() for _ in range(n)]
    for a, c in b.edge_faces:
        nb[int(a)].add(int(c))
        nb[int(c)].add(int(a))
    neighbours = [sorted(s) for s in nb]
    # Message-passing centre (deterministic, readable): among confidently predicted faces
    # (top score >= 0.8) that face the default isometric camera, the one whose smallest hop
    # (1, 2 or 3) is largest, so every layer visibly adds context; ties: higher score.
    scores = np.asarray(pred.top_score, float)
    iso = ISO_VIEW / np.linalg.norm(ISO_VIEW)
    candidates = [f for f in range(n) if scores[f] >= 0.8 and fn[f] @ iso >= 0.3]

    def field_size(f: int) -> tuple[int, float, int]:
        return (min(len(k) for k in bfs_hops(neighbours, f)), float(scores[f]), -f)
    centre = max(candidates, key=field_size)
    hops = bfs_hops(neighbours, centre)
    # Feature examples: the centre node and its first shared edge.
    focus_node = centre
    rows = [i for i, (a, c) in enumerate(b.edge_faces) if focus_node in (int(a), int(c))]
    # Focus edge: a concave edge if the node has one (the context that separates cuts from
    # extrusions), then the longest.
    conc = SCHEMA.edge_names.index("convexity_concave")
    leng = SCHEMA.edge_names.index("length_over_diag")
    focus_edge = max(rows, key=lambda r: (b.edge_features[r, conc], b.edge_features[r, leng],
                                          -r))
    nd = dict(zip(SCHEMA.node_diagnostics, b.node_diagnostics[focus_node], strict=True))
    ed = dict(zip(SCHEMA.edge_diagnostics, b.edge_diagnostics[focus_edge], strict=True))
    nf = dict(zip(names_n, b.node_features[focus_node], strict=True))
    ef = dict(zip(names_e, b.edge_features[focus_edge], strict=True))
    curve_cols = [s for s in names_e if s.startswith("curve_")]
    conv_cols = [s for s in names_e if s.startswith("convexity_")]
    node_example = {
        "face": focus_node, "surface_type": surface_types[focus_node],
        "area_mm2": float(nd["area_mm2"]), "area_fraction": float(nf["area_fraction"]),
        "centroid_mm": [float(nd[f"centroid_{k}_mm"]) for k in "xyz"],
        "normal": [float(nf[f"normal_{k}"]) for k in "xyz"],
        "k_min_per_mm": float(nd["k_min_per_mm"]), "k_max_per_mm": float(nd["k_max_per_mm"]),
        "curvature_valid": bool(nf["curvature_valid"]),
    }
    edge_example = {
        "edge_row": focus_edge, "cad_edge_id": int(b.edge_ids[focus_edge]),
        "faces": [int(v) for v in b.edge_faces[focus_edge]],
        "curve_type": max(curve_cols, key=lambda s: ef[s])[6:],
        "length_mm": float(ed["length_mm"]), "length_over_diag": float(ef["length_over_diag"]),
        "dihedral_deg": float(np.degrees(ed["theta_mean_rad"])),
        "convexity": max(conv_cols, key=lambda s: ef[s])[10:],
        "tangent": bool(ef["tangent"]),
    }
    a0, c0 = (int(v) for v in b.edge_faces[focus_edge])
    ein = ei.cpu().numpy()
    col = int(np.flatnonzero((ein[0] == a0) & (ein[1] == c0))[0])
    man = rec.manifest
    data = AnimationData(
        points=mesh.points.copy(), triangles=tri, tri_face=owner.astype(np.int64),
        edge_polylines=polys, edge_ids=np.asarray(pids), bounds=tuple(mesh.bounds),
        centre=np.asarray(mesh.center, float), num_faces=n,
        shared_edges=np.asarray(b.edge_faces, np.int64),
        shared_edge_ids=np.asarray(b.edge_ids, np.int64),
        directed_edges=int(ei.shape[1]), anchors=anchors, face_normals=fn,
        surface_types=surface_types, class_names=list(pred.class_names),
        predicted=np.asarray(pred.predicted, np.int64),
        top_score=np.asarray(pred.top_score, float), hidden=hidden,
        num_parameters=int(rec.num_parameters), node_dim=int(x.shape[1]),
        edge_dim=int(ea.shape[1]), hidden_dim=int(hidden[0].shape[1]),
        num_layers=len(rec.model.blocks), model_label=str(man.model_label),
        focus_node=focus_node, focus_edge=focus_edge, node_example=node_example,
        edge_example=edge_example, node_vector=x.cpu().numpy()[focus_node].copy(),
        edge_vector=ea.cpu().numpy()[col].copy(), mp_centre=centre, hops=hops,
        queries=_real_queries(res), results=_metrics(),
        provenance={"step": STEP, "step_sha256": _sha(resolve_path(step)),
                    "checkpoint_sha256": man.checkpoint_sha256,
                    "cache_version": CACHE_VERSION})
    return data


def load(rebuild: bool = False, device: str = "cpu") -> AnimationData:
    """Cached :func:`build`; rebuilt when the STEP file or the checkpoint changes."""
    from cad_gnn.inference.manifest import load_manifest

    path = resolve_path(CACHE)
    key = {"step_sha256": _sha(resolve_path(STEP)),
           "checkpoint_sha256": load_manifest().checkpoint_sha256,
           "cache_version": CACHE_VERSION}
    if path.exists() and not rebuild:
        with path.open("rb") as fh:
            data = pickle.load(fh)
        if all(data.provenance.get(k) == v for k, v in key.items()):
            return data
    data = build(device=device)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        pickle.dump(data, fh)
    return data


EXPECTED = {
    "faces": 61, "shared_edges": 145, "directed_edges": 290,
    "counts": {"ExtrudeSide": 6, "ExtrudeEnd": 3, "CutSide": 17, "CutEnd": 5, "Fillet": 13,
               "Chamfer": 17, "RevolveSide": 0, "RevolveEnd": 0},
    "node_dim": 23, "edge_dim": 21, "hidden_dim": 64, "num_layers": 3,
    "parameters": 35787, "classes": 8,
    "queries": {"Show cylindrical cut faces": 11, "Show fillets": 13},
}


def class_counts(data: AnimationData) -> dict[str, int]:
    c = np.bincount(data.predicted, minlength=len(data.class_names))
    return {name: int(c[i]) for i, name in enumerate(data.class_names)}


def verify(data: AnimationData) -> dict[str, Any]:
    """Compare every stated fact with the measured data; raise on any mismatch."""
    got = {
        "faces": data.num_faces, "shared_edges": len(data.shared_edges),
        "directed_edges": data.directed_edges, "counts": class_counts(data),
        "node_dim": data.node_dim, "edge_dim": data.edge_dim, "hidden_dim": data.hidden_dim,
        "num_layers": data.num_layers, "parameters": data.num_parameters,
        "classes": len(data.class_names),
        "queries": {q["query"]: q["count"] for q in data.queries},
    }
    bad = {k: (got[k], v) for k, v in EXPECTED.items() if got[k] != v}
    if bad:
        raise ValueError(f"animation facts differ from the measured data: {bad}")
    if not all(q["ok"] for q in data.queries):
        raise ValueError("a demo query failed in the real engine")
    if 2 * len(data.shared_edges) != data.directed_edges:
        raise ValueError("directed edges are not twice the shared CAD edges")
    if not np.isfinite(data.anchors).all():
        raise ValueError("a face has no graph-node position")
    return got
