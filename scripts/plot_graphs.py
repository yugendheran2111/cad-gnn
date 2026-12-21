"""Render CAD geometry next to its face-adjacency graph (Stage 05 figures).

    results/plots/cube_graph.png             synthetic cube: 6 nodes, 12 shared edges
    results/plots/cad_graph_example.png      real part with 10-25 faces
    results/plots/parallel_edges_example.png real part with parallel shared edges

Features and graphs come from the feature store; only the geometry for drawing is
re-imported from the verified ZIP (into a temporary file that is deleted afterwards). Each
figure is checked for correspondence: re-imported face count and per-face mesh area must
match the stored bundle before anything is drawn.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from cad_gnn.cad.batch_validation import TOP_DIR
from cad_gnn.features.schema import SCHEMA, SURFACE_TYPES
from cad_gnn.features.store import default_store_path
from cad_gnn.graph.build import bundle_to_data
from cad_gnn.graph.dataset import CADGraphDataset
from cad_gnn.utils.config import load_config, project_relative, resolve_path
from cad_gnn.visualization.graph_plots import face_meshes, plot_cad_and_graph


def mesh_area(v: np.ndarray, t: np.ndarray) -> float:
    if not len(t):
        return 0.0
    a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
    return float(0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1).sum())


def check_meshes(meshes: list, bundle, part_id: str) -> float:  # noqa: ANN001
    if len(meshes) != bundle.num_faces:
        raise SystemExit(f"{part_id}: {len(meshes)} faces re-imported, bundle has "
                         f"{bundle.num_faces}")
    area = bundle.node_diagnostics[:, SCHEMA.node_diagnostics.index("area_mm2")]
    mesh = np.array([mesh_area(v, t) for v, t in meshes])
    rel = np.abs(mesh - area) / np.maximum(area, 1e-12)
    if rel.max() > 0.05:
        raise SystemExit(f"{part_id}: face mesh areas disagree with bundle (max rel "
                         f"{rel.max():.3f}); refusing to draw a mismatched figure")
    return float(rel.max())


def real_part(ds: CADGraphDataset, part_id: str, archive: Path, rel_step: str,
              out: Path, title: str) -> dict:
    from cad_gnn.cad.step_reader import read_step
    from cad_gnn.cad.topology import extract_topology

    bundle = ds.bundle(part_id)
    with tempfile.TemporaryDirectory(prefix="cad_gnn_plot_") as tmp:
        path = Path(tmp) / "part.stp"
        with zipfile.ZipFile(archive) as zf:
            path.write_bytes(zf.read(f"{TOP_DIR}/{rel_step}"))
        topo = extract_topology(read_step(path).shape, part_id)
        meshes = face_meshes(topo.faces, bundle.metadata["length_scale_mm"])
    err = check_meshes(meshes, bundle, part_id)
    data = bundle_to_data(bundle)
    st = bundle.node_features[:, :len(SURFACE_TYPES)].argmax(1)
    kinds = ", ".join(f"{np.sum(st == i)} {s}" for i, s in enumerate(SURFACE_TYPES)
                      if np.sum(st == i))
    plot_cad_and_graph(meshes, data, bundle, title, out,
                       subtitle=f"{part_id}  |  faces: {kinds}")
    return {"part_id": part_id, "faces": bundle.num_faces, "cad_edges": bundle.num_edges,
            "max_rel_mesh_area_error": round(err, 5), "path": project_relative(out)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--example", default=None, help="Part id for cad_graph_example.png")
    ap.add_argument("--parallel", default=None, help="Part id for parallel_edges_example.png")
    args = ap.parse_args()
    cfg = load_config()
    seed = args.seed if args.seed is not None else int(cfg["project"]["seed"])
    raw = resolve_path(cfg["dataset"]["raw_dir"])
    archive = raw / "downloads" / f"{TOP_DIR}.zip"
    plots, metrics = resolve_path("results/plots"), resolve_path("results/metrics")
    store = default_store_path(resolve_path(cfg["dataset"]["processed_dir"]))
    ds = CADGraphDataset(store)
    manifest = pd.read_csv(metrics / "dataset_manifest.csv", dtype={"part_id": str})
    rel = dict(zip(manifest["part_id"], manifest["step_path"].str.split(f"{TOP_DIR}/", n=1)
                   .str[1], strict=True))
    report: dict = {}

    # ---- synthetic cube
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox

    from cad_gnn.cad.topology import extract_topology
    from cad_gnn.features.extract import extract_features

    topo = extract_topology(BRepPrimAPI_MakeBox(20.0, 20.0, 20.0).Shape(), "synthetic_cube")
    cube = extract_features(topo)
    meshes = face_meshes(topo.faces, cube.metadata["length_scale_mm"])
    check_meshes(meshes, cube, "synthetic_cube")
    plot_cad_and_graph(meshes, bundle_to_data(cube), cube,
                       "Synthetic cube: 6 faces -> 6 nodes, 12 shared edges -> 24 directed "
                       "edges", plots / "cube_graph.png",
                       subtitle="all 12 edges convex (theta = +90 deg)")
    report["cube"] = {"faces": 6, "cad_edges": cube.num_edges}

    # ---- choose real examples deterministically from stored records
    rng = np.random.default_rng(seed)
    recs = pd.DataFrame([ds.record(p) for p in ds.part_ids])
    conv = recs["convexity_counts"].apply(lambda d: d or {})
    simple = recs[(recs.num_faces.between(12, 20)) & (recs.isolated_faces == 0)
                  & (recs.multi_edge_face_pairs == 0) & (recs.num_shells == 1)
                  & (conv.apply(lambda d: d.get("concave", 0) >= 2 and d.get("smooth", 0) >= 1))
                  & (recs.brepcheck_valid == True)]  # noqa: E712
    def compact(cands: pd.Series, min_frac: float) -> str:
        """First part (seeded order) with a compact box and no tiny faces (readable)."""
        af = SCHEMA.node_names.index("area_fraction")
        for pid in rng.permutation(sorted(cands)):
            bd = ds.bundle(str(pid))
            ext = np.subtract(bd.metadata["bbox_max_mm"], bd.metadata["bbox_min_mm"])
            if ext.max() / max(ext.min(), 1e-9) <= 2.5 and \
                    bd.node_features[:, af].min() >= min_frac:
                return str(pid)
        raise SystemExit("no readable candidate found")

    example = args.example or compact(simple.part_id, 0.004)
    par = recs[(recs.num_faces.between(6, 14)) & (recs.multi_edge_face_pairs >= 1)
               & (recs.num_shells == 1) & (recs.brepcheck_valid == True)]  # noqa: E712
    parallel = args.parallel or compact(par.part_id, 0.002)
    report["example"] = real_part(ds, example, archive, rel[example],
                                  plots / "cad_graph_example.png",
                                  "Real CAD part (Fusion 360 Gallery) and its face-adjacency "
                                  "graph")
    report["parallel"] = real_part(ds, parallel, archive, rel[parallel],
                                   plots / "parallel_edges_example.png",
                                   "Parallel shared edges: one face pair joined by several "
                                   "CAD edges -> several graph edges")
    report["selection"] = {"seed": seed, "example_candidates": int(len(simple)),
                           "parallel_candidates": int(len(par)),
                           "rule": "seeded order; bbox aspect <= 2.5; no tiny faces"}
    (metrics / "graph_plot_examples.json").write_text(json.dumps(report, indent=2),
                                                      encoding="utf-8")
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
