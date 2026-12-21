"""Extract Stage 04 face/shared-edge features for the Fusion 360 Gallery dataset.

Every part is imported with the Stage 03 reader, its topology extracted and a
:class:`FeatureBundle` computed in a crash-isolated worker (Stage 03 ``Runner``). Bundles are
cached as compressed ``.npz`` blobs in one versioned SQLite store
(``data/processed/features/features_v<schema>.sqlite``); reports are regenerated from it:

    results/metrics/feature_summary.json     aggregate statistics, checks, timing, cache size
    results/metrics/feature_statistics.csv   per-column statistics (streamed over all bundles)
    results/metrics/feature_failures.csv     failed parts and parts with invalid measurements
    results/metrics/feature_records.csv      one row per attempted part (untracked)
    results/plots/{surface_type,curve_type,edge_convexity}_distribution.png

Examples:
    python scripts/extract_features.py --limit 10                  # seeded sample + 3 largest
    python scripts/extract_features.py --limit 100 --no-largest --workers 3
    python scripts/extract_features.py --stage03-unusual           # Stage 03 warning parts
    python scripts/extract_features.py --all --workers 3 --resume   # full dataset, resumable
    python scripts/extract_features.py --export-only
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cad_gnn.cad.batch_validation import TOP_DIR, Runner
from cad_gnn.datasets.fusion_gallery import deterministic_sample
from cad_gnn.features.batch import process_features
from cad_gnn.features.schema import CONVEXITY, CURVE_TYPES, SCHEMA, SURFACE_TYPES
from cad_gnn.features.store import FeatureStore, default_store_path
from cad_gnn.utils.config import PROJECT_ROOT, load_config, resolve_path

EXAMPLE_PART = "24676_0fd4cd03_0"  # Stage 03 example part (seam + shared edges)
THETA_BINS = np.linspace(-180.0, 180.0, 73)


# ----------------------------------------------------------------------------- statistics
class ColumnStats:
    """Streaming per-column statistics over valid entries (bounded memory)."""

    def __init__(self, names: list[str]) -> None:
        k = len(names)
        self.names = names
        self.rows = 0
        self.valid = np.zeros(k, np.int64)
        self.sum = np.zeros(k)
        self.sumsq = np.zeros(k)
        self.zero = np.zeros(k, np.int64)
        self.min = np.full(k, np.inf)
        self.max = np.full(k, -np.inf)

    def update(self, x: np.ndarray, valid: np.ndarray) -> None:
        if not len(x):
            return
        x = x.astype(np.float64)
        self.rows += len(x)
        self.valid += valid.sum(axis=0)
        xv = np.where(valid, x, 0.0)
        self.sum += xv.sum(axis=0)
        self.sumsq += (xv**2).sum(axis=0)
        self.zero += ((x == 0) & valid).sum(axis=0)
        self.min = np.minimum(self.min, np.where(valid, x, np.inf).min(axis=0))
        self.max = np.maximum(self.max, np.where(valid, x, -np.inf).max(axis=0))

    def frame(self, entity: str) -> pd.DataFrame:
        n = np.maximum(self.valid, 1)
        mean = self.sum / n
        std = np.sqrt(np.maximum(self.sumsq / n - mean**2, 0))
        specs = SCHEMA.node if entity == "face" else SCHEMA.edge
        return pd.DataFrame({
            "entity": entity, "column": self.names,
            "index": range(len(self.names)),
            "group": [s.group for s in specs],
            "invariance": [SCHEMA.group(s.group).invariance for s in specs],
            "transform": [s.transform for s in specs],
            "rows": self.rows, "valid": self.valid,
            "invalid_rate": np.round(1 - self.valid / max(self.rows, 1), 8),
            "mean": np.round(mean, 6), "std": np.round(std, 6),
            "min": np.where(self.valid > 0, self.min, np.nan),
            "max": np.where(self.valid > 0, self.max, np.nan),
            "zero_rate": np.round(self.zero / n, 6),
        })


def scan_bundles(store: FeatureStore) -> dict[str, Any]:
    node = ColumnStats(SCHEMA.node_names)
    edge = ColumnStats(SCHEMA.edge_names)
    ec = {f.name: i for i, f in enumerate(SCHEMA.edge)}
    ed = {k: i for i, k in enumerate(SCHEMA.edge_diagnostics)}
    ns, nc = len(SURFACE_TYPES), len(CURVE_TYPES)
    c0 = ec["convexity_convex"]
    conv_by_curve = np.zeros((nc, len(CONVEXITY)), np.int64)
    theta_hist = np.zeros(len(THETA_BINS) - 1, np.int64)
    surface_area = np.zeros(ns)
    var_edges = 0
    n_parts = 0
    example: dict[str, Any] | None = None
    for b in store.iter_bundles():
        n_parts += 1
        node.update(b.node_features, b.node_valid)
        edge.update(b.edge_features, b.edge_valid)
        surface_area += (b.node_features[:, :ns] * b.node_features[:, [
            SCHEMA.node_names.index("area_fraction")]]).sum(axis=0)
        if b.num_edges:
            curve = b.edge_features[:, :nc].argmax(axis=1)
            conv = b.edge_features[:, c0:c0 + len(CONVEXITY)].argmax(axis=1)
            np.add.at(conv_by_curve, (curve, conv), 1)
            th = b.edge_diagnostics[:, ed["theta_mean_rad"]]
            th = np.degrees(th[np.isfinite(th)])
            theta_hist += np.histogram(th, THETA_BINS)[0]
            var_edges += int((b.edge_features[:, ec["angle_variation"]] > 1e-3).sum())
        if b.part_id == EXAMPLE_PART:
            example = {
                "part_id": b.part_id,
                "faces": [dict(face_id=int(b.face_ids[i]),
                               **{k: round(float(v), 5) for k, v in
                                  zip(SCHEMA.node_names, b.node_features[i], strict=True)})
                          for i in range(min(3, b.num_faces))],
                "shared_edges": [dict(edge_id=int(b.edge_ids[j]),
                                      faces=b.edge_faces[j].tolist(),
                                      **{k: round(float(v), 5) for k, v in
                                         zip(SCHEMA.edge_names, b.edge_features[j],
                                             strict=True)})
                                 for j in range(min(3, b.num_edges))],
            }
    return {"node": node, "edge": edge, "conv_by_curve": conv_by_curve,
            "theta_hist": theta_hist, "surface_area_share": surface_area, "parts": n_parts,
            "edges_with_angle_variation": var_edges, "example": example}


# ----------------------------------------------------------------------------- reports
def write_failures(df: pd.DataFrame, path: Path) -> pd.DataFrame:
    rows = []
    for r in df.to_dict("records"):
        issues = []
        if r.get("status") != "ok":
            issues.append(str(r.get("status")))
        else:
            checks = [("brepcheck_invalid", r.get("brepcheck_valid") is False),
                      ("face_count_mismatch", r.get("face_count_match") is False),
                      ("color_order_mismatch", (r.get("color_order_mismatches") or 0) > 0),
                      ("normal_invalid", (r.get("faces_normal_invalid") or 0) > 0),
                      ("curvature_invalid", (r.get("faces_curvature_invalid") or 0) > 0),
                      ("dihedral_invalid", (r.get("edges_dihedral_invalid") or 0) > 0),
                      ("convexity_unknown",
                       (r.get("convexity_counts") or {}).get("unknown", 0) > 0),
                      ("edge_orientation_not_opposite",
                       (r.get("edges_orientation_not_opposite") or 0) > 0),
                      ("zero_area_faces", (r.get("zero_area_faces") or 0) > 0),
                      ("multiple_shells", (r.get("num_shells") or 1) > 1)]
            issues += [name for name, cond in checks if cond]
        if not issues:
            continue
        rows.append({k: r.get(k) for k in (
            "part_id", "split", "status", "num_faces", "num_shared_edges",
            "faces_normal_invalid", "faces_curvature_invalid", "edges_dihedral_invalid",
            "edges_orientation_not_opposite", "num_shells", "brepcheck_valid", "errors")}
            | {"severity": "error" if r.get("status") != "ok" else "warning",
               "issues": ";".join(issues)})
    cols = ["part_id", "split", "severity", "issues", "status", "num_faces",
            "num_shared_edges", "faces_normal_invalid", "faces_curvature_invalid",
            "edges_dihedral_invalid", "edges_orientation_not_opposite", "num_shells",
            "brepcheck_valid", "errors"]
    out = pd.DataFrame(rows, columns=cols)
    out.to_csv(path, index=False)
    return out


def _describe(s: pd.Series) -> dict[str, float]:
    s = pd.to_numeric(s, errors="coerce").dropna()
    if s.empty:
        return {}
    return {"min": float(s.min()), "mean": round(float(s.mean()), 5),
            "median": float(s.median()), "p99": round(float(s.quantile(0.99)), 5),
            "max": float(s.max()), "total": round(float(s.sum()), 3)}


def stage03_check(ok: pd.DataFrame, metrics: Path, complete: bool) -> dict[str, Any]:
    """Compare per-part and aggregate counts with the Stage 03 topology results."""
    topo_csv = metrics / "topology_validation.csv"
    out: dict[str, Any] = {}
    if topo_csv.exists():
        t = pd.read_csv(topo_csv, usecols=["part_id", "num_faces", "edges_manifold",
                                           "edges_seam", "edges_degenerate"])
        m = ok.merge(t, on="part_id", suffixes=("", "_s03"))
        out["parts_compared"] = int(len(m))
        out["face_count_differences"] = int((m["num_faces"] != m["num_faces_s03"]).sum())
        out["shared_edge_differences"] = int((m["num_shared_edges"] != m["edges_manifold"])
                                             .sum())
        out["seam_differences"] = int((m["num_seam_edges"] != m["edges_seam"]).sum())
        out["degenerate_differences"] = int((m["num_degenerate_edges"]
                                             != m["edges_degenerate"]).sum())
    summ = metrics / "topology_summary.json"
    if summ.exists() and complete:
        s3 = json.loads(summ.read_text(encoding="utf-8"))
        totals = {"faces": (int(ok["num_faces"].sum()),
                            int(s3["entity_stats"]["num_faces"]["total"])),
                  "shared_edges": (int(ok["num_shared_edges"].sum()),
                                   s3["edge_kind_totals"]["edges_manifold"]),
                  "seam_edges": (int(ok["num_seam_edges"].sum()),
                                 s3["edge_kind_totals"]["edges_seam"]),
                  "degenerate_edges": (int(ok["num_degenerate_edges"].sum()),
                                       s3["edge_kind_totals"]["edges_degenerate"])}
        out["aggregate_totals"] = {k: {"stage04": a, "stage03": b, "match": a == b}
                                   for k, (a, b) in totals.items()}
    return out


def export(store: FeatureStore, manifest: pd.DataFrame, metrics: Path,
           plots: Path) -> dict[str, Any]:
    df = pd.DataFrame(store.records())
    split = manifest.set_index("part_id")["split"]
    if not df.empty:
        df.insert(1, "split", df["part_id"].map(split))
    df.drop(columns=["sample_methods", "convexity_counts"], errors="ignore").to_csv(
        metrics / "feature_records.csv", index=False)
    write_failures(df, metrics / "feature_failures.csv")
    ok = df[df["status"] == "ok"] if not df.empty else df
    n_total = len(manifest)
    complete = len(ok) == n_total

    scan = scan_bundles(store)
    stats = pd.concat([scan["node"].frame("face"), scan["edge"].frame("edge")])
    stats.to_csv(metrics / "feature_statistics.csv", index=False)

    node_s, edge_s = scan["node"], scan["edge"]
    ec0 = SCHEMA.edge_names.index("convexity_convex")
    surf = {t: int(node_s.sum[i]) for i, t in enumerate(SURFACE_TYPES)}
    curve = {t: int(edge_s.sum[i]) for i, t in enumerate(CURVE_TYPES)}
    conv = {c: int(edge_s.sum[ec0 + i]) for i, c in enumerate(CONVEXITY)}
    n_faces, n_edges = int(node_s.rows), int(edge_s.rows)

    def frac(v: float, n: int) -> float:
        return round(v / n, 8) if n else 0.0

    idx_n = {k: i for i, k in enumerate(SCHEMA.node_names)}
    idx_e = {k: i for i, k in enumerate(SCHEMA.edge_names)}
    sample_methods: Counter[str] = Counter()
    for d in ok.get("sample_methods", pd.Series(dtype=object)):
        sample_methods.update(d or {})
    t_cols = ["t_stage", "t_read", "t_topology", "t_features", "t_face_props", "t_faces",
              "t_edges", "t_total"]
    runs = store.runs()
    store.checkpoint()
    summary = {
        "schema_version": SCHEMA.version,
        "schema_fingerprint": SCHEMA.fingerprint(),
        "node_feature_dim": SCHEMA.node_dim,
        "edge_feature_dim": SCHEMA.edge_dim,
        "node_groups": {g.name: len(SCHEMA.columns("face", [g.name])) for g in SCHEMA.groups
                        if g.entity == "face"},
        "edge_groups": {g.name: len(SCHEMA.columns("edge", [g.name])) for g in SCHEMA.groups
                        if g.entity == "edge"},
        "dataset_parts": n_total,
        "attempted": int(len(df)),
        "coverage": round(len(df) / n_total, 6) if n_total else 0,
        "full_dataset_complete": complete,
        "status_counts": df["status"].value_counts().to_dict() if not df.empty else {},
        "parts_with_bundles": scan["parts"],
        "faces": n_faces,
        "shared_edges": n_edges,
        "parts_with_zero_shared_edges": int((ok.get("num_shared_edges", 0) == 0).sum()),
        "parts_with_isolated_faces": int((ok.get("isolated_faces", 0) > 0).sum()),
        "brepcheck_invalid_parts_flagged": sorted(
            ok.loc[ok.get("brepcheck_valid") == False, "part_id"]),  # noqa: E712
        "face_count_mismatches": int((ok.get("face_count_match") == False).sum()),  # noqa: E712
        "surface_type_counts": surf,
        "surface_type_area_share": {t: round(float(v) / max(scan["parts"], 1), 6) for t, v in
                                    zip(SURFACE_TYPES, scan["surface_area_share"],
                                        strict=True)},
        "curve_type_counts": curve,
        "convexity_counts": conv,
        "convexity_by_curve_type": {CURVE_TYPES[i]: dict(zip(CONVEXITY, map(int, row),
                                                             strict=True))
                                    for i, row in enumerate(scan["conv_by_curve"])
                                    if row.sum()},
        "edges_with_angle_variation_gt_1e-3": scan["edges_with_angle_variation"],
        "invalid_measurement_rates": {
            "face_normal_invalid": frac(n_faces - node_s.valid[idx_n["normal_x"]], n_faces),
            "face_curvature_invalid": frac(n_faces - node_s.valid[idx_n["curv_min_scaled"]],
                                           n_faces),
            "face_area_invalid": frac(n_faces - node_s.valid[idx_n["area_fraction"]],
                                      n_faces),
            "edge_dihedral_invalid": frac(n_edges - edge_s.valid[idx_e["sin_angle"]],
                                          n_edges),
            "edge_length_invalid": frac(n_edges - edge_s.valid[idx_e["length_over_diag"]],
                                        n_edges),
            "edge_convexity_unknown": frac(conv.get("unknown", 0), n_edges),
        },
        "face_sample_methods": dict(sorted(sample_methods.items())),
        "edges_uv_projection_used": int(ok.get("edges_uv_projection", pd.Series(dtype=float))
                                        .sum()),
        "edges_orientation_not_opposite": int(ok.get("edges_orientation_not_opposite",
                                                     pd.Series(dtype=float)).sum()),
        "max_reference_discrepancy_rad": float(pd.to_numeric(
            ok.get("max_ref_discrepancy_rad", pd.Series(dtype=float))).max())
        if not ok.empty else None,
        "non_finite_model_values": int(sum(~np.isfinite(node_s.sum))
                                       + sum(~np.isfinite(edge_s.sum))),
        "stage03_consistency": stage03_check(ok, metrics, complete) if not ok.empty else {},
        "length_scale_mm": _describe(ok.get("length_scale_mm", pd.Series(dtype=float))),
        "timing_seconds_per_part": {c: _describe(ok[c]) for c in t_cols if c in ok},
        "cache": {"path": store.path.relative_to(PROJECT_ROOT).as_posix(),
                  "file_bytes": store.path.stat().st_size,
                  "bundle_bytes": store.blob_bytes(),
                  "mean_bundle_bytes": round(float(ok["bundle_bytes"].mean()), 1)
                  if "bundle_bytes" in ok and not ok.empty else None},
        "representative_rows": scan["example"],
        "runs": runs,
    }
    with (metrics / "feature_summary.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, default=str)
    if n_faces:
        plot_reports(summary, scan["theta_hist"], plots)
    return summary


def plot_reports(summary: dict[str, Any], theta_hist: np.ndarray, plots: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colour = "#3a6ea5"
    sub = (f"{summary['parts_with_bundles']:,} parts, schema v{summary['schema_version']}")

    def barh(ax: Any, counts: dict[str, int], title: str) -> None:
        names = list(counts)[::-1]
        vals = [counts[n] for n in names]
        total = max(sum(vals), 1)
        bars = ax.barh(names, vals, color=colour)
        for b, v in zip(bars, vals, strict=True):
            ax.text(b.get_width(), b.get_y() + b.get_height() / 2,
                    f" {v:,} ({100 * v / total:.2f}%)", va="center", fontsize=8)
        ax.set_xscale("symlog")
        ax.set_title(title, fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlim(0, max(vals + [1]) * 30)

    for key, fname, title in (
        ("surface_type_counts", "surface_type_distribution.png", "Face surface types"),
        ("curve_type_counts", "curve_type_distribution.png", "Shared-edge curve types"),
    ):
        fig, ax = plt.subplots(figsize=(8, 4.8), dpi=150)
        barh(ax, summary[key], f"{title} ({sub})")
        ax.set_xlabel("count (symlog)", fontsize=8)
        fig.tight_layout()
        fig.savefig(plots / fname)
        plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), dpi=150,
                             gridspec_kw={"width_ratios": [1, 1.6]})
    barh(axes[0], summary["convexity_counts"], "Shared-edge convexity")
    centres = 0.5 * (THETA_BINS[1:] + THETA_BINS[:-1])
    axes[1].bar(centres, theta_hist, width=5, color=colour)
    axes[1].set_yscale("log")
    axes[1].set_xticks(range(-180, 181, 45))
    axes[1].set_xlabel("signed normal-turning angle θ (deg): >0 convex, <0 concave, 0 tangent",
                       fontsize=8)
    axes[1].set_ylabel("shared edges (log)", fontsize=8)
    axes[1].set_title("Mean turning angle per shared edge (5° bins)", fontsize=10)
    axes[1].spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"Edge convexity ({sub})", fontsize=11)
    fig.tight_layout()
    fig.savefig(plots / "edge_convexity_distribution.png")
    plt.close(fig)


# ----------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sel = ap.add_mutually_exclusive_group()
    sel.add_argument("--all", action="store_true", help="Every part.")
    sel.add_argument("--limit", type=int, help="Deterministic sample of N parts (seeded).")
    sel.add_argument("--part-id", action="append", help="Specific part id (repeatable).")
    sel.add_argument("--stage03-unusual", action="store_true",
                     help="All parts listed in results/metrics/topology_failures.csv.")
    ap.add_argument("--seed", type=int, default=None, help="Sampling seed (default: config).")
    ap.add_argument("--no-largest", action="store_true",
                    help="Do not add the 3 largest parts to --limit runs.")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--resume", action="store_true", help="Skip parts already stored as ok.")
    ap.add_argument("--retry-failed", action="store_true",
                    help="With --resume, re-attempt only parts whose status is not ok.")
    ap.add_argument("--source", choices=["zip", "directory"], default="zip")
    ap.add_argument("--no-brepcheck", action="store_true", help="Skip the BRepCheck flag.")
    ap.add_argument("--timeout", type=float, default=300.0, help="Seconds per part.")
    ap.add_argument("--tasks-per-child", type=int, default=500)
    ap.add_argument("--store", default=None, help="SQLite store (default: versioned path).")
    ap.add_argument("--export-only", action="store_true")
    ap.add_argument("--no-export", action="store_true")
    args = ap.parse_args()

    cfg = load_config()
    seed = args.seed if args.seed is not None else int(cfg["project"]["seed"])
    raw = resolve_path(cfg["dataset"]["raw_dir"])
    archive, root = raw / "downloads" / f"{TOP_DIR}.zip", raw / TOP_DIR
    metrics, plots = resolve_path("results/metrics"), resolve_path("results/plots")
    manifest_path = metrics / "dataset_manifest.csv"
    if not manifest_path.exists():
        print("Missing dataset manifest: run scripts/inspect_dataset.py first.", file=sys.stderr)
        return 1
    manifest = pd.read_csv(manifest_path, dtype={"part_id": str, "split": str})
    manifest["rel_step"] = manifest["step_path"].str.replace(
        f"{Path(root).relative_to(PROJECT_ROOT).as_posix()}/", "", regex=False)
    by_id = manifest.set_index("part_id")
    store_path = (resolve_path(args.store) if args.store
                  else default_store_path(resolve_path(cfg["dataset"]["processed_dir"])))
    store = FeatureStore(store_path)

    if not args.export_only:
        if args.all:
            ids = sorted(manifest["part_id"])
        elif args.part_id:
            unknown = [p for p in args.part_id if p not in by_id.index]
            if unknown:
                print(f"Unknown part ids: {unknown}", file=sys.stderr)
                return 1
            ids = list(dict.fromkeys(args.part_id))
        elif args.stage03_unusual:
            ids = sorted(pd.read_csv(metrics / "topology_failures.csv")["part_id"].astype(str))
        else:
            ids = deterministic_sample(manifest["part_id"].tolist(), args.limit or 10, seed)
            if not args.no_largest:
                largest = manifest.sort_values(["num_labelled_faces", "part_id"],
                                               ascending=[False, True])["part_id"][:3]
                ids += [p for p in largest if p not in ids]
        if args.resume:
            done = store.part_ids("ok") if args.retry_failed else store.part_ids()
            ids = [p for p in ids if p not in done]
        tasks = [(p, by_id.at[p, "rel_step"], int(by_id.at[p, "num_labelled_faces"]))
                 for p in ids]
        print(f"Extracting features for {len(tasks)} parts with {args.workers} workers "
              f"-> {store_path}", flush=True)

        tmp_dir = tempfile.mkdtemp(prefix="cad_gnn_feat_")
        started, t0, n_done = time.time(), time.perf_counter(), 0
        status: Counter[str] = Counter()

        def on_result(row: dict[str, Any]) -> None:
            nonlocal n_done
            blob = row.pop("bundle", None)
            store.put(row, blob)
            n_done += 1
            status[row["status"]] += 1
            if n_done % 200 == 0 or n_done == len(tasks):
                store.commit()
                rate = n_done / (time.perf_counter() - t0)
                print(f"  {n_done}/{len(tasks)} done, {rate:.1f} parts/s, {dict(status)}",
                      flush=True)

        try:
            if tasks:
                Runner(args.workers, (args.source, str(archive), str(root), tmp_dir),
                       args.timeout, args.tasks_per_child,
                       {"with_colors": True, "check_geometry": not args.no_brepcheck},
                       func=process_features).run(tasks, on_result)
        finally:
            store.commit()
            shutil.rmtree(tmp_dir, ignore_errors=True)
        elapsed = time.perf_counter() - t0
        store.add_run(started, vars(args), n_done, elapsed)
        print(f"Run finished: {n_done} parts in {elapsed:.1f} s "
              f"({n_done / max(elapsed, 1e-9):.2f} parts/s), status {dict(status)}", flush=True)

    if args.no_export:
        return 0
    summary = export(store, manifest, metrics, plots)
    print(json.dumps({k: summary[k] for k in
                      ["attempted", "coverage", "full_dataset_complete", "status_counts",
                       "faces", "shared_edges", "invalid_measurement_rates",
                       "stage03_consistency"]}, default=str, indent=1))
    store.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
