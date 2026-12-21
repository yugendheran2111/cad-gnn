"""Validate STEP import and B-Rep topology extraction on the Fusion 360 Gallery dataset.

Each part is imported with OCP (XCAF, so face colours are available), its topology is
extracted and validated, and a flat result row is stored in a resumable SQLite database
(``results/metrics/topology_validation.sqlite``). Exports are regenerated from the database:

    results/metrics/topology_validation.csv   one row per attempted part
    results/metrics/topology_failures.csv     parts with errors / failed imports
    results/metrics/topology_summary.json     aggregate statistics + coverage
    results/metrics/topology_example.json     full mappings for one sample part
    results/plots/topology_distribution.png

Examples:
    python scripts/validate_topology.py --limit 10                 # Stage 02 sample + largest
    python scripts/validate_topology.py --limit 100 --workers 4    # benchmark
    python scripts/validate_topology.py --all --workers 5 --resume # full dataset, resumable
    python scripts/validate_topology.py --part-id 30435_c97330d2_6
    python scripts/validate_topology.py --export-only

STEP members are streamed from the verified ZIP into one reusable temporary file per worker on
the local temp drive (exFAT ``F:`` makes per-file access slow); the run's temp directory is
removed at the end. Raw dataset files are never modified. Live OCP objects never leave the
worker process.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sqlite3
import sys
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cad_gnn.cad.batch_validation import TOP_DIR, Runner, open_db, save
from cad_gnn.datasets.fusion_gallery import deterministic_sample
from cad_gnn.utils.config import PROJECT_ROOT, load_config, resolve_path

DB_DEFAULT = "results/metrics/topology_validation.sqlite"

# ----------------------------------------------------------------------------- export
STAT_COLS = ["num_faces", "num_edges", "num_vertices", "num_solids", "num_shells",
             "edges_manifold", "edges_boundary", "edges_seam", "edges_degenerate",
             "edges_non_manifold", "edges_free", "adjacent_face_pairs",
             "multi_edge_face_pairs", "max_face_degree", "t_total"]


def _describe(s: pd.Series) -> dict[str, float]:
    s = s.dropna()
    if s.empty:
        return {}
    return {"min": float(s.min()), "mean": round(float(s.mean()), 4),
            "median": float(s.median()), "max": float(s.max()), "total": float(s.sum())}


def _issue_counts(col: pd.Series) -> dict[str, int]:
    """Aggregate 'face:Status=n,...' strings into {status: total entities}."""
    out: dict[str, int] = {}
    for s in col.dropna():
        for item in filter(None, str(s).split(",")):
            k, _, v = item.partition("=")
            out[k] = out.get(k, 0) + int(v or 0)
    return dict(sorted(out.items()))


def write_failures(df: pd.DataFrame, path: Path) -> pd.DataFrame:
    """Failed parts (severity=error) and unusual-but-usable parts (severity=warning)."""
    rows = []
    for r in df.to_dict("records"):
        issues = []
        if r.get("status") != "ok":
            issues.append(str(r.get("status")))
        if r.get("brepcheck_valid") is False:
            issues.append("brepcheck_invalid")
        if (r.get("color_mismatches") or 0) > 0:
            issues.append("color_order_mismatch")
        if (r.get("isolated_faces") or 0) > 0 and (r.get("num_faces") or 0) > 1:
            issues.append("isolated_faces")
        if (r.get("num_shells") or 1) > 1:
            issues.append("multiple_shells")
        if not issues:
            continue
        rows.append({
            "part_id": r["part_id"], "split": r.get("split"),
            "severity": "error" if r.get("status") != "ok" else "warning",
            "issues": ";".join(issues), "status": r.get("status"),
            "expected_faces": r.get("expected_faces"), "num_faces": r.get("num_faces"),
            "num_shells": r.get("num_shells"), "color_mismatches": r.get("color_mismatches"),
            "brepcheck_issues": r.get("brepcheck_issues"), "errors": r.get("errors"),
            "warnings": r.get("warnings"),
        })
    out = pd.DataFrame(rows, columns=["part_id", "split", "severity", "issues", "status",
                                      "expected_faces", "num_faces", "num_shells",
                                      "color_mismatches", "brepcheck_issues", "errors",
                                      "warnings"])
    out.to_csv(path, index=False)
    return out


def export(con: sqlite3.Connection, manifest: pd.DataFrame, metrics: Path, plots: Path,
           runs_info: list[dict[str, Any]]) -> dict[str, Any]:
    rows = [json.loads(r[0]) for r in con.execute("SELECT record FROM parts ORDER BY part_id")]
    df = pd.DataFrame(rows)
    split = manifest.set_index("part_id")["split"]
    if not df.empty:
        df.insert(1, "split", df["part_id"].map(split))
    df.to_csv(metrics / "topology_validation.csv", index=False)
    write_failures(df, metrics / "topology_failures.csv")

    ok = df[df["status"].isin(["ok", "invalid"])] if not df.empty else df
    n_total = len(manifest)
    status_counts = df["status"].value_counts().to_dict() if not df.empty else {}
    imported = int(len(ok))

    def count(col: str, cond: Any = True) -> int:
        return int((ok[col] == cond).sum()) if col in ok else 0

    warn_counter: dict[str, int] = {}
    for w in ok.get("warnings", pd.Series(dtype=str)).fillna(""):
        for item in filter(None, w.split(";")):
            key = item.split("(")[0]
            warn_counter[key] = warn_counter.get(key, 0) + 1
    edge_totals = {c: int(ok[c].sum()) for c in STAT_COLS
                   if c.startswith("edges_") and c in ok}
    summary = {
        "dataset_parts": n_total,
        "attempted": int(len(df)),
        "coverage": round(len(df) / n_total, 6) if n_total else 0,
        "full_dataset_complete": int(len(df)) == n_total,
        "status_counts": status_counts,
        "imported": imported,
        "import_success_rate": round(imported / len(df), 6) if len(df) else None,
        "failed_imports": int(len(df) - imported),
        "face_count_matches": count("face_count_match", True),
        "face_count_mismatches": count("face_count_match", False),
        "parts_with_errors": count("status", "invalid"),
        "brepcheck_valid": count("brepcheck_valid", True),
        "brepcheck_invalid": count("brepcheck_valid", False),
        "closed": count("closed", True),
        "manifold": count("manifold", True),
        "single_solid": int((ok.get("num_solids", pd.Series(dtype=float)) == 1).sum()),
        "parts_with_boundary_edges": int((ok.get("edges_boundary", 0) > 0).sum()),
        "parts_with_seam_edges": int((ok.get("edges_seam", 0) > 0).sum()),
        "parts_with_degenerate_edges": int((ok.get("edges_degenerate", 0) > 0).sum()),
        "parts_with_non_manifold_edges": int((ok.get("edges_non_manifold", 0) > 0).sum()),
        "parts_with_multi_edge_face_pairs": int((ok.get("multi_edge_face_pairs", 0) > 0).sum()),
        "color_order_consistent": int((ok.get("color_mismatches", pd.Series(dtype=float)) == 0)
                                      .sum()),
        "color_order_mismatch_parts": int((ok.get("color_mismatches", pd.Series(dtype=float))
                                           > 0).sum()),
        "color_order_mismatch_part_ids": sorted(
            ok.loc[ok.get("color_mismatches", pd.Series(dtype=float)) > 0, "part_id"]),
        "color_ambiguous_faces": int(ok.get("color_ambiguous", pd.Series(dtype=float)).sum()),
        "parts_with_color_ambiguity": int((ok.get("color_ambiguous", pd.Series(dtype=float))
                                           > 0).sum()),
        "parts_with_multiple_shells": int((ok.get("num_shells", pd.Series(dtype=float)) > 1)
                                          .sum()),
        "parts_with_isolated_faces": int(((ok.get("isolated_faces", 0) > 0)
                                          & (ok.get("num_faces", 0) > 1)).sum()),
        "single_face_parts": int((ok.get("num_faces", pd.Series(dtype=float)) == 1).sum()),
        "brepcheck_issue_counts": _issue_counts(ok.get("brepcheck_issues",
                                                       pd.Series(dtype=str))),
        "file_length_units": ok.get("file_length_unit", pd.Series(dtype=str))
        .value_counts().to_dict(),
        "warning_counts": dict(sorted(warn_counter.items())),
        "edge_kind_totals": edge_totals,
        "entity_stats": {c: _describe(ok[c]) for c in STAT_COLS if c in ok},
        "timing_seconds_per_part": {c: _describe(ok[c]) for c in
                                    ["t_stage", "t_read", "t_topology", "t_check", "t_total"]
                                    if c in ok},
        "runs": runs_info,
    }
    with (metrics / "topology_summary.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, default=str)
    if imported:
        plot_distribution(ok, plots / "topology_distribution.png", summary)
    return summary


def plot_distribution(ok: pd.DataFrame, path: Path, summary: dict[str, Any]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), dpi=150)
    colour = "#3a6ea5"
    for ax, col, label in zip(axes.flat[:3], ["num_faces", "num_edges", "num_vertices"],
                              ["faces", "edges", "vertices"], strict=True):
        v = ok[col]
        upper = max(1, int(np.percentile(v, 99)))
        ax.hist(v.clip(upper=upper), bins=50, color=colour, edgecolor="white", linewidth=0.3)
        ax.set_yscale("log")
        ax.set_title(f"{label.capitalize()} per part (median {v.median():.0f}, max {v.max()})",
                     fontsize=10)
        ax.set_xlabel(f"{label} (last bin includes parts above p99 = {upper})", fontsize=8)
        ax.set_ylabel("parts (log)", fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
    ax = axes.flat[3]
    totals = summary["edge_kind_totals"]
    names = [k.removeprefix("edges_") for k in totals]
    vals = list(totals.values())
    bars = ax.barh(names, vals, color=colour)
    for b, v in zip(bars, vals, strict=True):
        ax.text(b.get_width(), b.get_y() + b.get_height() / 2, f" {v:,}", va="center",
                fontsize=8)
    ax.set_xscale("symlog")
    ax.set_title("Edge classification (all imported parts)", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"B-Rep topology, Fusion 360 Gallery s2.0.1: {summary['imported']:,} of "
                 f"{summary['dataset_parts']:,} parts imported", fontsize=11)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def write_example(part_id: str, rel_step: str, archive: Path, root: Path, source: str,
                  out: Path) -> None:
    """Full mappings for one part (computed in this process, then discarded)."""
    from cad_gnn.cad.step_reader import read_step
    from cad_gnn.cad.topology import extract_topology

    with tempfile.TemporaryDirectory(prefix="cad_gnn_example_") as tmp:
        if source == "zip":
            path = Path(tmp) / "example.stp"
            with zipfile.ZipFile(archive) as zf:
                path.write_bytes(zf.read(f"{TOP_DIR}/{rel_step}"))
        else:
            path = root / rel_step
        imp = read_step(path, with_colors=True)
        topo = extract_topology(imp.shape, part_id, imp.face_colors)
        data = {"summary": topo.summary(), **topo.mappings(),
                "face_colors_bytes": [None if c is None else [round(x * 255) for x in c]
                                      for c in (imp.face_colors or [])],
                "file_length_units": imp.file_length_units,
                "length_scale_to_mm": imp.length_scale_to_mm}
    out.write_text(json.dumps(data, indent=1), encoding="utf-8")


# ----------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sel = ap.add_mutually_exclusive_group()
    sel.add_argument("--all", action="store_true", help="Validate every part.")
    sel.add_argument("--limit", type=int, help="Deterministic sample of N parts (seeded).")
    sel.add_argument("--part-id", action="append", help="Specific part id (repeatable).")
    ap.add_argument("--seed", type=int, default=None, help="Sampling seed (default: config).")
    ap.add_argument("--no-largest", action="store_true",
                    help="Do not add the 3 largest parts to --limit runs.")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--resume", action="store_true", help="Skip parts already in the DB.")
    ap.add_argument("--retry-failed", action="store_true",
                    help="With --resume, re-attempt parts whose status is not ok.")
    ap.add_argument("--source", choices=["zip", "directory"], default="zip")
    ap.add_argument("--no-colors", action="store_true", help="Plain reader, no XCAF colours.")
    ap.add_argument("--no-brepcheck", action="store_true")
    ap.add_argument("--timeout", type=float, default=300.0, help="Seconds per part.")
    ap.add_argument("--tasks-per-child", type=int, default=500)
    ap.add_argument("--db", default=DB_DEFAULT)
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
    con = open_db(resolve_path(args.db))
    runs_info = [dict(zip(["started", "finished", "args", "attempted", "elapsed"], r,
                          strict=True)) for r in con.execute("SELECT * FROM runs")]

    if not args.export_only:
        if args.all:
            ids = sorted(manifest["part_id"])
        elif args.part_id:
            unknown = [p for p in args.part_id if p not in by_id.index]
            if unknown:
                print(f"Unknown part ids: {unknown}", file=sys.stderr)
                return 1
            ids = list(dict.fromkeys(args.part_id))
        else:
            n = args.limit or 10
            ids = deterministic_sample(manifest["part_id"].tolist(), n, seed)
            if not args.no_largest:
                largest = manifest.sort_values(["num_labelled_faces", "part_id"],
                                               ascending=[False, True])["part_id"][:3]
                ids += [p for p in largest if p not in ids]
        if args.resume:
            q = "SELECT part_id FROM parts" + ("" if not args.retry_failed
                                               else " WHERE status = 'ok'")
            done = {r[0] for r in con.execute(q)}
            ids = [p for p in ids if p not in done]
        tasks = [(p, by_id.at[p, "rel_step"], int(by_id.at[p, "num_labelled_faces"]))
                 for p in ids]
        print(f"Validating {len(tasks)} parts with {args.workers} workers "
              f"(source={args.source}, colours={not args.no_colors})")

        tmp_dir = tempfile.mkdtemp(prefix="cad_gnn_topo_")
        started, t0, n_done = time.time(), time.perf_counter(), 0
        stats: dict[str, int] = {}

        def on_result(row: dict[str, Any]) -> None:
            nonlocal n_done
            save(con, row)
            n_done += 1
            stats[row["status"]] = stats.get(row["status"], 0) + 1
            if n_done % 200 == 0 or n_done == len(tasks):
                con.commit()
                rate = n_done / (time.perf_counter() - t0)
                print(f"  {n_done}/{len(tasks)} done, {rate:.1f} parts/s, {stats}", flush=True)

        try:
            if tasks:
                Runner(args.workers, (args.source, str(archive), str(root), tmp_dir),
                       args.timeout, args.tasks_per_child,
                       {"with_colors": not args.no_colors,
                        "check_geometry": not args.no_brepcheck}).run(tasks, on_result)
        finally:
            con.commit()
            shutil.rmtree(tmp_dir, ignore_errors=True)
        elapsed = time.perf_counter() - t0
        con.execute("INSERT INTO runs VALUES (?, ?, ?, ?, ?)",
                    (started, time.time(), json.dumps(vars(args)), n_done, elapsed))
        con.commit()
        runs_info.append({"started": started, "args": vars(args), "attempted": n_done,
                          "elapsed": elapsed})
        print(f"Run finished: {n_done} parts in {elapsed:.1f} s "
              f"({elapsed / max(n_done, 1):.3f} s/part wall), status {stats}")
        leftover = list(Path(tempfile.gettempdir()).glob("cad_gnn_topo_*"))
        if leftover:
            print(f"Warning: leftover temp dirs: {leftover}")

    if args.no_export:
        return 0
    summary = export(con, manifest, metrics, plots, runs_info)
    # Example: first of the 10 deterministic sample parts having both seam and shared edges.
    sample10 = deterministic_sample(manifest["part_id"].tolist(), 10, seed)
    placeholders = ",".join("?" * len(sample10))
    recs = {r[0]: json.loads(r[1]) for r in con.execute(
        f"SELECT part_id, record FROM parts WHERE part_id IN ({placeholders})", sample10)}
    example_id = next((p for p in sample10 if recs.get(p, {}).get("edges_seam", 0) > 0
                       and recs.get(p, {}).get("edges_manifold", 0) > 0), sample10[0])
    write_example(example_id, by_id.at[example_id, "rel_step"], archive, root, args.source,
                  metrics / "topology_example.json")
    print(json.dumps({k: summary[k] for k in
                      ["attempted", "coverage", "full_dataset_complete", "status_counts",
                       "face_count_mismatches", "brepcheck_invalid"]}, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
