"""Build and validate PyG face-adjacency graphs from the Stage 04 feature store.

Graphs are built lazily from cached FeatureBundles (no STEP import, no feature
re-extraction, no separate graph cache). This script builds every selected graph in
worker processes, validates it against its source bundle (dtypes, bounds, self-loops,
finiteness, reverse edges, parallel multiplicity, ids, serialisation round trip), records
statistics in a resumable SQLite DB and writes the reports:

    results/metrics/graph_summary.json      aggregates, checks, presets, throughput, smoke test
    results/metrics/graph_validation.csv    one row per graph
    results/metrics/graph_failures.csv      invalid graphs and graphs with notable structure
    results/plots/graph_size_distribution.png, node_degree_distribution.png

Examples:
    python scripts/build_graphs.py --limit 10            # seeded sample + 3 largest
    python scripts/build_graphs.py --limit 100 --no-largest --workers 4
    python scripts/build_graphs.py --all --workers 4 --resume
    python scripts/build_graphs.py --export-only
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sqlite3
import sys
import time
import traceback
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cad_gnn.datasets.fusion_gallery import deterministic_sample
from cad_gnn.features.schema import SCHEMA
from cad_gnn.features.store import default_store_path
from cad_gnn.graph.build import GRAPH_FORMAT_VERSION
from cad_gnn.graph.presets import preset_table
from cad_gnn.utils.config import PROJECT_ROOT, load_config, resolve_path

DB_DEFAULT = "results/metrics/graph_validation.sqlite"
_W: dict[str, Any] = {}


# ----------------------------------------------------------------------------- worker
def _init(store: str) -> None:
    from cad_gnn.graph.dataset import CADGraphDataset

    _W["ds"] = CADGraphDataset(store)


def validate_chunk(part_ids: list[str]) -> list[dict[str, Any]]:
    from cad_gnn.graph.build import bundle_to_data
    from cad_gnn.graph.validate import graph_stats, roundtrip_equal, validate_graph

    ds = _W["ds"]
    rows = []
    for pid in part_ids:
        row: dict[str, Any] = {"part_id": pid}
        try:
            t0 = time.perf_counter()
            b = ds.bundle(pid)
            t1 = time.perf_counter()
            d = bundle_to_data(b)
            t2 = time.perf_counter()
            errs = validate_graph(d, b)
            st = graph_stats(d)
            rt = roundtrip_equal(d)
            t3 = time.perf_counter()
            if not rt:
                errs.append("serialisation_roundtrip_mismatch")
            row.update(st)
            row.update(status="ok" if not errs else "invalid", errors=";".join(errs),
                       roundtrip_ok=rt, brepcheck_valid=bool(d.brepcheck_valid.item()),
                       num_shells=int(d.num_shells.item()),
                       zero_area_faces=int(d.zero_area_faces.item()),
                       masked_node_values=int((~d.x_valid).sum()),
                       masked_edge_values=int((~d.edge_attr_valid).sum()),
                       t_load=round(t1 - t0, 6), t_build=round(t2 - t1, 6),
                       t_validate=round(t3 - t2, 6))
        except Exception as exc:  # noqa: BLE001 - isolate failures per part
            row.update(status="exception", errors=f"{type(exc).__name__}:{exc}|"
                       + traceback.format_exc(limit=2).strip().splitlines()[-1])
        rows.append(row)
    return rows


# ----------------------------------------------------------------------------- storage
def open_db(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT)")
    con.execute("CREATE TABLE IF NOT EXISTS parts (part_id TEXT PRIMARY KEY, status TEXT, "
                "record TEXT)")
    con.execute("CREATE TABLE IF NOT EXISTS runs (started REAL, args TEXT, attempted INTEGER, "
                "elapsed REAL)")
    meta = dict(con.execute("SELECT key, value FROM meta"))
    want = {"schema_fingerprint": SCHEMA.fingerprint(), "graph_format": GRAPH_FORMAT_VERSION}
    if not meta:
        con.executemany("INSERT INTO meta VALUES (?, ?)", list(want.items()))
        con.commit()
    elif any(meta.get(k) != v for k, v in want.items()):
        raise SystemExit(f"{path} was written for {meta}; current {want}. Use a new --db.")
    return con


# ----------------------------------------------------------------------------- benchmarks
def benchmark_loading(store: Path, n: int, seed: int) -> dict[str, Any]:
    """Lazy-loading throughput: direct indexed access and PyG DataLoader (0/2/4 workers)."""
    from torch_geometric.loader import DataLoader

    from cad_gnn.graph.dataset import CADGraphDataset

    ds = CADGraphDataset(store)
    ids = deterministic_sample(ds.part_ids, min(n, len(ds)), seed)
    sub = CADGraphDataset(store, part_ids=ids)
    out: dict[str, Any] = {"graphs": len(ids)}
    t0 = time.perf_counter()
    nodes = sum(sub[i].num_nodes for i in range(len(sub)))
    dt = time.perf_counter() - t0
    out["indexed_access"] = {"graphs_per_s": round(len(sub) / dt, 1), "nodes": nodes,
                             "seconds": round(dt, 3)}
    face_only = CADGraphDataset(store, part_ids=ids, preset="face_only")
    t0 = time.perf_counter()
    for i in range(len(face_only)):
        face_only[i]
    out["indexed_access_face_only"] = {"graphs_per_s": round(len(ids) /
                                                             (time.perf_counter() - t0), 1)}
    for w in (0, 2, 4):
        loader = DataLoader(sub, batch_size=32, shuffle=False, num_workers=w,
                            persistent_workers=False)
        t0 = time.perf_counter()
        g = sum(b.num_graphs for b in loader)
        dt = time.perf_counter() - t0
        out[f"dataloader_workers_{w}"] = {"graphs_per_s": round(g / dt, 1),
                                          "seconds_incl_worker_start": round(dt, 3)}
    mem = CADGraphDataset(store, part_ids=ids, in_memory=True)
    for epoch in (1, 2):
        loader = DataLoader(mem, batch_size=32, shuffle=False, num_workers=0)
        t0 = time.perf_counter()
        g = sum(b.num_graphs for b in loader)
        out[f"in_memory_dataloader_epoch_{epoch}"] = {
            "graphs_per_s": round(g / (time.perf_counter() - t0), 1)}
    return out


def benchmark_full_memory(store: Path) -> dict[str, Any]:
    """Full-dataset in-memory pass: build time, cached pass time, process RSS increase."""
    import psutil

    from cad_gnn.graph.dataset import CADGraphDataset

    proc = psutil.Process(os.getpid())
    ds = CADGraphDataset(store, in_memory=True)
    r0 = proc.memory_info().rss
    t0 = time.perf_counter()
    for i in range(len(ds)):
        ds[i]
    t1 = time.perf_counter()
    rss = proc.memory_info().rss - r0
    for i in range(len(ds)):
        ds[i]
    t2 = time.perf_counter()
    return {"graphs": len(ds), "first_pass_s": round(t1 - t0, 1),
            "first_pass_graphs_per_s": round(len(ds) / (t1 - t0), 1),
            "cached_pass_s": round(t2 - t1, 2),
            "cached_pass_graphs_per_s": round(len(ds) / (t2 - t1), 1),
            "rss_increase_mb": round(rss / 2**20, 1)}


def smoke_test(store: Path, seed: int) -> dict[str, Any]:
    import torch
    from torch_geometric.loader import DataLoader

    from cad_gnn.graph.dataset import CADGraphDataset
    from cad_gnn.graph.smoke import gine_smoke_test

    ds = CADGraphDataset(store)
    ids = deterministic_sample(ds.part_ids, 16, seed)
    batch = next(iter(DataLoader(CADGraphDataset(store, part_ids=ids), batch_size=16)))
    res = {"part_ids": ids, "cuda_available": torch.cuda.is_available()}
    res["result"] = gine_smoke_test(batch, device="cuda" if torch.cuda.is_available()
                                    else "cpu", seed=seed)
    return res


# ----------------------------------------------------------------------------- reports
def _describe(s: pd.Series) -> dict[str, float]:
    s = pd.to_numeric(s, errors="coerce").dropna()
    if s.empty:
        return {}
    return {"min": float(s.min()), "mean": round(float(s.mean()), 4),
            "median": float(s.median()), "p99": round(float(s.quantile(0.99)), 4),
            "max": float(s.max()), "total": float(s.sum())}


def _hist(rows: list[dict], key: str) -> dict[int, int]:
    c: Counter[int] = Counter()
    for r in rows:
        for k, v in (r.get(key) or {}).items():
            c[int(k)] += int(v)
    return dict(sorted(c.items()))


def _hist_stats(h: dict[int, int]) -> dict[str, float]:
    if not h:
        return {}
    k = np.array(list(h)), np.array(list(h.values()))
    n = k[1].sum()
    mean = float((k[0] * k[1]).sum() / n)
    cum = np.cumsum(k[1])
    median = float(k[0][np.searchsorted(cum, (n + 1) / 2)])
    return {"nodes": int(n), "min": int(k[0].min()), "mean": round(mean, 4),
            "median": median, "max": int(k[0].max())}


def export(con: sqlite3.Connection, store: Path, metrics: Path, plots: Path,
           manifest: pd.DataFrame, extra: dict[str, Any]) -> dict[str, Any]:
    rows = [json.loads(r[0]) for r in con.execute("SELECT record FROM parts ORDER BY part_id")]
    df = pd.DataFrame(rows)
    if not df.empty:
        df.insert(1, "split", df["part_id"].map(manifest.set_index("part_id")["split"]))
    flat = df.drop(columns=["multi_degree_hist", "unique_degree_hist"], errors="ignore")
    flat.to_csv(metrics / "graph_validation.csv", index=False)
    ok = df[df["status"] == "ok"] if not df.empty else df

    fails = []
    for r in df.to_dict("records"):
        issues = [r["status"]] if r["status"] != "ok" else []
        if r["status"] == "ok":
            issues += [n for n, c in [
                ("zero_edge_graph", r["directed_edges"] == 0),
                ("isolated_nodes", r["isolated_nodes"] > 0),
                ("disconnected", r["components"] > 1),
                ("brepcheck_invalid", not r["brepcheck_valid"]),
                ("zero_area_faces", r["zero_area_faces"] > 0),
                ("multiple_shells", r["num_shells"] > 1)] if c]
        if issues:
            fails.append({"part_id": r["part_id"], "split": r.get("split"),
                          "severity": "error" if r["status"] != "ok" else "warning",
                          "issues": ";".join(issues), "nodes": r.get("nodes"),
                          "directed_edges": r.get("directed_edges"),
                          "components": r.get("components"),
                          "isolated_nodes": r.get("isolated_nodes"),
                          "errors": r.get("errors")})
    pd.DataFrame(fails, columns=["part_id", "split", "severity", "issues", "nodes",
                                 "directed_edges", "components", "isolated_nodes",
                                 "errors"]).to_csv(metrics / "graph_failures.csv",
                                                   index=False)

    ok_rows = ok.to_dict("records")
    multi_h, uniq_h = _hist(ok_rows, "multi_degree_hist"), _hist(ok_rows, "unique_degree_hist")
    fsum_path = metrics / "feature_summary.json"
    fsum = json.loads(fsum_path.read_text(encoding="utf-8")) if fsum_path.exists() else {}
    n_graphs, n_nodes = int(len(ok)), int(ok["nodes"].sum()) if len(ok) else 0
    n_cad, n_dir = (int(ok["cad_edges"].sum()), int(ok["directed_edges"].sum())) \
        if len(ok) else (0, 0)
    complete = n_graphs == len(manifest)
    expected = {"graphs": 35680, "nodes": 526069, "cad_edges": 1181349,
                "directed_edges": 2362698}
    got = {"graphs": n_graphs, "nodes": n_nodes, "cad_edges": n_cad, "directed_edges": n_dir}
    summary = {
        "schema_version": SCHEMA.version, "schema_fingerprint": SCHEMA.fingerprint(),
        "graph_format": GRAPH_FORMAT_VERSION,
        "store": store.relative_to(PROJECT_ROOT).as_posix(),
        "dataset_parts": len(manifest), "attempted": int(len(df)),
        "full_dataset_complete": complete,
        "status_counts": df["status"].value_counts().to_dict() if not df.empty else {},
        "totals": got,
        "expected_totals_check": {k: {"expected": expected[k], "got": got[k],
                                      "match": expected[k] == got[k]} for k in expected}
        if complete else "not evaluated (partial run)",
        "stage04_consistency": {"faces": fsum.get("faces") == n_nodes,
                                "shared_edges": fsum.get("shared_edges") == n_cad}
        if complete and fsum else "not evaluated",
        "directed_edges_equal_2x_cad_edges": n_dir == 2 * n_cad,
        "graph_size": {"nodes": _describe(ok.get("nodes", pd.Series(dtype=float))),
                       "directed_edges": _describe(ok.get("directed_edges",
                                                          pd.Series(dtype=float)))},
        "degree": {"multigraph": _hist_stats(multi_h), "unique_neighbour": _hist_stats(uniq_h)},
        "isolated_nodes": int(ok["isolated_nodes"].sum()) if len(ok) else 0,
        "graphs_with_isolated_nodes": int((ok.get("isolated_nodes", 0) > 0).sum()),
        "zero_edge_graphs": int((ok.get("directed_edges", 1) == 0).sum()),
        "disconnected_graphs": int((ok.get("components", 1) > 1).sum()),
        "components_distribution": {str(k): int(v) for k, v in
                                    ok["components"].value_counts().sort_index().items()}
        if len(ok) else {},
        "self_loops": int(ok["self_loops"].sum()) if len(ok) else 0,
        "parallel_edges": {
            "graphs_with_parallel_edges": int((ok.get("parallel_pairs", 0) > 0).sum()),
            "parallel_face_pairs": int(ok["parallel_pairs"].sum()) if len(ok) else 0,
            "extra_cad_edges_beyond_first": int(ok["parallel_extra_edges"].sum())
            if len(ok) else 0,
            "max_multiplicity": int(ok["max_parallel_multiplicity"].max()) if len(ok) else 0,
            "adjacent_face_pairs": int(ok["adjacent_pairs"].sum()) if len(ok) else 0},
        "flags": {"brepcheck_invalid_graphs": int((~ok["brepcheck_valid"].astype(bool)).sum())
                  if len(ok) else 0,
                  "graphs_with_zero_area_faces": int((ok.get("zero_area_faces", 0) > 0).sum()),
                  "multi_shell_graphs": int((ok.get("num_shells", 1) > 1).sum()),
                  "masked_node_values": int(ok["masked_node_values"].sum()) if len(ok) else 0,
                  "masked_edge_values": int(ok["masked_edge_values"].sum()) if len(ok) else 0},
        "roundtrip_failures": int((~ok["roundtrip_ok"].astype(bool)).sum()) if len(ok) else 0,
        "presets": preset_table(),
        "per_graph_seconds": {k: _describe(ok[k]) for k in ("t_load", "t_build", "t_validate")
                              if k in ok},
        "storage": {"strategy": "lazy construction from the Stage 04 SQLite feature store; "
                                "no separate graph cache",
                    "feature_store_bytes": store.stat().st_size, "extra_graph_cache_bytes": 0},
        "runs": [dict(zip(["started", "args", "attempted", "elapsed"], r, strict=True))
                 for r in con.execute("SELECT * FROM runs")],
        **extra,
    }
    old = metrics / "graph_summary.json"
    if old.exists():  # keep benchmark/smoke results from earlier runs unless re-measured
        prev = json.loads(old.read_text(encoding="utf-8"))
        for k in ("loading_throughput", "gpu_smoke_test", "in_memory_full_dataset"):
            if k not in summary and k in prev:
                summary[k] = prev[k]
    old.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    if n_graphs:
        plot_sizes(ok, plots / "graph_size_distribution.png", summary)
        plot_degrees(multi_h, uniq_h, plots / "node_degree_distribution.png", summary)
    return summary


def plot_sizes(ok: pd.DataFrame, path: Path, summary: dict[str, Any]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=160)
    for ax, col, label in zip(axes, ["nodes", "directed_edges"],
                              ["nodes (CAD faces)", "directed edges (2 x shared CAD edges)"],
                              strict=True):
        v = ok[col]
        upper = max(1, int(np.percentile(v, 99)))
        ax.hist(v.clip(upper=upper), bins=60, color="#3a6ea5", edgecolor="white",
                linewidth=0.3)
        ax.set_yscale("log")
        ax.set_title(f"{label}: median {v.median():.0f}, mean {v.mean():.1f}, max {v.max()}",
                     fontsize=9)
        ax.set_xlabel(f"{col} per graph (last bin includes > p99 = {upper})", fontsize=8)
        ax.set_ylabel("graphs (log)", fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
    t = summary["totals"]
    fig.suptitle(f"Graph sizes: {t['graphs']:,} graphs, {t['nodes']:,} nodes, "
                 f"{t['directed_edges']:,} directed edges", fontsize=10)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_degrees(multi: dict[int, int], uniq: dict[int, int], path: Path,
                 summary: dict[str, Any]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 4.4), dpi=160)
    cap = 40
    for h, label, colour, off in ((uniq, "unique-neighbour degree", "#3a6ea5", -0.2),
                                  (multi, "multigraph degree (parallel edges counted)",
                                   "#e07b39", 0.2)):
        clipped: Counter[int] = Counter()
        for k, v in h.items():
            clipped[min(k, cap)] += v
        ks = sorted(clipped)
        ax.bar(np.array(ks) + off, [clipped[k] for k in ks], width=0.4, color=colour,
               label=label)
    ax.set_yscale("log")
    ax.set_xlabel(f"node degree (bin {cap} includes higher degrees)", fontsize=8)
    ax.set_ylabel("nodes (log)", fontsize=8)
    d = summary["degree"]
    ax.set_title(f"Node degree: unique mean {d['unique_neighbour']['mean']:.2f} "
                 f"(max {d['unique_neighbour']['max']}), multigraph mean "
                 f"{d['multigraph']['mean']:.2f} (max {d['multigraph']['max']}); "
                 f"{summary['isolated_nodes']} isolated nodes", fontsize=9)
    ax.legend(fontsize=8, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ----------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sel = ap.add_mutually_exclusive_group()
    sel.add_argument("--all", action="store_true")
    sel.add_argument("--limit", type=int)
    sel.add_argument("--part-id", action="append")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--no-largest", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--chunk", type=int, default=250, help="Parts per worker task.")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--store", default=None, help="Feature store (default: current schema).")
    ap.add_argument("--db", default=DB_DEFAULT)
    ap.add_argument("--benchmark", type=int, default=0,
                    help="Also measure lazy-loading throughput on N graphs.")
    ap.add_argument("--smoke-test", action="store_true", help="GINEConv forward/backward.")
    ap.add_argument("--memory-benchmark", action="store_true",
                    help="Full-dataset in-memory build/cached-pass time and RAM.")
    ap.add_argument("--export-only", action="store_true")
    ap.add_argument("--no-export", action="store_true")
    args = ap.parse_args()

    cfg = load_config()
    seed = args.seed if args.seed is not None else int(cfg["project"]["seed"])
    store = (resolve_path(args.store) if args.store
             else default_store_path(resolve_path(cfg["dataset"]["processed_dir"])))
    metrics, plots = resolve_path("results/metrics"), resolve_path("results/plots")
    manifest = pd.read_csv(metrics / "dataset_manifest.csv", dtype={"part_id": str})
    con = open_db(resolve_path(args.db))

    if not args.export_only:
        from cad_gnn.graph.dataset import CADGraphDataset

        available = CADGraphDataset(store).part_ids
        if args.all:
            ids = available
        elif args.part_id:
            ids = list(dict.fromkeys(args.part_id))
        else:
            ids = deterministic_sample(available, args.limit or 10, seed)
            if not args.no_largest:
                largest = manifest.sort_values(["num_labelled_faces", "part_id"],
                                               ascending=[False, True])["part_id"][:3]
                ids += [p for p in largest if p not in ids]
        if args.resume:
            done = {r[0] for r in con.execute("SELECT part_id FROM parts")}
            ids = [p for p in ids if p not in done]
        print(f"Validating {len(ids)} graphs with {args.workers} workers ({store.name})",
              flush=True)
        chunks = [ids[i:i + args.chunk] for i in range(0, len(ids), args.chunk)]
        started, t0, n_done = time.time(), time.perf_counter(), 0
        status: Counter[str] = Counter()

        def handle(rows: list[dict[str, Any]]) -> None:
            nonlocal n_done
            con.executemany("INSERT OR REPLACE INTO parts VALUES (?, ?, ?)",
                            [(r["part_id"], r["status"], json.dumps(r)) for r in rows])
            con.commit()
            n_done += len(rows)
            status.update(r["status"] for r in rows)
            print(f"  {n_done}/{len(ids)} graphs, "
                  f"{n_done / (time.perf_counter() - t0):.0f} graphs/s, {dict(status)}",
                  flush=True)

        if args.workers <= 1:
            _init(str(store))
            for c in chunks:
                handle(validate_chunk(c))
        elif chunks:
            with ProcessPoolExecutor(args.workers, initializer=_init,
                                     initargs=(str(store),)) as pool:
                for rows in pool.map(validate_chunk, chunks):
                    handle(rows)
        elapsed = time.perf_counter() - t0
        con.execute("INSERT INTO runs VALUES (?, ?, ?, ?)",
                    (started, json.dumps(vars(args)), n_done, elapsed))
        con.commit()
        print(f"Run finished: {n_done} graphs in {elapsed:.1f} s "
              f"({n_done / max(elapsed, 1e-9):.0f} graphs/s), {dict(status)}", flush=True)

    extra: dict[str, Any] = {}
    if args.benchmark:
        extra["loading_throughput"] = benchmark_loading(store, args.benchmark, seed)
        print(json.dumps(extra["loading_throughput"], indent=1), flush=True)
    if args.memory_benchmark:
        extra["in_memory_full_dataset"] = benchmark_full_memory(store)
        print(json.dumps(extra["in_memory_full_dataset"]), flush=True)
    if args.smoke_test:
        extra["gpu_smoke_test"] = smoke_test(store, seed)
        print(json.dumps(extra["gpu_smoke_test"]["result"], indent=1), flush=True)
    if args.no_export:
        return 0
    summary = export(con, store, metrics, plots, manifest, extra)
    print(json.dumps({k: summary[k] for k in ("attempted", "full_dataset_complete",
                                              "status_counts", "totals",
                                              "expected_totals_check")}, indent=1,
                     default=str))
    return 0


if __name__ == "__main__":
    os.environ.setdefault("PYTHONHASHSEED", "0")
    random.seed(0)
    sys.exit(main())
