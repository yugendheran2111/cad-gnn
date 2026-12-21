"""Stage 07: quality filtering, frozen splits, train-only normalisation and class weights.

Reads the Stage 04 feature store and the Stage 06 alignment store (never modified) and
writes the split manifests in ``data/splits``, metrics in ``results/metrics`` and plots in
``results/plots``. Existing manifests are immutable: a re-run must reproduce them exactly
(``--force`` replaces a frozen split and should never be needed).

Usage::

    .venv/Scripts/python.exe scripts/prepare_dataset.py [--force] [--no-plots]
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import sqlite3
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import psutil
import torch

from cad_gnn.alignment.labels import LabelReader
from cad_gnn.datasets.class_weights import class_weight_report
from cad_gnn.datasets.fusion_gallery import find_dataset_root, load_segment_names
from cad_gnn.datasets.normalization import PREPROCESSING_VERSION, FeatureNormalizer
from cad_gnn.datasets.quality import (
    InclusionPolicy,
    apply_policy,
    collect_quality,
    exclusion_summary,
    is_strict,
)
from cad_gnn.datasets.splitting import (
    SPLIT_VERSION,
    PartStats,
    build_groups,
    design_id,
    geometry_fingerprints,
    ids_fingerprint,
    stratified_group_split,
    write_manifest,
)
from cad_gnn.datasets.training_data import DataSettings, build_dataset
from cad_gnn.features.bundle import FeatureBundle
from cad_gnn.features.schema import SCHEMA
from cad_gnn.utils.config import load_config, resolve_path

SPLITS = ("train", "val", "test")
DISCLOSURE = (
    "Stage 06 disclosure: two alignment rules (the strict-residual tier used to resolve "
    "colour collisions and the 100k CAD-triangle budget with coarse re-meshing) were "
    "added after inspecting geometry runs that included official test parts. Operation "
    "labels were never used for these decisions; numeric thresholds were calibrated on "
    "training parts only, and every part was re-aligned with the final code."
)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def iter_bundles(store: Path, ids: list[str] | None = None):  # noqa: ANN201
    con = sqlite3.connect(f"file:{store.as_posix()}?mode=ro", uri=True)
    try:
        if ids is None:
            q = con.execute("SELECT part_id, bundle FROM parts WHERE status = 'ok' "
                            "AND bundle IS NOT NULL ORDER BY part_id")
            for pid, blob in q:
                yield pid, FeatureBundle.from_bytes(blob)
        else:
            for pid in ids:
                blob = con.execute("SELECT bundle FROM parts WHERE part_id = ?",
                                   (pid,)).fetchone()[0]
                yield pid, FeatureBundle.from_bytes(blob)
    finally:
        con.close()


def class_table(ids: list[str], counts: dict[str, np.ndarray], names: list[str]) -> dict:
    faces = np.sum([counts[p] for p in ids], axis=0) if ids else np.zeros(len(names))
    parts = np.sum([counts[p] > 0 for p in ids], axis=0) if ids else np.zeros(len(names))
    tot = faces.sum()
    return {"parts": len(ids), "faces": int(tot),
            "class_faces": [int(x) for x in faces],
            "class_percent": [float(100 * x / tot) if tot else 0.0 for x in faces],
            "class_parts": [int(x) for x in parts]}


def duplicate_audit(eligible: list[str], split_of: dict[str, str],
                    keys: dict[str, dict[str, str]]) -> tuple[list[dict], dict]:
    rows, summary = [], {}
    for kind, mapping in keys.items():
        clusters: dict[str, list[str]] = defaultdict(list)
        for p in eligible:
            clusters[mapping[p]].append(p)
        multi = {k: v for k, v in clusters.items() if len(v) > 1}
        pair_counts: Counter = Counter()
        test_with_train = 0
        for k, members in sorted(multi.items()):
            c = Counter(split_of[p] for p in members)
            sp = tuple(s for s in SPLITS if c[s])
            if len(sp) > 1:
                for i, a in enumerate(sp):
                    for b in sp[i + 1:]:
                        pair_counts[f"{a}-{b}"] += 1
                if c["test"] and (c["train"] or c["val"]):
                    test_with_train += c["test"]
                rows.append({"kind": kind, "key": k, "num_parts": len(members),
                             "train": c["train"], "val": c["val"], "test": c["test"],
                             "examples": ";".join(sorted(members)[:6])})
        sizes = sorted((len(v) for v in multi.values()), reverse=True)
        summary[kind] = {
            "clusters_with_multiple_parts": len(multi),
            "parts_in_such_clusters": int(sum(sizes)),
            "largest_clusters": sizes[:5],
            "cross_split_clusters": dict(pair_counts),
            "test_parts_sharing_key_with_train_or_val": int(test_with_train),
        }
    return rows, summary


def main() -> int:  # noqa: C901, PLR0915
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--force", action="store_true", help="replace frozen manifests")
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    cfg = load_config()
    seed = int(cfg["project"]["seed"])
    fstore = resolve_path(cfg["dataset"]["feature_store"])
    astore = resolve_path(cfg["dataset"]["alignment_store"])
    split_dir = resolve_path(cfg["dataset"]["split_dir"])
    metrics = resolve_path("results/metrics")
    plots = resolve_path("results/plots")
    metrics.mkdir(parents=True, exist_ok=True)
    names = [n for _, n in sorted(load_segment_names(
        find_dataset_root(resolve_path(cfg["dataset"]["raw_dir"])) / "segment_names.json"
    ).items())]
    num_classes = len(names)
    scfg = cfg["splits"]
    policy = InclusionPolicy.from_config(cfg["quality"])

    # 1. quality filtering ----------------------------------------------------------
    log("collecting quality records")
    parts = collect_quality(fstore, astore)
    apply_policy(parts, policy)
    eligible = sorted(p for p, q in parts.items() if q.eligible)
    excluded = sorted(p for p, q in parts.items() if not q.eligible)
    official = {p: q.official_split for p, q in parts.items()}
    log(f"{len(parts)} parts: {len(eligible)} eligible, {len(excluded)} excluded")

    # 2. fingerprints (geometry only) ----------------------------------------------
    log("fingerprinting all stored parts")
    exact_fp, shape_fp, num_edges = {}, {}, {}
    for pid, b in iter_bundles(fstore):
        exact_fp[pid], shape_fp[pid] = geometry_fingerprints(b)
        num_edges[pid] = b.num_edges
    design = {p: design_id(p) for p in parts}

    # 3. labels of eligible parts ---------------------------------------------------
    log("reading verified labels")
    reader = LabelReader(astore)
    counts: dict[str, np.ndarray] = {}
    for pid in eligible:
        lab = reader.get(pid)
        if lab.y.max(initial=0) >= num_classes:
            raise ValueError(f"{pid}: class id out of range")
        counts[pid] = np.bincount(lab.y, minlength=num_classes).astype(np.int64)

    # 4. split -------------------------------------------------------------------
    pool = [p for p in eligible if official[p] == "train"]
    test_ids = [p for p in eligible if official[p] == "test"]
    group_keys = {"design": design, "exact_geometry": exact_fp}
    keys = {k: group_keys[k] for k in scfg["group_by"]}
    groups = build_groups(pool, keys)
    stats = {p: PartStats(int(counts[p].sum()), counts[p]) for p in pool}
    log(f"splitting {len(pool)} official-train parts in {len(groups)} groups")
    train_ids, val_ids = stratified_group_split(
        groups, stats, float(scfg["val_fraction"]), seed,
        size_bin_weight=float(scfg.get("size_bin_weight", 0.5)))
    # determinism check: the same inputs must give the same split
    again = stratified_group_split(groups, stats, float(scfg["val_fraction"]), seed,
                                   size_bin_weight=float(scfg.get("size_bin_weight", 0.5)))
    split_ids = {"train": train_ids, "val": val_ids, "test": sorted(test_ids)}
    split_of = {p: s for s, ids in split_ids.items() for p in ids}
    group_of = {p: g for g, ms in groups.items() for p in ms}

    checks = {
        "deterministic_resplit": again == (train_ids, val_ids),
        "no_part_overlap": len(split_of) == sum(len(v) for v in split_ids.values()),
        "every_eligible_assigned_once": sorted(split_of) == eligible,
        "no_excluded_part_in_splits": not set(split_of) & set(excluded),
        "official_test_preserved": set(split_ids["test"]) ==
        {p for p in eligible if official[p] == "test"},
        "train_val_from_official_train_only": all(
            official[p] == "train" for p in train_ids + val_ids),
        "groups_not_split": all(
            len({split_of[p] for p in ms}) == 1 for ms in groups.values()),
        "class_ids_in_range": True,
    }
    if not all(checks.values()):
        raise RuntimeError(f"split validation failed: {checks}")

    strict = sorted(p for p in eligible if is_strict(parts[p], policy))
    meta_common = {"seed": seed, "inclusion_policy": policy.to_dict(),
                   "alignment_version": reader.meta.get("alignment_version"),
                   "feature_schema": SCHEMA.version,
                   "feature_schema_fingerprint": SCHEMA.fingerprint()}
    split_docs = {}
    for s, ids in split_ids.items():
        meta = dict(meta_common, source="official_test" if s == "test" else
                    f"official_train, group-stratified val_fraction={scfg['val_fraction']}")
        split_docs[s] = write_manifest(split_dir / f"{s}.json", s, ids, meta, args.force)
    excl_doc = [{"part_id": p, "official_split": official[p],
                 "alignment_status": parts[p].alignment_status,
                 "primary_reason": parts[p].primary_reason, "reasons": parts[p].reasons}
                for p in excluded]
    write_manifest(split_dir / "excluded.json", "excluded", excluded,
                   dict(meta_common, details=excl_doc), args.force)
    strict_doc = write_manifest(
        split_dir / "strict_quality.json", "strict_quality", strict,
        dict(meta_common, description="eligible parts without "
             + "/".join(policy.strict_exclude_flags) + " flags",
             per_split={s: sum(split_of[p] == s for p in strict) for s in SPLITS}),
        args.force)
    log(f"splits: train {len(train_ids)}, val {len(val_ids)}, test {len(test_ids)}")

    # 5. normalisation (train only) ---------------------------------------------------
    train_fp = split_docs["train"]["fingerprint"]
    log("fitting normalisation on the training split")
    norm = FeatureNormalizer.fit((b for _, b in iter_bundles(fstore, train_ids)), train_fp)
    stats_path = resolve_path(cfg["preprocessing"]["statistics"])
    norm.save(stats_path)
    reloaded = FeatureNormalizer.load(stats_path, train_fingerprint=train_fp)
    checks["normalizer_roundtrip_identical"] = reloaded == norm

    # 6. class distribution and weights ------------------------------------------
    dist = {s: class_table(ids, counts, names) for s, ids in split_ids.items()}
    dist["strict_train"] = class_table([p for p in strict if split_of[p] == "train"],
                                       counts, names)
    weights = class_weight_report(dist["train"]["class_faces"], names)
    weights.update(train_split_fingerprint=train_fp, num_train_parts=len(train_ids))
    (metrics / "class_weights.json").write_text(json.dumps(weights, indent=1) + "\n")
    with open(metrics / "split_class_distribution.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["class_id", "class_name"] + [f"{s}_{m}" for s in SPLITS
                                                 for m in ("faces", "percent", "parts")])
        for c, n in enumerate(names):
            w.writerow([c, n] + [v for s in SPLITS for v in (
                dist[s]["class_faces"][c], round(dist[s]["class_percent"][c], 4),
                dist[s]["class_parts"][c])])
    rare = {n: {s: dist[s]["class_parts"][c] for s in SPLITS} for c, n in enumerate(names)}

    # 7. duplicate / leakage audit --------------------------------------------------
    log("duplicate audit")
    rows, dup_summary = duplicate_audit(eligible, split_of, {
        "design": design, "exact_geometry": exact_fp, "shape": shape_fp})
    with open(metrics / "duplicate_audit.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["kind", "key", "num_parts", "train", "val",
                                           "test", "examples"])
        w.writeheader()
        w.writerows(rows)

    # 8. full pass over the prepared data: labels, finiteness, masks ---------------
    log("validating every prepared graph (normalised, labelled)")
    settings = DataSettings.from_config(cfg, in_memory=False)
    bad: list[str] = []
    nodes = dedges = 0
    graph_sizes = {s: [] for s in SPLITS}
    for s in SPLITS:
        ds = build_dataset(s, settings, allow_test=True, normalizer=norm)
        for i in range(len(ds)):
            d = ds.get(i)
            pid = ds.part_ids[i]
            ok = (torch.isfinite(d.x).all() and torch.isfinite(d.edge_attr).all()
                  and d.y.min() >= 0 and d.y.max() < num_classes
                  and torch.equal(torch.bincount(d.y, minlength=num_classes),
                                  torch.from_numpy(counts[pid]))
                  and d.x.shape[1] == SCHEMA.node_dim)
            if not ok:
                bad.append(pid)
            nodes += d.num_nodes
            dedges += d.edge_index.shape[1]
            graph_sizes[s].append(d.num_nodes)
    checks["all_graphs_finite_and_labels_consistent"] = not bad
    if bad:
        raise RuntimeError(f"{len(bad)} prepared graphs failed validation, e.g. {bad[:3]}")

    # 9. memory estimate --------------------------------------------------------------
    log("measuring in-memory footprint on the validation split")
    per_node = SCHEMA.node_dim * 4 + SCHEMA.node_dim + 8 * 3       # x, x_valid, ids, y
    per_dedge = 16 + SCHEMA.edge_dim * 5 + 8                         # index, attr, mask, id
    tensor_mb = {s: 0.0 for s in SPLITS}
    for s in SPLITS:
        ids = split_ids[s]
        n = sum(int(counts[p].sum()) for p in ids)
        e = 2 * sum(num_edges[p] for p in ids)
        tensor_mb[s] = (n * per_node + e * per_dedge) / 2**20
    gc.collect()
    proc = psutil.Process()
    rss0 = proc.memory_info().rss
    ds = build_dataset("val", DataSettings.from_config(cfg, in_memory=True),
                       normalizer=norm)
    t = time.time()
    for i in range(len(ds)):
        ds.get(i)
    load_s = time.time() - t
    rss1 = proc.memory_info().rss
    per_graph_mb = (rss1 - rss0) / 2**20 / len(ds)
    ram = {"tensor_mb": {k: round(v, 1) for k, v in tensor_mb.items()},
           "measured_val_in_memory_mb": round((rss1 - rss0) / 2**20, 1),
           "measured_mb_per_graph": round(per_graph_mb, 4),
           "val_first_pass_s": round(load_s, 1),
           "estimated_in_memory_mb": {s: round(per_graph_mb * len(split_ids[s]), 0)
                                      for s in SPLITS},
           "note": "process RSS delta while caching normalised, labelled full-width "
                   "graphs; train+val is what a training run holds"}
    del ds
    gc.collect()

    # 10. data quality report -----------------------------------------------------
    with open(metrics / "data_quality_report.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["part_id", "official_split", "assigned_split", "alignment_status",
                    "eligible", "primary_reason", "reasons", "flags", "strict_quality",
                    "num_faces", "brepcheck_valid", "stage04_zero_area_faces",
                    "confirmed_zero_area_faces", "negative_area_faces", "num_shells",
                    "design_id", "split_group", "exact_fingerprint", "shape_fingerprint"])
        sset = set(strict)
        for p, q in sorted(parts.items()):
            w.writerow([p, q.official_split, split_of.get(p, "excluded"),
                        q.alignment_status, int(q.eligible), q.primary_reason,
                        ";".join(q.reasons), ";".join(q.flags), int(p in sset),
                        q.num_faces, int(q.brepcheck_valid), q.stage04_zero_area_faces,
                        q.confirmed_zero_area_faces, q.negative_area_faces, q.num_shells,
                        design[p], group_of.get(p, ""), exact_fp.get(p, ""),
                        shape_fp.get(p, "")])

    # 11. summary ---------------------------------------------------------------------
    flag_counts = Counter(f for p in eligible for f in parts[p].flags)
    retained = {
        "verified_permutation": sum(parts[p].alignment_status == "verified_permutation"
                                    for p in eligible),
        "verified_colour_collision_resolved": sum(
            parts[p].alignment_status == "verified_colour_collision_resolved"
            for p in eligible),
        "negative_area_face_parts": [p for p in eligible if parts[p].negative_area_faces],
        "multi_shell_parts": sum(parts[p].num_shells > 1 for p in eligible),
        "flag_counts": dict(flag_counts),
    }
    gsz = Counter(len(v) for v in groups.values())
    summary = {
        "stage": "07",
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "freeze": {
            "alignment_version": reader.meta.get("alignment_version"),
            "alignment_thresholds": json.loads(reader.meta.get("thresholds", "{}")),
            "feature_schema": SCHEMA.version,
            "feature_schema_fingerprint": SCHEMA.fingerprint(),
            "inclusion_policy": policy.to_dict(),
            "split_version": SPLIT_VERSION,
            "preprocessing_version": PREPROCESSING_VERSION,
            "seed": seed,
            "split_fingerprints": {s: split_docs[s]["fingerprint"] for s in SPLITS}
            | {"strict_quality": strict_doc["fingerprint"]},
            "disclosure": DISCLOSURE,
        },
        "totals": {"parts": len(parts), "eligible_parts": len(eligible),
                   "eligible_faces": int(sum(counts[p].sum() for p in eligible)),
                   "excluded_parts": len(excluded),
                   "nodes_checked": nodes, "directed_edges_checked": dedges},
        "exclusions": exclusion_summary(parts),
        "retained_flagged": retained,
        "splits": {s: {"parts": dist[s]["parts"], "faces": dist[s]["faces"],
                       "graph_size_median": float(np.median(graph_sizes[s])),
                       "graph_size_max": int(max(graph_sizes[s]))} for s in SPLITS},
        "strict_quality": {"parts": len(strict),
                           "per_split": strict_doc["per_split"]},
        "grouping": {"keys": list(keys), "train_pool_parts": len(pool),
                     "groups": len(groups),
                     "group_size_counts": {str(k): v for k, v in sorted(gsz.items())},
                     "largest_group": max(gsz)},
        "class_names": names,
        "class_distribution": dist,
        "class_part_coverage": rare,
        "class_weights": weights["weights"],
        "duplicate_audit": dup_summary,
        "normalization": {
            "zscore_node": [c.name for c in norm.node if c.mode == "zscore"],
            "zscore_edge": [c.name for c in norm.edge if c.mode == "zscore"],
            "identity_node": [c.name for c in norm.node if c.mode == "identity"],
            "identity_edge": [c.name for c in norm.edge if c.mode == "identity"],
            "constant_columns": [c.name for c in norm.node + norm.edge if c.constant],
        },
        "memory": ram,
        "checks": checks,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (metrics / "dataset_preparation_summary.json").write_text(
        json.dumps(summary, indent=1) + "\n")
    log(f"checks: {checks}")

    if not args.no_plots:
        from plot_dataset_preparation import make_plots  # local script module
        make_plots(summary, graph_sizes, plots)
    log(f"done in {time.time() - t0:.0f} s; train fingerprint {train_fp[:12]}, "
        f"ids {ids_fingerprint(eligible)[:12]}")
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).parent))
    raise SystemExit(main())
