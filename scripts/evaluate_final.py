"""Stage 10: frozen evaluation plan, then the one-time final held-out test campaign.

Two separate steps:

1. ``--freeze`` writes ``results/evaluation/frozen_evaluation_plan.json``. It runs only after
   every ablation run is complete. It reads validation results, checkpoint hashes, part ids
   and geometry fingerprints; it never reads test labels, test predictions or test
   metrics. The plan is written once and never overwritten.
2. ``--allow-test`` checks the plan and every checkpoint against their frozen hashes. Only
   then does it load the official test split (``allow_test=True``). It evaluates every
   frozen model and seed, caches the predictions and writes reports, plots, the inference
   benchmark and the deployment manifest. Nothing is tuned or retrained afterwards.

Usage::

    .venv/Scripts/python.exe scripts/evaluate_final.py --freeze
    .venv/Scripts/python.exe scripts/evaluate_final.py --allow-test
    .venv/Scripts/python.exe scripts/evaluate_final.py --allow-test --reports-only
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import sqlite3
import statistics
import sys
import tempfile
import time
import zipfile
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch_geometric

import cad_gnn.datasets.training_data as td
from cad_gnn.cad.batch_validation import TOP_DIR
from cad_gnn.datasets.fusion_gallery import find_dataset_root, load_segment_names
from cad_gnn.datasets.normalization import PREPROCESSING_VERSION
from cad_gnn.datasets.splitting import (
    build_groups,
    design_id,
    geometry_fingerprints,
    read_manifest,
)
from cad_gnn.evaluation.plan import (
    PlanIntegrityError,
    define_subsets,
    freeze_plan,
    ids_sha256,
    index_sha256,
    load_plan,
    load_predictions,
    save_predictions,
    verify_files,
)
from cad_gnn.evaluation.stats import (
    batched_metrics,
    full_metrics,
    group_confusions,
    mean_sd,
    paired_bootstrap,
    resample_counts,
    single_bootstrap,
)
from cad_gnn.features.bundle import FeatureBundle
from cad_gnn.features.schema import SCHEMA
from cad_gnn.graph.build import apply_preset, bundle_to_data
from cad_gnn.graph.presets import get_preset
from cad_gnn.training.ablation import (
    EXPERIMENTS,
    TEST_COMPARISONS,
    build_model,
    config_from_meta,
    edge_view,
    file_sha256,
    run_name,
)
from cad_gnn.training.checkpoint import load_checkpoint
from cad_gnn.training.graph_data import (
    GraphTensors,
    check_against_pyg,
    load_graphs,
    save_graphs,
    stack_dataset,
)
from cad_gnn.utils.config import load_config, resolve_path

ROOT = resolve_path(".")
SUBSETS = (("official", "Official eligible test"),
           ("duplicate_free", "Duplicate-free test"),
           ("strict_quality", "Strict-quality test"),
           ("unseen_design", "Unseen-design test"))
FOCUS_PAIRS = (("ExtrudeSide", "CutSide"), ("CutSide", "ExtrudeSide"),
               ("ExtrudeSide", "ExtrudeEnd"), ("ExtrudeEnd", "ExtrudeSide"),
               ("ExtrudeSide", "Fillet"))
FOCUS_CLASSES = ("CutEnd", "Fillet", "Chamfer", "RevolveEnd")
METRIC_DEFINITIONS = {
    "accuracy": "correct faces / faces",
    "macro_f1": "unweighted mean of the 8 per-class F1 scores in official class order; "
                "a class with no support or no true positives contributes F1 = 0",
    "macro_f1_supported": "mean F1 over classes with support > 0 (differs from macro_f1 "
                          "only when a subset lacks a class; absent classes are listed)",
    "weighted_f1": "per-class F1 weighted by support",
    "balanced_accuracy": "mean recall over supported classes",
    "macro_precision / macro_recall": "unweighted 8-class means, 0 when undefined",
    "per_class": "precision, recall, F1, support and predicted count per class",
    "confusion_matrix": "rows = true class, columns = predicted class (raw counts and "
                        "row-normalised recall)",
    "zero_division": "precision, recall or F1 = 0 when the denominator is 0",
    "seed_statistics": "mean and sample standard deviation (ddof = 1) over seeds "
                       "42, 123, 2026: training variability, not test-sampling uncertainty",
    "bootstrap": "paired percentile bootstrap over independent source-design groups "
                 "(union of shared design id, exact and shape fingerprints); both models "
                 "see the same resampled groups; 95 % intervals",
}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def rel(p: Path) -> str:
    return Path(p).resolve().relative_to(ROOT).as_posix()


def class_names(cfg: dict) -> list[str]:
    return [n for _, n in sorted(load_segment_names(find_dataset_root(
        resolve_path(cfg["dataset"]["raw_dir"])) / "segment_names.json").items())]


# =========================================================================== freeze
def fingerprints(store: Path, ids: list[str]) -> tuple[dict[str, str], dict[str, str]]:
    """Exact and shape geometry fingerprints (Stage 07 definition); no labels involved."""
    exact, shape = {}, {}
    con = sqlite3.connect(f"file:{store.as_posix()}?mode=ro", uri=True)
    try:
        for pid in ids:
            blob = con.execute("SELECT bundle FROM parts WHERE part_id = ?",
                               (pid,)).fetchone()[0]
            exact[pid], shape[pid] = geometry_fingerprints(FeatureBundle.from_bytes(blob))
    finally:
        con.close()
    return exact, shape


def build_plan(cfg: dict) -> dict[str, Any]:
    acfg, ecfg = cfg["ablation"], cfg["final_evaluation"]
    names = class_names(cfg)
    seeds = [int(s) for s in acfg["seeds"]]
    runs = resolve_path(acfg["results_dir"]) / "runs"
    summary_path = resolve_path(acfg["results_dir"]) / "ablation_summary.json"
    summary = json.loads(summary_path.read_text())
    sel = summary.get("selection", {})
    if not sel.get("complete"):
        raise RuntimeError("ablation runs are incomplete: finish scripts/run_ablations.py")
    experiments, checkpoints = {}, []
    for key, spec in EXPERIMENTS.items():
        entry = {"label": spec.label, "description": spec.description, "model": spec.model,
                 "preset": spec.preset, "graph_inputs_from": spec.graph_preset,
                 "edge_input": spec.edge_input, "seeds": {}}
        for s in seeds:
            rec = json.loads((runs / f"{run_name(key, s)}.json").read_text())
            if file_sha256(ROOT / rec["checkpoint"]) != rec["checkpoint_sha256"]:
                raise PlanIntegrityError(f"{rec['checkpoint']} changed after training")
            entry["seeds"][str(s)] = {"checkpoint": rec["checkpoint"],
                                      "checkpoint_sha256": rec["checkpoint_sha256"],
                                      "best_epoch": rec["best_epoch"]}
            entry["architecture"] = rec["architecture"]
            entry["parameters_total"] = rec["parameters_total"]
            entry["parameters_active"] = rec["parameters_active"]
            checkpoints.append({"path": rec["checkpoint"], "sha256": rec["checkpoint_sha256"]})
        entry["validation_macro_f1_mean_sd"] = summary["experiments"][key]["macro_f1"]
        experiments[key] = entry
    selected = sel["selected_experiment"]
    dep_seed = int(acfg["deployment_seed"])

    split_dir = resolve_path(cfg["dataset"]["split_dir"])
    man = {s: read_manifest(split_dir / f"{s}.json")
           for s in ("train", "val", "test", "strict_quality")}
    train_val = man["train"]["part_ids"] + man["val"]["part_ids"]
    test_ids = man["test"]["part_ids"]
    log("geometry fingerprints for train, validation and test parts (no labels)")
    exact, shape = fingerprints(resolve_path(cfg["dataset"]["feature_store"]),
                                train_val + test_ids)
    design = {p: design_id(p) for p in train_val + test_ids}
    subsets, subset_counts = define_subsets(test_ids, train_val, design, exact,
                                            man["strict_quality"]["part_ids"])
    groups = build_groups(test_ids, {"design": {p: design[p] for p in test_ids},
                                     "exact": {p: exact[p] for p in test_ids},
                                     "shape": {p: shape[p] for p in test_ids}})
    group_of = {p: g for g, members in groups.items() for p in members}
    rng = np.random.default_rng(int(cfg["project"]["seed"]))
    val_ids = man["val"]["part_ids"]
    sample = sorted(rng.choice(val_ids, int(ecfg["inference_sample_parts"]),
                               replace=False).tolist())
    stats_path = resolve_path(cfg["preprocessing"]["statistics"])
    prep = json.loads(resolve_path("results/metrics/dataset_preparation_summary.json")
                      .read_text())
    norm = td.load_normalizer(td.DataSettings.from_config(cfg))
    return {
        "stage": "10", "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "protocol": [
            "All ablation runs completed and validation results summarised before this plan.",
            "The deployment architecture is the highest mean validation macro-F1; its "
            f"seed-{dep_seed} checkpoint is deployed regardless of test results.",
            "The official test split is loaded only by scripts/evaluate_final.py "
            "--allow-test after verifying this plan and every checkpoint hash.",
            "No model is tuned, retrained or re-selected after test results are seen.",
            "Subsets are defined from part ids, design ids, geometry fingerprints and "
            "quality flags only; test labels and predictions are never used to define them.",
        ],
        "class_names": names, "seeds": seeds,
        "experiments": experiments,
        "selection": {"rule": sel["rule"], "ranking": sel["ranking"],
                      "selected_experiment": selected, "deployment_seed": dep_seed,
                      "deployment_checkpoint": experiments[selected]["seeds"][str(dep_seed)]},
        "validation_summary_sha256": file_sha256(summary_path),
        "feature_schema": {"version": SCHEMA.version, "fingerprint": SCHEMA.fingerprint(),
                           "presets": {p: {"node": [SCHEMA.node_names[c] for c in
                                                    get_preset(p).node_columns(SCHEMA)],
                                           "edge": [SCHEMA.edge_names[c] for c in
                                                    get_preset(p).edge_columns(SCHEMA)]}
                                       for p in sorted({e.preset for e in
                                                        EXPERIMENTS.values()})}},
        "preprocessing": {"version": PREPROCESSING_VERSION,
                          "normalization_file": rel(stats_path),
                          "normalization_sha256": file_sha256(stats_path),
                          "normalization_train_fingerprint": norm.train_fingerprint},
        "split_fingerprints": {s: m["fingerprint"] for s, m in man.items()},
        "stage06_disclosure": prep["freeze"]["disclosure"],
        "test_subsets": {
            "definitions": {
                "official": "all eligible official test parts (Stage 07 inclusion policy)",
                "unseen_design": "official parts whose source design id (part id without "
                                 "the body suffix) is absent from train and validation, "
                                 "and with no exact geometry duplicate in train or "
                                 "validation",
                "duplicate_free": "official parts without an exact geometry duplicate in "
                                  "train or validation",
                "strict_quality": "official parts without the Stage 06 higher-residual "
                                  "flags (geometry_deviation, coarse_tessellation)"},
            "counts": {k: len(v) for k, v in subsets.items()} | subset_counts,
            "ids_sha256": {k: ids_sha256(v) for k, v in subsets.items()},
            "part_ids": subsets},
        "bootstrap": {"resamples": int(ecfg["bootstrap_resamples"]),
                      "seed": int(ecfg["bootstrap_seed"]),
                      "unit": "independent source-design groups within the test split",
                      "comparisons": [{"reference": a, "compared": b, "meaning": m}
                                      for a, b, m in TEST_COMPARISONS],
                      "groups": len(groups), "group_of": group_of},
        "metrics": METRIC_DEFINITIONS,
        "graph_size_bins": [int(b) for b in ecfg["graph_size_bins"]],
        "inference_sample_val_parts": sample,
        "checkpoints": checkpoints,
    }


# =========================================================================== evaluate
def load_test_graphs(cfg: dict, plan: dict, preset: str) -> GraphTensors:
    settings = td.DataSettings.from_config(cfg, in_memory=False)
    norm = td.load_normalizer(settings)
    ds = td.build_dataset("test", settings, allow_test=True, preset=preset, normalizer=norm)
    fp = plan["split_fingerprints"]["test"]
    key = f"{preset}|{norm.train_fingerprint}|{norm.version}|{norm.schema_fingerprint}|{fp}"
    path = resolve_path(cfg["gine"]["graph_cache_dir"]) / f"test_{preset}_{fp[:16]}.pt"
    gt = load_graphs(path, key)
    if gt is None:
        t = time.time()
        gt = stack_dataset(ds, "test")
        save_graphs(gt, path, key)
        log(f"test/{preset}: stacked {gt.num_graphs} graphs, {gt.num_nodes} faces in "
            f"{time.time() - t:.0f} s")
    rng = np.random.default_rng(0)
    for _ in range(5):
        check_against_pyg(gt, ds, sorted(rng.choice(gt.num_graphs, 64,
                                                    replace=False).tolist()))
    if gt.part_ids != plan["test_subsets"]["part_ids"]["official"]:
        raise RuntimeError("test graphs do not match the frozen official part ids")
    return gt


def predict(model: torch.nn.Module, gt: GraphTensors, mlp: bool) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        if mlp:
            return torch.cat([model(gt.x[s:s + 65536]).argmax(1)
                              for s in range(0, gt.num_nodes, 65536)]).cpu().numpy()
        return torch.cat([model(b.x, b.edge_index, b.edge_attr).argmax(1)
                          for b in gt.batches(1024, False)]).cpu().numpy()


def load_model(entry: dict, device: torch.device) -> torch.nn.Module:
    ck = load_checkpoint(ROOT / entry["checkpoint"], map_location=device)
    model = build_model(config_from_meta(ck["meta"])).to(device)
    model.load_state_dict(ck["model_state"])
    model.eval()
    return model


def run_predictions(cfg: dict, plan: dict, device: torch.device, out: Path,
                    reports_only: bool) -> tuple[dict, dict[str, Any]]:
    pred_dir = out / "predictions"
    idx_path = pred_dir / "test_index.npz"
    preds: dict[tuple[str, int], np.ndarray] = {}
    if reports_only:
        d = np.load(idx_path)
        index = {k: d[k] for k in d.files}
        index["part_ids"] = [str(p) for p in index["part_ids"]]
    else:
        graphs = {p: load_test_graphs(cfg, plan, p).to(device)
                  for p in ("face_only_edge_aware", "full")}
        ea, full = graphs["face_only_edge_aware"], graphs["full"]
        if not (torch.equal(ea.y, full.y) and torch.equal(ea.face_id, full.face_id)
                and torch.equal(ea.edge_index, full.edge_index)):
            raise RuntimeError("test presets disagree on labels, faces or edges")
        index = {"part_ids": ea.part_ids, "part_index": ea.part_index.cpu().numpy(),
                 "face_id": ea.face_id.cpu().numpy(), "y": ea.y.cpu().numpy(),
                 "num_faces": (ea.node_ptr[1:] - ea.node_ptr[:-1]).cpu().numpy()}
        pred_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(idx_path, part_ids=np.array(index["part_ids"]),
                            **{k: v for k, v in index.items() if k != "part_ids"})
    ih = index_sha256(index["part_ids"], index["face_id"], index["y"])
    for key, e in plan["experiments"].items():
        spec = EXPERIMENTS[key]
        for s, entry in e["seeds"].items():
            path = pred_dir / f"{run_name(key, int(s))}.npz"
            if path.exists():
                preds[(key, int(s))] = load_predictions(path, ih, entry["checkpoint_sha256"])
                continue
            if reports_only:
                raise FileNotFoundError(f"{path} missing: run without --reports-only")
            model = load_model(entry, device)
            view = edge_view(graphs[spec.graph_preset], spec.edge_input)
            p = predict(model, view, spec.model == "mlp")
            save_predictions(path, p, ih, entry["checkpoint_sha256"])
            preds[(key, int(s))] = load_predictions(path, ih, entry["checkpoint_sha256"])
            log(f"{run_name(key, int(s))}: test predictions cached "
                f"(accuracy {(p == index['y']).mean():.4f})")
            del model
    index["index_sha256"] = ih
    return preds, index


# --------------------------------------------------------------------------- reports
def face_mask(index: dict, part_ids: list[str]) -> np.ndarray:
    keep = set(part_ids)
    part_ok = np.array([p in keep for p in index["part_ids"]])
    return part_ok[index["part_index"]]


def metrics_tables(plan: dict, preds: dict, index: dict, names: list[str]) -> dict:
    y = index["y"]
    res: dict[str, Any] = {}
    k = len(names)
    for sub, _ in SUBSETS:
        m = face_mask(index, plan["test_subsets"]["part_ids"][sub])
        res[sub] = {"parts": len(plan["test_subsets"]["part_ids"][sub]),
                    "faces": int(m.sum()),
                    "class_support": np.bincount(y[m], minlength=k).tolist(),
                    "models": {}}
        for key in plan["experiments"]:
            res[sub]["models"][key] = {}
            for s in plan["seeds"]:
                p = preds[(key, s)][m]
                cm = np.bincount(y[m] * k + p, minlength=k * k).reshape(k, k)
                res[sub]["models"][key][s] = full_metrics(cm, names)
    return res


def write_tables(res: dict, plan: dict, names: list[str], out: Path) -> None:
    seeds = plan["seeds"]
    keys = ("accuracy", "macro_f1", "macro_f1_supported", "weighted_f1",
            "balanced_accuracy", "macro_precision", "macro_recall")
    with open(out / "test_summary.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["subset", "parts", "faces", "absent_classes", "experiment", "label",
                    "seeds", *[f"{m}_{x}" for m in keys for x in ("mean", "sd")],
                    *[f"{m}_seed{plan['selection']['deployment_seed']}" for m in keys]])
        for sub, _ in SUBSETS:
            r = res[sub]
            for key, e in plan["experiments"].items():
                ms = [r["models"][key][s] for s in seeds]
                dep = r["models"][key][plan["selection"]["deployment_seed"]]
                row = [sub, r["parts"], r["faces"], ";".join(ms[0]["absent_classes"]), key,
                       e["label"], len(seeds)]
                for m in keys:
                    row += [round(x, 6) for x in mean_sd([x[m] for x in ms])]
                row += [round(dep[m], 6) for m in keys]
                w.writerow(row)
    with open(out / "per_class_metrics.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["subset", "experiment", "seed", "class_id", "class", "precision",
                    "recall", "f1", "support", "predicted"])
        for sub, _ in SUBSETS:
            for key in plan["experiments"]:
                rows = {s: res[sub]["models"][key][s]["per_class"] for s in seeds}
                for i, n in enumerate(names):
                    for s in seeds:
                        c = rows[s][i]
                        w.writerow([sub, key, s, i, n, round(c["precision"], 6),
                                    round(c["recall"], 6), round(c["f1"], 6), c["support"],
                                    c["predicted"]])
                    for stat in ("mean", "sd"):
                        vals = [mean_sd([rows[s][i][f] for s in seeds])[
                            0 if stat == "mean" else 1] for f in ("precision", "recall", "f1")]
                        w.writerow([sub, key, stat, i, n, *[round(v, 6) for v in vals],
                                    rows[seeds[0]][i]["support"], ""])
    cms = {sub: {key: {str(s): {"raw": res[sub]["models"][key][s]["confusion_matrix"],
                                "row_normalized": res[sub]["models"][key][s][
                                    "confusion_matrix_row_normalized"]}
                       for s in seeds} for key in plan["experiments"]}
           for sub, _ in SUBSETS}
    (out / "confusion_matrices.json").write_text(json.dumps(
        {"class_order": names, "rows": "true class", "columns": "predicted class",
         "matrices": cms}))


def bootstrap_all(plan: dict, preds: dict, index: dict, names: list[str],
                  out: Path) -> dict:
    k, seeds = len(names), plan["seeds"]
    dep = seeds.index(plan["selection"]["deployment_seed"])
    y = index["y"]
    group_of = plan["bootstrap"]["group_of"]
    part_group = np.array([group_of[p] for p in index["part_ids"]])
    result: dict[str, Any] = {}
    rows = []
    for sub, _ in SUBSETS:
        m = face_mask(index, plan["test_subsets"]["part_ids"][sub])
        gids, ginv = np.unique(part_group[index["part_index"][m]], return_inverse=True)
        counts = resample_counts(len(gids), plan["bootstrap"]["resamples"],
                                 plan["bootstrap"]["seed"])
        gcm = {key: np.stack([group_confusions(ginv, y[m], preds[(key, s)][m], len(gids), k)
                              for s in seeds]) for key in plan["experiments"]}
        result[sub] = {"groups": len(gids), "comparisons": {}, "models": {}}
        for c in plan["bootstrap"]["comparisons"]:
            a, b = c["reference"], c["compared"]
            pb = paired_bootstrap(gcm[a], gcm[b], counts, names, seed_pos=dep)
            result[sub]["comparisons"][f"{b}-{a}"] = {"meaning": c["meaning"], **pb}
            for scope in ("seed_fixed", "seed_mean"):
                for metric in ("accuracy", "macro_f1", "weighted_f1"):
                    v = pb[scope][metric]
                    rows.append([sub, "paired_difference", f"{b}-{a}", c["meaning"], scope,
                                 metric, round(v["diff"], 6), round(v["ci95"][0], 6),
                                 round(v["ci95"][1], 6), round(v["share_le_0"], 4),
                                 len(gids), pb["resamples"]])
                for n in names:
                    v = pb[scope]["per_class_f1"][n]
                    rows.append([sub, "paired_difference", f"{b}-{a}", c["meaning"], scope,
                                 f"f1_{n}", round(v["diff"], 6), round(v["ci95"][0], 6),
                                 round(v["ci95"][1], 6), "", len(gids), pb["resamples"]])
        for key in plan["experiments"]:
            sb = single_bootstrap(gcm[key], counts, names, seed_pos=dep)
            result[sub]["models"][key] = sb
            point = batched_metrics(gcm[key][dep].sum(0))  # seed-fixed point estimate
            for metric in ("accuracy", "macro_f1", "weighted_f1"):
                rows.append([sub, "single_model", key, plan["experiments"][key]["label"],
                             "seed_fixed", metric, round(float(point[metric]), 6),
                             *[round(x, 6) for x in sb[metric]],
                             "", len(gids), plan["bootstrap"]["resamples"]])
            for i, n in enumerate(names):
                rows.append([sub, "single_model", key, plan["experiments"][key]["label"],
                             "seed_fixed", f"f1_{n}", round(float(point["per_class_f1"][i]), 6),
                             *[round(x, 6) for x in sb["per_class_f1"][n]], "", len(gids),
                             plan["bootstrap"]["resamples"]])
    with open(out / "bootstrap_intervals.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["subset", "kind", "comparison_or_model", "meaning", "scope", "metric",
                    "estimate", "ci95_low", "ci95_high", "share_diff_le_0", "groups",
                    "resamples"])
        w.writerows(rows)
    return result


def _metrics_on(mask: np.ndarray, y: np.ndarray, p: np.ndarray, names: list[str]) -> dict:
    k = len(names)
    cm = np.bincount(y[mask] * k + p[mask], minlength=k * k).reshape(k, k)
    m = full_metrics(cm, names)
    return {"faces": int(mask.sum()), "accuracy": m["accuracy"], "macro_f1": m["macro_f1"],
            "macro_f1_supported": m["macro_f1_supported"], "absent_classes":
            m["absent_classes"], "per_class_f1": {c["class_name"]: c["f1"]
                                                  for c in m["per_class"]}}


def error_analysis(plan: dict, preds: dict, index: dict, names: list[str],
                   res: dict) -> dict:
    sel, dep = plan["selection"]["selected_experiment"], plan["selection"]["deployment_seed"]
    seeds = plan["seeds"]
    y, pi = index["y"], index["part_index"]
    off = np.ones(len(y), bool)
    unseen = face_mask(index, plan["test_subsets"]["part_ids"]["unseen_design"])
    strict = face_mask(index, plan["test_subsets"]["part_ids"]["strict_quality"])
    mp, gp = preds[("A", dep)], preds[(sel, dep)]
    out: dict[str, Any] = {"selected_experiment": sel, "seed": dep,
                           "reference": "A (MLP), same seed", "subset": "official"}
    for name, m in (("official", off), ("unseen_design", unseen)):
        out[f"changes_vs_mlp_{name}"] = {
            "faces": int(m.sum()),
            "mlp_errors_corrected": int(((mp != y) & (gp == y) & m).sum()),
            "new_errors_introduced": int(((mp == y) & (gp != y) & m).sum()),
            "both_wrong": int(((mp != y) & (gp != y) & m).sum()),
            "both_wrong_same_prediction": int(((mp != y) & (gp == mp) & m).sum())}
    pairs = []
    for t, p in FOCUS_PAIRS:
        i, j = names.index(t), names.index(p)
        row = {"true": t, "predicted": p, "support": int((y == i).sum())}
        for key in plan["experiments"]:
            row[key] = int(((y == i) & (preds[(key, dep)] == j)).sum())
            row[f"{key}_seed_mean"] = float(np.mean([((y == i) & (preds[(key, s)] == j))
                                                     .sum() for s in seeds]))
        pairs.append(row)
    out["focus_confusions_official"] = pairs
    cls = {}
    for c in FOCUS_CLASSES:
        i = names.index(c)
        entry: dict[str, Any] = {"support_faces": int((y == i).sum()),
                                 "support_parts": int(np.unique(pi[y == i]).size),
                                 "unseen_design_support_faces": int(((y == i) & unseen)
                                                                    .sum())}
        for key, p in (("A", mp), (sel, gp)):
            pc = res["official"]["models"][key][dep]["per_class"][i]
            wrong = Counter(names[j] for j in p[(y == i) & (p != i)])
            fp = Counter(names[j] for j in y[(p == i) & (y != i)])
            entry[key] = {"precision": pc["precision"], "recall": pc["recall"],
                          "f1": pc["f1"], "f1_seed_mean_sd": mean_sd(
                              [res["official"]["models"][key][s]["per_class"][i]["f1"]
                               for s in seeds]),
                          "missed_as": wrong.most_common(3),
                          "false_positives_from": fp.most_common(3)}
        cls[c] = entry
    out["focus_classes_official"] = cls
    cm = np.array(res["official"]["models"][sel][dep]["confusion_matrix"])
    off_diag = [(int(cm[i, j]), names[i], names[j]) for i in range(len(names))
                for j in range(len(names)) if i != j]
    out["remaining_top_errors_official"] = [
        {"true": t, "predicted": p, "faces": n, "share_of_true_class": n / int(cm[names.index(
            t)].sum())} for n, t, p in sorted(off_diag, reverse=True)[:8]]
    seen = ~unseen
    out["seen_vs_unseen_design"] = {
        key: {"seen_design": [_metrics_on(seen, y, preds[(key, s)], names) for s in seeds],
              "unseen_design": [_metrics_on(unseen, y, preds[(key, s)], names)
                                for s in seeds]}
        for key in ("A", "C", "D", sel)}
    for v in out["seen_vs_unseen_design"].values():
        v["summary"] = {part: {m: mean_sd([x[m] for x in v[part]])
                               for m in ("accuracy", "macro_f1")}
                        for part in ("seen_design", "unseen_design")}
        v["summary"]["parts"] = {"seen_design": int(np.unique(pi[seen]).size),
                                 "unseen_design": int(np.unique(pi[unseen]).size)}
    bins = plan["graph_size_bins"]
    nf = index["num_faces"][pi]
    size_rows = []
    for lo, hi in zip(bins, [*bins[1:], None], strict=True):
        m = (nf >= lo) & ((nf < hi) if hi else True)
        row = {"faces_per_part": f"{lo}-{hi - 1}" if hi else f"{lo}+",
               "parts": int(np.unique(pi[m]).size), "faces": int(m.sum())}
        for key in ("A", "C", "D", sel):
            ms = [_metrics_on(m, y, preds[(key, s)], names) for s in seeds]
            row[key] = {"accuracy": mean_sd([x["accuracy"] for x in ms]),
                        "macro_f1": mean_sd([x["macro_f1"] for x in ms]),
                        "absent_classes": ms[0]["absent_classes"]}
        size_rows.append(row)
    out["by_graph_size_official"] = size_rows
    out["higher_residual_parts"] = {
        "definition": "official test parts carrying a Stage 06 geometry_deviation or "
                      "coarse_tessellation flag (excluded from strict_quality)",
        "parts": int(np.unique(pi[~strict]).size), "faces": int((~strict).sum()),
        **{key: {"flagged": mean_sd([_metrics_on(~strict, y, preds[(key, s)], names)[
            "accuracy"] for s in seeds]),
                 "strict": mean_sd([_metrics_on(strict, y, preds[(key, s)], names)[
                     "accuracy"] for s in seeds]),
                 "metric": "accuracy mean, sd over seeds"} for key in ("A", sel)}}
    # representative cases (fixed rules, deployment seed) ------------------------------
    n_parts = len(index["part_ids"])
    faces = np.bincount(pi, minlength=n_parts)
    g_ok = np.bincount(pi, weights=(gp == y), minlength=n_parts)
    m_ok = np.bincount(pi, weights=(mp == y), minlength=n_parts)
    unseen_part = np.zeros(n_parts, bool)
    unseen_part[np.unique(pi[unseen])] = True
    big = faces >= 15
    cases = []
    for kind, mask, score in (
            ("success_unseen_design", big & unseen_part, g_ok - m_ok),
            ("success_official", big & ~unseen_part, g_ok - m_ok),
            ("failure_unseen_design", big & unseen_part, -(g_ok / np.maximum(faces, 1))),
            ("failure_regression_vs_mlp", big, m_ok - g_ok)):
        idx = np.flatnonzero(mask)
        if not len(idx):
            continue
        best = idx[np.lexsort((np.array(index["part_ids"])[idx], -score[idx]))[0]]
        sel_faces = pi == best
        conf = Counter((names[a], names[b]) for a, b in zip(y[sel_faces], gp[sel_faces],
                                                             strict=True) if a != b)
        cases.append({"kind": kind, "part_id": index["part_ids"][best],
                      "faces": int(faces[best]), "mlp_correct": int(m_ok[best]),
                      f"{sel}_correct": int(g_ok[best]),
                      "main_errors": [f"{a}->{b} x{n}" for (a, b), n in conf.most_common(3)]})
    out["representative_cases"] = {
        "rules": {"success_*": "most faces gained over the MLP, parts with >= 15 faces, "
                               "ties by part id",
                  "failure_unseen_design": "lowest selected-model accuracy among unseen-"
                                           "design parts with >= 15 faces",
                  "failure_regression_vs_mlp": "most faces lost relative to the MLP"},
        "cases": cases}
    return out


# --------------------------------------------------------------------------- benchmark
def _timed(fn: Any, reps: int, warmup: int, cuda: bool) -> list[float]:
    for _ in range(warmup):
        fn()
    if cuda:
        torch.cuda.synchronize()
    out = []
    for _ in range(reps):
        t = time.perf_counter()
        fn()
        if cuda:
            torch.cuda.synchronize()
        out.append(1000 * (time.perf_counter() - t))
    return out


def _stats(ms: list[float]) -> dict[str, float]:
    return {"median_ms": float(np.median(ms)), "p95_ms": float(np.percentile(ms, 95)),
            "mean_ms": float(np.mean(ms)), "n": len(ms)}


def _bench_device(dev: torch.device, entry: dict, val_gt: GraphTensors, med: int, ds: Any,
                  med_pid: str, graph_inputs: Any, sample: list[str], tmp: Path) -> dict:
    """Latency and throughput of the deployment model on one device."""
    from cad_gnn.cad.step_reader import read_step
    from cad_gnn.cad.topology import extract_topology
    from cad_gnn.features.extract import extract_features

    cuda = dev.type == "cuda"
    model = load_model(entry, dev)
    gt = val_gt.to(dev)
    g1 = gt.batch(torch.tensor([med]))
    r: dict[str, Any] = {}
    with torch.no_grad():
        r["graph_forward_median_part"] = _stats(_timed(
            lambda: model(g1.x, g1.edge_index, g1.edge_attr), 200, 20, cuda))
        bundle = ds.bundle(med_pid)

        def single() -> np.ndarray:
            x, ei, ea = graph_inputs(bundle, dev)
            return model(x, ei, ea).argmax(1).cpu().numpy()
        r["single_part_from_stored_features"] = _stats(_timed(single, 100, 10, cuda))
        r["single_part_matches_batched"] = bool(
            (single() == model(g1.x, g1.edge_index, g1.edge_attr).argmax(1)
             .cpu().numpy()).all())
        thr = {}
        for bs in ((64, 256, 1024) if cuda else (64, 256)):
            batches = [b for b in gt.batches(bs, False)]
            t = _timed(lambda bl=batches: [model(b.x, b.edge_index, b.edge_attr)
                                           for b in bl], 3, 1, cuda)
            thr[str(bs)] = {"graphs_per_s": gt.num_graphs / (np.median(t) / 1000),
                            "faces_per_s": gt.num_nodes / (np.median(t) / 1000),
                            "epoch_ms_median": float(np.median(t))}
        r["batched_throughput_val_split"] = thr

        stages: dict[str, list[float]] = {k: [] for k in (
            "read_step", "topology", "features", "graph_and_normalise", "model",
            "total")}
        agree = []
        for rep in range(4):
            for pid in sample:
                t0 = time.perf_counter()
                imp = read_step(tmp / f"{pid}.stp")
                t1 = time.perf_counter()
                topo = extract_topology(imp.shape, pid)
                t2 = time.perf_counter()
                b = extract_features(topo)
                t3 = time.perf_counter()
                x, ei, ea = graph_inputs(b, dev)
                if cuda:
                    torch.cuda.synchronize()
                t4 = time.perf_counter()
                pr = model(x, ei, ea).argmax(1).cpu().numpy()
                t5 = time.perf_counter()
                if rep == 0:  # first pass is the warm-up
                    stored = ds.bundle(pid)
                    xs, eis, eas = graph_inputs(stored, dev)
                    agree.append(bool((pr == model(xs, eis, eas).argmax(1).cpu()
                                       .numpy()).all()))
                    continue
                for k_, v in zip(stages, (t1 - t0, t2 - t1, t3 - t2, t4 - t3, t5 - t4,
                                          t5 - t0), strict=True):
                    stages[k_].append(1000 * v)
        r["step_to_prediction"] = {k_: _stats(v) for k_, v in stages.items()}
        r["step_predictions_match_stored_features"] = agree
    return r


def inference_benchmark(cfg: dict, plan: dict) -> dict:
    """Deployment checkpoint on CPU and GPU. Uses validation parts only."""
    sel = plan["selection"]["selected_experiment"]
    spec = EXPERIMENTS[sel]
    entry = plan["selection"]["deployment_checkpoint"]
    settings = td.DataSettings.from_config(cfg, in_memory=False)
    norm = td.load_normalizer(settings)
    preset = get_preset(spec.preset)
    val_gt = load_graphs(resolve_path(cfg["gine"]["graph_cache_dir"]) /
                         f"val_{spec.graph_preset}_{plan['split_fingerprints']['val'][:16]}.pt",
                         f"{spec.graph_preset}|{norm.train_fingerprint}|{norm.version}|"
                         f"{norm.schema_fingerprint}|{plan['split_fingerprints']['val']}")
    if val_gt is None:
        raise RuntimeError("validation graph cache missing: run scripts/run_ablations.py")
    val_gt = edge_view(val_gt, spec.edge_input)
    counts = (val_gt.node_ptr[1:] - val_gt.node_ptr[:-1]).numpy()
    med = int(np.flatnonzero(counts == int(np.median(counts)))[0])
    ds = td.build_dataset("val", settings, preset=spec.graph_preset, normalizer=norm)
    med_pid = val_gt.part_ids[med]
    sample = plan["inference_sample_val_parts"]
    raw = resolve_path(cfg["dataset"]["raw_dir"])
    tmp = Path(tempfile.mkdtemp())
    with zipfile.ZipFile(raw / "downloads" / f"{TOP_DIR}.zip") as z:
        for pid in sample:
            (tmp / f"{pid}.stp").write_bytes(z.read(f"{TOP_DIR}/breps/step/{pid}.stp"))

    def graph_inputs(bundle: FeatureBundle, dev: torch.device) -> tuple:
        d = apply_preset(norm.transform(bundle_to_data(bundle)), preset)
        ea = d.edge_attr if spec.edge_input != "adjacency" else d.edge_attr[:, :0]
        if spec.edge_input == "zeros":
            ea = torch.zeros_like(ea)
        if spec.edge_input == "empty":
            return d.x.to(dev), d.edge_index[:, :0].to(dev), ea[:0].to(dev)
        return d.x.to(dev), d.edge_index.to(dev), ea.to(dev)

    result: dict[str, Any] = {
        "model": {"experiment": sel, "label": spec.label, "checkpoint": entry["checkpoint"]},
        "hardware": {"cpu": platform.processor(), "torch_threads": torch.get_num_threads(),
                     "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available()
                     else None, "torch": torch.__version__,
                     "torch_geometric": torch_geometric.__version__},
        "median_graph": {"part_id": med_pid, "faces": int(counts[med]),
                         "directed_edges": int(val_gt.edge_ptr[med + 1] -
                                               val_gt.edge_ptr[med])},
        "excluded": "visualisation, zip extraction and model loading",
        "devices": {}}
    for dev_name in ("cpu", "cuda"):
        if dev_name == "cuda" and not torch.cuda.is_available():
            continue
        result["devices"][dev_name] = _bench_device(
            torch.device(dev_name), entry, val_gt, med, ds, med_pid, graph_inputs, sample,
            tmp)
    nf = [int(counts[val_gt.part_ids.index(p)]) for p in sample]
    result["step_sample"] = {"parts": sample, "faces": nf, "repeats": 3,
                             "warmup": "one pass over the sample",
                             "faces_median": statistics.median(nf)}
    return result


# --------------------------------------------------------------------------- manifest
def deployment_manifest(cfg: dict, plan: dict, plan_hash: str, res: dict) -> dict:
    sel = plan["selection"]["selected_experiment"]
    entry = plan["selection"]["deployment_checkpoint"]
    ck = load_checkpoint(ROOT / entry["checkpoint"], map_location="cpu")
    meta = ck["meta"]
    spec = EXPERIMENTS[sel]
    dep = plan["selection"]["deployment_seed"]
    off = res["official"]["models"][sel][dep]
    return {
        "stage": "10", "purpose": "frozen model for Stage 11 inference",
        "selected_experiment": sel, "label": spec.label, "seed": dep,
        "selection_rule": plan["selection"]["rule"],
        "checkpoint": entry["checkpoint"], "checkpoint_sha256": entry["checkpoint_sha256"],
        "best_epoch": int(ck["epoch"]),
        "model_name": meta["model_name"], "architecture": meta["architecture"],
        "edge_input": spec.edge_input, "preset": spec.preset,
        "node_feature_names": meta["feature_names"],
        "edge_feature_names": meta.get("edge_feature_names", []),
        "feature_schema": {"version": meta["feature_schema_version"],
                           "fingerprint": meta["feature_schema_fingerprint"]},
        "normalization": plan["preprocessing"],
        "class_mapping": {str(i): n for i, n in enumerate(plan["class_names"])},
        "output": "per-face logits in class_mapping order; argmax = predicted operation",
        "pipeline": ["read_step", "extract_topology", "extract_features", "bundle_to_data",
                     "FeatureNormalizer.transform", f"apply_preset({spec.preset!r})",
                     "model(x, edge_index, edge_attr)"],
        "validation_macro_f1_mean_sd": plan["experiments"][sel]["validation_macro_f1_mean_sd"],
        "official_test": {k: off[k] for k in ("accuracy", "macro_f1", "weighted_f1")},
        "frozen_plan_sha256": plan_hash,
    }


# --------------------------------------------------------------------------- plots
def make_plots(plan: dict, res: dict, bench: dict | None, names: list[str],
               plots: Path) -> None:
    from cad_gnn.visualization.evaluation_plots import (
        final_comparison_plot,
        final_confusion,
        latency_plot,
        per_class_plot,
        subset_plot,
    )
    seeds = plan["seeds"]
    sel, dep = plan["selection"]["selected_experiment"], plan["selection"]["deployment_seed"]
    labels = {k: e["label"] for k, e in plan["experiments"].items()}
    off = res["official"]
    vals = {k: {m: [off["models"][k][s][m] for s in seeds]
                for m in ("accuracy", "macro_f1", "weighted_f1")} for k in labels}
    final_comparison_plot(vals, labels, sel, f"official eligible test, {off['parts']:,} parts "
                          f"/ {off['faces']:,} faces",
                          "Final held-out test comparison (official test split)",
                          plots / "final_model_comparison.png")
    series_keys = ["A", "C", "D"] + ([sel] if sel not in ("A", "C", "D") else [])
    series_keys = [k for k in series_keys if k != sel] + [sel]
    per_class_plot(names, [(k, labels[k], np.array([[c["f1"] for c in off["models"][k][s][
        "per_class"]] for s in seeds])) for k in series_keys], off["class_support"],
        "Per-class F1, official test split (faces per class in brackets)",
        plots / "per_class_model_comparison.png")
    sub_vals = {k: {s_: [res[s_]["models"][k][s]["macro_f1"] for s in seeds]
                    for s_, _ in SUBSETS} for k in labels}
    sub_labels = [(s_, f"{lab} ({res[s_]['parts']:,} parts)") for s_, lab in SUBSETS]
    subset_plot(sub_vals, labels, sub_labels, sel, plots / "official_vs_unseen_design.png",
                "Official test vs harder test subsets (filled = official, open = subsets)")
    cm = np.array(off["models"][sel][dep]["confusion_matrix"])
    final_confusion(cm, names, f"{labels[sel]} (seed {dep}), official test: row-normalised "
                    "recall %", plots / "final_confusion_matrix.png")
    if bench:
        rows = []
        for d, r in bench["devices"].items():
            rows.append(("Graph forward (median part)", d,
                         r["graph_forward_median_part"]["median_ms"],
                         r["graph_forward_median_part"]["p95_ms"]))
            rows.append(("Single part from stored features", d,
                         r["single_part_from_stored_features"]["median_ms"],
                         r["single_part_from_stored_features"]["p95_ms"]))
            rows.append(("STEP file to prediction", d,
                         r["step_to_prediction"]["total"]["median_ms"],
                         r["step_to_prediction"]["total"]["p95_ms"]))
        mg = bench["median_graph"]
        latency_plot(rows, f"Inference latency, deployment model ({labels[sel]})",
                     f"Median validation part: {mg['faces']} faces. STEP sample: "
                     f"{len(bench['step_sample']['parts'])} validation parts x 3 repeats. "
                     f"GPU: {bench['hardware']['gpu']}.", plots / "inference_latency.png")


# =========================================================================== main
def main() -> int:  # noqa: C901, PLR0915
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default=None)
    ap.add_argument("--freeze", action="store_true", help="write the frozen plan only")
    ap.add_argument("--allow-test", action="store_true",
                    help="explicitly enable official test loading (final evaluation)")
    ap.add_argument("--reports-only", action="store_true",
                    help="rebuild reports from cached predictions")
    ap.add_argument("--skip-benchmark", action="store_true")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    t0 = time.time()
    cfg = load_config(args.config)
    ecfg = cfg["final_evaluation"]
    out = resolve_path(ecfg["results_dir"])
    plan_path = resolve_path(ecfg["plan"])
    if args.freeze:
        plan = build_plan(cfg)
        digest = freeze_plan(plan_path, plan)
        c = plan["test_subsets"]["counts"]
        log(f"plan frozen ({digest[:16]}): selected {plan['selection']['selected_experiment']}"
            f" seed {plan['selection']['deployment_seed']}; subsets {c}")
        return 0
    if not args.allow_test:
        raise td.TestSplitAccessError("final evaluation loads the official test split: "
                                      "pass --allow-test explicitly")
    names = class_names(cfg)
    plan = load_plan(plan_path)
    plan_hash = json.loads(plan_path.read_text())["plan_sha256"]
    verify_files(plan["checkpoints"], ROOT, file_sha256)
    verify_files([{"path": plan["preprocessing"]["normalization_file"],
                   "sha256": plan["preprocessing"]["normalization_sha256"]}], ROOT,
                 file_sha256)
    split_dir = resolve_path(cfg["dataset"]["split_dir"])
    for s, fp in plan["split_fingerprints"].items():
        if read_manifest(split_dir / f"{s}.json")["fingerprint"] != fp:
            raise PlanIntegrityError(f"split {s} changed since the plan was frozen")
    log(f"plan {plan_hash[:16]} and {len(plan['checkpoints'])} checkpoints verified")
    device = torch.device(args.device or cfg["training"].get("device", "cuda"))
    out.mkdir(parents=True, exist_ok=True)
    preds, index = run_predictions(cfg, plan, device, out, args.reports_only)
    off_y = index["y"]
    with open(resolve_path("results/metrics/split_class_distribution.csv"), newline="") as fh:
        expected = [int(r["test_faces"]) for r in csv.DictReader(fh)]
    data_checks = {
        "test_parts": len(index["part_ids"]), "test_faces": int(len(off_y)),
        "class_counts_match_stage07": np.bincount(off_y, minlength=len(names)).tolist()
        == expected}
    if not data_checks["class_counts_match_stage07"]:
        raise RuntimeError("test labels disagree with the Stage 07 class distribution")
    res = metrics_tables(plan, preds, index, names)
    write_tables(res, plan, names, out)
    log("metrics written; bootstrap")
    boot = bootstrap_all(plan, preds, index, names, out)
    errors = error_analysis(plan, preds, index, names, res)
    (out / "error_analysis.json").write_text(json.dumps(errors, indent=1))
    bench_path = out / "inference_benchmark.json"
    bench = None
    if not args.skip_benchmark and not (args.reports_only and bench_path.exists()):
        log("inference benchmark")
        bench = inference_benchmark(cfg, plan)
        bench_path.write_text(json.dumps(bench, indent=1))
    elif bench_path.exists():
        bench = json.loads(bench_path.read_text())
    manifest = deployment_manifest(cfg, plan, plan_hash, res)
    (out / "deployment_manifest.json").write_text(json.dumps(manifest, indent=1))
    make_plots(plan, res, bench, names, resolve_path("results/plots"))
    summary = {
        "stage": "10", "plan_sha256": plan_hash, "data_checks": data_checks,
        "subsets": {s: {"parts": res[s]["parts"], "faces": res[s]["faces"],
                        "class_support": dict(zip(names, res[s]["class_support"],
                                                  strict=True)),
                        "absent_classes": [n for n, c in zip(names, res[s]["class_support"],
                                                             strict=True) if c == 0],
                        "bootstrap_groups": boot[s]["groups"]} for s, _ in SUBSETS},
        "subset_definition_counts": plan["test_subsets"]["counts"],
        "results": {s: {k: {m: mean_sd([res[s]["models"][k][sd][m] for sd in plan["seeds"]])
                            for m in ("accuracy", "macro_f1", "macro_f1_supported",
                                      "weighted_f1", "balanced_accuracy")}
                        for k in plan["experiments"]} for s, _ in SUBSETS},
        "per_class_f1": {s: {k: {n: mean_sd([res[s]["models"][k][sd]["per_class"][i]["f1"]
                                             for sd in plan["seeds"]])
                                 for i, n in enumerate(names)} for k in plan["experiments"]}
                         for s, _ in SUBSETS},
        "bootstrap": boot,
        "selected_experiment": plan["selection"]["selected_experiment"],
        "deployment_checkpoint": plan["selection"]["deployment_checkpoint"],
        "test_access": {"allow_test": True, "entry_point": "scripts/evaluate_final.py",
                        "after_plan_frozen": True, "tuning_after_test": False},
        "wall_s": round(time.time() - t0, 1),
    }
    (out / "evaluation_summary.json").write_text(json.dumps(summary, indent=1))
    sel = plan["selection"]["selected_experiment"]
    for s, _ in SUBSETS:
        r = summary["results"][s]
        log(f"{s:<15} " + "  ".join(f"{k} {r[k]['macro_f1'][0]:.3f}" for k in r) +
            f"   (selected {sel})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
