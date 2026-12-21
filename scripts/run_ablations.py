"""Stage 10: controlled ablation study, six variants x three seeds (validation only).

The official test split is never loaded: ``allow_test`` stays False, and a runtime guard
refuses and counts any test-split request. Completed compatible runs are skipped. An
interrupted run resumes from its ``last.pt``. The completed seed-42 Stage 08 (A) and
Stage 09 (D) checkpoints are reused and never retrained.

Usage::

    .venv/Scripts/python.exe scripts/run_ablations.py                 # run / resume all
    .venv/Scripts/python.exe scripts/run_ablations.py --only C --seeds 123
    .venv/Scripts/python.exe scripts/run_ablations.py --report-only   # tables + plot
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).parent))

import cad_gnn.datasets.training_data as td  # noqa: E402
from cad_gnn.datasets.fusion_gallery import find_dataset_root, load_segment_names  # noqa: E402
from cad_gnn.datasets.splitting import read_manifest  # noqa: E402
from cad_gnn.evaluation.stats import full_metrics, mean_sd  # noqa: E402
from cad_gnn.features.schema import SCHEMA  # noqa: E402
from cad_gnn.graph.presets import get_preset  # noqa: E402
from cad_gnn.models.mlp import count_parameters  # noqa: E402
from cad_gnn.training.ablation import (  # noqa: E402
    EXPERIMENTS,
    VALIDATION_COMPARISONS,
    ExperimentSpec,
    active_parameters,
    build_model,
    check_matched_nodes,
    edge_view,
    file_sha256,
    forward_fn,
    is_complete,
    mlp_forward,
    model_config,
    run_name,
)
from cad_gnn.training.checkpoint import load_checkpoint  # noqa: E402
from cad_gnn.training.face_data import face_batches  # noqa: E402
from cad_gnn.training.graph_data import GraphTensors  # noqa: E402
from cad_gnn.training.loop import (  # noqa: E402
    Trainer,
    TrainerConfig,
    evaluate,
    make_optimizer,
    make_scheduler,
)
from cad_gnn.utils.config import load_config, resolve_path  # noqa: E402

TEST_REQUESTS = {"count": 0}
_original_split_part_ids = td.split_part_ids


def _guarded_split_part_ids(split: str, *a: Any, **kw: Any) -> list[str]:
    if split == "test":
        TEST_REQUESTS["count"] += 1
        raise td.TestSplitAccessError("Stage 10 ablations must not load the test split")
    return _original_split_part_ids(split, *a, **kw)


td.split_part_ids = _guarded_split_part_ids

from train_gnn import check_against_stage07, load_graph_splits  # noqa: E402
from train_mlp import EVAL_BATCH, load_faces  # noqa: E402

EVAL_GRAPHS = 1024
ROOT = resolve_path(".")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def rel(p: Path) -> str:
    return Path(p).resolve().relative_to(ROOT).as_posix()


# --------------------------------------------------------------------------- context
class Context:
    """Data, weights and metadata shared by every run (loaded once)."""

    def __init__(self, cfg: dict, device: torch.device, need_data: bool) -> None:
        self.cfg, self.device = cfg, device
        self.acfg, self.tcfg, self.gcfg = cfg["ablation"], cfg["training"], cfg["gine"]
        self.names = [n for _, n in sorted(load_segment_names(find_dataset_root(
            resolve_path(cfg["dataset"]["raw_dir"])) / "segment_names.json").items())]
        seed0 = int(cfg["project"]["seed"])
        self.settings = td.DataSettings.from_config(cfg, in_memory=True, seed=seed0)
        self.train_fp = read_manifest(self.settings.split_dir / "train.json")["fingerprint"]
        self.val_fp = read_manifest(self.settings.split_dir / "val.json")["fingerprint"]
        wdoc = json.loads(resolve_path(cfg["class_weights"]["file"]).read_text())
        if wdoc["train_split_fingerprint"] != self.train_fp or wdoc["class_names"] != \
                self.names:
            raise RuntimeError("class weights do not match the frozen training split")
        self.scheme = cfg["class_weights"]["scheme"]
        self.weight = torch.tensor(wdoc["weights"][self.scheme], dtype=torch.float32,
                                   device=device)
        self.templates = {
            "mlp": load_checkpoint(resolve_path(cfg["mlp"]["checkpoint_dir"]) / "best.pt",
                                   map_location="cpu")["meta"],
            "gine": load_checkpoint(resolve_path(cfg["gine"]["checkpoint_dir"]) / "best.pt",
                                    map_location="cpu")["meta"]}
        check_matched_nodes()
        self.graphs: dict[str, dict[str, GraphTensors]] = {}
        self.faces: dict = {}
        self.data_checks: dict[str, Any] = {}
        if need_data:
            self._load_data(seed0)

    def _load_data(self, seed: int) -> None:
        cache = resolve_path(self.gcfg["graph_cache_dir"])
        for preset in ("face_only_edge_aware", "full"):
            g, checks = load_graph_splits(self.settings, cache, preset, verify=3, seed=seed)
            checks |= check_against_stage07(g, self.names)
            self.data_checks[preset] = checks
            self.graphs[preset] = g
        ea, full = self.graphs["face_only_edge_aware"], self.graphs["full"]
        for s in ("train", "val"):
            same = (ea[s].part_ids == full[s].part_ids and torch.equal(ea[s].y, full[s].y)
                    and torch.equal(ea[s].face_id, full[s].face_id)
                    and torch.equal(ea[s].edge_index, full[s].edge_index)
                    and torch.equal(ea[s].edge_attr, full[s].edge_attr))
            if not same:
                raise RuntimeError(f"{s}: full and edge-aware graphs differ beyond x")
        self.faces = load_faces(self.settings, resolve_path(self.cfg["mlp"]["flat_cache_dir"]),
                                "face_only", verify_sample=200, seed=seed)
        for s in ("train", "val"):
            f, g = self.faces[s], ea[s]
            if not (f.part_ids == g.part_ids and torch.equal(f.x, g.x)
                    and torch.equal(f.y, g.y) and torch.equal(f.face_id, g.face_id)):
                raise RuntimeError(f"{s}: MLP faces differ from the graph node inputs")
        self.data_checks["mlp_faces_equal_graph_nodes"] = True
        self.data_checks["full_graphs_share_edges_and_labels"] = True
        self._dev_key: str | None = None
        self._dev: dict = {}

    def on_device(self, key: str) -> dict:
        """Only the active variant's inputs live on the GPU, so peak memory is comparable
        with the Stage 08/09 runs (one dataset resident at a time)."""
        if key != self._dev_key:
            self._dev = {}
            torch.cuda.empty_cache()
            src = self.faces if key == "mlp" else self.graphs[key]
            self._dev = {s: g.to(self.device) for s, g in src.items()}
            self._dev_key = key
        return self._dev

    # ------------------------------------------------------------------ per-run pieces
    def meta(self, spec: ExperimentSpec, arch: Any, seed: int) -> dict:
        base = copy.deepcopy(self.templates["mlp" if spec.model == "mlp" else "gine"])
        p = get_preset(spec.preset)
        base.update({
            "model_name": {"mlp": "FaceMLP", "gine": "FaceGINE", "gin": "FaceGIN"}[spec.model],
            "architecture": arch.to_dict(), "preset": spec.preset,
            "feature_names": [SCHEMA.node_names[c] for c in p.node_columns(SCHEMA)],
            "seed": seed, "experiment": spec.key, "edge_input": spec.edge_input})
        if spec.model == "mlp":
            base["batch_size"] = int(self.acfg["mlp_batch_size"])
        else:
            base["edge_feature_names"] = [SCHEMA.edge_names[c]
                                          for c in p.edge_columns(SCHEMA)]
            base["batch_size_graphs"] = int(self.acfg["gnn_batch_size"])
        return base

    def arch(self, spec: ExperimentSpec) -> Any:
        return model_config(spec, len(self.names), int(self.gcfg["hidden_dim"]),
                            int(self.gcfg["num_layers"]), float(self.gcfg["dropout"]),
                            mlp_arch=self.templates["mlp"]["architecture"])

    def batches(self, spec: ExperimentSpec, seed: int) -> tuple[Any, Any, Any, Any]:
        """(train(ep), val(), train_eval(), forward_fn) for one variant."""
        if spec.model == "mlp":
            f, bs = self.on_device("mlp"), int(self.acfg["mlp_batch_size"])
            return (lambda ep: face_batches(f["train"], bs, True, seed, ep),
                    lambda: face_batches(f["val"], EVAL_BATCH, False),
                    lambda: face_batches(f["train"], EVAL_BATCH, False), mlp_forward)
        g = self.on_device(spec.graph_preset)
        tr, va = edge_view(g["train"], spec.edge_input), edge_view(g["val"],
                                                                   spec.edge_input)
        bs = int(self.acfg["gnn_batch_size"])
        return (lambda ep: tr.batches(bs, True, seed, ep),
                lambda: va.batches(EVAL_GRAPHS, False),
                lambda: tr.batches(EVAL_GRAPHS, False), forward_fn)


# --------------------------------------------------------------------------- one run
def run_one(ctx: Context, key: str, seed: int, max_epochs: int) -> dict:
    spec = EXPERIMENTS[key]
    name = run_name(key, seed)
    runs_dir = resolve_path(ctx.acfg["results_dir"]) / "runs"
    record_path = runs_dir / f"{name}.json"
    reused = key in ctx.acfg["reuse"] and seed == int(ctx.cfg["project"]["seed"])
    ckpt_dir = (resolve_path(ctx.acfg["reuse"][key]) if reused
                else resolve_path(ctx.acfg["checkpoint_dir"]) / name)
    if record_path.exists():
        rec = json.loads(record_path.read_text())
        best = ROOT / rec["checkpoint"]
        if best.exists() and file_sha256(best) == rec["checkpoint_sha256"]:
            log(f"{name}: complete and unchanged, skipping")
            return rec
        raise RuntimeError(f"{name}: record exists but {best} changed or is missing")

    arch = ctx.arch(spec)
    meta = ctx.meta(spec, arch, seed)
    if reused:
        expected = {k: v for k, v in meta.items() if k not in ("experiment", "edge_input")}
        last = load_checkpoint(ckpt_dir / "last.pt", expected, map_location="cpu")
        if not is_complete(last, max_epochs) or int(last["meta"]["seed"]) != seed:
            raise RuntimeError(f"{ckpt_dir} is not a completed seed-{seed} run")
        log(f"{name}: reusing completed checkpoint {rel(ckpt_dir)} (no retraining)")
        history = list(last["history"])
    else:
        train_b, val_b, tr_eval_b, fwd = ctx.batches(spec, seed)
        torch.cuda.reset_peak_memory_stats(ctx.device)
        td.seed_everything(seed)
        model = build_model(arch).to(ctx.device)
        optimizer = make_optimizer(model, ctx.tcfg)
        scheduler = make_scheduler(optimizer, ctx.tcfg)
        trainer = Trainer(model, optimizer, scheduler, fwd, ctx.weight, len(ctx.names),
                          ctx.names,
                          TrainerConfig(max_epochs=max_epochs,
                                        patience=int(ctx.tcfg["early_stopping_patience"]),
                                        min_delta=float(ctx.tcfg["min_delta"]),
                                        checkpoint_dir=ckpt_dir, meta=meta), ctx.device)
        last_path = ckpt_dir / "last.pt"
        if last_path.exists():
            ck = load_checkpoint(last_path, meta, map_location="cpu")
            if ck["meta"].get("experiment") != key or ck["meta"].get("edge_input") != \
                    spec.edge_input:
                raise RuntimeError(f"{last_path} belongs to another experiment")
            trainer.resume(last_path)
            log(f"{name}: resumed after epoch {trainer.epoch}")
        log(f"{name}: training {meta['model_name']} ({count_parameters(model):,} "
            f"parameters, edge input '{spec.edge_input}') for up to {max_epochs} epochs")
        history = trainer.fit(train_b, val_b, tr_eval_b,
                              log=lambda m: log(f"{name} {m}"))
        del trainer, optimizer, scheduler, model
        torch.cuda.empty_cache()

    # best checkpoint on validation ---------------------------------------------------
    expected = {k: v for k, v in meta.items() if k not in ("experiment", "edge_input")}
    best_path = ckpt_dir / "best.pt"
    best = load_checkpoint(best_path, expected, map_location=ctx.device)
    model = build_model(arch).to(ctx.device)
    model.load_state_dict(best["model_state"])
    model.eval()
    _, val_b, _, fwd = ctx.batches(spec, seed)
    ev = evaluate(model, val_b(), fwd, ctx.weight, len(ctx.names), ctx.names)
    with torch.no_grad():
        pred = torch.cat([fwd(model, b)[0].argmax(1) for b in val_b()]).cpu().numpy()
    y = ctx.graphs["face_only_edge_aware"]["val"].y.cpu().numpy()
    k = len(ctx.names)
    cm = np.bincount(y * k + pred, minlength=k * k).reshape(k, k)
    if not (cm == ev.confusion).all():
        raise RuntimeError(f"{name}: prediction order differs from evaluation")
    m = full_metrics(cm, ctx.names)
    reproduces = None
    if reused:
        stage = "mlp" if key == "A" else "gine"
        stored = json.loads(resolve_path(f"results/{stage}/validation_metrics.json")
                            .read_text())["confusion_matrix"]
        reproduces = cm.tolist() == stored
        diff = int(np.abs(cm - np.array(stored)).sum()) // 2
        log(f"{name}: reproduces the stored validation confusion: {reproduces} "
            f"({diff} faces differ)")
    pred_dir = resolve_path(ctx.acfg["results_dir"]) / "val_predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(pred_dir / f"{name}.npz", pred=pred.astype(np.int8))
    rec = {
        "run": name, "experiment": key, "slug": spec.slug, "label": spec.label,
        "seed": seed, "model_name": meta["model_name"], "preset": spec.preset,
        "edge_input": spec.edge_input, "architecture": arch.to_dict(),
        "node_dim": len(meta["feature_names"]),
        "edge_dim": len(meta.get("edge_feature_names", [])) if spec.edge_input in (
            "attributes", "zeros") else 0,
        "parameters_total": count_parameters(model),
        "parameters_active": active_parameters(model, spec.edge_input),
        "batch": (f"{ctx.acfg['mlp_batch_size']} faces" if spec.model == "mlp"
                  else f"{ctx.acfg['gnn_batch_size']} graphs"),
        "reused_existing_checkpoint": reused,
        "reproduces_stored_validation_confusion": reproduces,
        "checkpoint": rel(best_path), "checkpoint_sha256": file_sha256(best_path),
        "best_epoch": int(best["epoch"]), "epochs_run": len(history),
        "stopped_early": bool(history and len(history) < max_epochs),
        "lr_reductions": [b["epoch"] for a, b in zip(history, history[1:], strict=False)
                          if b["lr"] < a["lr"]],
        "train_time_s": float(sum(h["epoch_s"] for h in history)),
        "train_pass_s": float(sum(h["train_s"] for h in history)),
        "gpu_peak_mb": float(max(h["gpu_peak_mb"] for h in history)),
        "val_loss": ev.loss, "validation": m,
        "best_epoch_train_loss_eval_mode": next(
            h["train_eval_loss"] for h in history if h["epoch"] == int(best["epoch"])),
    }
    runs_dir.mkdir(parents=True, exist_ok=True)
    record_path.write_text(json.dumps(rec, indent=1))
    log(f"{name}: best epoch {rec['best_epoch']}/{rec['epochs_run']}, val acc "
        f"{m['accuracy']:.4f}, macro-F1 {m['macro_f1']:.4f}, "
        f"{rec['train_time_s']:.0f} s, {rec['gpu_peak_mb']:.0f} MB")
    return rec


# --------------------------------------------------------------------------- reports
METRICS = ("accuracy", "macro_f1", "weighted_f1")


def summarise(records: list[dict], names: list[str], seeds: list[int], out: Path,
              plots: Path, cfg: dict) -> dict:
    by = {(r["experiment"], r["seed"]): r for r in records}
    keys = [k for k in EXPERIMENTS if all((k, s) in by for s in seeds)]
    with open(out / "per_seed_results.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["experiment", "label", "seed", "accuracy", "macro_f1", "weighted_f1",
                    *[f"f1_{n}" for n in names], "parameters_total", "parameters_active",
                    "best_epoch", "epochs_run", "train_time_s", "gpu_peak_mb", "val_loss",
                    "checkpoint", "reused"])
        for r in sorted(records, key=lambda r: (r["experiment"], r["seed"])):
            v = r["validation"]
            w.writerow([r["experiment"], r["label"], r["seed"],
                        *[round(v[m], 6) for m in METRICS],
                        *[round(c["f1"], 6) for c in v["per_class"]],
                        r["parameters_total"], r["parameters_active"], r["best_epoch"],
                        r["epochs_run"], round(r["train_time_s"], 1),
                        round(r["gpu_peak_mb"], 1), round(r["val_loss"], 6), r["checkpoint"],
                        r["reused_existing_checkpoint"]])
    summary: dict[str, Any] = {"seeds": seeds, "experiments": {}}
    with open(out / "validation_summary.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        head = ["experiment", "label", "model", "preset", "edge_input", "node_dim",
                "edge_dim", "parameters_total", "parameters_active", "seeds"]
        for m in (*METRICS, *[f"f1_{n}" for n in names], "best_epoch", "train_time_s",
                  "gpu_peak_mb"):
            head += [f"{m}_mean", f"{m}_sd"]
        w.writerow(head)
        for k in keys:
            rs = [by[(k, s)] for s in seeds]
            row = [k, rs[0]["label"], rs[0]["model_name"], rs[0]["preset"],
                   rs[0]["edge_input"], rs[0]["node_dim"], rs[0]["edge_dim"],
                   rs[0]["parameters_total"], rs[0]["parameters_active"], len(rs)]
            entry: dict[str, Any] = {"label": rs[0]["label"],
                                     "parameters_total": rs[0]["parameters_total"],
                                     "parameters_active": rs[0]["parameters_active"]}
            for m in METRICS:
                entry[m] = mean_sd([r["validation"][m] for r in rs])
                entry[f"{m}_per_seed"] = [r["validation"][m] for r in rs]
                row += [round(x, 6) for x in entry[m]]
            entry["per_class_f1"] = {}
            for i, n in enumerate(names):
                entry["per_class_f1"][n] = mean_sd([r["validation"]["per_class"][i]["f1"]
                                                    for r in rs])
                row += [round(x, 6) for x in entry["per_class_f1"][n]]
            for m in ("best_epoch", "train_time_s", "gpu_peak_mb"):
                entry[m] = mean_sd([r[m] for r in rs])
                row += [round(x, 3) for x in entry[m]]
            summary["experiments"][k] = entry
            w.writerow(row)
    diffs = []
    with open(out / "validation_paired_differences.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["comparison", "meaning", "metric", *[f"seed_{s}" for s in seeds],
                    "mean", "sd", "seeds_positive"])
        for a, b, meaning in VALIDATION_COMPARISONS:
            if a not in keys or b not in keys:
                continue
            for m in (*METRICS, *[f"f1_{n}" for n in names]):
                def val(r: dict, m: str = m) -> float:
                    if m.startswith("f1_"):
                        return r["validation"]["per_class"][names.index(m[3:])]["f1"]
                    return r["validation"][m]
                d = [val(by[(a, s)]) - val(by[(b, s)]) for s in seeds]
                mu, sd = mean_sd(d)
                w.writerow([f"{a}-{b}", meaning, m, *[round(x, 6) for x in d],
                            round(mu, 6), round(sd, 6), sum(x > 0 for x in d)])
                if m in METRICS:
                    diffs.append({"comparison": f"{a}-{b}", "meaning": meaning,
                                  "metric": m, "per_seed": d, "mean": mu, "sd": sd})
    summary["paired_differences"] = diffs
    if keys:
        ranked = sorted(keys, key=lambda k: (-summary["experiments"][k]["macro_f1"][0],
                                             summary["experiments"][k]["parameters_total"]))
        summary["selection"] = {
            "rule": "highest mean validation macro-F1 over the predetermined seeds "
                    "(ties: fewer parameters); deployment checkpoint = seed "
                    f"{cfg['ablation']['deployment_seed']} of that architecture",
            "ranking": ranked, "selected_experiment": ranked[0],
            "complete": len(keys) == len(EXPERIMENTS)}
    cfg_dir = out / "experiment_configs"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    for k in keys:
        r0 = by[(k, seeds[0])]
        spec = EXPERIMENTS[k]
        doc = {"experiment": k, "label": spec.label, "description": spec.description,
               "model": r0["model_name"], "preset": spec.preset,
               "graph_inputs_from": spec.graph_preset, "edge_input": spec.edge_input,
               "architecture": r0["architecture"], "batch": r0["batch"], "seeds": seeds,
               "parameters_total": r0["parameters_total"],
               "parameters_active": r0["parameters_active"],
               "optimizer": {k2: cfg["training"][k2] for k2 in (
                   "optimizer", "learning_rate", "weight_decay", "max_epochs",
                   "early_stopping_patience", "min_delta", "scheduler", "dtype")},
               "class_weights": cfg["class_weights"]["scheme"],
               "checkpoints": {str(s): by[(k, s)]["checkpoint"] for s in seeds}}
        (cfg_dir / f"{k}_{spec.slug}.yaml").write_text(yaml.safe_dump(doc, sort_keys=False))
    (out / "ablation_summary.json").write_text(json.dumps(summary, indent=1))
    if keys:
        from cad_gnn.visualization.evaluation_plots import ablation_plot
        ablation_plot(summary, records, seeds, plots / "ablation_comparison.png")
    return summary


# --------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default=None)
    ap.add_argument("--only", nargs="*", default=None, help="experiment keys, e.g. C E")
    ap.add_argument("--seeds", nargs="*", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=None, help="max epochs (debug only)")
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    t0 = time.time()
    cfg = load_config(args.config)
    acfg = cfg["ablation"]
    seeds = args.seeds or [int(s) for s in acfg["seeds"]]
    keys = args.only or list(acfg["experiments"])
    max_epochs = args.epochs or int(cfg["training"]["max_epochs"])
    if args.epochs:  # debug runs never touch the real checkpoints or results
        acfg["checkpoint_dir"] += "_smoke"
        acfg["results_dir"] += "_smoke"
        acfg["reuse"] = {}
    device = torch.device(args.device or cfg["training"].get("device", "cuda"))
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Stage 10 trains on CUDA; refusing to fall back to CPU")
    torch.backends.cudnn.benchmark = False
    out = resolve_path(acfg["results_dir"])
    out.mkdir(parents=True, exist_ok=True)
    runs_dir = out / "runs"
    ctx = Context(cfg, device, need_data=not args.report_only)
    if not args.report_only:
        for seed in seeds:
            for k in keys:
                try:
                    run_one(ctx, k, seed, max_epochs)
                except KeyboardInterrupt:
                    log("interrupted: completed runs are kept; resume with "
                        "`.venv/Scripts/python.exe scripts/run_ablations.py`")
                    raise
    records = [json.loads(p.read_text()) for p in sorted(runs_dir.glob("*.json"))]
    all_seeds = seeds if args.epochs else [int(s) for s in acfg["seeds"]]
    plots = out / "plots" if args.epochs else resolve_path("results/plots")
    summary = summarise(records, ctx.names, all_seeds, out, plots, cfg)
    (out / "run_log.json").write_text(json.dumps({
        "completed_runs": len(records), "expected_runs": len(EXPERIMENTS) * len(all_seeds),
        "data_checks": ctx.data_checks, "guarded_test_requests": TEST_REQUESTS["count"],
        "allow_test": False, "script_wall_s": round(time.time() - t0, 1)}, indent=1))
    for k, e in summary["experiments"].items():
        log(f"{k} {e['label']:<22} macro-F1 {e['macro_f1'][0]:.4f} +/- {e['macro_f1'][1]:.4f}"
            f"  acc {e['accuracy'][0]:.4f} +/- {e['accuracy'][1]:.4f}")
    if "selection" in summary:
        log(f"selected architecture: {summary['selection']['selected_experiment']} "
            f"(complete: {summary['selection']['complete']}); test requests "
            f"{TEST_REQUESTS['count']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
