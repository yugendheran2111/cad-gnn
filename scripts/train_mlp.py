"""Stage 08: face-only MLP baseline on the frozen Stage 07 train/validation splits.

The test split is never loaded (``allow_test`` stays False; a runtime guard counts and
refuses any test-split request).

Usage::

    .venv/Scripts/python.exe scripts/train_mlp.py --smoke-test     # 2 epochs, separate dirs
    .venv/Scripts/python.exe scripts/train_mlp.py                  # full run
    .venv/Scripts/python.exe scripts/train_mlp.py --resume         # continue from last.pt
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import platform
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch_geometric
import yaml

import cad_gnn.datasets.training_data as td
from cad_gnn.datasets.fusion_gallery import find_dataset_root, load_segment_names
from cad_gnn.datasets.normalization import PREPROCESSING_VERSION
from cad_gnn.datasets.splitting import read_manifest
from cad_gnn.features.schema import SCHEMA
from cad_gnn.graph.presets import get_preset
from cad_gnn.models.mlp import FaceMLP, MLPConfig, count_parameters
from cad_gnn.training.checkpoint import load_checkpoint
from cad_gnn.training.face_data import (
    FaceTensors,
    face_batches,
    flat_fingerprint,
    flatten_dataset,
    load_flat,
    save_flat,
    verify_against_dataset,
)
from cad_gnn.training.loop import (
    Trainer,
    TrainerConfig,
    evaluate,
    make_optimizer,
    make_scheduler,
    weighted_ce_sums,
)
from cad_gnn.training.metrics import metrics_from_confusion, part_bootstrap, row_normalize
from cad_gnn.training.reports import error_analysis, write_reports
from cad_gnn.utils.config import load_config, project_relative, resolve_path

EVAL_BATCH = 65_536
BENCH_SIZES = (1024, 2048, 4096)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# --------------------------------------------------------------------------- test guard
TEST_REQUESTS = {"count": 0}
_original_split_part_ids = td.split_part_ids


def _guarded_split_part_ids(split: str, *a: Any, **kw: Any) -> list[str]:
    if split == "test":
        TEST_REQUESTS["count"] += 1
        raise td.TestSplitAccessError("Stage 08 must not load the test split")
    return _original_split_part_ids(split, *a, **kw)


td.split_part_ids = _guarded_split_part_ids


# --------------------------------------------------------------------------- data
def load_faces(settings: td.DataSettings, cache_dir: Path, preset: str,
               verify_sample: int, seed: int) -> dict[str, FaceTensors]:
    loaders = td.build_loaders(settings, preset=preset)  # train + val only
    norm = loaders["train"].dataset.normalizer
    norm_key = f"{norm.train_fingerprint}:{norm.version}:{norm.schema_fingerprint}"
    out = {}
    for split in ("train", "val"):
        ds = loaders[split].dataset
        fp = flat_fingerprint(list(ds.part_ids), preset, norm_key)
        path = cache_dir / f"{split}_{preset}_{fp}.pt"
        flat = load_flat(path, fp)
        if flat is None:
            t = time.time()
            flat = flatten_dataset(ds, split, norm_key)
            save_flat(flat, path)
            log(f"{split}: flattened {len(flat.part_ids)} parts / {len(flat)} faces in "
                f"{time.time() - t:.0f} s -> {path.name}")
        else:
            log(f"{split}: loaded cached faces {path.name}")
        # independent check: re-load a seeded sample of parts from a fresh lazy dataset
        fresh = td.build_dataset(split, td.DataSettings(**{**settings.__dict__,
                                                          "in_memory": False}),
                                 preset=preset, normalizer=norm)
        n = verify_against_dataset(flat, fresh, sample=verify_sample, seed=seed)
        log(f"{split}: {n} parts re-loaded and bit-identical to the flattened tensors")
        out[split] = flat
    return out


def check_against_stage07(faces: dict[str, FaceTensors], names: list[str]) -> dict:
    with open(resolve_path("results/metrics/split_class_distribution.csv"),
              newline="") as fh:
        rows = list(csv.DictReader(fh))
    checks = {}
    for split, flat in faces.items():
        expected = [int(r[f"{split}_faces"]) for r in rows]
        got = torch.bincount(flat.y.cpu(), minlength=len(names)).tolist()
        checks[f"{split}_class_counts_match_stage07"] = got == expected
        man = read_manifest(resolve_path(f"data/splits/{split}.json"))
        checks[f"{split}_membership_matches_manifest"] = flat.part_ids == man["part_ids"]
    if not all(checks.values()):
        raise RuntimeError(f"flattened data disagree with Stage 07: {checks}")
    return checks


# --------------------------------------------------------------------------- sanity
def sanity_checks(cfg: MLPConfig, faces: dict[str, FaceTensors], weight: torch.Tensor,
                  names: list[str], weights_doc: dict, device: torch.device,
                  seed: int) -> dict[str, Any]:
    tr = faces["train"]
    res: dict[str, Any] = {}
    res["input_dim"] = int(tr.x.shape[1])
    res["input_dim_matches_preset"] = tr.x.shape[1] == cfg.in_dim
    res["class_index_range"] = [int(tr.y.min()), int(tr.y.max())]
    res["class_indices_valid"] = bool(tr.y.min() >= 0 and tr.y.max() < cfg.num_classes)
    res["class_weight_order_matches_names"] = weights_doc["class_names"] == names
    counts = torch.bincount(tr.y.cpu(), minlength=len(names)).tolist()
    res["class_weight_counts_match_train"] = weights_doc["train_face_counts"] == counts
    torch.manual_seed(seed)
    model = FaceMLP(cfg).to(device)
    x, y = tr.x[:2048], tr.y[:2048]
    logits = model(x)
    ls, ws = weighted_ce_sums(logits, y, weight)
    (ls / ws).backward()
    res["logits_finite"] = bool(torch.isfinite(logits).all())
    res["gradients_finite"] = all(bool(torch.isfinite(p.grad).all())
                                  for p in model.parameters())
    before = [p.detach().clone() for p in model.parameters()]
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    opt.step()
    res["optimizer_updates_all_parameters"] = all(
        not torch.equal(b, p) for b, p in zip(before, model.parameters(), strict=True))
    # dropout active in train mode, disabled in eval mode
    model.train()
    res["train_mode_stochastic"] = not torch.equal(model(x), model(x))
    model.eval()
    with torch.no_grad():
        res["eval_mode_deterministic"] = torch.equal(model(x), model(x))
    # checkpoint round trip
    with tempfile.TemporaryDirectory() as d:
        torch.save({"model_state": model.state_dict()}, Path(d) / "m.pt")
        m2 = FaceMLP(cfg).to(device)
        m2.load_state_dict(torch.load(Path(d) / "m.pt", weights_only=True)["model_state"])
        m2.eval()
        with torch.no_grad():
            res["checkpoint_reload_identical_logits"] = torch.equal(model(x), m2(x))
    # small-batch overfitting with dropout disabled: first 64 training parts (sorted ids)
    sub = tr.part_index < 64
    xs, ys = tr.x[sub], tr.y[sub]
    torch.manual_seed(seed)
    over = FaceMLP(MLPConfig(**{**cfg.to_dict(), "hidden_dims": cfg.hidden_dims,
                                "dropout": 0.0})).to(device)
    opt = torch.optim.AdamW(over.parameters(), lr=3e-3, weight_decay=0.0)
    for _ in range(1500):
        ls, ws = weighted_ce_sums(over(xs), ys, weight)
        opt.zero_grad()
        (ls / ws).backward()
        opt.step()
    over.eval()
    with torch.no_grad():
        acc = float((over(xs).argmax(1) == ys).float().mean())
    # faces with identical features but different labels bound the achievable accuracy
    uniq, inv = torch.unique(xs, dim=0, return_inverse=True)
    best_possible = 0
    for u in range(len(uniq)):
        best_possible += int(torch.bincount(ys[inv == u]).max())
    res["overfit_subset"] = {"parts": 64, "faces": int(sub.sum()), "steps": 1500,
                             "dropout": 0.0, "train_accuracy": acc,
                             "max_achievable_accuracy": best_possible / int(sub.sum()),
                             "final_loss": float((ls / ws).detach())}
    res["overfit_passed"] = acc >= 0.98 * best_possible / int(sub.sum())
    ok_keys = [k for k, v in res.items() if isinstance(v, bool)]
    res["all_passed"] = all(res[k] for k in ok_keys)
    return res


def majority_baseline(faces: dict[str, FaceTensors], names: list[str]) -> dict[str, Any]:
    counts = torch.bincount(faces["train"].y.cpu(), minlength=len(names))
    maj = int(counts.argmax())
    yv = faces["val"].y.cpu()
    k = len(names)
    cm = np.zeros((k, k), dtype=np.int64)
    cm[:, maj] = np.bincount(yv.numpy(), minlength=k)
    m = metrics_from_confusion(cm, names)
    return {"majority_class": names[maj], "determined_from": "training labels",
            "val_accuracy": m["accuracy"], "val_macro_f1": m["macro_f1"],
            "val_weighted_f1": m["weighted_f1"], "val_balanced_accuracy":
            m["balanced_accuracy"]}


# --------------------------------------------------------------------------- benchmark
def benchmark(cfg: MLPConfig, faces: dict[str, FaceTensors], weight: torch.Tensor,
              device: torch.device, seed: int, lr: float, wd: float) -> list[dict]:
    out = []
    for bs in BENCH_SIZES:
        torch.manual_seed(seed)
        model = FaceMLP(cfg).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
        fwd = lambda m, b: (m(b[0]), b[1])  # noqa: E731
        times = []
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        from cad_gnn.training.loop import train_one_epoch
        for ep in range(1, 4):
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t = time.perf_counter()
            train_one_epoch(model, face_batches(faces["train"], bs, True, seed, ep), fwd,
                            opt, weight)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            times.append(time.perf_counter() - t)
        val = evaluate(model, face_batches(faces["val"], EVAL_BATCH, False), fwd, weight,
                       cfg.num_classes)
        steady = float(np.median(times[1:]))
        out.append({"batch_size": bs, "steps_per_epoch": -(-len(faces["train"]) // bs),
                    "epoch_s_median": steady, "faces_per_s": len(faces["train"]) / steady,
                    "gpu_peak_mb": (torch.cuda.max_memory_allocated(device) / 2**20
                                    if device.type == "cuda" else 0.0),
                    "val_macro_f1_after_3_epochs": val.metrics["macro_f1"]})
        log(f"benchmark bs={bs}: {out[-1]['faces_per_s']:,.0f} faces/s, "
            f"{out[-1]['gpu_peak_mb']:.1f} MB peak")
    return out


def choose_batch_size(bench: list[dict], default: int = 2048) -> tuple[int, str]:
    """Pre-declared rule: keep the default unless it is >25 % slower than the fastest."""
    fastest = max(b["faces_per_s"] for b in bench)
    d = next(b for b in bench if b["batch_size"] == default)
    if d["faces_per_s"] >= 0.75 * fastest:
        return default, (f"default {default} kept: {d['faces_per_s']:,.0f} faces/s is "
                         f"{100 * d['faces_per_s'] / fastest:.0f} % of the fastest "
                         "(rule: keep unless >25 % slower)")
    best = max(bench, key=lambda b: b["faces_per_s"])
    return best["batch_size"], f"default >25 % slower than {best['batch_size']}"


# --------------------------------------------------------------------------- reports
# --------------------------------------------------------------------------- main
def main() -> int:  # noqa: C901, PLR0915
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default=None, help="config YAML (default configs/config.yaml)")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None,
                    help="faces per batch (skips the benchmark-based choice)")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--resume", action="store_true", help="continue from last.pt")
    ap.add_argument("--device", default=None)
    ap.add_argument("--smoke-test", action="store_true",
                    help="2 epochs into checkpoints/mlp_smoke and results/mlp_smoke")
    ap.add_argument("--no-benchmark", action="store_true")
    args = ap.parse_args()
    t_start = time.time()

    cfg = load_config(args.config)
    tcfg, mcfg = cfg["training"], cfg["mlp"]
    seed = args.seed if args.seed is not None else int(cfg["project"]["seed"])
    device = torch.device(args.device or tcfg.get("device", "cuda"))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    td.seed_everything(seed)
    torch.backends.cudnn.benchmark = False
    preset = mcfg["preset"]
    suffix = "_smoke" if args.smoke_test else ""
    ckpt_dir = resolve_path(mcfg["checkpoint_dir"] + suffix)
    out_dir = resolve_path(mcfg["results_dir"] + suffix)
    plots = resolve_path("results/plots") if not args.smoke_test else out_dir / "plots"
    max_epochs = args.epochs or (2 if args.smoke_test else int(tcfg["max_epochs"]))

    names = [n for _, n in sorted(load_segment_names(find_dataset_root(
        resolve_path(cfg["dataset"]["raw_dir"])) / "segment_names.json").items())]
    settings = td.DataSettings.from_config(cfg, in_memory=True, seed=seed)

    # data -------------------------------------------------------------------------
    faces = load_faces(settings, resolve_path(mcfg["flat_cache_dir"]), preset,
                       verify_sample=200 if args.smoke_test else 1000, seed=seed)
    data_checks = check_against_stage07(faces, names)
    faces = {k: v.to(device) for k, v in faces.items()}
    mlp_cfg = MLPConfig.for_preset(len(names), preset, mcfg["hidden_dims"],
                                   float(mcfg["dropout"]))
    weights_doc = json.loads(resolve_path(cfg["class_weights"]["file"]).read_text())
    train_fp = read_manifest(settings.split_dir / "train.json")["fingerprint"]
    val_fp = read_manifest(settings.split_dir / "val.json")["fingerprint"]
    if weights_doc["train_split_fingerprint"] != train_fp:
        raise RuntimeError("class weights were not computed on the frozen training split")
    scheme = cfg["class_weights"]["scheme"]
    weight = torch.tensor(weights_doc["weights"][scheme], dtype=torch.float32,
                          device=device)
    norm = td.load_normalizer(settings)

    # sanity, baseline, benchmark ----------------------------------------------------
    log("sanity checks")
    sanity = sanity_checks(mlp_cfg, faces, weight, names, weights_doc, device, seed)
    log(f"sanity: all passed = {sanity['all_passed']}; overfit "
        f"{sanity['overfit_subset']['train_accuracy']:.4f} / "
        f"{sanity['overfit_subset']['max_achievable_accuracy']:.4f}")
    if not sanity["all_passed"]:
        raise RuntimeError(f"sanity checks failed: {sanity}")
    baseline = majority_baseline(faces, names)
    log(f"majority baseline ({baseline['majority_class']}): val acc "
        f"{baseline['val_accuracy']:.4f}, val macro-F1 {baseline['val_macro_f1']:.4f}")
    bench_path = out_dir / "batch_size_benchmark.json"
    if args.batch_size:
        batch_size, why = args.batch_size, "set on the command line"
        bench = json.loads(bench_path.read_text())["results"] if bench_path.exists() else []
    elif args.resume and bench_path.exists():
        b = json.loads(bench_path.read_text())
        bench, batch_size, why = b["results"], b["chosen"], b["reason"]
    elif args.no_benchmark or args.smoke_test:
        batch_size, why, bench = int(mcfg["batch_size"]), "config default", []
    else:
        bench = benchmark(mlp_cfg, faces, weight, device, seed, float(tcfg["learning_rate"]),
                          float(tcfg["weight_decay"]))
        batch_size, why = choose_batch_size(bench, int(mcfg["batch_size"]))
        out_dir.mkdir(parents=True, exist_ok=True)
        bench_path.write_text(json.dumps({"results": bench, "chosen": batch_size,
                                          "reason": why}, indent=1))
    log(f"batch size {batch_size}: {why}")

    # model / optimiser --------------------------------------------------------------
    td.seed_everything(seed)
    model = FaceMLP(mlp_cfg).to(device)
    n_params = count_parameters(model)
    optimizer = make_optimizer(model, tcfg)
    scheduler = make_scheduler(optimizer, tcfg)
    meta = {
        "model_name": "FaceMLP", "architecture": mlp_cfg.to_dict(), "class_names": names,
        "feature_schema_version": SCHEMA.version,
        "feature_schema_fingerprint": SCHEMA.fingerprint(),
        "feature_names": [SCHEMA.node_names[c] for c in
                          get_preset(preset).node_columns(SCHEMA)],
        "preset": preset, "preprocessing_version": PREPROCESSING_VERSION,
        "normalization_train_fingerprint": norm.train_fingerprint,
        "split_fingerprints": {"train": train_fp, "val": val_fp},
        "class_weight_scheme": scheme, "class_weights": weights_doc["weights"][scheme],
        "batch_size": batch_size, "seed": seed,
    }
    trainer = Trainer(model, optimizer, scheduler, lambda m, b: (m(b[0]), b[1]), weight,
                      len(names), names,
                      TrainerConfig(max_epochs=max_epochs,
                                    patience=int(tcfg["early_stopping_patience"]),
                                    min_delta=float(tcfg["min_delta"]),
                                    selection_metric="macro_f1", checkpoint_dir=ckpt_dir,
                                    meta=meta), device)
    if args.resume:
        last = ckpt_dir / "last.pt"
        if not last.exists():
            raise FileNotFoundError(f"--resume: {last} not found")
        trainer.resume(last)
        log(f"resumed after epoch {trainer.epoch} (best {trainer.stopper.best:.4f} at "
            f"epoch {trainer.stopper.best_epoch})")
    elif (ckpt_dir / "last.pt").exists() and not args.smoke_test:
        raise FileExistsError(f"{ckpt_dir / 'last.pt'} exists: use --resume, or move it "
                              "away to start a new run")

    # training -----------------------------------------------------------------------
    log(f"training FaceMLP ({n_params:,} parameters) on {device} for up to "
        f"{max_epochs} epochs")
    t_train = time.time()
    epochs_before = trainer.epoch
    history = trainer.fit(
        lambda ep: face_batches(faces["train"], batch_size, True, seed, ep),
        lambda: face_batches(faces["val"], EVAL_BATCH, False),
        lambda: face_batches(faces["train"], EVAL_BATCH, False), log=log)
    train_wall = time.time() - t_train
    log(f"stopped after epoch {trainer.epoch} (early stop: {trainer.stopped_early}); "
        f"best epoch {trainer.stopper.best_epoch}")

    # best checkpoint evaluation (validation only) ------------------------------------
    best_ckpt = load_checkpoint(ckpt_dir / "best.pt", meta, map_location=device)
    best_model = FaceMLP(MLPConfig.from_dict(best_ckpt["meta"]["architecture"])).to(device)
    best_model.load_state_dict(best_ckpt["model_state"])
    best_model.eval()
    fwd = lambda m, b: (m(b[0]), b[1])  # noqa: E731
    val = evaluate(best_model, face_batches(faces["val"], EVAL_BATCH, False), fwd, weight,
                   len(names), names)
    with torch.no_grad():
        preds = torch.cat([best_model(xb).argmax(1) for xb, _ in
                           face_batches(faces["val"], EVAL_BATCH, False)])
    vflat = faces["val"]
    k = len(names)
    pi = vflat.part_index.cpu().numpy()
    idx = (pi * k + vflat.y.cpu().numpy()) * k + preds.cpu().numpy()
    part_cms = np.bincount(idx, minlength=len(vflat.part_ids) * k * k).reshape(
        len(vflat.part_ids), k, k)
    assert (part_cms.sum(0) == val.confusion).all()
    boot = part_bootstrap(part_cms, reps=1000, seed=seed, class_names=names)
    rev = names.index("RevolveEnd") if "RevolveEnd" in names else None
    rev_info = None
    if rev is not None:
        sel = vflat.y.cpu() == rev
        rev_info = {"val_faces": int(sel.sum()),
                    "val_parts": int(np.unique(pi[sel.numpy()]).size),
                    "correct": int((preds.cpu()[sel] == rev).sum()),
                    "predicted_as_revolve_end": int((preds.cpu() == rev).sum()),
                    "f1_ci95": boot["per_class_f1"]["RevolveEnd"],
                    "note": "35 faces in 20 parts: one part changes recall by several "
                            "points; treat RevolveEnd F1 as indicative only"}
    errors = error_analysis(val.confusion, names, vflat, preds)
    best = {"epoch": int(best_ckpt["epoch"]), "metrics": val.metrics,
            "loss": val.loss, "confusion": val.confusion.tolist(), "bootstrap": boot}
    best_row = next(h for h in history if h["epoch"] == best["epoch"])

    # outputs ----------------------------------------------------------------------
    write_reports(out_dir, plots, history, best, names, baseline)
    (out_dir / "validation_metrics.json").write_text(json.dumps({
        "split": "validation", "checkpoint": project_relative(ckpt_dir / "best.pt"),
        "best_epoch": best["epoch"], "selection_metric": "validation macro-F1",
        "val_loss": val.loss, **{k2: v for k2, v in val.metrics.items()},
        "confusion_matrix": val.confusion.tolist(),
        "confusion_matrix_row_normalized": row_normalize(val.confusion).tolist(),
        "bootstrap": boot, "revolve_end": rev_info, "frequent_errors": errors,
        "majority_baseline": baseline}, indent=1))
    snapshot = copy.deepcopy(cfg)
    snapshot["resolved"] = {"seed": seed, "device": str(device), "batch_size": batch_size,
                            "batch_size_reason": why, "max_epochs": max_epochs,
                            "class_weight_scheme": scheme, "eval_batch_size": EVAL_BATCH,
                            "command": " ".join(sys.argv)}
    (out_dir / "experiment_config.yaml").write_text(yaml.safe_dump(snapshot, sort_keys=False))
    gpu_peak = max(h["gpu_peak_mb"] for h in history)
    total_steps = len(history) * -(-len(faces["train"]) // batch_size)
    summary = {
        "stage": "08", "model": "FaceMLP", "parameters": n_params,
        "architecture": mlp_cfg.to_dict(), "preset": preset,
        "input_features": meta["feature_names"], "class_names": names,
        "data": {s: {"parts": len(f.part_ids), "faces": len(f)} for s, f in faces.items()},
        "data_checks": data_checks, "sanity_checks": sanity,
        "majority_baseline": baseline, "batch_size": batch_size,
        "batch_size_reason": why, "batch_benchmark": bench,
        "epochs_run": trainer.epoch, "max_epochs": max_epochs,
        "stopped_early": trainer.stopped_early, "best_epoch": best["epoch"],
        "best_validation": {"loss": val.loss, "accuracy": val.metrics["accuracy"],
                            "macro_f1": val.metrics["macro_f1"],
                            "weighted_f1": val.metrics["weighted_f1"],
                            "macro_precision": val.metrics["macro_precision"],
                            "macro_recall": val.metrics["macro_recall"],
                            "balanced_accuracy": val.metrics["balanced_accuracy"]},
        "best_epoch_training": {"train_loss_dropout_on": best_row["train_loss"],
                                "train_loss_eval_mode": best_row["train_eval_loss"],
                                "train_accuracy": best_row["train_accuracy"],
                                "train_macro_f1": best_row["train_macro_f1"]},
        "final_lr": history[-1]["lr"],
        "lr_reductions": sum(1 for a, b in zip(history, history[1:], strict=False)
                             if b["lr"] < a["lr"]),
        "timing": {"training_epochs_total_s": round(sum(h["epoch_s"] for h in history), 1),
                   "training_wall_s_this_process": round(train_wall, 1),
                   "epochs_run_this_process": trainer.epoch - epochs_before,
                   "mean_epoch_s": float(np.mean([h["epoch_s"] for h in history])),
                   "train_faces_per_s": float(len(faces["train"]) /
                                              np.mean([h["train_s"] for h in history])),
                   "total_optimizer_steps": total_steps,
                   "script_wall_s": round(time.time() - t_start, 1)},
        "gpu": {"name": torch.cuda.get_device_name(device) if device.type == "cuda" else
                "cpu", "peak_allocated_mb": gpu_peak,
                "max_reserved_mb": (torch.cuda.max_memory_reserved(device) / 2**20
                                    if device.type == "cuda" else 0.0)},
        "checkpoints": {"best": project_relative(ckpt_dir / "best.pt"),
                        "last": project_relative(ckpt_dir / "last.pt")},
        "test_split": {"loaded": False, "allow_test": False,
                       "guarded_test_requests": TEST_REQUESTS["count"]},
        "versions": {"python": platform.python_version(), "torch": torch.__version__,
                     "torch_geometric": torch_geometric.__version__},
    }
    (out_dir / "training_summary.json").write_text(json.dumps(summary, indent=1))
    log(f"best validation (epoch {best['epoch']}): acc {val.metrics['accuracy']:.4f}, "
        f"macro-F1 {val.metrics['macro_f1']:.4f}, weighted F1 "
        f"{val.metrics['weighted_f1']:.4f}; test requests {TEST_REQUESTS['count']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
