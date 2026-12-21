"""Stage 09: edge-aware GINEConv face classifier on the frozen train/validation splits.

The official test split is never loaded (``allow_test`` stays False and a runtime guard
refuses and counts test-split requests). Validation-only comparison with the frozen
Stage 08 MLP checkpoint is included.

Usage::

    .venv/Scripts/python.exe scripts/train_gnn.py --smoke-test   # 2 epochs, separate dirs
    .venv/Scripts/python.exe scripts/train_gnn.py                # benchmark + full run
    .venv/Scripts/python.exe scripts/train_gnn.py --resume       # continue from last.pt
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import platform
import shutil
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
from cad_gnn.models.gine import FaceGINE, GINEConfig
from cad_gnn.models.mlp import FaceMLP, MLPConfig, count_parameters
from cad_gnn.training.checkpoint import load_checkpoint
from cad_gnn.training.graph_data import (
    GraphTensors,
    check_against_pyg,
    load_graphs,
    save_graphs,
    stack_dataset,
)
from cad_gnn.training.loop import (
    Trainer,
    TrainerConfig,
    evaluate,
    make_optimizer,
    make_scheduler,
    train_one_epoch,
    weighted_ce_sums,
)
from cad_gnn.training.metrics import metrics_from_confusion, part_bootstrap
from cad_gnn.training.reports import error_analysis, write_reports
from cad_gnn.utils.config import load_config, project_relative, resolve_path

EVAL_GRAPHS = 1024
BENCH_SIZES = (32, 64, 128, 256)
FOCUS_PAIRS = (("ExtrudeSide", "CutSide"), ("CutSide", "ExtrudeSide"),
               ("ExtrudeSide", "ExtrudeEnd"), ("ExtrudeEnd", "ExtrudeSide"),
               ("ExtrudeSide", "Fillet"))


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# --------------------------------------------------------------------------- test guard
TEST_REQUESTS = {"count": 0}
_original_split_part_ids = td.split_part_ids


def _guarded_split_part_ids(split: str, *a: Any, **kw: Any) -> list[str]:
    if split == "test":
        TEST_REQUESTS["count"] += 1
        raise td.TestSplitAccessError("Stage 09 must not load the test split")
    return _original_split_part_ids(split, *a, **kw)


td.split_part_ids = _guarded_split_part_ids


def gfwd(model: torch.nn.Module, b: Any) -> tuple[torch.Tensor, torch.Tensor]:
    return model(b.x, b.edge_index, b.edge_attr), b.y


# --------------------------------------------------------------------------- data
def load_graph_splits(settings: td.DataSettings, cache_dir: Path, preset: str,
                      verify: int, seed: int) -> tuple[dict[str, GraphTensors], dict]:
    loaders = td.build_loaders(settings, preset=preset)   # train + val only
    norm = loaders["train"].dataset.normalizer
    key = f"{preset}|{norm.train_fingerprint}|{norm.version}|{norm.schema_fingerprint}"
    out, checks = {}, {}
    rng = np.random.default_rng(seed)
    for split in ("train", "val"):
        ds = loaders[split].dataset
        man = read_manifest(settings.split_dir / f"{split}.json")
        path = cache_dir / f"{split}_{preset}_{man['fingerprint'][:16]}.pt"
        gt = load_graphs(path, key + "|" + man["fingerprint"])
        if gt is None:
            t = time.time()
            gt = stack_dataset(ds, split)
            save_graphs(gt, path, key + "|" + man["fingerprint"])
            log(f"{split}: stacked {gt.num_graphs} graphs / {gt.num_nodes} faces / "
                f"{gt.edge_index.shape[1]} directed edges in {time.time() - t:.0f} s")
        else:
            log(f"{split}: loaded cached graphs {path.name}")
        checks[f"{split}_membership_matches_manifest"] = gt.part_ids == man["part_ids"]
        # fast batching == PyG collation on random batches from a fresh lazy dataset
        fresh = td.build_dataset(split, td.DataSettings(**{**settings.__dict__,
                                                          "in_memory": False}),
                                 preset=preset, normalizer=norm)
        for _ in range(verify):
            ids = sorted(rng.choice(gt.num_graphs, 64, replace=False).tolist())
            check_against_pyg(gt, fresh, ids)
        checks[f"{split}_fast_batches_equal_pyg"] = True
        out[split] = gt
    return out, checks


def check_against_stage07(graphs: dict[str, GraphTensors], names: list[str]) -> dict:
    with open(resolve_path("results/metrics/split_class_distribution.csv"),
              newline="") as fh:
        rows = list(csv.DictReader(fh))
    checks = {}
    for split, gt in graphs.items():
        expected = [int(r[f"{split}_faces"]) for r in rows]
        checks[f"{split}_class_counts_match_stage07"] = \
            torch.bincount(gt.y.cpu(), minlength=len(names)).tolist() == expected
    if not all(checks.values()):
        raise RuntimeError(f"stacked graphs disagree with Stage 07: {checks}")
    return checks


# --------------------------------------------------------------------------- sanity
def _toy(n: int, edges: list[tuple[int, int]], de: int, dn: int, seed: int) -> dict:
    g = torch.Generator().manual_seed(seed)
    ei = torch.tensor([[a for a, b in edges] + [b for a, b in edges],
                       [b for a, b in edges] + [a for a, b in edges]], dtype=torch.long)
    if not edges:
        ei = torch.zeros(2, 0, dtype=torch.long)
    return {"x": torch.randn(n, dn, generator=g), "edge_index": ei,
            "edge_attr": torch.randn(ei.shape[1], de, generator=g)}


def sanity_checks(cfg: GINEConfig, graphs: dict[str, GraphTensors], weight: torch.Tensor,
                  names: list[str], weights_doc: dict, device: torch.device,
                  seed: int) -> dict[str, Any]:
    tr = graphs["train"]
    res: dict[str, Any] = {
        "node_dim": int(tr.x.shape[1]), "edge_dim": int(tr.edge_attr.shape[1]),
        "num_classes": cfg.num_classes,
        "dims_match_preset": (tr.x.shape[1], tr.edge_attr.shape[1]) ==
        (cfg.node_dim, cfg.edge_dim) == (23, 21) and cfg.num_classes == 8,
        "class_weight_order_matches_names": weights_doc["class_names"] == names,
        "class_indices_valid": bool(tr.y.min() >= 0 and tr.y.max() < cfg.num_classes),
    }
    torch.manual_seed(seed)
    model = FaceGINE(cfg).to(device)
    b = tr.batch(torch.arange(64))
    logits = model(b.x, b.edge_index, b.edge_attr)
    res["logits_shape_ok"] = tuple(logits.shape) == (b.num_nodes, cfg.num_classes)
    ls, ws = weighted_ce_sums(logits, b.y, weight)
    (ls / ws).backward()
    res["logits_finite"] = bool(torch.isfinite(logits).all())
    res["gradients_finite"] = all(bool(torch.isfinite(p.grad).all())
                                  for p in model.parameters())
    res["nonzero_grad_message_mlp"] = all(
        float(blk.conv.nn[0].weight.grad.abs().sum()) > 0 for blk in model.blocks)
    res["nonzero_grad_edge_projection"] = all(
        float(blk.conv.lin.weight.grad.abs().sum()) > 0 for blk in model.blocks)
    res["nonzero_grad_eps"] = all(float(blk.conv.eps.grad.abs()) > 0 for blk in model.blocks)
    def _edge_linears(mod: torch.nn.Module) -> int:  # torch or PyG Linear fed by edges
        return sum(1 for m in mod.modules() if hasattr(m, "weight") and getattr(
            m, "in_features", getattr(m, "in_channels", None)) == cfg.edge_dim)

    res["single_edge_projection_per_block"] = all(
        _edge_linears(blk) == 1 for blk in model.blocks) and _edge_linears(
        model.encoder) == 0 and _edge_linears(model.head) == 0
    res["no_pooling_modules"] = not any("pool" in type(m).__name__.lower()
                                        for m in model.modules())
    res["independent_block_parameters"] = len({id(blk.conv.lin.weight)
                                               for blk in model.blocks}) == cfg.num_layers
    model.eval()
    dn, de = cfg.node_dim, cfg.edge_dim

    def run(d: dict) -> torch.Tensor:
        with torch.no_grad():
            return model(d["x"].to(device), d["edge_index"].to(device),
                         d["edge_attr"].to(device))

    iso = _toy(4, [(0, 1), (1, 2)], de, dn, seed)          # node 3 isolated
    out = run(iso)
    res["isolated_face_prediction_finite"] = bool(torch.isfinite(out[3]).all())
    alone = run({"x": iso["x"][3:4], "edge_index": torch.zeros(2, 0, dtype=torch.long),
                 "edge_attr": torch.zeros(0, de)})
    res["isolated_face_equals_standalone"] = bool(torch.allclose(out[3], alone[0],
                                                                 atol=1e-5))
    zero = _toy(3, [], de, dn, seed + 1)
    res["zero_edge_graph_finite"] = bool(torch.isfinite(run(zero)).all())
    # parallel edges: duplicating an edge with different attributes changes messages
    par = _toy(2, [(0, 1)], de, dn, seed + 2)
    par2 = {**par, "edge_index": torch.cat([par["edge_index"], par["edge_index"]], 1),
            "edge_attr": torch.cat([par["edge_attr"], torch.randn(2, de)])}
    res["parallel_edges_contribute"] = not torch.allclose(run(par), run(par2))
    # real batches keep every directed (incl. parallel) edge
    counts = (tr.edge_ptr[1:] - tr.edge_ptr[:-1])[:64]
    res["batch_preserves_all_edges"] = int(counts.sum()) == b.edge_index.shape[1]
    # batched vs individual
    with torch.no_grad():
        full = model(b.x, b.edge_index, b.edge_attr)
        indiv = torch.cat([model(s.x, s.edge_index, s.edge_attr)
                           for s in (tr.batch(torch.tensor([i])) for i in range(64))])
    res["batched_equals_individual"] = bool(torch.allclose(full, indiv, atol=1e-5))
    res["batched_vs_individual_max_abs_diff"] = float((full - indiv).abs().max())
    # permutation equivariance
    g0 = tr.batch(torch.tensor([int(torch.argmax(tr.node_ptr[1:] - tr.node_ptr[:-1]))]))
    perm = torch.randperm(g0.num_nodes, generator=torch.Generator().manual_seed(seed))
    perm = perm.to(device)
    inv = torch.empty_like(perm)
    inv[perm] = torch.arange(len(perm), device=device)
    with torch.no_grad():
        a = model(g0.x, g0.edge_index, g0.edge_attr)
        p_out = model(g0.x[perm], inv[g0.edge_index], g0.edge_attr)
    res["permutation_equivariant"] = bool(torch.allclose(a[perm], p_out, atol=1e-5))
    # edge attributes and neighbour features influence predictions
    chain = _toy(3, [(0, 1), (1, 2)], de, dn, seed + 3)
    base = run(chain)
    ea = chain["edge_attr"].clone()
    ea[0] += 3.0
    res["edge_attributes_affect_prediction"] = not torch.allclose(
        base, run({**chain, "edge_attr": ea}))
    xx = chain["x"].clone()
    xx[2] += 3.0
    changed = run({**chain, "x": xx})
    res["neighbour_features_affect_prediction"] = not torch.allclose(base[1], changed[1])
    # unrelated graphs cannot influence each other
    other = _toy(5, [(0, 1), (2, 3), (3, 4)], de, dn, seed + 4)
    other2 = {**other, "x": other["x"] + 5.0}
    joined = []
    for o in (other, other2):
        x = torch.cat([chain["x"], o["x"]])
        ei = torch.cat([chain["edge_index"], o["edge_index"] + 3], 1)
        e = torch.cat([chain["edge_attr"], o["edge_attr"]])
        joined.append(run({"x": x, "edge_index": ei, "edge_attr": e})[:3])
    res["unrelated_graphs_independent"] = bool(torch.allclose(joined[0], joined[1]) and
                                               torch.allclose(joined[0], base, atol=1e-5))
    # dropout behaviour and checkpoint round trip
    model.train()
    with torch.no_grad():
        res["train_mode_stochastic"] = not torch.equal(
            model(b.x, b.edge_index, b.edge_attr), model(b.x, b.edge_index, b.edge_attr))
    model.eval()
    with tempfile.TemporaryDirectory() as d:
        torch.save({"model_state": model.state_dict()}, Path(d) / "m.pt")
        m2 = FaceGINE(cfg).to(device)
        m2.load_state_dict(torch.load(Path(d) / "m.pt", weights_only=True)["model_state"])
        m2.eval()
        res["checkpoint_reload_identical_weights"] = all(
            torch.equal(v, m2.state_dict()[k2]) for k2, v in model.state_dict().items())
        with torch.no_grad():
            diff = float((model(b.x, b.edge_index, b.edge_attr)
                          - m2(b.x, b.edge_index, b.edge_attr)).abs().max())
        # CUDA scatter-add (message aggregation) is not bit-deterministic: compare with a
        # tolerance; the weights themselves are compared exactly above.
        res["checkpoint_reload_logits_max_abs_diff"] = diff
        res["checkpoint_reload_logits_match"] = diff < 1e-5
    # overfitting diagnostic: first 64 training graphs, dropout off
    torch.manual_seed(seed)
    over = FaceGINE(GINEConfig(**{**cfg.to_dict(), "dropout": 0.0})).to(device)
    opt = torch.optim.AdamW(over.parameters(), lr=3e-3, weight_decay=0.0)
    for _ in range(1500):
        ls, ws = weighted_ce_sums(over(b.x, b.edge_index, b.edge_attr), b.y, weight)
        opt.zero_grad()
        (ls / ws).backward()
        opt.step()
    over.eval()
    with torch.no_grad():
        acc = float((over(b.x, b.edge_index, b.edge_attr).argmax(1) == b.y).float().mean())
    res["overfit_subset"] = {"graphs": 64, "faces": b.num_nodes, "steps": 1500,
                             "dropout": 0.0, "lr": 3e-3, "train_accuracy": acc,
                             "final_loss": float((ls / ws).detach())}
    res["overfit_passed"] = acc >= 0.98
    res["all_passed"] = all(v for v in res.values() if isinstance(v, bool))
    return res


# --------------------------------------------------------------------------- benchmark
def benchmark(cfg: GINEConfig, tr: GraphTensors, weight: torch.Tensor,
              device: torch.device, seed: int, tcfg: dict) -> list[dict]:
    """Training-data-only throughput/memory per batch size (2 epochs, 2nd timed)."""
    out = []
    counts = (tr.node_ptr[1:] - tr.node_ptr[:-1]).cpu()
    for bs in BENCH_SIZES:
        torch.manual_seed(seed)
        model = FaceGINE(cfg).to(device)
        opt = make_optimizer(model, tcfg)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        try:
            times = []
            for ep in (1, 2):
                torch.cuda.synchronize(device)
                t = time.perf_counter()
                train_one_epoch(model, tr.batches(bs, True, seed, ep), gfwd, opt, weight)
                torch.cuda.synchronize(device)
                times.append(time.perf_counter() - t)
        except torch.cuda.OutOfMemoryError:
            out.append({"batch_size": bs, "oom": True})
            log(f"benchmark bs={bs}: CUDA OOM")
            torch.cuda.empty_cache()
            continue
        gen = torch.Generator().manual_seed(seed * 100_003 + 2)
        order = torch.randperm(tr.num_graphs, generator=gen)
        faces = torch.stack([counts[order[s:s + bs]].sum()
                             for s in range(0, tr.num_graphs, bs)]).float()
        out.append({"batch_size": bs, "oom": False, "steps_per_epoch": len(faces),
                    "epoch_s": times[1], "faces_per_s": tr.num_nodes / times[1],
                    "graphs_per_s": tr.num_graphs / times[1],
                    "faces_per_update_mean": float(faces.mean()),
                    "faces_per_update_max": int(faces.max()),
                    "gpu_peak_mb": torch.cuda.max_memory_allocated(device) / 2**20})
        log(f"benchmark bs={bs}: {out[-1]['faces_per_s']:,.0f} faces/s, "
            f"{out[-1]['faces_per_update_mean']:.0f} faces/update (max "
            f"{out[-1]['faces_per_update_max']}), {out[-1]['gpu_peak_mb']:.0f} MB peak")
    return out


def choose_batch_size(bench: list[dict], target: int, max_mb: float) -> tuple[int, str]:
    """Pre-declared rule: among sizes that did not OOM and peaked below ``max_mb``, take the
    one whose mean faces per update is closest to the MLP's ``target``."""
    ok = [b for b in bench if not b["oom"] and b["gpu_peak_mb"] <= max_mb]
    if not ok:
        raise RuntimeError("no benchmarked batch size fits the memory budget")
    best = min(ok, key=lambda b: (abs(b["faces_per_update_mean"] - target),
                                  -b["faces_per_s"]))
    return best["batch_size"], (
        f"closest mean faces/update ({best['faces_per_update_mean']:.0f}) to the MLP's "
        f"{target} among sizes with peak <= {max_mb:.0f} MB "
        f"({best['gpu_peak_mb']:.0f} MB, {best['faces_per_s']:,.0f} faces/s)")


# --------------------------------------------------------------------------- MLP comparison
def mlp_predictions(val: GraphTensors, device: torch.device, names: list[str],
                    val_fp: str, mlp_cache_dir: Path) -> tuple[torch.Tensor, dict]:
    ckpt_path = resolve_path("checkpoints/mlp/best.pt")
    ck = load_checkpoint(ckpt_path, map_location=device)
    meta = ck["meta"]
    gine_cols = [SCHEMA.node_names[c] for c in
                 get_preset(val.preset).node_columns(SCHEMA)]
    checks = {"mlp_val_split_fingerprint_matches": meta["split_fingerprints"]["val"] == val_fp,
              "mlp_feature_names_match_gine_node_inputs": meta["feature_names"] == gine_cols,
              "mlp_class_names_match": meta["class_names"] == names}
    # same faces as the Stage 08 flattened validation tensors
    flat = sorted(mlp_cache_dir.glob("val_face_only_*.pt"))
    if flat:
        f = torch.load(flat[-1], weights_only=True)
        checks["same_part_ids"] = list(f["part_ids"]) == val.part_ids
        checks["same_face_ids"] = torch.equal(f["face_id"], val.face_id.cpu())
        checks["same_labels"] = torch.equal(f["y"], val.y.cpu())
        checks["same_node_features"] = torch.equal(f["x"], val.x.cpu())
    if not all(checks.values()):
        raise RuntimeError(f"MLP/GINE validation data differ: {checks}")
    mlp = FaceMLP(MLPConfig.from_dict(meta["architecture"])).to(device)
    mlp.load_state_dict(ck["model_state"])
    mlp.eval()
    with torch.no_grad():
        pred = torch.cat([mlp(val.x[s:s + 65536]).argmax(1)
                          for s in range(0, val.num_nodes, 65536)])
    stage08 = json.loads(resolve_path("results/mlp/validation_metrics.json").read_text())
    k = len(names)
    cm = np.bincount((val.y.cpu() * k + pred.cpu()).numpy(), minlength=k * k).reshape(k, k)
    checks["mlp_reproduces_stage08_confusion"] = cm.tolist() == stage08["confusion_matrix"]
    if not checks["mlp_reproduces_stage08_confusion"]:
        raise RuntimeError("reloaded MLP does not reproduce the Stage 08 confusion matrix")
    checks["mlp_best_epoch"] = int(ck["epoch"])
    checks["mlp_parameters"] = count_parameters(mlp)
    return pred, checks


def part_confusions(part_index: np.ndarray, y: np.ndarray, pred: np.ndarray,
                    n_parts: int, k: int) -> np.ndarray:
    idx = (part_index * k + y) * k + pred
    return np.bincount(idx, minlength=n_parts * k * k).reshape(n_parts, k, k)


def paired_bootstrap(cms_a: np.ndarray, cms_b: np.ndarray, names: list[str],
                     reps: int, seed: int) -> dict[str, Any]:
    """Difference b - a on identical resampled parts (same draw for both models)."""
    rng = np.random.default_rng(seed)
    n, k, _ = cms_a.shape
    d_macro, d_acc, d_w = np.zeros(reps), np.zeros(reps), np.zeros(reps)
    d_cls = np.zeros((reps, k))
    for r in range(reps):
        cnt = np.bincount(rng.integers(0, n, n), minlength=n)
        ma = metrics_from_confusion(np.tensordot(cnt, cms_a, axes=1))
        mb = metrics_from_confusion(np.tensordot(cnt, cms_b, axes=1))
        d_macro[r] = mb["macro_f1"] - ma["macro_f1"]
        d_acc[r] = mb["accuracy"] - ma["accuracy"]
        d_w[r] = mb["weighted_f1"] - ma["weighted_f1"]
        d_cls[r] = [cb["f1"] - ca["f1"] for ca, cb in zip(ma["per_class"], mb["per_class"],
                                                          strict=True)]

    def ci(a: np.ndarray) -> list[float]:
        return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]

    return {"method": f"paired part-level bootstrap, {reps} resamples (same parts for "
                      "both models), 95 % percentile interval of GINE - MLP",
            "macro_f1_diff": ci(d_macro), "accuracy_diff": ci(d_acc),
            "weighted_f1_diff": ci(d_w),
            "per_class_f1_diff": {names[i]: ci(d_cls[:, i]) for i in range(k)},
            "share_macro_f1_diff_le_0": float((d_macro <= 0).mean())}


# --------------------------------------------------------------------------- main
def main() -> int:  # noqa: C901, PLR0912, PLR0915
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None, help="CAD graphs per batch")
    ap.add_argument("--hidden-dim", type=int, default=None)
    ap.add_argument("--num-layers", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--device", default=None)
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument("--no-benchmark", action="store_true")
    args = ap.parse_args()
    t_start = time.time()
    cfg = load_config(args.config)
    tcfg, gcfg = cfg["training"], cfg["gine"]
    seed = args.seed if args.seed is not None else int(cfg["project"]["seed"])
    device = torch.device(args.device or tcfg.get("device", "cuda"))
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Stage 09 trains on CUDA; refusing to fall back to CPU")
    td.seed_everything(seed)
    preset = gcfg["preset"]
    suffix = "_smoke" if args.smoke_test else ""
    ckpt_dir = resolve_path(gcfg["checkpoint_dir"] + suffix)
    out_dir = resolve_path(gcfg["results_dir"] + suffix)
    plots = resolve_path("results/plots") if not args.smoke_test else out_dir / "plots"
    max_epochs = args.epochs or (2 if args.smoke_test else int(tcfg["max_epochs"]))
    names = [n for _, n in sorted(load_segment_names(find_dataset_root(
        resolve_path(cfg["dataset"]["raw_dir"])) / "segment_names.json").items())]
    settings = td.DataSettings.from_config(cfg, in_memory=True, seed=seed)

    graphs, data_checks = load_graph_splits(settings, resolve_path(gcfg["graph_cache_dir"]),
                                            preset, verify=3 if args.smoke_test else 10,
                                            seed=seed)
    data_checks |= check_against_stage07(graphs, names)
    graphs = {k: v.to(device) for k, v in graphs.items()}
    gine_cfg = GINEConfig.for_preset(
        len(names), preset, args.hidden_dim or int(gcfg["hidden_dim"]),
        args.num_layers or int(gcfg["num_layers"]), float(gcfg["dropout"]))
    weights_doc = json.loads(resolve_path(cfg["class_weights"]["file"]).read_text())
    train_fp = read_manifest(settings.split_dir / "train.json")["fingerprint"]
    val_fp = read_manifest(settings.split_dir / "val.json")["fingerprint"]
    if weights_doc["train_split_fingerprint"] != train_fp:
        raise RuntimeError("class weights were not computed on the frozen training split")
    scheme = cfg["class_weights"]["scheme"]
    weight = torch.tensor(weights_doc["weights"][scheme], dtype=torch.float32, device=device)
    norm = td.load_normalizer(settings)

    log("sanity checks")
    sanity = sanity_checks(gine_cfg, graphs, weight, names, weights_doc, device, seed)
    log(f"sanity: all passed = {sanity['all_passed']}; overfit "
        f"{sanity['overfit_subset']['train_accuracy']:.4f}")
    if not sanity["all_passed"]:
        raise RuntimeError(json.dumps(sanity, indent=1))
    mlp_summary = json.loads(resolve_path("results/mlp/training_summary.json").read_text())
    baseline = mlp_summary["majority_baseline"]

    total_mb = torch.cuda.get_device_properties(device).total_memory / 2**20
    max_mb = float(gcfg.get("max_memory_fraction", 0.5)) * total_mb
    bench_path = out_dir / "batch_size_benchmark.json"
    if args.batch_size:
        batch_size, why = args.batch_size, "set on the command line"
        bench = json.loads(bench_path.read_text())["results"] if bench_path.exists() else []
    elif bench_path.exists() and (args.resume or args.no_benchmark):
        b = json.loads(bench_path.read_text())
        bench, batch_size, why = b["results"], b["chosen"], b["reason"]
    elif args.no_benchmark or args.smoke_test:
        batch_size, why, bench = int(gcfg["batch_size"]), "config default", []
    else:
        bench = benchmark(gine_cfg, graphs["train"], weight, device, seed, tcfg)
        batch_size, why = choose_batch_size(bench, int(gcfg["target_faces_per_update"]),
                                            max_mb)
        out_dir.mkdir(parents=True, exist_ok=True)
        bench_path.write_text(json.dumps({"results": bench, "chosen": batch_size,
                                          "reason": why, "gpu_total_mb": total_mb},
                                         indent=1))
    log(f"batch size {batch_size} graphs: {why}")

    oom_restarts: list[int] = []
    while True:
        td.seed_everything(seed)
        model = FaceGINE(gine_cfg).to(device)
        n_params = count_parameters(model)
        optimizer = make_optimizer(model, tcfg)
        scheduler = make_scheduler(optimizer, tcfg)
        meta = {
            "model_name": "FaceGINE", "architecture": gine_cfg.to_dict(),
            "class_names": names, "feature_schema_version": SCHEMA.version,
            "feature_schema_fingerprint": SCHEMA.fingerprint(),
            "feature_names": [SCHEMA.node_names[c] for c in
                              get_preset(preset).node_columns(SCHEMA)],
            "edge_feature_names": [SCHEMA.edge_names[c] for c in
                                   get_preset(preset).edge_columns(SCHEMA)],
            "preset": preset, "preprocessing_version": PREPROCESSING_VERSION,
            "normalization_train_fingerprint": norm.train_fingerprint,
            "split_fingerprints": {"train": train_fp, "val": val_fp},
            "class_weight_scheme": scheme, "class_weights": weights_doc["weights"][scheme],
            "batch_size_graphs": batch_size, "seed": seed,
        }
        trainer = Trainer(model, optimizer, scheduler, gfwd, weight, len(names), names,
                          TrainerConfig(max_epochs=max_epochs,
                                        patience=int(tcfg["early_stopping_patience"]),
                                        min_delta=float(tcfg["min_delta"]),
                                        checkpoint_dir=ckpt_dir, meta=meta), device)
        if args.resume and not oom_restarts:
            last = ckpt_dir / "last.pt"
            if not last.exists():
                raise FileNotFoundError(f"--resume: {last} not found")
            trainer.resume(last)
            log(f"resumed after epoch {trainer.epoch} (best {trainer.stopper.best:.4f} "
                f"at epoch {trainer.stopper.best_epoch})")
        elif (ckpt_dir / "last.pt").exists() and not args.smoke_test and not oom_restarts:
            raise FileExistsError(f"{ckpt_dir / 'last.pt'} exists: use --resume or move it")
        log(f"training FaceGINE ({n_params:,} parameters), {batch_size} graphs/batch, "
            f"up to {max_epochs} epochs")
        t_train = time.time()
        epochs_before = trainer.epoch
        try:
            history = trainer.fit(
                lambda ep, bs=batch_size: graphs["train"].batches(bs, True, seed, ep),
                lambda: graphs["val"].batches(EVAL_GRAPHS, False),
                lambda: graphs["train"].batches(EVAL_GRAPHS, False), log=log)
            break
        except torch.cuda.OutOfMemoryError:
            oom_restarts.append(batch_size)
            del trainer, model, optimizer
            torch.cuda.empty_cache()
            if batch_size <= 8:
                raise
            aborted = ckpt_dir.parent / f"{ckpt_dir.name}_oom_bs{batch_size}"
            if ckpt_dir.exists():
                shutil.move(str(ckpt_dir), str(aborted))
            batch_size //= 2
            why += f"; CUDA OOM -> restarted from the initial seed with {batch_size}"
            log(f"CUDA OOM: restarting from scratch with batch size {batch_size}")
    train_wall = time.time() - t_train
    log(f"stopped after epoch {trainer.epoch} (early stop: {trainer.stopped_early}); "
        f"best epoch {trainer.stopper.best_epoch}")

    # best checkpoint (validation only) ----------------------------------------------
    best_ckpt = load_checkpoint(ckpt_dir / "best.pt", meta, map_location=device)
    best_model = FaceGINE(GINEConfig.from_dict(best_ckpt["meta"]["architecture"])).to(device)
    best_model.load_state_dict(best_ckpt["model_state"])
    best_model.eval()
    val_gt = graphs["val"]
    val = evaluate(best_model, val_gt.batches(EVAL_GRAPHS, False), gfwd, weight,
                   len(names), names)
    with torch.no_grad():
        preds = torch.cat([best_model(b.x, b.edge_index, b.edge_attr).argmax(1)
                           for b in val_gt.batches(EVAL_GRAPHS, False)])
    k = len(names)
    pi = val_gt.part_index.cpu().numpy()
    yv = val_gt.y.cpu().numpy()
    gine_cms = part_confusions(pi, yv, preds.cpu().numpy(), val_gt.num_graphs, k)
    assert (gine_cms.sum(0) == val.confusion).all()
    boot = part_bootstrap(gine_cms, reps=1000, seed=seed, class_names=names)
    rev = names.index("RevolveEnd")
    sel = yv == rev
    rev_info = {"val_faces": int(sel.sum()), "val_parts": int(np.unique(pi[sel]).size),
                "correct": int((preds.cpu().numpy()[sel] == rev).sum()),
                "predicted_as_revolve_end": int((preds.cpu().numpy() == rev).sum()),
                "f1": val.metrics["per_class"][rev]["f1"],
                "f1_ci95": boot["per_class_f1"]["RevolveEnd"]}

    class _V:  # adapter for error_analysis
        x, y, part_index = val_gt.x, val_gt.y, val_gt.part_index
    errors = error_analysis(val.confusion, names, _V, preds, preset=preset)
    best = {"epoch": int(best_ckpt["epoch"]), "metrics": val.metrics, "loss": val.loss,
            "confusion": val.confusion.tolist(), "bootstrap": boot}
    best_row = next(h for h in history if h["epoch"] == best["epoch"])
    write_reports(out_dir, plots, history, best, names, baseline, prefix="gine",
                  model="gnn", label="Edge-aware GINE")

    # paired comparison with the frozen Stage 08 MLP ------------------------------------
    comparison = None
    if not args.smoke_test:
        mlp_pred, mlp_checks = mlp_predictions(val_gt, device, names, val_fp,
                                               resolve_path(cfg["mlp"]["flat_cache_dir"]))
        mp, gp = mlp_pred.cpu().numpy(), preds.cpu().numpy()
        mlp_cms = part_confusions(pi, yv, mp, val_gt.num_graphs, k)
        m_mlp = metrics_from_confusion(mlp_cms.sum(0), names)
        pb = paired_bootstrap(mlp_cms, gine_cms, names, 2000, seed)
        corrected = int(((mp != yv) & (gp == yv)).sum())
        introduced = int(((mp == yv) & (gp != yv)).sum())
        pairs = []
        for t, p in FOCUS_PAIRS:
            i, j = names.index(t), names.index(p)
            a, g = int(((yv == i) & (mp == j)).sum()), int(((yv == i) & (gp == j)).sum())
            pairs.append({"true": t, "predicted": p, "mlp_faces": a, "gine_faces": g,
                          "change": g - a,
                          "relative_change": (g - a) / a if a else float("nan"),
                          "mlp_errors_fixed_by_gine": int(((yv == i) & (mp == j) &
                                                           (gp == i)).sum())})
        comparison = {
            "faces": int(len(yv)), "parts": val_gt.num_graphs, "data_checks": mlp_checks,
            "mlp": {"accuracy": m_mlp["accuracy"], "macro_f1": m_mlp["macro_f1"],
                    "weighted_f1": m_mlp["weighted_f1"],
                    "per_class_f1": {c["class_name"]: c["f1"] for c in m_mlp["per_class"]}},
            "gine": {"accuracy": val.metrics["accuracy"], "macro_f1": val.metrics["macro_f1"],
                     "weighted_f1": val.metrics["weighted_f1"],
                     "per_class_f1": {c["class_name"]: c["f1"]
                                      for c in val.metrics["per_class"]}},
            "accuracy_diff_pp": 100 * (val.metrics["accuracy"] - m_mlp["accuracy"]),
            "macro_f1_diff": val.metrics["macro_f1"] - m_mlp["macro_f1"],
            "weighted_f1_diff": val.metrics["weighted_f1"] - m_mlp["weighted_f1"],
            "mlp_errors_corrected_by_gine": corrected,
            "new_errors_introduced_by_gine": introduced,
            "both_wrong": int(((mp != yv) & (gp != yv)).sum()),
            "both_wrong_same_prediction": int(((mp != yv) & (gp == mp)).sum()),
            "paired_bootstrap": pb, "focus_pairs": pairs,
            "confounders": {
                "parameters": {"mlp": mlp_checks["mlp_parameters"], "gine": n_params},
                "batch": {"mlp": "4,096 shuffled faces", "gine":
                          f"{batch_size} shuffled CAD graphs"},
                "architecture": "GINE adds a 64-wide encoder, LayerNorm, residuals and a "
                                "different head; adjacency and edge attributes are "
                                "introduced together, so their effects are not separated",
            },
        }
        with open(out_dir / "mlp_validation_comparison.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["metric", "mlp", "gine", "gine_minus_mlp", "paired_ci95_low",
                        "paired_ci95_high"])
            for key, ci_key in (("accuracy", "accuracy_diff"), ("macro_f1", "macro_f1_diff"),
                                ("weighted_f1", "weighted_f1_diff")):
                a, g = comparison["mlp"][key], comparison["gine"][key]
                w.writerow([key, round(a, 6), round(g, 6), round(g - a, 6),
                            round(pb[ci_key][0], 6), round(pb[ci_key][1], 6)])
            for n in names:
                a, g = comparison["mlp"]["per_class_f1"][n], comparison["gine"]["per_class_f1"][n]
                ci = pb["per_class_f1_diff"][n]
                w.writerow([f"f1_{n}", round(a, 6), round(g, 6), round(g - a, 6),
                            round(ci[0], 6), round(ci[1], 6)])
            for p in pairs:
                w.writerow([f"errors_{p['true']}->{p['predicted']}", p["mlp_faces"],
                            p["gine_faces"], p["change"], "", ""])
            w.writerow(["mlp_errors_corrected_by_gine", "", "", corrected, "", ""])
            w.writerow(["new_errors_introduced_by_gine", "", "", introduced, "", ""])
        np.savez_compressed(out_dir / "validation_predictions.npz", part_index=pi,
                            face_id=val_gt.face_id.cpu().numpy(), y=yv, mlp=mp, gine=gp,
                            part_ids=np.array(val_gt.part_ids))
        from cad_gnn.visualization.training_plots import comparison_plots
        comparison_plots(comparison, names, plots)

    (out_dir / "validation_metrics.json").write_text(json.dumps({
        "split": "validation", "checkpoint": project_relative(ckpt_dir / "best.pt"),
        "best_epoch": best["epoch"], "selection_metric": "validation macro-F1",
        "val_loss": val.loss, **val.metrics, "confusion_matrix": val.confusion.tolist(),
        "confusion_matrix_row_normalized": (val.confusion / np.maximum(
            val.confusion.sum(1, keepdims=True), 1)).tolist(),
        "bootstrap": boot, "revolve_end": rev_info, "frequent_errors": errors,
        "mlp_comparison": comparison}, indent=1))
    snapshot = copy.deepcopy(cfg)
    snapshot["resolved"] = {"seed": seed, "device": str(device), "architecture":
                            gine_cfg.to_dict(), "batch_size_graphs": batch_size,
                            "batch_size_reason": why, "max_epochs": max_epochs,
                            "class_weight_scheme": scheme, "eval_graphs": EVAL_GRAPHS,
                            "command": " ".join(sys.argv)}
    (out_dir / "experiment_config.yaml").write_text(yaml.safe_dump(snapshot, sort_keys=False))
    counts = (val_gt.node_ptr[1:] - val_gt.node_ptr[:-1])
    summary = {
        "stage": "09", "model": "FaceGINE", "parameters": n_params,
        "architecture": gine_cfg.to_dict(), "preset": preset,
        "node_features": meta["feature_names"], "edge_features": meta["edge_feature_names"],
        "class_names": names,
        "data": {s: {"graphs": g.num_graphs, "faces": g.num_nodes,
                     "directed_edges": int(g.edge_index.shape[1])}
                 for s, g in graphs.items()},
        "data_checks": data_checks, "sanity_checks": sanity,
        "batch_size_graphs": batch_size, "batch_size_reason": why,
        "batch_benchmark": bench, "oom_restarts": oom_restarts,
        "epochs_run": trainer.epoch, "max_epochs": max_epochs,
        "stopped_early": trainer.stopped_early, "best_epoch": best["epoch"],
        "best_validation": {"loss": val.loss, **{k2: val.metrics[k2] for k2 in (
            "accuracy", "macro_f1", "weighted_f1", "macro_precision", "macro_recall",
            "balanced_accuracy")}},
        "best_epoch_training": {"train_loss_dropout_on": best_row["train_loss"],
                                "train_loss_eval_mode": best_row["train_eval_loss"],
                                "train_accuracy": best_row["train_accuracy"],
                                "train_macro_f1": best_row["train_macro_f1"]},
        "final_lr": history[-1]["lr"],
        "lr_reductions": [b["epoch"] for a, b in zip(history, history[1:], strict=False)
                          if b["lr"] < a["lr"]],
        "timing": {"training_epochs_total_s": round(sum(h["epoch_s"] for h in history), 1),
                   "training_wall_s_this_process": round(train_wall, 1),
                   "epochs_run_this_process": trainer.epoch - epochs_before,
                   "mean_epoch_s": float(np.mean([h["epoch_s"] for h in history])),
                   "mean_train_pass_s": float(np.mean([h["train_s"] for h in history])),
                   "train_faces_per_s": float(graphs["train"].num_nodes /
                                              np.mean([h["train_s"] for h in history])),
                   "script_wall_s": round(time.time() - t_start, 1)},
        "gpu": {"name": torch.cuda.get_device_name(device),
                "peak_allocated_mb": max(h["gpu_peak_mb"] for h in history),
                "total_mb": total_mb},
        "val_graph_size": {"median": float(counts.float().median()),
                           "max": int(counts.max())},
        "revolve_end": rev_info,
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
    if comparison:
        log(f"vs MLP: macro-F1 {comparison['macro_f1_diff']:+.4f} "
            f"(paired 95 % CI {pb['macro_f1_diff'][0]:+.4f} .. {pb['macro_f1_diff'][1]:+.4f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
