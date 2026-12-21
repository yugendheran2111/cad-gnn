"""Stage 08: face-only MLP, training loop, metrics, checkpoints and test-split protection."""

from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F  # noqa: N812
from sklearn.metrics import f1_score, precision_score, recall_score
from torch_geometric.data import Data

from cad_gnn.datasets import training_data as td
from cad_gnn.datasets.normalization import FeatureNormalizer
from cad_gnn.datasets.splitting import read_manifest
from cad_gnn.features.schema import SCHEMA
from cad_gnn.graph.presets import get_preset
from cad_gnn.models.mlp import FaceMLP, MLPConfig, count_parameters
from cad_gnn.training.checkpoint import CheckpointMismatchError, EarlyStopping, load_checkpoint
from cad_gnn.training.face_data import FaceTensors, face_batches
from cad_gnn.training.loop import (
    Trainer,
    TrainerConfig,
    evaluate,
    make_optimizer,
    make_scheduler,
    weighted_ce_sums,
)
from cad_gnn.training.metrics import (
    ConfusionAccumulator,
    metrics_from_confusion,
    part_bootstrap,
    row_normalize,
)
from cad_gnn.utils.config import PROJECT_ROOT, load_config

K = 8
TCFG = {"optimizer": "AdamW", "learning_rate": 1e-2, "weight_decay": 1e-4,
        "scheduler": {"name": "ReduceLROnPlateau", "mode": "max", "factor": 0.5,
                      "patience": 5, "min_lr": 1e-6}}


def cfg() -> MLPConfig:
    return MLPConfig.for_preset(K, "face_only")


# ----------------------------------------------------------------------- architecture
def test_architecture_and_parameter_count() -> None:
    c = cfg()
    assert c.in_dim == get_preset("face_only").dims(SCHEMA)[0] == 23
    m = FaceMLP(c)
    lin = [mod for mod in m.net if isinstance(mod, torch.nn.Linear)]
    assert [(lay.in_features, lay.out_features) for lay in lin] == \
        [(23, 128), (128, 128), (128, 64), (64, 8)]
    drops = [mod.p for mod in m.net if isinstance(mod, torch.nn.Dropout)]
    assert drops == [0.2, 0.2, 0.2]
    assert not isinstance(m.net[-1], torch.nn.Softmax)
    assert count_parameters(m) == 23 * 128 + 128 + 128 * 128 + 128 + 128 * 64 + 64 + 64 * 8 + 8
    assert count_parameters(m) == 28_360
    with pytest.raises(ValueError):  # neighbour counts are topology: refused
        MLPConfig.for_preset(K, "full")


def test_forward_backward_and_input_checks() -> None:
    torch.manual_seed(0)
    m = FaceMLP(cfg())
    x = torch.randn(64, 23)
    logits = m(x)
    assert logits.shape == (64, K) and torch.isfinite(logits).all()
    F.cross_entropy(logits, torch.randint(0, K, (64,))).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
    with pytest.raises(ValueError):
        m(torch.randn(4, 28))
    m.eval()
    assert torch.equal(m(x), m(x))  # dropout disabled in eval mode


def test_face_only_independent_of_connectivity() -> None:
    assert list(inspect.signature(FaceMLP.forward).parameters) == ["self", "x"]
    torch.manual_seed(0)
    m = FaceMLP(cfg()).eval()
    x = torch.randn(6, 23)
    a = Data(x=x, edge_index=torch.tensor([[0, 1], [1, 0]]), edge_attr=torch.randn(2, 21))
    b = Data(x=x, edge_index=torch.tensor([[0, 2, 3, 4], [5, 1, 0, 2]]),
             edge_attr=torch.randn(4, 21))
    assert torch.equal(m(a.x), m(b.x))
    # a face's logits do not depend on the other faces in the batch
    assert torch.allclose(m(x)[2], m(x[2:3])[0], atol=1e-6)
    names = [SCHEMA.node_names[c] for c in get_preset("face_only").node_columns(SCHEMA)]
    assert not [n for n in names if n.startswith("log_num")]


# ----------------------------------------------------------------------- loss / metrics
def test_weighted_loss_aggregation_matches_full_batch() -> None:
    torch.manual_seed(1)
    logits, y = torch.randn(1000, K), torch.randint(0, K, (1000,))
    w = torch.rand(K) + 0.1
    full = F.cross_entropy(logits, y, weight=w)
    ls = ws = 0.0
    for s in range(0, 1000, 137):
        a, b = weighted_ce_sums(logits[s:s + 137], y[s:s + 137], w)
        ls, ws = ls + a, ws + b
    assert torch.allclose(ls / ws, full, atol=1e-6)
    a, b = weighted_ce_sums(logits[:100], y[:100], w)
    assert torch.allclose(a / b, F.cross_entropy(logits[:100], y[:100], weight=w))


def test_metrics_accumulate_over_batches_and_match_sklearn() -> None:
    rng = np.random.default_rng(0)
    y = rng.integers(0, K, 5000)
    p = np.where(rng.random(5000) < 0.6, y, rng.integers(0, K - 1, 5000))  # class 7 rare
    p[p == 7] = 0
    acc = ConfusionAccumulator(K)
    for s in range(0, 5000, 333):
        acc.update(torch.from_numpy(p[s:s + 333]), torch.from_numpy(y[s:s + 333]))
    m = metrics_from_confusion(acc.matrix, [str(i) for i in range(K)])
    lab = list(range(K))
    assert m["accuracy"] == pytest.approx((y == p).mean())
    assert m["macro_f1"] == pytest.approx(f1_score(y, p, labels=lab, average="macro",
                                                   zero_division=0))
    assert m["weighted_f1"] == pytest.approx(f1_score(y, p, labels=lab, average="weighted",
                                                      zero_division=0))
    assert m["macro_precision"] == pytest.approx(
        precision_score(y, p, labels=lab, average="macro", zero_division=0))
    assert m["balanced_accuracy"] == pytest.approx(
        recall_score(y, p, labels=lab, average="macro", zero_division=0))
    assert m["classes_never_predicted"] == ["7"] and m["per_class"][7]["precision"] == 0
    # batch-averaged F1 differs from the split-level value (why we accumulate)
    assert np.allclose(row_normalize(acc.matrix).sum(1), 1)
    part_cms = np.stack([np.diag(np.bincount(y[i::50], minlength=K)) for i in range(50)])
    boot = part_bootstrap(part_cms, reps=50, seed=0)
    assert boot["macro_f1"] == [1.0, 1.0]


def test_evaluate_uses_full_split_and_eval_mode() -> None:
    torch.manual_seed(0)
    m = FaceMLP(cfg())
    flat = _flat(300)
    w = torch.ones(K)
    r1 = evaluate(m, face_batches(flat, 7, False), lambda mm, b: (mm(b[0]), b[1]), w, K)
    r2 = evaluate(m, face_batches(flat, 300, False), lambda mm, b: (mm(b[0]), b[1]), w, K)
    assert r1.metrics == r2.metrics and r1.loss == pytest.approx(r2.loss, abs=1e-6)
    assert r1.metrics["num_samples"] == 300 and not m.training


# ----------------------------------------------------------------------- early stop / LR
def test_early_stopping_min_delta_and_patience() -> None:
    es = EarlyStopping(patience=3, min_delta=0.01)
    assert es.step(0.50, 1) and not es.step(0.505, 2)    # below min_delta: not better
    assert es.step(0.52, 3) and es.best_epoch == 3
    for e in (4, 5):
        assert not es.step(0.40, e) and not es.should_stop
    es.step(0.529, 6)
    assert es.should_stop and es.best == 0.52
    es2 = EarlyStopping()
    es2.load_state_dict(es.state_dict())
    assert es2 == es


def test_reduce_lr_on_plateau_tracks_macro_f1() -> None:
    m = FaceMLP(cfg())
    opt = make_optimizer(m, TCFG)
    sch = make_scheduler(opt, TCFG)
    sch.step(0.5)                       # first value sets the best
    for _ in range(5):
        sch.step(0.5)                   # 5 bad epochs = patience: no change yet
    assert opt.param_groups[0]["lr"] == pytest.approx(1e-2)
    sch.step(0.5)
    assert opt.param_groups[0]["lr"] == pytest.approx(5e-3)
    sch.step(0.9)                       # improvement (mode max) resets the counter
    for _ in range(5):
        sch.step(0.9)
    assert opt.param_groups[0]["lr"] == pytest.approx(5e-3)
    for _ in range(200):
        sch.step(0.1)
    assert opt.param_groups[0]["lr"] == pytest.approx(1e-6)  # min_lr floor


# ----------------------------------------------------------------------- resume / checkpoints
def _flat(n: int = 600, seed: int = 0) -> FaceTensors:
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 23, generator=g)
    y = (x[:, 0] > 0).long() + 2 * (x[:, 1] > 0.5).long()
    return FaceTensors(x, y, torch.arange(n) // 10, torch.arange(n) % 10,
                       [f"p{i}" for i in range(n // 10)], "train", "face_only", "fp")


META = {"model_name": "FaceMLP", "architecture": cfg().to_dict(),
        "class_names": [str(i) for i in range(K)], "preset": "face_only",
        "split_fingerprints": {"train": "a", "val": "b"}}


def _trainer(ckpt: Path, epochs: int) -> Trainer:
    torch.manual_seed(0)
    m = FaceMLP(cfg())
    opt = make_optimizer(m, TCFG)
    return Trainer(m, opt, make_scheduler(opt, TCFG), lambda mm, b: (mm(b[0]), b[1]),
                   torch.ones(K), K, [str(i) for i in range(K)],
                   TrainerConfig(max_epochs=epochs, patience=50, checkpoint_dir=ckpt,
                                 meta=META), torch.device("cpu"))


def _fit(t: Trainer, flat: FaceTensors) -> list[dict]:
    return t.fit(lambda ep: face_batches(flat, 64, True, 42, ep),
                 lambda: face_batches(flat, 1000, False),
                 lambda: face_batches(flat, 1000, False), log=lambda s: None)


def _strip(h: list[dict]) -> list[dict]:
    return [{k: v for k, v in r.items() if k not in ("epoch_s", "train_s")} for r in h]


def test_resume_reproduces_uninterrupted_run(tmp_path: Path) -> None:
    flat = _flat()
    full = _trainer(tmp_path / "a", 4)
    _fit(full, flat)
    part = _trainer(tmp_path / "b", 2)
    _fit(part, flat)
    resumed = _trainer(tmp_path / "b", 4)
    torch.manual_seed(123)                      # clobber RNG: resume must restore it
    resumed.resume(tmp_path / "b" / "last.pt")
    assert resumed.epoch == 2
    _fit(resumed, flat)
    for k, v in full.model.state_dict().items():
        assert torch.equal(v, resumed.model.state_dict()[k]), k
    assert _strip(full.history) == _strip(resumed.history)
    assert full.stopper.state_dict() == resumed.stopper.state_dict()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_resume_with_checkpoint_mapped_to_gpu(tmp_path: Path) -> None:
    flat = _flat()
    _fit(_trainer(tmp_path, 1), flat)
    ck = load_checkpoint(tmp_path / "last.pt", META, map_location="cuda")
    from cad_gnn.training.checkpoint import set_rng_state

    set_rng_state(ck["rng_state"])   # CPU RNG state must survive a GPU map_location


def test_checkpoint_reload_and_incompatibility(tmp_path: Path) -> None:
    flat = _flat()
    t = _trainer(tmp_path, 2)
    _fit(t, flat)
    ck = load_checkpoint(tmp_path / "best.pt", META)
    m = FaceMLP(MLPConfig.from_dict(ck["meta"]["architecture"]))
    m.load_state_dict(ck["model_state"])
    m.eval()
    best_epoch = ck["epoch"]
    assert best_epoch == t.stopper.best_epoch and ck["best_score"] == t.stopper.best
    assert {"optimizer_state", "scheduler_state", "early_stopping", "rng_state",
            "history"} <= set(ck)
    last = load_checkpoint(tmp_path / "last.pt", META)
    m2 = FaceMLP(cfg())
    m2.load_state_dict(last["model_state"])
    t.model.eval()
    m2.eval()
    assert torch.equal(m2(flat.x), t.model(flat.x))
    for key, bad in (("class_names", list("abcdefgh")),
                     ("split_fingerprints", {"train": "x", "val": "b"}),
                     ("architecture", {**cfg().to_dict(), "hidden_dims": [64]})):
        with pytest.raises(CheckpointMismatchError):
            load_checkpoint(tmp_path / "best.pt", {**META, key: bad})


def test_face_batches_deterministic_per_epoch() -> None:
    flat = _flat(100)

    def order(ep: int) -> list[float]:
        return torch.cat([b[0][:, 0] for b in face_batches(flat, 16, True, 42, ep)]).tolist()
    assert order(3) == order(3) and order(3) != order(4)
    assert sorted(order(3)) == sorted(flat.x[:, 0].tolist())


# ----------------------------------------------------------------------- frozen data / test guard
SPLITS = PROJECT_ROOT / "data" / "splits"
HAVE_STAGE07 = (SPLITS / "train.json").exists() and \
    (PROJECT_ROOT / "results/metrics/normalization_statistics.json").exists()


@pytest.mark.skipif(not HAVE_STAGE07, reason="Stage 07 outputs not generated")
def test_frozen_preprocessing_compatibility() -> None:
    settings = td.DataSettings.from_config(load_config())
    norm = td.load_normalizer(settings)
    assert norm.train_fingerprint == read_manifest(SPLITS / "train.json")["fingerprint"]
    assert isinstance(norm, FeatureNormalizer) and norm.schema_fingerprint == \
        SCHEMA.fingerprint()
    c = cfg()
    assert c.in_dim == len(get_preset(c.preset).node_columns(SCHEMA))
    ds = td.build_dataset("val", td.DataSettings.from_config(load_config(), in_memory=False),
                          preset="face_only", normalizer=norm)
    d = ds.get(0)
    assert d.x.shape[1] == c.in_dim and d.y.max() < K
    m = FaceMLP(c).eval()
    assert torch.isfinite(m(d.x)).all()


@pytest.mark.skipif(not HAVE_STAGE07, reason="Stage 07 outputs not generated")
def test_test_split_protected_by_default() -> None:
    settings = td.DataSettings.from_config(load_config(), in_memory=False)
    with pytest.raises(td.TestSplitAccessError):
        td.build_dataset("test", settings)
    with pytest.raises(td.TestSplitAccessError):
        td.split_part_ids("test", settings.split_dir)
    loaders = td.build_loaders(settings, preset="face_only")
    assert set(loaders) == {"train", "val"}
