"""Model-agnostic training loop (MLP now, GNN in Stage 09).

Model-specific logic lives in a ``forward_fn(model, batch) -> (logits, targets)``; batches
come from any iterable (flattened face tensors for the MLP, PyG loaders for GNNs).

Loss aggregation: the per-batch optimisation loss is the weighted mean
``sum_i w[y_i] l_i / sum_i w[y_i]`` (``CrossEntropyLoss(weight=w)``). Epoch losses are
``sum over all batches of sum_i w[y_i] l_i`` divided by ``sum of w[y_i]`` over the split, i.e.
exactly the full-split weighted mean, independent of batch boundaries.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn

from cad_gnn.training.checkpoint import (
    EarlyStopping,
    load_checkpoint,
    rng_state,
    save_checkpoint,
    set_rng_state,
)
from cad_gnn.training.metrics import ConfusionAccumulator, metrics_from_confusion

ForwardFn = Callable[[nn.Module, Any], tuple[torch.Tensor, torch.Tensor]]


def weighted_ce_sums(logits: torch.Tensor, target: torch.Tensor,
                     weight: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
    """(sum_i w[y_i] * CE_i, sum_i w[y_i]); their ratio equals CrossEntropyLoss(weight)."""
    ce = F.cross_entropy(logits, target, reduction="none")
    w = weight[target] if weight is not None else torch.ones_like(ce)
    return (w * ce).sum(), w.sum()


def make_optimizer(model: nn.Module, tcfg: dict[str, Any]) -> torch.optim.Optimizer:
    """Optimiser from the ``training`` config section (AdamW only for now)."""
    name = tcfg.get("optimizer", "AdamW")
    if name != "AdamW":
        raise ValueError(f"unsupported optimizer {name!r}")
    return torch.optim.AdamW(model.parameters(), lr=float(tcfg["learning_rate"]),
                             weight_decay=float(tcfg["weight_decay"]))


def make_scheduler(optimizer: torch.optim.Optimizer, tcfg: dict[str, Any]
                   ) -> torch.optim.lr_scheduler.ReduceLROnPlateau:
    sc = tcfg["scheduler"]
    if sc.get("name", "ReduceLROnPlateau") != "ReduceLROnPlateau":
        raise ValueError(f"unsupported scheduler {sc.get('name')!r}")
    return torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode=sc["mode"], factor=float(sc["factor"]),
        patience=int(sc["patience"]), min_lr=float(sc["min_lr"]))


@dataclass
class EpochResult:
    loss: float
    metrics: dict[str, Any]
    confusion: Any


@torch.no_grad()
def evaluate(model: nn.Module, batches: Iterable, forward_fn: ForwardFn,
             weight: torch.Tensor | None, num_classes: int,
             class_names: list[str] | None = None) -> EpochResult:
    """Eval-mode pass over a whole split (dropout off, no gradients)."""
    model.eval()
    acc = ConfusionAccumulator(num_classes)
    loss_sum = weight_sum = 0.0
    for batch in batches:
        logits, y = forward_fn(model, batch)
        ls, ws = weighted_ce_sums(logits, y, weight)
        loss_sum += float(ls)
        weight_sum += float(ws)
        acc.update(logits.argmax(1), y)
    cm = acc.matrix
    return EpochResult(loss_sum / max(weight_sum, 1e-12),
                       metrics_from_confusion(cm, class_names), cm)


def train_one_epoch(model: nn.Module, batches: Iterable, forward_fn: ForwardFn,
                    optimizer: torch.optim.Optimizer, weight: torch.Tensor | None
                    ) -> float:
    """One optimisation pass; returns the weighted-mean loss with dropout active."""
    model.train()
    loss_sum = weight_sum = 0.0
    for batch in batches:
        logits, y = forward_fn(model, batch)
        ls, ws = weighted_ce_sums(logits, y, weight)
        loss = ls / ws
        if not torch.isfinite(loss):
            raise FloatingPointError("non-finite training loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        loss_sum += float(ls.detach())
        weight_sum += float(ws)
    return loss_sum / max(weight_sum, 1e-12)


@dataclass
class TrainerConfig:
    max_epochs: int = 100
    patience: int = 15
    min_delta: float = 1e-4
    selection_metric: str = "macro_f1"   # validation metric, mode max
    eval_train: bool = True              # eval-mode metrics on the training split
    checkpoint_dir: Path | None = None
    meta: dict[str, Any] = field(default_factory=dict)  # stored in every checkpoint


class Trainer:
    """Epoch loop with ReduceLROnPlateau, early stopping, best/last checkpoints, resume."""

    def __init__(self, model: nn.Module, optimizer: torch.optim.Optimizer,
                 scheduler: torch.optim.lr_scheduler.ReduceLROnPlateau,
                 forward_fn: ForwardFn, weight: torch.Tensor | None, num_classes: int,
                 class_names: list[str], cfg: TrainerConfig, device: torch.device) -> None:
        self.model, self.optimizer, self.scheduler = model, optimizer, scheduler
        self.forward_fn, self.weight = forward_fn, weight
        self.num_classes, self.class_names = num_classes, class_names
        self.cfg, self.device = cfg, device
        self.stopper = EarlyStopping(cfg.patience, cfg.min_delta)
        self.history: list[dict[str, Any]] = []
        self.epoch = 0  # epochs completed
        self.stopped_early = False

    # ------------------------------------------------------------------ checkpoints
    def _payload(self) -> dict[str, Any]:
        return {"meta": self.cfg.meta, "epoch": self.epoch,
                "model_state": self.model.state_dict(),
                "optimizer_state": self.optimizer.state_dict(),
                "scheduler_state": self.scheduler.state_dict(),
                "early_stopping": self.stopper.state_dict(),
                "best_score": self.stopper.best, "best_epoch": self.stopper.best_epoch,
                "history": self.history, "stopped_early": self.stopped_early,
                "rng_state": rng_state()}

    def save(self, name: str) -> Path:
        assert self.cfg.checkpoint_dir is not None
        path = Path(self.cfg.checkpoint_dir) / name
        save_checkpoint(path, self._payload())
        return path

    def resume(self, path: str | Path) -> None:
        ckpt = load_checkpoint(path, self.cfg.meta, map_location=self.device)
        self.model.load_state_dict(ckpt["model_state"])
        self.optimizer.load_state_dict(ckpt["optimizer_state"])
        self.scheduler.load_state_dict(ckpt["scheduler_state"])
        self.stopper.load_state_dict(ckpt["early_stopping"])
        self.history = list(ckpt["history"])
        self.epoch = int(ckpt["epoch"])
        self.stopped_early = bool(ckpt.get("stopped_early", False))
        set_rng_state(ckpt["rng_state"])

    # ------------------------------------------------------------------ loop
    def fit(self, train_batches: Callable[[int], Iterable],
            val_batches: Callable[[], Iterable],
            train_eval_batches: Callable[[], Iterable] | None = None,
            log: Callable[[str], None] = print) -> list[dict[str, Any]]:
        """``train_batches(epoch)`` must be deterministic given the epoch (resume-safe)."""
        cuda = self.device.type == "cuda"
        while self.epoch < self.cfg.max_epochs and not self.stopped_early:
            ep = self.epoch + 1
            if cuda:
                torch.cuda.reset_peak_memory_stats(self.device)
            t0 = time.perf_counter()
            lr = self.optimizer.param_groups[0]["lr"]
            train_loss = train_one_epoch(self.model, train_batches(ep), self.forward_fn,
                                         self.optimizer, self.weight)
            t_train = time.perf_counter() - t0
            val = evaluate(self.model, val_batches(), self.forward_fn, self.weight,
                           self.num_classes, self.class_names)
            tr = (evaluate(self.model, train_eval_batches(), self.forward_fn, self.weight,
                           self.num_classes, self.class_names)
                  if self.cfg.eval_train and train_eval_batches is not None else None)
            score = val.metrics[self.cfg.selection_metric]
            if not math.isfinite(score):
                raise FloatingPointError("non-finite validation score")
            improved = self.stopper.step(score, ep)
            self.scheduler.step(score)
            if cuda:
                torch.cuda.synchronize(self.device)
            row = {
                "epoch": ep, "lr": lr,
                "train_loss": train_loss,
                "train_eval_loss": tr.loss if tr else float("nan"),
                "train_accuracy": tr.metrics["accuracy"] if tr else float("nan"),
                "train_macro_f1": tr.metrics["macro_f1"] if tr else float("nan"),
                "val_loss": val.loss, "val_accuracy": val.metrics["accuracy"],
                "val_macro_f1": val.metrics["macro_f1"],
                "val_weighted_f1": val.metrics["weighted_f1"],
                "epoch_s": time.perf_counter() - t0, "train_s": t_train,
                "gpu_peak_mb": (torch.cuda.max_memory_allocated(self.device) / 2**20
                                if cuda else 0.0),
                "best": improved,
            }
            self.history.append(row)
            self.epoch = ep
            self.stopped_early = self.stopper.should_stop
            if self.cfg.checkpoint_dir is not None:
                if improved:
                    self.save("best.pt")
                self.save("last.pt")
            log(f"epoch {ep:3d}  lr {lr:.2e}  train {train_loss:.4f}  val {val.loss:.4f}  "
                f"val acc {val.metrics['accuracy']:.4f}  val mF1 {score:.4f}"
                f"{'  *' if improved else ''}  ({row['epoch_s']:.1f} s)")
        return self.history
