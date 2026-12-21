"""Checkpoints with compatibility metadata, early stopping and RNG state capture."""

from __future__ import annotations

import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

CHECKPOINT_FORMAT = "1.0"
# Metadata that must match exactly before a checkpoint may be loaded.
COMPAT_KEYS = ("model_name", "architecture", "class_names", "feature_schema_version",
               "feature_schema_fingerprint", "feature_names", "preset",
               "preprocessing_version", "normalization_train_fingerprint",
               "split_fingerprints")


class CheckpointMismatchError(RuntimeError):
    """A checkpoint was produced for a different model, schema, split or preprocessing."""


@dataclass
class EarlyStopping:
    """Stop when the monitored score (mode ``max``) has not improved by more than
    ``min_delta`` for ``patience`` consecutive epochs."""

    patience: int = 15
    min_delta: float = 1e-4
    best: float = float("-inf")
    best_epoch: int = -1
    bad_epochs: int = 0

    def step(self, score: float, epoch: int) -> bool:
        """Record an epoch; returns True if it is a new best."""
        if score > self.best + self.min_delta:
            self.best, self.best_epoch, self.bad_epochs = float(score), epoch, 0
            return True
        self.bad_epochs += 1
        return False

    @property
    def should_stop(self) -> bool:
        return self.bad_epochs >= self.patience

    def state_dict(self) -> dict[str, Any]:
        return asdict(self)

    def load_state_dict(self, d: dict[str, Any]) -> None:
        for k, v in d.items():
            setattr(self, k, v)


def rng_state() -> dict[str, Any]:
    np_state = np.random.get_state()
    return {"python": random.getstate(),
            "numpy": [np_state[0], np_state[1].tolist(), *np_state[2:]],
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def set_rng_state(state: dict[str, Any]) -> None:
    py = state["python"]
    random.setstate((py[0], tuple(py[1]), py[2]))
    n = state["numpy"]
    np.random.set_state((n[0], np.asarray(n[1], dtype=np.uint32), *n[2:]))
    # RNG states are CPU ByteTensors even when the checkpoint was mapped to a GPU
    torch.set_rng_state(state["torch"].cpu())
    if state.get("cuda") and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([t.cpu() for t in state["cuda"]])


def save_checkpoint(path: str | Path, payload: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save({"format": CHECKPOINT_FORMAT, **payload}, tmp)
    # atomic: an interrupted save never corrupts the previous file. On Windows a scanner
    # or indexer can briefly lock the target, so retry the rename a few times.
    for attempt in range(10):
        try:
            tmp.replace(path)
            return
        except PermissionError:
            if attempt == 9:
                raise
            time.sleep(0.2 * (attempt + 1))


def load_checkpoint(path: str | Path, expected_meta: dict[str, Any] | None = None,
                    map_location: str | torch.device = "cpu") -> dict[str, Any]:
    ckpt = torch.load(Path(path), map_location=map_location, weights_only=True)
    if ckpt.get("format") != CHECKPOINT_FORMAT:
        raise CheckpointMismatchError(f"{path}: checkpoint format {ckpt.get('format')}")
    if expected_meta is not None:
        meta = ckpt.get("meta", {})
        bad = [k for k in COMPAT_KEYS if k in expected_meta and meta.get(k) !=
               expected_meta[k]]
        if bad:
            raise CheckpointMismatchError(f"{path}: incompatible {bad}")
    return ckpt
