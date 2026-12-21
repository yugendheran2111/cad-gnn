"""Split-level classification metrics from an accumulated confusion matrix.

All metrics are computed once over every face of a split (never averaged over mini-batches).
Class order is fixed by the class id. Zero-division is explicit: a class with no
predictions has precision 0 and is listed in ``classes_never_predicted``; a class with no
support has recall 0, is listed in ``classes_without_support`` and is excluded from macro
averages (with full support, as here, macro averages cover all classes).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import torch


class ConfusionAccumulator:
    """Integer confusion matrix ``cm[true, pred]`` accumulated over batches."""

    def __init__(self, num_classes: int) -> None:
        self.num_classes = num_classes
        self.cm = torch.zeros(num_classes, num_classes, dtype=torch.long)

    def update(self, pred: torch.Tensor, target: torch.Tensor) -> None:
        k = self.num_classes
        idx = target.long().cpu() * k + pred.long().cpu()
        self.cm += torch.bincount(idx, minlength=k * k).reshape(k, k)

    def reset(self) -> None:
        self.cm.zero_()

    @property
    def matrix(self) -> np.ndarray:
        return self.cm.numpy().copy()


def metrics_from_confusion(cm: np.ndarray, class_names: Sequence[str] | None = None
                           ) -> dict[str, Any]:
    cm = np.asarray(cm, dtype=np.int64)
    k = cm.shape[0]
    names = list(class_names) if class_names is not None else [str(i) for i in range(k)]
    tp = np.diag(cm).astype(float)
    support = cm.sum(1).astype(float)
    predicted = cm.sum(0).astype(float)
    total = cm.sum()
    precision = np.divide(tp, predicted, out=np.zeros(k), where=predicted > 0)
    recall = np.divide(tp, support, out=np.zeros(k), where=support > 0)
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom, out=np.zeros(k), where=denom > 0)
    has = support > 0
    return {
        "num_samples": int(total),
        "accuracy": float(tp.sum() / total) if total else 0.0,
        "macro_f1": float(f1[has].mean()) if has.any() else 0.0,
        "weighted_f1": float((f1 * support).sum() / support.sum()) if total else 0.0,
        "macro_precision": float(precision[has].mean()) if has.any() else 0.0,
        "macro_recall": float(recall[has].mean()) if has.any() else 0.0,
        "balanced_accuracy": float(recall[has].mean()) if has.any() else 0.0,
        "per_class": [{"class_id": i, "class_name": names[i], "precision": float(precision[i]),
                       "recall": float(recall[i]), "f1": float(f1[i]),
                       "support": int(support[i]), "predicted": int(predicted[i])}
                      for i in range(k)],
        "classes_never_predicted": [names[i] for i in range(k) if predicted[i] == 0],
        "classes_without_support": [names[i] for i in range(k) if support[i] == 0],
    }


def row_normalize(cm: np.ndarray) -> np.ndarray:
    cm = np.asarray(cm, dtype=float)
    rows = cm.sum(1, keepdims=True)
    return np.divide(cm, rows, out=np.zeros_like(cm), where=rows > 0)


def part_bootstrap(part_cms: np.ndarray, reps: int = 1000, seed: int = 0,
                   class_names: Sequence[str] | None = None) -> dict[str, Any]:
    """Percentile intervals from resampling whole CAD parts (faces of a part are
    correlated, so face-level resampling would understate the uncertainty).

    ``part_cms``: ``[num_parts, K, K]`` per-part confusion matrices.
    """
    rng = np.random.default_rng(seed)
    n, k, _ = part_cms.shape
    f1s, macro, acc = np.zeros((reps, k)), np.zeros(reps), np.zeros(reps)
    for r in range(reps):
        counts = np.bincount(rng.integers(0, n, n), minlength=n)
        cm = np.tensordot(counts, part_cms, axes=1)
        m = metrics_from_confusion(cm)
        f1s[r] = [c["f1"] for c in m["per_class"]]
        macro[r], acc[r] = m["macro_f1"], m["accuracy"]
    names = list(class_names) if class_names is not None else [str(i) for i in range(k)]

    def ci(a: np.ndarray) -> list[float]:
        return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]

    return {"method": f"part-level bootstrap, {reps} resamples, 95 % percentile interval",
            "accuracy": ci(acc), "macro_f1": ci(macro),
            "per_class_f1": {names[i]: ci(f1s[:, i]) for i in range(k)}}
