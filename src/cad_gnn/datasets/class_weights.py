"""Training-only class statistics and loss weights.

Schemes (``n_c`` = training faces of class ``c``):

* ``uniform``: ``w_c = 1``
* ``inverse``: ``w_c ∝ 1 / n_c``
* ``inverse_sqrt``: ``w_c ∝ 1 / sqrt(n_c)`` (recommended starting point)

Weights are rescaled so the mean over classes *present in training* is 1. A class with
no training faces gets weight 0 and is listed in ``missing_classes``; it cannot be learned
and must be reported, not silently weighted.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

SCHEMES = ("uniform", "inverse", "inverse_sqrt")
RECOMMENDED = "inverse_sqrt"


def class_weights(counts: Sequence[int] | np.ndarray, scheme: str) -> np.ndarray:
    c = np.asarray(counts, dtype=np.float64)
    present = c > 0
    if not present.any():
        raise ValueError("no class has training faces")
    w = np.zeros_like(c)
    if scheme == "uniform":
        w[present] = 1.0
    elif scheme == "inverse":
        w[present] = 1.0 / c[present]
    elif scheme == "inverse_sqrt":
        w[present] = 1.0 / np.sqrt(c[present])
    else:
        raise ValueError(f"unknown scheme {scheme!r}; choose from {SCHEMES}")
    return w / w[present].mean()


def class_weight_report(counts: Sequence[int], names: Sequence[str]) -> dict[str, Any]:
    counts = [int(c) for c in counts]
    if len(counts) != len(names):
        raise ValueError("counts and class names differ in length")
    return {
        "source": "training split face counts only",
        "recommended": RECOMMENDED,
        "normalisation": "mean over classes present in training = 1",
        "class_names": list(names),
        "train_face_counts": counts,
        "missing_classes": [n for n, c in zip(names, counts, strict=True) if c == 0],
        "weights": {s: [float(x) for x in class_weights(counts, s)] for s in SCHEMES},
    }
