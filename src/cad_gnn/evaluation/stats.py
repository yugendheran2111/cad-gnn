"""Vectorised classification metrics and paired group bootstrap (Stage 10).

Zero-division rule (documented in the evaluation plan): a class's precision, recall or F1
is 0 when its denominator is 0. ``macro_f1`` is the **fixed eight-class** mean; when a
subset lacks a class that class therefore counts as 0. ``macro_f1_supported`` averages
only the classes with support > 0. They differ only when a class is absent.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from cad_gnn.training.metrics import metrics_from_confusion, row_normalize


def _div(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.divide(a, b, out=np.zeros(np.broadcast_shapes(a.shape, b.shape)), where=b > 0)


def batched_metrics(cms: np.ndarray) -> dict[str, np.ndarray]:
    """Metrics for confusion matrices of shape ``[..., K, K]`` (rows = true class)."""
    cms = np.asarray(cms, dtype=float)
    tp = np.diagonal(cms, axis1=-2, axis2=-1)
    support, predicted = cms.sum(-1), cms.sum(-2)
    total = support.sum(-1)
    precision, recall = _div(tp, predicted), _div(tp, support)
    f1 = _div(2 * precision * recall, precision + recall)
    has = support > 0
    n_has = has.sum(-1)
    return {
        "accuracy": _div(tp.sum(-1), total),
        "macro_f1": f1.mean(-1),
        "macro_f1_supported": _div((f1 * has).sum(-1), n_has.astype(float)),
        "weighted_f1": _div((f1 * support).sum(-1), total),
        "balanced_accuracy": _div((recall * has).sum(-1), n_has.astype(float)),
        "macro_precision": precision.mean(-1),
        "macro_recall": recall.mean(-1),
        "per_class_f1": f1,
    }


def full_metrics(cm: np.ndarray, names: Sequence[str]) -> dict[str, Any]:
    """All reported metrics for one confusion matrix (fixed class order ``names``)."""
    cm = np.asarray(cm, dtype=np.int64)
    base = metrics_from_confusion(cm, names)
    b = batched_metrics(cm)
    absent = base["classes_without_support"]
    return {
        "faces": int(cm.sum()),
        "accuracy": float(b["accuracy"]),
        "macro_f1": float(b["macro_f1"]),
        "macro_f1_supported": float(b["macro_f1_supported"]),
        "weighted_f1": float(b["weighted_f1"]),
        "balanced_accuracy": float(b["balanced_accuracy"]),
        "macro_precision": float(b["macro_precision"]),
        "macro_recall": float(b["macro_recall"]),
        "absent_classes": absent,
        "classes_never_predicted": base["classes_never_predicted"],
        "per_class": base["per_class"],
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_row_normalized": row_normalize(cm).round(6).tolist(),
    }


def group_confusions(group_index: np.ndarray, y: np.ndarray, pred: np.ndarray,
                     n_groups: int, k: int) -> np.ndarray:
    """``[n_groups, K, K]`` confusion matrix of every resampling group."""
    idx = (np.asarray(group_index) * k + np.asarray(y)) * k + np.asarray(pred)
    return np.bincount(idx, minlength=n_groups * k * k).reshape(n_groups, k, k)


def resample_counts(n_groups: int, reps: int, seed: int) -> np.ndarray:
    """``[reps, n_groups]`` multiplicities of a groups-with-replacement bootstrap."""
    rng = np.random.default_rng(seed)
    return rng.multinomial(n_groups, np.full(n_groups, 1.0 / n_groups), size=reps)


def _ci(a: np.ndarray) -> list[float]:
    return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]


def bootstrap_metrics(group_cms: np.ndarray, counts: np.ndarray) -> dict[str, np.ndarray]:
    """Metrics of every resample. ``group_cms``: ``[S, G, K, K]`` (S seeds) ->
    arrays of shape ``[R, S]`` (``per_class_f1``: ``[R, S, K]``)."""
    res = np.einsum("rg,sgij->rsij", counts.astype(float), group_cms.astype(float),
                    optimize=True)
    return batched_metrics(res)


def paired_bootstrap(ref: np.ndarray, new: np.ndarray, counts: np.ndarray,
                     names: Sequence[str], seed_pos: int = 0) -> dict[str, Any]:
    """Difference ``new - ref`` on identical resampled groups.

    ``ref`` and ``new`` are ``[S, G, K, K]`` group confusions for S seeds. Two intervals
    are reported: one for the predetermined seed (``seed_pos``), one for the seed-averaged
    metric (mean over seeds inside every resample). Both reflect only test-sampling
    uncertainty for the trained models; seed variation is reported separately.
    """
    ma, mb = bootstrap_metrics(ref, counts), bootstrap_metrics(new, counts)
    pa, pb = batched_metrics(ref.sum(1)), batched_metrics(new.sum(1))
    out: dict[str, Any] = {"resamples": int(counts.shape[0]),
                           "groups": int(counts.shape[1])}
    for scope, sel in (("seed_fixed", lambda m: m[:, seed_pos]),
                       ("seed_mean", lambda m: m.mean(1))):
        block: dict[str, Any] = {}
        for key in ("accuracy", "macro_f1", "macro_f1_supported", "weighted_f1"):
            d = sel(mb[key]) - sel(ma[key])
            point = (pb[key][seed_pos] - pa[key][seed_pos] if scope == "seed_fixed"
                     else pb[key].mean() - pa[key].mean())
            block[key] = {"diff": float(point), "ci95": _ci(d),
                          "share_le_0": float((d <= 0).mean())}
        dcls = sel(mb["per_class_f1"]) - sel(ma["per_class_f1"])
        pcls = (pb["per_class_f1"][seed_pos] - pa["per_class_f1"][seed_pos]
                if scope == "seed_fixed" else
                pb["per_class_f1"].mean(0) - pa["per_class_f1"].mean(0))
        block["per_class_f1"] = {n: {"diff": float(pcls[i]), "ci95": _ci(dcls[:, i])}
                                 for i, n in enumerate(names)}
        out[scope] = block
    return out


def single_bootstrap(group_cms: np.ndarray, counts: np.ndarray, names: Sequence[str],
                     seed_pos: int = 0) -> dict[str, Any]:
    """Percentile intervals for one model at the predetermined seed."""
    m = bootstrap_metrics(group_cms[seed_pos:seed_pos + 1], counts)
    out = {k: _ci(m[k][:, 0]) for k in ("accuracy", "macro_f1", "weighted_f1")}
    out["per_class_f1"] = {n: _ci(m["per_class_f1"][:, 0, i]) for i, n in enumerate(names)}
    return out


def mean_sd(values: Sequence[float]) -> tuple[float, float]:
    """Mean and *sample* standard deviation (ddof=1; NaN for a single value)."""
    a = np.asarray(values, dtype=float)
    return float(a.mean()), float(a.std(ddof=1)) if len(a) > 1 else float("nan")
