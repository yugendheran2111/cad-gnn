"""Shared report writing and error analysis for trained face classifiers."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np
import torch

from cad_gnn.features.schema import SCHEMA
from cad_gnn.graph.presets import get_preset
from cad_gnn.training.metrics import row_normalize
from cad_gnn.visualization.training_plots import confusion_plot, curve_plot, per_class_f1_plot


def error_analysis(cm: np.ndarray, names: list[str], flat: Any,
                   preds: torch.Tensor, top: int = 6, preset: str = "face_only") -> list[dict]:
    """Most frequent off-diagonal confusions with the surface types involved.

    ``flat`` needs ``x`` (preset columns), ``y`` and ``part_index``.
    """
    surf_cols = SCHEMA.columns("face", ["surface_type"])
    preset_cols = get_preset(preset).node_columns(SCHEMA)
    local = [preset_cols.index(c) for c in surf_cols]
    surf_names = [SCHEMA.node_names[c].removeprefix("surf_") for c in surf_cols]
    surf = flat.x[:, local].argmax(1).cpu()
    y = flat.y.cpu()
    p = preds.cpu()
    pairs = [(int(cm[i, j]), i, j) for i in range(len(names)) for j in range(len(names))
             if i != j]
    out = []
    for n, i, j in sorted(pairs, reverse=True)[:top]:
        sel = (y == i) & (p == j)
        st = torch.bincount(surf[sel], minlength=len(surf_names))
        correct = (y == i) & (p == i)
        st_ok = torch.bincount(surf[correct], minlength=len(surf_names))
        out.append({
            "true": names[i], "predicted": names[j], "faces": n,
            "share_of_true_class": float(n / cm[i].sum()),
            "parts_affected": int(torch.unique(flat.part_index.cpu()[sel]).numel()),
            "surface_types_of_errors": {surf_names[k]: int(v) for k, v in
                                        enumerate(st.tolist()) if v},
            "surface_types_of_correct_true_class": {surf_names[k]: int(v) for k, v in
                                                    enumerate(st_ok.tolist()) if v},
        })
    return out


def write_reports(out_dir: Path, plots: Path, history: list[dict], best: dict,
                  names: list[str], baseline: dict, prefix: str = "mlp",
                  model: str = "mlp", label: str = "Face-only MLP") -> None:
    """History/per-class/confusion CSVs and the six standard figures for one model."""
    out_dir.mkdir(parents=True, exist_ok=True)
    plots.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "training_history.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(history[0]))
        w.writeheader()
        w.writerows(history)
    m = best["metrics"]
    with open(out_dir / "per_class_metrics.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["class_id", "class_name", "precision", "recall", "f1", "support",
                    "predicted", "f1_ci95_low", "f1_ci95_high"])
        for c in m["per_class"]:
            ci = best["bootstrap"]["per_class_f1"][c["class_name"]]
            w.writerow([c["class_id"], c["class_name"], round(c["precision"], 6),
                        round(c["recall"], 6), round(c["f1"], 6), c["support"],
                        c["predicted"], round(ci[0], 6), round(ci[1], 6)])
    cm = np.asarray(best["confusion"])
    with open(out_dir / "confusion_matrix.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["true\\pred"] + names)
        for i, n in enumerate(names):
            w.writerow([n] + cm[i].tolist())
    ep = best["epoch"]
    curve_plot(history, [("train_loss", "Training loss (dropout on, optimised)", "train"),
                         ("train_eval_loss", "Training loss (eval mode)", "train"),
                         ("val_loss", "Validation loss", "val")],
               "Weighted cross-entropy", f"{label}: loss", plots /
               f"{prefix}_loss_curve.png", best_epoch=ep, model=model)
    curve_plot(history, [("train_accuracy", "Training accuracy (eval mode)", "train"),
                         ("val_accuracy", "Validation accuracy", "val")],
               "Accuracy", f"{label}: accuracy", plots / f"{prefix}_accuracy_curve.png",
               best_epoch=ep, reference=(baseline["val_accuracy"],
                                         "Majority class (validation)"), model=model)
    curve_plot(history, [("train_macro_f1", "Training macro-F1 (eval mode)", "train"),
                         ("val_macro_f1", "Validation macro-F1", "val")],
               "Macro-F1", f"{label}: macro-F1 (checkpoint selection metric)",
               plots / f"{prefix}_macro_f1_curve.png", best_epoch=ep,
               reference=(baseline["val_macro_f1"], "Majority class (validation)"),
               model=model)
    confusion_plot(cm, names, plots / f"{prefix}_confusion_matrix.png",
                   f"{label}: validation confusion matrix (epoch {ep}, counts)")
    confusion_plot(row_normalize(cm), names, plots / f"{prefix}_confusion_matrix_normalized.png",
                   f"{label}: validation confusion matrix (epoch {ep}, row %)",
                   normalized=True)
    per_class_f1_plot(m["per_class"], plots / f"{prefix}_per_class_f1.png",
                      f"{label}: validation F1 per class (epoch {ep}; "
                      "95 % part-bootstrap intervals)",
                      intervals=best["bootstrap"]["per_class_f1"], reference=m["macro_f1"],
                      model=model)
