"""Training-curve, confusion-matrix and per-class figures shared by MLP and GNN stages.

Encoding (fixed for later model comparisons):

* model -> hue (:data:`MODEL_COLOURS`, reserved: never used for classes);
* split -> line style (validation solid, training dashed);
* operation class -> the fixed class palette (per-class bars only).
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from cad_gnn.visualization.palette import CLASS_COLOURS, INK  # noqa: E402

MODEL_COLOURS = {"mlp": "#3d5a80", "gnn": "#b5482a", "majority": "#9e9e9e"}
GRID = "#e6e6e6"
MUTED = "#555555"


def _style(ax: plt.Axes) -> None:
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#999999")
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def curve_plot(history: Sequence[dict], series: Sequence[tuple[str, str, str]],
               ylabel: str, title: str, out: Path, model: str = "mlp",
               best_epoch: int | None = None,
               reference: tuple[float, str] | None = None) -> None:
    """``series``: (history key, label, 'train'|'val')."""
    colour = MODEL_COLOURS[model]
    ep = [h["epoch"] for h in history]
    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    for key, label, split in series:
        y = [h[key] for h in history]
        ax.plot(ep, y, color=colour, linewidth=2,
                linestyle="-" if split == "val" else (0, (5, 3)),
                alpha=1.0 if split == "val" else 0.75, label=label)
    if reference is not None:
        ax.axhline(reference[0], color=MODEL_COLOURS["majority"], linewidth=1.5,
                   linestyle=(0, (1, 2)), label=reference[1])
    if best_epoch is not None:
        ax.axvline(best_epoch, color=INK, linewidth=0.8, alpha=0.5)
        ax.text(best_epoch, ax.get_ylim()[1], f" best epoch {best_epoch}", fontsize=8,
                color=INK, va="top", ha="left")
    ax.set_xlabel("Epoch", fontsize=9, color=MUTED)
    ax.set_ylabel(ylabel, fontsize=9, color=MUTED)
    ax.set_title(title, fontsize=11, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=8.5, loc="best")
    _style(ax)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def confusion_plot(cm: np.ndarray, names: Sequence[str], out: Path, title: str,
                   normalized: bool = False) -> None:
    k = len(names)
    fig, ax = plt.subplots(figsize=(8.2, 7.0))
    vals = cm.astype(float)
    shown = vals if normalized else np.log10(vals + 1)
    im = ax.imshow(shown, cmap="Blues", vmin=0, vmax=1 if normalized else shown.max())
    for i in range(k):
        for j in range(k):
            v = vals[i, j]
            txt = f"{100 * v:.1f}" if normalized else f"{int(v):,}"
            dark = shown[i, j] > (0.55 if normalized else 0.6 * shown.max())
            ax.text(j, i, txt, ha="center", va="center", fontsize=7.5,
                    color="white" if dark else INK)
    ax.set_xticks(range(k), names, rotation=35, ha="right", fontsize=8.5)
    ax.set_yticks(range(k), names, fontsize=8.5)
    ax.set_xlabel("Predicted class", fontsize=9, color=MUTED)
    ax.set_ylabel("True class", fontsize=9, color=MUTED)
    ax.set_title(title, fontsize=11, color=INK, loc="left")
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("Row % (recall)" if normalized else "log10(count + 1)", fontsize=8,
                 color=MUTED)
    cb.ax.tick_params(labelsize=8)
    if normalized:
        cb.set_ticks([0, 0.25, 0.5, 0.75, 1.0], labels=["0", "25", "50", "75", "100"])
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def per_class_f1_plot(per_class: Sequence[dict], out: Path, title: str,
                      intervals: dict[str, list[float]] | None = None,
                      reference: float | None = None, model: str = "mlp") -> None:
    names = [c["class_name"] for c in per_class]
    f1 = np.array([c["f1"] for c in per_class])
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    x = np.arange(len(names))
    ax.bar(x, f1, color=[CLASS_COLOURS[c["class_id"]] for c in per_class], width=0.66,
           edgecolor=INK, linewidth=0.6)
    if intervals:
        lo = np.array([intervals[n][0] for n in names])
        hi = np.array([intervals[n][1] for n in names])
        ax.errorbar(x, f1, yerr=[f1 - lo, hi - f1], fmt="none", ecolor=INK,
                    elinewidth=1, capsize=3)
    for i, c in enumerate(per_class):
        top = intervals[names[i]][1] if intervals else f1[i]
        extra = "\nnever predicted" if c.get("predicted", 1) == 0 else ""
        ax.text(i, top + 0.02, f"{f1[i]:.3f}\nn={c['support']:,}{extra}", ha="center",
                va="bottom", fontsize=7.5, color=INK)
    if reference is not None:
        ax.axhline(reference, color=MODEL_COLOURS[model], linewidth=1.2,
                   linestyle=(0, (4, 2)))
        ax.text(len(names) - 0.5, reference + 0.01, f"macro-F1 {reference:.3f}",
                ha="right", va="bottom", fontsize=8, color=MODEL_COLOURS[model])
    ax.set_xticks(x, names, fontsize=9)
    ax.set_ylim(0, 1.18)
    ax.set_ylabel("Validation F1", fontsize=9, color=MUTED)
    ax.set_title(title, fontsize=11, color=INK, loc="left")
    _style(ax)
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def comparison_plots(cmp: dict, names: Sequence[str], plots: Path) -> None:
    """MLP vs GINE on identical validation faces: overall metrics and per-class F1."""
    pb = cmp["paired_bootstrap"]
    models = (("mlp", "Face-only MLP"), ("gine", "Edge-aware GINE"))
    colours = {"mlp": MODEL_COLOURS["mlp"], "gine": MODEL_COLOURS["gnn"]}
    # overall ------------------------------------------------------------------------
    keys = (("accuracy", "Accuracy", "accuracy_diff"), ("macro_f1", "Macro-F1",
                                                        "macro_f1_diff"),
            ("weighted_f1", "Weighted F1", "weighted_f1_diff"))
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    x = np.arange(len(keys))
    w = 0.36
    for k, (m, label) in enumerate(models):
        vals = [cmp[m][key] for key, _, _ in keys]
        bars = ax.bar(x + (k - 0.5) * w, vals, width=w - 0.03, color=colours[m], label=label)
        for b, v in zip(bars, vals, strict=True):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.3f}", ha="center",
                    va="bottom", fontsize=8.5, color=INK)
    for i, (key, _, ci_key) in enumerate(keys):
        d = cmp["gine"][key] - cmp["mlp"][key]
        lo, hi = pb[ci_key]
        top = max(cmp["gine"][key], cmp["mlp"][key])
        ax.text(i, top + 0.075, f"Δ {d:+.3f}\n95 % CI [{lo:+.3f}, {hi:+.3f}]", ha="center",
                va="bottom", fontsize=8, color=MUTED)
    ax.set_xticks(x, [lab for _, lab, _ in keys], fontsize=9.5)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Validation score", fontsize=9, color=MUTED)
    ax.set_title(f"Validation: MLP vs GINE on the same {cmp['faces']:,} faces "
                 "(paired part bootstrap)", fontsize=11, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=9, loc="upper center", ncol=2,
              bbox_to_anchor=(0.5, -0.08))
    _style(ax)
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(plots / "mlp_vs_gine_validation.png", dpi=200)
    plt.close(fig)
    # per class ------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(11, 5.0))
    x = np.arange(len(names))
    for k, (m, label) in enumerate(models):
        vals = [cmp[m]["per_class_f1"][n] for n in names]
        ax.bar(x + (k - 0.5) * w, vals, width=w - 0.03, color=colours[m], label=label)
    for i, n in enumerate(names):
        d = cmp["gine"]["per_class_f1"][n] - cmp["mlp"]["per_class_f1"][n]
        lo, hi = pb["per_class_f1_diff"][n]
        top = max(cmp["gine"]["per_class_f1"][n], cmp["mlp"]["per_class_f1"][n])
        ax.text(i, top + 0.02, f"{d:+.3f}\n[{lo:+.2f}, {hi:+.2f}]", ha="center",
                va="bottom", fontsize=7.5, color=INK)
    ax.set_xticks(x, names, fontsize=9)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Validation F1", fontsize=9, color=MUTED)
    ax.set_title("Validation F1 per class: GINE − MLP difference with paired 95 % "
                 "part-bootstrap interval", fontsize=11, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=9, loc="upper right", ncol=2)
    _style(ax)
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(plots / "mlp_vs_gine_per_class.png", dpi=200)
    plt.close(fig)
