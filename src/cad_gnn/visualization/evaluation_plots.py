"""Stage 10 figures: ablation, final test comparison, subsets, confusion and latency.

The encoding stays consistent with the Stage 08/09 figures. The MLP keeps its navy hue
and the edge-aware GINE family its rust hue. Other variants are neutral grey and are
identified by their axis labels. Every figure states which data it shows (validation,
official test or unseen-design test) in its title, so colour never carries identity alone.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from cad_gnn.visualization.palette import INK  # noqa: E402
from cad_gnn.visualization.training_plots import (  # noqa: E402
    GRID,
    MODEL_COLOURS,
    MUTED,
    _style,
    confusion_plot,
)

NEUTRAL = "#8c8c8c"
ORDER = ("A", "B", "C", "D", "E", "F")


def exp_colour(key: str, selected: str | None = None) -> str:
    if key == "A":
        return MODEL_COLOURS["mlp"]
    if key == selected or (selected is None and key == "D"):
        return MODEL_COLOURS["gnn"]
    return NEUTRAL


def _dot_panel(ax: plt.Axes, rows: Sequence[tuple[str, str, Sequence[float]]],
               selected: str | None, xlabel: str, fmt: str = "{:.3f}") -> None:
    """One row per experiment: seed dots, mean marker and +/- 1 SD bar."""
    for i, (key, _label, vals) in enumerate(rows):
        y = len(rows) - 1 - i
        v = np.asarray(vals, dtype=float)
        c = exp_colour(key, selected)
        mu = float(v.mean())
        if len(v) > 1:
            sd = float(v.std(ddof=1))
            ax.plot([mu - sd, mu + sd], [y, y], color=c, linewidth=2, solid_capstyle="round")
        ax.scatter(v, np.full(len(v), y), s=22, facecolor="white", edgecolor=c,
                   linewidth=1.2, zorder=3)
        ax.scatter([mu], [y], s=60, marker="D", color=c, edgecolor="white", linewidth=1.5,
                   zorder=4)
        ax.annotate(fmt.format(mu), (mu, y), xytext=(0, 8), textcoords="offset points",
                    ha="center", fontsize=8, color=INK)
    ax.set_yticks(range(len(rows)), [f"{k}  {lab}" for k, lab, _ in rows][::-1], fontsize=9)
    ax.set_xlabel(xlabel, fontsize=9, color=MUTED)
    _style(ax)
    ax.grid(axis="y", visible=False)
    ax.set_ylim(-0.6, len(rows) - 0.3)


def ablation_plot(summary: Mapping[str, Any], records: Sequence[Mapping[str, Any]],
                  seeds: Sequence[int], out: Path) -> None:
    exps = summary["experiments"]
    keys = [k for k in ORDER if k in exps]
    sel = summary.get("selection", {}).get("selected_experiment")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    for ax, metric, xl in ((axes[0], "macro_f1", "Validation macro-F1"),
                           (axes[1], "accuracy", "Validation accuracy")):
        rows = [(k, exps[k]["label"], exps[k][f"{metric}_per_seed"]) for k in keys]
        _dot_panel(ax, rows, sel, xl)
    for k in keys:
        y = len(keys) - 1 - keys.index(k)
        e = exps[k]
        p = (f"{e['parameters_total']:,} params" if e["parameters_active"] ==
             e["parameters_total"] else
             f"{e['parameters_total']:,} params ({e['parameters_active']:,} active)")
        axes[1].annotate(p, (1.02, y), xycoords=("axes fraction", "data"), fontsize=8,
                         color=MUTED, va="center")
    fig.suptitle(f"Controlled ablation, validation split (3,008 parts, 44,317 faces): "
                 f"seeds {', '.join(map(str, seeds))}", x=0.01, ha="left", fontsize=11,
                 color=INK)
    fig.text(0.01, 0.01, "Diamond = mean; bar = +/-1 sample SD; open circles = individual "
             "seeds. Validation data only; no test data used for selection.",
             fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 0.86, 0.95))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=170)
    plt.close(fig)


def final_comparison_plot(test: Mapping[str, Any], labels: Mapping[str, str], selected: str,
                          subset: str, title: str, out: Path) -> None:
    """``test[key][metric]`` = per-seed values on one subset."""
    keys = [k for k in ORDER if k in test]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), sharey=True)
    for ax, metric, xl in ((axes[0], "accuracy", "Accuracy"),
                           (axes[1], "macro_f1", "Macro-F1 (8 classes)"),
                           (axes[2], "weighted_f1", "Weighted F1")):
        _dot_panel(ax, [(k, labels[k], test[k][metric]) for k in keys], selected, xl)
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, color=INK)
    fig.text(0.01, 0.01, f"Subset: {subset}. Diamond = mean of 3 seeds; bar = +/-1 sample SD "
             "(seed variability, not test-sampling uncertainty; see bootstrap intervals).",
             fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    fig.savefig(out, dpi=170)
    plt.close(fig)


def per_class_plot(names: Sequence[str], series: Sequence[tuple[str, str, np.ndarray]],
                   support: Sequence[int], title: str, out: Path) -> None:
    """``series``: (key, label, per-seed F1 array [S, K]) per model."""
    k = len(names)
    fig, ax = plt.subplots(figsize=(11, 5.2))
    n = len(series)
    h = 0.8 / n
    for j, (key, label, f1) in enumerate(series):
        f1 = np.asarray(f1, dtype=float)
        mu = f1.mean(0)
        sd = f1.std(0, ddof=1) if f1.shape[0] > 1 else np.zeros(k)
        y = np.arange(k)[::-1] + (n - 1) / 2 * h - j * h
        c = exp_colour(key, series[-1][0])
        ax.barh(y, mu, height=h * 0.9, color=c, label=f"{key}  {label}",
                edgecolor="white", linewidth=1.5)
        ax.errorbar(mu, y, xerr=sd, fmt="none", ecolor=INK, elinewidth=0.9, capsize=2)
        for yy, m, e in zip(y, mu, np.nan_to_num(np.asarray(sd, dtype=float)), strict=True):
            ax.annotate(f"{m:.2f}", (m + e, yy), xytext=(5, 0), textcoords="offset points",
                        va="center", fontsize=7.5, color=INK)
    ax.set_yticks(np.arange(k)[::-1], [f"{n_}  (n={s:,})" for n_, s in zip(
        names, support, strict=True)], fontsize=9)
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("F1 (mean of 3 seeds; whisker = +/-1 sample SD)", fontsize=9, color=MUTED)
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    _style(ax)
    ax.grid(axis="y", visible=False)
    ax.legend(frameon=False, fontsize=9, loc="lower center", bbox_to_anchor=(0.5, -0.22),
              ncol=n)
    fig.tight_layout()
    fig.savefig(out, dpi=170)
    plt.close(fig)


def subset_plot(values: Mapping[str, Mapping[str, Sequence[float]]],
                labels: Mapping[str, str], subsets: Sequence[tuple[str, str]],
                selected: str, out: Path, title: str) -> None:
    """Macro-F1 per experiment on several test subsets (marker = subset)."""
    keys = [k for k in ORDER if k in values]
    markers = ("o", "s", "^", "D")
    fig, ax = plt.subplots(figsize=(11, 4.8))
    for i, k in enumerate(keys):
        y = len(keys) - 1 - i
        means = [float(np.mean(values[k][s])) for s, _ in subsets]
        ax.plot([min(means), max(means)], [y, y], color=GRID, linewidth=3, zorder=1)
        c = exp_colour(k, selected)
        for j, ((_s, _), m) in enumerate(zip(subsets, means, strict=True)):
            filled = j == 0
            ax.scatter([m], [y], marker=markers[j], s=55, zorder=4 if filled else 3,
                       facecolor=c if filled else "white", edgecolor=c, linewidth=1.4)
        ax.annotate(f"{means[0]:.3f} -> {means[-1]:.3f}", (max(means), y), xytext=(10, 0),
                    textcoords="offset points", va="center", fontsize=8, color=MUTED)
    ax.set_yticks(range(len(keys)), [f"{k}  {labels[k]}" for k in keys][::-1], fontsize=9)
    ax.set_xlabel("Test macro-F1 (8 classes, mean of 3 seeds)", fontsize=9, color=MUTED)
    handles = [plt.Line2D([], [], marker=markers[j], linestyle="", markersize=7,
                          markerfacecolor=INK if j == 0 else "white", markeredgecolor=INK,
                          label=lab) for j, (_, lab) in enumerate(subsets)]
    ax.legend(handles=handles, frameon=False, fontsize=8.5, loc="lower center",
              bbox_to_anchor=(0.5, -0.32), ncol=len(subsets))
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    _style(ax)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(right=ax.get_xlim()[1] + 0.03)
    fig.tight_layout()
    fig.savefig(out, dpi=170)
    plt.close(fig)


def final_confusion(cm: np.ndarray, names: Sequence[str], title: str, out: Path) -> None:
    """Row-normalised (recall) confusion; ``cm`` holds raw counts (rows = true class)."""
    counts = np.asarray(cm, dtype=float)
    rows = counts.sum(1, keepdims=True)
    norm = np.divide(counts, rows, out=np.zeros_like(counts), where=rows > 0)
    confusion_plot(norm, names, out, title, normalized=True)


def latency_plot(rows: Sequence[tuple[str, str, float, float]], title: str, note: str,
                 out: Path) -> None:
    """``rows``: (measurement, device, median_ms, p95_ms)."""
    cats = list(dict.fromkeys(r[0] for r in rows))
    devs = ["cpu", "cuda"]
    colours = {"cpu": NEUTRAL, "cuda": MODEL_COLOURS["mlp"]}
    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    h = 0.38
    for j, d in enumerate(devs):
        for i, c in enumerate(cats):
            r = [x for x in rows if x[0] == c and x[1] == d]
            if not r:
                continue
            _, _, med, p95 = r[0]
            y = len(cats) - 1 - i + (0.5 - j) * h
            ax.barh(y, med, height=h * 0.9, color=colours[d], edgecolor="white",
                    label={"cpu": "CPU", "cuda": "GPU (CUDA)"}[d] if i == 0 else None)
            ax.plot([med, p95], [y, y], color=INK, linewidth=0.9)
            ax.plot([p95], [y], marker="|", color=INK, markersize=7)
            ax.annotate(f"{med:.3g} ms (p95 {p95:.3g})", (p95, y), xytext=(6, 0),
                        textcoords="offset points", va="center", fontsize=7.5, color=INK)
    ax.set_xscale("log")
    ax.set_yticks(range(len(cats)), cats[::-1], fontsize=9)
    ax.set_xlabel("Latency, ms (log scale; bar = median, line to p95)", fontsize=9,
                  color=MUTED)
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.set_xlim(right=ax.get_xlim()[1] * 8)
    _style(ax)
    ax.grid(axis="y", visible=False)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    fig.text(0.01, 0.01, note, fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(out, dpi=170)
    plt.close(fig)
