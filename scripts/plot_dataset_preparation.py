"""Stage 07 figures: split sizes / graph sizes and per-split class balance.

Called by ``prepare_dataset.py``; can be re-run alone from the saved summary (graph sizes
are then read from ``data_quality_report.csv``)::

    .venv/Scripts/python.exe scripts/plot_dataset_preparation.py
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from cad_gnn.visualization.palette import INK  # noqa: E402

SPLITS = ("train", "val", "test")
# Splits are ordered (fit / tune / held out): encoded by lightness of the ink, so the
# class palette stays reserved for operation classes.
SPLIT_COLOURS = {"train": INK, "val": "#7d7d7d", "test": "#bdbdbd"}
LABELS = {"train": "Train", "val": "Validation", "test": "Test (official)"}


def _style(ax: plt.Axes) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color("#999999")
    ax.spines["bottom"].set_color("#999999")
    ax.tick_params(colors="#444444", labelsize=9)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)


def plot_split_distribution(summary: dict, sizes: dict[str, list[int]], out: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2),
                             gridspec_kw={"width_ratios": [1, 1, 1.6]})
    for ax, key, title in ((axes[0], "parts", "CAD parts"), (axes[1], "faces", "Faces")):
        vals = [summary["splits"][s][key] for s in SPLITS]
        bars = ax.bar(range(3), vals, color=[SPLIT_COLOURS[s] for s in SPLITS], width=0.62)
        for b, v in zip(bars, vals, strict=True):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:,}", ha="center",
                    va="bottom", fontsize=9, color=INK)
        ax.set_xticks(range(3), [LABELS[s] for s in SPLITS])
        ax.set_title(title, fontsize=11, color=INK, loc="left")
        ax.set_ylim(0, max(vals) * 1.15)
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
            lambda v, _: f"{v / 1000:.0f}k" if v else "0"))
        _style(ax)
    ax = axes[2]
    for s in SPLITS:
        x = np.sort(np.asarray(sizes[s]))
        y = np.arange(1, len(x) + 1) / len(x)
        ax.step(x, y, where="post", color=SPLIT_COLOURS[s], linewidth=2,
                label=f"{LABELS[s]} (median {np.median(x):.0f})")
    ax.set_xscale("log")
    ax.set_xlabel("Faces per part (log scale)", fontsize=9, color="#444444")
    ax.set_ylabel("Cumulative share of parts", fontsize=9, color="#444444")
    ax.set_title("Graph size distribution", fontsize=11, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    _style(ax)
    ax.grid(axis="x", color="#e6e6e6", linewidth=0.8)
    fig.suptitle("Stage 07 splits: eligible parts after quality filtering "
                 "(validation = 10 % of official train, grouped by design and exact duplicates)",
                 fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_class_balance(summary: dict, out: Path) -> None:
    names = summary["class_names"]
    dist = summary["class_distribution"]
    fig, axes = plt.subplots(2, 1, figsize=(12, 7.5), sharex=True)
    x = np.arange(len(names))
    w = 0.27
    panels = (("class_percent", "Share of faces (%, log scale)", lambda s, c: c),
              ("class_parts", "Parts containing the class (%, log scale)",
               lambda s, c: 100 * c / dist[s]["parts"]))
    for ax, (key, ylabel, fn) in zip(axes, panels, strict=True):
        for k, s in enumerate(SPLITS):
            vals = [fn(s, v) for v in dist[s][key]]
            bars = ax.bar(x + (k - 1) * w, vals, width=w - 0.02, color=SPLIT_COLOURS[s],
                          label=LABELS[s])
            for b, v in zip(bars, vals, strict=True):
                ax.text(b.get_x() + b.get_width() / 2, v * 1.08,
                        f"{v:.2f}" if v < 1 else f"{v:.0f}" if v >= 10 else f"{v:.1f}",
                        ha="center", va="bottom", fontsize=6.5, color="#444444",
                        rotation=90)
        ax.set_yscale("log")
        ax.set_ylim(0.03, 300)
        ax.set_ylabel(ylabel, fontsize=9, color="#444444")
        _style(ax)
    axes[0].legend(frameon=False, fontsize=9, ncol=3, loc="upper right")
    axes[1].set_xticks(x, names, fontsize=9)
    rev = names.index("RevolveEnd") if "RevolveEnd" in names else None
    if rev is not None:
        counts = ", ".join(f"{LABELS[s].split()[0].lower()} {dist[s]['class_faces'][rev]}"
                           for s in SPLITS)
        axes[0].text(0.995, 0.80, f"RevolveEnd faces: {counts}", transform=axes[0].transAxes,
                     fontsize=8.5, color=INK, ha="right", va="top")
    fig.suptitle("Operation-class balance per split (test shown for reporting only; "
                 "never used to choose the split)", fontsize=11, color=INK, x=0.01,
                 ha="left")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def make_plots(summary: dict, sizes: dict[str, list[int]], plots: Path) -> None:
    plots.mkdir(parents=True, exist_ok=True)
    plot_split_distribution(summary, sizes, plots / "split_distribution.png")
    plot_class_balance(summary, plots / "class_balance_by_split.png")


if __name__ == "__main__":
    import argparse

    argparse.ArgumentParser(description=__doc__,
                            formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    from cad_gnn.utils.config import resolve_path

    m = resolve_path("results/metrics")
    summ = json.loads((m / "dataset_preparation_summary.json").read_text())
    sz: dict[str, list[int]] = {s: [] for s in SPLITS}
    with open(m / "data_quality_report.csv", newline="") as fh:
        for r in csv.DictReader(fh):
            if r["assigned_split"] in sz:
                sz[r["assigned_split"]].append(int(r["num_faces"]))
    make_plots(summ, sz, resolve_path("results/plots"))
