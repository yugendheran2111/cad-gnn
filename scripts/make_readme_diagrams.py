"""Draw the README diagrams (pipeline, model architecture, training pipeline) as SVG + PNG.

Every number and layer comes from the implementation or the recorded results:
- model blocks: ``cad_gnn.models.gine`` (encoder Linear+ReLU; GINEBlock = GINEConv ->
  residual add -> LayerNorm -> ReLU -> Dropout; head Linear-ReLU-Dropout-Linear);
- feature dimensions and class names: ``results/evaluation/deployment_manifest.json``;
- parameter count: counted from an instantiated model;
- dataset, split and evaluation figures: ``docs/dataset_preparation.md``,
  ``results/evaluation/test_summary.csv`` and ``docs/final_evaluation.md``.

Layout is fixed (no auto-placement), text is drawn as paths, so reruns are identical.

    python scripts/make_readme_diagrams.py [--out-dir assets/readme]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

NAVY = "#0B1120"
BOX = "#14203A"
BOX_EDGE = "#2E4268"
TEXT = "#E2E8F0"
MUTED = "#94A3B8"
ACCENT = "#38BDF8"
GREEN = "#4ADE80"
AMBER = "#FBBF24"
plt.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "path",
                     "svg.hashsalt": "cad-gnn"})


def _canvas(w: float, h: float):
    fig = plt.figure(figsize=(w / 100, h / 100), dpi=100, facecolor=NAVY)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)
    ax.axis("off")
    ax.set_facecolor(NAVY)
    return fig, ax


def box(ax, x, y, w, h, title, lines=(), *, edge=BOX_EDGE, fill=BOX, title_colour=TEXT,
        size=15, line_size=11.5, step=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=12",
                                fc=fill, ec=edge, lw=1.6))
    ty = y + 30
    if step is not None:
        ax.add_patch(FancyBboxPatch((x + 14, y + 14), 30, 30,
                                    boxstyle="round,pad=0,rounding_size=15",
                                    fc=ACCENT, ec="none"))
        ax.text(x + 29, y + 29.5, str(step), color=NAVY, fontsize=12, weight="bold",
                ha="center", va="center")
        ax.text(x + 54, ty, title, color=title_colour, fontsize=size, weight="bold",
                va="center")
    else:
        ax.text(x + w / 2, ty, title, color=title_colour, fontsize=size, weight="bold",
                ha="center", va="center")
    for i, s in enumerate(lines):
        ax.text(x + (18 if step is not None else w / 2), y + 62 + i * 22, s, color=MUTED,
                fontsize=line_size, ha="left" if step is not None else "center",
                va="center")


def arrow(ax, p0, p1, colour=ACCENT, lw=2.2, rad=0.0, style="-|>"):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=18, color=colour,
                                 lw=lw, connectionstyle=f"arc3,rad={rad}",
                                 shrinkA=2, shrinkB=2))


def save(fig, out_dir: Path, name: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{name}.svg", facecolor=NAVY, metadata={"Date": None})
    fig.savefig(out_dir / f"{name}.png", facecolor=NAVY, dpi=100)
    plt.close(fig)


def load_facts() -> dict:
    import torch  # noqa: F401  (model construction)

    from cad_gnn.models.gine import FaceGINE, GINEConfig

    m = json.loads((ROOT / "results/evaluation/deployment_manifest.json")
                   .read_text(encoding="utf-8"))
    cfg = GINEConfig.from_dict(m["architecture"]) if isinstance(m.get("architecture"), dict) \
        else None
    if cfg is None:
        raise SystemExit("deployment manifest has no architecture block")
    model = FaceGINE(cfg)
    names = m["class_mapping"]
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names, key=lambda k: int(k))] \
            if all(str(k).isdigit() for k in names) else list(names)
    return {"node": len(m["node_feature_names"]), "edge": len(m["edge_feature_names"]),
            "hidden": cfg.hidden_dim, "layers": cfg.num_layers, "dropout": cfg.dropout,
            "classes": len(names), "class_names": names,
            "params": sum(p.numel() for p in model.parameters())}


# --------------------------------------------------------------------------- pipeline
def pipeline(f: dict, out: Path) -> None:
    W, H = 1600, 560
    fig, ax = _canvas(W, H)
    ax.text(60, 52, "Inference pipeline: STEP file to per-face operation labels", color=TEXT,
            fontsize=20, weight="bold", va="center")
    ax.text(60, 86, "The same code path serves the viewer, the command-line scripts and the "
            "built-in examples", color=MUTED, fontsize=12.5, va="center")
    bw, bh, gap = 330, 150, 60
    xs = [60 + i * (bw + gap) for i in range(4)]
    row1 = [
        ("STEP file", ["ISO 10303 B-Rep solid", "(.step / .stp)"]),
        ("OpenCascade (OCP)", ["STEP import, solid checks,", "face tessellation for display"]),
        ("B-Rep topology", ["faces, CAD edges, incidence;", "shared edges = adjacency"]),
        ("Feature extraction", [f"{f['node']} face features: surface type,",
                                "area, curvature, centroid, normal;",
                                f"{f['edge']} edge features: curve type,",
                                "dihedral angle, convexity, length"]),
    ]
    row2 = [
        ("PyG graph", ["node = face; 2 directed edges", "per shared CAD edge"]),
        ("Edge-aware GINEConv", [f"{f['layers']} message-passing layers,",
                                 f"{f['params']:,} parameters"]),
        ("Per-face classification", [f"softmax over {f['classes']} operation classes",
                                     "(scores are not calibrated)"]),
        ("Viewer and queries", ["PyVista + Qt viewer, rule-based", "queries, CSV / JSON export"]),
    ]
    y1, y2 = 140, 370
    for i, (x, (t, lines)) in enumerate(zip(xs, row1, strict=True)):
        box(ax, x, y1, bw, bh, t, lines, step=i + 1)
    for i, (x, (t, lines)) in enumerate(zip(xs, row2, strict=True)):
        box(ax, x, y2, bw, bh, t, lines, step=i + 5)
    for i in range(3):
        arrow(ax, (xs[i] + bw, y1 + bh / 2), (xs[i + 1], y1 + bh / 2))
        arrow(ax, (xs[i] + bw, y2 + bh / 2), (xs[i + 1], y2 + bh / 2))
    # Row 1 end -> row 2 start (elbow).
    xr, xl, ym = xs[3] + bw / 2, xs[0] + bw / 2, (y1 + bh + y2) / 2
    ax.plot([xr, xr, xl, xl], [y1 + bh + 2, ym, ym, ym], color=ACCENT, lw=2.2,
            solid_capstyle="round")
    arrow(ax, (xl, ym), (xl, y2))
    ax.text((xr + xl) / 2, ym - 13, "features normalised with training-split statistics",
            color=MUTED, fontsize=11, ha="center", va="center",
            bbox={"fc": NAVY, "ec": "none", "pad": 3})
    save(fig, out, "pipeline")


# ----------------------------------------------------------------------- architecture
def architecture(f: dict, out: Path) -> None:
    W, H = 1600, 900
    fig, ax = _canvas(W, H)
    hd, d = f["hidden"], f["dropout"]
    ax.text(60, 52, f"Model: edge-aware GINEConv  ({f['params']:,} trainable parameters)",
            color=TEXT, fontsize=20, weight="bold", va="center")
    ax.text(60, 86, "Per-face node classification on the B-Rep face-adjacency graph "
            "(cad_gnn.models.gine.FaceGINE)", color=MUTED, fontsize=12.5, va="center")
    # Top row: data flow.
    y, bh = 150, 140
    specs = [
        (60, 230, "Face features x", [f"[N faces, {f['node']}]", "train-split normalised"]),
        (350, 250, "Encoder", [f"Linear {f['node']} → {hd}", "ReLU"]),
        (660, 300, f"GINEConv block × {f['layers']}", [f"hidden width {hd}",
                                                       "see detail below"]),
        (1020, 250, "Head", [f"Linear {hd} → {hd}, ReLU,", f"Dropout {d}, Linear {hd} → "
                             f"{f['classes']}"]),
        (1330, 210, "Per-face logits", [f"[N faces, {f['classes']}]", "softmax → class"]),
    ]
    for x, w, t, lines in specs:
        hi = t.startswith("GINEConv")
        box(ax, x, y, w, bh, t, lines, edge=ACCENT if hi else BOX_EDGE,
            title_colour=ACCENT if hi else TEXT)
    for (x0, w0, *_), (x1, *_rest) in zip(specs, specs[1:], strict=False):
        arrow(ax, (x0 + w0, y + bh / 2), (x1, y + bh / 2))
    # Edge input feeding the blocks.
    box(ax, 660, 330, 300, 80, "Edge attributes e", [f"[2 × shared edges, {f['edge']}]"],
        size=14)
    arrow(ax, (810, 330), (810, y + bh), colour=GREEN)
    ax.text(826, 312, "every block", color=GREEN, fontsize=11, va="center")
    # Block detail.
    top = 460
    ax.add_patch(FancyBboxPatch((60, top), W - 120, 400, boxstyle="round,pad=0,"
                                "rounding_size=14", fc="#0F1A30", ec=ACCENT, lw=1.4,
                                ls=(0, (5, 4))))
    ax.text(84, top + 32, "One GINEConv block (GINEBlock), repeated "
            f"{f['layers']} times with separate weights", color=ACCENT, fontsize=15,
            weight="bold", va="center")
    by, bbh = top + 150, 120
    blocks = [
        (90, 190, f"h  [N, {hd}]", ["node state in"]),
        (340, 380, "GINEConv (PyTorch Geometric)", [
            f"m_j = ReLU(h_j + Linear{f['edge']}→{hd}(e_ji))",
            "MLP((1 + ε)·h_i + Σ_j m_j)", f"MLP: Linear-ReLU-Linear ({hd}), ε learned"]),
        (780, 150, "h + m", ["residual add"]),
        (990, 160, "LayerNorm", [f"width {hd}"]),
        (1210, 110, "ReLU", []),
        (1380, 130, "Dropout", [f"p = {d}"]),
    ]
    for x, w, t, lines in blocks:
        hh = bbh + (40 if len(lines) > 2 else 0)
        yy = by - (20 if len(lines) > 2 else 0)
        box(ax, x, yy, w, hh, t, lines, size=14, line_size=11.5)
    for (x0, w0, *_), (x1, *_rest) in zip(blocks, blocks[1:], strict=False):
        arrow(ax, (x0 + w0, by + bbh / 2), (x1, by + bbh / 2))
    # Residual skip from h to the add.
    xa, xb, yt = 90 + 95, 780 + 75, by - 52
    ax.plot([xa, xa, xb], [by, yt, yt], color=AMBER, lw=2.0)
    arrow(ax, (xb, yt), (xb, by), colour=AMBER, lw=2.0)
    ax.text((xa + xb) / 2, yt - 14, "skip connection", color=AMBER, fontsize=11.5,
            ha="center", va="center")
    # Edge input into the conv.
    arrow(ax, (530, by + bbh + 82), (530, by + bbh + 20), colour=GREEN)
    ax.text(530, by + bbh + 98, f"edge attributes e  [·, {f['edge']}]", color=GREEN,
            fontsize=11.5, ha="center", va="center")
    ax.text(1440, by + bbh + 60, "→ h' to the next block", color=MUTED, fontsize=11.5,
            ha="center", va="center")
    ax.text(84, top + 64, "h' = Dropout(ReLU(LayerNorm(h + GINEConv(h, edge_index, e))))",
            color=MUTED, fontsize=12.5, va="center")
    save(fig, out, "model_architecture")


# -------------------------------------------------------------------- training pipeline
def training(f: dict, out: Path) -> None:
    W, H = 1600, 760
    fig, ax = _canvas(W, H)
    ax.text(60, 52, "Data, training and evaluation protocol", color=TEXT, fontsize=20,
            weight="bold", va="center")
    ax.text(60, 86, "Splits and preprocessing were frozen before training; selection used "
            "validation only; the test split was evaluated only after selection", color=MUTED,
            fontsize=12.5, va="center")
    bw, bh = 450, 160
    xs = [60, 575, 1090]
    y1, y2 = 140, 380
    row1 = [
        ("Fusion 360 Gallery dataset",
         ["Segmentation s2.0.1: 35,680 parts,", "8 classes; labels per B-Rep face in",
          "Fusion order; STEP + reference meshes"]),
        ("Label alignment", ["Fusion face labels matched to the", "imported STEP faces by "
                             "verified geometry", "(face order is never assumed)"]),
        ("Quality filtering", ["260 parts excluded with reasons", "35,420 eligible parts, "
                               "519,469 faces"]),
    ]
    row2 = [
        ("Frozen splits", ["train 27,085 · validation 3,008 parts", "official test 5,327 "
                           "(kept as published)", "train/val grouped by design"]),
        ("Training experiments", ["6 configurations (MLP, GIN, GINE", "variants) × 3 "
                                  "fixed seeds = 18 runs", "class-weighted cross-entropy"]),
        ("Validation-based selection", ["highest mean validation Macro-F1", "→ edge-aware "
                                        "GINE (D), seed 42", "checkpoint + plan hashed"]),
    ]
    for i, (x, (t, lines)) in enumerate(zip(xs, row1, strict=True)):
        box(ax, x, y1, bw, bh, t, lines, step=i + 1)
    for i, (x, (t, lines)) in enumerate(zip(xs, row2, strict=True)):
        box(ax, x, y2, bw, bh, t, lines, step=i + 4)
    for i in range(2):
        arrow(ax, (xs[i] + bw, y1 + bh / 2), (xs[i + 1], y1 + bh / 2))
        arrow(ax, (xs[i] + bw, y2 + bh / 2), (xs[i + 1], y2 + bh / 2))
    xr, xl, ym = xs[2] + bw / 2, xs[0] + bw / 2, (y1 + bh + y2) / 2
    ax.plot([xr, xr, xl, xl], [y1 + bh + 2, ym, ym, ym], color=ACCENT, lw=2.2)
    arrow(ax, (xl, ym), (xl, y2))
    # Evaluation: two branches.
    ye, ew = 610, 700
    box(ax, 60, ye, ew, 120, "Official test evaluation",
        ["5,327 parts, 76,188 faces; shares source designs with train/val",
         "D: Macro-F1 0.735 ± 0.002, accuracy 0.816 ± 0.004 (3 seeds)"],
        edge=GREEN, title_colour=GREEN, step=7)
    box(ax, 840, ye, ew, 120, "Unseen-design evaluation",
        ["596 test parts with no design or exact-geometry match in train/val",
         "D: Macro-F1 0.719 ± 0.022, accuracy 0.780 (3 seeds)"],
        edge=GREEN, title_colour=GREEN, step=8)
    xs6 = xs[2] + bw / 2
    ax.plot([xs6, xs6], [y2 + bh + 2, ye - 30], color=GREEN, lw=2.2)
    ax.plot([60 + ew / 2, xs6], [ye - 30, ye - 30], color=GREEN, lw=2.2)
    arrow(ax, (60 + ew / 2, ye - 30), (60 + ew / 2, ye), colour=GREEN)
    arrow(ax, (840 + ew / 2, ye - 30), (840 + ew / 2, ye), colour=GREEN)
    save(fig, out, "training_pipeline")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default=str(ROOT / "assets" / "readme"))
    args = ap.parse_args()
    facts = load_facts()
    print({k: v for k, v in facts.items() if k != "class_names"})
    out = Path(args.out_dir)
    pipeline(facts, out)
    architecture(facts, out)
    training(facts, out)
    print(f"wrote pipeline, model_architecture, training_pipeline (.svg/.png) to {out}")


if __name__ == "__main__":
    main()
