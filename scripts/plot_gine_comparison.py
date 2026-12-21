"""Ground truth vs MLP vs GINE on validation CAD parts (PyVista off-screen rendering).

Selection (deterministic, validation parts with 12-40 faces and >= 3 true classes):

* improvement case: largest (GINE correct - MLP correct) faces; ties -> fewer GINE
  errors, then part id;
* failure case: largest (MLP correct - GINE correct) if any part has GINE worse than the
  MLP, otherwise the lowest GINE accuracy.

Uses verified labels and the saved validation predictions
(``results/gine/validation_predictions.npz``); never touches the test split. Faces a model
gets wrong are drawn with a heavy outline. Usage::

    .venv/Scripts/python.exe scripts/plot_gine_comparison.py
"""

from __future__ import annotations

import json
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from cad_gnn.cad.batch_validation import TOP_DIR  # noqa: E402
from cad_gnn.datasets.fusion_gallery import parse_segment_names  # noqa: E402
from cad_gnn.utils.config import load_config, resolve_path  # noqa: E402
from cad_gnn.visualization.palette import CLASS_COLOURS, INK  # noqa: E402
from plot_alignment import face_polydata, load_part, render  # noqa: E402


def select(d: dict) -> list[tuple[str, str]]:
    pi, y, mlp, gine = d["part_index"], d["y"], d["mlp"], d["gine"]
    part_ids = d["part_ids"]
    n = len(part_ids)
    size = np.bincount(pi, minlength=n)
    ncls = np.array([len(np.unique(y[pi == i])) for i in range(n)])
    mc = np.bincount(pi, weights=(mlp == y), minlength=n)
    gc = np.bincount(pi, weights=(gine == y), minlength=n)
    ok = (size >= 12) & (size <= 40) & (ncls >= 3)
    cand = np.flatnonzero(ok)
    imp = min(cand, key=lambda i: (-(gc[i] - mc[i]), size[i] - gc[i], part_ids[i]))
    worse = cand[(mc[cand] - gc[cand]) > 0]
    if len(worse):
        fail = min(worse, key=lambda i: (-(mc[i] - gc[i]), part_ids[i]))
        kind = "failure: GINE worse than MLP"
    else:
        fail = min(cand, key=lambda i: (gc[i] / size[i], part_ids[i]))
        kind = "failure: lowest GINE accuracy"
    return [(str(part_ids[imp]), "improvement: GINE corrects MLP errors"),
            (str(part_ids[fail]), kind)]


def main() -> int:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    cfg = load_config()
    raw = resolve_path(cfg["dataset"]["raw_dir"])
    d = dict(np.load(resolve_path("results/gine/validation_predictions.npz")))
    d["part_ids"] = [str(p) for p in d["part_ids"]]
    cases = select(d)
    zpath = raw / "downloads" / "s2.0.1.zip"
    with zipfile.ZipFile(zpath) as z:
        names = parse_segment_names(z.read(f"{TOP_DIR}/segment_names.json").decode())
        rows = []
        with tempfile.TemporaryDirectory() as tmp:
            for pid, kind in cases:
                i = d["part_ids"].index(pid)
                sel = d["part_index"] == i
                order = np.argsort(d["face_id"][sel])
                y, mlp, gine = (d[k][sel][order] for k in ("y", "mlp", "gine"))
                tess, _, _ = load_part(z, pid, Path(tmp))
                if len(tess.faces) != len(y):
                    raise RuntimeError(f"{pid}: {len(tess.faces)} faces vs {len(y)} labels")
                meshes, borders = face_polydata(tess)
                imgs = [render(meshes, borders, y, size=(1100, 1000)),
                        render(meshes, borders, mlp, size=(1100, 1000),
                               emphasis=set(np.flatnonzero(mlp != y).tolist())),
                        render(meshes, borders, gine, size=(1100, 1000),
                               emphasis=set(np.flatnonzero(gine != y).tolist()))]
                rows.append((pid, kind, imgs, y, mlp, gine))
    fig, axes = plt.subplots(len(rows), 3, figsize=(16.5, 5.6 * len(rows) + 1.2))
    titles = ("Ground truth (verified)", "Face-only MLP", "Edge-aware GINE")
    present: set[int] = set()
    for r, (pid, kind, imgs, y, mlp, gine) in enumerate(rows):
        present |= set(y.tolist()) | set(mlp.tolist()) | set(gine.tolist())
        n = len(y)
        sub = ("", f"{int((mlp == y).sum())}/{n} faces correct",
               f"{int((gine == y).sum())}/{n} faces correct")
        for c in range(3):
            ax = axes[r, c]
            ax.imshow(imgs[c])
            ax.set_axis_off()
            ax.set_title(f"{titles[c]}\n{sub[c]}" if sub[c] else titles[c], fontsize=13,
                         color=INK)
        axes[r, 0].text(-0.02, 0.5, f"{pid}\n{kind}", transform=axes[r, 0].transAxes,
                        rotation=90, ha="right", va="center", fontsize=11, color=INK)
    handles = [Patch(facecolor=CLASS_COLOURS[i], edgecolor=INK, linewidth=0.6,
                     label=names[i]) for i in sorted(names) if i in present]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False,
               fontsize=11)
    fig.suptitle("Validation parts: ground truth vs predictions (heavy outline = wrong face; "
                 "same geometry, camera and class colours in every panel)", fontsize=13,
                 color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0.02, 0.05, 1, 0.97))
    out = resolve_path("results/plots/gine_prediction_comparison.png")
    fig.savefig(out, dpi=200)
    plt.close(fig)
    (resolve_path("results/gine") / "prediction_comparison_examples.json").write_text(
        json.dumps([{"part_id": pid, "case": kind, "faces": int(len(y)),
                     "mlp_correct": int((mlp == y).sum()),
                     "gine_correct": int((gine == y).sum())}
                    for pid, kind, _, y, mlp, gine in rows], indent=1))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    import argparse

    argparse.ArgumentParser(description=__doc__,
                            formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    raise SystemExit(main())
