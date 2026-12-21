"""Stage 06 figures: verified ground-truth labels on CAD parts (PyVista, off-screen).

    results/plots/ground_truth_cad.png            4 verified train parts, faces coloured by
                                                  verified operation class
    results/plots/label_alignment_comparison.png  29833_0ed4880f_0: naive positional labels
                                                  vs verified labels (wrong faces marked)

Faces are rendered from a fine OCP tessellation of the canonical faces (same face ids as the
graph); face boundaries are drawn in a dark ink. Only verified parts are shown.

    python scripts/plot_alignment.py
"""

from __future__ import annotations

import json
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np

from cad_gnn.alignment.geometry import tessellate_faces
from cad_gnn.alignment.labels import LabelReader
from cad_gnn.alignment.store import default_alignment_path
from cad_gnn.cad.batch_validation import TOP_DIR
from cad_gnn.cad.step_reader import read_step
from cad_gnn.cad.topology import extract_topology
from cad_gnn.datasets.fusion_gallery import deterministic_sample, parse_segment_names
from cad_gnn.features.geometry import bounding_box
from cad_gnn.utils.config import load_config, resolve_path
from cad_gnn.visualization.palette import CLASS_COLOURS, INK

KNOWN = "29833_0ed4880f_0"


def load_part(z: zipfile.ZipFile, pid: str, tmp: Path):  # noqa: ANN201
    step = tmp / f"{pid}.stp"
    step.write_bytes(z.read(f"{TOP_DIR}/breps/step/{pid}.stp"))
    imp = read_step(step, with_colors=True)
    topo = extract_topology(imp.shape, pid)
    lo, hi, _ = bounding_box(imp.shape)
    length = float(np.linalg.norm(hi - lo))
    tess = tessellate_faces(imp.shape, topo.faces, topo.face_orientations, 2e-3 * length, 0.2)
    labels = np.array([int(t) for t in z.read(f"{TOP_DIR}/breps/seg/{pid}.seg").split()])
    return tess, labels, (lo, hi)


def face_polydata(tess):  # noqa: ANN001, ANN201
    import pyvista as pv

    meshes, borders = [], []
    for t in tess.faces:
        m = len(t)
        if not m:
            meshes.append(None)
            borders.append(None)
            continue
        pts = np.concatenate([t.a, t.b, t.c])
        faces = np.hstack([np.full((m, 1), 3), np.stack([np.arange(m), np.arange(m) + m,
                                                          np.arange(m) + 2 * m], 1)]).ravel()
        poly = pv.PolyData(pts, faces).clean(tolerance=1e-9)
        meshes.append(poly)
        # face boundary = triangle edges used once within the face
        edges = poly.extract_feature_edges(boundary_edges=True, feature_edges=False,
                                           manifold_edges=False, non_manifold_edges=False)
        borders.append(edges)
    return meshes, borders


def render(meshes, borders, face_classes, size=(900, 800), view=(1.0, -1.3, 0.9),  # noqa: ANN001
           marks: list[tuple[np.ndarray, str]] | None = None,
           emphasis: set[int] | None = None) -> np.ndarray:
    import pyvista as pv

    p = pv.Plotter(off_screen=True, window_size=size)
    p.set_background("white")
    for fi, (mesh, border, c) in enumerate(zip(meshes, borders, face_classes, strict=True)):
        if mesh is None:
            continue
        colour = CLASS_COLOURS[c] if c >= 0 else "#bdbdbd"
        p.add_mesh(mesh, color=colour, smooth_shading=False, ambient=0.35, diffuse=0.7,
                   specular=0.05)
        if border is not None and border.n_points:
            width = 5.0 if emphasis and fi in emphasis else 1.5
            p.add_mesh(border, color=INK, line_width=width)
    if marks:
        pts = np.array([m[0] for m in marks])
        p.add_point_labels(pts, [m[1] for m in marks], font_size=16, text_color=INK,
                           point_color=INK, point_size=10, shape_color="white",
                           shape_opacity=0.85, always_visible=True, margin=3)
    p.view_vector(view)
    p.reset_camera()
    p.camera.zoom(1.1)
    img = p.screenshot(return_img=True)
    p.close()
    return img


def legend(ax, class_names: dict[int, str], present: set[int]) -> None:  # noqa: ANN001
    from matplotlib.patches import Patch

    handles = [Patch(facecolor=CLASS_COLOURS[i], edgecolor=INK, linewidth=0.6,
                     label=f"{i} {class_names[i]}") for i in sorted(class_names)
               if i in present]
    ax.legend(handles=handles, loc="lower center", ncol=min(4, len(handles)), frameon=False,
              fontsize=10, bbox_to_anchor=(0.5, -0.02))


def main() -> int:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pyvista as pv

    pv.OFF_SCREEN = True
    cfg = load_config()
    raw = resolve_path(cfg["dataset"]["raw_dir"])
    store = default_alignment_path(resolve_path(cfg["dataset"]["processed_dir"]))
    reader = LabelReader(store)
    plots = resolve_path("results/plots")
    metrics = resolve_path("results/metrics")
    import pandas as pd

    val = pd.read_csv(metrics / "alignment_validation.csv")
    z = zipfile.ZipFile(raw / "downloads" / f"{TOP_DIR}.zip")
    class_names = parse_segment_names(z.read(f"{TOP_DIR}/segment_names.json").decode())
    tmp = Path(tempfile.mkdtemp(prefix="cad_gnn_plot_"))
    chosen: dict[str, object] = {}

    # ---- ground truth gallery: seeded verified train parts with varied classes
    cand = val[(val["status"].str.startswith("verified")) & (val["split"] == "train")
               & val["ocp_faces"].between(12, 45)]
    picks: list[str] = []
    seen_classes: set[int] = set()
    for pid in deterministic_sample(sorted(cand["part_id"]), len(cand), int(
            cfg["project"]["seed"])):
        lab = reader.get(pid)
        cls = set(lab.y.tolist())
        if len(cls) < 4:
            continue
        tess, _, (lo, hi) = load_part(z, pid, tmp)
        ext = np.sort(hi - lo)
        if ext[0] <= 0 or ext[2] / ext[0] > 2.5:
            continue
        area = np.array([t.areas.sum() for t in tess.faces])
        share = np.bincount(lab.y, weights=area, minlength=len(class_names)) / area.sum()
        if min(share[c] for c in cls) < 0.03 or (picks and not (cls - seen_classes)):
            continue  # every class shown must be visible; each panel adds a class
        picks.append(pid)
        seen_classes |= cls
        if len(picks) == 4:
            break
    fig, axes = plt.subplots(2, 2, figsize=(12, 10.5))
    present: set[int] = set()
    for ax, pid in zip(axes.ravel(), picks, strict=False):
        tess, _, _ = load_part(z, pid, tmp)
        lab = reader.get(pid)
        meshes, borders = face_polydata(tess)
        ax.imshow(render(meshes, borders, lab.y))
        counts = np.bincount(lab.y, minlength=len(class_names))
        present |= set(np.flatnonzero(counts).tolist())
        ax.set_title(f"{pid}  ({len(lab.y)} faces, {reader.statuses()[pid]})", fontsize=10)
        ax.axis("off")
    for ax in axes.ravel()[len(picks):]:
        ax.axis("off")
    fig.suptitle("Verified ground-truth operation labels (faces coloured by class)",
                 fontsize=14)
    legend(axes[1, 0], class_names, present)
    fig.legend(handles=axes[1, 0].get_legend().legend_handles, loc="lower center",
               ncol=4, frameon=False, fontsize=11)
    axes[1, 0].get_legend().remove()
    fig.tight_layout(rect=(0, 0.06, 1, 0.97))
    fig.savefig(plots / "ground_truth_cad.png", dpi=130)
    plt.close(fig)
    chosen["ground_truth_cad"] = picks

    # ---- known problematic part: naive positional vs verified
    lab = reader.get(KNOWN)
    tess, labels, _ = load_part(z, KNOWN, tmp)
    n = len(lab.y)
    naive = labels[np.arange(n)]
    wrong = np.flatnonzero(naive != lab.y)
    meshes, borders = face_polydata(tess)
    marks = []
    for i in wrong:
        t = tess.faces[i]
        a = t.areas
        marks.append(((t.centroids * a[:, None]).sum(0) / a.sum(), "wrong"))
    views = [(1.0, -1.3, 0.9), (-1.0, 1.3, -0.6)]
    fig, axes = plt.subplots(2, 2, figsize=(12, 10.5))
    for r, view in enumerate(views):
        axes[r, 0].imshow(render(meshes, borders, naive, view=view, marks=marks,
                                 emphasis=set(wrong.tolist())))
        axes[r, 1].imshow(render(meshes, borders, lab.y, view=view))
        for ax in axes[r]:
            ax.axis("off")
    axes[0, 0].set_title(f"Naive positional labels: label line i -> OCP face i\n"
                         f"{len(wrong)} of {n} faces wrong (heavy outline)", fontsize=11)
    axes[0, 1].set_title("Verified labels: colour code + reference-mesh geometry\n"
                         f"{int((lab.fusion_face_id != np.arange(n)).sum())} of {n} face "
                         "indices remapped", fontsize=11)
    legend(axes[1, 0], class_names, set(lab.y.tolist()) | set(naive.tolist()))
    fig.legend(handles=axes[1, 0].get_legend().legend_handles, loc="lower center",
               ncol=4, frameon=False, fontsize=11)
    axes[1, 0].get_legend().remove()
    fig.suptitle(f"{KNOWN}: OCP enumerates the shells in a different order than Fusion",
                 fontsize=13)
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    fig.savefig(plots / "label_alignment_comparison.png", dpi=130)
    plt.close(fig)
    chosen["label_alignment_comparison"] = {
        "part_id": KNOWN, "wrong_naive_faces": wrong.tolist(),
        "fusion_face_id": lab.fusion_face_id.tolist(), "verified_labels": lab.y.tolist(),
        "naive_labels": naive.tolist()}
    (metrics / "alignment_plot_examples.json").write_text(json.dumps(chosen, indent=1))
    print(json.dumps(chosen, indent=1))
    return 0


if __name__ == "__main__":
    import argparse

    argparse.ArgumentParser(description=__doc__,
                            formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    sys.exit(main())
