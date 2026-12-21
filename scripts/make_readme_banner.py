"""Render the README banner from the Custom Mounting Bracket (deterministic, off-screen).

Three clean viewport renders of the same part with one shared isometric camera:

1. the original STEP geometry (silver),
2. its B-Rep face-adjacency graph (structure only: neutral node colour),
3. the per-face operation predictions of the deployed GINEConv model.

The geometry and predictions come from the real inference pipeline
(``process_step`` -> ``run_predictions``) and the real viewer scene code; nothing is drawn
by hand. The bracket has no verified ground-truth labels, so panel 3 shows predictions only.
Composition is done with Pillow on a fixed canvas, so reruns give the same layout.

    python scripts/make_readme_banner.py [--out assets/readme/project_banner.png]
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore", category=FutureWarning)

W, H = 2400, 900
NAVY = "#0B1120"
PANEL = "#111A2E"
PANEL_EDGE = "#24324F"
TEXT = "#E2E8F0"
MUTED = "#94A3B8"
ACCENT = "#38BDF8"
NODE_NEUTRAL = "#A5B4CB"
PANEL_W, PANEL_H = 700, 590
PANEL_Y = 235
SS = 2  # supersampling factor for the 3-D renders


def _font(bold: bool, size: int):
    from PIL import ImageFont

    candidates = (["segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"] if bold
                  else ["segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"])
    for name in candidates:
        for base in (Path("C:/Windows/Fonts"), None):
            try:
                return ImageFont.truetype(str(base / name) if base else name, size)
            except OSError:
                continue
    import matplotlib

    return ImageFont.truetype(str(Path(matplotlib.get_data_path()) / "fonts" / "ttf" /
                                  ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")), size)


def render_panels(step: Path) -> tuple[list, list[str], dict]:
    import numpy as np
    import pyvista as pv
    from PIL import Image

    from cad_gnn.inference.cad_processing import process_step
    from cad_gnn.inference.pipeline import run_predictions
    from cad_gnn.inference.predictor import FeatureRecognizer
    from cad_gnn.viewer.scene import CadScene, DisplayMode
    from cad_gnn.visualization.operation_colours import hex_to_rgb

    class StructureScene(CadScene):
        """Graph view whose nodes show structure only (no prediction colours)."""

        def face_colours(self) -> np.ndarray:
            if self.mode == DisplayMode.GRAPH:
                return np.tile(np.array(hex_to_rgb(NODE_NEUTRAL), np.uint8),
                               (self.num_faces, 1))
            return super().face_colours()

    rec = FeatureRecognizer(device="cpu")
    res = run_predictions(process_step(step), rec)
    images = []
    for mode in (DisplayMode.ORIGINAL, DisplayMode.GRAPH, DisplayMode.PREDICTION):
        pl = pv.Plotter(off_screen=True, window_size=(PANEL_W * SS, (PANEL_H - 70) * SS))
        scene = StructureScene(pl)
        scene.load(res)
        scene.set_display_mode(mode)
        pl.set_background(PANEL)
        scene.view("isometric")
        pl.camera.Zoom(1.3)
        pl.camera.SetWindowCenter(0.0, -0.14)  # lift the part to the panel centre
        pl.render()
        img = Image.fromarray(pl.screenshot(return_img=True))
        pl.close()
        images.append(img.resize((PANEL_W, PANEL_H - 70), Image.LANCZOS))
    names = list(res.predictions.class_names)
    counts = np.bincount(res.predictions.predicted, minlength=len(names))
    present = [names[i] for i in range(len(names)) if counts[i] > 0]
    stats = {"faces": int(res.num_faces),
             "shared_edges": int(len(res.bundle.edge_faces)),
             "directed_edges": 2 * int(len(res.bundle.edge_faces))}
    return images, present, stats


def compose(images: list, present: list[str], stats: dict, out: Path) -> None:
    from PIL import Image, ImageDraw

    from cad_gnn.visualization.operation_colours import OPERATION_COLOURS

    canvas = Image.new("RGB", (W, H), NAVY)
    d = ImageDraw.Draw(canvas)
    # Title block.
    d.text((90, 58), "CAD-GNN", font=_font(True, 84), fill=TEXT)
    d.text((92, 160), "Feature Recognition from STEP", font=_font(False, 40), fill=ACCENT)
    sub = ("Edge-aware graph neural network that labels every B-Rep face with the "
           "modelling operation that most likely created it")
    d.text((W - 90, 92), sub[:60].rstrip(), font=_font(False, 25), fill=MUTED, anchor="ra")
    d.text((W - 90, 128), sub[60:].strip(), font=_font(False, 25), fill=MUTED, anchor="ra")
    d.text((W - 90, 172), f"Example: custom mounting bracket  |  {stats['faces']} faces  |  "
           f"{stats['directed_edges']} directed adjacency edges", font=_font(False, 22),
           fill="#64748B", anchor="ra")
    titles = ["1  Original STEP geometry", "2  B-Rep face-adjacency graph",
              "3  GINEConv per-face prediction"]
    gap = (W - 2 * 90 - 3 * PANEL_W) // 2
    xs = [90 + i * (PANEL_W + gap) for i in range(3)]
    for x, img, title in zip(xs, images, titles, strict=True):
        d.rounded_rectangle((x, PANEL_Y, x + PANEL_W, PANEL_Y + PANEL_H), radius=18,
                            fill=PANEL, outline=PANEL_EDGE, width=2)
        d.text((x + 26, PANEL_Y + 22), title, font=_font(True, 28), fill=TEXT)
        canvas.paste(img, (x, PANEL_Y + 66))
        d.rounded_rectangle((x, PANEL_Y, x + PANEL_W, PANEL_Y + PANEL_H), radius=18,
                            outline=PANEL_EDGE, width=2)
    # Connectors between panels.
    for x in xs[:2]:
        x0, x1, y = x + PANEL_W + 14, x + PANEL_W + gap - 14, PANEL_Y + PANEL_H // 2
        d.line((x0, y, x1 - 12, y), fill=ACCENT, width=5)
        d.polygon([(x1, y), (x1 - 18, y - 12), (x1 - 18, y + 12)], fill=ACCENT)
    # Legend for the classes predicted on this part.
    f = _font(False, 22)
    x, y = 90, PANEL_Y + PANEL_H + 26
    d.text((x, y), "Predicted classes on this part:", font=f, fill=MUTED)
    x += int(d.textlength("Predicted classes on this part:", font=f)) + 24
    for name in present:
        d.rounded_rectangle((x, y + 4, x + 22, y + 26), radius=5, fill=OPERATION_COLOURS[name])
        d.text((x + 32, y), name, font=f, fill=TEXT)
        x += 32 + int(d.textlength(name, font=f)) + 30
    d.text((W - 90, y), "Predictions of the deployed model; no verified labels exist for "
           "this part", font=f, fill="#64748B", anchor="ra")
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out, optimize=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "assets" / "readme" / "project_banner.png"))
    ap.add_argument("--step", default=str(ROOT / "assets" / "cad_models" /
                                          "mounting_bracket.step"))
    args = ap.parse_args()
    images, present, stats = render_panels(Path(args.step))
    compose(images, present, stats, Path(args.out))
    print(f"wrote {args.out}  classes={present}  stats={stats}")


if __name__ == "__main__":
    main()
