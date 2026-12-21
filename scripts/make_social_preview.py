"""Render the GitHub social-preview image (1280x640) from the real bracket predictions.

    python scripts/make_social_preview.py [--output assets/readme/social_preview.png]

Upload it in the repository's Settings -> General -> Social preview.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from cad_gnn.animation import data as adata  # noqa: E402
from cad_gnn.animation import overlays as ov  # noqa: E402
from cad_gnn.animation.camera import Pose  # noqa: E402
from cad_gnn.animation.director import Director  # noqa: E402
from cad_gnn.animation.renderer import Renderer  # noqa: E402

W, H = 1280, 640


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output", default="assets/readme/social_preview.png")
    args = ap.parse_args()
    data = adata.load()
    adata.verify(data)
    # Render at 2x and downsample for clean edges.
    r = Renderer(data, 2 * W, 2 * H)
    dr = Director(data, r)
    s = dr._base(0.0)
    s.pose = Pose(-40, 26, 1.12, (0.0, 0.0, 0.0), (-0.56, 0.02))
    s.face_rgb = dr.class_rgb.copy()
    s.edge_alpha = np.full(dr.E, 0.6)
    img = Image.fromarray(r.render(s)).resize((W, H), Image.LANCZOS)
    r.close()
    # Overlays are laid out in 1920-wide design units; this canvas is 1280 wide.
    c = ov.Canvas(np.asarray(img))
    c.scrim(0.85, extent=0.62)
    x = 110
    with c.layer(1.0) as d:
        c.text(d, x, 170, "CAD-GNN", 132, ov.WHITE, bold=True)
        c.text(d, x + 4, 335, "Graph Neural Networks for", 52, ov.CYAN)
        c.text(d, x + 4, 400, "CAD Feature Recognition", 52, ov.CYAN)
        c.text(d, x + 4, 520, "STEP  →  B-Rep graph  →  per-face modelling operation", 30,
               ov.MUTED)
        c.text(d, x + 4, 575, "0.735 test macro-F1  ·  edge-aware GINE  ·  35,787 parameters",
               30, ov.WHITE, bold=True)
    ov.accent_rule(c, x + 4, 480, 170, 1.0)
    out = ROOT / args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(c.result()).save(out, optimize=True)
    print(f"{out.relative_to(ROOT).as_posix()}  {W}x{H}  {out.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
