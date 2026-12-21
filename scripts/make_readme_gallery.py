"""Write size-optimised README copies of the curated screenshots and result plots.

The originals in ``assets/screenshots/`` and ``results/plots/`` are never modified. Only
the Custom Mounting Bracket (an original part, not dataset-derived) is used for viewer
imagery; the result plots contain aggregate metrics only (no dataset geometry).

    python scripts/make_readme_gallery.py [--width 1280]
"""

from __future__ import annotations

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

GALLERY: dict[str, str] = {
    "bracket_original.png": "assets/screenshots/bracket_original.png",
    "bracket_prediction.png": "assets/screenshots/bracket_prediction.png",
    "bracket_graph.png": "assets/screenshots/bracket_graph.png",
    "bracket_query_demo.png": "assets/screenshots/bracket_query_demo.png",
    "bracket_face_inspection.png": "assets/screenshots/bracket_face_inspection.png",
    "bracket_confidence.png": "assets/screenshots/bracket_confidence.png",
    "ablation_comparison.png": "results/plots/ablation_comparison.png",
    "test_model_comparison.png": "results/plots/final_model_comparison.png",
    "test_per_class_f1.png": "results/plots/per_class_model_comparison.png",
}


def main() -> None:
    from PIL import Image

    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--out-dir", default=str(ROOT / "assets" / "readme" / "gallery"))
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, src in GALLERY.items():
        im = Image.open(ROOT / src).convert("RGB")
        if im.width > args.width:
            im = im.resize((args.width, round(im.height * args.width / im.width)),
                           Image.LANCZOS)
        # Lossless PNG only: palette quantisation was tried and visibly shifted the class
        # colours in the viewer legend, so it is not used.
        im.save(out / name, optimize=True)
        before = (ROOT / src).stat().st_size / 1024
        after = (out / name).stat().st_size / 1024
        print(f"{name:30s} {im.width}x{im.height}  {before:7.0f} KB -> {after:6.0f} KB")


if __name__ == "__main__":
    main()
