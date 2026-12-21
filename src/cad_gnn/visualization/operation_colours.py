"""Central operation-class colours for the interactive viewer (dark UI) and animations.

Colours are categorical and applied per face without interpolation. They are the Stage 11
specification palette. Validated against the dark viewport (#0B1120) with the dataviz
palette checker: contrast passes for all eight, but CutSide/CutEnd (red/orange) fall below
the normal-vision separation floor and several pairs are close under colour-vision
deficiency, so the viewer always pairs colour with text (legend names and counts, selection
details) and draws dark CAD boundary edges between faces.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

OPERATION_COLOURS: dict[str, str] = {
    "ExtrudeSide": "#3B82F6",
    "ExtrudeEnd": "#06B6D4",
    "CutSide": "#EF4444",
    "CutEnd": "#F97316",
    "Fillet": "#22C55E",
    "Chamfer": "#A855F7",
    "RevolveSide": "#EAB308",
    "RevolveEnd": "#EC4899",
}
CLASS_ORDER: tuple[str, ...] = tuple(OPERATION_COLOURS)

CAD_SILVER = "#C5CCD6"
GHOST = "#64748B"
CORRECT = "#22C55E"
INCORRECT = "#EF4444"
LOW_CONFIDENCE = "#F43F5E"
UNLABELLED = "#475569"
GRAPH_EDGE = "#94A3B8"
ISOLATED_NODE = "#F8FAFC"


def hex_to_rgb(colour: str) -> tuple[int, int, int]:
    c = colour.lstrip("#")
    return int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16)


def verify_class_order(class_names: Sequence[str]) -> None:
    """The model's class ids must map to the same names as the palette, in order."""
    if tuple(class_names) != CLASS_ORDER:
        raise ValueError(f"class mapping {list(class_names)} differs from the viewer palette "
                         f"order {list(CLASS_ORDER)}")


def class_rgb_table(class_names: Sequence[str]) -> np.ndarray:
    """(K, 3) uint8 colour per class id."""
    verify_class_order(class_names)
    return np.array([hex_to_rgb(OPERATION_COLOURS[n]) for n in class_names], dtype=np.uint8)


def sequential_rgb(values: np.ndarray, lo: float, hi: float, cmap: str = "viridis",
                   floor: float = 0.12) -> np.ndarray:
    """Continuous colours for scores in [lo, hi] (perceptually uniform, CVD-safe ramp)."""
    import matplotlib

    t = np.clip((np.asarray(values, float) - lo) / max(hi - lo, 1e-9), 0, 1)
    rgba = matplotlib.colormaps[cmap](floor + (1 - floor) * t)
    return (rgba[:, :3] * 255).round().astype(np.uint8)
