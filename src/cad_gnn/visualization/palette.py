"""Fixed categorical palette for operation classes (light surface).

Slot order follows the class id (``segment_names.json``), never the class frequency, so a
class keeps its colour in every figure. Validated with the dataviz palette checks
(lightness band, chroma floor, colour-vision-deficiency separation, normal-vision floor):
all pass; four slots are below 3:1 contrast on white, so figures always outline faces in a
dark ink and carry a labelled legend.
"""

from __future__ import annotations

CLASS_COLOURS: tuple[str, ...] = (
    "#257de0",  # slot 1 blue
    "#f47230",  # slot 2 orange
    "#00b894",  # slot 3 aqua
    "#f2a600",  # slot 4 yellow
    "#ee7fac",  # slot 5 magenta
    "#008a17",  # slot 6 green
    "#6a4ce2",  # slot 7 violet
    "#ec4647",  # slot 8 red
)
UNRESOLVED_COLOUR = "#bdbdbd"
INK = "#262626"


def class_colour(class_id: int) -> str:
    if not 0 <= class_id < len(CLASS_COLOURS):
        raise ValueError(f"no fixed colour for class {class_id}; fold extra classes into "
                         "'Other' instead of generating hues")
    return CLASS_COLOURS[class_id]
