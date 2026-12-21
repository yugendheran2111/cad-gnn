"""Typed structures of the rule-based query engine (no code execution, no ML)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class Intent(StrEnum):
    SHOW_FACES = "show_faces"            # filter: show matches, ghost the rest
    HIDE_FACES = "hide_faces"            # filter: hide matches from the current view
    COUNT_FACES = "count_faces"
    EXTREME_FACE = "extreme_face"        # largest / smallest / most / least confident
    AVERAGE_SCORE = "average_score"
    TOTAL_AREA = "total_area"
    SELECT_FACE = "select_face"
    HIGHLIGHT_FACE = "highlight_face"
    FACE_DETAILS = "face_details"
    NEIGHBOURS = "neighbours"
    SHARED_EDGES = "shared_edges"
    COUNT_NEIGHBOURS = "count_neighbours"
    SET_MODE = "set_mode"
    EDGES = "edges"
    VIEW = "view"
    FIT = "fit"
    RESET_VIEW = "reset_view"
    RESET_ALL = "reset_all"
    ROTATION = "rotation"
    CLEAR_SELECTION = "clear_selection"
    SHOW_ALL = "show_all"
    HELP = "help"
    UNSUPPORTED = "unsupported"


@dataclass(frozen=True)
class Range:
    """Numeric interval with explicit inclusivity (None = unbounded)."""

    lo: float | None = None
    hi: float | None = None
    lo_inclusive: bool = True
    hi_inclusive: bool = False

    def contains(self, v: float) -> bool:
        if v is None or (isinstance(v, float) and math.isnan(v)):
            return False
        if self.lo is not None and (v < self.lo or (v == self.lo and not self.lo_inclusive)):
            return False
        return not (self.hi is not None and (v > self.hi or
                                             (v == self.hi and not self.hi_inclusive)))

    def describe(self, unit: str = "", scale: float = 1.0, fmt: str = "{:g}") -> str:
        parts = []
        if self.lo is not None:
            parts.append(f"{'≥' if self.lo_inclusive else '>'} {fmt.format(self.lo * scale)}"
                         f"{unit}")
        if self.hi is not None:
            parts.append(f"{'≤' if self.hi_inclusive else '<'} {fmt.format(self.hi * scale)}"
                         f"{unit}")
        return " and ".join(parts)


@dataclass(frozen=True)
class FaceFilter:
    """Conjunction (AND) of attribute constraints; values within one attribute are ORed.

    ``classes`` are *predicted* modelling operations; ``surfaces`` are *measured* B-Rep
    surface types. Both are optional; an empty filter matches every face.
    """

    classes: frozenset[str] | None = None
    class_phrase: str | None = None
    surfaces: frozenset[str] | None = None
    surface_phrase: str | None = None
    area_mm2: Range | None = None
    score: Range | None = None
    score_phrase: str | None = None
    neighbours: Range | None = None

    @property
    def empty(self) -> bool:
        return all(v is None for v in (self.classes, self.surfaces, self.area_mm2,
                                       self.score, self.neighbours))

    @property
    def kinds(self) -> list[str]:
        names = ("classes", "surfaces", "area_mm2", "score", "neighbours")
        return [n for n in names if getattr(self, n) is not None]

    @property
    def needs_predictions(self) -> bool:
        return self.classes is not None or self.score is not None


@dataclass(frozen=True)
class QueryCommand:
    intent: Intent
    text: str
    normalized: str
    filter: FaceFilter = field(default_factory=FaceFilter)
    face: int | None = None
    use_selected: bool = False
    target: str | None = None          # mode / view name / extreme kind / on|off
    reason: str | None = None          # why a query is unsupported
    notes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        f = self.filter
        return {
            "intent": self.intent.value, "text": self.text, "normalized": self.normalized,
            "face": self.face, "use_selected": self.use_selected, "target": self.target,
            "filter": None if f.empty else {
                "predicted_classes": sorted(f.classes) if f.classes else None,
                "surface_types": sorted(f.surfaces) if f.surfaces else None,
                "area_mm2": None if f.area_mm2 is None else f.area_mm2.describe(" mm²"),
                "score": None if f.score is None else f.score.describe("%", 100, "{:.0f}"),
                "neighbours": None if f.neighbours is None else f.neighbours.describe(),
            },
            "reason": self.reason,
        }


@dataclass
class QueryResult:
    ok: bool
    message: str
    command: QueryCommand | None = None
    faces: list[int] = field(default_factory=list)
    count: int | None = None
    suggestions: list[str] = field(default_factory=list)
    data: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "message": self.message,
                "command": None if self.command is None else self.command.to_dict(),
                "faces": self.faces, "count": self.count, "suggestions": self.suggestions,
                "data": self.data}
