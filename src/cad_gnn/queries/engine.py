"""Query engine facade: parse + execute + context-sensitive suggestions + history."""

from __future__ import annotations

from typing import Any

import numpy as np

from cad_gnn.queries.executor import QueryExecutor, ViewerController
from cad_gnn.queries.model import QueryResult
from cad_gnn.queries.parser import DEFAULT_HIGH, DEFAULT_LOW, QueryParser
from cad_gnn.queries.vocabulary import EXAMPLES


def thresholds_from_config(cfg: dict[str, Any] | None = None) -> tuple[float, float]:
    if cfg is None:
        from cad_gnn.utils.config import load_config

        cfg = load_config()
    q = cfg.get("queries", {}) or {}
    return float(q.get("low_score", DEFAULT_LOW)), float(q.get("high_score", DEFAULT_HIGH))


class QueryEngine:
    """Deterministic, offline natural-language command interface for the viewer."""

    def __init__(self, controller: ViewerController, low: float | None = None,
                 high: float | None = None) -> None:
        if low is None or high is None:
            lo, hi = thresholds_from_config()
            low = lo if low is None else low
            high = hi if high is None else high
        self.parser = QueryParser(low, high)
        self.executor = QueryExecutor(controller)
        self.controller = controller
        self.history: list[str] = []

    def ask(self, text: str) -> QueryResult:
        cmd = self.parser.parse(text)
        if text.strip() and (not self.history or self.history[-1] != text.strip()):
            self.history.append(text.strip())
        res = self.executor.execute(cmd)
        if not res.ok and not res.suggestions:
            res.suggestions = self.suggestions()[:4]
        return res

    def suggestions(self) -> list[str]:
        """Queries that make sense for the loaded part and current state."""
        r = self.controller.result
        if r is None:
            return ["Help"]
        out: list[str] = []
        p = r.predictions
        if p is None:
            return ["Show planar faces", "Show cylindrical faces", "Show the largest face",
                    "How many faces are there?", "Show graph"]
        counts = p.class_counts()
        if counts.get("CutSide", 0) + counts.get("CutEnd", 0):
            out.append("Show cut faces")
        if counts.get("Fillet", 0):
            out.append("Show fillets")
        if counts.get("Chamfer", 0):
            out.append("Show chamfers")
        if counts.get("RevolveSide", 0) + counts.get("RevolveEnd", 0):
            out.append("Show revolved faces")
        if counts.get("ExtrudeSide", 0) + counts.get("ExtrudeEnd", 0):
            out.append("Show extrusion faces")
        if (p.top_score < self.parser.low).any():
            out.append("Show uncertain faces")
        sel = self.controller.scene.selected_face
        if sel is not None:
            out.insert(0, "Show neighbours of the selected face")
        else:
            out.append("Show the least confident face")
        surf = {s for s in _surfaces(r)}
        if "cylinder" in surf:
            out.append("Show cylindrical cut faces" if "Show cut faces" in out
                       else "Show cylindrical faces")
        if r.ground_truth is not None:
            out.append("Show errors")
        out += ["Show confidence map", "Show everything"]
        seen: list[str] = []
        for s in out:
            if s not in seen:
                seen.append(s)
        return seen[:9]

    @staticmethod
    def help_sections() -> dict[str, list[str]]:
        return EXAMPLES


def _surfaces(r: Any) -> list[str]:
    from cad_gnn.features.schema import SCHEMA
    from cad_gnn.inference.predictor import SURFACE_TYPES

    names = SCHEMA.node_names
    cols = [names.index(f"surf_{t}") for t in SURFACE_TYPES]
    oh = r.bundle.node_features[:, cols]
    return [SURFACE_TYPES[i] for i in np.unique(oh.argmax(1))]
