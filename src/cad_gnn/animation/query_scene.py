"""Natural-language query demonstration driven by recorded real engine results.

The queries are executed once by the real rule-based ``QueryEngine`` (see
:mod:`cad_gnn.animation.data`); the animation only replays the typed text, the returned
face set, the count and the engine's own response text.
"""

from __future__ import annotations

from typing import Any

from cad_gnn.animation.timeline import ramp


def typed(text: str, u: float, start: float, duration: float) -> str:
    """Characters typed so far (uniform typing speed)."""
    n = int(round(ramp(u, start, start + duration) * len(text)))
    return text[:n]


def short_response(message: str) -> str:
    """The engine's first clause (the full message continues with ghosting details)."""
    return message.split(";")[0].strip().rstrip(".") + "."


def query(data_queries: list[dict[str, Any]], text: str) -> dict[str, Any]:
    for q in data_queries:
        if q["query"] == text:
            return q
    raise KeyError(text)
