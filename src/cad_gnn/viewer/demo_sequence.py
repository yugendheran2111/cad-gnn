"""Scripted, frame-by-frame viewer demonstrations (prepared for the Stage 14 animation).

A sequence is plain JSON (``assets/animations/demo_sequence.json``): a list of steps, each
an action from a fixed vocabulary. :class:`DemoPlayer` executes it through the same
:class:`~cad_gnn.queries.executor.ViewerController` and :class:`QueryEngine` the GUI uses
and yields once per frame, so a renderer can capture every frame (off-screen or in the
window). No step runs arbitrary code.

Actions:
    camera   {"preset": "isometric"} or {"state": CameraState dict}
    mode     {"mode": "original" | "prediction" | "confidence" | "graph" | ...}
    orbit    {"degrees": 360, "frames": 120}       turntable rotation
    query    {"text": "Show cut faces", "hold_frames": 60}
    select   {"face": 49, "neighbours": true, "hold_frames": 60}
    reset    {}                                     reset everything
    hold     {"frames": 30}                         keep the current state
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from cad_gnn.queries import QueryEngine, ViewerController
from cad_gnn.visualization.camera import CameraState

ACTIONS = ("camera", "mode", "orbit", "query", "select", "reset", "hold")


class SequenceError(ValueError):
    """The sequence file is malformed or uses an unknown action."""


def load_sequence(path: str | Path) -> dict[str, Any]:
    seq = json.loads(Path(path).read_text(encoding="utf-8"))
    validate_sequence(seq)
    return seq


def validate_sequence(seq: dict[str, Any]) -> None:
    steps = seq.get("steps")
    if not isinstance(steps, list) or not steps:
        raise SequenceError("sequence needs a non-empty 'steps' list")
    for i, s in enumerate(steps):
        a = s.get("action")
        if a not in ACTIONS:
            raise SequenceError(f"step {i}: unknown action {a!r}")
        if a == "query" and not isinstance(s.get("text"), str):
            raise SequenceError(f"step {i}: query needs 'text'")
        if a == "select" and not isinstance(s.get("face"), int):
            raise SequenceError(f"step {i}: select needs an integer 'face'")
        if a == "orbit" and int(s.get("frames", 0)) <= 0:
            raise SequenceError(f"step {i}: orbit needs positive 'frames'")


class DemoPlayer:
    def __init__(self, controller: ViewerController, engine: QueryEngine | None = None
                 ) -> None:
        self.c = controller
        self.engine = engine or QueryEngine(controller)
        self.log: list[dict[str, Any]] = []

    def frames(self, seq: dict[str, Any]) -> Iterator[dict[str, Any]]:
        """Execute the sequence, yielding a description of every rendered frame."""
        validate_sequence(seq)
        scene = self.c.scene
        for i, s in enumerate(seq["steps"]):
            a = s["action"]
            info: dict[str, Any] = {"step": i, "action": a, "label": s.get("label", a)}
            hold = int(s.get("hold_frames", s.get("frames", 1)))
            if a == "camera":
                if "state" in s:
                    scene.set_camera_state(CameraState.from_dict(s["state"]))
                else:
                    self.c.view(s.get("preset", "isometric"))
            elif a == "mode":
                self.c.set_mode(s["mode"])
            elif a == "query":
                res = self.engine.ask(s["text"])
                info.update(ok=res.ok, message=res.message, count=res.count)
            elif a == "select":
                self.c.select(int(s["face"]), bool(s.get("neighbours", False)))
                self.c.changed()
            elif a == "reset":
                self.c.reset_all()
                self.c.changed()
            self.log.append(info)
            if a == "orbit":
                n = int(s["frames"])
                step = float(s.get("degrees", 360.0)) / n
                for k in range(n):
                    scene.orbit(step)
                    yield {**info, "frame": k}
                continue
            for k in range(max(1, hold)):
                yield {**info, "frame": k}

    def run(self, seq: dict[str, Any]) -> list[dict[str, Any]]:
        """Execute without capturing (tests, dry runs). Returns the step log."""
        for _ in self.frames(seq):
            pass
        return self.log
