"""Frame-exact timeline of the 60-second CAD-GNN explainer (Stage 14).

Time is always derived from the integer frame index, never from wall-clock time, so every
render of a frame is identical. Scene boundaries follow the storyboard exactly:
1,800 frames at 30 FPS.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

FPS = 30
TOTAL_FRAMES = 1800


@dataclass(frozen=True)
class Scene:
    index: int
    key: str
    title: str
    start: int          # first frame (inclusive)
    end: int            # last frame (inclusive)

    @property
    def frames(self) -> int:
        return self.end - self.start + 1

    def local(self, frame: int) -> float:
        """Seconds since the scene started."""
        return (frame - self.start) / FPS

    def progress(self, frame: int) -> float:
        """0 at the first frame, 1 at the last frame."""
        return (frame - self.start) / max(self.frames - 1, 1)

    def to_dict(self) -> dict:
        d = asdict(self)
        d.update(frames=self.frames, start_s=self.start / FPS, end_s=(self.end + 1) / FPS)
        return d


SCENES: tuple[Scene, ...] = (
    Scene(1, "opening", "Opening hook", 0, 149),
    Scene(2, "brep", "B-Rep extraction", 150, 359),
    Scene(3, "graph", "Graph construction", 360, 599),
    Scene(4, "features", "Feature engineering", 600, 809),
    Scene(5, "message_passing", "GNN message passing", 810, 1109),
    Scene(6, "classification", "Face classification", 1110, 1319),
    Scene(7, "queries", "Natural-language queries", 1320, 1529),
    Scene(8, "results", "Experimental results", 1530, 1709),
    Scene(9, "closing", "Closing", 1710, 1799),
)
SCENE_BY_KEY = {s.key: s for s in SCENES}


def scene_at(frame: int) -> Scene:
    if not 0 <= frame < TOTAL_FRAMES:
        raise ValueError(f"frame {frame} outside 0..{TOTAL_FRAMES - 1}")
    for s in SCENES:
        if s.start <= frame <= s.end:
            return s
    raise AssertionError("timeline has a gap")  # pragma: no cover


def validate_timeline(scenes: tuple[Scene, ...] = SCENES, total: int = TOTAL_FRAMES) -> None:
    """Scenes must tile 0..total-1 exactly, in order, without gaps or overlaps."""
    expected = 0
    for s in scenes:
        if s.start != expected or s.end < s.start:
            raise ValueError(f"scene {s.key} breaks the timeline at frame {expected}")
        expected = s.end + 1
    if expected != total:
        raise ValueError(f"timeline ends at {expected}, expected {total}")


# --------------------------------------------------------------------------- easing
def clamp01(x: float) -> float:
    return 0.0 if x <= 0 else 1.0 if x >= 1 else x


def ramp(t: float, a: float, b: float) -> float:
    """Linear 0→1 between times ``a`` and ``b`` (clamped)."""
    return clamp01((t - a) / (b - a)) if b > a else float(t >= b)


def smooth(x: float) -> float:
    """Cubic ease-in/ease-out on 0..1 (C1 continuous)."""
    x = clamp01(x)
    return x * x * (3 - 2 * x)


def smoother(x: float) -> float:
    """Quintic ease-in/ease-out on 0..1 (C2 continuous: no visible velocity jumps)."""
    x = clamp01(x)
    return x * x * x * (x * (6 * x - 15) + 10)


def ease(t: float, a: float, b: float) -> float:
    """Eased 0→1 between times ``a`` and ``b``."""
    return smoother(ramp(t, a, b))


def window(t: float, a: float, b: float, fade: float = 0.4) -> float:
    """Opacity of an element shown from ``a`` to ``b`` with eased fades of ``fade`` s."""
    return min(ease(t, a, a + fade), 1.0 - ease(t, b - fade, b))


def lerp(a: float, b: float, x: float) -> float:
    return a + (b - a) * x


def pulse(t: float, period: float) -> float:
    """Smooth 0→1→0 oscillation (used sparingly for selection emphasis)."""
    return 0.5 - 0.5 * math.cos(2 * math.pi * t / period)


def timeline_dict() -> dict:
    validate_timeline()
    return {"fps": FPS, "total_frames": TOTAL_FRAMES, "duration_s": TOTAL_FRAMES / FPS,
            "scenes": [s.to_dict() for s in SCENES]}
