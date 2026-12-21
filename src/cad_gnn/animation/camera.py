"""Deterministic orbit camera with smooth keyframe interpolation.

A camera pose is (azimuth, elevation, distance, focal point) around the part. Keyframes are
interpolated per channel with a monotone cubic (Fritsch-Carlson), which keeps velocity
continuous through keyframes without overshoot, so motion never jerks or swings past a
target. Everything is a pure function of time.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Pose:
    azimuth: float          # degrees around +Z; -45 = viewer isometric preset
    elevation: float        # degrees above the XY plane
    distance: float         # multiple of the framing distance (1 = fits the part)
    focal: tuple[float, float, float] = (0.0, 0.0, 0.0)   # offset from part centre (mm)
    shift: tuple[float, float] = (0.0, 0.0)               # screen-space window shift


@dataclass(frozen=True)
class Key:
    t: float                # seconds on the global timeline
    pose: Pose


def _pchip_slopes(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    h = np.diff(x)
    d = np.diff(y) / h
    m = np.zeros_like(y)
    if len(y) == 2:
        m[:] = d[0]
        return m
    for k in range(1, len(y) - 1):
        if d[k - 1] * d[k] <= 0:
            m[k] = 0.0
        else:
            w1, w2 = 2 * h[k] + h[k - 1], h[k] + 2 * h[k - 1]
            m[k] = (w1 + w2) / (w1 / d[k - 1] + w2 / d[k])
    m[0] = d[0] if d[0] * d[min(1, len(d) - 1)] > 0 else 0.0
    m[-1] = d[-1] if d[-1] * d[max(-2, -len(d))] > 0 else 0.0
    return m


def monotone_cubic(xs: Sequence[float], ys: Sequence[float], t: float) -> float:
    x = np.asarray(xs, float)
    y = np.asarray(ys, float)
    if t <= x[0]:
        return float(y[0])
    if t >= x[-1]:
        return float(y[-1])
    m = _pchip_slopes(x, y)
    k = int(np.searchsorted(x, t) - 1)
    h = x[k + 1] - x[k]
    s = (t - x[k]) / h
    h00 = 2 * s**3 - 3 * s**2 + 1
    h10 = s**3 - 2 * s**2 + s
    h01 = -2 * s**3 + 3 * s**2
    h11 = s**3 - s**2
    return float(h00 * y[k] + h10 * h * m[k] + h01 * y[k + 1] + h11 * h * m[k + 1])


def interpolate(keys: Sequence[Key], t: float) -> Pose:
    ts = [k.t for k in keys]

    def ch(f) -> float:
        return monotone_cubic(ts, [f(k.pose) for k in keys], t)
    return Pose(ch(lambda p: p.azimuth), ch(lambda p: p.elevation), ch(lambda p: p.distance),
                tuple(ch(lambda p, i=i: p.focal[i]) for i in range(3)),
                tuple(ch(lambda p, i=i: p.shift[i]) for i in range(2)))


def framing_distance(bounds: Sequence[float], view_angle: float, aspect: float,
                     margin: float = 1.0) -> float:
    """Distance at which the part's bounding sphere fits the view (orientation-free)."""
    b = np.asarray(bounds, float).reshape(3, 2)
    radius = 0.5 * float(np.linalg.norm(b[:, 1] - b[:, 0]))
    half = np.radians(view_angle) / 2
    vert = radius / np.sin(half)
    horiz = radius / np.sin(np.arctan(np.tan(half) * aspect))
    return margin * max(vert, horiz)


def apply_pose(camera, pose: Pose, centre: np.ndarray, base_distance: float,
               view_angle: float = 30.0) -> None:
    """Set a VTK/PyVista camera from a pose (Z up)."""
    az, el = np.radians(pose.azimuth), np.radians(pose.elevation)
    direction = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    focal = np.asarray(centre, float) + np.asarray(pose.focal, float)
    position = focal + direction * base_distance * pose.distance
    camera.SetFocalPoint(*focal)
    camera.SetPosition(*position)
    camera.SetViewUp(0.0, 0.0, 1.0)
    camera.SetViewAngle(view_angle)
    camera.SetParallelProjection(False)
    camera.SetWindowCenter(*pose.shift)
    camera.OrthogonalizeViewUp()
