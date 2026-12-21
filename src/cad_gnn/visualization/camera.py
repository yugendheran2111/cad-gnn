"""Reusable camera presets and serialisable camera state (viewer, screenshots, Stage 14)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

# name: (direction from the focal point to the camera, view-up), Z-up convention.
VIEW_PRESETS: dict[str, tuple[tuple[float, float, float], tuple[float, float, float]]] = {
    "isometric": ((1.0, -1.0, 0.85), (0.0, 0.0, 1.0)),
    "front": ((0.0, -1.0, 0.0), (0.0, 0.0, 1.0)),
    "rear": ((0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
    "top": ((0.0, 0.0, 1.0), (0.0, 1.0, 0.0)),
    "bottom": ((0.0, 0.0, -1.0), (0.0, -1.0, 0.0)),
    "left": ((-1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    "right": ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
}


@dataclass
class CameraState:
    position: tuple[float, float, float]
    focal_point: tuple[float, float, float]
    view_up: tuple[float, float, float]
    view_angle: float = 30.0
    parallel_projection: bool = False
    parallel_scale: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> CameraState:
        return cls(tuple(d["position"]), tuple(d["focal_point"]), tuple(d["view_up"]),
                   float(d.get("view_angle", 30.0)), bool(d.get("parallel_projection")),
                   float(d.get("parallel_scale", 1.0)))


def get_camera_state(camera: Any) -> CameraState:
    return CameraState(tuple(camera.GetPosition()), tuple(camera.GetFocalPoint()),
                       tuple(camera.GetViewUp()), float(camera.GetViewAngle()),
                       bool(camera.GetParallelProjection()), float(camera.GetParallelScale()))


def apply_camera_state(camera: Any, s: CameraState) -> None:
    camera.SetPosition(*s.position)
    camera.SetFocalPoint(*s.focal_point)
    camera.SetViewUp(*s.view_up)
    camera.SetViewAngle(s.view_angle)
    camera.SetParallelProjection(s.parallel_projection)
    camera.SetParallelScale(s.parallel_scale)


def preset_state(name: str, bounds: tuple[float, ...], parallel: bool = False,
                 view_angle: float = 30.0, margin: float = 1.08,
                 aspect: float = 1.5) -> CameraState:
    """Camera looking at ``bounds`` (xmin, xmax, ymin, ymax, zmin, zmax) from a preset.

    The distance is chosen so the bounding box's projection fits the view frustum for the
    viewport ``aspect`` (width / height), with a small ``margin``.
    """
    d, up = VIEW_PRESETS[name]
    return fit_state(d, up, bounds, parallel, view_angle, margin, aspect)


def fit_state(direction_to_camera: Any, up: Any, bounds: tuple[float, ...],
              parallel: bool = False, view_angle: float = 30.0, margin: float = 1.08,
              aspect: float = 1.5) -> CameraState:
    """Camera along ``direction_to_camera`` that frames ``bounds`` (see :func:`preset_state`)."""
    d = direction_to_camera
    b = np.asarray(bounds, float).reshape(3, 2)
    centre = b.mean(1)
    direction = np.asarray(d, float) / np.linalg.norm(d)
    upv = np.asarray(up, float)
    upv = upv - direction * (upv @ direction)
    upv /= np.linalg.norm(upv)
    right = np.cross(upv, direction)
    corners = np.array([[x, y, z] for x in b[0] for y in b[1] for z in b[2]]) - centre
    half_w = max(float(np.abs(corners @ right).max()), 1e-6)
    half_h = max(float(np.abs(corners @ upv).max()), 1e-6)
    depth = float(np.abs(corners @ direction).max())
    half = margin * max(half_h, half_w / max(aspect, 1e-3))
    dist = half / np.tan(np.radians(view_angle) / 2) + depth
    return CameraState(tuple(centre + dist * direction), tuple(centre), tuple(upv),
                       view_angle, parallel, half)
