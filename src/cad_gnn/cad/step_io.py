"""Minimal STEP loading and face enumeration with OCP (OpenCascade).

Face order convention: ``TopExp.MapShapes`` (IndexedMap insertion order), which equals the
de-duplicated ``TopExp_Explorer`` order used by BRepNet's ``TopologyExplorer``. Face *order*
alone is not trusted for label alignment; see docs/dataset.md.
"""

from __future__ import annotations

import math
from pathlib import Path

from OCP.TopAbs import TopAbs_FACE, TopAbs_SOLID
from OCP.TopExp import TopExp
from OCP.TopoDS import TopoDS_Shape
from OCP.TopTools import TopTools_IndexedMapOfShape

from cad_gnn.cad.step_reader import StepReadError, read_step

__all__ = [
    "StepReadError", "load_step", "unique_subshapes", "count_unique_faces", "count_solids",
    "read_face_colors", "color_to_bytes", "encode_face_index", "decode_face_index_candidates",
    "read_face_color_bytes", "color_order_report", "color_order_from_colors",
]


def load_step(path: str | Path) -> TopoDS_Shape:
    """Read a STEP file (geometry only) and return its combined shape."""
    return read_step(path).shape


def unique_subshapes(shape: TopoDS_Shape, kind: int) -> TopTools_IndexedMapOfShape:
    m = TopTools_IndexedMapOfShape()
    TopExp.MapShapes_s(shape, kind, m)
    return m


def count_unique_faces(shape: TopoDS_Shape) -> int:
    return unique_subshapes(shape, TopAbs_FACE).Extent()


def count_solids(shape: TopoDS_Shape) -> int:
    return unique_subshapes(shape, TopAbs_SOLID).Extent()


def read_face_colors(path: str | Path) -> list[tuple[float, float, float] | None]:
    """Read per-face surface colours (sRGB, 0..1) in ``TopExp.MapShapes`` face order.

    The Fusion 360 Gallery STEP exports store the Fusion face index encoded as a face colour
    (see BRepNet ``pipeline/face_index_validator.py`` and :func:`encode_face_index`).
    ``None`` marks faces without colour.
    """
    colors = read_step(path, with_colors=True).face_colors
    assert colors is not None
    return colors


# --- Fusion face-index colour code -------------------------------------------------------
# Empirically verified on s2.0.1 (docs/dataset.md): face index k is split into base-256 digits
# (d0, d1, d2) = (k % 256, k // 256 % 256, k // 65536); each digit is written as the colour
# channel d/256 and then quantised to an 8-bit byte = floor(d * 255/256 + 0.5). The STEP file
# stores byte/255. The quantisation is lossy: digits 128 and 129 both map to byte 128, so the
# colour alone cannot distinguish those two indices (one ambiguous pair per 256 faces).


def _digit_to_byte(d: int) -> int:
    return math.floor(d * 255 / 256 + 0.5)


_BYTE_TO_DIGITS: dict[int, tuple[int, ...]] = {}
for _d in range(256):
    _BYTE_TO_DIGITS[_digit_to_byte(_d)] = (*_BYTE_TO_DIGITS.get(_digit_to_byte(_d), ()), _d)


def color_to_bytes(rgb: tuple[float, float, float]) -> tuple[int, int, int]:
    """Convert a 0..1 colour to its stored 8-bit channel values."""
    r, g, b = (round(v * 255) for v in rgb)
    if not all(0 <= x <= 255 for x in (r, g, b)):
        raise ValueError(f"Colour out of byte range: {rgb}")
    return r, g, b


def encode_face_index(k: int) -> tuple[int, int, int]:
    """Stored 8-bit colour of Fusion face index ``k``."""
    if not 0 <= k < 256**3:
        raise ValueError(f"Face index out of range: {k}")
    return tuple(_digit_to_byte(d) for d in (k % 256, (k // 256) % 256, k // 65536))  # type: ignore[return-value]


def decode_face_index_candidates(rgb_bytes: tuple[int, int, int]) -> list[int]:
    """All face indices whose encoded colour equals ``rgb_bytes`` (usually one, at most 8)."""
    digits = [_BYTE_TO_DIGITS.get(b) for b in rgb_bytes]
    if any(d is None for d in digits):
        return []
    return sorted(
        r + 256 * g + 65536 * b
        for r in digits[0]  # type: ignore[union-attr]
        for g in digits[1]  # type: ignore[union-attr]
        for b in digits[2]  # type: ignore[union-attr]
    )


def read_face_color_bytes(path: str | Path) -> list[tuple[int, int, int]]:
    """Stored 8-bit colour per STEP face (``MapShapes`` order); raises if any is uncoloured."""
    colors = read_face_colors(path)
    if any(c is None for c in colors):
        missing = sum(c is None for c in colors)
        raise StepReadError(f"{path}: {missing}/{len(colors)} faces have no colour")
    return [color_to_bytes(c) for c in colors if c is not None]


def color_order_report(path: str | Path) -> dict[str, int]:
    """Compare face colours with the STEP face order.

    Returns counts of faces, faces whose colour differs from ``encode_face_index(position)``
    and faces whose colour is ambiguous (decodes to more than one index).
    """
    return color_order_from_colors(read_face_colors(path))


def color_order_from_colors(colors: list[tuple[float, float, float] | None]) -> dict[str, int]:
    """Like :func:`color_order_report`, for colours already read (``MapShapes`` order)."""
    missing = sum(c is None for c in colors)
    stored = [color_to_bytes(c) if c is not None else None for c in colors]
    mismatches = sum(b != encode_face_index(i) for i, b in enumerate(stored))
    ambiguous = sum(b is not None and len(decode_face_index_candidates(b)) > 1 for b in stored)
    return {"faces": len(stored), "mismatches": mismatches, "ambiguous": ambiguous,
            "uncoloured": missing}
