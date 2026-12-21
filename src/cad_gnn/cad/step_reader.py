"""STEP import with OCP, preserving topology, face order and (optionally) face colours.

Two readers:

* ``STEPControl_Reader``: geometry only (fast).
* ``STEPCAFControl_Reader`` + XCAF document: geometry plus per-face colours. The Fusion 360
  Gallery exports encode the Fusion face index as a face colour (see
  :mod:`cad_gnn.cad.step_io`), so this mode is needed for label-alignment checks.

Nothing is healed, sewn, simplified, merged or reordered: the shape is returned exactly as
transferred, so face order (``TopExp.MapShapes``) stays consistent with the source file.

Units: OCCT converts file lengths to its system unit (millimetre). s2.0.1 STEP files declare
centimetres, which is why their coordinates are 10x the mesh coordinates. The declared
unit and conversion factor are recorded in :class:`StepImport`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from OCP.IFSelect import IFSelect_RetDone, IFSelect_ReturnStatus
from OCP.STEPControl import STEPControl_Reader
from OCP.TColStd import TColStd_SequenceOfAsciiString
from OCP.TopAbs import TopAbs_FACE
from OCP.TopExp import TopExp
from OCP.TopoDS import TopoDS_Shape
from OCP.TopTools import TopTools_IndexedMapOfShape

# Length of one declared file unit in millimetres (OCCT's default system unit).
UNIT_TO_MM: dict[str, float] = {
    "millimetre": 1.0, "millimeter": 1.0, "centimetre": 10.0, "centimeter": 10.0,
    "metre": 1000.0, "meter": 1000.0, "inch": 25.4, "foot": 304.8, "micrometre": 1e-3,
}

Color = tuple[float, float, float]


class StepReadError(RuntimeError):
    """Raised when a STEP file cannot be read or transferred."""


@dataclass
class StepImport:
    """Result of a STEP import. ``shape`` is a live OCP object: never pickle it."""

    path: str
    shape: TopoDS_Shape
    read_status: str
    num_roots: int
    file_length_units: list[str]
    file_angle_units: list[str]
    system_length_unit_mm: float
    length_scale_to_mm: float | None  # file unit -> mm factor (None if unknown/mixed)
    face_colors: list[Color | None] | None = None  # MapShapes face order; None if not read
    free_shape_count: int | None = None
    warnings: list[str] = field(default_factory=list)


def _status_name(status: IFSelect_ReturnStatus) -> str:
    return str(status).split(".")[-1]


def _file_units(reader: STEPControl_Reader) -> tuple[list[str], list[str]]:
    lengths, angles, solid = (TColStd_SequenceOfAsciiString() for _ in range(3))
    reader.FileUnits(lengths, angles, solid)

    def seq(s: TColStd_SequenceOfAsciiString) -> list[str]:
        return [s.Value(i).ToCString() for i in range(1, s.Length() + 1)]

    return seq(lengths), seq(angles)


def _scale(units: list[str], system_mm: float) -> float | None:
    uniq = {u.lower() for u in units}
    if len(uniq) != 1:
        return None
    mm = UNIT_TO_MM.get(next(iter(uniq)))
    return None if mm is None else mm / system_mm


def read_step(path: str | Path, with_colors: bool = False) -> StepImport:
    """Import a STEP file without modifying its topology.

    Args:
        path: STEP file path.
        with_colors: read through XCAF and attach per-face colours (``MapShapes`` order).

    Raises:
        StepReadError: missing file, read failure, no transferable roots or null shape.
    """
    path = Path(path)
    if not path.is_file():
        raise StepReadError(f"STEP file not found: {path}")
    if with_colors:
        return _read_xcaf(path)

    reader = STEPControl_Reader()
    status = reader.ReadFile(str(path))
    if status != IFSelect_RetDone:
        raise StepReadError(f"Read failed for {path.name}: {_status_name(status)}")
    lengths, angles = _file_units(reader)
    roots = reader.NbRootsForTransfer()
    if roots == 0 or reader.TransferRoots() == 0:
        raise StepReadError(f"No transferable roots in {path.name}")
    shape = reader.OneShape()
    if shape is None or shape.IsNull():
        raise StepReadError(f"Null shape in {path.name}")
    system = reader.SystemLengthUnit()
    return StepImport(
        path=str(path), shape=shape, read_status=_status_name(status), num_roots=roots,
        file_length_units=lengths, file_angle_units=angles, system_length_unit_mm=system,
        length_scale_to_mm=_scale(lengths, system),
    )


def _read_xcaf(path: Path) -> StepImport:
    from OCP.BRep import BRep_Builder
    from OCP.Quantity import Quantity_Color, Quantity_TOC_sRGB
    from OCP.STEPCAFControl import STEPCAFControl_Reader
    from OCP.TCollection import TCollection_ExtendedString
    from OCP.TDF import TDF_LabelSequence
    from OCP.TDocStd import TDocStd_Document
    from OCP.TopoDS import TopoDS_Compound
    from OCP.XCAFDoc import XCAFDoc_ColorGen, XCAFDoc_ColorSurf, XCAFDoc_DocumentTool

    doc = TDocStd_Document(TCollection_ExtendedString("cad-gnn"))
    reader = STEPCAFControl_Reader()
    reader.SetColorMode(True)
    reader.SetNameMode(False)
    reader.SetLayerMode(False)
    status = reader.ReadFile(str(path))
    if status != IFSelect_RetDone:
        raise StepReadError(f"Read failed for {path.name}: {_status_name(status)}")
    base = reader.Reader()
    lengths, angles = _file_units(base)
    roots = base.NbRootsForTransfer()
    if roots == 0 or not reader.Transfer(doc):
        raise StepReadError(f"XCAF transfer failed for {path.name}")

    shape_tool = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
    color_tool = XCAFDoc_DocumentTool.ColorTool_s(doc.Main())
    labels = TDF_LabelSequence()
    shape_tool.GetFreeShapes(labels)
    shapes = [shape_tool.GetShape_s(labels.Value(i)) for i in range(1, labels.Length() + 1)]
    shapes = [s for s in shapes if not s.IsNull()]
    warnings: list[str] = []
    if not shapes:
        raise StepReadError(f"Null shape in {path.name}")
    if len(shapes) == 1:
        shape = shapes[0]
    else:  # keep every free shape, in document order, without merging geometry
        warnings.append(f"{len(shapes)} free shapes combined into a compound")
        comp = TopoDS_Compound()
        builder = BRep_Builder()
        builder.MakeCompound(comp)
        for s in shapes:
            builder.Add(comp, s)
        shape = comp

    faces = TopTools_IndexedMapOfShape()
    TopExp.MapShapes_s(shape, TopAbs_FACE, faces)
    colors: list[Color | None] = []
    for i in range(1, faces.Extent() + 1):
        c = Quantity_Color()
        face = faces.FindKey(i)
        if color_tool.GetColor(face, XCAFDoc_ColorSurf, c) or color_tool.GetColor(
            face, XCAFDoc_ColorGen, c
        ):
            colors.append(tuple(c.Values(Quantity_TOC_sRGB)))  # type: ignore[arg-type]
        else:
            colors.append(None)
    system = base.SystemLengthUnit()
    return StepImport(
        path=str(path), shape=shape, read_status=_status_name(status), num_roots=roots,
        file_length_units=lengths, file_angle_units=angles, system_length_unit_mm=system,
        length_scale_to_mm=_scale(lengths, system), face_colors=colors,
        free_shape_count=len(shapes), warnings=warnings,
    )
