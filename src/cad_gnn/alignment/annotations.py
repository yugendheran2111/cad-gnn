"""Annotation and reference-mesh loading and structural validation.

Formats (verified against s2.0.1 files, see docs/label_alignment.md):

* ``breps/seg/<id>.seg``: one class id per line, line *k* = Fusion face index *k*.
* ``meshes/<id>.obj``: triangle mesh (``v x y z`` / ``f a b c``, 1-based), coordinates in
  the dataset's normalised frame, which equals the OCP millimetre frame scaled by 0.1
  (no translation). :data:`MESH_TO_MM` converts mesh coordinates to OCP millimetres.
* ``meshes/<id>.fidx``: one Fusion face index per triangle (indexes the ``.seg`` lines and
  ``timeline_info`` ``body.faces``).
* ``meshes/<id>.seg``: one class id per triangle; must equal ``labels[fidx]``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from cad_gnn.datasets.fusion_gallery import SegParseError, parse_seg_text

# The dataset documentation: "Due to a unit conversion in the data exchange process, the
# STEP files are scaled by a factor of 10". OCCT reads the STEP (declared centimetres) into
# millimetres; mesh * 10 == OCP mm (verified by bounding-box ratio per part).
MESH_TO_MM = 10.0


class AnnotationError(ValueError):
    """Malformed annotation or reference file."""


@dataclass
class ReferenceMesh:
    """Reference triangle mesh with per-triangle Fusion face index (mesh units)."""

    vertices: np.ndarray  # float64 [V, 3]
    triangles: np.ndarray  # int64 [T, 3], 0-based
    tri_face: np.ndarray  # int64 [T], Fusion face index per triangle
    tri_label: np.ndarray | None = None  # int64 [T], class per triangle (mesh .seg)

    @property
    def num_triangles(self) -> int:
        return int(len(self.triangles))

    def scaled(self, factor: float) -> ReferenceMesh:
        return ReferenceMesh(self.vertices * factor, self.triangles, self.tri_face,
                             self.tri_label)


@dataclass
class PartAnnotation:
    """Everything the annotation files say about one part (Fusion face order)."""

    part_id: str
    labels: np.ndarray  # int64 [n_fusion_faces]
    timeline_faces: int | None = None
    mesh: ReferenceMesh | None = None
    issues: list[str] = field(default_factory=list)

    @property
    def num_faces(self) -> int:
        return int(len(self.labels))


def parse_obj(text: str) -> tuple[np.ndarray, np.ndarray]:
    """Parse a triangle OBJ (``v``/``f`` records only; ``f`` indices may carry ``/vt/vn``)."""
    verts: list[list[float]] = []
    faces: list[list[int]] = []
    for line in text.splitlines():
        parts = line.split()
        if not parts:
            continue
        tag = parts[0]
        if tag == "v":
            if len(parts) < 4:
                raise AnnotationError(f"malformed vertex line: {line!r}")
            verts.append([float(x) for x in parts[1:4]])
        elif tag == "f":
            idx = [int(p.split("/")[0]) for p in parts[1:]]
            if len(idx) != 3:
                raise AnnotationError(f"non-triangle face: {line!r}")
            faces.append(idx)
    v = np.asarray(verts, dtype=np.float64).reshape(-1, 3)
    f = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    if len(f):
        f = np.where(f > 0, f - 1, len(v) + f)  # 1-based, negative = relative
        if f.min() < 0 or f.max() >= len(v):
            raise AnnotationError("face references a missing vertex")
    return v, f


def parse_int_lines(text: str, name: str) -> np.ndarray:
    try:
        return parse_seg_text(text, name)
    except SegParseError as exc:
        raise AnnotationError(str(exc)) from exc


def load_reference_mesh(obj_text: str, fidx_text: str, seg_text: str | None) -> ReferenceMesh:
    v, f = parse_obj(obj_text)
    fidx = parse_int_lines(fidx_text, "fidx")
    seg = parse_int_lines(seg_text, "mesh seg") if seg_text is not None else None
    return ReferenceMesh(v, f, fidx, seg)


def validate_annotation(ann: PartAnnotation, num_classes: int) -> list[str]:
    """Structural checks. Returns issue codes (empty = usable); also stored on ``ann``.

    Codes: ``labels_empty``, ``label_out_of_range``, ``timeline_count_mismatch``,
    ``mesh_missing``, ``mesh_empty``, ``fidx_length_mismatch``, ``fidx_out_of_range``,
    ``fidx_missing_faces:<n>`` (faces without reference triangles),
    ``mesh_seg_length_mismatch``, ``mesh_seg_mismatch:<n>`` (triangle labels that disagree
    with ``labels[fidx]``).
    """
    issues: list[str] = []
    n = ann.num_faces
    if n == 0:
        issues.append("labels_empty")
    elif ann.labels.min() < 0 or ann.labels.max() >= num_classes:
        issues.append("label_out_of_range")
    if ann.timeline_faces is not None and ann.timeline_faces != n:
        issues.append("timeline_count_mismatch")
    m = ann.mesh
    if m is None:
        issues.append("mesh_missing")
    elif m.num_triangles == 0:
        issues.append("mesh_empty")
    elif len(m.tri_face) != m.num_triangles:
        issues.append("fidx_length_mismatch")
    elif m.tri_face.min() < 0 or m.tri_face.max() >= n:
        issues.append("fidx_out_of_range")
    else:
        missing = n - len(np.unique(m.tri_face))
        if missing:
            issues.append(f"fidx_missing_faces:{missing}")
        if m.tri_label is not None and "label_out_of_range" not in issues and n:
            if len(m.tri_label) != m.num_triangles:
                issues.append("mesh_seg_length_mismatch")
            else:
                bad = int((m.tri_label != ann.labels[m.tri_face]).sum())
                if bad:
                    issues.append(f"mesh_seg_mismatch:{bad}")
    ann.issues = issues
    return issues


FATAL_ANNOTATION_ISSUES = ("labels_empty", "label_out_of_range", "fidx_length_mismatch",
                           "fidx_out_of_range", "mesh_seg_length_mismatch")


def is_fatal(issue: str) -> bool:
    return issue.split(":")[0] in FATAL_ANNOTATION_ISSUES
