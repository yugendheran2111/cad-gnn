"""STEP -> topology -> v1.1.0 features -> render tessellation, as plain picklable data.

``process_step`` is the unit of work that may touch unstable native OCP code. The viewer
runs it in a separate process (see :mod:`cad_gnn.viewer.workers`), so a crash in OCP
cannot take the application down. Only geometry is read: no colours, labels, reference
meshes or dataset identifiers are used.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

STEP_SUFFIXES = (".step", ".stp")
MAX_FILE_BYTES = 512 * 1024 * 1024


class CadProcessingError(RuntimeError):
    """Actionable failure while reading or processing a CAD file."""


@dataclass
class CadPayload:
    path: str
    name: str
    file_bytes: int
    bundle_bytes: bytes
    points: np.ndarray
    triangles: np.ndarray
    tri_face: np.ndarray
    edge_points: np.ndarray
    edge_offsets: np.ndarray
    edge_ids: np.ndarray
    edge_is_seam: np.ndarray
    face_edge_ptr: np.ndarray     # (n + 1,) offsets into face_edge_ids
    face_edge_ids: np.ndarray     # distinct CAD edges bounding each face
    unmeshed_faces: list[int]
    dropped_degenerate: int
    diag: float
    info: dict[str, Any]
    timings_ms: dict[str, float]
    warnings: list[str] = field(default_factory=list)


def check_step_path(path: str | Path) -> Path:
    p = Path(path)
    if not p.exists():
        raise CadProcessingError(f"File not found: {p}")
    if p.is_dir():
        raise CadProcessingError(f"{p.name} is a folder; choose a .step or .stp file.")
    if p.suffix.lower() not in STEP_SUFFIXES:
        raise CadProcessingError(f"{p.name}: unsupported file type '{p.suffix}'. "
                                 "Open a STEP file (.step or .stp).")
    size = p.stat().st_size
    if size == 0:
        raise CadProcessingError(f"{p.name} is empty (0 bytes).")
    if size > MAX_FILE_BYTES:
        raise CadProcessingError(f"{p.name} is larger than {MAX_FILE_BYTES >> 20} MB.")
    with open(p, "rb") as fh:
        head = fh.read(256).lstrip()
    if not head.upper().startswith(b"ISO-10303-21"):
        raise CadProcessingError(f"{p.name} is not a STEP Part 21 file (missing the "
                                 "ISO-10303-21 header). Export it from CAD as AP203/AP214/AP242.")
    return p


def process_step(path: str | Path, quality: str = "standard") -> CadPayload:
    """Read one STEP file and return everything the viewer needs except predictions."""
    from cad_gnn.cad.step_reader import StepReadError, read_step
    from cad_gnn.cad.topology import TopologyError, extract_topology
    from cad_gnn.features.extract import FeatureError, extract_features
    from cad_gnn.visualization.cad_mesh import bbox_diagonal, discretize_edges, tessellate_faces

    p = check_step_path(path)
    t: dict[str, float] = {}
    t0 = time.perf_counter()
    try:
        imp = read_step(p)
    except StepReadError as exc:
        raise CadProcessingError(f"{p.name}: the STEP reader rejected the file ({exc}).") \
            from exc
    t["step_import"] = time.perf_counter() - t0
    if imp.shape is None or imp.shape.IsNull():
        raise CadProcessingError(f"{p.name}: the file contains no geometry.")
    t0 = time.perf_counter()
    try:
        topo = extract_topology(imp.shape, p.stem)
    except TopologyError as exc:
        raise CadProcessingError(f"{p.name}: invalid B-Rep topology ({exc}).") from exc
    if topo.num_faces == 0:
        raise CadProcessingError(f"{p.name}: no B-Rep faces (wireframe or point data only). "
                                 "The model needs a solid or surface model.")
    t["topology"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    try:
        bundle = extract_features(topo)
    except FeatureError as exc:
        raise CadProcessingError(f"{p.name}: feature extraction failed ({exc}).") from exc
    t["features"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    diag = bbox_diagonal(imp.shape)
    mesh = tessellate_faces(imp.shape, topo.faces, quality, diag)
    lines = discretize_edges(topo.edges, None, diag, quality)
    t["tessellation"] = time.perf_counter() - t0
    warnings = list(imp.warnings)
    if imp.length_scale_to_mm is None:
        warnings.append("Length units are unknown or mixed: areas are shown without mm².")
    if mesh.unmeshed_faces:
        warnings.append(f"{len(mesh.unmeshed_faces)} face(s) could not be tessellated; they "
                        "are predicted but cannot be shown or picked.")
    info = {
        "faces": topo.num_faces, "cad_edges": topo.num_edges,
        "shared_edges": int(bundle.num_edges), "solids": topo.num_solids,
        "shells": topo.num_shells, "length_units": imp.file_length_units,
        "length_scale_to_mm": imp.length_scale_to_mm, "read_status": imp.read_status,
        "isolated_faces": int(sum(1 for n in topo.face_neighbors if not n)),
        "parallel_edge_pairs": int(topo.multi_edge_face_pairs()),
        "process_id": os.getpid(),
    }
    return CadPayload(
        path=str(p), name=p.name, file_bytes=p.stat().st_size,
        bundle_bytes=bundle.to_bytes(), points=mesh.points.astype(np.float32),
        triangles=mesh.triangles, tri_face=mesh.tri_face,
        edge_points=lines.points.astype(np.float32), edge_offsets=lines.offsets,
        edge_ids=lines.edge_ids,
        edge_is_seam=np.asarray(topo.edge_is_seam, dtype=bool),
        face_edge_ptr=np.cumsum([0] + [len(e) for e in topo.face_edges]).astype(np.int64),
        face_edge_ids=np.asarray([i for e in topo.face_edges for i in e], dtype=np.int32),
        unmeshed_faces=mesh.unmeshed_faces, dropped_degenerate=mesh.dropped_degenerate,
        diag=float(diag), info=info, timings_ms={k: 1000 * v for k, v in t.items()},
        warnings=warnings)
