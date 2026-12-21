"""Worker task for dataset-wide label alignment (reuses the Stage 03 batch runner).

Runs in a spawned worker initialised by ``cad_gnn.cad.batch_validation.init_worker`` (ZIP
opened once, one reusable temp STEP file per worker); crash and timeout isolation come from
``batch_validation.Runner``. The worker reads the STEP (Stage 03 XCAF path, so the face
order is canonical), the annotation and reference-mesh members, and the part's Stage 04
bundle (read-only) for the graph cross-check. Only plain data is returned.
"""

from __future__ import annotations

import os
import sqlite3
import time
import traceback
from pathlib import Path
from typing import Any

_STORE: dict[str, sqlite3.Connection] = {}


def read_member(rel_path: str) -> str | None:
    """Text of a dataset member (ZIP or directory source); ``None`` if absent."""
    from cad_gnn.cad.batch_validation import _W, TOP_DIR

    if _W["source"] == "zip":
        try:
            return _W["zip"].read(f"{TOP_DIR}/{rel_path}").decode("utf-8")
        except KeyError:
            return None
    p = Path(_W["root"]) / rel_path
    return p.read_text(encoding="utf-8") if p.exists() else None


def _bundle(store_path: str | None, part_id: str) -> Any:
    from cad_gnn.features.bundle import FeatureBundle

    if not store_path:
        return None
    con = _STORE.get(store_path)
    if con is None:
        con = sqlite3.connect(f"file:{Path(store_path).as_posix()}?mode=ro", uri=True)
        _STORE[store_path] = con
    row = con.execute("SELECT bundle FROM parts WHERE part_id = ?", (part_id,)).fetchone()
    return FeatureBundle.from_bytes(row[0]) if row and row[0] is not None else None


def load_annotation(part_id: str) -> Any:
    from cad_gnn.alignment.annotations import (
        AnnotationError,
        PartAnnotation,
        load_reference_mesh,
        parse_int_lines,
    )
    from cad_gnn.datasets.fusion_gallery import timeline_face_count_text

    seg = read_member(f"breps/seg/{part_id}.seg")
    if seg is None:
        raise AnnotationError("missing breps/seg file")
    ann = PartAnnotation(part_id, parse_int_lines(seg, "seg"))
    tl = read_member(f"timeline_info/{part_id}.json")
    if tl is not None:
        ann.timeline_faces = timeline_face_count_text(tl)
    obj = read_member(f"meshes/{part_id}.obj")
    fidx = read_member(f"meshes/{part_id}.fidx")
    if obj is not None and fidx is not None:
        ann.mesh = load_reference_mesh(obj, fidx, read_member(f"meshes/{part_id}.seg"))
    return ann


def process_alignment(part_id: str, rel_step: str, expected_faces: int | None, *,
                      num_classes: int, feature_store: str | None = None) -> dict[str, Any]:
    """Align one part; returns the JSON-able record plus the result blob (``blob``).

    ``num_classes`` comes from the official ``segment_names.json`` (never hardcoded).
    """
    from cad_gnn.alignment.align import align_part
    from cad_gnn.alignment.annotations import AnnotationError
    from cad_gnn.cad.batch_validation import _materialise
    from cad_gnn.cad.step_reader import StepReadError, read_step
    from cad_gnn.cad.topology import extract_topology

    row: dict[str, Any] = {"part_id": part_id, "expected_faces": expected_faces,
                           "worker_pid": os.getpid()}
    t0 = time.perf_counter()
    try:
        try:
            ann = load_annotation(part_id)
        except (AnnotationError, ValueError) as exc:
            row.update(status="invalid_annotation", reasons=f"annotation:{exc}",
                       t_total=round(time.perf_counter() - t0, 4))
            return row
        t1 = time.perf_counter()
        path, _ = _materialise(rel_step)
        imp = read_step(path, with_colors=True)
        topo = extract_topology(imp.shape, part_id)
        t2 = time.perf_counter()
        bundle = _bundle(feature_store, part_id)
        if feature_store and bundle is None:
            row.update(status="graph_mismatch", reasons="no_stage04_bundle",
                       t_total=round(time.perf_counter() - t0, 4))
            return row
        res = align_part(part_id, imp.shape, topo, imp.face_colors, ann, num_classes,
                         bundle)
    except StepReadError as exc:
        row.update(status="failed", reasons=f"import:{exc}",
                   t_total=round(time.perf_counter() - t0, 4))
        return row
    except Exception as exc:  # noqa: BLE001 - isolate any failure to this part
        tb = traceback.format_exc(limit=3).strip().splitlines()[-1]
        row.update(status="failed", reasons=f"{type(exc).__name__}:{exc}|{tb}",
                   t_total=round(time.perf_counter() - t0, 4))
        return row
    row.update(res.record)
    if bundle is not None:
        meta = bundle.metadata
        row.update(brepcheck_valid=meta.get("brepcheck_valid"),
                   num_shells=meta.get("num_shells"),
                   zero_area_faces=meta.get("zero_area_faces"))
    row.update(t_load_annotation=round(t1 - t0, 4), t_import=round(t2 - t1, 4),
               t_total=round(time.perf_counter() - t0, 4))
    row["blob"] = res.to_bytes()
    return row
