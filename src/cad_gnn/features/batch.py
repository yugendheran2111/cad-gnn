"""Worker task for dataset-wide feature extraction (reuses the Stage 03 batch runner).

``process_features`` runs in a spawned worker initialised by
``cad_gnn.cad.batch_validation.init_worker`` (ZIP opened once, one reusable temp STEP file
per worker) and is passed to ``batch_validation.Runner`` via ``func``, so crash/timeout
isolation is identical to Stage 03. It returns plain data only: a JSON-able record and
the bundle as compressed ``.npz`` bytes (never live OCP objects).
"""

from __future__ import annotations

import os
import time
import traceback
from typing import Any


def process_features(part_id: str, rel_step: str, expected_faces: int | None,
                     with_colors: bool = True, check_geometry: bool = True) -> dict[str, Any]:
    """Import, extract topology and features for one part.

    ``with_colors`` keeps the XCAF reader so the canonical face order is produced by
    exactly the Stage 03 code path; colours are only used for the diagnostic face-order
    check and never become features.
    """
    from cad_gnn.cad.batch_validation import _materialise
    from cad_gnn.cad.step_io import color_order_from_colors
    from cad_gnn.cad.step_reader import StepReadError, read_step
    from cad_gnn.cad.topology import extract_topology
    from cad_gnn.cad.topology_checks import brepcheck_valid
    from cad_gnn.features.extract import FeatureError, extract_features

    row: dict[str, Any] = {"part_id": part_id, "expected_faces": expected_faces,
                           "worker_pid": os.getpid()}
    t0 = time.perf_counter()
    try:
        path, nbytes = _materialise(rel_step)
        t1 = time.perf_counter()
        imp = read_step(path, with_colors=with_colors)
        t2 = time.perf_counter()
        topo = extract_topology(imp.shape, part_id)
        t3 = time.perf_counter()
        extra: dict[str, Any] = {"length_scale_to_mm": imp.length_scale_to_mm,
                                 "file_length_units": imp.file_length_units}
        if check_geometry:
            extra["brepcheck_valid"] = brepcheck_valid(topo)
        if imp.face_colors is not None:
            c = color_order_from_colors(imp.face_colors)
            extra["color_order_mismatches"] = c["mismatches"]  # includes uncoloured faces
            extra["color_uncoloured"] = c["uncoloured"]
        bundle = extract_features(topo, extra_metadata=extra)
        t4 = time.perf_counter()
        problems = bundle.validate()
        blob = bundle.to_bytes()
    except StepReadError as exc:
        row.update(status="import_failed", errors=f"import:{exc}",
                   t_total=round(time.perf_counter() - t0, 4))
        return row
    except FeatureError as exc:
        row.update(status="feature_failed", errors=f"feature:{exc}",
                   t_total=round(time.perf_counter() - t0, 4))
        return row
    except Exception as exc:  # noqa: BLE001 - isolate any failure to this part
        tb = traceback.format_exc(limit=3).strip().splitlines()[-1]
        row.update(status="exception", errors=f"{type(exc).__name__}:{exc}|{tb}",
                   t_total=round(time.perf_counter() - t0, 4))
        return row

    import numpy as np

    from cad_gnn.features.schema import SCHEMA

    meta = bundle.metadata
    n_valid = bundle.node_valid
    e_valid = bundle.edge_valid
    nc = {f.name: i for i, f in enumerate(SCHEMA.node)}
    ec = {f.name: i for i, f in enumerate(SCHEMA.edge)}
    ed = {k: i for i, k in enumerate(SCHEMA.edge_diagnostics)}
    disc = bundle.edge_diagnostics[:, ed["max_ref_discrepancy_rad"]]
    row.update(
        faces_normal_invalid=int((bundle.node_features[:, nc["normal_valid"]] == 0).sum()),
        faces_curvature_invalid=int((bundle.node_features[:, nc["curvature_valid"]] == 0)
                                    .sum()),
        edges_dihedral_invalid=int((bundle.edge_features[:, ec["dihedral_valid"]] == 0).sum()),
        edges_uv_projection=int(np.nansum(bundle.edge_diagnostics[:,
                                                                  ed["uv_projection_used"]])),
        max_ref_discrepancy_rad=float(np.nanmax(disc)) if np.isfinite(disc).any() else None,
    )
    row.update(
        status="ok" if not problems else "invalid_bundle",
        errors=";".join(problems),
        file_bytes=nbytes,
        num_faces=bundle.num_faces,
        num_shared_edges=bundle.num_edges,
        face_count_match=expected_faces is None or expected_faces == bundle.num_faces,
        **{k: meta[k] for k in ("num_edges_total", "num_seam_edges", "num_degenerate_edges",
                                "num_boundary_edges", "num_non_manifold_edges", "num_shells",
                                "num_solids", "isolated_faces", "multi_edge_face_pairs",
                                "length_scale_mm", "total_area_mm2", "zero_area_faces",
                                "edges_orientation_not_opposite",
                                "shared_edges_seam_on_a_face", "bbox_optimal")},
        brepcheck_valid=meta.get("brepcheck_valid"),
        color_order_mismatches=meta.get("color_order_mismatches"),
        color_uncoloured=meta.get("color_uncoloured"),
        node_invalid_values=int((~n_valid).sum()),
        edge_invalid_values=int((~e_valid).sum()),
        sample_methods=meta["sample_methods"],
        convexity_counts=meta["convexity_counts"],
        bundle_bytes=len(blob),
        t_stage=round(t1 - t0, 4), t_read=round(t2 - t1, 4),
        t_topology=round(t3 - t2, 4), t_features=round(t4 - t3, 4),
        t_total=round(time.perf_counter() - t0, 4),
        **{f"t_{k.removeprefix('t_')}": v for k, v in meta["timing"].items()},
    )
    row["bundle"] = blob
    return row
