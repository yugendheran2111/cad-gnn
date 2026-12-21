"""Per-part alignment: structural checks, colour candidates, geometric evidence, resolution.

:func:`align_part` takes an imported part (Stage 03 reader + topology, canonical face
order), its annotation files and, optionally, its Stage 04 bundle (the graph the labels
will be attached to), and returns an :class:`AlignmentResult` holding plain data only.
Operation labels are used for the final label assignment and the annotation consistency
check, never to choose a correspondence.
"""

from __future__ import annotations

import io
import math
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from cad_gnn.alignment.annotations import (
    MESH_TO_MM,
    PartAnnotation,
    is_fatal,
    validate_annotation,
)
from cad_gnn.alignment.geometry import (
    boxes_overlap,
    chord_allowance,
    pair_evidence,
    reference_faces,
    tessellate_faces,
)
from cad_gnn.alignment.labels import decode_arrays
from cad_gnn.alignment.resolve import THRESHOLDS, Resolution, Thresholds, resolve
from cad_gnn.cad.step_io import color_to_bytes, decode_face_index_candidates

ALIGNMENT_VERSION = "1.0"
LINEAR_DEFLECTION = 5e-4  # CAD tessellation deflection, fraction of L
ANGULAR_DEFLECTION = 0.25  # rad
CAD_TRIANGLE_BUDGET = 100_000  # above this the part is re-meshed coarser (flagged)
MAX_LINEAR_DEFLECTION = 4e-3  # fraction of L, upper bound of the coarser re-mesh
PAIR_MARGIN = 0.02  # bbox prefilter margin (fraction of L); must be >= max_residual

EVIDENCE_KEYS = ("residual", "vert_q", "fwd_q", "rev_q", "residual_max", "normal_cos",
                 "area_ratio")


@dataclass
class AlignmentResult:
    part_id: str
    status: str
    fusion_face_id: np.ndarray  # int64 [n_ocp], -1 = unresolved
    labels: np.ndarray  # int64 [n_ocp] verified class per OCP face, -1 = unresolved
    record: dict[str, Any]
    face_evidence: dict[str, np.ndarray] = field(default_factory=dict)  # final pairs
    pairs: dict[str, np.ndarray] = field(default_factory=dict)  # all evaluated pairs

    @property
    def verified(self) -> bool:
        return self.status.startswith("verified")

    def to_bytes(self) -> bytes:
        buf = io.BytesIO()
        arrays = {"fusion_face_id": self.fusion_face_id.astype(np.int32),
                  "labels": self.labels.astype(np.int16)}
        arrays.update({f"face_{k}": v.astype(np.float32) for k, v in self.face_evidence.items()})
        arrays.update({f"pair_{k}": v for k, v in self.pairs.items()})
        np.savez_compressed(buf, **arrays)
        return buf.getvalue()

    @staticmethod
    def arrays_from_bytes(blob: bytes) -> dict[str, np.ndarray]:
        return decode_arrays(blob)


def colour_candidates(colors: list | None, n: int) -> list[list[int] | None]:
    """Decoded Fusion index candidates per OCP face (``None`` = no colour)."""
    if colors is None:
        return [None] * n
    out: list[list[int] | None] = []
    for c in colors:
        if c is None:
            out.append(None)
            continue
        try:
            out.append(decode_face_index_candidates(color_to_bytes(c)))
        except ValueError:
            out.append([])
    return out


def graph_crosscheck(faces: list, bundle: Any, length: float,
                     th: Thresholds) -> tuple[list[str], dict[str, Any]]:
    """Prove that OCP face ``i`` of this import is node ``i`` of the Stage 05 graph.

    Recomputes the Stage 04 per-face diagnostics ``area_mm2`` and ``centroid_*_mm`` with
    the same function (``features.geometry.face_area_centroid``) and requires them to
    agree with the stored bundle for every face (relative tolerance
    ``graph_area_tolerance`` on area, ``graph_centroid_tolerance * L`` on the centroid;
    identical code and input make them equal up to floating-point noise).
    """
    from cad_gnn.features.geometry import face_area_centroid
    from cad_gnn.features.schema import SCHEMA

    if bundle.num_faces != len(faces):
        return [f"graph_nodes={bundle.num_faces}!=ocp_faces={len(faces)}"], {}
    nd = {k: i for i, k in enumerate(SCHEMA.node_diagnostics)}
    g_area = bundle.node_diagnostics[:, nd["area_mm2"]].astype(np.float64)
    g_cen = bundle.node_diagnostics[:, [nd["centroid_x_mm"], nd["centroid_y_mm"],
                                        nd["centroid_z_mm"]]].astype(np.float64)
    bad = 0
    worst_c = worst_a = 0.0
    for i, face in enumerate(faces):
        area, cen = face_area_centroid(face)
        da = abs(area - g_area[i]) / max(abs(g_area[i]), 1e-12)
        # Stage 04 stores NaN centroids for faces it masks (non-positive area)
        dc = (float(np.linalg.norm(cen - g_cen[i])) / length
              if np.isfinite(g_cen[i]).all() else 0.0)
        if not (np.isfinite(dc) and np.isfinite(da)):
            dc = da = math.inf
        worst_c, worst_a = max(worst_c, dc), max(worst_a, da)
        if dc > th.graph_centroid_tolerance or da > th.graph_area_tolerance:
            bad += 1
    if bad:
        return [f"graph_face_geometry_mismatch={bad}"], {"graph_max_centroid_dev": worst_c,
                                                         "graph_max_area_dev": worst_a}
    return [], {"graph_max_centroid_dev": worst_c, "graph_max_area_dev": worst_a}


def align_part(part_id: str, shape: Any, topo: Any, colors: list | None,
               ann: PartAnnotation, num_classes: int, bundle: Any = None,
               th: Thresholds = THRESHOLDS, mesh_to_mm: float = MESH_TO_MM,
               candidates: list[list[int] | None] | None = None) -> AlignmentResult:
    """Align one part. ``shape``/``topo`` come from the Stage 03 reader (canonical order).

    ``candidates`` overrides the colour-decoded candidates (tests / diagnostics only).
    """
    from cad_gnn.features.geometry import bounding_box

    t0 = time.perf_counter()
    n = topo.num_faces
    rec: dict[str, Any] = {"part_id": part_id, "ocp_faces": n,
                           "annotated_faces": ann.num_faces,
                           "timeline_faces": ann.timeline_faces,
                           "alignment_version": ALIGNMENT_VERSION,
                           "thresholds_version": th.version}
    unresolved = np.full(n, -1, np.int64)

    def finish(res: Resolution, face_ev: dict | None = None,
               pairs: dict | None = None) -> AlignmentResult:
        rec.update(status=res.status, flags=";".join(res.flags),
                   reasons=";".join(res.reasons),
                   ambiguous_faces=len(res.ambiguous_faces),
                   unsupported_faces=len(res.unsupported_faces), **res.stats)
        labels = np.full(n, -1, np.int64)
        if res.verified:
            fid = res.fusion_of_ocp
            labels = ann.labels[fid]
            naive = ann.labels[np.arange(n)]
            rec.update(
                index_changes=int((fid != np.arange(n)).sum()),
                label_changes=int((labels != naive).sum()),
                class_histogram_preserved=bool(
                    (np.bincount(labels, minlength=num_classes)
                     == np.bincount(ann.labels, minlength=num_classes)).all()),
                inverse_ok=bool((np.sort(fid) == np.arange(n)).all()),
            )
        rec["t_align"] = round(time.perf_counter() - t0, 4)
        return AlignmentResult(part_id, res.status, res.fusion_of_ocp, labels, rec,
                               face_ev or {}, pairs or {})

    # 1. annotation / reference structure ------------------------------------------
    issues = validate_annotation(ann, num_classes)
    rec["annotation_issues"] = ";".join(issues)
    if ann.mesh is not None:
        rec["reference_triangles"] = ann.mesh.num_triangles
    fatal = [i for i in issues if is_fatal(i) or i.startswith(("mesh_seg_mismatch",
                                                                "timeline_count"))]
    if fatal:
        return finish(Resolution("invalid_annotation", unresolved, reasons=fatal))
    if ann.mesh is None or "mesh_empty" in issues:
        return finish(Resolution("missing_reference", unresolved, reasons=issues))
    if n != ann.num_faces:
        return finish(Resolution("count_mismatch", unresolved,
                                 reasons=[f"ocp_faces={n}!=annotated_faces={ann.num_faces}"]))

    # 2. geometry preparation --------------------------------------------------------
    lo, hi, _ = bounding_box(shape)
    length = float(np.linalg.norm(hi - lo))
    rec["length_scale_mm"] = length
    mesh_v = ann.mesh.vertices * mesh_to_mm
    ext_cad = hi - lo
    ext_ref = mesh_v.max(axis=0) - mesh_v.min(axis=0)
    ax = int(np.argmax(ext_cad))
    scale_ratio = float(ext_cad[ax] / ext_ref[ax]) if ext_ref[ax] > 0 else math.inf
    rec["scale_ratio"] = scale_ratio  # 1.0 when the mesh is in OCP millimetres
    blocking: list[tuple[str, list[str], list[str]]] = []  # (status, reasons, flags)
    if bundle is not None:
        # before tessellation: OCC mass properties of some invalid faces change once a
        # triangulation is attached, and Stage 04 computed them on the bare shape
        g_issues, g_stats = graph_crosscheck(topo.faces, bundle, length, th)
        rec.update(g_stats)
        if g_issues:
            blocking.append(("graph_mismatch", g_issues, []))
    t1 = time.perf_counter()
    tess = tessellate_faces(shape, topo.faces, topo.face_orientations,
                            LINEAR_DEFLECTION * length, ANGULAR_DEFLECTION)
    n_tri = int(sum(len(f) for f in tess.faces))
    deflection = LINEAR_DEFLECTION
    coarse = False
    if n_tri > CAD_TRIANGLE_BUDGET:
        # e.g. finely curved B-spline faces: re-mesh coarser so evidence stays bounded;
        # the coarser deflection raises the residual floor, so the part is flagged
        from OCP.BRepTools import BRepTools

        deflection = min(LINEAR_DEFLECTION * n_tri / CAD_TRIANGLE_BUDGET,
                         MAX_LINEAR_DEFLECTION)
        BRepTools.Clean_s(shape)
        tess = tessellate_faces(shape, topo.faces, topo.face_orientations,
                                deflection * length, ANGULAR_DEFLECTION)
        coarse = True
        rec["cad_triangles_fine"] = n_tri
    rec["cad_triangles"] = int(sum(len(f) for f in tess.faces))
    rec["cad_deflection_of_L"] = deflection
    rec["t_tessellate"] = round(time.perf_counter() - t1, 4)
    refs = reference_faces(mesh_v, ann.mesh.triangles, ann.mesh.tri_face, n)

    # Pre-resolution checks are recorded, and evidence is still computed for diagnostics;
    # a failed check overrides the resolution status afterwards.
    if abs(scale_ratio - 1.0) > th.scale_tolerance:
        blocking.append(("geometry_mismatch", [f"scale_ratio={scale_ratio:.4f}"],
                         ["scale_mismatch"]))
    no_ref = [k for k in range(n) if len(refs[k]) == 0]
    no_cad = list(tess.empty_faces)
    rec["faces_without_reference"] = len(no_ref)
    rec["faces_without_cad_triangles"] = len(no_cad)
    if no_ref or no_cad:
        blocking.append(("insufficient_evidence",
                         [f"fusion_faces_without_reference_triangles={no_ref}",
                          f"ocp_faces_without_tessellation={no_cad}"], []))

    # 3. candidates and evidence -----------------------------------------------------
    cands = candidates if candidates is not None else colour_candidates(colors, n)
    t2 = time.perf_counter()
    allow = [chord_allowance(r) for r in refs]
    cb = [f.bounds() for f in tess.faces]
    rb = [r.bounds() for r in refs]
    margin = PAIR_MARGIN * length
    todo: set[tuple[int, int]] = set()
    for i in range(n):
        for k in range(n):
            if boxes_overlap(cb[i][0], cb[i][1], rb[k][0], rb[k][1], margin):
                todo.add((i, k))
        for k in cands[i] or ():
            if 0 <= k < n:
                todo.add((i, k))
    evidence: dict[tuple[int, int], dict[str, float]] = {}
    for i, k in sorted(todo):
        # early rejection at the support threshold: a rejected pair can never be supported
        evidence[(i, k)] = pair_evidence(tess.faces[i], refs[k], allow[k], length,
                                         th.max_residual)
    rec["pairs_evaluated"] = len(evidence)
    rec["pairs_early_rejected"] = int(sum(e["early_reject"] for e in evidence.values()))
    rec["t_evidence"] = round(time.perf_counter() - t2, 4)

    res = resolve(n, ann.num_faces, cands, evidence, th)
    if coarse:
        res.flags.append("coarse_tessellation")
    if res.verified:
        rec["geometric_mapping_found"] = True
    if blocking:
        status, reasons, flags = blocking[0]
        res = Resolution(status, unresolved,
                         flags=res.flags + [f for b in blocking for f in b[2]],
                         reasons=[r for b in blocking for r in b[1]] + res.reasons,
                         stats=res.stats)

    # 4. diagnostics -----------------------------------------------------------------
    keys = sorted(evidence)
    pairs = {"i": np.array([p[0] for p in keys], np.int32),
             "k": np.array([p[1] for p in keys], np.int32)}
    for key in ("residual", "normal_cos"):
        pairs[key] = np.array([evidence[p][key] for p in keys], np.float32)
    face_ev: dict[str, np.ndarray] = {}
    if res.verified:
        for key in EVIDENCE_KEYS:
            face_ev[key] = np.array([evidence[(i, int(res.fusion_of_ocp[i]))][key]
                                     for i in range(n)], np.float64)
        rec["median_final_residual"] = float(np.median(face_ev["residual"]))
        rec["min_final_normal_cos"] = float(np.nanmin(face_ev["normal_cos"]))
        rec["final_area_ratio_min"] = float(np.nanmin(face_ev["area_ratio"]))
        rec["final_area_ratio_max"] = float(np.nanmax(face_ev["area_ratio"]))
        # margin: best residual of any *other* evaluated pair in each row (diagnostic)
        alt = np.full(n, math.inf)
        for (i, k), e in evidence.items():
            if k != res.fusion_of_ocp[i]:
                alt[i] = min(alt[i], e["residual"])
        face_ev["alt_residual"] = alt
        rec["min_alt_residual"] = float(alt.min()) if n else math.inf
    rec["colour_identity"] = bool(all(c is not None and len(c) == 1 and c[0] == i
                                      for i, c in enumerate(cands)))
    return finish(res, face_ev, pairs)
