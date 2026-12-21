"""Face (node) and shared-edge feature extraction on top of Stage 03 ``BRepTopology``.

``extract_features(topo)`` returns a :class:`FeatureBundle` whose rows correspond exactly
to canonical Stage 03 face ids and to every distinct shared, non-degenerate manifold edge
(two distinct incident faces). Seam and degenerate edges never become graph edges; they
remain visible through face diagnostics (seam counts) and bundle metadata.

All measurements are computed in float64 and converted to float32 only for the model
matrices. Unmeasurable values are stored as 0 with ``valid = False`` (and, where the
schema defines one, a model-visible flag column); nothing is silently imputed.
"""

from __future__ import annotations

import math
import time
from collections import Counter
from typing import Any

import numpy as np
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve
from OCP.BRepTools import BRepTools
from OCP.TopAbs import TopAbs_EDGE, TopAbs_WIRE
from OCP.TopExp import TopExp_Explorer
from OCP.TopoDS import TopoDS, TopoDS_Edge

from cad_gnn.cad.topology import BRepTopology
from cad_gnn.features.bundle import FeatureBundle
from cad_gnn.features.geometry import (
    OrientedSurface,
    bounding_box,
    curve_type_index,
    dihedral_samples,
    edge_length,
    face_area_centroid,
    representative_sample,
    surface_type_index,
)
from cad_gnn.features.schema import (
    ANGLE_TOL_RAD,
    CONVEXITY,
    CURVE_TYPES,
    MIN_AREA_MM2,
    MIN_LENGTH_MM,
    SCHEMA,
    SURFACE_TYPES,
    FeatureSchema,
)


class FeatureError(RuntimeError):
    """Part-level failure (e.g. zero length scale); the part gets no bundle."""


def classify_convexity(thetas: list[float], tol: float = ANGLE_TOL_RAD) -> str:
    """convex / concave / smooth / unknown from per-sample turning angles."""
    if not thetas:
        return "unknown"
    th = np.asarray(thetas)
    if np.all(np.abs(th) <= tol):
        return "smooth"
    mean = math.atan2(float(np.sin(th).mean()), float(np.cos(th).mean()))
    if mean > tol and np.all(th >= -tol):
        return "convex"
    if mean < -tol and np.all(th <= tol):
        return "concave"
    return "unknown"  # sign changes along the edge (mixed convexity)


def circular_spread(angles: np.ndarray | list[float]) -> float:
    """Length of the shortest arc (radians) covering all ``angles`` on the circle.

    Equals ``2*pi - largest gap`` between circularly sorted angles, so +179 deg and
    -179 deg give 2 deg (not 358 deg); one sample or identical samples give 0.
    """
    a = np.sort(np.mod(np.asarray(angles, dtype=np.float64), 2 * math.pi))
    if a.size < 2:
        return 0.0
    gaps = np.diff(a, append=a[0] + 2 * math.pi)
    return float(max(2 * math.pi - gaps.max(), 0.0))


def _oriented_instances(topo: BRepTopology) -> tuple[dict[tuple[int, int], TopoDS_Edge],
                                                     list[int]]:
    """First oriented instance of every (face, edge) and the wire count per face."""
    inst: dict[tuple[int, int], TopoDS_Edge] = {}
    wires: list[int] = []
    occ_iter = iter(topo.occurrences)
    for fi, face in enumerate(topo.faces):
        nw = 0
        wexp = TopExp_Explorer(face, TopAbs_WIRE)
        while wexp.More():
            eexp = TopExp_Explorer(wexp.Current(), TopAbs_EDGE)
            while eexp.More():
                occ = next(occ_iter)  # same traversal order as Stage 03 extraction
                if occ.face != fi:
                    raise FeatureError("edge occurrence order differs from topology")
                inst.setdefault((fi, occ.edge), TopoDS.Edge_s(eexp.Current()))
                eexp.Next()
            nw += 1
            wexp.Next()
        wires.append(nw)
    return inst, wires


def extract_features(topo: BRepTopology, schema: FeatureSchema = SCHEMA,
                     extra_metadata: dict[str, Any] | None = None) -> FeatureBundle:
    """Compute the schema's node/edge features for one part (read-only on the shape)."""
    t_start = time.perf_counter()
    nf, F, E = topo.num_faces, schema.node_dim, schema.edge_dim
    if nf == 0:
        raise FeatureError("part has no faces")
    col_n = {f.name: i for i, f in enumerate(schema.node)}
    col_e = {f.name: i for i, f in enumerate(schema.edge)}
    dn = {k: i for i, k in enumerate(schema.node_diagnostics)}
    de = {k: i for i, k in enumerate(schema.edge_diagnostics)}

    bmin, bmax, bbox_optimal = bounding_box(topo.shape)
    L = float(np.linalg.norm(bmax - bmin))
    if not (math.isfinite(L) and L > MIN_LENGTH_MM):
        raise FeatureError(f"degenerate length scale L={L}")
    centre = 0.5 * (bmin + bmax)

    inst, wire_counts = _oriented_instances(topo)
    X = np.zeros((nf, F), np.float64)
    V = np.ones((nf, F), bool)
    D = np.full((nf, len(dn)), np.nan, np.float64)

    # ------------------------------------------------------------------ faces
    surfaces: list[OrientedSurface] = []
    areas = np.zeros(nf)
    centroids = np.zeros((nf, 3))
    for fi, face in enumerate(topo.faces):
        surf = OrientedSurface(face)
        surfaces.append(surf)
        a, c = face_area_centroid(face)
        areas[fi], centroids[fi] = a, c
    area_ok = np.isfinite(areas) & (areas > MIN_AREA_MM2)
    total_area = float(areas[area_ok].sum())
    if not total_area > MIN_AREA_MM2:
        raise FeatureError("part has zero total surface area")
    t_faces0 = time.perf_counter()

    sample_methods: Counter[int] = Counter()
    for fi, (face, surf) in enumerate(zip(topo.faces, surfaces, strict=True)):
        X[fi, col_n[f"surf_{SURFACE_TYPES[surface_type_index(surf.adaptor)]}"]] = 1.0
        D[fi, dn["area_mm2"]] = areas[fi]
        D[fi, dn["orientation"]] = int(face.Orientation())
        if area_ok[fi]:
            X[fi, col_n["area_fraction"]] = areas[fi] / total_area
            X[fi, col_n["area_over_diag2"]] = areas[fi] / L**2
            rel = (centroids[fi] - centre) / L
            X[fi, [col_n["centroid_x"], col_n["centroid_y"], col_n["centroid_z"]]] = rel
            D[fi, [dn["centroid_x_mm"], dn["centroid_y_mm"], dn["centroid_z_mm"]]] = \
                centroids[fi]
        else:
            for k in ("area_fraction", "area_over_diag2", "centroid_x", "centroid_y",
                      "centroid_z"):
                V[fi, col_n[k]] = False

        sample, method = representative_sample(surf, areas[fi])
        sample_methods[method] += 1
        D[fi, dn["sample_method"]] = method
        normal_cols = [col_n["normal_x"], col_n["normal_y"], col_n["normal_z"]]
        curv_cols = [col_n["curv_min_scaled"], col_n["curv_max_scaled"]]
        if sample is not None and sample.normal is not None:
            X[fi, normal_cols] = sample.normal
            X[fi, col_n["normal_valid"]] = 1.0
            D[fi, [dn["point_x_mm"], dn["point_y_mm"], dn["point_z_mm"]]] = sample.point
            D[fi, dn["point_u"]], D[fi, dn["point_v"]] = sample.u, sample.v
        else:
            V[fi, normal_cols] = False
        if sample is not None and sample.curvature is not None:
            kmin, kmax = sample.curvature
            X[fi, curv_cols] = [math.asinh(kmin * L), math.asinh(kmax * L)]
            X[fi, col_n["curvature_valid"]] = 1.0
            D[fi, dn["k_min_per_mm"]], D[fi, dn["k_max_per_mm"]] = kmin, kmax
        else:
            V[fi, curv_cols] = False

    # local topology
    seam_edges: list[set[int]] = [set() for _ in range(nf)]
    for o in topo.occurrences:
        if o.is_seam:
            seam_edges[o.face].add(o.edge)
    for fi, face in enumerate(topo.faces):
        n_wires = wire_counts[fi]
        outer = BRepTools.OuterWire_s(face)
        n_inner = max(n_wires - (0 if outer.IsNull() else 1), 0)
        counts = {"num_edges": len(topo.face_edges[fi]),
                  "num_neighbors": len(topo.face_neighbors[fi]),
                  "num_wires": n_wires, "num_inner_loops": n_inner,
                  "num_seam_edges": len(seam_edges[fi])}
        for k, v in counts.items():
            D[fi, dn[k]] = v
            X[fi, col_n[f"log_{k}"]] = math.log1p(v)
    t_faces1 = time.perf_counter()

    # ------------------------------------------------------------------ shared edges
    shared = [ei for ei, kind in enumerate(topo.edge_kind)
              if kind == "manifold" and not topo.edge_is_degenerate[ei]
              and len(topo.edge_faces[ei]) == 2]
    pair_count = Counter(tuple(topo.edge_faces[ei]) for ei in shared)
    m = len(shared)
    Y = np.zeros((m, E), np.float64)
    W = np.ones((m, E), bool)
    G = np.full((m, len(de)), np.nan, np.float64)
    edge_faces = np.zeros((m, 2), np.int32)
    convexity_counts: Counter[str] = Counter()
    n_orientation_bad = 0
    n_seam_on_face = 0
    planar = SURFACE_TYPES.index("plane")
    for j, ei in enumerate(shared):
        a, b = topo.edge_faces[ei]
        edge_faces[j] = (a, b)
        edge = topo.edges[ei]
        curve = BRepAdaptor_Curve(edge)
        Y[j, col_e[f"curve_{CURVE_TYPES[curve_type_index(curve)]}"]] = 1.0
        length = edge_length(curve)
        G[j, de["length_mm"]] = length
        G[j, de["tolerance_mm"]] = BRep_Tool.Tolerance_s(edge)
        if math.isfinite(length) and length > MIN_LENGTH_MM:
            Y[j, col_e["length_over_diag"]] = length / L
        else:
            W[j, col_e["length_over_diag"]] = False
        mid = curve.Value(0.5 * (curve.FirstParameter() + curve.LastParameter()))
        G[j, [de["mid_x_mm"], de["mid_y_mm"], de["mid_z_mm"]]] = [mid.X(), mid.Y(), mid.Z()]

        ea, eb = inst[(a, ei)], inst[(b, ei)]
        n_seam_on_face += int(ei in seam_edges[a] or ei in seam_edges[b])
        opposite = ea.Orientation() != eb.Orientation()
        n_orientation_bad += int(not opposite)
        both_planar = bool(X[a, planar] and X[b, planar])
        res = dihedral_samples(edge, curve, ea, surfaces[a], eb, surfaces[b], both_planar, L)
        G[j, de["num_samples"]] = res.num_samples
        G[j, de["num_valid_samples"]] = len(res.thetas)
        G[j, de["orientation_opposite"]] = float(opposite)
        G[j, de["same_parameter"]] = float(BRep_Tool.SameParameter_s(edge))
        G[j, de["uv_projection_used"]] = float(res.uv_projection_used)
        conv = classify_convexity(res.thetas)
        convexity_counts[conv] += 1
        Y[j, col_e[f"convexity_{conv}"]] = 1.0
        dih_cols = [col_e[k] for k in ("sin_angle", "cos_angle", "tangent",
                                       "angle_variation")]
        if res.thetas:
            th = np.asarray(res.thetas)
            mean = math.atan2(float(np.sin(th).mean()), float(np.cos(th).mean()))
            Y[j, col_e["sin_angle"]] = math.sin(mean)
            Y[j, col_e["cos_angle"]] = math.cos(mean)
            Y[j, col_e["tangent"]] = float(conv == "smooth")
            spread = circular_spread(th)
            Y[j, col_e["angle_variation"]] = spread / math.pi
            G[j, de["theta_spread_rad"]] = spread
            Y[j, col_e["dihedral_valid"]] = 1.0
            G[j, de["theta_mean_rad"]] = mean
            G[j, de["theta_min_rad"]] = th.min()
            G[j, de["theta_max_rad"]] = th.max()
            G[j, de["max_ref_discrepancy_rad"]] = res.max_ref_discrepancy
        else:
            W[j, dih_cols] = False
        v0, v1 = topo.edge_vertices[ei]
        Y[j, col_e["closed_loop"]] = float(v0 == v1 and v0 >= 0)
        Y[j, col_e["log_parallel_edges"]] = math.log1p(pair_count[(a, b)] - 1)
    t_edges = time.perf_counter()

    Xf = X.astype(np.float32)
    Yf = Y.astype(np.float32)
    Xf[~V] = 0.0
    Yf[~W] = 0.0
    if not (np.isfinite(Xf).all() and np.isfinite(Yf).all()):
        raise FeatureError("non-finite model feature after masking")

    kinds = topo.edge_kind_counts()
    meta: dict[str, Any] = {
        "num_faces": nf,
        "num_edges_total": topo.num_edges,
        "num_shared_edges": m,
        "num_seam_edges": kinds["seam"],
        "num_degenerate_edges": kinds["degenerate"],
        "num_boundary_edges": kinds["boundary"],
        "num_non_manifold_edges": kinds["non_manifold"],
        "num_shells": topo.num_shells,
        "num_solids": topo.num_solids,
        "isolated_faces": int(sum(1 for n in topo.face_neighbors if not n)),
        "multi_edge_face_pairs": int(sum(1 for c in pair_count.values() if c > 1)),
        "bbox_min_mm": bmin.tolist(), "bbox_max_mm": bmax.tolist(),
        "bbox_optimal": bbox_optimal,
        "length_scale_mm": L,
        "total_area_mm2": total_area,
        "zero_area_faces": int((~area_ok).sum()),
        "sample_methods": {str(k): v for k, v in sorted(sample_methods.items())},
        "convexity_counts": dict(convexity_counts),
        "edges_orientation_not_opposite": n_orientation_bad,
        "shared_edges_seam_on_a_face": n_seam_on_face,
        "timing": {"t_face_props": round(t_faces0 - t_start, 5),
                   "t_faces": round(t_faces1 - t_faces0, 5),
                   "t_edges": round(t_edges - t_faces1, 5)},
    }
    if extra_metadata:
        meta.update(extra_metadata)
    return FeatureBundle(
        part_id=topo.part_id, schema_version=schema.version,
        schema_fingerprint=schema.fingerprint(),
        face_ids=np.arange(nf, dtype=np.int32),
        node_features=Xf, node_valid=V, node_diagnostics=D,
        edge_ids=np.asarray(shared, dtype=np.int32), edge_faces=edge_faces,
        edge_features=Yf, edge_valid=W, edge_diagnostics=G, metadata=meta,
    )


__all__ = ["CONVEXITY", "FeatureError", "circular_spread", "classify_convexity",
           "extract_features"]
