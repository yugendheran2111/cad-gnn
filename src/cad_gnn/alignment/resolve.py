"""One-to-one mapping resolution and alignment status.

Inputs per part: colour candidates of each OCP face (Fusion indices decoded from the STEP
colour code), and sparse geometric evidence for (OCP face, Fusion face) pairs
(:func:`cad_gnn.alignment.geometry.pair_evidence`).

Decision rule (thresholds frozen in :data:`THRESHOLDS`, see docs/label_alignment.md):

1. A pair is **supported** when its residual is at most ``max_residual`` and its outward
   normals agree (``normal_cos >= min_normal_cos``). Labels are never consulted.
2. Final candidates ``F_i = C_i ∩ G_i``: colour candidates that geometry supports. A face
   without usable colour has ``C_i`` = all Fusion faces (geometry alone decides). Tiered:
   if any candidate fits within ``strict_residual``, only strict fits are kept; the loose
   ``max_residual`` applies only when no candidate fits strictly (reference deviation).
3. The mapping is accepted only if ``F`` has a perfect matching that is **unique** (no
   alternating cycle). A minimum-cost assignment is never used as proof.
4. Every accepted pair must be **mutual-best**: no other supported pair in its row or column
   has a smaller residual; otherwise colour and geometry disagree (``geometry_mismatch``).

Part statuses (first matching rule wins):
``invalid_annotation``, ``missing_reference``, ``count_mismatch``, ``graph_mismatch``,
``insufficient_evidence``, ``geometry_mismatch``, ``unresolved_ambiguity``,
``verified_geometry_only``, ``verified_colour_collision_resolved``,
``verified_permutation``, ``verified_identity``.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, maximum_bipartite_matching

VERIFIED = ("verified_identity", "verified_permutation",
            "verified_colour_collision_resolved", "verified_geometry_only")
QUARANTINED = ("unresolved_ambiguity", "missing_reference", "count_mismatch",
               "geometry_mismatch", "invalid_annotation", "graph_mismatch",
               "insufficient_evidence", "failed")
STATUSES = VERIFIED + QUARANTINED


@dataclass(frozen=True)
class Thresholds:
    """Frozen alignment tolerances (residuals are fractions of the part diagonal L)."""

    version: str
    max_residual: float  # supported pair: residual <= this
    strict_residual: float  # above this a supported pair is flagged ``geometry_deviation``
    min_normal_cos: float  # outward normals must agree (rejects thin-wall back faces)
    scale_tolerance: float  # |OCP extent / (10 * mesh extent) - 1|
    graph_centroid_tolerance: float  # recomputed vs Stage 04 face centroid (fraction of L)
    graph_area_tolerance: float  # recomputed vs Stage 04 face area (relative)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# Frozen after calibration on training parts only (scripts/align_labels.py --calibrate,
# results/metrics/alignment_calibration.json). Do not tune on test parts.
THRESHOLDS = Thresholds(
    version="1.0",
    max_residual=0.02,
    strict_residual=0.003,
    min_normal_cos=0.5,
    scale_tolerance=0.02,
    graph_centroid_tolerance=1e-9,  # same code, same input: equality up to rounding
    graph_area_tolerance=1e-9,
)


@dataclass
class Resolution:
    status: str
    fusion_of_ocp: np.ndarray  # int64 [n_ocp], -1 where unresolved
    flags: list[str] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)
    ambiguous_faces: list[int] = field(default_factory=list)
    unsupported_faces: list[int] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)

    @property
    def verified(self) -> bool:
        return self.status in VERIFIED


def supported(ev: dict[str, float], th: Thresholds) -> bool:
    r, c = ev.get("residual", math.inf), ev.get("normal_cos", math.nan)
    return bool(r <= th.max_residual and c >= th.min_normal_cos)


def unique_perfect_matching(n: int, cand: list[set[int]]) -> tuple[np.ndarray | None, list[int]]:
    """Perfect matching of rows 0..n-1 to columns 0..n-1 over allowed pairs ``cand``.

    Returns ``(match, ambiguous_rows)``. ``match`` is None when no perfect matching exists.
    The matching is unique iff the residual digraph (unmatched pairs row->col, matched
    pairs col->row) has no cycle; rows inside a non-trivial strongly connected component
    can be re-assigned and are reported as ambiguous.
    """
    rows = [i for i in range(n) for _ in cand[i]]
    cols = [k for i in range(n) for k in sorted(cand[i])]
    if n == 0:
        return np.zeros(0, np.int64), []
    adj = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    m = maximum_bipartite_matching(adj, perm_type="column")  # m[i] = column of row i
    if (m < 0).any():
        return None, []
    src, dst = [], []
    for i, k in zip(rows, cols, strict=True):
        if m[i] == k:
            src.append(n + k)
            dst.append(i)
        else:
            src.append(i)
            dst.append(n + k)
    g = csr_matrix((np.ones(len(src)), (src, dst)), shape=(2 * n, 2 * n))
    _, lab = connected_components(g, directed=True, connection="strong")
    sizes = np.bincount(lab)
    ambiguous = [i for i in range(n) if sizes[lab[i]] > 1]
    return m.astype(np.int64), ambiguous


def resolve(n_ocp: int, n_fusion: int, colour_candidates: list[list[int] | None],
            evidence: dict[tuple[int, int], dict[str, float]],
            th: Thresholds = THRESHOLDS) -> Resolution:
    """Resolve the OCP -> Fusion face mapping from colour candidates and geometry."""
    unresolved = np.full(n_ocp, -1, np.int64)
    if n_ocp != n_fusion:
        return Resolution("count_mismatch", unresolved,
                          reasons=[f"ocp_faces={n_ocp} != annotated_faces={n_fusion}"])
    n = n_ocp
    flags: list[str] = []
    C: list[set[int]] = []
    n_missing = n_out = n_multi = 0
    for cands in colour_candidates:
        if cands is None:
            n_missing += 1
            C.append(set(range(n)))
            continue
        valid = {k for k in cands if 0 <= k < n}
        if not valid:  # decoded index outside this part: colour unusable for this face
            n_out += 1
            C.append(set(range(n)))
            continue
        if len(valid) > 1:
            n_multi += 1
        C.append(valid)
    if n_missing:
        flags.append(f"colour_missing:{n_missing}")
    if n_out:
        flags.append(f"colour_out_of_range:{n_out}")
    if n_multi:
        flags.append(f"colour_collision:{n_multi}")
    unique_cols = [next(iter(c)) for c in C if len(c) == 1]
    if len(unique_cols) != len(set(unique_cols)):
        flags.append("colour_duplicate")

    G: list[set[int]] = [set() for _ in range(n)]
    G_strict: list[set[int]] = [set() for _ in range(n)]
    for (i, k), ev in evidence.items():
        if supported(ev, th):
            G[i].add(k)
            if ev["residual"] <= th.strict_residual:
                G_strict[i].add(k)
    # Tiered candidates: if some colour candidate fits within the strict tolerance, only
    # strict fits remain; the loose tolerance (reference-mesh deviation) is used only when
    # no candidate fits strictly.
    F = []
    narrowed = 0
    for i in range(n):
        strict = C[i] & G_strict[i]
        loose = C[i] & G[i]
        F.append(strict if strict else loose)
        narrowed += int(bool(strict) and len(loose) > len(strict))
    stats: dict[str, Any] = {
        "colour_missing": n_missing, "colour_out_of_range": n_out,
        "colour_ambiguous_faces": n_multi,
        "mean_geometric_candidates": float(np.mean([len(g) for g in G])) if n else 0.0,
        "faces_narrowed_by_strict_tier": narrowed,
    }

    # geometry alone: is it discriminative enough to determine the mapping by itself?
    g_match, g_amb = unique_perfect_matching(n, G)
    geometry_unique = g_match is not None and not g_amb
    stats["geometry_unique"] = geometry_unique
    if not geometry_unique:
        flags.append("geometry_nonunique")

    empty = [i for i in range(n) if not F[i]]
    if empty:
        no_geo = [i for i in empty if not G[i]]
        reasons = [f"faces_without_supported_colour_candidate={len(empty)}"]
        if no_geo:
            reasons.append(f"faces_without_any_geometric_match={len(no_geo)}")
        return Resolution("geometry_mismatch", unresolved, flags, reasons,
                          unsupported_faces=empty, stats=stats)
    match, amb = unique_perfect_matching(n, F)
    if match is None:
        return Resolution("unresolved_ambiguity", unresolved, flags,
                          ["no_one_to_one_assignment(duplicate_candidates)"], stats=stats)
    if amb:
        return Resolution("unresolved_ambiguity", unresolved, flags,
                          [f"ambiguous_faces={len(amb)}"], ambiguous_faces=amb, stats=stats)

    # mutual-best check over all supported pairs (rows and columns)
    res = {p: ev["residual"] for p, ev in evidence.items() if supported(ev, th)}
    row_best = np.full(n, math.inf)
    col_best = np.full(n, math.inf)
    for (i, k), r in res.items():
        row_best[i] = min(row_best[i], r)
        col_best[k] = min(col_best[k], r)
    final_r = np.array([res[(i, int(match[i]))] for i in range(n)])
    conflict = [i for i in range(n)
                if final_r[i] > row_best[i] or final_r[i] > col_best[match[i]]]
    stats["max_final_residual"] = float(final_r.max()) if n else 0.0
    if conflict:
        return Resolution("geometry_mismatch", unresolved, flags,
                          [f"not_mutual_best={len(conflict)}"], unsupported_faces=conflict,
                          stats=stats)
    if (final_r > th.strict_residual).any():
        flags.append(f"geometry_deviation:{int((final_r > th.strict_residual).sum())}")

    identity = bool((match == np.arange(n)).all())
    if n_missing or n_out:
        status = "verified_geometry_only"
    elif n_multi:
        status = "verified_colour_collision_resolved"
    elif identity:
        status = "verified_identity"
    else:
        status = "verified_permutation"
    stats["identity"] = identity
    return Resolution(status, match, flags, [], stats=stats)
