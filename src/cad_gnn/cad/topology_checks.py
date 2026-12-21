"""Topology validation for :class:`~cad_gnn.cad.topology.BRepTopology`.

Errors are fatal for downstream use (inconsistent indices, face-count mismatch, ...).
Warnings flag unusual but usable shapes (open shells, non-manifold edges, BRepCheck issues,
several solids). Open or non-solid shapes are never rejected for that reason alone.
A matching face count does **not** establish label alignment (Stage 06).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from cad_gnn.cad.topology import BRepTopology


@dataclass
class ValidationReport:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    flags: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.errors


def brepcheck_valid(topo: BRepTopology) -> bool:
    """``BRepCheck_Analyzer`` validity (geometry + topology); read-only."""
    from OCP.BRepCheck import BRepCheck_Analyzer

    return bool(BRepCheck_Analyzer(topo.shape, True).IsValid())


def brepcheck_issues(topo: BRepTopology) -> dict[str, int]:
    """Count non-OK ``BRepCheck_Status`` values per entity kind, e.g. ``face:IntersectingWires``."""
    from OCP.BRepCheck import BRepCheck_Analyzer

    ana = BRepCheck_Analyzer(topo.shape, True)
    out: dict[str, int] = {}
    for kind, ents in (("face", topo.faces), ("edge", topo.edges), ("vertex", topo.vertices)):
        for ent in ents:
            res = ana.Result(ent)
            if res is None:
                continue
            for st in res.Status():
                name = str(st).split(".")[-1].removeprefix("BRepCheck_")
                if name != "NoError":
                    key = f"{kind}:{name}"
                    out[key] = out.get(key, 0) + 1
    return dict(sorted(out.items()))


def validate_topology(
    topo: BRepTopology,
    expected_face_count: int | None = None,
    check_geometry: bool = True,
) -> ValidationReport:
    r = ValidationReport()
    nf, ne, nv = topo.num_faces, topo.num_edges, topo.num_vertices

    # --- entity counts and index ranges
    if nf == 0:
        r.errors.append("no_faces")
    if len(topo.face_edges) != nf or len(topo.face_neighbors) != nf:
        r.errors.append("face_mapping_length_mismatch")
    if len(topo.edge_faces) != ne or len(topo.edge_kind) != ne:
        r.errors.append("edge_mapping_length_mismatch")
    if any(not (0 <= o.face < nf and 0 <= o.edge < ne) for o in topo.occurrences):
        r.errors.append("occurrence_index_out_of_range")
    if any(not (-1 <= v < nv) for pair in topo.edge_vertices for v in pair):
        r.errors.append("vertex_index_out_of_range")
    if any(len(set(fe)) != len(fe) for fe in topo.face_edges):
        r.errors.append("duplicate_edge_in_face_edges")

    # --- incidence consistency (face->edge and edge->face must agree)
    f2e = {(f, e) for f, edges in enumerate(topo.face_edges) for e in edges}
    e2f = {(f, e) for e, faces in enumerate(topo.edge_faces) for f in faces}
    occ = {(o.face, o.edge) for o in topo.occurrences}
    if not (f2e == e2f == occ):
        r.errors.append("incidence_inconsistent")

    # --- adjacency: symmetric, no self-neighbours, backed by a shared edge
    for a, nbrs in enumerate(topo.face_neighbors):
        if a in nbrs:
            r.errors.append("self_neighbour")
            break
        if any(a not in topo.face_neighbors[b] for b in nbrs):
            r.errors.append("asymmetric_adjacency")
            break
    for a, b, e in topo.adjacency:
        if not (a < b and a in topo.edge_faces[e] and b in topo.edge_faces[e]):
            r.errors.append("adjacency_not_backed_by_edge")
            break

    # --- expected (label) face count
    if expected_face_count is not None and expected_face_count != nf:
        r.errors.append(f"face_count_mismatch({nf}!={expected_face_count})")

    # --- warnings (unusual but usable)
    kinds = topo.edge_kind_counts()
    if topo.num_solids == 0:
        r.warnings.append("no_solid")
    elif topo.num_solids > 1:
        r.warnings.append(f"multiple_solids({topo.num_solids})")
    if kinds["boundary"]:
        r.warnings.append(f"open_boundary_edges({kinds['boundary']})")
    if kinds["non_manifold"]:
        r.warnings.append(f"non_manifold_edges({kinds['non_manifold']})")
    if kinds["free"]:
        r.warnings.append(f"free_edges({kinds['free']})")
    rep = topo.repeated_occurrences()
    if rep["non_seam"]:
        r.warnings.append(f"repeated_nonseam_occurrences({rep['non_seam']})")
    isolated = sum(1 for n in topo.face_neighbors if not n)
    if isolated and nf > 1:
        r.warnings.append(f"isolated_faces({isolated})")
    if topo.face_colors is not None:
        uncoloured = sum(c is None for c in topo.face_colors)
        if uncoloured:
            r.warnings.append(f"uncoloured_faces({uncoloured})")

    r.flags["closed"] = kinds["boundary"] == 0 and kinds["free"] == 0
    r.flags["manifold"] = kinds["non_manifold"] == 0
    if check_geometry:
        try:
            valid = brepcheck_valid(topo)
        except Exception as exc:  # noqa: BLE001 - recorded, not hidden
            valid = None
            r.warnings.append(f"brepcheck_failed({exc})")
        r.flags["brepcheck_valid"] = valid
        if valid is False:
            try:
                issues = brepcheck_issues(topo)
            except Exception:  # noqa: BLE001
                issues = {}
            detail = ",".join(f"{k}={v}" for k, v in issues.items())
            r.flags["brepcheck_issues"] = detail
            r.warnings.append(f"brepcheck_invalid({detail})")
    return r
