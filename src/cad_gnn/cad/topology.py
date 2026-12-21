"""B-Rep topology extraction: ordered faces/edges/vertices and incidence/adjacency maps.

Indexing convention (canonical for all later stages)
---------------------------------------------------
Faces, edges and vertices are enumerated with ``TopExp.MapShapes`` into
``TopTools_IndexedMapOfShape``. The map keys use ``TopoDS_Shape.IsSame`` (same TShape and
location, orientation ignored), so every geometric entity appears once, in first-encounter
order of a depth-first traversal of the shape. OCP map indices are **1-based**
(``FindIndex`` returns 0 for "not found"); Python-facing ids are ``ocp_index - 1``, so they
are contiguous ``0..n-1``. Face order equals Stage 02's order, which the Fusion face-index
colour code was verified against.

Edge occurrences
----------------
An edge can occur several times: once per incident face for a manifold edge, twice in the
same face for a seam (FORWARD + REVERSED, closed-surface parameter-space boundary). Every
occurrence is kept as an :class:`EdgeOccurrence` with its orientation and wire, so later
stages can compute oriented geometry (e.g. convexity) per face side.

Edge classification (by number of *distinct* incident faces)
-----------------------------------------------------------
* ``degenerate``: ``BRep_Tool.Degenerated`` (e.g. sphere/cone poles), never connects faces
* ``seam``: one distinct face, closed on that face (``BRep_Tool.IsClosed(edge, face)``)
* ``boundary``: one distinct face, not a seam (open shell / sheet border)
* ``manifold``: exactly two distinct faces (normal shared edge)
* ``non_manifold``: three or more distinct faces
* ``free``: no incident face (wire/edge-only geometry in a compound)

A seam edge that is *also* shared with another face is classified by its distinct-face count
and flagged in ``edge_is_seam``. Face adjacency is derived only from edges with >= 2 distinct
faces, so seams never create self-neighbours, and parallel shared edges between the same
face pair are kept as separate adjacency entries.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from OCP.BRep import BRep_Tool
from OCP.TopAbs import (
    TopAbs_COMPOUND,
    TopAbs_EDGE,
    TopAbs_FACE,
    TopAbs_SHELL,
    TopAbs_SOLID,
    TopAbs_VERTEX,
    TopAbs_WIRE,
)
from OCP.TopExp import TopExp, TopExp_Explorer
from OCP.TopoDS import TopoDS, TopoDS_Edge, TopoDS_Face, TopoDS_Shape, TopoDS_Vertex
from OCP.TopTools import TopTools_IndexedMapOfShape

EDGE_KINDS: tuple[str, ...] = (
    "manifold", "boundary", "seam", "degenerate", "non_manifold", "free",
)

# TopAbs_Orientation values as plain ints (FORWARD=0, REVERSED=1, INTERNAL=2, EXTERNAL=3).
ORIENTATION_NAMES: tuple[str, ...] = ("FORWARD", "REVERSED", "INTERNAL", "EXTERNAL")


class TopologyError(RuntimeError):
    """Raised for structurally impossible topology (e.g. sub-shape missing from its map)."""


@dataclass(frozen=True)
class EdgeOccurrence:
    """One use of an edge by a face (a coedge / half-edge)."""

    face: int
    edge: int
    wire: int          # wire index within the face (0-based, TopExp_Explorer order)
    orientation: int   # TopAbs_Orientation of the edge within the face
    is_seam: bool      # edge is closed on this face (two p-curves)


@dataclass
class BRepTopology:
    """Topology of one part. ``shape`` and the entity lists are live OCP objects."""

    part_id: str
    shape: TopoDS_Shape
    faces: list[TopoDS_Face]
    edges: list[TopoDS_Edge]
    vertices: list[TopoDS_Vertex]
    num_solids: int
    num_shells: int
    num_wires: int
    num_compounds: int
    face_orientations: list[int]
    occurrences: list[EdgeOccurrence]
    face_edges: list[list[int]]          # distinct edges per face, first-occurrence order
    edge_faces: list[list[int]]          # distinct faces per edge, ascending
    edge_vertices: list[tuple[int, int]]  # (first, last) vertex id; equal for closed edges
    edge_kind: list[str]
    edge_is_seam: list[bool]
    edge_is_degenerate: list[bool]
    adjacency: list[tuple[int, int, int]]  # (face_a < face_b, shared edge), one per edge
    face_neighbors: list[list[int]]        # distinct neighbouring faces, ascending
    face_colors: list[tuple[float, float, float] | None] | None = None
    notes: list[str] = field(default_factory=list)

    # ------------------------------------------------------------------ sizes
    @property
    def num_faces(self) -> int:
        return len(self.faces)

    @property
    def num_edges(self) -> int:
        return len(self.edges)

    @property
    def num_vertices(self) -> int:
        return len(self.vertices)

    # ------------------------------------------------------------------ derived stats
    def edge_kind_counts(self) -> dict[str, int]:
        c = Counter(self.edge_kind)
        return {k: c.get(k, 0) for k in EDGE_KINDS}

    def multi_edge_face_pairs(self) -> int:
        """Number of face pairs connected by more than one distinct shared edge."""
        c = Counter((a, b) for a, b, _ in self.adjacency)
        return sum(1 for v in c.values() if v > 1)

    def repeated_occurrences(self) -> dict[str, int]:
        """Edges used more than once by the same face, split into seam / non-seam."""
        c = Counter((o.face, o.edge) for o in self.occurrences)
        seam = sum(1 for (f, e), n in c.items() if n > 1 and self.edge_is_seam[e])
        other = sum(1 for (f, e), n in c.items() if n > 1 and not self.edge_is_seam[e])
        return {"seam": seam, "non_seam": other}

    # ------------------------------------------------------------------ export
    def to_arrays(self) -> dict[str, np.ndarray]:
        """Picklable index arrays (no OCP objects) for later stages."""
        occ = self.occurrences
        return {
            "occ_face": np.array([o.face for o in occ], dtype=np.int64),
            "occ_edge": np.array([o.edge for o in occ], dtype=np.int64),
            "occ_wire": np.array([o.wire for o in occ], dtype=np.int64),
            "occ_orientation": np.array([o.orientation for o in occ], dtype=np.int8),
            "occ_is_seam": np.array([o.is_seam for o in occ], dtype=bool),
            "edge_vertices": np.array(self.edge_vertices, dtype=np.int64).reshape(-1, 2),
            "edge_kind": np.array([EDGE_KINDS.index(k) for k in self.edge_kind], dtype=np.int8),
            "adjacency": np.array(self.adjacency, dtype=np.int64).reshape(-1, 3),
            "face_orientation": np.array(self.face_orientations, dtype=np.int8),
        }

    def mappings(self) -> dict[str, Any]:
        """Human-readable incidence/adjacency mappings (plain Python, JSON-serialisable)."""
        return {
            "part_id": self.part_id,
            "face_edges": {f: e for f, e in enumerate(self.face_edges)},
            "face_neighbors": {f: n for f, n in enumerate(self.face_neighbors)},
            "edge_faces": {e: f for e, f in enumerate(self.edge_faces)},
            "edge_kind": {e: k for e, k in enumerate(self.edge_kind)},
            "edge_vertices": {e: list(v) for e, v in enumerate(self.edge_vertices)},
            "adjacency": [list(a) for a in self.adjacency],
            "occurrences": [
                {"face": o.face, "edge": o.edge, "wire": o.wire,
                 "orientation": ORIENTATION_NAMES[o.orientation], "seam": o.is_seam}
                for o in self.occurrences
            ],
        }

    def summary(self) -> dict[str, Any]:
        """Flat, JSON/CSV-friendly statistics."""
        kinds = self.edge_kind_counts()
        rep = self.repeated_occurrences()
        degree = [len(n) for n in self.face_neighbors] or [0]
        return {
            "part_id": self.part_id,
            "num_faces": self.num_faces,
            "num_edges": self.num_edges,
            "num_vertices": self.num_vertices,
            "num_solids": self.num_solids,
            "num_shells": self.num_shells,
            "num_wires": self.num_wires,
            "num_compounds": self.num_compounds,
            "num_occurrences": len(self.occurrences),
            **{f"edges_{k}": v for k, v in kinds.items()},
            "seam_edges_any": int(sum(self.edge_is_seam)),
            "adjacency_entries": len(self.adjacency),
            "adjacent_face_pairs": len({(a, b) for a, b, _ in self.adjacency}),
            "multi_edge_face_pairs": self.multi_edge_face_pairs(),
            "repeated_seam_occurrences": rep["seam"],
            "repeated_nonseam_occurrences": rep["non_seam"],
            "isolated_faces": sum(1 for n in self.face_neighbors if not n),
            "max_face_degree": max(degree),
            "mean_face_degree": round(float(np.mean(degree)), 4),
        }


def _index_map(shape: TopoDS_Shape, kind: int) -> TopTools_IndexedMapOfShape:
    m = TopTools_IndexedMapOfShape()
    TopExp.MapShapes_s(shape, kind, m)
    return m


def _id(m: TopTools_IndexedMapOfShape, s: TopoDS_Shape, what: str) -> int:
    """Convert an OCP 1-based map index to a 0-based Python id."""
    idx = m.FindIndex(s)
    if idx == 0:
        raise TopologyError(f"{what} not found in its index map")
    return idx - 1


def extract_topology(
    shape: TopoDS_Shape,
    part_id: str = "",
    face_colors: list[tuple[float, float, float] | None] | None = None,
) -> BRepTopology:
    """Extract ordered entities and incidence/adjacency maps from ``shape`` (read-only)."""
    if shape is None or shape.IsNull():
        raise TopologyError("Null shape")
    fmap = _index_map(shape, TopAbs_FACE)
    emap = _index_map(shape, TopAbs_EDGE)
    vmap = _index_map(shape, TopAbs_VERTEX)
    faces = [TopoDS.Face_s(fmap.FindKey(i)) for i in range(1, fmap.Extent() + 1)]
    edges = [TopoDS.Edge_s(emap.FindKey(i)) for i in range(1, emap.Extent() + 1)]
    vertices = [TopoDS.Vertex_s(vmap.FindKey(i)) for i in range(1, vmap.Extent() + 1)]

    occurrences: list[EdgeOccurrence] = []
    face_edges: list[list[int]] = []
    for fi, face in enumerate(faces):
        seen: dict[int, None] = {}
        wexp = TopExp_Explorer(face, TopAbs_WIRE)
        wi = 0
        while wexp.More():
            eexp = TopExp_Explorer(wexp.Current(), TopAbs_EDGE)
            while eexp.More():
                e = TopoDS.Edge_s(eexp.Current())
                ei = _id(emap, e, "edge")
                occurrences.append(EdgeOccurrence(
                    face=fi, edge=ei, wire=wi, orientation=int(e.Orientation()),
                    is_seam=bool(BRep_Tool.IsClosed_s(e, face)),
                ))
                seen[ei] = None
                eexp.Next()
            wi += 1
            wexp.Next()
        face_edges.append(list(seen))

    edge_face_sets: list[set[int]] = [set() for _ in edges]
    edge_is_seam = [False] * len(edges)
    for o in occurrences:
        edge_face_sets[o.edge].add(o.face)
        edge_is_seam[o.edge] |= o.is_seam
    edge_faces = [sorted(s) for s in edge_face_sets]
    edge_is_degenerate = [bool(BRep_Tool.Degenerated_s(e)) for e in edges]

    edge_vertices: list[tuple[int, int]] = []
    for e in edges:
        v1, v2 = TopExp.FirstVertex_s(e), TopExp.LastVertex_s(e)
        a = _id(vmap, v1, "vertex") if not v1.IsNull() else -1
        b = _id(vmap, v2, "vertex") if not v2.IsNull() else -1
        edge_vertices.append((a, b))

    edge_kind: list[str] = []
    for ei in range(len(edges)):
        n = len(edge_faces[ei])
        if edge_is_degenerate[ei]:
            kind = "degenerate"
        elif n == 0:
            kind = "free"
        elif n == 1:
            kind = "seam" if edge_is_seam[ei] else "boundary"
        elif n == 2:
            kind = "manifold"
        else:
            kind = "non_manifold"
        edge_kind.append(kind)

    adjacency: list[tuple[int, int, int]] = []
    neighbors: list[set[int]] = [set() for _ in faces]
    for ei, fs in enumerate(edge_faces):
        if edge_is_degenerate[ei] or len(fs) < 2:
            continue
        for i in range(len(fs)):
            for j in range(i + 1, len(fs)):
                a, b = fs[i], fs[j]
                adjacency.append((a, b, ei))
                neighbors[a].add(b)
                neighbors[b].add(a)
    adjacency.sort()

    if face_colors is not None and len(face_colors) != len(faces):
        raise TopologyError(f"{len(face_colors)} colours for {len(faces)} faces")

    return BRepTopology(
        part_id=part_id,
        shape=shape,
        faces=faces,
        edges=edges,
        vertices=vertices,
        num_solids=_index_map(shape, TopAbs_SOLID).Extent(),
        num_shells=_index_map(shape, TopAbs_SHELL).Extent(),
        num_wires=_index_map(shape, TopAbs_WIRE).Extent(),
        num_compounds=_index_map(shape, TopAbs_COMPOUND).Extent(),
        face_orientations=[int(f.Orientation()) for f in faces],
        occurrences=occurrences,
        face_edges=face_edges,
        edge_faces=edge_faces,
        edge_vertices=edge_vertices,
        edge_kind=edge_kind,
        edge_is_seam=edge_is_seam,
        edge_is_degenerate=edge_is_degenerate,
        adjacency=adjacency,
        face_neighbors=[sorted(n) for n in neighbors],
        face_colors=face_colors,
    )
