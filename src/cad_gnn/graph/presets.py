"""Schema-driven feature presets for graph model inputs.

A preset selects node and edge columns by *feature group* (never by hard-coded index), so
dimensions follow the schema. Presets are applied at load time to full-width graphs:
changing the preset never requires rebuilding or re-caching graph data.

``edge_mode`` documents how a model should use connectivity:

* ``none``: a face-only model (MLP); ``edge_index`` is still present for bookkeeping but
  carries no input signal and no edge attributes are provided.
* ``adjacency``: message passing over ``edge_index`` without edge attributes.
* ``attributes``: message passing with ``edge_attr``.

Controlled comparisons with **matched node inputs** use ``face_only`` (MLP),
``face_only_adjacency`` (adjacency-only GNN) and ``face_only_edge_aware`` (edge-aware GNN):
all three share exactly the same 23 node columns.
"""

from __future__ import annotations

from dataclasses import dataclass

from cad_gnn.features.schema import PRESETS as SCHEMA_PRESETS
from cad_gnn.features.schema import SCHEMA, FeatureSchema

_FACE_ALL = tuple(g.name for g in SCHEMA.groups if g.entity == "face")
_EDGE_ALL = tuple(g.name for g in SCHEMA.groups if g.entity == "edge")


@dataclass(frozen=True)
class GraphPreset:
    name: str
    node_groups: tuple[str, ...]
    edge_groups: tuple[str, ...]     # empty -> no edge_attr in model inputs
    edge_mode: str                   # none | adjacency | attributes
    description: str

    def node_columns(self, schema: FeatureSchema = SCHEMA) -> list[int]:
        return schema.columns("face", self.node_groups)

    def edge_columns(self, schema: FeatureSchema = SCHEMA) -> list[int]:
        return schema.columns("edge", self.edge_groups) if self.edge_groups else []

    def dims(self, schema: FeatureSchema = SCHEMA) -> tuple[int, int]:
        return len(self.node_columns(schema)), len(self.edge_columns(schema))


_FACE_ONLY = tuple(g for g in SCHEMA_PRESETS["face_only"])

GRAPH_PRESETS: dict[str, GraphPreset] = {p.name: p for p in (
    GraphPreset("full", _FACE_ALL, _EDGE_ALL, "attributes",
                "All node and edge columns."),
    GraphPreset("face_only", _FACE_ONLY, (), "none",
                "Stage 04 face-only columns (no topology-derived counts); no edge input."),
    GraphPreset("geometry_only",
                ("surface_type", "face_area", "face_scale"),
                ("curve_type", "edge_dihedral", "edge_scale"), "attributes",
                "Intrinsic geometry only: no global pose and no topology counts."),
    GraphPreset("without_coordinates",
                tuple(g for g in _FACE_ALL if g != "face_pose"), _EDGE_ALL, "attributes",
                "Everything except global centroids and normals."),
    GraphPreset("without_edge_attributes", _FACE_ALL, (), "adjacency",
                "All node columns; adjacency kept, edge attributes omitted."),
    GraphPreset("face_only_adjacency", _FACE_ONLY, (), "adjacency",
                "Matched-input adjacency-only GNN (same nodes as face_only)."),
    GraphPreset("face_only_edge_aware", _FACE_ONLY, _EDGE_ALL, "attributes",
                "Matched-input edge-aware GNN (same nodes as face_only)."),
)}

MATCHED_COMPARISON = ("face_only", "face_only_adjacency", "face_only_edge_aware")


def get_preset(preset: str | GraphPreset) -> GraphPreset:
    if isinstance(preset, GraphPreset):
        return preset
    try:
        return GRAPH_PRESETS[preset]
    except KeyError as exc:
        raise KeyError(f"Unknown preset {preset!r}; choose from {sorted(GRAPH_PRESETS)}") \
            from exc


def preset_table(schema: FeatureSchema = SCHEMA) -> list[dict]:
    """Name, dimensions, edge mode and groups of every preset (for reports/docs)."""
    return [{"preset": p.name, "node_dim": p.dims(schema)[0], "edge_dim": p.dims(schema)[1],
             "edge_mode": p.edge_mode, "node_groups": list(p.node_groups),
             "edge_groups": list(p.edge_groups)} for p in GRAPH_PRESETS.values()]
