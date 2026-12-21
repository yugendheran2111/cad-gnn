"""FeatureBundle -> ``torch_geometric.data.Data`` (one node per CAD face).

Directed edge layout
--------------------
Shared CAD edge ``j`` (``bundle.edge_ids[j]``, faces ``a < b``) becomes two directed edges
at positions ``2j`` (``a -> b``) and ``2j + 1`` (``b -> a``). The order is deterministic
(Stage 04 canonical edge order), the reverse of directed edge ``k`` is ``k ^ 1`` (also after
PyG batching, because every graph has an even number of edges), and parallel CAD edges
between the same faces remain separate entries. No coalescing, no ``to_undirected``, no
self-loops (GINEConv already includes the centre node through ``(1 + eps) * x``).

Edge attributes are copied to both directions. All Stage 04 edge columns are symmetric
(the signed turning angle is reference-face independent); a column marked
``directional`` in the schema would be negated on the reverse edge.
"""

from __future__ import annotations

import numpy as np
import torch
from torch_geometric.data import Data

from cad_gnn.features.bundle import FeatureBundle
from cad_gnn.features.schema import SCHEMA, FeatureSchema
from cad_gnn.graph.presets import GraphPreset, get_preset

GRAPH_FORMAT_VERSION = "1.0"


class GraphBuildError(ValueError):
    """Bundle incompatible with the current schema or structurally invalid."""


def directional_columns(schema: FeatureSchema = SCHEMA) -> list[int]:
    return [i for i, f in enumerate(schema.edge) if f.directional]


def directed_edges(edge_faces: np.ndarray) -> np.ndarray:
    """(E, 2) face pairs -> (2, 2E) interleaved directed edge_index."""
    e = edge_faces.shape[0]
    ei = np.empty((2, 2 * e), dtype=np.int64)
    ei[0, 0::2], ei[1, 0::2] = edge_faces[:, 0], edge_faces[:, 1]
    ei[0, 1::2], ei[1, 1::2] = edge_faces[:, 1], edge_faces[:, 0]
    return ei


def bundle_to_data(bundle: FeatureBundle, schema: FeatureSchema = SCHEMA) -> Data:
    """Full-width graph (all schema columns) for one part."""
    if bundle.schema_fingerprint != schema.fingerprint():
        raise GraphBuildError(
            f"{bundle.part_id}: bundle schema {bundle.schema_version} "
            f"({bundle.schema_fingerprint}) != code schema {schema.version}")
    n = bundle.num_faces
    edge_faces = bundle.edge_faces.astype(np.int64)
    if edge_faces.size and (edge_faces[:, 0] == edge_faces[:, 1]).any():
        raise GraphBuildError(f"{bundle.part_id}: self-loop in shared edges")
    edge_attr = np.repeat(bundle.edge_features, 2, axis=0)
    dcols = directional_columns(schema)
    if dcols:
        edge_attr[1::2, dcols] *= -1.0
    meta = bundle.metadata
    mism = meta.get("color_order_mismatches")
    return Data(
        x=torch.from_numpy(np.ascontiguousarray(bundle.node_features, dtype=np.float32)),
        edge_index=torch.from_numpy(directed_edges(edge_faces)),
        edge_attr=torch.from_numpy(np.ascontiguousarray(edge_attr, dtype=np.float32)),
        face_id=torch.from_numpy(bundle.face_ids.astype(np.int64)),
        cad_edge_id=torch.from_numpy(np.repeat(bundle.edge_ids.astype(np.int64), 2)),
        x_valid=torch.from_numpy(np.ascontiguousarray(bundle.node_valid, dtype=bool)),
        edge_attr_valid=torch.from_numpy(np.repeat(bundle.edge_valid, 2, axis=0)),
        num_nodes=n,
        part_id=bundle.part_id,
        schema_version=bundle.schema_version,
        # graph-level diagnostic flags (shape [1] so they batch into [num_graphs])
        brepcheck_valid=torch.tensor([bool(meta.get("brepcheck_valid", True))]),
        num_shells=torch.tensor([int(meta.get("num_shells", 1))]),
        zero_area_faces=torch.tensor([int(meta.get("zero_area_faces", 0))]),
        color_order_mismatches=torch.tensor([-1 if mism is None else int(mism)]),
    )


def apply_preset(data: Data, preset: str | GraphPreset,
                 schema: FeatureSchema = SCHEMA) -> Data:
    """Select model-input columns. Returns a new Data; ``data`` is not modified.

    ``edge_index`` and all identifiers/flags are always kept; ``edge_attr`` (and its mask)
    is removed when the preset has no edge columns.
    """
    p = get_preset(preset)
    out = data.clone()
    if p.name == "full":
        out.preset = p.name
        return out
    nc = torch.tensor(p.node_columns(schema), dtype=torch.long)
    out.x = data.x.index_select(1, nc)
    out.x_valid = data.x_valid.index_select(1, nc)
    ec = p.edge_columns(schema)
    if ec:
        idx = torch.tensor(ec, dtype=torch.long)
        out.edge_attr = data.edge_attr.index_select(1, idx)
        out.edge_attr_valid = data.edge_attr_valid.index_select(1, idx)
    else:
        del out.edge_attr
        del out.edge_attr_valid
    out.preset = p.name
    return out
