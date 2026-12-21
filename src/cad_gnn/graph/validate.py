"""Structural validation and statistics of CAD face-adjacency graphs."""

from __future__ import annotations

import io
from collections import Counter
from typing import Any

import numpy as np
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from torch_geometric.data import Data

from cad_gnn.features.bundle import FeatureBundle
from cad_gnn.features.schema import SCHEMA, FeatureSchema
from cad_gnn.graph.build import directional_columns


def validate_graph(data: Data, bundle: FeatureBundle | None = None,
                   schema: FeatureSchema = SCHEMA, full_width: bool = True) -> list[str]:
    """Return a list of problems (empty = valid).

    ``full_width`` checks the schema dimensions (graphs before preset selection).
    With ``bundle``, every tensor is compared with the Stage 04 FeatureBundle it came from.
    """
    errs: list[str] = []
    n = int(data.num_nodes) if data.num_nodes is not None else -1
    x, ei = data.x, data.edge_index
    ea = getattr(data, "edge_attr", None)
    m = ei.size(1) if ei is not None else -1
    # ---- dtypes and shapes
    if x.dtype != torch.float32 or x.dim() != 2 or x.size(0) != n:
        errs.append(f"x:{tuple(x.shape)}:{x.dtype}")
    if full_width and x.size(1) != schema.node_dim:
        errs.append(f"x_width:{x.size(1)}")
    if ei.dtype != torch.int64 or ei.dim() != 2 or ei.size(0) != 2:
        errs.append(f"edge_index:{tuple(ei.shape)}:{ei.dtype}")
        return errs
    if ea is not None:
        if ea.dtype != torch.float32 or ea.dim() != 2 or ea.size(0) != m:
            errs.append(f"edge_attr:{tuple(ea.shape)}:{ea.dtype}")
        if full_width and ea.size(1) != schema.edge_dim:
            errs.append(f"edge_attr_width:{ea.size(1)}")
    elif full_width:
        errs.append("edge_attr_missing")
    if data.face_id.dtype != torch.int64 or not torch.equal(data.face_id, torch.arange(n)):
        errs.append("face_id_not_canonical")
    if data.cad_edge_id.dtype != torch.int64 or data.cad_edge_id.numel() != m:
        errs.append("cad_edge_id_shape")
    if data.x_valid.shape != x.shape:
        errs.append("x_valid_shape")
    if ea is not None and data.edge_attr_valid.shape != ea.shape:
        errs.append("edge_attr_valid_shape")
    if errs:
        return errs
    # ---- values
    if not torch.isfinite(x).all():
        errs.append("x_non_finite")
    if ea is not None and not torch.isfinite(ea).all():
        errs.append("edge_attr_non_finite")
    if m:
        if int(ei.min()) < 0 or int(ei.max()) >= n:
            errs.append("edge_index_out_of_bounds")
        if bool((ei[0] == ei[1]).any()):
            errs.append("self_loop")
    if m % 2:
        errs.append("odd_directed_edge_count")
        return errs
    fwd, rev = ei[:, 0::2], ei[:, 1::2]
    if not torch.equal(fwd, rev.flip(0)):
        errs.append("reverse_edge_mismatch")
    if not torch.equal(data.cad_edge_id[0::2], data.cad_edge_id[1::2]):
        errs.append("reverse_cad_edge_id_mismatch")
    cad = data.cad_edge_id[0::2]
    if cad.numel() and not bool((cad[1:] > cad[:-1]).all()):
        errs.append("cad_edge_ids_not_unique_ascending")
    if fwd.numel() and not bool((fwd[0] < fwd[1]).all()):
        errs.append("forward_edge_not_a_lt_b")
    if ea is not None and m:
        dcols = directional_columns(schema) if full_width else []
        sym = [c for c in range(ea.size(1)) if c not in dcols]
        if not torch.equal(ea[0::2][:, sym], ea[1::2][:, sym]):
            errs.append("edge_attr_not_symmetric")
        if dcols and not torch.equal(ea[0::2][:, dcols], -ea[1::2][:, dcols]):
            errs.append("directional_attr_not_negated")
    # ---- against the source bundle
    if bundle is not None:
        if data.part_id != bundle.part_id or n != bundle.num_faces:
            errs.append("bundle_identity")
        if m != 2 * bundle.num_edges:
            errs.append(f"directed_edges:{m}!=2*{bundle.num_edges}")
        elif full_width:
            if not np.array_equal(data.x.numpy(), bundle.node_features):
                errs.append("x_differs_from_bundle")
            if not np.array_equal(data.x_valid.numpy(), bundle.node_valid):
                errs.append("x_valid_differs_from_bundle")
            if not np.array_equal(cad.numpy(), bundle.edge_ids):
                errs.append("cad_edge_ids_differ_from_bundle")
            if not np.array_equal(fwd.t().numpy(), bundle.edge_faces):
                errs.append("edge_faces_differ_from_bundle")
            if m and not np.array_equal(ea[0::2].numpy(), bundle.edge_features):
                errs.append("edge_attr_differs_from_bundle")
            pairs = Counter(map(tuple, bundle.edge_faces.tolist()))
            got = Counter(map(tuple, fwd.t().tolist()))
            if pairs != got:
                errs.append("parallel_multiplicity_changed")
    return errs


def degrees(data: Data) -> tuple[np.ndarray, np.ndarray]:
    """(multigraph degree, unique-neighbour degree) per node."""
    n = int(data.num_nodes)
    src, dst = data.edge_index.numpy()
    multi = np.bincount(src, minlength=n)
    if src.size:
        pairs = np.unique(np.stack([src, dst], 1), axis=0)
        unique = np.bincount(pairs[:, 0], minlength=n)
    else:
        unique = np.zeros(n, dtype=np.int64)
    return multi, unique


def graph_stats(data: Data) -> dict[str, Any]:
    n = int(data.num_nodes)
    ei = data.edge_index.numpy()
    m = ei.shape[1]
    multi, unique = degrees(data)
    if n:
        adj = coo_matrix((np.ones(m), (ei[0], ei[1])), shape=(n, n))
        n_comp = int(connected_components(adj, directed=False)[0])
    else:
        n_comp = 0
    pair_counts = Counter(map(tuple, ei[:, 0::2].T.tolist()))
    return {
        "nodes": n,
        "directed_edges": int(m),
        "cad_edges": int(m // 2),
        "isolated_nodes": int((multi == 0).sum()),
        "components": n_comp,
        "self_loops": int((ei[0] == ei[1]).sum()) if m else 0,
        "adjacent_pairs": len(pair_counts),
        "parallel_pairs": int(sum(1 for c in pair_counts.values() if c > 1)),
        "parallel_extra_edges": int(sum(c - 1 for c in pair_counts.values())),
        "max_parallel_multiplicity": int(max(pair_counts.values(), default=0)),
        "multi_degree_mean": float(multi.mean()) if n else 0.0,
        "multi_degree_max": int(multi.max()) if n else 0,
        "unique_degree_mean": float(unique.mean()) if n else 0.0,
        "unique_degree_max": int(unique.max()) if n else 0,
        "multi_degree_hist": dict(Counter(multi.tolist())),
        "unique_degree_hist": dict(Counter(unique.tolist())),
    }


def roundtrip_equal(data: Data) -> bool:
    """Serialise with ``torch.save`` and reload (weights_only); all fields must be identical."""
    buf = io.BytesIO()
    torch.save(data.to_dict(), buf)
    buf.seek(0)
    back = Data.from_dict(torch.load(buf, weights_only=True))
    if set(back.keys()) != set(data.keys()):
        return False
    for k in data.keys():  # noqa: SIM118 - Data.keys() is a method, not a dict view
        a, b = data[k], back[k]
        if isinstance(a, torch.Tensor):
            if not (isinstance(b, torch.Tensor) and a.dtype == b.dtype and torch.equal(a, b)):
                return False
        elif a != b:
            return False
    return True
