"""Stage 10 ablation variants: definitions, input views, models and run bookkeeping.

The six experiments share the frozen splits, normalisation, class weights and optimiser.
Every graph variant is derived from the *same* stacked graphs, so variants that share a
seed see identical graph batch orders (the shuffle depends only on ``(seed, epoch)``).

* A ``mlp``: face-only MLP (Stage 08).
* B ``no_message``: GINE architecture, but every graph has empty ``edge_index``/``edge_attr``,
  so no neighbour contributions; nodes and the ``(1 + eps) h`` self-update are kept.
* C ``gin``: GINConv over the same adjacency; no edge attributes.
* D ``gine``: edge-aware GINE (Stage 09).
* E ``gine_full``: GINE with the ``full`` preset (28 node, 21 edge features).
* F ``gine_const_edge``: GINE with every 21-dim edge vector replaced by zeros; adjacency
  and parallel edges are kept.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import torch
from torch import nn

from cad_gnn.features.schema import SCHEMA, FeatureSchema
from cad_gnn.graph.presets import get_preset
from cad_gnn.models.gin import FaceGIN, GINConfig
from cad_gnn.models.gine import FaceGINE, GINEConfig
from cad_gnn.models.mlp import FaceMLP, MLPConfig, count_parameters
from cad_gnn.training.graph_data import GraphTensors

EDGE_INPUTS = ("none", "empty", "adjacency", "attributes", "zeros")


@dataclass(frozen=True)
class ExperimentSpec:
    key: str            # A..F
    slug: str
    label: str
    model: str          # mlp | gine | gin
    preset: str         # feature preset (node/edge columns)
    graph_preset: str   # stacked graph cache the inputs are derived from
    edge_input: str     # none | empty | adjacency | attributes | zeros
    description: str


EXPERIMENTS: dict[str, ExperimentSpec] = {s.key: s for s in (
    ExperimentSpec("A", "mlp", "Face-only MLP", "mlp", "face_only", "face_only_edge_aware",
                   "none", "23 node features, no graph"),
    ExperimentSpec("B", "no_message", "No-message GINE", "gine", "face_only_edge_aware",
                   "face_only_edge_aware", "empty",
                   "GINE architecture with empty edge_index/edge_attr (no neighbours)"),
    ExperimentSpec("C", "gin", "Adjacency-only GIN", "gin", "face_only_adjacency",
                   "face_only_edge_aware", "adjacency",
                   "GINConv over the CAD adjacency, no edge attributes"),
    ExperimentSpec("D", "gine", "Edge-aware GINE", "gine", "face_only_edge_aware",
                   "face_only_edge_aware", "attributes",
                   "GINEConv with 21 edge attributes (Stage 09)"),
    ExperimentSpec("E", "gine_full", "Full GINE", "gine", "full", "full", "attributes",
                   "GINEConv with 28 node and 21 edge features"),
    ExperimentSpec("F", "gine_const_edge", "Constant-edge GINE", "gine",
                   "face_only_edge_aware", "face_only_edge_aware", "zeros",
                   "GINEConv with all edge attributes set to zero"),
)}

# (minuend, subtrahend, what the difference compares)
VALIDATION_COMPARISONS: tuple[tuple[str, str, str], ...] = (
    ("B", "A", "architecture and training differences (no neighbours either way)"),
    ("C", "B", "graph context (adjacency messages vs none)"),
    ("D", "C", "edge-aware GINE vs adjacency-only GIN"),
    ("D", "F", "informative edge attributes (same operator and parameters)"),
    ("D", "B", "combined graph and edge contribution"),
    ("E", "D", "additional topology node features"),
)
# (reference, compared) pairs for the final test bootstrap: compared - reference
TEST_COMPARISONS: tuple[tuple[str, str, str], ...] = (
    ("A", "D", "MLP vs standard GINE"),
    ("C", "D", "GIN vs GINE"),
    ("F", "D", "constant-edge GINE vs standard GINE"),
    ("D", "E", "standard GINE vs full GINE"),
    ("B", "C", "no-message vs adjacency-only GIN"),
)


def get_experiment(key: str) -> ExperimentSpec:
    try:
        return EXPERIMENTS[key]
    except KeyError as exc:
        raise KeyError(f"unknown experiment {key!r}; choose from {sorted(EXPERIMENTS)}") \
            from exc


# --------------------------------------------------------------------------- inputs
def edge_view(gt: GraphTensors, edge_input: str) -> GraphTensors:
    """Model inputs for one variant, derived from stacked edge-aware graphs.

    Nodes, labels, graph membership and batch order are never changed.
    """
    if edge_input not in EDGE_INPUTS:
        raise ValueError(f"unknown edge input {edge_input!r}")
    if edge_input in ("attributes", "none"):
        return gt
    if edge_input == "zeros":
        # stride-0 view: every row is the same zero vector, no extra memory
        e, d = gt.edge_attr.shape
        return replace(gt, edge_attr=gt.edge_attr.new_zeros(1, d).expand(e, d))
    if edge_input == "adjacency":
        return replace(gt, edge_attr=gt.edge_attr[:, :0])
    # empty: no edges at all, so no neighbour can contribute
    return replace(gt, edge_index=gt.edge_index[:, :0], edge_attr=gt.edge_attr[:0],
                   edge_ptr=torch.zeros_like(gt.edge_ptr))


def check_matched_nodes(schema: FeatureSchema = SCHEMA) -> None:
    """A, B, C, D and F must see exactly the same 23 node columns."""
    cols = {k: get_preset(s.preset).node_columns(schema)
            for k, s in EXPERIMENTS.items() if s.key != "E"}
    if len({tuple(v) for v in cols.values()}) != 1:
        raise RuntimeError(f"matched experiments use different node columns: {cols}")


# --------------------------------------------------------------------------- models
def model_config(spec: ExperimentSpec, num_classes: int, hidden_dim: int, num_layers: int,
                 dropout: float, mlp_arch: dict | None = None,
                 schema: FeatureSchema = SCHEMA) -> MLPConfig | GINEConfig | GINConfig:
    if spec.model == "mlp":
        if mlp_arch is None:
            raise ValueError("the MLP reuses the Stage 08 architecture: pass mlp_arch")
        cfg = MLPConfig.from_dict(mlp_arch)
        n, _ = get_preset(spec.preset).dims(schema)
        if cfg.in_dim != n or cfg.num_classes != num_classes:
            raise ValueError("Stage 08 MLP architecture does not match the preset")
        return cfg
    if spec.model == "gin":
        return GINConfig.for_preset(num_classes, spec.preset, hidden_dim, num_layers,
                                    dropout, schema)
    return GINEConfig.for_preset(num_classes, spec.preset, hidden_dim, num_layers, dropout,
                                 schema)


def build_model(cfg: MLPConfig | GINEConfig | GINConfig) -> nn.Module:
    if isinstance(cfg, MLPConfig):
        return FaceMLP(cfg)
    if isinstance(cfg, GINConfig):
        return FaceGIN(cfg)
    return FaceGINE(cfg)


def config_from_meta(meta: dict) -> MLPConfig | GINEConfig | GINConfig:
    arch, name = meta["architecture"], meta["model_name"]
    return {"FaceMLP": MLPConfig, "FaceGINE": GINEConfig, "FaceGIN": GINConfig}[name] \
        .from_dict(arch)


def active_parameters(model: nn.Module, edge_input: str) -> int:
    """Parameters that can influence the logits given the variant's inputs.

    * empty edges: the GINEConv edge projections (weight and bias) never see an edge.
    * zero edges: the projection weights multiply zeros; only the biases act.
    """
    total = count_parameters(model)
    if not isinstance(model, FaceGINE) or edge_input == "attributes":
        return total
    unused = 0
    for blk in model.blocks:
        unused += blk.conv.lin.weight.numel()
        if edge_input == "empty":
            unused += blk.conv.lin.bias.numel()
    return total - unused


def forward_fn(model: nn.Module, b: Any) -> tuple[torch.Tensor, torch.Tensor]:
    """Same call for every graph variant (FaceGIN accepts 0-column ``edge_attr``)."""
    return model(b.x, b.edge_index, b.edge_attr), b.y


def mlp_forward(model: nn.Module, b: Any) -> tuple[torch.Tensor, torch.Tensor]:
    return model(b[0]), b[1]


# --------------------------------------------------------------------------- bookkeeping
def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_name(key: str, seed: int) -> str:
    return f"{key}_{EXPERIMENTS[key].slug}_seed{seed}"


def is_complete(ckpt: dict, max_epochs: int) -> bool:
    return bool(ckpt.get("stopped_early")) or int(ckpt.get("epoch", 0)) >= max_epochs
