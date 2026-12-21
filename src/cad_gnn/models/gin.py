"""Adjacency-only face classifier with GINConv message passing (Stage 10, experiment C).

It mirrors :class:`cad_gnn.models.gine.FaceGINE` block for block. The only change is the
operator: GINConv takes no edge attributes.

    h0 = ReLU(Linear(x))
    for each block l:
        m = GINConv_l(h, edge_index)        MLP((1 + eps_l) h_i + sum_j h_j)
        h = Dropout(ReLU(LayerNorm(h + m)))
    logits = Linear(Dropout(ReLU(Linear(h))))

Because GINConv has no edge projection, FaceGIN has ``num_layers * (edge_dim + 1) * hidden``
fewer parameters than FaceGINE.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import torch
from torch import nn
from torch_geometric.nn import GINConv

from cad_gnn.features.schema import SCHEMA, FeatureSchema
from cad_gnn.graph.presets import get_preset


@dataclass(frozen=True)
class GINConfig:
    node_dim: int
    num_classes: int
    hidden_dim: int = 64
    num_layers: int = 3
    dropout: float = 0.2
    preset: str = "face_only_adjacency"
    name: str = field(default="FaceGIN")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> GINConfig:
        return cls(**d)

    @classmethod
    def for_preset(cls, num_classes: int, preset: str = "face_only_adjacency",
                   hidden_dim: int = 64, num_layers: int = 3, dropout: float = 0.2,
                   schema: FeatureSchema = SCHEMA) -> GINConfig:
        p = get_preset(preset)
        n, e = p.dims(schema)
        if p.edge_mode != "adjacency" or e != 0:
            raise ValueError(f"preset {preset!r} is not an adjacency-only preset")
        return cls(node_dim=n, num_classes=num_classes, hidden_dim=hidden_dim,
                   num_layers=num_layers, dropout=dropout, preset=preset)


class GINBlock(nn.Module):
    def __init__(self, hidden: int, dropout: float) -> None:
        super().__init__()
        mlp = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
        self.conv = GINConv(mlp, train_eps=True)
        self.norm = nn.LayerNorm(hidden)
        self.drop = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        m = self.conv(h, edge_index)
        return self.drop(torch.relu(self.norm(h + m)))


class FaceGIN(nn.Module):
    def __init__(self, cfg: GINConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.encoder = nn.Sequential(nn.Linear(cfg.node_dim, cfg.hidden_dim), nn.ReLU())
        self.blocks = nn.ModuleList(GINBlock(cfg.hidden_dim, cfg.dropout)
                                    for _ in range(cfg.num_layers))
        self.head = nn.Sequential(nn.Linear(cfg.hidden_dim, cfg.hidden_dim), nn.ReLU(),
                                  nn.Dropout(cfg.dropout),
                                  nn.Linear(cfg.hidden_dim, cfg.num_classes))

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor,
                edge_attr: torch.Tensor | None = None) -> torch.Tensor:
        """``edge_attr`` exists only for call compatibility. It must be None or have zero
        columns: FaceGIN refuses edge features rather than silently ignoring them."""
        if x.dim() != 2 or x.shape[1] != self.cfg.node_dim:
            raise ValueError(f"expected [N, {self.cfg.node_dim}] node features, "
                             f"got {tuple(x.shape)}")
        if edge_attr is not None and (edge_attr.dim() != 2 or edge_attr.shape[1] != 0):
            raise ValueError("FaceGIN is adjacency-only: edge_attr must be None or have "
                             f"0 columns, got {tuple(edge_attr.shape)}")
        h = self.encoder(x)
        for block in self.blocks:
            h = block(h, edge_index)
        return self.head(h)
