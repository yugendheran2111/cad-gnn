"""Edge-aware face classifier with GINEConv message passing (Stage 09).

Operation order (fixed, documented):

    h0 = ReLU(Linear(x))                                     node encoder
    for each block l (independent parameters):
        m  = GINEConv_l(h, edge_index, edge_attr)            (1 + eps_l) h_i
                                                             + MLP(sum_j ReLU(h_j + W_e e_ji))
        h  = Dropout(ReLU(LayerNorm(h + m)))                 residual -> norm -> act -> drop
    logits = Linear(Dropout(ReLU(Linear(h))))                per-face head, no pooling

Edge attributes are projected **once**, by GINEConv's own ``lin`` (``edge_dim`` set); there
is no separate edge encoder. Sum aggregation over the directed edges keeps parallel CAD
edges as separate messages. Isolated faces and zero-edge graphs receive no messages and
reduce to ``(1 + eps) h``. No self-loops are added and nothing is pooled, so predictions
are per face and graphs in a batch cannot exchange information.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import torch
from torch import nn
from torch_geometric.nn import GINEConv

from cad_gnn.features.schema import SCHEMA, FeatureSchema
from cad_gnn.graph.presets import get_preset


@dataclass(frozen=True)
class GINEConfig:
    node_dim: int
    edge_dim: int
    num_classes: int
    hidden_dim: int = 64
    num_layers: int = 3
    dropout: float = 0.2
    preset: str = "face_only_edge_aware"
    name: str = field(default="FaceGINE")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> GINEConfig:
        return cls(**d)

    @classmethod
    def for_preset(cls, num_classes: int, preset: str = "face_only_edge_aware",
                   hidden_dim: int = 64, num_layers: int = 3, dropout: float = 0.2,
                   schema: FeatureSchema = SCHEMA) -> GINEConfig:
        p = get_preset(preset)
        n, e = p.dims(schema)
        if p.edge_mode != "attributes" or e == 0:
            raise ValueError(f"preset {preset!r} has no edge attributes")
        return cls(node_dim=n, edge_dim=e, num_classes=num_classes, hidden_dim=hidden_dim,
                   num_layers=num_layers, dropout=dropout, preset=preset)


class GINEBlock(nn.Module):
    def __init__(self, hidden: int, edge_dim: int, dropout: float) -> None:
        super().__init__()
        mlp = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
        self.conv = GINEConv(mlp, train_eps=True, edge_dim=edge_dim)
        self.norm = nn.LayerNorm(hidden)
        self.drop = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor, edge_index: torch.Tensor,
                edge_attr: torch.Tensor) -> torch.Tensor:
        m = self.conv(h, edge_index, edge_attr)
        return self.drop(torch.relu(self.norm(h + m)))


class FaceGINE(nn.Module):
    def __init__(self, cfg: GINEConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.encoder = nn.Sequential(nn.Linear(cfg.node_dim, cfg.hidden_dim), nn.ReLU())
        self.blocks = nn.ModuleList(GINEBlock(cfg.hidden_dim, cfg.edge_dim, cfg.dropout)
                                    for _ in range(cfg.num_layers))
        self.head = nn.Sequential(nn.Linear(cfg.hidden_dim, cfg.hidden_dim), nn.ReLU(),
                                  nn.Dropout(cfg.dropout),
                                  nn.Linear(cfg.hidden_dim, cfg.num_classes))

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor,
                edge_attr: torch.Tensor) -> torch.Tensor:
        if x.dim() != 2 or x.shape[1] != self.cfg.node_dim:
            raise ValueError(f"expected [N, {self.cfg.node_dim}] node features, "
                             f"got {tuple(x.shape)}")
        if edge_attr.shape != (edge_index.shape[1], self.cfg.edge_dim):
            raise ValueError(f"edge_attr {tuple(edge_attr.shape)} does not match "
                             f"{edge_index.shape[1]} edges x {self.cfg.edge_dim}")
        h = self.encoder(x)
        for block in self.blocks:
            h = block(h, edge_index, edge_attr)
        return self.head(h)
