"""Face-only MLP baseline (Stage 08).

The model maps each face's feature vector independently to class logits. ``forward``
accepts a single ``[num_faces, in_dim]`` tensor: it has no access to ``edge_index``,
``edge_attr``, identifiers, labels or any graph structure, so predictions for a face cannot
depend on its neighbours. The input width comes from the ``face_only`` preset, which has
no topology-derived columns (no neighbour counts).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass, field

import torch
from torch import nn

from cad_gnn.features.schema import SCHEMA, FeatureSchema
from cad_gnn.graph.presets import get_preset


@dataclass(frozen=True)
class MLPConfig:
    in_dim: int
    num_classes: int
    hidden_dims: tuple[int, ...] = (128, 128, 64)
    dropout: float = 0.2
    preset: str = "face_only"
    name: str = field(default="FaceMLP")

    def to_dict(self) -> dict:
        d = asdict(self)
        d["hidden_dims"] = list(self.hidden_dims)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> MLPConfig:
        return cls(**{**d, "hidden_dims": tuple(d["hidden_dims"])})

    @classmethod
    def for_preset(cls, num_classes: int, preset: str = "face_only",
                   hidden_dims: Sequence[int] = (128, 128, 64), dropout: float = 0.2,
                   schema: FeatureSchema = SCHEMA) -> MLPConfig:
        """Input width derived from the schema; refuses presets with topology columns."""
        p = get_preset(preset)
        topo = [g for g in p.node_groups if schema.group(g).invariance == "topological"]
        if topo:
            raise ValueError(f"preset {preset!r} contains topology groups {topo}; "
                             "a face-only MLP must not see neighbour counts")
        return cls(in_dim=p.dims(schema)[0], num_classes=num_classes,
                   hidden_dims=tuple(hidden_dims), dropout=dropout, preset=preset)


class FaceMLP(nn.Module):
    """Linear -> ReLU -> Dropout blocks, then a linear classifier returning raw logits."""

    def __init__(self, cfg: MLPConfig) -> None:
        super().__init__()
        self.cfg = cfg
        layers: list[nn.Module] = []
        width = cfg.in_dim
        for h in cfg.hidden_dims:
            layers += [nn.Linear(width, h), nn.ReLU(), nn.Dropout(cfg.dropout)]
            width = h
        layers.append(nn.Linear(width, cfg.num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 2 or x.shape[1] != self.cfg.in_dim:
            raise ValueError(f"expected [N, {self.cfg.in_dim}] face features, "
                             f"got {tuple(x.shape)}")
        return self.net(x)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
