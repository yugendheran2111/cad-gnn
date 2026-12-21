"""Schema-aware, train-only feature standardisation (preprocessing v1.0).

Column treatment is derived from schema metadata, never from hard-coded indices:

========================  ==========  ==================================================
column kind               treatment   reason
========================  ==========  ==================================================
one-hot (``unit``)        identity    categorical indicators
flag (``unit``)           identity    binary flags and validity indicators
unit vector (normals)     identity    unit length and rotation equivariance must survive
sin / cos transforms      identity    already bounded in [-1, 1] with geometric meaning
face_pose centroids       identity    bbox-centred / L, bounded by 0.5; per-axis scaling
                                      would make the frame anisotropic
everything else           z-score     area fractions, scaled areas, asinh curvatures,
                                      log counts, angle variation, length ratios
========================  ==========  ==================================================

``z = (x - mean) / std`` with mean and population std fitted on valid entries
(``*_valid`` mask) of the training split only. Columns with ``std < MIN_STD`` keep their
mean shift but use ``std = 1``. After the transform, every invalid entry is set to ``0``:
for z-scored columns this is the training mean (neutral), for identity columns it is the
schema's own missing value. Validity masks are never changed.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch_geometric.data import Data

from cad_gnn.features.bundle import FeatureBundle
from cad_gnn.features.schema import SCHEMA, FeatureSchema, FeatureSpec

PREPROCESSING_VERSION = "1.0"
MIN_STD = 1e-6


class NormalizerMismatchError(ValueError):
    """Stored statistics do not belong to this schema or training split."""


def column_treatment(spec: FeatureSpec) -> tuple[str, str]:
    """(mode, reason) for one schema column; mode is ``zscore`` or ``identity``."""
    if spec.unit == "one-hot":
        return "identity", "one-hot category"
    if spec.unit == "flag":
        return "identity", "binary flag / validity indicator"
    if spec.unit == "unit vector":
        return "identity", "unit normal (keeps unit length and equivariance)"
    if spec.transform.startswith(("sin(", "cos(")):
        return "identity", "bounded sine/cosine"
    if spec.group == "face_pose":
        return "identity", "bbox-normalised centroid (isotropic, bounded by 0.5)"
    return "zscore", f"continuous ({spec.transform})"


@dataclass
class ColumnStats:
    name: str
    group: str
    mode: str
    reason: str
    mean: float = 0.0
    std: float = 1.0
    count: int = 0
    constant: bool = False
    raw_min: float = float("nan")
    raw_max: float = float("nan")


class _Accumulator:
    """Chan/Welford parallel mean-variance over masked columns (float64)."""

    def __init__(self, d: int) -> None:
        self.n = np.zeros(d)
        self.mean = np.zeros(d)
        self.m2 = np.zeros(d)
        self.lo = np.full(d, np.inf)
        self.hi = np.full(d, -np.inf)

    def update(self, x: np.ndarray, valid: np.ndarray) -> None:
        if x.shape[0] == 0:
            return
        x = x.astype(np.float64)
        v = valid.astype(bool)
        nb = v.sum(0).astype(float)
        sb = np.where(v, x, 0.0).sum(0)
        mb = np.divide(sb, nb, out=np.zeros_like(sb), where=nb > 0)
        m2b = np.where(v, (x - mb) ** 2, 0.0).sum(0)
        n = self.n + nb
        delta = mb - self.mean
        with np.errstate(invalid="ignore", divide="ignore"):
            frac = np.where(n > 0, nb / np.maximum(n, 1), 0.0)
        self.mean = self.mean + delta * frac
        self.m2 = self.m2 + m2b + delta ** 2 * self.n * frac
        self.n = n
        self.lo = np.minimum(self.lo, np.where(v, x, np.inf).min(0))
        self.hi = np.maximum(self.hi, np.where(v, x, -np.inf).max(0))


class FeatureNormalizer:
    """Fitted node/edge standardisation; applied to full-width graphs before presets."""

    def __init__(self, node: list[ColumnStats], edge: list[ColumnStats], *,
                 schema_version: str, schema_fingerprint: str, train_fingerprint: str,
                 num_train_parts: int, version: str = PREPROCESSING_VERSION) -> None:
        self.node, self.edge = node, edge
        self.schema_version = schema_version
        self.schema_fingerprint = schema_fingerprint
        self.train_fingerprint = train_fingerprint
        self.num_train_parts = num_train_parts
        self.version = version
        self._tensors: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    # ------------------------------------------------------------------ fitting
    @classmethod
    def fit(cls, bundles: Iterable[FeatureBundle], train_fingerprint: str,
            schema: FeatureSchema = SCHEMA) -> FeatureNormalizer:
        acc_n, acc_e = _Accumulator(schema.node_dim), _Accumulator(schema.edge_dim)
        parts = 0
        for b in bundles:
            if b.schema_fingerprint != schema.fingerprint():
                raise NormalizerMismatchError(f"{b.part_id}: schema mismatch")
            acc_n.update(b.node_features, b.node_valid)
            acc_e.update(b.edge_features, b.edge_valid)  # unique CAD edges
            parts += 1
        if parts == 0:
            raise ValueError("cannot fit normalisation on an empty training split")
        return cls(_columns(schema.node, acc_n), _columns(schema.edge, acc_e),
                   schema_version=schema.version,
                   schema_fingerprint=schema.fingerprint(),
                   train_fingerprint=train_fingerprint, num_train_parts=parts)

    # ------------------------------------------------------------------ applying
    def _params(self, entity: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if entity not in self._tensors:
            cols = self.node if entity == "node" else self.edge
            z = torch.tensor([c.mode == "zscore" for c in cols])
            mean = torch.tensor([c.mean if c.mode == "zscore" else 0.0 for c in cols],
                                dtype=torch.float64)
            std = torch.tensor([c.std if c.mode == "zscore" else 1.0 for c in cols],
                               dtype=torch.float64)
            self._tensors[entity] = (z, mean, std)
        return self._tensors[entity]

    def transform_matrix(self, entity: str, x: torch.Tensor,
                         valid: torch.Tensor) -> torch.Tensor:
        """New float32 matrix; ``x`` is not modified. ``entity`` is 'node' or 'edge'."""
        z, mean, std = self._params(entity)
        if x.shape[1] != len(z):
            raise NormalizerMismatchError(f"{entity}: {x.shape[1]} columns != {len(z)}")
        out = ((x.to(torch.float64) - mean) / std).to(torch.float32)
        out = torch.where(z, out, x.to(torch.float32))
        out = torch.where(valid.bool(), out, torch.zeros((), dtype=torch.float32))
        if not torch.isfinite(out).all():
            raise ValueError("non-finite value after normalisation")
        return out

    def transform(self, data: Data, schema: FeatureSchema = SCHEMA) -> Data:
        """Normalised copy of a full-width graph (``bundle_to_data`` output)."""
        if schema.fingerprint() != self.schema_fingerprint:
            raise NormalizerMismatchError("graph schema differs from the fitted schema")
        out = data.clone()
        out.x = self.transform_matrix("node", data.x, data.x_valid)
        if getattr(data, "edge_attr", None) is not None:
            out.edge_attr = self.transform_matrix("edge", data.edge_attr,
                                                  data.edge_attr_valid)
        out.normalized = True
        return out

    # ------------------------------------------------------------------ persistence
    def to_dict(self) -> dict[str, Any]:
        return {"preprocessing_version": self.version,
                "schema_version": self.schema_version,
                "schema_fingerprint": self.schema_fingerprint,
                "train_split_fingerprint": self.train_fingerprint,
                "num_train_parts": self.num_train_parts,
                "min_std": MIN_STD,
                "invalid_replacement": 0.0,
                "node": [asdict(c) for c in self.node],
                "edge": [asdict(c) for c in self.edge]}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> FeatureNormalizer:
        return cls([ColumnStats(**c) for c in d["node"]],
                   [ColumnStats(**c) for c in d["edge"]],
                   schema_version=d["schema_version"],
                   schema_fingerprint=d["schema_fingerprint"],
                   train_fingerprint=d["train_split_fingerprint"],
                   num_train_parts=d["num_train_parts"],
                   version=d["preprocessing_version"])

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.to_dict(), indent=1) + "\n",
                              encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path, schema: FeatureSchema = SCHEMA,
             train_fingerprint: str | None = None) -> FeatureNormalizer:
        norm = cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
        if norm.schema_fingerprint != schema.fingerprint() \
                or [c.name for c in norm.node] != schema.node_names \
                or [c.name for c in norm.edge] != schema.edge_names:
            raise NormalizerMismatchError(f"{path}: fitted for schema {norm.schema_version}")
        if train_fingerprint is not None and train_fingerprint != norm.train_fingerprint:
            raise NormalizerMismatchError(f"{path}: fitted on a different training split")
        return norm

    def __eq__(self, other: object) -> bool:
        return isinstance(other, FeatureNormalizer) and self.to_dict() == other.to_dict()

    __hash__ = None  # type: ignore[assignment]


def _columns(specs: tuple[FeatureSpec, ...], acc: _Accumulator) -> list[ColumnStats]:
    out = []
    for i, s in enumerate(specs):
        mode, reason = column_treatment(s)
        n = int(acc.n[i])
        mean = float(acc.mean[i]) if n else 0.0
        std = float(np.sqrt(acc.m2[i] / n)) if n else 0.0
        const = std < MIN_STD
        out.append(ColumnStats(
            s.name, s.group, mode, reason, mean=mean if mode == "zscore" else 0.0,
            std=(1.0 if const else std) if mode == "zscore" else 1.0, count=n,
            constant=bool(const),
            raw_min=float(acc.lo[i]) if n else float("nan"),
            raw_max=float(acc.hi[i]) if n else float("nan")))
    return out
