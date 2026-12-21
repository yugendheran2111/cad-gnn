"""FeatureBundle: per-part numerical features with exact B-Rep entity correspondence.

Row ``i`` of ``node_features`` describes canonical face ``face_ids[i]`` (Stage 03
``MapShapes`` order, so ``face_ids == arange(num_faces)``). Row ``j`` of ``edge_features``
describes canonical CAD edge ``edge_ids[j]`` shared by faces ``edge_faces[j] = (a, b)``
with ``a < b``. Only plain NumPy arrays and JSON metadata are stored (no OCP objects), so
bundles serialise to compact ``.npz`` bytes for the feature store.
"""

from __future__ import annotations

import io
import json
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from cad_gnn.features.schema import SCHEMA, FeatureSchema

_ARRAYS = ("face_ids", "node_features", "node_valid", "node_diagnostics", "edge_ids",
           "edge_faces", "edge_features", "edge_valid", "edge_diagnostics")


@dataclass
class FeatureBundle:
    part_id: str
    schema_version: str
    schema_fingerprint: str
    face_ids: np.ndarray          # (n,) int32
    node_features: np.ndarray     # (n, F) float32 model inputs
    node_valid: np.ndarray        # (n, F) bool: value is a real measurement
    node_diagnostics: np.ndarray  # (n, Dn) float64 raw measurements
    edge_ids: np.ndarray          # (m,) int32 canonical CAD edge ids, ascending
    edge_faces: np.ndarray        # (m, 2) int32 incident faces (a < b)
    edge_features: np.ndarray     # (m, E) float32
    edge_valid: np.ndarray        # (m, E) bool
    edge_diagnostics: np.ndarray  # (m, De) float64
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def num_faces(self) -> int:
        return int(self.face_ids.shape[0])

    @property
    def num_edges(self) -> int:
        return int(self.edge_ids.shape[0])

    # ------------------------------------------------------------------ selection
    def node_matrix(self, groups: list[str] | None = None,
                    schema: FeatureSchema = SCHEMA) -> np.ndarray:
        return self.node_features[:, schema.columns("face", groups)]

    def edge_matrix(self, groups: list[str] | None = None,
                    schema: FeatureSchema = SCHEMA) -> np.ndarray:
        return self.edge_features[:, schema.columns("edge", groups)]

    # ------------------------------------------------------------------ checks
    def validate(self, schema: FeatureSchema = SCHEMA) -> list[str]:
        """Structural checks; returns a list of problems (empty = valid)."""
        errs: list[str] = []
        n, m = self.num_faces, self.num_edges
        if self.schema_fingerprint != schema.fingerprint():
            errs.append("schema_fingerprint_mismatch")
        shapes = {
            "node_features": (n, schema.node_dim), "node_valid": (n, schema.node_dim),
            "node_diagnostics": (n, len(schema.node_diagnostics)),
            "edge_faces": (m, 2), "edge_features": (m, schema.edge_dim),
            "edge_valid": (m, schema.edge_dim),
            "edge_diagnostics": (m, len(schema.edge_diagnostics)),
        }
        for name, shp in shapes.items():
            if getattr(self, name).shape != shp:
                errs.append(f"shape:{name}{getattr(self, name).shape}!={shp}")
        if errs:
            return errs
        if not np.array_equal(self.face_ids, np.arange(n)):
            errs.append("face_ids_not_canonical")
        if self.node_features.dtype != np.float32 or self.edge_features.dtype != np.float32:
            errs.append("model_dtype_not_float32")
        if not np.isfinite(self.node_features).all():
            errs.append("non_finite_node_features")
        if not np.isfinite(self.edge_features).all():
            errs.append("non_finite_edge_features")
        if np.any(self.node_features[~self.node_valid] != 0):
            errs.append("masked_node_value_not_zero")
        if np.any(self.edge_features[~self.edge_valid] != 0):
            errs.append("masked_edge_value_not_zero")
        if m:
            a, b = self.edge_faces[:, 0], self.edge_faces[:, 1]
            if np.any(a >= b) or np.any(a < 0) or np.any(b >= n):
                errs.append("edge_faces_invalid")
            if np.any(np.diff(self.edge_ids) <= 0):
                errs.append("edge_ids_not_strictly_ascending")
        return errs

    # ------------------------------------------------------------------ serialisation
    def to_bytes(self) -> bytes:
        meta = {"part_id": self.part_id, "schema_version": self.schema_version,
                "schema_fingerprint": self.schema_fingerprint, "metadata": self.metadata}
        buf = io.BytesIO()
        np.savez_compressed(
            buf, **{k: getattr(self, k) for k in _ARRAYS},
            meta=np.frombuffer(json.dumps(meta, default=_json_default).encode(), np.uint8))
        return buf.getvalue()

    @classmethod
    def from_bytes(cls, data: bytes) -> FeatureBundle:
        with np.load(io.BytesIO(data), allow_pickle=False) as z:
            arrays = {k: z[k] for k in _ARRAYS}
            meta = json.loads(z["meta"].tobytes().decode())
        return cls(part_id=meta["part_id"], schema_version=meta["schema_version"],
                   schema_fingerprint=meta["schema_fingerprint"], metadata=meta["metadata"],
                   **arrays)


def _json_default(o: Any) -> Any:
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o).__name__)
