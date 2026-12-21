"""Deployed FaceGINE inference: frozen normalisation -> graph -> per-face probabilities.

The model is loaded once per :class:`FeatureRecognizer` and reused. Inputs are a
:class:`FeatureBundle` computed from geometry alone; nothing label-related is read.
Softmax scores are *uncalibrated* model scores, not probabilities of correctness.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from cad_gnn.datasets.normalization import FeatureNormalizer
from cad_gnn.features.bundle import FeatureBundle
from cad_gnn.features.schema import NODE_DIAGNOSTICS, SCHEMA
from cad_gnn.graph.build import apply_preset, bundle_to_data
from cad_gnn.graph.presets import get_preset
from cad_gnn.inference.manifest import (
    DEFAULT_MANIFEST,
    DeploymentManifest,
    ManifestError,
    check_checkpoint_meta,
    load_manifest,
)
from cad_gnn.training.ablation import build_model, config_from_meta
from cad_gnn.training.checkpoint import load_checkpoint

SURFACE_TYPES = ("plane", "cylinder", "cone", "sphere", "torus", "bezier", "bspline",
                 "revolution", "extrusion", "offset", "other")


@dataclass
class FacePredictions:
    probabilities: np.ndarray   # (n, K) float32 softmax scores (uncalibrated)
    predicted: np.ndarray       # (n,) int64
    class_names: list[str]
    device: str
    timings_ms: dict[str, float] = field(default_factory=dict)

    @property
    def top_score(self) -> np.ndarray:
        return self.probabilities.max(1)

    def top_k(self, face: int, k: int = 3) -> list[tuple[str, float]]:
        p = self.probabilities[face]
        order = np.argsort(-p, kind="stable")[:k]
        return [(self.class_names[i], float(p[i])) for i in order]

    def class_counts(self) -> dict[str, int]:
        c = np.bincount(self.predicted, minlength=len(self.class_names))
        return {n: int(c[i]) for i, n in enumerate(self.class_names)}


def resolve_device(device: str | None) -> torch.device:
    """``cpu`` by default (lowest single-part latency in Stage 10); ``cuda`` if requested."""
    if device in (None, "", "cpu"):
        return torch.device("cpu")
    if device.startswith("cuda"):
        if not torch.cuda.is_available():
            raise ManifestError("CUDA was requested but is not available; use --device cpu.")
        return torch.device(device)
    raise ValueError(f"unknown device {device!r}")


class FeatureRecognizer:
    """The deployment model plus its frozen preprocessing, validated against the manifest."""

    def __init__(self, manifest: DeploymentManifest | str | Path = DEFAULT_MANIFEST,
                 device: str | None = "cpu") -> None:
        self.manifest = manifest if isinstance(manifest, DeploymentManifest) \
            else load_manifest(manifest)
        m = self.manifest
        self.device = resolve_device(device)
        ck = load_checkpoint(m.checkpoint, map_location="cpu")
        check_checkpoint_meta(m, ck["meta"])
        self.meta = ck["meta"]
        self.model = build_model(config_from_meta(ck["meta"]))
        self.model.load_state_dict(ck["model_state"])
        self.model.to(self.device).eval()
        self.normalizer = FeatureNormalizer.load(
            m.normalization_file,
            train_fingerprint=m.raw["normalization"]["normalization_train_fingerprint"])
        self.preset = get_preset(m.preset)
        self.class_names = m.class_names
        self.num_parameters = sum(p.numel() for p in self.model.parameters())
        self._check_feature_names()

    def _check_feature_names(self) -> None:
        node = [SCHEMA.node_names[i] for i in self.preset.node_columns(SCHEMA)]
        edge = [SCHEMA.edge_names[i] for i in self.preset.edge_columns(SCHEMA)]
        if node != self.manifest.raw["node_feature_names"] or \
                edge != self.manifest.raw["edge_feature_names"]:
            raise ManifestError("graph preset feature names differ from the manifest")
        if len(node) != self.manifest.architecture["node_dim"] or \
                len(edge) != self.manifest.architecture["edge_dim"]:
            raise ManifestError("graph preset dimensions differ from the manifest")

    def to(self, device: str) -> FeatureRecognizer:
        self.device = resolve_device(device)
        self.model.to(self.device)
        return self

    def graph_inputs(self, bundle: FeatureBundle) -> tuple[torch.Tensor, ...]:
        if bundle.schema_fingerprint != SCHEMA.fingerprint():
            raise ManifestError(f"bundle schema {bundle.schema_fingerprint} != "
                                f"{SCHEMA.fingerprint()}")
        d = apply_preset(self.normalizer.transform(bundle_to_data(bundle)), self.preset)
        return d.x, d.edge_index, d.edge_attr

    def predict(self, bundle: FeatureBundle) -> FacePredictions:
        t0 = time.perf_counter()
        x, ei, ea = self.graph_inputs(bundle)
        x, ei, ea = x.to(self.device), ei.to(self.device), ea.to(self.device)
        t1 = time.perf_counter()
        with torch.inference_mode():
            logits = self.model(x, ei, ea)
            prob = torch.softmax(logits.float(), dim=1)
            if self.device.type == "cuda":
                torch.cuda.synchronize()
        t2 = time.perf_counter()
        p = prob.cpu().numpy().astype(np.float32)
        return FacePredictions(p, p.argmax(1).astype(np.int64), self.class_names,
                               str(self.device), {"graph_construction": 1000 * (t1 - t0),
                                                  "model_forward": 1000 * (t2 - t1)})


def face_details(bundle: FeatureBundle, face: int, scale_known: bool = True
                 ) -> dict[str, Any]:
    """Human-readable geometric facts about one canonical face (from its feature bundle)."""
    names = SCHEMA.node_names
    row = bundle.node_features[face]
    diag = dict(zip(NODE_DIAGNOSTICS, bundle.node_diagnostics[face], strict=True))
    surf = [t for t in SURFACE_TYPES if row[names.index(f"surf_{t}")] > 0.5]
    ef = bundle.edge_faces
    neighbours = sorted({int(b) for a, b in ef if a == face} |
                        {int(a) for a, b in ef if b == face})
    area = diag["area_mm2"]
    kmin, kmax = diag["k_min_per_mm"], diag["k_max_per_mm"]
    curv_ok = bool(row[names.index("curvature_valid")] > 0.5) and \
        np.isfinite(kmin) and np.isfinite(kmax)
    return {
        "face_id": int(face),
        "surface_type": surf[0] if surf else "unknown",
        "area_mm2": float(area) if scale_known and np.isfinite(area) else None,
        "area_fraction": float(row[names.index("area_fraction")]),
        "adjacent_faces": len(neighbours),
        "neighbours": neighbours,
        "boundary_edges": int(diag["num_edges"]) if np.isfinite(diag["num_edges"]) else None,
        "inner_loops": int(diag["num_inner_loops"])
        if np.isfinite(diag["num_inner_loops"]) else None,
        "curvature_per_mm": (float(kmin), float(kmax)) if curv_ok else None,
    }
