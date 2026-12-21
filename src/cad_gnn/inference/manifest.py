"""Deployment manifest (Stage 10) loading and validation.

The manifest pins the deployed checkpoint (path and SHA-256), its architecture, the feature
schema, the frozen normalisation statistics and the class mapping. Everything the viewer
loads is checked against it before a single prediction is made.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cad_gnn.features.schema import SCHEMA
from cad_gnn.utils.config import resolve_path

DEFAULT_MANIFEST = "results/evaluation/deployment_manifest.json"


class ManifestError(RuntimeError):
    """The deployment manifest or a file it references does not match."""


def file_sha256(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


@dataclass(frozen=True)
class DeploymentManifest:
    path: Path
    raw: dict[str, Any]

    @property
    def checkpoint(self) -> Path:
        return resolve_path(self.raw["checkpoint"])

    @property
    def checkpoint_sha256(self) -> str:
        return self.raw["checkpoint_sha256"]

    @property
    def architecture(self) -> dict[str, Any]:
        return dict(self.raw["architecture"])

    @property
    def preset(self) -> str:
        return self.raw["preset"]

    @property
    def class_names(self) -> list[str]:
        mapping = self.raw["class_mapping"]
        return [mapping[str(i)] for i in range(len(mapping))]

    @property
    def normalization_file(self) -> Path:
        return resolve_path(self.raw["normalization"]["normalization_file"])

    @property
    def model_label(self) -> str:
        return f"{self.raw['model_name']} seed {self.raw['seed']} ({self.checkpoint_sha256[:8]})"


def load_manifest(path: str | Path = DEFAULT_MANIFEST, *, verify_files: bool = True
                  ) -> DeploymentManifest:
    """Read the manifest and check schema, class mapping and file hashes."""
    p = resolve_path(path)
    if not p.exists():
        raise ManifestError(f"deployment manifest not found: {p} (run Stage 10 first)")
    raw = json.loads(p.read_text(encoding="utf-8"))
    for key in ("checkpoint", "checkpoint_sha256", "architecture", "class_mapping",
                "feature_schema", "normalization", "preset", "node_feature_names",
                "edge_feature_names"):
        if key not in raw:
            raise ManifestError(f"manifest lacks {key!r}")
    m = DeploymentManifest(p, raw)
    fs = raw["feature_schema"]
    if fs["version"] != SCHEMA.version or fs["fingerprint"] != SCHEMA.fingerprint():
        raise ManifestError(f"feature schema mismatch: manifest {fs}, code "
                            f"{SCHEMA.version}/{SCHEMA.fingerprint()}")
    arch = raw["architecture"]
    if arch["num_classes"] != len(raw["class_mapping"]):
        raise ManifestError("class mapping size differs from the model's num_classes")
    if arch["node_dim"] != len(raw["node_feature_names"]) or \
            arch["edge_dim"] != len(raw["edge_feature_names"]):
        raise ManifestError("feature-name lists disagree with the architecture dimensions")
    if verify_files:
        if not m.checkpoint.exists():
            raise ManifestError(f"checkpoint missing: {m.checkpoint}")
        if file_sha256(m.checkpoint) != m.checkpoint_sha256:
            raise ManifestError(f"checkpoint hash mismatch: {m.checkpoint}")
        nf = m.normalization_file
        if not nf.exists():
            raise ManifestError(f"normalisation statistics missing: {nf}")
        if file_sha256(nf) != raw["normalization"]["normalization_sha256"]:
            raise ManifestError(f"normalisation statistics hash mismatch: {nf}")
    return m


def check_checkpoint_meta(manifest: DeploymentManifest, meta: dict[str, Any]) -> None:
    """The loaded checkpoint must describe exactly the manifest's model."""
    raw = manifest.raw
    expected = {
        "model_name": raw["model_name"],
        "architecture": raw["architecture"],
        "class_names": manifest.class_names,
        "feature_schema_version": raw["feature_schema"]["version"],
        "feature_schema_fingerprint": raw["feature_schema"]["fingerprint"],
        "preset": raw["preset"],
        "normalization_train_fingerprint":
            raw["normalization"]["normalization_train_fingerprint"],
    }
    bad = [k for k, v in expected.items() if meta.get(k) != v]
    if bad:
        raise ManifestError(f"checkpoint metadata disagrees with the manifest: {bad}")
