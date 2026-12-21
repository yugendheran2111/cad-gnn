"""End-to-end deployment inference: STEP -> CAD payload -> predictions (+ optional labels).

Predictions are always computed from geometry alone. Verified labels are attached only
afterwards, for curated validation examples, and only when the re-extracted features match
the stored Stage 04 bundle exactly (explicit face-correspondence check).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from cad_gnn.features.bundle import FeatureBundle
from cad_gnn.features.schema import SCHEMA
from cad_gnn.inference.cad_processing import CadPayload, process_step
from cad_gnn.inference.ood import distribution_warnings, load_reference
from cad_gnn.inference.predictor import FacePredictions, FeatureRecognizer

GEOMETRY_NOTE = ("Operations are inferred from the final geometry only; they may differ "
                 "from the modelling history actually used in CAD.")
SCORE_NOTE = ("Scores are uncalibrated softmax outputs of the model, not probabilities that "
              "a prediction is correct.")


@dataclass
class GroundTruth:
    part_id: str
    labels: np.ndarray            # (n,) int64 verified Stage 06 labels, canonical order
    status: str


@dataclass
class PartResult:
    payload: CadPayload
    bundle: FeatureBundle
    predictions: FacePredictions | None = None
    ground_truth: GroundTruth | None = None
    ground_truth_note: str = "Verified labels exist only for curated validation examples."
    warnings: list[str] = field(default_factory=list)
    timings_ms: dict[str, float] = field(default_factory=dict)
    example: dict[str, Any] | None = None

    @property
    def num_faces(self) -> int:
        return self.bundle.num_faces

    @property
    def scale_known(self) -> bool:
        return self.payload.info.get("length_scale_to_mm") is not None


def run_predictions(payload: CadPayload, recognizer: FeatureRecognizer,
                    reference: dict[str, Any] | None = None) -> PartResult:
    """Predict per-face operations for a processed CAD payload (no labels involved)."""
    bundle = FeatureBundle.from_bytes(payload.bundle_bytes)
    t0 = time.perf_counter()
    pred = recognizer.predict(bundle)
    total_model = 1000 * (time.perf_counter() - t0)
    x = recognizer.graph_inputs(bundle)[0].numpy()
    names = [SCHEMA.node_names[i] for i in recognizer.preset.node_columns(SCHEMA)]
    warns = list(payload.warnings) + distribution_warnings(
        bundle, x, names, reference if reference is not None else load_reference())
    t = dict(payload.timings_ms)
    t["topology_and_features"] = t.pop("topology", 0.0) + t.pop("features", 0.0)
    t.update(pred.timings_ms)
    t["inference_total"] = (t["step_import"] + t["topology_and_features"] + total_model)
    return PartResult(payload, bundle, pred, warnings=warns, timings_ms=t)


def infer_step(path: str | Path, recognizer: FeatureRecognizer, quality: str = "standard"
               ) -> PartResult:
    """In-process convenience (tests, CLI). The viewer isolates ``process_step`` instead."""
    return run_predictions(process_step(path, quality), recognizer)
