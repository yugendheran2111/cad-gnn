"""Per-face prediction reports (CSV and JSON)."""

from __future__ import annotations

import csv
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from cad_gnn.inference.pipeline import GEOMETRY_NOTE, SCORE_NOTE, PartResult
from cad_gnn.inference.predictor import face_details


def prediction_rows(result: PartResult) -> list[dict[str, Any]]:
    pred = result.predictions
    if pred is None:
        raise ValueError("run inference before exporting a prediction report")
    rows = []
    for f in range(result.num_faces):
        d = face_details(result.bundle, f, result.scale_known)
        row: dict[str, Any] = {
            "face_id": f,
            "predicted_class": pred.class_names[int(pred.predicted[f])],
            "top_class_score": round(float(pred.top_score[f]), 6),
        }
        row.update({f"score_{n}": round(float(pred.probabilities[f, i]), 6)
                    for i, n in enumerate(pred.class_names)})
        row["surface_type"] = d["surface_type"]
        row["face_area_mm2"] = None if d["area_mm2"] is None else round(d["area_mm2"], 6)
        row["area_fraction"] = round(d["area_fraction"], 6)
        if result.ground_truth is not None:
            gt = pred.class_names[int(result.ground_truth.labels[f])]
            row["ground_truth"] = gt
            row["correct"] = gt == row["predicted_class"]
        rows.append(row)
    return rows


def report_metadata(result: PartResult, model_label: str) -> dict[str, Any]:
    p = result.payload
    return {
        "file": p.name, "generated_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "model": model_label, "device": result.predictions.device,
        "faces": result.num_faces, "shared_cad_edges": int(result.bundle.num_edges),
        "length_units": p.info.get("length_units"),
        "timings_ms": {k: round(v, 3) for k, v in result.timings_ms.items()},
        "warnings": result.warnings,
        "ground_truth": None if result.ground_truth is None else
        {"part_id": result.ground_truth.part_id, "status": result.ground_truth.status},
        "notes": [GEOMETRY_NOTE, SCORE_NOTE],
    }


def write_csv(result: PartResult, path: str | Path) -> Path:
    rows = prediction_rows(result)
    out = Path(path)
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return out


def write_json(result: PartResult, path: str | Path, model_label: str) -> Path:
    out = Path(path)
    out.write_text(json.dumps({"metadata": report_metadata(result, model_label),
                               "faces": prediction_rows(result)}, indent=1),
                   encoding="utf-8")
    return out
