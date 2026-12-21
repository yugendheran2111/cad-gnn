"""External-STEP inference on the custom mounting bracket with the frozen deployed model.

    python scripts/bracket_inference.py [--repeats 5]

The bracket STEP file goes through exactly the same path as any user file
(``process_step`` -> ``run_predictions``). No construction history, intended labels or
operation log reaches the model: the operation log is read only *afterwards* to compare
predictions qualitatively with heuristic construction-intent groups (see
``cad_gnn.cad.bracket.intent_groups``). No accuracy is computed, because no verified
face-level label correspondence exists for this part.

Outputs: results/bracket/{predictions.csv, predictions.json, inference_summary.json}
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import warnings
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore", category=FutureWarning)

from cad_gnn.inference import report  # noqa: E402
from cad_gnn.inference.cad_processing import process_step  # noqa: E402
from cad_gnn.inference.pipeline import GEOMETRY_NOTE, SCORE_NOTE, run_predictions  # noqa: E402
from cad_gnn.inference.predictor import FeatureRecognizer, face_details  # noqa: E402
from cad_gnn.utils.config import resolve_path  # noqa: E402

STEP = "assets/cad_models/mounting_bracket.step"
OUT = "results/bracket"
LOW = 0.60


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    out = resolve_path(OUT)
    out.mkdir(parents=True, exist_ok=True)
    rec = FeatureRecognizer(device=args.device)
    step = resolve_path(STEP)

    runs = []
    for _ in range(args.repeats + 1):          # first pass is a warm-up
        payload = process_step(step)
        res = run_predictions(payload, rec)    # geometry only
        runs.append(res)
    res = runs[-1]
    timed = runs[1:]
    keys = ["step_import", "topology_and_features", "tessellation", "graph_construction",
            "model_forward", "inference_total"]
    timing = {k: round(statistics.median(r.timings_ms[k] for r in timed), 3) for k in keys}
    same = all((r.predictions.predicted == res.predictions.predicted).all() for r in runs)

    pred = res.predictions
    names = pred.class_names
    _, ei, _ = rec.graph_inputs(res.bundle)
    details = [face_details(res.bundle, f, res.scale_known) for f in range(res.num_faces)]
    surf = Counter(d["surface_type"] for d in details)
    counts = pred.class_counts()
    score = pred.top_score

    # Qualitative comparison with construction intent (read only after prediction).
    from cad_gnn.cad.bracket import BracketParams, intent_groups
    from cad_gnn.cad.step_reader import read_step
    from cad_gnn.cad.topology import extract_topology

    topo = extract_topology(read_step(step).shape, step.stem)  # same canonical face order
    params = BracketParams(**{k: tuple(v) if isinstance(v, list) else v for k, v in json.loads(
        resolve_path("assets/cad_models/mounting_bracket_parameters.json").read_text(
            encoding="utf-8"))["parameters"].items() if k != "derived"})
    groups = intent_groups(topo.faces, params)
    assert len(groups) == res.num_faces
    by_group: dict[str, dict] = {}
    for g in sorted(set(groups)):
        idx = [i for i, x in enumerate(groups) if x == g]
        c = Counter(names[int(pred.predicted[i])] for i in idx)
        by_group[g] = {"faces": idx, "predicted": dict(c.most_common()),
                       "mean_top_score": round(float(score[idx].mean()), 4)}

    report.write_csv(res, out / "predictions.csv")
    report.write_json(res, out / "predictions.json", rec.manifest.model_label)
    summary = {
        "file": STEP,
        "model": rec.manifest.model_label,
        "checkpoint_sha256": rec.manifest.checkpoint_sha256,
        "device": pred.device,
        "pipeline": "process_step -> run_predictions (identical to external files in the "
                    "viewer); no labels, history or operation log given to the model",
        "faces": res.num_faces,
        "shared_cad_edges": int(res.bundle.num_edges),
        "directed_graph_edges": int(ei.shape[1]),
        "cad_edges_total": payload.info["cad_edges"],
        "isolated_faces": payload.info["isolated_faces"],
        "parallel_edge_pairs": payload.info["parallel_edge_pairs"],
        "surface_type_distribution": dict(surf.most_common()),
        "predicted_operation_distribution": counts,
        "top_score": {"mean": round(float(score.mean()), 4),
                      "min": round(float(score.min()), 4),
                      "median": round(float(statistics.median(score.tolist())), 4),
                      "below_0.60": int((score < LOW).sum()),
                      "at_least_0.90": int((score >= 0.90).sum())},
        "least_confident_faces": [
            {"face": int(i), "predicted": names[int(pred.predicted[i])],
             "score": round(float(score[i]), 4), "intent_group": groups[i],
             "top3": [(n, round(s, 4)) for n, s in pred.top_k(int(i), 3)]}
            for i in score.argsort()[:5]],
        "ood_warnings": res.warnings,
        "deterministic_over_repeats": bool(same),
        "timings_ms_median": timing,
        "timing_method": f"CPU warm: 1 warm-up + {args.repeats} timed passes, median",
        "hardware": {"cpu": platform.processor(), "python": platform.python_version()},
        "construction_intent_comparison": {
            "method": ("Heuristic geometric grouping of the re-imported faces (surface type, "
                       "radius, axis, position vs. the known parameters). Qualitative only: "
                       "not verified labels, so no accuracy is reported."),
            "groups": by_group,
        },
        "face_level_provenance": ("Not established. The modelling history (primitives, "
                                  "Boolean fuses/cuts, propagated chamfers) has no defined "
                                  "mapping to the Fusion 360 Gallery label convention, so "
                                  "bracket accuracy is not reported."),
        "notes": [GEOMETRY_NOTE, SCORE_NOTE],
    }
    (out / "inference_summary.json").write_text(json.dumps(summary, indent=1),
                                                encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("faces", "shared_cad_edges",
                                              "directed_graph_edges",
                                              "surface_type_distribution",
                                              "predicted_operation_distribution",
                                              "top_score", "timings_ms_median",
                                              "ood_warnings")}, indent=1))
    for g, v in by_group.items():
        print(f"{g:28s} {len(v['faces']):3d}  {v['predicted']}  mean {v['mean_top_score']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
