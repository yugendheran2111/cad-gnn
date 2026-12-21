"""Run the natural-language query demo on the bracket and write the Stage 14 sequence.

    python scripts/bracket_query_demo.py

Off-screen (no window). Loads the bracket STEP through the external inference pipeline,
executes a fixed list of queries with the rule-based engine against the real viewer scene,
and records every parsed command and response in results/bracket/query_demo_results.json.
Then writes assets/animations/demo_sequence.json (real face ids, real predictions, the
isometric camera at 16:9) and dry-runs it frame by frame to check that every step works.
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore", category=FutureWarning)

QUERIES = [
    "How many faces are there?", "Show cut faces", "Show CutSide", "Show fillets",
    "Show chamfers", "Show revolved faces", "Show fillets and chamfers",
    "Show extrusion end faces", "Show everything", "Hide cut faces", "Show everything",
    "Show planar faces",
    "Show cylindrical faces", "Show curved faces", "Show faces larger than 100 mm²",
    "Show faces smaller than 50 mm²", "Show the largest face", "Show the smallest valid face",
    "Show faces with more than 4 neighbours", "Show cylindrical cut faces",
    "Show planar extrusion faces", "Show fillets below 80% confidence",
    "Show uncertain faces", "Show high confidence faces", "Show predictions above 90%",
    "How many cut faces are there?", "How many fillets are there?",
    "How many holes are there?", "What is the average prediction score?",
    "Show the least confident face", "Show the most confident face",
    "What is the total surface area?", "Show ground truth", "Show errors",
    "Show details of face {pocket}", "Show neighbours of face {pocket}",
    "Show shared edges of face {pocket}", "How many neighbours does face {pocket} have?",
    "Select face 999", "Show holes", "Show planar faces or fillets", "Make it blue",
    "Reset everything",
]


def main() -> int:
    # Responses contain symbols such as '≥': never crash on a legacy (cp1252) console
    # or a redirected stream.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")
    import pyvista as pv

    from cad_gnn.inference.pipeline import infer_step
    from cad_gnn.inference.predictor import FeatureRecognizer
    from cad_gnn.queries import QueryEngine, ViewerController
    from cad_gnn.viewer.demo_sequence import DemoPlayer, load_sequence
    from cad_gnn.viewer.scene import CadScene

    rec = FeatureRecognizer(device="cpu")
    res = infer_step(ROOT / "assets/cad_models/mounting_bracket.step", rec)
    res.ground_truth_note = ("Original demonstration part: no verified face-level labels "
                             "exist, so ground truth and error analysis are unavailable.")
    plotter = pv.Plotter(off_screen=True, window_size=(1600, 900))
    scene = CadScene(plotter)
    scene.load(res)
    ctl = ViewerController(scene)
    eng = QueryEngine(ctl)

    summary = json.loads((ROOT / "results/bracket/inference_summary.json").read_text(
        encoding="utf-8"))
    groups = summary["construction_intent_comparison"]["groups"]
    pocket = groups["pocket floor"]["faces"][0]
    rows = []
    for q in QUERIES:
        text = q.format(pocket=pocket)
        r = eng.ask(text)
        rows.append(r.to_dict())
        print(f"{'OK ' if r.ok else 'ERR'} {text:45s} {r.message[:100]}")
    out = ROOT / "results/bracket/query_demo_results.json"
    out.write_text(json.dumps({
        "part": "assets/cad_models/mounting_bracket.step",
        "engine": "deterministic rule-based parser (cad_gnn.queries); no language model",
        "thresholds": {"low_score": eng.parser.low, "high_score": eng.parser.high},
        "results": rows,
    }, indent=1, ensure_ascii=False), encoding="utf-8")

    # ---------------------------------------------------------------- Stage 14 sequence
    scene.reset_all()
    scene.view("isometric")
    cam = scene.camera_state().to_dict()
    pred = res.predictions
    sel = {"face": pocket, "predicted": pred.class_names[int(pred.predicted[pocket])],
           "score": round(float(pred.top_score[pocket]), 4),
           "neighbours": scene.neighbours(pocket)[0]}
    counts = pred.class_counts()
    seq = {
        "name": "CAD-GNN custom mounting bracket demo",
        "part": "assets/cad_models/mounting_bracket.step",
        "render": {"width": 1920, "height": 1080, "fps": 30,
                   "background": ["#0B1120", "#1A2438"]},
        "model": rec.manifest.model_label,
        "facts": {"faces": res.num_faces, "shared_cad_edges": int(res.bundle.num_edges),
                  "predicted_face_counts": counts, "selected_face": sel,
                  "note": "Values measured on the real part with the deployed model."},
        "steps": [
            {"action": "camera", "label": "Initial bracket camera", "state": cam,
             "hold_frames": 30},
            {"action": "mode", "label": "Original CAD", "mode": "original",
             "hold_frames": 45},
            {"action": "orbit", "label": "Rotation", "degrees": 360, "frames": 180},
            {"action": "mode", "label": "Graph visualisation", "mode": "graph",
             "hold_frames": 75},
            {"action": "mode", "label": "Prediction transition", "mode": "prediction",
             "hold_frames": 75, "transition_frames": 20},
            {"action": "query", "label": "Query: Show cut faces", "text": "Show cut faces",
             "hold_frames": 75,
             "expected_count": counts["CutSide"] + counts["CutEnd"]},
            {"action": "query", "label": "Query: Show fillets", "text": "Show fillets",
             "hold_frames": 75, "expected_count": counts["Fillet"]},
            {"action": "query", "label": "Restore", "text": "Show everything",
             "hold_frames": 15},
            {"action": "select", "label": "Face selection", "face": pocket,
             "neighbours": True, "hold_frames": 75},
            {"action": "query", "label": "Confidence visualisation",
             "text": "Show confidence map", "hold_frames": 75},
            {"action": "reset", "label": "Reset view", "hold_frames": 45},
        ],
    }
    path = ROOT / "assets/animations/demo_sequence.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(seq, indent=1, ensure_ascii=False), encoding="utf-8")
    player = DemoPlayer(ViewerController(scene))
    n = sum(1 for _ in player.frames(load_sequence(path)))
    bad = [s for s in player.log if s["action"] == "query" and not s.get("ok")]
    for s in seq["steps"]:
        if "expected_count" in s:
            got = next(x for x in player.log if x["label"] == s["label"])["count"]
            assert got == s["expected_count"], (s["label"], got)
    print(f"demo sequence: {len(seq['steps'])} steps, {n} frames, failed queries: {len(bad)}")
    plotter.close()
    return 1 if bad else 0


if __name__ == "__main__":
    import argparse

    argparse.ArgumentParser(description=__doc__,
                            formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    sys.exit(main())
