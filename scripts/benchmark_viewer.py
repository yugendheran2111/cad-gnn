"""Measure viewer inference and rendering-preparation latency on the curated examples.

Warm measurements (one warm-up pass, then ``--repeats`` timed passes per example) of every
pipeline stage, plus off-screen render preparation and display-mode switching. Writes
``results/viewer/viewer_benchmark.json``. Validation examples only.

    python scripts/benchmark_viewer.py [--repeats 3]
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore", category=FutureWarning)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=3)
    args = ap.parse_args()
    import pyvista as pv
    import torch

    from cad_gnn.inference.examples import example_step_path, load_catalog
    from cad_gnn.inference.pipeline import infer_step
    from cad_gnn.inference.predictor import FeatureRecognizer
    from cad_gnn.utils.config import resolve_path
    from cad_gnn.viewer.scene import CadScene

    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    rows = []
    for dev in devices:
        rec = FeatureRecognizer(device=dev)
        for ex in load_catalog():
            path = example_step_path(ex["part_id"])
            infer_step(path, rec)  # warm-up
            runs = [infer_step(path, rec) for _ in range(args.repeats)]
            keys = runs[0].timings_ms.keys()
            med = {k: statistics.median(r.timings_ms[k] for r in runs) for k in keys}
            pl = pv.Plotter(off_screen=True, window_size=(1280, 800))
            sc = CadScene(pl)
            sc.load(runs[0])
            prep = statistics.median(sc.load(runs[0]) for _ in range(args.repeats))
            t0 = time.perf_counter()
            modes = sc.available_modes()
            for m in modes:
                sc.set_display_mode(m)
            switch = 1000 * (time.perf_counter() - t0) / len(modes)
            pl.close()
            rows.append({"device": dev, "example": ex["key"], "part_id": ex["part_id"],
                         "faces": runs[0].num_faces,
                         "triangles": int(len(runs[0].payload.triangles)),
                         "timings_ms_median": {k: round(v, 2) for k, v in med.items()},
                         "scene_build_ms": round(prep, 2),
                         "rendering_preparation_ms": round(prep + med["tessellation"], 2),
                         "mode_switch_ms_mean": round(switch, 2)})
            print(f"{dev:4s} {ex['key']:8s} faces {runs[0].num_faces:4d} total "
                  f"{med['inference_total']:7.1f} ms  forward {med['model_forward']:5.2f} ms "
                  f" render prep {prep + med['tessellation']:6.1f} ms  switch {switch:5.1f} ms")
    out = resolve_path("results/viewer/viewer_benchmark.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "hardware": {"cpu": platform.processor(), "torch_threads": torch.get_num_threads(),
                     "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available()
                     else None, "torch": torch.__version__, "vtk": pv.vtk_version_info[:3]},
        "method": f"warm: 1 warm-up + {args.repeats} timed passes per example; median",
        "notes": "inference_total = STEP import + topology & features + graph + forward; "
                 "rendering preparation = tessellation + scene build (off-screen)",
        "rows": rows}, indent=1, default=str), encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
