"""Select viewer demonstration examples from the validation split, programmatically.

Writes ``assets/examples/viewer_examples.json`` (part ids and selection reasons only) and
``assets/examples/training_reference.json`` (training-split distribution reference for the
viewer's out-of-distribution warnings). Uses the deployed model on stored validation
bundles; the official test split is never opened. Each chosen example is then re-run from
its STEP file to confirm the face correspondence and prediction agreement.

    python scripts/select_viewer_examples.py
"""

from __future__ import annotations

import json
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cad_gnn.alignment.labels import LabelReader  # noqa: E402
from cad_gnn.datasets.training_data import DataSettings, split_part_ids  # noqa: E402
from cad_gnn.features.bundle import FeatureBundle  # noqa: E402
from cad_gnn.features.schema import NODE_DIAGNOSTICS, SCHEMA  # noqa: E402
from cad_gnn.inference.examples import (  # noqa: E402
    CATALOG_PATH,
    example_step_path,
    verified_ground_truth,
)
from cad_gnn.inference.ood import REFERENCE_PATH, build_reference  # noqa: E402
from cad_gnn.inference.pipeline import infer_step  # noqa: E402
from cad_gnn.inference.predictor import FeatureRecognizer  # noqa: E402
from cad_gnn.utils.config import load_config, resolve_path  # noqa: E402


def iter_bundles(path: Path, ids: list[str]):
    con = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
    try:
        for pid in ids:
            row = con.execute("SELECT bundle FROM parts WHERE part_id = ?", (pid,)).fetchone()
            if row and row[0] is not None:
                yield FeatureBundle.from_bytes(row[0])
    finally:
        con.close()


def main() -> None:
    cfg = load_config()
    settings = DataSettings.from_config(cfg)
    rec = FeatureRecognizer(device="cpu")
    names = rec.class_names
    store = resolve_path(cfg["dataset"]["feature_store"])

    t0 = time.perf_counter()
    train = split_part_ids("train", settings.split_dir)
    ref = build_reference(iter_bundles(store, train), rec.normalizer,
                          rec.preset.node_columns(SCHEMA), rec.normalizer.train_fingerprint)
    out_ref = resolve_path(REFERENCE_PATH)
    out_ref.parent.mkdir(parents=True, exist_ok=True)
    out_ref.write_text(json.dumps(ref, indent=1), encoding="utf-8")
    print(f"training reference: {ref['parts']} parts ({time.perf_counter() - t0:.0f} s)")

    labels = LabelReader(settings.alignment_store)
    val = split_part_ids("val", settings.split_dir)
    surf = [SCHEMA.node_names.index(f"surf_{s}") for s in ("cylinder",)]
    loops = NODE_DIAGNOSTICS.index("num_inner_loops")
    rows = []
    for b in iter_bundles(store, val):
        y = labels.get(b.part_id).y
        pred = rec.predict(b).predicted
        cyl = b.node_features[:, surf[0]] > 0.5
        rows.append({
            "part_id": b.part_id, "faces": int(b.num_faces),
            "classes": sorted({int(c) for c in y}),
            "count": np.bincount(y, minlength=len(names)),
            "acc": float((pred == y).mean()),
            "cut_cyl": int(((y == names.index("CutSide")) & cyl).sum()),
            "inner_loops": int(np.nansum(b.node_diagnostics[:, loops])),
        })
    print(f"validation parts scored: {len(rows)}")

    def pick(cands, key):
        cands = sorted(cands, key=lambda r: (key(r), r["part_id"]))
        if not cands:
            raise SystemExit("no candidate for an example category")
        return cands[0]

    ci = names.index
    chosen = [
        ("simple", "Simple component", "fewest faces (6-12) with extrude-only labels, all "
         "faces predicted correctly",
         pick([r for r in rows if 6 <= r["faces"] <= 12 and r["acc"] == 1.0 and
               set(r["classes"]) <= {ci("ExtrudeSide"), ci("ExtrudeEnd")} and
               len(r["classes"]) == 2], lambda r: (r["faces"],))),
        ("holes", "Component with holes", "most cylindrical CutSide faces (holes), 15-80 "
         "faces, accuracy >= 0.9",
         pick([r for r in rows if 15 <= r["faces"] <= 80 and r["acc"] >= 0.9 and
               r["inner_loops"] > 0], lambda r: (-r["cut_cyl"], r["faces"]))),
        ("fillet", "Filleted component", "most Fillet faces, 15-80 faces, accuracy >= 0.9",
         pick([r for r in rows if 15 <= r["faces"] <= 80 and r["acc"] >= 0.9],
              lambda r: (-r["count"][ci("Fillet")], r["faces"]))),
        ("chamfer", "Chamfered component", "most Chamfer faces, 15-80 faces, accuracy >= 0.9",
         pick([r for r in rows if 15 <= r["faces"] <= 80 and r["acc"] >= 0.9],
              lambda r: (-r["count"][ci("Chamfer")], r["faces"]))),
        ("complex", "Complex multi-feature component", "most distinct operation classes, "
         "60-250 faces, then highest accuracy",
         pick([r for r in rows if 60 <= r["faces"] <= 250],
              lambda r: (-len(r["classes"]), -r["acc"]))),
        ("revolve", "Revolved component", "most RevolveSide faces, 10-80 faces, accuracy >= 0.85",
         pick([r for r in rows if 10 <= r["faces"] <= 80 and r["acc"] >= 0.85],
              lambda r: (-r["count"][ci("RevolveSide")], r["faces"]))),
        ("failure", "Representative prediction failure", "lowest face accuracy among parts "
         "with 15-120 faces",
         pick([r for r in rows if 15 <= r["faces"] <= 120], lambda r: (r["acc"],))),
    ]
    examples = []
    for key, title, rule, r in chosen:
        res = infer_step(example_step_path(r["part_id"]), rec)
        gt, note = verified_ground_truth(r["part_id"], res.bundle)
        if gt is None:
            raise SystemExit(f"{r['part_id']}: {note}")
        acc = float((res.predictions.predicted == gt.labels).mean())
        if abs(acc - r["acc"]) > 1e-9:
            raise SystemExit(f"{r['part_id']}: STEP-path accuracy {acc} != stored {r['acc']}")
        examples.append({
            "key": key, "title": title, "part_id": r["part_id"], "split": "validation",
            "faces": r["faces"], "label_classes": [names[c] for c in r["classes"]],
            "validation_face_accuracy": round(acc, 4), "selection_rule": rule})
        print(f"{key:8s} {r['part_id']:24s} faces {r['faces']:4d} acc {acc:.3f}")
    out = resolve_path(CATALOG_PATH)
    out.write_text(json.dumps({
        "source": "validation split (Stage 07 frozen manifest); deployed FaceGINE seed 42",
        "note": "Part ids only. STEP files are read from the local dataset archive at run "
                "time and are not redistributed.",
        "examples": examples}, indent=1), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    import argparse

    argparse.ArgumentParser(description=__doc__,
                            formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    main()
