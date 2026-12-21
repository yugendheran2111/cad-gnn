"""Curated validation-set demonstration examples.

The catalog (``assets/examples/viewer_examples.json``) stores only part ids and selection
reasons; raw dataset files are never copied into the repository. STEP files are read from
the locally downloaded dataset archive into an ignored cache. Only validation parts are
accepted: the official test split is never opened here.
"""

from __future__ import annotations

import json
import sqlite3
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

from cad_gnn.cad.batch_validation import TOP_DIR as ARCHIVE_TOP
from cad_gnn.features.bundle import FeatureBundle
from cad_gnn.inference.pipeline import GroundTruth
from cad_gnn.utils.config import load_config, resolve_path

CATALOG_PATH = "assets/examples/viewer_examples.json"
CACHE_DIR = "data/cache/viewer_examples"

# Original components shipped with the repository (no dataset archive needed). They have
# no verified face-level labels, so ground truth and error analysis stay disabled.
BUILTIN_EXAMPLES: list[dict[str, Any]] = [{
    "key": "bracket",
    "title": "Custom Mounting Bracket",
    "builtin": True,
    "path": "assets/cad_models/mounting_bracket.step",
    "faces": 61,
    "split": None,
    "selection_rule": "original parametric OpenCascade part (scripts/create_mounting_"
                      "bracket.py); external STEP inference, no labels",
}]
BUILTIN_GT_NOTE = ("Original demonstration part: no verified face-level labels exist, so "
                   "ground truth and error analysis are unavailable.")


class ExampleError(RuntimeError):
    """An example cannot be loaded (dataset missing, not a validation part, ...)."""


def load_catalog(path: str | Path = CATALOG_PATH) -> list[dict[str, Any]]:
    p = resolve_path(path)
    if not p.exists():
        return []
    return json.loads(p.read_text(encoding="utf-8"))["examples"]


def builtin_example(key: str) -> dict[str, Any] | None:
    return next((dict(e) for e in BUILTIN_EXAMPLES if e["key"] == key), None)


def builtin_step_path(example: dict[str, Any]) -> Path:
    p = resolve_path(example["path"])
    if not p.exists():
        raise ExampleError(f"{p.name} is missing. Recreate it with "
                           "'python scripts/create_mounting_bracket.py'.")
    return p


def _archive() -> Path:
    cfg = load_config()
    return resolve_path(cfg["dataset"]["raw_dir"]) / "downloads" / f"{ARCHIVE_TOP}.zip"


def validation_ids() -> set[str]:
    from cad_gnn.datasets.training_data import DataSettings, split_part_ids

    s = DataSettings.from_config(load_config())
    return set(split_part_ids("val", s.split_dir))  # allow_test stays False


def example_step_path(part_id: str) -> Path:
    """Extract (once) the example's STEP file from the local dataset archive."""
    if part_id not in validation_ids():
        raise ExampleError(f"{part_id} is not a validation part; examples are restricted "
                           "to the validation split.")
    out = resolve_path(CACHE_DIR) / f"{part_id}.stp"
    if out.exists():
        return out
    arc = _archive()
    if not arc.exists():
        raise ExampleError(f"Dataset archive not found ({arc}). Examples need the locally "
                           "downloaded Fusion 360 Gallery segmentation data (Stage 02).")
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(arc) as z:
        data = z.read(f"{ARCHIVE_TOP}/breps/step/{part_id}.stp")
    tmp = out.with_suffix(".tmp")
    tmp.write_bytes(data)
    tmp.replace(out)
    return out


def verified_ground_truth(part_id: str, bundle: FeatureBundle
                          ) -> tuple[GroundTruth | None, str]:
    """Stage 06 labels, attached only if the face correspondence is verified explicitly.

    The bundle re-extracted from the STEP file must equal the stored Stage 04 bundle that
    the labels were aligned to: same face count, edge pairs and node features.
    """
    from cad_gnn.alignment.labels import LabelReader, UnverifiedPartError

    if part_id not in validation_ids():
        return None, "Ground truth is offered for validation examples only."
    cfg = load_config()
    fs_path = resolve_path(cfg["dataset"]["feature_store"])
    al_path = resolve_path(cfg["dataset"]["alignment_store"])
    if not fs_path.exists() or not al_path.exists():
        return None, "Local feature/label stores are missing; ground truth unavailable."
    stored = read_stored_bundle(fs_path, part_id)
    if stored is None:
        return None, "No stored feature bundle for this part."
    same = (stored.num_faces == bundle.num_faces
            and np.array_equal(stored.edge_faces, bundle.edge_faces)
            and np.array_equal(stored.edge_ids, bundle.edge_ids)
            and np.allclose(stored.node_features, bundle.node_features, atol=1e-5))
    if not same:
        return None, "Face correspondence with the labelled bundle could not be verified."
    try:
        lab = LabelReader(al_path).get(part_id)
    except UnverifiedPartError:
        return None, "This part's labels were not verified in Stage 06."
    if len(lab.y) != bundle.num_faces:
        return None, "Label count differs from the face count."
    return GroundTruth(part_id, lab.y.astype(np.int64), lab.status), \
        "Verified Stage 06 labels (face correspondence checked)."


def read_stored_bundle(path: Path, part_id: str) -> FeatureBundle | None:
    """Read one stored Stage 04 bundle through a read-only connection."""
    con = sqlite3.connect(f"file:{Path(path).as_posix()}?mode=ro", uri=True)
    try:
        row = con.execute("SELECT bundle FROM parts WHERE part_id = ?", (part_id,)).fetchone()
    finally:
        con.close()
    return FeatureBundle.from_bytes(row[0]) if row and row[0] is not None else None
