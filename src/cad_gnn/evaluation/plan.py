"""Immutable evaluation plan, test subsets and cached predictions (Stage 10).

The plan is frozen before any test feature, label or prediction is loaded. It is written
once and never overwritten. Its SHA-256 covers the canonical JSON of the plan body, and
the evaluation refuses to run if the plan or any listed checkpoint has changed.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np

PLAN_FORMAT = "1.0"


class PlanIntegrityError(RuntimeError):
    """The frozen plan, a checkpoint or a prediction cache does not match its hash."""


def canonical_sha256(obj: Any) -> str:
    blob = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(blob.encode()).hexdigest()


def ids_sha256(ids: Iterable[str]) -> str:
    return hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()


def freeze_plan(path: str | Path, plan: Mapping[str, Any]) -> str:
    """Write the plan once. Refuses to overwrite an existing file. Returns its hash."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"{path} is frozen and will not be overwritten")
    body = {"format": PLAN_FORMAT, **plan}
    digest = canonical_sha256(body)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"plan": body, "plan_sha256": digest}, indent=1))
    tmp.replace(path)
    return digest


def load_plan(path: str | Path) -> dict[str, Any]:
    d = json.loads(Path(path).read_text())
    if canonical_sha256(d["plan"]) != d.get("plan_sha256"):
        raise PlanIntegrityError(f"{path}: plan content does not match its frozen hash")
    return d["plan"]


def verify_files(entries: Iterable[Mapping[str, str]], root: Path,
                 sha256: Any) -> None:
    """Every ``{"path", "sha256"}`` entry must still hash to its frozen value."""
    for e in entries:
        p = root / e["path"]
        if not p.exists() or sha256(p) != e["sha256"]:
            raise PlanIntegrityError(f"{e['path']} is missing or changed since freezing")


# --------------------------------------------------------------------------- subsets
def define_subsets(test_ids: Iterable[str], reference_ids: Iterable[str],
                   design_of: Mapping[str, str], exact_fp: Mapping[str, str],
                   strict_ids: Iterable[str]) -> tuple[dict[str, list[str]], dict[str, int]]:
    """Frozen test subsets from part ids and geometry fingerprints only (never labels).

    * ``official``: every eligible official test part.
    * ``unseen_design``: source design absent from train+val *and* no exact geometry
      duplicate in train+val.
    * ``duplicate_free``: no exact geometry duplicate in train+val.
    * ``strict_quality``: parts without the Stage 06 higher-residual flags.
    """
    official = sorted(set(test_ids))
    ref = set(reference_ids)
    if ref & set(official):
        raise ValueError("test parts overlap the reference (train+val) parts")
    seen_design = {design_of[p] for p in ref}
    seen_exact = {exact_fp[p] for p in ref}
    strict = set(strict_ids)
    new_design = [p for p in official if design_of[p] not in seen_design]
    subsets = {
        "official": official,
        "unseen_design": [p for p in new_design if exact_fp[p] not in seen_exact],
        "duplicate_free": [p for p in official if exact_fp[p] not in seen_exact],
        "strict_quality": [p for p in official if p in strict],
    }
    counts = {"unseen_design_candidates_by_design_id": len(new_design),
              "unseen_design_removed_for_exact_duplicates":
                  len(new_design) - len(subsets["unseen_design"])}
    return subsets, counts


# --------------------------------------------------------------------------- predictions
def index_sha256(part_ids: list[str], face_id: np.ndarray, y: np.ndarray) -> str:
    h = hashlib.sha256()
    h.update("\n".join(part_ids).encode())
    h.update(np.ascontiguousarray(face_id, dtype=np.int64).tobytes())
    h.update(np.ascontiguousarray(y, dtype=np.int64).tobytes())
    return h.hexdigest()


def save_predictions(path: str | Path, pred: np.ndarray, index_hash: str,
                     checkpoint_sha256: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pred = np.asarray(pred, dtype=np.int8)
    np.savez_compressed(path, pred=pred, index_sha256=index_hash,
                        checkpoint_sha256=checkpoint_sha256,
                        pred_sha256=hashlib.sha256(pred.tobytes()).hexdigest())


def load_predictions(path: str | Path, index_hash: str,
                     checkpoint_sha256: str) -> np.ndarray:
    d = np.load(path)
    pred = d["pred"]
    if (str(d["index_sha256"]) != index_hash
            or str(d["checkpoint_sha256"]) != checkpoint_sha256
            or hashlib.sha256(pred.tobytes()).hexdigest() != str(d["pred_sha256"])):
        raise PlanIntegrityError(f"{path}: cached predictions do not match the frozen "
                                 "test index or checkpoint")
    return pred.astype(np.int64)
