"""Training-distribution reference and simple, measurable out-of-distribution warnings.

The reference is computed once from **training** bundles only (``scripts/
select_viewer_examples.py``). Checks are heuristics on part size, surface-type mix and
normalised feature magnitudes; passing them does not guarantee a reliable prediction.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np

from cad_gnn.features.bundle import FeatureBundle
from cad_gnn.features.schema import SCHEMA
from cad_gnn.utils.config import resolve_path

REFERENCE_PATH = "assets/examples/training_reference.json"
Z_LIMIT = 6.0
SURF_PREFIX = "surf_"


def _surface_columns() -> list[int]:
    return [i for i, n in enumerate(SCHEMA.node_names) if n.startswith(SURF_PREFIX)]


def build_reference(bundles: Iterable[FeatureBundle], normalizer: Any,
                    node_columns: list[int], train_fingerprint: str) -> dict[str, Any]:
    """Accumulate the training reference (faces per part, surface mix, |z| tail rate)."""
    import torch

    from cad_gnn.graph.build import bundle_to_data

    faces: list[int] = []
    surf = np.zeros(len(_surface_columns()))
    tail = total = 0
    for b in bundles:
        faces.append(b.num_faces)
        surf += b.node_features[:, _surface_columns()].sum(0)
        x = normalizer.transform(bundle_to_data(b)).x[:, node_columns]
        cont = torch.tensor([not SCHEMA.node_names[c].startswith(SURF_PREFIX)
                             for c in node_columns])
        z = x[:, cont]
        tail += int((z.abs() > Z_LIMIT).sum())
        total += int(z.numel())
    f = np.asarray(faces)
    names = [SCHEMA.node_names[i][len(SURF_PREFIX):] for i in _surface_columns()]
    return {
        "source": "training split only", "train_fingerprint": train_fingerprint,
        "parts": len(f),
        "faces_per_part": {k: float(np.percentile(f, q)) for k, q in
                           (("p1", 1), ("p50", 50), ("p99", 99))} | {"max": int(f.max())},
        "surface_share": {n: float(v / surf.sum()) for n, v in zip(names, surf, strict=True)},
        "z_limit": Z_LIMIT, "z_tail_rate": tail / max(total, 1),
    }


def load_reference(path: str | Path = REFERENCE_PATH) -> dict[str, Any] | None:
    p = resolve_path(path)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def distribution_warnings(bundle: FeatureBundle, x_normalised: np.ndarray,
                          node_names: list[str], ref: dict[str, Any] | None) -> list[str]:
    """Human-readable warnings where the part is measurably unlike the training data."""
    if ref is None:
        return ["Training reference not found: distribution checks skipped."]
    out: list[str] = []
    n = bundle.num_faces
    fp = ref["faces_per_part"]
    if n > fp["max"]:
        out.append(f"{n} faces: more than any training part (max {fp['max']}).")
    elif n > fp["p99"]:
        out.append(f"{n} faces: larger than 99 % of training parts (p99 {fp['p99']:.0f}).")
    share = ref["surface_share"]
    cols = _surface_columns()
    names = [SCHEMA.node_names[i][len(SURF_PREFIX):] for i in cols]
    counts = bundle.node_features[:, cols].sum(0)
    rare = sum(c for nm, c in zip(names, counts, strict=True) if share.get(nm, 0) < 0.01)
    if n and rare / n > 0.25:
        out.append(f"{rare / n:.0%} of faces use surface types that are rare in training "
                   "(<1 % of training faces).")
    cont = [i for i, nm in enumerate(node_names) if not nm.startswith(SURF_PREFIX)]
    if cont and x_normalised.size:
        rate = float((np.abs(x_normalised[:, cont]) > ref["z_limit"]).mean())
        if rate > max(10 * ref["z_tail_rate"], 0.01):
            out.append(f"{rate:.1%} of normalised face features lie beyond "
                       f"±{ref['z_limit']:.0f} SD (training rate {ref['z_tail_rate']:.2%}).")
    return out
