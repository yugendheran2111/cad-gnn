"""Validate the schema v1.0.0 -> v1.1.0 feature regeneration against the previous store.

v1.1.0 changes only ``angle_variation`` (linear -> circular spread) and appends the
``theta_spread_rad`` edge diagnostic. For a set of angles whose linear spread is <= pi the
shortest covering arc equals the linear spread, so only edges with a v1.0.0 linear spread
above pi may change. This script checks, part by part, that

* every other array (node features/masks/diagnostics, edge ids/faces/features/masks,
  shared edge diagnostics) is bit-identical,
* every changed ``angle_variation`` value (|difference| > 1e-6; smaller differences are
  float rounding of the same spread computed two ways) belongs to an edge with linear
  spread > pi,
* every new value equals ``theta_spread_rad / pi`` and is <= the old value.

Writes ``results/metrics/feature_migration_v1.0.0_to_v1.1.0.json``.

    python scripts/compare_feature_stores.py OLD.sqlite NEW.sqlite
"""

from __future__ import annotations

import argparse
import json
import math
import sqlite3
import sys
from pathlib import Path

import numpy as np

from cad_gnn.features.bundle import FeatureBundle
from cad_gnn.features.schema import SCHEMA
from cad_gnn.utils.config import resolve_path

# Differences at or below this are float rounding of the same spread computed two ways
# (linear max - min vs. sorted circular gaps), not changes of the measured value.
TOL = 1e-6


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("old")
    ap.add_argument("new")
    ap.add_argument("--out", default="results/metrics/feature_migration_v1.0.0_to_v1.1.0.json")
    args = ap.parse_args()
    old = sqlite3.connect(f"file:{Path(args.old).as_posix()}?mode=ro", uri=True)
    new = sqlite3.connect(f"file:{Path(args.new).as_posix()}?mode=ro", uri=True)
    av = SCHEMA.edge_names.index("angle_variation")
    other = [i for i in range(SCHEMA.edge_dim) if i != av]
    n_old_diag = len(SCHEMA.edge_diagnostics) - 1
    spread_col = SCHEMA.edge_diagnostics.index("theta_spread_rad")
    tmin, tmax = (SCHEMA.edge_diagnostics.index(k) for k in ("theta_min_rad", "theta_max_rad"))

    ids_old = {r[0] for r in old.execute("SELECT part_id FROM parts WHERE bundle IS NOT NULL")}
    ids_new = {r[0] for r in new.execute("SELECT part_id FROM parts WHERE bundle IS NOT NULL")}
    res = {"old_store": args.old, "new_store": args.new,
           "old_schema": dict(old.execute("SELECT key, value FROM meta"))["schema_version"],
           "new_schema": dict(new.execute("SELECT key, value FROM meta"))["schema_version"],
           "parts_old": len(ids_old), "parts_new": len(ids_new),
           "parts_compared": 0, "parts_identical_except_spread": 0, "parts_with_problems": [],
           "edges_compared": 0, "edges_linear_spread_gt_pi": 0, "edges_changed": 0,
           "change_tolerance": TOL, "edges_rounding_only": 0, "max_rounding_difference": 0.0,
           "changed_edges_outside_gt_pi": 0, "new_value_mismatch": 0,
           "new_value_greater_than_old": 0, "changed_parts": [], "examples": []}
    for pid in sorted(ids_old & ids_new):
        a = FeatureBundle.from_bytes(old.execute("SELECT bundle FROM parts WHERE part_id=?",
                                                 (pid,)).fetchone()[0])
        b = FeatureBundle.from_bytes(new.execute("SELECT bundle FROM parts WHERE part_id=?",
                                                 (pid,)).fetchone()[0])
        res["parts_compared"] += 1
        same = (np.array_equal(a.node_features, b.node_features)
                and np.array_equal(a.node_valid, b.node_valid)
                and np.array_equal(a.node_diagnostics, b.node_diagnostics, equal_nan=True)
                and np.array_equal(a.edge_ids, b.edge_ids)
                and np.array_equal(a.edge_faces, b.edge_faces)
                and np.array_equal(a.edge_valid, b.edge_valid)
                and np.array_equal(a.edge_features[:, other], b.edge_features[:, other])
                and np.array_equal(a.edge_diagnostics, b.edge_diagnostics[:, :n_old_diag],
                                   equal_nan=True))
        if not same:
            res["parts_with_problems"].append(pid)
            continue
        res["parts_identical_except_spread"] += 1
        res["edges_compared"] += b.num_edges
        lin = a.edge_diagnostics[:, tmax] - a.edge_diagnostics[:, tmin]
        gt = np.nan_to_num(lin, nan=0.0) > math.pi
        delta = np.abs(a.edge_features[:, av].astype(np.float64) - b.edge_features[:, av])
        changed = delta > TOL
        res["edges_rounding_only"] += int(((delta > 0) & ~changed).sum())
        res["max_rounding_difference"] = max(res["max_rounding_difference"],
                                             float(delta[~changed].max(initial=0.0)))
        res["edges_linear_spread_gt_pi"] += int(gt.sum())
        res["edges_changed"] += int(changed.sum())
        res["changed_edges_outside_gt_pi"] += int((changed & ~gt).sum())
        expect = np.where(b.edge_valid[:, av],
                          np.nan_to_num(b.edge_diagnostics[:, spread_col]) / math.pi, 0.0)
        res["new_value_mismatch"] += int((np.abs(expect.astype(np.float32)
                                                 - b.edge_features[:, av]) > 1e-6).sum())
        res["new_value_greater_than_old"] += int((b.edge_features[:, av]
                                                  > a.edge_features[:, av] + 1e-7).sum())
        if changed.any():
            res["changed_parts"].append(pid)
            for j in np.where(changed)[0][:2]:
                res["examples"].append({
                    "part_id": pid, "cad_edge_id": int(b.edge_ids[j]),
                    "theta_min_deg": round(math.degrees(a.edge_diagnostics[j, tmin]), 3),
                    "theta_max_deg": round(math.degrees(a.edge_diagnostics[j, tmax]), 3),
                    "old_angle_variation": round(float(a.edge_features[j, av]), 6),
                    "new_angle_variation": round(float(b.edge_features[j, av]), 6),
                    "circular_spread_deg": round(math.degrees(
                        b.edge_diagnostics[j, spread_col]), 3)})
    res["valid"] = (res["parts_compared"] == len(ids_old) == len(ids_new)
                    and not res["parts_with_problems"]
                    and res["changed_edges_outside_gt_pi"] == 0
                    and res["new_value_mismatch"] == 0
                    and res["new_value_greater_than_old"] == 0)
    out = resolve_path(args.out)
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k not in ("examples", "changed_parts")},
                     indent=1))
    return 0 if res["valid"] else 1


if __name__ == "__main__":
    sys.exit(main())
