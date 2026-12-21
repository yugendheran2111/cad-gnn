"""Analyse the train-only calibration store and justify the frozen alignment thresholds.

Reference pairs come from calibration parts whose STEP colour code is unique and equal to
the canonical face position for every face (the Stage 02/03 finding for 35,679 parts):
pair (i, i) is a presumed-correct ("positive") pair and every other evaluated pair (i, k),
k != i, is a presumed-wrong ("negative") pair. Evaluated negatives are the hard cases:
faces whose boxes overlap within the pair margin, i.e. neighbours, coplanar and
back-to-back faces. No test part is used.

Writes ``results/metrics/alignment_calibration.json`` and
``results/plots/alignment_calibration.png``.

    python scripts/align_labels.py --calibration 1000 --workers 5
    python scripts/calibrate_alignment.py
"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import pandas as pd

from cad_gnn.alignment.align import ALIGNMENT_VERSION
from cad_gnn.alignment.resolve import THRESHOLDS
from cad_gnn.alignment.store import AlignmentStore
from cad_gnn.utils.config import load_config, resolve_path


def quantiles(x: np.ndarray, qs: tuple[float, ...]) -> dict[str, float]:
    x = x[np.isfinite(x)]
    return {f"q{q * 100:g}": float(np.quantile(x, q)) for q in qs} if len(x) else {}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--store", default=None)
    args = ap.parse_args()
    cfg = load_config()
    processed = resolve_path(cfg["dataset"]["processed_dir"])
    path = (resolve_path(args.store) if args.store
            else processed / "alignment" / f"calibration_v{ALIGNMENT_VERSION}.sqlite")
    store = AlignmentStore(path, read_only=True, check_meta=False)
    pos, neg, recs = [], [], []
    for rec, arr in store.iter_parts():
        recs.append(rec)
        if rec.get("split") != "train":
            raise SystemExit(f"non-train part in calibration store: {rec['part_id']}")
        if not rec.get("colour_identity") or "pair_i" not in arr:
            continue
        i, k = arr["pair_i"], arr["pair_k"]
        frame = pd.DataFrame({"part_id": rec["part_id"], "i": i, "k": k,
                              "residual": arr["pair_residual"].astype(np.float64),
                              "normal_cos": arr["pair_normal_cos"].astype(np.float64)})
        pos.append(frame[i == k])
        neg.append(frame[i != k])
    df = pd.DataFrame(recs)
    P = pd.concat(pos, ignore_index=True)
    N = pd.concat(neg, ignore_index=True)
    th = THRESHOLDS
    normal_ok = N["normal_cos"] >= th.min_normal_cos
    p_sup = (P["residual"] <= th.max_residual) & (P["normal_cos"] >= th.min_normal_cos)
    n_sup = (N["residual"] <= th.max_residual) & normal_ok
    qs = (0.0, 0.001, 0.01, 0.1, 0.5)
    qp = (0.5, 0.9, 0.99, 0.999, 0.9999, 1.0)
    per_part_max = P.groupby("part_id")["residual"].max()
    out = {
        "calibration_store": path.name,
        "split": "train only",
        "parts": int(len(df)),
        "parts_with_colour_identity": int(df["colour_identity"].fillna(False).sum()),
        "positive_pairs": int(len(P)),
        "negative_pairs_evaluated": int(len(N)),
        "positives": {
            "residual_of_L": quantiles(P["residual"].to_numpy(), qp),
            "normal_cos": quantiles(P["normal_cos"].to_numpy(), (0.0, 0.0001, 0.001, 0.01)),
            "parts_with_residual_above_strict": int((per_part_max > th.strict_residual).sum()),
            "parts_with_residual_above_max": int((per_part_max > th.max_residual).sum()),
            "worst_parts": per_part_max.sort_values(ascending=False).head(10).round(5)
            .to_dict(),
        },
        "negatives": {
            "normal_cos_below_min_fraction": float((~normal_ok).mean()),
            "residual_of_L_all": quantiles(N["residual"].to_numpy(), qs),
            "residual_of_L_normals_agreeing": quantiles(
                N.loc[normal_ok, "residual"].to_numpy(), qs),
            "lowest_normals_agreeing": N[normal_ok].nsmallest(10, "residual")
            .round(5).to_dict("records"),
        },
        "frozen_thresholds": th.to_dict(),
        "error_rates_at_frozen_thresholds": {
            "positive_pairs_unsupported": int((~p_sup).sum()),
            "positive_pairs_unsupported_rate": float((~p_sup).mean()),
            "negative_pairs_supported": int(n_sup.sum()),
            "negative_pairs_supported_rate": float(n_sup.mean()),
            "negative_pairs_supported_parts": sorted(N.loc[n_sup, "part_id"].unique()
                                                     .tolist()),
            "positive_pairs_above_strict": int((P["residual"] > th.strict_residual).sum()),
            "negative_pairs_below_strict_normals_agreeing": int(
                ((N["residual"] <= th.strict_residual) & normal_ok).sum()),
        },
        "graph_crosscheck": {
            "centroid_dev_of_L": quantiles(df["graph_max_centroid_dev"].astype(float)
                                           .to_numpy(), qp),
            "area_rel_dev": quantiles(df["graph_max_area_dev"].astype(float).to_numpy(), qp),
        },
        "scale_ratio": quantiles(df["scale_ratio"].astype(float).to_numpy(),
                                 (0.0, 0.001, 0.5, 0.999, 1.0)),
        "status_counts": df["status"].value_counts().to_dict(),
        "per_part_seconds": quantiles(df["t_total"].astype(float).to_numpy(),
                                      (0.5, 0.9, 0.99, 1.0)),
    }
    metrics = resolve_path("results/metrics")
    (metrics / "alignment_calibration.json").write_text(json.dumps(out, indent=1,
                                                                   default=str))
    plot(P, N, th, resolve_path("results/plots") / "alignment_calibration.png")
    print(json.dumps({k: out[k] for k in ("parts", "positive_pairs",
                                          "negative_pairs_evaluated", "positives",
                                          "error_rates_at_frozen_thresholds",
                                          "graph_crosscheck", "scale_ratio")},
                     indent=1, default=str))
    store.close()
    return 0


def plot(P: pd.DataFrame, N: pd.DataFrame, th, path) -> None:  # noqa: ANN001
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    floor = 1e-7
    bins = np.logspace(-7, 0, 71)
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ok = N["normal_cos"] >= th.min_normal_cos
    for data, lab, col in ((P["residual"], "correct pairs (colour = position)", "#2B8A3E"),
                           (N.loc[ok, "residual"], "wrong pairs, normals agree", "#C92A2A"),
                           (N.loc[~ok, "residual"], "wrong pairs, normals disagree",
                            "#ADB5BD")):
        x = np.clip(data.to_numpy(), floor, 1.0)
        ax.hist(x[np.isfinite(x)], bins=bins, histtype="step", lw=1.6, label=lab, color=col)
    for v, lab in ((th.strict_residual, "strict"), (th.max_residual, "max (support)")):
        ax.axvline(v, color="black", ls="--" if lab == "strict" else "-", lw=1)
        ax.text(v * 1.08, ax.get_ylim()[1] * 0.6, lab, rotation=90, fontsize=8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("pair residual (fraction of part diagonal; < 1e-7 shown at 1e-7; "
                  "above max: lower bounds)")
    ax.set_ylabel("pairs")
    ax.set_title("Alignment calibration (train parts only)")
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.2),
              ncol=3)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    sys.exit(main())
