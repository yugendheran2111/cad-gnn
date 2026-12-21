"""Stage 06: verified ground-truth face label alignment for the Fusion 360 Gallery dataset.

Each part is re-imported with the Stage 03 reader (canonical OCP face order), its STEP
colour code decoded into candidate Fusion face indices, and every candidate checked against
the reference mesh (``meshes/<id>.obj`` + ``.fidx``) with the geometric evidence of
``cad_gnn.alignment``. The mapping ``ocp_face_id -> fusion_face_id -> class`` is stored
only when it is a uniquely determined, geometrically supported bijection. Results go to
one versioned SQLite store (``data/processed/alignment/alignment_v<version>.sqlite``);
reports are regenerated from it:

    results/metrics/alignment_summary.json
    results/metrics/alignment_validation.csv
    results/metrics/alignment_failures.csv
    results/metrics/aligned_class_distribution.csv
    results/plots/alignment_status.png

Examples:
    python scripts/align_labels.py --part-id 29833_0ed4880f_0
    python scripts/align_labels.py --known                       # problematic + ambiguous
    python scripts/align_labels.py --limit 100 --split train --workers 5   # benchmark
    python scripts/align_labels.py --calibration 1000 --workers 5   # train-only calibration
    python scripts/align_labels.py --all --workers 5 --resume
    python scripts/align_labels.py --export-only
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cad_gnn.alignment.align import (
    ALIGNMENT_VERSION,
    ANGULAR_DEFLECTION,
    LINEAR_DEFLECTION,
    PAIR_MARGIN,
)
from cad_gnn.alignment.annotations import MESH_TO_MM
from cad_gnn.alignment.batch import process_alignment
from cad_gnn.alignment.geometry import CHORD_FACTOR, QUANTILE, SAMPLE_CAP
from cad_gnn.alignment.resolve import QUARANTINED, THRESHOLDS, VERIFIED
from cad_gnn.alignment.store import AlignmentStore, default_alignment_path
from cad_gnn.cad.batch_validation import TOP_DIR, Runner
from cad_gnn.datasets.fusion_gallery import deterministic_sample, parse_segment_names
from cad_gnn.features.store import default_store_path
from cad_gnn.utils.config import PROJECT_ROOT, load_config, resolve_path

KNOWN_PROBLEM_PART = "29833_0ed4880f_0"

VALIDATION_COLUMNS = [
    "part_id", "split", "status", "flags", "reasons", "ocp_faces", "annotated_faces",
    "timeline_faces", "reference_triangles", "cad_triangles", "colour_identity",
    "colour_missing", "colour_out_of_range", "colour_ambiguous_faces", "geometry_unique",
    "mean_geometric_candidates", "index_changes", "label_changes",
    "class_histogram_preserved", "inverse_ok", "max_final_residual", "median_final_residual",
    "min_alt_residual", "min_final_normal_cos", "final_area_ratio_min",
    "final_area_ratio_max", "scale_ratio", "graph_max_centroid_dev", "graph_max_area_dev",
    "faces_without_reference", "faces_without_cad_triangles", "annotation_issues",
    "brepcheck_valid", "num_shells", "zero_area_faces", "length_scale_mm",
    "pairs_evaluated", "pairs_early_rejected", "t_import", "t_tessellate", "t_evidence",
    "t_total",
]


# ----------------------------------------------------------------------------- export
def _q(x: np.ndarray, qs: tuple[float, ...] = (0.5, 0.9, 0.99, 0.999, 1.0)) -> dict[str, float]:
    x = x[np.isfinite(x)]
    if not len(x):
        return {}
    return {f"q{q * 100:g}": float(np.quantile(x, q)) for q in qs} | {"n": int(len(x))}


def export(store: AlignmentStore, manifest: pd.DataFrame, class_names: dict[int, str],
           metrics: Path, plots: Path) -> dict[str, Any]:
    split = manifest.set_index("part_id")["split"]
    df = pd.DataFrame(store.records())
    if df.empty:
        raise SystemExit("alignment store is empty")
    df["split"] = df["part_id"].map(split)
    for c in VALIDATION_COLUMNS:
        if c not in df.columns:
            df[c] = None
    df[VALIDATION_COLUMNS].sort_values("part_id").to_csv(
        metrics / "alignment_validation.csv", index=False)
    ver = df["status"].isin(VERIFIED)
    fail = df.loc[~ver, ["part_id", "split", "status", "flags", "reasons", "ocp_faces",
                         "annotated_faces", "max_final_residual", "annotation_issues",
                         "brepcheck_valid", "num_shells"]].sort_values(["status", "part_id"])
    fail.to_csv(metrics / "alignment_failures.csv", index=False)

    k = len(class_names)
    counts = {s: np.zeros(k, np.int64) for s in ("all", "train", "test")}
    face_res: list[np.ndarray] = []
    face_alt: list[np.ndarray] = []
    face_cos: list[np.ndarray] = []
    face_area: list[np.ndarray] = []
    label_changed_by_class = np.zeros(k, np.int64)
    for rec, arr in store.iter_parts():
        if not rec["status"].startswith("verified"):
            continue
        y = arr["labels"].astype(np.int64)
        c = np.bincount(y, minlength=k)
        counts["all"] += c
        sp = split.get(rec["part_id"])
        if sp in counts:
            counts[sp] += c
        face_res.append(arr["face_residual"])
        face_alt.append(arr["face_alt_residual"])
        face_cos.append(arr["face_normal_cos"])
        face_area.append(arr["face_area_ratio"])
        if rec.get("label_changes"):
            # labels a naive positional assignment would have given (diagnostic only)
            fid = arr["fusion_face_id"].astype(np.int64)
            naive = y[np.argsort(fid)]  # labels[i] in Fusion order = naive label of node i
            label_changed_by_class += np.bincount(y[naive != y], minlength=k)
    orig = pd.read_csv(metrics / "class_distribution.csv")
    cd = pd.DataFrame({"class_id": range(k), "class_name": [class_names[i] for i in range(k)]})
    for s in ("all", "train", "test"):
        cd[f"verified_faces_{s}"] = counts[s]
        cd[f"verified_share_{s}"] = np.round(counts[s] / max(counts[s].sum(), 1), 6)
    col = {"all": "face_count", "train": "train_face_count", "test": "test_face_count"}
    for s in ("all", "train", "test"):
        src = orig.set_index("class_id")[col[s]] if col[s] in orig.columns else None
        if src is not None:
            cd[f"annotated_faces_{s}"] = src.reindex(range(k)).to_numpy()
            cd[f"retained_{s}"] = np.round(cd[f"verified_faces_{s}"] /
                                           cd[f"annotated_faces_{s}"].clip(lower=1), 6)
    cd.to_csv(metrics / "aligned_class_distribution.csv", index=False)

    res = np.concatenate(face_res) if face_res else np.zeros(0)
    alt = np.concatenate(face_alt) if face_alt else np.zeros(0)
    cos = np.concatenate(face_cos) if face_cos else np.zeros(0)
    area = np.concatenate(face_area) if face_area else np.zeros(0)

    def by_split(mask: pd.Series) -> dict[str, int]:
        return {s: int((mask & (df["split"] == s)).sum()) for s in ("train", "test")} | {
            "all": int(mask.sum())}

    unresolved_faces = int(df.loc[~ver, "ocp_faces"].fillna(0).sum())
    status_counts = {s: by_split(df["status"] == s) for s in (*VERIFIED, *QUARANTINED)
                     if (df["status"] == s).any()}
    vdf = df[ver]
    runs = store.runs()
    store.checkpoint()
    db_bytes = store.path.stat().st_size
    tcols = ["t_import", "t_tessellate", "t_evidence", "t_total"]
    summary = {
        "alignment_version": ALIGNMENT_VERSION,
        "thresholds": THRESHOLDS.to_dict(),
        "method_constants": {
            "mesh_to_mm": MESH_TO_MM, "linear_deflection_of_L": LINEAR_DEFLECTION,
            "angular_deflection_rad": ANGULAR_DEFLECTION, "residual_quantile": QUANTILE,
            "sample_cap": SAMPLE_CAP, "chord_factor": CHORD_FACTOR,
            "early_reject_residual": "= max_residual (conservative)",
            "pair_bbox_margin_of_L": PAIR_MARGIN,
        },
        "dataset_parts": int(len(manifest)),
        "attempted": by_split(pd.Series(True, index=df.index)),
        "full_dataset_complete": bool(len(df) == len(manifest)),
        "verified_parts": by_split(ver),
        "verified_faces": {s: int(vdf.loc[vdf["split"] == s, "ocp_faces"].sum())
                           for s in ("train", "test")} | {"all": int(vdf["ocp_faces"].sum())},
        "quarantined_parts": by_split(~ver),
        "quarantined_faces": unresolved_faces,
        "status_counts": status_counts,
        "identity_mappings": int((vdf.get("index_changes") == 0).sum()),
        "corrected_permutations": {
            "parts": int((vdf["index_changes"] > 0).sum()),
            "faces_with_index_change": int(vdf["index_changes"].sum()),
            "faces_with_label_change": int(vdf["label_changes"].sum()),
            "label_changes_by_true_class": {class_names[i]: int(v) for i, v in
                                            enumerate(label_changed_by_class)},
        },
        "colour_collisions": {
            "parts_with_ambiguous_colours_in_range": int(
                (df["colour_ambiguous_faces"].fillna(0) > 0).sum()),
            "ambiguous_faces_in_range": int(df["colour_ambiguous_faces"].fillna(0).sum()),
            "parts_resolved": int((df["status"] == "verified_colour_collision_resolved").sum()),
            "faces_resolved": int(df.loc[df["status"] == "verified_colour_collision_resolved",
                                         "colour_ambiguous_faces"].sum()),
        },
        "geometry_only_mappings": int((df["status"] == "verified_geometry_only").sum()),
        "geometry_alone_unique": {
            "verified_parts": int(vdf["geometry_unique"].fillna(False).astype(bool).sum()),
            "verified_parts_needing_colour": int(
                (~vdf["geometry_unique"].fillna(False).astype(bool)).sum()),
        },
        "geometric_verification": {
            "per_face_final_residual_of_L": _q(res),
            "per_face_best_alternative_residual_of_L": _q(alt, (0.0, 0.001, 0.01, 0.1, 0.5)),
            "faces_with_residual_above_strict": int((res > THRESHOLDS.strict_residual).sum()),
            "per_face_normal_cos": _q(cos, (0.0, 0.001, 0.01, 0.5)),
            "per_face_area_ratio": _q(area, (0.0, 0.001, 0.01, 0.5, 0.99, 0.999, 1.0)),
            "parts_with_geometry_deviation_flag": int(
                vdf["flags"].fillna("").str.contains("geometry_deviation").sum()),
            "scale_ratio": _q(df["scale_ratio"].astype(float).to_numpy(), (0.0, 0.5, 1.0)),
        },
        "structural_checks": {
            "count_mismatch_parts": int((df["status"] == "count_mismatch").sum()),
            "annotation_issue_parts": int((df["annotation_issues"].fillna("") != "").sum()),
            "class_histogram_preserved_all_verified": bool(
                vdf["class_histogram_preserved"].fillna(False).astype(bool).all()),
            "inverse_mapping_ok_all_verified": bool(
                vdf["inverse_ok"].fillna(False).astype(bool).all()),
        },
        "naive_positional_alignment": {
            "parts_where_naive_labels_differ": int((vdf["label_changes"] > 0).sum()),
            "incorrect_labels_prevented": int(vdf["label_changes"].sum()),
        },
        "brepcheck_invalid_parts": {
            "total": int((df["brepcheck_valid"] == False).sum()),  # noqa: E712
            "verified": int((vdf["brepcheck_valid"] == False).sum()),  # noqa: E712
        },
        "verified_class_distribution": {class_names[i]: int(counts["all"][i])
                                        for i in range(k)},
        "timing": {
            "runs": [{"attempted": r["attempted"], "elapsed_s": round(r["elapsed"], 1),
                      "args": json.loads(r["args"])} for r in runs],
            "per_part_seconds": {c: _q(df[c].astype(float).to_numpy(), (0.5, 0.9, 0.99, 1.0))
                                 for c in tcols if c in df},
        },
        "store": {"path": store.path.relative_to(PROJECT_ROOT).as_posix(),
                  "bytes": db_bytes, "blob_bytes": store.blob_bytes()},
        "known_problem_part": (df.loc[df["part_id"] == KNOWN_PROBLEM_PART,
                                      ["status", "index_changes", "label_changes",
                                       "max_final_residual", "min_alt_residual",
                                       "geometry_unique"]].to_dict("records") or [None])[0],
    }
    (metrics / "alignment_summary.json").write_text(json.dumps(summary, indent=1, default=str))
    plot_status(df, plots / "alignment_status.png")
    return summary


def plot_status(df: pd.DataFrame, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    order = [s for s in (*VERIFIED, *QUARANTINED) if (df["status"] == s).any()]
    tab = df.groupby(["status", "split"]).size().unstack(fill_value=0).reindex(order)
    total = tab.sum(axis=1).to_numpy()
    colours = ["#257de0" if s in VERIFIED else "#8c8c8c" for s in order]
    fig, ax = plt.subplots(figsize=(9.5, 0.6 * len(order) + 1.6))
    ax.barh(order, total, color=colours, height=0.6)
    for y, s in enumerate(order):
        tr, te = int(tab.loc[s].get("train", 0)), int(tab.loc[s].get("test", 0))
        ax.text(total[y] * 1.15 + 0.5, y, f"{int(total[y]):,}   (train {tr:,} · test {te:,})",
                va="center", fontsize=9, color="#262626")
    ax.set_xscale("symlog", linthresh=10)
    ax.set_xlim(0, total.max() * 600)
    ax.invert_yaxis()
    ax.set_xlabel("parts (symmetric log scale)")
    nver = int(df["status"].isin(VERIFIED).sum())
    ax.set_title(f"Stage 06 label alignment: {nver:,} of {len(df):,} parts verified "
                 "(blue) · quarantined (grey)", fontsize=11)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sel = ap.add_mutually_exclusive_group()
    sel.add_argument("--all", action="store_true", help="Every part.")
    sel.add_argument("--limit", type=int, help="Deterministic sample of N parts (seeded).")
    sel.add_argument("--part-id", action="append", help="Specific part id (repeatable).")
    sel.add_argument("--known", action="store_true",
                     help="Known problematic part + every colour-ambiguous part (Stage 03).")
    sel.add_argument("--calibration", type=int, metavar="N",
                     help="N seeded TRAIN parts into the calibration store (evidence only).")
    ap.add_argument("--split", choices=["train", "test"], help="Restrict --limit to a split.")
    ap.add_argument("--seed", type=int, default=None, help="Sampling seed (default: config).")
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--resume", action="store_true", help="Skip parts already stored.")
    ap.add_argument("--source", choices=["zip", "directory"], default="zip")
    ap.add_argument("--timeout", type=float, default=600.0, help="Seconds per part.")
    ap.add_argument("--tasks-per-child", type=int, default=300)
    ap.add_argument("--store", default=None, help="SQLite store (default: versioned path).")
    ap.add_argument("--export-only", action="store_true")
    ap.add_argument("--no-export", action="store_true")
    args = ap.parse_args()

    cfg = load_config()
    seed = args.seed if args.seed is not None else int(cfg["project"]["seed"])
    raw = resolve_path(cfg["dataset"]["raw_dir"])
    processed = resolve_path(cfg["dataset"]["processed_dir"])
    archive, root = raw / "downloads" / f"{TOP_DIR}.zip", raw / TOP_DIR
    metrics, plots = resolve_path("results/metrics"), resolve_path("results/plots")
    manifest = pd.read_csv(metrics / "dataset_manifest.csv",
                           dtype={"part_id": str, "split": str})
    manifest["rel_step"] = manifest["step_path"].str.replace(
        f"{Path(root).relative_to(PROJECT_ROOT).as_posix()}/", "", regex=False)
    by_id = manifest.set_index("part_id")
    import zipfile
    with zipfile.ZipFile(archive) as z:
        class_names = parse_segment_names(
            z.read(f"{TOP_DIR}/segment_names.json").decode("utf-8"))
    feature_store = default_store_path(processed)

    calibration = args.calibration is not None
    if args.store:
        store_path = resolve_path(args.store)
    elif calibration:
        store_path = processed / "alignment" / f"calibration_v{ALIGNMENT_VERSION}.sqlite"
    else:
        store_path = default_alignment_path(processed)
    store = AlignmentStore(store_path, check_meta=not calibration)

    if not args.export_only:
        if args.all:
            ids = sorted(manifest["part_id"])
        elif args.part_id:
            unknown = [p for p in args.part_id if p not in by_id.index]
            if unknown:
                print(f"Unknown part ids: {unknown}", file=sys.stderr)
                return 1
            ids = list(dict.fromkeys(args.part_id))
        elif args.known:
            topo = pd.read_csv(metrics / "topology_validation.csv",
                               usecols=["part_id", "color_ambiguous", "color_mismatches"])
            ids = sorted(set(topo.loc[(topo["color_ambiguous"] > 0)
                                      | (topo["color_mismatches"] > 0), "part_id"]))
        elif calibration:
            train = sorted(manifest.loc[manifest["split"] == "train", "part_id"])
            ids = deterministic_sample(train, args.calibration, seed)
        else:
            pool = manifest if not args.split else manifest[manifest["split"] == args.split]
            ids = deterministic_sample(sorted(pool["part_id"]), args.limit or 10, seed)
        if args.resume:
            done = store.part_ids()
            ids = [p for p in ids if p not in done]
        tasks = [(p, by_id.at[p, "rel_step"], int(by_id.at[p, "num_labelled_faces"]))
                 for p in ids]
        print(f"Aligning {len(tasks)} parts with {args.workers} workers -> {store_path}",
              flush=True)
        tmp_dir = tempfile.mkdtemp(prefix="cad_gnn_align_")
        started, t0, n_done = time.time(), time.perf_counter(), 0
        status: Counter[str] = Counter()

        def on_result(row: dict[str, Any]) -> None:
            nonlocal n_done
            blob = row.pop("blob", None)
            row["split"] = by_id.at[row["part_id"], "split"]
            store.put(row, blob)
            n_done += 1
            status[row["status"]] += 1
            if n_done % 250 == 0 or n_done == len(tasks):
                store.commit()
                rate = n_done / (time.perf_counter() - t0)
                print(f"  {n_done}/{len(tasks)} done, {rate:.2f} parts/s, {dict(status)}",
                      flush=True)

        try:
            if tasks:
                Runner(args.workers, (args.source, str(archive), str(root), tmp_dir),
                       args.timeout, args.tasks_per_child,
                       {"num_classes": len(class_names),
                        "feature_store": str(feature_store)},
                       func=process_alignment).run(tasks, on_result)
        finally:
            store.commit()
            shutil.rmtree(tmp_dir, ignore_errors=True)
        elapsed = time.perf_counter() - t0
        store.add_run(started, vars(args), n_done, elapsed)
        print(f"Run finished: {n_done} parts in {elapsed:.1f} s "
              f"({n_done / max(elapsed, 1e-9):.2f} parts/s), status {dict(status)}", flush=True)

    if args.no_export or calibration:
        store.close()
        return 0
    summary = export(store, manifest, class_names, metrics, plots)
    print(json.dumps({k: summary[k] for k in
                      ["attempted", "verified_parts", "status_counts", "identity_mappings",
                       "corrected_permutations", "colour_collisions",
                       "naive_positional_alignment", "known_problem_part"]},
                     default=str, indent=1))
    store.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
