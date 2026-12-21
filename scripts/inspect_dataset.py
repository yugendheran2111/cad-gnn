"""Inspect the Fusion 360 Gallery Segmentation Dataset and write EDA artefacts.

Outputs:
    results/metrics/dataset_summary.json
    results/metrics/class_distribution.csv
    results/metrics/dataset_manifest.csv
    results/metrics/sample_validation.csv
    results/plots/class_distribution.png
    results/plots/faces_per_part.png

Usage:
    python scripts/inspect_dataset.py [--num-samples 10] [--source auto|archive|directory]

``--source archive`` reads annotation files from the verified official zip (identical bytes to
the extracted tree, much faster on exFAT); STEP geometry for sample validation is always
loaded from the extracted files when present.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path, PurePosixPath

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from cad_gnn.datasets.fusion_gallery import (  # noqa: E402
    SEGMENT_NAMES_FILE,
    TRAIN_TEST_FILE,
    DatasetSource,
    DirectorySource,
    PartRecord,
    ZipSource,
    deterministic_sample,
    discover_parts,
    parse_seg_text,
    parse_segment_names,
    parse_train_test,
)
from cad_gnn.utils.config import PROJECT_ROOT, load_config, resolve_path  # noqa: E402

TOP_DIR = "s2.0.1"
ARCHIVE = f"downloads/{TOP_DIR}.zip"

EXTENSION_PURPOSE = {
    ".stp": "B-Rep solid, STEP (OpenCascade input; coordinates scaled x10 vs meshes)",
    ".smt": "B-Rep solid, Autodesk Shape Manager text (Fusion 360 API)",
    ".seg": "Labels: breps/seg = per B-Rep face; meshes = per triangle; "
            "point_clouds = per point",
    ".obj": "Triangle mesh (watertight, manifold), normalised to [-1, 1]",
    ".fidx": "Per-triangle (meshes) / per-point (point_clouds) B-Rep face index",
    ".xyz": "Point cloud: x y z nx ny nz, 2048 points",
    ".json": "segment_names.json (classes), train_test.json (split), "
             "timeline_info/<id>.json (per-face feature provenance)",
    ".docx": "Fusion 360 Gallery Dataset Public License (archive root)",
}

PLOT_STYLE = {"bar": "#3a6ea5", "train": "#3a6ea5", "test": "#e07b39"}


def rel_project(p: Path) -> str:
    try:
        return p.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return p.as_posix()


def structure_from_names(names: list[str]) -> dict[str, dict[str, int]]:
    out: dict[str, Counter[str]] = {}
    for n in names:
        p = PurePosixPath(n)
        key = str(p.parent) if str(p.parent) != "." else "."
        out.setdefault(key, Counter())[p.suffix.lower() or "<none>"] += 1
    return {k: dict(sorted(v.items())) for k, v in sorted(out.items())}


def extraction_status(root: Path, sizes: dict[str, int]) -> dict[str, object]:
    """Compare the extracted tree with the archive listing (one scandir per directory)."""
    by_dir: dict[str, dict[str, int]] = {}
    for rel, size in sizes.items():
        p = PurePosixPath(rel)
        by_dir.setdefault(str(p.parent), {})[p.name] = size
    present = missing = wrong_size = 0
    per_dir: dict[str, dict[str, int]] = {}
    for d, files in sorted(by_dir.items()):
        local = root / d if d != "." else root
        found: dict[str, int] = {}
        if local.is_dir():
            with os.scandir(local) as it:
                found = {e.name: e.stat().st_size for e in it if e.is_file()}
        ok = sum(1 for n, s in files.items() if found.get(n) == s)
        miss = sum(1 for n in files if n not in found)
        bad = len(files) - ok - miss
        present, missing, wrong_size = present + ok, missing + miss, wrong_size + bad
        per_dir[d] = {"expected": len(files), "present": ok, "missing": miss, "size_mismatch": bad}
    return {
        "complete": missing == 0 and wrong_size == 0,
        "files_expected": len(sizes),
        "files_present": present,
        "files_missing": missing,
        "files_size_mismatch": wrong_size,
        "per_directory": per_dir,
    }


def validate_sample(
    rec: PartRecord, source: DatasetSource, root: Path, tmp: Path
) -> dict[str, object]:
    """Load STEP with OCP and compare its face count with the annotation sources."""
    from cad_gnn.cad.step_io import (
        color_order_report,
        count_solids,
        count_unique_faces,
        load_step,
    )

    row: dict[str, object] = {"part_id": rec.part_id, "split": rec.split}
    labels = parse_seg_text(source.read_text(rec.seg_path), rec.seg_path)
    row["annotation_count"] = int(labels.size)
    row["timeline_count"] = rec.timeline_faces
    if rec.fidx_path is not None:
        fidx = np.array(source.read_text(rec.fidx_path).split(), dtype=np.int64)
        row["mesh_fidx_unique_faces"] = int(np.unique(fidx).size)
        row["mesh_fidx_max_plus_1"] = int(fidx.max()) + 1
    step_file = root / rec.step_path
    row["step_source"] = "extracted"
    if not step_file.is_file():
        step_file = tmp / PurePosixPath(rec.step_path).name
        step_file.write_text(source.read_text(rec.step_path), encoding="utf-8")
        row["step_source"] = "archive"
    errors: list[str] = []
    t0 = time.perf_counter()
    try:
        shape = load_step(step_file)
        row["step_solids"] = count_solids(shape)
        row["step_face_count"] = count_unique_faces(shape)
    except Exception as exc:  # noqa: BLE001 - recorded, not hidden
        row["step_solids"] = row["step_face_count"] = None
        errors.append(f"step:{exc}")
    try:
        rep = color_order_report(step_file)
        row["color_faces"] = rep["faces"]
        row["color_order_mismatches"] = rep["mismatches"]
        row["color_ambiguous_faces"] = rep["ambiguous"]
        row["color_consistent_with_order"] = rep["mismatches"] == 0
    except Exception as exc:  # noqa: BLE001
        row["color_faces"] = row["color_order_mismatches"] = None
        row["color_ambiguous_faces"] = row["color_consistent_with_order"] = None
        errors.append(f"color:{exc}")
    row["load_seconds"] = round(time.perf_counter() - t0, 3)
    row["count_match"] = row["step_face_count"] == row["annotation_count"]
    row["errors"] = " | ".join(errors)
    return row


def plot_class_distribution(df: pd.DataFrame, n_parts: int, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 5), dpi=150)
    d = df.sort_values("face_count")
    bars = ax.barh(d["class_name"], d["face_count"], color=PLOT_STYLE["bar"])
    for bar, pct in zip(bars, d["percentage"], strict=True):
        ax.text(bar.get_width(), bar.get_y() + bar.get_height() / 2,
                f"  {int(bar.get_width()):,}  ({pct:.1f}%)", va="center", fontsize=9)
    ax.set_xlabel("Labelled B-Rep faces")
    ax.set_title(f"Face labels per class: Fusion 360 Gallery Segmentation s2.0.1\n"
                 f"full dataset, {n_parts:,} valid parts, {int(d['face_count'].sum()):,} faces",
                 fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlim(0, d["face_count"].max() * 1.3)
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_faces_per_part(faces: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 5), dpi=150)
    vals = faces["num_labelled_faces"]
    upper = int(np.percentile(vals, 99))
    bins = np.arange(0, upper + 2, 2)
    splits = sorted(faces["split"].unique(), key=lambda s: (s != "train", s))
    groups = [faces.loc[faces["split"] == s, "num_labelled_faces"].clip(upper=upper)
              for s in splits]
    ax.hist(groups, bins=bins, stacked=True, edgecolor="white", linewidth=0.3,
            color=[PLOT_STYLE.get(s, "#888888") for s in splits],
            label=[f"{s} ({len(g):,} parts)" for s, g in zip(splits, groups, strict=True)])
    ax.axvline(vals.median(), color="k", ls="--", lw=1, label=f"median = {vals.median():.0f}")
    ax.axvline(vals.mean(), color="k", ls=":", lw=1, label=f"mean = {vals.mean():.1f}")
    ax.set_xlabel(f"B-Rep faces per part (last bin includes parts above the 99th percentile, "
                  f"{upper}; max = {vals.max()})")
    ax.set_ylabel("Number of parts (stacked by official split)")
    ax.set_title("Faces per CAD part: full dataset, all valid parts", fontsize=11)
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--num-samples", type=int, default=10)
    parser.add_argument("--num-largest", type=int, default=3,
                        help="Also check the N largest parts (exercises colour index >= 256).")
    parser.add_argument("--source", choices=["auto", "archive", "directory"], default="auto")
    args = parser.parse_args()
    t_start = time.perf_counter()

    cfg = load_config()
    seed = int(cfg["project"]["seed"])
    raw_dir = resolve_path(cfg["dataset"]["raw_dir"])
    root = raw_dir / TOP_DIR
    archive = raw_dir / ARCHIVE
    metrics_dir = resolve_path("results/metrics")
    plots_dir = resolve_path("results/plots")
    metrics_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    use_archive = args.source == "archive" or (args.source == "auto" and archive.is_file())
    if use_archive:
        source: DatasetSource = ZipSource(archive, TOP_DIR)
        source_desc = f"archive {rel_project(archive)} (ETag-verified)"
    else:
        source = DirectorySource(root)
        source_desc = f"directory {rel_project(root)}"
    print(f"Reading annotations from {source_desc}")

    classes = parse_segment_names(source.read_text(SEGMENT_NAMES_FILE))
    splits = (parse_train_test(source.read_text(TRAIN_TEST_FILE))
              if source.exists(TRAIN_TEST_FILE) else None)
    records = discover_parts(source, splits, num_classes=len(classes), check_timeline=True)
    valid = [r for r in records if r.status == "ok"]
    invalid = [r for r in records if r.status != "ok"]
    print(f"Parts: {len(records)} discovered, {len(valid)} valid, {len(invalid)} with issues")

    # ---------------- full-dataset statistics (valid parts) ----------------
    names = list(classes.values())
    counts = np.sum([r.label_counts for r in valid], axis=0)
    total_faces = int(counts.sum())
    class_df = pd.DataFrame({
        "class_id": list(classes), "class_name": names, "face_count": counts,
        "percentage": np.round(100 * counts / total_faces, 3),
    })
    split_names = sorted({r.split for r in valid if r.split})
    for split in split_names:
        c = np.sum([r.label_counts for r in valid if r.split == split], axis=0)
        class_df[f"{split}_face_count"] = c
        class_df[f"{split}_percentage"] = np.round(100 * c / c.sum(), 3)
    class_df["parts_containing_class"] = np.sum([r.label_counts > 0 for r in valid], axis=0)
    class_df.to_csv(metrics_dir / "class_distribution.csv", index=False)

    faces = pd.DataFrame({
        "part_id": [r.part_id for r in valid],
        "split": [r.split or "unsplit" for r in valid],
        "num_labelled_faces": [r.num_labelled_faces for r in valid],
    })
    fpp = faces["num_labelled_faces"]

    # ---------------- sample validation (sample-only statistics) ----------------
    pool = [r.part_id for r in records if r.step_path and r.seg_path]
    sample_ids = deterministic_sample(pool, args.num_samples, seed)
    by_id = {r.part_id: r for r in records}
    # Extra (non-random) check: the largest parts exercise colour indices >= 256.
    largest = [r.part_id for r in sorted(
        valid, key=lambda r: (-(r.num_labelled_faces or 0), r.part_id))[:args.num_largest]]
    sample_rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for selection, ids in (("random", sample_ids), ("largest", largest)):
            for pid in ids:
                row = {"selection": selection,
                       **validate_sample(by_id[pid], source, root, Path(tmp))}
                sample_rows.append(row)
                print(f"  {selection} {pid}: STEP faces={row['step_face_count']} "
                      f"labels={row['annotation_count']} match={row['count_match']} "
                      f"colour-order={row['color_consistent_with_order']} "
                      f"ambiguous={row['color_ambiguous_faces']}")
    all_checked_df = pd.DataFrame(sample_rows)
    all_checked_df.to_csv(metrics_dir / "sample_validation.csv", index=False)
    sample_df = all_checked_df[all_checked_df["selection"] == "random"]
    largest_df = all_checked_df[all_checked_df["selection"] == "largest"]
    sampled = {r["part_id"]: r for r in sample_rows if r["selection"] == "random"}

    # ---------------- manifest ----------------
    base = rel_project(root)

    def p(rel: str | None) -> str:
        return f"{base}/{rel}" if rel else ""

    manifest = pd.DataFrame([{
        "part_id": r.part_id, "split": r.split or "",
        "step_path": p(r.step_path), "seg_path": p(r.seg_path), "smt_path": p(r.smt_path),
        "mesh_path": p(r.mesh_path), "fidx_path": p(r.fidx_path),
        "timeline_path": p(r.timeline_path),
        "num_labelled_faces": r.num_labelled_faces, "timeline_faces": r.timeline_faces,
        "status": r.status,
        "sample_validated": r.part_id in sampled,
        "sample_step_face_count": sampled.get(r.part_id, {}).get("step_face_count"),
        "sample_count_match": sampled.get(r.part_id, {}).get("count_match"),
    } for r in records])
    manifest.to_csv(metrics_dir / "dataset_manifest.csv", index=False)

    # ---------------- summary ----------------
    issue_counter: Counter[str] = Counter(
        i.split("(")[0] for r in invalid for i in r.issues
    )
    split_summary: dict[str, object] = {}
    for name, ids in (splits or {}).items():
        split_summary[name] = {
            "listed": len(ids), "unique": len(set(ids)),
            "valid_parts": sum(1 for r in valid if r.split == name),
            "labelled_faces": int(sum(r.num_labelled_faces for r in valid if r.split == name)),
        }
    split_summary["overlap_train_test"] = (
        len(set(splits.get("train", [])) & set(splits.get("test", []))) if splits else None
    )
    split_summary["validation_split"] = (
        "official" if splits and ({"val", "validation"} & set(splits))
        else "none: carve from train by part in Stage 07"
    )

    zip_sizes = ZipSource(archive, TOP_DIR).file_sizes() if archive.is_file() else None
    marker = raw_dir / f".{TOP_DIR}.extracted.json"
    sample_n = len(sample_df)
    summary = {
        "dataset": cfg["dataset"]["name"],
        "version": TOP_DIR,
        "source_url": "https://fusion-360-gallery-dataset.s3.us-west-2.amazonaws.com/"
                      "segmentation/s2.0.1/s2.0.1.zip",
        "documentation": "https://github.com/AutodeskAILab/Fusion360GalleryDataset/blob/"
                         "master/docs/segmentation.md",
        "license": "Fusion 360 Gallery Dataset License: non-commercial research only",
        "archive": {
            "path": rel_project(archive),
            "size_bytes": archive.stat().st_size if archive.is_file() else None,
            "uncompressed_bytes": sum(zip_sizes.values()) if zip_sizes else None,
            "num_files": len(zip_sizes) if zip_sizes else None,
        },
        "annotation_source_used": source_desc,
        "extracted_root": rel_project(root),
        "extraction_marker_present": marker.exists(),
        "extraction": extraction_status(root, zip_sizes) if zip_sizes else None,
        "directory_structure": structure_from_names(
            list(zip_sizes) if zip_sizes else [])
        or None,
        "file_extensions": EXTENSION_PURPOSE,
        "annotation_format": "breps/seg/<id>.seg: ASCII, one integer class index per B-Rep "
                             "face, one per line; order = Fusion face order",
        "class_mapping": {str(k): v for k, v in classes.items()},
        "class_mapping_source": f"{TOP_DIR}/{SEGMENT_NAMES_FILE} (official)",
        "full_dataset": {
            "num_parts_discovered": len(records),
            "num_step_files": sum(r.step_path is not None for r in records),
            "num_brep_seg_files": sum(r.seg_path is not None for r in records),
            "num_smt_files": sum(r.smt_path is not None for r in records),
            "num_timeline_files": sum(r.timeline_path is not None for r in records),
            "num_mesh_obj_files": sum(r.mesh_path is not None for r in records),
            "num_mesh_fidx_files": sum(r.fidx_path is not None for r in records),
            "num_valid_parts": len(valid),
            "num_parts_with_issues": len(invalid),
            "issue_counts": dict(issue_counter),
            "parts_with_issues": {r.part_id: r.status for r in invalid},
            "total_labelled_faces": total_faces,
            "faces_per_part": {
                "min": int(fpp.min()), "max": int(fpp.max()),
                "mean": round(float(fpp.mean()), 3), "median": float(fpp.median()),
                "std": round(float(fpp.std()), 3),
                "p95": float(np.percentile(fpp, 95)), "p99": float(np.percentile(fpp, 99)),
            },
            "class_face_counts": dict(zip(names, map(int, counts), strict=True)),
        },
        "official_splits": split_summary,
        "sample_only": {
            "note": "Statistics below cover only the deterministic sample, not the dataset.",
            "seed": seed,
            "num_samples": sample_n,
            "part_ids": sample_ids,
            "step_face_count_matches": int(sample_df["count_match"].sum()),
            "color_consistent_with_order": int(
                (sample_df["color_consistent_with_order"] == True).sum()),  # noqa: E712
            "color_ambiguous_faces": int(sample_df["color_ambiguous_faces"].fillna(0).sum()),
            "load_errors": int((sample_df["errors"] != "").sum()),
        },
        "largest_parts_check": {
            "note": "Non-random extra check of the largest parts (colour indices >= 256).",
            "part_ids": largest,
            "face_counts": [int(x) for x in largest_df["annotation_count"]],
            "step_face_count_matches": int(largest_df["count_match"].sum()),
            "color_consistent_with_order": int(
                (largest_df["color_consistent_with_order"] == True).sum()),  # noqa: E712
            "color_ambiguous_faces": int(largest_df["color_ambiguous_faces"].fillna(0).sum()),
        },
        "runtime_seconds": round(time.perf_counter() - t_start, 1),
    }
    with (metrics_dir / "dataset_summary.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    plot_class_distribution(class_df, len(valid), plots_dir / "class_distribution.png")
    plot_faces_per_part(faces, plots_dir / "faces_per_part.png")

    print(class_df.to_string(index=False))
    print(f"Total labelled faces (valid parts): {total_faces:,}")
    print(f"Faces/part: min={fpp.min()} max={fpp.max()} mean={fpp.mean():.2f} "
          f"median={fpp.median()}")
    print(f"Issues: {dict(issue_counter)}")
    print(f"Splits: {json.dumps(split_summary)}")
    if summary["extraction"]:
        ex = summary["extraction"]
        print(f"Extraction: {ex['files_present']}/{ex['files_expected']} files present "
              f"(complete={ex['complete']})")
    print(f"Done in {summary['runtime_seconds']} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
