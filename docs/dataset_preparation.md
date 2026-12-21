# Stage 07: Dataset quality filtering, splits, normalisation and training data

All numbers below were measured by `scripts/prepare_dataset.py` (see
`results/metrics/dataset_preparation_summary.json`). The script reads the Stage 04 feature
store and the Stage 06 alignment store. It never modifies either store, and it re-ran no
STEP processing, feature extraction or alignment.

## 1. Frozen policy

This policy is **frozen before any model training**. The summary's `freeze` block records:

| Item | Value |
|---|---|
| Alignment | v1.0 (`alignment_v1.0.sqlite`). Thresholds: strict 0.003·L, max 0.02·L, normal cos ≥ 0.5, scale 0.02 |
| Feature schema | v1.1.0, fingerprint `cb94412066442fdc` |
| Inclusion policy | v1.0 (`configs/config.yaml → quality`) |
| Split | v1.0, seed 42, validation fraction 0.10, grouped by `design` + `exact_geometry` |
| Preprocessing | v1.0 (`results/metrics/normalization_statistics.json`) |
| Train fingerprint | `a10ec9e6dc645113…` (SHA-256 of the sorted part ids) |

Changing any of these requires a new version. The manifests are immutable:
- `write_manifest` refuses to overwrite a manifest whose membership differs;
- `read_manifest` rejects a manifest whose ids do not match its fingerprint.

A second full run reproduced every manifest, the normalisation statistics and the class
weights byte for byte.

**Stage 06 disclosure.** Two alignment rules were added after inspecting geometry runs that
included official test parts:
- the strict-residual tier used to resolve colour collisions;
- the 100k CAD-triangle budget with coarse re-meshing.

Operation labels were never used for these decisions. The numeric thresholds were
calibrated on training parts only, and every part was re-aligned with the final code.
Test-split results should be read with this in mind.

## 2. Quality filtering

Module `cad_gnn.datasets.quality`. Every part is checked for every reason; reasons can
overlap. The primary reason is the first one in the order `missing_features`,
`missing_alignment`, `quarantined`, `brepcheck_invalid`, `confirmed_zero_area_faces`.

| | Parts | Faces |
|---|---:|---:|
| All parts | 35,680 | 526,069 |
| **Eligible (primary dataset)** | **35,420** | **519,469** |
| Excluded | 260 | 6,600 |
| Excluded: `quarantined` (primary reason) | 248 | |
| Excluded: `brepcheck_invalid` (primary reason) | 12 | |
| Excluded with both reasons | 1 | |

Notes on the policy:
- **Overlapping counts.** With overlaps counted, there are 248 quarantined and 13
  BRepCheck-invalid parts; the unique total is 260.
- **By official split.** The excluded parts are 221 train and 39 test.
- **Zero-area faces.** A face is confirmed zero-area only if `|area_mm2| ≤ 1e-12`. No
  eligible part has one, so this rule excluded nothing. Stage 04 flagged 2 faces of
  `103443_7f94acd4_6`, but their OCC area is *negative* (−2.04 mm², an orientation
  artefact), and Stage 06 tessellated them as real faces. The part is retained, its area
  columns are masked invalid for those faces, and its `negative_area_faces` count is
  recorded.
- **Retained with flags:**
  - 1 corrected permutation;
  - 160 resolved colour collisions;
  - 699 `geometry_deviation`, 2 `coarse_tessellation` and 2,382 `geometry_nonunique` parts;
  - 37 multi-shell (disconnected) graphs.
  Isolated nodes and disconnected graphs are kept unchanged.
- **Strict-quality subset** (`data/splits/strict_quality.json`): the eligible parts without
  `geometry_deviation` or `coarse_tessellation`. That is 34,720 parts: train 26,554,
  val 2,947, test 5,219. It exists for later sensitivity analysis.

The full per-part table is `results/metrics/data_quality_report.csv` (35,680 rows: reasons,
flags, design id, split group and fingerprints). It is local only and not tracked in Git.

## 3. Splits

Module `cad_gnn.datasets.splitting`. The manifests are in `data/splits/`:
`train`, `val`, `test`, `excluded` (with reasons) and `strict_quality`.

### Rules
- The official Autodesk test partition is preserved: `test` is exactly
  official test ∩ eligible. Train and validation come only from official train.
- **Grouping.** Part ids are `<project>_<file hash>_<body>`, and parts sharing
  `<project>_<file hash>` are bodies of one Fusion design. Training parts are joined into
  groups (union–find) when they share a design or an exact geometry fingerprint. Whole
  groups go to train or to validation.
- **Fingerprints** use geometry only, never labels:
  - `exact` is invariant to rotation and translation but not to size. It uses the face and
    edge counts and the sorted multisets of (surface type, area mm²) and (curve type,
    length, turning angle), rounded.
  - `shape` is additionally invariant to scale.
  Rounded fingerprints catch exact and near-exact duplicates; they are not a similarity
  search.
- **Stratification** is deterministic, group-aware and multilabel:
  - groups are visited rarest class first, then largest first, with a seeded tie-break;
  - each group goes to the split that keeps the running validation share closest to 10 %
    for parts, faces, per-class part presence, per-class face counts and four graph-size
    quantile bins;
  - only official-train labels are used. Test labels and test performance played no part.

### Results

| Split | Parts | Faces | Median faces per part | Max faces per part |
|---|---:|---:|---:|---:|
| Train | 27,085 | 398,964 | 9 | 371 |
| Validation | 3,008 | 44,317 | 9 | 421 |
| Test (official) | 5,327 | 76,188 | 9 | 234 |

- **Groups:** the 30,093 official-train parts form 7,192 groups; 3,462 are singletons.
  - Chaining through shared designs and duplicate primitives creates one large component of
    6,659 parts. It could not fit in a 10 % validation split, so it is entirely in train.
    The next largest group has 106 parts.
  - Validation is therefore drawn from the remaining designs. Its class and size
    distributions still match train closely (table below).
- **Checks** (all passed and recorded in the summary):
  - no part overlap;
  - every eligible part assigned exactly once;
  - no excluded part in any split;
  - official test preserved;
  - no group split across train and validation;
  - re-splitting gives an identical result.

### Class distribution (faces, % of the split, parts containing the class)

| Class | Train | Val | Test |
|---|---|---|---|
| ExtrudeSide | 203,517 · 51.01 % · 24,430 | 22,587 · 50.97 % · 2,718 | 39,187 · 51.44 % · 4,830 |
| ExtrudeEnd | 63,219 · 15.85 % · 24,391 | 7,023 · 15.85 % · 2,717 | 12,128 · 15.92 % · 4,811 |
| CutSide | 51,252 · 12.85 % · 7,083 | 5,696 · 12.85 % · 787 | 9,721 · 12.76 % · 1,453 |
| CutEnd | 9,193 · 2.30 % · 3,939 | 1,020 · 2.30 % · 438 | 1,878 · 2.47 % · 815 |
| Fillet | 39,607 · 9.93 % · 5,520 | 4,406 · 9.94 % · 613 | 6,897 · 9.05 % · 1,009 |
| Chamfer | 11,704 · 2.93 % · 2,354 | 1,300 · 2.93 % · 261 | 2,110 · 2.77 % · 449 |
| RevolveSide | 20,152 · 5.05 % · 3,044 | 2,250 · 5.08 % · 338 | 4,198 · 5.51 % · 591 |
| RevolveEnd | **320 · 0.080 % · 169** | **35 · 0.079 % · 20** | **69 · 0.091 % · 39** |

Every class, including RevolveEnd, appears in every split. Test figures are reported after
the split was frozen and were never used to choose it.

## 4. Duplicate and leakage audit

`results/metrics/duplicate_audit.csv` lists every eligible-part cluster that spans more than
one split; it is local only. Clusters inside a single split are only counted in the
summary.

| Key | Multi-part clusters | Train–test | Val–test | Train–val | Test parts sharing the key with train or val |
|---|---:|---:|---:|---:|---:|
| Design | 5,056 | 2,421 | 255 | 0 | **4,699 / 5,327 (88 %)** |
| Exact geometry | 630 | 211 | 17 | 0 | 293 (5.5 %) |
| Shape (scale-invariant) | 682 | 224 | 21 | 12 | 314 |

- **Design overlap.** The official split was not made by design: 2,688 of the 8,832
  designs (counting all 35,680 parts) have bodies on both sides. Following the instructions, the official partition
  was **not** rewritten.
- **Consequence for evaluation.** Official-test scores may be optimistic.
  - Stage 10 should also report results on the test parts with no design or exact-duplicate
    match in train or validation; the CSV supports this filter.
  - Validation has no design or exact-duplicate overlap with train, so it is the stricter
    of the two estimates.
- **Shape clusters across train and validation.** The 12 such clusters are scaled copies
  (same proportions, different size). These are not grouped by design, and they are
  disclosed here.

## 5. Normalisation

Module `cad_gnn.datasets.normalization` (`FeatureNormalizer`, preprocessing v1.0).

How it works:
- The treatment of each column comes from schema metadata, never from a column index.
- Statistics are fitted only on the 27,085 training parts:
  - population mean and std, accumulated in float64 with Chan/Welford merging;
  - computed over valid entries only, using the `x_valid` / `edge_attr_valid` masks;
  - one count per unique CAD edge.
- The transform is applied to a **copy** of the full-width graph *before* a preset selects
  columns. Every Stage 05 preset therefore uses the same statistics, and the store, cached
  bundles and the raw `Data` stay untouched.
- After the transform, each invalid entry is set to `0`. For a z-scored column that is the
  training mean; for an identity column it is the schema's missing value. The masks
  themselves are unchanged.

Constant columns:
- columns with std < 1e-6 would keep their centring and use std = 1;
- none of the z-scored columns is constant;
- 13 identity columns are constant in train. Examples: `surf_bezier`, `curvature_valid`
  and `dihedral_valid`, which are always 1.

| Treatment | Columns |
|---|---|
| z-score, node (9) | `area_fraction`, `area_over_diag2`, `curv_min_scaled`, `curv_max_scaled`, `log_num_edges`, `log_num_neighbors`, `log_num_wires`, `log_num_inner_loops`, `log_num_seam_edges` |
| z-score, edge (3) | `angle_variation`, `length_over_diag`, `log_parallel_edges` |
| identity: one-hot | `surf_*` (11), `curve_*` (9), `convexity_*` (4) |
| identity: flags and masks | `curvature_valid`, `normal_valid`, `tangent`, `dihedral_valid`, `closed_loop` |
| identity: unit normals | `normal_x/y/z`. Per-axis scaling would break unit length and rotation equivariance |
| identity: sine and cosine | `sin_angle`, `cos_angle`. Already bounded in [−1, 1] |
| identity: centroids | `centroid_x/y/z`. Bounding-box-centred and divided by L, so already dimensionless and bounded by 0.5; per-axis z-scoring would make the frame anisotropic |

Selected training statistics (mean / std):

| Column | Mean | Std |
|---|---:|---:|
| `area_fraction` | 0.0679 | 0.1252 |
| `curv_min_scaled` | −0.470 | 1.591 |
| `curv_max_scaled` | 0.866 | 1.695 |
| `log_num_edges` | 1.619 | 0.381 |
| `length_over_diag` | 0.250 | 0.368 |
| `angle_variation` | 0.0033 | 0.0305 |

Of 398,964 training faces, `area_fraction` and `area_over_diag2` are valid on 398,962: the
two negative-area faces are excluded from the fit.

Persistence and reuse:
- **Stored with the statistics:** feature names, column modes and reasons, counts,
  raw min/max, schema version and fingerprint, training-split fingerprint, and
  preprocessing version.
- **Loading** checks the schema and, optionally, the training fingerprint.
- **Round trip:** reloading gives statistics and transformed outputs identical to the
  originals.
- **Future STEP inference** must apply the same file with
  `FeatureNormalizer.load(...).transform(bundle_to_data(...))`.

## 6. Class weights

`results/metrics/class_weights.json` holds weights computed from training face counts only.
Each scheme is normalised to mean 1 over the classes present in train. A class with no
training faces would get weight 0 and be listed under `missing_classes`; there are none.

| Class | Uniform | Inverse | Inverse sqrt (**default**) |
|---|---:|---:|---:|
| ExtrudeSide | 1 | 0.0114 | 0.180 |
| ExtrudeEnd | 1 | 0.0368 | 0.324 |
| CutSide | 1 | 0.0455 | 0.360 |
| CutEnd | 1 | 0.253 | 0.849 |
| Fillet | 1 | 0.0588 | 0.409 |
| Chamfer | 1 | 0.199 | 0.753 |
| RevolveSide | 1 | 0.116 | 0.574 |
| RevolveEnd | 1 | 7.28 | 4.55 |

Why inverse square root is the default:
- RevolveEnd has 320 training faces (0.08 %);
- pure inverse weighting gives it a weight 636 times that of ExtrudeSide, which risks
  unstable gradients;
- inverse square root gives a factor of 25.

The scheme is configurable in `config.yaml → class_weights.scheme`. Stage 07 does no
oversampling and creates no synthetic data.

## 7. Training data interface

Module `cad_gnn.datasets.training_data`:
- **`DataSettings.from_config()`:** store paths, splits, statistics file, preset,
  `normalize`, `batch_size` 16, `num_workers` 0, `in_memory` true, seed 42, and the
  optional `strict_quality` subset.
- **`build_dataset(split, settings, allow_test=False)`:** a labelled `CADGraphDataset` over
  a frozen manifest, normalised or raw, with any preset. The test split raises
  `TestSplitAccessError` unless `allow_test=True` is passed.
- **`build_loader` / `build_loaders`:**
  - shuffling is seeded and applies to the training split only; validation and test keep
    a fixed order;
  - `build_loaders` returns train and validation only, unless `include_test=True`.
- **MLP and GNN** read the same manifests. An MLP uses `face_only`, which has the same nodes
  and ignores `edge_index`, so both see identical graph membership.
- **Metadata, never inputs:** `face_id`, `fusion_face_id`, `part_id`, the masks and the
  graph flags. The target is `y` (torch.long).

**Memory.** These figures are the process RSS increase while caching normalised, labelled
full-width graphs:
- validation: 42.9 MB, about 0.014 MB per graph; the first pass takes 14 s;
- estimated: train about 387 MB, test about 76 MB;
- a training run holding train and validation needs about 430 MB of system RAM, against
  raw tensor sizes of 283 MB for train and 32 MB for validation.

GPU memory depends on the batch, not the dataset.

## 8. Validation

**Pipeline checks** (`checks` in the summary):
- 519,469 nodes and 2,336,324 directed edges were rebuilt, normalised and labelled with no
  NaN or Inf;
- per-graph label histograms equal the stored labels;
- class ids are in range;
- the normalizer round trip is identical.

**Tests:** `tests/test_dataset_preparation.py` has 20 tests covering:
- the policy reasons and strict subset;
- separating zero-area from negative-area faces;
- fingerprint pose invariance and size sensitivity;
- union-find grouping;
- deterministic, balanced, group-preserving stratification;
- manifest immutability and tamper detection;
- the schema-driven column treatment;
- train-only statistics, preservation of masks and one-hot columns, and neutral invalid
  replacement;
- save and reload;
- class weights, including a missing class;
- the test-access guard;
- batching for all 7 presets with identical MLP/GNN membership;
- seeded, train-only shuffling;
- the raw store staying byte-identical;
- the frozen project manifests against the official `train_test.json`.

**Intermittent batching test:** `test_graph.py::test_batching[2]` (a DataLoader with 2
workers) passed 10 of 10 isolated runs with no concurrent jobs and about 4.3 GB of free
RAM. The single Stage 06 failure is attributed to memory pressure from six concurrent
alignment workers; no code defect was found.

**Totals:** full `pytest` 171 passed (151 + 20) with no concurrent jobs. `ruff check .` is
clean.

## 9. Limitations

- The official test split shares designs with train for 88 % of its parts, and 5.5 % have
  exact duplicates in train or validation. Official-test numbers are therefore optimistic;
  report a design-disjoint subset as well.
- One 6,659-part training group, created by chaining designs through shared primitives,
  cannot enter validation, so validation draws on the remaining designs.
- Fingerprints are rounded exact matches. Near-duplicates beyond the rounding are not
  detected, and scaled copies are audited but not grouped.
- RevolveEnd is very rare: 35 validation faces in 20 parts. Per-class validation metrics
  for it will be noisy.
