# PROGRESS

| # | Stage | Status |
|---|---|---|
| 01 | Environment and project setup | ✅ Complete |
| 02 | Dataset acquisition and inspection | ✅ Complete |
| 03 | STEP and B-Rep extraction | ✅ Complete |
| 04 | Geometric feature extraction | ✅ Complete |
| 05 | Graph construction | ✅ Complete |
| 06 | Ground-truth label alignment | ✅ Complete |
| 07 | Dataset preprocessing and splitting | ✅ Complete |
| 08 | MLP baseline | ✅ Complete |
| 09 | Edge-aware GNN | ✅ Complete |
| 10 | Evaluation and ablation experiments | ✅ Complete |
| 11 | Interactive 3D viewer | ✅ Complete |
| 12 | Text queries and mounting bracket inference | ✅ Complete |
| 13 | Testing and GitHub documentation | ✅ Complete |
| 14 | Architecture animation and LinkedIn video | ✅ Complete |

---

## Stage 01: Environment and project setup
**Status:** Complete (2026-12-12)

**Files implemented**
- `requirements.txt`, `requirements-lock.txt`, `pyproject.toml`, `.gitignore`, `.vscode/settings.json`
- `configs/config.yaml`
- `src/cad_gnn/` package with subpackages; `src/cad_gnn/utils/config.py` (config loading,
  path and device resolution); `src/cad_gnn/utils/environment.py` (validation checks)
- `scripts/check_environment.py`, `tests/test_environment.py`
- `README.md`, `AGENTS.md`, `PROJECT_SPEC.md`, `PROGRESS.md`, `docs/environment.md`

**Validation results**
- `scripts/check_environment.py`: 11/11 checks pass (Python/venv, imports, CUDA, GPU matmul,
  PyG graph, GINEConv fwd/bwd on CUDA, OCC box 6 faces / 12 edges, PyVista off-screen PNG,
  YAML config, local package, pip check).
- `pytest`: 11 passed. `ruff check .`: clean. `pip check`: no broken requirements.

**Important technical decisions**
- Python 3.11.9 in project `.venv`; global environments untouched.
- `torch==2.14.1+cu126` (includes sm_75); PyG 2.8.1 without compiled extensions.
- `cadquery-ocp==7.9.3.1.1`: 8.0.1.1.0 lacks `TopTools_IndexedMapOfShape` / `TopExp.MapShapes_s`.
- Reverse graph edges carry identical edge attributes (required for undirected PyG graphs).

**Known issues**
- Hardware differs from the plan: **GTX 1650, 4 GB VRAM** (not RTX 4050). Memory budget is tight.
- Harmless `torch.jit.script` FutureWarning on import.
- Git repo is initialised (no commits yet). Drive F: does not record file ownership, so Git reports
  "dubious ownership". The user must mark the project folder as a safe directory once
  (`git config --global --add safe.directory <project path>`).

**Next task**
- Stage 02: acquire the Fusion 360 Gallery Segmentation Dataset into `data/raw/`, inspect file
  formats, label files, class names, official splits and part counts.

---

## Stage 02: Dataset acquisition and inspection
**Status:** Complete (2026-12-12). Details in `docs/dataset.md`.

**Files implemented**
- `scripts/download_dataset.py`: resumable download with retries, size + S3 multipart-ETag
  + zip CRC verification (verified stamp), path-safe threaded extraction that skips
  existing files, extraction marker, `--archive` for a manual download, `--info`.
- `scripts/inspect_dataset.py`: full-dataset statistics, sample validation, manifest, plots.
- `src/cad_gnn/datasets/fusion_gallery.py`: `DirectorySource`/`ZipSource`, parsers
  (segment names, `.seg`, splits, timeline), `discover_parts` (pairing and validation),
  deterministic sampling.
- `src/cad_gnn/cad/step_io.py`: minimal STEP load, face/solid counts, XCAF face colours,
  Fusion face-index colour code (`encode_face_index`, `decode_face_index_candidates`,
  `color_order_report`).
- Tests: `tests/test_fusion_gallery.py`, `tests/test_step_io.py`, `tests/test_download.py`.
- Outputs: `results/metrics/{dataset_summary.json, class_distribution.csv,
  sample_validation.csv, dataset_manifest.csv}`, `results/plots/{class_distribution,
  faces_per_part}.png`, `docs/dataset.md`.

**Validation results**
- Archive s2.0.1.zip (3,326,258,457 B): ETag ✔, CRC ✔. Extracted 356,803 files (16.73 GB), complete.
- 35,680 parts, 0 with issues; 526,069 labelled faces; 8 official classes.
- Official split: train 30,314 / test 5,366, no overlap, no validation split.
- Sample (seed 42, 10 parts): STEP face count == label count 10/10; face colour code
  consistent with `MapShapes` order 10/10. Three largest parts (non-random): 3/3 and 3/3.
- `pytest`: 44 passed. `ruff check .`: clean.

**Important technical decisions**
- Use s2.0.1 main (it includes meshes + `.fidx` for alignment verification), not extended-STEP.
- Ground truth = `breps/seg/*.seg` (per B-Rep face); class names from `segment_names.json`.
- Face order convention = `TopExp.MapShapes`; alignment is verified via the STEP face colour code
  (lossy: index digits 128/129 collide) plus a planned mesh-bbox check.
- Annotations are read from the verified zip by default (byte-identical, ~30 s), because
  per-file access on exFAT `F:` costs ~35–350 ms.
- Small EDA artefacts are tracked in Git; the manifest (11.7 MB) and raw data are not.

**Known issues**
- `F:` is exFAT: per-file access to 35k-file folders is slow. Later stages should avoid
  repeated per-file reads and cache processed data in a few large files.
- No official validation split. Stage 07 must group by part, and should consider grouping by
  design prefix (`<design>_<hash>`) to avoid near-duplicate leakage.
- Severe class imbalance (RevolveEnd 0.08%).
- The documentation's split sizes (30,459/5,399) are from the older release; `train_test.json`
  is authoritative.

**Next task**
- Stage 03: STEP and B-Rep extraction with OCP. Load each part, enumerate faces, edges and
  adjacency in `MapShapes` order, and check single-solid/manifold validity dataset-wide.

---

## Stage 03: STEP import and B-Rep topology extraction
**Status:** Complete (2026-12-12). All 35,680 parts attempted. Details in `docs/brep_topology.md`.

**Files implemented**
- `src/cad_gnn/cad/step_reader.py`: `read_step` (plain or XCAF with face colours, units,
  multi-free-shape compounds, no healing or reordering).
- `src/cad_gnn/cad/topology.py`: `BRepTopology` / `extract_topology` (canonical
  `MapShapes` order with 0-based ids, oriented edge occurrences, face↔edge incidence,
  multigraph adjacency, edge kinds manifold/boundary/seam/degenerate/non_manifold/free).
- `src/cad_gnn/cad/topology_checks.py`: `validate_topology` (errors vs warnings, BRepCheck
  plus status diagnostics).
- `src/cad_gnn/cad/batch_validation.py`: crash-isolated process-pool runner, ZIP streaming,
  SQLite store.
- `src/cad_gnn/cad/step_io.py`: now reuses `read_step`; adds `color_order_from_colors`.
- `scripts/validate_topology.py` (`--limit/--seed/--workers/--resume/--part-id/--all/--export-only`).
- Tests: `tests/test_topology.py` (13), `tests/test_validate_topology.py` (5).
- Outputs: `results/metrics/topology_{validation.csv, summary.json, failures.csv, example.json}`,
  `results/plots/topology_distribution.png`, `docs/brep_topology.md`.

**Validation results**
- Progressive runs: 10 seeded + 3 largest parts → 100 + 3 → 1,000 (benchmark) → all 35,680.
- 35,680/35,680 imported (100%), 0 validation errors, **0 face-count mismatches**.
- Every part is a single closed manifold solid; 13 are BRepCheck-invalid (face-level
  `UnorientableShape` / `IntersectingWires` / `InvalidImbricationOfWires`); 37 have several
  shells (inner voids).
- Totals: 526,069 faces, 1,251,667 edges, 814,892 vertices; 68,012 seam and 2,306 degenerate
  edges; 0 boundary/non-manifold/free edges; 6,534 parts have multi-edge face pairs.
- Colour code equals the OCP face order in 35,679 parts. **`29833_0ed4880f_0` mismatches**:
  OCP order is a shell rotation of the Fusion/label order despite equal face counts.
- Full run: 465.7 s with 4 workers (76.6 parts/s); mean 35.6 ms worker time per part.
- `pytest`: 62 passed. `ruff check .`: clean.

**Important technical decisions**
- Canonical face/edge/vertex order = `TopExp.MapShapes` (0-based = OCP index − 1).
- Adjacency is a multigraph (one entry per shared CAD edge); seams and degenerate edges never
  create adjacency or self-neighbours.
- STEP files declare centimetres; OCCT converts to mm (×10). Recorded, not changed.
- BRepCheck invalidity and extra shells are warnings, not rejections.
- Batch I/O streams STEP from the verified ZIP to one temp file per worker on C:.

**Known issues**
- Label order ≠ OCP face order for at least `29833_0ed4880f_0`; Stage 06 must align through the
  colour code and the geometric checks.
- 341 faces in 172 parts have ambiguous colour codes (index digits 128/129).
- Whether to keep the 13 BRepCheck-invalid parts is open (decide in Stage 07).
- Rows re-run with BRepCheck diagnostics (50 unusual parts) carry `brepcheck_issues`; the field
  is empty for valid parts.

**Next task**
- Stage 04: geometric node (face) and edge attributes on top of `BRepTopology`.

---

## Stage 04: Geometric node and edge feature extraction
**Status:** Complete (2026-12-12). All 35,680 parts extracted. Details in `docs/feature_schema.md`.

**Files implemented**
- `src/cad_gnn/features/schema.py`: versioned schema v1.0.0, fingerprint `9efe4af694fa3f9d`.
  Fixed one-hot vocabularies with an explicit `other`, transforms, missing-value rules,
  9 feature groups and 4 presets (`all`, `face_only`, `pose_free`, `invariant`).
- `src/cad_gnn/features/geometry.py`: surface and curve types, tight bounding box, areas,
  oriented normals and curvatures, robust interior sampling (UV grids → triangulation →
  boundary offset), dihedral sampling along p-curves.
- `src/cad_gnn/features/extract.py`: `extract_features(topo)` and `classify_convexity`.
- `src/cad_gnn/features/bundle.py`: `FeatureBundle` (features, masks, diagnostics, ids,
  incidence), validation, `.npz` serialisation.
- `src/cad_gnn/features/store.py`: single-file SQLite feature store with schema guard.
- `src/cad_gnn/features/batch.py`: worker task for the Stage 03 `Runner`.
- `scripts/extract_features.py`: flags `--limit/--seed/--workers/--resume/--part-id/--all/`
  `--stage03-unusual/--export-only`.
- Tests: `tests/test_features.py` (36), `tests/test_extract_features.py` (7).
- Outputs:
  - `results/metrics/feature_{summary.json, statistics.csv, failures.csv}`;
  - `results/plots/{surface_type,curve_type,edge_convexity}_distribution.png`;
  - `docs/feature_schema.md`.

**Feature dimensions**
- **Node: 28.**
  - `surface_type` 11, `face_area` 1, `face_scale` 4: invariant or bbox-normalised;
  - `face_pose` 7: coordinate-dependent, optional;
  - `face_topology` 5: optional.
- **Edge: 21.**
  - `curve_type` 9, `edge_dihedral` 9: invariant;
  - `edge_scale` 1: bbox-normalised;
  - `edge_topology` 2: optional.

**Validation results**
- **Runs:**
  - progressive: 10 seeded + 3 largest → the 50 Stage 03 unusual parts → 100 parts;
  - 1,000-part benchmark: 3 / 5 / 6 workers gave 29.3 / 39.8 / 40.5 parts/s;
  - full run: 35,680 parts in 692.8 s with 5 workers.
- **Outcome:** 35,680 / 35,680 OK.
  - Faces 526,069 and shared edges 1,181,349 match Stage 03 exactly, per part and in
    total. Seam (68,012) and degenerate (2,306) counts also match.
  - Edge orientations are opposite on every shared edge, with 0 angle discrepancy.
- **Convexity:** convex 69.4%, concave 14.9%, smooth 15.6%, unknown 0.11%.
- **Invalid measurements:** 0 normals, 0 curvatures, 0 dihedrals, 0 lengths; 2 faces with
  zero area (masked); 0 non-finite values.
- **Cache:** 224 MB SQLite (162.6 MB compressed bundles).
- `pytest`: 105 passed. `ruff check .`: clean.

**Important technical decisions**
- **Signed turning angle** `θ = atan2((n_a×n_b)·t_a, n_a·n_b)`, with `t_a` taken in face
  `a`'s boundary orientation: positive is convex. Curvature is convex-positive relative
  to the outward normal. Inner-shell normals point into the void.
- **Graph edges** are exactly the Stage 03 manifold edges, with every parallel edge kept.
  Seam and degenerate edges are kept only as diagnostics.
- **Scaling:** no dataset-wide scaling (that is Stage 07). Bbox-diagonal features are not
  claimed to be rotation-invariant.
- **Inputs:** colours are read only to reproduce the Stage 03 face order and to log a
  diagnostic; they are never features.
- **Flagging:** BRepCheck-invalid parts (13) are flagged in metadata and in failures.csv,
  not removed.
- **Workers:** 5 (benchmarked); 3 was the initial setting.

**Known issues**
- **Unknown convexity:** 1,259 edges are mostly near-tangent joins whose angle straddles
  the 1° tolerance.
- **Angle wrap (fixed in schema v1.1.0, Stage 05):** `angle_variation` wrapped near ±180°
  on 17 knife-like edges in 12 parts.
- **Length scale:** dataset parts are pre-normalised (L ≤ 20·√3 mm), so absolute-size cues
  carry little information.
- **Face order:** label order still differs from OCP order for `29833_0ed4880f_0`. This is
  Stage 06.

**Next task**
- Stage 05: graph construction from cached FeatureBundles (no geometry re-extraction).

---

## Stage 05: PyTorch Geometric graph construction
**Status:** Complete (2026-12-12). All 35,680 graphs validated. Details in
`docs/graph_construction.md`.

**Stage 04 fix first: feature schema v1.1.0**
- **Change:** `angle_variation` now uses the circular spread (the shortest covering arc), so
  +179° and −179° give 2°. It adds the `theta_spread_rad` diagnostic and a per-column
  `directional` flag.
- **Why regenerate:** the cache lacked per-sample angles, so it could not be patched. Only
  edges with a linear spread above π can change, but those need the samples. The full
  store was regenerated into `features_v1.1.0.sqlite`: 851.7 s, 35,680 OK.
- **Validation** (`scripts/compare_feature_stores.py`):
  - every array is bit-identical apart from `angle_variation`;
  - exactly 17 edges in 12 parts changed, all with a linear spread above π;
  - 105,256 other edges differ only by float rounding (at most 7.3e−12).
- **Cleanup:** the v1.0.0 store was deleted after validation.

**Files implemented**
- `src/cad_gnn/graph/build.py`: `bundle_to_data` and `apply_preset`. Interleaved directed
  edges (`2j`: a→b, `2j+1`: b→a; reverse = `k ^ 1`); no coalescing and no self-loops.
- `src/cad_gnn/graph/presets.py`: presets `full`, `face_only`, `geometry_only`,
  `without_coordinates`, `without_edge_attributes`, plus the matched-input presets
  `face_only_adjacency` and `face_only_edge_aware`.
- `src/cad_gnn/graph/validate.py`: `validate_graph`, `graph_stats`, `degrees`,
  `roundtrip_equal`.
- `src/cad_gnn/graph/dataset.py`: `CADGraphDataset` (lazy or `in_memory`, indexed or by
  part id, preset-aware, Windows-safe pickling).
- `src/cad_gnn/graph/smoke.py`: GINEConv forward and backward smoke test.
- `src/cad_gnn/visualization/graph_plots.py`, `scripts/plot_graphs.py`: figures.
- `scripts/build_graphs.py`: flags `--limit/--seed/--workers/--resume/--part-id/--all/`
  `--benchmark/--memory-benchmark/--smoke-test/--export-only`.
- `scripts/compare_feature_stores.py`: migration validation.
- Tests: `tests/test_graph.py` (15), plus 9 new tests in `tests/test_features.py`.
- Outputs:
  - `results/metrics/graph_{summary.json, validation.csv, failures.csv}`;
  - `results/metrics/feature_migration_v1.0.0_to_v1.1.0.json`;
  - `results/plots/{graph_size_distribution, node_degree_distribution, cube_graph,`
    `cad_graph_example, parallel_edges_example}.png`.

**Validation results**
- **Runs:** 13 → 100 → all. 35,680 / 35,680 valid, 0 round-trip failures.
- **Totals:** 526,069 nodes, 1,181,349 CAD edges and 2,362,698 directed edges. All match
  the expected values and Stage 04.
- **Degree:** unique-neighbour mean 4.41, multigraph mean 4.49, maximum 369.
- **Isolated and disconnected:**
  - 52 isolated nodes: 49 single-face graphs and 3 void faces;
  - 37 disconnected graphs, exactly the multi-shell parts;
  - 0 self-loops.
- **Parallel edges:** 6,534 graphs and 17,717 face pairs (20,815 extra CAD edges), maximum
  multiplicity 45. All are preserved.
- **Presets** (node / edge dimensions):

  | Preset | Node | Edge |
  |---|---:|---:|
  | `full` | 28 | 21 |
  | `face_only` | 23 | 0 |
  | `geometry_only` | 16 | 19 |
  | `without_coordinates` | 21 | 21 |
  | `without_edge_attributes` | 28 | 0 |
  | `face_only_adjacency` | 23 | 0 |
  | `face_only_edge_aware` | 23 | 21 |

- **Loading:**
  - lazy loading at about 450 graphs/s;
  - `in_memory=True`: 80 s for the first pass, then about 11,000 graphs/s using 655 MB of
    RAM;
  - DataLoader workers are slower on Windows (96 graphs/s with 2 workers).
- **GPU smoke test** (GTX 1650): 16 graphs, finite gradients, 18 MB peak memory.
- `pytest`: 129 passed. `ruff check .`: clean.

**Important technical decisions**
- **Storage:** no separate graph cache. Graphs are built from the feature store, which
  takes about 1.5 ms load plus 1.5 ms build per graph. Storage is full-width; presets
  slice columns at load time.
- **Edge attributes** are symmetric and copied to both directions; directional columns
  would be negated. Validated on every graph.
- **Flags, not exclusions:** BRepCheck-invalid parts, zero-area faces and multi-shell parts
  are kept and flagged on the graph.
- **Training setup:** use `in_memory=True` with `num_workers=0`.

**Known issues**
- **3D rendering:** matplotlib's depth sorting in the 3D panels is approximate. This is
  cosmetic only.
- **Face order:** label order still differs from OCP face order for `29833_0ed4880f_0`.
  This is Stage 06.

**Next task**
- Stage 06: ground-truth label alignment per `face_id`.

---

## Stage 06: Ground-truth face label alignment and verification
**Status:** Complete (2026-12-13). All 35,680 parts processed. Details in
`docs/label_alignment.md`.

**Method**
- **Mapping:** `ocp_face_id -> fusion_face_id -> class`. The STEP colour code proposes
  candidates (128/129 collisions keep both in-range candidates). The reference mesh
  (`.obj` × 10 = OCP mm, verified per part) supplies independent geometry.
- **Evidence:** bidirectional distances between reference triangles and the *trimmed* CAD
  face tessellation:
  - exact vertex residual;
  - centroid residuals minus a curvature-aware chord allowance;
  - 90 % area-weighted quantiles, relative to the part diagonal L;
  - outward-normal agreement.
- **Acceptance:** supported colour candidates (strict tier first), a unique perfect
  matching (alternating-cycle check) and mutual-best. Labels are never used to decide.
- **Graph identity:** proven exactly by recomputing the Stage 04 per-face area and centroid
  (deviation 0 on all 526,069 faces).

**Files implemented**
- `src/cad_gnn/alignment/`:
  - `annotations.py`, `geometry.py`, `resolve.py` and `align.py`: method;
  - `batch.py`: worker (Stage 03 `Runner`, ZIP streaming);
  - `store.py`: versioned SQLite store;
  - `labels.py`: OCP-free `LabelReader`.
- `src/cad_gnn/graph/dataset.py`: `CADGraphDataset(..., labels=...)` adds `y` and
  `fusion_face_id` (torch.long), verified parts only (`UnverifiedPartError` otherwise).
- `src/cad_gnn/visualization/palette.py`: fixed, validated 8-class palette.
- Scripts:
  - `scripts/align_labels.py` (`--limit/--split/--seed/--workers/--resume/--part-id/`
    `--all/--known/--calibration/--export-only`);
  - `scripts/calibrate_alignment.py`;
  - `scripts/plot_alignment.py`.
- Tests: `tests/test_alignment.py` (22).
- Outputs:
  - `results/metrics/alignment_{summary.json, validation.csv, failures.csv, calibration.json,`
    `plot_examples.json}` and `aligned_class_distribution.csv`;
  - `results/plots/{alignment_status, alignment_calibration, ground_truth_cad,`
    `label_alignment_comparison}.png`;
  - store: `data/processed/alignment/alignment_v1.0.sqlite` (194 MB).

**Validation results**
- **Runs:** synthetic tests → known problematic + 172 colour-ambiguous parts → 100-part
  benchmark (3/6 workers: 36.7/33.1 s) → train-only calibration (1,000 parts) → all parts.
  The full run took 10,728 s with 6 workers, plus 22 final-code re-runs.
- **Verified:** 35,432 / 35,680 parts (99.30 %); train 30,103 / 30,314, test 5,329 / 5,366.
  That is 519,822 of 526,069 faces.
  - identity: 35,271;
  - permutation: 1;
  - colour collision resolved: 160 parts / 322 faces (all identity);
  - geometry only: 0 (no part lacks colours).
- **Quarantined:** 248 parts / 6,247 faces.
  - `geometry_mismatch`: 230, including 12 scale mismatches and 7 collision parts;
  - `insufficient_evidence`: 18;
  - all other quarantine statuses: 0.
- **`29833_0ed4880f_0`:** verified permutation `[5..11, 0..4]`; geometry alone gives the
  same unique mapping. Naive labels are wrong on 6 of 12 faces. Over the whole dataset
  these are the only incorrect labels naive alignment would assign on verified parts.
- **Calibration (train only):**
  - correct pairs: residual 99 % ≤ 7.4e-4·L;
  - wrong pairs: 96.6 % have opposite or tangential normals; those with agreeing normals
    have 1 % quantile 3.3e-3·L;
  - frozen thresholds: strict 0.003·L, max 0.02·L, normal cos ≥ 0.5.
- **Verified faces:** residual median 1.5e-8·L, 99 % 6.6e-4·L. 700 parts are flagged
  `geometry_deviation`. Geometry alone is unique for 33,048 verified parts; the other
  2,384 rely on colour plus geometric consistency.
- **Structure:** 0 count mismatches, 0 annotation issues, and 0 graph mismatches. Class
  histograms are preserved on all verified parts.
- `pytest`: 151 passed (129 + 22 new). `ruff check .`: clean.

**Important technical decisions**
- **Quarantine over guessing:** parts whose reference mesh deviates from the STEP are
  quarantined. Inspected cases show curved faces off by 0.2–0.8 mm while planes match to
  1e-7 mm.
- **Disclosed rule changes:** the strict tier and the CAD triangle budget (100k,
  `coarse_tessellation` flag) were added after runs that included test parts, without
  using labels. Threshold values come from train parts only. All results were recomputed
  with the final code.
- **Independent flags:** BRepCheck validity is independent of alignment (12 of the 13
  invalid parts are verified). The two Stage 04 "zero-area" faces of `103443_7f94acd4_6`
  have a negative OCC area but are real faces and are verified.
- **Training setup:** `LabelReader` avoids OCP imports, so labelled datasets stay light in
  DataLoader workers.

**Known issues**
- The test `test_graph.py::test_batching[2]` failed once (a DataLoader worker exited)
  while the suite ran alongside 6 alignment workers on 16 GB RAM. It passes when run
  alone. Five calibration parts hit `MemoryError` in the same situation and passed when
  re-run.
- Runtime is about 3 h for a full run (CPU-bound distance kernels).
- 2,384 verified parts are not geometry-unique (colour required). 700 carry
  `geometry_deviation`.

**Next task**
- Stage 07: inclusion policy for quarantined and flagged parts, validation split from
  train (grouped by part/design), and train-only normalisation.

---

## Stage 07: Dataset quality filtering, splits, normalisation and training data
**Status:** Complete (2026-12-13). The policy is frozen before training. Details in
`docs/dataset_preparation.md`.

**Files implemented**
- `src/cad_gnn/datasets/`:
  - `quality.py`: inclusion policy v1.0, with overlapping reasons plus a primary reason, and
    the zero-area vs negative-area audit;
  - `splitting.py`: design ids, exact and shape fingerprints, union-find groups,
    deterministic group-aware multilabel stratification, and immutable fingerprinted
    manifests;
  - `normalization.py`: schema-driven, train-only `FeatureNormalizer` (masked
    Chan/Welford statistics, neutral invalid replacement, JSON save/load with schema and
    split fingerprints);
  - `class_weights.py`: uniform, inverse and inverse-sqrt weights, mean 1, explicit
    missing classes;
  - `training_data.py`: `DataSettings`, `split_part_ids`, `build_dataset`, `build_loader`
    and `build_loaders`, with the test guard (`TestSplitAccessError`).
- `src/cad_gnn/graph/dataset.py`: optional `normalizer=`, applied to a copy before the
  preset is selected.
- Scripts: `scripts/prepare_dataset.py` and `scripts/plot_dataset_preparation.py`.
- `configs/config.yaml`: new `quality`, `splits`, `preprocessing`, `class_weights` and
  `dataloader` sections. `training.batch_size` and `training.num_workers` moved to
  `dataloader`.
- Tests: `tests/test_dataset_preparation.py` (20).
- Outputs:
  - `data/splits/{train,val,test,excluded,strict_quality}.json` (tracked in Git);
  - `results/metrics/{dataset_preparation_summary.json, split_class_distribution.csv,`
    `class_weights.json, normalization_statistics.json}`;
  - local only: `data_quality_report.csv` and `duplicate_audit.csv`;
  - `results/plots/{split_distribution, class_balance_by_split}.png`.

**Validation results**
- **Eligible:** 35,420 parts and 519,469 faces.
- **Excluded:** 260 parts and 6,600 faces.
  - Primary reasons: 248 quarantined and 12 BRepCheck-invalid. One part has both.
  - By official split: 221 train and 39 test.
  - No confirmed zero-area faces. `103443_7f94acd4_6` has negative-area faces and is
    retained with masked area columns.
- **Splits:**
  - train: 27,085 parts / 398,964 faces;
  - validation: 3,008 / 44,317;
  - test: 5,327 / 76,188 (official test ∩ eligible).
- **Strict-quality subset:** 34,720 parts.
- **Class balance:** every class share in validation is within 0.03 percentage points of
  train. RevolveEnd faces: 320 / 35 / 69 (in 169 / 20 / 39 parts).
- **Groups:** 7,192 groups from 30,093 official-train parts, including one 6,659-part
  component (in train). No group is split.
- **Class weights** (inverse sqrt, default): RevolveEnd 4.55, ExtrudeSide 0.180.
- **Normalisation:** 9 node and 3 edge columns are z-scored; one-hot columns, flags,
  normals, sin/cos and centroids are left as they are.
- **Leakage audit:**
  - 4,699 of 5,327 test parts (88 %) share a design with train or validation;
  - 293 test parts have an exact duplicate there;
  - the official split was not rewritten.
- **Checks:** all pipeline checks passed; all graphs are finite and their labels
  consistent. A second run reproduced all manifests and statistics byte for byte.
- **Memory:** about 430 MB of RAM for in-memory train and validation; the first
  validation pass takes 14 s.
- `test_graph.py::test_batching[2]` passed 10 of 10 isolated runs.
- `pytest`: 171 passed. `ruff check .`: clean.

**Important technical decisions**
- **Grouping:** by design (`<project>_<hash>`) and exact geometry for train/validation.
  Scaled copies (`shape`) are audited only.
- **Stratification:** rarest class first, keeping the running 10 % share on parts, faces,
  class presence, class faces and size bins. Only train labels are used.
- **Normalisation order:** applied to the full-width graph before presets, so all presets
  share the same statistics. Invalid entries become 0 and masks are kept.
- **Stage 06 disclosure** (two rules added after runs that included test parts, without
  using labels) is repeated in the docs and in the summary's `freeze` block.

**Known issues**
- The official test split overlaps train by design (88 %), so test scores are optimistic.
  Stage 10 should also report a design-disjoint test subset.
- The large chained training group limits which designs validation can draw from.
- RevolveEnd has only 35 validation faces, so its validation metrics will be noisy.

**Next task**
- Stage 08: face-only MLP baseline on the frozen splits (`face_only` preset, normalised,
  inverse-sqrt class weights).

---

## Stage 08: Face-only MLP baseline
**Status:** Complete (2026-12-13). Validation only; the test split was never loaded.
Details in `docs/mlp_baseline.md`.

**Files implemented**
- `src/cad_gnn/models/mlp.py`: `MLPConfig` (input width derived from the preset; refuses
  topology groups), `FaceMLP` (`forward(x)` only) and `count_parameters`.
- `src/cad_gnn/training/` (model-agnostic, reusable for the GNN):
  - `loop.py`: `Trainer` (ReduceLROnPlateau, early stopping, best/last checkpoints,
    resume), `evaluate`, `train_one_epoch`, `weighted_ce_sums`, `make_optimizer` and
    `make_scheduler`;
  - `metrics.py`: accumulated confusion metrics with explicit zero-division handling, and a
    part-level bootstrap;
  - `checkpoint.py`: atomic saves, compatibility checks (`CheckpointMismatchError`),
    `EarlyStopping` and RNG capture/restore;
  - `face_data.py`: flattening into `FaceTensors` (with `part_index` and `face_id`),
    verification against the graph dataset, a fingerprinted cache and deterministic
    per-epoch batches.
- `src/cad_gnn/visualization/training_plots.py`: shared curve, confusion and per-class
  figures, with model hues fixed for later comparison.
- `scripts/train_mlp.py`: flags `--config/--epochs/--batch-size/--seed/--resume/--device/`
  `--smoke-test/--no-benchmark`, plus a runtime test-split guard.
- `configs/config.yaml`: new `mlp` section; the `training` section now holds optimiser,
  scheduler and early-stopping settings.
- Tests: `tests/test_training.py` (14).
- Outputs:
  - `results/mlp/{training_history.csv, validation_metrics.json, per_class_metrics.csv,`
    `confusion_matrix.csv, experiment_config.yaml, training_summary.json,`
    `batch_size_benchmark.json}`;
  - six `results/plots/mlp_*.png` figures;
  - `checkpoints/mlp/{best,last}.pt` (local only).

**Validation results**
- **Model:** 28,360 parameters, 23 inputs, 8 classes.
- **Sanity checks:** all passed. The no-dropout overfit test reached 0.986 accuracy on
  1,029 faces.
- **Majority baseline** (ExtrudeSide, chosen from train labels): validation accuracy 0.5097,
  macro-F1 0.0844.
- **Batch size:** benchmark at 1,024 / 2,048 / 4,096 gave 0.29 / 0.60 / 1.14 M faces/s with
  111 MB peak each. By the pre-declared rule, 4,096 was used.
- **Run:** 100 of 100 epochs, no early stop; best epoch 95. The learning rate was halved at
  epochs 74 and 89.
- **Best epoch, validation:**
  - loss 0.958, accuracy 0.6353, macro-F1 0.4946, weighted F1 0.6411, balanced accuracy
    0.5276;
  - part-bootstrap 95 % intervals: macro-F1 0.476–0.511, accuracy 0.618–0.651;
  - training at the same epoch (eval mode): loss 0.894, accuracy 0.656, macro-F1 0.519.
- **Per-class validation F1:**
  - ExtrudeSide 0.689, ExtrudeEnd 0.630, CutSide 0.474, CutEnd 0.242;
  - Fillet 0.812, Chamfer 0.630, RevolveSide 0.480;
  - RevolveEnd 0.000 (never predicted; 35 faces in 20 parts).
- **Top errors:** ExtrudeSide→CutSide 2,933, ExtrudeSide→ExtrudeEnd 2,765 (all planar),
  CutSide→ExtrudeSide 1,787, ExtrudeEnd→ExtrudeSide 1,375 and ExtrudeSide→Fillet 1,037
  (cylinders).
- **Cost:** 36.7 s for 100 epochs (0.37 s per epoch); peak GPU allocation 133 MB. The face
  cache took 156 s to build once.
- **Resume:** a unit test shows resume is bit-identical, and a real `--resume`
  reproduced the metrics.
- **Test split:** 0 guarded requests.
- `pytest`: 185 passed. `ruff check .`: clean.

**Important technical decisions**
- **MLP data:** faces are flattened from the frozen graph datasets (membership and
  normalisation unchanged) and kept GPU-resident. A sample of 1,000 parts per split is
  re-verified on every run.
- **Losses and metrics:** losses aggregate as Σw·CE / Σw over the split; metrics come from
  one accumulated confusion matrix. Training metrics come from an eval-mode pass.
- **Determinism:** the shuffle is a function of (seed, epoch), and RNG states are saved,
  making resumes exact.
- **Fixed bug:** restoring RNG states from a checkpoint mapped to the GPU failed. Fixed, and
  covered by a test.

**Known issues**
- The run hit the 100-epoch budget while still improving slowly (macro-F1 0.488–0.495 over
  epochs 80–100).
- There is one seed only; the intervals cover validation sampling, not variation between
  seeds.
- RevolveEnd is never predicted.

**Next task**
- Stage 09: edge-aware GNN with the same splits, normalisation, class weights, `Trainer` and
  metrics.

---

## Stage 09: Edge-aware GNN (GINEConv)
**Status:** Complete (2026-12-13). Validation only; the test split was never loaded.
Details in `docs/gine_model.md`.

**Files implemented**
- `src/cad_gnn/models/gine.py`: `GINEConfig` (dimensions from the preset) and `FaceGINE`.
  The model is an encoder plus 3 × [GINEConv(edge_dim=21, train_eps) → residual →
  LayerNorm → ReLU → Dropout], followed by a per-face head. It uses no pooling and adds no
  self-loops.
- `src/cad_gnn/training/graph_data.py`: GPU-resident `GraphTensors` with index-arithmetic
  batching, verified equal to PyG `Batch.from_data_list`, plus a deterministic per-epoch
  shuffle and a cache.
- `src/cad_gnn/training/reports.py`: shared `write_reports` and `error_analysis`, moved out
  of `train_mlp.py` without changing the MLP outputs.
- `src/cad_gnn/visualization/training_plots.py`: new `comparison_plots`; a model argument
  for colours.
- Scripts:
  - `scripts/train_gnn.py` (`--config/--epochs/--batch-size/--hidden-dim/--num-layers/`
    `--seed/--resume/--device/--smoke-test/--no-benchmark`), with the OOM handler and the
    test guard;
  - `scripts/plot_gine_comparison.py` (PyVista).
- `configs/config.yaml`: new `gine` section. The stale Stage 01 `model` section was
  removed, and the environment config check now requires the current sections.
- Tests: `tests/test_gine.py` (8).
- Outputs:
  - `results/gine/*` (history, metrics, per-class, confusion, config, summary, MLP
    comparison CSV, benchmark);
  - eight `results/plots/{gine_*, mlp_vs_gine_*}.png` figures;
  - `checkpoints/gine/{best,last}.pt` (local only).

**Validation results**
- **Model:** 35,787 parameters (23 node inputs, 21 edge inputs, 8 classes).
- **Sanity checks:** all passed. The overfit diagnostic reached 1.000 accuracy on 1,029
  faces.
- **Batch:** benchmark at 32 / 64 / 128 / 256 graphs gave 48k / 98k / 193k / 385k faces/s
  with peaks of 266–305 MB. Under the pre-declared rule, **256 graphs** were used (mean
  3,764 faces per update).
- **Run:** early stop at epoch 47; best epoch 32. Training took 63.7 s (1.36 s per epoch)
  with a 359 MB peak.
- **Best epoch, validation:**
  - loss 0.514, accuracy 0.8184, macro-F1 0.7368 (95 % interval 0.708–0.763), weighted F1
    0.8186;
  - training at the same epoch (eval mode): loss 0.438, accuracy 0.841.
- **Paired comparison with the MLP** (same faces; the MLP reproduces its Stage 08 confusion
  matrix exactly):
  - accuracy +18.3 pp (+16.4 to +20.3);
  - macro-F1 +0.242 (+0.213 to +0.267);
  - weighted F1 +0.177.
  Every class improves, and the per-class intervals exclude 0. CutEnd gains +0.46, and
  RevolveEnd moves from 0 to 0.43 (25 of 35 faces).
- **Face-level changes:** GINE corrects 10,822 MLP errors and introduces 2,706.
  ExtrudeSide↔CutSide errors fall from 4,720 to 2,393, and ExtrudeSide↔ExtrudeEnd from
  4,140 to 1,814.
- `pytest`: 193 passed. `ruff check .`: clean. Stage 08 MLP files are unchanged.

**Important technical decisions**
- **Batching:** graph batches are built by index arithmetic on the GPU, which avoids PyG
  collation cost each epoch; equality with PyG is checked on every run.
- **Edge projection:** edge attributes are projected only by GINEConv's internal `lin`.
- **Batch-size rule:** match the MLP's faces per update within a 50 % GPU-memory budget,
  decided before the benchmark ran.
- **Determinism:** CUDA scatter-add is not bit-deterministic, so GPU reruns match within
  tolerance; CPU resume is bit-exact.

**Known issues**
- The MLP–GINE gap is confounded: graph context and edge attributes come together, plus
  26 % more parameters, a different architecture and graph batching. Stage 10 must
  separate these.
- Single seed. RevolveEnd rests on 35 validation faces.
- GINE still confuses CutSide→ExtrudeSide (22 % of CutSide). In the rendered failure case,
  drilled holes are labelled ExtrudeSide.

**Next task**
- Stage 10: ablations (adjacency-only, full features, seeds) and the single final
  official-test evaluation, including a design-disjoint test subset.

---

## Stage 10: Controlled ablation, multi-seed experiments and final test evaluation
**Status:** Complete (2026-12-13). The test split was opened once, after all runs had finished
and the plan had been frozen. Details in `docs/ablation_study.md` and
`docs/final_evaluation.md`.

**Files implemented**
- Models and training:
  - `src/cad_gnn/models/gin.py`: `FaceGIN`, an adjacency-only GINConv model with the same
    encoder, blocks and head as FaceGINE. It rejects non-empty edge attributes.
  - `src/cad_gnn/training/ablation.py`: experiment specs A–F and the edge views (empty,
    zero, adjacency) taken from one cached tensor. Also builds model configs, counts total
    and active parameters, and names runs.
- Evaluation:
  - `src/cad_gnn/evaluation/stats.py`: batched metrics from confusion matrices, design-group
    confusions, and paired and single bootstrap (seed-fixed and seed-mean).
  - `src/cad_gnn/evaluation/plan.py`: write-once frozen plan with a hash check, subset
    definitions and the hashed prediction cache.
  - `src/cad_gnn/visualization/evaluation_plots.py`: the six Stage 10 plots.
- Scripts:
  - `scripts/run_ablations.py`: sequential, resumable runs over 6 experiments × 3 seeds;
    skips completed runs and reuses the Stage 08/09 seed-42 checkpoints; keeps the test
    guard.
  - `scripts/evaluate_final.py`: `--freeze`, then `--allow-test`, with `--reports-only`
    and `--skip-benchmark`.
- Existing files changed:
  - `src/cad_gnn/training/checkpoint.py`: retries the atomic rename (Windows file-lock
    crash).
  - `configs/config.yaml`: new `ablation` and `final_evaluation` sections.
  - `.gitignore`: whitelists the small Stage 10 outputs.
- Tests: `tests/test_ablation.py` (10).
- Outputs:
  - `results/ablation/*`;
  - `results/evaluation/*` (frozen plan, test summary, per-class metrics, bootstrap,
    error analysis, inference benchmark, deployment manifest, predictions);
  - six `results/plots/*.png`.

**Results (validation, mean ± SD over seeds 42/123/2026, macro-F1)**
- **By experiment:**
  - A MLP 0.492 ± 0.007
  - B no-message 0.479 ± 0.003
  - C GIN 0.663 ± 0.008
  - **D GINE 0.742 ± 0.010**
  - E full 0.732 ± 0.005
  - F constant-edge 0.670 ± 0.005
- **Paired differences:**
  - C − B +0.185 ± 0.006
  - D − C +0.078 ± 0.007
  - D − F +0.071 ± 0.012
  - D − B +0.263 ± 0.007
  - E − D −0.010 ± 0.006
- **Selected (validation only):** D, seed-42 checkpoint `checkpoints/gine/best.pt`.
- **Training:** the 18 runs took 24.7 min in total; peak memory was 133–366 MB.

**Results (test, frozen plan `1117e2a8…`)**
- **Official (5,327 parts):**
  - D 0.816 ± 0.004 accuracy, 0.735 ± 0.002 macro-F1
  - MLP 0.651 / 0.511
  - GIN 0.772 / 0.668
  - full GINE 0.813 / 0.733
- **Unseen design (596 parts):** D 0.719 ± 0.022 macro-F1; E 0.728 ± 0.007; MLP 0.483.
- **Duplicate-free and strict-quality subsets:** within 0.003 of the official set.
- **Paired design-group bootstrap (official, seed-mean macro-F1):**
  - D − A +0.224 [0.206, 0.243]
  - D − C +0.067 [0.056, 0.080]
  - D − F +0.064 [0.053, 0.077]
  - E − D −0.002 [−0.012, 0.007]
- **RevolveEnd (69 faces):** D F1 0.389 [0.247, 0.540].
- **Latency** (median part, CPU / GTX 1650):
  - graph forward 0.89 / 1.85 ms;
  - STEP to prediction about 40 ms median, dominated by feature extraction.
- **Checks:** `pytest` 203 passed; `ruff check .` clean.

**Important technical decisions**
- **One tensor, several views:** variants are views of one tensor, so nodes, labels and
  batch order are identical across them.
- **Active parameters** are reported alongside the totals.
- **Selection** by mean validation macro-F1 was fixed before any test access. Seed 42 is
  the deployment checkpoint.
- **Test subsets** come from design ids and exact geometry fingerprints, computed without
  labels. The bootstrap resamples design groups (design id ∪ exact ∪ shape fingerprint).
- **Changes after the test run** were limited to reporting: plot fixes and filling in
  point estimates in the bootstrap table, regenerated from the cached predictions. No model
  or protocol change.

**Known issues**
- Three seeds; small unseen-design subset; RevolveEnd intervals are wide.
- D vs E cannot be distinguished on the test set. The selection margin on validation was
  about one SD.
- The main remaining errors are ExtrudeSide↔CutSide and side↔end. Whole-part flips of
  extrude to cut occur; see `42230_8c0bec04_1`.
- The Stage 06 alignment disclosure applies to all test results.

**Next task**
- Stage 11: interactive 3D viewer. It should use `results/evaluation/deployment_manifest.json`
  (checkpoint hash, schema, normalisation, class mapping, pipeline).

---

## Stage 11: Interactive 3D CAD feature-recognition viewer
**Status:** Complete (2026-12-13). No model was retrained and no Stage 10 result changed.
Details in `docs/viewer.md`.

**Files implemented**
- Inference (`src/cad_gnn/inference/`):
  - `manifest.py`: validates the manifest, checkpoint hash and metadata, schema and
    normalisation hash.
  - `cad_processing.py`: STEP → topology → features → tessellation as a picklable payload,
    with actionable file errors.
  - `predictor.py`: `FeatureRecognizer` (loaded once, `inference_mode`, CPU default) and
    face details.
  - `pipeline.py`: `infer_step` / `run_predictions` with stage timings.
  - `ood.py`: training reference and warnings.
  - `examples.py`: validation-only catalog, archive extraction, verified ground truth with
    an explicit correspondence check (read-only sqlite).
  - `report.py`: CSV and JSON reports.
- Visualisation: `src/cad_gnn/visualization/{cad_mesh, camera, operation_colours}.py`.
- Viewer (`src/cad_gnn/viewer/`):
  - `scene.py`: Qt-independent `CadScene` (modes, filters, picking, graph, camera; the
    Stage 12 API);
  - `main_window.py`, `widgets.py`, `workers.py` (isolated CAD process with a parent
    watchdog, inference thread pool, stale-result guard), `theme.py`, `app.py`.
- Scripts and launcher:
  - `scripts/launch_viewer.py` (`--step/--example/--device/--size`);
  - `scripts/select_viewer_examples.py`, `capture_viewer_screenshots.py`,
    `benchmark_viewer.py`;
  - `launch_viewer.bat`.
- Data, outputs and configuration:
  - `assets/examples/{viewer_examples, training_reference}.json`;
  - `assets/screenshots/viewer_*.png` (8);
  - `results/viewer/viewer_benchmark.json`;
  - `docs/viewer.md`;
  - dependencies: `PySide6-Essentials==6.12.1`, `pyvistaqt==0.14.1` (also in
    `requirements.txt`, `pyproject.toml` and the environment check).
- Tests: `tests/test_viewer.py` (15).

**Validation**
- **Environment:** `check_environment.py` passes 11/11 checks. torch 2.14.1+cu126, VTK
  9.6.2, PyVista 0.49.3 and OCP 7.9.3 are unchanged.
- **Examples (validation only):** all 7 were reproduced from STEP files with identical
  accuracy to the stored bundles.
- **Warm CPU timings:**
  - model forward 1.0–1.7 ms;
  - inference total 17 ms (6 faces) to 655 ms (155 faces);
  - rendering preparation 7–95 ms;
  - mode switch 3–9 ms.

  CUDA's forward pass is slower (2.1–3.2 ms).
- **Desktop session:**
  - the real application was launched; screenshots were captured at 1920×1080 and layout
    checked at 1366×768;
  - `launch_viewer.bat` opened the window; closing it ended the app and its worker.
- **Not done:** no manual human interaction test.

**Important technical decisions**
- **One combined mesh** with `cad_face_id` cell data. Mode changes only recolour, so there
  is no re-tessellation and the camera is kept. CAD edges are a separate actor; seams are
  hidden.
- **Ground truth** only after the re-extracted features equal the stored labelled bundle.
- **CPU inference** by default, matching the Stage 10 latency measurements.
- **The specification palette is used as given.** The validator flags red/orange
  (CutSide/CutEnd), so colour is always paired with text.

**Known issues**
- Softmax scores are uncalibrated. The out-of-distribution checks are heuristics.
- Parts with thousands of faces have not been benchmarked; the graph view gets cluttered
  on large parts.
- Examples need the local dataset archive.

**Next task**
- Stage 12: text queries over the `CadScene` API (`filter_by_classes`,
  `highlight_faces`, `select_face`, `get_prediction_summary`, …) and the mounting-bracket
  inference.

---

## Stage 12: Natural-language CAD queries and the custom mounting bracket
**Status:** Complete (2026-12-13). No model was retrained, no evaluation result changed,
the test split was not opened and no dataset was regenerated. Details are in
`docs/natural_language_queries.md` and `docs/mounting_bracket.md`.

**Files implemented**
- Queries (`src/cad_gnn/queries/`): `parser.py`, `vocabulary.py`, `model.py`, `facts.py`,
  `executor.py`, `engine.py`. This is a deterministic rule-based parser: no language
  model, network access, `eval` or `exec`.
- Viewer:
  - `viewer/query_bar.py`: command bar with history, chips, help and a count badge;
  - `viewer/demo_sequence.py`: frame-by-frame `DemoPlayer`;
  - `scene.py`: `filter_faces` and `reset_all`;
  - `main_window.py`: query integration, `WindowController`, the bracket example
    (Ctrl+B) and the compact query bar in presentation mode;
  - `widgets.py`: bracket button on the empty screen.
- Inference: `examples.py` adds built-in examples (the bracket), which need no dataset and
  never attach ground truth.
- CAD: `src/cad_gnn/cad/bracket.py`:
  - parametric `BracketParams` with interference checks;
  - fillet and chamfer edge selection by geometric predicates;
  - operation log, validation, STEP/BREP export and round trip;
  - heuristic intent groups.
- Scripts:
  - `scripts/create_mounting_bracket.py`;
  - `bracket_inference.py`;
  - `bracket_query_demo.py`;
  - `capture_bracket_screenshots.py`;
  - `launch_bracket_demo.bat`.
- Outputs:
  - `assets/cad_models/mounting_bracket.{step,brep}`, `_parameters.json`,
    `_operations.json`;
  - `results/bracket/{predictions.csv, predictions.json, inference_summary.json,
    query_demo_results.json, screenshot_responses.json}`;
  - `assets/screenshots/bracket_*.png` (9);
  - `assets/animations/demo_sequence.json`.
- Configuration: `configs/config.yaml` gains `queries.low_score: 0.60` and
  `high_score: 0.90`. `.gitignore` whitelists the bracket STEP and `results/bracket/`.
- Tests: `tests/test_queries.py` (110) and `tests/test_bracket.py` (10).

**Validation**
- **Bracket geometry:**
  - 1 solid; BRepCheck and `BRepAlgoAPI_Check` (validity and self-interference) both
    valid;
  - bounding box exactly 120 × 80 × 80 mm; 145,751.5 mm³; 61 faces;
  - holes, opening and pocket found by geometry;
  - all 18 operations succeeded.
- **STEP round trip:** relative volume difference 4.8e-10, area 2.4e-9; 61 faces; units mm.
- **Inference** (frozen model D, seed 42, CPU, normal external path):
  - 145 shared and 290 directed edges;
  - ExtrudeSide 6, ExtrudeEnd 3, CutSide 17, CutEnd 5, Fillet 13, Chamfer 17,
    Revolve 0;
  - top score mean 0.788, minimum 0.387; 17 faces below 0.60;
  - total 211 ms, of which the forward pass is 1.5 ms (median of 5 warm runs);
  - deterministic across runs.
- **Qualitative comparison:**
  - chamfers, edge fillets and hole walls agree with the construction intent;
  - pocket corner fillets are predicted CutSide, and gusset side faces CutEnd;
  - the stock faces are the least confident.

  No accuracy is reported, because face-level provenance was not established.
- **Queries:** 43 demo queries are recorded (37 answered, 6 rejected or refused as
  intended).
- **Tests:** full `pytest` gives 338 passed; `ruff check .` passes.
- **Real application:**
  - the screenshots were captured from the running window at 1920×1080, with queries typed
    into the command bar, and visually inspected;
  - 1366×768 and presentation mode were checked;
  - `launch_bracket_demo.bat` opened the window with predictions, and closing it ended the
    app and its worker;
  - the app test loads the bracket with the dataset archive made unavailable.
- **Not done:** no manual human interaction test.

**Important technical decisions**
- **Combination semantics:** AND across kinds of condition and OR within one kind.
  Negation, OR across kinds, duplicate thresholds and areas without units are rejected
  instead of guessed.
- **Geometric queries** use measured attributes (surface one-hot, `area_mm2`, adjacency),
  never the normalised model inputs. Masked areas are excluded and reported.
- **Counts** are face counts and say so; "how many holes" reports cut faces with an
  explicit note that it is not a hole count.
- **Filtering** is a reversible visibility mask (ghosted faces). Clear, "show everything"
  and "reset everything" restore the component.
- **Ground truth and error modes** stay disabled for the bracket. Intent groups are
  heuristic and used only qualitatively.

**Known issues**
- The parser understands only the documented patterns, in English.
- "Hide" acts on the current view.
- Bracket predictions for stock and gusset faces have low scores, and their operation is
  ambiguous for a part built from primitives and Booleans.

**Next task**
- Stage 13: testing and GitHub documentation.

## Stage 13: Portfolio, documentation, reproducibility and release preparation
**Status:** Complete (2026-12-13). The release itself is still pending: no model was
retrained, no dataset regenerated, no result changed and the test split was not opened.
Nothing was committed, pushed or published.

**Files implemented**
- `README.md`: rewritten as a technical portfolio. It uses verified numbers only, bracket
  imagery and aggregate plots only, and no CI or licence badge.
- `assets/readme/`:
  - `project_banner.png` (2400×900), rendered off-screen from the real pipeline and viewer
    scene;
  - `pipeline`, `model_architecture` and `training_pipeline` (`.svg` and `.png`,
    byte-identical on rerun);
  - `gallery/`: 9 resized copies; the originals are unchanged.
- Scripts:
  - `make_readme_banner.py`, `make_readme_diagrams.py`, `make_readme_gallery.py`;
  - `package_demo.py`, which writes `dist/CAD-GNN-demo.zip`. It checks portability,
    verifies the checkpoint hash and writes a manifest.
- Docs:
  - `docs/index.md`, `quickstart.md`, `system_architecture.md`, `reproducibility.md`;
  - `model_card.md`, `dataset_card.md`, `limitations.md`, `troubleshooting.md`;
  - `licensing_and_attribution.md`, `release_checklist.md` (with the public inventory);
  - `CHANGELOG.md`.
- Requirement files:
  - `requirements-runtime.txt`, `requirements-dev.txt`, `requirements-animation.txt`
    (placeholder);
  - `requirements-lock.txt` gains the missing GUI pins (PySide6-Essentials, shiboken6,
    pyvistaqt, QtPy).
- Tests:
  - `tests/conftest.py` applies the `dataset`, `model` and `display` markers, which are
    registered in `pyproject.toml`;
  - tests skip with a reason when a resource is missing;
  - `CAD_GNN_NO_DISPLAY=1` disables rendering tests.
- CI: `.github/workflows/ci.yml` (Windows, Python 3.11, CPU torch, Ruff, CI test selection).
  It is **not activated**.
- Fixes:
  - `--help` guards were added to 7 scripts without argument parsing;
  - `bracket_query_demo.py` no longer crashes on cp1252 or redirected output;
  - `docs/environment.md` no longer contains a machine path or global Git configuration
    advice.

**Validation**
- `pytest`: 338 passed. CI selection
  (`-m "not dataset and not model and not display and not gpu"`): 297 passed,
  41 deselected.
- `ruff check .` passes, and `scripts/check_environment.py` passes all 11 checks.
- Relative links: 117 links in README, CHANGELOG, PROGRESS and docs, with 0 problems
  (including anchors).
- **Fresh-clone simulation.** Only the 352 publishable files (no data, checkpoints or venv)
  were copied to a temp directory. The CI selection gave 296 passed and 1 expected failure:
  the venv-location check, because the interpreter was outside the copy. CI creates
  `.venv` in the checkout.
- **Demo package:** `dist/CAD-GNN-demo.zip`, 106 files, 0.70 MB, a source package that is
  not an executable. It was extracted to a temp directory, and a new CPU-only venv
  (1.6 GB) was installed from `requirements-runtime.txt`. Results:
  - `cad_gnn` was imported from the copy, and there was no `data/` folder;
  - bracket inference matched all 61 stored predictions, with a score difference of 0.0;
  - the query demo gave 37 answered and 6 rejected queries, as in the project, and the
    demo sequence gave 11 steps and 765 frames with 0 failures;
  - the GUI smoke test (`MainWindow`, bracket) passed;
  - a Python audit hook recorded 0 accesses to the original project path.
- **Viewer smoke test in the project:** bracket, 61 faces, expected class counts, 2.3 s.
- **Visual inspection:** the banner, three diagrams and gallery were inspected. Overflowing
  text and a connector gap in the diagrams were fixed. Palette quantisation was rejected
  because it shifted the legend colours.
- **Hygiene:**
  - there are no commits, so no file is tracked against an ignore rule;
  - no secrets and no e-mail addresses were found;
  - absolute paths remain only in experiment records, listed in the release checklist.

**Side effect disclosed.** Before the `--help` guards existed, running `--help` on 7
scripts executed them. Effects:
- The following were regenerated deterministically:
  - `results/plots/{environment_check_pyvista, ground_truth_cad,
    label_alignment_comparison, split_distribution, class_balance_by_split,
    gine_prediction_comparison}.png`;
  - `results/metrics/alignment_plot_examples.json`;
  - `results/gine/prediction_comparison_examples.json`;
  - the bracket files in `assets/cad_models/`. The STEP file changed only in its timestamp
    and the build log only in its timing.
- No metric or result changed. Re-running inference on the regenerated bracket gave
  61 identical predictions.

**Important technical decisions**
- Public imagery uses the original bracket only. Dataset renders are left to the owner's
  decision.
- The demo package is local only. Weights derived from a non-commercial dataset are not
  assumed to be redistributable.
- No code licence was assigned. `pyproject.toml` declares MIT, but there is no LICENSE
  file, and this inconsistency is flagged for the owner.

**Known issues and owner decisions**
- Owner decisions:
  - code licence;
  - publication of the weights;
  - dataset-derived images and part-id lists;
  - redacting the local paths in experiment records;
  - activating CI;
  - bracket licence.
- CI has never run on GitHub. The `.bat` launchers in the package and other operating
  systems were not tested.

**Next task**
- Stage 14 (done below).

## Stage 14: Technical animation and LinkedIn demonstration
**Status:** Complete (2026-12-13). The video was rendered, decoded in full and inspected.
No model was retrained, no result changed, the test split was not reopened and nothing
was committed, pushed or published.

**Approach**
- No Manim and no new Python packages. The frames are rendered off-screen with PyVista/VTK
  (depth peeling, SSAA), overlaid with Pillow and streamed into FFmpeg. FFmpeg 9.0.1 was
  already on PATH (winget); nothing global was modified.
- Every fact comes from real data. `cad_gnn.animation.data` runs the pipeline once on the
  bracket and caches the result in `data/cache/animation/`:
  - B-Rep, graph and deployed FaceGINE predictions;
  - hidden states via forward hooks;
  - the real query engine;
  - Stage 10 metrics.

  `verify()` fails on any mismatch.

**Files implemented**
- `src/cad_gnn/animation/`: `timeline`, `data`, `camera`, `cad_scene`, `graph_scene`,
  `renderer`, `overlays`, `message_passing`, `query_scene`, `results_scene`, `director`,
  `extras`, `video_encoder`.
- `scripts/render_animation.py`. Flags: `--preview --final --scene --start-frame
  --end-frame --resume --fps --resolution --output --frames-only --skip-extras
  --extras-only --rebuild-data`. Scenes are rendered as separate segments, so a render
  resumes per scene.
- `src/cad_gnn/viewer/scene.py`: the face anchor computation is exposed as
  `face_anchor_points`. Viewer behaviour is unchanged.
- Outputs in `assets/animations/`:
  - `CAD-GNN-LinkedIn.mp4`;
  - `CAD-GNN-teaser.mp4`;
  - `CAD-GNN-demo.gif`;
  - `CAD-GNN-thumbnail.png`;
  - `CAD-GNN-contact-sheet.png`;
  - `final_timeline.json`.
- Docs and configuration:
  - `docs/animation.md`;
  - `requirements-animation.txt` (no extra packages; external FFmpeg);
  - README section, GIF and thumbnail;
  - `docs/index.md` link;
  - a `.gitignore` exception for the GIF only (the MP4 files stay local).
- `tests/test_animation.py`: 18 tests (timeline, scene boundaries, easing, camera spline,
  typing, data facts, results provenance, graph mapping, message-passing neighbourhoods).
  The data tests use the `model` marker.

**Validation**
- Main video (ffprobe):
  - H.264 High, yuv420p, 1920×1080;
  - 30/1 fps CFR, 1,800 frames, 60.000 s;
  - 14.5 MB, no audio stream, faststart (`moov` before `mdat`).
- Full decode of the main video: 1,800 frames; 0 black frames; 0 frozen runs (≥ 45
  frames); mean luma 18.7–41.0.
- Teaser: 450 frames, 15.0 s, 1080p30, 3.4 MB.
- GIF:
  - 210 frames, 960×540, 15 fps, 14.0 s, loop=0 (infinite), 5.2 MB;
  - the first and last frames match when decoded by FFmpeg.
- Render time:
  - video 259 s (the message-passing scene was slowest, 60 s);
  - all outputs about 5 min;
  - the 960×540 preview took 90 s.
- QC:
  - preview contact sheets were inspected, and the following were fixed: framing overlaps
    in scenes 4, 5, 8 and 9, missing glyphs (ℝ/∈), a caption cross-fade collision in scene
    3, and the thumbnail title overlap and clipping;
  - final frames were read back from the encoded MP4 and inspected.
- `pytest`: 356 passed. `ruff check .`: clean.

**Decisions**
- The relative Macro-F1 improvement is computed from the unrounded cached means:
  0.734915 / 0.510571 − 1 = **43.9 %**. The 43.8 % in the brief follows only from the
  rounded values.
- The message-passing focus is face 7, a visible R3 fillet predicted Fillet. Its
  receptive field grows 5 → 44 → 60 of 61 faces. Pulses follow real edges; the timing is
  illustrative and labelled as such (GINEConv sums messages; it is not attention).
- The face segmentation uses neutral steel/cyan tones, never class colours. Predicted
  colours use the fixed project palette from real predictions.
- The bracket carries no accuracy claim (it has no verified labels).

**Known issues**
- The MP4 files are local only (ignored by Git, not hosted).
- VTK must have OpenGL: rendering needs a desktop session or an off-screen-capable driver.
- Segoe UI is assumed for typography; other systems fall back to DejaVu, which changes
  the text widths.

**Next task**
- None. All 14 stages are complete. Release steps (licence, weights publication, CI) remain
  owner decisions; see `docs/release_checklist.md`.

## Public release preparation (after Stage 14)
**Status:** Prepared locally (2026-12-21). **Not pushed**: publication awaits the owner's
approval. No model was retrained and no metric changed.

- Licence: MIT for original source code (`LICENSE`, scope stated);
  `THIRD_PARTY_NOTICES.md`; `CITATION.cff`.
- Publication exclusions in `.gitignore`. Weights, the dataset and derived stores were
  already excluded. Newly excluded: renders of dataset parts, bulk part-identifier lists,
  `AGENTS.md`, `PROJECT_SPEC.md`, `.vscode/`, `.venv-docs/` and `site/`.
- Absolute paths were redacted from 5 result JSON files and `PROGRESS.md`; the writers now
  record project-relative paths.
- Documentation website: MkDocs Material, built locally with `mkdocs build --strict`
  (separate `.venv-docs`), with a GitHub Pages workflow.
- README rewritten; social preview image created.

**Next task**
- Owner approval, then the commit and push commands listed in the release report. Enable
  Pages (Source: GitHub Actions) and upload the social preview.
