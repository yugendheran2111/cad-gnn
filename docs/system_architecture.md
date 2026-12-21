# System architecture

CAD-GNN has two paths that share one feature and graph code base:

- an **offline research path** (download → alignment → features → splits → training →
  evaluation), which needs the Autodesk dataset;
- an **inference path** (STEP → prediction → viewer), which needs only the code, the
  deployed checkpoint and two small frozen JSON files.

![Inference pipeline](../assets/readme/pipeline.png)

## Inference path (dataset-independent)

| Step | Module | What happens |
|---|---|---|
| 1. Read STEP | `cad.step_reader`, `cad.step_io` | OCP `STEPControl_Reader`; the solid is checked; length units are converted to millimetres |
| 2. Topology | `cad.topology` | faces, edges and vertices in a canonical, deterministic order. Shared non-seam edges become face-adjacency pairs; parallel edges and isolated faces are kept. |
| 3. Features | `features.extract`, `features.schema` | 23 face and 21 edge model features, plus diagnostics and validity masks (schema v1.1.0) |
| 4. Graph | `graph.build`, `graph.presets` | PyG `Data`: one node per face, two directed edges per shared CAD edge; preset `face_only_edge_aware` |
| 5. Normalise | `datasets.normalization` | z-scores from `results/metrics/normalization_statistics.json`, fitted on train only; verified by hash in the manifest |
| 6. Predict | `inference.predictor`, `models.gine` | `FeatureRecognizer` loads `checkpoints/gine/best.pt`, checks its SHA-256 against `results/evaluation/deployment_manifest.json`, and returns logits, softmax scores and top-3 classes |
| 7. Checks | `inference.ood` | out-of-distribution warnings against `assets/examples/training_reference.json` (aggregate training statistics) |
| 8. Report | `inference.report`, `inference.pipeline` | `PartResult` with timings; CSV/JSON export |
| 9. Display | `viewer.*` | PySide6 + PyVista desktop application; CAD work runs in a separate worker process |
| 10. Queries | `queries.*` | deterministic rule-based parser and executor over predictions and measured geometry |

The functions `inference.cad_processing.process_step` and
`inference.pipeline.run_predictions` form a single code path. The viewer, the command-line
scripts (`bracket_inference.py`) and the built-in bracket example all use it.

## Research path (needs the dataset)

![Training pipeline](../assets/readme/training_pipeline.png)

| Stage | Modules | Script |
|---|---|---|
| 02 Download and inspect | `datasets.fusion_gallery` | `download_dataset.py`, `inspect_dataset.py` |
| 03 Topology validation | `cad.batch_validation`, `cad.topology_checks` | `validate_topology.py` |
| 04 Feature store | `features.batch`, `features.store` (SQLite) | `extract_features.py` |
| 05 Graphs | `graph.dataset`, `graph.validate` | `build_graphs.py`, `plot_graphs.py` |
| 06 Label alignment | `alignment.*` | `align_labels.py`, `calibrate_alignment.py` |
| 07 Filtering, splits, normalisation | `datasets.quality`, `splitting`, `normalization`, `class_weights`, `training_data` | `prepare_dataset.py` |
| 08 MLP baseline | `models.mlp`, `training.face_data`, `training.loop` | `train_mlp.py` |
| 09 GINE model | `models.gine`, `training.graph_data` | `train_gnn.py` |
| 10 Ablations and final evaluation | `models.gin`, `training.ablation`, `evaluation.plan`, `evaluation.stats` | `run_ablations.py`, `evaluate_final.py` |

## Model

![Model architecture](../assets/readme/model_architecture.png)

The model is described in [model_card.md](model_card.md) and [gine_model.md](gine_model.md).

## Viewer process model

- **GUI process:** a Qt main window with a PyVista (`pyvistaqt`) viewport, a query bar and
  side panels.
- **Worker process:** STEP reading, topology, feature extraction and tessellation run in
  a separate worker process (`ProcessPoolExecutor`, spawned once and reused).
  - A native crash there is reported as an error, and the worker is restarted.
  - Results of superseded requests are dropped.
  - `--no-isolation` runs the work in-process, for debugging only.
- **Inference:** the model is loaded once and runs on a Qt thread pool in the GUI process.
  It uses the CPU by default; `--device cuda` is optional.
- **Scene updates:** all scene and VTK updates happen on the Qt main thread.

## Configuration and paths

- **Configuration:** settings live in `configs/config.yaml`.
- **Paths:** they are project-relative and resolved by `cad_gnn.utils.config.resolve_path`
  from the repository root. A copy of the repository therefore works from any directory,
  as the portable demo package test confirmed (see [reproducibility.md](reproducibility.md)).
- **Inference integrity:** the checkpoint, normalisation file and feature schema are tied
  together by hashes in the deployment manifest. A mismatch stops loading instead of
  producing silently wrong predictions.

## Package layout

| Package | Responsibility |
|---|---|
| `cad_gnn.cad` | STEP I/O, topology, validation, the parametric bracket |
| `cad_gnn.features` | feature schema, extraction, bundles, SQLite store |
| `cad_gnn.graph` | PyG graph construction, presets, dataset, validation |
| `cad_gnn.alignment` | verified label correspondence (Stage 06) |
| `cad_gnn.datasets` | dataset access, quality policy, splits, normalisation, class weights, loaders |
| `cad_gnn.models` | `FaceMLP`, `FaceGIN`, `FaceGINE` |
| `cad_gnn.training` | training loop, metrics, checkpoints, ablation runner, reports |
| `cad_gnn.evaluation` | frozen evaluation plan and statistics (bootstrap) |
| `cad_gnn.inference` | external-file inference, manifest, OOD checks, reports, built-in examples |
| `cad_gnn.queries` | rule-based natural-language query engine |
| `cad_gnn.viewer` | desktop application |
| `cad_gnn.visualization` | colours, cameras, plots |
| `cad_gnn.utils` | configuration, environment checks |
