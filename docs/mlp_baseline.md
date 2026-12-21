# Stage 08: Face-only MLP baseline

**All performance numbers in this document are validation results.** The official test split
was never loaded:
- `allow_test` stayed False throughout;
- a runtime guard in `scripts/train_mlp.py` refuses and counts test-split requests, and it
  recorded 0;
- no test evaluation or tuning took place.

Sources:
- `results/mlp/training_summary.json` and `results/mlp/validation_metrics.json`;
- per-epoch history in `results/mlp/training_history.csv`.

## 1. Model

`cad_gnn.models.mlp.FaceMLP` classifies each face independently.

- **Inputs:** `forward(x)` takes only the `[num_faces, 23]` feature matrix of the
  `face_only` preset:
  - surface-type one-hot (11);
  - `area_fraction`, `area_over_diag2`, the two scaled curvatures and `curvature_valid`;
  - centroid (3), normal (3) and `normal_valid`.
- **Never used:** topology counts (neighbour counts), `edge_index`, `edge_attr`, pooling,
  part ids, Fusion ids and labels. `MLPConfig.for_preset` refuses any preset that contains
  topology groups.
- **Architecture:**
  - Linear(23→128), ReLU, Dropout 0.2;
  - Linear(128→128), ReLU, Dropout 0.2;
  - Linear(128→64), ReLU, Dropout 0.2;
  - Linear(64→8), returning raw logits.
- **Size:** 28,360 trainable parameters.
- **Derived values:** the input width comes from the schema and preset, and the 8 classes
  come from `segment_names.json`, in official class-id order.

## 2. Data

- **Source:** frozen Stage 07 splits via `build_loaders(DataSettings.from_config(),
  preset="face_only")`, which returns train and validation only. The features use the
  train-fitted v1.0 normalisation.
- **Flattening:** faces are flattened into tensors in manifest order:
  - train: 27,085 parts, 398,964 faces;
  - validation: 3,008 parts, 44,317 faces.
  Each face keeps `part_index` and `face_id` as metadata.
- **Cache:** the flattened tensors are cached in `data/processed/flat/`, keyed by the split
  ids, the preset and the normaliser fingerprint. Building the cache took 141 s for train
  and 15 s for validation.
- **Verification:**
  - 1,000 seeded parts per split were re-loaded from a fresh lazy dataset and are
    bit-identical (features, labels and face ids);
  - class counts equal `split_class_distribution.csv`;
  - membership equals the manifests.

## 3. Training setup

| Setting | Value |
|---|---|
| Optimiser | AdamW, lr 1e-3, weight decay 1e-4 |
| Loss | `CrossEntropyLoss` with Stage 07 training-only inverse-sqrt class weights, applied in class-id order (order checked against the weight file) |
| Scheduler | ReduceLROnPlateau on validation macro-F1: mode max, factor 0.5, patience 5, min_lr 1e-6 |
| Early stopping and selection | Validation macro-F1, patience 15, min_delta 1e-4 |
| Maximum epochs | 100 |
| Seed | 42 |
| Device | GTX 1650 (CUDA) |
| Precision | float32 |
| Workers | 0 |
| Batch size | **4,096 faces** (see benchmark) |

**Loss aggregation.** Epoch losses are computed over the whole split:
Σ w·CE over all faces divided by Σ w. This matches `CrossEntropyLoss(weight)` regardless of
batch boundaries.

**Metrics** come from one confusion matrix accumulated over every face of the split, not
from averaging batches.

**Training metrics** are computed in a separate pass with the model in eval mode, i.e. with
dropout off. The optimised loss, measured with dropout on, is logged as `train_loss`.

**Batch-size benchmark.** Three epochs per size; steady-state throughput is the median of
epochs 2 and 3.

| Batch | Steps per epoch | Faces/s | GPU peak (MB) |
|---:|---:|---:|---:|
| 1,024 | 390 | 286,188 | 110.7 |
| 2,048 | 195 | 595,645 | 110.7 |
| 4,096 | 98 | 1,138,599 | 110.7 |

The selection rule was fixed in code before the benchmark ran: keep the 2,048 default unless
it is more than 25 % slower than the fastest. 2,048 reached 52 % of the throughput of
4,096, so 4,096 was used.

Memory was identical for all three sizes because the whole training set is resident on the
GPU (about 37 MB of features).

## 4. Sanity checks (all passed)

- **Inputs and labels:**
  - the input width (23) matches the preset;
  - class ids lie in 0–7;
  - the weight file's class order and training counts match the data.
- **Forward and backward:** logits and gradients are finite, and AdamW updated every
  parameter.
- **Dropout and checkpoints:**
  - train mode is stochastic; eval mode is deterministic, so dropout is off;
  - a checkpoint round trip gives identical logits.
- **Overfitting diagnostic** with dropout set to 0, on the first 64 training parts by sorted
  id (1,029 faces, 1,500 full-batch AdamW steps at lr 3e-3):
  - training accuracy 0.986;
  - maximum achievable accuracy 1.000 (no identical feature rows carry conflicting labels).

## 5. Majority-class baseline (validation)

The majority class is ExtrudeSide, determined from **training** labels.

| | Accuracy | Macro-F1 | Weighted F1 |
|---|---:|---:|---:|
| Always ExtrudeSide | 0.5097 | 0.0844 | 0.3441 |

This is a reference point only; it is not the MLP baseline.

## 6. Results (validation)

**Training run.**
- All 100 epochs ran; early stopping did **not** trigger, because the model was still
  improving slowly.
- The learning rate was halved twice (at epochs 74 and 89), ending at 2.5e-4.
- The best checkpoint is **epoch 95**.
- Validation macro-F1 by epoch: 0.4913 at epoch 80 and 0.4946 at epoch 95.

| Best epoch (95) | Training (eval mode) | Validation |
|---|---:|---:|
| Weighted CE loss | 0.894 (0.955 with dropout on) | **0.958** |
| Accuracy | 0.656 | **0.6353** |
| Macro-F1 | 0.519 | **0.4946** |
| Weighted F1 | n/a | **0.6411** |
| Macro precision / macro recall | n/a | 0.4763 / 0.5276 |
| Balanced accuracy | n/a | 0.5276 |

95 % intervals from resampling whole validation parts 1,000 times:
- accuracy 0.618–0.651;
- macro-F1 0.476–0.511.

| Class | Precision | Recall | F1 | F1 95 % interval | Support (faces) |
|---|---:|---:|---:|---|---:|
| ExtrudeSide | 0.765 | 0.628 | 0.689 | 0.672–0.706 | 22,587 |
| ExtrudeEnd | 0.576 | 0.694 | 0.630 | 0.613–0.645 | 7,023 |
| CutSide | 0.440 | 0.512 | 0.474 | 0.424–0.518 | 5,696 |
| CutEnd | 0.184 | 0.353 | 0.242 | 0.186–0.302 | 1,020 |
| Fillet | 0.747 | 0.890 | 0.812 | 0.788–0.835 | 4,406 |
| Chamfer | 0.570 | 0.705 | 0.630 | 0.548–0.704 | 1,300 |
| RevolveSide | 0.529 | 0.439 | 0.480 | 0.446–0.515 | 2,250 |
| RevolveEnd | 0.000 | 0.000 | 0.000 | 0.000–0.000 | 35 |

**RevolveEnd.**
- The model **never predicts** RevolveEnd. With 0 predictions its precision is defined as 0
  (explicit zero-division handling), and its F1 is 0.
- Its 35 validation faces come from only 20 parts:
  - 20 were predicted ExtrudeSide, 12 ExtrudeEnd and 3 CutSide;
  - one part can therefore move its recall by several points.
- Any non-zero RevolveEnd F1 in later models will carry a wide interval, and it should be
  read as indicative only.
- The degenerate 0–0 interval only means that no resample contains a correct prediction.

Figures:
- `results/plots/mlp_{loss,accuracy,macro_f1}_curve.png` (MLP colour: solid line for
  validation, dashed for training; dotted grey for the majority baseline);
- `results/plots/mlp_confusion_matrix{,_normalized}.png`;
- `results/plots/mlp_per_class_f1.png` (fixed class palette, part-bootstrap error bars).

## 7. Most frequent errors (validation)

**Observed.** The "Surface types" column counts faces by the OCC surface-type feature.

| True → predicted | Faces | Share of true class | Parts | Surface types |
|---|---:|---:|---:|---|
| ExtrudeSide → CutSide | 2,933 | 13.0 % | 590 | 1,907 plane, 899 cylinder, 127 B-spline |
| ExtrudeSide → ExtrudeEnd | 2,765 | 12.2 % | 1,157 | all plane |
| CutSide → ExtrudeSide | 1,787 | 31.4 % | 445 | 1,143 plane, 432 cylinder, 212 B-spline |
| ExtrudeEnd → ExtrudeSide | 1,375 | 19.6 % | 657 | 1,369 plane |
| ExtrudeSide → Fillet | 1,037 | 4.6 % | 293 | 989 cylinder, 48 B-spline |
| ExtrudeSide → CutEnd | 771 | 3.4 % | 236 | all plane |

Other observations:
- **Cut classes:** CutEnd recall is 35 %. Its errors are spread over ExtrudeSide (22 %),
  CutSide (19 %) and ExtrudeEnd (18 %).
- **RevolveSide:** 21 % are predicted ExtrudeEnd and 19 % ExtrudeSide.

**Hypotheses** (not tested in this stage):
- **Extrude vs cut.** Both produce the same surface types. Whether material was added or
  removed shows mainly in the convexity of the edges a face shares with its neighbours
  (convex for bosses, concave for pockets). The face-only model has no edge or neighbour
  input.
- **Side vs end on planar faces.** An end cap is perpendicular to the extrusion direction and
  a planar side face is parallel to it. A single face carries no reference to that
  direction; global normals only help in canonically oriented parts.
- **Cylindrical extrude sides vs fillets.** Both can be cylinders with a similar scaled
  curvature. A fillet is defined by tangent (smooth) joins to both neighbours, which is
  again edge information.
- **RevolveEnd.** These are mostly planar caps of partial revolves. They are locally
  indistinguishable from extrude caps, and 320 training faces with weight 4.55 were not
  enough for the model to predict the class at all.

The edge-aware GNN in Stage 09 is the direct test of these hypotheses.

## 8. Cost, checkpoints and reproducibility

- **Time:**
  - 100 epochs took 36.7 s of epoch time (0.37 s per epoch; about 1.2 M faces/s of
    training throughput);
  - the training phase took 40 s of wall time;
  - with cached data, a whole script run takes about 1 minute.
- **GPU memory:** peak allocated 133 MB on the 4 GB GTX 1650.
- **Checkpoints:** `checkpoints/mlp/best.pt` (validation-selected) and
  `checkpoints/mlp/last.pt`. Each contains:
  - model, optimiser, scheduler and early-stopping state;
  - the epoch, best score and history;
  - Python, NumPy, Torch and CUDA RNG states;
  - architecture, class names, schema version and fingerprint, feature names and preset;
  - preprocessing version, normaliser training fingerprint, train and validation manifest
    fingerprints, and the class-weight scheme.
- **Safety:**
  - loading refuses any mismatch in these keys;
  - files are saved atomically.
- **Resume:** the shuffle order is a function of (seed, epoch), and the RNG states are
  restored. A unit test shows that 2 + 2 resumed epochs equal 4 uninterrupted epochs
  bit for bit. A real `--resume` on the finished run reloaded it and reproduced the
  validation metrics exactly. That check also found and fixed a bug in restoring RNG
  states from GPU-mapped checkpoints.
- **Configuration snapshot:** `results/mlp/experiment_config.yaml` (resolved settings and
  command).
- **Commands:**
  - `python scripts/train_mlp.py` runs the full training;
  - `python scripts/train_mlp.py --resume` continues from `last.pt`;
  - `--smoke-test` runs 2 epochs into separate directories.

## 9. Limitations

- Training reached the 100-epoch budget without early stopping. Validation macro-F1 stayed
  between 0.488 and 0.495 over epochs 80–100, so a longer run might gain a little. The
  budget was not changed after seeing validation results.
- The batch size was chosen by throughput, not by validation score. In the 3-epoch
  benchmark, larger batches had slightly lower early macro-F1; this was not tuned.
- All figures are from a single seed. Part-bootstrap intervals cover validation sampling,
  not variation between training seeds.
