# Model card: FaceGINE (edge-aware GINEConv, experiment D, seed 42)

| | |
|---|---|
| Model | `FaceGINE`, edge-aware GINEConv node classifier (`src/cad_gnn/models/gine.py`) |
| Deployed checkpoint | `checkpoints/gine/best.pt`, SHA-256 `fc84634ce59304baa41880579df73ccecc9bf022d0b0315ee45c7a5b01a9577d`, best epoch 32 |
| Deployment manifest | `results/evaluation/deployment_manifest.json` (architecture, feature names, class mapping, normalisation hash) |
| Frozen evaluation plan | SHA-256 `1117e2a8212873ac345823ff9e670822d9af0df0799b9f672be6625d3826b202` |
| Training data | Fusion 360 Gallery Segmentation Dataset s2.0.1, frozen train split (27,085 parts) |
| Author | Yugendheran Kumaran Thirumurugan |
| Status | Research prototype. Not validated for production, safety-critical or commercial use. |

## Intended use

- Research and demonstration of per-face **modelling-operation recognition** on B-Rep solids
  read from STEP files.
- The model labels each B-Rep face with one of eight operation classes, using the final
  geometry only.
- It suits interactive exploration (the viewer), qualitative analysis of parts similar to
  the training distribution, and benchmarking against the documented baselines.

**Out of scope:**
- Reconstructing a full CAD feature history or parametric model.
- Manufacturing, tolerance or cost decisions.
- Any use where a wrong label has safety, legal or financial consequences.
- Commercial use. The training data is licensed for non-commercial research only; see
  [licensing_and_attribution.md](licensing_and_attribution.md).

## Architecture

![Model architecture](../assets/readme/model_architecture.png)

| Part | Definition |
|---|---|
| Input | node features `x` [N faces, 23]; edge index [2, E]; edge attributes [E, 21] |
| Encoder | Linear 23 → 64, ReLU |
| Block × 3 | `h' = Dropout(ReLU(LayerNorm(h + GINEConv(h, edge_index, e))))`, with dropout p = 0.2. GINEConv uses an MLP of Linear 64→64, ReLU, Linear 64→64, a learned ε, and a Linear 21→64 edge projection. Each block has its own weights. |
| Head | Linear 64 → 64, ReLU, Dropout 0.2, Linear 64 → 8 |
| Output | per-face logits [N, 8]; argmax = predicted class; softmax = uncalibrated score |
| Parameters | 35,787 (all trainable) |

The graph has one node per B-Rep face and two directed edges per shared CAD edge.
Parallel edges and isolated faces are kept. No graph pooling is used.

## Inputs and outputs

- **Node features (23):** an 11-way surface-type one-hot (plane, cylinder, cone, sphere,
  torus, Bézier, B-spline, revolution, extrusion, offset, other) plus:
  - area fraction and area / diagonal²;
  - scaled min and max curvature, with a validity flag;
  - centroid (x, y, z);
  - normal (x, y, z), with a validity flag.
- **Edge features (21):** a 9-way curve-type one-hot plus:
  - sin and cos of the dihedral angle;
  - convexity one-hot (convex, concave, smooth, unknown);
  - tangent flag, angle variation and dihedral validity flag;
  - length / diagonal, closed-loop flag and log parallel-edge count.

  The full schema (v1.1.0, fingerprint `cb94412066442fdc`) is in
  [feature_schema.md](feature_schema.md).
- **Normalisation:** z-scores fitted on the training split only
  (`results/metrics/normalization_statistics.json`, version 1.0). One-hot columns, flags,
  normals, sin/cos and centroids are not rescaled.
- **Classes**, in output order:

  | ID | Class |
  |---|---|
  | 0 | ExtrudeSide |
  | 1 | ExtrudeEnd |
  | 2 | CutSide |
  | 3 | CutEnd |
  | 4 | Fillet |
  | 5 | Chamfer |
  | 6 | RevolveSide |
  | 7 | RevolveEnd |
- **Units:** every model input is dimensionless: one-hot, flag, unit vector, `log1p`
  count, or a value scaled by the part's bounding-box diagonal `L`. Uniformly rescaling a
  part therefore leaves the inputs unchanged, up to numerical tolerance.

## Training

- **Optimiser:** AdamW (lr 1e-3, weight decay 1e-4), with ReduceLROnPlateau on validation
  macro-F1.
- **Schedule:** at most 100 epochs, early-stopping patience 15, 256 graphs per batch,
  float32.
- **Loss:** class-weighted cross-entropy, with inverse-square-root weights fitted on train.
- **Seeds:** 42, 123 and 2026, fixed in advance. Seed 42 is deployed.
- **Selection:** highest mean validation macro-F1 across six architectures. Ties would go to
  fewer parameters. The test split was never loaded during training or selection.
- **Hardware:** GTX 1650 (4 GB). One training run takes about 1 minute, with a peak of about
  0.36 GB of GPU memory.

## Performance

All values are the mean ± sample SD over three seeds. Seed variability is not
test-sampling uncertainty; bootstrap intervals are in
[final_evaluation.md](final_evaluation.md).

| Split | Parts | Faces | Accuracy | Macro-F1 | Weighted F1 |
|---|---:|---:|---:|---:|---:|
| Validation (selection) | 3,008 | 44,317 | 0.818 ± 0.005 | 0.742 ± 0.010 | 0.819 ± 0.005 |
| Official test | 5,327 | 76,188 | 0.816 ± 0.004 | 0.735 ± 0.002 | 0.817 ± 0.004 |
| Unseen-design test subset | 596 | 11,165 | 0.780 ± 0.013 | 0.719 ± 0.022 | 0.782 ± 0.012 |
| Duplicate-free test subset | 5,034 | 74,870 | 0.815 ± 0.004 | 0.734 ± 0.002 | 0.816 ± 0.004 |
| Strict-quality test subset | 5,219 | 73,100 | 0.816 ± 0.005 | 0.736 ± 0.002 | 0.817 ± 0.004 |

The deployed seed-42 checkpoint alone scores accuracy 0.821 and macro-F1 0.734 on the
official test split.

Per-class F1 on the official test split (mean ± SD, 3 seeds):

| Class | Test faces | F1 |
|---|---:|---:|
| ExtrudeSide | 39,187 | 0.856 ± 0.005 |
| ExtrudeEnd | 12,128 | 0.812 ± 0.003 |
| CutSide | 9,721 | 0.685 ± 0.010 |
| CutEnd | 1,878 | 0.663 ± 0.009 |
| Fillet | 6,897 | 0.867 ± 0.003 |
| Chamfer | 2,110 | 0.842 ± 0.003 |
| RevolveSide | 4,198 | 0.752 ± 0.005 |
| RevolveEnd | 69 | 0.403 ± 0.022 |

**Baseline.** The face-only MLP (experiment A) reaches official-test macro-F1
0.511 ± 0.005. On unseen designs it reaches 0.483 ± 0.003.

## Known failure modes

- **Extrude vs cut.** Side and end faces of extrusions and cuts can be locally identical;
  the distinction depends on modelling intent. CutSide and CutEnd remain the weakest
  common classes.
- **RevolveEnd** is very rare: 320 training faces and 69 test faces. Its F1 is low and
  unstable.
- **Complex parts.** Macro-F1 is 0.71–0.74 for parts with up to 80 faces. It falls to
  0.615 ± 0.020 for the 63 official-test parts with 81 or more faces; see
  [final_evaluation.md](final_evaluation.md).
- **Orientation.** Centroid and normal features rotate with the part, and the length scale
  `L` (bounding-box diagonal) changes under rotation. Predictions are therefore not
  guaranteed to be rotation-invariant.
- **Ambiguous geometry.** The final geometry does not uniquely determine the modelling
  history. A chamfer-like plane may have been extruded, and a hole may have been revolved.
- **Out-of-distribution input:**
  - multi-body assemblies;
  - meshes converted to STEP;
  - very large parts;
  - unusual surface types.

  The viewer warns when a part's statistics fall outside the training reference
  (`assets/examples/training_reference.json`). The warning is a heuristic, not a
  guarantee.

## Calibration and confidence

- Scores are **softmax outputs and are not calibrated**. No calibration was fitted or
  measured.
- A score of 0.9 does not mean a 90 % chance of being correct.
- The viewer's confidence map and the "below X % confidence" queries rank faces by score
  only.

## Generalisation limits

- **Design overlap.** 88 % of official test parts share a source design with a
  training-pool part, so official-test scores may be optimistic.
- **Unseen designs.** The 596-part unseen-design subset is the stricter estimate. It is
  small, and its seed SD (0.022) is larger.
- **One data source.** The model was trained on one dataset of Fusion 360 user designs.
  It was not evaluated on other CAD systems, industrial part libraries or modelling
  conventions.
- **Custom bracket.** The demonstration bracket has no verified face labels, so no accuracy
  is reported for it.

## Deployment requirements

- **Software:** Python 3.11 with the pinned runtime dependencies in
  `requirements-runtime.txt`. CPU inference is sufficient.
- **Latency** (warm CPU, measured on the development machine; varies with hardware and part):
  - model forward pass: about 1–2 ms;
  - STEP to prediction: 17–655 ms on the curated examples and 211 ms on the 61-face
    bracket.

  Feature extraction dominates.
- **Integrity check:** the checkpoint hash is verified against the deployment manifest at
  load time.
