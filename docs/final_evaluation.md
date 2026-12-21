# Stage 10: Final held-out test evaluation

The test split was opened once, through `scripts/evaluate_final.py --allow-test`. That
happened only after all 18 ablation runs were complete and the evaluation plan had been
frozen. Nothing was tuned, retrained or re-selected after the test results were viewed.
Afterwards, only reporting code changed: plot layout and filling in point estimates in
the bootstrap table. Those changes were regenerated from the cached predictions.

## Protocol

- **Frozen plan:** `results/evaluation/frozen_evaluation_plan.json`, created 2026-12-13
  17:05 UTC, plan hash `1117e2a8212873ac…`. The file is write-once and the evaluator
  re-verifies its hash. It records:
  - experiment configurations;
  - the 18 checkpoint paths and SHA-256 hashes;
  - the seeds;
  - the feature schema (1.1.0, `cb94412066442fdc`);
  - the normaliser hash and split fingerprints;
  - subset definitions with id-list hashes;
  - metric definitions;
  - bootstrap settings;
  - the selected deployment model.
- **Selection (validation only):** Edge-aware GINE (experiment D), the highest mean
  validation macro-F1 (0.742 ± 0.010). The deployment checkpoint is seed 42,
  `checkpoints/gine/best.pt`, SHA-256 `fc84634c…a9577d`.
- **Metrics:**
  - Macro-F1 is the fixed 8-class mean. A class with no support or no true positives
    scores F1 = 0; no subset lacked a class, so the supported-class macro-F1 equals it.
  - "Mean ± SD" is over seeds 42, 123 and 2026 (sample SD). It measures training
    variability, not test-sampling uncertainty.
- **Bootstrap:**
  - Paired percentile bootstrap with 2,000 resamples and seed 42.
  - It resamples whole source-design groups: the union of shared design id, exact geometry
    fingerprint and shape fingerprint. There are 3,188 groups on the official set and 563
    on the unseen-design subset.
  - Intervals are reported two ways: *seed-fixed* (the seed-42 checkpoints) and
    *seed-mean* (each resample averages the metric over the 3 seeds).
- **Stage 06 disclosure:** two alignment rules (the strict-residual tier that resolves
  colour collisions, and the 100k CAD-triangle budget with coarse re-meshing) were added
  after inspecting geometry runs that included official test parts. Operation labels were
  never used for these decisions; numeric thresholds were calibrated on training parts
  only; and every part was re-aligned with the final code.

## Test subsets

| Subset | Definition | Parts | Faces |
|---|---|---:|---:|
| Official | all eligible official test parts | 5,327 | 76,188 |
| Unseen design | source design absent from train and validation, with no exact geometry duplicate there (628 candidates by design id; 32 removed as duplicates) | 596 | 11,165 |
| Duplicate-free | no exact geometry duplicate in train or validation | 5,034 | 74,870 |
| Strict quality | without the Stage 06 higher-residual flags | 5,219 | 73,100 |

All eight classes are present in every subset. RevolveEnd has 69 faces in the official set
(39 parts) and 10 faces in the unseen-design subset.

## Results (mean ± SD over 3 seeds)

**Official test split**

| | Accuracy | Macro-F1 | Weighted F1 |
|---|---:|---:|---:|
| A MLP | 0.651 ± 0.012 | 0.511 ± 0.005 | 0.655 ± 0.010 |
| B no-message | 0.630 ± 0.007 | 0.497 ± 0.004 | 0.635 ± 0.006 |
| C GIN | 0.772 ± 0.001 | 0.668 ± 0.005 | 0.773 ± 0.002 |
| **D GINE (selected)** | **0.816 ± 0.004** | **0.735 ± 0.002** | **0.817 ± 0.004** |
| E full GINE | 0.813 ± 0.003 | 0.733 ± 0.002 | 0.813 ± 0.003 |
| F constant-edge | 0.776 ± 0.006 | 0.671 ± 0.008 | 0.777 ± 0.006 |

**Unseen-design subset**

| | Accuracy | Macro-F1 | Weighted F1 |
|---|---:|---:|---:|
| A MLP | 0.595 ± 0.009 | 0.483 ± 0.003 | 0.601 ± 0.008 |
| C GIN | 0.710 ± 0.007 | 0.608 ± 0.010 | 0.712 ± 0.007 |
| **D GINE** | **0.780 ± 0.013** | **0.719 ± 0.022** | **0.782 ± 0.012** |
| E full GINE | 0.781 ± 0.007 | 0.728 ± 0.007 | 0.782 ± 0.007 |
| F constant-edge | 0.715 ± 0.005 | 0.619 ± 0.009 | 0.719 ± 0.005 |

The duplicate-free and strict-quality subsets are within 0.003 macro-F1 of the official
set for every model (see `test_summary.csv`). On unseen designs, D loses 0.016 macro-F1
compared with the official set, and E loses 0.005. E is nominally ahead of D on this
subset, but the paired interval below includes zero.

**Per-class F1, official set (mean of 3 seeds)**

| | ExtSide | ExtEnd | CutSide | CutEnd | Fillet | Chamfer | RevSide | RevEnd |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A MLP | 0.708 | 0.648 | 0.486 | 0.240 | 0.812 | 0.704 | 0.487 | 0.000 |
| D GINE | 0.856 | 0.812 | 0.685 | 0.663 | 0.867 | 0.842 | 0.752 | 0.403 |

## Paired bootstrap intervals (macro-F1 difference, 95 %)

| Comparison | Subset | Seed-fixed (42) | Seed-mean |
|---|---|---|---|
| D − A (GINE − MLP) | official | +0.221 [0.200, 0.244] | +0.224 [0.206, 0.243] |
| D − C (GINE − GIN) | official | +0.066 [0.047, 0.085] | +0.067 [0.056, 0.080] |
| D − F (GINE − constant edge) | official | +0.057 [0.041, 0.076] | +0.064 [0.053, 0.077] |
| E − D (full − GINE) | official | +0.001 [−0.014, 0.014] | −0.002 [−0.012, 0.007] |
| C − B (GIN − no message) | official | +0.176 [0.155, 0.195] | +0.171 [0.152, 0.188] |
| D − A | unseen design | +0.258 [0.201, 0.299] | +0.236 [0.181, 0.279] |
| D − C | unseen design | +0.145 [0.087, 0.187] | +0.111 [0.064, 0.157] |
| D − F | unseen design | +0.113 [0.055, 0.169] | +0.100 [0.050, 0.148] |
| E − D | unseen design | −0.020 [−0.063, 0.012] | +0.009 [−0.006, 0.029] |

On the test set, graph context and edge attributes both help, and every one of those
intervals excludes zero. There is no detectable difference between D and the full GINE.

**RevolveEnd uncertainty.** For D at seed 42 on the official set, F1 is 0.389 with a 95 %
interval of [0.247, 0.540] (single-model bootstrap); the seed mean is 0.403 ± 0.022.
On unseen designs (10 faces), F1 is 0.571 with an interval of [0.18, 0.86]. These
estimates are too imprecise to support conclusions about this class. The MLP never
predicts RevolveEnd correctly (F1 = 0 for every seed).

## Error analysis (D, seed 42, official; `error_analysis.json`)

- **Compared with the MLP (same seed):**
  - D corrects 17,342 of the MLP's wrong faces and introduces 4,538 new errors.
  - 9,132 faces are wrong in both models; 6,666 of those receive the same wrong prediction.
- **Largest remaining confusions:**

  | True class | Predicted as | Faces | Share of true class |
  |---|---|---:|---:|
  | ExtrudeSide | CutSide | 2,379 | 6.1 % |
  | CutSide | ExtrudeSide | 2,231 | 23.0 % |
  | ExtrudeSide | ExtrudeEnd | 1,672 | 4.3 % |
  | ExtrudeEnd | ExtrudeSide | 1,426 | 11.8 % |
  | ExtrudeSide | Fillet | 1,259 | 3.2 % |

  Many faces produced by extrude and cut operations look locally alike, and
  their side and end faces can also be confused.
- **Classes of interest (D, seed 42):**
  - CutEnd: F1 rises from 0.234 (MLP) to 0.655. Missed CutEnd faces go mostly to CutSide
    and ExtrudeEnd.
  - Fillet: 0.814 → 0.867.
  - Chamfer: 0.719 → 0.839.
  - RevolveEnd: 0 → 0.389. Its precision stays low (0.29), with 142 predicted faces against
    69 true ones.
- **Seen vs unseen designs (D, macro-F1):** 0.738 ± 0.005 on 4,731 parts whose design
  appears in train or validation, against 0.719 ± 0.022 on 596 unseen-design parts. The MLP
  drops from 0.514 to 0.483.
- **By graph size (D macro-F1):** steady from 1 to 80 faces per part (0.71–0.74). It falls to
  0.615 ± 0.020 for parts with 81 or more faces (63 parts); the MLP falls from about 0.50 to
  0.44 on the same parts.
- **Higher-residual parts** (108 parts flagged in Stage 06): D accuracy is 0.814 on flagged
  parts and 0.816 on strict-quality parts, so the flags show no measurable effect.
- **Representative cases:**
  - Success on an unseen design: `53589_3ddda1f8_0` (222 faces), 63 → 153 correct.
  - Success on the official set: `60886_b27faf73_2` (234 faces), 57 → 234 correct.
  - Failure on an unseen design: `141805_1c0cc2a3_0` (58 faces), with 48 ExtrudeSide faces
    labelled CutSide.
  - Regression against the MLP: `42230_8c0bec04_1` (118 faces), 79 → 10 correct, with 108
    ExtrudeSide faces labelled CutSide. A whole-part flip of this kind is a typical GNN
    failure.

## Inference benchmark (`inference_benchmark.json`)

Hardware: AMD64 Family 23 Model 96 CPU (6 torch threads) and an NVIDIA GTX 1650, with torch 2.14.1+cu126.
Each measurement has a warm-up pass and CUDA synchronisation, and reports median and p95.
Visualisation, ZIP extraction and model loading are excluded.

| Measurement | CPU median (p95) | GPU median (p95) |
|---|---:|---:|
| Graph forward, median validation part (9 faces) | 0.89 ms (1.11) | 1.85 ms (2.29) |
| Single part from stored features | 3.11 ms (3.74) | 5.05 ms (7.75) |
| STEP to prediction (10 val parts × 3) | 39.9 ms (342) | 39.5 ms (320) |
| Batched throughput, whole val split | 24.7k graphs/s (batch 256) | 132.5k graphs/s (batch 1024) |

**STEP to prediction** is dominated by feature extraction (median 23 ms; the p95 comes from
large parts) and STEP reading (11 ms). The model itself takes 1–2 ms. For all 10 sample
parts, predictions made from STEP files matched those made from stored features.

## Deployment manifest for Stage 11

`results/evaluation/deployment_manifest.json` records:

- the checkpoint path and SHA-256;
- the architecture (FaceGINE, node_dim 23, edge_dim 21, hidden 64, 3 layers);
- the node and edge feature names;
- the schema version and fingerprint;
- the normalisation file and its hash;
- the class mapping (index to name);
- the ordered inference pipeline.

## Limitations

- Three seeds give coarse SD estimates.
- Bootstrap intervals cover test sampling over design groups, not training variability
  (seed-mean intervals average 3 seeds only).
- The unseen-design subset is small: 596 parts, with 10 RevolveEnd faces.
- The Stage 06 alignment disclosure applies.
- The latency sample is 10 validation parts on one machine.
- The architectures were not tuned per variant.
- D was selected over E by a margin of about one validation SD, and on the test set the two
  cannot be told apart.

## Reproduce

```
.venv\Scripts\python.exe scripts\evaluate_final.py --freeze        # refuses if the plan exists
.venv\Scripts\python.exe scripts\evaluate_final.py --allow-test    # explicit test access
.venv\Scripts\python.exe scripts\evaluate_final.py --allow-test --reports-only   # from cached predictions
```
