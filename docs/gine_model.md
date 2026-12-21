# Stage 09: Edge-aware GNN (GINEConv)

**All numbers are validation results.** The official test split was never loaded:
- `allow_test` stayed False;
- the runtime guard in `scripts/train_gnn.py` recorded 0 test requests.

Sources: `results/gine/training_summary.json`, `validation_metrics.json` and
`mlp_validation_comparison.csv`. The Stage 08 MLP checkpoints and results were not modified.

## 1. Model

`cad_gnn.models.gine.FaceGINE` uses preset `face_only_edge_aware`:
- **node inputs:** the same 23 columns as the MLP (checked name by name against the MLP
  checkpoint);
- **edge inputs:** all 21 edge columns (curve type, dihedral sin/cos, convexity, tangency,
  angle variation, length, closed loop, parallel count);
- **outputs:** 8 classes.

**Operation order:**

    h0 = ReLU(Linear(23 → 64))
    3 × block (independent parameters):
        m = GINEConv(h, edge_index, edge_attr)      # (1+ε)h_i + MLP(Σ_j ReLU(h_j + W_e e_ji))
        h = Dropout0.2(ReLU(LayerNorm(h + m)))      # residual → LayerNorm → ReLU → dropout
    logits = Linear(64 → 8)(Dropout0.2(ReLU(Linear(64 → 64)(h))))

**Design notes:**
- **Message MLP:** each GINEConv uses Linear(64, 64), ReLU, Linear(64, 64), with
  `train_eps=True`.
- **Edge projection:** edge attributes are projected **once per block**, by GINEConv's own
  `lin` (`edge_dim=21`); there is no extra edge encoder. A sanity check counts the
  edge-fed linear layers.
- **Graph structure:**
  - sum aggregation over the interleaved bidirectional edges keeps parallel CAD edges as
    separate messages;
  - no self-loops are added;
  - nothing is pooled, so outputs are `[num_faces, 8]` raw logits;
  - isolated faces and zero-edge graphs reduce to (1+ε)h.

**Trainable parameters: 35,787**, against 28,360 for the MLP:
- encoder 1,536;
- each block 9,857: edge projection 1,408, message MLP 8,320, ε 1, LayerNorm 128;
- head 4,680.

## 2. Data and batching

- **Source:** `build_loaders(DataSettings.from_config(), preset="face_only_edge_aware")`,
  which returns train and validation only, with the frozen v1.0 normalisation.
- **Stacking:** all graphs are concatenated once into a GPU-resident `GraphTensors`. Train
  is 27,085 graphs, 398,964 faces and 1,794,344 directed edges; validation is 3,008
  graphs, 44,317 faces and 200,090 directed edges. The cache is in `data/processed/graphs/`, local only.
- **Batching:** each batch is built on the GPU by index arithmetic.
  - 10 random 64-graph batches per split are verified to equal
    `torch_geometric.data.Batch.from_data_list` exactly (x, edge_index, edge_attr, y,
    batch).
  - Membership and class counts equal the Stage 07 manifests.
- **Shuffling:** graphs are shuffled every epoch, as a pure function of (seed, epoch).

**Batch-size benchmark** (training data only, epoch 2 of 2 timed):

| Graphs per batch | Faces/s | Mean faces per update | Max faces per update | GPU peak (MB) |
|---:|---:|---:|---:|---:|
| 32 | 47,854 | 471 | 938 | 266 |
| 64 | 97,509 | 941 | 1,491 | 271 |
| 128 | 192,841 | 1,882 | 2,461 | 284 |
| **256** | **384,791** | **3,764** | 4,425 | 305 |

The selection rule was written before the benchmark ran: choose the size whose mean faces
per update is closest to the MLP's 4,096, among sizes whose peak stays within 50 % of the
4,096 MB GPU. That gives **256 graphs**. Peak memory during training was 359 MB, so no
out-of-memory restart was needed. The OOM handler exists: it halves the batch size,
restarts from the initial seed and never falls back to the CPU.

## 3. Sanity checks (all passed)

Checked on real and synthetic graphs:
- **Shapes:** dimensions are 23, 21 and 8; logits have shape `[N, 8]`; forward and backward
  passes are finite.
- **Gradients:** non-zero for every block's message MLP, edge projection and ε.
- **Model structure:** one edge projection per block, no pooling modules, independent block
  parameters.
- **Graph structure:**
  - an isolated face is finite and equals the same face run alone;
  - a zero-edge graph is finite;
  - parallel edges contribute messages, and batches keep every directed edge.
- **Batching:** batched and individual predictions agree (maximum difference 2.2e-7).
  Unrelated graphs in a batch do not influence each other.
- **Equivariance:** permuting the nodes of the largest training graph permutes the outputs
  identically.
- **Sensitivity:** changing an edge attribute, or a neighbour's features, changes the
  prediction.
- **Dropout:** train mode is stochastic and eval mode deterministic.
- **Checkpoints:** reloaded weights are identical. Logits agree within 1.8e-7 rather than
  bit for bit, because CUDA scatter-add aggregation is not bit-deterministic.
- **Overfitting diagnostic** (dropout 0, first 64 training graphs = 1,029 faces, 1,500
  full-batch AdamW steps at lr 3e-3): training accuracy 1.000, loss 4.6e-6.

## 4. Training

The settings are those of the MLP, except the batch:
- AdamW, lr 1e-3, weight decay 1e-4, dropout 0.2, seed 42, float32;
- weighted cross-entropy with the frozen inverse-sqrt weights, computed per face;
- epoch losses are Σw·CE / Σw over the split;
- ReduceLROnPlateau on validation macro-F1 (factor 0.5, patience 5, min_lr 1e-6);
- early stopping with patience 15 and min_delta 1e-4.

**Run:**
- Early stopping triggered after **47 epochs**; the best checkpoint is **epoch 32**.
- The learning rate was halved after epochs 31, 39 and 45.
- Training took 63.7 s of epoch time (1.36 s per epoch, about 372k faces/s); the whole
  script ran for 122 s.
- Peak GPU allocation was **359 MB**.

| Best epoch (32) | Training (eval mode) | Validation |
|---|---:|---:|
| Weighted CE loss | 0.438 (0.491 with dropout on) | **0.514** |
| Accuracy | 0.841 | **0.8184** |
| Macro-F1 | 0.777 | **0.7368** |
| Weighted F1 | n/a | **0.8186** |
| Macro precision / recall | n/a | 0.7077 / 0.7890 |
| Balanced accuracy | n/a | 0.7890 |

The validation macro-F1 95 % interval from resampling whole parts (1,000 resamples) is
0.708–0.763.

**RevolveEnd:**
- 25 of 35 validation faces are correct (20 parts);
- 81 faces are predicted as RevolveEnd, so precision is low;
- F1 is 0.431, with an interval of 0.26–0.58.

The interval is wide because of the tiny support, so treat this value as indicative only.

## 5. Paired comparison with the frozen Stage 08 MLP (validation)

Both models were evaluated on exactly the same faces.

**Checks before comparing:**
- same part ids, face ids, labels and node features as the Stage 08 flattened tensors;
- the MLP checkpoint's validation fingerprint and feature names match;
- the reloaded MLP reproduces the Stage 08 validation confusion matrix exactly.

**Paired bootstrap:** 2,000 resamples of whole validation parts, with the same draw used
for both models.

| | MLP | GINE | GINE − MLP | Paired 95 % CI |
|---|---:|---:|---:|---|
| Accuracy | 0.6353 | 0.8184 | **+18.3 pp** | +16.4 to +20.3 pp |
| Macro-F1 | 0.4946 | 0.7368 | **+0.242** | +0.213 to +0.267 |
| Weighted F1 | 0.6411 | 0.8186 | +0.177 | +0.160 to +0.196 |

| Class (validation support) | MLP F1 | GINE F1 | Δ | Paired 95 % CI |
|---|---:|---:|---:|---|
| ExtrudeSide (22,587) | 0.689 | 0.858 | +0.169 | +0.150 to +0.189 |
| ExtrudeEnd (7,023) | 0.630 | 0.808 | +0.178 | +0.160 to +0.197 |
| CutSide (5,696) | 0.474 | 0.721 | +0.247 | +0.192 to +0.301 |
| CutEnd (1,020) | 0.242 | 0.702 | +0.460 | +0.405 to +0.510 |
| Fillet (4,406) | 0.812 | 0.846 | +0.034 | +0.017 to +0.051 |
| Chamfer (1,300) | 0.630 | 0.817 | +0.187 | +0.101 to +0.273 |
| RevolveSide (2,250) | 0.480 | 0.712 | +0.232 | +0.200 to +0.264 |
| RevolveEnd (35) | 0.000 | 0.431 | +0.431 | +0.257 to +0.579 |

**Face-level changes:**
- GINE corrects 10,822 MLP errors and introduces 2,706 new errors.
- 5,340 faces are wrong for both models; in 3,813 of them both predict the same wrong
  class.
- No bootstrap resample showed GINE ≤ MLP in macro-F1.

**Errors the MLP made most often:**

| True → predicted | MLP | GINE | Change | MLP errors that GINE classifies correctly |
|---|---:|---:|---:|---:|
| ExtrudeSide → CutSide | 2,933 | 1,138 | −61 % | 2,360 |
| CutSide → ExtrudeSide | 1,787 | 1,255 | −30 % | 956 |
| ExtrudeSide → ExtrudeEnd | 2,765 | 1,000 | −64 % | 2,038 |
| ExtrudeEnd → ExtrudeSide | 1,375 | 814 | −41 % | 915 |
| ExtrudeSide → Fillet | 1,037 | 919 | −11 % | 441 |

GINE's own most frequent errors:
- CutSide → ExtrudeSide: 1,255 faces, 22 % of CutSide;
- ExtrudeSide → CutSide: 1,138;
- ExtrudeSide → ExtrudeEnd: 1,000, almost all planar;
- ExtrudeSide → Fillet: 919, mostly cylinders;
- ExtrudeEnd → ExtrudeSide: 814;
- ExtrudeSide → RevolveSide: 296, mostly cylinders and cones.

Extrude versus cut on side faces is still the largest confusion.

### Observations vs hypotheses

**Observed:**
- The largest relative reductions are in side vs end on planar faces (−64 % and −41 %) and
  in ExtrudeSide → CutSide (−61 %).
- The cylindrical ExtrudeSide → Fillet confusion changed least (−11 %).
- CutEnd gained most in F1 (+0.46).

**Hypotheses** (not tested here):
- **Convexity:** edge convexity and dihedral angle carry whether material was added or
  removed, which would help extrude vs cut.
- **Direction:** a face's neighbours constrain the extrusion direction, which would help
  side vs end.
- **Fillets:** cylindrical fillets and cylindrical extrude sides both have tangent or convex
  edges, which would explain the smaller gain there.

**Confounders:** these results do **not** show that edge features alone caused the
improvement. GINE differs from the MLP in several ways at once:
- adjacency (message passing) and edge attributes are introduced together;
- it has 26 % more parameters (35,787 vs 28,360);
- it has a different architecture: a 64-wide encoder, residual connections, LayerNorm and a
  different head;
- it is batched by graphs (256 graphs, about 3,764 faces) rather than by 4,096 shuffled
  faces;
- it stopped at a different epoch.

Stage 10 (the adjacency-only ablation and the full feature set) is needed to separate
these effects. Both models were trained with a single seed.

## 6. Figures

- **Training curves:** `results/plots/gine_{loss,accuracy,macro_f1}_curve.png`. GNN hue;
  solid for validation, dashed for training; dotted line for the majority baseline.
- **Confusion matrices and per-class F1:**
  `gine_confusion_matrix{,_normalized}.png` and `gine_per_class_f1.png` (with
  part-bootstrap intervals).
- **Comparison charts:** `mlp_vs_gine_validation.png` and `mlp_vs_gine_per_class.png`
  (paired intervals).
- **Prediction comparison:** `gine_prediction_comparison.png` shows ground truth, MLP and
  GINE as PyVista renders, at 3,300 × 2,480 px. All panels share the geometry, camera and
  fixed class colours, and a heavy outline marks wrong faces. Cases are selected by a rule
  written in `scripts/plot_gine_comparison.py` (12–40 faces, at least 3 classes):
  - **Improvement** (`51777_87ff5835_9`, 35 faces): the MLP gets 7 faces right and GINE 32.
    The MLP labels chamfer and pocket faces as extrude sides.
  - **Failure** (`40061_d07e8764_13`, 17 faces): the MLP gets 15 right and GINE 4. GINE
    labels the walls of the drilled holes (CutSide) as ExtrudeSide.
    - *Hypothesis:* a through-hole wall meets both caps along convex edges, like the outer
      wall of an extruded boss, so local edge context alone may not separate them.

## 7. Checkpoints and reproducibility

- **Checkpoints:** `checkpoints/gine/best.pt` and `checkpoints/gine/last.pt`. Each contains:
  - model, optimiser, scheduler and early-stopping state, plus the RNG states and history;
  - architecture, class names, schema version and fingerprint, node and edge feature
    names, and preset;
  - preprocessing version, normaliser and split fingerprints, class weights and batch size.
- **Loading:** a mismatch in any of these is refused (`CheckpointMismatchError`).
- **Determinism:**
  - on the CPU, resuming is bit-exact (unit test);
  - on CUDA, scatter-add aggregation is not bit-deterministic, so a resumed or repeated GPU
    run matches within floating-point tolerance rather than bit for bit.
- **Commands:**
  - `python scripts/train_gnn.py` runs the full training;
  - `python scripts/train_gnn.py --resume` continues from `last.pt`;
  - `--smoke-test` runs 2 epochs into separate directories;
  - `python scripts/plot_gine_comparison.py` draws the PyVista figure.

## 8. Limitations

- Single seed; the intervals cover validation sampling only.
- The MLP–GINE gap mixes graph context, edge attributes, parameter count, architecture and
  batching; Stage 10 is needed to separate them.
- RevolveEnd F1 rests on 35 faces in 20 parts.
- The validation split shares no designs with train, but the official test split does
  (88 % of test parts share a design with train or validation; Stage 07), so test scores
  will need a design-disjoint companion figure.
