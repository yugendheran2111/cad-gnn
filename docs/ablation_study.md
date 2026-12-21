# Stage 10: Controlled ablation study (validation only)

This study isolates what face-adjacency graph context and B-rep edge attributes add to
per-face operation classification on Fusion 360 Gallery Segmentation (s2.0.1, 8 classes).
Every number on this page is measured on the frozen **validation** split (3,008 parts,
44,317 faces). The test split was never loaded during training or selection; the
training entry point counts test-split requests and logged 0.

Sources: `results/ablation/validation_summary.csv`, `per_seed_results.csv`,
`validation_paired_differences.csv`, `ablation_summary.json`, `experiment_configs/`,
`runs/*.json`; plot `results/plots/ablation_comparison.png`.

## Experiments

| | Model | Node features | Graph input | Parameters (active) |
|---|---|---|---|---:|
| A | Face-only MLP (Stage 08 architecture) | 23 (face_only) | none | 28,360 |
| B | No-message GINE: GINE layers fed an empty edge set | 23 | 0 edges | 35,787 (31,563) |
| C | Adjacency-only GIN (GINConv, trainable eps) | 23 | adjacency, no attributes | 31,563 |
| D | Edge-aware GINE (Stage 09 architecture) | 23 | adjacency + 21 edge features | 35,787 |
| E | Full GINE | 28 (full preset) | adjacency + 21 edge features | 36,107 |
| F | Constant-edge GINE: all edge vectors set to 0 | 23 | adjacency (parallel edges kept), zero attributes | 35,787 (31,755) |

B, C, D and F share width 64, three layers, LayerNorm, residuals, dropout 0.2 and the same
head. Their inputs are views of one cached graph tensor, so every variant sees the same
nodes, labels and batch order for a given seed. "Active" excludes weights that receive no
signal: in B the GINE edge projection (weight and bias) never runs; in F its weight
multiplies zeros and only the bias is active.

Training (identical for all): AdamW, lr 1e-3, weight decay 1e-4, ReduceLROnPlateau,
at most 100 epochs, patience 15, selection on validation macro-F1, float32, inverse-sqrt
class weights fitted on train, 256 graphs per GNN batch, 4,096 faces per MLP batch.
Seeds were fixed in advance: 42, 123, 2026. The seed-42 runs of A and D are the original
Stage 08 and Stage 09 checkpoints, reused unchanged; their re-evaluated validation
confusion matrices match the stored ones exactly.

## Results (mean ± sample SD over 3 seeds)

| | Accuracy | Macro-F1 | Weighted F1 | Best epoch | Train time / run | Peak GPU |
|---|---:|---:|---:|---:|---:|---:|
| A MLP | 0.631 ± 0.014 | 0.492 ± 0.007 | 0.637 ± 0.012 | 89 | 38 s | 133 MB |
| B no-message | 0.612 ± 0.006 | 0.479 ± 0.003 | 0.620 ± 0.005 | 84 | 116 s | 283 MB |
| C GIN | 0.766 ± 0.006 | 0.663 ± 0.008 | 0.767 ± 0.006 | 44 | 77 s | 291 MB |
| **D GINE** | **0.818 ± 0.005** | **0.742 ± 0.010** | **0.819 ± 0.005** | 40 | 78 s | 359 MB |
| E full GINE | 0.818 ± 0.006 | 0.732 ± 0.005 | 0.818 ± 0.006 | 37 | 76 s | 366 MB |
| F constant-edge | 0.770 ± 0.011 | 0.670 ± 0.005 | 0.771 ± 0.010 | 59 | 110 s | 359 MB |

Per-class validation F1 (mean):

| | ExtSide | ExtEnd | CutSide | CutEnd | Fillet | Chamfer | RevSide | RevEnd |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 0.683 | 0.628 | 0.470 | 0.242 | 0.811 | 0.624 | 0.474 | 0.000 |
| C | 0.818 | 0.757 | 0.609 | 0.588 | 0.832 | 0.731 | 0.678 | 0.295 |
| D | 0.858 | 0.808 | 0.710 | 0.687 | 0.856 | 0.827 | 0.722 | 0.467 |
| E | 0.858 | 0.809 | 0.709 | 0.706 | 0.859 | 0.799 | 0.710 | 0.408 |

The 18 runs took 24.7 min of training in total, or 23.0 min excluding the two reused
checkpoints, on a GTX 1650.

## Paired differences by seed (validation macro-F1)

| Comparison | What it changes | Seed 42 | Seed 123 | Seed 2026 | Mean ± SD | Seeds > 0 |
|---|---|---:|---:|---:|---:|---:|
| B − A | architecture and training, no neighbours either way | −0.017 | −0.007 | −0.014 | −0.013 ± 0.005 | 0/3 |
| C − B | adjacency messages vs none | +0.188 | +0.178 | +0.188 | +0.185 ± 0.006 | 3/3 |
| D − C | edge attributes (GINE vs GIN) | +0.071 | +0.081 | +0.084 | +0.078 ± 0.007 | 3/3 |
| D − F | informative vs zero edge attributes, same architecture | +0.061 | +0.070 | +0.084 | +0.071 ± 0.012 | 3/3 |
| D − B | full message passing vs none, same architecture | +0.260 | +0.259 | +0.271 | +0.263 ± 0.007 | 3/3 |
| E − D | 5 extra node features | −0.005 | −0.008 | −0.016 | −0.010 ± 0.006 | 0/3 |

## Interpretation and remaining confounders

- **Graph context is the largest effect.** With architecture, parameters and batch order
  held fixed, enabling messages adds about 0.26 macro-F1 (D − B). Adjacency alone adds
  0.185 (C − B). B scores slightly below the MLP, so the GNN encoder is not better at
  per-face classification on its own.
- **Edge attributes add a further, consistent gain.** D − C and D − F agree at about 0.07–0.08
  on every seed. D − F holds the architecture constant and changes only the edge values, so it
  is the cleaner test. Its remaining confounder is the active-parameter difference: the
  GINE edge projection is trained in D but contributes only a bias in F. D − C also changes
  the convolution (GINE adds a projected edge term to each message).
- **The five extra node features did not help on validation.** E − D was negative on all
  three seeds. With 3 seeds this is weak evidence, and E also changes the input
  normalisation, so it does not show that the features are harmful.
- **Remaining confounders.** Early stopping differs per run, so models train for
  different numbers of epochs. Class weights and hyper-parameters were tuned for the
  Stage 08 and Stage 09 models and reused here. The MLP is trained on shuffled faces, not
  graphs. CUDA scatter-add is not bit-deterministic, so reruns can differ slightly. With
  three seeds, the SD estimates are coarse. These are associations under a controlled
  design, not proofs of mechanism.

## Selection (made before any test access)

Rule fixed in the plan: highest mean validation macro-F1 over the predetermined seeds,
ties to fewer parameters; seed 42 of that architecture is the deployment checkpoint.
Ranking: D (0.742) > E (0.732) > F > C > A > B. **Selected: D, Edge-aware GINE,
`checkpoints/gine/best.pt` (seed 42).** D is ahead of E by 0.010, which is about one SD,
so the choice between the two is not decisive.

## Reproduce

```
.venv\Scripts\python.exe scripts\run_ablations.py          # resumes, skips completed runs
.venv\Scripts\python.exe scripts\run_ablations.py --report-only
```
