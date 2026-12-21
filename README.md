# CAD-GNN: Graph Neural Networks for CAD Feature Recognition

[![CI](https://github.com/yugendheran2111/cad-gnn/actions/workflows/ci.yml/badge.svg)](https://github.com/yugendheran2111/cad-gnn/actions/workflows/ci.yml)
[![docs](https://github.com/yugendheran2111/cad-gnn/actions/workflows/docs.yml/badge.svg)](https://yugendheran2111.github.io/cad-gnn/)
[![License: MIT (code)](https://img.shields.io/badge/license-MIT_(code)-blue.svg)](LICENSE)
![Python 3.11](https://img.shields.io/badge/python-3.11-3776AB)
![PyTorch Geometric 2.8](https://img.shields.io/badge/PyG-2.8-3C2179)
![OpenCascade 7.9](https://img.shields.io/badge/OpenCascade-7.9_(OCP)-0B7285)

**CAD-GNN reads a STEP solid, turns its B-Rep into a face-adjacency graph and predicts, for
every face, the modelling operation that created it (extrude, cut, fillet, chamfer, revolve).
An edge-aware GNN reaches 0.735 macro-F1 on the official Fusion 360 Gallery test split,
against 0.511 for a face-only MLP.** A desktop 3D viewer shows the predictions and answers
rule-based plain-English queries.

![CAD-GNN loop: original bracket, face graph, message passing, predicted operations](assets/animations/CAD-GNN-demo.gif)

*Rendered from real pipeline output on an original demo part (not from the dataset): B-Rep
faces → graph → three layers of message passing → per-face predictions.*
**Documentation:** <https://yugendheran2111.github.io/cad-gnn/>

## Why it matters

A STEP file stores only the final shape. The design intent (which faces are holes, pockets,
fillets or chamfers) is lost, yet it is what downstream engineering needs: manufacturability
checks, defeaturing before CAE meshing, cost estimation, design search and CAD reuse.
Recognising it per face is hard because a face is ambiguous on its own. A planar face can be
an extrusion end, a pocket floor or a chamfer; only its neighbours and the edges it shares
with them tell them apart. CAD-GNN models exactly that context: faces are nodes, shared
edges are graph edges, and edge geometry (dihedral angle, convexity, curve type) enters every
message.

## Architecture

```mermaid
flowchart LR
    A["STEP file"] --> B["B-Rep topology<br/>OpenCascade (OCP 7.9)"]
    B --> C["Face-adjacency graph<br/>23 node + 21 edge features"]
    C --> D["Edge-aware GNN<br/>FaceGINE, 3 × GINEConv"]
    D --> E["Per-face classification<br/>8 modelling operations"]
    E --> F["Interactive 3D viewer<br/>PySide6 + PyVista, rule-based queries"]
```

| Stage | Implementation |
|---|---|
| STEP import and B-Rep | OpenCascade through `cadquery-ocp`; canonical, deterministic face/edge order; seam edges excluded; parallel edges and isolated faces kept |
| Graph | PyTorch Geometric `Data`: one node per face, two directed edges per shared CAD edge |
| Model | `FaceGINE`: Linear 23 → 64, three residual GINEConv blocks with LayerNorm, per-face head to 8 classes; **35,787 parameters** |
| Viewer | PySide6 + PyVista desktop application; CAD processing in an isolated worker process |

![Model architecture](assets/readme/model_architecture.png)

## Key results

Fusion 360 Gallery Segmentation Dataset s2.0.1, **mean ± SD over three seeds**. The
architecture was selected on the **validation** split only; the **official test** split was
then evaluated once, under a frozen, hash-locked plan.

| Model | Validation macro-F1 (selection) | **Test** macro-F1 | **Test** accuracy | Unseen-design **test** macro-F1 |
|---|---:|---:|---:|---:|
| Face-only MLP | 0.492 | 0.511 ± 0.005 | 0.651 ± 0.012 | 0.483 ± 0.003 |
| Adjacency-only GIN | 0.663 | 0.668 ± 0.005 | n/r | 0.608 ± 0.010 |
| **Edge-aware GINE (deployed)** | **0.742** | **0.735 ± 0.002** | **0.816 ± 0.004** | **0.719 ± 0.022** |

*n/r: not reported here; see [docs/final_evaluation.md](docs/final_evaluation.md).*

- **Graph context matters:** +0.224 [0.206, 0.243] test macro-F1 over the MLP (a 43.9 %
  relative gain). **Edge attributes matter:** +0.067 [0.056, 0.080] over adjacency alone.
  Intervals are paired bootstraps over design groups.
- **Stricter estimate:** 88 % of official test parts share a source design with training
  parts. The 596-part **unseen-design** subset gives 0.719.
- **Small and fast:** 35,787 parameters, trained in about a minute on a 4 GB GTX 1650;
  STEP → predictions for a 61-face part takes about 0.2 s on a CPU, mostly feature
  extraction.

![Ablation on the validation split](assets/readme/gallery/ablation_comparison.png)

## Dataset and label verification

[Fusion 360 Gallery Segmentation Dataset](https://github.com/AutodeskAILab/Fusion360GalleryDataset)
(s2.0.1): 35,680 single-body parts with per-face operation labels. It is licensed for
**non-commercial research only** and is **not redistributed** here;
`scripts/download_dataset.py` fetches it from the official source.

- **Labels are verified, not assumed.** Labels are stored in Fusion's face order, which
  OpenCascade need not reproduce. Each label is attached only after a unique, geometric
  correspondence check (colour code, reference-mesh distance, normals). 35,432 parts
  (99.30 %) verified; 248 quarantined with reasons. On one part with reversed shell
  numbering, index-based labels would have been wrong on 6 of 12 faces.
- **Quality filter:** 12 BRepCheck failures removed → **35,420 eligible parts, 519,469 faces**.
- **Splits by part, never by face:** train 27,085 · validation 3,008 (grouped by design) ·
  official test 5,327, kept as published. Normalisation statistics and class weights are
  fitted on train only.

![Data, training and evaluation protocol](assets/readme/training_pipeline.png)

## Node and edge features

| Face (node) features: 23 | Shared-edge features: 21 |
|---|---|
| surface type (11-way one-hot) | curve type (9-way one-hot) |
| area fraction, area / L² | sin and cos of the signed dihedral angle |
| min and max curvature × L, with validity flag | convexity: convex, concave, smooth, unknown |
| (area centroid − bounding-box centre) / L | tangent flag, angle variation, dihedral validity |
| outward normal, with validity flag | length / L, closed loop, log parallel-edge count |

`L` is the part's bounding-box diagonal, so every input is dimensionless and scale-invariant.
Raw measurements are kept as diagnostics and never used as inputs.
[Feature schema](docs/feature_schema.md) · [graph construction](docs/graph_construction.md).

## Ablation study

Six controlled variants share data, batches and seeds (selection on validation; test shown
for completeness):

| Variant | Graph input | Validation macro-F1 | Test macro-F1 |
|---|---|---:|---:|
| A Face-only MLP | none | 0.492 | 0.511 ± 0.005 |
| B GINE, messages disabled | 0 edges | 0.479 | 0.497 ± 0.004 |
| C Adjacency-only GIN | adjacency | 0.663 | 0.668 ± 0.005 |
| **D Edge-aware GINE (deployed)** | adjacency + 21 edge features | **0.742** | **0.735 ± 0.002** |
| E GINE, 28 node features | adjacency + 21 edge features | 0.732 | 0.733 ± 0.002 |
| F GINE, edge attributes zeroed | adjacency, constant edges | 0.670 | 0.671 ± 0.008 |

Adjacency gives the largest gain (C vs B); edge attributes add a clear further gain (D vs C,
D vs F). Per-class and unseen-design results: [docs/final_evaluation.md](docs/final_evaluation.md).

## Interactive viewer and plain-English queries

| Predicted operations | Face-adjacency graph |
|---|---|
| ![Prediction](assets/readme/gallery/bracket_prediction.png) | ![Graph view](assets/readme/gallery/bracket_graph.png) |
| **Face inspection (top-3 scores)** | **Query: "Show cylindrical cut faces"** |
| ![Face inspection](assets/readme/gallery/bracket_face_inspection.png) | ![Query demo](assets/readme/gallery/bracket_query_demo.png) |

- Seven display modes (original, prediction, ground truth, error analysis, confidence,
  graph, feature isolation); click a face for its prediction, top-3 scores, geometry and
  neighbours; PNG/CSV/JSON export.
- The query bar is a **deterministic, rule-based parser**, offline, with no language model:

```text
Show cylindrical cut faces      → 11 faces highlighted on the demo bracket
Show fillets                    → 13 faces
How many chamfers are there?    Show neighbours of face 12      Top view
```

The demo part is an **original mounting bracket** (120 × 80 × 80 mm, 61 faces) generated by
[scripts/create_mounting_bracket.py](scripts/create_mounting_bracket.py), not taken from the
dataset. It has no verified face labels, so **no accuracy is claimed for it**.

## Installation

Python 3.11 on Windows 11 (the only tested platform). `cadquery-ocp` must stay on 7.9.x.

```powershell
git clone https://github.com/yugendheran2111/cad-gnn.git
cd cad-gnn
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements-runtime.txt
.\.venv\Scripts\python.exe -m pip install -e . --no-deps
.\.venv\Scripts\python.exe -m pytest -q -m "not dataset and not model and not display and not gpu"
```

For training, use the CUDA 12.6 wheel index and `requirements.txt`
([environment](docs/environment.md), [troubleshooting](docs/troubleshooting.md)).

## Reproducible inference

> **Trained weights are not included.** They were learned from a non-commercial-research
> dataset and their redistribution is not cleared. Reproduce them with the training steps
> below (about 1 minute per run on a 4 GB GPU once the data is prepared).

With `checkpoints/gine/best.pt` and the deployment manifest in place:

```powershell
# Desktop viewer on the demo bracket, or on any STEP file
.\.venv\Scripts\python.exe scripts\launch_viewer.py --step assets\cad_models\mounting_bracket.step
```

```python
from cad_gnn.inference.pipeline import infer_step
from cad_gnn.inference.predictor import FeatureRecognizer

result = infer_step("assets/cad_models/mounting_bracket.step", FeatureRecognizer(device="cpu"))
p = result.predictions
print([p.class_names[k] for k in p.predicted])   # one operation per B-Rep face
```

`results/evaluation/deployment_manifest.json` pins the author's checkpoint by SHA-256, and
inference refuses a file with a different hash. A retrained checkpoint will not be
bit-identical: after checking your own run, set `checkpoint_sha256` in the manifest to the
new file's hash (`Get-FileHash checkpoints\gine\best.pt`).

## Training and evaluation

```powershell
python scripts/download_dataset.py                          # official archive, checksum-verified
python scripts/validate_topology.py --all --workers 4 --resume
python scripts/extract_features.py --all --workers 5 --resume
python scripts/align_labels.py --all --workers 6 --resume   # verified label correspondence
python scripts/prepare_dataset.py                           # quality filter + frozen splits
python scripts/run_ablations.py                             # 6 variants × 3 seeds, validation only
python scripts/evaluate_final.py --freeze                   # freeze and hash the evaluation plan
python scripts/evaluate_final.py --allow-test               # one-time held-out test evaluation
```

Every script supports `--help`. Details: [reproducibility](docs/reproducibility.md).

## Technical animation

[![Animation thumbnail: original, graph and predicted bracket](assets/animations/CAD-GNN-thumbnail.png)](docs/animation.md)

A 60-second, 1080p animation (STEP → B-Rep → graph → message passing → predictions → queries →
test results) is generated from real pipeline output with
`python scripts/render_animation.py --final` ([how it is made](docs/animation.md)).

## Limitations

- **Official test scores may be optimistic:** most test parts share a source design with
  training parts; the unseen-design subset (0.719) is the stricter estimate.
- **Validation ≠ test:** validation drove selection; test comes from one frozen evaluation;
  only three seeds.
- **Rare classes are hard:** RevolveEnd has 69 test faces (F1 0.40); complex parts (81+
  faces) score lower (macro-F1 0.615).
- **Scores are uncalibrated** softmax outputs, not probabilities of correctness.
- **Geometry does not determine history:** predictions label faces; they do not reconstruct
  a CAD feature tree.
- **Desktop only:** the viewer and inference run locally; the documentation website does not
  run them. Tested on Windows 11 only.

Full list, including a label-alignment disclosure: [docs/limitations.md](docs/limitations.md).

## Future work

- Calibrated confidence (temperature scaling) and abstention on out-of-distribution parts.
- Design-grouped test splits and more seeds for tighter estimates.
- Richer B-Rep encodings (UV-grid surface samples, coedge/loop topology) and larger datasets
  such as ABC or MFCAD++ where licences allow.
- Feature-level grouping (faces → holes, pockets, fillet chains) for defeaturing before
  CAE meshing.
- Cross-platform packaging and a headless inference CLI.

## Repository layout

| Path | Contents |
|---|---|
| `src/cad_gnn/` | `cad`, `features`, `graph`, `alignment`, `datasets`, `models`, `training`, `evaluation`, `inference`, `queries`, `viewer`, `visualization`, `animation`, `utils` |
| `scripts/` | command-line entry points (all support `--help`) |
| `tests/` | pytest suite; `dataset`, `model`, `display` and `gpu` markers skip what is unavailable |
| `docs/` | documentation website source ([MkDocs](mkdocs.yml)) |
| `assets/` | original bracket CAD model, README graphics, animation stills and GIF |
| `results/` | aggregate metrics, plots and reports from each stage |

Not in Git: the dataset, derived feature/label stores, caches, trained weights and the MP4
videos.

## Citation

If you use this work, please cite it ([CITATION.cff](CITATION.cff)) and the dataset:

```bibtex
@software{thirumurugan_cad_gnn,
  author = {Kumaran Thirumurugan, Yugendheran},
  title  = {{CAD-GNN}: Graph Neural Networks for CAD Feature Recognition},
  url    = {https://github.com/yugendheran2111/cad-gnn},
  year   = {2026}
}
```

- K. D. D. Willis et al. "Fusion 360 Gallery: A Dataset and Environment for Programmatic CAD
  Construction from Human Design Sequences." SIGGRAPH 2021, arXiv:2010.02392.
- J. G. Lambourne et al. "BRepNet: A topological message passing system for solid models."
  CVPR 2021, arXiv:2104.00706.
- W. Hu et al. "Strategies for Pre-training Graph Neural Networks." ICLR 2020,
  arXiv:1905.12265 (GINE). K. Xu et al. "How Powerful are Graph Neural Networks?"
  arXiv:1810.00826 (GIN).

## Acknowledgements

This project uses the **Fusion 360 Gallery Dataset** by Autodesk AI Lab under its
non-commercial research licence, and builds on PyTorch, PyTorch Geometric, Open CASCADE
Technology (via the CadQuery OCP bindings), VTK/PyVista and Qt for Python.

## License

- **Source code** (`src/`, `scripts/`, `tests/`, configuration and workflows): [MIT](LICENSE).
- **Third-party software and the dataset** keep their own terms:
  [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Results computed on the dataset are
  provided for non-commercial research, with attribution.
- Author: **Yugendheran Kumaran Thirumurugan**.
