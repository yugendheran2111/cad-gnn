# CAD-GNN: Graph Neural Networks for CAD Feature Recognition

<p class="hero-tagline"><strong>From a STEP file to the modelling operation behind every
face.</strong> CAD-GNN turns a B-Rep solid into a face-adjacency graph and classifies each
face (extrude, cut, fillet, chamfer, revolve) with an edge-aware graph neural network.</p>

![CAD-GNN: original bracket, face graph, message passing, predicted operations](../assets/animations/CAD-GNN-demo.gif)

<div class="kpi" markdown>
<div><strong>0.735</strong><span>test macro-F1, edge-aware GINE (official split, 3 seeds)</span></div>
<div><strong>+43.9 %</strong><span>relative test macro-F1 over a face-only MLP (0.511)</span></div>
<div><strong>0.719</strong><span>test macro-F1 on 596 unseen-design parts</span></div>
<div><strong>35,787</strong><span>trainable parameters</span></div>
</div>

!!! info "What this website is"
    This site documents the project: method, data handling, experiments and results. It does
    **not** run the desktop 3D viewer or live inference. Those run locally on your machine
    (see [Quickstart](quickstart.md)); the trained weights are not distributed.

## The problem

A STEP file stores only the final shape. Which faces are holes, pockets, fillets or
chamfers, the design intent downstream engineering needs for manufacturability checks,
defeaturing before CAE meshing, cost estimation and design reuse, is gone. A face alone is
ambiguous: a planar face can be an extrusion end, a pocket floor or a chamfer. Its
neighbours and the edges it shares with them decide. CAD-GNN models that context directly.

## Pipeline

```mermaid
flowchart LR
    A["STEP file"] --> B["B-Rep topology<br/>OpenCascade"]
    B --> C["Face-adjacency graph<br/>23 node + 21 edge features"]
    C --> D["Edge-aware GNN<br/>3 × GINEConv"]
    D --> E["Per-face classification<br/>8 operations"]
    E --> F["Desktop 3D viewer<br/>rule-based queries"]
```

## Results at a glance

Mean ± SD over three seeds on the Fusion 360 Gallery Segmentation Dataset (s2.0.1).
**Validation** numbers selected the architecture; the **official test** split was evaluated
once, afterwards, under a frozen plan.

| Model | Validation macro-F1 | Test macro-F1 | Unseen-design test macro-F1 |
|---|---:|---:|---:|
| Face-only MLP | 0.492 | 0.511 ± 0.005 | 0.483 ± 0.003 |
| Adjacency-only GIN | 0.663 | 0.668 ± 0.005 | 0.608 ± 0.010 |
| **Edge-aware GINE (deployed)** | **0.742** | **0.735 ± 0.002** | **0.719 ± 0.022** |

Test accuracy of the deployed architecture: 0.816 ± 0.004.
Details: [Ablation study](ablation_study.md) · [Final evaluation](final_evaluation.md).

![Ablation on the validation split](../assets/readme/gallery/ablation_comparison.png)

## Where to go next

| If you want to… | Read |
|---|---|
| understand the system | [Architecture](system_architecture.md) · [Model card](model_card.md) |
| see how labels were verified | [Verified label alignment](label_alignment.md) · [Dataset card](dataset_card.md) |
| see the features | [Geometric features](feature_schema.md) · [Face-adjacency graphs](graph_construction.md) |
| run it locally | [Quickstart](quickstart.md) · [Reproducibility](reproducibility.md) |
| know what the results do not show | [Limitations](limitations.md) |

![Animation thumbnail: original, graph and predicted bracket](../assets/animations/CAD-GNN-thumbnail.png)

*The demo part is an original mounting bracket generated for this project (not from the
dataset). It has no verified labels, so no accuracy is claimed for it.*

---

Author: **Yugendheran Kumaran Thirumurugan** · Code: MIT ·
Data: [Fusion 360 Gallery Dataset](https://github.com/AutodeskAILab/Fusion360GalleryDataset),
non-commercial research licence ([licensing](licensing_and_attribution.md)).
