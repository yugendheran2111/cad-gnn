# Documentation map

## Start here

| Document | Contents |
|---|---|
| [quickstart.md](quickstart.md) | installation (CPU or CUDA), viewer, bracket demo, queries, exports, tests |
| [system_architecture.md](system_architecture.md) | inference and research pipelines, modules, viewer process model |
| [model_card.md](model_card.md) | intended use, architecture, inputs and outputs, performance, failure modes, deployment |
| [dataset_card.md](dataset_card.md) | source, taxonomy, counts, alignment, filtering, splits, design overlap |
| [limitations.md](limitations.md) | what the results do not show |
| [reproducibility.md](reproducibility.md) | frozen versions, full pipeline commands, demo package test, CI |
| [troubleshooting.md](troubleshooting.md) | common errors and fixes |
| [licensing_and_attribution.md](licensing_and_attribution.md) | dataset licence, redistribution constraints, citations, open decisions |
| [release_checklist.md](https://github.com/yugendheran2111/cad-gnn/blob/main/docs/release_checklist.md) | owner decisions, public inventory, hygiene checks |
| [environment.md](environment.md) | development environment, versions, technical decisions |

## Stage reports (measured details)

| Stage | Document |
|---|---|
| 02 Dataset acquisition and statistics | [dataset.md](dataset.md) |
| 03 B-Rep topology | [brep_topology.md](brep_topology.md) |
| 04 Geometric features | [feature_schema.md](feature_schema.md) |
| 05 Face-adjacency graphs | [graph_construction.md](graph_construction.md) |
| 06 Verified label alignment | [label_alignment.md](label_alignment.md) |
| 07 Quality filtering, splits, normalisation | [dataset_preparation.md](dataset_preparation.md) |
| 08 Face-only MLP baseline | [mlp_baseline.md](mlp_baseline.md) |
| 09 Edge-aware GINE model | [gine_model.md](gine_model.md) |
| 10 Ablation study (validation) | [ablation_study.md](ablation_study.md) |
| 10 Final held-out evaluation | [final_evaluation.md](final_evaluation.md) |
| 11 Interactive viewer | [viewer.md](viewer.md) |
| 12 Natural-language queries | [natural_language_queries.md](natural_language_queries.md) |
| 12 Custom mounting bracket | [mounting_bracket.md](mounting_bracket.md) |
| 14 Technical animation | [animation.md](animation.md) |

## Terminology

- **Official test split:** the dataset's published test parts that are eligible: 5,327
  parts, 76,188 faces.
- **Unseen-design subset:** official test parts whose source design is absent from train
  and validation, and that have no exact-geometry duplicate there: 596 parts, 11,165 faces.
- **Validation split:** about 10 % of official train, grouped by design. It is used for all
  model selection.
- **Experiment D / edge-aware GINE / FaceGINE:** the deployed architecture. "Seed 42" is the
  deployed checkpoint.
- **Score:** the softmax output of the model. It is uncalibrated and is not a probability of
  correctness.
