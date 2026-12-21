# Dataset card: Fusion 360 Gallery Segmentation Dataset as used by CAD-GNN

This card describes how this project uses a third-party dataset. **The dataset is not
included in this repository** and must be downloaded from its official source under its
own licence. Measured details are in [dataset.md](dataset.md),
[label_alignment.md](label_alignment.md) and
[dataset_preparation.md](dataset_preparation.md).

## Source and version

| | |
|---|---|
| Dataset | Fusion 360 Gallery Dataset, Segmentation subset, version **s2.0.1** (Autodesk AI Lab) |
| Official repository | https://github.com/AutodeskAILab/Fusion360GalleryDataset (see `docs/segmentation.md` there) |
| Archive | `s2.0.1.zip`, 3,326,258,457 bytes; integrity verified by S3 ETag and zip CRC (see [dataset.md](dataset.md)) |
| Content | 35,680 single-body parts: STEP and Autodesk SMT B-Reps, per-B-Rep-face labels, meshes with face indices, point clouds |
| Licence | Fusion 360 Gallery Dataset Licence: non-commercial research only. See [licensing_and_attribution.md](licensing_and_attribution.md). |

`scripts/download_dataset.py` fetches the archive from the official location and verifies
it. Nothing from the dataset is redistributed by this project.

## Label taxonomy

There are eight per-face modelling-operation classes. The class ids are the dataset's own,
from `segment_names.json`.

| ID | Class | Meaning (from the dataset's `docs/segmentation.md`) |
|---|---|---|
| 0 | ExtrudeSide | side face of an additive extrude |
| 1 | ExtrudeEnd | start/end cap face of an additive extrude |
| 2 | CutSide | side face of a subtractive (cut) extrude |
| 3 | CutEnd | start/end face of a cut extrude |
| 4 | Fillet | fillet face |
| 5 | Chamfer | chamfer face |
| 6 | RevolveSide | side face of a revolve |
| 7 | RevolveEnd | start/end face of a revolve |

Labels describe the operation recorded in the designer's Fusion 360 timeline. Several
modelling histories can produce the same final geometry, so a label is not the only
possible explanation of a face.

## Counts

| Stage | Parts | Faces | Source |
|---|---:|---:|---|
| Original dataset | 35,680 | 526,069 | [dataset.md](dataset.md) |
| Official split, original | train 30,314 / test 5,366 | | `train_test.json` |
| Labels verified on imported STEP faces | 35,432 (99.30 %) | 519,822 | [label_alignment.md](label_alignment.md) |
| Quarantined by alignment (with reasons) | 248 | 6,247 | [label_alignment.md](label_alignment.md) |
| Excluded for failing BRepCheck after alignment | 12 | | [dataset_preparation.md](dataset_preparation.md) |
| **Eligible (primary dataset)** | **35,420** | **519,469** | [dataset_preparation.md](dataset_preparation.md) |

The 260 excluded parts are 221 from official train and 39 from official test.

## Label alignment

Labels are stored in Fusion's face order. OpenCascade may enumerate the faces of the same
STEP file in a different order. Labels are therefore attached only where the mapping
`OCP face → Fusion face → class` is shown to hold:

1. The STEP colour code proposes candidate Fusion face indices.
2. Each candidate is checked against the dataset's reference mesh. The checks are distances
   to the trimmed CAD face, chord-aware tolerances and outward-normal agreement.
3. Only a unique, mutual-best bijection is accepted. Everything else is quarantined with a
   reason.

One part has reversed shell numbering. There, naive index-based labels would be wrong on 6
of its 12 faces, so face order is never assumed.

## Quality filtering

The inclusion policy (v1.0) is in `configs/config.yaml → quality`.
- **Excluded:** quarantined parts, and parts that fail BRepCheck.
- **Flagged but kept:** parts with a higher geometry residual or coarse tessellation.
- **Strict-quality subset:** the parts without those flags (34,720 parts). It exists for
  sensitivity analysis only.

## Splits (frozen, v1.0)

| Split | Parts | Faces | Rule |
|---|---:|---:|---|
| Train | 27,085 | 398,964 | official train minus validation |
| Validation | 3,008 | 44,317 | about 10 % of official train, grouped by design and exact-duplicate geometry, stratified by class, seed 42 |
| Official test | 5,327 | 76,188 | official test ∩ eligible; **not modified** |

- **Checks:** no part appears in more than one split, and re-splitting reproduces the
  manifests byte for byte.
- **Part-id lists:** `data/splits/*.json`. Each manifest is fingerprinted with the SHA-256
  of its sorted part ids.
- **Normalisation:** statistics and class weights were fitted on train only.

## Design overlap and duplicate audit

The official split was **not made by design**:
- 88 % of official test parts (4,699 / 5,327) share a source design with a train or
  validation part.
- 293 test parts have an exact-geometry duplicate there.

As instructed, the official partition was kept. To compensate:

- **Validation** has no design or exact-duplicate overlap with train. It is the stricter
  in-distribution estimate and the only basis for model selection.
- **Unseen-design subset.** These are test parts whose source design is absent from train
  and validation, with no exact-geometry duplicate there: 628 candidates by design id, minus
  32 duplicates, gives **596 parts and 11,165 faces**. It is reported next to every official
  result.
- **Further subsets** for sensitivity checks:
  - duplicate-free (no exact-geometry duplicate in train or validation): 5,034 parts;
  - strict-quality: 5,219 parts.

## Class balance (official test faces)

| Class | Faces |
|---|---:|
| ExtrudeSide | 39,187 |
| ExtrudeEnd | 12,128 |
| CutSide | 9,721 |
| CutEnd | 1,878 |
| Fillet | 6,897 |
| Chamfer | 2,110 |
| RevolveSide | 4,198 |
| RevolveEnd | 69 |

RevolveEnd is about 0.08 % of faces in every split: 320 train, 35 validation and 69 test
faces.

## Research-integrity notes

- **Stage 06 disclosure.** Two alignment rules were added after inspecting geometry runs
  that included official test parts:
  - the strict-residual tier for colour collisions;
  - the 100k-triangle budget with coarse re-meshing.

  No operation labels were used for these decisions. The numeric thresholds were
  calibrated on training parts, and every part was re-aligned with the final code.
- **Test access.** The official test split was evaluated once, after model selection,
  under a frozen and hash-verified plan.

## Licensing of derived files

Derived artefacts include the feature store, label stores, split lists, trained weights and
renders of dataset parts. Each has its own redistribution constraints; see
[licensing_and_attribution.md](licensing_and_attribution.md). None of them is cleared for
public redistribution by this project.
