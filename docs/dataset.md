# Dataset: Fusion 360 Gallery Segmentation Dataset (s2.0.1)

All figures below were measured by `scripts/inspect_dataset.py` on 2026-12-12. Machine-readable
versions are in `results/metrics/`. **Full-dataset** and **sample-only** statistics are labelled
separately.

## 1. Source, version and license
| Item | Value |
|---|---|
| Official repository | https://github.com/AutodeskAILab/Fusion360GalleryDataset ([docs/segmentation.md](https://github.com/AutodeskAILab/Fusion360GalleryDataset/blob/master/docs/segmentation.md)) |
| Version | **s2.0.1** (main segmentation release: B-Rep + mesh + point cloud) |
| Archive URL | `https://fusion-360-gallery-dataset.s3.us-west-2.amazonaws.com/segmentation/s2.0.1/s2.0.1.zip` |
| Archive size | 3,326,258,457 bytes (3.33 GB), Last-Modified 2021-12-02 |
| Integrity | S3 multipart ETag `ca3f3f1fe53cee9707e6d8afeac82a4a-397` recomputed locally (397 × 8 MiB MD5 parts) ✔; zip CRC test of all members ✔ |
| Extracted | 356,803 files, 16.73 GB, in `data/raw/s2.0.1/`; extracted tree verified complete against the archive listing |
| License | Fusion 360 Gallery Dataset License: **non-commercial research only**; no redistribution of the full dataset; attribute "Fusion 360 Gallery Dataset". No login or click-through required. |

Not used: the reconstruction (`r1.0.1`) and assembly datasets, and the legacy `s1.0.0` (no STEP).
The *extended STEP* variant (`s2.0.1_extended_step.zip`, 42,912 STEP files, 506 MB) has
STEP only: no meshes, so no `.fidx`, which Stage 06 uses for alignment checks.
`scripts/download_dataset.py --variant extended_step` can fetch it if needed later.

### Reproducing the download
```powershell
.\.venv\Scripts\python.exe scripts\download_dataset.py           # resumable download, verify, extract
.\.venv\Scripts\python.exe scripts\download_dataset.py --info    # show source/size/disk only
.\.venv\Scripts\python.exe scripts\download_dataset.py --archive D:\path\s2.0.1.zip   # manual archive
.\.venv\Scripts\python.exe scripts\inspect_dataset.py            # EDA + validation artefacts
```
The downloader uses HTTP Range requests with retries, skips a download that is already
present, writes `<archive>.verified.json` after verification so it never re-hashes, and
extracts with path-traversal checks. Already-extracted files are skipped, and a
`.s2.0.1.extracted.json` marker prevents repeated extraction.

> **Storage note.** `F:` is exFAT, where directory lookups are linear. With 35,680 files per
> folder, file opens cost ~35 ms (≈350 ms under concurrent writes) and extraction ran at
> ~20–100 files/s (≈2.5 h). The inspection therefore reads annotations from the
> verified archive (`ZipSource`, byte-identical) by default (~30 s instead of tens of
> minutes). `--source directory` reads the extracted tree instead. For later stages, an NTFS
> volume would be much faster. Stage 07 should cache processed graphs in a few large files.

## 2. Directory structure
```
data/raw/s2.0.1/
├── segment_names.json          # 8 class names (JSON list, index = class id)
├── train_test.json             # official split {"train": [...], "test": [...]}
├── Fusion 360 Gallery Dataset Public License.docx
├── breps/step/<id>.stp         # 35,680 B-Rep solids, STEP (coordinates x10 vs meshes)
├── breps/smt/<id>.smt          # 35,680 B-Rep solids, Autodesk Shape Manager text
├── breps/seg/<id>.seg          # 35,680 per-B-Rep-face labels   <- ground truth used here
├── meshes/<id>.obj|.seg|.fidx  # 35,680 each: mesh, per-triangle label, per-triangle face index
├── point_clouds/<id>.xyz|.seg|.fidx   # 35,680 each: 2048 points, labels, face index
└── timeline_info/<id>.json     # 35,680 per-face feature provenance (body.faces[])
```
**Annotation format** (`breps/seg/<id>.seg`): ASCII, one integer class id per line
(CRLF line endings), one line per B-Rep face, in Fusion face order.
**Part id** format: `<design>_<hash>_<body>`, e.g. `100027_258e3965_0`. Several bodies can
come from one design (the `<design>_<hash>` prefix).

## 3. Class mapping (official, from `segment_names.json`)
| id | name | meaning (docs/segmentation.md) |
|---|---|---|
| 0 | ExtrudeSide | side face of an additive extrude |
| 1 | ExtrudeEnd | start/end cap face of an additive extrude |
| 2 | CutSide | side face of a subtractive (cut) extrude |
| 3 | CutEnd | start/end face of a cut extrude |
| 4 | Fillet | fillet face |
| 5 | Chamfer | chamfer face |
| 6 | RevolveSide | side face of a revolve |
| 7 | RevolveEnd | start/end face of a revolve |

## 4. Full-dataset statistics (all 35,680 parts)
- Parts: **35,680**, with 35,680 STEP, `.seg`, SMT, timeline, OBJ and FIDX files each.
- Validation issues: **0**. Every part has exactly one STEP and one label file, parseable
  labels in range 0–7, a timeline face count equal to the label count, membership in exactly
  one split, and no duplicates.
- Labelled faces: **526,069**.
- Faces per part: min 1, max 421, mean 14.74, median 9, std 18.90, p95 44, p99 97.

| id | class | faces | % | train | test | parts containing |
|---|---|---:|---:|---:|---:|---:|
| 0 | ExtrudeSide | 266,947 | 50.74 | 227,452 | 39,495 | 32,155 |
| 1 | ExtrudeEnd | 82,937 | 15.77 | 70,714 | 12,223 | 32,097 |
| 2 | CutSide | 67,554 | 12.84 | 57,755 | 9,799 | 9,441 |
| 3 | CutEnd | 12,315 | 2.34 | 10,411 | 1,904 | 5,271 |
| 4 | Fillet | 52,749 | 10.03 | 45,655 | 7,094 | 7,317 |
| 5 | Chamfer | 15,478 | 2.94 | 13,297 | 2,181 | 3,112 |
| 6 | RevolveSide | 27,654 | 5.26 | 23,353 | 4,301 | 4,080 |
| 7 | RevolveEnd | 435 | 0.08 | 362 | 73 | 234 |

The classes are severely imbalanced (RevolveEnd is 0.08%). This makes macro-F1 the right
primary metric and may need class weighting in Stages 08/09.

![class distribution](../results/plots/class_distribution.png)
![faces per part](../results/plots/faces_per_part.png)

## 5. Official splits
| split | parts | labelled faces |
|---|---:|---:|
| train | 30,314 | 448,999 |
| test | 5,366 | 77,070 |

Train/test overlap: 0 parts. **There is no official validation split.** Stage 07 will carve
one from train, grouped by part. Grouping by design prefix is also worth considering, since
bodies of the same design may be near-duplicates. The documentation quotes 30,459/5,399, but
those figures match the older 35,858-part release; the shipped `train_test.json` is
authoritative.

## 6. Sample validation (sample-only: 10 random parts, seed 42)
| part | split | STEP faces | labels | timeline | mesh fidx faces | match | colour code = STEP order |
|---|---|---:|---:|---:|---:|---|---|
| 138700_ab763a46_205 | train | 5 | 5 | 5 | 5 | ✔ | ✔ |
| 114115_c8d87d22_4 | train | 53 | 53 | 53 | 53 | ✔ | ✔ |
| 28460_6e893e21_0 | train | 6 | 6 | 6 | 6 | ✔ | ✔ |
| 24676_0fd4cd03_0 | train | 9 | 9 | 9 | 9 | ✔ | ✔ |
| 23682_efa5429b_3 | train | 7 | 7 | 7 | 7 | ✔ | ✔ |
| 144306_9718737a_0 | train | 6 | 6 | 6 | 6 | ✔ | ✔ |
| 137008_280092b2_3 | train | 6 | 6 | 6 | 6 | ✔ | ✔ |
| 134701_673c9053_1 | train | 3 | 3 | 3 | 3 | ✔ | ✔ |
| 51603_034939eb_13 | train | 8 | 8 | 8 | 8 | ✔ | ✔ |
| 115633_19214a15_2 | train | 9 | 9 | 9 | 9 | ✔ | ✔ |

All 10 load as a single solid with OCP. The unique-face count (`TopExp.MapShapes`) equals the
label count in **10/10** parts. An extra, non-random check of the three largest parts
(421, 371 and 364 faces) also matched 3/3. All 13 checked parts are from the train split
(the random draw contained no test parts).

## 7. Face ordering and label alignment: findings and Stage 06 strategy
**Official method.** BRepNet (`pipeline/extract_brepnet_data_from_step.py`) assumes that
`.seg` line *i* labels the *i*-th face from OCC's `TopologyExplorer` (de-duplicated
`TopExp_Explorer` order, equal to `TopExp.MapShapes` order). Its
`segmentation_file_crosschecker.py` checks only that the counts agree. Its
`face_index_validator.py` goes further: it reads a per-face **colour** that the Fusion
exporter wrote into each STEP face to encode the Fusion face index, compares that with the
STEP order, and on disagreement falls back to comparing each face's bounding box with the
bounding box of its mesh triangles (`meshes/<id>.obj` + `.fidx`, tolerance 1/10 of the
face-box diagonal).

**Colour code (verified here).** The index *k* is split into base-256 digits
(`k%256`, `k//256%256`, `k//65536`). Each digit *d* is stored as
`byte = floor(d·255/256 + 0.5)`, written to STEP as `byte/255` (R, G, B). This model reproduces
**every** face colour of the 13 checked parts exactly
(`cad_gnn.cad.step_io.encode_face_index`). The code is **lossy**: digits 128 and 129 both
give byte 128, so faces whose index is ≡ 128 or 129 (mod 256) are ambiguous from colour alone
(0 such faces in the random sample, 8 in the three largest parts). BRepNet's decoder
(`int(c·256)`) returns the byte rather than the index. It therefore disagrees for low digits
≥ 129 and relies on its bounding-box fallback.

**Result on checked parts.** In all 13 parts, every STEP face's colour equals
`encode(position in TopExp.MapShapes order)`, so the OCP face order is consistent with the
Fusion order that the labels use.

**Equal counts alone do not prove alignment.** The Stage 06 pipeline must, for every part:
1. Load the STEP with OCP, require one solid, and enumerate faces with `TopExp.MapShapes`.
2. Require #faces == #labels == timeline `face_count` == number of unique `.fidx` values.
3. Read the face colours (XCAF) and require `stored_colour(i) == encode_face_index(i)` for
   every face. On failure, map faces by decoded colour; ambiguous candidates (128/129) are
   resolved geometrically.
4. Geometric cross-check, independent of colour: scale the STEP by 1/10 and apply the
   mesh's bbox centring/scaling, then compare each STEP face's triangulated bbox (and
   centroid/area) with the bbox of the `.obj` triangles carrying the same `.fidx` index.
   Flag faces outside tolerance. Optionally compare per-triangle `.seg` with the B-Rep label
   of its face.
5. Exclude and log parts that fail any check, with a reason code. Report counts per split.
   Never silently realign.

Not implemented yet (Stage 06): the geometric cross-check and the dataset-wide colour check.

## 8. Missing or invalid data
None found among the 35,680 parts: no missing STEP or label files, no malformed or
out-of-range labels, no duplicates, no split overlap, no unsplit parts, and no
timeline/label count mismatches. Per-part status is in
`results/metrics/dataset_manifest.csv` (`status` column; not tracked in Git, 11.7 MB).
STEP-level validity (OCC load, single solid) has been checked only for the 13 parts above;
the full check belongs to Stage 03.

## 9. Artefacts
| file | content | tracked |
|---|---|---|
| `results/metrics/dataset_summary.json` | all statistics above, plus directory structure | ✔ |
| `results/metrics/class_distribution.csv` | per-class counts and % (overall, train, test) | ✔ |
| `results/metrics/sample_validation.csv` | 10 random + 3 largest parts | ✔ |
| `results/metrics/dataset_manifest.csv` | one row per part: paths, split, counts, status | ✗ (size) |
| `results/plots/class_distribution.png`, `faces_per_part.png` | EDA plots | ✔ |
