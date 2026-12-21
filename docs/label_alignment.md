# Ground-truth face label alignment (Stage 06)

Stage 06 maps every canonical OCP face of every part to the original Fusion 360 face index
used by the annotation files, and only then to an operation class:

```
ocp_face_id (graph node, Stage 03 MapShapes order)
    -> fusion_face_id (line of breps/seg/<id>.seg, index in .fidx / timeline_info)
        -> operation class id (segment_names.json)
```

A part receives labels only when this mapping is a **bijection that is uniquely determined
and geometrically supported**. Everything else is quarantined with explicit reasons. All
numbers below were measured on s2.0.1 by `scripts/align_labels.py` and
`scripts/calibrate_alignment.py` (see §8 for the run record).

## Results at a glance (all 35,680 parts)

| | all | train | test |
|---|---:|---:|---:|
| attempted parts | 35,680 | 30,314 | 5,366 |
| **verified parts** | **35,432 (99.30 %)** | 30,103 (99.30 %) | 5,329 (99.31 %) |
| verified faces (labelled graph nodes) | 519,822 / 526,069 | 443,579 | 76,243 |
| quarantined parts | 248 | 211 | 37 |
| quarantined faces | 6,247 | 5,420 | 827 |

| Status | Parts | train | test |
|---|---:|---:|---:|
| `verified_identity` | 35,271 | 29,963 | 5,308 |
| `verified_permutation` | 1 | 1 | 0 |
| `verified_colour_collision_resolved` | 160 | 139 | 21 |
| `verified_geometry_only` | 0 | 0 | 0 |
| `geometry_mismatch` | 230 | 195 | 35 |
| `insufficient_evidence` | 18 | 16 | 2 |
| `unresolved_ambiguity`, `missing_reference`, `count_mismatch`, `graph_mismatch`, `invalid_annotation`, `failed` | 0 | 0 | 0 |

![alignment status](../results/plots/alignment_status.png)

* **Identity mappings:** 35,431 verified parts map every OCP face to the Fusion face of the
  same index (35,271 with unique colours plus 160 whose colour collision geometry resolved
  to the identity).
* **Corrected permutations:** 1 part (`29833_0ed4880f_0`): 12 face-index changes, of which
  **6 change the operation label** (true classes: 1 ExtrudeSide, 2 ExtrudeEnd, 3
  RevolveSide). Naive index-based labelling would have assigned those 6 wrong labels; no
  other verified part has a label change. Index changes and label changes differ because
  several faces share a class.
* **Colour collisions:** 167 parts contain 336 in-range ambiguous faces (Stage 03 counted
  172 parts / 341 faces before range restriction; in five 129-face parts the alternative
  index 129 does not exist). Geometry resolved **160 parts / 322 faces**, all to the
  identity; 7 parts (14 ambiguous faces) are quarantined as `geometry_mismatch`.
* **Colours:** every face of every part carries a decodable, in-range colour (no
  `colour_missing` / `colour_out_of_range` / duplicate colours), so no part needed the
  geometry-only path. The path is implemented and tested synthetically.
* **Structural checks:** 0 count mismatches, 0 annotation issues (labels in range, timeline
  counts, `.fidx` coverage, mesh `.seg = labels[fidx]` on every triangle), 0 graph
  mismatches (the exact Stage 04 recomputation agreed on all 526,069 faces). For every
  verified part the class histogram is unchanged by the mapping and the inverse mapping is
  a permutation.
* **Faces withheld:** 6,247 faces in quarantined parts keep no label. Naive positional
  labels for them exist but cannot be verified against the reference geometry.

### Known problematic part `29833_0ed4880f_0`

Two shells (7 + 5 faces). OCP enumerates the 7-face shell first; Fusion numbered the 5-face
shell first, so the decoded colours are `[5..11, 0..4]`. Result: `verified_permutation`,
`fusion_face_id = [5, 6, 7, 8, 9, 10, 11, 0, 1, 2, 3, 4]`, max pair residual
2.5·10⁻⁴·L, best wrong-pair residual 2.8·10⁻³·L, and **geometry alone yields the same
unique mapping** (`geometry_unique = True`). Forcing the positional (identity)
correspondence is rejected as `geometry_mismatch` (regression test). Naive labels are
wrong on 6 of 12 faces.

> *Figure not published: it renders Fusion 360 Gallery parts (dataset-derived images). Regenerate it locally with `scripts/plot_alignment.py` after downloading the dataset.*

### Verified class distribution

| id | class | verified faces | share | train | test | retained of annotated |
|---|---|---:|---:|---:|---:|---:|
| 0 | ExtrudeSide | 265,389 | 51.05 % | 226,193 | 39,196 | 99.42 % |
| 1 | ExtrudeEnd | 82,416 | 15.85 % | 70,283 | 12,133 | 99.37 % |
| 2 | CutSide | 66,757 | 12.84 % | 57,016 | 9,741 | 98.82 % |
| 3 | CutEnd | 12,135 | 2.33 % | 10,257 | 1,878 | 98.54 % |
| 4 | Fillet | 50,940 | 9.80 % | 44,043 | 6,897 | 96.57 % |
| 5 | Chamfer | 15,138 | 2.91 % | 13,028 | 2,110 | 97.80 % |
| 6 | RevolveSide | 26,623 | 5.12 % | 22,404 | 4,219 | 96.27 % |
| 7 | RevolveEnd | 424 | 0.08 % | 355 | 69 | 97.47 % |

Quarantine removes curved-surface classes slightly more often (Fillet, RevolveSide), which
matches the main failure mode: reference meshes whose curved faces deviate from the STEP
(§9). Per-split numbers: `results/metrics/aligned_class_distribution.csv`.

> *Figure not published: it renders Fusion 360 Gallery parts (dataset-derived images). Regenerate it locally with `scripts/plot_alignment.py` after downloading the dataset.*


## 1. Reference data (verified against the dataset files)

| File | Format (verified) | Used for |
|---|---|---|
| `segment_names.json` | JSON list, index = class id: ExtrudeSide, ExtrudeEnd, CutSide, CutEnd, Fillet, Chamfer, RevolveSide, RevolveEnd | class range and names (8 classes, derived, not hardcoded) |
| `breps/seg/<id>.seg` | one integer class id per line (CRLF), line *k* = **Fusion face index *k*** | ground truth |
| `timeline_info/<id>.json` | `body.faces[k]` (feature uuid + location) and `body.properties.face_count` | structural count check |
| `meshes/<id>.obj` | `v x y z` / `f a b c` (1-based triangles), ~1,000 vertices and ~2,000 triangles per part, watertight, outward winding | independent geometry |
| `meshes/<id>.fidx` | one Fusion face index per OBJ triangle (`"0 \r\n"`) | triangle-to-face association |
| `meshes/<id>.seg` | one class id per OBJ triangle | consistency check: must equal `labels[fidx]` |
| `point_clouds/<id>.xyz/.fidx` | 2,048 points with normals and face index | not used (meshes are denser and exact at vertices) |

**Coordinate system and units.** The dataset documentation states that the meshes are
centred and scaled to fit [−1, 1] and that "the STEP files are scaled by a factor of 10".
OCCT reads the STEP files (declared centimetres) into millimetres (Stage 03). Measured: the
OCP millimetre geometry equals the mesh coordinates × 10 with **no translation**, i.e.
the per-axis bounding-box extent ratio OCP / (10 × mesh) is 1 (0.99999–1.009 over the
calibration parts; the upper tail comes from curved extremes that coarse mesh vertices
miss). `MESH_TO_MM = 10` is applied to the mesh, and every part's ratio is checked
(tolerance 2 %, `scale_tolerance`); a wrong scale is reported as `geometry_mismatch` with
the flag `scale_mismatch`.

**Colour code.** The Fusion exporter stores the Fusion face index *k* as the STEP face
colour: base-256 digits `(k mod 256, k // 256 mod 256, k // 65536)`, each written as the
8-bit value `floor(d·255/256 + 0.5)` (Stage 02, reproduced exactly on every face of 35,679
parts in Stage 03). The code is lossy: digits 128 and 129 share byte 128, so faces with
index ≡ 128 or 129 (mod 256) decode to two candidates. Candidates outside `0..n−1` are
dropped (a 129-face part has no ambiguity), so collisions only matter in parts with at
least 130 faces. Faces without colour, or whose colour decodes outside the part, fall back
to geometry alone (`colour_missing`, `colour_out_of_range` flags).

**Official implementation.** BRepNet assumes `.seg` line *i* labels the *i*-th
`TopologyExplorer` face; `segmentation_file_crosschecker.py` checks counts only.
`face_index_validator.py` decodes the colour with `int(c·256)` per channel (which returns
the byte, not the digit, for digits ≥ 129), scales STEP triangulation points by 0.1, builds
per-face boxes from `.obj` + `.fidx`, and on a colour/position disagreement accepts a face
when its min **or** max box corner lies within 1/10 of the box diagonal. Stage 06 keeps the
same data sources but replaces the box test with surface-level evidence and an explicit
uniqueness proof.

## 2. Modules (`src/cad_gnn/alignment/`)

| Module | Purpose |
|---|---|
| `annotations.py` | OBJ/`.fidx`/`.seg` parsing, `PartAnnotation`, `ReferenceMesh`, structural validation codes |
| `geometry.py` | OCP face tessellation (trimmed faces), vectorised point-to-triangle distances, chord allowances, `pair_evidence` |
| `resolve.py` | frozen `Thresholds`, support test, unique perfect matching, mutual-best check, status rules |
| `align.py` | `align_part`: structural checks, exact graph cross-check, scale check, colour candidates, evidence, resolution, label assignment |
| `batch.py` | crash-isolated worker (Stage 03 `Runner`, ZIP streaming, read-only Stage 04 store) |
| `store.py` | versioned SQLite store (mapping, labels, evidence, diagnostics) |
| `labels.py` | OCP-free `LabelReader` for training code and DataLoader workers |

`CADGraphDataset(..., labels=<alignment store>)` (Stage 05 loader) attaches `y` and
`fusion_face_id` (both `torch.long [N]`) to verified parts only.

## 3. Structural validation (every part)

1. Annotation: labels non-empty and inside the official class range; timeline face count
   = label count; mesh present and non-empty; `.fidx` length = triangle count and values in
   range; every Fusion face owns at least one triangle; mesh `.seg` = `labels[fidx]` for
   every triangle. Violations give `invalid_annotation` or `missing_reference`.
2. Counts: OCP face count = annotated face count = graph node count, otherwise
   `count_mismatch`.
3. **Graph identity (exact).** The worker re-imports the STEP with the Stage 03 code path and
   recomputes the Stage 04 per-face area and centroid with the same function
   (`face_area_centroid`) *before* any tessellation is attached (OCC mass properties of
   some BRepCheck-invalid faces change once a triangulation exists). Every face must agree
   with the stored bundle to 1e-9 (relative area, centroid / L); otherwise `graph_mismatch`.
   This proves OCP face *i* here is node `face_id == i` of the Stage 05 graph.
4. Scale check (above).

## 4. Geometric evidence

**CAD side.** The whole part is tessellated once with `BRepMesh` (linear deflection
5·10⁻⁴·L, angular 0.25 rad; L = part bounding-box diagonal). Each face's triangles cover
only the *trimmed* face, so distances respect holes and outer boundaries, never the
infinite underlying surface. Triangles of REVERSED faces are flipped so normals point
outward.

**Reference side.** The `.obj` triangles of each `.fidx` index, × 10. Mesh vertices lie
on the exact surface; triangle interiors deviate by a chord (sagitta) error on curved
faces.

**Pair evidence** for OCP face *i* and Fusion face *k* (`pair_evidence`), from at most 256
evenly strided triangles per side, area-weighted:

| Term | Samples → target | Notes |
|---|---|---|
| `vert_q` | corners of reference triangles → CAD face *i* | exact surface points |
| `fwd_q` | reference triangle centroids → CAD face *i*, minus chord allowance | covers the whole reference face, including small and curved faces |
| `rev_q` | CAD triangle centroids → reference face *k*, minus the nearest reference triangle's allowance | rejects a small face lying inside a large one |
| `residual` | max of the three 90 % quantiles, ÷ L | robust to the boundary-chord effect on < 10 % of the area |
| `normal_cos` | area-weighted mean cos(reference normal, outward CAD normal) | rejects back-to-back thin-wall faces |
| `area_ratio` | reference area / CAD area | diagnostic |

The **chord allowance** of a reference triangle is the larger of two sagitta estimates,
each `0.25 · ℓ · angle` (the sagitta is ≈ ℓ·angle/8; factor 2 margin), where ℓ is the
longest edge: (a) the largest normal angle to its same-face neighbours in the reference
mesh, and (b) the largest angle between the exact CAD normals at its three corners
(captures strips one triangle wide, such as fillets, where neighbours share a normal).
Planar faces get zero allowance, so large flat triangles do not loosen the test.

**Candidate pairs.** All pairs whose boxes overlap within `max_residual·L` plus every
colour candidate. A pair whose exact vertices already put its quantile above
`max_residual` is rejected early by a conservative test (it can never be supported), so
early rejection never changes a decision.

## 5. Mapping resolution (`resolve.py`)

1. **Supported pair:** `residual ≤ max_residual` and `normal_cos ≥ min_normal_cos`.
2. **Candidates** `F_i = C_i ∩ G_i` (colour ∩ geometry). *Tiered:* if some colour
   candidate fits within `strict_residual`, only the strict fits are kept; the looser
   `max_residual` applies only when no candidate fits strictly (reference-mesh deviation).
   A face without usable colour has `C_i` = all faces.
3. **Unique perfect matching** of `F` (Hopcroft–Karp via SciPy), proven unique by the
   absence of alternating cycles (strongly connected components of the residual digraph).
   If faces can be re-assigned: `unresolved_ambiguity`. No minimum-cost assignment is used
   as proof.
4. **Mutual best:** each accepted pair must have the smallest residual among all supported
   pairs in its row and column; otherwise colour and geometry disagree:
   `geometry_mismatch`.
5. Diagnostics: whether geometry *alone* (`G`) has a unique perfect matching
   (`geometry_unique`), the per-face best alternative residual, and a
   `geometry_deviation:<n>` flag for accepted pairs above `strict_residual`.

Labels are never used to choose a correspondence. They enter only the structural check
(mesh `.seg` vs `.seg`) and the final assignment `y[i] = labels[fusion_face_id[i]]`.

| Status | Meaning |
|---|---|
| `verified_identity` | colour code unique and equal to the canonical position for every face; geometry confirms |
| `verified_permutation` | colours unique but not the identity; mapping verified |
| `verified_colour_collision_resolved` | some faces had two in-range colour candidates; geometry selected one, uniquely |
| `verified_geometry_only` | some faces had no usable colour; geometry alone determined them uniquely |
| `unresolved_ambiguity` | several bijections remain |
| `missing_reference` | no reference mesh |
| `count_mismatch` | OCP / annotation face counts differ |
| `graph_mismatch` | the re-import does not reproduce the Stage 04/05 face geometry |
| `insufficient_evidence` | a face has no reference triangles or no CAD tessellation |
| `geometry_mismatch` | a face has no supported colour candidate, colour and geometry disagree (not mutual-best), or wrong scale |
| `invalid_annotation` | malformed or inconsistent label files |
| `failed` | import or worker exception |

BRepCheck validity, multiple shells and zero-area flags are recorded alongside but never
change the alignment status; inclusion is a Stage 07 decision.

## 6. Tolerances and calibration (train parts only)

Calibration used **1,000 seeded training parts only** (`--calibration 1000`, seed 42;
no test part). Reference pairs: in 995 of them the colour code is unique and equal to the
canonical position for every face, giving **13,466 presumed-correct pairs** `(i, i)` and
**87,468 evaluated wrong pairs** `(i, k ≠ i)`: neighbours, coplanar and back-to-back
faces whose boxes overlap (all other pairs are farther apart than the support threshold).

| Quantity (fraction of L) | Correct pairs | Wrong pairs |
|---|---|---|
| residual median / 90 % / 99 % | 1.7·10⁻⁸ / 2.3·10⁻⁴ / 7.4·10⁻⁴ | (normals agreeing) 1 %: 3.3·10⁻³, 10 %: 1.3·10⁻², median 7.9·10⁻² |
| residual 99.9 % / max | 1.26·10⁻² / 3.6·10⁻² | minimum 1.5·10⁻⁵ |
| `normal_cos` | 0.1 %: 0.86, 1 %: 0.95 | 96.6 % of wrong pairs below 0.5 |

![calibration](../results/plots/alignment_calibration.png)

**Frozen thresholds** (`resolve.THRESHOLDS`, version 1.0):

| Threshold | Value | Justification |
|---|---|---|
| `strict_residual` | 0.003·L | 4× the 99 % quantile of correct pairs; below it lie only 29 wrong pairs with agreeing normals (0.03 %) |
| `max_residual` | 0.02·L | keeps correct pairs of reference meshes that deviate from the STEP (99.9 % quantile 0.0126) supported; wrong pairs it admits are handled by colour, the strict tier, uniqueness and mutual-best |
| `min_normal_cos` | 0.5 | removes 96.6 % of wrong pairs, including all thin-wall back faces (cos ≈ −1); 99.99 % of correct pairs are above it |
| residual quantile | 90 % | the boundary-chord effect of coarse reference polygons affects < 10 % of a face's area |
| `scale_tolerance` | 2 % | observed ratio 0.99999–1.009 on calibration parts |
| graph identity | 1e-9 | same code and input: exact agreement expected (observed 0 on all calibration parts) |

At these thresholds, on calibration pairs: 8 correct pairs (0.06 %, in 4 parts) are
unsupported and 717 wrong pairs (0.82 %, in 81 parts) are supported, which is why support
alone never decides. The calibration parts end as 991 `verified_identity`, 5
`verified_colour_collision_resolved`, 3 `geometry_mismatch`, 1 `insufficient_evidence`.

**Freeze record.** Threshold values were set from training parts (a 60-part prototype,
then the 1,000-part calibration) before the full run and were not changed afterwards. Two
decision-*rule* changes were made after looking at runs that included test parts, without
consulting any labels: (1) the strict tier (§5.2), after 11 colour-collision parts in the
known-ambiguous set (train and test) stayed ambiguous because neighbouring strip faces fit
within the loose tolerance while the correct pairs fit with residual ≈ 0; (2) a CAD
triangle budget (100,000 per part; coarser re-mesh, flagged `coarse_tessellation`) after a
3-face test part with a 355,780-triangle B-spline face timed out. Both are disclosed here;
the calibration and every stored result were recomputed with the final code.


## 7. Label attachment

For verified parts, `CADGraphDataset(feature_store, labels=alignment_store)` adds

| Field | Type | Meaning |
|---|---|---|
| `y` | `torch.long [N]` | `y[i] = original_operation_labels[fusion_face_id[i]]` |
| `fusion_face_id` | `torch.long [N]` | original Fusion face index of node *i* |
| `face_id` | (Stage 05) | canonical OCP face id, unchanged |

All Stage 05 tensors and presets are unchanged; Fusion ids, colours and alignment
diagnostics never enter `x` or `edge_attr`. The default part list becomes the verified
parts; requesting an unverified part raises `UnverifiedPartError`. PyG batching
concatenates `y` and `fusion_face_id` without offsets (neither name contains `index`).
Tests check the label values per graph after batching, `get_example` round trips and class
histograms.

## 8. Run record

| Run | Parts | Workers | Time | Result |
|---|---:|---:|---:|---|
| synthetic + regression tests | | | | `tests/test_alignment.py` (22 tests, all pass) |
| calibration (train only) | 1,000 | 6 | 308 s, then 7 re-runs | see §6 |
| benchmark, 100 seeded train parts | 100 | 3 | 36.7 s (2.73 parts/s) | 100 `verified_identity` |
| benchmark, same parts | 100 | 6 | 33.1 s (3.02 parts/s) | 100 `verified_identity` |
| known problematic + colour-ambiguous | 173 | 6 | 181 s | 160 collision-resolved, 5 identity, 1 permutation, 7 mismatch |
| full dataset (`--all --resume`) | 35,507 | 6 | 10,728 s (2 h 59 min, 3.31 parts/s) | |
| final-code re-runs (timeout, > 100k triangles, insufficient evidence) | 22 | 4 | 160 s | identical statuses for the 18 insufficient-evidence parts |

Per-part worker time: median 0.74 s, 90 % 4.1 s, 99 % 15.0 s, max 195 s (evidence
dominates; STEP import median 0.04 s). The machine saturates at about 5–6 workers; more
workers barely help (CPU-bound NumPy distance kernels). Store:
`data/processed/alignment/alignment_v1.0.sqlite`, **194 MB** (130 MB compressed blobs with
mappings, labels, per-face evidence and the sparse evidence of all 4,313,616 evaluated pairs).

```powershell
python scripts/align_labels.py --part-id 29833_0ed4880f_0          # single part
python scripts/align_labels.py --known --workers 6                   # problematic + ambiguous
python scripts/align_labels.py --calibration 1000 --workers 6        # train-only calibration
python scripts/calibrate_alignment.py                                # calibration report
python scripts/align_labels.py --all --workers 6 --resume            # full run (~3 h)
python scripts/align_labels.py --export-only                         # reports from the store
python scripts/plot_alignment.py                                     # PyVista figures
```

## 9. Geometric verification statistics (verified parts)

| Per verified face (519,822) | median | 90 % | 99 % | 99.9 % | max |
|---|---:|---:|---:|---:|---:|
| final pair residual (·L) | 1.5·10⁻⁸ | 2.3·10⁻⁴ | 6.6·10⁻⁴ | 6.5·10⁻³ | 1.99·10⁻² |

* Best alternative (wrong) pair per face: 0.1 % quantile 7.0·10⁻⁴·L, 1 % 3.4·10⁻³·L,
  median 3.7·10⁻²·L.
* `normal_cos` of accepted pairs: minimum 0.50, 0.1 % quantile 0.78, 1 % 0.94, median 1.0.
* Area ratio reference / CAD: median 1.000, 1 %–99 % range 0.90–1.02 (coarse chords
  under-estimate curved areas; diagnostic only).
* `geometry_deviation` flag (an accepted pair above the strict tolerance): 700 verified
  parts, 1,744 faces. Their mappings are unique and mutual-best but the reference mesh
  deviates from the STEP by up to 2 % of L; Stage 07 may treat them separately.
* Geometry alone determines the mapping uniquely for **33,048** verified parts. For 2,384
  (thin slivers, coplanar strips, deviations) geometry admits alternatives and the colour
  code is needed: those mappings are colour-proposed and geometrically consistent
  (supported, unique, mutual-best) rather than geometry-determined.
* Scale ratio OCP / (10 × mesh): median 1.0000000; 12 parts differ by 2–21 % and are
  quarantined (`scale_mismatch`).

## 10. Quarantined parts (`results/metrics/alignment_failures.csv`)

| Status / reason | Parts |
|---|---:|
| `geometry_mismatch`: some faces have no supported candidate at all | 170 |
| `geometry_mismatch`: colour candidate unsupported, another face fits | 25 |
| `geometry_mismatch`: not mutual-best (colour and geometry disagree) | 23 |
| `geometry_mismatch`: mesh scale ratio outside 2 % | 12 |
| `insufficient_evidence`: an OCP face has no tessellation | 18 |

Inspected examples show genuine reference/STEP discrepancies, not tolerance artefacts:
in `100112_bc0a563a_3` the exact distance from reference vertices to the trimmed STEP
faces is < 5·10⁻⁷ mm on every planar face but 0.40–0.76 mm (up to 2.7 % of L) on every
curved face; in `131442_1512d9ff_10` a cylinder's reference radius differs by 0.229 mm on
every vertex. Quarantined parts have 1–160 faces (median 16).

**Independent flags.** BRepCheck validity is not part of the status: 12 of the 13
BRepCheck-invalid parts are verified (`25815_0e853ad9_27` is a `geometry_mismatch`); all 37
multi-shell parts are verified (36 identity, 1 permutation); the part with two Stage 04
zero-area faces (`103443_7f94acd4_6`) is verified. Those two faces have a negative OCC
surface integral (−2.04 mm²) but tessellate to 5.39 mm² and match their reference faces.
Inclusion is decided in Stage 07.

## 11. Known limitations

* The reference mesh is the only independent geometry; parts whose mesh deviates from the
  STEP are quarantined rather than guessed (248 parts, 0.70 %).
* Thresholds are relative to the part diagonal, so very small faces in large parts are
  discriminated mainly by the colour code; such cases carry `geometry_nonunique`.
* `geometry_deviation` and `coarse_tessellation` (2 verified parts) mark weaker geometric
  evidence; they are recorded per part for Stage 07.

