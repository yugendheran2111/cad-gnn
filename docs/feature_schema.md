# Stage 04: Geometric node and edge features

Feature schema **v1.1.0** (fingerprint `cb94412066442fdc`): **28 face (node) columns** and
**21 shared-edge columns**, all `float32`, computed per part from the Stage 03
`BRepTopology` without any dataset-wide statistics.

| Module | Purpose |
|---|---|
| `src/cad_gnn/features/schema.py` | Versioned schema: columns, order, units, transforms, missing values, groups, presets, fingerprint |
| `src/cad_gnn/features/geometry.py` | OCP evaluation: surface/curve types, bounding box, areas, interior samples, oriented normals/curvatures, dihedral samples |
| `src/cad_gnn/features/extract.py` | `extract_features(topo) -> FeatureBundle`, `classify_convexity` |
| `src/cad_gnn/features/bundle.py` | `FeatureBundle` (arrays + masks + diagnostics), validation, `.npz` (de)serialisation |
| `src/cad_gnn/features/store.py` | Versioned SQLite feature store with schema guard, resume, streaming reads |
| `src/cad_gnn/features/batch.py` | Worker task `process_features` for the Stage 03 crash-isolated `Runner` |
| `scripts/extract_features.py` | CLI: `--limit/--seed/--workers/--resume/--part-id/--all/--stage03-unusual/--export-only` |

## Inputs that are never features

Ground-truth labels, STEP colours (including the Fusion face-index colour code), face/edge
ids, file names and annotation files are never used as features. Colours are read only to
keep the Stage 03 reader path (canonical face order) and to log a face-order diagnostic.
A schema test checks that no column name refers to labels, colours, ids or files.

## Conventions

* **Units**: OCCT geometry is in millimetres (STEP centimetres × 10). Raw dimensional
  values are kept only in diagnostics; every model column is dimensionless, a unit vector,
  a flag, a one-hot or a `log1p` count.
* **Part length scale** `L` is the diagonal of the tight axis-aligned bounding box
  (`BRepBndLib.AddOptimal`, exact geometry, no tolerance enlargement). `L` changes when the
  part is rotated, so columns that use it are **not** rotation-invariant.
* **Outward normal** is the surface normal `D1U × D1V`, negated when the face orientation
  (composed through solid and shell, as Stage 03 stores it) is `REVERSED`. Faces of
  inner shells (voids) therefore point into the void, away from the material. Tests check
  this on a box with an internal void.
* **Principal curvature sign**: positive means convex relative to the outward normal
  (sphere `+1/R`, convex fillet `+1/r`, hole wall `-1/r`). OCCT's own sign is the
  opposite for forward faces and is converted.
* **Signed normal-turning angle** across a shared edge between faces `a < b`:

  `θ = atan2(((n_a × n_b) · t_a), n_a · n_b)`

  where `t_a` is the unit edge tangent in the direction the edge is traversed in face `a`'s
  boundary. Material lies to the left of `t_a` when viewed against `n_a`.
  * `θ > 0` is **convex**, `θ < 0` is **concave**, `θ = 0` is tangent.
  * The interior dihedral angle is `π − θ`.
  * Using face `b` as reference (`t_b = −t_a`) gives the same `θ`. The extractor checks
    this on every edge: the edge orientations in the two faces must be opposite, and
    `max_ref_discrepancy_rad` records any difference.

  Neither the stored edge orientation nor the face order changes the value.

## Face representative point (trimmed surfaces)

The UV-box midpoint and the centre of mass are **not** assumed to lie on the face.

1. Classify a 7 × 7 UV grid inside the face's UV bounds with `BRepTopAdaptor_FClass2d`
   and keep the IN points. Order them by interior-ness (IN neighbours), then by distance
   to the grid centre.
2. If no point is IN, repeat with a 21 × 21 grid.
3. If the fine grid also fails, triangulate the face locally (`BRepMesh`). Use triangle
   UV centroids, largest triangle first, and accept only those the classifier reports IN.
4. Take the first candidate with a defined normal and curvature. If none has a curvature,
   use the first with a normal (`curvature_valid = 0`). If nothing works, set
   `normal_valid = 0`.

The grid avoids UV-bound rows and columns, so sphere and cone poles (degenerate edges) and
periodic seams are never sampled exactly. Which method was used is recorded in
`sample_method`.

## Shared-edge dihedral sampling

**Graph edges** are exactly the Stage 03 `manifold` edges: non-degenerate, with two
distinct incident faces. Every parallel edge between the same face pair is kept as its own
row. Seam and degenerate edges are excluded but stay visible:
* per-face `log_num_seam_edges`;
* per-part metadata (`num_seam_edges`, `num_degenerate_edges`).

**Sampling.** The edge is sampled at fractions 0.1, 0.3, 0.5, 0.7 and 0.9 of its parameter
range, so endpoints are never used. If both faces are planes, a single sample at 0.5 is
enough, because the angle is constant.

**Normals at each sample:**
* Each face's `(u, v)` comes from the p-curve of the edge instance oriented within that
  face.
* If the edge is not SameParameter, or the p-curve point is more than
  `max(10·tol, 1e−6·L)` away from the 3D point, the point is projected onto the surface
  instead (`ShapeAnalysis_Surface`).
* Samples with an undefined normal are skipped.

**Aggregation:**
* `θ_mean` is the circular mean of the valid samples.
* `angle_variation = circular_spread(θ_i)/π`: the shortest arc covering all sample angles
  (`2π − largest circular gap`). For example, +179° and −179° give 2°, not 358°.
* The convexity class uses tolerance `ε = 1°`:
  * **smooth**: every `|θ_i| ≤ ε` (`tangent = 1`);
  * **convex**: `θ_mean > ε` and no `θ_i < −ε`;
  * **concave**: the mirror image of convex;
  * **unknown**: otherwise (the sign changes along the edge), or no valid sample
    (`dihedral_valid = 0`).

## Feature groups and invariance

| group | entity | columns | invariance | optional |
|---|---|---:|---|---|
| `surface_type` | face | 11 | invariant | no |
| `face_area` | face | 1 | invariant | no |
| `face_scale` | face | 4 | bbox_normalised | no |
| `face_pose` | face | 7 | coordinate_dependent | yes |
| `face_topology` | face | 5 | topological | yes |
| `curve_type` | edge | 9 | invariant | no |
| `edge_dihedral` | edge | 9 | invariant | no |
| `edge_scale` | edge | 1 | bbox_normalised | no |
| `edge_topology` | edge | 2 | topological | yes |

**Invariance classes:**
* **invariant**: unchanged under translation, rotation and uniform scale.
* **bbox_normalised**: unchanged under translation and uniform scale, but depends on
  rotation through the axis-aligned box.
* **coordinate_dependent**: global-frame vectors. They are translation- and
  scale-invariant and rotate with the part.
* **topological**: incidence counts only.

**Presets** (`SCHEMA.preset(name)` returns node and edge column indices):

| Preset | Node columns | Edge columns | Contents |
|---|---:|---:|---|
| `all` | 28 | 21 | Every column |
| `face_only` | 23 | 0 | No topology and no edges; the strict Stage 08 MLP |
| `pose_free` | 21 | 21 | Drops global-frame centroids and normals |
| `invariant` | 12 | 18 | Similarity-invariant groups only |

## Face (node) columns

| # | column | group | transform | missing |
|---:|---|---|---|---|
| 0–10 | `surf_{plane, cylinder, cone, sphere, torus, bezier, bspline, revolution, extrusion, offset, other}` | surface_type | one-hot (`BRepAdaptor_Surface.GetType`) | never |
| 11 | `area_fraction` | face_area | area / total part area | 0 + mask |
| 12 | `area_over_diag2` | face_scale | area / L² | 0 + mask |
| 13 | `curv_min_scaled` | face_scale | asinh(k_min · L) | 0 + `curvature_valid=0` |
| 14 | `curv_max_scaled` | face_scale | asinh(k_max · L) | 0 + `curvature_valid=0` |
| 15 | `curvature_valid` | face_scale | flag | never |
| 16–18 | `centroid_{x,y,z}` | face_pose | (area centroid − bbox centre) / L | 0 + mask |
| 19–21 | `normal_{x,y,z}` | face_pose | outward unit normal at the representative point | 0 + `normal_valid=0` |
| 22 | `normal_valid` | face_pose | flag | never |
| 23 | `log_num_edges` | face_topology | log1p(distinct edges, incl. seam/degenerate) | never |
| 24 | `log_num_neighbors` | face_topology | log1p(distinct adjacent faces) | never |
| 25 | `log_num_wires` | face_topology | log1p(wires) | never |
| 26 | `log_num_inner_loops` | face_topology | log1p(wires − outer wire) | never |
| 27 | `log_num_seam_edges` | face_topology | log1p(distinct seam edges) | never |

## Shared-edge columns

| # | column | group | transform | missing |
|---:|---|---|---|---|
| 0–8 | `curve_{line, circle, ellipse, hyperbola, parabola, bezier, bspline, offset, other}` | curve_type | one-hot (`BRepAdaptor_Curve.GetType`) | never |
| 9 | `sin_angle` | edge_dihedral | sin(θ_mean) | 0 + `dihedral_valid=0` |
| 10 | `cos_angle` | edge_dihedral | cos(θ_mean) | 0 + `dihedral_valid=0` |
| 11–14 | `convexity_{convex, concave, smooth, unknown}` | edge_dihedral | one-hot | never (unknown is explicit) |
| 15 | `tangent` | edge_dihedral | flag, equal to `convexity_smooth` | 0 when invalid |
| 16 | `angle_variation` | edge_dihedral | circular spread of θ samples / π (v1.1.0) | 0 + `dihedral_valid=0` |
| 17 | `dihedral_valid` | edge_dihedral | flag | never |
| 18 | `length_over_diag` | edge_scale | arc length / L | 0 + mask |
| 19 | `closed_loop` | edge_topology | start vertex = end vertex | never |
| 20 | `log_parallel_edges` | edge_topology | log1p(shared edges of the same face pair − 1) | never |

**Diagnostics** (float64, physical units, never model inputs):
* **Faces:** `area_mm2`, `centroid_*_mm`, `point_*_mm`, `point_u/v`, `k_min/max_per_mm`,
  `sample_method`, `orientation` and the raw local counts.
* **Edges:** `length_mm`, `theta_mean/min/max_rad`, `num_samples`, `num_valid_samples`,
  `orientation_opposite`, `max_ref_discrepancy_rad`, `same_parameter`,
  `uv_projection_used`, `mid_*_mm`, `tolerance_mm`, `theta_spread_rad` (v1.1.0).
  `theta_min/max_rad` stay linear extremes on (−π, π].

## Missing values and numerical safety

* **Masking:** a measurement that cannot be made is stored as `0` with `valid = False` in
  the bundle's per-column mask (`node_valid`, `edge_valid`). Normals, curvatures and
  dihedrals also have model-visible flag columns. Nothing is imputed silently.
  `FeatureBundle.validate()` checks that masked values are exactly 0.
* **Guards:**
  * faces with area ≤ 1e−12 mm² are masked;
  * edges with length ≤ 1e−9 mm are masked;
  * a part with `L ≤ 1e−9` or zero total area fails with `feature_failed` and gets no
    bundle.
* **Precision:** values are computed in float64 and converted to float32 once. After
  masking, any non-finite value is a part-level error.
* **No dataset-wide scaling.** Training-split normalisation is Stage 07.

## FeatureBundle and cache

**Layout.** `FeatureBundle` holds:
* `part_id`, schema version and fingerprint;
* `face_ids` (= `arange(n)`, the canonical Stage 03 face order);
* `node_features`, `node_valid`, `node_diagnostics`;
* `edge_ids` (canonical CAD edge ids, ascending) and `edge_faces` (`(a, b)`, `a < b`);
* `edge_features`, `edge_valid`, `edge_diagnostics`;
* JSON `metadata`: counts, bbox, `L`, BRepCheck flag, sample methods, timings.

**Correspondence.** Row `i` is face `i`; row `j` is CAD edge `edge_ids[j]`. Parts with zero
shared edges and isolated faces are preserved. Graph construction (Stage 05) needs only
`edge_faces` and the matrices, with no geometry re-extraction.

**Storage.** Bundles are stored as compressed `.npz` blobs in a single SQLite file,
`data/processed/features/features_v1.1.0.sqlite`, rather than 35,680 small files on the
exFAT drive. The store:
* writes the schema version and fingerprint on creation and refuses to open under a
  different schema (`SchemaMismatchError`);
* writes each part atomically with `INSERT OR REPLACE` and commits every 200 parts;
* streams bundles back one at a time.

BRepCheck-invalid parts are kept and flagged (`brepcheck_valid = False` in metadata and in
`feature_failures.csv`) for the Stage 07 inclusion decision.

## Tests

`tests/test_features.py` (45 tests: 36 from v1.0.0 plus 9 for v1.1.0) uses synthetic geometry:

* **Shapes:**
  * box: exact areas and edge lengths, axis-aligned outward normals, θ = 90°;
  * cylinder: curvature `1/r`, seam excluded, circular edges closed;
  * sphere: area `4πR²`, an isolated face, zero shared edges;
  * through-hole: wall curvature `−1/r`, inner loops, normal pointing into the hole;
  * L-block: one concave edge with θ = −90°, coplanar joins smooth;
  * box with void: inner-shell normals and concave void edges;
  * filleted block: fillet surface `+1/r`, tangent transitions with θ ≈ 0;
  * chamfered block: 45° convex edges;
  * two-solid compound: no cross-solid edges;
  * open single face;
  * parallel shared edges: two edges between the same face pair, both kept.
* **Invariance:**
  * opposite edge orientations, with zero reference discrepancy;
  * translation and uniform-scale invariance of every model column;
  * rotation behaviour by group: invariant and topological groups unchanged, curvature
    invariant, `L` changes, normals rotate by `R`.
* **Integrity:** float32, finite values, masks, deterministic repeats, the `.npz` round
  trip, shared edges equal to the Stage 03 manifold edges, the store round trip, the
  schema guard and the convexity rules.

`tests/test_extract_features.py` (7 tests) covers:
* the worker task on ZIP input, including a failed import;
* the crash-isolated `Runner` with the feature task;
* a STEP round trip matching direct extraction;
* four real Stage 03 unusual parts: two shells with face-order mismatch, BRepCheck-invalid,
  triangulation fallback, and the largest part. These are skipped if the dataset is absent.

## Dataset results

Full extraction (2026-12-12, regenerated for v1.1.0): **35,680 / 35,680 parts OK**
(`full_dataset_complete: true`). All counts and rates below are identical in v1.0.0 and
v1.1.0; only `angle_variation` changed (see the changelog).
Measured values are in `results/metrics/feature_summary.json` and
`results/metrics/feature_statistics.csv`.

### Consistency with Stage 03

All counts match exactly, per part and in aggregate:

| Count | Total | Parts differing from Stage 03 |
|---|---:|---:|
| Faces | 526,069 | 0 |
| Shared edges (= manifold edges) | 1,181,349 | 0 |
| Seam edges | 68,012 | 0 |
| Degenerate edges | 2,306 | 0 |

There are 0 face-count mismatches against the labels. Edge orientations were opposite on
all 1,181,349 shared edges, and the angle from face `b` never differed from the angle from
face `a` (maximum discrepancy 0.0).

### Categories

| Surface type | Faces | Share | Area share |
|---|---:|---:|---:|
| plane | 317,987 | 60.4% | 63.6% |
| cylinder | 131,236 | 24.9% | 27.5% |
| bspline | 46,861 | 8.9% | 5.0% |
| torus | 14,415 | 2.7% | 1.5% |
| cone | 10,889 | 2.1% | 1.9% |
| sphere | 4,681 | 0.9% | 0.6% |
| bezier, revolution, extrusion, offset, other | 0 | 0 | 0 |

| Curve type | Shared edges | Share | Convex | Concave | Smooth | Unknown |
|---|---:|---:|---:|---:|---:|---:|
| line | 764,251 | 64.7% | 518,299 | 133,149 | 112,793 | 10 |
| circle | 297,666 | 25.2% | 206,806 | 29,506 | 61,179 | 175 |
| bspline | 108,319 | 9.2% | 86,733 | 11,248 | 9,778 | 560 |
| ellipse | 11,113 | 0.9% | 7,720 | 1,848 | 1,031 | 514 |
| **all** | 1,181,349 | | 819,558 (69.4%) | 175,751 (14.9%) | 184,781 (15.6%) | 1,259 (0.11%) |

Hyperbola, parabola, Bézier, offset and other curves never occur. The categories exist
in the schema for robustness and for other datasets. The turning-angle histogram
(`edge_convexity_distribution.png`) peaks at +90°, −90°, 0° and ±45°.

### Missing and invalid measurements

Every face got a valid interior sample. Sample methods across all faces:

| Method | Faces |
|---|---:|
| Coarse grid | 521,031 |
| Fine grid | 4,699 |
| Triangulation | 311 |
| Boundary offset | 28 |

The boundary-offset stage was added after the first full pass, when those 28 faces in 22
parts got no normal. They are thin planar slivers, such as a valid 0.05 mm-wide annulus
(r = 10 / 9.949 mm) that neither grid nor the mesh hit. The 22 parts were re-extracted;
no other value changed.

| Measurement | Invalid |
|---|---|
| Face normal | 0 |
| Face curvature | 0 |
| Face area (masked) | 2 faces (3.8e−6), in `103443_7f94acd4_6` |
| Edge dihedral | 0 |
| Edge length | 0 |
| Edge convexity unknown | 1,259 edges (0.107%) in 273 parts |

**Unknown convexity** is mostly near-tangent ellipse and B-spline joins whose angle
straddles the 1° tolerance along the edge. One example is a torus–torus join in
`93023_5f7a8333_0`, where θ runs from 0.2° to 1.35°.

**Projection:** 3,307 edges used UV projection instead of the p-curve, because the edge
was not SameParameter or the p-curve point lay too far from the 3D point.

**Non-finite model values:** 0.

### Other findings

* **Parts with special structure:**
  * 49 parts have no shared edges and 52 have isolated faces; all are preserved.
  * 37 multi-shell parts are flagged in `feature_failures.csv`.
  * 13 BRepCheck-invalid parts are flagged (`brepcheck_invalid_parts_flagged`), not
    removed.
* **Length scale:** `L` ranges from 14.3 to 34.6 mm (median 25.1). The maximum,
  34.64 mm = 20·√3, means the dataset parts are already normalised to fit a 2 cm cube.
  Part-local normalisation remains in place for other inputs, such as the Stage 12 bracket.

### Speed and cache

* **Throughput:** the full run took 692.8 s with 5 workers (51.5 parts/s). On a 1,000-part
  benchmark:

  | Workers | Parts/s |
  |---:|---:|
  | 3 | 29.3 |
  | 5 | 39.8 |
  | 6 | 40.5 |

  The 100-part sample was dominated by worker start-up.
* **Worker time per part:**
  * total: mean 79.8 ms, median 47.7 ms, max 1.73 s;
  * read: mean 27.7 ms;
  * features: mean 47.7 ms, of which face properties take 15.1 ms.
* **v1.1.0 regeneration:** 851.7 s with 5 workers (41.9 parts/s), slower because other
  work ran alongside it.
* **Cache:** `features_v1.1.0.sqlite` is 225 MB, holding 163.2 MB of compressed bundles
  (mean 4.6 KB per part).

### Known issues

* **Fixed in v1.1.0: angle wrap near ±180°.** v1.0.0 computed `angle_variation` linearly,
  so it reached about 2 on knife-like edges whose θ straddles ±180°.
* **Tangent flag:** `tangent` duplicates `convexity_smooth`. It is kept as the explicitly
  requested flag.

## Changelog

### v1.1.0 (2026-12-12)

**Changes:**
* `angle_variation` uses the circular spread.
* New edge diagnostic `theta_spread_rad`.
* New schema field `FeatureSpec.directional`; no current column is directional.

**Why patching was ruled out.** The v1.0.0 cache stores only `θ_min`, `θ_max` and `θ_mean`
per edge, not the per-sample angles, so the value could not be recomputed in place.

**Which edges could change.** If the linear spread is at most π, the internal gaps sum to
at most π. The wrap gap is then the largest gap, so the circular spread equals the linear
spread. Only edges with a linear spread above π can change, and for those the
intermediate samples are needed. The whole store was therefore regenerated into
`features_v1.1.0.sqlite`, and the v1.0.0 store was kept until validation passed.

**Validation.** `scripts/compare_feature_stores.py` compared all 35,680 parts and wrote
`results/metrics/feature_migration_v1.0.0_to_v1.1.0.json`:
* every array except `angle_variation` is bit-identical;
* exactly **17 edges in 12 parts** changed, all with a v1.0.0 linear spread above π;
* 105,256 further edges differ only by float rounding (at most 7.3e−12) from computing
  the same spread a different way;
* every new value equals `theta_spread_rad/π` and is never larger than the old value.

For example, edge 26 of `104081_05ba54fa_0` (θ from −179.9° to 179.7°) went from 1.998 to
0.0024, a spread of 0.43°. The v1.0.0 store was deleted after this check passed.

**Tests:** 9 regression tests cover wraparound, ±180°, ordinary angles, identical angles,
single samples, multiple samples and spreads above 180°.

