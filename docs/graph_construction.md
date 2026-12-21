# Stage 05: PyTorch Geometric graph construction

Every CAD part becomes one `torch_geometric.data.Data` face-adjacency graph. Graphs are
built **lazily** from the Stage 04 feature store (`features_v1.1.0.sqlite`): there is no
STEP import, no feature re-extraction and no second graph cache.

| Module | Purpose |
|---|---|
| `src/cad_gnn/graph/build.py` | `bundle_to_data` (FeatureBundle → Data), `apply_preset`, directed-edge layout |
| `src/cad_gnn/graph/presets.py` | Schema-driven presets (`GRAPH_PRESETS`, `MATCHED_COMPARISON`, `preset_table`) |
| `src/cad_gnn/graph/validate.py` | `validate_graph`, `graph_stats`, `degrees`, `roundtrip_equal` |
| `src/cad_gnn/graph/dataset.py` | `CADGraphDataset`: lazy or in-memory, indexed and by part id, preset-aware |
| `src/cad_gnn/graph/smoke.py` | `TinyGINE` / `gine_smoke_test`: GINEConv forward and backward compatibility check |
| `src/cad_gnn/visualization/graph_plots.py` | CAD geometry and adjacency graph figures |
| `scripts/build_graphs.py` | Full validation, statistics, benchmarks and smoke test (`--limit/--seed/--workers/--resume/--part-id/--all`) |
| `scripts/plot_graphs.py` | The three graph figures |
| `scripts/compare_feature_stores.py` | Validation of the v1.0.0 → v1.1.0 feature regeneration |

## Prerequisite: feature schema v1.1.0

Before graph construction, the Stage 04 angle-spread issue was fixed. `angle_variation` now
uses the circular spread, the shortest arc covering all sample angles. The store was
regenerated and checked against v1.0.0: exactly 17 edges changed and everything else is
identical. Details are in the changelog of `docs/feature_schema.md`.

## Data layout

| Field | Type / shape | Meaning |
|---|---|---|
| `x` | float32 `[N, 28]` | node (face) features, schema column order |
| `edge_index` | int64 `[2, 2E]` | directed edges |
| `edge_attr` | float32 `[2E, 21]` | edge features, copied to both directions |
| `face_id` | int64 `[N]` | canonical Stage 03 face id (= row index, `arange(N)`) |
| `cad_edge_id` | int64 `[2E]` | canonical CAD edge id of each directed edge |
| `x_valid`, `edge_attr_valid` | bool, same shapes | Stage 04 per-value validity masks |
| `num_nodes` | int | explicit face count, so isolated faces are kept |
| `part_id`, `schema_version` | str | identity and feature schema |
| `brepcheck_valid`, `num_shells`, `zero_area_faces`, `color_order_mismatches` | `[1]` tensors | graph-level diagnostic flags (batch to `[num_graphs]`) |

No ground-truth labels are attached; that is Stage 06.

**Field names.** No field name contains `index`, apart from `edge_index`, and none is
`face`, so PyG increments only `edge_index` when batching. `face_id` and `cad_edge_id`
keep their original values.

## Connectivity

* **Nodes:** each canonical CAD face is exactly one node.
* **Edges:** each Stage 04 shared edge is a non-degenerate manifold edge with two distinct
  faces `a < b`. Edge `j` becomes two directed edges:
  * position `2j`: `a → b`;
  * position `2j + 1`: `b → a`.
* **Ordering** follows the Stage 04 canonical edge order (CAD edge id ascending), so it is
  deterministic. The reverse of directed edge `k` is `k ^ 1`, in single graphs and after
  batching.
* **Parallel edges** between the same face pair stay as separate entries with their own
  `cad_edge_id`. No `coalesce`, no `to_undirected`, no deduplication.
* **Never edges:** seam and degenerate edges never create graph edges.
* **No self-loops:** none occur and none are added. GINEConv's update
  `nn((1 + ε)·x_i + Σ_j ReLU(x_j + W·e_ji))` already includes the centre node.
* **Disconnected parts:** isolated faces, zero-edge graphs and disconnected components
  (multi-shell parts) are kept as they are, with no artificial connections.

**Edge symmetry.** The Stage 04 signed turning angle is independent of which face is the
reference, so every edge column is symmetric and is copied unchanged to both directions.
Schema v1.1.0 adds a `directional` flag per column, and the builder would negate such a
column on the reverse edge. No current column sets it. The validator checks
`edge_attr[0::2] == edge_attr[1::2]` on every graph. Stage 04 also found opposite edge
orientations, with zero angle discrepancy, on all 1,181,349 edges.

## Feature presets

Presets select columns by **feature group** at load time. Graph storage is always
full-width, so switching presets needs no rebuild. `edge_index` is always kept.

| Preset | Node dim | Edge dim | Edge mode | Node groups | Edge groups |
|---|---:|---:|---|---|---|
| `full` | 28 | 21 | attributes | all | all |
| `face_only` | 23 | 0 | none | surface_type, face_area, face_scale, face_pose | none |
| `geometry_only` | 16 | 19 | attributes | surface_type, face_area, face_scale | curve_type, edge_dihedral, edge_scale |
| `without_coordinates` | 21 | 21 | attributes | all except face_pose | all |
| `without_edge_attributes` | 28 | 0 | adjacency | all | none |
| `face_only_adjacency` | 23 | 0 | adjacency | as `face_only` | none |
| `face_only_edge_aware` | 23 | 21 | attributes | as `face_only` | all |

**Matched comparisons.** `MATCHED_COMPARISON = (face_only, face_only_adjacency,
face_only_edge_aware)` covers three future models:
* an MLP;
* an adjacency-only GNN;
* an edge-aware GNN.

All three receive the same 23 node columns, so any difference comes from connectivity and
edge attributes alone. The `face_only` columns exclude topology-derived counts, so the MLP
sees no adjacency information at all.

## Validation (`validate_graph`)

**Structure:**
* dtypes and shapes;
* `face_id == arange(N)`;
* node indices in bounds and no self-loops;
* finite `x` and `edge_attr`;
* an even directed-edge count, with `edge_index[:, 0::2] == flip(edge_index[:, 1::2])`;
* identical `cad_edge_id` on both directions, and unique ascending ids;
* forward edges have `a < b`;
* edge attributes are symmetric (directional columns negated).

**Against the source FeatureBundle:**
* `x`, the masks, the CAD edge ids, the face pairs and `edge_attr` are equal;
* the face-pair multiplicity (parallel edges) is unchanged.

**Serialisation:** `torch.save` then `torch.load(weights_only=True)` reproduces every field
exactly.

**Statistics (`graph_stats`):**
* connected components (scipy);
* multigraph degree, counting every CAD edge;
* unique-neighbour degree;
* isolated nodes and parallel-pair statistics.

## Results (full dataset, `results/metrics/graph_summary.json`)

Every graph is valid: **35,680 / 35,680** OK, with 0 serialisation round-trip failures. All
expected totals match exactly:

| | Graphs | Nodes | Undirected CAD edges | Directed edges |
|---|---:|---:|---:|---:|
| expected | 35,680 | 526,069 | 1,181,349 | 2,362,698 |
| built | 35,680 | 526,069 | 1,181,349 | 2,362,698 |

The node and edge totals also equal the Stage 04 `feature_summary.json`.

**Graph size:**

| Per graph | Mean | Median | p99 | Max |
|---|---:|---:|---:|---:|
| Nodes | 14.7 | 9 | 97 | 421 |
| Directed edges | 66.2 | 36 | 516 | 2,214 |

**Node degree:**

| Degree | Mean | Median | Max |
|---|---:|---:|---:|
| Unique-neighbour | 4.41 | 4 | 369 |
| Multigraph | 4.49 | 4 | 369 |

**Isolated nodes and components:**
* There are 52 isolated nodes in 52 graphs: 49 single-face parts (zero-edge graphs) and
  3 faces of inner voids.
* 37 graphs are disconnected (34 with 2 components, 3 with 3). They are exactly the
  multi-shell parts.
* There are 0 self-loops.

**Parallel edges:**
* 6,534 graphs contain parallel edges;
* 17,717 face pairs are joined by more than one CAD edge;
* that adds 20,815 extra CAD edges beyond one per pair;
* the maximum multiplicity is 45;
* there are 1,160,534 distinct adjacent face pairs in total.

**Flags (kept, not excluded):**
* 13 graphs are BRepCheck-invalid;
* 1 graph has zero-area faces (10 masked node values);
* 37 graphs come from multi-shell parts.

All of them are listed in `results/metrics/graph_failures.csv` as warnings; there are no
errors.

**Validation run:** 13 → 100 → all graphs. The full run with 4 workers took 82.8 s for
35,577 graphs. Per graph:

| Step | Mean time |
|---|---:|
| Load (SQLite and `.npz`) | 1.6 ms |
| Build | 1.5 ms |
| Validate and round trip | 4.6 ms |

## Storage and loading throughput

Graphs are built lazily from the feature store, which is the only cache: 225 MB, with
0 bytes of extra graph cache. On 2,000 graphs:

| Access path | Graphs/s |
|---|---:|
| Indexed access, full preset | 455 |
| Indexed access, `face_only` preset | 429 |
| `DataLoader`, `num_workers=0` | 435 |
| `DataLoader`, `num_workers=2` | 96 (Windows spawn and per-batch IPC dominate) |
| `DataLoader`, `num_workers=4` | 54 |
| `in_memory=True`, epoch 1 | 443 |
| `in_memory=True`, epoch 2 | 5,543 |

**Full dataset in memory:** the first pass takes 80.1 s (446 graphs/s). Cached passes take
3.2 s (11,118 graphs/s) and add **655 MB** of process memory.

**Recommendation for Stages 08–10:** use `CADGraphDataset(..., in_memory=True)` with
`num_workers=0`. Worker processes are Windows-safe (the dataset pickles without its SQLite
connection or cache) but slower here.

## GPU smoke test

`TinyGINE` is a test model: a linear input projection from 28 to 64, two
`GINEConv(edge_dim=21)` layers and a linear head. `GINEConv` projects the 21-dimensional
edge attributes to the hidden width internally. The run used one batch of 16 real graphs:
248 nodes and 1,214 directed edges.

* **Hardware:** forward and backward ran on the **GTX 1650**.
* **Gradients:** every parameter got a gradient, and all were finite.
* **Cost:** 0.20 s for the first, un-warmed call, with 18 MB peak memory.

The loss is a label-free dummy; this is a compatibility check, not training.

## Figures

| File | Content |
|---|---|
| `results/plots/cube_graph.png` | Synthetic cube: 6 nodes, 12 shared edges (24 directed), all convex |
| `results/plots/cad_graph_example.png` | `48220_87941c4e_43`: 20 faces (4 plane, 16 B-spline), 54 shared edges |
| `results/plots/parallel_edges_example.png` | `56576_a7275302_0`: 13 faces, 28 shared edges, 8 parallel face pairs drawn as separate arcs |
| `results/plots/graph_size_distribution.png` | Nodes and directed edges per graph |
| `results/plots/node_degree_distribution.png` | Unique-neighbour and multigraph degree |

**How the figures are drawn:**
* **Colours:** face identity, the same colour for a CAD face and its node.
* **Labels:** nodes carry their canonical face ids.
* **Edges:** coloured by Stage 04 convexity, never by operation labels.

**How the real parts were chosen:** in seeded order (seed 42), among parts with a
bounding-box aspect ratio of at most 2.5 and no tiny faces.

**Correspondence check:** before drawing, the re-imported faces must match the stored
bundle in count and in per-face mesh area. The maximum relative area error was 0.18% and
0.43%; the parts are listed in `graph_plot_examples.json`.

Matplotlib's 3D depth sorting is approximate, so some faces can overlap imperfectly.

## Tests

`tests/test_graph.py` has 15 tests:

* **Graph structure:**
  * the cube graph;
  * the directed layout and reverse mapping;
  * parallel edges;
  * zero-edge and isolated-node graphs;
  * disconnected components.
* **Robustness:**
  * corruption detection: self-loop, out-of-bounds index, reverse mismatch, asymmetry,
    non-finite values, odd count, id shape;
  * schema mismatch;
  * negation of directional columns;
  * serialisation round trip.
* **Presets:** every dimension and the matched comparison.
* **Dataset:** indexing and lookup, and the in-memory cache.
* **Batching** with 0 and 2 workers:
  * offsets, `ptr` and `batch`;
  * no cross-graph edges;
  * unchanged ids;
  * `get_example` reconstruction;
  * reverse `k ^ 1` across the batch.
* **GINE smoke tests** on CPU and CUDA.

## Notes for later stages

* **Stage 06 (labels):** align labels per `face_id`, using the colour code and geometric
  checks, never by assuming that face order equals label order. `29833_0ed4880f_0` has
  `color_order_mismatches > 0`.
* **Stage 07:** fit normalisation statistics on training graphs only. Decide there whether
  to keep BRepCheck-invalid parts; their flags are on every graph.
