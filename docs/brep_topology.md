# STEP import and B-Rep topology (Stage 03)

All numbers were measured by `scripts/validate_topology.py` on 2026-12-12 over **all 35,680
parts** of Fusion 360 Gallery Segmentation s2.0.1. Machine-readable results are in
`results/metrics/topology_*` and `results/plots/topology_distribution.png`.

## 1. Modules (`src/cad_gnn/cad/`)
| module | purpose |
|---|---|
| `step_reader.py` | `read_step(path, with_colors=False) -> StepImport`: STEP import via `STEPControl_Reader`, or via `STEPCAFControl_Reader` + XCAF when face colours are needed; units; error handling |
| `topology.py` | `extract_topology(shape, part_id, face_colors) -> BRepTopology`: ordered entities, incidence, adjacency, edge classification |
| `topology_checks.py` | `validate_topology(topo, expected_face_count) -> ValidationReport`: fatal errors vs warnings, BRepCheck validity and diagnostics |
| `batch_validation.py` | crash-isolated process-pool runner, per-part worker, SQLite result store |
| `step_io.py` | Stage 02 helpers (now built on `read_step`) and the Fusion face-index colour code |

## 2. Import (`read_step`)
- Raises `StepReadError` for a missing file, a failed read, no transferable roots or a null
  shape. Never returns a partial result.
- **No healing, sewing, merging, simplification or reordering.** The shape is returned exactly as
  transferred, with its locations and orientations.
- With `with_colors=True`, every XCAF free shape is kept. More than one is wrapped in a
  compound (no geometry merge, recorded as a warning). The surface colour of each face is read
  in canonical face order. Compounds, solids, shells and open shapes are all accepted.
- **Units:** `StepImport.file_length_units` holds the declared units, `system_length_unit_mm`
  OCCT's target unit (mm), and `length_scale_to_mm` the conversion that OCCT applied.
  All 35,680 files declare **centimetre**, so OCCT scales coordinates by 10 into mm. This is the
  cause of the documented "STEP ×10" offset against the meshes.

## 3. `BRepTopology` API (for Stage 04+)
```python
from cad_gnn.cad.step_reader import read_step
from cad_gnn.cad.topology import extract_topology
from cad_gnn.cad.topology_checks import validate_topology

imp = read_step(path, with_colors=True)                     # StepImport (live OCP shape)
topo = extract_topology(imp.shape, part_id, imp.face_colors)
report = validate_topology(topo, expected_face_count=len(labels))
```
| attribute | type | meaning |
|---|---|---|
| `faces`, `edges`, `vertices` | `list[TopoDS_*]` | unique entities in canonical order; Python id = list index |
| `num_solids`, `num_shells`, `num_wires`, `num_compounds` | `int` | unique counts |
| `face_orientations` | `list[int]` | orientation of each face in the shape (0 FORWARD, 1 REVERSED) |
| `occurrences` | `list[EdgeOccurrence]` | every edge use by a face: `face, edge, wire, orientation, is_seam` |
| `face_edges` | `list[list[int]]` | distinct edges of each face (first-occurrence order) |
| `edge_faces` | `list[list[int]]` | distinct faces of each edge (ascending) |
| `edge_vertices` | `list[(int, int)]` | first/last vertex ids (equal for closed edges) |
| `edge_kind` | `list[str]` | `manifold`, `boundary`, `seam`, `degenerate`, `non_manifold`, `free` |
| `edge_is_seam`, `edge_is_degenerate` | `list[bool]` | raw flags |
| `adjacency` | `list[(a, b, edge)]` | one entry per shared edge, `a < b`; parallel edges kept (multigraph) |
| `face_neighbors` | `list[list[int]]` | distinct neighbouring faces (simple graph view) |
| `face_colors` | `list[rgb or None]` | XCAF colours in face order (Fusion index code) |
| `summary()`, `mappings()`, `to_arrays()` | | flat stats; JSON mappings; picklable numpy index arrays |

**Indexing.** Faces, edges and vertices come from `TopExp.MapShapes` into
`TopTools_IndexedMapOfShape`: first-encounter order of a depth-first traversal, with keys
compared by `IsSame` (same TShape and location, orientation ignored), so each entity appears
once. OCP indices are **1-based** (`FindIndex` returns 0 for "absent", which raises
`TopologyError`); Python ids are `ocp_index - 1`. Re-importing the same file gives identical
ids (tested). **This face order is the canonical order for every later stage.** It is not
assumed to equal the label order: see §6.

**Edge classification** uses the number of *distinct* incident faces. Degenerate edges
(`BRep_Tool.Degenerated`, e.g. poles) never connect faces. A seam edge (closed on its face,
used FORWARD and REVERSED by that face) has one distinct face and never creates a
self-neighbour. Boundary edges have one face and are not seams. Non-manifold edges have ≥ 3
faces, and every pair becomes adjacent. Distinct edges shared by the same face pair stay
separate `adjacency` entries; Stage 05 must keep them as parallel graph edges.

## 4. Validation (`validate_topology`)
**Errors (fatal):** no faces; mapping length mismatch; index out of range; duplicate edge in
`face_edges`; face→edge / edge→face / occurrence incidence disagreement; self-neighbour;
asymmetric adjacency; adjacency entry not backed by its edge; face count ≠ label count.
**Warnings (usable):** no solid; several solids; open boundary edges; non-manifold or free
edges; repeated non-seam occurrences; isolated faces; uncoloured faces; BRepCheck invalid
(with per-status counts). Open or non-solid shapes are never rejected for that alone.
A matching face count does **not** confirm label alignment.

## 5. Synthetic tests (`tests/test_topology.py`, all passing)
| model | verified |
|---|---|
| box | 6 faces / 12 edges / 8 vertices; each face has 4 distinct neighbours; 12 unique undirected adjacencies; each edge has 2 distinct faces; closed, BRepCheck-valid |
| cylinder | 1 seam edge used twice (F + R) by the lateral face; no self-neighbour; lateral face adjacent to both caps |
| sphere | 2 degenerate + 1 seam edge, no adjacency, closed |
| block with through-hole | 7 faces; 2 faces with inner loops (2 wires); hole face has 2 neighbours; valid |
| compound of 2 boxes | 12 faces, 2 solids, no cross-solid adjacency, `multiple_solids` warning |
| split cylinder face | 2 faces sharing **2 distinct edges**, kept as 2 adjacency entries |
| general-fuse touching boxes | 1 non-manifold edge with 4 faces, warning only |
| single open face | 4 boundary edges; `no_solid` warning, not an error |
| STEP round trip | identical summary and index arrays over repeated imports; units `millimetre` |
| XCAF colour round trip | Fusion colour code written and read back: 0 mismatches |
| missing / empty / garbage STEP | `StepReadError` |
| validator | detects self-neighbour, asymmetric adjacency, inconsistent incidence, face-count mismatch |
Batch runner (`tests/test_validate_topology.py`): ZIP and directory sources, failed import,
SQLite store, simulated native crash → `crashed`, hung task → `timeout`, all other parts complete.

## 6. Full-dataset results (35,680 / 35,680 attempted)
| metric | value |
|---|---|
| imported / failed imports | **35,680 / 0** (100%) |
| validation errors | 0 |
| face count ≠ label count | **0** |
| single solid / closed / manifold | 35,680 / 35,680 / 35,680 |
| BRepCheck valid | 35,667 (13 invalid: face `UnorientableShape` ×10, `IntersectingWires` ×3, `InvalidImbricationOfWires` ×3 entities) |
| multiple shells (inner voids) | 37 parts (3 with an isolated void face) |
| single-face parts | 49 |
| colour code = face order | 35,679 parts; **1 mismatch**: `29833_0ed4880f_0` |
| faces with ambiguous colour (128/129) | 341 in 172 parts |

| per part | min | mean | median | max | total |
|---|---:|---:|---:|---:|---:|
| faces | 1 | 14.74 | 9 | 421 | 526,069 |
| edges | 1 | 35.08 | 18 | 1,107 | 1,251,667 |
| vertices | 1 | 22.84 | 12 | 738 | 814,892 |
| adjacent face pairs | 0 | 32.53 | 17 | 1,107 | 1,160,534 |
| max face degree | 0 | 9.18 | 5 | 369 | – |

Edge kinds (all parts): manifold 1,181,349; seam 68,012 (in 19,877 parts); degenerate 2,306 (944
parts); boundary 0; non-manifold 0; free 0. **6,534 parts** contain face pairs joined by
several distinct edges (17,717 such pairs), so the graph is a multigraph.

**Colour/face-order mismatch.** In `29833_0ed4880f_0` (2 shells), OCCT enumerates the
7-face shell first, but the colour code shows that Fusion numbered the 5-face shell first. The
OCP order is a rotation of the label order (decoded colours `[5..11, 0..4]`). The face count
matches (12 = 12), yet order-based labels would be wrong for **every** face. The
colour decode gives an unambiguous permutation, so Stage 06 must align through the colour code,
plus the geometric check for the 128/129 ambiguity, never by order alone.

The BRepCheck-invalid parts are imported unchanged with consistent topology; whether to keep
them is a Stage 07 decision (listed in `topology_failures.csv`).

![topology distribution](../results/plots/topology_distribution.png)

## 7. Performance
| setting | result |
|---|---|
| 100 parts (+3 largest), 1/2/4/6 workers | 10.7 / 8.9 / 9.9 / 11.8 s, dominated by worker start-up (OCP import from exFAT `.venv`) |
| 1,000 parts, 1/3/5/6 workers | 49.7 / 19.0 / 17.0 / 17.3 s, saturating at ≥ 3 workers |
| **full run, 4 workers** | **465.7 s for 35,680 parts (76.6 parts/s)** |
| per-part worker time (mean / median / max) | 35.6 / 24.8 / 680 ms: XCAF read 28.7 ms, topology 1.4 ms, checks incl. BRepCheck 4.3 ms |

STEP members are streamed from the verified ZIP into one reusable temporary file per worker
on the local temp drive; the run directory is deleted afterwards. Workers are recycled every
500 tasks, with one task in flight per worker. A crash or timeout kills the pool, records the
culprit and re-runs the other in-flight parts one at a time.

```powershell
python scripts/validate_topology.py --limit 10                  # 10 seeded parts + 3 largest
python scripts/validate_topology.py --all --workers 4 --resume  # full / resume
python scripts/validate_topology.py --part-id 29833_0ed4880f_0
python scripts/validate_topology.py --export-only               # regenerate outputs from SQLite
```

## 8. Representative mappings: `24676_0fd4cd03_0` (sample part, train)
A hexagonal prism with a cylindrical through-hole. Labels: faces 0–6 ExtrudeSide, 7–8 ExtrudeEnd.
9 faces, 21 edges, 14 vertices, 11 wires; 20 manifold edges + 1 seam; colours = face order.

| face | edges | neighbours | note |
|---|---|---|---|
| 0 | 0, 1, 2 | 7, 8 | cylindrical hole; seam edge 0 used R + F |
| 1 | 3, 4, 5, 6 | 2, 6, 7, 8 | prism side |
| 2 | 7, 6, 8, 9 | 1, 3, 7, 8 | prism side |
| 3 | 10, 9, 11, 12 | 2, 4, 7, 8 | prism side |
| 4 | 13, 12, 14, 15 | 3, 5, 7, 8 | prism side |
| 5 | 16, 15, 17, 18 | 4, 6, 7, 8 | prism side |
| 6 | 19, 18, 20, 4 | 1, 5, 7, 8 | prism side |
| 7 | 19, 3, 7, 10, 13, 16, 1 | 0–6 | end face, outer hexagon + inner circle (2 wires) |
| 8 | 20, 17, 14, 11, 8, 5, 2 | 0–6 | opposite end face (2 wires) |

Full mappings, including oriented occurrences: `results/metrics/topology_example.json`.

## 9. Notes for later stages
- Stage 04: compute oriented quantities (e.g. dihedral convexity) per `EdgeOccurrence`; skip
  degenerate edges; treat seams as intra-face.
- Stage 05: build graph edges from `adjacency` (one per shared CAD edge, both directions);
  parallel edges carry distinct attributes; isolated faces are valid nodes.
- Stage 06: align labels through the colour code, as shown in §6.
