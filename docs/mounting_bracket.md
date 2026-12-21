# Stage 12: Custom mounting bracket demonstration

The Custom Mounting Bracket is an **original parametric component generated with
OpenCascade** (via OCP) by `scripts/create_mounting_bracket.py`. It is an L-shaped
automotive-style sensor mounting bracket. It was not modelled in CATIA, SolidWorks,
Fusion 360 or any other interactive CAD application, and it does not copy an existing
proprietary component. It is a demonstration part, not a structurally certified design.

![Bracket prediction](../assets/screenshots/bracket_prediction.png)

```powershell
python scripts/create_mounting_bracket.py     # build, validate, export, STEP round trip
python scripts/bracket_inference.py           # external inference report (results/bracket)
python scripts/bracket_query_demo.py          # query demo + Stage 14 demo sequence
python scripts/capture_bracket_screenshots.py # real-window screenshots (desktop session)
launch_bracket_demo.bat                       # or: python scripts/launch_viewer.py --example bracket
```

## Geometry and construction

All dimensions are in mm. Z is up: the base plate lies on z = 0 and the vertical plate is
at the rear (+Y) edge. Every value is in `BracketParams`, written to
`assets/cad_models/mounting_bracket_parameters.json`. `BracketParams.check()` rejects
parameter sets whose features would interfere.

| Feature | Final value |
|---|---|
| Base plate | 120 × 80 × 10, vertical corners R6, top perimeter chamfer 1.5 |
| Vertical plate | 80 wide × 70 high (above the base) × 10 thick, upper corners R6 |
| Inner bend | fillet R5 between base top and plate front |
| Gussets | 2 triangular, 8 thick, 30 deep × 45 high, centred at x = 30 / 90, ridge fillets R3 |
| Base mounting holes | 4 × Ø10 through, at (14, 14), (106, 14), (14, 54), (106, 54); entry chamfer 1 |
| Vertical mounting holes | 2 × Ø12 through, at x = 40 / 80, z = 68; entry chamfer 1 |
| Central sensor opening | Ø30 through, at x = 60, z = 40; entry chamfer 2 |
| Recessed pocket | 36 × 24 × 4 deep (x 42–78, y 10–34), corner fillets R4 |
| Overall size | 120 × 80 × 80 (bounding box measured exactly) |

**Dimension decisions.**

- The vertical plate box spans z = 0 to 80, so it fills the base's rear perimeter chamfer
  underneath it; no groove remains.
- The gussets overlap the base and the plate by 2 mm, so the fuses are volumetric and do
  not rely on touching faces.
- The holes, opening and pocket were placed to clear the gussets and the bend fillet;
  `check()` enforces this.
- No requested feature was omitted.

**Construction sequence.** The 18 logged operations are in
`assets/cad_models/mounting_bracket_operations.json`:

1. base box;
2. base corner fillets R6;
3. base perimeter chamfer 1.5, propagating along the tangent chain;
4. fuse of the vertical plate;
5. plate corner fillets R6 and bend fillet R5;
6–7. fuse of gussets 1 and 2;
8. gusset ridge fillets R3;
9. cut of the pocket;
10. pocket corner fillets R4;
11–17. cuts of the 4 base holes, 2 plate holes and the central opening;
18. hole and opening entry chamfers.

After every operation, coplanar faces are unified, and the result is checked to be a
single solid that passes BRepCheck. Fillet and chamfer edges are chosen by **geometric
predicates** (edge type, direction, radius, axis and position relative to the
parameters), never by enumeration order. A test rebuilds the part with different hole
diameters to confirm that the selectors are parametric.

The first attempt chamfered the plate-hole edges by radius alone. That also selected the
quarter-circle R6 edges of the plate corner fillets, and the chamfer failed. The selector
now also requires the circle centre to lie on a hole axis.

## Validation (measured)

| Check | Result |
|---|---|
| Solids | 1 |
| BRepCheck valid | yes |
| Boolean check (validity + self-interference, `BRepAlgoAPI_Check`) | valid |
| Volume / area | 145,751.5 mm³ / 37,932.4 mm² |
| Bounding box | 120.000 × 80.000 × 80.000 (expected 120 × 80 × 80) |
| Faces / edges | 61 / 159 |
| Holes found by geometry | 4 base, 2 plate, 1 opening; pocket floor present |
| Fillet / chamfer operations | all succeeded, new faces created |
| STEP AP214 export → re-import | 1 solid, 61 faces, BRepCheck valid, units mm |
| Round-trip differences | volume 4.8e-10, area 2.4e-9 (relative), bounding box 0 mm |
| Topology + v1.1.0 feature extraction | 61 × 28 node features, 145 shared edges |

The part was also exported as a native BREP file (`mounting_bracket.brep`).

## External inference (frozen model D, seed 42)

`scripts/bracket_inference.py` sends the STEP file through exactly the end-user path
(`process_step` → `run_predictions`) on the CPU. No construction history, operation log or
intended label reaches the model. The results are in
`results/bracket/{predictions.csv, predictions.json, inference_summary.json}`.

| Quantity | Value |
|---|---|
| Faces | 61 |
| Shared CAD edges / directed graph edges | 145 / 290 (159 CAD edges in total) |
| Isolated faces / parallel-edge face pairs | 0 / 0 |
| Surface types | plane 26, cylinder 24, cone 11 |
| Predicted operations | ExtrudeSide 6, ExtrudeEnd 3, CutSide 17, CutEnd 5, Fillet 13, Chamfer 17, RevolveSide 0, RevolveEnd 0 |
| Top softmax score | mean 0.788, median 0.850, min 0.387 |
| Faces with score < 0.60 / ≥ 0.90 | 17 / 26 |
| Out-of-distribution warnings | none |
| Repeated runs | identical predictions |

Median warm CPU latencies, over 5 timed passes after 1 warm-up:

| Stage | Time |
|---|---|
| STEP import | 58.4 ms |
| Topology + features | 147.1 ms |
| Graph construction | 2.8 ms |
| Model forward | 1.5 ms |
| **Inference total** | **211.4 ms** |
| Tessellation for display (not part of inference) | 43.5 ms |

### Qualitative comparison with the construction sequence

After prediction, each re-imported face is assigned a **heuristic construction-intent
group** from its geometry: surface type, radius, axis and position relative to the known
parameters (`cad_gnn.cad.bracket.intent_groups`). These groups are not labels. The Fusion
360 Gallery convention is not defined for box and prism primitives, Boolean fuses or
propagated chamfers, so face-level provenance was **not established** and **no bracket
accuracy is reported**.

| Intent group (faces) | Predicted |
|---|---|
| Hole entry chamfers (6), opening chamfer (1), base edge chamfer (9) | all Chamfer (mean scores 0.99, 0.98, 1.00) |
| Gusset ridge fillets (4), base corner fillets (4), plate corner fillets (2) | all Fillet (1.00, 0.87, 0.84) |
| Bend fillet (3 segments) | Fillet (mean 0.58) |
| Base hole walls (4), plate hole walls (2), opening wall (1) | all CutSide (0.75, 0.67, 0.55) |
| Pocket walls (4) / pocket floor (1) | CutSide (0.94) / CutEnd (0.96) |
| Pocket corner fillets (4) | CutSide (0.58): rounded pocket corners read as cut walls |
| Gusset side faces (4) | CutEnd (0.46): plausibly ExtrudeEnd in a sketch-based model |
| Gusset sloped faces (2) | Chamfer 1, ExtrudeSide 1 (0.45) |
| Plate/base stock faces (9) | ExtrudeSide 4, ExtrudeEnd 3, CutSide 2 (0.66) |

**Observed limitations.**

- Chamfers, edge fillets and hole walls are recognised consistently.
- The weakest predictions concern faces whose "operation" is ambiguous for a part built
  from primitives and Boolean unions: large stock faces, gusset faces and the sloped
  gusset tops.
- The least-confident face (25, a stock face) scores CutSide 0.387 against ExtrudeSide
  0.375.
- No RevolveSide or RevolveEnd faces are predicted, which is consistent with the absence
  of revolved features.
- The geometry was not modified to improve the predictions.

## Viewer integration

The bracket is the first entry in the example browser (★). It also has a **Bracket demo**
toolbar action (Ctrl+B) and a button on the empty screen. `--example bracket` and
`launch_bracket_demo.bat` open it directly. It loads from
`assets/cad_models/mounting_bracket.step`, so **no Autodesk dataset archive is needed**;
a test confirms this with the archive and validation ids made unavailable.

The bracket works with:

- original, prediction, confidence, feature-isolation and graph modes;
- face selection;
- natural-language queries;
- screenshot export and CSV/JSON export.

Ground truth and error analysis stay disabled, with the reason shown, because no verified
face-level labels exist. The isometric camera is fitted to the viewport's aspect ratio
automatically.

## Screenshots

All are full-application captures at 1920×1080 from the real window, using the same
isometric camera, the real predictions and queries typed into the command bar:

| File | Content |
|---|---|
| `bracket_original.png` | original CAD |
| `bracket_prediction.png` | predicted operations |
| `bracket_graph.png` | face-adjacency graph (61 nodes, 145 edges) |
| `bracket_confidence.png` | confidence map, threshold 0.60 (17 faces below) |
| `bracket_cut_faces.png` | "Show cut faces": 22 faces |
| `bracket_fillets.png` | "Show fillets": 13 faces |
| `bracket_chamfers.png` | "Show chamfers": 17 faces |
| `bracket_query_demo.png` | "Show cylindrical cut faces": 11 faces (AND combination) |
| `bracket_face_inspection.png` | "Show neighbours of face 49": pocket floor, 8 neighbours, CutEnd 0.96 |

Every requested class demonstration is present on the bracket, so no validation example
was substituted. RevolveSide and RevolveEnd are absent, and "Show revolved faces" returns
an honest empty result.

The screenshots were visually inspected. Three problems were fixed as a result:

- **Window width.** The query chips forced the window wider than 1366 px. Chips that do
  not fit are now hidden.
- **Stale selection outline.** A selection outline stayed visible after a filter query.
  Filters now clear a selection that falls outside the matches.
- **Hidden inspection face.** The first face chosen for inspection was largely hidden. It
  was replaced by the pocket floor.

The 1366×768 layout and presentation mode were also captured and checked.

## Stage 14 preparation

`assets/animations/demo_sequence.json` is generated by `scripts/bracket_query_demo.py`
from the real part and predictions. It has 11 steps and 765 frames at 30 fps:

1. initial isometric camera (stored camera state, 1920×1080);
2. original CAD;
3. 360° rotation;
4. graph view;
5. prediction transition;
6. "Show cut faces" (expects 22);
7. "Show fillets" (expects 13);
8. restore;
9. selection of face 49 with its neighbours;
10. confidence map;
11. reset.

`cad_gnn.viewer.demo_sequence.DemoPlayer` executes a sequence through the same controller
and query engine as the GUI and yields once per frame, so a renderer can capture every
frame. Steps use a fixed action vocabulary and never run code. The script dry-runs the
sequence and asserts the expected counts. No video was produced in this stage.
