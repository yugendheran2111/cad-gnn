# Stage 11: Interactive 3D CAD feature-recognition viewer

`CAD-GNN | Intelligent CAD Feature Recognition` is a native Windows desktop application
built with PySide6, PyVista and pyvistaqt. It opens a STEP file and runs the deployed
Stage 10 model, which classifies every B-Rep face into one of eight modelling operations.
The results are shown on the original CAD geometry.

![Predicted operations on the original mounting bracket](../assets/readme/gallery/bracket_prediction.png)

## Launch

```powershell
launch_viewer.bat                                   # double-click; uses .venv, no activation
python scripts/launch_viewer.py                     # empty state: open, drop or pick an example
python scripts/launch_viewer.py --step path\to\model.step
python scripts/launch_viewer.py --example           # first curated example (or --example fillet)
python scripts/launch_viewer.py --device cpu        # default; --device cuda is optional
python scripts/launch_viewer.py --size 1366x768
python scripts/launch_viewer.py --example bracket   # Stage 12 custom bracket (no dataset needed)
launch_bracket_demo.bat                             # same, double-click
```

The batch launcher runs `.venv\Scripts\pythonw.exe`, so no console window opens. Under it,
errors are written to `data/cache/viewer.log`.

## Deployed model and inference pipeline

The viewer accepts exactly one model, defined by
`results/evaluation/deployment_manifest.json`:

- FaceGINE, seed 42, `checkpoints/gine/best.pt`;
- 23 node and 21 edge features;
- 3 GINEConv layers, hidden size 64, 8 classes.

Before any prediction, `cad_gnn.inference.manifest` checks:

- the checkpoint's SHA-256;
- the checkpoint metadata (architecture, class names, preset, schema, normalisation
  fingerprint);
- the feature schema (v1.1.0 `cb94412066442fdc`);
- the hash and training fingerprint of the normalisation file;
- the preset's node and edge feature names.

The model is loaded once, put in `eval()` mode and run under `torch.inference_mode()`.

```
STEP file → OCP import (read_step) → BRepTopology (canonical face/edge order)
→ v1.1.0 feature extraction → frozen train-fitted normalisation → face_only_edge_aware graph
→ FaceGINE → per-face logits → softmax → predicted class → canonical face → triangles
```

An external STEP file is processed from its geometry alone. No ground-truth labels,
Fusion face colours, reference meshes, annotations or dataset part ids are read; a test
asserts that label and dataset access fail during external inference. The pipeline is
reusable without the GUI: `cad_gnn.inference.pipeline.infer_step(path, FeatureRecognizer())`.

**Device.** CPU is the default, because Stage 10 measured lower single-part forward
latency on CPU. CUDA can be selected in Settings or with `--device cuda`. Switching
devices back and forth produces identical predictions (tested).

**Scores.** Displayed scores are *uncalibrated softmax outputs*, not probabilities that a
prediction is correct. The published results are aggregate figures, not per-face
confidence:
- official test accuracy 81.6 % (mean of 3 seeds);
- official test macro-F1 0.735;
- unseen-design macro-F1 0.719.

**Geometry, not history.** Operations are inferred from the final geometry and may
differ from the modelling history actually used in CAD.

## Rendering and face mapping

- **Tessellation.** The shape is meshed once with `BRepMesh_IncrementalMesh`. Linear
  deflection is relative to the bounding-box diagonal (draft 0.4 %, standard 0.15 %, fine
  0.06 %); angular deflection is 0.5/0.3/0.2 rad.
- **Triangle ownership.** Each canonical face's triangulation is collected in
  `BRepTopology` order. Every triangle carries `cad_face_id` as VTK cell data, together
  with the derived per-face colours.
- **Mesh details.**
  - Placement transforms (`TopLoc_Location`) are applied.
  - Reversed faces have their triangle winding flipped, so normals point outward.
  - Degenerate triangles (repeated vertices or zero area) are dropped.
  - Vertices are not shared across faces, which keeps CAD edges sharp while curved faces
    shade smoothly.
- **Faces that fail to mesh** are still predicted. They are reported as warnings and
  cannot be picked.
- **Boundary edges.** CAD boundary edges come from discretising each B-Rep edge curve
  (`GCPnts_TangentialDeflection`) and form a separate line actor. Seam edges are not drawn
  as boundaries. The triangulation is never drawn.
- **One mesh, no rebuilds.** All faces are drawn by one combined mesh actor; filtered-out
  faces go to one translucent "ghost" actor. Display modes only recolour cells, and filters
  only change which triangles are drawn, so mode switches never re-tessellate and keep the
  camera.
- **Picking.** A `vtkCellPicker` returns the cell under the cursor, and its `cad_face_id`
  identifies the B-Rep face. Tests check that every pick lands on the B-Rep face actually
  under the cursor (measured with OCP distance), including after rotation, transparency,
  filtering and mode changes.

## Display modes

| # | Mode | What it shows | Availability |
|---|---|---|---|
| 1 | Original CAD | Metallic silver (Phong, specular), dark boundary edges | always |
| 2 | AI prediction | Each face in its predicted class colour; legend with counts | after inference |
| 3 | Ground truth | Verified Stage 06 labels | curated validation examples only |
| 4 | Error analysis | Green = correct, red = incorrect; selection shows true and predicted labels | curated validation examples only |
| 5 | Confidence map | Top-class softmax score (viridis); faces below the threshold in rose | after inference |
| 6 | Graph view | A node on each face, one arc per shared CAD edge (parallel edges as separate arcs), isolated faces in white, translucent CAD underlay | always |
| 7 | Feature isolation | Selected classes in colour; other faces translucent or hidden | after inference |

**Operation palette.** The colours are the Stage 11 specification palette, in manifest
order (checked at load):

| Class | Colour |
|---|---|
| ExtrudeSide | `#3B82F6` |
| ExtrudeEnd | `#06B6D4` |
| CutSide | `#EF4444` |
| CutEnd | `#F97316` |
| Fillet | `#22C55E` |
| Chamfer | `#A855F7` |
| RevolveSide | `#EAB308` |
| RevolveEnd | `#EC4899` |

Against the dark viewport, the dataviz palette checker reports:
- contrast passes;
- red/orange (CutSide/CutEnd) fall below the normal-vision separation floor;
- several pairs are close under colour-vision deficiency.

The viewer therefore never relies on colour alone: the legend names classes and counts
faces, selection details name the class, and dark CAD edges separate faces.

**Ground truth** is attached only for curated validation examples, and only after the
features re-extracted from the STEP file are confirmed to equal the stored Stage 04
bundle that the labels were aligned to. That check covers the face count, edge pairs and
node features. If correspondence cannot be verified, the ground-truth and error-analysis
modes stay disabled. Labels never feed the prediction.

## Interaction

- **Face selection (click).** Highlights the whole B-Rep face (brightened, cyan outline)
  and shows:
  - face id, predicted class and top-3 scores;
  - surface type, area in mm² (when the file's units are known) and area fraction;
  - adjacent faces, boundary edges, inner loops and principal curvatures;
  - ground truth, when available.

  "Highlight neighbours" also brightens adjacent faces and draws the shared edges in amber.
- **Filters.** Legend check boxes filter by class; "Show all" / "Hide all" act on every
  class. The confidence threshold can show only low-score faces. Filtered faces are hidden
  or shown as translucent ghosts.
- **Camera.**
  - Isometric, front, rear, top, bottom, left and right views; fit; reset.
  - Perspective/orthographic toggle; orientation axes.
  - Turntable rotation with a speed slider.
  - MSAA anti-aliasing and depth peeling for transparency.
  - Presentation mode (F10) hides all panels.
- **Background work.** STEP import, topology, features and tessellation run in a separate
  spawned process: a native OCP crash restarts the worker instead of killing the app, and
  the worker exits if the viewer dies. Inference runs on a Qt thread pool. Requests carry
  ids, so stale results are dropped. Loading can be cancelled.
- **External files.**
  - Drag-and-drop and the Open dialog accept `.step` / `.stp`.
  - Invalid, empty, non-STEP and geometry-less files produce actionable messages.
  - Out-of-distribution warnings compare the part with a training-split reference (faces
    per part, rare surface types, normalised-feature tails).

**Shortcuts** (also listed under F1):

| Keys | Action |
|---|---|
| Ctrl+O | Open STEP file |
| Ctrl+E | Example browser |
| Ctrl+R | Run AI inference |
| 1–7 | Display modes |
| Home / I / F | Reset view / isometric view / fit model |
| Ctrl+1…6 | Front, rear, top, bottom, left, right |
| O / T / E / G / N / A | Orthographic, turntable, edges, graph overlay, neighbours, axes |
| Ctrl+S / Ctrl+Shift+S | Viewport PNG (2×) / application screenshot |
| F10 / F11 / Esc | Presentation, fullscreen, clear selection or leave presentation |

## Exports

- **Viewport PNG** at 2× resolution, optionally with a transparent background.
- **Full application screenshot.** The window is grabbed and the GL viewport is composited
  in from an off-screen render.
- **CSV and JSON prediction reports.** Each face row has:
  - face id and predicted class;
  - top score and all eight class scores;
  - surface type, area in mm² and area fraction;
  - ground truth and correctness, when available.

  The JSON adds metadata: model, device, timings, warnings and notes.
- **Reusable configuration for Stage 14 animation.** `cad_gnn.visualization.camera`
  (presets, `CameraState`) and `operation_colours`.

## Stage 12 interface

`CadScene` is Qt-independent and also works off-screen. Its public methods form the
command surface used by the Stage 12 text queries:

- `set_display_mode()`
- `show_all_faces()`
- `filter_by_classes()`
- `filter_by_confidence()`
- `highlight_faces()`
- `select_face()`
- `reset_view()` / `view()`
- `get_prediction_summary()`
- `neighbours()`
- `filter_faces()`: a reversible visibility mask of explicit face ids (added in Stage 12)
- `reset_all()`: added in Stage 12

**Stage 12 additions.**

- A natural-language command bar below the viewport. It uses a deterministic rule-based
  parser with no language model; see
  [natural_language_queries.md](natural_language_queries.md).
- The **Custom Mounting Bracket**, an original OpenCascade part. It is available from the
  example browser (★), the **Bracket demo** action (Ctrl+B), the empty screen,
  `--example bracket` and `launch_bracket_demo.bat`. See
  [mounting_bracket.md](mounting_bracket.md).
- `cad_gnn.viewer.demo_sequence`, which plays scripted frame-by-frame sequences for
  Stage 14.

New shortcuts: Ctrl+L or `/` focus the query bar; Up/Down step through the query history.
In presentation mode a compact query bar stays visible.

## Demonstration examples

`scripts/select_viewer_examples.py` chooses examples programmatically from the
**validation** split, using the deployed model on stored validation bundles. Each choice
is then re-run from its STEP file to confirm the face correspondence and identical
accuracy. The official test split is never opened. `assets/examples/viewer_examples.json`
stores only part ids and selection rules. STEP files are extracted at run time from the
local dataset archive into the ignored `data/cache/viewer_examples/`, so nothing from the
dataset is redistributed.

| Key | Part id | Faces | Validation face accuracy | Rule |
|---|---|---:|---:|---|
| simple | 105200_c676b2aa_0 | 6 | 1.000 | fewest faces, extrude-only, all correct |
| holes | 27847_d2436f7c_31 | 70 | 0.929 | most cylindrical CutSide faces, has inner loops |
| fillet | 143756_76d9a5d7_0 | 69 | 0.928 | most Fillet faces |
| chamfer | 30379_f1d5e193_1 | 52 | 0.923 | most Chamfer faces |
| complex | 21566_1004b562_0 | 155 | 0.910 | most distinct classes (60–250 faces) |
| revolve | 86296_8a6ed4d3_25 | 30 | 0.900 | most RevolveSide faces |
| failure | 48832_22363e53_24 | 16 | 0.000 | lowest accuracy (15–120 faces); every face predicted RevolveSide |

`assets/examples/training_reference.json` holds the training-split reference for the
out-of-distribution checks (27,085 parts):
- faces per part: p99 = 97, maximum 371;
- face surface-type shares;
- the rate of normalised values beyond ±6 SD.

## Measured performance

`scripts/benchmark_viewer.py` measures each example warm: one warm-up pass, then the
median of 3 runs. Results are in `results/viewer/viewer_benchmark.json`. Hardware: AMD64
Family 23 Model 96 CPU (6 torch threads), GTX 1650, torch 2.14.1+cu126, VTK 9.6.2.

| Example (CPU) | Faces | STEP import | Topology + features | Graph | Model forward | Inference total | Rendering prep. | Mode switch |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| simple | 6 | 4.6 ms | 8.5 ms | 2.8 ms | 1.0 ms | 17 ms | 7 ms | 2.8 ms |
| chamfer | 52 | 34.6 ms | 118.9 ms | 2.8 ms | 1.3 ms | 162 ms | 33 ms | 5.5 ms |
| holes | 70 | 59.6 ms | 195.1 ms | 3.0 ms | 1.5 ms | 263 ms | 53 ms | 5.8 ms |
| fillet | 69 | 55.0 ms | 326.1 ms | 2.8 ms | 1.5 ms | 385 ms | 57 ms | 5.0 ms |
| complex | 155 | 169.9 ms | 480.3 ms | 3.1 ms | 1.7 ms | 655 ms | 95 ms | 8.4 ms |

On CUDA the model forward takes 2.1–3.2 ms, slower than CPU for single parts; totals are
within ±15 %. Rendering preparation means tessellation plus scene build. The first file
opened after launch is slower because of cold caches and process spawning (for example,
690 ms against 655 ms warm for the complex part).

## Verification performed

- **Automated (`tests/test_viewer.py`, 15 tests).** Covers:
  - manifest validation and tampering;
  - external STEP inference with label access forbidden;
  - STEP-path vs stored-feature prediction consistency;
  - face-to-triangle correspondence (OCP distance) and outward orientation;
  - placement transforms; empty/invalid files;
  - exact class colours; face picking after rotation, filtering and mode changes;
  - neighbour highlighting with parallel edges; class and confidence filtering;
  - ground-truth availability and correspondence-failure handling;
  - repeated mode and CPU↔CUDA switching; off-screen rendering; CSV/JSON exports.

  It also launches the real Qt application: an isolated worker; a stale request superseded
  by a newer one; a synthetic Qt mouse click on the viewport selecting the face under the
  cursor; exports; error handling for an invalid file; and clean shutdown.
- **Desktop session.**
  - `scripts/capture_viewer_screenshots.py` drove the real application window. It produced
    the screenshots below, plus 1366×768 and 1920×1080 layout captures; these were
    inspected and the problems found were fixed (legend rows overlapping after mode
    switches, camera framing).
  - `launch_viewer.bat --example fillet` opened a visible window titled "CAD-GNN |
    Intelligent CAD Feature Recognition". Closing it with a window-close message ended the
    app and its worker process.
- **Not done:** no manual, human mouse-and-keyboard session was performed. All
  interaction was programmatic or through synthetic Qt events.

Screenshots on the original mounting bracket (the screenshots of dataset parts, including
the ground-truth and error-analysis modes, are not published because they are images of
Fusion 360 Gallery parts; `scripts/capture_viewer_screenshots.py` regenerates them locally).

| | | |
|---|---|---|
| ![original](../assets/readme/gallery/bracket_original.png) | ![prediction](../assets/readme/gallery/bracket_prediction.png) | ![confidence](../assets/readme/gallery/bracket_confidence.png) |
| ![graph](../assets/readme/gallery/bracket_graph.png) | ![face inspection](../assets/readme/gallery/bracket_face_inspection.png) | ![query](../assets/readme/gallery/bracket_query_demo.png) |

## Limitations

- **Scores and generalisation.** Scores are uncalibrated. Predictions on external CAD can
  be unreliable outside the Fusion 360 Gallery distribution; the out-of-distribution checks
  are heuristics.
- **Palette.** The required palette has a red/orange pair below the colour-separation
  floor (mitigated with text, but not fixed).
- **Large parts.** Very large parts (thousands of faces) were not benchmarked. Feature
  extraction dominates latency, and the graph view becomes cluttered.
- **Platform.** Tested only on Windows 11 with a GTX 1650.
- **Examples.** The validation examples need the locally downloaded dataset archive.
  External STEP files and the Custom Mounting Bracket work without it.
