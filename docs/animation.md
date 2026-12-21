# Technical animation (Stage 14)

A 60-second silent engineering animation of the full CAD-GNN pipeline on the original
custom mounting bracket: STEP → B-Rep → face-adjacency graph → features → edge-aware
message passing → per-face predictions → rule-based queries → held-out results.

| Output (local, `assets/animations/`) | Format |
|---|---|
| `CAD-GNN-LinkedIn.mp4` | 1920×1080, 30 fps CFR, 1,800 frames (60.0 s), H.264 High, yuv420p, CRF 18, faststart, no audio |
| `CAD-GNN-teaser.mp4` | 15 s cut from the main video: graph construction, predictions, one query |
| `CAD-GNN-demo.gif` | 14 s seamless loop, 960×540, 15 fps, one global palette, Bayer dithering |
| `CAD-GNN-thumbnail.png` | 1920×1080: original, graph and predicted views |
| `CAD-GNN-contact-sheet.png` | one frame from each of the 9 scenes, read back from the encoded MP4 |
| `final_timeline.json` | scene table, verified facts, results, provenance, teaser and GIF timing |

The MP4 files are ignored by Git (`*.mp4` in `.gitignore`) and are not hosted anywhere.

## How it is made

No Manim and no new Python packages: the application's own stack renders every frame.

| Module (`src/cad_gnn/animation/`) | Role |
|---|---|
| `timeline.py` | frame-exact scene table (30 fps, 1,800 frames) and easing functions |
| `data.py` | runs the real pipeline once and caches it: STEP → B-Rep → graph → deployed FaceGINE predictions, hidden states via forward hooks, the real query engine, and metrics read from the cached Stage 10 results; `verify()` fails on any mismatch |
| `camera.py` | keyframed camera poses, monotone cubic (no overshoot) interpolation |
| `cad_scene.py`, `graph_scene.py` | per-face split mesh (explode, per-face colour), true CAD edge polylines, graph nodes on face anchors and one Bézier curve per shared CAD edge |
| `renderer.py` | one persistent off-screen PyVista/VTK scene with depth peeling and SSAA |
| `overlays.py` | Pillow typography and panels in a 1920×1080 design space with 7 % safe margins |
| `message_passing.py`, `query_scene.py`, `results_scene.py` | scene helpers |
| `director.py` | the storyboard: frame index → 3-D state + overlays (pure function of time) |
| `extras.py` | GIF loop timeline, thumbnail, contact sheet |
| `video_encoder.py` | FFmpeg raw-RGB pipe, concat, ffprobe, full-decode black/frozen checks, GIF, teaser |

Frames are streamed straight into FFmpeg (no intermediate images). Each scene is encoded
as its own segment in `data/cache/animation/segments/` with identical settings (fixed
GOP 60, no scene-cut keyframes) and the segments are joined by stream copy, so an
interrupted render resumes per scene.

## Commands

```powershell
# QC preview: 960x540 video, one still per scene and a contact sheet
.\.venv\Scripts\python.exe scripts\render_animation.py --preview
# Final 1080p video, then GIF, teaser, thumbnail, contact sheet, timeline JSON
.\.venv\Scripts\python.exe scripts\render_animation.py --final
# Resume after an interruption (reuses complete scene segments)
.\.venv\Scripts\python.exe scripts\render_animation.py --final --resume
# One scene, a frame range, or PNG frames for inspection
.\.venv\Scripts\python.exe scripts\render_animation.py --final --scene queries
.\.venv\Scripts\python.exe scripts\render_animation.py --start-frame 900 --end-frame 960 --frames-only
```

Other options: `--fps`, `--resolution WxH`, `--output`, `--skip-extras`, `--extras-only`,
`--rebuild-data`. The render report is written to `data/cache/animation/render_report.json`.

FFmpeg is external: it is found on `PATH` or via `CAD_GNN_FFMPEG` / `CAD_GNN_FFPROBE`
(see `requirements-animation.txt`).

## Storyboard

| # | Scene | Frames | Content |
|---|---|---|---|
| 1 | Opening | 0–149 | rotating metallic bracket; "Can AI understand a CAD model?" → "CAD-GNN" |
| 2 | B-Rep | 150–359 | CAD edges light up; planar, cylindrical and fillet faces; face segmentation with separation and face IDs; 61 faces, 145 shared CAD edges |
| 3 | Graph | 360–599 | one node per face; curves grow along real adjacency (parallel edges curved apart); bidirectional messages on one shared edge each way; 61 nodes, 290 directed edges |
| 4 | Features | 600–809 | face 7 and its edge to face 38 in focus; real node and edge values; 61 × 23 and 290 × 21 inputs as heat strips |
| 5 | Message passing | 810–1109 | three layers of real inward messages toward face 7 (5 → 44 → 60 faces reached); message / aggregate / update; real 64-channel hidden states; architecture diagram with 35,787 parameters |
| 6 | Classification | 1110–1319 | predicted class colours spread from face 7; legend of the six predicted classes with counts |
| 7 | Queries | 1320–1529 | "Show cylindrical cut faces" → 11 faces; "Show fillets" → 13 faces (rule-based parser, no language model) |
| 8 | Results | 1530–1709 | zero-based Macro-F1 bars for MLP / GIN / GINE on the official test split |
| 9 | Closing | 1710–1799 | coloured bracket, title, author, tools |

## Honesty rules applied

- Every count, value, prediction and query result shown is read from real inference on
  `assets/cad_models/mounting_bracket.step` with the deployed checkpoint; nothing is
  coloured by hand. Class colours use the fixed project palette.
- The bracket has no verified face labels, so no bracket accuracy is shown.
- The results scene shows the Stage 10 test-split means (5,327 parts, 3 seeds). The
  relative improvement is computed from the unrounded means: 0.734915 / 0.510571 − 1 =
  **43.9 %** (43.8 % would follow only from the rounded 0.735 / 0.511).
- Message-passing pulses follow real graph edges toward a real node; their timing is
  illustrative, and the video states that GINEConv sums messages (no attention).
- CAD edges are true B-Rep edge curves (seam edges excluded), never mesh triangulation.
