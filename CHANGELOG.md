# Changelog

All notable changes, by project stage. Dates are when each stage was completed. Nothing
has been released or published yet.

## Public release preparation (2026-12-21, not yet pushed)

### Added
- `LICENSE` (MIT, scoped to the original source code), `THIRD_PARTY_NOTICES.md`,
  `CITATION.cff`.
- Documentation website: `mkdocs.yml` (Material), `docs/index.md` home page,
  `docs/stylesheets/extra.css`, `tools/mkdocs_hooks.py` (serves the repository images the
  pages reference), `requirements-docs.txt`, and the `.github/workflows/docs.yml` Pages
  deployment.
- `scripts/make_social_preview.py` and `assets/readme/social_preview.png` (1280×640).
- `utils.config.project_relative`, used by the training and plotting scripts.

### Changed
- README rewritten for the public repository: new title, badges, demo GIF, Mermaid
  architecture, validation vs test results, inference and reproduction, citation.
- `.gitignore`: publication exclusions (dataset-part renders, bulk part-identifier lists,
  agent notes, local tooling).
- Result records: absolute local paths replaced by project-relative paths (no metric
  changed). The training scripts now write project-relative paths.
- Docs: images of dataset parts replaced by bracket screenshots or a note; the old docs
  index is now `documentation_map.md`; licensing, reproducibility and CI notes updated.

## Stage 14: Technical animation and LinkedIn demonstration (2026-12-13)

### Added
- `cad_gnn.animation` package and `scripts/render_animation.py`: a deterministic,
  frame-exact renderer using PyVista, Pillow and FFmpeg, with preview, final, per-scene and
  resume modes.
- Local media in `assets/animations/`:
  - a 60 s 1080p30 H.264 video (1,800 frames, silent);
  - a 15 s teaser;
  - a 14 s seamless GIF (960×540, 15 fps, 5.2 MB);
  - a thumbnail;
  - a contact sheet;
  - `final_timeline.json`.
- `docs/animation.md` and `tests/test_animation.py` (18 tests).
- `requirements-animation.txt`: no extra packages; FFmpeg is external.

### Changed
- README: animation section, GIF and thumbnail.
- `docs/index.md`: link to the animation docs.
- `.gitignore`: the demo GIF is allowed; the MP4 files stay ignored.
- `viewer/scene.py`: `face_anchor_points` extracted as a public function (no behaviour
  change).

## Stage 13: Portfolio, documentation, reproducibility and release preparation (2026-12-13)

### Added
- **README:** rewritten as a technical portfolio. It is consistent with the measured
  results and links the detailed docs.
- **README graphics:**
  - banner `assets/readme/project_banner.png`, rendered off-screen from the real bracket
    pipeline;
  - diagrams `pipeline`, `model_architecture` and `training_pipeline` (SVG + PNG,
    deterministic);
  - a resized gallery in `assets/readme/gallery/`.
- **Generator scripts:** `make_readme_banner.py`, `make_readme_diagrams.py`,
  `make_readme_gallery.py`.
- **Docs:** `index`, `quickstart`, `system_architecture`, `reproducibility`, `model_card`,
  `dataset_card`, `limitations`, `troubleshooting`, `licensing_and_attribution`,
  `release_checklist`.
- **Demo package:** `scripts/package_demo.py`, which writes a local-only portable source
  package (`dist/CAD-GNN-demo.zip`), checked for portability and hashes.
- **Requirement files:** `requirements-runtime.txt` (viewer and inference),
  `requirements-dev.txt` (CI entry point), and `requirements-animation.txt` (a placeholder).
- **Test markers:** `dataset`, `model` and `display`, applied automatically by
  `tests/conftest.py`. Tests skip cleanly when a resource is missing.
- **CI:** `.github/workflows/ci.yml` (not activated). It runs Ruff and the
  dataset-independent tests on Windows with CPU torch.

### Changed
- **`--help`:** all scripts support it. Seven scripts without argument parsing previously
  ran their full job when given `--help`.
- **`requirements-lock.txt`:** now includes the Stage 11 GUI packages (PySide6-Essentials,
  shiboken6, pyvistaqt, QtPy), which were missing from the lock.
- **`docs/environment.md`:** machine-specific paths and the global Git configuration
  advice were removed.
- **`bracket_query_demo.py`:** no longer crashes on a legacy console encoding when its
  output is redirected. The crash was found while testing the demo package.

### Unchanged
- No model was retrained, no dataset regenerated, no result changed, and the official test
  split was not re-opened.

## Stage 12: Natural-language queries and custom mounting bracket (2026-12-13)
- Rule-based query engine and viewer query bar.
- Original parametric mounting bracket (STEP/BREP), its inference results, query demo and
  demo sequence.

## Stage 11: Interactive viewer
- PySide6 + PyVista desktop application, with an isolated CAD worker, display modes,
  exports and out-of-distribution warnings.

## Stage 10: Ablations and final evaluation
- Six variants × three seeds on validation, followed by a one-time frozen test evaluation
  (official split and unseen-design subset).

## Stages 01–09
- Environment, dataset download and statistics, B-Rep topology, features, graphs,
  verified label alignment, frozen splits and normalisation, MLP baseline, edge-aware GINE
  model. Details are in [PROGRESS.md](PROGRESS.md).
