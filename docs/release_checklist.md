# Release checklist and public repository inventory

**Status (2026-12-21):** prepared for the first public push; **not pushed**. Conservative
defaults were applied to every open item (see
[licensing_and_attribution.md](licensing_and_attribution.md#publication-defaults-applied-2026-12)).
The 2026-12-13 inventory below is kept as the historical record.

## 1. Owner decisions before publishing

- [ ] **Code licence.** `pyproject.toml` says `license = "MIT"`, but there is no LICENSE file.
  Add a LICENSE file, or change or remove the field. See
  [licensing_and_attribution.md](licensing_and_attribution.md).
- [ ] **Trained weights.** Choose one of three options:
  - keep them private (the current state: `checkpoints/` is ignored);
  - publish them with the dataset licence's non-commercial conditions and attribution;
  - publish reproduction instructions only.
- [ ] **Dataset-derived images.** These are renders of Fusion 360 Gallery parts:
  - `results/plots/ground_truth_cad.png`, `gine_prediction_comparison.png`,
    `cad_graph_example.png`, `parallel_edges_example.png`,
    `label_alignment_comparison.png` (`cube_graph.png` is a synthetic cube and is fine);
  - `assets/screenshots/viewer_*.png`.

  Either exclude them, or publish them marked as derived, for non-commercial research.
- [ ] **Part-id lists and per-part records:**
  - `data/splits/*.json` (1.7 MB);
  - `assets/examples/viewer_examples.json`;
  - `results/metrics/*_failures.csv`, `alignment_*.json`;
  - `results/evaluation/error_analysis.json`.

  These hold dataset identifiers, no geometry. They are needed to reproduce the splits
  exactly.
- [ ] **Local absolute paths.** These files are experiment records containing machine paths
  (for example the checkpoint location):
  - `PROGRESS.md`;
  - `results/{mlp,gine}/training_summary.json` and `validation_metrics.json`;
  - `results/metrics/graph_plot_examples.json`.

  Options: keep them as records, or redact the paths in a separate commit.
  (`scripts/package_demo.py` contains a path pattern only as a detection marker.)
- [ ] **Activate CI.** Push `.github/workflows/ci.yml` and confirm that the first run passes
  before adding any CI badge.
- [ ] **Bracket licence.** Choose the licence for `assets/cad_models/`.

## 2. Proposed public inventory

Measured with `git ls-files --others --exclude-standard`: 349 files, 27.8 MB, before any of
the exclusions proposed below.

| Path | Files | Size | Proposal |
|---|---:|---:|---|
| `README.md`, `CHANGELOG.md`, `PROJECT_SPEC.md`, `PROGRESS.md`, `AGENTS.md`, `pyproject.toml`, `requirements*.txt`, `.gitignore`, `*.bat` | 13 | 0.08 MB | publish (see the path item in §1) |
| `src/cad_gnn/` | 85 | 0.60 MB | publish |
| `scripts/` | 30 | 0.40 MB | publish |
| `tests/` | 19 | 0.20 MB | publish |
| `configs/`, `.vscode/`, `.github/workflows/`, `notebooks/` | 4 | <0.01 MB | publish |
| `docs/` | 22 | 0.23 MB | publish |
| `assets/readme/` (banner, diagrams, gallery) | 16 | 4.85 MB | publish: original bracket and aggregate plots only |
| `assets/cad_models/` (bracket) | 5 | 0.28 MB | publish after the licence decision |
| `assets/animations/`, `assets/examples/training_reference.json` | 3 | <0.01 MB | publish |
| `assets/examples/viewer_examples.json` | 1 | <0.01 MB | owner decision (dataset part ids) |
| `assets/screenshots/bracket_*.png` | 9 | about 7 MB | optional; the README uses the resized copies in `assets/readme/gallery/` |
| `assets/screenshots/viewer_*.png` | 8 | about 6.6 MB | owner decision (dataset-derived) |
| `results/plots/` | 39 | 4.23 MB | publish the metric plots; owner decision on the dataset renders |
| `results/{ablation,evaluation,gine,mlp,bracket,viewer}/`, `results/metrics/` | 83 | about 1.5 MB | publish the aggregates; owner decision on per-part files and local paths |
| `data/splits/` | 6 | 1.72 MB | owner decision |
| `.gitkeep` placeholders (`data/*`, `checkpoints/`, `results/predictions/`) | 5 | 0 | publish |

**Never publish** (all are already ignored):
- `data/raw/`, `data/processed/` stores and `data/cache/`;
- `checkpoints/*.pt`;
- `dist/`;
- `.venv/`;
- `*.log`;
- `__pycache__/`.

## 3. Hygiene checks performed (2026-12-13)

- [x] `.gitignore` audit. There are no commits, so no file is tracked despite an ignore rule.
  - Ignored: the dataset, caches, checkpoints, logs, `dist/`, the venv and bytecode.
  - Whitelisted: the bracket model and `results/bracket/`.
- [x] Secret scan of all text files, for API keys, tokens, passwords and private keys:
  none found. The only matches were `token` variable names in viewer code.
- [x] Personal-data scan: no e-mail addresses in any file. The author name appears only
  where intended (README, docs).
- [x] Absolute-path scan: the files are listed in §1. The inference path and the demo
  package use only project-relative paths, confirmed by an automatic check in
  `package_demo.py` and by an audit-hooked run from a temp directory (see
  [reproducibility.md](reproducibility.md)).
- [x] Large files: none over 1 MB in the publishable set. The largest is a 0.92 MB
  screenshot.

## 4. Final QA (record of the Stage 13 run)

- [x] `pytest` (full suite, all resources available)
- [x] `pytest -m "not dataset and not model and not display and not gpu"` (CI selection)
- [x] `ruff check .`
- [x] `python scripts/check_environment.py`
- [x] README and docs relative-link check
- [x] Viewer smoke test (bracket) and bracket inference
- [x] Demo package built and tested from a clean venv outside the project
- [x] Banner, diagrams and gallery inspected visually

The results are recorded in `PROGRESS.md` (Stage 13).

## 5. Publishing steps (only after the decisions in §1)

1. Settle the licence; add `LICENSE` and, if wanted, `CITATION.cff`.
2. Apply the exclusions decided in §1, by `.gitignore` or redaction.
3. `git add` the inventory, review `git status` and the diff, then make the first commit.
4. Push to a private remote first, and check that README images and links render on GitHub.
5. Enable CI; add a CI badge only after a passing run.
6. Make the repository public. Do not attach `dist/CAD-GNN-demo.zip` or checkpoints unless
   §1 allows it.
