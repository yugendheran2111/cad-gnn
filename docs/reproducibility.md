# Reproducibility

This page covers how to reproduce each result, what is frozen, and what was actually
tested. Commands assume Windows PowerShell from the repository root, with the project
virtual environment (see [quickstart.md](quickstart.md)).

## What is frozen

| Item | Identifier |
|---|---|
| Dataset | Fusion 360 Gallery Segmentation s2.0.1, archive ETag `ca3f3f1fe53cee9707e6d8afeac82a4a-397` |
| Feature schema | v1.1.0, fingerprint `cb94412066442fdc` |
| Alignment | v1.0 (thresholds in [label_alignment.md](label_alignment.md)) |
| Inclusion policy and splits | v1.0, seed 42. The train fingerprint `a10ec9e6dc645113…` is the SHA-256 of the sorted part ids. |
| Normalisation | v1.0, `results/metrics/normalization_statistics.json`, SHA-256 `cb6988a2afe1dd44…` |
| Seeds | 42, 123, 2026, fixed before training |
| Evaluation plan | `results/evaluation/frozen_evaluation_plan.json`, SHA-256 `1117e2a8212873ac…` |
| Deployed checkpoint | `checkpoints/gine/best.pt`, SHA-256 `fc84634ce59304ba…a01a9577d` |

- **Manifests are write-once.** `prepare_dataset.py` refuses to overwrite a manifest whose
  membership differs.
- **Loaders check fingerprints.** A manifest whose ids do not match its fingerprint is
  rejected.
- **Repeat runs match.** A second full preparation run reproduced every manifest, the
  normalisation statistics and the class weights byte for byte.

## Full pipeline (needs the dataset)

| Step | Command | Measured time on the development machine (6 CPU cores, GTX 1650) |
|---|---|---|
| Download and verify (3.33 GB) | `python scripts/download_dataset.py` | network-bound. Extraction took about 2.5 h on an exFAT drive. |
| Dataset statistics | `python scripts/inspect_dataset.py` | about 30 s from the archive |
| Topology validation | `python scripts/validate_topology.py --all --workers 4 --resume` | about 8 min |
| Feature store | `python scripts/extract_features.py --all --workers 5 --resume` | about 12–14 min |
| Graphs | `python scripts/build_graphs.py --all --workers 4 --resume` | about 1.5 min |
| Label alignment | `python scripts/align_labels.py --all --workers 6 --resume` | about 3 h |
| Filtering, splits, normalisation | `python scripts/prepare_dataset.py` | about 6 min |
| MLP baseline | `python scripts/train_mlp.py` | about 37 s |
| GINE model | `python scripts/train_gnn.py` | about 64 s |
| Ablations (6 variants × 3 seeds) | `python scripts/run_ablations.py` | 24.7 min in total |
| Freeze the evaluation plan | `python scripts/evaluate_final.py --freeze` | seconds |
| Final test evaluation | `python scripts/evaluate_final.py --allow-test` | minutes |

Running these steps again with the frozen versions should reproduce the reported numbers.
- **Non-determinism.** GPU training is not bit-for-bit deterministic. Expect small
  seed-level differences.
- **Re-evaluating the test split.** The official test split was evaluated once. Reports can
  be rebuilt from the cached predictions with
  `python scripts/evaluate_final.py --reports-only`. Running `--allow-test` again would
  re-open the test split, which this project's protocol does not do.

## Inference only (no dataset)

The following need only the code, `checkpoints/gine/best.pt`,
`results/evaluation/deployment_manifest.json`,
`results/metrics/normalization_statistics.json` and `assets/examples/training_reference.json`:

```powershell
python scripts/bracket_inference.py          # writes results/bracket/*
python scripts/bracket_query_demo.py         # query demo + demo sequence dry run
python scripts/launch_viewer.py --example bracket
python scripts/launch_viewer.py --step path\to\part.step
```

The checkpoint is **not in Git**: it is ignored, and its redistribution is not cleared. A
fresh clone can only run inference after the model is retrained or provided by the owner.

## Regenerating README figures

```powershell
python scripts/make_readme_banner.py     # assets/readme/project_banner.png (needs the checkpoint)
python scripts/make_readme_diagrams.py   # assets/readme/{pipeline,model_architecture,training_pipeline}.{svg,png}
python scripts/make_readme_gallery.py    # assets/readme/gallery/*.png (resized copies; originals untouched)
```

- **Diagrams.** Re-running produces byte-identical SVG and PNG files (verified by hash).
- **Banner.** It is rendered from the real inference pipeline and viewer scene, so it
  depends on the checkpoint and the VTK version.

## Portable demo package: what was tested (2026-12-13)

`python scripts/package_demo.py` writes `dist/CAD-GNN-demo.zip`. It is a **source
package**, not a self-contained executable: 106 files, 0.70 MB. It is **local only** until
redistribution of the weights is cleared.

Test procedure:

1. The zip was extracted to a temporary directory outside the project. That directory
   contained no `data/` folder, no SQLite stores and no training outputs.
2. A **new virtual environment** was created there, from the base Python 3.11
   installation. CPU-only `torch==2.14.1` was installed from the PyTorch CPU index, then
   `requirements-runtime.txt`. The resulting venv is 1.6 GB.
3. Checks, using that interpreter:
   - `cad_gnn` was imported from the extracted `src/`, and `PROJECT_ROOT` resolved to the
     extracted folder. CUDA was not available.
   - **`scripts/bracket_inference.py --repeats 1`:** ran successfully. All 61 predicted
     classes matched the project's `results/bracket/predictions.csv`, with a maximum
     score difference of 0.0.
   - **`scripts/bracket_query_demo.py`:** 43 queries, 37 answered and 6 intentionally
     rejected (the same as in the project). The demo sequence dry run gave 11 steps,
     765 frames and 0 failures.
   - **Viewer:** a GUI smoke test opened the bracket in the real `MainWindow` (built-in
     example). The window showed 61 faces with the expected class counts; opening and
     predicting took 3.0 s.
4. A Python audit hook recorded every Python-level `open`, `stat`, `listdir` and `scandir`
   during these runs. There were **zero accesses** to the original project directory.
   Native code is not covered by the hook, for example OpenCascade opening the STEP file
   by path. The only paths passed to it were inside the extracted package.

Not tested:
- a machine without the development tools installed;
- Windows 10;
- non-Windows systems;
- the `.bat` launchers (only the underlying Python scripts were tested).

## Continuous integration

Two GitHub Actions workflows run on pushes to `main` (they have not run yet: the
repository has not been pushed):

- `docs.yml` builds this website with `mkdocs build --strict` and deploys it to GitHub Pages.
- `ci.yml`:
- use Windows with Python 3.11 and CPU torch;
- run Ruff;
- run the dataset-independent tests:
  `pytest -m "not dataset and not model and not display and not gpu"`.

The tests are marked automatically by `tests/conftest.py`:

| Marker | Needs | Behaviour when missing |
|---|---|---|
| `dataset` | dataset archive, feature or label stores | skipped |
| `model` | `checkpoints/gine/best.pt` and the deployment manifest | skipped |
| `display` | a desktop session or off-screen OpenGL; disabled by `CAD_GNN_NO_DISPLAY=1` | skipped |
| `gpu` | CUDA | skipped |

Locally, 297 of the 338 tests are selected without any of these resources. They include
the synthetic-CAD tests, which build solids with OpenCascade and need no dataset.
