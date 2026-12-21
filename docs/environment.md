# Environment setup

## Development system (Stage 01, 2026-12-12; for reference only)
| Item | Value |
|---|---|
| OS | Windows 11 Pro 10.0.26300 |
| Python | 3.11.9 (project `.venv`); 3.8/3.10/3.12/3.13 also installed globally, unused |
| GPU | NVIDIA GeForce GTX 1650, 4 GB VRAM, compute capability 7.5 (Turing) |
| Driver | 592.00 (supports CUDA ≤ 13.1) |
| RAM / disk | 16 GB RAM; project on a separate exFAT data drive |

> The original plan assumed an RTX 4050 Laptop GPU. The machine actually has a **GTX 1650 (4 GB)**.
> Plan batch sizes and model widths for 4 GB VRAM.

## Installed versions
| Package | Version |
|---|---|
| torch | 2.14.1+cu126 (CUDA 12.6 runtime bundled) |
| torch-geometric | 2.8.1 (pure Python; no pyg-lib/torch-scatter/torch-sparse needed) |
| cadquery-ocp | 7.9.3.1.1 (OpenCascade 7.9.3, imported as `OCP`) |
| vtk / pyvista | 9.6.2 / 0.49.3 |
| numpy / scipy / pandas | 2.4.6 / 1.17.1 / 3.1.2 |
| scikit-learn / networkx | 1.9.1 / 3.6.1 |
| matplotlib / seaborn | 3.11.2 / 0.13.2 |
| pytest / ruff / ipykernel | 9.2.0 / 0.17.7 / 7.4.0 |

The full resolved set is in `requirements-lock.txt`. Requirement files:

| File | Purpose |
|---|---|
| `requirements-runtime.txt` | viewer and inference only (no dataset, training or test tools) |
| `requirements.txt` | full research environment |
| `requirements-dev.txt` | CI entry point; includes `requirements.txt` (which already pins pytest and ruff) |
| `requirements-lock.txt` | exact versions of the development environment (CUDA 12.6 torch) |
| `requirements-animation.txt` | placeholder; Stage 14 video tooling is not yet defined |

Step-by-step instructions for each use case: [quickstart.md](quickstart.md).

## Reproducible setup (PowerShell)
```powershell
# from the repository root
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip setuptools wheel

# 1. CUDA PyTorch: must come from the PyTorch index (PyPI Windows wheels are CPU-only)
.\.venv\Scripts\python.exe -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126

# 2. Remaining dependencies
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 3. Local package (editable) with dev extras
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```
Exact reproduction: `pip install -r requirements-lock.txt` (it includes the cu126 extra index URL),
then `pip install -e . --no-deps`.

## Activation
```powershell
.\.venv\Scripts\Activate.ps1          # PowerShell
.venv\Scripts\activate.bat            # cmd.exe
source .venv/Scripts/activate         # Git Bash
```
If PowerShell blocks the script: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.
VS Code is configured to use `.venv` via `.vscode/settings.json`.

## Validation
```powershell
python scripts/check_environment.py   # 11 checks; writes results/plots/environment_check_pyvista.png
pytest                                # tests/test_environment.py
ruff check .
```

## Technical decisions
- **cu126 build:** CUDA 12.6 wheels include `sm_75` kernels for the GTX 1650 and run on driver 592.
  cu128/cu130 builds were not needed.
- **cadquery-ocp pinned to 7.9.3.1.1:** the newest 8.0.1.1.0 release is missing core bindings
  (`TopTools_IndexedMapOfShape`, `TopExp.MapShapes_s`) needed for B-Rep topology extraction.
  Version 7.9.3.1.1 uses the same VTK (9.6.2) as PyVista, so the two don't conflict.
- **No PyG compiled extensions:** `GINEConv` runs on the pure-Python PyG backend.
- **Video tooling (Manim, FFmpeg) deferred** to Stage 14.

## Troubleshooting
| Symptom | Cause / fix |
|---|---|
| `torch.cuda.is_available()` is False | CPU-only wheel was installed from PyPI. Reinstall from the cu126 index (step 1). Check `nvidia-smi` works. |
| `no kernel image is available for execution` | The wheel lacks `sm_75`. Check `torch.cuda.get_arch_list()`; stay on cu126. |
| `ImportError: cannot import name 'TopTools_IndexedMapOfShape'` | cadquery-ocp 8.0.x was installed. `pip install cadquery-ocp==7.9.3.1.1`. |
| CUDA out-of-memory | Only 4 GB of VRAM. Reduce `training.batch_size` / `model.hidden_channels`; close GPU-using apps (browsers, Steam). |
| PyVista window/render errors in headless runs | Use `pv.Plotter(off_screen=True)`; the check script already does. |
| Git: `detected dubious ownership in repository` | exFAT drives lack ownership metadata. Use a per-command exception (`git -c safe.directory=<repo path> ...`) or add the path to your own Git configuration. |
| `FutureWarning: torch.jit.script is deprecated` | Harmless warning raised on import by a dependency. |
