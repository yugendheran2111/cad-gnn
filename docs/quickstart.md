# Quick start (Windows, PowerShell)

Every command was run on Windows 11 with Python 3.11.9. Other operating systems are untested.

## Requirements

| Use | Needs | Tested configuration |
|---|---|---|
| **A. Viewer and bracket demo** | Python 3.11; `requirements-runtime.txt`; the deployed checkpoint (not in Git); a desktop session with OpenGL | CPU-only torch works. A clean CPU runtime venv takes 1.6 GB of disk. Opening and predicting the bracket took 3 s. |
| **B. Training and evaluation** | everything in A plus `requirements.txt`; the dataset (3.33 GB archive, 16.73 GB extracted); a CUDA GPU is optional but used | GTX 1650 (4 GB) with CUDA 12.6 torch, 16 GB RAM, 6 CPU cores. Peak GPU memory was about 0.36 GB per run. Alignment is the slowest step (about 3 h). |
| **C. Tests** | `requirements-dev.txt`. Dataset, checkpoint, GPU and display are optional: tests that need them are skipped. | 297 of 338 tests run without any of them |
| **D. Animation (Stage 14)** | not defined yet. Manim and FFmpeg are deferred to Stage 14. | — |

The minimum hardware for A was not measured. The figures above are from the development
machine.

## 1. Create the environment

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
```

Install PyTorch from the PyTorch index, then the remaining packages. Choose one of the
following.

```powershell
# (A) viewer / inference only, CPU
.\.venv\Scripts\python.exe -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements-runtime.txt

# (B) full research environment, CUDA 12.6 (GTX 1650 and newer)
.\.venv\Scripts\python.exe -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

- **Exact reproduction** of the development environment:
  `pip install -r requirements-lock.txt`, then `pip install -e . --no-deps`.
- **cadquery-ocp** must stay on 7.9.x. Version 8.0.x lacks bindings this project uses.
- **PyVista, VTK and PySide6** are installed from PyPI by the requirements files.

Check the installation:

```powershell
.\.venv\Scripts\python.exe scripts\check_environment.py
```

## 2. Run the viewer

These commands need `checkpoints/gine/best.pt`, which is not included in Git. Either
train it (see [reproducibility.md](reproducibility.md)) or obtain it from the owner.

```powershell
launch_bracket_demo.bat                                   # the original mounting bracket
launch_viewer.bat                                         # empty viewer: drag in or open a STEP file
.\.venv\Scripts\python.exe scripts\launch_viewer.py --step C:\path\to\part.step
.\.venv\Scripts\python.exe scripts\launch_viewer.py --example bracket --device cpu
```

- **Curated validation examples** (`--example fillet` and others) need the local dataset.
  The bracket example does not.
- **Inside the viewer:**
  - keys 1–7 switch display modes;
  - clicking a face shows its prediction and top-3 scores;
  - Ctrl+B opens the bracket;
  - the **Export screenshot** menu saves viewport PNGs (Ctrl+S, 2×, optionally
    transparent), an application screenshot, or a per-face prediction report (CSV/JSON).

## 3. Ask questions

Type in the query bar under the viewport, for example:

```
Show cut faces
Show cylindrical cut faces
Show fillets below 80% confidence
Show neighbours of face 12
How many chamfers are there?
Top view
Reset everything
```

The parser is deterministic and rule-based; no language model is used. Type `help` for the
grammar, or see [natural_language_queries.md](natural_language_queries.md).

## 4. Command-line inference

```powershell
.\.venv\Scripts\python.exe scripts\bracket_inference.py      # results/bracket/predictions.{csv,json}
.\.venv\Scripts\python.exe scripts\bracket_query_demo.py     # scripted queries, off-screen
.\.venv\Scripts\python.exe scripts\create_mounting_bracket.py   # rebuild the bracket STEP
```

Every script accepts `--help`.

## 5. Run the tests

```powershell
.\.venv\Scripts\python.exe -m pytest                       # everything available on this machine
.\.venv\Scripts\python.exe -m pytest -m "not dataset and not model and not display and not gpu"
.\.venv\Scripts\ruff.exe check .
```

Set `$env:CAD_GNN_NO_DISPLAY = "1"` to skip rendering tests on a machine without a desktop.

## 6. Portable demo package (local only)

```powershell
.\.venv\Scripts\python.exe scripts\package_demo.py        # dist\CAD-GNN-demo.zip
```

- **Contents:** source and weights, with no Python and no dependencies. Unzip it, create a
  venv inside the folder as in step 1 (A), then run `launch_bracket_demo.bat`.
- **Do not share it** until redistribution of the weights is cleared; see
  [licensing_and_attribution.md](licensing_and_attribution.md).

If something fails, see [troubleshooting.md](troubleshooting.md).
