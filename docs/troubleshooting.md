# Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `torch.cuda.is_available()` is False | A CPU wheel is installed. For GPU use, reinstall from `https://download.pytorch.org/whl/cu126` and check that `nvidia-smi` works. The viewer runs fine on CPU. |
| `no kernel image is available for execution` | The wheel lacks your GPU architecture. Stay on the cu126 build (it includes `sm_75`). |
| `ImportError: cannot import name 'TopTools_IndexedMapOfShape'` | cadquery-ocp 8.0.x is installed. Fix with `pip install cadquery-ocp==7.9.3.1.1`. |
| Viewer: "checkpoint not found" or a hash mismatch | `checkpoints/gine/best.pt` is missing or differs from `results/evaluation/deployment_manifest.json`. The checkpoint is not in Git: retrain it or obtain it from the owner. Do not edit the manifest to match another file. |
| Viewer: "Example unavailable" for `fillet`, `holes` and similar | Curated validation examples read STEP files from the local dataset. Use `--example bracket` or open your own STEP file instead. |
| A STEP file opens with an error | The file contains no solid, is not valid STEP, or OpenCascade cannot read it. The viewer shows the reason; the worker process is restarted automatically. |
| Out-of-distribution warning | The part's size, face count or surface types are outside the training reference. Treat the predictions with extra caution. |
| Blank or black 3-D view, or OpenGL errors | Update the GPU driver. Over Remote Desktop, try a local session. Tests: set `$env:CAD_GNN_NO_DISPLAY = "1"` to skip rendering tests. |
| `UnicodeEncodeError` in a console | Use a UTF-8 console (`$env:PYTHONIOENCODING = "utf-8"`). The query demo already avoids this error. |
| CUDA out of memory during training | The GTX 1650 has 4 GB. Reduce `--batch-size` or `--hidden-dim`, and close other GPU applications. |
| PowerShell refuses to activate the venv | Call `.\.venv\Scripts\python.exe` directly, or run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`. |
| Git: `detected dubious ownership` (exFAT or network drives) | Use a per-command exception, for example `git -c safe.directory=<repo path> status`, or add the path to your own Git configuration if you accept that. |
| `FutureWarning: torch.jit.script is deprecated` | Harmless warning from a dependency. |
| `.bat` launcher says the virtual environment is missing | The launchers expect `.venv` in the repository (or package) folder. Create it as in [quickstart.md](quickstart.md). |
