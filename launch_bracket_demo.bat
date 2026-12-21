@echo off
rem CAD-GNN Custom Mounting Bracket demo: uses the project virtual environment, no activation needed.
setlocal
set "ROOT=%~dp0"
set "PY=%ROOT%.venv\Scripts\pythonw.exe"
if not exist "%PY%" set "PY=%ROOT%.venv\Scripts\python.exe"
if not exist "%PY%" (
    echo Project virtual environment not found at "%ROOT%.venv".
    echo Create it as described in docs\environment.md, then run this file again.
    pause
    exit /b 1
)
start "" "%PY%" "%ROOT%scripts\launch_viewer.py" --example bracket %*
endlocal
