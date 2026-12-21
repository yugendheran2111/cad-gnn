"""Environment validation checks shared by ``scripts/check_environment.py`` and the tests.

Each check returns a :class:`CheckResult`; checks never raise.
"""

from __future__ import annotations

import importlib
import importlib.metadata as md
import subprocess
import sys
import traceback
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from cad_gnn.utils.config import PROJECT_ROOT, load_config

REQUIRED_PACKAGES: dict[str, str] = {
    # import name -> distribution name
    "torch": "torch",
    "torch_geometric": "torch-geometric",
    "OCP": "cadquery-ocp",
    "numpy": "numpy",
    "scipy": "scipy",
    "pandas": "pandas",
    "networkx": "networkx",
    "sklearn": "scikit-learn",
    "matplotlib": "matplotlib",
    "seaborn": "seaborn",
    "pyvista": "pyvista",
    "vtk": "vtk",
    "PySide6": "PySide6-Essentials",
    "pyvistaqt": "pyvistaqt",
    "yaml": "pyyaml",
    "tqdm": "tqdm",
    "rich": "rich",
    "pytest": "pytest",
    "ruff": "ruff",
    "ipykernel": "ipykernel",
}


@dataclass
class CheckResult:
    name: str
    passed: bool
    detail: str
    critical: bool = True


def _run(name: str, fn: Callable[[], str], critical: bool = True) -> CheckResult:
    try:
        return CheckResult(name, True, fn(), critical)
    except Exception as exc:  # noqa: BLE001 - checks must report, not raise
        last = traceback.format_exception_only(type(exc), exc)[-1].strip()
        return CheckResult(name, False, last, critical)


def check_python() -> CheckResult:
    def fn() -> str:
        ver = sys.version.split()[0]
        if sys.version_info[:2] != (3, 11):
            raise RuntimeError(f"Python 3.11 expected, found {ver}")
        expected = (PROJECT_ROOT / ".venv").resolve()
        prefix = Path(sys.prefix).resolve()
        if prefix != expected:
            raise RuntimeError(f"Not running in project venv (sys.prefix={prefix})")
        return f"{ver} @ {prefix}"

    return _run("Python version / venv", fn)


def check_imports() -> CheckResult:
    def fn() -> str:
        missing: list[str] = []
        for mod, dist in REQUIRED_PACKAGES.items():
            try:
                importlib.import_module(mod)
                md.version(dist)
            except Exception as exc:  # noqa: BLE001
                missing.append(f"{mod} ({exc})")
        if missing:
            raise ImportError("; ".join(missing))
        return f"{len(REQUIRED_PACKAGES)} packages importable"

    return _run("Package imports", fn)


def package_versions() -> dict[str, str]:
    out: dict[str, str] = {}
    for dist in REQUIRED_PACKAGES.values():
        try:
            out[dist] = md.version(dist)
        except md.PackageNotFoundError:
            out[dist] = "MISSING"
    return out


def check_cuda() -> CheckResult:
    def fn() -> str:
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError(
                f"torch {torch.__version__} (CUDA build {torch.version.cuda}) "
                "reports no CUDA device"
            )
        idx = torch.cuda.current_device()
        props = torch.cuda.get_device_properties(idx)
        free, total = torch.cuda.mem_get_info(idx)
        return (
            f"{props.name}, sm_{props.major}{props.minor}, CUDA {torch.version.cuda}, "
            f"{free / 2**30:.2f}/{total / 2**30:.2f} GiB free"
        )

    return _run("PyTorch CUDA availability", fn)


def check_gpu_matmul() -> CheckResult:
    def fn() -> str:
        import torch

        torch.manual_seed(0)
        a = torch.randn(1024, 1024)
        b = torch.randn(1024, 1024)
        ref = a @ b
        gpu = (a.cuda() @ b.cuda()).cpu()
        torch.cuda.synchronize()
        err = (gpu - ref).abs().max().item()
        if err > 1e-2:
            raise RuntimeError(f"GPU/CPU matmul mismatch: max abs err {err:.3e}")
        return f"1024x1024 matmul OK (max abs err {err:.1e})"

    return _run("GPU tensor allocation + matmul", fn)


def _toy_graph():  # type: ignore[no-untyped-def]
    import torch
    from torch_geometric.data import Data

    # 4 nodes in a cycle, undirected (both directions), 8 node feats, 3 edge feats.
    # Reverse edges share attributes so the graph (incl. edge_attr) is undirected.
    src = torch.tensor([0, 1, 2, 3, 1, 2, 3, 0])
    dst = torch.tensor([1, 2, 3, 0, 0, 1, 2, 3])
    half_attr = torch.randn(4, 3)
    return Data(
        x=torch.randn(4, 8),
        edge_index=torch.stack([src, dst]),
        edge_attr=torch.cat([half_attr, half_attr]),
        y=torch.tensor([0, 1, 2, 1]),
    )


def check_pyg_graph() -> CheckResult:
    def fn() -> str:
        data = _toy_graph()
        data.validate(raise_on_error=True)
        if data.num_nodes != 4 or data.num_edges != 8 or not data.is_undirected():
            raise RuntimeError(f"Unexpected graph: {data}")
        return f"Data(nodes={data.num_nodes}, edges={data.num_edges}, undirected=True)"

    return _run("PyG graph creation", fn)


def check_gineconv() -> CheckResult:
    def fn() -> str:
        import torch
        from torch import nn
        from torch_geometric.nn import GINEConv

        device = "cuda" if torch.cuda.is_available() else "cpu"
        data = _toy_graph().to(device)
        conv = GINEConv(
            nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 16)), edge_dim=3
        ).to(device)
        out = conv(data.x, data.edge_index, data.edge_attr)
        out.sum().backward()
        if out.shape != (4, 16) or not torch.isfinite(out).all():
            raise RuntimeError(f"Bad GINEConv output {tuple(out.shape)}")
        return f"forward+backward on {device}, out {tuple(out.shape)}"

    return _run("GINEConv forward pass", fn)


def check_occ_box() -> CheckResult:
    def fn() -> str:
        from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
        from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE
        from OCP.TopExp import TopExp
        from OCP.TopTools import TopTools_IndexedMapOfShape

        shape = BRepPrimAPI_MakeBox(10.0, 20.0, 30.0).Shape()
        counts = {}
        for label, kind in (("faces", TopAbs_FACE), ("edges", TopAbs_EDGE)):
            m = TopTools_IndexedMapOfShape()
            TopExp.MapShapes_s(shape, kind, m)
            counts[label] = m.Extent()
        if counts != {"faces": 6, "edges": 12}:
            raise RuntimeError(f"Box topology wrong: {counts}")
        return f"box: {counts['faces']} unique faces, {counts['edges']} unique edges"

    return _run("OpenCascade box topology", fn)


def check_pyvista(png_path: Path) -> CheckResult:
    def fn() -> str:
        import pyvista as pv

        png_path.parent.mkdir(parents=True, exist_ok=True)
        plotter = pv.Plotter(off_screen=True, window_size=(400, 300))
        plotter.add_mesh(pv.Cube(x_length=1, y_length=2, z_length=3), color="steelblue",
                         show_edges=True)
        plotter.screenshot(str(png_path))
        plotter.close()
        size = png_path.stat().st_size
        if size < 1000:
            raise RuntimeError(f"PNG too small ({size} B)")
        shown = (
            png_path.relative_to(PROJECT_ROOT)
            if png_path.is_relative_to(PROJECT_ROOT)
            else png_path
        )
        return f"saved {shown} ({size} B)"

    return _run("PyVista off-screen render", fn)


def check_config() -> CheckResult:
    def fn() -> str:
        cfg = load_config()
        for key in ("project", "device", "dataset", "quality", "splits", "preprocessing",
                    "mlp", "gine", "training", "evaluation"):
            if key not in cfg:
                raise KeyError(f"missing section '{key}'")
        return f"configs/config.yaml OK (seed={cfg['project']['seed']})"

    return _run("YAML config loading", fn)


def check_local_package() -> CheckResult:
    def fn() -> str:
        import cad_gnn

        location = Path(cad_gnn.__file__).resolve()
        if not location.is_relative_to(PROJECT_ROOT / "src"):
            raise RuntimeError(f"cad_gnn imported from unexpected location {location}")
        return f"cad_gnn {cad_gnn.__version__} (editable, src/)"

    return _run("Local cad_gnn import", fn)


def check_pip() -> CheckResult:
    def fn() -> str:
        proc = subprocess.run(
            [sys.executable, "-m", "pip", "check"], capture_output=True, text=True, timeout=120
        )
        msg = (proc.stdout + proc.stderr).strip()
        if proc.returncode != 0:
            raise RuntimeError(msg)
        return msg.splitlines()[0] if msg else "OK"

    return _run("pip check", fn)


def run_all_checks(png_path: Path | None = None) -> list[CheckResult]:
    png = png_path or PROJECT_ROOT / "results" / "plots" / "environment_check_pyvista.png"
    return [
        check_python(),
        check_imports(),
        check_cuda(),
        check_gpu_matmul(),
        check_pyg_graph(),
        check_gineconv(),
        check_occ_box(),
        check_pyvista(png),
        check_config(),
        check_local_package(),
        check_pip(),
    ]
