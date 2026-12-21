"""Stage 01 environment tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from cad_gnn.utils import environment as env


def _assert(result: env.CheckResult) -> None:
    assert result.passed, f"{result.name}: {result.detail}"


def test_python_and_venv() -> None:
    _assert(env.check_python())


def test_required_imports() -> None:
    _assert(env.check_imports())


@pytest.mark.gpu
def test_cuda_available() -> None:
    _assert(env.check_cuda())


@pytest.mark.gpu
def test_gpu_matmul() -> None:
    _assert(env.check_gpu_matmul())


def test_pyg_graph() -> None:
    _assert(env.check_pyg_graph())


def test_gineconv_forward() -> None:
    _assert(env.check_gineconv())


def test_occ_box_topology() -> None:
    _assert(env.check_occ_box())


def test_pyvista_offscreen(tmp_path: Path) -> None:
    png = tmp_path / "render.png"
    _assert(env.check_pyvista(png))
    assert png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_config_loading() -> None:
    _assert(env.check_config())


def test_local_package() -> None:
    _assert(env.check_local_package())


def test_pip_check() -> None:
    _assert(env.check_pip())
