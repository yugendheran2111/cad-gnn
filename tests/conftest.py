"""Test categories for local runs and dataset-independent CI.

Markers (registered in pyproject.toml):
    dataset  needs the Autodesk Fusion 360 Gallery archive or the local feature/label stores
    model    needs the trained deployment checkpoint (checkpoints/gine/best.pt, not in Git)
    display  renders with VTK/Qt (off-screen rendering or a desktop session)
    gpu      needs a CUDA GPU

A marked test is skipped automatically when its requirement is missing. Set
``CAD_GNN_NO_DISPLAY=1`` to skip rendering tests on machines without OpenGL. CI runs
``pytest -m "not dataset and not model and not display and not gpu"``.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / "checkpoints" / "gine" / "best.pt"
MANIFEST = ROOT / "results" / "evaluation" / "deployment_manifest.json"
ARCHIVE = ROOT / "data" / "raw" / "downloads" / "s2.0.1.zip"


def _have_model() -> bool:
    return CHECKPOINT.exists() and MANIFEST.exists()


def _have_display() -> bool:
    if os.environ.get("CAD_GNN_NO_DISPLAY"):
        return False
    return os.name == "nt" or bool(os.environ.get("DISPLAY"))


def _have_gpu() -> bool:
    try:
        import torch

        return torch.cuda.is_available()
    except Exception:  # noqa: BLE001
        return False


# Whole files whose tests all need a requirement (keeps the test modules unchanged).
FILE_MARKERS: dict[str, tuple[str, ...]] = {
    "test_viewer.py": ("model", "display"),
}
# Individual tests (file::name prefix) that need a requirement.
TEST_MARKERS: dict[str, tuple[str, ...]] = {
    "test_bracket.py::test_external_prediction_without_labels": ("model",),
    "test_bracket.py::test_bracket_launch_without_dataset": ("model", "display"),
    "test_bracket.py::test_demo_sequence_dry_run": ("model", "display"),
    "test_queries.py::test_query_to_viewer_execution": ("model", "display"),
    "test_animation.py::test_animation_data_matches_verified_facts": ("model",),
    "test_animation.py::test_animation_results_come_from_cached_evaluation": ("model",),
    "test_animation.py::test_animation_graph_mapping": ("model",),
    "test_animation.py::test_animation_message_passing_uses_real_neighbourhoods": ("model",),
    "test_queries.py::test_geometry_queries_use_measured_attributes": ("model", "display"),
    "test_queries.py::test_masked_area_measurements_are_excluded": ("model", "display"),
    "test_queries.py::test_face_topology_queries": ("model", "display"),
    "test_queries.py::test_invalid_ids_and_missing_selection": ("model", "display"),
    "test_queries.py::test_empty_results_leave_view_unchanged": ("model", "display"),
    "test_queries.py::test_counts_distinguish_faces_from_features": ("model", "display"),
    "test_queries.py::test_confidence_and_statistics": ("model", "display"),
    "test_queries.py::test_ground_truth_unavailable_keeps_mode": ("model", "display"),
    "test_queries.py::test_repeated_filters_and_resets": ("model", "display"),
    "test_queries.py::test_missing_model_or_predictions": ("display",),
    "test_environment.py::test_pyvista_offscreen": ("display",),
}
# Existing skipif reasons that indicate local research data (archive, stores, splits).
DATA_REASONS = ("dataset", "archive", "stage 07", "split", "feature store")


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    have = {"model": _have_model(), "display": _have_display(), "gpu": None,
            "dataset": ARCHIVE.exists()}
    for item in items:
        fname = Path(str(item.fspath)).name
        key = f"{fname}::{item.originalname}"
        wanted = set(FILE_MARKERS.get(fname, ()))
        for prefix, marks in TEST_MARKERS.items():
            if key.startswith(prefix):
                wanted.update(marks)
        for m in item.iter_markers("skipif"):
            reason = str(m.kwargs.get("reason", "")).lower()
            if any(r in reason for r in DATA_REASONS):
                wanted.add("dataset")
        for name in sorted(wanted):
            item.add_marker(getattr(pytest.mark, name))
        for m in item.iter_markers():
            if m.name not in have:
                continue
            ok = have[m.name]
            if m.name == "gpu":
                ok = have["gpu"] = _have_gpu() if have["gpu"] is None else have["gpu"]
            if not ok:
                item.add_marker(pytest.mark.skip(reason=f"requires {m.name}"))
                break
