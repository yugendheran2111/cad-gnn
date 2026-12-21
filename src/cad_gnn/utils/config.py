"""Central configuration loading and project-relative path resolution."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT: Path = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG_PATH: Path = PROJECT_ROOT / "configs" / "config.yaml"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load a YAML configuration file (defaults to ``configs/config.yaml``)."""
    config_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path
    with config_path.open("r", encoding="utf-8") as fh:
        config = yaml.safe_load(fh)
    if not isinstance(config, dict):
        raise ValueError(f"Configuration at {config_path} must be a YAML mapping.")
    return config


def resolve_path(relative: str | Path) -> Path:
    """Resolve a project-relative path (as stored in the config) to an absolute path."""
    p = Path(relative)
    return p if p.is_absolute() else PROJECT_ROOT / p


def project_relative(path: str | Path) -> str:
    """Path relative to the project root, in POSIX form, for records written to disk.

    Keeps machine-specific absolute paths out of published result files; paths outside the
    project are reduced to their file name.
    """
    p = Path(path)
    try:
        return p.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return p.name


def resolve_device(setting: str = "auto") -> str:
    """Resolve the ``device`` config value to a torch device string."""
    if setting != "auto":
        return setting
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"
