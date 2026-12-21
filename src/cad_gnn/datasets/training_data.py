"""Frozen-split datasets and DataLoaders for MLP and GNN experiments (Stage 07).

Every experiment reads the same immutable manifests in ``data/splits``, so MLP and GNN
models see identical graph membership; MLPs simply ignore ``edge_index`` (preset
``face_only``). Test data are only served with ``allow_test=True``.

Model inputs are ``x`` / ``edge_attr`` (optionally standardised with the train-fitted
statistics). ``face_id``, ``fusion_face_id``, ``part_id`` and validity masks travel as
metadata; ``y`` is the target.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch_geometric.loader import DataLoader

from cad_gnn.datasets.normalization import FeatureNormalizer
from cad_gnn.datasets.splitting import read_manifest
from cad_gnn.graph.dataset import CADGraphDataset
from cad_gnn.utils.config import load_config, resolve_path

SPLITS = ("train", "val", "test")
SUBSETS = (None, "strict_quality")


class TestSplitAccessError(PermissionError):
    """The test split was requested without ``allow_test=True``."""

    __test__ = False  # not a pytest class


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@dataclass(frozen=True)
class DataSettings:
    feature_store: Path
    alignment_store: Path
    split_dir: Path
    statistics: Path
    preset: str = "full"
    normalize: bool = True
    batch_size: int = 16
    num_workers: int = 0
    in_memory: bool = True
    seed: int = 42
    subset: str | None = None

    @classmethod
    def from_config(cls, cfg: dict[str, Any] | None = None, **overrides: Any) -> DataSettings:
        cfg = cfg or load_config()
        d, dl = cfg["dataset"], cfg.get("dataloader", {})
        kw = dict(feature_store=resolve_path(d["feature_store"]),
                  alignment_store=resolve_path(d["alignment_store"]),
                  split_dir=resolve_path(d["split_dir"]),
                  statistics=resolve_path(cfg["preprocessing"]["statistics"]),
                  preset=dl.get("preset", "full"),
                  normalize=bool(cfg["preprocessing"].get("normalize", True)),
                  batch_size=int(dl.get("batch_size", 16)),
                  num_workers=int(dl.get("num_workers", 0)),
                  in_memory=bool(dl.get("in_memory", True)),
                  seed=int(cfg["project"]["seed"]), subset=dl.get("subset"))
        kw.update(overrides)
        return cls(**kw)


def split_part_ids(split: str, split_dir: str | Path, *, allow_test: bool = False,
                   subset: str | None = None) -> list[str]:
    """Part ids of a frozen split (optionally the strict-quality subset)."""
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}; choose from {SPLITS}")
    if subset not in SUBSETS:
        raise ValueError(f"unknown subset {subset!r}; choose from {SUBSETS}")
    if split == "test" and not allow_test:
        raise TestSplitAccessError(
            "test split is held out; pass allow_test=True only for final evaluation")
    ids = read_manifest(Path(split_dir) / f"{split}.json")["part_ids"]
    if subset == "strict_quality":
        keep = set(read_manifest(Path(split_dir) / "strict_quality.json")["part_ids"])
        ids = [p for p in ids if p in keep]
    return ids


def load_normalizer(settings: DataSettings) -> FeatureNormalizer:
    """Train-fitted statistics, checked against the frozen training manifest."""
    train = read_manifest(settings.split_dir / "train.json")
    return FeatureNormalizer.load(settings.statistics, train_fingerprint=train["fingerprint"])


def build_dataset(split: str, settings: DataSettings, *, allow_test: bool = False,
                  preset: str | None = None,
                  normalizer: FeatureNormalizer | None = None) -> CADGraphDataset:
    """Labelled :class:`CADGraphDataset` over one frozen split."""
    ids = split_part_ids(split, settings.split_dir, allow_test=allow_test,
                         subset=settings.subset)
    if settings.normalize and normalizer is None:
        normalizer = load_normalizer(settings)
    ds = CADGraphDataset(settings.feature_store, part_ids=ids,
                         preset=preset or settings.preset, in_memory=settings.in_memory,
                         labels=settings.alignment_store,
                         normalizer=normalizer if settings.normalize else None)
    ds.split = split
    return ds


def _worker_init(worker_id: int) -> None:
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


def build_loader(dataset: CADGraphDataset, settings: DataSettings,
                 batch_size: int | None = None) -> DataLoader:
    """Shuffled (seeded) only for the training split; ordered otherwise."""
    split = getattr(dataset, "split", None)
    gen = torch.Generator()
    gen.manual_seed(settings.seed)
    return DataLoader(dataset, batch_size=batch_size or settings.batch_size,
                      shuffle=split == "train", generator=gen,
                      num_workers=settings.num_workers,
                      worker_init_fn=_worker_init if settings.num_workers else None,
                      persistent_workers=False)


def build_loaders(settings: DataSettings, *, include_test: bool = False,
                  preset: str | None = None) -> dict[str, DataLoader]:
    """train/val loaders (and test only when ``include_test``) sharing one normalizer."""
    norm = load_normalizer(settings) if settings.normalize else None
    splits = SPLITS if include_test else SPLITS[:2]
    return {s: build_loader(build_dataset(s, settings, allow_test=include_test,
                                          preset=preset, normalizer=norm), settings)
            for s in splits}
