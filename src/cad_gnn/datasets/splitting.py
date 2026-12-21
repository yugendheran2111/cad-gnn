"""Grouping, duplicate fingerprints, group-aware stratified splitting and split manifests.

* **Design groups.** Part ids are ``<project>_<file hash>_<body index>``; parts sharing
  ``<project>_<file hash>`` are bodies of the same Fusion design (:func:`design_id`).
* **Geometry fingerprints** (labels and ids never used):
  ``exact``: pose-invariant (rotation/translation) but size-dependent: face count, edge
  count and the sorted multisets of (surface type, area mm^2) and (curve type, length mm,
  turning angle); ``shape``: additionally scale-invariant (area fraction, length /
  sqrt(total area)). Values are rounded, so the fingerprints detect exact and
  near-exact duplicates; they are not a similarity search.
* **Split.** Training groups (design + exact-duplicate union) are assigned greedily, rarest
  operation class first, to the split that keeps every tracked statistic closest to the
  target fraction of what has been assigned so far (parts, faces, per-class part presence,
  per-class face counts, graph-size bins). Ties break with a seeded RNG, so the result is a
  pure function of the inputs and the seed.
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from cad_gnn.features.bundle import FeatureBundle
from cad_gnn.features.schema import SCHEMA

SPLIT_VERSION = "1.0"


def design_id(part_id: str) -> str:
    return part_id.rsplit("_", 1)[0]


# ----------------------------------------------------------------------- fingerprints
def _digest(parts: Iterable[Any]) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(np.ascontiguousarray(p).tobytes() if isinstance(p, np.ndarray)
                 else repr(p).encode())
        h.update(b"|")
    return h.hexdigest()[:20]


def _sorted_rows(a: np.ndarray) -> np.ndarray:
    if a.size == 0:
        return a
    return a[np.lexsort(a.T[::-1])]


def geometry_fingerprints(bundle: FeatureBundle) -> tuple[str, str]:
    """(exact, shape) fingerprints of one part (see module docstring)."""
    nd, ed = SCHEMA.node_diagnostics, SCHEMA.edge_diagnostics
    surf = bundle.node_features[:, SCHEMA.columns("face", ["surface_type"])].argmax(1)
    area = bundle.node_diagnostics[:, nd.index("area_mm2")]
    curve = (bundle.edge_features[:, SCHEMA.columns("edge", ["curve_type"])].argmax(1)
             if bundle.num_edges else np.zeros(0, int))
    length = bundle.edge_diagnostics[:, ed.index("length_mm")] if bundle.num_edges \
        else np.zeros(0)
    theta = bundle.edge_diagnostics[:, ed.index("theta_mean_rad")] if bundle.num_edges \
        else np.zeros(0)
    theta = np.nan_to_num(theta, nan=9.0)
    total = float(np.abs(area).sum()) or 1.0
    head = (bundle.num_faces, bundle.num_edges)
    exact = _digest([head,
                     _sorted_rows(np.c_[surf, np.round(area, 2)]),
                     _sorted_rows(np.c_[curve, np.round(length, 3), np.round(theta, 3)])])
    shape = _digest([head,
                     _sorted_rows(np.c_[surf, np.round(area / total, 4)]),
                     _sorted_rows(np.c_[curve, np.round(length / np.sqrt(total), 4),
                                        np.round(theta, 3)])])
    return exact, shape


# ----------------------------------------------------------------------- grouping
class UnionFind:
    def __init__(self, items: Iterable[str]) -> None:
        self.parent = {i: i for i in items}

    def find(self, a: str) -> str:
        root = a
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[a] != root:
            self.parent[a], a = root, self.parent[a]
        return root

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            # smallest id becomes the root -> deterministic group ids
            lo, hi = sorted((ra, rb))
            self.parent[hi] = lo


def build_groups(part_ids: Sequence[str],
                 keys: Mapping[str, Mapping[str, str]]) -> dict[str, list[str]]:
    """Connected components of parts sharing any key value (e.g. design id, fingerprint).

    ``keys[kind][part_id]`` gives the key of a part for each grouping kind. Group ids are
    the smallest part id of the component.
    """
    uf = UnionFind(part_ids)
    for mapping in keys.values():
        first: dict[str, str] = {}
        for pid in sorted(part_ids):
            k = mapping.get(pid)
            if k is None:
                continue
            if k in first:
                uf.union(first[k], pid)
            else:
                first[k] = pid
    groups: dict[str, list[str]] = defaultdict(list)
    for pid in sorted(part_ids):
        groups[uf.find(pid)].append(pid)
    return dict(groups)


# ----------------------------------------------------------------------- stratified split
@dataclass(frozen=True)
class PartStats:
    num_faces: int
    class_faces: np.ndarray  # int64 [C]


def size_bins(num_faces: Sequence[int], n_bins: int = 4) -> np.ndarray:
    """Quantile bin edges of graph size (computed on the candidate pool only)."""
    q = np.quantile(np.asarray(num_faces, float), np.linspace(0, 1, n_bins + 1)[1:-1])
    return np.unique(q)


def _stat_vector(stats: PartStats, edges: np.ndarray) -> np.ndarray:
    c = stats.class_faces
    bins = np.zeros(len(edges) + 1)
    bins[np.searchsorted(edges, stats.num_faces, side="right")] = 1
    return np.concatenate([[1.0, stats.num_faces], (c > 0).astype(float),
                           c.astype(float), bins])


def stratified_group_split(groups: Mapping[str, Sequence[str]],
                           stats: Mapping[str, PartStats], val_fraction: float,
                           seed: int, size_bin_weight: float = 0.5,
                           ) -> tuple[list[str], list[str]]:
    """Deterministic group-aware multilabel stratification into (train, val) part ids."""
    if not 0.0 < val_fraction < 1.0:
        raise ValueError("val_fraction must be in (0, 1)")
    gids = sorted(groups)
    pool = [p for g in gids for p in groups[g]]
    edges = size_bins([stats[p].num_faces for p in pool])
    gvec = {g: np.sum([_stat_vector(stats[p], edges) for p in groups[g]], axis=0)
            for g in gids}
    total = np.sum(list(gvec.values()), axis=0)
    num_classes = len(next(iter(stats.values())).class_faces)
    k = len(total)
    w = np.ones(k)
    w[2 + 2 * num_classes:] = size_bin_weight
    scale = np.where(total > 0, val_fraction * total, 1.0)

    presence = total[2:2 + num_classes]
    rng = np.random.default_rng(seed)
    tiebreak = dict(zip(gids, rng.permutation(len(gids)), strict=True))

    def rarity(g: str) -> float:
        present = gvec[g][2:2 + num_classes] > 0
        return float(presence[present].min()) if present.any() else float("inf")

    order = sorted(gids, key=lambda g: (rarity(g), -gvec[g][1], tiebreak[g]))
    assigned = np.zeros(k)
    val = np.zeros(k)
    val_groups: set[str] = set()
    for g in order:
        v = gvec[g]
        after = assigned + v
        cost_val = np.sum(w * ((val + v - val_fraction * after) / scale) ** 2)
        cost_train = np.sum(w * ((val - val_fraction * after) / scale) ** 2)
        if cost_val < cost_train or (cost_val == cost_train and tiebreak[g] % 2 == 0):
            val += v
            val_groups.add(g)
        assigned = after
    train_ids = sorted(p for g in gids if g not in val_groups for p in groups[g])
    val_ids = sorted(p for g in val_groups for p in groups[g])
    return train_ids, val_ids


# ----------------------------------------------------------------------- manifests
class ManifestError(RuntimeError):
    """A split manifest is missing, corrupted or would be silently overwritten."""


def ids_fingerprint(part_ids: Iterable[str]) -> str:
    return hashlib.sha256("\n".join(sorted(part_ids)).encode()).hexdigest()


def write_manifest(path: Path, split: str, part_ids: Sequence[str],
                   meta: Mapping[str, Any], force: bool = False) -> dict[str, Any]:
    """Write an immutable manifest; an existing one with different ids is never replaced
    unless ``force`` is set."""
    ids = sorted(part_ids)
    if len(set(ids)) != len(ids):
        raise ManifestError(f"{split}: duplicate part ids")
    doc = {"split": split, "split_version": SPLIT_VERSION, "num_parts": len(ids),
           "fingerprint": ids_fingerprint(ids), **meta, "part_ids": ids}
    path = Path(path)
    if path.exists() and not force:
        old = json.loads(path.read_text(encoding="utf-8"))
        if old.get("fingerprint") != doc["fingerprint"]:
            raise ManifestError(f"{path} exists with different membership; "
                                "pass force=True to replace a frozen split")
        return old
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    return doc


def read_manifest(path: Path) -> dict[str, Any]:
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    ids = doc.get("part_ids")
    if ids is None or ids_fingerprint(ids) != doc.get("fingerprint") \
            or len(ids) != doc.get("num_parts"):
        raise ManifestError(f"{path}: fingerprint/count mismatch (manifest edited?)")
    return doc
