"""Flatten frozen-split graph datasets into face tensors for face-only models.

Membership comes from the Stage 07 graph dataset (the frozen manifest); only the storage
changes. Each face keeps ``part_index`` (into ``part_ids``) and its canonical ``face_id``
so predictions can be mapped back to CAD parts. Identifiers are metadata, never inputs.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

FLAT_FORMAT = "1.0"


@dataclass
class FaceTensors:
    x: torch.Tensor            # float32 [F, D] (normalised preset columns)
    y: torch.Tensor            # int64 [F]
    part_index: torch.Tensor   # int64 [F] -> part_ids
    face_id: torch.Tensor      # int64 [F] canonical OCP face id within the part
    part_ids: list[str]
    split: str
    preset: str
    fingerprint: str           # identity of (split ids, preset, normalisation)

    def __len__(self) -> int:
        return int(self.y.shape[0])

    def to(self, device: torch.device) -> FaceTensors:
        return FaceTensors(self.x.to(device), self.y.to(device),
                           self.part_index.to(device), self.face_id.to(device),
                           self.part_ids, self.split, self.preset, self.fingerprint)


def flat_fingerprint(part_ids: list[str], preset: str, norm_key: str) -> str:
    h = hashlib.sha256("\n".join(part_ids).encode())
    h.update(f"|{preset}|{norm_key}|{FLAT_FORMAT}".encode())
    return h.hexdigest()[:20]


def flatten_dataset(ds, split: str, norm_key: str) -> FaceTensors:  # noqa: ANN001
    """Concatenate every graph of a :class:`CADGraphDataset` (in its stored order)."""
    xs, ys, pis, fids = [], [], [], []
    for i, pid in enumerate(ds.part_ids):
        d = ds.get(i)
        if d.part_id != pid:
            raise RuntimeError(f"dataset order mismatch at {i}: {d.part_id} != {pid}")
        xs.append(d.x)
        ys.append(d.y)
        pis.append(torch.full((d.num_nodes,), i, dtype=torch.long))
        fids.append(d.face_id)
    preset = ds.preset.name
    return FaceTensors(torch.cat(xs).contiguous(), torch.cat(ys), torch.cat(pis),
                       torch.cat(fids), list(ds.part_ids), split, preset,
                       flat_fingerprint(list(ds.part_ids), preset, norm_key))


def verify_against_dataset(flat: FaceTensors, ds, sample: int | None = None,  # noqa: ANN001
                           seed: int = 0) -> int:
    """Re-load parts from ``ds`` and require bit-identical features and labels.

    Returns the number of parts checked (all when ``sample`` is None).
    """
    if list(ds.part_ids) != flat.part_ids:
        raise AssertionError("part membership differs from the graph dataset")
    n = len(flat.part_ids)
    idx = (np.arange(n) if sample is None or sample >= n
           else np.sort(np.random.default_rng(seed).choice(n, sample, replace=False)))
    starts = torch.zeros(n + 1, dtype=torch.long)
    starts[1:] = torch.bincount(flat.part_index, minlength=n).cumsum(0)
    for i in idx:
        d = ds.get(int(i))
        a, b = int(starts[i]), int(starts[i + 1])
        if not (torch.equal(flat.x[a:b], d.x) and torch.equal(flat.y[a:b], d.y)
                and torch.equal(flat.face_id[a:b], d.face_id)):
            raise AssertionError(f"flattened faces differ for part {flat.part_ids[i]}")
    return len(idx)


def save_flat(flat: FaceTensors, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save({"format": FLAT_FORMAT, "x": flat.x, "y": flat.y,
                "part_index": flat.part_index, "face_id": flat.face_id,
                "part_ids": flat.part_ids, "split": flat.split, "preset": flat.preset,
                "fingerprint": flat.fingerprint}, tmp)
    tmp.replace(path)


def load_flat(path: Path, expected_fingerprint: str) -> FaceTensors | None:
    """Cached tensors, or None if absent/stale (cache is always rebuildable)."""
    if not path.exists():
        return None
    d = torch.load(path, weights_only=True)
    if d.get("format") != FLAT_FORMAT or d.get("fingerprint") != expected_fingerprint:
        return None
    return FaceTensors(d["x"], d["y"], d["part_index"], d["face_id"], list(d["part_ids"]),
                       d["split"], d["preset"], d["fingerprint"])


def face_batches(flat: FaceTensors, batch_size: int, shuffle: bool,
                 seed: int = 0, epoch: int = 0) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """Mini-batches of (x, y). Shuffling is a pure function of (seed, epoch), so a resumed
    run sees exactly the same order as an uninterrupted one."""
    n = len(flat)
    if shuffle:
        g = torch.Generator()
        g.manual_seed(seed * 100_003 + epoch)
        order = torch.randperm(n, generator=g).to(flat.x.device)
    else:
        order = None
    for s in range(0, n, batch_size):
        if order is None:
            yield flat.x[s:s + batch_size], flat.y[s:s + batch_size]
        else:
            ix = order[s:s + batch_size]
            yield flat.x[ix], flat.y[ix]
