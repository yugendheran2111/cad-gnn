"""Lightweight read access to verified labels (no OCP import; safe in DataLoader workers).

For a verified part, node ``i`` of the Stage 05 graph (canonical ``face_id == i``) has

    fusion_face_id[i]  original Fusion face index (line of ``breps/seg/<id>.seg``)
    y[i]               = original_operation_labels[fusion_face_id[i]]
"""

from __future__ import annotations

import io
import os
import sqlite3
from dataclasses import dataclass
from pathlib import Path

import numpy as np

VERIFIED_PREFIX = "verified"


def decode_arrays(blob: bytes) -> dict[str, np.ndarray]:
    with np.load(io.BytesIO(blob), allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


class UnverifiedPartError(KeyError):
    """Labels were requested for a part whose alignment is not verified."""


@dataclass
class PartLabels:
    part_id: str
    status: str
    fusion_face_id: np.ndarray  # int64 [n]
    y: np.ndarray  # int64 [n]

    @property
    def ocp_face_of_fusion(self) -> np.ndarray:
        """Inverse mapping: canonical OCP face id of each Fusion face index."""
        inv = np.empty_like(self.fusion_face_id)
        inv[self.fusion_face_id] = np.arange(len(self.fusion_face_id))
        return inv


class LabelReader:
    """Read-only access to an alignment store; one connection per process."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(self.path)
        self._con: sqlite3.Connection | None = None
        self._pid: int | None = None
        self.meta = dict(self._connection().execute("SELECT key, value FROM meta"))

    def _connection(self) -> sqlite3.Connection:
        if self._con is None or self._pid != os.getpid():
            self._con = sqlite3.connect(f"file:{self.path.as_posix()}?mode=ro", uri=True,
                                        check_same_thread=False)
            self._pid = os.getpid()
        return self._con

    def statuses(self) -> dict[str, str]:
        return dict(self._connection().execute("SELECT part_id, status FROM parts"))

    def verified_ids(self) -> list[str]:
        return sorted(p for p, s in self.statuses().items() if s.startswith(VERIFIED_PREFIX))

    def get(self, part_id: str) -> PartLabels:
        row = self._connection().execute(
            "SELECT status, blob FROM parts WHERE part_id = ?", (part_id,)).fetchone()
        if row is None:
            raise UnverifiedPartError(f"{part_id}: not in alignment store")
        status, blob = row
        if not status.startswith(VERIFIED_PREFIX) or blob is None:
            raise UnverifiedPartError(f"{part_id}: alignment status {status}")
        arr = decode_arrays(blob)
        fid = arr["fusion_face_id"].astype(np.int64)
        y = arr["labels"].astype(np.int64)
        n = len(fid)
        if (np.sort(fid) != np.arange(n)).any() or (y < 0).any() or len(y) != n:
            raise ValueError(f"{part_id}: stored mapping is not a labelled bijection")
        return PartLabels(part_id, status, fid, y)

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        state["_con"] = None
        state["_pid"] = None
        return state
