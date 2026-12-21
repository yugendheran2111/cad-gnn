"""Lazy PyG dataset over the Stage 04 SQLite feature store (no separate graph cache).

Graphs are built on demand from the cached ``FeatureBundle`` blobs (decompress + index
arithmetic), so feature presets can change without regenerating storage and no data is
duplicated. Each process opens its own read-only SQLite connection (Windows ``spawn``
DataLoader workers receive a picklable dataset without the connection).
"""

from __future__ import annotations

import json
import os
import sqlite3
from collections.abc import Sequence
from pathlib import Path

import torch
from torch_geometric.data import Data, Dataset

from cad_gnn.alignment.labels import LabelReader, UnverifiedPartError
from cad_gnn.features.bundle import FeatureBundle
from cad_gnn.features.schema import SCHEMA, FeatureSchema
from cad_gnn.features.store import SchemaMismatchError
from cad_gnn.graph.build import apply_preset, bundle_to_data
from cad_gnn.graph.presets import GraphPreset, get_preset


def _connect_ro(path: Path) -> sqlite3.Connection:
    return sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True,
                           check_same_thread=False)


class CADGraphDataset(Dataset):
    """Indexed, lazily built CAD face-adjacency graphs.

    Parameters
    ----------
    store_path: Stage 04 feature store (SQLite).
    part_ids: subset/order of parts; default = every part stored with status ``ok``,
        sorted by part id (deterministic).
    preset: feature preset name or :class:`GraphPreset` applied on load.
    in_memory: keep every built full-width graph in RAM after its first load (per
        process), so later epochs skip decompression and construction. Presets are still
        applied on access, so they can change without rebuilding.
    labels: Stage 06 alignment store. When given, every graph carries ``y`` (torch.long
        [N], operation class) and ``fusion_face_id`` (torch.long [N]) with
        ``y[i] = annotation[fusion_face_id[i]]`` for canonical node ``face_id == i``. The
        default part list is then restricted to verified parts, and requesting an
        unverified part raises :class:`UnverifiedPartError`. Labels are targets only:
        they never enter ``x`` or ``edge_attr``.
    normalizer: fitted :class:`~cad_gnn.datasets.normalization.FeatureNormalizer`
        (Stage 07). Applied to a *copy* of each full-width graph before the preset is
        selected, so every preset sees the same train-fitted statistics; the store and the
        raw graph are never modified.
    """

    def __init__(self, store_path: str | Path, part_ids: Sequence[str] | None = None,
                 preset: str | GraphPreset = "full", transform=None,  # noqa: ANN001
                 schema: FeatureSchema = SCHEMA, in_memory: bool = False,
                 labels: str | Path | None = None,
                 normalizer=None) -> None:  # noqa: ANN001
        self.store_path = Path(store_path)
        self.normalizer = normalizer
        self.labels = LabelReader(labels) if labels is not None else None
        self.in_memory = in_memory
        self._cache: dict[str, Data] = {}
        self.preset = get_preset(preset)
        self.schema = schema
        self._con: sqlite3.Connection | None = None
        self._pid: int | None = None
        con = _connect_ro(self.store_path)
        try:
            meta = dict(con.execute("SELECT key, value FROM meta"))
            if meta.get("schema_fingerprint") != schema.fingerprint():
                raise SchemaMismatchError(
                    f"{self.store_path}: schema {meta.get('schema_version')} "
                    f"!= code schema {schema.version}")
            available = [r[0] for r in con.execute(
                "SELECT part_id FROM parts WHERE status = 'ok' AND bundle IS NOT NULL "
                "ORDER BY part_id")]
        finally:
            con.close()
        verified = set(self.labels.verified_ids()) if self.labels is not None else None
        if part_ids is None:
            self.part_ids = (available if verified is None
                             else [p for p in available if p in verified])
        else:
            avail = set(available)
            missing = [p for p in part_ids if p not in avail]
            if missing:
                raise KeyError(f"{len(missing)} part ids not in store, e.g. {missing[:3]}")
            if verified is not None:
                bad = [p for p in part_ids if p not in verified]
                if bad:
                    raise UnverifiedPartError(
                        f"{len(bad)} requested parts have no verified labels, e.g. {bad[:3]}")
            self.part_ids = list(part_ids)
        self._index = {p: i for i, p in enumerate(self.part_ids)}
        super().__init__(root=None, transform=transform)

    # PyG Dataset API ---------------------------------------------------------------
    def len(self) -> int:
        return len(self.part_ids)

    def get(self, idx: int) -> Data:
        return self.load(self.part_ids[idx])

    # helpers -----------------------------------------------------------------------
    def _connection(self) -> sqlite3.Connection:
        if self._con is None or self._pid != os.getpid():
            self._con = _connect_ro(self.store_path)
            self._pid = os.getpid()
        return self._con

    def bundle(self, part_id: str) -> FeatureBundle:
        row = self._connection().execute("SELECT bundle FROM parts WHERE part_id = ?",
                                          (part_id,)).fetchone()
        if row is None or row[0] is None:
            raise KeyError(part_id)
        return FeatureBundle.from_bytes(row[0])

    def load(self, part_id: str, preset: str | GraphPreset | None = None) -> Data:
        data = self._cache.get(part_id)
        if data is None:
            data = bundle_to_data(self.bundle(part_id), self.schema)
            if self.normalizer is not None:
                data = self.normalizer.transform(data, self.schema)
            if self.labels is not None:
                attach_labels(data, self.labels, part_id)
            if self.in_memory:
                self._cache[part_id] = data
        return apply_preset(data, preset or self.preset, self.schema)

    def index_of(self, part_id: str) -> int:
        return self._index[part_id]

    def get_by_part_id(self, part_id: str) -> Data:
        data = self.get(self.index_of(part_id))
        return data if self.transform is None else self.transform(data)

    def record(self, part_id: str) -> dict:
        row = self._connection().execute("SELECT record FROM parts WHERE part_id = ?",
                                          (part_id,)).fetchone()
        return json.loads(row[0]) if row else {}

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        state["_con"] = None
        state["_pid"] = None
        state["_cache"] = {}  # worker processes build their own cache
        return state

    def __repr__(self) -> str:
        n, e = self.preset.dims(self.schema)
        lab = ", labelled" if self.labels is not None else ""
        lab += ", normalized" if self.normalizer is not None else ""
        return (f"CADGraphDataset({len(self)} graphs, preset={self.preset.name}, "
                f"node_dim={n}, edge_dim={e}{lab})")


def attach_labels(data: Data, reader: LabelReader, part_id: str) -> Data:
    """Attach verified ``y`` and ``fusion_face_id`` to a graph built by ``bundle_to_data``.

    The graph's nodes are canonical OCP faces (``face_id == arange(N)``), which is exactly
    the index space of the stored mapping; both lengths are checked.
    """
    lab = reader.get(part_id)
    n = int(data.num_nodes)
    if len(lab.y) != n or not torch.equal(data.face_id, torch.arange(n)):
        raise ValueError(f"{part_id}: label count {len(lab.y)} != graph nodes {n} or "
                         "non-canonical face_id")
    data.y = torch.from_numpy(lab.y).long()
    data.fusion_face_id = torch.from_numpy(lab.fusion_face_id).long()
    return data
