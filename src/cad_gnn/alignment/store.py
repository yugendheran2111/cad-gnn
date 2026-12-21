"""Versioned SQLite alignment store (one file, one row per part).

Row = part id, status, official split, JSON record (diagnostics) and a compressed ``.npz``
blob with the mapping (``fusion_face_id``), verified labels, per-face evidence of the final
pairs and the sparse evidence of every evaluated pair (so a frozen-threshold re-resolution
never needs to re-read geometry). ``meta`` holds the alignment version, the thresholds and
the Stage 04 schema fingerprint; opening a store written by incompatible code fails.
"""

from __future__ import annotations

import contextlib
import json
import math
import sqlite3
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np

from cad_gnn.alignment.align import ALIGNMENT_VERSION, AlignmentResult
from cad_gnn.alignment.resolve import THRESHOLDS, Thresholds
from cad_gnn.features.schema import SCHEMA


class AlignmentStoreMismatch(RuntimeError):
    """The store was written with another alignment version, thresholds or schema."""


def default_alignment_path(processed_dir: Path) -> Path:
    return processed_dir / "alignment" / f"alignment_v{ALIGNMENT_VERSION}.sqlite"


def _clean(v: Any) -> Any:
    if isinstance(v, float) and not math.isfinite(v):
        return None
    if isinstance(v, np.generic):
        return _clean(v.item())
    return v


def _connect_ro(path: Path) -> sqlite3.Connection:
    return sqlite3.connect(f"file:{Path(path).as_posix()}?mode=ro", uri=True,
                           check_same_thread=False)


class AlignmentStore:
    def __init__(self, path: Path, thresholds: Thresholds = THRESHOLDS,
                 read_only: bool = False, check_meta: bool = True) -> None:
        self.path = Path(path)
        self.thresholds = thresholds
        if read_only:
            self.con = _connect_ro(self.path)
        else:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.con = sqlite3.connect(self.path)
            self.con.execute("PRAGMA journal_mode=WAL")
            self.con.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, "
                             "value TEXT)")
            self.con.execute("CREATE TABLE IF NOT EXISTS parts (part_id TEXT PRIMARY KEY, "
                             "status TEXT, split TEXT, record TEXT, blob BLOB, updated REAL)")
            self.con.execute("CREATE TABLE IF NOT EXISTS runs (started REAL, finished REAL, "
                             "args TEXT, attempted INTEGER, elapsed REAL)")
        if check_meta:
            self._check_meta(read_only)

    def meta(self) -> dict[str, str]:
        return dict(self.con.execute("SELECT key, value FROM meta"))

    def _expected_meta(self) -> dict[str, str]:
        return {"alignment_version": ALIGNMENT_VERSION,
                "thresholds": json.dumps(self.thresholds.to_dict(), sort_keys=True),
                "feature_schema_fingerprint": SCHEMA.fingerprint()}

    def _check_meta(self, read_only: bool) -> None:
        meta = dict(self.con.execute("SELECT key, value FROM meta"))
        exp = self._expected_meta()
        if not meta and not read_only:
            self.con.executemany("INSERT INTO meta VALUES (?, ?)",
                                 [*exp.items(), ("created", str(time.time()))])
            self.con.commit()
            return
        bad = {k: (meta.get(k), v) for k, v in exp.items() if meta.get(k) != v}
        if bad:
            raise AlignmentStoreMismatch(f"{self.path}: incompatible store {bad}")

    # ------------------------------------------------------------------ writes
    def put(self, record: dict[str, Any], blob: bytes | None) -> None:
        rec = {k: _clean(v) for k, v in record.items()}
        self.con.execute("INSERT OR REPLACE INTO parts VALUES (?, ?, ?, ?, ?, ?)",
                         (rec["part_id"], rec["status"], rec.get("split"),
                          json.dumps(rec, default=str), blob, time.time()))

    def commit(self) -> None:
        self.con.commit()

    def add_run(self, started: float, args: dict[str, Any], attempted: int,
                elapsed: float) -> None:
        self.con.execute("INSERT INTO runs VALUES (?, ?, ?, ?, ?)",
                         (started, time.time(), json.dumps(args), attempted, elapsed))
        self.con.commit()

    # ------------------------------------------------------------------ reads
    def part_ids(self, status: str | None = None) -> set[str]:
        q, p = "SELECT part_id FROM parts", ()
        if status is not None:
            q, p = q + " WHERE status = ?", (status,)
        return {r[0] for r in self.con.execute(q, p)}

    def verified_ids(self) -> list[str]:
        return sorted(r[0] for r in self.con.execute(
            "SELECT part_id FROM parts WHERE status LIKE 'verified%'"))

    def records(self) -> list[dict[str, Any]]:
        return [json.loads(r[0]) for r in
                self.con.execute("SELECT record FROM parts ORDER BY part_id")]

    def runs(self) -> list[dict[str, Any]]:
        cols = ["started", "finished", "args", "attempted", "elapsed"]
        return [dict(zip(cols, r, strict=True)) for r in self.con.execute("SELECT * FROM runs")]

    def get(self, part_id: str) -> tuple[dict[str, Any], dict[str, np.ndarray]] | None:
        row = self.con.execute("SELECT record, blob FROM parts WHERE part_id = ?",
                               (part_id,)).fetchone()
        if row is None:
            return None
        arrays = AlignmentResult.arrays_from_bytes(row[1]) if row[1] is not None else {}
        return json.loads(row[0]), arrays

    def iter_parts(self) -> Iterator[tuple[dict[str, Any], dict[str, np.ndarray]]]:
        cur = self.con.cursor()
        for rec, blob in cur.execute("SELECT record, blob FROM parts ORDER BY part_id"):
            yield json.loads(rec), (AlignmentResult.arrays_from_bytes(blob)
                                    if blob is not None else {})

    def blob_bytes(self) -> int:
        r = self.con.execute("SELECT COALESCE(SUM(LENGTH(blob)), 0) FROM parts").fetchone()
        return int(r[0])

    def checkpoint(self) -> None:
        self.con.commit()
        self.con.execute("PRAGMA wal_checkpoint(TRUNCATE)")

    def close(self) -> None:
        with contextlib.suppress(sqlite3.OperationalError):  # read-only connection
            self.checkpoint()
        self.con.close()
