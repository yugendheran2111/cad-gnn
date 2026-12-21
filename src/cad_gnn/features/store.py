"""Versioned SQLite feature store: one file, one row per part (compressed npz blob).

A single SQLite file avoids tens of thousands of small files on the exFAT data drive,
supports safe resume (``INSERT OR REPLACE`` per part, periodic commits) and keeps memory
bounded (bundles are written as they arrive and read back one at a time). The schema
version and fingerprint are stored in ``meta`` and checked on every open: a store written
with a different schema is refused instead of being silently mixed.
"""

from __future__ import annotations

import json
import sqlite3
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from cad_gnn.features.bundle import FeatureBundle
from cad_gnn.features.schema import SCHEMA, FeatureSchema


class SchemaMismatchError(RuntimeError):
    """The store was written with a different feature schema."""


def default_store_path(processed_dir: Path, schema: FeatureSchema = SCHEMA) -> Path:
    return processed_dir / "features" / f"features_v{schema.version}.sqlite"


class FeatureStore:
    def __init__(self, path: Path, schema: FeatureSchema = SCHEMA) -> None:
        self.path, self.schema = Path(path), schema
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.con = sqlite3.connect(self.path)
        self.con.execute("PRAGMA journal_mode=WAL")
        self.con.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT)")
        self.con.execute("CREATE TABLE IF NOT EXISTS parts (part_id TEXT PRIMARY KEY, "
                         "status TEXT, record TEXT, bundle BLOB, updated REAL)")
        self.con.execute("CREATE TABLE IF NOT EXISTS runs (started REAL, finished REAL, "
                         "args TEXT, attempted INTEGER, elapsed REAL)")
        self._check_schema()

    def _check_schema(self) -> None:
        meta = dict(self.con.execute("SELECT key, value FROM meta"))
        fp = self.schema.fingerprint()
        if not meta:
            self.con.executemany("INSERT INTO meta VALUES (?, ?)", [
                ("schema_version", self.schema.version), ("schema_fingerprint", fp),
                ("schema", json.dumps(self.schema.to_dict())), ("created", str(time.time())),
            ])
            self.con.commit()
        elif meta.get("schema_fingerprint") != fp:
            raise SchemaMismatchError(
                f"{self.path} holds schema {meta.get('schema_version')} "
                f"({meta.get('schema_fingerprint')}), code is {self.schema.version} ({fp}). "
                "Use a new store path or bump SCHEMA_VERSION.")

    # ------------------------------------------------------------------ writes
    def put(self, record: dict[str, Any], bundle: bytes | None) -> None:
        self.con.execute("INSERT OR REPLACE INTO parts VALUES (?, ?, ?, ?, ?)",
                         (record["part_id"], record["status"],
                          json.dumps(record, default=str), bundle, time.time()))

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

    def records(self) -> list[dict[str, Any]]:
        return [json.loads(r[0]) for r in
                self.con.execute("SELECT record FROM parts ORDER BY part_id")]

    def runs(self) -> list[dict[str, Any]]:
        cols = ["started", "finished", "args", "attempted", "elapsed"]
        return [dict(zip(cols, r, strict=True)) for r in self.con.execute("SELECT * FROM runs")]

    def get(self, part_id: str) -> FeatureBundle | None:
        row = self.con.execute("SELECT bundle FROM parts WHERE part_id = ?",
                               (part_id,)).fetchone()
        if row is None or row[0] is None:
            return None
        return FeatureBundle.from_bytes(row[0])

    def iter_bundles(self) -> Iterator[FeatureBundle]:
        """Stream bundles in part-id order (one in memory at a time)."""
        cur = self.con.cursor()
        for (blob,) in cur.execute("SELECT bundle FROM parts WHERE bundle IS NOT NULL "
                                   "ORDER BY part_id"):
            yield FeatureBundle.from_bytes(blob)

    def blob_bytes(self) -> int:
        r = self.con.execute("SELECT COALESCE(SUM(LENGTH(bundle)), 0) FROM parts").fetchone()
        return int(r[0])

    def checkpoint(self) -> None:
        """Fold the WAL into the main file (so its size reflects the stored data)."""
        self.con.commit()
        self.con.execute("PRAGMA wal_checkpoint(TRUNCATE)")

    def close(self) -> None:
        self.checkpoint()
        self.con.close()
