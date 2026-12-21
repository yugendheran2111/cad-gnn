"""Crash-isolated, resumable batch processing of dataset STEP files (CPU, process pool).

Used by ``scripts/validate_topology.py``; designed for reuse by later batch stages.

* Windows-safe ``spawn`` process pool; each worker opens the verified ZIP once and streams
  STEP members into **one** reusable temp file in a run-specific directory on the local
  temp drive (the dataset drive is exFAT with slow per-file access).
* One task in flight per worker, so per-part timeouts are measured from task start.
* Workers are recycled every ``tasks_per_child`` tasks to bound memory.
* A native crash (BrokenProcessPool) or timeout kills the pool; the culprit is recorded
  and the other in-flight parts are re-run one at a time in fresh processes.
* Only plain Python data crosses process boundaries (no live OCP objects).
"""

from __future__ import annotations

import contextlib
import json
import os
import sqlite3
import time
import traceback
import zipfile
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from typing import Any

TOP_DIR = "s2.0.1"
Task = tuple[str, str, "int | None"]  # (part_id, step path relative to dataset root, faces)

_W: dict[str, Any] = {}


def init_worker(source: str, archive: str, root: str, tmp_dir: str) -> None:
    """Per-process initialiser: open the ZIP once, choose a worker-local temp file."""
    _W["source"] = source
    _W["root"] = Path(root)
    _W["tmp_file"] = Path(tmp_dir) / f"w{os.getpid()}.stp"
    _W["zip"] = zipfile.ZipFile(archive) if source == "zip" else None


def _materialise(rel_step: str) -> tuple[Path, int]:
    if _W["source"] == "zip":
        data = _W["zip"].read(f"{TOP_DIR}/{rel_step}")
        _W["tmp_file"].write_bytes(data)
        return _W["tmp_file"], len(data)
    p = _W["root"] / rel_step
    return p, p.stat().st_size


def process_part(part_id: str, rel_step: str, expected_faces: int | None,
                 with_colors: bool = True, check_geometry: bool = True) -> dict[str, Any]:
    """Import + extract + validate one part; returns plain data only (picklable)."""
    from cad_gnn.cad.step_io import color_order_from_colors
    from cad_gnn.cad.step_reader import StepReadError, read_step
    from cad_gnn.cad.topology import extract_topology
    from cad_gnn.cad.topology_checks import validate_topology

    row: dict[str, Any] = {"part_id": part_id, "expected_faces": expected_faces,
                           "worker_pid": os.getpid()}
    t0 = time.perf_counter()
    try:
        path, nbytes = _materialise(rel_step)
        row["file_bytes"] = nbytes
        t1 = time.perf_counter()
        imp = read_step(path, with_colors=with_colors)
        t2 = time.perf_counter()
        topo = extract_topology(imp.shape, part_id, imp.face_colors)
        t3 = time.perf_counter()
        rep = validate_topology(topo, expected_faces, check_geometry=check_geometry)
        t4 = time.perf_counter()
    except StepReadError as exc:
        row.update(status="import_failed", errors=f"import:{exc}",
                   t_total=round(time.perf_counter() - t0, 4))
        return row
    except Exception as exc:  # noqa: BLE001 - isolate any failure to this part
        tb = traceback.format_exc(limit=3).strip().splitlines()[-1]
        row.update(status="exception", errors=f"{type(exc).__name__}:{exc}|{tb}",
                   t_total=round(time.perf_counter() - t0, 4))
        return row

    row.update(topo.summary())
    row.update(
        status="ok" if rep.ok else "invalid",
        face_count_match=expected_faces is None or expected_faces == topo.num_faces,
        brepcheck_valid=rep.flags.get("brepcheck_valid"),
        brepcheck_issues=rep.flags.get("brepcheck_issues", ""),
        closed=rep.flags["closed"],
        manifold=rep.flags["manifold"],
        errors=";".join(rep.errors),
        warnings=";".join(rep.warnings),
        file_length_unit=",".join(imp.file_length_units),
        length_scale_to_mm=imp.length_scale_to_mm,
        num_roots=imp.num_roots,
        free_shapes=imp.free_shape_count,
        import_warnings=";".join(imp.warnings),
        t_stage=round(t1 - t0, 4), t_read=round(t2 - t1, 4),
        t_topology=round(t3 - t2, 4), t_check=round(t4 - t3, 4),
        t_total=round(t4 - t0, 4),
    )
    if imp.face_colors is not None:
        c = color_order_from_colors(imp.face_colors)
        row.update(color_mismatches=c["mismatches"], color_ambiguous=c["ambiguous"],
                   color_uncoloured=c["uncoloured"])
    return row


# ----------------------------------------------------------------------------- storage
def open_db(path: Path) -> sqlite3.Connection:
    """Open (or create) the resumable result store."""
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE IF NOT EXISTS parts (part_id TEXT PRIMARY KEY, status TEXT, "
                "record TEXT, updated REAL)")
    con.execute("CREATE TABLE IF NOT EXISTS runs (started REAL, finished REAL, args TEXT, "
                "attempted INTEGER, elapsed REAL)")
    return con


def save(con: sqlite3.Connection, row: dict[str, Any]) -> None:
    con.execute("INSERT OR REPLACE INTO parts VALUES (?, ?, ?, ?)",
                (row["part_id"], row["status"], json.dumps(row, default=str), time.time()))


# ----------------------------------------------------------------------------- scheduling
class Runner:
    """Bounded process pool with crash isolation and per-part timeouts."""

    def __init__(self, workers: int, initargs: tuple, timeout: float, tasks_per_child: int,
                 task_kwargs: dict[str, Any],
                 func: Callable[..., dict[str, Any]] = process_part) -> None:
        self.workers, self.initargs, self.timeout = workers, initargs, timeout
        self.tasks_per_child, self.task_kwargs, self.func = tasks_per_child, task_kwargs, func
        self.pool = self._new_pool(workers)

    def _new_pool(self, n: int, recycle: bool = True) -> ProcessPoolExecutor:
        return ProcessPoolExecutor(
            max_workers=n, initializer=init_worker, initargs=self.initargs,
            max_tasks_per_child=self.tasks_per_child if recycle else None)

    @staticmethod
    def _kill(pool: ProcessPoolExecutor) -> None:
        procs = getattr(pool, "_processes", None) or {}
        for proc in list(procs.values()):
            with contextlib.suppress(Exception):
                proc.kill()
        pool.shutdown(wait=False, cancel_futures=True)

    def _failure(self, task: Task, status: str, msg: str) -> dict[str, Any]:
        return {"part_id": task[0], "expected_faces": task[2], "status": status,
                "errors": msg}

    def run(self, tasks: list[Task], on_result: Callable[[dict[str, Any]], None]) -> None:
        queue = list(reversed(tasks))
        inflight: dict[Future, tuple[Task, float]] = {}
        while queue or inflight:
            while queue and len(inflight) < self.workers:
                task = queue.pop()
                fut = self.pool.submit(self.func, *task, **self.task_kwargs)
                inflight[fut] = (task, time.perf_counter())
            done, _ = wait(inflight, timeout=2.0, return_when=FIRST_COMPLETED)
            suspects: list[Task] = []
            for fut in done:
                task, _start = inflight.pop(fut)
                try:
                    on_result(fut.result())
                except BrokenProcessPool:
                    suspects.append(task)
            now = time.perf_counter()
            overdue = {t[0] for t, s in inflight.values() if now - s > self.timeout}
            if not suspects and not overdue:
                continue
            # Pool is broken or a task hung: record culprits, retry the rest in isolation.
            for task, _s in inflight.values():
                if task[0] in overdue:
                    on_result(self._failure(task, "timeout", f"timeout>{self.timeout}s"))
                else:
                    suspects.append(task)
            inflight.clear()
            self._kill(self.pool)
            for task in suspects:
                on_result(self._run_isolated(task))
            self.pool = self._new_pool(self.workers)
        self.pool.shutdown(wait=True)

    def _run_isolated(self, task: Task) -> dict[str, Any]:
        pool = self._new_pool(1, recycle=False)
        try:
            return pool.submit(self.func, *task, **self.task_kwargs).result(
                timeout=self.timeout)
        except BrokenProcessPool:
            return self._failure(task, "crashed", "worker process crashed (native fault)")
        except TimeoutError:
            return self._failure(task, "timeout", f"timeout>{self.timeout}s")
        finally:
            self._kill(pool)
