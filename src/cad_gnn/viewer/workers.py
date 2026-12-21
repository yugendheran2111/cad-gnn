"""Background work: isolated CAD processing process + model inference thread.

* CAD import, topology, feature extraction and tessellation run in a separate *process*
  (spawned once, reused). A native crash there surfaces as an error message and the
  worker is restarted; the UI keeps running.
* Model inference runs on a Qt thread pool in the main process with the model loaded once.
* Every request carries an id; results for anything but the latest request are dropped,
  so a slow file can never replace a newer one.
* All scene/VTK updates happen on the Qt main thread via queued signals.
"""

from __future__ import annotations

import multiprocessing as mp
import traceback
from concurrent.futures import Future, ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from typing import Any

from PySide6.QtCore import QObject, QRunnable, QThreadPool, Signal

from cad_gnn.inference.cad_processing import CadProcessingError, process_step


def _process(path: str, quality: str) -> Any:
    return process_step(path, quality)


def _exit_with_parent() -> None:
    """Worker initialiser: exit as soon as the viewer process disappears (even if killed)."""
    import os
    import threading
    from multiprocessing.connection import wait

    parent = mp.parent_process()
    if parent is None:
        return

    def watch() -> None:
        wait([parent.sentinel])
        os._exit(0)

    threading.Thread(target=watch, daemon=True).start()


def _warm() -> int:
    import cad_gnn.inference.cad_processing  # noqa: F401  (imports OCP once)
    import cad_gnn.visualization.cad_mesh  # noqa: F401
    return 1


class CadService(QObject):
    """Runs :func:`process_step` in an isolated worker process."""

    finished = Signal(int, object)     # request id, CadPayload
    failed = Signal(int, str)          # request id, message

    def __init__(self, isolate: bool = True) -> None:
        super().__init__()
        self.isolate = isolate
        self._pool: ProcessPoolExecutor | None = None
        self._future: Future | None = None
        self.latest = 0

    def _executor(self) -> ProcessPoolExecutor:
        pool = self._pool
        if pool is None:
            pool = ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn"),
                                       initializer=_exit_with_parent)
            pool.submit(_warm)
            self._pool = pool
        return pool

    def warm_up(self) -> None:
        if self.isolate:
            self._executor()

    def submit(self, path: str, quality: str = "standard") -> int:
        self.latest += 1
        rid = self.latest
        if not self.isolate:
            try:
                self.finished.emit(rid, process_step(path, quality))
            except Exception as exc:  # noqa: BLE001
                self.failed.emit(rid, _message(exc))
            return rid
        pool = self._executor()
        fut = pool.submit(_process, path, quality)
        self._future = fut
        fut.add_done_callback(lambda f, r=rid, p=pool: self._done(r, f, p))
        return rid

    def _done(self, rid: int, fut: Future, pool: ProcessPoolExecutor) -> None:
        if fut.cancelled():
            return
        exc = fut.exception()
        if isinstance(exc, BrokenProcessPool) and self._pool is pool:
            self._pool = None   # only forget the pool that actually broke
        if rid != self.latest:
            return              # stale request: never reported
        if exc is None:
            self.finished.emit(rid, fut.result())
            return
        if isinstance(exc, BrokenProcessPool):
            self.failed.emit(rid, "The CAD kernel crashed while processing this file. The "
                                  "worker was restarted; the file may contain invalid "
                                  "geometry.")
            return
        self.failed.emit(rid, _message(exc))

    def cancel(self) -> None:
        """Abandon the current request; a busy worker process is terminated."""
        self.latest += 1
        fut, self._future = self._future, None
        if fut is not None and not fut.done() and self._pool is not None:
            pool, self._pool = self._pool, None
            for proc in list(getattr(pool, "_processes", {}).values()):
                proc.terminate()
            pool.shutdown(wait=False, cancel_futures=True)

    def shutdown(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=False, cancel_futures=True)
            self._pool = None


def _message(exc: BaseException) -> str:
    if isinstance(exc, CadProcessingError):
        return str(exc)
    return f"{type(exc).__name__}: {exc}"


class _Signals(QObject):
    done = Signal(int, object)
    error = Signal(int, str)


class FunctionTask(QRunnable):
    """Run ``fn()`` on the global thread pool and report back with the request id."""

    def __init__(self, rid: int, fn: Any) -> None:
        super().__init__()
        self.rid, self.fn = rid, fn
        self.signals = _Signals()

    def run(self) -> None:  # noqa: D401 - Qt entry point
        try:
            self.signals.done.emit(self.rid, self.fn())
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            self.signals.error.emit(self.rid, _message(exc))


def run_task(rid: int, fn: Any, on_done: Any, on_error: Any) -> FunctionTask:
    task = FunctionTask(rid, fn)
    task.signals.done.connect(on_done)
    task.signals.error.connect(on_error)
    QThreadPool.globalInstance().start(task)
    return task
