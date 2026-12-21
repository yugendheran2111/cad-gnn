"""Application bootstrap (high-DPI, theme, single model load)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QFont, QGuiApplication
from PySide6.QtWidgets import QApplication

from cad_gnn.viewer import theme


def create_app(argv: list[str] | None = None) -> QApplication:
    os.environ.setdefault("QT_API", "pyside6")
    app = QApplication.instance()
    if app is None:
        QGuiApplication.setHighDpiScaleFactorRoundingPolicy(
            Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
        app = QApplication(argv or sys.argv[:1])
        app.setApplicationName("CAD-GNN Viewer")
        app.setOrganizationName("CAD-GNN")
        app.setFont(QFont("Segoe UI", 9))
        app.setStyle("Fusion")
        app.setStyleSheet(theme.STYLESHEET)
    return app


def run(step: str | None = None, example: str | None = None, device: str = "cpu",
        size: tuple[int, int] | None = None, isolate: bool = True) -> int:
    app = create_app()
    from cad_gnn.viewer.main_window import MainWindow

    win = MainWindow(device=device, isolate=isolate)
    screen = app.primaryScreen().availableGeometry()
    w, h = size or (min(1600, int(screen.width() * 0.92)), min(960, int(screen.height() * 0.9)))
    win.resize(w, h)
    win.move(screen.center() - win.rect().center())
    win.show()
    if step:
        QTimer.singleShot(0, lambda: win.open_file(Path(step)))
    elif example is not None:
        QTimer.singleShot(0, lambda: win.open_example(int(example) if example.isdigit()
                                                      else example))
    return app.exec()
