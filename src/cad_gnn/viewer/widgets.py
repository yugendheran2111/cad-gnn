"""Small custom widgets: legend with class filters, bars, metric cards, empty state."""

from __future__ import annotations

from collections.abc import Sequence

from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QColor, QLinearGradient, QPainter, QPen
from PySide6.QtWidgets import (
    QCheckBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from cad_gnn.viewer import theme
from cad_gnn.viewer.scene import Legend


def section(text: str) -> QLabel:
    lab = QLabel(text.upper())
    lab.setObjectName("section")
    return lab


def muted(text: str = "", name: str = "muted", wrap: bool = True) -> QLabel:
    lab = QLabel(text)
    lab.setObjectName(name)
    lab.setWordWrap(wrap)
    return lab


class Swatch(QWidget):
    def __init__(self, colour: str, size: int = 12) -> None:
        super().__init__()
        self.colour = colour
        self.setFixedSize(size, size)

    def paintEvent(self, _event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(QPen(QColor(theme.BORDER), 1))
        p.setBrush(QColor(self.colour))
        p.drawRoundedRect(QRectF(0.5, 0.5, self.width() - 1, self.height() - 1), 3, 3)


class MetricCard(QFrame):
    def __init__(self, label: str) -> None:
        super().__init__()
        self.setObjectName("card")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 7, 10, 7)
        lay.setSpacing(1)
        self.value = QLabel("–")
        self.value.setObjectName("metric")
        lay.addWidget(self.value)
        lay.addWidget(muted(label, "note"))

    def set(self, text: str, tooltip: str = "") -> None:
        self.value.setText(text)
        self.setToolTip(tooltip)


class BarList(QWidget):
    """Compact labelled horizontal bars (class distribution or top-k scores)."""

    def __init__(self, row_height: int = 18) -> None:
        super().__init__()
        self.rows: list[tuple[str, str, float, str]] = []
        self.row_height = row_height
        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)

    def set_rows(self, rows: Sequence[tuple[str, str, float, str]]) -> None:
        """rows: (colour, label, fraction 0..1, value text)."""
        self.rows = list(rows)
        self.setFixedHeight(max(1, len(self.rows)) * self.row_height + 2)
        self.update()

    def paintEvent(self, _event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w = self.width()
        label_w = min(110, int(w * 0.42))
        value_w = 46
        bar_w = max(10, w - label_w - value_w - 8)
        fm = p.fontMetrics()
        for i, (colour, label, frac, value) in enumerate(self.rows):
            y = i * self.row_height
            mid = y + self.row_height / 2
            p.setPen(QColor(theme.TEXT))
            p.drawText(QRectF(0, y, label_w - 6, self.row_height),
                       Qt.AlignVCenter | Qt.AlignLeft,
                       fm.elidedText(label, Qt.ElideRight, label_w - 6))
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(theme.SUBTLE))
            p.drawRoundedRect(QRectF(label_w, mid - 4, bar_w, 8), 3, 3)
            if frac > 0:
                p.setBrush(QColor(colour))
                p.drawRoundedRect(QRectF(label_w, mid - 4, max(3.0, bar_w * frac), 8), 3, 3)
            p.setPen(QColor(theme.MUTED))
            p.drawText(QRectF(w - value_w, y, value_w, self.row_height),
                       Qt.AlignVCenter | Qt.AlignRight, value)


class GradientBar(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.lo, self.hi = 0.0, 1.0
        self.threshold: float | None = None
        self.setFixedHeight(34)

    def set_range(self, lo: float, hi: float, threshold: float | None) -> None:
        self.lo, self.hi, self.threshold = lo, hi, threshold
        self.update()

    def paintEvent(self, _event) -> None:  # noqa: N802
        import matplotlib

        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w = self.width()
        g = QLinearGradient(0, 0, w, 0)
        cmap = matplotlib.colormaps["viridis"]
        for k in range(11):
            r, gg, b, _ = cmap(0.12 + 0.88 * k / 10)
            g.setColorAt(k / 10, QColor.fromRgbF(r, gg, b))
        p.setPen(Qt.NoPen)
        p.setBrush(g)
        p.drawRoundedRect(QRectF(0, 2, w, 10), 3, 3)
        if self.threshold is not None and self.hi > self.lo:
            x = (self.threshold - self.lo) / (self.hi - self.lo) * w
            p.setPen(QPen(QColor(theme.TEXT), 2))
            p.drawLine(int(x), 0, int(x), 14)
        p.setPen(QColor(theme.MUTED))
        p.drawText(QRectF(0, 16, w / 2, 16), Qt.AlignLeft, f"{self.lo:.2f} low")
        p.drawText(QRectF(w / 2, 16, w / 2, 16), Qt.AlignRight, f"high {self.hi:.2f}")


class LegendWidget(QWidget):
    """Mode-dependent legend; class rows are checkable filters."""

    filters_changed = Signal(object)   # set of class names

    def __init__(self) -> None:
        super().__init__()
        self.lay = QVBoxLayout(self)
        self.lay.setContentsMargins(0, 0, 0, 0)
        self.lay.setSpacing(3)
        self.checks: dict[str, QCheckBox] = {}
        self.title = muted("", "muted")
        self.gradient = GradientBar()
        self.rows = QWidget()
        self.rows_lay = QVBoxLayout(self.rows)
        self.rows_lay.setContentsMargins(0, 0, 0, 0)
        self.rows_lay.setSpacing(2)
        self.note = muted("", "note")
        buttons = QHBoxLayout()
        self.all_btn = QPushButton("Show all")
        self.none_btn = QPushButton("Hide all")
        for b in (self.all_btn, self.none_btn):
            buttons.addWidget(b)
        self.all_btn.clicked.connect(lambda: self._set_all(True))
        self.none_btn.clicked.connect(lambda: self._set_all(False))
        self.lay.addWidget(self.title)
        self.lay.addWidget(self.gradient)
        self.lay.addWidget(self.rows)
        self.lay.addLayout(buttons)
        self.lay.addWidget(self.note)
        self.selected: set[str] | None = None

    def set_legend(self, legend: Legend, selected: set[str] | None) -> None:
        self.selected = selected
        self.title.setText(legend.title)
        while self.rows_lay.count():
            item = self.rows_lay.takeAt(0)
            w = item.widget()
            if w is not None:
                w.hide()
                w.setParent(None)
                w.deleteLater()
        self.checks = {}
        for e in legend.entries:
            row = QWidget()
            h = QHBoxLayout(row)
            h.setContentsMargins(2, 0, 2, 0)
            h.setSpacing(6)
            if e.key is not None:
                cb = QCheckBox()
                cb.setChecked(selected is None or e.key in selected)
                cb.toggled.connect(self._emit)
                cb.setToolTip(f"Show or hide {e.label} faces")
                self.checks[e.key] = cb
                h.addWidget(cb)
            h.addWidget(Swatch(e.colour))
            h.addWidget(QLabel(e.label), 1)
            if e.count is not None:
                c = muted(str(e.count), "muted", wrap=False)
                c.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
                h.addWidget(c)
            self.rows_lay.addWidget(row)
        self.gradient.setVisible(legend.gradient is not None)
        self.note.setText(legend.note)
        self.note.setVisible(bool(legend.note))
        has_filters = bool(self.checks)
        self.all_btn.setVisible(has_filters)
        self.none_btn.setVisible(has_filters)

    def _set_all(self, on: bool) -> None:
        for cb in self.checks.values():
            cb.blockSignals(True)
            cb.setChecked(on)
            cb.blockSignals(False)
        self._emit()

    def _emit(self) -> None:
        chosen = {k for k, cb in self.checks.items() if cb.isChecked()}
        self.filters_changed.emit(None if len(chosen) == len(self.checks) else chosen)


class EmptyState(QWidget):
    open_requested = Signal()
    example_requested = Signal()
    bracket_requested = Signal()

    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("central")
        lay = QVBoxLayout(self)
        lay.addStretch(1)
        title = QLabel("Open a CAD model to recognise its features")
        title.setObjectName("title")
        title.setAlignment(Qt.AlignCenter)
        sub = muted("Drop a .step / .stp file here, open one from disk, or load a verified "
                    "validation example. Each B-Rep face is classified by the deployed "
                    "edge-aware GNN.")
        sub.setAlignment(Qt.AlignCenter)
        sub.setMaximumWidth(460)
        row = QHBoxLayout()
        row.addStretch(1)
        open_btn = QPushButton("Open STEP…")
        open_btn.setObjectName("cta")
        ex_btn = QPushButton("Browse examples")
        ex_btn.setObjectName("cta")
        open_btn.clicked.connect(self.open_requested)
        ex_btn.clicked.connect(self.example_requested)
        br_btn = QPushButton("Custom Mounting Bracket")
        br_btn.setObjectName("cta")
        br_btn.setToolTip("Original parametric demo part (no dataset needed)")
        br_btn.clicked.connect(self.bracket_requested)
        row.addWidget(open_btn)
        row.addSpacing(10)
        row.addWidget(ex_btn)
        row.addSpacing(10)
        row.addWidget(br_btn)
        row.addStretch(1)
        lay.addWidget(title)
        lay.addSpacing(8)
        h = QHBoxLayout()
        h.addStretch(1)
        h.addWidget(sub)
        h.addStretch(1)
        lay.addLayout(h)
        lay.addSpacing(18)
        lay.addLayout(row)
        lay.addSpacing(10)
        hint = muted("Ctrl+O open · Ctrl+E examples · F1 shortcuts", "note")
        hint.setAlignment(Qt.AlignCenter)
        lay.addWidget(hint)
        lay.addStretch(2)
