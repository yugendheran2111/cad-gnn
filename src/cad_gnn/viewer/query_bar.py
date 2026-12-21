"""Command bar for natural-language CAD queries (input, chips, history, response, help)."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSizePolicy,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from cad_gnn.viewer import theme

QUERY_QSS = f"""
QWidget#querybar {{ background: {theme.PANEL}; border-top: 1px solid {theme.BORDER}; }}
QLineEdit#query {{ background: {theme.PANEL_ALT}; border: 1px solid {theme.BORDER};
                   border-radius: 6px; padding: 6px 10px; font-size: 10pt; }}
QLineEdit#query:focus {{ border-color: {theme.ACCENT}; }}
QPushButton#chip {{ background: {theme.PANEL_ALT}; border: 1px solid {theme.BORDER};
                    border-radius: 11px; padding: 2px 10px; color: {theme.MUTED};
                    font-size: 8.5pt; }}
QPushButton#chip:hover {{ border-color: {theme.ACCENT}; color: {theme.TEXT}; }}
QLabel#qresponse {{ color: {theme.TEXT}; font-size: 9pt; }}
QLabel#qresponse[state="error"] {{ color: {theme.WARNING}; }}
QLabel#qcount {{ background: #0C2A3F; border: 1px solid {theme.ACCENT}; border-radius: 9px;
                 padding: 1px 8px; color: {theme.TEXT}; font-weight: 600; }}
QWidget#querybar[presentation="true"] QLineEdit#query {{ font-size: 13pt; padding: 8px 12px; }}
QWidget#querybar[presentation="true"] QLabel#qresponse {{ font-size: 12pt; }}
"""


class HistoryLineEdit(QLineEdit):
    """Line edit with Up/Down command history."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.history: list[str] = []
        self._pos = 0

    def remember(self, text: str) -> None:
        text = text.strip()
        if text and (not self.history or self.history[-1] != text):
            self.history.append(text)
        self._pos = len(self.history)

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802
        if event.key() == Qt.Key_Up and self.history:
            self._pos = max(0, self._pos - 1)
            self.setText(self.history[self._pos])
            return
        if event.key() == Qt.Key_Down and self.history:
            self._pos = min(len(self.history), self._pos + 1)
            self.setText(self.history[self._pos] if self._pos < len(self.history) else "")
            return
        super().keyPressEvent(event)


class QueryBar(QWidget):
    submitted = Signal(str)
    restore_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("querybar")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setStyleSheet(QUERY_QSS)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 7, 10, 7)
        lay.setSpacing(5)
        row = QHBoxLayout()
        row.setSpacing(6)
        self.edit = HistoryLineEdit()
        self.edit.setObjectName("query")
        self.edit.setPlaceholderText("Ask about this CAD model...")
        self.edit.setClearButtonEnabled(False)
        self.edit.returnPressed.connect(self._submit)
        self.btn_run = QPushButton("Execute")
        self.btn_run.setObjectName("cta")
        self.btn_run.setStyleSheet("padding: 5px 14px; font-size: 9pt;")
        self.btn_run.clicked.connect(self._submit)
        self.btn_clear = QPushButton("Clear")
        self.btn_clear.setToolTip("Clear the query and restore the complete component")
        self.btn_clear.clicked.connect(self.clear)
        self.btn_help = QPushButton("?")
        self.btn_help.setToolTip("Supported queries")
        self.btn_help.setFixedWidth(30)
        self.btn_help.clicked.connect(self.show_help)
        self.lbl_count = QLabel("")
        self.lbl_count.setObjectName("qcount")
        self.lbl_count.setVisible(False)
        row.addWidget(QLabel("Ask"))
        row.addWidget(self.edit, 1)
        row.addWidget(self.lbl_count)
        row.addWidget(self.btn_run)
        row.addWidget(self.btn_clear)
        row.addWidget(self.btn_help)
        lay.addLayout(row)
        self.response = QLabel("Type a question about the loaded model, e.g. "
                               "“Show fillets” or “Show neighbours of face 12”. "
                               "Rule-based parser: deterministic, offline.")
        self.response.setObjectName("qresponse")
        self.response.setWordWrap(True)
        self.response.setTextInteractionFlags(Qt.TextSelectableByMouse)
        lay.addWidget(self.response)
        self.chips_row = QHBoxLayout()
        self.chips_row.setSpacing(5)
        self.chips_box = QWidget()
        self.chips_box.setLayout(self.chips_row)
        self.chips_row.setContentsMargins(0, 0, 0, 0)
        # Chips never widen the window: those that do not fit are hidden on resize.
        self.chips_box.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        lay.addWidget(self.chips_box)
        self.sections: dict[str, list[str]] = {}
        self._chips: list[QPushButton] = []

    # ------------------------------------------------------------------ API
    def _submit(self) -> None:
        text = self.edit.text().strip()
        if text:
            self.edit.remember(text)
            self.submitted.emit(text)

    def run(self, text: str) -> None:
        """Programmatic query (chips, help list, demo sequences)."""
        self.edit.setText(text)
        self._submit()

    def clear(self) -> None:
        self.edit.clear()
        self.lbl_count.setVisible(False)
        self.set_response("Cleared. Showing the complete component.", True)
        self.restore_requested.emit()

    def set_response(self, message: str, ok: bool, count: int | None = None) -> None:
        self.response.setText(message)
        self.response.setProperty("state", "ok" if ok else "error")
        self.response.style().unpolish(self.response)
        self.response.style().polish(self.response)
        if count is None:
            self.lbl_count.setVisible(False)
        else:
            self.lbl_count.setText(f"{count} face{'s' if count != 1 else ''}")
            self.lbl_count.setVisible(True)

    def set_suggestions(self, items: list[str]) -> None:
        for c in self._chips:
            c.hide()
            c.setParent(None)
            c.deleteLater()
        self._chips = []
        while self.chips_row.count():
            self.chips_row.takeAt(0)
        lbl = QLabel("Try:")
        lbl.setObjectName("muted")
        self.chips_row.addWidget(lbl)
        self._chips.append(lbl)  # type: ignore[arg-type]
        for text in items:
            b = QPushButton(text)
            b.setObjectName("chip")
            b.setCursor(Qt.PointingHandCursor)
            b.clicked.connect(lambda _=False, t=text: self.run(t))
            self.chips_row.addWidget(b)
            self._chips.append(b)
        self.chips_row.addStretch(1)
        self._fit_chips()

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._fit_chips()

    def _fit_chips(self) -> None:
        avail = self.chips_box.width() or self.width() - 20
        used = 0
        for w in self._chips:
            need = w.sizeHint().width() + self.chips_row.spacing()
            fits = used + need <= avail
            w.setVisible(fits)
            if fits:
                used += need

    def set_presentation(self, on: bool) -> None:
        self.setProperty("presentation", "true" if on else "false")
        self.chips_box.setVisible(not on)
        self.btn_help.setVisible(not on)
        self.style().unpolish(self)
        self.style().polish(self)
        for w in (self.edit, self.response):
            w.style().unpolish(w)
            w.style().polish(w)

    def show_help(self) -> None:
        dlg = QDialog(self)
        dlg.setWindowTitle("Supported natural-language queries")
        lay = QVBoxLayout(dlg)
        note = QLabel("Deterministic rule-based parser (no language model, works offline). "
                      "Double-click a query to run it. Different conditions combine with "
                      "AND; several classes or surface types combine with OR. Face ids are "
                      "zero-based. Scores are uncalibrated softmax values.")
        note.setWordWrap(True)
        note.setObjectName("muted")
        lay.addWidget(note)
        tree = QTreeWidget()
        tree.setHeaderHidden(True)
        for sec, items in self.sections.items():
            top = QTreeWidgetItem([sec])
            for q in items:
                QTreeWidgetItem(top, [q])
            tree.addTopLevelItem(top)
            top.setExpanded(True)

        def run(item: QTreeWidgetItem) -> None:
            if item.parent() is not None:
                dlg.accept()
                self.run(item.text(0))

        tree.itemDoubleClicked.connect(lambda it, _c: run(it))
        lay.addWidget(tree)
        dlg.resize(520, 640)
        dlg.exec()
