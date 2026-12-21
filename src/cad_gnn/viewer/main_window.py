"""Main application window: toolbar, side panels, 3D viewport and status bar."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
from PySide6.QtCore import QSettings, Qt, QTimer
from PySide6.QtGui import QAction, QImage, QKeySequence, QPainter, QPixmap
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMenu,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSlider,
    QSplitter,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QToolBar,
    QToolButton,
    QVBoxLayout,
    QWidget,
)
from pyvistaqt import QtInteractor

from cad_gnn.inference import report
from cad_gnn.inference.cad_processing import STEP_SUFFIXES, CadPayload
from cad_gnn.inference.examples import (
    BUILTIN_EXAMPLES,
    BUILTIN_GT_NOTE,
    load_catalog,
    verified_ground_truth,
)
from cad_gnn.inference.ood import load_reference
from cad_gnn.inference.pipeline import GEOMETRY_NOTE, SCORE_NOTE, PartResult, run_predictions
from cad_gnn.inference.predictor import FeatureRecognizer
from cad_gnn.queries import QueryEngine, ViewerController
from cad_gnn.viewer import theme
from cad_gnn.viewer.query_bar import QueryBar
from cad_gnn.viewer.scene import MODE_LABELS, CadScene, DisplayMode
from cad_gnn.viewer.widgets import BarList, EmptyState, LegendWidget, MetricCard, muted, section
from cad_gnn.viewer.workers import CadService, run_task
from cad_gnn.visualization.operation_colours import OPERATION_COLOURS

SHORTCUTS: list[tuple[str, str]] = [
    ("Ctrl+O", "Open STEP file"), ("Ctrl+E", "Example browser"),
    ("Ctrl+R", "Run AI inference"), ("Esc", "Clear selection / leave presentation"),
    ("1 – 7", "Display modes (original … feature isolation)"),
    ("Home", "Reset view"), ("I", "Isometric view"), ("F", "Fit model"),
    ("Ctrl+1 … Ctrl+6", "Front, rear, top, bottom, left, right"),
    ("O", "Toggle orthographic / perspective"), ("T", "Toggle turntable rotation"),
    ("E", "Toggle CAD edges"), ("G", "Toggle graph overlay"),
    ("N", "Toggle neighbour highlighting"), ("A", "Toggle orientation axes"),
    ("Ctrl+S", "Export viewport PNG (2×)"), ("Ctrl+Shift+S", "Export application screenshot"),
    ("Ctrl+L or /", "Focus the query bar"), ("Up / Down in the query bar", "Query history"),
    ("Ctrl+B", "Open the Custom Mounting Bracket"),
    ("F10", "Presentation mode"), ("F11", "Fullscreen"), ("F1", "This shortcut list"),
    ("Left drag / right drag / wheel", "Rotate / zoom / zoom"),
    ("Middle drag or Shift+left drag", "Pan"), ("Click", "Select a face"),
]
VIEWS = ("front", "rear", "top", "bottom", "left", "right")


class MainWindow(QMainWindow):
    def __init__(self, device: str = "cpu", isolate: bool = True,
                 recognizer: FeatureRecognizer | None = None) -> None:
        super().__init__()
        self.setWindowTitle(theme.APP_TITLE)
        self.settings = QSettings("CAD-GNN", "Viewer")
        self.device = device
        self.quality = str(self.settings.value("mesh_quality", "standard"))
        self.auto_infer = self.settings.value("auto_infer", True, type=bool)
        self.recognizer = recognizer
        self.reference = load_reference()
        self.catalog = [dict(e) for e in BUILTIN_EXAMPLES] + load_catalog()
        self.cad = CadService(isolate=isolate)
        self.cad.finished.connect(self._cad_finished)
        self.cad.failed.connect(self._cad_failed)
        self.current: PartResult | None = None
        self._pending_example: dict[int, dict[str, Any]] = {}
        self._load_token = 0
        self._want_inference = False
        self._tasks: list[Any] = []
        self._presentation = False
        self._press: tuple[int, int] | None = None
        self.setAcceptDrops(True)
        self._build_ui()
        self.controller = WindowController(self)
        self.queries = QueryEngine(self.controller)
        self.query_bar.sections = self.queries.help_sections()
        self.query_bar.submitted.connect(self.ask)
        self.query_bar.restore_requested.connect(self.restore_component)
        self._suggestions: list[str] = []
        self._build_actions()
        self._update_enabled()
        self._update_suggestions()
        self.turntable = QTimer(self)
        self.turntable.setInterval(33)
        self.turntable.timeout.connect(lambda: self.scene.orbit(self.spin_speed.value() / 30))
        if self.recognizer is None:
            self._load_model()
        else:
            self._model_ready(0, self.recognizer)
        self.cad.warm_up()

    # ================================================================== UI
    def _build_ui(self) -> None:
        self.stack = QStackedWidget()
        self.empty = EmptyState()
        self.empty.open_requested.connect(self.open_dialog)
        self.empty.example_requested.connect(self.example_dialog)
        self.empty.bracket_requested.connect(lambda: self.open_example("bracket"))
        self.plotter = QtInteractor(self, auto_update=False)
        self.plotter.setAcceptDrops(False)
        try:
            self.plotter.enable_anti_aliasing("msaa", multi_samples=8)
        except Exception:  # noqa: BLE001
            self.plotter.enable_anti_aliasing("fxaa")
        self.plotter.enable_depth_peeling(number_of_peels=6)
        self._disable_vtk_keys()
        self.scene = CadScene(self.plotter)
        self.scene.on_change = self._scene_changed
        self.scene.set_axes_visible(True)
        iren = self.plotter.iren
        iren.add_observer("LeftButtonPressEvent", self._on_press)
        iren.add_observer("LeftButtonReleaseEvent", self._on_release)
        self.stack.addWidget(self.empty)
        self.stack.addWidget(self.plotter.interactor)
        self.left = self._scroll(self._left_panel(), 272)
        self.right = self._scroll(self._right_panel(), 300)
        self.query_bar = QueryBar()
        centre = QWidget()
        cl = QVBoxLayout(centre)
        cl.setContentsMargins(0, 0, 0, 0)
        cl.setSpacing(0)
        cl.addWidget(self.stack, 1)
        cl.addWidget(self.query_bar)
        split = QSplitter(Qt.Horizontal)
        split.addWidget(self.left)
        split.addWidget(centre)
        split.addWidget(self.right)
        split.setStretchFactor(1, 1)
        split.setCollapsible(1, False)
        split.setSizes([272, 1000, 300])
        self.splitter = split
        central = QWidget()
        central.setObjectName("central")
        lay = QVBoxLayout(central)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(split)
        self.setCentralWidget(central)
        self._status_bar()

    def _disable_vtk_keys(self) -> None:
        """Keyboard handling is Qt's: VTK's default keys (w, s, 3, q, e, ...) are disabled."""
        style = self.plotter.iren.interactor.GetInteractorStyle()
        if style is not None:
            style.AddObserver("CharEvent", lambda *_: None)
        self.plotter.iren.interactor.AddObserver("CharEvent", lambda *_: None, 100.0)
        if hasattr(self.plotter, "_key_press_event_callbacks"):
            self.plotter._key_press_event_callbacks.clear()

    @staticmethod
    def _scroll(widget: QWidget, width: int) -> QScrollArea:
        sa = QScrollArea()
        sa.setWidget(widget)
        sa.setWidgetResizable(True)
        sa.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        sa.setMinimumWidth(int(width * 0.8))
        sa.setMaximumWidth(int(width * 1.6))
        return sa

    def _panel(self) -> tuple[QWidget, QVBoxLayout]:
        w = QWidget()
        w.setObjectName("panel")
        lay = QVBoxLayout(w)
        lay.setContentsMargins(12, 8, 12, 12)
        lay.setSpacing(6)
        return w, lay

    def _slider(self, lo: int, hi: int, value: int, slot: Any) -> QSlider:
        s = QSlider(Qt.Horizontal)
        s.setRange(lo, hi)
        s.setValue(value)
        s.valueChanged.connect(slot)
        return s

    def _left_panel(self) -> QWidget:
        w, lay = self._panel()
        lay.addWidget(section("Component"))
        self.lbl_name = QLabel("No component loaded")
        self.lbl_name.setObjectName("title")
        self.lbl_name.setWordWrap(True)
        self.lbl_file = muted("")
        lay.addWidget(self.lbl_name)
        lay.addWidget(self.lbl_file)

        lay.addWidget(section("Display mode"))
        self.mode_group = QButtonGroup(self)
        self.mode_buttons: dict[DisplayMode, QPushButton] = {}
        grid = QGridLayout()
        grid.setSpacing(4)
        for i, m in enumerate(DisplayMode):
            b = QPushButton(f"{i + 1}  {MODE_LABELS[m]}")
            b.setObjectName("mode")
            b.setCheckable(True)
            b.clicked.connect(lambda _=False, mm=m: self.set_mode(mm))
            self.mode_group.addButton(b)
            self.mode_buttons[m] = b
            grid.addWidget(b, i // 2, i % 2)
        lay.addLayout(grid)

        lay.addWidget(section("Operations"))
        self.legend = LegendWidget()
        self.legend.filters_changed.connect(self._class_filter)
        lay.addWidget(self.legend)
        self.chk_ghost = QCheckBox("Show filtered faces as translucent")
        self.chk_ghost.setChecked(True)
        self.chk_ghost.toggled.connect(lambda on: self.scene.set_ghost_filtered(on))
        lay.addWidget(self.chk_ghost)

        self.conf_box = QWidget()
        cl = QVBoxLayout(self.conf_box)
        cl.setContentsMargins(0, 0, 0, 0)
        cl.addWidget(section("Confidence threshold"))
        self.lbl_thr = muted("")
        self.sld_thr = self._slider(13, 100, 50, self._threshold)
        self.chk_low_only = QCheckBox("Show only faces below threshold")
        self.chk_low_only.toggled.connect(lambda _: self._threshold(self.sld_thr.value()))
        cl.addWidget(self.lbl_thr)
        cl.addWidget(self.sld_thr)
        cl.addWidget(self.chk_low_only)
        lay.addWidget(self.conf_box)

        self.graph_box = QWidget()
        gl = QVBoxLayout(self.graph_box)
        gl.setContentsMargins(0, 0, 0, 0)
        gl.addWidget(section("Graph"))
        self.chk_overlay = QCheckBox("Graph overlay in other modes")
        self.chk_overlay.toggled.connect(lambda on: self.scene.set_graph_overlay(on))
        gl.addWidget(self.chk_overlay)
        gl.addWidget(muted("Node size", "note"))
        gl.addWidget(self._slider(3, 30, 10, lambda v: self.scene.set_node_scale(v / 10)))
        gl.addWidget(muted("CAD underlay opacity", "note"))
        gl.addWidget(self._slider(0, 100, 14,
                                  lambda v: self.scene.set_graph_cad_opacity(v / 100)))
        lay.addWidget(self.graph_box)

        lay.addWidget(section("Appearance"))
        self.chk_edges = QCheckBox("CAD boundary edges")
        self.chk_edges.setChecked(True)
        self.chk_edges.toggled.connect(lambda on: self.scene.set_edges_visible(on))
        self.chk_axes = QCheckBox("Orientation axes")
        self.chk_axes.setChecked(True)
        self.chk_axes.toggled.connect(lambda on: self.scene.set_axes_visible(on))
        self.chk_ortho = QCheckBox("Orthographic projection")
        self.chk_ortho.toggled.connect(lambda on: self.scene.set_parallel_projection(on))
        for c in (self.chk_edges, self.chk_axes, self.chk_ortho):
            lay.addWidget(c)
        lay.addWidget(muted("Model opacity", "note"))
        self.sld_opacity = self._slider(10, 100, 100, lambda v: self.scene.set_opacity(v / 100))
        lay.addWidget(self.sld_opacity)

        lay.addWidget(section("Camera"))
        cam = QGridLayout()
        cam.setSpacing(4)
        for i, v in enumerate(("isometric",) + VIEWS):
            b = QPushButton(v.capitalize() if v != "isometric" else "Iso")
            b.clicked.connect(lambda _=False, vv=v: self.scene.view(vv))
            cam.addWidget(b, i // 4, i % 4)
        lay.addLayout(cam)
        row = QHBoxLayout()
        self.chk_spin = QCheckBox("Turntable")
        self.chk_spin.toggled.connect(self._turntable)
        self.spin_speed = self._slider(5, 90, int(self.settings.value("spin", 20)),
                                       lambda v: self.settings.setValue("spin", v))
        self.spin_speed.setToolTip("Rotation speed (degrees per second)")
        row.addWidget(self.chk_spin)
        row.addWidget(self.spin_speed, 1)
        lay.addLayout(row)
        lay.addStretch(1)
        return w

    def _right_panel(self) -> QWidget:
        w, lay = self._panel()
        lay.addWidget(section("Summary"))
        grid = QGridLayout()
        grid.setSpacing(6)
        self.card_faces = MetricCard("B-Rep faces")
        self.card_edges = MetricCard("Shared CAD edges")
        self.card_classes = MetricCard("Predicted operations")
        self.card_time = MetricCard("Inference time")
        for i, c in enumerate((self.card_faces, self.card_edges, self.card_classes,
                               self.card_time)):
            grid.addWidget(c, i // 2, i % 2)
        lay.addLayout(grid)
        self.lbl_timing = muted("", "note")
        lay.addWidget(self.lbl_timing)

        lay.addWidget(section("Selected face"))
        self.lbl_face = muted("Click a face in the viewport.")
        self.lbl_face.setTextFormat(Qt.RichText)
        lay.addWidget(self.lbl_face)
        self.chk_nb = QCheckBox("Highlight neighbours and shared edges")
        self.chk_nb.toggled.connect(lambda on: self.scene.set_neighbour_highlight(on))
        lay.addWidget(self.chk_nb)
        lay.addWidget(muted("Top-3 model scores", "note"))
        self.bars_top = BarList()
        lay.addWidget(self.bars_top)

        lay.addWidget(section("Predicted distribution"))
        self.bars_dist = BarList()
        lay.addWidget(self.bars_dist)

        lay.addWidget(section("Notes"))
        self.lbl_warn = muted("", "warning")
        self.lbl_warn.setVisible(False)
        lay.addWidget(self.lbl_warn)
        self.lbl_gt = muted("", "note")
        lay.addWidget(self.lbl_gt)
        lay.addWidget(muted(GEOMETRY_NOTE, "note"))
        lay.addWidget(muted(SCORE_NOTE + " Published aggregate results (Stage 10): mean "
                            "official-test accuracy 81.6 %, macro-F1 0.735; unseen-design "
                            "macro-F1 0.719.", "note"))
        lay.addStretch(1)
        return w

    def _status_bar(self) -> None:
        sb = self.statusBar()
        self.lbl_status = QLabel("Ready")
        self.progress = QProgressBar()
        self.progress.setFixedWidth(140)
        self.progress.setRange(0, 0)
        self.progress.setVisible(False)
        self.btn_cancel = QPushButton("Cancel")
        self.btn_cancel.setVisible(False)
        self.btn_cancel.clicked.connect(self.cancel)
        self.lbl_model = QLabel("Model: loading…")
        self.lbl_device = QLabel(f"Device: {self.device.upper()}")
        self.lbl_sel = QLabel("Face: –")
        sb.addWidget(self.lbl_status, 1)
        sb.addWidget(self.progress)
        sb.addWidget(self.btn_cancel)
        for lab in (self.lbl_sel, self.lbl_model, self.lbl_device):
            sb.addPermanentWidget(lab)

    def _build_actions(self) -> None:
        tb = QToolBar("Main")
        tb.setMovable(False)
        tb.setToolButtonStyle(Qt.ToolButtonTextOnly)
        self.addToolBar(Qt.TopToolBarArea, tb)
        self.toolbar = tb

        def act(text: str, slot: Any, keys: str | None = None, tip: str = "",
                checkable: bool = False, add: bool = True) -> QAction:
            a = QAction(text, self)
            a.setCheckable(checkable)
            if keys:
                a.setShortcut(QKeySequence(keys))
                a.setShortcutContext(Qt.ApplicationShortcut)
            a.setToolTip(f"{tip or text}{f'  ({keys})' if keys else ''}")
            a.triggered.connect(slot)
            if add:
                tb.addAction(a)
            else:
                self.addAction(a)
            return a

        self.a_open = act("Open STEP", self.open_dialog, "Ctrl+O", "Open a .step/.stp file")
        self.a_examples = act("Examples", self.example_dialog, "Ctrl+E",
                              "Custom bracket and verified validation examples")
        self.a_bracket = act("Bracket demo", lambda: self.open_example("bracket"), "Ctrl+B",
                             "Open the Custom Mounting Bracket (original demo part)")
        self.a_infer = act("Run AI inference", self.run_inference, "Ctrl+R",
                           "Classify every B-Rep face with the deployed model")
        tb.widgetForAction(self.a_infer).setObjectName("primary")
        tb.addSeparator()
        self.a_reset = act("Reset view", self.scene.reset_view, "Home")
        self.a_iso = act("Isometric", lambda: self.scene.view("isometric"), "I")
        self.a_fit = act("Fit model", self.scene.fit, "F")
        tb.addSeparator()
        export = QMenu(self)
        for text, slot, keys in (
                ("Viewport PNG (2×)…", lambda: self.export_viewport(False), "Ctrl+S"),
                ("Viewport PNG, transparent background…",
                 lambda: self.export_viewport(True), None),
                ("Application screenshot…", self.export_app, "Ctrl+Shift+S"),
                (None, None, None),
                ("Prediction report (CSV)…", lambda: self.export_report("csv"), None),
                ("Prediction report (JSON)…", lambda: self.export_report("json"), None)):
            if text is None:
                export.addSeparator()
                continue
            a = QAction(text, self)
            a.triggered.connect(lambda _=False, f=slot: f())
            if keys:
                a.setShortcut(QKeySequence(keys))
                a.setShortcutContext(Qt.ApplicationShortcut)
                self.addAction(a)
            export.addAction(a)
        btn = QToolButton()
        btn.setText("Export screenshot")
        btn.setMenu(export)
        btn.setPopupMode(QToolButton.InstantPopup)
        self.export_button = btn
        tb.addWidget(btn)
        self.a_full = act("Fullscreen", self.toggle_fullscreen, "F11", checkable=True)
        self.a_present = act("Presentation", self.toggle_presentation, "F10",
                             "Hide panels and maximise the viewport")
        self.a_settings = act("Settings", self.settings_dialog)
        self.a_help = act("Shortcuts", self.shortcuts_dialog, "F1")
        for i, m in enumerate(DisplayMode):
            act(m.value, lambda _=False, mm=m: self.set_mode(mm), str(i + 1), add=False)
        for i, v in enumerate(VIEWS):
            act(v, lambda _=False, vv=v: self.scene.view(vv), f"Ctrl+{i + 1}", add=False)
        act("ortho", lambda: self.chk_ortho.toggle(), "O", add=False)
        act("spin", lambda: self.chk_spin.toggle(), "T", add=False)
        act("edges", lambda: self.chk_edges.toggle(), "E", add=False)
        act("overlay", lambda: self.chk_overlay.toggle(), "G", add=False)
        act("neighbours", lambda: self.chk_nb.toggle(), "N", add=False)
        act("axes", lambda: self.chk_axes.toggle(), "A", add=False)
        act("escape", self._escape, "Esc", add=False)
        act("query", self.focus_query, "Ctrl+L", add=False)
        slash = QAction(self)
        slash.setShortcut(QKeySequence("/"))
        slash.setShortcutContext(Qt.WindowShortcut)
        slash.triggered.connect(self.focus_query)
        self.addAction(slash)

    # ================================================================== model
    def _load_model(self) -> None:
        self._set_busy("Loading deployment model…")
        self._tasks.append(run_task(0, lambda: FeatureRecognizer(device=self.device),
                                    self._model_ready, self._model_failed))

    def _model_ready(self, _rid: int, rec: FeatureRecognizer) -> None:
        self.recognizer = rec
        self.lbl_model.setText(f"Model: {rec.manifest.model_label}")
        self.lbl_model.setToolTip(f"{rec.num_parameters:,} parameters · manifest "
                                  f"{rec.manifest.path.name} · checkpoint hash verified")
        self.lbl_device.setText(f"Device: {rec.device.type.upper()}")
        self._set_idle("Model ready")
        if self._want_inference:
            self.run_inference()

    def _model_failed(self, _rid: int, msg: str) -> None:
        self._set_idle("Model unavailable")
        QMessageBox.critical(self, "Model could not be loaded", msg)

    def set_device(self, device: str) -> None:
        if self.recognizer is not None:
            self.recognizer.to(device)
            self.device = device
            self.lbl_device.setText(f"Device: {self.recognizer.device.type.upper()}")

    # ================================================================== loading
    def open_dialog(self) -> None:
        start = str(self.settings.value("last_dir", str(Path.home())))
        path, _ = QFileDialog.getOpenFileName(self, "Open STEP file", start,
                                              "STEP files (*.step *.stp *.STEP *.STP)")
        if path:
            self.settings.setValue("last_dir", str(Path(path).parent))
            self.open_file(path)

    def open_file(self, path: str | Path, example: dict[str, Any] | None = None) -> int:
        if self.progress.isVisible():
            self.cad.cancel()
        rid = self.cad.submit(str(path), self.quality)
        if example is not None:
            self._pending_example[rid] = example
        self._t_open = time.perf_counter()
        self._set_busy(f"Importing {Path(path).name}: STEP → topology → features → mesh…",
                       cancel=True)
        return rid

    def open_example(self, key_or_index: str | int = 0) -> None:
        from cad_gnn.inference.examples import ExampleError, example_step_path

        if not self.catalog:
            QMessageBox.warning(self, "No examples", "Example catalog not found.")
            return
        ex = (self.catalog[key_or_index] if isinstance(key_or_index, int) and
              0 <= key_or_index < len(self.catalog) else
              next((e for e in self.catalog if e["key"] == key_or_index), None))
        if ex is None:
            QMessageBox.warning(self, "Unknown example", str(key_or_index))
            return
        try:
            if ex.get("builtin"):
                from cad_gnn.inference.examples import builtin_step_path

                path = builtin_step_path(ex)
            else:
                path = example_step_path(ex["part_id"])
        except ExampleError as exc:
            QMessageBox.warning(self, "Example unavailable", str(exc))
            return
        self.open_file(path, ex)

    def _cad_finished(self, rid: int, payload: CadPayload) -> None:
        if rid != self.cad.latest:
            return  # stale result: a newer file was requested
        from cad_gnn.features.bundle import FeatureBundle

        example = self._pending_example.pop(rid, None)
        self._load_token += 1
        result = PartResult(payload, FeatureBundle.from_bytes(payload.bundle_bytes),
                            example=example, warnings=list(payload.warnings))
        result.timings_ms = dict(payload.timings_ms)
        self.current = result
        self.stack.setCurrentIndex(1)
        prep = self.scene.load(result)
        self._render_prep = payload.timings_ms.get("tessellation", 0.0) + prep
        self.chk_nb.setChecked(False)
        self._set_idle(f"Loaded {payload.name}: {result.num_faces} faces")
        self._refresh_panels()
        if self.auto_infer:
            self.run_inference()

    def _cad_failed(self, rid: int, msg: str) -> None:
        if rid != self.cad.latest:
            return
        self._pending_example.pop(rid, None)
        self._set_idle("Could not open the file")
        QMessageBox.warning(self, "Could not open the CAD file", msg)

    def cancel(self) -> None:
        self.cad.cancel()
        self._load_token += 1
        self._set_idle("Cancelled")

    # ================================================================== inference
    def run_inference(self) -> None:
        if self.current is None:
            self._set_idle("Open a STEP file first")
            return
        if self.recognizer is None:
            self._want_inference = True
            self._set_busy("Waiting for the model…")
            return
        self._want_inference = False
        token = self._load_token
        payload, example = self.current.payload, self.current.example
        rec, ref = self.recognizer, self.reference

        def work() -> PartResult:
            res = run_predictions(payload, rec, ref)  # geometry only, no labels
            res.example = example
            if example is not None and example.get("builtin"):
                res.ground_truth_note = BUILTIN_GT_NOTE
            elif example is not None:
                res.ground_truth, res.ground_truth_note = verified_ground_truth(
                    example["part_id"], res.bundle)
            else:
                res.ground_truth_note = ("External file: no verified labels, so ground "
                                         "truth and error analysis are unavailable.")
            return res

        self._set_busy(f"Running {rec.manifest.raw['model_name']} on "
                       f"{rec.device.type.upper()}…")
        self._tasks.append(run_task(token, work, self._inference_done, self._inference_failed))

    def _inference_done(self, token: int, res: PartResult) -> None:
        if token != self._load_token or self.current is None or \
                res.payload is not self.current.payload:
            return
        res.timings_ms["rendering_preparation"] = getattr(self, "_render_prep", 0.0)
        self.current = res
        keep = self.scene.mode
        self.scene.set_predictions(res)
        target = keep if keep in self.scene.available_modes() and \
            keep != DisplayMode.ORIGINAL else DisplayMode.PREDICTION
        self.scene.set_display_mode(target)
        self._set_idle(f"{res.num_faces} faces classified in "
                       f"{res.timings_ms['model_forward']:.1f} ms (model forward)")
        self._refresh_panels()

    def _inference_failed(self, token: int, msg: str) -> None:
        if token == self._load_token:
            self._set_idle("Inference failed")
            QMessageBox.warning(self, "Inference failed", msg)

    # ================================================================== interaction
    def set_mode(self, mode: DisplayMode) -> None:
        if not self.scene.loaded or mode not in self.scene.available_modes():
            self._sync_mode_buttons()
            return
        self.scene.set_display_mode(mode)
        self._refresh_panels()

    def _class_filter(self, names: set[str] | None) -> None:
        self.scene.filter_by_classes(names)

    def _threshold(self, value: int) -> None:
        thr = value / 100
        self.lbl_thr.setText(f"Threshold {thr:.2f} (uncalibrated softmax score)")
        self.scene.set_confidence_threshold(thr)
        if self.chk_low_only.isChecked():
            self.scene.filter_by_confidence(0.0, thr)
        elif self.scene.score_range != (0.0, 1.0):
            self.scene.filter_by_confidence(0.0, 1.0)
        self._refresh_panels()

    def _turntable(self, on: bool) -> None:
        if on:
            self.turntable.start()
        else:
            self.turntable.stop()

    def _on_press(self, *_: Any) -> None:
        self._press = self.plotter.iren.get_event_position()

    def _on_release(self, *_: Any) -> None:
        pos = self.plotter.iren.get_event_position()
        if self._press is None or not self.scene.loaded:
            return
        if abs(pos[0] - self._press[0]) + abs(pos[1] - self._press[1]) <= 4:
            face = self.scene.pick(*pos)
            self.select_face(face)
        self._press = None

    def select_face(self, face: int | None) -> None:
        self.scene.select_face(face)

    def _escape(self) -> None:
        if self._presentation:
            self.toggle_presentation()
        elif self.scene.selected_face is not None:
            self.select_face(None)

    # ================================================================== panels
    def _scene_changed(self) -> None:
        self._refresh_selection()

    def _sync_mode_buttons(self) -> None:
        avail = self.scene.available_modes() if self.scene.loaded else []
        tips = {DisplayMode.GROUND_TRUTH: "Only for verified validation examples",
                DisplayMode.ERROR: "Only for verified validation examples"}
        for m, b in self.mode_buttons.items():
            b.setEnabled(m in avail)
            b.setToolTip("" if m in avail else tips.get(m, "Run AI inference first"))
            b.setChecked(self.scene.loaded and m == self.scene.mode)

    def _update_enabled(self) -> None:
        loaded = self.scene.loaded
        for a in (self.a_infer, self.a_reset, self.a_iso, self.a_fit):
            a.setEnabled(loaded)
        self.export_button.setEnabled(loaded)
        self._sync_mode_buttons()

    def _refresh_panels(self) -> None:
        self._update_enabled()
        r = self.current
        sc = self.scene
        self.conf_box.setVisible(sc.loaded and sc.mode == DisplayMode.CONFIDENCE)
        self.graph_box.setVisible(sc.loaded)
        if r is None:
            return
        p = r.payload
        title = r.example["title"] if r.example else Path(p.name).stem
        self.lbl_name.setText(title)
        units = ", ".join(p.info.get("length_units") or []) or "unknown"
        src = ("Original parametric demo part (external STEP, no labels)"
               if r.example and r.example.get("builtin") else
               f"Validation part {r.example['part_id']}" if r.example
               else "External STEP file")
        self.lbl_file.setText(f"{p.name} · {p.file_bytes / 1024:.0f} KB<br>{src}<br>"
                              f"{p.info['solids']} solid(s), {p.info['shells']} shell(s) · "
                              f"units: {units}")
        self.lbl_file.setTextFormat(Qt.RichText)
        sel = None
        if sc.visible_classes is not None:
            names = list(OPERATION_COLOURS)
            sel = {names[i] for i in sc.visible_classes}
        self.legend.set_legend(sc.legend(), sel)
        if sc.mode == DisplayMode.CONFIDENCE:
            k = len(OPERATION_COLOURS)
            self.legend.gradient.set_range(1 / k, 1.0, self.sld_thr.value() / 100)
        self.card_faces.set(f"{r.num_faces:,}")
        self.card_edges.set(f"{int(r.bundle.num_edges):,}",
                            f"{p.info['cad_edges']} CAD edges in total; "
                            f"{p.info['parallel_edge_pairs']} face pairs share several edges")
        t = r.timings_ms
        pred = r.predictions
        if pred is not None:
            counts = pred.class_counts()
            self.card_classes.set(f"{sum(1 for v in counts.values() if v)} / {len(counts)}")
            self.card_time.set(f"{t['inference_total']:.0f} ms",
                               "STEP import + topology/features + graph + model forward")
            self.lbl_timing.setText(
                f"STEP import {t['step_import']:.1f} ms · topology & features "
                f"{t['topology_and_features']:.1f} ms · graph {t['graph_construction']:.1f} ms"
                f" · model forward {t['model_forward']:.1f} ms ({pred.device.upper()}) · "
                f"rendering preparation {t.get('rendering_preparation', 0):.1f} ms")
            total = max(1, r.num_faces)
            self.bars_dist.set_rows([(OPERATION_COLOURS[n], n, c / total, str(c))
                                     for n, c in counts.items()])
        else:
            self.card_classes.set("–")
            self.card_time.set("–")
            self.lbl_timing.setText("Run AI inference to classify faces.")
            self.bars_dist.set_rows([])
        self.lbl_warn.setText("\n".join(f"⚠ {w}" for w in r.warnings))
        self.lbl_warn.setVisible(bool(r.warnings))
        self.lbl_gt.setText(r.ground_truth_note if pred is not None else "")
        self._refresh_selection()
        self._update_suggestions()

    def _refresh_selection(self) -> None:
        sc = self.scene
        f = sc.selected_face
        if not sc.loaded or f is None:
            self.lbl_face.setText("Click a face in the viewport.")
            self.lbl_sel.setText("Face: –")
            self.bars_top.set_rows([])
            return
        d = sc.face_info(f)
        self.lbl_sel.setText(f"Face: {f}")
        area = f"{d['area_mm2']:.2f} mm²" if d["area_mm2"] is not None else "n/a"
        curv = ("n/a" if d["curvature_per_mm"] is None else
                f"{d['curvature_per_mm'][0]:.4f} / {d['curvature_per_mm'][1]:.4f} mm⁻¹")
        rows = [("Face ID", str(f))]
        if "predicted" in d:
            rows.append(("Predicted", f"<b style='color:{OPERATION_COLOURS[d['predicted']]}'>"
                                      f"{d['predicted']}</b> ({d['score']:.2f})"))
        if "ground_truth" in d:
            ok = "✓ correct" if d.get("correct") else "✗ incorrect"
            rows.append(("Ground truth", f"{d['ground_truth']} · {ok}"))
        rows += [("Surface", d["surface_type"]), ("Area", area),
                 ("Area fraction", f"{d['area_fraction']:.4f}"),
                 ("Adjacent faces", str(d["adjacent_faces"])),
                 ("Boundary edges", str(d["boundary_edges"])),
                 ("Inner loops", str(d["inner_loops"])),
                 ("Curvature min/max", curv)]
        html = "<table cellspacing='2'>" + "".join(
            f"<tr><td style='color:{theme.MUTED};padding-right:10px'>{k}</td>"
            f"<td>{v}</td></tr>" for k, v in rows) + "</table>"
        self.lbl_face.setText(html)
        if "top3" in d:
            self.bars_top.set_rows([(OPERATION_COLOURS[n], n, s, f"{s:.2f}")
                                    for n, s in d["top3"]])

    def _set_busy(self, text: str, cancel: bool = False) -> None:
        self.lbl_status.setText(text)
        self.progress.setVisible(True)
        self.btn_cancel.setVisible(cancel)

    def _set_idle(self, text: str) -> None:
        self.lbl_status.setText(text)
        self.progress.setVisible(False)
        self.btn_cancel.setVisible(False)

    # ================================================================== view chrome
    def toggle_fullscreen(self) -> None:
        if self.isFullScreen():
            self.showNormal()
        else:
            self.showFullScreen()

    def toggle_presentation(self) -> None:
        self._presentation = not self._presentation
        on = self._presentation
        for w in (self.left, self.right, self.toolbar, self.statusBar()):
            w.setVisible(not on)
        self.query_bar.set_presentation(on)
        if on:
            self._was_full = self.isFullScreen()
            self.showFullScreen()
        elif not getattr(self, "_was_full", False):
            self.showNormal()

    def settings_dialog(self) -> None:
        import torch

        dlg = QDialog(self)
        dlg.setWindowTitle("Settings")
        form = QFormLayout(dlg)
        dev = QComboBox()
        dev.addItems(["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
        dev.setCurrentText(self.device)
        qual = QComboBox()
        qual.addItems(["draft", "standard", "fine"])
        qual.setCurrentText(self.quality)
        auto = QCheckBox("Run inference automatically after loading")
        auto.setChecked(self.auto_infer)
        form.addRow("Inference device", dev)
        form.addRow("Tessellation quality", qual)
        form.addRow("", auto)
        form.addRow(muted("CPU is the default: Stage 10 measured lower single-part latency "
                          "on CPU than on the GTX 1650.", "note"))
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(dlg.accept)
        bb.rejected.connect(dlg.reject)
        form.addRow(bb)
        if dlg.exec() != QDialog.Accepted:
            return
        self.auto_infer = auto.isChecked()
        self.settings.setValue("auto_infer", self.auto_infer)
        self.quality = qual.currentText()
        self.settings.setValue("mesh_quality", self.quality)
        if dev.currentText() != self.device:
            self.set_device(dev.currentText())
            if self.current is not None:
                self.run_inference()

    def shortcuts_dialog(self) -> None:
        dlg = QDialog(self)
        dlg.setWindowTitle("Keyboard and mouse shortcuts")
        lay = QVBoxLayout(dlg)
        table = QTableWidget(len(SHORTCUTS), 2)
        table.setHorizontalHeaderLabels(["Keys", "Action"])
        table.verticalHeader().setVisible(False)
        for i, (k, a) in enumerate(SHORTCUTS):
            table.setItem(i, 0, QTableWidgetItem(k))
            table.setItem(i, 1, QTableWidgetItem(a))
        table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        table.resizeColumnToContents(0)
        table.setEditTriggers(QTableWidget.NoEditTriggers)
        lay.addWidget(table)
        dlg.resize(560, 620)
        dlg.exec()

    def example_dialog(self) -> None:
        dlg = QDialog(self)
        dlg.setWindowTitle("Example browser")
        lay = QVBoxLayout(dlg)
        lay.addWidget(muted("★ The Custom Mounting Bracket is an original OpenCascade part "
                            "shipped with the project (no labels). The other parts were "
                            "selected programmatically from the validation split (never the "
                            "test split); ground truth and error analysis are available for "
                            "them, and their STEP files are read from the local dataset."))
        lst = QListWidget()
        for ex in self.catalog:
            if ex.get("builtin"):
                it = QListWidgetItem(f"★ {ex['title']}   ·   {ex['faces']} faces   ·   "
                                     f"no dataset needed\n{ex['selection_rule']}")
            else:
                it = QListWidgetItem(f"{ex['title']}   ·   {ex['faces']} faces   ·   "
                                     f"{ex['part_id']}\n{ex['selection_rule']}  (validation "
                                     f"face accuracy {ex['validation_face_accuracy']:.0%})")
            lst.addItem(it)
        lst.setCurrentRow(0)
        lay.addWidget(lst)
        bb = QDialogButtonBox(QDialogButtonBox.Open | QDialogButtonBox.Cancel)
        bb.accepted.connect(dlg.accept)
        bb.rejected.connect(dlg.reject)
        lst.itemDoubleClicked.connect(lambda _: dlg.accept())
        lay.addWidget(bb)
        dlg.resize(720, 440)
        if dlg.exec() == QDialog.Accepted and lst.currentRow() >= 0:
            self.open_example(lst.currentRow())

    # ================================================================== queries
    def ask(self, text: str) -> Any:
        """Run one natural-language query (rule-based) and show the response."""
        res = self.queries.ask(text)
        self.query_bar.set_response(res.message, res.ok, res.count)
        if res.ok:
            self.lbl_status.setText(f"Query: {text}")
        self._update_suggestions(force=True, extra=res.suggestions)
        return res

    def focus_query(self) -> None:
        self.query_bar.edit.setFocus()
        self.query_bar.edit.selectAll()

    def restore_component(self) -> None:
        """Undo query filters/highlights: the complete component is visible again."""
        if not self.scene.loaded:
            return
        self.chk_low_only.setChecked(False)
        self.scene.show_all_faces()
        self._refresh_panels()

    def _update_suggestions(self, force: bool = False, extra: list[str] | None = None
                            ) -> None:
        items = self.queries.suggestions()
        if extra:
            items = [*extra, *[i for i in items if i not in extra]][:9]
        if force or items != self._suggestions:
            self._suggestions = items
            self.query_bar.set_suggestions(items[:7])

    # ================================================================== export
    def _save_path(self, title: str, suffix: str, filt: str) -> str | None:
        base = Path(self.current.payload.name).stem if self.current else "cad_gnn"
        start = Path(str(self.settings.value("export_dir", str(Path.home())))) / \
            f"{base}_{self.scene.mode.value}{suffix}"
        path, _ = QFileDialog.getSaveFileName(self, title, str(start), filt)
        if path:
            self.settings.setValue("export_dir", str(Path(path).parent))
        return path or None

    def export_viewport(self, transparent: bool, path: str | None = None,
                        scale: int = 2) -> str | None:
        path = path or self._save_path("Export viewport", ".png", "PNG image (*.png)")
        if path:
            self.plotter.screenshot(path, transparent_background=transparent, scale=scale)
            self._set_idle(f"Saved {Path(path).name}")
        return path

    def grab_application(self) -> QPixmap:
        """Whole window, with the GL viewport composited from an off-screen render."""
        pix = self.grab()
        if self.stack.currentIndex() == 1 and self.stack.isVisible():
            vp = self.plotter.interactor
            dpr = pix.devicePixelRatio()
            img = self.plotter.screenshot(return_img=True,
                                          window_size=(int(vp.width() * dpr),
                                                       int(vp.height() * dpr)))
            img = np.ascontiguousarray(img[..., :3])
            qimg = QImage(img.data, img.shape[1], img.shape[0], 3 * img.shape[1],
                          QImage.Format_RGB888).copy()
            top_left = vp.mapTo(self, vp.rect().topLeft())
            painter = QPainter(pix)
            painter.drawImage(top_left, qimg.scaled(vp.width(), vp.height())
                              if dpr == 1 else _with_dpr(qimg, dpr))
            painter.end()
        return pix

    def export_app(self, path: str | None = None) -> str | None:
        path = path or self._save_path("Export application screenshot", "_app.png",
                                       "PNG image (*.png)")
        if path:
            self.grab_application().save(path, "PNG")
            self._set_idle(f"Saved {Path(path).name}")
        return path

    def export_report(self, kind: str, path: str | None = None) -> str | None:
        if self.current is None or self.current.predictions is None:
            QMessageBox.information(self, "No predictions", "Run AI inference first.")
            return None
        path = path or self._save_path(f"Export {kind.upper()} report", f".{kind}",
                                       f"{kind.upper()} (*.{kind})")
        if not path:
            return None
        if kind == "csv":
            report.write_csv(self.current, path)
        else:
            report.write_json(self.current, path, self.recognizer.manifest.model_label)
        self._set_idle(f"Saved {Path(path).name}")
        return path

    # ================================================================== drag & drop
    def dragEnterEvent(self, event) -> None:  # noqa: N802
        urls = event.mimeData().urls()
        if urls and urls[0].toLocalFile().lower().endswith(STEP_SUFFIXES):
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:  # noqa: N802
        urls = event.mimeData().urls()
        if urls:
            self.open_file(urls[0].toLocalFile())

    def closeEvent(self, event) -> None:  # noqa: N802
        self.turntable.stop()
        self.cad.shutdown()
        self.plotter.close()
        super().closeEvent(event)


def _with_dpr(img: QImage, dpr: float) -> QImage:
    img.setDevicePixelRatio(dpr)
    return img


class WindowController(ViewerController):
    """Query actions routed through the window so its widgets stay in sync."""

    def __init__(self, window: MainWindow) -> None:
        super().__init__(window.scene)
        self.w = window

    @property
    def result(self) -> Any:
        return self.w.current if self.scene.loaded else None

    @property
    def rotating(self) -> bool:  # type: ignore[override]
        return self.w.chk_spin.isChecked()

    @rotating.setter
    def rotating(self, on: bool) -> None:
        pass

    def set_mode(self, mode: str) -> None:
        self.w.set_mode(DisplayMode(mode))

    def set_edges(self, on: bool) -> None:
        self.w.chk_edges.setChecked(on)

    def set_rotation(self, on: bool) -> None:
        self.w.chk_spin.setChecked(on)

    def select(self, face: int | None, neighbours: bool = False) -> None:
        self.w.chk_nb.blockSignals(True)
        self.w.chk_nb.setChecked(bool(neighbours))
        self.w.chk_nb.blockSignals(False)
        super().select(face, neighbours)

    def reset_all(self) -> None:
        self.w.chk_low_only.setChecked(False)
        self.select(None)
        super().reset_all()

    def changed(self) -> None:
        self.w._refresh_panels()
