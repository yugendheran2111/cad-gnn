"""Dark engineering theme for the viewer (single source of UI colours and spacing)."""

from __future__ import annotations

BG = "#0B1120"
PANEL = "#111827"
PANEL_ALT = "#0F172A"
BORDER = "#263248"
ACCENT = "#38BDF8"
TEXT = "#F1F5F9"
MUTED = "#94A3B8"
SUBTLE = "#1E293B"
DANGER = "#F87171"
WARNING = "#FBBF24"

APP_TITLE = "CAD-GNN | Intelligent CAD Feature Recognition"

STYLESHEET = f"""
* {{ color: {TEXT}; font-family: 'Segoe UI', 'Inter', sans-serif; font-size: 9pt; }}
QMainWindow, QWidget#central {{ background: {BG}; }}
QToolBar {{ background: {PANEL}; border: none; border-bottom: 1px solid {BORDER};
           padding: 3px 6px; spacing: 2px; }}
QToolBar QToolButton {{ background: transparent; border: 1px solid transparent;
           border-radius: 5px; padding: 4px 8px; color: {TEXT}; }}
QToolBar QToolButton:hover {{ background: {SUBTLE}; border-color: {BORDER}; }}
QToolBar QToolButton:checked {{ background: #0C2A3F; border-color: {ACCENT}; }}
QToolBar QToolButton:disabled {{ color: #475569; }}
QToolBar QToolButton#primary {{ background: #0C4A6E; border-color: {ACCENT}; }}
QToolBar QToolButton#primary:hover {{ background: #075985; }}
QToolBar::separator {{ background: {BORDER}; width: 1px; margin: 4px 6px; }}
QScrollArea, QScrollArea > QWidget > QWidget {{ background: {PANEL}; border: none; }}
QWidget#panel {{ background: {PANEL}; }}
QFrame#card {{ background: {PANEL_ALT}; border: 1px solid {BORDER}; border-radius: 6px; }}
QLabel#section {{ color: {MUTED}; font-size: 7.5pt; font-weight: 600;
                  letter-spacing: 1px; padding-top: 6px; }}
QLabel#title {{ font-size: 11pt; font-weight: 600; }}
QLabel#muted {{ color: {MUTED}; }}
QLabel#metric {{ font-size: 13pt; font-weight: 600; }}
QLabel#warning {{ color: {WARNING}; }}
QLabel#note {{ color: {MUTED}; font-size: 8pt; }}
QPushButton {{ background: {SUBTLE}; border: 1px solid {BORDER}; border-radius: 5px;
              padding: 4px 10px; }}
QPushButton:hover {{ border-color: {ACCENT}; }}
QPushButton:checked {{ background: #0C2A3F; border-color: {ACCENT}; color: {TEXT}; }}
QPushButton:disabled {{ color: #475569; border-color: {SUBTLE}; }}
QPushButton#mode {{ text-align: left; padding: 5px 10px; }}
QPushButton#cta {{ background: #0C4A6E; border-color: {ACCENT}; padding: 8px 18px;
                  font-size: 10pt; font-weight: 600; }}
QCheckBox {{ spacing: 6px; }}
QCheckBox::indicator {{ width: 14px; height: 14px; border: 1px solid {BORDER};
                        border-radius: 3px; background: {PANEL_ALT}; }}
QCheckBox::indicator:checked {{ background: {ACCENT}; border-color: {ACCENT}; }}
QComboBox, QSpinBox, QDoubleSpinBox {{ background: {PANEL_ALT}; border: 1px solid {BORDER};
              border-radius: 4px; padding: 3px 6px; }}
QComboBox QAbstractItemView {{ background: {PANEL}; selection-background-color: #0C4A6E; }}
QSlider::groove:horizontal {{ height: 4px; background: {SUBTLE}; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: {ACCENT}; border-radius: 2px; }}
QSlider::handle:horizontal {{ background: {TEXT}; width: 12px; height: 12px;
                              margin: -5px 0; border-radius: 6px; }}
QStatusBar {{ background: {PANEL}; border-top: 1px solid {BORDER}; color: {MUTED}; }}
QStatusBar QLabel {{ color: {MUTED}; padding: 0 8px; }}
QProgressBar {{ background: {SUBTLE}; border: none; border-radius: 3px; max-height: 6px; }}
QProgressBar::chunk {{ background: {ACCENT}; border-radius: 3px; }}
QSplitter::handle {{ background: {BORDER}; }}
QSplitter::handle:horizontal {{ width: 1px; }}
QListWidget {{ background: {PANEL_ALT}; border: 1px solid {BORDER}; border-radius: 5px; }}
QListWidget::item {{ padding: 6px; border-bottom: 1px solid {SUBTLE}; }}
QListWidget::item:selected {{ background: #0C2A3F; }}
QDialog {{ background: {PANEL}; }}
QToolTip {{ background: {PANEL}; color: {TEXT}; border: 1px solid {BORDER}; }}
QMenu {{ background: {PANEL}; border: 1px solid {BORDER}; }}
QMenu::item:selected {{ background: #0C4A6E; }}
QTableWidget {{ background: {PANEL_ALT}; gridline-color: {BORDER}; border: none; }}
QHeaderView::section {{ background: {PANEL}; color: {MUTED}; border: none; padding: 4px; }}
"""
