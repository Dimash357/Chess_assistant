"""Тёмная минималистичная тема."""

from __future__ import annotations

from pathlib import Path

_ASSETS = (Path(__file__).resolve().parent / "assets").as_posix()
ICON = Path(__file__).resolve().parent / "assets" / "icon.png"

BG = "#16181c"
SURFACE = "#1e2127"
SURFACE_2 = "#262a31"
BORDER = "#30353d"
TEXT = "#e6e8eb"
TEXT_DIM = "#9aa1ab"
ACCENT = "#5b9cf0"
GOOD = "#81b64c"
WARN = "#f7c045"
BAD = "#ca3431"

BOARD_LIGHT = "#e9edcc"
BOARD_DARK = "#779954"
BOARD_HL = "#f6f669"
ARROW_COLORS = ["#4fb06d", "#5b9cf0", "#c08b3c"]

QSS = f"""
QDialog {{ background: {BG}; }}
* {{ font-family: "Segoe UI", "Inter", sans-serif; font-size: 10pt; color: {TEXT}; }}
QMainWindow, QWidget#Root {{ background: {BG}; }}
QWidget {{ background: transparent; }}
QFrame#Card, QGroupBox {{ background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 10px; }}
QGroupBox {{ margin-top: 18px; padding: 10px 8px 8px 8px; }}
QGroupBox::title {{ subcontrol-origin: margin; left: 12px; padding: 0 4px; color: {TEXT_DIM}; }}
QLabel#Title {{ font-size: 15pt; font-weight: 600; }}
QLabel#Dim {{ color: {TEXT_DIM}; }}
QLabel#Big {{ font-size: 20pt; font-weight: 600; }}
QPushButton {{ background: {SURFACE_2}; border: 1px solid {BORDER}; border-radius: 7px; padding: 6px 12px; }}
QPushButton:hover {{ background: #2f343c; }}
QPushButton:pressed {{ background: #23272d; }}
QPushButton:disabled {{ color: #5d636c; }}
QPushButton#Primary {{ background: {ACCENT}; border-color: {ACCENT}; color: #0d1117; font-weight: 600; }}
QPushButton#Primary:hover {{ background: #74adf5; }}
QPushButton:checked {{ background: #2c3e57; border-color: {ACCENT}; }}
QPushButton#Nav {{ text-align: left; padding: 9px 14px; border: none; border-radius: 8px; background: transparent; font-size: 10.5pt; }}
QPushButton#Nav:checked {{ background: {SURFACE_2}; color: white; }}
QPushButton#Nav:hover {{ background: #22262c; }}
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QPlainTextEdit, QTextBrowser, QTextEdit {{
    background: {SURFACE_2}; border: 1px solid {BORDER}; border-radius: 6px; padding: 4px 6px;
    selection-background-color: {ACCENT};
}}
QTextBrowser {{ padding: 10px; }}
QComboBox QAbstractItemView {{ background: {SURFACE_2}; border: 1px solid {BORDER}; }}
QTableWidget {{ background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 8px; gridline-color: {BORDER}; }}
QHeaderView::section {{ background: {SURFACE_2}; border: none; padding: 6px; color: {TEXT_DIM}; }}
QTableWidget::item:selected {{ background: #2c3e57; }}
QProgressBar {{ background: {SURFACE_2}; border: 1px solid {BORDER}; border-radius: 5px; text-align: center; height: 14px; }}
QProgressBar::chunk {{ background: {ACCENT}; border-radius: 4px; }}
QScrollBar:vertical {{ background: transparent; width: 10px; }}
QScrollBar::handle:vertical {{ background: #3a4049; border-radius: 4px; min-height: 30px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; }}
QAbstractSpinBox {{ padding-right: 22px; }}
QAbstractSpinBox::up-button, QAbstractSpinBox::down-button {{
    subcontrol-origin: border; width: 20px; background: transparent; border: none; border-left: 1px solid {BORDER};
}}
QAbstractSpinBox::up-button {{ subcontrol-position: top right; border-top-right-radius: 6px; }}
QAbstractSpinBox::down-button {{ subcontrol-position: bottom right; border-bottom-right-radius: 6px; }}
QAbstractSpinBox::up-button:hover, QAbstractSpinBox::down-button:hover {{ background: #2f343c; }}
QAbstractSpinBox::up-arrow {{ image: url({_ASSETS}/arrow_up.svg); width: 10px; height: 6px; }}
QAbstractSpinBox::down-arrow {{ image: url({_ASSETS}/arrow_down.svg); width: 10px; height: 6px; }}
QComboBox::drop-down {{ border: none; width: 22px; }}
QComboBox::down-arrow {{ image: url({_ASSETS}/arrow_down.svg); width: 10px; height: 6px; }}
QCheckBox {{ spacing: 8px; }}
QCheckBox::indicator {{ width: 16px; height: 16px; border: 1px solid #4a515c; border-radius: 4px; background: {SURFACE_2}; }}
QCheckBox::indicator:hover {{ border-color: {ACCENT}; }}
QCheckBox::indicator:checked {{ background: {ACCENT}; border-color: {ACCENT}; image: url({_ASSETS}/check.svg); }}
QWidget#Side {{ background: {SURFACE}; border-right: 1px solid {BORDER}; }}
QToolTip {{ background: {SURFACE_2}; color: {TEXT}; border: 1px solid {BORDER}; padding: 4px; }}
QStatusBar {{ background: {SURFACE}; color: {TEXT_DIM}; }}
QSplitter::handle {{ background: {BG}; }}
"""
