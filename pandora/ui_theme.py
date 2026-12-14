"""Shared dark theme and palette for the workbench and all Qt dialogs."""
import os
from pathlib import Path
from PyQt6.QtGui import QColor, QFontDatabase, QPalette

STYLE = """
QWidget { color: #E2E6EC; font-family: 'Segoe UI'; font-size: 13px; }
QMainWindow, QDialog, QWidget#root { background: #10131A; }
QFrame#rail { background: #141821; border-right: 1px solid #252C3A; }
QFrame#header { border-bottom: 1px solid #252C3A; background: #10131A; }
QFrame#card { background: #181D28; border: 1px solid #2B3344; border-radius: 14px; }
QFrame#subtleCard { background: #141923; border: 1px solid #252D3C; border-radius: 12px; }
QLabel { background: transparent; }
QToolTip { background: #202838; color: #E2E6EC; border: 1px solid #52627F; padding: 7px; }
QLabel#brand { font-size: 19px; font-weight: 700; letter-spacing: 1px; color: #F1F3FA; }
QLabel#brandStation { font-size: 12px; font-weight: 600; letter-spacing: 4px; color: #A6B5D0; }
QLabel#title { font-size: 26px; font-weight: 600; color: #F1F3FA; }
QLabel#section { font-size: 15px; font-weight: 600; color: #EEF0FA; }
QLabel#eyebrow { font-size: 10px; font-weight: 700; letter-spacing: 2px; color: #8F9CB8; }
QLabel#muted { color: #929FB5; font-size: 12px; }
QLabel#pill { color: #91DCC9; background: #182E2D; border: 1px solid #294B45; border-radius: 11px; padding: 5px 10px; font-size: 11px; }
QLabel#tag { color: #A7B5F8; background: #232B49; border-radius: 7px; padding: 4px 8px; font-size: 11px; }
QLabel#status { color: #9CAEC7; font-size: 12px; }
QPushButton { background: #252E40; color: #DCE3F5; border: 1px solid #35405A; border-radius: 8px; padding: 9px 14px; font-weight: 500; }
QPushButton:hover { background: #303D58; border-color: #596B94; }
QPushButton:pressed { background: #39496C; }
QPushButton:disabled { color: #617087; background: #1B2230; border-color: #293143; }
QPushButton#primary { background: #6879E8; color: white; border: 1px solid #7F90FC; font-weight: 600; }
QPushButton#primary:hover { background: #7A89F4; }
QPushButton#primary:disabled { background: #354068; color: #7B89AD; border-color: #424D78; }
QPushButton#quiet { background: transparent; border-color: #303A4E; color: #A8B6D0; }
QPushButton#quiet:checked { background: #2E395C; border-color: #8B9AFF; color: #E3E8FF; }
QPushButton[headerAction="true"] { font-size: 12px; padding: 5px 10px; min-height: 18px; border-radius: 7px; }
QPushButton#nav { text-align: left; background: transparent; border: none; padding: 12px 14px; color: #929FB5; }
QPushButton#nav:checked { background: #26304D; color: #CFD8FF; border-left: 3px solid #8B9AFF; border-radius: 7px; }
QPushButton#nav:hover { background: #1C2435; color: #DFE5F3; }
QLineEdit, QTextEdit, QComboBox, QSpinBox, QDoubleSpinBox { background: #111722; color: #E0E7F5; border: 1px solid #313C51; border-radius: 7px; padding: 8px; selection-background-color: #465FA1; }
QLineEdit:focus, QTextEdit:focus, QComboBox:focus { border-color: #7A8CE7; }
QComboBox { padding-right: 25px; min-height: 19px; }
QComboBox::drop-down { border: none; width: 24px; }
QComboBox QAbstractItemView { background: #1C2434; color: #E2E6EC; selection-background-color: #3D4F80; outline: none; }
QCheckBox { color: #AEBBD0; spacing: 8px; }
QCheckBox::indicator { width: 15px; height: 15px; background: #111722; border: 1px solid #465573; border-radius: 4px; }
QCheckBox::indicator:checked { background: #6879E8; border: 2px solid #A5B3FF; }
QSlider::groove:horizontal { height: 5px; background: #303A50; border-radius: 2px; }
QSlider::sub-page:horizontal { background: #7183E7; border-radius: 2px; }
QSlider::handle:horizontal { background: #C4CEFF; border: 2px solid #7183E7; width: 13px; margin: -6px 0; border-radius: 7px; }
QSlider::sub-page:horizontal:disabled { background: #3B455A; }
QSlider::handle:horizontal:disabled { background: #657088; border-color: #475168; }
QScrollArea { border: none; background: transparent; }
QScrollArea > QWidget > QWidget { background: transparent; }
QTabWidget::pane { border: 1px solid #2B3344; border-radius: 10px; background: #181D28; }
QTabBar { background: #141923; qproperty-drawBase: 0; }
QTabBar::tab { background: #141923; color: #929FB5; padding: 10px 16px; border-bottom: 2px solid transparent; }
QTabBar::tab:selected { color: #DFE5FF; background: #26304D; border-bottom-color: #8B9AFF; }
QTabBar::tab:hover { color: #DFE5F3; }
QSplitter::handle { background: #252D3C; }
QScrollBar:vertical { background: #1B2332; width: 15px; margin: 2px; border-radius: 6px; }
QScrollBar::handle:vertical { background: #667BA4; min-height: 38px; border-radius: 5px; }
QScrollBar::handle:vertical:hover { background: #8D9FCA; }
QScrollBar::handle:vertical:disabled { background: #354258; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { background: transparent; }
QTableWidget { background: #151B26; alternate-background-color: #1A2230; border: 1px solid #2D374B; border-radius: 9px; gridline-color: #293346; color: #CFD8EA; selection-background-color: #30446B; }
QHeaderView::section { background: #202A3B; color: #AEBAD0; border: none; padding: 12px 8px; font-size: 11px; font-weight: 600; }
QTableWidget::item { padding: 8px; }
QTableWidget::indicator { width: 16px; height: 16px; background: #111722; border: 1px solid #6B7B9B; border-radius: 4px; }
QTableWidget::indicator:checked { background: #6879E8; border: 2px solid #BBC6FF; }
QProgressBar { background: #111722; border: 1px solid #313C51; border-radius: 5px; text-align: center; min-height: 18px; }
QProgressBar::chunk { background: #5265B9; border-radius: 4px; }
"""

STYLE += """
QDialog, QMessageBox, QInputDialog { background: #10131A; color: #E2E6EC; }
QPlainTextEdit, QTextBrowser, QListView, QTreeView, QTableView {
    background: #111722; alternate-background-color: #1A2230; color: #E0E7F5;
    border: 1px solid #313C51; border-radius: 7px;
    selection-background-color: #3D4F80; selection-color: #FFFFFF;
}
QPlainTextEdit:focus, QTextBrowser:focus { border-color: #7A8CE7; }
QAbstractItemView::item:selected { background: #3D4F80; color: #FFFFFF; }
QAbstractItemView::item:selected:!active { background: #2C3D61; color: #E2E6EC; }
QLineEdit:disabled, QTextEdit:disabled, QPlainTextEdit:disabled,
QComboBox:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled {
    background: #171D28; color: #95A2B8; border-color: #293143;
}
QCheckBox:disabled, QRadioButton:disabled { color: #95A2B8; }
QMenuBar, QMenu { background: #181D28; color: #E2E6EC; }
QMenu { border: 1px solid #35405A; padding: 4px; }
QMenu::item { padding: 7px 24px 7px 12px; }
QMenu::item:selected, QMenuBar::item:selected { background: #3D4F80; color: #FFFFFF; }
QMenu::item:disabled { color: #95A2B8; }
QMenu::separator { height: 1px; background: #35405A; margin: 4px 7px; }
QGroupBox { color: #E2E6EC; border: 1px solid #313C51; border-radius: 7px;
    margin-top: 12px; padding-top: 10px; }
QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 5px; }
QScrollBar:horizontal { background: #1B2332; height: 15px; margin: 2px; border-radius: 6px; }
QScrollBar::handle:horizontal { background: #667BA4; min-width: 38px; border-radius: 5px; }
QScrollBar::handle:horizontal:hover { background: #8D9FCA; }
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal { width: 0; }
QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal { background: transparent; }
QStatusBar { background: #10131A; color: #AEBBD0; }
QWidget[settingsSurface="true"] QPushButton { padding: 6px 11px; min-height: 18px; }
QWidget[settingsSurface="true"] QLineEdit,
QWidget[settingsSurface="true"] QComboBox,
QWidget[settingsSurface="true"] QSpinBox,
QWidget[settingsSurface="true"] QDoubleSpinBox { padding: 5px 8px; min-height: 20px; }
QWidget[settingsSurface="true"] QTabBar::tab { padding: 7px 14px; }
QWidget[settingsSurface="true"] QHeaderView::section { padding: 8px 7px; }
"""


# Qt supplies the native macOS/Linux application font. A Windows-only family
# would otherwise force font substitution inside every dialog and popup.
if os.name != 'nt':
    STYLE = STYLE.replace("font-family: 'Segoe UI'; ", '')


def dark_palette():
    """Explicit roles also cover native viewport and disabled-control fallbacks."""
    palette = QPalette()
    colors = {
        'Window': '#10131A', 'WindowText': '#E2E6EC', 'Base': '#111722',
        'AlternateBase': '#1A2230', 'Text': '#E0E7F5', 'Button': '#252E40',
        'ButtonText': '#DCE3F5', 'Highlight': '#3D4F80',
        'HighlightedText': '#FFFFFF', 'ToolTipBase': '#202838',
        'ToolTipText': '#E2E6EC', 'Link': '#A5B5FF', 'LinkVisited': '#BDA7E8',
        'PlaceholderText': '#9AA7BC', 'BrightText': '#FFFFFF',
        'Light': '#52627F', 'Midlight': '#35405A', 'Mid': '#293143',
        'Dark': '#0B0F17', 'Shadow': '#080B10',
    }
    for name, value in colors.items():
        role = getattr(QPalette.ColorRole, name)
        for group in (QPalette.ColorGroup.Active, QPalette.ColorGroup.Inactive,
                      QPalette.ColorGroup.Disabled):
            palette.setColor(group, role, QColor(value))
    for name in ('WindowText', 'Text', 'ButtonText'):
        palette.setColor(QPalette.ColorGroup.Disabled,
                         getattr(QPalette.ColorRole, name), QColor('#95A2B8'))
    return palette


def ensure_fonts():
    """Register Windows fonts when Qt's offscreen backend has no font database."""
    if os.name == 'nt' and not QFontDatabase.families():
        directory = Path(os.environ.get('SystemRoot', 'C:/Windows')) / 'Fonts'
        for name in ('segoeui.ttf', 'seguisb.ttf', 'seguisym.ttf'):
            path = directory / name
            if path.is_file():
                QFontDatabase.addApplicationFont(str(path))


def apply_theme(application):
    """Apply before constructing windows, including standalone utility windows."""
    ensure_fonts()
    application.setPalette(dark_palette())
    application.setStyleSheet(STYLE)
