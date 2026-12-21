"""Local VM app launcher. Code owns every checkout, launch and live connection."""
from __future__ import annotations

import threading

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QColor, QIcon, QPainter, QPixmap
from PyQt6.QtWidgets import (
    QDialog, QFrame, QGridLayout, QHBoxLayout, QLabel, QPushButton, QScrollArea,
    QSizePolicy, QVBoxLayout, QWidget,
)

from .project_client import ProjectClient
from .project_workspace_ui import ACTIVE_STATES, RUNTIMES


_STYLE = """
QDialog#vmApps, QScrollArea, QWidget#runList { background:#101925; border:none; }
QLabel { color:#aec0d4; background:transparent; border:0; padding:0; font-size:12px; }
QLabel[role=title] { color:#ecf4ff; font-size:18px; font-weight:600; }
QLabel[role=section] { color:#96d8ff; font-weight:600; }
QLabel[role=name] { color:#e2eaf5; font-weight:600; font-size:13px; }
QLabel[role=ready] { color:#88e7c0; }
QLabel[role=error] { color:#ffca8a; }
QFrame#checkout, QFrame#run { background:#162332; border-radius:7px; border:1px solid #2e445b; }
QPushButton { color:#e4edf7; background:#1c2a3b; border:1px solid #394a62;
              border-radius:5px; padding:6px 11px; font-size:12px; }
QPushButton:hover, QPushButton:focus { background:#203d52; border-color:#78b7da; }
QPushButton:disabled { color:#8597ad; background:#151f2c; border-color:#2a3949; }
QPushButton#openEditor:enabled { color:#10302b; background:#83e5bc; border-color:#83e5bc; font-weight:600; }
QPushButton#openEditor:hover { background:#b3f4db; }
QPushButton#runtime { text-align:left; padding:9px; }
QPushButton#runtime:enabled { color:#daeafa; }
QPushButton#runtime:focus, QPushButton#runtime:hover:enabled { border-color:#64d2b1; }
QToolTip { color:#e5f1ff; background:#213449; border:1px solid #45617f; padding:5px; }
"""


def _label(text, role='detail'):
    label = QLabel()
    label.setTextFormat(Qt.TextFormat.PlainText)
    label.setText(text)
    label.setProperty('role', role)
    return label


def _button(text, callback, tip):
    button = QPushButton(text)
    button.setAutoDefault(False)
    button.clicked.connect(callback)
    button.setToolTip(tip)
    return button


def _dot(color):
    pixmap = QPixmap(32, 32)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor(color))
    painter.drawEllipse(8, 8, 16, 16)
    painter.end()
    return QIcon(pixmap)


class _RunPath(QLabel):
    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.setText(self.fontMetrics().elidedText(self.toolTip(), Qt.TextElideMode.ElideLeft, self.width()))


class VMAppsDialog(QDialog):
    loaded = pyqtSignal(object, object, str)

    def __init__(self, parent):
        super().__init__(parent)
        self.setWindowTitle('VM Apps')
        self.setObjectName('vmApps')
        self.setStyleSheet(_STYLE)
        self.resize(744, 436)
        self.busy = False
        self.loaded.connect(self._display)
        body = QVBoxLayout(self)
        body.setContentsMargins(18, 16, 18, 16)
        body.setSpacing(12)
        head = QHBoxLayout()
        head.addWidget(_label('VM Apps', 'title'))
        self.status = _label('Active workspace')
        head.addSpacing(6)
        head.addWidget(self.status, 1)
        self.refresh_button = _button('Refresh', self.refresh, 'Check the active VM for installed apps and live runs.')
        self.setup = _button('Setup…', lambda: self._open('setup'), 'Review optional downloads in Code before installing.')
        head.addWidget(self.refresh_button)
        head.addWidget(self.setup)
        body.addLayout(head)
        self.error = _label('', 'error')
        self.error.setWordWrap(True)
        self.error.hide()
        body.addWidget(self.error)

        checkout = QFrame()
        checkout.setObjectName('checkout')
        row = QHBoxLayout(checkout)
        row.setContentsMargins(14, 12, 14, 12)
        caption = QVBoxLayout()
        caption.addWidget(_label('code-server', 'name'))
        note = _label('Open an isolated copy of the active Code project and review changes before applying.')
        note.setWordWrap(True)
        caption.addWidget(note)
        row.addLayout(caption, 1)
        self.editor = _button('Open editor', lambda: self._open('editor'), '')
        self.editor.setObjectName('openEditor')
        self.editor.setEnabled(False)
        row.addWidget(self.editor)
        body.addWidget(checkout)

        columns = QHBoxLayout()
        columns.setSpacing(18)
        body.addLayout(columns, 1)
        left = QVBoxLayout()
        left.setSpacing(8)
        columns.addLayout(left, 3)
        left.addWidget(_label('Run in Code', 'section'))
        note = _label('Choose a runtime, then press Run in Code.')
        note.setWordWrap(True)
        left.addWidget(note)
        grid = QGridLayout()
        grid.setSpacing(7)
        left.addLayout(grid)
        self.runtimes = {}
        self.indicator = _dot('#83e5bc')
        for index, (kind, name) in enumerate(RUNTIMES):
            button = _button(name, lambda _, key=kind: self._open(key), '')
            button.setEnabled(False)
            button.setObjectName('runtime')
            self.runtimes[kind] = button
            grid.addWidget(button, index // 2, index % 2)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)
        self.native = _label('')
        left.addWidget(self.native)
        left.addStretch()

        right = QVBoxLayout()
        columns.addLayout(right, 2)
        self.run_heading = _label('Live runs', 'section')
        right.addWidget(self.run_heading)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setMinimumWidth(210)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        right.addWidget(self.scroll, 1)

    def refresh(self):
        if self.busy:
            return
        self.busy = True
        self.refresh_button.setEnabled(False)
        self.status.setText('Checking workspace…')
        self.error.hide()
        self.scroll.setEnabled(False)
        self.editor.setEnabled(False)
        for button in self.runtimes.values():
            button.setEnabled(False)
            button.setIcon(QIcon())

        def read():
            caps, runs, error = {}, [], ''
            try:
                client = ProjectClient()
                caps = client.capabilities()
                runs = client.files().get('active_runs', [])
            except Exception as exc:
                error = str(exc) or 'VM unavailable'
            try:
                self.loaded.emit(caps, runs, error)
            except RuntimeError:
                pass  # Window destroyed during shutdown.
        threading.Thread(target=read, name='Pandora VM apps', daemon=True).start()

    def _display(self, caps, runs, error):
        self.busy = False
        self.refresh_button.setEnabled(True)
        profiles = caps.get('profiles', {})
        if error:
            self._error(('Live runs unavailable' if profiles else 'VM unavailable') + ' · ' + error)
        ready = sum(bool(profiles.get(key, {}).get('available')) for key in self.runtimes)
        self.status.setText(f'{ready} of {len(self.runtimes)} runtimes ready' if profiles else 'Check VM setup')
        native = caps.get('native') or {}
        self.native.setText(('Window previews ready' if native.get('available') else 'Window previews unavailable')
                            if profiles else '')
        self.native.setToolTip(native.get('reason') or 'Private display for graphical apps in the VM.')
        editor = profiles.get('editor') or {}
        self.editor.setEnabled(bool(editor.get('available')))
        self.editor.setText('Open editor' if editor.get('available') or not profiles else 'Unavailable')
        self.editor.setToolTip(editor.get('reason') or 'Open the isolated editor for the selected project in Code.')
        for kind, title in RUNTIMES:
            item = profiles.get(kind) or {}
            button = self.runtimes[kind]
            available = bool(item.get('available'))
            button.setEnabled(available)
            button.setIcon(self.indicator if available else QIcon())
            button.setText(title if available or not profiles else title + ' · unavailable')
            button.setToolTip(item.get('reason') or f'Select {title} in Code without starting a run.')

        active = [run for run in runs if run.get('runtime') in self.runtimes
                  and run.get('run_id') and run.get('state') in ACTIVE_STATES]
        self.run_heading.setText(f'Live runs  ·  {len(active)}' if not error else 'Live runs')
        panel = QWidget()
        panel.setObjectName('runList')
        stack = QVBoxLayout(panel)
        stack.setContentsMargins(0, 0, 2, 0)
        stack.setSpacing(7)
        if not active:
            message = _label('Refresh to check live runs.' if error else 'No apps running in this workspace.')
            message.setWordWrap(True)
            stack.addWidget(message)
        for run in active:
            card = QFrame()
            card.setObjectName('run')
            group = QVBoxLayout(card)
            group.setContentsMargins(11, 9, 11, 9)
            name = dict(RUNTIMES)[run['runtime']]
            group.addWidget(_label(f"{name}  ·  {run['state'].capitalize()}", 'ready'))
            path = '/work/' + run.get('project_path', '')
            folder = _RunPath()
            folder.setTextFormat(Qt.TextFormat.PlainText)
            folder.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
            folder.setToolTip(path)
            group.addWidget(folder)
            visual = (run.get('preview') or {}).get('kind') in ('native', 'web')
            view = _button('Watch live' if visual else 'View console',
                           lambda _, rid=run['run_id']: self._open('join', rid),
                           'Join in Code without restarting the app or taking control.')
            group.addWidget(view)
            stack.addWidget(card)
        stack.addStretch()
        self.scroll.setWidget(panel)
        self.scroll.setEnabled(True)

    def _error(self, text):
        self.error.setText(text[:180])
        self.error.setToolTip(text)
        self.error.show()

    def _open(self, kind, run_id=None):
        try:
            workspace = self.parentWidget().open_code_workspace()
            workspace.open_vm_app(kind, run_id=run_id)
        except (AttributeError, ValueError, RuntimeError, OSError) as exc:
            self._error('Could not open Code · ' + str(exc))
        else:
            self.hide()
