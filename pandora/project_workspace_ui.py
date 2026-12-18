"""Shared source editor and isolated live project previews for the operator."""
from __future__ import annotations

import difflib
import hashlib
import json
from pathlib import Path, PurePosixPath
import subprocess
import threading
from types import SimpleNamespace

from PyQt6.QtCore import Qt, QTimer, QUrl, pyqtSignal
from PyQt6.QtGui import QFontDatabase, QKeySequence, QShortcut
from PyQt6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QHBoxLayout, QInputDialog, QLabel,
    QLineEdit, QMessageBox, QPlainTextEdit, QPushButton, QSplitter,
    QTabWidget, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget,
)

from .project_client import ProjectClient
from .project_preview import ProjectPreview


RUNTIMES = [('web', 'Web page'), ('python', 'Python'), ('pygame', 'Pygame'),
            ('godot', 'Godot'), ('node', 'Node.js'), ('cpp', 'C++'), ('cmake', 'CMake')]
ACTIVE_STATES = {'starting', 'running', 'building', 'launching'}
_STATE_LOCK = threading.Lock()


def _project_path(text):
    from .project_contract import project_path
    # Preserve human-input convenience; tools and the GUI share the same root
    # validation instead of maintaining different workspace path conventions.
    return project_path(text.strip().replace('\\', '/'))


def _preview_url_allowed(url, origin, *, navigation=False):
    if url.startswith(origin + '/') or url == 'about:blank':
        return True
    if navigation:
        return False
    return (url.startswith(origin.replace('http:', 'ws:', 1) + '/') or
            url.startswith(('data:', 'blob:', 'about:')))


def _read_state(path):
    try:
        value = json.loads(path.read_text('utf8'))
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def _write_state(path, value):
    try:
        with _STATE_LOCK:
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix('.tmp')
            temporary.write_text(json.dumps(value, indent=2), encoding='utf8')
            temporary.replace(path)
    except OSError:
        pass  # Layout persistence must not prevent a project from closing.


class ProjectWorkspaceDialog(QDialog):
    result = pyqtSignal(object, object, str)
    progress = pyqtSignal(str)
    setup_requested = pyqtSignal()

    def __init__(self, parent=None, *, client=None, state_path=None, embed_preview=True):
        super().__init__(parent)
        self.setWindowTitle('Code workspace')
        self.setObjectName('projectWorkspace')
        self.resize(1280, 820)
        self.setMinimumSize(800, 500)
        self.client = client
        self.state_path = Path(state_path) if state_path else None
        self.embed_preview = embed_preview
        self.busy = False
        self._initialized = False
        self._state_loaded = False
        self._closing = False
        self._freeze_editor = False
        self.project_path = ''
        self.revision = ''
        self.manifest = {}
        self.capabilities = {}
        self.file_path = None
        self.file_sha = None
        self.saved_text = ''
        self.run = None
        self.ide_run = None
        self.ide_bridge = None
        self.assets = []
        self._popouts = []
        self._preview_window = None
        self._live_runs = {}
        self._launched_id = None
        self._completed_log_id = None
        self.log_offset = 0
        self.bridge = None
        self.web_view = None
        self.web_profile = None
        self._root_paths = []
        self._saved_selection = None
        self._poll_count = 0
        self._build()
        self.result.connect(self._done)
        self.progress.connect(self.status.setText)
        self.poll_timer = QTimer(self)
        self.poll_timer.setInterval(2500)
        self.poll_timer.timeout.connect(self._poll)
        self.diff_timer = QTimer(self)
        self.diff_timer.setSingleShot(True)
        self.diff_timer.setInterval(220)
        self.diff_timer.timeout.connect(self._update_changes)
        QShortcut(QKeySequence.StandardKey.Save, self, activated=self.save)
        self._buttons()

    def _build(self):
        self.setStyleSheet('''
            QDialog { background: #10151e; }
            QLabel { color: #d4dfed; }
            QLineEdit, QComboBox, QPushButton { background: #1b2636; color: #e4edf7;
                border: 1px solid #394a62; border-radius: 4px; padding: 6px; }
            QPushButton:hover { background: #2c405d; }
            QPushButton:disabled { color: #748296; }
            QPushButton#primary { background: #245d88; }
            QTreeWidget, QPlainTextEdit { background: #111b28; color: #d9e5f3;
                border: 1px solid #2d4057; selection-background-color: #31567b; }
            QHeaderView::section, QTabBar::tab { background: #1b293b; color: #d9e5f3; padding: 7px; }
            QTabBar::tab:selected { background: #2b4665; }
            QTabWidget::pane { border: 1px solid #2d4057; }
            QWidget#projectPreview, QWidget#projectChecks { background: #111b28; }
            QCheckBox { color: #d9e5f3; }
        ''')
        layout = QVBoxLayout(self)
        toolbar = QHBoxLayout()
        self.projects = QComboBox()
        self.projects.setEditable(True)
        self.projects.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.projects.addItem('/work', '')
        self.projects.setAccessibleName('Project folder')
        self.projects.setToolTip('Shared source folder in the active agent workspace. Enter a folder under /work.')
        toolbar.addWidget(self.projects, 2)
        self.runtime = QComboBox()
        self.runtime.setAccessibleName('Project runtime')
        for key, title in RUNTIMES:
            self.runtime.addItem(title, key)
        toolbar.addWidget(self.runtime)
        self.run_button = self._button(toolbar, 'Run', self.launch,
            'Run a verified snapshot in the isolated workspace. Later edits do not change the running version.')
        self.run_button.setObjectName('primary')
        self.stop_button = self._button(toolbar, 'Stop', self.stop,
            'Stop this project run only. Agent conversations and research continue.')
        self.popout_button = self._button(toolbar, 'Pop out', self.popout,
            'Open this private live preview in a separate restricted window.')
        self.refresh_button = self._button(toolbar, 'Refresh', self.refresh,
            'Read current files and runtime availability. No code or model runs.')
        self.setup_button = self._button(toolbar, 'Setup…', self._setup,
            'Review or install coding runtimes in the isolated workspace.')
        layout.addLayout(toolbar)
        launch_options = QHBoxLayout()
        launch_options.addWidget(QLabel('Entry'))
        self.entry = QComboBox()
        self.entry.setEditable(True)
        self.entry.setAccessibleName('Project entry file')
        self.entry.setToolTip('The file to start, relative to the project folder. Leave blank for the runtime default.')
        launch_options.addWidget(self.entry, 2)
        self.args = QLineEdit()
        self.args.setPlaceholderText('Arguments, as a JSON list: ["--debug"]')
        self.args.setAccessibleName('Launch arguments')
        self.args.setToolTip('Optional JSON list of arguments. These are passed directly to the guest runtime without a shell.')
        launch_options.addWidget(self.args, 2)
        self.native = QCheckBox('Window preview')
        self.native.setToolTip('Show a Python or C++ application window through the private guest display. Pygame and Godot use it automatically.')
        launch_options.addWidget(self.native)
        self.assets_button = self._button(launch_options, 'Assets…', self.choose_assets,
            'Choose saved models, textures, audio or other artifacts from /data to copy into this run snapshot.')
        layout.addLayout(launch_options)
        self.status = QLabel('Open a project to browse its shared source files.')
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setWordWrap(True)
        self.status.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.status)
        self.panes = QSplitter(Qt.Orientation.Horizontal)
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        self.files = QTreeWidget()
        self.files.setHeaderLabels(['Files'])
        self.files.setAccessibleName('Project source files')
        self.files.setToolTip('Select a shared source file to edit it. Saving checks that nobody changed it while you were editing.')
        left_layout.addWidget(self.files)
        file_buttons = QHBoxLayout()
        self.new_button = self._button(file_buttons, 'New file…', self.new_file, 'Create a new source file in this project.')
        self.ide_button = self._button(file_buttons, 'Open IDE', self.open_ide,
            'Open the optional full editor in an isolated checkout. Review its changes before applying them to shared files.')
        left_layout.addLayout(file_buttons)
        self.panes.addWidget(left)
        self.editor_panes = QSplitter(Qt.Orientation.Vertical)
        code = QWidget()
        code_layout = QVBoxLayout(code)
        code_layout.setContentsMargins(0, 0, 0, 0)
        editor_toolbar = QHBoxLayout()
        self.file_label = QLabel('Select a file')
        self.file_label.setTextFormat(Qt.TextFormat.PlainText)
        editor_toolbar.addWidget(self.file_label, 1)
        self.save_button = self._button(editor_toolbar, 'Save', self.save,
            'Save this shared file only if its on-disk version still matches the one you opened. Ctrl/Cmd+S.')
        self.reload_button = self._button(editor_toolbar, 'Reload file', self.reload_file,
            'Read the latest shared file. Unsaved edits require Save, Discard or Cancel first.')
        code_layout.addLayout(editor_toolbar)
        self.conflict = QLabel()
        self.conflict.setTextFormat(Qt.TextFormat.PlainText)
        self.conflict.setWordWrap(True)
        self.conflict.setStyleSheet('color: #f0ba75;')
        self.conflict.hide()
        code_layout.addWidget(self.conflict)
        self.editor = QPlainTextEdit()
        self.editor.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        self.editor.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.editor.setTabStopDistance(32)
        self.editor.setAccessibleName('Shared source editor')
        self.editor.setPlaceholderText('Select a file, or create a new one. Changes are saved only when you choose Save.')
        code_layout.addWidget(self.editor)
        self.editor_panes.addWidget(code)
        self.tabs = QTabWidget()
        self.preview_page = QWidget()
        self.preview_page.setObjectName('projectPreview')
        self.preview_page.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self.preview_dock = QVBoxLayout(self.preview_page)
        self.preview_dock.setContentsMargins(0, 0, 0, 0)
        self.preview_panel = QWidget()
        self.preview_dock.addWidget(self.preview_panel)
        self.detached = QLabel('Preview open in another window.')
        self.detached.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview_dock.addWidget(self.detached)
        self.detached.hide()
        self.preview_layout = QVBoxLayout(self.preview_panel)
        self.preview_layout.setContentsMargins(6, 4, 6, 4)
        self.preview_controls = QWidget()
        controls = QHBoxLayout(self.preview_controls)
        controls.setContentsMargins(0, 0, 0, 0)
        self.display_label = QLabel()
        self.display_label.setTextFormat(Qt.TextFormat.PlainText)
        self.display_label.setWordWrap(True)
        controls.addWidget(self.display_label, 1)
        self.takeover_button = self._button(controls, 'Take control', self._toggle_input,
            'Take over the guest keyboard and mouse, or hand input back to the agent. Both can still watch.')
        self.reconnect_button = self._button(controls, 'Reconnect', self._reconnect,
            'Reconnect this viewer without restarting the app or losing its current state.')
        controls.setContentsMargins(0, 0, 0, 0)
        self.preview_layout.addWidget(self.preview_controls, 0, Qt.AlignmentFlag.AlignTop)
        self.preview_controls.hide()
        self.preview_message = QLabel('Run a project to interact with it here.\nThe running version stays stable while shared source changes.')
        self.preview_message.setWordWrap(True)
        self.preview_message.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview_layout.addWidget(self.preview_message, 1)
        self.tabs.addTab(self.preview_page, 'Preview')
        self.changes = self._text_view('Unsaved changes to the selected file appear here.')
        self.tabs.addTab(self.changes, 'Changes')
        self.output = self._text_view('Run output appears here.')
        self.output.setMaximumBlockCount(5000)
        self.tabs.addTab(self.output, 'Output')
        checks_page = QWidget()
        checks_page.setObjectName('projectChecks')
        checks_page.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        checks_layout = QVBoxLayout(checks_page)
        self.checks = self._text_view('Runtime availability and launch results appear here.')
        checks_layout.addWidget(self.checks)
        self.review_ide_button = self._button(checks_layout, 'Review IDE changes', self.review_ide,
            'Compare the editor checkout to its original snapshot and the current shared files before applying changes.')
        self.review_ide_button.setEnabled(False)
        self.tabs.addTab(checks_page, 'Checks')
        self.editor_panes.addWidget(self.tabs)
        self.editor_panes.setSizes([390, 310])
        self.panes.addWidget(self.editor_panes)
        self.panes.setSizes([245, 995])
        self.panes.setStretchFactor(1, 1)
        layout.addWidget(self.panes, 1)
        self.run_label = QLabel('No running project')
        self.run_label.setTextFormat(Qt.TextFormat.PlainText)
        self.run_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.run_label.setWordWrap(True)
        footer = QHBoxLayout()
        footer.addWidget(self.run_label, 1)
        self.live_picker = QComboBox()
        self.live_picker.setAccessibleName('Live runs')
        self.live_picker.setMaximumWidth(340)
        self.live_picker.setToolTip('Join a running project to watch or play. Shared source and unsaved edits stay open.')
        self.live_picker.activated.connect(self._join_selected)
        self.live_picker.hide()
        footer.addWidget(self.live_picker)
        layout.addLayout(footer)
        self.projects.activated.connect(self._choose_project)
        self.projects.lineEdit().returnPressed.connect(self._choose_project)
        self.files.currentItemChanged.connect(self._selected)
        self.editor.textChanged.connect(self._edited)
        self.runtime.currentIndexChanged.connect(self._runtime_changed)
        self.native.toggled.connect(self._buttons)
        for widget in self.findChildren(QWidget):
            if widget.toolTip():
                widget.setToolTipDuration(18000)

    @staticmethod
    def _button(layout, title, callback, tip):
        button = QPushButton(title)
        button.setToolTip(tip)
        button.clicked.connect(callback)
        layout.addWidget(button)
        return button

    @staticmethod
    def _text_view(placeholder):
        widget = QPlainTextEdit()
        widget.setReadOnly(True)
        widget.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        widget.setPlaceholderText(placeholder)
        return widget

    @property
    def dirty(self):
        return self.file_path is not None and (self.file_sha == 'new' or self.editor.toPlainText() != self.saved_text)

    def _buttons(self):
        ready = self.client is not None and not self.busy
        self.projects.setEnabled(not self.busy)
        self.files.setEnabled(not self.busy)
        self.refresh_button.setEnabled(not self.busy)
        self.setup_button.setEnabled(not self.busy)
        self.assets_button.setEnabled(ready)
        self.new_button.setEnabled(ready)
        self.save_button.setEnabled(ready and self.file_path is not None and (self.dirty or self.file_sha == 'new'))
        self.reload_button.setEnabled(ready and self.file_path is not None)
        profile = self.capabilities.get('profiles', {}).get(self.runtime.currentData(), {})
        existing = self._native_for_project()
        self.run_button.setText('Show live' if existing else 'Run')
        self.run_button.setToolTip('View the running snapshot. Stop it first to run an updated version.'
                                   if existing else 'Run a verified snapshot. Later edits do not change the running version.')
        self.run_button.setEnabled(ready and (bool(existing) or (bool(self.revision) and profile.get('available', False))))
        active = bool(self.run and self.run.get('state') in ACTIVE_STATES)
        self.stop_button.setEnabled(ready and active)
        self.popout_button.setEnabled(bool(self.bridge))
        self.live_picker.setEnabled(ready)
        self.takeover_button.setEnabled(ready and active)
        self.reconnect_button.setEnabled(ready and active)
        editor_profile = self.capabilities.get('profiles', {}).get('editor', {})
        self.ide_button.setEnabled(ready and bool(self.revision) and editor_profile.get('available', False))
        self.review_ide_button.setEnabled(ready and bool(self.ide_run))
        self.editor.setReadOnly(self.file_path is None or (self.busy and self._freeze_editor))

    def _start(self, message, work, apply, *, freeze_editor=False):
        if self.busy:
            return False
        self.busy, self._freeze_editor = True, freeze_editor
        if message:
            self.status.setText(message)
        self._buttons()
        def background():
            try:
                value, error = work(), ''
            except Exception as exc:
                value, error = None, str(exc)
            self.result.emit(apply, value, error)
        threading.Thread(target=background, name='Pandora project workspace', daemon=True).start()
        return True

    def _done(self, apply, value, error):
        self.busy, self._freeze_editor = False, False
        if error:
            self.status.setText(error)
            self.checks.appendPlainText('\n' + error)
            if 'conflict' in error.lower() or 'changed' in error.lower():
                self.conflict.setText('Shared files changed. Your buffer is preserved; reload to review the latest version.')
                self.conflict.show()
        else:
            try:
                apply(value)
            except Exception as exc:
                self.status.setText(str(exc))
        self._buttons()

    def showEvent(self, event):
        super().showEvent(event)
        self._closing = False
        if not self._initialized:
            self._initialized = True
            QTimer.singleShot(0, self.refresh)
        self.poll_timer.start()

    def hideEvent(self, event):
        if not self.run or self.run.get('state') not in ACTIVE_STATES:
            self.poll_timer.stop()
        super().hideEvent(event)

    def refresh(self):
        def work():
            client = self.client or ProjectClient()
            self.client = client  # Preserve a valid connection if a new workspace has no file listing yet.
            path = self.state_path
            if path is None:
                from .config import DATA
                path = DATA / 'project_workspace_ui.json'
            self.state_path = path
            state = {} if self._state_loaded else _read_state(path)
            project = _project_path(state.get('project_path', self.project_path))
            listing = client.files(project)
            root = client.files('')['project'] if project else listing['project']
            return client, path, state, client.capabilities(), listing, project, root
        def apply(value):
            self.client, self.state_path, state, self.capabilities, listing, self.project_path, root = value
            self._state_loaded = True
            self._root_paths = self._folders(root)
            self._manifest(listing['project'])
            if state:
                width, height = state.get('size', [1280, 820])
                self.resize(max(800, min(width, 2400)), max(500, min(height, 1600)))
                self.panes.setSizes(state.get('panes', [245, 995]))
                self.editor_panes.setSizes(state.get('editor_panes', [390, 310]))
                index = self.runtime.findData(state.get('runtime', 'web'))
                self.runtime.setCurrentIndex(max(0, index))
                saved_run = state.get('run')
                if isinstance(saved_run, dict) and saved_run.get('run_id'):
                    self.run = saved_run
                    self._show_run(saved_run)
                self.ide_run = state.get('ide_run')
                self.assets = state.get('assets', [])
                self.assets_button.setText(f'Assets ({len(self.assets)})…' if self.assets else 'Assets…')
            self._project_choices()
            self._runtime_changed()
            self.status.setText('Connected · shared source in /work' + ('/' + self.project_path if self.project_path else ''))
            self._discover(listing)
        self._start('Connecting to coding workspace…', work, apply)

    def _manifest(self, project):
        self.revision = project['revision']
        self.manifest = {row['path']: row for row in project.get('files', [])}
        if self.project_path == '':
            self._root_paths = self._folders(project)
        self.files.blockSignals(True)
        self.files.clear()
        folders = {'': self.files.invisibleRootItem()}
        selected = None
        for path in sorted(self.manifest):
            parts = path.split('/')
            prefix = ''
            for part in parts[:-1]:
                following = prefix + ('/' if prefix else '') + part
                if following not in folders:
                    folders[following] = QTreeWidgetItem(folders[prefix], [part])
                prefix = following
            item = QTreeWidgetItem(folders[prefix], [parts[-1]])
            item.setData(0, Qt.ItemDataRole.UserRole, path)
            if path == self.file_path:
                selected = item
        if selected:
            self.files.setCurrentItem(selected)
        self.files.expandToDepth(0)
        self.files.blockSignals(False)
        self._check_conflict()
        self._entry_choices()
        self._show_run(self.run)

    @staticmethod
    def _folders(project):
        result = set()
        for row in project.get('files', []):
            for parent in PurePosixPath(row['path']).parents:
                if str(parent) != '.':
                    result.add(str(parent))
        return sorted(result)

    def _project_choices(self):
        self.projects.blockSignals(True)
        self.projects.clear()
        paths = sorted(set(['', self.project_path, *self._root_paths]))
        for path in paths:
            self.projects.addItem('/work' + ('/' + path if path else ''), path)
        self.projects.setCurrentIndex(self.projects.findData(self.project_path))
        self.projects.blockSignals(False)

    def _choose_project(self, *_):
        try:
            path = _project_path(self.projects.currentText())
        except ValueError as exc:
            self.status.setText(str(exc))
            return
        self.projects.setCurrentText('/work' + ('/' + self.project_path if self.project_path else ''))
        if path == self.project_path:
            return
        def switch():
            def apply(value):
                self.project_path = path
                self.assets = []
                self.assets_button.setText('Assets…')
                self.file_path, self.file_sha, self.saved_text = None, None, ''
                self.editor.clear()
                self.file_label.setText('Select a file')
                self._manifest(value['project'])
                self._project_choices()
                self.status.setText('Shared source · ' + (path or '/work'))
                self._discover(value, switched=True)
            self._start('Opening project…', lambda: self.client.files(path), apply, freeze_editor=True)
        self._with_clean_buffer(switch)

    def _selected(self, item, previous):
        if self.busy or item is None:
            return
        path = item.data(0, Qt.ItemDataRole.UserRole)
        if not path or path == self.file_path:
            return
        self.files.blockSignals(True)
        self.files.setCurrentItem(previous)
        self.files.blockSignals(False)
        self._with_clean_buffer(lambda: self._open_file(path))

    def _open_file(self, path):
        def apply(value):
            item = value['file']
            self.file_path, self.file_sha, self.saved_text = path, item['sha256'], item['content']
            self.editor.setPlainText(self.saved_text)
            self._manifest(value['project'])
            self.file_label.setText(path)
            self.status.setText('Editing shared source · ' + path)
            self._update_changes()
        self._start('Reading ' + path + '…', lambda: self.client.read(self.project_path, path), apply, freeze_editor=True)

    def _with_clean_buffer(self, action):
        if self.busy:
            return
        if not self.dirty:
            action()
            return
        choice = QMessageBox.question(self, 'Unsaved changes',
            f'Save your changes to {self.file_path} before continuing?',
            QMessageBox.StandardButton.Save | QMessageBox.StandardButton.Discard | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel)
        if choice == QMessageBox.StandardButton.Save:
            self.save(after=action)
        elif choice == QMessageBox.StandardButton.Discard:
            if self.file_sha == 'new':
                self.file_path, self.file_sha = None, None
                self.file_label.setText('Select a file')
            self.editor.setPlainText(self.saved_text)
            action()

    def new_file(self):
        def create():
            path, accepted = QInputDialog.getText(self, 'New source file', 'Path relative to this project:')
            if not accepted:
                return
            try:
                path = _project_path(path)
                if not path or path in self.manifest:
                    raise ValueError('Choose a new file name within this project.')
            except ValueError as exc:
                self.status.setText(str(exc))
                return
            self.file_path, self.file_sha, self.saved_text = path, 'new', ''
            self.editor.clear()
            self.file_label.setText(path + ' · new file')
            self.conflict.hide()
            self._buttons()
            self.editor.setFocus()
        self._with_clean_buffer(create)

    def save(self, _checked=False, *, after=None):
        if self.file_path is None or self.busy:
            return
        path, content, digest = self.file_path, self.editor.toPlainText(), self.file_sha
        def apply(value):
            self.file_sha = value['file']['sha256']
            self.saved_text = content
            self._manifest(value['project'])
            self.file_label.setText(path)
            self.status.setText('Saved · ' + path)
            self._update_changes()
            if after:
                after()
        self._start('Saving ' + path + '…',
            lambda: self.client.save(self.project_path, path, content, digest), apply, freeze_editor=True)

    def reload_file(self):
        if self.file_path:
            self._with_clean_buffer(lambda: self._open_file(self.file_path))

    def _edited(self):
        if self.file_path:
            self.file_label.setText(self.file_path + (' · unsaved' if self.dirty else ''))
        self._buttons()
        self.diff_timer.start()

    def _update_changes(self):
        if self.file_path is None:
            self.changes.clear()
            return
        value = ''.join(difflib.unified_diff(self.saved_text.splitlines(keepends=True),
            self.editor.toPlainText().splitlines(keepends=True), fromfile='Saved / ' + self.file_path,
            tofile='Your edits / ' + self.file_path))
        self.changes.setPlainText(value or 'No unsaved changes in this file.')

    def _check_conflict(self):
        row = self.manifest.get(self.file_path)
        changed = bool(self.file_path and self.file_sha != 'new' and
                       (not row or row['sha256'] != self.file_sha))
        self.conflict.setVisible(changed)
        if changed:
            self.conflict.setText('This file changed on disk. Your buffer is preserved. Reload to review the latest version; Save will not overwrite it.')

    def _entry_choices(self, *, reset=False):
        current = self.entry.currentText()
        runtime = self.runtime.currentData()
        extensions = {'web': ('.html', '.htm'), 'python': ('.py',), 'pygame': ('.py',),
                      'godot': ('.godot',), 'cpp': ('.cpp', '.cc', '.cxx', '.c'),
                      'node': ('.js', '.mjs', '.cjs'), 'cmake': ('CMakeLists.txt',)}.get(runtime, ())
        choices = sorted(path for path in self.manifest if path.endswith(extensions))
        preferred = {'web': 'index.html', 'python': 'main.py', 'pygame': 'main.py',
                     'godot': 'project.godot', 'node': 'index.js', 'cpp': 'main.cpp', 'cmake': 'CMakeLists.txt'}.get(runtime)
        self.entry.clear()
        self.entry.addItem('')
        self.entry.addItems(choices)
        self.entry.setCurrentText(current if current and not reset else preferred if preferred in choices else '')

    def _runtime_changed(self):
        self._entry_choices(reset=True)
        key = self.runtime.currentData()
        self.native.setVisible(key in {'python', 'cpp', 'cmake'})
        rows = []
        profiles = self.capabilities.get('profiles', {})
        for runtime, title in RUNTIMES + [('editor', 'Full code editor')]:
            item = profiles.get(runtime, {})
            rows.append(f"{title}: {'Ready' if item.get('available') else item.get('reason') or 'Not installed'}")
        native = self.capabilities.get('native', {})
        rows.append('Window preview: ' + ('Ready' if native.get('available') else native.get('reason', 'Not installed')))
        self.checks.setPlainText('\n'.join(rows))
        self.runtime.setToolTip(profiles.get(key, {}).get('reason', 'Choose how this project starts.'))
        self._buttons()

    @staticmethod
    def _bridge_for(client, run):
        info = run.get('preview', {})
        if run.get('state') not in ACTIVE_STATES or info.get('kind') not in {'native', 'web'}:
            return None
        if info.get('kind') == 'native' and (run.get('display') or {}).get('ready', not run.get('visual_controls')) is False:
            return None  # Poll until the actual display is ready, then connect once.
        return ProjectPreview(client, run['run_id'], info.get('url_path', '/'))

    def _native_for_project(self, runtime=None):
        runtime = runtime or self.runtime.currentData()
        if runtime not in {'godot', 'pygame'} and not (runtime in {'python', 'cpp', 'cmake'} and self.native.isChecked()):
            return None
        for run in (self.run, *self._live_runs.values()):
            if (run and run.get('runtime') == runtime and run.get('project_path') == self.project_path
                    and run.get('state') in ACTIVE_STATES and run.get('preview', {}).get('kind') == 'native'):
                return run
        return None

    def _discover(self, listing, *, switched=False):
        """Surface agent-started sessions without starting code or requesting input."""
        if 'active_runs' not in listing:
            return
        prior = self._live_runs
        self._live_runs = {r['run_id']: r for r in sorted(listing['active_runs'],
            key=lambda row: row.get('created', 0), reverse=True)
            if r.get('state') in ACTIVE_STATES and r.get('runtime') != 'editor'}
        current = self._live_runs.get((self.run or {}).get('run_id'))
        if not current and self.run and self.run.get('state') in ACTIVE_STATES:
            self.run = None
            self._replace_bridge(None)
            self._show_run(None)
        target = current
        if switched or not current:
            target = next((r for r in self._live_runs.values() if r.get('preview', {}).get('kind') == 'native'
                           and (switched or self.run is None or r['run_id'] not in prior)
                           and (not self.project_path or r.get('project_path') == self.project_path)), current)
        if target and (target is not current or not self.bridge):
            self._join(target, focus=False)
        self._update_picker()

    def _update_picker(self):
        self.live_picker.clear()
        self.live_picker.setPlaceholderText(f'Live runs ({len(self._live_runs)})')
        for run_id, run in self._live_runs.items():
            folder = run.get('project_path') or '/work'
            self.live_picker.addItem(f"{run['runtime']} · {folder} · {run_id[:6]}", run_id)
        self.live_picker.setCurrentIndex(self.live_picker.findData((self.run or {}).get('run_id')))
        self.live_picker.setVisible(bool(self._live_runs))

    def _join_selected(self, index):
        run = self._live_runs.get(self.live_picker.itemData(index))
        if run:
            self._join(run)

    def _join(self, run, *, focus=True):
        changed = run['run_id'] != (self.run or {}).get('run_id')
        self.run = run
        if changed:
            self.log_offset = 0
            self.output.clear()
        if changed or not self.bridge:
            self._replace_bridge(self._bridge_for(self.client, run))
        self._show_run(run)
        self._update_picker()
        self._buttons()
        if focus:
            self.tabs.setCurrentIndex(0 if run.get('preview', {}).get('kind') in ('web', 'native') else 2)
            if self._preview_window:
                self.popout()
            self._persist()

    def _toggle_input(self):
        run = self.run
        if not run or not run.get('visual_controls') or run.get('state') not in ACTIVE_STATES:
            return
        owner = 'agent' if run.get('input_owner') == 'user' else 'user'
        if self.web_view:
            self.web_view.clearFocus()
        def apply(value):
            self.run = value['run']
            self._show_run(self.run)
            self.status.setText('Click the preview to play.' if owner == 'user' else 'Watching the agent.')
            if owner == 'user' and self.web_view:
                self.web_view.setFocus()
        self._start('Switching input…', lambda: self.client.takeover(run['run_id'], owner), apply)

    def _reconnect(self):
        if self.run and self.run.get('preview', {}).get('kind') == 'native':
            self._replace_bridge(self._bridge_for(self.client, self.run))
            self._show_run(self.run)

    def launch(self, _checked=False, *, runtime=None):
        existing = self._native_for_project(runtime)
        if existing:
            self._join(existing)
            return
        def start():
            chosen = runtime or self.runtime.currentData()
            try:
                args = json.loads(self.args.text()) if self.args.text().strip() else []
                if not isinstance(args, list) or not all(isinstance(arg, str) for arg in args):
                    raise ValueError('Arguments must be a JSON list of strings.')
            except ValueError as exc:
                self.status.setText(str(exc))
                return
            revision, project = self.revision, self.project_path
            entry = self.entry.currentText().strip() if chosen != 'editor' else ''
            native = self.native.isChecked() if chosen in {'python', 'cpp', 'cmake'} else False
            def work():
                options = {'entry': entry, 'args': args, 'native': native}
                if self.assets:
                    options['assets'] = list(self.assets)
                result = self.client.launch(project, chosen, revision, **options)
                run = result['run']
                warning = ''
                reused = run.get('reused') or run.get('replayed')
                if run.get('visual_controls') and not reused and run.get('state') in ACTIVE_STATES:
                    try:
                        run = self.client.takeover(run['run_id'], 'user')['run']
                    except Exception as exc:
                        warning = 'Watching only. Use Take control when ready. ' + str(exc)
                bridge = self._bridge_for(self.client, run)
                # Only replace a run started by this window. A preview joined from
                # another user or agent remains theirs, even when switching projects.
                if (self.run and self._launched_id == self.run.get('run_id') != run['run_id']
                        and self.run.get('project_path', project) == project
                        and self.run.get('preview', {}).get('kind') != 'native'
                        and self.run.get('state') in ACTIVE_STATES):
                    try:
                        self.client.stop(self.run['run_id'])
                    except Exception as exc:
                        warning = 'Previous run could not be stopped: ' + str(exc)
                return run, bridge, warning, reused
            def apply(value):
                self.run, bridge, warning, reused = value
                self._launched_id = None if reused else self.run['run_id']
                self.log_offset = 0
                self.output.clear()
                self._replace_bridge(bridge)
                self._show_run(self.run)
                self._update_picker()
                self.status.setText('Joined the existing run.' if reused else 'Started a verified project snapshot.')
                if warning:
                    self.status.setText(warning)
                self.tabs.setCurrentIndex(0 if bridge or self.run.get('preview', {}).get('kind') == 'native' else 2)
                self.poll_timer.start()
                self._persist()
            self._start('Starting project snapshot…', work, apply)
        self._with_clean_buffer(start)

    def stop(self):
        if self.run:
            run_id = self.run['run_id']
            def apply(value):
                self.run = value['run']
                self._show_run(self.run)
                self._replace_bridge(None)
                self._update_picker()
                self.status.setText('Stopping project…' if self.run.get('state') in ACTIVE_STATES else 'Project stopped.')
                self._persist()
            self._start('Stopping this project…', lambda: self.client.stop(run_id), apply)

    def _poll(self):
        if self.busy or self.client is None or self._closing:
            return
        active = bool(self.run and self.run.get('state') in ACTIVE_STATES)
        if not self.isVisible() and not active:
            self.poll_timer.stop()
            return
        self._poll_count += 1
        run_id = (self.run or {}).get('run_id')
        if not active and run_id == self._completed_log_id:
            run_id = None
        offset, project = self.log_offset, self.project_path
        read_files = self.isVisible() and self._poll_count % 2 == 0
        if not read_files and not run_id:
            return
        def work():
            listing = self.client.files(project) if read_files else None
            try:
                logs = self.client.logs(run_id, offset) if run_id else None
            except (OSError, RuntimeError):
                # A receipt may have expired while the Code workspace was closed.
                if not listing or 'active_runs' not in listing or any(
                        r.get('run_id') == run_id for r in listing['active_runs']):
                    raise
                logs = None
            bridge = self._bridge_for(self.client, logs['run']) if logs and not self.bridge else None
            return logs, listing, bridge
        def apply(value):
            logs, listing, bridge = value
            if logs:
                self.run = logs['run']
                if bridge:
                    self._replace_bridge(bridge)
                content = logs.get('logs', {})
                if content.get('content'):
                    cursor = self.output.textCursor()
                    cursor.movePosition(cursor.MoveOperation.End)
                    cursor.insertText(content['content'])
                    self.output.setTextCursor(cursor)
                self.log_offset = content.get('next_offset') or self.log_offset
                self._show_run(self.run)
                if self.run.get('state') not in ACTIVE_STATES:
                    self._completed_log_id = run_id
                    if self.bridge:
                        self._replace_bridge(None)
                    self._update_picker()
                    if self.run.get('state') in ('lost', 'failed', 'timeout'):
                        self.status.setText(self.run.get('error') or 'Project stopped unexpectedly. Check Output for details.')
            if listing:
                if logs and 'active_runs' in listing:
                    # The run may have ended between fetching the listing and logs.
                    listing['active_runs'] = [self.run if r['run_id'] == run_id else r for r in listing['active_runs']]
                self._manifest(listing['project'])
                self._discover(listing)
        self._start('', work, apply)

    def _show_run(self, run):
        if not run:
            self.run_label.setText('No running project')
            self.preview_controls.hide()
            return
        active = run.get('state') in ACTIVE_STATES
        if not active:
            self._live_runs.pop(run.get('run_id'), None)
        elif run.get('runtime') and run.get('preview'):
            self._live_runs[run['run_id']] = run
        native = active and run.get('preview', {}).get('kind') == 'native'
        self.preview_controls.setVisible(native)
        if native:
            display = run.get('display') or {}
            shared = bool(run.get('visual_controls'))
            mine = run.get('input_owner') == 'user'
            known = run.get('input_owner') in {'user', 'agent'}
            self.takeover_button.setVisible(shared and known)
            self.takeover_button.setText('Give agent control' if mine else 'Take control')
            owner = 'You' if mine else 'Agent' if shared else 'Manual'
            if display.get('transport') is False:
                stage = 'Viewer unavailable · Check Output'
            elif display.get('ready'):
                stage = 'Live' if display.get('viewers') else 'Window ready'
            elif shared:
                stage = 'Waiting for a window' if display.get('stage') == 'window' else 'Connecting'
            else:
                stage = 'Live preview'
            self.display_label.setText(stage if shared and not known else f'{stage}  ·  Input: {owner}')
            self.display_label.setToolTip('Only the input owner can use this guest keyboard and mouse.'
                if shared else 'Manual preview. Launch a new snapshot for shared controls.')
            if not self.bridge and (shared or display.get('ready') is False):
                self.preview_message.setText('Waiting for the guest display. Check Output for startup details.')
            if self.web_view:
                self.web_view.setEnabled(mine or not shared)
        revision = str(run.get('revision', ''))
        if run.get('project_path', self.project_path) != self.project_path:
            suffix = ' · /work/' + run['project_path']
        else:
            suffix = ' · newer shared edits available' if revision and self.revision and revision != self.revision else ''
        self.run_label.setText(f"{run.get('runtime', 'Project')} · {run.get('state', 'unknown')} · version {revision[:12]}{suffix}")

    def _replace_bridge(self, bridge):
        previous, self.bridge = self.bridge, bridge
        if not bridge and self._preview_window:
            self._preview_window.close()
        if self.web_view:
            self.web_view.stop()
            self.web_view.setUrl(QUrl('about:blank'))
            self.web_view.hide()
            self.preview_layout.removeWidget(self.web_view)
            self.web_view.deleteLater()
            self.web_view = None
        if previous:
            threading.Thread(target=previous.close, daemon=True).start()
        self.preview_message.setVisible(True)
        if bridge:
            self.preview_message.setText('The project is starting. Use Pop out to open its private live preview in a separate window.')
            self._embed(bridge)
        else:
            self.preview_message.setText('No live preview. Run a project to interact with it here.')
        self._buttons()

    def _embed(self, bridge):
        if not self.embed_preview:
            return
        view = self._web_view_for(bridge, self.preview_panel)
        if view is None:
            self.preview_message.setText('Preview requires the PyQt WebEngine component from Pandora desktop setup.')
            return
        self.web_view = view
        self.preview_layout.addWidget(view, 1)
        self.preview_message.hide()
        view.show()

    def _web_view_for(self, bridge, parent):
        try:
            from PyQt6.QtWebEngineCore import QWebEnginePage, QWebEngineProfile, QWebEngineSettings, QWebEngineUrlRequestInterceptor
            from PyQt6.QtWebEngineWidgets import QWebEngineView
        except ImportError:
            return None
        origin = bridge.origin
        class Requests(QWebEngineUrlRequestInterceptor):
            def interceptRequest(self, info):
                url = info.requestUrl().toString()
                info.block(not _preview_url_allowed(url, origin))
        class Page(QWebEnginePage):
            def acceptNavigationRequest(self, url, navigation_type, main_frame):
                return _preview_url_allowed(url.toString(), origin, navigation=True)
            def createWindow(self, *_):
                return None
        view = QWebEngineView(parent)
        profile = QWebEngineProfile()
        profile.setHttpCacheType(QWebEngineProfile.HttpCacheType.MemoryHttpCache)
        interceptor = Requests(profile)
        profile.setUrlRequestInterceptor(interceptor)
        profile.downloadRequested.connect(lambda download: download.cancel())
        page = Page(profile, view)
        page.destroyed.connect(profile.deleteLater)
        page.featurePermissionRequested.connect(lambda url, feature: page.setFeaturePermission(
            url, feature, QWebEnginePage.PermissionPolicy.PermissionDeniedByUser))
        view.setPage(page)
        settings = view.settings()
        for option in ('LocalContentCanAccessFileUrls', 'LocalContentCanAccessRemoteUrls',
                       'JavascriptCanAccessClipboard', 'JavascriptCanPaste', 'JavascriptCanOpenWindows'):
            settings.setAttribute(getattr(QWebEngineSettings.WebAttribute, option), False)
        view._preview_profile = profile
        view._request_interceptor = interceptor
        view.setUrl(QUrl(bridge.url))
        return view

    def _popout(self, bridge, title):
        dialog = QDialog(self)
        dialog.setWindowTitle(title)
        dialog.resize(1200, 800)
        layout = QVBoxLayout(dialog)
        view = self._web_view_for(bridge, dialog)
        if view is None:
            self.status.setText('Preview requires the PyQt WebEngine component from Pandora desktop setup.')
            dialog.deleteLater()
            return
        layout.addWidget(view)
        self._popouts.append(dialog)
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        dialog.destroyed.connect(lambda: self._popouts.remove(dialog) if dialog in self._popouts else None)
        dialog.show()

    def popout(self):
        if self._preview_window:
            self._preview_window.showNormal()
            self._preview_window.raise_()
            self._preview_window.activateWindow()
            return
        if not self.bridge:
            return
        if self.web_view is None:
            self._popout(self.bridge, 'Project preview')
            return
        # Move the same page and input switch. A second web view would start a
        # separate JS session or connect a second keyboard to the native display.
        self._preview_window = window = QDialog(self)
        window.setWindowTitle('Project preview')
        window.resize(1200, 800)
        window.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.preview_dock.removeWidget(self.preview_panel)
        self.detached.show()
        layout = QVBoxLayout(window)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.preview_panel)
        self.popout_button.setText('Show window')
        def dock():
            self.detached.hide()
            layout.removeWidget(self.preview_panel)
            self.preview_dock.addWidget(self.preview_panel)
            self.preview_panel.show()
            self.popout_button.setText('Pop out')
            self._preview_window = None
        window.finished.connect(dock)
        window.show()
        self.preview_panel.show()

    def open_ide(self):
        if self.ide_bridge:
            folder = (self.ide_run or {}).get('project_path', '')
            self._popout(self.ide_bridge, 'Project code editor · /work' + ('/' + folder if folder else ''))
            if folder != self.project_path:
                self.status.setText('The existing IDE checkout is for /work/' + folder + '. Review its changes before closing that IDE.')
            return
        def start():
            project, revision = self.project_path, self.revision
            existing = self.ide_run
            def work():
                run = self.client.status(existing['run_id'])['run'] if existing else None
                if not run or run.get('state') not in ACTIVE_STATES:
                    options = {'assets': list(self.assets)} if self.assets else {}
                    run = self.client.launch(project, 'editor', revision, **options)['run']
                return run, ProjectPreview(self.client, run['run_id'], run.get('preview', {}).get('url_path', '/'))
            def apply(value):
                self.ide_run, self.ide_bridge = value
                self.status.setText('IDE opened in an isolated checkout. Use Review IDE changes to apply edits to shared source.')
                self.tabs.setCurrentIndex(3)
                self._popout(self.ide_bridge, 'Project code editor · isolated checkout')
                self._persist()
            self._start('Opening full code editor…', work, apply)
        self._with_clean_buffer(start)

    def choose_assets(self):
        """Select explicit guest artifacts; stream hashes without host copies."""
        from .vm_file_client import VMFileClient
        dialog = QDialog(self)
        dialog.setWindowTitle('Project assets')
        dialog.resize(850, 650)
        layout = QVBoxLayout(dialog)
        note = QLabel('Choose saved artifacts to include in the next run. Each selected version is copied into its snapshot; a later artifact change requires selecting it again.')
        note.setWordWrap(True)
        layout.addWidget(note)
        address = QHBoxLayout()
        location = QLineEdit('/data')
        location.setReadOnly(True)
        address.addWidget(location, 1)
        layout.addLayout(address)
        files = QTreeWidget()
        files.setHeaderLabels(['Saved artifact', 'Size'])
        layout.addWidget(files, 2)
        destination = QHBoxLayout()
        destination.addWidget(QLabel('Use in project as'))
        target = QLineEdit()
        target.setPlaceholderText('assets/model.glb')
        destination.addWidget(target, 1)
        layout.addLayout(destination)
        selected = QTreeWidget()
        selected.setHeaderLabels(['Project path', 'Saved artifact', 'Version'])
        layout.addWidget(selected, 1)
        message = QLabel()
        message.setTextFormat(Qt.TextFormat.PlainText)
        message.setWordWrap(True)
        layout.addWidget(message)
        state = {'folder': '', 'next': None, 'client': None}
        choices = [dict(row) for row in self.assets]

        def show_choices():
            selected.clear()
            for asset in choices:
                item = QTreeWidgetItem(selected, [asset['target'], '/data/' + asset['path'], asset['expected_sha256'][:12]])
                item.setData(0, Qt.ItemDataRole.UserRole, asset)

        def browse(folder='', offset=0):
            if self.busy:
                return
            def work():
                client = state['client'] or VMFileClient(SimpleNamespace(remote=self.client.remote, session_id=self.client.session_id))
                return client, client.entries(self.client.session_id, 'data', folder, offset)
            def apply(value):
                state['client'], listing = value
                state['folder'], state['next'] = folder, listing.get('next_offset')
                location.setText('/data' + ('/' + folder if folder else ''))
                if offset == 0:
                    files.clear()
                for row in listing.get('entries', []):
                    item = QTreeWidgetItem(files, [row['name'] + ('/' if row.get('directory') else ''),
                        '' if row.get('directory') else f"{row.get('bytes', 0):,} B"])
                    item.setData(0, Qt.ItemDataRole.UserRole, row)
                message.setText('Select an artifact, choose its project path, then Add.')
            self._start('Reading saved artifacts…', work, apply)

        def selection(item, _previous):
            if item:
                row = item.data(0, Qt.ItemDataRole.UserRole)
                if not row.get('directory'):
                    target.setText('assets/' + row['name'])
        files.currentItemChanged.connect(selection)

        def add():
            item = files.currentItem()
            if item is None or self.busy:
                return
            row = item.data(0, Qt.ItemDataRole.UserRole)
            if row.get('directory'):
                browse((state['folder'] + '/' if state['folder'] else '') + row['name'])
                return
            try:
                destination_path = _project_path(target.text())
                if not destination_path or destination_path in self.manifest:
                    raise ValueError('Choose an asset path that does not replace a source file.')
                if any(asset['target'] == destination_path for asset in choices):
                    raise ValueError('Remove the previous selection for this project path first.')
                if len(choices) >= 64:
                    raise ValueError('A run can include up to 64 selected artifacts.')
            except ValueError as exc:
                message.setText(str(exc))
                return
            path = (state['folder'] + '/' if state['folder'] else '') + row['name']
            def work():
                digest = hashlib.sha256()
                class Hasher:
                    count = 0
                    def write(self, chunk):
                        digest.update(chunk)
                        self.count += len(chunk)
                sink = Hasher()
                size = state['client'].copy(self.client.session_id, 'data', path, sink, 128 * 1024**2)
                if size != sink.count or size > 128 * 1024**2:
                    raise ValueError('Selected artifacts must fit the 128 MiB run limit.')
                return {'path': path, 'target': destination_path, 'expected_sha256': digest.hexdigest()}
            def apply(asset):
                choices.append(asset)
                show_choices()
                message.setText('Added ' + asset['target'] + ' with a verified content hash.')
            self._start('Verifying selected artifact…', work, apply)

        self._button(address, 'Up', lambda: browse(state['folder'].rpartition('/')[0]), 'Open the parent artifact folder.')
        self._button(address, 'More', lambda: browse(state['folder'], state['next']) if state['next'] is not None else None,
                     'Read the next page of artifacts in this folder.')
        self._button(destination, 'Add', add, 'Include this artifact version at the chosen project path.')
        files.itemDoubleClicked.connect(lambda _item, _column: add())
        buttons = QHBoxLayout()
        layout.addLayout(buttons)
        def remove():
            if selected.currentItem():
                choices.remove(selected.currentItem().data(0, Qt.ItemDataRole.UserRole))
                show_choices()
        self._button(buttons, 'Remove selected', remove, 'Remove a selected artifact from the next run; its saved file stays intact.')
        self._button(buttons, 'Cancel', dialog.reject, 'Keep the previous asset selection.')
        def accept():
            if self.busy:
                message.setText('Finish verifying the current artifact first.')
                return
            self.assets = choices
            self.assets_button.setText(f'Assets ({len(choices)})…' if choices else 'Assets…')
            self._persist()
            dialog.accept()
        self._button(buttons, 'Use selected assets', accept, 'Use these checked artifact versions for the next Run or new IDE checkout.')
        show_choices()
        self._asset_dialog = dialog
        dialog.show()
        browse()

    def review_ide(self):
        if not self.ide_run:
            return
        run_id = self.ide_run['run_id']
        self._start('Comparing the IDE checkout with shared files…',
                    lambda: self.client.control('changes', run_id=run_id), self._show_ide_changes)

    def _show_ide_changes(self, response):
        rows = response.get('changes', [])
        if not rows:
            self.status.setText('The IDE checkout has no changes to apply.')
            return
        dialog = QDialog(self)
        dialog.setWindowTitle('Review IDE changes')
        dialog.resize(900, 650)
        layout = QVBoxLayout(dialog)
        message = QLabel('Choose the checkout changes to apply to shared source. Any file changed by someone else since this checkout began will be preserved and reported as a conflict.')
        message.setWordWrap(True)
        layout.addWidget(message)
        tree = QTreeWidget()
        tree.setHeaderLabels(['File', 'Change'])
        layout.addWidget(tree, 1)
        detail = self._text_view('Select a file to inspect its changes.')
        layout.addWidget(detail, 2)
        for row in rows:
            item = QTreeWidgetItem(tree, [row['path'], row['kind']])
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(0, Qt.CheckState.Unchecked)
            item.setData(0, Qt.ItemDataRole.UserRole, row)
        def selected(item, _previous):
            if item:
                row = item.data(0, Qt.ItemDataRole.UserRole)
                detail.setPlainText(row.get('unified_diff') or row.get('diff') or row.get('patch') or
                    f"{row['kind']}: {row['path']}\nBefore: {row.get('before_sha256') or '(new file)'}\nAfter: {row.get('sha256') or '(deleted)'}\nBytes: {row.get('bytes', 0)}")
                if row.get('diff_truncated'):
                    detail.appendPlainText('\n[Diff shortened. The reviewed SHA-256 covers the whole file.]')
        tree.currentItemChanged.connect(selected)
        if response.get('unsupported_files'):
            unsupported = QLabel('Some files cannot be applied: ' + ', '.join(map(str, response['unsupported_files'])))
            unsupported.setWordWrap(True)
            layout.addWidget(unsupported)
        buttons = QHBoxLayout()
        layout.addLayout(buttons)
        self._button(buttons, 'Cancel', dialog.reject, 'Close without changing shared source.')
        def close_ide():
            dialog.reject()
            run_id = self.ide_run['run_id']
            def done(_value):
                self.ide_run = None
                if self.ide_bridge:
                    threading.Thread(target=self.ide_bridge.close, daemon=True).start()
                    self.ide_bridge = None
                self.status.setText('Full editor stopped. Shared source and the playing project are preserved.')
                self._persist()
            self._start('Stopping full editor…', lambda: self.client.stop(run_id), done)
        self._button(buttons, 'Close IDE', close_ide, 'Stop this editor checkout without applying its remaining changes.')
        def apply():
            paths = [tree.topLevelItem(i).text(0) for i in range(tree.topLevelItemCount())
                     if tree.topLevelItem(i).checkState(0) == Qt.CheckState.Checked]
            if not paths:
                return
            dialog.accept()
            def done(value):
                if value['project'].get('project_path', '') == self.project_path:
                    self._manifest(value['project'])
                self.status.setText(f"Applied {len(value.get('applied', []))} reviewed IDE change(s).")
            self._with_clean_buffer(lambda: self._start('Applying selected IDE changes…',
                lambda: self.client.control('apply', run_id=response['run']['run_id'], paths=paths,
                    expected_changes_revision=response['changes_revision']), done, freeze_editor=True))
        self._button(buttons, 'Apply selected', apply, 'Apply only checked changes after verifying their original shared-file versions.')
        self._review_dialog = dialog
        dialog.show()

    def _setup(self):
        choices = ['Recommended runtimes (Godot, Python, Pygame, web, Node.js, C++)',
                   'Full code editor only', 'Recommended runtimes and full code editor']
        choice, accepted = QInputDialog.getItem(self, 'Workspace runtime setup',
            'Install in the isolated workspace:', choices, 0, False)
        if not accepted:
            return
        components = ('editor',) if choice == choices[1] else ('all', 'editor') if choice == choices[2] else ('all',)
        def work():
            from .install_project_runtime import local_setup_argv
            from .sandbox_runtime_sync import ensure_local_runtime
            from .vm_workspace_cleanup import _config
            ensure_local_runtime()
            argv = local_setup_argv(_config(None), components)
            lines = []
            with subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True, encoding='utf8', errors='replace',
                                  creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0)) as process:
                for line in process.stdout:
                    lines.append(line)
                    if len(lines) > 1000:
                        del lines[:100]
                    self.progress.emit('Runtime setup · ' + line.strip()[-300:])
                if process.wait():
                    raise OSError('Runtime setup did not finish.\n' + ''.join(lines)[-4000:])
            return ''.join(lines)
        def apply(output):
            self.output.setPlainText(output)
            self.status.setText('Runtime setup completed. Refreshing availability…')
            self.refresh()
        self.tabs.setCurrentIndex(2)
        self._start('Installing workspace runtimes…', work, apply)

    def _persist(self):
        if not self.state_path:
            return
        value = {'project_path': self.project_path, 'runtime': self.runtime.currentData(),
                 'size': [self.width(), self.height()], 'panes': self.panes.sizes(),
                 'editor_panes': self.editor_panes.sizes(),
                 'run': {key: self.run[key] for key in ('run_id', 'runtime', 'revision', 'state', 'project_path') if key in self.run} if self.run else None,
                 'ide_run': self.ide_run}
        value['assets'] = self.assets
        threading.Thread(target=_write_state, args=(self.state_path, value), daemon=True).start()

    def closeEvent(self, event):
        if self.busy:
            self.status.setText('Finish the current workspace request before closing.')
            event.ignore()
            return
        if self.dirty:
            event.ignore()
            self._with_clean_buffer(self.close)
            return
        self._closing = True
        self.poll_timer.stop()
        self.diff_timer.stop()
        self._persist()
        self._replace_bridge(None)
        if self.ide_bridge:
            threading.Thread(target=self.ide_bridge.close, daemon=True).start()
            self.ide_bridge = None
        event.accept()

    def shutdown_preview(self):
        """Noninteractive cleanup on application exit; never cancels agent work."""
        self._closing = True
        self.poll_timer.stop()
        self.diff_timer.stop()
        self._persist()
        self._replace_bridge(None)
        for dialog in list(self._popouts):
            dialog.close()
        if self.ide_bridge:
            threading.Thread(target=self.ide_bridge.close, daemon=True).start()
            self.ide_bridge = None

    def reject(self):
        self.close()
