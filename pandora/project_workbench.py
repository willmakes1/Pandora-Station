"""Host-only editor state, navigation and ephemeral agent activity for the Code window."""
from __future__ import annotations

from collections import OrderedDict
import difflib
from pathlib import PurePosixPath

from PyQt6.QtCore import Qt, QSignalBlocker, QTimer
from PyQt6.QtGui import QBrush, QColor
from PyQt6.QtWidgets import QInputDialog, QMessageBox, QTreeWidgetItem, QTabBar, QToolButton

from .project_contract import relative_path
from .project_editor import SourceEditor
from .project_navigation import file_icon, source_type, QuickOpen, glyph

_DATA = Qt.ItemDataRole.UserRole
_COLORS = {'Read': '#82cdff', 'Reading': '#82cdff', 'Writing': '#f8c477', 'Running': '#c2acff',
           'Failed': '#ff928f', 'Blocked': '#ff928f', 'Saved': '#83e5bc', 'Held': '#f8c477',
           'Changed': '#83e5bc', 'Ran': '#c2acff', 'Deleted': '#ff928f'}
_PENDING = {'read': 'Reading', 'write': 'Writing', 'delete': 'Deleting', 'run': 'Running',
            'list': 'Listing', 'stop': 'Stopping'}
_DONE = {'read': 'Read', 'write': 'Saved', 'delete': 'Deleted', 'run': 'Ran',
         'list': 'Listed', 'stop': 'Stopped'}


def _dirty(editor):
    return editor.source_path is not None and (editor.digest == 'new' or editor.unsaved)


def _full(root, path):
    return root + '/' + path if root else path


class WorkbenchMixin:
    def _init_workbench(self):
        self._owner = object()
        self._holds = set()
        self._nodes, self._folders_by_path = {}, {}
        self._folder_icon = glyph('folder', '#87b5d6')
        self._markers, self._node_root = OrderedDict(), None
        self._agent_stage = self._agent_detail = ''
        self._tool_stage = None
        self._previous_files = OrderedDict()
        self._pending_file = self._last_target = self._draft_id = None
        self._pending_run = None
        self._searching = None
        self._line_tail = ''
        self._listing_due = False
        self._watch = QTimer(self)
        self._watch.setSingleShot(True)
        self._watch.timeout.connect(self._follow_pending)

    @property
    def file_path(self):
        return self.editor.source_path

    @property
    def file_sha(self):
        return self.editor.digest

    @property
    def saved_text(self):
        return self.editor.committed

    @property
    def dirty(self):
        return _dirty(self.editor)

    def _buffers(self):
        return [self.docs.widget(i) for i in range(self.docs.count())]

    def _blank_editor(self):
        self.editor = self._create_editor(None)
        self.editor.setReadOnly(True)
        self.docs.tabBar().hide()
        self.outline.set_source('', '')
        self._sync_file_label()
        self._show_agent_status()

    def _create_editor(self, path):
        view = SourceEditor()
        view.source_path = path
        view.digest = view.prior = None
        view.committed = ''
        view.unsaved = False
        view.auto_tab = False
        view.textChanged.connect(lambda: self._edited(view))
        view.cursorPositionChanged.connect(lambda: self._cursor_changed() if view is self.editor else None)
        view.collaborationRequested.connect(self._collaborate)
        with QSignalBlocker(self.docs):
            index = self.docs.addTab(view, PurePosixPath(path).name if path else 'Source')
            if path:
                self.docs.setTabIcon(index, file_icon(self, path))
                close = QToolButton(self.docs.tabBar())
                close.setObjectName('closeSource')
                close.setText('×')
                close.setFixedSize(18, 18)
                close.setAccessibleName('Close ' + path)
                close.setToolTip('Close file')
                close.clicked.connect(lambda: self._close_tab(self.docs.indexOf(view)))
                self.docs.tabBar().setTabButton(index, QTabBar.ButtonPosition.RightSide, close)
        return view

    def _cursor_changed(self):
        if not hasattr(self, 'position'):
            return
        pending = self._draft_id is not None
        view = self.draft if pending else self.editor
        path = self._draft_path if pending else self.file_path
        if not path:
            self.position.clear()
            return
        cursor = view.textCursor()
        line = cursor.blockNumber() + 1
        self.outline.set_line(line)
        self.position.setText(f'{source_type(path)[0]}   Ln {line}, Col {cursor.positionInBlock() + 1}')

    def _outline_jump(self, line, column):
        if self.busy:
            return
        if self.width() < 950:
            self._toggle_preview(False)
        if self._draft_id is not None:
            self.draft.go_to_line(line, column)
        elif self.file_path:
            self._pin()
            self.editor.go_to_line(line, column)

    def _quick_open(self):
        if not self.busy:
            if not hasattr(self, '_picker'):
                self._picker = QuickOpen(self)
            self._picker.pick()

    def _begin_edit(self):
        self._pin()
        self.editor.setFocus()

    def _open_prompt(self, _checked=False, *, draft=''):
        prompt = getattr(self.parent(), 'open_code_prompt', None)
        if callable(prompt):
            prompt(draft)
        else:
            self.status.setText('Open Prompt from the main window.')

    def _toggle_explorer(self, checked):
        self.sidebar.setVisible(checked)

    def _focus_search(self):
        if not self.explorer_toggle.isChecked():
            self.explorer_toggle.click()
        self.search.setFocus()
        self.search.selectAll()

    def _toggle_console(self, checked):
        self.tabs.setVisible(checked)
        if checked and not self.editor_panes.sizes()[1]:
            self.editor_panes.setSizes([545, 190])

    def _show_output(self, tab):
        if not self.console_toggle.isChecked():
            self.console_toggle.click()
        self.tabs.setCurrentWidget(tab)

    def _show_source(self, path, item, *, follow=False, location=None):
        if follow and (not self.follow.isChecked() or self.dirty or self._draft_id is not None):
            return
        existing = next((e for e in self._buffers() if e.source_path == path), None)
        if existing is not None and _dirty(existing):
            self._activate(existing)
            self._check_conflict()
            return
        self._hide_draft()
        if existing is None:
            view = self._create_editor(path)
            recent = []
            for old in self._buffers():
                if not old.source_path:
                    self._drop_editor(old)
                elif follow and old.auto_tab and not _dirty(old) and old.source_path not in self._holds:
                    recent.append(old)
            # Keep a small trail of agent files. Operator tabs never rotate out.
            for old in recent[:-3]:
                self._drop_editor(old)
            view.auto_tab = follow
        else:
            view = existing
        old_text = view.committed if view.digest is not None else self._previous_files.get(path)
        text, sha = item['content'], item['sha256']
        if view.digest != sha or sha == 'new':
            # Text widgets normalize newlines. Preserve original CRLF on the next explicit save.
            view.crlf = '\r\n' in text and '\n' not in text.replace('\r\n', '')
            view.digest = sha
            position = view.textCursor().position()
            with QSignalBlocker(view):
                view.set_source(path, text, previous=old_text)
                view.committed = view.toPlainText()
                view.unsaved = False
                view.prior = old_text if old_text != view.committed else None
                view.document().setModified(False)
                if position:
                    cursor = view.textCursor()
                    cursor.setPosition(min(position, view.document().characterCount() - 1))
                    view.setTextCursor(cursor)
        self._activate(view)
        if location:
            self._jump(view, location)

    def _remember(self, view):
        if view.source_path and view.digest not in (None, 'new'):
            self._previous_files[view.source_path] = view.committed
            self._previous_files.move_to_end(view.source_path)
            while len(self._previous_files) > 16:
                self._previous_files.popitem(last=False)

    def _activate(self, view):
        with QSignalBlocker(self.docs):
            self.docs.setCurrentWidget(view)
            self.docs.tabBar().setVisible(bool(view.source_path))
        self._tab_changed(self.docs.currentIndex())

    def _tab_changed(self, index):
        if index < 0:
            return
        self.editor = self.docs.widget(index)
        if not self.follow.isChecked():
            self.editor.auto_tab = False
        self.outline.set_source(self.file_path, self.editor.toPlainText)
        self._cursor_changed()
        self._sync_file_label()
        self._sync_tree()
        self._check_conflict()
        self._update_changes()
        self._buttons()

    def _drop_editor(self, view):
        self._remember(view)
        self._release(view.source_path)
        with QSignalBlocker(self.docs):
            self.docs.removeTab(self.docs.indexOf(view))
        view.deleteLater()

    def _close_tab(self, index):
        if index < 0 or self.busy:
            return
        view = self.docs.widget(index)
        if not view.source_path:
            return
        self._pin()
        self._activate(view)
        def close():
            self._drop_editor(view)
            if not self.docs.count():
                self._blank_editor()
            self._tab_changed(self.docs.currentIndex())
        self._with_clean_buffer(close)

    def _reset_project(self):
        self.share_ide.setChecked(False)
        self._detach_run()
        self._cancel_search()
        self._hide_draft()
        for view in self._buffers():
            self._drop_editor(view)
        self._tool_stage = None
        self._blank_editor()
        self._cursor_changed()
        self._previous_files.clear()
        self._markers.clear()
        self._pending_file = self._last_target = None
        self._pending_run = None
        self._listing_due = False
        self._watch.stop()
        self.activity.clear()
        self._clear_console()
        self.matches.clear()
        self.changes.clear()
        self.search.clear()
        self.tabs.setTabVisible(self.tabs.indexOf(self.matches), False)

    def _sync_file_label(self):
        path = self.file_path
        self.welcome.setVisible(not path and self._draft_id is None)
        self.filebar.setVisible(bool(path) or self._draft_id is not None)
        self.docs.setVisible(bool(path) and self._draft_id is None)
        if self._draft_id is None:
            self.file_label.setText((path or 'Source') + (' · unsaved' if self.dirty else ''))
            self.file_label.setToolTip(path or 'Open a file from the project tree.')
        if path:
            index = self.docs.indexOf(self.editor)
            self.docs.setTabText(index, PurePosixPath(path).name + (' •' if self.dirty else ''))
            self.docs.setTabToolTip(index, path)
        self.hold_button.setChecked(path in self._holds)
        self.hold_button.setText('Release' if path in self._holds else 'Hold')

    def _edited(self, view):
        if view is not self.editor or not view.source_path:
            return
        view.unsaved = view.toPlainText() != view.committed
        self.outline.set_source(self.file_path, view.toPlainText)
        self._pin()
        self._sync_file_label()
        self._buttons()
        self.diff_timer.start()

    def _update_changes(self):
        if not self.file_path:
            self.changes.clear()
            return
        if self.dirty:
            old, new = self.saved_text, self.editor.toPlainText()
            label, latest = 'Saved', 'Your edits'
        elif self.editor.prior is not None:
            old, new = self.editor.prior, self.saved_text
            label, latest = 'Previous view', 'Saved'
        else:
            self.changes.setPlainText('No earlier version in this view.')
            return
        if len(old) + len(new) > 350000:
            self.changes.setPlainText('Large file · full comparison available in the external IDE.')
            return
        diff = difflib.unified_diff(old.splitlines(), new.splitlines(), fromfile=label + ' / ' + self.file_path,
                                    tofile=latest + ' / ' + self.file_path, lineterm='')
        self.changes.setPlainText('\n'.join(diff) or 'No line changes.')

    def _with_clean_buffer(self, action, *, all_files=False):
        if self.busy:
            return
        pending = [view for view in (self._buffers() if all_files else [self.editor]) if _dirty(view)]
        if not pending:
            action()
            return
        self._activate(pending[0])
        choice = QMessageBox.question(self, 'Unsaved changes',
            f'Save your changes to {self.file_path} before continuing?',
            QMessageBox.StandardButton.Save | QMessageBox.StandardButton.Discard | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel)
        def advance():
            if all_files:
                self._with_clean_buffer(action, all_files=True)
            else:
                action()
        if choice == QMessageBox.StandardButton.Save:
            self.save(after=advance)
        elif choice == QMessageBox.StandardButton.Discard:
            view = self.editor
            if view.digest == 'new' and all_files:
                self._drop_editor(view)
                if not self.docs.count():
                    self._blank_editor()
                self._tab_changed(self.docs.currentIndex())
                advance()
                return
            with QSignalBlocker(view):
                view.set_source(view.source_path or '', view.committed)
                view.unsaved = False
            self._sync_file_label()
            self._buttons()
            advance()

    def new_file(self):
        self._pin()
        path, accepted = QInputDialog.getText(self, 'New source file', 'Path within this project')
        if not accepted:
            return
        try:
            path = relative_path(path.strip().replace('\\', '/'))
            if path in self.manifest or any(v.source_path == path for v in self._buffers()):
                raise ValueError('Choose a new file name within this project.')
        except ValueError as exc:
            self.status.setText(str(exc))
            return
        self._show_source(path, {'content': '', 'sha256': 'new'})
        self.editor.setFocus()

    def save(self, _checked=False, *, after=None):
        if not self.dirty or self.busy or self._draft_id is not None:
            return
        view, project = self.editor, self.project_path
        content, digest, path = view.toPlainText(), view.digest, view.source_path
        wire = content.replace('\n', '\r\n') if getattr(view, 'crlf', False) else content
        def apply(value):
            view.prior, view.committed = view.committed, content
            view.unsaved = False
            view.digest = value['file']['sha256']
            view.document().setModified(False)
            view.set_baseline(view.prior)
            self._manifest(value['project'])
            self._sync_file_label()
            self.status.setText('Saved · ' + path)
            self._update_changes()
            if after:
                after()
        self._start('Saving ' + path + '…', lambda: self.client.save(project, path, wire, digest),
                    apply, freeze_editor=True)

    def reload_file(self):
        if self.file_path and self.file_sha != 'new':
            self._pin()
            self._with_clean_buffer(lambda: self._open_file(self.file_path))

    def _open_file(self, path, *, follow=False, location=None):
        project = self.project_path
        if not follow:
            self._pin()
        def apply(value):
            self._manifest(value['project'])
            self._show_source(path, value['file'], follow=follow, location=location)
            if not follow and not location:
                self.status.setText('Shared source · ' + path)
        self._start('' if follow else 'Opening ' + path + '…',
                    lambda: self.client.read(project, path), apply, freeze_editor=not follow)

    def open_project_source(self, project_path, relative_file=''):
        """Open current shared source from a preview using normal editor safeguards."""
        from .project_contract import project_path as normalize
        root = normalize(project_path)
        path = relative_path(relative_file, root=True)
        if self._defer_navigation(lambda: self.open_project_source(root, path)):
            return
        self._choose_project(source=(root, path))

    def _show_project_source(self, path):
        if not self.explorer_toggle.isChecked():
            self.explorer_toggle.click()
        if self.width() < 950:
            self._toggle_preview(False)
        if path:
            self._select_path(path)
        else:
            self.files.setFocus()

    def _select_path(self, path, *, location=None):
        if self.busy:
            return
        if self.width() < 950:
            self._toggle_preview(False)
        self._pin()
        view = next((v for v in self._buffers() if v.source_path == path), None)
        if view and (_dirty(view) or view.digest == self.manifest.get(path, {}).get('sha256')):
            self._activate(view)
            if location:
                self._jump(view, location)
            return
        if path in self.manifest:
            self._open_file(path, location=location)
        else:
            self.status.setText('File no longer in this project. Refresh the file list.')

    def _sync_tree(self):
        with QSignalBlocker(self.files):
            node = self._nodes.get(self.file_path)
            self.files.setCurrentItem(node)
            if node is not None and self.follow.isChecked():
                self.files.scrollToItem(node)

    def _selected(self, item, previous):
        if self.busy or item is None:
            return
        path = item.data(0, _DATA)
        if path:
            self._sync_tree()
            self._select_path(path)

    def _manifest(self, project):
        if self._node_root != self.project_path:
            self._node_root = self.project_path
            self._nodes.clear()
            self._folders_by_path.clear()
            self.files.clear()
            self.manifest = {}
            self.revision = ''
        if self.revision == project['revision']:
            self._check_conflict()
            self._sync_tree()
            return
        self.revision = project['revision']
        old = self.manifest
        self.manifest = {row['path']: row for row in project.get('files', [])}
        self.file_count.setText(str(len(self.manifest)))
        self.file_count.setToolTip('Saved files in the selected project')
        self._show_agent_status()
        if not self.project_path:
            self._root_paths = self._folders(project)
            if not self.projects.lineEdit().hasFocus():
                self._project_choices()
        with QSignalBlocker(self.files):
            root = self.files.invisibleRootItem()
            for path in old.keys() - self.manifest.keys():
                node = self._nodes.pop(path, None)
                if node:
                    (node.parent() or root).removeChild(node)
            for key in sorted(self._folders_by_path, key=len, reverse=True):
                node = self._folders_by_path[key]
                if not node.childCount():
                    (node.parent() or root).removeChild(node)
                    del self._folders_by_path[key]
            for path in sorted(self.manifest.keys() - old.keys()):
                parent, prefix = root, ''
                parts = path.split('/')
                for part in parts[:-1]:
                    prefix = _full(prefix, part)
                    if prefix not in self._folders_by_path:
                        folder = self._folders_by_path[prefix] = QTreeWidgetItem(parent, [part])
                        folder.setIcon(0, self._folder_icon)
                        folder.setExpanded(parent is root)
                    parent = self._folders_by_path[prefix]
                node = self._nodes[path] = QTreeWidgetItem(parent, [parts[-1]])
                node.setIcon(0, file_icon(self, path))
                node.setToolTip(0, path)
                node.setData(0, _DATA, path)
            if old.keys() != self.manifest.keys():
                self.files.sortItems(0, Qt.SortOrder.AscendingOrder)
                self._entry_choices()
        self._paint_markers()
        self._sync_tree()
        self._check_conflict()
        self._show_run(self.run)

    def _paint_markers(self):
        marks = dict(self._markers)
        marks.update({path:'Held' for path in self._holds})
        folders = {}
        for path, label in marks.items():
            for parent in PurePosixPath(path).parents:
                folders[str(parent)] = label
        for nodes, values, key in ((self._nodes, marks, '_marked_files'),
                                   (self._folders_by_path, folders, '_marked_folders')):
            # Only previously or currently active paths can need repainting.
            previous = getattr(self, key, set())
            setattr(self, key, set(values))
            for path in previous | values.keys():
                item = nodes.get(path)
                if item is None:
                    continue
                label = values.get(path, '')
                if label == item.text(1):
                    continue
                item.setText(1, label)
                item.setForeground(1, QBrush(QColor(_COLORS.get(label, '#adc1d5'))))
                item.setToolTip(1, label)

    def _toggle_hold(self, checked):
        from .code_activity import hold_file
        if self.file_path is None:
            return
        if checked:
            self._pin()
            try:
                acquired = hold_file(getattr(self.client, 'session_id', ''), _full(self.project_path, self.file_path), self._owner)
            except ValueError:
                acquired = False
            if acquired:
                self._holds.add(self.file_path)
                self.status.setText('Reserved for your edits · ' + self.file_path)
            else:
                self.status.setText('Cannot reserve this file while a writer is active or the session is unavailable.')
        else:
            self._release(self.file_path)
            self.status.setText('Released · ' + self.file_path)
        self._sync_file_label()
        self._paint_markers()

    def _release(self, path):
        if path in self._holds:
            from .code_activity import release_file
            release_file(self.client.session_id, _full(self.project_path, path), self._owner)
            self._holds.remove(path)
            self._paint_markers()

    def _release_all(self):
        for path in list(self._holds):
            self._release(path)
        self._sync_file_label()
        self._cancel_search()
        self._watch.stop()
        self._pending_file = self._pending_run = None
        self._hide_draft()

    def _collaborate(self, mode):
        if mode == 'changes':
            self._pin()
            self._update_changes()
            self._show_output(self.changes)
            return
        if not self.file_path or self.dirty or self.conflict.isVisible():
            self.status.setText('Save or reload the file before sharing a selection.')
            return
        selection = self.editor.selection_info()
        if not selection['text']:
            return
        self._pin()
        label = {'review':'Review the selected lines.', 'edit':'Change the selected lines.',
                 'explain':'Explain the selected lines.'}[mode]
        path = '/work/' + _full(self.project_path, self.file_path)
        prompt = f"{path} · lines {selection['start_line']}–{selection['end_line']}"
        digest = self.file_sha
        if self.manifest.get(self.file_path, {}).get('sha256') != digest:
            self.status.setText('The file changed. Reload before asking about this selection.')
            return
        # Pass only the saved pointer. The operator reviews and sends in Prompt.
        self._open_prompt(draft=f'{label}\nSource: {prompt} (saved version {digest[:12]}). '
                                'Read the current source before editing.')
