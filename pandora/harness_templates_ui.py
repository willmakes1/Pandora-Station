"""Searchable prompt/schema editor with guarded drafts and versioned overrides."""
from copy import deepcopy
import difflib
import json
import re
from threading import Thread

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import (QDialog, QVBoxLayout, QHBoxLayout, QSplitter, QListWidget,
    QListWidgetItem, QLineEdit, QComboBox, QLabel, QPlainTextEdit, QPushButton,
    QTabWidget, QTreeWidget, QTreeWidgetItem, QWidget,
    QMessageBox, QStyledItemDelegate)

ROLE = Qt.ItemDataRole.UserRole
KINDS = {'prompt': 'Prompts', 'schema': 'Schemas', 'dynamic': 'Generated context'}
COLORS = {'prompt': '#B299F0', 'schema': '#65C8CC', 'dynamic': '#9CB0BF'}


def _text(value):
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, indent=2)


def _name(value):
    words = re.sub(r'[_:.]+', ' ', value).strip()
    return words.capitalize() if words.isupper() or words.islower() else words


def _area(row):
    return _name(row['id'].split(':', 1)[0])


class _ValueDelegate(QStyledItemDelegate):
    """Qt item flags apply to a row; restrict actual editors to the value column."""

    def createEditor(self, parent, option, index):
        if index.column() != 1:
            return None
        if index.siblingAtColumn(2).data() == 'boolean':
            editor = QComboBox(parent)
            editor.addItems(['false', 'true'])
            return editor
        return super().createEditor(parent, option, index)

    def setEditorData(self, editor, index):
        if isinstance(editor, QComboBox):
            editor.setCurrentText(index.data())
        else:
            super().setEditorData(editor, index)

    def setModelData(self, editor, model, index):
        if isinstance(editor, QComboBox):
            model.setData(index, editor.currentText(), Qt.ItemDataRole.EditRole)
        else:
            super().setModelData(editor, model, index)


class SchemaTree(QTreeWidget):
    changed = pyqtSignal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setHeaderLabels(['Field', 'Value — double-click to edit', 'Type'])
        self.setColumnWidth(0, 230)
        self.setColumnWidth(1, 280)
        self.setItemDelegate(_ValueDelegate(self))
        self.value = {}
        self.editable = False
        self.itemChanged.connect(self._changed)

    def set_value(self, value, editable=True):
        self.blockSignals(True)
        self.clear()
        self.value = deepcopy(value)
        self.editable = editable

        def add(parent, key, val, path):
            kind = 'object' if isinstance(val, dict) else 'array' if isinstance(val, list) else 'boolean' if type(val) is bool else 'null' if val is None else 'number' if isinstance(val, (float, int)) else 'string'
            item = QTreeWidgetItem(parent, [str(key), '' if kind in {'object', 'array'} else json.dumps(val, ensure_ascii=False), kind])
            item.setData(0, ROLE, path)
            item.setToolTip(0, '/' + '/'.join(str(v) for v in path))
            if kind in {'object', 'array'}:
                for child, data in val.items() if kind == 'object' else enumerate(val):
                    add(item, child, data, path + [child])
            elif editable:
                item.setFlags(item.flags() | Qt.ItemFlag.ItemIsEditable)

        for key, val in value.items():
            add(self, key, val, [key])
        self.expandToDepth(1)
        self.blockSignals(False)

    def _changed(self, item, column):
        if not self.editable:
            return
        path = item.data(0, ROLE)
        if column != 1:
            self.set_value(self.value, self.editable)
            return
        try:
            kind, raw = item.text(2), item.text(1)
            value = raw if kind == 'string' and not raw.startswith('"') else json.loads(raw)
            if kind == 'string' and not isinstance(value, str):
                raise ValueError('Expected text')
            if kind == 'boolean' and type(value) is not bool:
                raise ValueError('Expected true or false')
            if kind == 'number' and type(value) not in (int, float):
                raise ValueError('Expected a number')
            if kind == 'null' and value is not None:
                raise ValueError('Expected null')
            target = self.value
            for part in path[:-1]:
                target = target[part]
            target[path[-1]] = value
            self.changed.emit(deepcopy(self.value))
        except (ValueError, TypeError, KeyError):
            self.set_value(self.value, self.editable)


class TemplateLibraryDialog(QDialog):
    finished_read = pyqtSignal(int, object, str)

    def __init__(self, parent=None, stage='', embedded=False):
        super().__init__(parent)
        self.embedded = embedded
        if embedded:
            self.setWindowFlags(Qt.WindowType.Widget)
        self.setWindowTitle('Prompts & schemas')
        if not embedded:
            self.resize(1220, 800)
            self.setMinimumSize(780, 500)
        self.rows, self.row = [], None
        self._ticket, self._callbacks = 0, {}
        self._busy = self._loading = self._closed = False
        self._baseline_text = ''
        self._read_generation = self._edit_generation = 0
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 6, 8, 6) if embedded else layout.setContentsMargins(12, 10, 12, 10)
        if embedded:
            layout.setSpacing(5)
        if not embedded:
            heading = QLabel('Prompts & schemas')
            heading.setObjectName('heading')
            layout.addWidget(heading)
        subtitle = QLabel('Changes apply to future requests.')
        subtitle.setToolTip('Edit eligible prompts and response schemas here. Saving creates a versioned override for future requests. Running trials keep their frozen template snapshot.')
        subtitle.setWordWrap(True)
        subtitle.setObjectName('muted')
        layout.addWidget(subtitle)
        toolbar = QHBoxLayout()
        self.search = QLineEdit()
        self.search.setPlaceholderText('Find a prompt or schema…')
        self.search.setClearButtonEnabled(True)
        self.search.setToolTip('Filter loaded definitions by name, area or source file. Filtering does not replace the current draft.')
        self.kind = QComboBox()
        self.kind.addItems(['All categories', 'Prompts', 'Schemas', 'Generated context'])
        self.kind.setToolTip('Filter the library by definition type. Generated context is available for inspection; editability follows each definition’s contract.')
        toolbar.addWidget(self.search, 1)
        toolbar.addWidget(self.kind)
        self.reload = QPushButton('Refresh')
        self.reload.setToolTip('Reload the installed template library. Unsaved edits are protected by the existing draft confirmation.')
        self.reload.clicked.connect(self.refresh)
        toolbar.addWidget(self.reload)
        self.library_toggle = QPushButton('Library'); self.library_toggle.setCheckable(True)
        self.library_toggle.setChecked(True)
        self.library_toggle.setToolTip('Give the prompt or schema editor the full width. Show the library again to choose another definition.')
        toolbar.addWidget(self.library_toggle)
        layout.addLayout(toolbar)
        split = self.splitter = QSplitter(Qt.Orientation.Horizontal)
        split.setChildrenCollapsible(False); split.setHandleWidth(8)
        left = QWidget()
        navigation = QVBoxLayout(left)
        navigation.setContentsMargins(0, 0, 8, 0)
        self.count = QLabel('Loading library…')
        self.count.setObjectName('muted')
        self.count.setWordWrap(True)
        navigation.addWidget(self.count)
        self.list = QListWidget()
        self.list.setToolTip('Select a prompt or schema to inspect its current value, source and editable fields. Unsaved edits are checked before changing definitions.')
        self.list.setMinimumWidth(180 if embedded else 210)
        self.list.currentItemChanged.connect(self._select)
        navigation.addWidget(self.list, 1)
        split.addWidget(left)
        self.library_toggle.toggled.connect(left.setVisible)
        right = QWidget()
        side = QVBoxLayout(right)
        side.setContentsMargins(8, 0, 0, 0)
        self.title = QLabel('Select a prompt or schema')
        self.title.setObjectName('templateTitle')
        self.title.setWordWrap(True)
        side.addWidget(self.title)
        self.state = QLabel()
        side.addWidget(self.state)
        self.source = QLabel()
        self.source.setObjectName('muted')
        self.source.setWordWrap(True)
        self.source.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        side.addWidget(self.source)
        self.source.setVisible(not embedded)
        self.tabs = QTabWidget()
        self.tabs.setMinimumHeight(200)
        self.editor = QPlainTextEdit()
        font = self.editor.font(); font.setPointSize(max(10, font.pointSize())); self.editor.setFont(font)
        self.editor.setPlaceholderText('Select a definition from the library.')
        self.tree, self.diff = SchemaTree(), QPlainTextEdit()
        self.diff.setReadOnly(True)
        self.tabs.addTab(self.editor, 'Prompt text')
        self.tabs.addTab(self.tree, 'Field editor')
        self.tabs.addTab(self.diff, 'Changes')
        self.tabs.setTabToolTip(0, 'Full prompt text or JSON source for the selected definition. Read-only definitions remain protected.')
        self.tabs.setTabToolTip(1, 'Edit supported schema field values. Required execution constraints are still validated when saved.')
        self.tabs.setTabToolTip(2, 'Compare the current draft with the installed default.')
        self.tree.setToolTip('Structured schema fields. Edit supported values; hover over a row for its JSON path. Existing validation remains in effect.')
        self.diff.setToolTip('Read-only difference between the current draft and installed default.')
        self.tabs.setTabVisible(1, False)
        history_panel = QWidget()
        history_layout = QVBoxLayout(history_panel)
        self.history_list, self.history_detail = QListWidget(), QPlainTextEdit()
        self.history_detail.setReadOnly(True)
        self.history_list.setToolTip('Saved revisions of this definition. Select a revision to inspect its details before loading it as a draft.')
        self.history_detail.setToolTip('Read-only details of the selected saved revision.')
        self.history_list.currentItemChanged.connect(self._history_selected)
        history_splitter = QSplitter(Qt.Orientation.Vertical); history_splitter.setHandleWidth(8)
        self.history_list.setMinimumHeight(50); self.history_detail.setMinimumHeight(80)
        history_splitter.addWidget(self.history_list); history_splitter.addWidget(self.history_detail)
        history_splitter.setSizes([90, 190]); history_layout.addWidget(history_splitter, 1)
        self.history_load = QPushButton('Use revision')
        self.history_load.setToolTip('Load the selected saved revision into the editor as a draft. Save it separately to apply it.')
        self.history_load.clicked.connect(self._use_history)
        history_layout.addWidget(self.history_load)
        self.tabs.addTab(history_panel, 'History')
        self.tabs.setTabToolTip(3, 'Inspect saved revisions and optionally use one as a draft.')
        self.tabs.setTabVisible(3, False)
        side.addWidget(self.tabs, 1)
        self.note = QLabel()
        self.note.setWordWrap(True)
        self.note.setObjectName('muted')
        side.addWidget(self.note)
        self.note.setVisible(not embedded)
        actions = QHBoxLayout()
        self.save = QPushButton('Save')
        self.save.setToolTip('Validate and save a versioned override for future requests. Conflicts and incompatible schema edits are reported; running trials keep their snapshots.')
        self.save.setObjectName('primary')
        self.save.clicked.connect(self.save_revision)
        self.discard = QPushButton('Discard')
        self.discard.setToolTip('Review the unsaved-draft confirmation and discard the current edits if you choose. Saved versions remain available.')
        self.discard.clicked.connect(lambda: self._guard_draft(lambda: None))
        self.reset = QPushButton('Restore default')
        self.reset.setToolTip('Restore the installed default through the existing confirmation and revision checks. This does not rewrite running trial snapshots.')
        self.reset.clicked.connect(self.restore)
        self.history = QPushButton('History')
        self.history.setToolTip('Open saved revision history for the selected definition.')
        self.history.clicked.connect(self.show_history)
        for button in (self.save, self.discard, self.reset, self.history):
            actions.addWidget(button)
        actions.addStretch()
        if not embedded:
            close = QPushButton('Close')
            close.clicked.connect(self.accept)
            actions.addWidget(close)
        side.addLayout(actions)
        split.addWidget(right)
        split.setStretchFactor(0, 0); split.setStretchFactor(1, 1)
        split.setToolTip('Drag the divider to resize the library and editor. Toggle Library for full-width editing.')
        split.setSizes([230 if embedded else 300, 900])
        layout.addWidget(split, 1)
        for view in (self.list, self.editor, self.tree, self.diff, self.history_list, self.history_detail):
            view.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
            view.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
            if isinstance(view, QPlainTextEdit):
                view.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.status = QLabel('Reading installed templates…')
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.search.textChanged.connect(self.filter)
        self.kind.currentIndexChanged.connect(self.filter)
        self.editor.textChanged.connect(self.preview)
        self.tree.changed.connect(self._tree_changed)
        self.tabs.currentChanged.connect(self._tab_changed)
        self.finished_read.connect(self._done, Qt.ConnectionType.QueuedConnection)
        self.setStyleSheet('QDialog{background:#101820;color:#dae6ef;} QLabel{color:#dae6ef;} '
            'QLabel#heading{font-size:21px;font-weight:600;} QLabel#templateTitle{font-size:17px;font-weight:600;} '
            'QLabel#muted{color:#9cb0bf;} '
            'QListWidget,QTreeWidget,QPlainTextEdit,QLineEdit,QComboBox{background:#17232d;color:#e0eaf1;border:1px solid #344652;border-radius:5px;selection-background-color:#2c5562;selection-color:#fff;} '
            'QLineEdit,QComboBox{padding:6px;} QListWidget::item{padding:8px;border-bottom:1px solid #243540;} '
            'QListWidget::item:selected{background:#294d59;border-left:3px solid #68c6ba;} '
            'QTabWidget::pane{background:#17232d;border:1px solid #344652;} '
            'QTabBar::tab{background:#17232d;color:#aebfca;padding:8px 11px;} '
            'QTabBar::tab:selected{background:#29434e;color:#f1f7fa;} '
            'QHeaderView::section{background:#233641;color:#b9cbd6;padding:7px;border:0;} '
            'QPushButton{background:#243945;color:#edf3fa;border:1px solid #405966;padding:7px 9px;border-radius:5px;} '
            'QPushButton:hover{background:#304c59;} QPushButton#primary{background:#2b665f;border-color:#57978b;} '
            'QPushButton:disabled{background:#1c2a33;color:#758895;border-color:#2d3d47;}')
        self.open_stage(stage)
        self._sync_controls()
        self.refresh()

    @property
    def dirty(self):
        return bool(self.row and self.row.get('editable') and self.editor.toPlainText() != self._baseline_text)

    def open_stage(self, stage=''):
        """Focus the library search without replacing an open draft."""
        self.kind.setCurrentIndex(0)
        self.search.setText({'assessment': 'reflection', 'visual': 'visual', 'tools': 'schema', 'conversation': 'conversation'}.get(stage, stage))

    def confirm_close(self, on_success):
        """Host close guard; Save invokes the continuation after a successful write."""
        self._guard_draft(on_success)

    def _work(self, work, callback):
        self._ticket += 1
        ticket = self._ticket
        self._callbacks[ticket] = callback

        def run():
            result, error = None, ''
            try:
                result = work()
            except Exception as exc:
                error = str(exc)
            try:
                self.finished_read.emit(ticket, result, error)
            except RuntimeError:
                pass
        Thread(target=run, name='Pandora template library', daemon=True).start()

    def _done(self, ticket, value, error):
        callback = self._callbacks.pop(ticket, None)
        if callback and not self._closed:
            try:
                callback(value, error)
            except Exception as exc:
                self.status.setText('Could not display the result: ' + str(exc))

    def _guard_draft(self, action):
        if self._busy:
            self.status.setText('Wait for the current save to finish.')
            return
        if not self.dirty:
            action()
            return
        answer = QMessageBox.warning(self, 'Unsaved changes',
            f'Save changes to “{_name(self.row["title"])}” before continuing?',
            QMessageBox.StandardButton.Save | QMessageBox.StandardButton.Discard | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel)
        if answer == QMessageBox.StandardButton.Save:
            self.save_revision(on_success=action)
        elif answer == QMessageBox.StandardButton.Discard:
            self._show_row(self.row)
            action()

    def accept(self):
        self._guard_draft(lambda: self._finish(QDialog.DialogCode.Accepted))

    def reject(self):
        self._guard_draft(lambda: self._finish(QDialog.DialogCode.Rejected))

    def _finish(self, result):
        self._closed = True
        self._callbacks.clear()
        super().done(result)

    def closeEvent(self, event):
        event.ignore()
        self.reject()

    def refresh(self):
        self._guard_draft(self._reload)

    def _reload(self):
        from .harness_templates import inventory
        self._read_generation += 1
        generation, edits = self._read_generation, self._edit_generation
        self.status.setText('Refreshing library…')

        def done(value, error):
            if generation != self._read_generation:
                return
            if error:
                self.status.setText('Could not refresh the library: ' + error)
                return
            selected = (self.row or {}).get('id')
            preserve = self.dirty or edits != self._edit_generation
            self.rows = value
            self.list.blockSignals(True)
            self.list.clear()
            for kind in KINDS:
                members = sorted((row for row in value if row['kind'] == kind), key=lambda row: (_area(row), _name(row['title'])))
                if not members:
                    continue
                header = QListWidgetItem(KINDS[kind].upper())
                header.setFlags(Qt.ItemFlag.ItemIsEnabled)
                header.setData(ROLE + 1, kind)
                header.setForeground(QColor(COLORS[kind]))
                font = header.font()
                font.setBold(True)
                header.setFont(font)
                self.list.addItem(header)
                for row in members:
                    item = QListWidgetItem()
                    self._label_item(item, row)
                    self.list.addItem(item)
                    if row['id'] == selected:
                        self.list.setCurrentItem(item)
            self.list.blockSignals(False)
            self.filter()
            item = self.list.currentItem()
            if item and not preserve:
                self._show_row(item.data(ROLE))
            elif not self.row:
                first = next((self.list.item(i) for i in range(self.list.count())
                              if self.list.item(i).data(ROLE) and not self.list.item(i).isHidden()), None)
                if first:
                    self.list.setCurrentItem(first)
            self.status.setText('Library refreshed. Your draft is still open.' if preserve else 'Library ready. Select a definition to inspect or edit it.')
        self._work(inventory, done)

    def _label_item(self, item, row):
        detail = _area(row) + (' · Read-only' if not row.get('editable') else ' · Customized' if row.get('override_revision') else '')
        item.setText(_name(row['title']) + '\n' + detail)
        item.setData(ROLE, deepcopy(row))
        item.setToolTip(row['id'] + '\n' + str(row.get('source', '')))

    def filter(self):
        needle, choice = self.search.text().casefold(), self.kind.currentIndex()
        visible, count = set(), 0
        for i in range(self.list.count()):
            item = self.list.item(i)
            row = item.data(ROLE)
            if not row:
                continue
            kind_ok = choice == 0 or row['kind'] == {1: 'prompt', 2: 'schema', 3: 'dynamic'}.get(choice)
            haystack = ' '.join(str(row.get(k, '')) for k in ('id', 'title', 'source', 'kind')) + ' ' + _area(row)
            hidden = not kind_ok or needle not in haystack.casefold()
            item.setHidden(hidden)
            if not hidden:
                visible.add(row['kind'])
                count += 1
        for i in range(self.list.count()):
            item = self.list.item(i)
            if not item.data(ROLE):
                item.setHidden(item.data(ROLE + 1) not in visible)
        self.count.setText(f'{count} of {len(self.rows)} definitions' if count else 'No matches. Try a name or source file.')
        if self.row and self.list.currentItem() and self.list.currentItem().isHidden():
            self.count.setText(self.count.text() + '\nCurrent editor stays open outside this filter.')

    def _select_id(self, identifier):
        item = next((self.list.item(i) for i in range(self.list.count())
                     if (self.list.item(i).data(ROLE) or {}).get('id') == identifier), None)
        if item:
            self.list.blockSignals(True)
            self.list.setCurrentItem(item)
            self.list.blockSignals(False)
            self._show_row(item.data(ROLE))

    def _select(self, item, previous=None):
        row = item.data(ROLE) if item else None
        if not row:
            if self.row:
                self.list.blockSignals(True)
                self.list.setCurrentItem(previous)
                self.list.blockSignals(False)
            return
        if self.row and self.row['id'] == row['id']:
            return
        if self.row:
            self.list.blockSignals(True)
            self.list.setCurrentItem(previous)
            self.list.blockSignals(False)
        self._guard_draft(lambda: self._select_id(row['id']))

    def _show_row(self, row):
        self._loading = True
        self.row = deepcopy(row)
        editable = bool(row.get('editable'))
        value = row.get('value', row.get('original', ''))
        schema = row['kind'] == 'schema'
        self.title.setText(_name(row['title']))
        self.source.setText('Area: ' + _area(row) + '\nSource (read-only): ' + str(row.get('source', '')))
        self.source.setToolTip(row['id'])
        self.title.setToolTip(self.source.text() + '\n' + row['id'])
        self._baseline_text = _text(value)
        self.editor.setPlainText(self._baseline_text)
        self.tabs.setTabText(0, 'JSON source' if schema else 'Prompt text' if row['kind'] == 'prompt' else 'Generated source')
        self.tabs.setTabVisible(1, schema)
        self.tabs.setTabVisible(2, editable)
        self.tabs.setTabVisible(3, False)
        self.history_list.clear()
        self.history_detail.clear()
        if schema:
            self.tree.set_value(value, editable)
        self.tabs.setCurrentIndex(1 if schema else 0)
        self.note.setText(row.get('reason') or ('Edit the instructions used by future requests.' if row['kind'] == 'prompt' else
            'Edit field values or JSON source. Existing execution constraints must remain compatible.'))
        self.editor.setToolTip(self.note.text())
        self._loading = False
        self.preview()

    def _sync_controls(self):
        row = self.row or {}
        editable = bool(row.get('editable'))
        self.editor.setReadOnly(not editable or self._busy)
        self.tree.setEnabled(not self._busy)
        self.list.setEnabled(not self._busy)
        self.reload.setEnabled(not self._busy)
        self.save.setEnabled(editable and self.dirty and not self._busy)
        self.discard.setEnabled(self.dirty and not self._busy)
        self.reset.setEnabled(editable and bool(row.get('override_revision')) and not self._busy)
        self.history.setEnabled(bool(row) and not self._busy)
        if not row:
            self.state.setText('')
        elif not editable:
            self.state.setText('Read-only · ' + KINDS.get(row.get('kind'), 'Definition'))
        else:
            saved = f'Saved revision {row["override_revision"]}' if row.get('override_revision') else 'Installed default'
            self.state.setText(('Prompt' if row['kind'] == 'prompt' else 'Schema') + ' · Editable override · ' + ('Unsaved changes' if self.dirty else saved))
        self.state.setStyleSheet('color:' + COLORS.get(row.get('kind'), '#9CB0BF') + ';')
        self.setWindowTitle(('● ' if self.dirty else '') + 'Prompts & schemas')

    def _value(self):
        if self.row['kind'] == 'schema':
            value = json.loads(self.editor.toPlainText())
            if not isinstance(value, dict):
                raise ValueError('A schema must be a JSON object.')
            return value
        return self.editor.toPlainText()

    def preview(self):
        if self._loading or not self.row:
            return
        self._edit_generation += 1
        before = _text(self.row.get('original', ''))
        changes = ''.join(difflib.unified_diff(before.splitlines(True), self.editor.toPlainText().splitlines(True),
            fromfile='Installed default', tofile='Current draft'))
        self.diff.setPlainText(changes or 'No changes from the installed default.')
        self._sync_controls()

    def _tree_changed(self, value):
        self.editor.setPlainText(_text(value))

    def _tab_changed(self, index):
        if self._loading or index != 1 or not self.row or self.row['kind'] != 'schema':
            return
        try:
            self.tree.set_value(self._value(), bool(self.row.get('editable')))
        except ValueError as exc:
            self.tabs.setCurrentIndex(0)
            self.status.setText('Fix the JSON before editing fields: ' + str(exc))

    def _replace_saved_row(self, row, submitted):
        self._read_generation += 1  # Ignore inventories started before this committed revision.
        self.rows = [deepcopy(row) if item['id'] == row['id'] else item for item in self.rows]
        for i in range(self.list.count()):
            item = self.list.item(i)
            if (item.data(ROLE) or {}).get('id') == row['id']:
                self._label_item(item, row)
        if self.editor.toPlainText() == submitted:
            self._show_row(row)
        else:
            self.row = deepcopy(row)
            self._baseline_text = _text(row['value'])
            self.preview()

    def save_revision(self, checked=False, *, on_success=None):
        if not self.row or not self.row.get('editable') or self._busy:
            return
        try:
            value = self._value()
        except ValueError as exc:
            self.status.setText('Not saved: ' + _name(self.row['title']) + ' — ' + str(exc))
            return
        from .harness_templates import save_override
        row, submitted = deepcopy(self.row), self.editor.toPlainText()
        self._busy = True
        self._sync_controls()
        self.status.setText('Saving ' + _name(row['title']) + '…')

        def done(result, error):
            self._busy = False
            if error:
                self.status.setText('Not saved: ' + _name(row['title']) + ' — ' + error + ' Your draft is still open.')
                self._sync_controls()
                return
            self._replace_saved_row(result, submitted)
            self.status.setText('Saved revision ' + str(result['override_revision']) + '. Future requests will use this change.')
            if on_success and not self.dirty:
                on_success()
        self._work(lambda: save_override(row['id'], value, row['source_hash'], expected_revision=row.get('override_revision', 0)), done)

    def restore(self):
        if self.row and self.row.get('editable') and self.row.get('override_revision'):
            self._guard_draft(self._restore)

    def _restore(self):
        from .harness_templates import remove_override
        row, submitted = deepcopy(self.row), self.editor.toPlainText()
        self._busy = True
        self._sync_controls()

        def done(result, error):
            self._busy = False
            if error:
                self.status.setText('Not restored: ' + _name(row['title']) + ' — ' + error)
                self._sync_controls()
                return
            self._replace_saved_row(result, submitted)
            self.status.setText('Installed default restored for future requests.')
        self._work(lambda: remove_override(row['id'], row['source_hash'], expected_revision=row.get('override_revision', 0)), done)

    def _load_history_draft(self, identifier, value):
        if not self.row or self.row['id'] != identifier or not self.row.get('editable'):
            return

        def load():
            self.editor.setPlainText(_text(value))
            if isinstance(value, dict):
                self.tree.set_value(value, True)
            self.tabs.setCurrentIndex(1 if self.row['kind'] == 'schema' else 0)
            self.status.setText('Revision loaded as a draft. Save to use it on future requests.')
        self._guard_draft(load)

    def show_history(self):
        if not self.row or self._busy:
            return
        from .harness_templates import versions
        ident, title = self.row['id'], _name(self.row['title'])

        def done(rows, error):
            if not self.row or self.row['id'] != ident:
                return
            if error:
                self.status.setText('Could not read version history: ' + error)
                return
            if not rows:
                self.status.setText('No saved revisions for ' + title + '.')
                return
            self.history_list.clear()
            for row in reversed(rows):
                item = QListWidgetItem(f"Revision {row.get('revision')} · {row.get('saved_at', '')} · {row.get('operation', '')}")
                item.setData(ROLE, row)
                self.history_list.addItem(item)
            self.history_load.setEnabled(bool(self.row.get('editable')))
            self.history_list.setCurrentRow(0)
            self.tabs.setTabVisible(3, True)
            self.tabs.setCurrentIndex(3)
        self._work(lambda: versions(ident), done)

    def _history_selected(self, item, previous=None):
        if item:
            revision = item.data(ROLE)
            value = revision.get('original') if revision.get('operation') == 'reset' else revision.get('value')
            self.history_detail.setPlainText(_text(value))

    def _use_history(self):
        item = self.history_list.currentItem()
        if item and self.row:
            revision = item.data(ROLE)
            value = revision.get('original') if revision.get('operation') == 'reset' else revision.get('value')
            self._load_history_draft(self.row['id'], value)
