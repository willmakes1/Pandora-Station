"""Read-only capability browser; explicit editing stays in the existing editor."""
from __future__ import annotations

from html import escape
import json
import threading

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QFontDatabase
from PyQt6.QtWidgets import (QDialog, QHBoxLayout, QLabel, QLineEdit, QPlainTextEdit,
                             QPushButton, QSplitter, QTabWidget, QTextBrowser,
                             QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget)

_OPEN_DIALOGS = set()


def capability_catalog(settings, idle_policy):
    from .conversation_tools import conversation_action_names
    from .reflection import allowed_actions
    from .tool_manual import tool_manual
    from .creative_workflows import workflow_catalog
    from .operation_routes import OPERATION_PURPOSES, operation_schema
    actions = conversation_action_names(settings) if settings.get('conversation_tools_enabled', True) else []
    return {'tools': tool_manual(actions, foreground=True), 'idle_actions': allowed_actions(idle_policy),
            'workflows': workflow_catalog(),
            'operations': [{'id': name, 'name': name.replace('_', ' ').capitalize(), 'description': description,
                            'schema': operation_schema(name), 'enabled': 'mini_task' in actions}
                           for name, description in sorted(OPERATION_PURPOSES.items())],
            'idle_enabled': bool(settings.get('reflection_enabled', False))}


def _json(value):
    return json.dumps(value, ensure_ascii=False, indent=2, default=str)


def _section(title, text, *, code=False):
    value = escape(str(text))
    return '<h3>' + escape(title) + '</h3>' + ('<pre>' + value + '</pre>' if code else '<p>' + value.replace('\n', '<br>') + '</p>')


class ToolsSkillsDialog(QDialog):
    completed = pyqtSignal(int, str, object, str)

    def __init__(self, memory, parent=None, *, catalog_provider, on_edit=None):
        super().__init__(parent)
        self.memory, self.catalog_provider, self.on_edit = memory, catalog_provider, on_edit
        self.catalog = {}
        self.rows = []
        self._catalog_ticket = self._detail_ticket = 0
        self._closing = False
        self.setWindowTitle('Tools & skills')
        self.resize(1080, 720)
        self.setStyleSheet('''QDialog { background:#10131A; color:#E0E7F5; }
            QLabel { color:#CFD8EA; }
            QLineEdit, QPushButton { background:#1B2433; color:#E0E7F5; border:1px solid #39465C; border-radius:4px; padding:7px; }
            QPushButton:hover { background:#2A3B55; }
            QTreeWidget, QTextBrowser, QPlainTextEdit { background:#111722; color:#E0E7F5; border:1px solid #313C51; selection-background-color:#465FA1; padding:8px; }
            QHeaderView::section { background:#202B3B; color:#CFD8EA; border:0; padding:5px; }
            QTabWidget::pane { border:1px solid #313C51; background:#111722; }
            QTabBar::tab { background:#1B2230; color:#AEBBD0; padding:8px 14px; }
            QTabBar::tab:selected { background:#2E395C; color:#E3E8FF; }
            QSplitter::handle { background:#252D3C; }''')
        layout = QVBoxLayout(self)
        bar = QHBoxLayout()
        self.search = QLineEdit()
        self.search.setPlaceholderText('Find a tool, skill or workflow')
        self.search.setClearButtonEnabled(True)
        self.search.setAccessibleName('Filter tools and skills')
        self.search.setToolTip('Filter the visible catalog by name, identifier or description. Select a result to inspect its use and inputs.')
        bar.addWidget(self.search, 1)
        self.refresh_button = QPushButton('Refresh')
        self.refresh_button.setToolTip('Reload available tools, workflows and saved skills with their current permissions. No tool is executed.')
        bar.addWidget(self.refresh_button)
        self.edit_button = QPushButton('Advanced editor…')
        self.edit_button.setToolTip('Open the existing versioned skill editor for explicit New, Save, Run and Enable/Disable actions.')
        self.edit_button.setEnabled(callable(on_edit))
        bar.addWidget(self.edit_button)
        layout.addLayout(bar)
        split = QSplitter()
        self.list = QTreeWidget()
        self.list.setHeaderHidden(True)
        self.list.setMinimumWidth(250)
        self.list.setAccessibleName('Tools and saved skills')
        self.list.setToolTip('Select a tool, workflow or saved skill to inspect its capabilities and availability. Browsing does not enable or run it.')
        split.addWidget(self.list)
        detail = QWidget()
        detail_layout = QVBoxLayout(detail)
        detail_layout.setContentsMargins(8, 0, 0, 0)
        self.title = QLabel('Select a tool or skill')
        self.title.setStyleSheet('font-size:19px; font-weight:600;')
        self.title.setTextFormat(Qt.TextFormat.PlainText)
        self.title.setWordWrap(True)
        self.title.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        detail_layout.addWidget(self.title)
        self.subtitle = QLabel('')
        self.subtitle.setTextFormat(Qt.TextFormat.PlainText)
        self.subtitle.setWordWrap(True)
        self.subtitle.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        detail_layout.addWidget(self.subtitle)
        self.tabs = QTabWidget()
        self.overview = QTextBrowser()
        self.overview.setOpenLinks(False)
        self.overview.setOpenExternalLinks(False)
        self.overview.document().setDefaultStyleSheet('h3 { color:#F0738C; margin-top:18px; } p { line-height:140%; } pre { white-space:pre-wrap; }')
        self.source = QPlainTextEdit()
        self.raw = QPlainTextEdit()
        self.overview.setToolTip('Read the selected capability’s purpose, availability and saved evidence. Browsing does not execute it.')
        self.source.setToolTip('Read the declared inputs, saved source or workflow execution guide. Use Advanced editor to change a saved skill.')
        self.raw.setToolTip('Inspect the complete catalog or saved record as structured data. This view is read-only.')
        for view in (self.overview, self.source, self.raw):
            view.setReadOnly(True)
            view.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        for view in (self.source, self.raw):
            view.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        self.tabs.addTab(self.overview, 'Overview')
        self.tabs.addTab(self.source, 'Inputs & source')
        self.tabs.addTab(self.raw, 'Raw data')
        self.tabs.setTabToolTip(0, 'Readable description, availability and saved checks for the selected capability.')
        self.tabs.setTabToolTip(1, 'Declared input schema and available saved source; read-only.')
        self.tabs.setTabToolTip(2, 'Complete catalog record for diagnosis; read-only.')
        self.tabs.tabBar().setToolTipDuration(15000)
        detail_layout.addWidget(self.tabs, 1)
        split.addWidget(detail)
        split.setStretchFactor(1, 1)
        split.setSizes([310, 730])
        layout.addWidget(split, 1)
        self.status = QLabel('')
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.search.textChanged.connect(self._filter)
        self.list.currentItemChanged.connect(self._selected)
        self.refresh_button.clicked.connect(self.refresh)
        self.edit_button.clicked.connect(self._edit)
        self.completed.connect(self._loaded)
        for widget in self.findChildren(QWidget):
            if widget.toolTip():
                widget.setToolTipDuration(15000)
        self.refresh()

    def _edit(self):
        if callable(self.on_edit):
            self.on_edit()

    def _background(self, ticket, kind, work):
        def run():
            try:
                value, error = work(), ''
            except Exception as exc:
                value, error = None, str(exc)
            if not self._closing:
                try:
                    self.completed.emit(ticket, kind, value, error)
                except RuntimeError:
                    pass  # The dialog was closed while the graph read finished.
        threading.Thread(target=run, name='Pandora capability browser', daemon=True).start()

    def refresh(self):
        self._catalog_ticket += 1
        self._detail_ticket += 1
        try:
            self.catalog = self.catalog_provider()
        except (ValueError, RuntimeError, OSError) as exc:
            self.status.setText('Capabilities unavailable: ' + str(exc))
            return
        self._populate(self.rows)
        self.status.setText('Reading saved skills…')
        self.refresh_button.setEnabled(False)
        self._background(self._catalog_ticket, 'catalog', lambda: self.memory.list_skills(include_disabled=True, limit=200))

    def _key(self):
        item = self.list.currentItem()
        return item.data(0, Qt.ItemDataRole.UserRole) if item else None

    def _populate(self, skills):
        selected = self._key()
        self.list.blockSignals(True)
        self.list.clear()
        chosen = None
        guides = self.catalog.get('workflows', [])
        for kind, label, rows in (('tool', 'Built-in tools', self.catalog.get('tools', [])),
                                  ('skill', 'Saved skills', skills),
                                  ('operation', 'Workspace operations', self.catalog.get('operations', [])),
                                  ('workflow', 'Creative workflows', [g for g in guides if g.get('category') != 'cv']),
                                  ('workflow', 'OpenCV', [g for g in guides if g.get('category') == 'cv'])):
            if kind in {'operation', 'workflow'} and not rows:
                continue
            group = QTreeWidgetItem([f'{label} · {len(rows)}'])
            group.setFlags(group.flags() & ~Qt.ItemFlag.ItemIsSelectable)
            self.list.addTopLevelItem(group)
            group.setExpanded(label != 'OpenCV')
            for row in rows:
                key = (kind, row['id'])
                name = row['id'].replace('_', ' ').capitalize() if kind == 'tool' else row['name']
                suffix = (f" · v{row['revision']}" + ('' if row['enabled'] else ' · disabled')) if kind == 'skill' else ''
                item = QTreeWidgetItem([name + suffix])
                item.setData(0, Qt.ItemDataRole.UserRole, key)
                item.setData(0, Qt.ItemDataRole.UserRole + 1, row)
                item.setToolTip(0, row['id'] + '\n' + row.get('description', row.get('use_when', '')))
                group.addChild(item)
                if key == selected:
                    chosen = item
        self.list.blockSignals(False)
        self._filter()
        if chosen is None:
            chosen = next((self.list.topLevelItem(i).child(j) for i in range(self.list.topLevelItemCount())
                           for j in range(self.list.topLevelItem(i).childCount())
                           if not self.list.topLevelItem(i).child(j).isHidden()), None)
        if chosen is not None:
            self.list.setCurrentItem(chosen)

    def _filter(self):
        text = self.search.text().casefold().strip()
        if text.startswith(('cv2 ', 'opencv ')):
            text = text.split(' ', 1)[1].strip()
        for i in range(self.list.topLevelItemCount()):
            group = self.list.topLevelItem(i)
            visible = False
            for j in range(group.childCount()):
                child = group.child(j)
                show = text in (group.text(0) + ' ' + child.text(0) + ' ' + child.toolTip(0)).casefold()
                child.setHidden(not show)
                visible |= show
            group.setHidden(not visible)
            if visible and text:
                group.setExpanded(True)

    def _selected(self, item, _previous=None):
        if item is None or not item.data(0, Qt.ItemDataRole.UserRole):
            return
        kind, identifier = item.data(0, Qt.ItemDataRole.UserRole)
        row = item.data(0, Qt.ItemDataRole.UserRole + 1)
        self._detail_ticket += 1
        self.tabs.setCurrentIndex(0)
        if kind == 'tool':
            self._tool(row)
            return
        if kind == 'workflow':
            from .creative_workflows import workflow_record
            record = workflow_record(identifier)
            self.title.setText(record['name'])
            self.subtitle.setText(identifier + ' · Authored workflow guide · Available on demand')
            self.overview.setHtml(_section('Purpose', record['description'])
                + _section('Workflow', '\n'.join(f'{i+1}. {step}' for i, step in enumerate(record['steps'])))
                + _section('Acceptance checks', '\n'.join(record['acceptance_checks']))
                + _section('Common failures', '\n'.join(record['common_failures']))
                + _section('Evidence', record['verification']))
            self.source.setPlainText(record['execution'] + '\n\n' + record.get('example_source', 'Use the workflow to author task-specific source; no canned implementation is installed.'))
            self.raw.setPlainText(_json(record))
            return
        if kind == 'operation':
            self.title.setText(row['name'])
            self.subtitle.setText('mini_task · ' + identifier + ' · ' + ('Chat allowed' if row['enabled'] else 'Chat disabled'))
            self.overview.setHtml(_section('Purpose', row['description'])
                + _section('Execution', 'An operation of the existing workspace tool. Runtime availability and permissions are checked on every call; this is not another model or a learned skill.')
                + _section('Verification', 'Inspect actual receipts and saved files. A successful write/run does not establish that the deliverable meets its goal.'))
            self.source.setPlainText(_json(row['schema']))
            self.raw.setPlainText(_json(row))
            return
        self.title.setText(row['name'])
        self.subtitle.setText(f"{identifier} · v{row['revision']}")
        self.overview.setPlainText('Reading saved definition and test evidence…')
        self.source.clear()
        self.raw.clear()
        def read():
            from .skill_inspection import saved_skill_tests
            definition = self.memory.get_skill(identifier)
            if definition is None:
                raise ValueError('This skill no longer exists. Refresh the list.')
            try:
                evidence = saved_skill_tests(self.memory, definition)
            except (ValueError, RuntimeError, OSError) as exc:
                evidence = {'test_status': 'unavailable', 'error': str(exc)}
            return {'definition': definition, 'tests': evidence,
                    'history': self.memory.skill_history(identifier, limit=20)}
        self._background(self._detail_ticket, 'detail', read)

    def _loaded(self, ticket, kind, value, error):
        if self._closing or ticket != (self._catalog_ticket if kind == 'catalog' else self._detail_ticket):
            return
        if kind == 'catalog':
            self.refresh_button.setEnabled(True)
            if error:
                self.status.setText('Saved skills unavailable: ' + error + ' · Built-in tools remain available.')
                return
            self.rows = value
            self._populate(value)
            self.status.setText(f"{len(self.catalog.get('tools', []))} built-in tools · {len(value)} saved skills"
                                + (f" · {len(self.catalog['operations'])} workspace operations" if self.catalog.get('operations') else '')
                                + (f" · {len(self.catalog['workflows'])} workflow guides" if self.catalog.get('workflows') else '')
                                + (' · Showing the latest 200 skills' if len(value) == 200 else ''))
        elif error:
            self.overview.setPlainText('Unable to read this skill: ' + error)
        else:
            self._skill(value)

    def _tool(self, row):
        self.title.setText(row['id'].replace('_', ' ').capitalize())
        idle = row['id'] in self.catalog.get('idle_actions', [])
        idle_state = ('allowed' if idle else 'disabled') + ('' if self.catalog.get('idle_enabled') else ' (loop off)')
        self.subtitle.setText(f"{row['id']} · Chat {'allowed' if row['enabled'] else 'disabled'} · Idle {idle_state}")
        fields = ', '.join(row.get('example', {}).get('parameters', {}))
        inputs = ('Example fields: ' + fields + '. ' if fields else '') + 'Open Inputs & source for the full parameter contract and an illustrative call.'
        self.overview.setHtml(_section('Purpose', row['use_when'])
                              + _section('Inputs', inputs)
                              + _section('Check the result', row['verification'])
                              + _section('Availability', 'Allowed by current settings does not guarantee a model, VM or service is ready. Each call checks its actual dependencies and permissions.'))
        from .capability_registry import parameter_schema
        self.source.setPlainText(_json(parameter_schema(row['id'])) + '\n\n' + row['parameters'] + '\n\nExample (illustrative IDs only)\n' + _json(row['example']))
        self.raw.setPlainText(_json(row | {'idle_allowed': idle, 'idle_loop_enabled': self.catalog.get('idle_enabled', False)}))

    def _skill(self, value):
        row, tests = value['definition'], value['tests']
        enabled = row.get('current_enabled', row['enabled'])
        self.title.setText(row['name'])
        self.subtitle.setText(f"{row['id']} · v{row['revision']} · {'Enabled' if enabled else 'Disabled'} · "
                              + ('JavaScript' if 'code' in row else 'Workflow'))
        test = tests.get('saved_test') or {}
        checks = 'No matching saved test was found in the recent search window. This is not proof that the skill has never been tested.'
        if tests.get('error'):
            checks = 'Saved test evidence unavailable: ' + tests['error']
        elif test:
            checks = f"Saved evidence: {tests.get('test_status', 'unknown')}. "
            if 'tests_total' in test and 'tests_passed' in test:
                checks += f"{test['tests_passed']} of {test['tests_total']} comparisons passed. "
            checks += ('Matches this saved source.' if test.get('matches_read_source') else 'Does not establish verification of this source.')
        checks += ' Browsing does not execute tests.'
        history = value.get('history', [])
        revisions = '\n'.join(f"v{x['revision']} · {x.get('source', 'unknown source')} · {x.get('created_at', '')[:19]}" for x in history)
        self.overview.setHtml(_section('Purpose', row.get('description') or 'No saved description.')
                              + _section('Inputs & behavior', 'See the saved description and source for its input contract. No additional arguments are inferred by this browser.')
                              + _section('Saved checks', checks)
                              + _section('Provenance', row.get('provenance', row.get('source', 'Unavailable')))
                              + _section('Recent versions', revisions or 'No revision history returned.'))
        self.source.setPlainText(row['code'] if 'code' in row else _json(row.get('steps', [])))
        self.raw.setPlainText(_json(value))

    def closeEvent(self, event):
        self._closing = True
        self._catalog_ticket += 1
        self._detail_ticket += 1
        super().closeEvent(event)


def show_tools_skills(memory, parent=None, *, catalog_provider, on_edit=None):
    dialog = ToolsSkillsDialog(memory, parent, catalog_provider=catalog_provider, on_edit=on_edit)
    dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
    _OPEN_DIALOGS.add(dialog)
    dialog.finished.connect(lambda _: _OPEN_DIALOGS.discard(dialog))
    dialog.open()
    return dialog
