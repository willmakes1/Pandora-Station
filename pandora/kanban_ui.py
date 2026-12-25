"""Kanban projection and navigation. No database or inference on the GUI thread."""
from html import escape

from PyQt6.QtCore import Qt, pyqtSignal, pyqtSlot, QMimeData, QTimer, QRect, QSize, QSignalBlocker
from PyQt6.QtGui import QDrag
from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLabel,
    QSplitter, QTabWidget, QTabBar, QListWidget, QListWidgetItem, QAbstractItemView,
    QTextBrowser, QPlainTextEdit, QLineEdit, QDialog, QDialogButtonBox, QFormLayout,
    QComboBox, QSpinBox, QCheckBox, QToolButton, QMenu, QLayout, QScrollArea, QSizePolicy)

ROLE = Qt.ItemDataRole.UserRole
MIME = 'application/x-pandora-work-item'


def origin_label(row, agent_name='Agent'):
    return {'agent': agent_name, 'user': 'User', 'imported': 'Imported',
            'builtin': 'Built-in'}.get(row.get('origin'), 'Unknown origin')


def manager_value(row, *, workflow=False):
    workflow = workflow or row.get('record_type') == 'workflow'
    default = ('agent' if row.get('origin') == 'agent' else 'user') if workflow else 'shared'
    return row.get('managed_by', default)


def provenance_text(row, agent_name='Agent', *, workflow=False):
    manager = {'agent': agent_name, 'user': 'User', 'shared': 'Shared'}.get(manager_value(row, workflow=workflow), 'User')
    return f'{origin_label(row, agent_name)} · managed by {manager}'


class ActionFlow(QLayout):
    """Keep every primary action accessible when the panel gets narrower."""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.items = []
        self.setContentsMargins(0, 0, 0, 0)
        self.setSpacing(7)

    def addItem(self, item): self.items.append(item)
    def count(self): return len(self.items)
    def itemAt(self, index): return self.items[index] if 0 <= index < len(self.items) else None
    def takeAt(self, index): return self.items.pop(index) if 0 <= index < len(self.items) else None
    def expandingDirections(self): return Qt.Orientation(0)
    def hasHeightForWidth(self): return True
    def heightForWidth(self, width): return self._arrange(QRect(0, 0, width, 0), False)
    def sizeHint(self): return self.minimumSize()

    def minimumSize(self):
        size = QSize()
        for item in self.items:
            if item.isEmpty():
                continue
            size = size.expandedTo(item.minimumSize())
        return size

    def setGeometry(self, rect):
        super().setGeometry(rect)
        self._arrange(rect, True)

    def _arrange(self, rect, apply):
        x, y, line_height = rect.x(), rect.y(), 0
        for item in self.items:
            if item.isEmpty():
                continue
            size = item.sizeHint()
            if x > rect.x() and x + size.width() > rect.right() + 1:
                x, y, line_height = rect.x(), y + line_height + self.spacing(), 0
            if apply:
                item.setGeometry(QRect(x, y, size.width(), size.height()))
            x += size.width() + self.spacing()
            line_height = max(line_height, size.height())
        return y + line_height - rect.y()


class RecordList(QListWidget):
    def __init__(self, empty_text, parent=None):
        super().__init__(parent)
        self.empty_text = empty_text
        self.setMinimumWidth(0)
        self.setSpacing(6)
        self.setWordWrap(True)
        self.setMinimumHeight(34)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        self.empty_label = QLabel(empty_text, self.viewport())
        self.empty_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty_label.setWordWrap(True)
        self.empty_label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.empty_label.setStyleSheet('color:#8b9cb4; padding:12px; background:transparent;')

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.empty_label.setGeometry(self.viewport().rect())

    def update_empty(self, filtered=False):
        visible = sum(not self.item(i).isHidden() for i in range(self.count()))
        self.empty_label.setText('No matching records' if filtered and self.count() else self.empty_text)
        self.empty_label.setVisible(not visible)
        return visible


class WorkspaceHost(QWidget):
    """Size to the pane instead of a graph's preferred square canvas."""
    def sizeHint(self):
        return QSize(900, 420)

    def heightForWidth(self, width):
        return self.minimumHeight()


class TaskColumn(RecordList):
    moved = pyqtSignal(str, str)

    def __init__(self, status, empty_text='', parent=None):
        super().__init__(empty_text, parent)
        self.status = status
        self.setDragEnabled(True); self.setAcceptDrops(True)
        self.setDragDropMode(QAbstractItemView.DragDropMode.DragDrop)
        self.setDefaultDropAction(Qt.DropAction.MoveAction)
        self.setSpacing(7)
        self.setToolTip('Drag a saved task here to request a status change. Running work is not cancelled by dragging a card.')

    def startDrag(self, supported):
        item = self.currentItem()
        if not item or item.data(ROLE).get('record_type') != 'task':
            return
        mime = QMimeData(); mime.setData(MIME, item.data(ROLE)['id'].encode())
        drag = QDrag(self); drag.setMimeData(mime); drag.exec(Qt.DropAction.MoveAction)

    def dragEnterEvent(self, event):
        event.acceptProposedAction() if event.mimeData().hasFormat(MIME) else event.ignore()

    def dragMoveEvent(self, event):
        self.dragEnterEvent(event)

    def dropEvent(self, event):
        if not event.mimeData().hasFormat(MIME):
            event.ignore(); return
        self.moved.emit(bytes(event.mimeData().data(MIME)).decode(), self.status)
        event.acceptProposedAction()


class TaskDialog(QDialog):
    def __init__(self, task=None, tasks=(), parent=None, *, agent_name='Agent'):
        super().__init__(parent)
        self.task = task or {}
        self.setWindowTitle('Task'); self.resize(760, 620)
        layout = QVBoxLayout(self); form = QFormLayout()
        tabs = QTabWidget(); layout.addWidget(tabs, 1)
        details = QWidget(); detail_layout = QVBoxLayout(details)
        scroll = QScrollArea(); scroll.setWidgetResizable(True); scroll.setWidget(details)
        tabs.addTab(scroll, 'Task')
        self.title = QLineEdit(self.task.get('title', ''))
        self.title.setToolTip('Short name for this saved task.')
        self.goal = QPlainTextEdit(self.task.get('goal', '')); self.goal.setMaximumHeight(130)
        self.goal.setToolTip('Describe the desired result and how it should be verified. Saving a task does not run it.')
        self.status = QComboBox()
        for value in ('queued', 'in_progress', 'paused', 'blocked', 'completed', 'archived'):
            self.status.addItem(value.replace('_', ' ').title(), value)
        self.status.setCurrentIndex(max(0, self.status.findData(self.task.get('status', 'queued'))))
        self.status.setToolTip('Saved task state. Changing this field does not cancel running work or execute a workflow.')
        self.managed_by = QComboBox()
        for label, value in (('Shared', 'shared'), ('User', 'user'), (agent_name, 'agent')):
            self.managed_by.addItem(label, value)
        self.managed_by.setCurrentIndex(max(0, self.managed_by.findData(self.task.get('managed_by', 'shared'))))
        self.managed_by.setToolTip('Shared: both can maintain this task. User: the agent cannot revise it. Agent: agent-managed; you can still edit or take over. This grants no tool permissions and does not start or stop work.')
        self.priority = QSpinBox(); self.priority.setRange(-1000000, 1000000); self.priority.setValue(self.task.get('priority', 0))
        self.priority.setToolTip('Higher numbers appear first in the ready queue. Dependencies still apply.')
        self.dependencies = QListWidget(); self.dependencies.setMaximumHeight(110)
        choices = list(tasks)
        known = {row['id'] for row in choices}
        choices.extend({'id': ident, 'title': 'Saved dependency · ' + ident}
                       for ident in self.task.get('dependencies', []) if ident not in known)
        self.dependencies.setToolTip('Existing dependencies outside this page remain selected. Uncheck one explicitly to remove it.')
        for row in choices:
            if row['id'] == self.task.get('id'):
                continue
            item = QListWidgetItem(row['title']); item.setData(ROLE, row['id'])
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked if row['id'] in self.task.get('dependencies', []) else Qt.CheckState.Unchecked)
            self.dependencies.addItem(item)
        self.note = QLineEdit(self.task.get('completion_note', ''))
        self.note.setToolTip('Evidence or a short note explaining completion. Owner verification remains separate from agent verification.')
        self.verified = QCheckBox('I reviewed the result'); self.verified.setChecked(self.task.get('owner_verified', False))
        self.verified.setToolTip('Owner verification is recorded separately from agent/tool verification. Archive work that is unfinished.')
        for title, widget in [('Title', self.title), ('Goal', self.goal), ('Status', self.status), ('Managed by', self.managed_by), ('Priority', self.priority),
                              ('Depends on', self.dependencies), ('Verification note', self.note), ('', self.verified)]:
            form.addRow(title, widget)
        detail_layout.addLayout(form)
        from .project_brief_ui import BriefEditor, ChecksEditor
        self.brief_editor = BriefEditor(self.task.get('brief'), self)
        self.checks_editor = ChecksEditor(self.task.get('checks', []), self)
        self._initial_brief = self.brief_editor.value()
        self._initial_checks = self.checks_editor.value()
        tabs.addTab(self.brief_editor, 'Brief'); tabs.addTab(self.checks_editor, 'Checks')
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept); buttons.rejected.connect(self.reject); layout.addWidget(buttons)

    def fields(self):
        value = {'title': self.title.text().strip(), 'goal': self.goal.toPlainText(), 'status': self.status.currentData(),
                 'managed_by': self.managed_by.currentData(),
                 'priority': self.priority.value(), 'completion_note': self.note.text().strip(),
                 'owner_verified': self.verified.isChecked(), 'dependencies': [self.dependencies.item(i).data(ROLE)
                 for i in range(self.dependencies.count()) if self.dependencies.item(i).checkState() == Qt.CheckState.Checked]}
        if self.task.get('id'):
            value['id'] = self.task['id']
        brief, checks = self.brief_editor.value(), self.checks_editor.value()
        if brief != self._initial_brief: value['brief'] = brief
        if checks != self._initial_checks: value['checks'] = checks
        return value


class KanbanPanel(QWidget):
    requested = pyqtSignal(str, dict)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.snapshot = {}; self.selected = None; self._raw = ''; self._raw_page = 0; self._view_request = 0
        self.agent_name = 'Agent'
        self._board_initialized = False; self._board_height = 210
        self.setObjectName('PandoraKanban')
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        layout = QVBoxLayout(self); layout.setContentsMargins(18, 14, 18, 12); layout.setSpacing(10)
        header = QHBoxLayout()
        heading = QLabel('Kanban'); heading.setObjectName('KanbanTitle'); header.addWidget(heading)
        self.board_count = QLabel('Saved tasks'); self.board_count.setObjectName('KanbanHint')
        self.board_count.setMinimumWidth(0)
        self.board_count.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        header.addWidget(self.board_count)
        self.board_toggle = QToolButton(); self.board_toggle.setText('Show tasks')
        self.board_toggle.setCheckable(True); self.board_toggle.setChecked(False)
        self.board_toggle.setToolTip('Show the task board above the Advanced editor. Hide it again for full-height editing. Task selection, node positions and unsaved drafts stay open.')
        header.addWidget(self.board_toggle)
        layout.addLayout(header)
        self.detail_tabs = QTabBar()
        self.detail_tabs.setExpanding(False)
        self.detail_tabs.setDrawBase(False)
        self.detail_tabs.setAccessibleName('Kanban detail level')
        self.detail_tabs.addTab('Basic'); self.detail_tabs.addTab('Advanced')
        self.detail_tabs.setTabToolTip(0, 'Tasks, saved workflows and run receipts with their details and actions.')
        self.detail_tabs.setTabToolTip(1, 'Full-height node editor, Harness controls, prompts and schemas. Drafts are preserved when switching views.')
        layout.addWidget(self.detail_tabs)
        self.toolbar = ActionFlow(); self.navigation_buttons = {}
        for title, command, help_text in (
            ('New task', 'new_task', 'Save a work item with dependencies and priority. This does not interrupt current work.'),
            ('New workflow', 'new_workflow', 'Build a reusable executable graph from existing sandbox operations.'),
            ('Core map', 'profile', 'See how projects and visual trials share a decision loop. Tune stage controls here or use New workflow to create executable connections.')):
            button = QPushButton(title); button.setToolTip(help_text)
            button.setObjectName('KanbanPrimary' if command == 'new_task' else 'KanbanAction')
            button.clicked.connect(lambda _, c=command: self.requested.emit(c, {}))
            self.toolbar.addWidget(button); self.navigation_buttons[command] = button
        self.share = QToolButton(); self.share.setText('Share'); self.share.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.share.setToolTip('Share a complete project example, or selected reusable Harness components.')
        share_menu = QMenu(self.share); self.share_actions = {}
        for title, command, help_text in (
            ('Export project as example…', 'export_project_example', 'Package a project, its starting prompt, workflows, skills and files. Selected content is copied unchanged.'),
            ('Import project example…', 'import_project_example', 'Review a project example, copy its files and install its selected definitions. Nothing starts automatically.'),
            ('Export Harness…', 'export_package', 'Share selected reusable workflows, skills, prompt templates and supported tuning.'),
            ('Import Harness…', 'import_package', 'Review a Harness package before importing reusable definitions and supported tuning.')):
            if command == 'export_package': share_menu.addSeparator()
            action = share_menu.addAction(title)
            action.triggered.connect(lambda checked=False, c=command: self.requested.emit(c, self.selected or {}))
            action.setToolTip(help_text); self.share_actions[command] = action
        share_menu.setToolTipsVisible(True); self.share.setMenu(share_menu); self.toolbar.addWidget(self.share)
        self.more = QToolButton(); self.more.setText('More'); self.more.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.more.setToolTip('Tools, trials, pending changes and refresh')
        menu = QMenu(self.more)
        for title, command, help_text in (
            ('Phase starters…', 'phase_starters', 'Edit a reusable workflow for research, code, live app checks or documents. Saving starts no tasks.'),
            ('Draft from runs…', 'learn_workflow', 'Select a task to turn repeated sequences with a passing check into an editable workflow. Nothing runs automatically.'),
            ('Tools && skills', 'catalog', 'Inspect built-in tools and learned skills; edit learned definitions using their existing validation.'),
            ('Trials', 'trials', 'Open visual benchmarks and ARC controls. Runs retain their own settings and memory boundaries.'),
            ('Limits && context', 'limits', 'Open the shared text/page budgets in Agent Config. Required fields, references and model context remain protected.'),
            ('Pending changes', 'pending', 'Review saved changes, their timing and any conflicts; discard a pending request without interrupting work.'),
            ('Refresh', 'refresh', 'Refresh this view without changing model context or performing inference.')):
            action = menu.addAction(title, lambda checked=False, c=command:
                self.requested.emit(c, (self.selected or {}) if c == 'learn_workflow' else {}))
            action.setToolTip(help_text)
        menu.setToolTipsVisible(True); self.more.setMenu(menu); self.toolbar.addWidget(self.more)
        layout.addLayout(self.toolbar)
        self.status = QLabel('Loading saved work…'); self.status.setWordWrap(True)
        self.status.setObjectName('KanbanHint')
        self.search = QLineEdit(); self.search.setPlaceholderText('Filter records…')
        self.search.setClearButtonEnabled(True)
        self.search.setToolTip('Filters records already loaded on this page. Use task pagination to browse more saved tasks.')
        self.search.textChanged.connect(self._filter)
        header.insertWidget(header.count() - 1, self.search, 1)
        self.main_splitter = QSplitter(Qt.Orientation.Vertical)
        self.main_splitter.setChildrenCollapsible(False); self.main_splitter.setHandleWidth(10)
        self.main_splitter.setToolTip('Drag the divider to resize the task board and editing workspace.')
        self.board_section = QWidget(); board_section_layout = QVBoxLayout(self.board_section)
        board_section_layout.setContentsMargins(0, 0, 0, 0); board_section_layout.setSpacing(4)
        filters = QHBoxLayout()
        self.origin_filter = QComboBox(); self.origin_filter.setAccessibleName('Record origin')
        for title, value in (('All origins', ''), ('Built-in', 'builtin'), ('User', 'user'),
                             ('Imported', 'imported'), ('Agent', 'agent'), ('Unknown origin', 'unknown')):
            self.origin_filter.addItem(title, value)
        self.origin_filter.setToolTip('Filter loaded records by original source. Editing does not change the origin. Older records without provenance are marked Unknown.')
        self.origin_filter.currentIndexChanged.connect(lambda: self._filter(self.search.text()))
        filters.addWidget(self.origin_filter)
        self.manager_filter = QComboBox(); self.manager_filter.setAccessibleName('Record manager')
        for title, value in (('All managers', ''), ('Shared', 'shared'), ('User', 'user'), ('Agent', 'agent')):
            self.manager_filter.addItem(title, value)
        self.manager_filter.setToolTip('Who maintains the task or workflow, independently of who originally created it.')
        self.manager_filter.currentIndexChanged.connect(lambda: self._filter(self.search.text()))
        filters.addWidget(self.manager_filter); filters.addStretch()
        board_section_layout.addLayout(filters)
        splitter = self.board_splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False); splitter.setHandleWidth(8); splitter.setMinimumHeight(120)
        self.tabs = QTabWidget(); self.tabs.setMinimumWidth(380)
        board = QWidget(); board_layout = QVBoxLayout(board); board_layout.setContentsMargins(0, 8, 0, 0)
        columns = QHBoxLayout(); columns.setSpacing(8); board_layout.addLayout(columns, 1)
        self.columns = {}; self.column_headings = {}; self.column_titles = {}
        for key, title, empty in [('queued', 'Queued', 'No queued tasks\nCreate a task to start.'),
                                  ('in_progress', 'In progress', 'No active tasks'),
                                  ('completed', 'Completed', 'No completed tasks yet')]:
            container = QWidget(); col = QVBoxLayout(container); col.setContentsMargins(0, 0, 0, 0)
            heading = QLabel(title + ' · 0'); heading.setStyleSheet('font-weight:600; color:#c6d5e8; padding:5px')
            self.column_headings[key] = heading; self.column_titles[key] = title
            col.addWidget(heading); items = TaskColumn(key, empty)
            items.itemSelectionChanged.connect(self._selection_changed)
            items.itemDoubleClicked.connect(lambda _: self._command('edit'))
            items.moved.connect(lambda ident, status: self.requested.emit('move', {'id': ident, 'status': status}))
            col.addWidget(items); columns.addWidget(container, 1); self.columns[key] = items
        pages = QHBoxLayout()
        self.task_previous = QPushButton('Previous'); self.task_next = QPushButton('Next')
        self.task_page = QLabel('Tasks 0–0')
        self.task_previous.clicked.connect(lambda: self.requested.emit('task_page', {'offset': max(0, self.snapshot.get('task_offset', 0) - 100)}))
        self.task_next.clicked.connect(lambda: self.requested.emit('task_page', {'offset': self.snapshot.get('task_offset', 0) + 100}))
        self.task_previous.setToolTip('Show the previous page of saved tasks. Search filters the current page.')
        self.task_next.setToolTip('Load the next 100 saved tasks. Task dependencies are preserved across pages.')
        pages.addWidget(self.task_previous); pages.addWidget(self.task_page); pages.addStretch(); pages.addWidget(self.task_next)
        board_layout.addLayout(pages)
        self.tabs.addTab(board, 'Board')
        self.tabs.setTabToolTip(0, 'Queued, active and completed tasks. Dragging changes saved status through the existing task editor; it does not execute work.')
        self.workflows = RecordList('No saved workflows or skills\nUse New workflow to build an executable graph.')
        self.workflows.itemSelectionChanged.connect(self._selection_changed)
        self.workflows.itemDoubleClicked.connect(lambda _: self._command('edit'))
        self.tabs.addTab(self.workflows, 'Workflows')
        self.tabs.setTabToolTip(1, 'Saved workflows and skills. Select a record to inspect it; Edit and Run remain separate actions.')
        self.workflows.setToolTip('Saved workflow and skill definitions. Double-click to edit through their existing validation and revision checks.')
        self.runs = RecordList('No saved runs\nWorkflow runs, activity receipts and trials appear here.')
        self.runs.itemSelectionChanged.connect(self._selection_changed)
        self.runs.itemDoubleClicked.connect(lambda _: self._command('inspect_run'))
        self.tabs.addTab(self.runs, 'Runs')
        self.tabs.setTabToolTip(2, 'Workflow runs, activity receipts and visual-trial records. Inspect saved results without starting inference.')
        self.runs.setToolTip('Select a saved run or receipt to inspect its status and recorded evidence. Double-click opens its details.')
        self.archived = RecordList('No archived tasks or workflows on this page')
        self.archived.itemSelectionChanged.connect(self._selection_changed)
        self.archived.itemDoubleClicked.connect(lambda _: self._command('edit'))
        self.tabs.addTab(self.archived, 'Archive')
        self.tabs.setTabToolTip(3, 'Archived tasks and workflows are retained with history. Edit to restore them; nothing runs automatically.')
        splitter.addWidget(self.tabs)
        inspector = QWidget(); inspector.setMinimumWidth(270); side = QVBoxLayout(inspector)
        side.setContentsMargins(6, 0, 0, 0)
        self.selection_label = QLabel('Details'); self.selection_label.setStyleSheet('font-weight:600; padding:4px 0;')
        side.addWidget(self.selection_label)
        self.inspector = QTabWidget(); self.summary = QTextBrowser(); self.summary.setOpenExternalLinks(False)
        self.summary.document().setDefaultStyleSheet('body {color:#dce6f4;} h3 {color:#f1f5fc;} p {line-height:125%;}')
        self.raw = QPlainTextEdit(); self.raw.setReadOnly(True)
        self.raw.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        for view in (self.summary, self.raw):
            view.setMinimumHeight(34)
            view.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
            view.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        record = QWidget(); record_layout = QVBoxLayout(record); record_layout.setContentsMargins(0, 0, 0, 0)
        record_layout.addWidget(self.raw)
        paging = QHBoxLayout()
        self.raw_previous = QPushButton('Previous'); self.raw_next = QPushButton('Next'); self.raw_page_label = QLabel('No record')
        self.raw_previous.setToolTip('Show the previous page of the selected read-only record.')
        self.raw_next.setToolTip('Show the next page of the selected read-only record; the full saved record is retained.')
        self.raw_previous.clicked.connect(lambda: self._page_raw(-1)); self.raw_next.clicked.connect(lambda: self._page_raw(1))
        paging.addWidget(self.raw_previous); paging.addWidget(self.raw_page_label); paging.addWidget(self.raw_next)
        record_layout.addLayout(paging)
        self.inspector.addTab(self.summary, 'Overview'); self.inspector.addTab(record, 'Record')
        self.inspector.setTabToolTip(0, 'Readable summary of the selected record, including its goal, status and evidence.')
        self.inspector.setTabToolTip(1, 'Full stored record shown in pages. This view is read-only.')
        self.summary.setToolTip('Summary of the selected task, workflow, skill or run. Use the actions below to edit or open it.')
        self.raw.setToolTip('Read-only saved record, paginated for responsive display. Changing pages does not alter model context or memory.')
        side.addWidget(self.inspector)
        actions = ActionFlow(); self.action_buttons = {}
        for title, command, tip in [('Edit', 'edit', 'Edit the selected task or workflow in a versioned editor.'),
                                  ('Checklist', 'checklist', 'Inspect completion criteria and the actual task-bound evidence behind their assessments.'),
                                  ('Phase…', 'phase', 'Inspect or save this task’s phase, criteria, evidence references and open questions at a checkpoint. Does not start work.'),
                                  ('Focus next', 'focus', 'Make this task the agenda preference for the next assessment. Current work is not interrupted.'),
                                  ('Run', 'execute', 'Execute the selected saved workflow or resume an eligible run through the normal sandbox dispatcher.'),
                                  ('History…', 'history', 'Review revisions and changes, verification notes and related run receipts. Restore as a new draft or paused task.'),
                                  ('Make copy', 'fork', 'Create a linked draft copy of this workflow. The original and existing runs are preserved.'),
                                  ('Open', 'inspect_run', 'Open the selected saved run, activity receipt or trial.')]:
            b = QPushButton(title); b.setToolTip(tip); b.clicked.connect(lambda _, c=command: self._command(c))
            actions.addWidget(b); self.action_buttons[command] = b
        side.addLayout(actions); splitter.addWidget(inspector); splitter.setSizes([860, 350])
        self.tabs.currentChanged.connect(self._tab_changed)
        board_section_layout.addWidget(splitter, 1); self.main_splitter.addWidget(self.board_section)
        self.board_toggle.toggled.connect(self._toggle_board)
        self.workspace_tabs = QTabWidget(); self.workspace_tabs.setMinimumHeight(280)
        self.editor_widget = None; self.template_widget = None
        self._workspace_hosts = []; self._workspace_placeholders = []; self.workspace_scrolls = []
        for title, message in [('Node editor', 'Loading the core Harness map…'),
                               ('Prompts && schemas', 'Select this tab to browse stage prompts and response schemas.')]:
            host = WorkspaceHost(); host_layout = QVBoxLayout(host); host_layout.setContentsMargins(0, 0, 0, 0)
            host.setMinimumSize(600, 420)
            placeholder = QLabel(message); placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
            placeholder.setWordWrap(True); placeholder.setObjectName('KanbanHint'); host_layout.addWidget(placeholder)
            viewport = QScrollArea(); viewport.setWidgetResizable(True); viewport.setWidget(host)
            viewport.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
            viewport.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
            self.workspace_scrolls.append(viewport); self.workspace_tabs.addTab(viewport, title)
            self._workspace_hosts.append(host); self._workspace_placeholders.append(placeholder)
        self.workspace_tabs.setTabToolTip(0, 'Core stages and controls, or an executable workflow selected for editing.')
        self.workspace_tabs.setTabToolTip(1, 'Read and edit Harness stage prompts and structured-response schemas in this workspace.')
        self.workspace_tabs.currentChanged.connect(self._request_workspace)
        self.main_splitter.addWidget(self.workspace_tabs)
        self.main_splitter.setStretchFactor(0, 0); self.main_splitter.setStretchFactor(1, 1)
        self.main_splitter.setSizes([168, 720]); layout.addWidget(self.main_splitter, 1)
        self.detail_tabs.currentChanged.connect(self._detail_changed)
        self._sync_detail_view()
        layout.addWidget(self.status)
        self.setStyleSheet('#PandoraKanban{background:#0f141c;color:#dce6f4;} QLabel{color:#c6d5e8;} '
            '#KanbanTitle{font-size:21px;font-weight:600;color:#eef3fb;} #KanbanHint{color:#91a4be;} '
            'QPushButton,QToolButton{background:#233149;color:#e2eaf8;border:1px solid #41516b;border-radius:5px;padding:7px 10px;} '
            'QPushButton:hover,QToolButton:hover{background:#334766;border-color:#6684ab;} '
            'QPushButton:disabled,QToolButton:disabled{color:#6d7a8d;background:#1c2330;border-color:#293444;} '
            '#KanbanPrimary{background:#713345;border-color:#a14e65;color:#fff;} #KanbanPrimary:hover{background:#8b4057;} '
            'QToolButton::menu-indicator{width:8px;} '
            'QLineEdit,QComboBox{background:#111923;color:#dce6f4;border:1px solid #34445b;border-radius:6px;padding:8px;} '
            'QTextBrowser,QPlainTextEdit{background:#111923;color:#dce6f4;border:1px solid #293444;border-radius:7px;} '
            'QTabWidget::pane{border:1px solid #293444;background:#0f141c;} '
            'QTabBar::tab{background:#182231;color:#c6d5e8;padding:7px 12px;border:1px solid #293444;} '
            'QTabBar::tab:selected{background:#293c57;color:#fff;} QStackedWidget{background:#0f141c;} '
            'QListWidget{background:#111923;border:1px solid #293444;border-radius:7px;} '
            'QListWidget::item{padding:10px;background:#182333;border:1px solid #2b3c53;border-radius:6px;} '
            'QListWidget::item:selected{background:#293c57;border-color:#7299c7;color:#fff;} QListWidget{color:#dce6f4;} '
            'QMenu{background:#182333;color:#dce6f4;border:1px solid #41516b;padding:5px;} '
            'QMenu::item{padding:7px 18px;} QMenu::item:selected{background:#293c57;} '
            'QScrollArea{border:0;background:#0f141c;} QSplitter::handle{background:#26364c;} '
            'QSplitter::handle:hover{background:#486483;} '
            'QScrollBar:vertical{background:#111923;width:12px;margin:0;} '
            'QScrollBar:horizontal{background:#111923;height:12px;margin:0;} '
            'QScrollBar::handle{background:#536a86;border-radius:4px;min-height:24px;min-width:24px;} '
            'QScrollBar::add-line,QScrollBar::sub-line{width:0;height:0;} '
            'QScrollBar::add-page,QScrollBar::sub-page{background:#182333;} '
            'QToolTip{color:#eef3fa;background:#24334a;border:1px solid #596b88;padding:6px;}')
        self._clear_selection()
        self.timer = QTimer(self); self.timer.setInterval(4000)
        self.timer.timeout.connect(self._refresh_if_visible)
        self.timer.start()

    @pyqtSlot()
    def _refresh_if_visible(self):
        if self.isVisible():
            self.requested.emit('refresh', {})

    def showEvent(self, event):
        super().showEvent(event); self.requested.emit('refresh', {})
        self._request_workspace(self.workspace_tabs.currentIndex())
        if not self._board_initialized:
            QTimer.singleShot(0, self._initialize_board_layout)

    def _initialize_board_layout(self):
        if self._board_initialized:
            return
        self._board_initialized = True
        self._sync_detail_view()

    def _sync_detail_view(self):
        advanced = self.detail_tabs.currentIndex() == 1
        board = not advanced or self.board_toggle.isChecked()
        self.board_section.setVisible(board)
        self.workspace_tabs.setVisible(advanced)
        self.board_toggle.setVisible(advanced)
        self.search.setVisible(board)
        self.board_count.setVisible(board)
        if advanced and board:
            self.main_splitter.setSizes([self._board_height, max(280, self.main_splitter.height() - self._board_height)])

    def _detail_changed(self, index):
        self._sync_detail_view()
        if index == 1:
            self._request_workspace(self.workspace_tabs.currentIndex())

    def show_editor(self, index=0):
        """Reveal an already requested editor without dispatching a second load."""
        with QSignalBlocker(self.detail_tabs), QSignalBlocker(self.workspace_tabs):
            self.workspace_tabs.setCurrentIndex(index)
            self.detail_tabs.setCurrentIndex(1)
        self._sync_detail_view()

    def open_records(self, index=0):
        self.detail_tabs.setCurrentIndex(0)
        self.tabs.setCurrentIndex(index)

    def open_task(self, task_id=''):
        """Only explicit Task navigation leaves an editor or clears filters."""
        self.open_records()
        self.search.clear()
        self.origin_filter.setCurrentIndex(0)
        self.manager_filter.setCurrentIndex(0)
        self.requested.emit('view_task', {'id': task_id})

    def reveal_task(self, task_id):
        agenda = (self.snapshot.get('agenda') or {}).get('id')
        for widget in [*self.columns.values(), self.archived]:
            for index in range(widget.count()):
                item = widget.item(index)
                row = item.data(ROLE)
                if task_id:
                    match = row['record_type'] == 'task' and row['id'] == task_id
                else:
                    match = agenda and ((row['record_type'] == 'agenda' and row['id'] == agenda) or
                        (row.get('agenda_id') == agenda and row.get('status') == 'in_progress'))
                if match:
                    if widget is self.archived:
                        self.tabs.setCurrentWidget(widget)
                    widget.setCurrentItem(item)
                    item.setSelected(True)
                    widget.scrollToItem(item)
                    return
        if task_id:
            self._clear_selection()
            self.status.setText('This saved task is no longer available.')

    def _toggle_board(self, visible):
        self._board_initialized = True
        if not visible and self.detail_tabs.currentIndex() == 1 and not self.board_section.isHidden():
            self._board_height = max(150, self.main_splitter.sizes()[0])
        self.board_toggle.setText('Hide tasks' if visible else 'Show tasks')
        self._sync_detail_view()

    def _request_workspace(self, index):
        if self.detail_tabs.currentIndex() == 1:
            self.requested.emit('workspace_templates' if index == 1 else 'workspace_harness', {})

    def open_workspace(self, index):
        self.show_editor(index)
        self._request_workspace(index)

    def _embed_workspace(self, widget, index, activate):
        attribute = 'editor_widget' if index == 0 else 'template_widget'
        existing = getattr(self, attribute)
        if existing is not widget:
            host = self._workspace_hosts[index]
            if existing is not None:
                host.layout().removeWidget(existing); existing.hide(); existing.deleteLater()
            self._workspace_placeholders[index].hide()
            widget.setParent(host); widget.setWindowFlags(Qt.WindowType.Widget)
            # A graphics view advertises a tall preferred canvas. Let the host
            # fit the available height; the persistent outer bars cover minima.
            widget.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Ignored)
            host.layout().addWidget(widget); widget.show(); setattr(self, attribute, widget)
        if activate:
            self.show_editor(index)

    def embed_harness_editor(self, widget, activate=False):
        """Mount an editor after its controller has handled draft/revision checks."""
        self._embed_workspace(widget, 0, activate)

    def embed_template_library(self, widget, activate=False):
        self._embed_workspace(widget, 1, activate)

    def _command(self, command):
        if self.selected and command in self.action_buttons and self.action_buttons[command].isEnabled():
            self.requested.emit(command, self.selected)

    @pyqtSlot()
    def _selection_changed(self):
        # Bind the callback to this QObject, rather than a lambda retaining the
        # list. Qt disconnects this receiver before destroying its child views;
        # a view's model can emit selection changes while it is being torn down.
        widget = self.sender()
        if isinstance(widget, RecordList) and widget.selectedItems():
            self._select(widget.currentItem())

    def _tab_changed(self, index):
        if self.board_section.isHidden():
            self.detail_tabs.setCurrentIndex(0)
        self._clear_selection()

    def _clear_selection(self):
        for widget in [*self.columns.values(), self.workflows, self.runs, self.archived]:
            widget.clearSelection()
        self.selected = None; self._view_request += 1; self._raw = ''; self._raw_page = 0
        self._page_raw(0); self.inspector.setCurrentIndex(0); self.selection_label.setText('Details')
        self.summary.setHtml('<h3>Select a record</h3><p>Its goal, status and available actions appear here.</p>')
        self._update_actions()

    def _update_actions(self):
        row = self.selected or {}; kind = row.get('record_type'); state = row.get('status')
        allowed = {
            'edit': kind in {'task', 'workflow', 'skill'},
            'checklist': kind == 'task',
            'phase': kind == 'task' and state not in {'completed', 'archived'},
            'focus': kind == 'task' and state not in {'completed', 'archived'},
            'execute': row.get('revision') is not None and ((kind == 'workflow' and row.get('lifecycle', 'active') == 'active') or
                (kind == 'run' and state in {'ready', 'checkpoint', 'paused'})),
            'history': kind in {'task', 'workflow'},
            'fork': kind == 'workflow',
            'inspect_run': kind in {'run', 'activity', 'trial', 'agenda'},
        }
        visible = {'edit': kind in {None, 'task', 'workflow', 'skill'}, 'focus': kind == 'task',
                   'checklist': kind == 'task',
                   'phase': kind == 'task',
                   'execute': kind in {'workflow', 'run'}, 'inspect_run': allowed['inspect_run'],
                   'history': allowed['history'], 'fork': allowed['fork']}
        for command, button in self.action_buttons.items():
            button.setEnabled(allowed[command]); button.setVisible(visible[command])
        self.action_buttons['edit'].setText('Edit workflow' if kind == 'workflow' else 'Edit skill' if kind == 'skill' else 'Edit task' if kind == 'task' else 'Edit')
        self.action_buttons['execute'].setText('Continue run' if kind == 'run' else 'Run workflow')
        self.action_buttons['execute'].setToolTip('Continue a ready, paused or checkpointed run using its saved workflow revision.'
            if kind == 'run' else 'Execute this saved workflow through the normal sandbox dispatcher.')
        self.action_buttons['inspect_run'].setText('Open trials' if kind == 'trial' else 'Open details')

    def _select(self, item):
        if item is None:
            return
        previous = self.selected or {}
        self.selected = item.data(ROLE)
        row = self.selected
        for widget in [*self.columns.values(), self.workflows, self.runs, self.archived]:
            if widget is not item.listWidget():
                widget.clearSelection()
        if (previous.get('record_type'), previous.get('id')) != (row.get('record_type'), row.get('id')):
            self.inspector.setCurrentIndex(0)
        self._render_summary(row)
        self._update_actions()
        self._raw = ''; self._raw_page = 0; self._page_raw(0); self.raw.setPlainText('Loading saved record…')
        self._view_request += 1
        self.requested.emit('record', row | {'_view_request': self._view_request})

    def _render_summary(self, row):
        kind = row.get('record_type', 'record')
        self.selection_label.setText({'task': 'Task details', 'workflow': 'Executable workflow', 'skill': 'Learned skill',
            'run': 'Workflow run', 'activity': 'Activity receipt', 'trial': 'Visual trial', 'agenda': 'Saved agenda'}.get(kind, 'Details'))
        title = row.get('title', row.get('name', row.get('id', 'Record')))
        lines = [f'<h3>{escape(str(title))}</h3>']
        meta = []
        if row.get('status'):
            meta.append(str(row['status']).replace('_', ' ').capitalize())
        if kind == 'task':
            meta.append(f"Priority {row.get('priority', 0)}")
        if row.get('revision') is not None:
            meta.append(f"Revision {row['revision']}")
        if kind in {'task', 'workflow'}:
            meta.append(provenance_text(row, self.agent_name))
        if kind == 'workflow':
            meta.append(row.get('lifecycle', 'active').capitalize())
        if meta:
            lines.append('<p style="color:#a8c1e0">' + ' · '.join(escape(part) for part in meta) + '</p>')
        if kind in {'task', 'workflow'}:
            creator = row.get('created_by', 'unknown'); editor = row.get('last_editor', row.get('source', 'unknown'))
            label = lambda value: self.agent_name if value == 'agent' else str(value).replace('_', ' ').capitalize()
            lines.append('<p><b>Created by:</b> ' + escape(label(creator)) + ' · <b>Last edit:</b> ' + escape(label(editor)) + '</p>')
            if row.get('forked_from'):
                lines.append('<p><b>Based on:</b> ' + escape(str(row['forked_from'])) + '</p>')
        if kind == 'task':
            from .project_brief_ui import task_progress_html
            lines.append(task_progress_html(row, self.snapshot.get('activities', [])))
        for key in ('goal', 'description', 'completion_note', 'reason', 'error'):
            if row.get(key) not in (None, '', []):
                value = row[key]
                if isinstance(value, (dict, list)):
                    shown = 'Structured value — see Record.'
                else:
                    text = str(value); shown = text[:2000] + ('… See Record for the full text.' if len(text) > 2000 else '')
                lines.append(f'<p><b>{escape(key.replace("_", " ").title())}</b><br>{escape(shown).replace(chr(10), "<br>")}</p>')
        if kind == 'task':
            from .project_brief_ui import brief_html
            lines.append(brief_html(row))
        if kind == 'workflow':
            graph = row.get('graph') or {}
            phase = graph.get('phase') or {}
            if phase:
                lines.append('<p><b>Phase</b><br>' + escape(phase.get('title') or phase['id']) +
                    '<br>' + escape(phase.get('guidance', '')).replace('\n', '<br>') + '</p>')
            lines.append(f'<p><b>Executable graph</b><br>{len(graph.get("nodes", []))} nodes · {len(graph.get("edges", []))} connections</p>'
                '<p>Edit workflow opens the node graph. Run workflow executes the saved revision.</p>')
        if row.get('dependencies'):
            names = {r['id']: r['title'] for r in self.snapshot.get('tasks', [])}
            lines.append('<p><b>Dependencies</b><br>' + '<br>'.join(escape(names.get(d, d)) for d in row['dependencies']) + '</p>')
        phase = row.get('phase_state') or {}
        if phase:
            lines.append('<p><b>Current phase</b><br>' + escape(str(phase.get('phase_id', ''))) +
                         ' · revision ' + escape(str(phase.get('revision', ''))) + '</p>')
            for key in ('summary', 'next_step', 'completion_criteria', 'unresolved_questions', 'reference_ids', 'active_run_id'):
                value = phase.get(key)
                if value:
                    text = '\n'.join(map(str, value)) if isinstance(value, list) else str(value)
                    lines.append('<p><b>' + escape(key.replace('_', ' ').title()) + '</b><br>' + escape(text[:3000]).replace('\n', '<br>') + '</p>')
        if row.get('workflow_revision') is not None:
            lines.append(f'<p><b>Pinned workflow revision</b><br>{escape(str(row["workflow_revision"]))}</p>')
        if row.get('verification_source'):
            lines.append('<p><b>Verification</b><br>' + escape(str(row['verification_source']).replace('_', ' ')) + '</p>')
        if kind in {'activity', 'run'}:
            if row.get('observed'):
                label = 'Recent workflow steps' if kind == 'run' else 'Observed result'
                lines.append(f'<p><b>{label}</b><br>' + escape(row['observed']).replace('\n', '<br>') + '</p>')
            lines.append('<p>Execution receipts describe what ran. Completion of a run does not by itself verify the whole project.</p>')
        if kind == 'run' and row.get('status') in {'failed', 'uncertain'}:
            lines.append('<p>Inspect this run before creating a revised workflow run.</p>')
        if kind == 'trial':
            lines.append(f'<p><b>Recorded attempts</b><br>{escape(str(row.get("attempts", 0)))}</p><p>Open trials to review benchmark progress and results.</p>')
        if row.get('updated_at'):
            lines.append('<p style="color:#91a4be">Updated ' + escape(str(row['updated_at'])) + '</p>')
        self.summary.setHtml(''.join(lines))

    def set_record(self, request, raw):
        if request == self._view_request and self.selected:
            self._raw = raw; self._page_raw(0)

    def _page_raw(self, delta):
        last = max(0, (len(self._raw) - 1) // 12000)
        self._raw_page = max(0, min(self._raw_page + delta, last))
        self.raw.setPlainText(self._raw[self._raw_page * 12000:(self._raw_page + 1) * 12000])
        self.raw.setToolTip(f'Display page {self._raw_page + 1}. The saved record and model context are unchanged.')
        self.raw_page_label.setText(f'{self._raw_page + 1} / {last + 1}' if self._raw else 'No record')
        self.raw_previous.setEnabled(self._raw_page > 0); self.raw_next.setEnabled(self._raw_page < last)

    def set_snapshot(self, snapshot):
        previous_activities = self.snapshot.get('activities', [])
        self.snapshot = snapshot
        self.agent_name = str(snapshot.get('agent_name') or self.agent_name or 'Agent')
        self.origin_filter.setItemText(self.origin_filter.findData('agent'), self.agent_name)
        self.manager_filter.setItemText(self.manager_filter.findData('agent'), self.agent_name)
        selected = ((self.selected or {}).get('record_type'), (self.selected or {}).get('id'))
        old_selection = self.selected
        widgets = [*self.columns.values(), self.workflows, self.runs, self.archived]
        for widget in widgets:
            widget.blockSignals(True)
            widget.clear()
        agenda = snapshot.get('agenda') or {}
        def task_order(row):
            if row.get('status') != 'in_progress':
                return 2
            return 0 if agenda.get('id') and row.get('agenda_id') == agenda['id'] else 1
        for row in sorted(snapshot.get('tasks', []), key=task_order):
            lane = 'completed' if row['status'] == 'completed' else 'queued' if row['status'] == 'queued' else 'in_progress'
            badge = row['status'].replace('_', ' ')
            if (row.get('phase_state') or {}).get('phase_id'):
                badge += ' · ' + row['phase_state']['phase_id']
            item = QListWidgetItem(f"{row['title']}\n{badge.capitalize()} · priority {row['priority']} · {origin_label(row, self.agent_name)}")
            item.setToolTip(provenance_text(row, self.agent_name) + '\n' + (row.get('goal') or row['title']))
            item.setData(ROLE, row | {'record_type': 'task'})
            (self.archived if row['status'] == 'archived' else self.columns[lane]).addItem(item)
        if agenda.get('text', '').strip() and not any(row.get('agenda_id') == agenda.get('id') for row in snapshot.get('tasks', [])):
            # Existing installations may have a prose agenda predating work cards.
            # Display the real record without splitting it into invented tasks.
            row = dict(agenda, record_type='agenda', title='Current agenda', goal=agenda['text'], status='existing agenda')
            item = QListWidgetItem('Current agenda\nSaved agenda · inspect details')
            item.setData(ROLE, row); self.columns['in_progress'].addItem(item)
        for kind in ('workflows', 'skills'):
            for row in snapshot.get(kind, []):
                metadata = f"{row.get('lifecycle', 'active').capitalize()} · {origin_label(row, self.agent_name)}" if kind == 'workflows' else 'Learned skill'
                item = QListWidgetItem(f"{row.get('title', row.get('name', row['id']))}\n{metadata} · revision {row.get('revision', '?')}")
                item.setToolTip(provenance_text(row, self.agent_name, workflow=True) if kind == 'workflows' else 'Learned skill; edit through existing skill validation.')
                item.setData(ROLE, row | {'record_type': 'workflow' if kind == 'workflows' else 'skill'})
                (self.archived if kind == 'workflows' and row.get('lifecycle') == 'archived' else self.workflows).addItem(item)
        for kind in ('runs', 'activities', 'trials'):
            for row in snapshot.get(kind, []):
                title = row.get('title') or (row.get('plan') or {}).get('summary') or (row.get('plan') or {}).get('action') or row['id']
                item = QListWidgetItem(f"{title}\n{row.get('status', '')} · {row.get('updated_at', row.get('id', ''))}")
                item.setData(ROLE, row | {'record_type': {'runs': 'run', 'activities': 'activity', 'trials': 'trial'}[kind]}); self.runs.addItem(item)
        selected_item = None
        for widget in widgets:
            for i in range(widget.count()):
                row = widget.item(i).data(ROLE)
                if (row.get('record_type'), row.get('id')) == selected:
                    widget.setCurrentRow(i); selected_item = widget.item(i); self.selected = row
            widget.blockSignals(False)
        if selected_item and self.selected != old_selection:
            self._select(selected_item)
        elif selected_item and selected[0] == 'task' and previous_activities != snapshot.get('activities', []):
            # Receipts can arrive without a task edit. Keep Record open at its
            # current page and update only the already loaded task summary.
            position = self.summary.verticalScrollBar().value()
            self._render_summary(self.selected)
            self.summary.verticalScrollBar().setValue(position)
        elif old_selection and not selected_item:
            self._clear_selection()
        offset = snapshot.get('task_offset', 0); count = len(snapshot.get('tasks', []))
        page_label = f'Tasks {offset + 1}–{offset + min(100, count)}' if count else 'No tasks'
        self.task_page.setText(page_label + f' · page {offset // 100 + 1}' +
                               (' + linked task' if snapshot.get('pinned_task') else ''))
        self.task_previous.setEnabled(offset > 0); self.task_next.setEnabled(bool(snapshot.get('task_has_next', False)))
        self.status.setText(snapshot.get('message', 'Saved records · edits apply at the next safe boundary'))
        counts = {key: sum(row.get('status') == key for row in snapshot.get('tasks', []))
                  for key in ('queued', 'in_progress', 'paused', 'blocked', 'completed')}
        held = counts['paused'] + counts['blocked']
        self.board_count.setText(f"Queued {counts['queued']} · Active {counts['in_progress']}" +
                                 (f" · On hold {held}" if held else '') + f" · Done {counts['completed']}")
        self._filter(self.search.text())
        self._update_actions()

    def _filter(self, text):
        needle = text.casefold()
        origin = self.origin_filter.currentData(); manager = self.manager_filter.currentData()
        filtered = bool(needle or origin or manager)
        hidden_selection = False
        for widget in [*self.columns.values(), self.workflows, self.runs, self.archived]:
            for i in range(widget.count()):
                item = widget.item(i); row = item.data(ROLE)
                item.setHidden(needle not in item.text().casefold()
                    or bool(origin and row.get('origin', 'unknown') != origin)
                    or bool(manager and manager_value(row) != manager))
                if item.isHidden() and item.data(ROLE) == self.selected:
                    hidden_selection = True
            visible = widget.update_empty(filtered)
            if isinstance(widget, TaskColumn):
                count = f'{visible}/{widget.count()}' if filtered else str(widget.count())
                self.column_headings[widget.status].setText(self.column_titles[widget.status] + ' · ' + count)
        if hidden_selection:
            self._clear_selection()
