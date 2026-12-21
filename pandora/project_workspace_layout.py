"""Code workspace layout. All VM and persistence operations belong to the controller."""
from PyQt6.QtCore import Qt, QSize
from PyQt6.QtGui import QKeySequence, QShortcut
from PyQt6.QtWidgets import (
    QCheckBox, QComboBox, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QPushButton,
    QSplitter, QTabWidget, QTreeWidget, QVBoxLayout, QWidget, QSizePolicy, QStyle,
)
from .project_navigation import glyph


_STYLE = """
QDialog#projectWorkspace, QDialog { background:#101925; color:#e2eaf5; }
QWidget#projectDeck, QWidget#projectPreview, QWidget#projectChecks { background:#101925; }
QWidget#topBar, QWidget#codeFoot, QWidget#projectSide { background:#142131; }
QWidget#commandBar { background:#101a28; border-bottom:1px solid #27384b; }
QWidget#pilotBar { background:#152637; border-bottom:1px solid #304558; }
QWidget#codeFoot { border-top:1px solid #304052; background:#132334; }
QLabel#sourcePosition { color:#9dc5dd; }
QLabel#pilotName {color:#deeaf7; font-weight:600;}
QLabel#crumb { color:#b5cada; padding-left:5px; }
QPushButton#palette { text-align:left; background:#172535; border-color:#304559; color:#bdd2e3; }
QPushButton#palette:hover {border-color:#81bbdd; color:white;}
QDialog#quickOpen {background:#19283a; border:1px solid #507596; }
QListWidget { background:#111e2d; color:#d4e7ff; padding:3px; border:none; }
QListWidget::item { padding:6px; }
QListWidget::item:selected { background:#234662; color:#e5f5ff; }
QLabel, QCheckBox { color:#c6d5e6; padding:0; background:transparent; font-size:12px; }
QLabel[role="title"] { color:#96d8ff; font-size:13px; font-weight:600; }
QLabel[role="sub"] { color:#9fb5cb; }
QLineEdit, QComboBox, QPushButton { background:#1c2a3b; color:#e4edf7;
 border:1px solid #394a62; border-radius:5px; padding:5px 8px; font-size:12px; min-height:17px; }
QComboBox:editable { padding:2px 5px; }
QComboBox QLineEdit { background:transparent; border:0; padding:0; }
QComboBox QAbstractItemView, QMenu { color:#e2eaf5; background:#162332; selection-background-color:#304a66; }
QMenu::item:selected { background:#304a66; }
QPushButton:hover, QPushButton:checked { background:#203d52; color:#ade1ff; border-color:#3d6785; }
QPushButton:disabled { color:#8597ad; background:#182431; border-color:#2a3a4a; }
QPushButton#autoFollow { background:#1c2a3b; color:#c6d5e6; font-weight:600; }
QPushButton#autoFollow:hover { background:#293e54; border-color:#6f869f; }
QPushButton#autoFollow:checked { background:#123c35; border-color:#35866c; color:#96f1c7; }
QPushButton#autoFollow:checked:hover { background:#1b5145; border-color:#83e5bc; }
QPushButton#retryRequest { background:#453324; border-color:#997249; color:#ffdc9a; }
QPushButton#retryRequest:hover { background:#674833; border-color:#f8c477; }
QPushButton#primary:enabled { background:#83e5bc; color:#0c302c; border-color:#83e5bc; font-weight:600; }
QPushButton#primary:hover { background:#a5efd1; }
QPushButton[flat="true"] { background:transparent; border:1px solid transparent; color:#bed2e8; }
QPushButton[flat="true"]:hover { background:#2b4158; }
QTreeWidget, QPlainTextEdit { background:#101925; color:#e2eaf5; border:0; border-radius:0;
 selection-background-color:#31567b; selection-color:#f1f6ff; }
QPlainTextEdit { font-family:'Consolas','Menlo','DejaVu Sans Mono',monospace; font-size:14px; }
QLabel#startTitle { font-size:18px; font-weight:600; color:#dbeafd; }
QToolButton#closeSource { background:transparent; color:#9fb5cb; border:0; border-radius:4px; font-size:16px; }
QToolButton#closeSource:hover { background:#304760; color:white; }
QTreeWidget#sourceTree { background:#131e2c; }
QTreeWidget::item { padding:3px 0; border:0; }
QTreeWidget::item:selected { background:#223b52; color:#e2f0fc; }
QTreeWidget::item:hover:!selected { background:#1d3042; }
QHeaderView::section { background:#172433; color:#a4b9cf; border:0; padding:5px; }
QTabBar::tab { background:#162332; color:#adc1d5; border:0; border-bottom:2px solid transparent;
 padding:7px 10px; font-size:12px; }
QTabBar::tab:selected { color:#e3f3ff; border-bottom-color:#82cdff; background:#1b2c40; }
QTabWidget::pane { border:0; border-top:1px solid #304052; }
QTabBar { background:#162332; border:0; }
QTabBar::tab:!selected { background:#162332; }
QSplitter::handle { background:#243548; }
QSplitter::handle:hover { background:#74afd8; }
QScrollBar:vertical { width:10px; background:#101925; margin:0; }
QScrollBar:horizontal { height:10px; background:#101925; margin:0; }
QScrollBar::handle {background:#3b5168; min-height:24px; min-width:24px; border-radius:3px;}
QScrollBar::handle:hover {background:#557a9f;}
QScrollBar::add-page, QScrollBar::sub-page {background:none;}
QScrollBar::add-line, QScrollBar::sub-line {height:0; width:0; background:none;}
QToolTip { background:#213449; color:#e5f1ff; border:1px solid #45617f; padding:4px; }
"""


def _panel(name, horizontal=False, padding=0):
    panel = QWidget()
    panel.setObjectName(name)
    panel.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
    layout = (QHBoxLayout if horizontal else QVBoxLayout)(panel)
    layout.setSpacing(6 if horizontal else 0)
    layout.setContentsMargins(padding, padding, padding, padding)
    return panel, layout


def _label(text='', role='sub', *, flex=False):
    item = QLabel(text)
    item.setTextFormat(Qt.TextFormat.PlainText)
    item.setProperty('role', role)
    if flex:
        item.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
    return item


def _rows(headers, name):
    view = QTreeWidget()
    view.setHeaderLabels(headers)
    view.setAccessibleName(name)
    view.setRootIsDecorated(False)
    view.setUniformRowHeights(True)
    view.setHorizontalScrollMode(QTreeWidget.ScrollMode.ScrollPerPixel)
    head = view.header()
    head.setStretchLastSection(False)
    head.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
    for col in range(1, len(headers)):
        head.setSectionResizeMode(col, QHeaderView.ResizeMode.Interactive)
        head.resizeSection(col, 150 if col == 1 else 75)
    return view


def build_workspace(w, runtimes):
    from .project_editor import SourceEditor
    from .project_outline import ProjectOutline
    w.setStyleSheet(_STYLE)
    layout = QVBoxLayout(w)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(0)
    top, bar = _panel('commandBar', True, 8)
    layout.addWidget(top)
    w.explorer_toggle = w._button(bar, '', w._toggle_explorer, 'Show or hide Explorer and Outline')
    w.explorer_toggle.setCheckable(True)
    w.explorer_toggle.setChecked(True)
    w.explorer_toggle.setAccessibleName('Explorer')
    w.explorer_toggle.setIcon(glyph('files'))
    w.explorer_toggle.setFlat(True)
    w.brand = _label('Code', 'title')
    bar.addWidget(w.brand)
    w.projects = QComboBox()
    w.projects.setEditable(True)
    w.projects.setMinimumWidth(100)
    w.projects.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
    w.projects.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
    w.projects.addItem('/work', '')
    w.projects.setAccessibleName('Project folder')
    w.projects.setToolTip('Select a project or enter a folder under /work in the active VM.')
    bar.addWidget(w.projects, 3)
    w.refresh_button = w._button(bar, '', w.refresh, 'Refresh shared files and runtime availability')
    w.refresh_button.setAccessibleName('Refresh')
    w.refresh_button.setIcon(w.style().standardIcon(QStyle.StandardPixmap.SP_BrowserReload))
    w.quick_button = w._button(bar, 'Quick open', w._quick_open, 'Open a saved project file by name or path and optional :line')
    w.quick_button.setObjectName('palette')
    w.quick_button.setIcon(glyph('search'))
    w.quick_button.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
    w.quick_button.setMinimumWidth(111)
    bar.setStretchFactor(w.quick_button, 3)
    pilot, pilot_row = _panel('pilotBar', True)
    pilot_row.setContentsMargins(13, 5, 8, 5)
    pilot_row.setSpacing(10)
    layout.addWidget(pilot)
    w.agent_name = _label('Agent')
    w.agent_name.setObjectName('pilotName')
    w.agent_name.setMaximumWidth(145)
    pilot_row.addWidget(w.agent_name)
    w.agent_badge = _label()
    pilot_row.addWidget(w.agent_badge)
    w.agent_detail = _label('', flex=True)
    pilot_row.addWidget(w.agent_detail, 1)
    w.locate_button = w._button(pilot_row, 'Go to file', w._locate_agent_file,
                                'Follow the latest agent file outside this folder.')
    w.locate_button.hide()
    w.follow = QPushButton('Auto-follow: OFF')
    w.follow.setAutoDefault(False)
    w.follow.setObjectName('autoFollow')
    w.follow.setCheckable(True)
    pilot_row.addWidget(w.follow)
    w.follow.setFixedWidth(w.follow.sizeHint().width() + 3)
    w.retry_button = w._button(pilot_row, 'Retry', w._retry_request,
                               'Retry the last interrupted request from Prompt. This leaves any running preview alone.')
    w.retry_button.setObjectName('retryRequest')
    w.retry_button.hide()
    w.prompt_button = w._button(pilot_row, 'Prompt', w._open_prompt, 'Return to the main Prompt tab. Code stays open.')
    w.prompt_button.setIcon(glyph('prompt'))
    w.prompt_button.setEnabled(callable(getattr(w.parent(), 'open_code_prompt', None)))
    w.runtime = QComboBox()
    w.runtime.setAccessibleName('Project runtime')
    for key, title in runtimes:
        w.runtime.addItem(title, key)
    bar.addWidget(w.runtime)
    w.options_button = w._button(bar, 'Options', w._toggle_options, 'Entry file, arguments, assets and runtime setup')
    w.options_button.setCheckable(True)
    w.run_button = w._button(bar, 'Run', w.launch, 'Launch the saved version in the VM')
    w.run_button.setObjectName('primary')
    w.run_button.setIcon(glyph('run', '#13503d'))
    w.stop_button = w._button(bar, 'Stop', w.stop, 'Stop this run only. Other agent work continues.')
    w.stop_button.setIcon(glyph('stop', '#ff9896'))
    w.options, opts = _panel('options', True, 7)
    opts.addWidget(_label('Entry'))
    w.entry = QComboBox()
    w.entry.setEditable(True)
    w.entry.setAccessibleName('Project entry file')
    w.entry.setToolTip('Entry file relative to the project. Leave blank for the runtime default.')
    w.entry.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
    opts.addWidget(w.entry, 2)
    w.args = QLineEdit()
    w.args.setPlaceholderText('Arguments  ["--debug"]')
    w.args.setAccessibleName('Launch arguments')
    w.args.setToolTip('Optional JSON list of arguments passed directly to the guest runtime.')
    opts.addWidget(w.args, 2)
    w.native = QCheckBox('Window preview')
    w.native.setToolTip('Stream a Python or C++ application window. Pygame and Godot enable this automatically.')
    opts.addWidget(w.native)
    w.assets_button = w._button(opts, 'Assets…', w.choose_assets, 'Include saved artifacts in the next snapshot.')
    w.setup_button = w._button(opts, 'Setup…', w._setup, 'Review or install coding runtimes in the VM.')
    layout.addWidget(w.options)
    w.options.hide()

    w.panes = QSplitter(Qt.Orientation.Horizontal)
    layout.addWidget(w.panes, 1)
    w.sidebar = QSplitter(Qt.Orientation.Vertical)
    w.panes.addWidget(w.sidebar)
    w.sidebar.setMinimumWidth(176)
    side, left = _panel('projectSide')
    w.sidebar.addWidget(side)
    w.sidebar.setCollapsible(0, False)
    w.panes.setCollapsible(0, False)
    header, row = _panel('treeTitle', True, 6)
    row.addWidget(_label('Explorer', 'title'), 1)
    w.file_count = _label()
    row.addWidget(w.file_count)
    w.new_button = w._button(row, '+ File', w.new_file, 'Create a new source file')
    left.addWidget(header)
    w.search = QLineEdit()
    w.search.setPlaceholderText('Search project…')
    w.search.setAccessibleName('Search saved source in this project')
    w.search.setToolTip('Find text in the saved project. Enter to search, Escape to cancel.')
    w.search.setClearButtonEnabled(True)
    w.search.returnPressed.connect(w._search)
    w.search.textEdited.connect(lambda _: w._cancel_search())
    cancel = QShortcut(QKeySequence('Esc'), w.search, activated=w._cancel_search)
    cancel.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
    search_box, search_row = _panel('search', True)
    search_row.setContentsMargins(6, 0, 6, 6)
    search_row.addWidget(w.search)
    left.addWidget(search_box)
    w.files = QTreeWidget()
    w.files.setObjectName('sourceTree')
    w.files.setIconSize(QSize(18, 18))
    w.files.setHeaderLabels(['File', 'Activity'])
    w.files.setHeaderHidden(True)
    w.files.setAccessibleName('Project source files and agent activity')
    w.files.setIndentation(13)
    w.files.setUniformRowHeights(True)
    w.files.header().setStretchLastSection(False)
    w.files.header().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
    w.files.header().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
    w.files.setToolTip('Select a file to pin it. Agent reads, writes and runs appear beside each path.')
    left.addWidget(w.files, 1)
    w.outline = ProjectOutline()
    w.outline.activated.connect(w._outline_jump)
    w.sidebar.addWidget(w.outline)
    w.sidebar.setStretchFactor(0, 2)
    w.sidebar.setStretchFactor(1, 1)

    w.editor_panes = QSplitter(Qt.Orientation.Vertical)
    w.panes.addWidget(w.editor_panes)
    w.deck = QSplitter(Qt.Orientation.Horizontal)
    w.editor_panes.addWidget(w.deck)
    edit, center = _panel('projectDeck')
    w.deck.addWidget(edit)
    w.filebar, buttons = _panel('topBar', True, 5)
    w.file_label = _label('Source', 'sub', flex=True)
    w.file_label.setObjectName('crumb')
    buttons.addWidget(w.file_label, 1)
    w.edit_button = w._button(buttons, 'Edit', w._begin_edit, 'Pin this file and edit it locally. Changes stay in your buffer until you save.')
    w.hold_button = w._button(buttons, 'Hold', w._toggle_hold, 'Reserve this file until released or closed. This may pause agent tools that write back a whole workspace. External editors can still change files.')
    w.hold_button.setCheckable(True)
    w.reload_button = w._button(buttons, 'Reload', w.reload_file, 'Review the latest shared file. Unsaved edits prompt first.')
    w.save_button = w._button(buttons, 'Save', w.save, 'Save only if the shared file is unchanged. Ctrl/Cmd+S.')
    center.addWidget(w.filebar)
    w.conflict = _label()
    w.conflict.setWordWrap(True)
    w.conflict.setStyleSheet('color:#f8c477; padding:5px;')
    w.conflict.hide()
    center.addWidget(w.conflict)
    w.welcome, start = _panel('codeStart', padding=10)
    start.addStretch()
    icon = _label()
    icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
    icon.setPixmap(glyph('code', '#82cdff').pixmap(QSize(40, 40)))
    start.addWidget(icon)
    start.addSpacing(10)
    w.welcome_title = _label()
    w.welcome_title.setObjectName('startTitle')
    w.welcome_detail = _label()
    for item in (w.welcome_title, w.welcome_detail):
        item.setWordWrap(True)
        item.setAlignment(Qt.AlignmentFlag.AlignCenter)
        item.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        start.addWidget(item)
        start.addSpacing(6)
    start.addSpacing(8)
    actions = QHBoxLayout()
    actions.setSpacing(8)
    actions.addStretch()
    w.start_open = w._button(actions, 'Open file', w._quick_open, w.quick_button.toolTip())
    w._button(actions, 'View activity', lambda: w._show_output(w.activity), 'Show recent tool operations.')
    actions.addStretch()
    start.addLayout(actions)
    start.addStretch()
    center.addWidget(w.welcome, 1)
    w.docs = QTabWidget()
    w.docs.setMovable(True)
    w.docs.setDocumentMode(True)
    w.docs.setUsesScrollButtons(True)
    w.docs.setElideMode(Qt.TextElideMode.ElideNone)
    w.docs.tabBar().setDrawBase(False)
    w.docs.setAccessibleName('Open source files')
    center.addWidget(w.docs, 1)
    w.draft = SourceEditor()
    w.draft.setReadOnly(True)
    w.draft.setAccessibleName('Pending agent write, not saved')
    center.addWidget(w.draft, 1)
    w.draft.hide()
    w.draft.cursorPositionChanged.connect(w._cursor_changed)
    w._blank_editor()
    w.docs.currentChanged.connect(w._tab_changed)
    w.docs.tabCloseRequested.connect(w._close_tab)
    w.docs.tabBarClicked.connect(lambda _: w._pin())

    w.preview_page, preview = _panel('projectPreview')
    w.deck.addWidget(w.preview_page)
    title, controls = _panel('topBar', True, 5)
    controls.addWidget(_label('Preview', 'title'))
    w.preview_version = _label('', flex=True)
    controls.addWidget(w.preview_version, 1)
    w.popout_button = w._button(controls, 'Pop out', w.popout, 'Move this live view to its own window.')
    preview.addWidget(title)
    w.preview_dock = QVBoxLayout()
    w.preview_dock.setContentsMargins(0, 0, 0, 0)
    preview.addLayout(w.preview_dock, 1)
    w.preview_panel, w.preview_layout = _panel('projectPanel')
    w.preview_dock.addWidget(w.preview_panel)
    w.detached = _label('Preview open in another window.')
    w.detached.setAlignment(Qt.AlignmentFlag.AlignCenter)
    w.preview_dock.addWidget(w.detached)
    w.detached.hide()
    w.preview_controls, controls = _panel('topBar', True, 5)
    w.display_label = _label('', flex=True)
    w.display_label.setWordWrap(True)
    controls.addWidget(w.display_label, 1)
    w.takeover_button = w._button(controls, 'Take control', w._toggle_input, 'Switch guest keyboard and mouse control. Watching stays available.')
    w.reconnect_button = w._button(controls, 'Reconnect', w._reconnect, 'Reconnect the viewer without restarting the project.')
    w.preview_layout.addWidget(w.preview_controls)
    w.preview_controls.hide()
    w.preview_message = _label('Run a windowed app or site here.\nYou can also join a live run.')
    w.preview_message.setWordWrap(True)
    w.preview_message.setAlignment(Qt.AlignmentFlag.AlignCenter)
    w.preview_layout.addWidget(w.preview_message, 1)

    w.tabs = QTabWidget()
    w.tabs.setDocumentMode(True)
    w.tabs.tabBar().setDrawBase(False)
    w.tabs.setUsesScrollButtons(True)
    w.output = w._text_view('Run output appears here.')
    w.output.setMaximumBlockCount(5000)
    w.tabs.addTab(w.output, 'Console')
    w.problems = _rows(['Diagnostic', 'Location'], 'Problems')
    w.problems.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
    w.problems.customContextMenuRequested.connect(w._problem_menu)
    w.problems.setToolTip('Select a location to open the file. Right-click to ask about a diagnostic.')
    w.tests_view = _rows(['Test output', 'Run'], 'Observed tests')
    w.changes = w._text_view('Changes to the selected file appear here.')
    w.activity = _rows(['Operation', 'File', 'Time'], 'Agent activity')
    w.matches = _rows(['Match', 'Location'], 'Search results')
    for page, title in ((w.problems, 'Problems'), (w.changes, 'Changes'), (w.tests_view, 'Tests'),
                        (w.activity, 'Activity'), (w.matches, 'Search')):
        w.tabs.addTab(page, title)
        if page is not w.changes:
            page.itemActivated.connect(w._open_location)
            page.itemClicked.connect(w._open_location)
    w.tabs.setTabVisible(w.tabs.indexOf(w.matches), False)
    checks_page, checks_layout = _panel('projectChecks')
    w.checks = w._text_view('Runtime availability and launch results appear here.')
    checks_layout.addWidget(w.checks)
    w.share_ide = QCheckBox('Let the agent inspect saved editor changes')
    w.share_ide.setToolTip('Local MCP · read only. Share saved filenames and changes in this checkout. '
                          'Uncheck or close Code to block future reads. Earlier reviews may remain in task history. '
                          'Only you can apply checkout changes.')
    w.share_ide.toggled.connect(w._share_checkout)
    w.share_ide.hide()
    checks_layout.addWidget(w.share_ide)
    w.review_ide_button = w._button(checks_layout, 'Review editor changes', w.review_ide, 'Review a VM Apps editor checkout before applying changes.')
    w.review_ide_button.setEnabled(False)
    w.stop_ide_button = w._button(checks_layout, 'Stop editor', w._stop_editor, 'Stop the separate checkout without applying changes.')
    w.tabs.addTab(checks_page, 'Runtimes')
    w.editor_panes.addWidget(w.tabs)
    for pane, sizes in ((w.panes, [259, 1021]), (w.sidebar, [450, 250]), (w.editor_panes, [545, 190]), (w.deck, [624, 434])):
        pane.setHandleWidth(4)
        pane.setSizes(sizes)
    w.panes.setStretchFactor(1, 1)
    w.deck.setStretchFactor(0, 1)
    w.editor_panes.setStretchFactor(0, 1)
    w.deck.setStretchFactor(1, 1)
    w.editor_panes.setStretchFactor(1, 1)
    w.panes.setStretchFactor(0, 0)
    w.panes.setCollapsible(1, False)
    w.editor_panes.setCollapsible(0, False)
    w.deck.setCollapsible(0, False)
    footer, row = _panel('codeFoot', True, 5)
    w.status = _label('Opening workspace…', flex=True)
    w.status.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    row.addWidget(w.status, 3)
    w.run_label = _label('No running project', flex=True)
    w.run_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    row.addWidget(w.run_label, 2)
    w.position = _label()
    w.position.setObjectName('sourcePosition')
    row.addWidget(w.position)
    w.live_picker = QComboBox()
    w.live_picker.setAccessibleName('Live runs')
    w.live_picker.setMaximumWidth(260)
    w.live_picker.setToolTip('Join a live project to watch or play. Shared source and unsaved edits stay open.')
    w.live_picker.activated.connect(w._join_selected)
    w.live_picker.hide()
    w.console_toggle = w._button(row, '', w._toggle_console, 'Show or hide the output panel')
    w.console_toggle.setAccessibleName('Output panel')
    w.console_toggle.setIcon(glyph('console'))
    w.console_toggle.setCheckable(True)
    w.console_toggle.setChecked(True)
    w.console_toggle.setFlat(True)
    row.addWidget(w.live_picker)
    w.preview_toggle = w._button(row, 'Preview', w._toggle_preview, 'Show or hide the preview pane')
    w.preview_toggle.setCheckable(True)
    w.preview_toggle.setChecked(False)
    w.preview_page.hide()
    layout.addWidget(footer)
    w.projects.activated.connect(w._choose_project)
    w.projects.lineEdit().returnPressed.connect(w._choose_project)
    w.files.currentItemChanged.connect(w._selected)
    w.files.itemClicked.connect(lambda item, col: w._pin() if item.data(0, Qt.ItemDataRole.UserRole) else None)
    w.runtime.currentIndexChanged.connect(w._runtime_changed)
    w.native.toggled.connect(w._buttons)
    QShortcut(QKeySequence('Ctrl+Shift+F'), w, activated=w._focus_search)
    QShortcut(QKeySequence('Ctrl+P'), w, activated=w._quick_open)
    QShortcut(QKeySequence('Ctrl+B'), w, activated=w.explorer_toggle.click)
    QShortcut(QKeySequence('Ctrl+J'), w, activated=w.console_toggle.click)
    QShortcut(QKeySequence('F5'), w, activated=w.run_button.click)
    QShortcut(QKeySequence.StandardKey.Close, w, activated=lambda: w._close_tab(w.docs.currentIndex()))
    w.follow.toggled.connect(w._toggle_follow)
    w.follow.setChecked(True)
    w._show_agent_status()
    for widget in w.findChildren(QWidget):
        if widget.toolTip():
            widget.setToolTipDuration(18000)
