"""Bounded Qt display for local visual-agent trials; no model or environment work."""
from __future__ import annotations

import json
import math
from pathlib import Path

from PyQt6.QtCore import Qt, QUrl, pyqtSignal
from PyQt6.QtGui import QDesktopServices, QPixmap
from PyQt6.QtWidgets import (QComboBox, QDialog, QFileDialog, QFrame, QGridLayout, QHBoxLayout, QHeaderView,
    QLabel, QMessageBox, QPushButton, QSpinBox, QSplitter, QTableWidget, QTableWidgetItem,
    QScrollArea, QSizePolicy, QTabWidget, QToolButton, QVBoxLayout, QWidget)

from .llamampere_runtime import MODEL_ID as MODEL_27B
from .config import DATA
from .visual_level_stats import compare_levels, derive_level_results

MODEL_9B = 'qwen35-9b-q4'
OFFICIAL_ENVIRONMENTS = 'official-server-catalog'
REHEARSAL_ENVIRONMENTS = 'cached-rehearsal-catalog'
ARC_SCORE_NOTE = ('Local reproduction of published ARC-AGI RHAE scoring using the public cached '
                  'game baseline. Not an official verified leaderboard score.')


def _percentage(value):
    return f'{value:.2f}%' if type(value) in (int, float) and math.isfinite(value) else 'Unavailable'


def _number(value, *, seconds=False):
    if type(value) not in (int, float) or not math.isfinite(value):
        return 'Unavailable'
    return f'{value:.1f} s' if seconds else f'{value:g}'


def arc_score_display(row):
    score = row.get('arc_score') or {}
    value = _percentage(score.get('score_percent')) if score.get('status') == 'available' else 'Unavailable'
    details = [ARC_SCORE_NOTE]
    if score.get('methodology_version'):
        details.append('Methodology: ' + str(score['methodology_version']))
    provisional = row.get('outcome') in ('error', 'incomplete') or score.get('provisional') is True
    if provisional:
        if value != 'Unavailable':
            value += ' · provisional'
        details.append('Provisional: this attempt did not finish normally; interpret its partial score accordingly.')
    if value == 'Unavailable':
        details.append('No usable baseline/score was recorded. Unavailable is not zero.')
    if isinstance(score.get('caveats'), list):
        details.extend(str(note) for note in score['caveats'])
    return value, '\n'.join(details)


class TrialFrame(QLabel):
    def __init__(self, parent=None):
        super().__init__('Current observation appears here', parent)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(280, 280)
        self.setStyleSheet('background: #090D15; border: 1px solid #354057; border-radius: 8px;')
        self._source = QPixmap()

    def set_frame(self, png):
        image = QPixmap()
        if image.loadFromData(png, 'PNG'):
            self._source = image
            self._fit()

    def _fit(self):
        if not self._source.isNull():
            self.setPixmap(self._source.scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio,
                                              Qt.TransformationMode.FastTransformation))

    def resizeEvent(self, event):
        self._fit()
        super().resizeEvent(event)


class ManageTrialSetsDialog(QDialog):
    def __init__(self, parent, root, on_deleted):
        super().__init__(parent)
        self.root, self.on_deleted = root, on_deleted
        self.setWindowTitle('Manage saved trials')
        self.resize(900, 460)
        layout = QVBoxLayout(self)
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(['Saved run', 'Models', 'Status', 'Attempts', 'Trial ID'])
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QTableWidget.SelectionMode.ExtendedSelection)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.verticalHeader().hide()
        layout.addWidget(self.table, 1)
        self.note = QLabel('Select completed or stopped trial sets. Running and unreadable sets are protected.')
        self.note.setTextFormat(Qt.TextFormat.PlainText)
        self.note.setWordWrap(True)
        layout.addWidget(self.note)
        controls = QHBoxLayout()
        controls.addStretch()
        self.delete_button = QPushButton('Delete selected…')
        self.delete_button.setToolTip('Review a confirmation before permanently deleting selected saved reports and frames. Running or unreadable sets are protected.')
        self.delete_button.clicked.connect(self.delete_selected)
        controls.addWidget(self.delete_button)
        close = QPushButton('Close')
        close.clicked.connect(self.accept)
        controls.addWidget(close)
        layout.addLayout(controls)
        self.table.itemSelectionChanged.connect(lambda: self.delete_button.setEnabled(bool(self.selected())))
        for widget in self.findChildren(QWidget):
            if widget.toolTip():
                widget.setToolTipDuration(15000)
        self.reload()

    def selected(self):
        return [self.table.item(index.row(), 0).data(Qt.ItemDataRole.UserRole)
                for index in self.table.selectionModel().selectedRows()]

    def reload(self):
        from .visual_trial_files import list_trial_sets
        self.table.setRowCount(0)
        self.delete_button.setEnabled(False)
        try:
            rows = list_trial_sets(self.root)
        except (OSError, ValueError) as exc:
            self.note.setText(str(exc))
            return
        for index, row in enumerate(rows):
            self.table.insertRow(index)
            stamp = row['timestamp']
            stamp = f'{stamp[:4]}-{stamp[4:6]}-{stamp[6:8]} {stamp[9:11]}:{stamp[11:13]}:{stamp[13:15]} UTC'
            for column, value in enumerate((stamp, ', '.join(row['models']), row['status'], row['attempts'], row['run_id'])):
                item = QTableWidgetItem(str(value))
                item.setData(Qt.ItemDataRole.UserRole, row['run_id'])
                item.setToolTip(row.get('reason', ''))
                if not row['deletable']:
                    item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsSelectable & ~Qt.ItemFlag.ItemIsEnabled)
                self.table.setItem(index, column, item)

    def delete_selected(self):
        from .visual_trial_files import deletion_preview, delete_trial_sets
        if self.parent()._running:
            self.note.setText('Stop the trial before managing saved results.')
            return
        names = self.selected()
        if not names:
            return
        try:
            preview = deletion_preview(names, self.root)
            text = (f"Permanently delete {preview['run_count']} selected trial sets containing "
                    f"{preview['file_count']} files ({preview['bytes'] / 1024**2:.2f} MiB)?\n\n"
                    'Only these saved trial reports, frames, and their matching status pointer will be removed.')
            if QMessageBox.question(self, 'Delete saved trials', text, QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                                    QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes:
                return
            if self.parent()._running:
                raise ValueError('A trial started; deletion was cancelled.')
            result = delete_trial_sets(names, self.root, confirmation_sha256=preview['confirmation_sha256'])
            self.on_deleted(result['deleted'])
            self.note.setText(f"Deleted {len(result['deleted'])} trial sets.")
        except (OSError, ValueError) as exc:
            self.note.setText(str(exc))
        self.reload()


class VisualTrialsView(QDialog):
    run_requested = pyqtSignal(dict)
    pause_requested = pyqtSignal(bool)
    stop_requested = pyqtSignal()
    resume_projects_requested = pyqtSignal()

    def __init__(self, parent=None, *, current_model=MODEL_27B):
        super().__init__(parent)
        self.setWindowTitle('Pandora · Visual trials')
        self.resize(1120, 800)
        self.setMinimumSize(800, 620)
        previous_results = DATA / 'visual_trials' / 'runs'
        self.output_dir = str(previous_results.resolve()) if previous_results.is_dir() else ''
        self.results = []
        self.level_results = []
        self._level_indices = {}
        self._preferred_model = current_model
        self._model_user_changed = False
        self._available_models = None
        self._running = False
        self._practice_options = None
        self.setObjectName('visualTrials')
        self.setStyleSheet('''
            QDialog#visualTrials { background: #0b1019; color: #edf2fa; }
            QDialog#visualTrials QLabel { color: #edf2fa; background: transparent; }
            QDialog#visualTrials QLabel[muted="true"] { color: #9aa8be; }
            QDialog#visualTrials QFrame[panel="true"] {
                background: #121b29; border: 1px solid #2b374c; border-radius: 9px;
            }
            QDialog#visualTrials QTabWidget::pane { border: 0; }
            QDialog#visualTrials QTabBar::tab {
                background: transparent; color: #9aa8be; padding: 11px 22px;
                border-bottom: 2px solid transparent;
            }
            QDialog#visualTrials QTabBar::tab:selected { color: #edf2fa; border-bottom-color: #ee4259; }
            QDialog#visualTrials QComboBox, QDialog#visualTrials QSpinBox,
            QDialog#visualTrials QPushButton, QDialog#visualTrials QToolButton {
                color: #edf2fa; background: #192436; border: 1px solid #35445c;
                border-radius: 6px; padding: 7px 10px; min-height: 20px;
            }
            QDialog#visualTrials QPushButton:hover, QDialog#visualTrials QToolButton:hover {
                border-color: #74afff; background: #20314a;
            }
            QDialog#visualTrials QPushButton:disabled, QDialog#visualTrials QComboBox:disabled,
            QDialog#visualTrials QSpinBox:disabled { color: #6e7c92; background: #131b28; }
            QDialog#visualTrials QPushButton[primary="true"] { background: #a72f48; border-color: #d64761; }
            QDialog#visualTrials QPushButton[primary="true"]:disabled { background: #33232d; border-color: #48333e; }
            QDialog#visualTrials QScrollArea { background: transparent; border: 0; }
            QDialog#visualTrials QTableWidget {
                background: #101824; color: #edf2fa; gridline-color: #2b374c;
                border: 1px solid #2b374c; alternate-background-color: #151f2e;
                selection-background-color: #2b4265;
            }
            QDialog#visualTrials QHeaderView::section {
                background: #1a2638; color: #bdcbe0; border: 0; padding: 8px;
            }
        ''')
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 16, 20, 14)
        layout.setSpacing(12)
        title = self._label('Visual trials')
        title.setStyleSheet('font-size: 22px; font-weight: 600;')
        layout.addWidget(title)
        self.mode = QComboBox()
        self.mode.addItem('Local practice', False)
        self.mode.addItem('Offline rehearsal', 'rehearsal')
        self.mode.addItem('Competition protocol · online', True)
        self.mode.setToolTip('Rehearsal uses all cached games offline without an API key; it is not the official service. '
            'Online mode uses all official server environments and one shared scorecard. '
            'Model inference stays local. This uses Harley\'s custom harness, not an ARC-verified standard evaluation; '
            'prior public-game development is not held-out evidence. '
            'Set ARC_API_KEY in Pandora\'s host environment before launching it. '
            'Service errors do not fall back to local practice. No run starts automatically.')
        self.model = QComboBox()
        self.model.addItem('27B · llamAmpere', (MODEL_27B,))
        self.model.addItem('9B · Qwen', (MODEL_9B,))
        self.model.addItem('Compare 27B + 9B', (MODEL_27B, MODEL_9B))
        self.model.setToolTip('Choose from locally cached vision models supported by the trial runtime. Models need their matching cached vision components; selecting one does not download weights.')
        self.model.activated.connect(self._model_selected)
        if current_model == MODEL_9B:
            self.model.setCurrentIndex(1)
        self.environment = QComboBox()
        self.environment.addItem('LS20', 'ls20')
        self.environment.setToolTip('Local interactive environment. The agent sees frames and available actions only.')
        self.episodes = QSpinBox()
        self.episodes.setRange(1, 10000)
        self.episodes.setValue(10)
        self.episodes.setSuffix(' attempts / model')
        self.episodes.setToolTip('Number of full game attempts requested per selected model. Level attempts and individual moves are recorded separately.')
        self.max_actions = QSpinBox()
        self.max_actions.setRange(0, 2147483647)
        self.max_actions.setSpecialValueText('Unlimited moves')
        self.max_actions.setSuffix(' moves / attempt')
        self.max_actions.setToolTip('Optional experiment cutoff, not a model capability limit. Zero leaves play unlimited.')
        self.learning = QComboBox()
        self.learning.addItem('Fresh attempts', False)
        self.learning.addItem('Carry notes + feedback', True)
        self.learning.setToolTip('Carry the agent\'s notes, final image and execution feedback between attempts in the same batch, model, and game. '
            'A new batch starts fresh. Pending actions are never replayed. Fresh attempts clear this evidence. '
            'Carrying experience is a learning experiment, not independent attempts.')
        self.seed = QSpinBox()
        self.seed.setRange(0, 2147483647)
        self.run_button = QPushButton('Run trials')
        self.run_button.setProperty('primary', True)
        self.run_button.setToolTip('Start a new trial batch with these settings. Project work is held while the trials run; saved projects and results remain available.')
        self.run_button.clicked.connect(lambda: self.run_requested.emit(self.configuration()))
        self.pause_button = QPushButton('Pause')
        self.pause_button.setCheckable(True)
        self.pause_button.setToolTip('Pause after the current decision finishes without resetting the game. Click again to continue.')
        self.pause_button.toggled.connect(self._pause)
        self.stop_button = QPushButton('Stop')
        self.stop_button.setToolTip('Request cancellation of this trial batch and keep recorded results. Unfinished play is not counted as a completed game; project work remains paused.')
        self.stop_button.clicked.connect(self.stop_requested.emit)
        self.status = self._label('Ready · no trials start automatically')
        self.status.setWordWrap(True)
        self.status.setStyleSheet('font-size: 14px; font-weight: 600;')
        self.counters = self._label('')
        self.counters.setWordWrap(True)
        self.counters.setProperty('muted', True)
        self.clock = self._label('')
        self.clock.setProperty('muted', True)
        self.level_progress = self._label('Level progress will appear after the first observation.')
        self.level_progress.setWordWrap(True)
        status_panel, status_layout = self._panel()
        status_row = QHBoxLayout()
        status_row.addWidget(self.status, 1)
        status_row.addWidget(self.clock)
        status_layout.addLayout(status_row)
        self.recovery_details = self._label('')
        self.recovery_details.setWordWrap(True)
        self.recovery_details.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.recovery_details.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.recovery_details.setStyleSheet('color: #ffd08b;')
        self.recovery_box = QScrollArea()
        self.recovery_box.setWidgetResizable(True)
        self.recovery_box.setWidget(self.recovery_details)
        self.recovery_box.setMaximumHeight(100)
        self.recovery_box.setMinimumHeight(56)
        self.recovery_box.hide()
        status_layout.addWidget(self.recovery_box)
        layout.addWidget(status_panel)

        self.tabs = QTabWidget()
        self.setup_page, self.watch_page, self.results_page = QWidget(), QWidget(), QWidget()
        self.tabs.addTab(self.setup_page, 'Set up')
        self.tabs.addTab(self.watch_page, 'Watch')
        self.tabs.addTab(self.results_page, 'Results')
        layout.addWidget(self.tabs, 1)

        setup_layout = QVBoxLayout(self.setup_page)
        setup_layout.setContentsMargins(0, 10, 0, 0)
        setup_scroll = QScrollArea()
        setup_scroll.setWidgetResizable(True)
        setup_content = QWidget()
        setup_content.setStyleSheet('background: transparent;')
        setup_scroll.setWidget(setup_content)
        setup_layout.addWidget(setup_scroll)
        setup_columns = QHBoxLayout(setup_content)
        setup_columns.setContentsMargins(0, 0, 0, 0)
        setup_columns.setSpacing(16)
        form_panel, form = self._panel()
        self.protocol_note = self._label('')
        self.protocol_note.setWordWrap(True)
        self.protocol_note.setProperty('muted', True)
        form.addWidget(self._field('Protocol', self.mode))
        form.addWidget(self.protocol_note)
        grid = QGridLayout()
        grid.setHorizontalSpacing(18)
        grid.setVerticalSpacing(14)
        grid.addWidget(self._field('Vision-capable model', self.model), 0, 0)
        grid.addWidget(self._field('Game catalog', self.environment), 0, 1)
        grid.addWidget(self._field('Full attempts', self.episodes), 1, 0)
        grid.addWidget(self._field('Memory between attempts', self.learning), 1, 1)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)
        form.addLayout(grid)
        self.memory_note = self._label('')
        self.memory_note.setWordWrap(True)
        self.memory_note.setProperty('muted', True)
        form.addWidget(self.memory_note)
        self.advanced_toggle = QToolButton()
        self.advanced_toggle.setText('Advanced settings')
        self.advanced_toggle.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.advanced_toggle.setArrowType(Qt.ArrowType.RightArrow)
        self.advanced_toggle.setCheckable(True)
        self.advanced_toggle.setToolTip('Optional move cutoff and local environment seed. Settings keep their values when this section is collapsed.')
        form.addWidget(self.advanced_toggle, 0, Qt.AlignmentFlag.AlignLeft)
        self.advanced_panel = QWidget()
        advanced = QHBoxLayout(self.advanced_panel)
        advanced.setContentsMargins(0, 0, 0, 0)
        advanced.addWidget(self._field('Optional move cutoff', self.max_actions), 1)
        advanced.addWidget(self._field('Local seed', self.seed), 1)
        self.advanced_panel.hide()
        self.advanced_toggle.toggled.connect(self._toggle_advanced)
        form.addWidget(self.advanced_panel)
        form.addStretch()
        setup_columns.addWidget(form_panel, 3)
        summary_panel, summary = self._panel()
        summary_title = self._label('At a glance')
        summary_title.setStyleSheet('font-weight: 600; font-size: 15px;')
        summary.addWidget(summary_title)
        self.setup_summary = self._label('')
        self.setup_summary.setWordWrap(True)
        summary.addWidget(self.setup_summary)
        reproducibility = self._label('Hardware, engine, model and inference settings are saved with each run.')
        reproducibility.setWordWrap(True)
        reproducibility.setProperty('muted', True)
        reproducibility.setToolTip('Saved benchmark metadata records the actual configuration used by the runner. Changing display tabs does not change a run or its protocol.')
        summary.addWidget(reproducibility)
        summary.addStretch()
        setup_columns.addWidget(summary_panel, 1)

        watch = QVBoxLayout(self.watch_page)
        watch.setContentsMargins(0, 10, 0, 0)
        watch.addWidget(self.counters)
        metrics = QHBoxLayout()
        self.level_metrics = {}
        for key, caption in (('level', 'Level'), ('total_actions', 'Inputs this level'),
                             ('inference_seconds', 'Inference this level'), ('elapsed_seconds', 'Elapsed this level')):
            card, column = self._panel()
            label = self._label(caption)
            label.setProperty('muted', True)
            value = self._label('—')
            value.setStyleSheet('font-size: 19px; font-weight: 600;')
            value.setToolTip('Measured for the current level attempt. Inputs include resets. Inference is charged to the level where planning began; elapsed time includes pauses and recovery.')
            column.addWidget(label)
            column.addWidget(value)
            self.level_metrics[key] = value
            metrics.addWidget(card, 1)
        watch.addLayout(metrics)
        split = QSplitter(Qt.Orientation.Horizontal)
        self.frame = TrialFrame()
        self.frame.setToolTip('Latest actual environment observation. Pixels are scaled without smoothing; opening this view does not request another model analysis.')
        split.addWidget(self.frame)
        right = QWidget()
        side = QVBoxLayout(right)
        side.setContentsMargins(8, 0, 0, 0)
        side.addWidget(self.level_progress)
        activity_title = self._label('Current decision')
        activity_title.setProperty('muted', True)
        side.addWidget(activity_title)
        decision_scroll = QScrollArea()
        decision_scroll.setWidgetResizable(True)
        decision_content = QWidget()
        decision_content.setStyleSheet('background: transparent;')
        decision_layout = QVBoxLayout(decision_content)
        decision_layout.setContentsMargins(0, 0, 8, 0)
        self.action = self._label('')
        self.action.setWordWrap(True)
        self.action.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.action.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.action.setToolTip('The selected action or checkpoint and the agent’s public explanation. This display does not modify the agent request or its memory.')
        decision_layout.addWidget(self.action)
        decision_layout.addStretch()
        decision_scroll.setWidget(decision_content)
        side.addWidget(decision_scroll, 1)
        split.addWidget(right)
        split.setSizes([640, 360])
        watch.addWidget(split, 1)

        results_layout = QVBoxLayout(self.results_page)
        results_layout.setContentsMargins(0, 10, 0, 0)
        self.totals = self._label('')
        self.totals.setWordWrap(True)
        self.totals.setToolTip(ARC_SCORE_NOTE)
        results_layout.addWidget(self.totals)
        self.table = QTableWidget(0, 9)
        self.table.setHorizontalHeaderLabels(['Model', 'Game', 'Try', 'Outcome', 'Moves', 'Time', 'Inference', 'Environment', 'ARC RHAE (local)'])
        self.table.horizontalHeaderItem(8).setToolTip(ARC_SCORE_NOTE)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.verticalHeader().hide()
        self.level_table = self._data_table(['Level', 'Level try', 'Outcome', 'Moves', 'Resets', 'Inputs',
            'Inference', 'Elapsed', 'Decisions', 'Environment', 'Game try', 'Model', 'Game'])
        self.level_table.setToolTip('Inputs include RESET. Inference is charged once to the level where planning began. '
            'Elapsed time includes pauses and recovery. Unknown measurements remain unavailable.')
        self.level_benchmarks = self._data_table(['Level', 'Tries', 'Completed', 'Mean inputs', 'Best inputs',
            'Mean inference', 'Mean elapsed', 'Reset tries', 'Losses', 'Incomplete', 'Errors', 'Model', 'Game'])
        self.level_benchmarks.setToolTip('Local experiment statistics. Means and best inputs include completed level attempts only; '
            'These are separate from published ARC RHAE scoring.')
        self.result_tabs = QTabWidget()
        self.result_tabs.addTab(self.level_table, 'Level attempts')
        self.result_tabs.addTab(self.level_benchmarks, 'Level benchmarks')
        self.result_tabs.addTab(self.table, 'Game attempts / ARC score')
        results_layout.addWidget(self.result_tabs, 1)
        scoring_note = self._label('Technical errors and incomplete attempts are separate from game losses. Local scores are not verified leaderboard results.')
        scoring_note.setWordWrap(True)
        scoring_note.setProperty('muted', True)
        scoring_note.setToolTip(ARC_SCORE_NOTE)
        results_layout.addWidget(scoring_note)
        files = QHBoxLayout()
        files.addStretch()
        self.hold = self._label('')
        self.hold.setProperty('muted', True)
        self.hold.setWordWrap(True)
        self.files_button = QPushButton('Results folder')
        self.files_button.setToolTip('Open the saved trial folder containing reports, observations and benchmark metadata.')
        self.files_button.clicked.connect(self.open_results)
        files.addWidget(self.files_button)
        self.load_button = QPushButton('Open saved run…')
        self.load_button.setToolTip('Load a saved run for inspection. This does not start or replay the trial.')
        self.load_button.clicked.connect(self.choose_saved_run)
        files.addWidget(self.load_button)
        self.manage_button = QPushButton('Manage trials')
        self.manage_button.setToolTip('Browse saved trial sets and remove selected stopped or completed sets after confirmation.')
        self.manage_button.clicked.connect(self.manage_trials)
        files.addWidget(self.manage_button)
        results_layout.addLayout(files)
        footer = QHBoxLayout()
        footer.addWidget(self.hold, 1)
        for widget in (self.run_button, self.pause_button, self.stop_button):
            footer.addWidget(widget)
        self.resume_button = QPushButton('Resume projects')
        self.resume_button.clicked.connect(self.resume_projects_requested.emit)
        self.resume_button.setToolTip('Release the trial hold and resume configured project work. Existing agenda and files are preserved.')
        footer.addWidget(self.resume_button)
        layout.addLayout(footer)
        self.mode.currentIndexChanged.connect(self._mode_changed)
        for widget in (self.model, self.environment, self.learning):
            widget.currentIndexChanged.connect(self._update_setup_summary)
        self.episodes.valueChanged.connect(self._update_setup_summary)
        for widget in self.findChildren(QWidget):
            if widget.toolTip():
                widget.setToolTipDuration(15000)
        self.set_running(False)

    @staticmethod
    def _panel():
        panel = QFrame()
        panel.setProperty('panel', True)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(12)
        return panel, layout

    def _field(self, caption, widget):
        field = QWidget()
        layout = QVBoxLayout(field)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        label = self._label(caption)
        label.setProperty('muted', True)
        label.setBuddy(widget)
        label.setToolTip(widget.toolTip())
        widget.setAccessibleName(caption)
        widget.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        layout.addWidget(label)
        layout.addWidget(widget)
        return field

    def _toggle_advanced(self, expanded):
        self.advanced_panel.setVisible(expanded)
        self.advanced_toggle.setArrowType(Qt.ArrowType.DownArrow if expanded else Qt.ArrowType.RightArrow)

    def _update_setup_summary(self, *_args):
        mode = self.mode.currentData()
        self.protocol_note.setText(
            'Official online environments and one shared scorecard. Requires ARC_API_KEY; no local fallback.' if mode is True else
            'Fresh evaluation across cached games. Offline rehearsal is not an official server submission.' if mode == 'rehearsal' else
            'Choose a cached game and independent or learning attempts. Results describe a local experiment.')
        carry = not mode and bool(self.learning.currentData())
        self.memory_note.setText(
            'Carries notes and feedback between full attempts in this batch, model and game.' if carry else
            'Each full attempt starts fresh. Experience within the current attempt is retained.')
        self.setup_summary.setText(
            f'{self.mode.currentText()}\n\n'
            f'{1 if mode else self.episodes.value()} full attempts / model\n'
            f'{"Carry notes + feedback" if carry else "Fresh attempts"}\n\n'
            'Model inference: local\n'
            f'Environment: {"online service" if mode is True else "local cache"}\n\n'
            'Project work pauses during trials.\nRun trials starts a new batch.')

    @staticmethod
    def _label(text):
        item = QLabel(text)
        item.setTextFormat(Qt.TextFormat.PlainText)
        return item

    @staticmethod
    def _data_table(headers):
        table = QTableWidget(0, len(headers))
        table.setHorizontalHeaderLabels(headers)
        table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        table.horizontalHeader().setStretchLastSection(True)
        table.verticalHeader().hide()
        return table

    def _pause(self, paused):
        self.pause_button.setText('Resume trial' if paused else 'Pause')
        self.pause_requested.emit(paused)

    def _model_selected(self, _index):
        self._model_user_changed = True
        self._refresh_control_modes()

    def _mode_changed(self, _index):
        competition = bool(self.mode.currentData())
        if competition:
            if self._practice_options is None:
                self._practice_options = (self.episodes.value(), self.max_actions.value(),
                                          self.learning.currentIndex(), self.environment.currentData(),
                                          tuple(self.model.currentData() or ()))
            self.episodes.setValue(1)
            self.max_actions.setValue(0)
            self.learning.setCurrentIndex(0)
            for identifier in (OFFICIAL_ENVIRONMENTS, REHEARSAL_ENVIRONMENTS):
                index = self.environment.findData(identifier)
                if index >= 0:
                    self.environment.removeItem(index)
            online = self.mode.currentData() is True
            self.environment.addItem('All official games (online)' if online else 'All cached games (offline)',
                                     OFFICIAL_ENVIRONMENTS if online else REHEARSAL_ENVIRONMENTS)
            self.environment.setCurrentIndex(self.environment.count() - 1)
            self.status.setText(('Competition Mode' if online else 'Offline rehearsal')
                                + ' · select one model and click Run trials when ready')
        elif not competition and self._practice_options is not None:
            repetitions, actions, learning, environment, model = self._practice_options
            self._practice_options = None
            for identifier in (OFFICIAL_ENVIRONMENTS, REHEARSAL_ENVIRONMENTS):
                index = self.environment.findData(identifier)
                if index >= 0:
                    self.environment.removeItem(index)
            self.episodes.setValue(repetitions)
            self.max_actions.setValue(actions)
            self.learning.setCurrentIndex(learning)
            index = self.environment.findData(environment)
            if index >= 0:
                self.environment.setCurrentIndex(index)
            index = self.model.findData(model)
            if index >= 0:
                self.model.setCurrentIndex(index)
            self.status.setText('Local practice · no trials start automatically')
        self._refresh_control_modes()

    def _refresh_control_modes(self):
        competition = bool(self.mode.currentData())
        self.mode.setEnabled(not self._running)
        self.model.setEnabled(not self._running)
        for widget in (self.environment, self.episodes, self.max_actions, self.learning):
            widget.setEnabled(not self._running and not competition)
        online = self.mode.currentData() is True
        self.seed.setEnabled(not self._running and not online)
        for index in range(self.model.count()):
            identifiers = tuple(self.model.itemData(index) or ())
            cached = bool(identifiers) and (self._available_models is None
                     or all(identifier in self._available_models for identifier in identifiers))
            single = not competition or len(identifiers) == 1
            self.model.model().item(index).setEnabled(cached and single)
            self.model.setItemData(index, 'Competition and rehearsal modes require one model.' if not single else
                '' if cached else 'Cached model and matching vision projector required.', Qt.ItemDataRole.ToolTipRole)
        selected = self.model.currentIndex()
        available = selected >= 0 and self.model.model().item(selected).isEnabled()
        self.run_button.setEnabled(not self._running and available)
        self.seed.setToolTip('The online server controls the seed.' if online else 'Local environment seed.')
        self._update_setup_summary()

    def configuration(self):
        competition = self.mode.currentData() is True
        rehearsal = self.mode.currentData() == 'rehearsal'
        constrained = competition or rehearsal
        return dict(model_ids=tuple(self.model.currentData()), competition_mode=competition,
                    competition_rehearsal=rehearsal,
                    environment_ids=(OFFICIAL_ENVIRONMENTS if competition else
                                     REHEARSAL_ENVIRONMENTS if rehearsal else self.environment.currentData(),),
                    repetitions=1 if constrained else self.episodes.value(),
                    max_actions=0 if constrained else self.max_actions.value(),
                    seed=0 if competition else self.seed.value(),
                    carry_notes=False if constrained else self.learning.currentData())

    def set_running(self, running, *, draining=False):
        if running and not self._running:
            self.tabs.setCurrentWidget(self.watch_page)
        self._running = running
        self._refresh_control_modes()
        self.pause_button.setEnabled(running and not draining)
        self.stop_button.setEnabled(running)
        self.resume_button.setEnabled(not running)
        self.manage_button.setEnabled(not running)
        self.load_button.setEnabled(not running)
        self.files_button.setEnabled(bool(self.output_dir))
        if not running:
            self.pause_button.blockSignals(True)
            self.pause_button.setChecked(False)
            self.pause_button.blockSignals(False)
            self.pause_button.setText('Pause')

    def set_hold(self, held):
        self.hold.setText('Project work paused · agenda preserved' if held else 'Project work follows your existing settings')

    def clear_results(self):
        self.results = []
        self.level_results = []
        self._level_indices = {}
        self.table.setRowCount(0)
        self.level_table.setRowCount(0)
        self.level_benchmarks.setRowCount(0)
        self.level_progress.setText('Level progress will appear after the first observation.')
        for label in self.level_metrics.values():
            label.setText('—')
        self.recovery_details.clear()
        self.recovery_box.hide()
        self.counters.clear()
        self.clock.clear()
        self.action.clear()
        self.totals.clear()

    def set_catalog(self, rows):
        selected = self._practice_options[3] if self._practice_options is not None else self.environment.currentData()
        options = [(str(row['base_id']).upper(), str(row['game_id'])) for row in rows
                   if isinstance(row, dict) and row.get('base_id') and row.get('game_id')]
        if not options:
            return
        self.environment.clear()
        for title, identifier in options:
            self.environment.addItem(title, identifier)
        for index, (_, identifier) in enumerate(options):
            if identifier == selected or identifier.startswith(str(selected) + '-'):
                self.environment.setCurrentIndex(index)
                break
        if self.mode.currentData():
            online = self.mode.currentData() is True
            self.environment.addItem('All official games (online)' if online else 'All cached games (offline)',
                                     OFFICIAL_ENVIRONMENTS if online else REHEARSAL_ENVIRONMENTS)
            self.environment.setCurrentIndex(self.environment.count() - 1)

    def set_model_catalog(self, rows):
        selected = tuple(self.model.currentData() or ())
        available = {row['id']: row.get('name') or row['id'] for row in rows
                     if isinstance(row, dict) and isinstance(row.get('id'), str)}
        self._available_models = set(available)
        while self.model.count() > 3:
            self.model.removeItem(3)
        for identifier, name in sorted(available.items()):
            if identifier not in {MODEL_27B, MODEL_9B}:
                self.model.addItem(name, (identifier,))
        for index in range(self.model.count()):
            identifiers = tuple(self.model.itemData(index) or ())
            enabled = bool(identifiers) and all(identifier in available for identifier in identifiers)
            self.model.model().item(index).setEnabled(enabled)
            self.model.setItemData(index, '' if enabled else 'Cached model and matching vision projector required.',
                                   Qt.ItemDataRole.ToolTipRole)
        preferred = ((self._preferred_model,) if not self._model_user_changed and not self._running
                     and self._preferred_model in available else selected)
        index = next((i for i in range(self.model.count())
                      if tuple(self.model.itemData(i) or ()) == preferred
                      and self.model.model().item(i).isEnabled()), -1)
        if index < 0:
            index = next((i for i in range(self.model.count()) if self.model.model().item(i).isEnabled()), 0)
        self.model.setCurrentIndex(index)
        self._refresh_control_modes()

    def observe(self, event):
        kind = event.get('type')
        if kind in ('started', 'recovery_succeeded'):
            self.recovery_details.clear()
            self.recovery_box.hide()
        if kind in ('invalid_decision', 'inference_error', 'recovery_paused', 'error'):
            failure = event.get('failure') or {}
            detail = '\n'.join(str(value) for value in (
                event.get('message') or event.get('error'), failure.get('operator_action')) if value)
            self.recovery_details.setText(detail)
            self.recovery_box.setVisible(bool(detail))
        progress = event.get('level_progress')
        if isinstance(progress, dict):
            current = progress.get('current')
            completed, total = progress.get('levels_completed'), progress.get('win_levels')
            if isinstance(current, dict):
                for key, label in self.level_metrics.items():
                    label.setText(f"{_number(current.get('level'))} / {_number(total)}" if key == 'level' else
                                  _number(current.get(key), seconds=key.endswith('_seconds')))
                self.level_progress.setText(
                    f"Level {_number(current.get('level'))}/{_number(total)} · try {_number(current.get('level_attempt'))} · "
                    f"{_number(completed)}/{_number(total)} levels completed\n"
                    f"{_number(current.get('moves'))} moves + {_number(current.get('resets'))} resets = "
                    f"{_number(current.get('total_actions'))} inputs · {_number(current.get('decision_calls'))} decisions · "
                    f"{_number(current.get('inference_seconds'), seconds=True)} inference · "
                    f"{_number(current.get('elapsed_seconds'), seconds=True)} elapsed")
            elif type(completed) is int and type(total) is int:
                self.level_progress.setText(f'{completed}/{total} levels completed · no active level')
                self.level_metrics['level'].setText(f'{completed} / {total} done')
                for key, label in self.level_metrics.items():
                    if key != 'level':
                        label.setText('—')
        if kind == 'level_finished':
            self._show_level(event.get('result') or {}, refresh_benchmarks=not isinstance(event.get('level_comparisons'), list))
        if isinstance(event.get('level_results'), list):
            for row in event['level_results']:
                self._show_level(row, refresh_benchmarks=False)
            if not isinstance(event.get('level_comparisons'), list):
                self._show_level_benchmarks(compare_levels(self.level_results))
        if isinstance(event.get('level_comparisons'), list):
            self._show_level_benchmarks(event['level_comparisons'])
        if isinstance(event.get('frame_png'), bytes):
            self.frame.set_frame(event['frame_png'])
        fields = [str(event.get('model_id', '')), str(event.get('environment_id', ''))]
        if event.get('episode') is not None:
            fields.append(f"Attempt {event['episode']}")
        if event.get('moves') is not None:
            fields.append(f"{event['moves']} moves")
        if event.get('resets') is not None:
            fields.append(f"{event['resets']} resets")
        if event.get('levels_completed') is not None:
            fields.append(f"{event['levels_completed']}/{event.get('win_levels', '?')} levels")
        if event.get('elapsed_seconds') is not None:
            fields.append(f"{float(event['elapsed_seconds']):.1f} s")
        if any(fields):
            self.counters.setText(' · '.join(value for value in fields if value))
        if kind == 'decision':
            action = json.dumps(event.get('action', {}), ensure_ascii=False)
            self.action.setText(action + '\n' + str(event.get('reason', '')))
            self.status.setText('Acting · waiting for the next observation')
        elif kind == 'observation':
            self.status.setText('Observation recorded')
        elif kind == 'deciding':
            self.status.setText('Deciding · inference in progress')
            self.status.setToolTip('')
        elif kind == 'checkpoint':
            execution = event.get('execution') or {}
            completed, planned = execution.get('completed', 0), execution.get('planned', 0)
            state = str(execution.get('status', 'checkpoint'))
            summary = f'Checkpoint · {completed}/{planned} actions executed · {state}'
            self.status.setText(summary)
            self.status.setToolTip(str(execution.get('reason', '')))
            self.action.setText(summary + '\n' + str(event.get('reason', '')))
        elif kind == 'paused':
            self.status.setText('Paused by user · game preserved · models remain available')
        elif kind == 'recovery_paused':
            self.pause_button.blockSignals(True)
            self.pause_button.setChecked(True)
            self.pause_button.blockSignals(False)
            self.pause_button.setText('Resume trial')
            label = 'Inference' if event.get('recovery_kind') == 'inference' else 'Response'
            self.status.setText(label + ' recovery paused · game preserved · Resume trial to retry')
            failure = event.get('failure') or {}
            if failure and not failure.get('retry_same_request'):
                self.status.setText('Inference paused · game preserved · review ' + str(failure.get('kind', 'service')).replace('_', ' '))
            self.status.setToolTip('\n'.join(value for value in (
                str(event.get('error', '')), str(failure.get('operator_action', ''))) if value))
        elif kind == 'recovery_attempt':
            self.status.setText('Reconnecting inference · same game state' if event.get('recovery_kind') == 'inference'
                                else 'Retrying response format · same game state')
        elif kind == 'recovery_succeeded':
            label = 'Inference' if event.get('recovery_kind') == 'inference' else 'Response'
            self.status.setText(label + ' recovered · continuing the same game')
            self.status.setToolTip('')
        elif kind == 'started':
            self.status.setText('Trial started')
        elif kind == 'invalid_decision':
            self.status.setText('Response validation failed · game unchanged · retrying')
            self.status.setToolTip(str(event.get('error', '')))
        elif kind == 'inference_error':
            delay = event.get('retry_after_seconds', 0)
            self.status.setText(f'Inference service interrupted · game unchanged · retry in {delay:g} s'
                                if delay else 'Inference service interrupted · game unchanged')
            self.status.setToolTip(str(event.get('error', '')))
        elif kind == 'error':
            self.status.setText(str(event.get('message') or event.get('error') or 'Trial error'))
        elif kind == 'episode_finished':
            row = dict(event.get('result') or {})
            row.update(model_id=event.get('model_id', ''), environment_id=event.get('environment_id', ''), episode=event.get('episode', ''))
            self.status.setText({
                'win': 'Attempt won · all levels completed',
                'loss': 'Game over · recorded loss',
                'incomplete': 'Incomplete attempt · game did not finish',
                'error': 'Technical error · not a game loss',
            }.get(row.get('outcome'), 'Attempt recorded'))
            self.status.setToolTip(str(row.get('reason') or ''))
            self.results.append(row)
            index = self.table.rowCount()
            self.table.insertRow(index)
            values = [row['model_id'], row['environment_id'], row['episode'], row.get('outcome', ''), row.get('moves', 0),
                      f"{row.get('elapsed_seconds', 0):.1f} s", f"{row.get('inference_seconds', 0):.1f} s",
                      f"{row.get('environment_seconds', 0):.2f} s"]
            for column, value in enumerate(values):
                item = QTableWidgetItem(str(value))
                item.setToolTip(str(row.get('reason', '')))
                self.table.setItem(index, column, item)
            score, score_note = arc_score_display(row)
            score_item = QTableWidgetItem(score)
            score_item.setToolTip(score_note)
            self.table.setItem(index, 8, score_item)
            self.table.scrollToBottom()
            self.totals.setText(f"{len(self.results)} recorded attempts · {sum(r.get('outcome') == 'win' for r in self.results)} wins · "
                f"{sum(r.get('outcome') == 'loss' for r in self.results)} losses · "
                f"{sum(r.get('outcome') == 'incomplete' for r in self.results)} incomplete · {sum(r.get('outcome') == 'error' for r in self.results)} errors · "
                f"{sum(r.get('transport_failures', 0) for r in self.results)} inference interruptions · "
                f"{sum(r.get('invalid_decisions', 0) for r in self.results)} invalid decisions")
            for level in row.get('level_results', []):
                self._show_level(level, refresh_benchmarks=False)
            if row.get('level_results'):
                self._show_level_benchmarks(compare_levels(self.level_results))
        if event.get('output_dir'):
            self.output_dir = str(event['output_dir'])
            self.files_button.setEnabled(True)
        if isinstance(event.get('comparisons'), list):
            self.totals.setText('\n'.join(
                f"{row['model_id']} · {row.get('wins', 0)}/{row.get('attempts', 0)} wins · "
                f"{row.get('incomplete', 0)} incomplete · {row.get('errors', 0)} errors · "
                f"{row.get('transport_failures', 0)} inference interruptions · "
                f"{row.get('invalid_decisions', 0)} invalid decisions · "
                f"ARC RHAE (local): mean {_percentage(row.get('arc_mean_score_percent'))}, "
                f"best {_percentage(row.get('arc_best_score_percent'))} "
                f"({row.get('arc_scored_attempts', 0)} scored"
                + (f", {row['arc_incomplete_scores']} provisional" if row.get('arc_incomplete_scores') else '') + ')'
                for row in event['comparisons']))
        if isinstance(event.get('arc_scorecards'), list):
            cards = '\n'.join(f"{row['model_id']} · ARC RHAE scorecard (local): {_percentage(row.get('score_percent'))}"
                              for row in event['arc_scorecards'])
            if cards:
                self.totals.setText(self.totals.text() + '\n' + cards)
        competition = event.get('competition_scorecard')
        if isinstance(competition, dict):
            score = _percentage(competition.get('score_percent')) if competition.get('status') == 'available' else 'Unavailable'
            self.totals.setText(self.totals.text() + '\nCompetition server scorecard: ' + score)
            self.totals.setToolTip('\n'.join(str(competition.get(key) or '') for key in ('verification', 'reason')).strip()
                or 'Official server scorecard result; not ARC Prize verified certification.')

    def _show_level(self, row, *, refresh_benchmarks=True):
        if not isinstance(row, dict) or not row.get('level_id'):
            return
        key = row['level_id']
        index = self._level_indices.get(key)
        if index is None:
            index = len(self.level_results)
            self._level_indices[key] = index
            self.level_results.append(dict(row))
            self.level_table.insertRow(index)
        else:
            self.level_results[index] = dict(row)
        values = [_number(row.get('level')), _number(row.get('level_attempt')), row.get('outcome', ''),
            *(_number(row.get(key)) for key in ('moves', 'resets', 'total_actions')),
            *(_number(row.get(key), seconds=True) for key in ('inference_seconds', 'elapsed_seconds')),
            _number(row.get('decision_calls')), _number(row.get('environment_seconds'), seconds=True),
            row.get('episode', ''), row.get('model_id', ''), row.get('environment_id', '')]
        note = '\n'.join(str(value) for value in row.get('caveats', []))
        for column, value in enumerate(values):
            item = QTableWidgetItem(str(value))
            item.setToolTip(note)
            self.level_table.setItem(index, column, item)
        self.level_table.scrollToBottom()
        if refresh_benchmarks:
            self._show_level_benchmarks(compare_levels(self.level_results))

    def _show_level_benchmarks(self, rows):
        self.level_benchmarks.setRowCount(0)
        for index, row in enumerate(rows):
            self.level_benchmarks.insertRow(index)
            values = [_number(row.get('level')),
                *(_number(row.get(key)) for key in ('attempts', 'completed', 'mean_actions_on_completions', 'best_actions_on_completions')),
                _number(row.get('mean_inference_seconds_on_completions'), seconds=True),
                _number(row.get('mean_elapsed_seconds_on_completions'), seconds=True),
                *(_number(row.get(key)) for key in ('resets', 'losses', 'incomplete', 'errors')),
                row.get('model_id', ''), row.get('environment_id', '')]
            for column, value in enumerate(values):
                item = QTableWidgetItem(str(value))
                item.setToolTip(f"{row.get('unknown_boundaries', 0)} level boundaries unavailable. "
                    'Means include completed attempts only. Elapsed time includes pauses.')
                self.level_benchmarks.setItem(index, column, item)

    def choose_saved_run(self):
        if self._running:
            return
        filename, _ = QFileDialog.getOpenFileName(self, 'Open saved trial summary',
            self.output_dir or str(DATA/'visual_trials'/'runs'), 'Trial summary (summary.json)')
        if filename:
            try:
                self.load_saved_run(filename)
            except (OSError, ValueError, TypeError, KeyError) as exc:
                self.status.setText('Could not open saved trial: ' + str(exc))

    def load_saved_run(self, filename):
        if self._running:
            raise ValueError('Finish or stop the current trial before opening a saved run.')
        path = Path(filename)
        summary = json.loads(path.read_text(encoding='utf-8'))
        if not isinstance(summary, dict) or not isinstance(summary.get('results'), list):
            raise ValueError('The selected file is not a trial summary.')
        events = []
        event_path = path.with_name('events.jsonl')
        if event_path.is_file():
            with event_path.open(encoding='utf-8') as stream:
                for line in stream:
                    try:
                        event = json.loads(line)
                        if not isinstance(event, dict):
                            raise ValueError('Trial event is not an object.')
                        events.append(event)
                    except ValueError:
                        # An active/interrupted writer may leave an incomplete final line.
                        if line.endswith('\n'):
                            raise
        levels = summary.get('level_results')
        if not isinstance(levels, list) or summary.get('status') == 'running':
            levels = derive_level_results(events)
        self.clear_results()
        for row in summary['results']:
            self.observe({'type':'episode_finished', **{key:row.get(key, '') for key in
                ('model_id', 'environment_id', 'episode')}, 'result':row})
        self.observe({**summary, 'level_results':levels, 'level_comparisons':compare_levels(levels),
                      'output_dir':str(path.parent.resolve())})
        observation = next((row for row in reversed(events) if row.get('type') == 'observation'), {})
        frame = observation.get('frame') or {}
        if isinstance(frame.get('path'), str):
            frame_path = (path.parent/frame['path']).resolve()
            if frame_path.is_relative_to(path.parent.resolve()) and frame_path.is_file():
                self.frame.set_frame(frame_path.read_bytes())
        current = next((row for row in reversed(levels) if row.get('outcome') == 'running'), None)
        self.observe({'level_progress':{'current':current, 'levels_completed':observation.get('levels_completed'),
                                      'win_levels':observation.get('win_levels')}})
        if not levels:
            self.level_progress.setText('Per-level attempt measurements unavailable in this saved run.')
        config = summary.get('config') or {}
        memory = 'carry notes' if config.get('carry_notes') else 'fresh attempts'
        self.status.setText('Saved trial · ' + str(summary.get('status', 'unknown'))
            + f" recorded · {memory} · seed {config.get('seed', 'unavailable')}")
        self.tabs.setCurrentWidget(self.results_page)

    def manage_trials(self):
        if not self._running:
            ManageTrialSetsDialog(self, DATA/'visual_trials'/'runs', self._trials_deleted).exec()

    def _trials_deleted(self, names):
        root = DATA/'visual_trials'/'runs'
        deleted = {(root/name).resolve() for name in names}
        if self.output_dir and Path(self.output_dir).resolve() in deleted:
            self.clear_results()
            self.counters.clear()
            self.clock.clear()
            self.frame._source = QPixmap()
            self.frame.clear()
            self.frame.setText('Current observation appears here')
            self.output_dir = str(root.resolve()) if root.is_dir() else ''
            self.files_button.setEnabled(bool(self.output_dir))
            self.status.setText('Selected trial results deleted · project work unchanged')

    def open_results(self):
        if self.output_dir and Path(self.output_dir).is_dir():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(Path(self.output_dir).resolve())))
