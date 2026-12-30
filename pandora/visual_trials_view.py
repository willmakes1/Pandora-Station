"""Bounded Qt display for local visual-agent trials; no model or environment work."""
from __future__ import annotations

from copy import deepcopy
import json
import math
from pathlib import Path

from PyQt6.QtCore import Qt, QUrl, QSignalBlocker, pyqtSignal
from PyQt6.QtGui import QDesktopServices, QPixmap
from PyQt6.QtWidgets import (QCheckBox, QComboBox, QDialog, QFileDialog, QFrame, QGridLayout, QHBoxLayout, QHeaderView,
    QLabel, QMessageBox, QPushButton, QSpinBox, QDoubleSpinBox, QSplitter, QTableWidget, QTableWidgetItem,
    QScrollArea, QSizePolicy, QTabWidget, QToolButton, QVBoxLayout, QWidget)

from .llamampere_runtime import MODEL_ID as MODEL_27B
from .config import DATA
from .visual_level_stats import compare_levels, derive_level_results
from .vision_defaults import (OBSERVER_CONTEXT, GEMMA_ID, GEMMA_IDS, GOOGLE_GEMMA_ID, native_observer_is_redundant,
                              observer_temperature, observer_performance, controller_requires_observer)
from .visual_workflow import WORKFLOW_LABELS, validate_workflow
from .reasoning_labels import generation_effort_label, workflow_reasoning_label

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


def prediction_details(event):
    """Render only bounded public records already attached to this event."""
    def text(value, limit=600):
        return value[:limit] + ('…' if len(value) > limit else '') if isinstance(value, str) else ''

    def premises(record):
        refs = record.get('depends_on')
        revisions = record.get('dependency_revision_ids') or {}
        if not isinstance(refs, list):
            return ''
        values = []
        for ref in refs[:8]:
            if not isinstance(ref, str):
                continue
            revision = text(revisions.get(ref), 80) if isinstance(revisions, dict) else ''
            values.append(text(ref, 80) + (f' ({revision})' if revision else ''))
        return 'Premises: ' + ', '.join(values) if values else ''

    def expectation(record):
        return [value for value in (
            'Expected: ' + text(record.get('expected')) if record.get('expected') else '', premises(record)) if value]

    def review_lines(record):
        return [label + ': ' + text(record[key]) for key, label in (
            ('observed', 'Observed'), ('alternative', 'Alternative'), ('next_check', 'Next check'))
            if isinstance(record.get(key), str) and record[key]]

    packet = event.get('prediction_review')
    packet = packet if isinstance(packet, dict) else {}
    items = packet.get('items')
    items = items if isinstance(items, list) else []
    records = [item for item in items if isinstance(item, dict)]
    sections = []
    prediction = event.get('prediction')
    if isinstance(prediction, dict) and isinstance(prediction.get('expected'), str):
        heading = 'Prediction'
        if prediction.get('decision_id'):
            heading += ' · ' + text(prediction['decision_id'], 80)
        sections.append('\n'.join([heading, *expectation(prediction)]))
    review = event.get('outcome_review')
    reviewed_id = review.get('decision_id') if isinstance(review, dict) else None
    if isinstance(review, dict):
        prior = next((item for item in records if item.get('decision_id') == reviewed_id), {})
        heading = 'Outcome review · ' + text(review.get('decision_id'), 80)
        if review.get('outcome') in ('matched', 'mismatched', 'uncertain'):
            heading += ' · ' + review['outcome']
        sections.append('\n'.join([heading, *expectation(prior), *review_lines(review)]))
    remaining = [item for item in records if item.get('decision_id') != reviewed_id]
    for item in remaining[:3]:
        state = 'Unresolved check' if item.get('review_state') == 'unresolved' else 'Pending check'
        lines = [state + ' · ' + text(item.get('decision_id'), 80), *expectation(item)]
        accepted, planned = item.get('accepted_actions'), item.get('planned_actions')
        if type(accepted) is int and type(planned) is int:
            lines.append(f'Execution: {accepted}/{planned} actions · ' + text(item.get('execution_status'), 80))
        outcome = item.get('outcome_review')
        if isinstance(outcome, dict):
            if outcome.get('outcome') in ('matched', 'mismatched', 'uncertain'):
                lines.append('Reported outcome: ' + outcome['outcome'])
            lines.extend(review_lines(outcome))
        sections.append('\n'.join(lines))
    omitted = packet.get('omitted', 0)
    omitted = omitted if type(omitted) is int and omitted > 0 else 0
    extra = max(0, len(remaining) - 3) + omitted
    if extra:
        sections.append(f'{extra} more prediction records available through session recall.')
    return 'Prediction records · model reports, unverified\n\n' + '\n\n'.join(sections) if sections else ''


class TrialFrame(QLabel):
    def __init__(self, parent=None):
        super().__init__('Current observation appears here', parent)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(160, 160)
        # A scaled pixmap must not become the next layout's minimum size.
        # Otherwise a large observation makes the dialog resist shrinking.
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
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
    vision_defaults_changed = pyqtSignal(dict)
    workflow_changed = pyqtSignal(str)
    rehearsal_preview_changed = pyqtSignal(bool)

    def __init__(self, parent=None, *, current_model=MODEL_27B):
        super().__init__(parent)
        self.setWindowTitle('Pandora Station · Visual trials')
        self.resize(920, 620)
        self.setMinimumSize(640, 460)
        self.setSizeGripEnabled(True)
        self.setWindowState(Qt.WindowState.WindowNoState)
        self._initial_size_pending = True
        previous_results = DATA / 'visual_trials' / 'runs'
        self.output_dir = str(previous_results.resolve()) if previous_results.is_dir() else ''
        self.results = []
        self.level_results = []
        self._level_indices = {}
        self._preferred_model = current_model
        self._model_user_changed = False
        self._available_models = None
        self._catalog_rows = {}
        self._vision_settings = {}
        self._observer_devices = []
        self._applying_vision_defaults = False
        self._pending_model_catalog = None
        self._pending_observer_devices = None
        self._pending_environment_catalog = None
        self._engine_selection = None
        self._running = False
        self._trial_hold = False
        self._practice_options = None
        self._rehearsal_state = {}
        self._rehearsal_preview = None
        self._rehearsal_preview_fcm_enabled = False
        self._rehearsal_preview_model_label = ''
        self._rehearsal_preview_max_workers = 2
        self._rehearsal_preview_live = False
        self._rehearsal_preview_run_id = None
        self._rehearsal_preview_episode_id = None
        self.setObjectName('visualTrials')
        self.setStyleSheet('''
            QDialog#visualTrials { background: #0b1019; color: #edf2fa; }
            QDialog#visualTrials QLabel { color: #edf2fa; background: transparent; }
            QDialog#visualTrials QLabel[muted="true"] { color: #9aa8be; }
            QDialog#visualTrials QCheckBox { color: #edf2fa; spacing: 6px; }
            QDialog#visualTrials QCheckBox:disabled { color: #6e7c92; }
            QDialog#visualTrials QFrame[panel="true"] {
                background: #121b29; border: 1px solid #2b374c; border-radius: 9px;
            }
            QDialog#visualTrials QTabWidget::pane { border: 0; }
            QDialog#visualTrials QTabBar::tab {
                background: transparent; color: #9aa8be; padding: 5px 14px;
                border-bottom: 2px solid transparent;
            }
            QDialog#visualTrials QTabBar::tab:selected { color: #edf2fa; border-bottom-color: #ee4259; }
            QDialog#visualTrials QComboBox, QDialog#visualTrials QSpinBox,
            QDialog#visualTrials QDoubleSpinBox,
            QDialog#visualTrials QPushButton, QDialog#visualTrials QToolButton {
                color: #edf2fa; background: #192436; border: 1px solid #35445c;
                border-radius: 6px; padding: 4px 8px; min-height: 18px;
            }
            QDialog#visualTrials QPushButton:hover, QDialog#visualTrials QToolButton:hover {
                border-color: #74afff; background: #20314a;
            }
            QDialog#visualTrials QPushButton:disabled, QDialog#visualTrials QComboBox:disabled,
            QDialog#visualTrials QSpinBox:disabled,
            QDialog#visualTrials QDoubleSpinBox:disabled { color: #6e7c92; background: #131b28; }
            QDialog#visualTrials QPushButton[primary="true"] { background: #a72f48; border-color: #d64761; }
            QDialog#visualTrials QPushButton[primary="true"]:disabled { background: #33232d; border-color: #48333e; }
            QDialog#visualTrials QScrollArea { background: transparent; border: 0; }
            QDialog#visualTrials QTableWidget {
                background: #101824; color: #edf2fa; gridline-color: #2b374c;
                border: 1px solid #2b374c; alternate-background-color: #151f2e;
                selection-background-color: #2b4265;
            }
            QDialog#visualTrials QHeaderView::section {
                background: #1a2638; color: #bdcbe0; border: 0; padding: 5px;
            }
        ''')
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(6)
        self.mode = QComboBox()
        self.workflow = QComboBox()
        for value in ('compact', 'standard'):
            self.workflow.addItem(WORKFLOW_LABELS[value], value)
        self.workflow.setToolTip('Compact uses shorter instructions and exact pixel maps for simple changes. '
            'Standard keeps the earlier presentation. Both keep the same action checks and scoring. '
            'Applies to the next batch.')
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
        self.model.setToolTip('Choose a locally cached model. Native vision uses its matching cached projector; text models use a separate vision observer. Selecting a model does not download weights.')
        self.model.activated.connect(self._model_selected)
        if current_model == MODEL_9B:
            self.model.setCurrentIndex(1)
        self.model_engine = QComboBox()
        self.model_engine.addItem('Use app settings', None)
        self.model_engine.setToolTip('Override the engine for this trial only. Only registered compatible engines are offered; no model or runtime is downloaded.')
        self.observer_enabled = QCheckBox('Separate vision observer')
        self.observer_enabled.setToolTip('Use a second local vision model to describe the images for the selected reasoner. '
            'Descriptions may lose information or be wrong. Both models and observer costs are recorded as one composed benchmark system.')
        self.observer_model = QComboBox()
        self.observer_model.setToolTip('Reads visible details without task instructions. Compact can reuse an earlier reading '
            'when a verified pixel map captures both frames. Text, complex changes and periodic checks get a fresh read.')
        self.observer_device = QComboBox()
        self.observer_device.addItem('App image GPU', 'auto')
        self.observer_device.addItem('CPU', 'cpu')
        self.observer_device.setToolTip('Placement of the separate observer. App image GPU follows the existing image-device setting; it does not move the primary reasoner.')
        self.observer_context = QSpinBox()
        self.observer_context.setRange(2048, 131072)
        self.observer_context.setSingleStep(1024)
        self.observer_context.setValue(OBSERVER_CONTEXT)
        self.observer_context.setToolTip('Context available to a separate observer; the default is 64K tokens. Native vision uses the reasoning model’s own context. The complete observer request must fit; images are never silently dropped.')
        self.observer_temperature = QDoubleSpinBox()
        self.observer_temperature.setRange(0, 2)
        self.observer_temperature.setDecimals(2)
        self.observer_temperature.setSingleStep(.01)
        self.observer_temperature.setToolTip('Sampling temperature for the separate vision observer only. 0 selects the most likely tokens; higher values add variation but do not guarantee better perception. Gemma starts at 0.99. Saved with this run; the main reasoning model is unchanged.')
        self.observer_image_tokens = QComboBox()
        for title, value in (('Model default', 0), ('Fast (70)', 70), ('Balanced (140)', 140), ('Detailed (280)', 280)):
            self.observer_image_tokens.addItem(title, value)
        self.observer_image_tokens.setToolTip('Gemma image-token ceiling. Lower detail can be faster but may miss small features. Detailed preserves the current 280-token setting. Other observers use their runtime default.')
        self.observer_max_tokens = QSpinBox()
        self.observer_max_tokens.setRange(0, 65536)
        self.observer_max_tokens.setSingleStep(256)
        self.observer_max_tokens.setSpecialValueText('Off (context limit)')
        self.observer_max_tokens.setToolTip('Maximum generated tokens per observation, not a target. 0 uses available context. Low budgets can truncate evidence; validation still rejects incomplete output. Does not change the reasoner’s output budget.')
        self.observer_threads = QSpinBox()
        self.observer_threads.setRange(1, 32)
        self.observer_threads.setToolTip('CPU threads for the separate observer and its prompt processing. More is not always faster. Does not change the reasoner’s thread settings.')
        self.recommended_vision_button = QPushButton('Recommended vision')
        self.recommended_vision_button.setToolTip('Restore automatic vision model and device choices for the selected reasoning model. Manual choices for other models are preserved.')
        self.recommended_vision_button.clicked.connect(self._restore_recommended_vision)
        self.vision_description = self._label('')
        self.vision_description.setWordWrap(True)
        self.vision_description.setProperty('muted', True)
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
        self.research_rehearsal = QCheckBox('Research rehearsal')
        self.research_rehearsal.setToolTip('Let the main reasoner and fast controller try bounded hypotheses in an '
            'isolated replay branch. Branch actions do not advance the live game. Research rehearsal is not '
            'official evaluation and is unavailable in Competition protocol and Offline rehearsal modes.')
        self.research_rehearsal_required = QCheckBox('Rehearse each decision')
        self.research_rehearsal_required.setToolTip('Require the main reasoner to assign a rehearsal with each '
            'eligible action decision while the branch is idle. Harley chooses the test. '
            'New assignments use available task slots; vision, formatting and controller-only calls do not start tests. '
            'Off leaves rehearsal optional. Applies to the next trial batch.')
        # New local-practice GUI runs use rehearsal. Historical/API TrialConfig
        # defaults stay off; opening this view never starts a trial or rewrites one.
        self.research_rehearsal.setChecked(False)
        self.research_rehearsal_required.setChecked(False)
        self.rehearsal_preview_enabled = QCheckBox('Show rehearsal window')
        self.rehearsal_preview_enabled.setChecked(True)
        self.rehearsal_preview_enabled.setToolTip('Show existing isolated-branch frames in a separate window '
            'during local trials with the fast controller enabled. No extra captures or model calls. '
            'Close a tab to dismiss its branch, or the window to dismiss shown branches. '
            'Turning this off disables automatic windows; work continues.')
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
        self.status.setStyleSheet('font-size: 12px; font-weight: 600;')
        self.counters = self._label('')
        self.counters.setWordWrap(True)
        self.counters.setProperty('muted', True)
        self.clock = self._label('')
        self.clock.setProperty('muted', True)
        self.level_progress = self._label('Level progress will appear after the first observation.')
        self.level_progress.setWordWrap(True)
        # Keep the live status compact; recovery details have their own scroll area.
        status_row = QHBoxLayout()
        status_row.setContentsMargins(2, 0, 2, 0)
        status_row.addWidget(self.status, 1)
        status_row.addWidget(self.clock)
        layout.addLayout(status_row)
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
        layout.addWidget(self.recovery_box)

        self.tabs = QTabWidget()
        self.setup_page, self.watch_page, self.results_page = QWidget(), QWidget(), QWidget()
        self.tabs.addTab(self.setup_page, 'Set up')
        self.tabs.addTab(self.watch_page, 'Watch')
        self.tabs.addTab(self.results_page, 'Results')
        layout.addWidget(self.tabs, 1)

        setup_layout = QVBoxLayout(self.setup_page)
        setup_layout.setContentsMargins(0, 4, 0, 0)
        self.setup_scroll = QScrollArea()
        self.setup_scroll.setWidgetResizable(True)
        setup_content = QWidget()
        setup_content.setStyleSheet('background: transparent;')
        self.setup_scroll.setWidget(setup_content)
        setup_layout.addWidget(self.setup_scroll)
        setup_stack = QVBoxLayout(setup_content)
        setup_stack.setContentsMargins(0, 0, 0, 0)
        setup_stack.setSpacing(0)
        form_panel, form = self._panel()
        self.protocol_note = self._label('')
        self.protocol_note.setWordWrap(True)
        self.protocol_note.setProperty('muted', True)
        form.addWidget(self._field('Protocol', self.mode))
        form.addWidget(self.protocol_note)
        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(6)
        grid.addWidget(self._field('Reasoning model', self.model), 0, 0)
        grid.addWidget(self._field('Trial engine', self.model_engine), 0, 1)
        grid.addWidget(self._field('Game catalog', self.environment), 1, 0)
        grid.addWidget(self._field('Full attempts', self.episodes), 1, 1)
        grid.addWidget(self._field('Memory between attempts', self.learning), 2, 0)
        grid.addWidget(self.observer_enabled, 2, 1)
        grid.addWidget(self._field('Vision observer', self.observer_model), 3, 0)
        grid.addWidget(self._field('Observer device', self.observer_device), 3, 1)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)
        form.addLayout(grid)
        form.addWidget(self.vision_description)
        form.addWidget(self.recommended_vision_button, 0, Qt.AlignmentFlag.AlignLeft)
        self.memory_note = self._label('')
        self.memory_note.setWordWrap(True)
        self.memory_note.setProperty('muted', True)
        form.addWidget(self.memory_note)
        self.advanced_toggle = QToolButton()
        self.advanced_toggle.setText('Advanced')
        self.advanced_toggle.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.advanced_toggle.setArrowType(Qt.ArrowType.RightArrow)
        self.advanced_toggle.setCheckable(True)
        self.advanced_toggle.setToolTip('Workflow, research rehearsal, move cutoff, seed and observer settings. Collapsing this section keeps its values.')
        settings_actions = QHBoxLayout()
        settings_actions.addWidget(self.advanced_toggle)
        settings_actions.addStretch()
        self.local_models_button = QPushButton('Local model folder')
        self.local_models_button.setToolTip('Drop a GGUF in user_data/models/custom/<name> and reopen this dialog to refresh. '
            'An optional model.json may contain model, name and projector filenames. Pair a native projector explicitly; '
            'otherwise enable a separate vision observer. Unknown architectures stay unavailable; no download is started.')
        self.local_models_button.clicked.connect(self._open_local_models)
        settings_actions.addWidget(self.local_models_button)
        form.addLayout(settings_actions)
        self.advanced_panel = QWidget()
        advanced = QGridLayout(self.advanced_panel)
        advanced.setContentsMargins(0, 0, 0, 0)
        advanced.addWidget(self._field('Workflow', self.workflow), 0, 0, 1, 2)
        advanced.addWidget(self._field('Optional move cutoff', self.max_actions), 1, 0)
        advanced.addWidget(self._field('Local seed', self.seed), 1, 1)
        advanced.addWidget(self._field('Observer context', self.observer_context), 2, 0)
        advanced.addWidget(self._field('Observer temperature', self.observer_temperature), 2, 1)
        advanced.addWidget(self._field('Image detail', self.observer_image_tokens), 3, 0, 1, 2)
        advanced.addWidget(self._field('Observer output budget', self.observer_max_tokens), 4, 0)
        advanced.addWidget(self._field('Observer CPU threads', self.observer_threads), 4, 1)
        advanced.addWidget(self.research_rehearsal, 5, 0)
        advanced.addWidget(self.research_rehearsal_required, 5, 1)
        self.setup_summary = self._label('')
        self.setup_summary.setWordWrap(True)
        self.setup_summary.setProperty('muted', True)
        self.setup_summary.setToolTip('Hardware, engine, model and inference settings are saved with each run. '
            'Changing display tabs does not change a run or its protocol.')
        advanced.addWidget(self.rehearsal_preview_enabled, 6, 0, 1, 2)
        advanced.addWidget(self.setup_summary, 7, 0, 1, 2)
        self.advanced_panel.hide()
        self.advanced_toggle.toggled.connect(self._toggle_advanced)
        form.addWidget(self.advanced_panel)
        form.addStretch()
        setup_stack.addWidget(form_panel)

        watch = QVBoxLayout(self.watch_page)
        watch.setContentsMargins(0, 4, 0, 0)
        watch.setSpacing(6)
        watch.addWidget(self.counters)
        self.metrics_strip = QFrame()
        self.metrics_strip.setProperty('panel', True)
        metrics = QHBoxLayout(self.metrics_strip)
        metrics.setContentsMargins(10, 5, 10, 5)
        metrics.setSpacing(16)
        self.level_metrics = {}
        for key, caption in (('level', 'Level'), ('total_actions', 'Inputs'),
                             ('inference_seconds', 'Inference'), ('elapsed_seconds', 'Elapsed')):
            column = QHBoxLayout()
            column.setSpacing(6)
            label = self._label(caption)
            label.setProperty('muted', True)
            value = self._label('—')
            value.setStyleSheet('font-size: 12px; font-weight: 600;')
            value.setToolTip('Measured for the current level attempt. Inputs include resets. Inference is charged to the level where planning began; elapsed time includes pauses and recovery.')
            column.addWidget(label)
            column.addWidget(value)
            column.addStretch()
            self.level_metrics[key] = value
            metrics.addLayout(column, 1)
        watch.addWidget(self.metrics_strip)
        split = QSplitter(Qt.Orientation.Horizontal)
        self.frame = TrialFrame()
        self.frame.setToolTip('Latest actual environment observation. Pixels are scaled without smoothing; opening this view does not request another model analysis.')
        split.addWidget(self.frame)
        right = QWidget()
        side = QVBoxLayout(right)
        side.setContentsMargins(8, 0, 0, 0)
        decision_scroll = QScrollArea()
        decision_scroll.setWidgetResizable(True)
        decision_content = QWidget()
        decision_content.setStyleSheet('background: transparent;')
        decision_layout = QVBoxLayout(decision_content)
        decision_layout.setContentsMargins(0, 0, 8, 0)
        decision_layout.addWidget(self.level_progress)
        activity_title = self._label('Latest decision')
        activity_title.setProperty('muted', True)
        decision_layout.addWidget(activity_title)
        reasoning_row = QHBoxLayout()
        reasoning_row.setSpacing(12)
        self.decision_effort = self._label('Effort: —')
        self.decision_followup = self._label('Next: —')
        for field in (self.decision_effort, self.decision_followup):
            field.setProperty('muted', True)
            field.setWordWrap(True)
            field.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
            reasoning_row.addWidget(field, 1)
        self.decision_effort.setToolTip('Requested inference effort recorded for this accepted decision; '
            'not inferred from the model’s wording. A dash means unavailable.')
        self.decision_followup.setToolTip('Workflow instruction for the next pass. Reconsider requests '
            'another pass; it does not select HIGH effort. Raw model output is unchanged.')
        self._reasoning_decision_id = None
        self._reasoning_actual = False
        decision_layout.addLayout(reasoning_row)
        self.action = self._label('')
        self.action.setWordWrap(True)
        self.action.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.action.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.action.setToolTip('The selected action or checkpoint, public explanation, and available prediction/outcome records. Model reports remain unverified. This display does not modify the agent request or its memory.')
        decision_layout.addWidget(self.action)
        self.rehearsal_panel, rehearsal_layout = self._panel()
        rehearsal_layout.setContentsMargins(8, 6, 8, 6)
        rehearsal_layout.setSpacing(4)
        rehearsal_title = self._label('Research rehearsal · isolated branch')
        rehearsal_title.setProperty('muted', True)
        rehearsal_layout.addWidget(rehearsal_title)
        self.rehearsal_status = self._label('No rehearsal yet')
        self.rehearsal_status.setWordWrap(True)
        self.rehearsal_status.setToolTip('Enabled means available to request. The main reasoner chooses '
            'whether to assign an isolated test; enabling it does not start a branch automatically.')
        rehearsal_layout.addWidget(self.rehearsal_status)
        self.rehearsal_details = self._label('')
        self.rehearsal_details.setWordWrap(True)
        self.rehearsal_details.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.rehearsal_details.setToolTip('Public hypothesis and result from the isolated branch. '
            'These observations are separate from the live game and its score.')
        rehearsal_layout.addWidget(self.rehearsal_details)
        self.rehearsal_panel.hide()
        decision_layout.addWidget(self.rehearsal_panel)
        decision_layout.addStretch()
        decision_scroll.setWidget(decision_content)
        side.addWidget(decision_scroll, 1)
        split.addWidget(right)
        split.setChildrenCollapsible(False)
        split.setSizes([520, 300])
        watch.addWidget(split, 1)

        results_layout = QVBoxLayout(self.results_page)
        results_layout.setContentsMargins(0, 4, 0, 0)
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
        self.workflow.currentIndexChanged.connect(self._workflow_changed)
        for widget in (self.model, self.environment, self.learning):
            widget.currentIndexChanged.connect(self._update_setup_summary)
        self.model.currentIndexChanged.connect(self._update_engine_choices)
        self.model.currentIndexChanged.connect(self._apply_vision_defaults)
        self.observer_enabled.toggled.connect(self._vision_control_changed)
        self.observer_model.currentIndexChanged.connect(self._vision_control_changed)
        self.observer_device.currentIndexChanged.connect(self._vision_control_changed)
        self.observer_context.valueChanged.connect(self._vision_control_changed)
        self.observer_temperature.valueChanged.connect(self._vision_control_changed)
        self.observer_image_tokens.currentIndexChanged.connect(self._vision_control_changed)
        self.observer_max_tokens.valueChanged.connect(self._vision_control_changed)
        self.observer_threads.valueChanged.connect(self._vision_control_changed)
        self.episodes.valueChanged.connect(self._update_setup_summary)
        self.research_rehearsal.toggled.connect(self._refresh_control_modes)
        self.research_rehearsal_required.toggled.connect(self._update_setup_summary)
        self.rehearsal_preview_enabled.toggled.connect(self._rehearsal_preview_toggled)
        for label in (self.status, self.counters, self.level_progress, self.totals, self.hold):
            label.setMinimumWidth(0)
            label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        for widget in self.findChildren(QWidget):
            if widget.toolTip():
                widget.setToolTipDuration(15000)
        self.set_running(False)

    def showEvent(self, event):
        if self._initial_size_pending:
            self._initial_size_pending = False
            screen = self.screen()
            if screen is not None:
                available = screen.availableGeometry()
                self.resize(max(self.minimumWidth(), min(920, int(available.width() * .85))),
                            max(self.minimumHeight(), min(620, int(available.height() * .85))))
        super().showEvent(event)

    @staticmethod
    def _panel():
        panel = QFrame()
        panel.setProperty('panel', True)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(6)
        return panel, layout

    def _field(self, caption, widget):
        field = QWidget()
        layout = QVBoxLayout(field)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        label = self._label(caption)
        label.setProperty('muted', True)
        label.setBuddy(widget)
        label.setToolTip(widget.toolTip())
        widget.setAccessibleName(caption)
        if isinstance(widget, QComboBox):
            widget.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            widget.setMinimumContentsLength(12)
            widget.setMinimumWidth(0)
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
            'Official service · ARC_API_KEY required · no local fallback' if mode is True else
            'Cached games · offline rehearsal · not an official submission' if mode == 'rehearsal' else
            'Cached games · research rehearsal · not official evaluation' if self.research_rehearsal.isChecked() else
            'Cached games · local evaluation')
        carry = not mode and bool(self.learning.currentData())
        self.memory_note.setText(
            'Notes and feedback carry within this batch, model and game.' if carry else
            'Fresh between attempts · evidence within an attempt is retained.')
        native = all(self._catalog_rows.get(identifier, {}).get('native_vision', True)
                     for identifier in tuple(self.model.currentData() or ()))
        vision = ('built-in observer · shared model' if self._shared_native_observer() else
                  'separate observer + reasoner' if self.observer_enabled.isChecked() else
                  'native model' if native else 'observer required')
        settings = getattr(self, '_vision_settings', {})
        controller = ('Fast controller: ' + str(settings.get('agent_fcm_model', '')) + '\n'
                      if settings.get('agent_fcm_enabled') and any(
                          identifier != settings.get('agent_fcm_model')
                          for identifier in tuple(self.model.currentData() or ())) else '')
        self.setup_summary.setText(
            f'{self.mode.currentText()}\n\n'
            f'Workflow: {self.workflow.currentText()}\n'
            + (('Research rehearsal: isolated branch · each eligible decision\n'
                if self.research_rehearsal_required.isChecked() else 'Research rehearsal: isolated branch\n')
                if self.research_rehearsal.isChecked() else '') +
            f'{1 if mode else self.episodes.value()} full attempts / model\n'
            f'{"Carry notes + feedback" if carry else "Fresh attempts"}\n\n'
            'Model inference: local\n'
            f'{controller}'
            f'Vision: {vision}\n'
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

    def _shared_native_observer(self):
        identifiers = tuple(self.model.currentData() or ())
        observer = self.observer_model.currentData()
        return bool(self.observer_enabled.isChecked() and identifiers == (observer,)
                    and self._catalog_rows.get(observer, {}).get('native_vision')
                    and controller_requires_observer(self._vision_settings, identifiers))

    def _refresh_control_modes(self):
        competition = bool(self.mode.currentData())
        if competition:
            self.research_rehearsal.setChecked(False)
            self.research_rehearsal_required.setChecked(False)
        self.research_rehearsal.setEnabled(not self._running and not competition)
        self.research_rehearsal_required.setEnabled(
            not self._running and not competition and self.research_rehearsal.isChecked())
        self.rehearsal_preview_enabled.setEnabled(
            self._rehearsal_preview_fcm_enabled and not competition and self.research_rehearsal.isChecked())
        if not self.rehearsal_preview_enabled.isEnabled() and self._rehearsal_preview is not None:
            self._rehearsal_preview.reset()
        self.mode.setEnabled(not self._running)
        self.workflow.setEnabled(not self._running)
        self.model.setEnabled(not self._running)
        self.model_engine.setEnabled(not self._running and len(self.model.currentData() or ()) == 1)
        self.observer_enabled.setEnabled(not self._running)
        self.observer_model.setEnabled(not self._running and self.observer_enabled.isChecked())
        shared_observer = self._shared_native_observer()
        observer_controls = not self._running and self.observer_enabled.isChecked() and not shared_observer
        self.observer_device.setEnabled(observer_controls)
        self.observer_context.setEnabled(observer_controls)
        self.observer_temperature.setEnabled(observer_controls)
        self.observer_image_tokens.setEnabled(observer_controls
                                             and self.observer_model.currentData() in GEMMA_IDS)
        self.observer_max_tokens.setEnabled(observer_controls)
        self.observer_threads.setEnabled(observer_controls)
        if shared_observer:
            self.vision_description.setText('Uses main model settings · vision placement follows the engine configuration.')
        self.recommended_vision_button.setEnabled(not self._running and bool(self.model.currentData()))
        ollama_observer = str(self.observer_model.currentData() or '').startswith('ollama:')
        self.observer_device.setItemText(0, 'Ollama service default' if ollama_observer else 'App image GPU')
        for index in range(2, self.observer_device.count()):
            present = any(row['uuid'] == self.observer_device.itemData(index) for row in self._observer_devices)
            self.observer_device.model().item(index).setEnabled(not ollama_observer and present)
        for widget in (self.environment, self.episodes, self.max_actions, self.learning):
            widget.setEnabled(not self._running and not competition)
        online = self.mode.currentData() is True
        self.seed.setEnabled(not self._running and not online)
        for index in range(self.model.count()):
            identifiers = tuple(self.model.itemData(index) or ())
            cached = bool(identifiers) and (self._available_models is None
                     or all(identifier in self._available_models for identifier in identifiers))
            single = not competition or len(identifiers) == 1
            perception = self.observer_enabled.isChecked() or all(
                self._catalog_rows.get(identifier, {}).get('native_vision', True) for identifier in identifiers)
            # Keep text models selectable so their observer defaults can apply.
            # Vision readiness gates Run, not the reasoner selection itself.
            self.model.model().item(index).setEnabled(cached and single)
            self.model.setItemData(index, 'Competition and rehearsal modes require one model.' if not single else
                'Enable a separate vision observer for this text model.' if not perception else
                '' if cached else 'Local model/runtime is unavailable.', Qt.ItemDataRole.ToolTipRole)
        selected = self.model.currentIndex()
        available = selected >= 0 and self.model.model().item(selected).isEnabled()
        identifiers = tuple(self.model.currentData() or ())
        native = all(self._catalog_rows.get(identifier, {}).get('native_vision', True) for identifier in identifiers)
        observer = self._catalog_rows.get(self.observer_model.currentData(), {})
        device = self.observer_device.currentData()
        observer_ready = native
        if self.observer_enabled.isChecked():
            observer_ready = (bool(observer) and observer.get('available', True) and observer.get('native_vision', True)
                              and (shared_observer or device in ('auto', 'cpu')
                                   or any(row['uuid'] == device for row in self._observer_devices)))
        self.run_button.setEnabled(not self._running and available and observer_ready)
        self.seed.setToolTip('The online server controls the seed.' if online else 'Local environment seed.')
        self._update_setup_summary()

    def configuration(self):
        competition = self.mode.currentData() is True
        rehearsal = self.mode.currentData() == 'rehearsal'
        constrained = competition or rehearsal
        values = dict(model_ids=tuple(self.model.currentData()), competition_mode=competition,
                    visual_workflow=self.workflow.currentData(),
                    competition_rehearsal=rehearsal,
                    research_rehearsal=self.research_rehearsal.isChecked() and not constrained,
                    research_rehearsal_required=(self.research_rehearsal_required.isChecked()
                        and self.research_rehearsal.isChecked() and not constrained),
                    environment_ids=(OFFICIAL_ENVIRONMENTS if competition else
                                     REHEARSAL_ENVIRONMENTS if rehearsal else self.environment.currentData(),),
                    repetitions=1 if constrained else self.episodes.value(),
                    max_actions=0 if constrained else self.max_actions.value(),
                    seed=0 if competition else self.seed.value(),
                    carry_notes=False if constrained else self.learning.currentData())
        if self.observer_enabled.isChecked():
            values.update(visual_observer_model=self.observer_model.currentData() or '',
                          visual_observer_device=self.observer_device.currentData(),
                          visual_observer_context=self.observer_context.value(),
                          visual_observer_temperature=self.observer_temperature.value(),
                          visual_observer_image_tokens=self.observer_image_tokens.currentData() or 0,
                          visual_observer_max_tokens=self.observer_max_tokens.value(),
                          visual_observer_threads=self.observer_threads.value())
        if len(values['model_ids']) == 1 and self.model_engine.currentData() is not None:
            values['model_engines'] = {values['model_ids'][0]: self.model_engine.currentData()}
        return values

    def _update_engine_choices(self, *_args):
        identifiers = tuple(self.model.currentData() or ())
        if identifiers == self._engine_selection:
            return
        self._engine_selection = identifiers
        self.model_engine.clear()
        self.model_engine.addItem('Use app settings', None)
        if len(identifiers) == 1:
            from .model_runtimes import runtime_choices
            choices = self._catalog_rows.get(identifiers[0], {}).get('engines', runtime_choices(identifiers[0]))
            for value, label in choices:
                self.model_engine.addItem(label, value)
        self._refresh_control_modes()

    def set_workflow_settings(self, settings):
        """Apply a next-run preference; old result files retain their own mode."""
        if self._running:
            return
        value = settings.get('visual_trial_workflow', 'compact')
        try:
            validate_workflow(value)
        except ValueError:
            value = 'compact'
        with QSignalBlocker(self.workflow):
            self.workflow.setCurrentIndex(self.workflow.findData(value))
        self._update_setup_summary()

    def _workflow_changed(self, _index):
        self._update_setup_summary()
        if not self._running:
            self.workflow_changed.emit(self.workflow.currentData())

    def set_vision_settings(self, settings):
        self._vision_settings = deepcopy(settings)
        if not isinstance(self._vision_settings.get('visual_observer_overrides'), dict):
            self._vision_settings['visual_observer_overrides'] = {}
        self._apply_vision_defaults()

    def _resolved_vision(self):
        from .vision_defaults import resolve_vision_defaults
        return resolve_vision_defaults(self._vision_settings, tuple(self.model.currentData() or ()),
                                       list(self._catalog_rows.values()), self._observer_devices)

    def _apply_vision_defaults(self, *_args):
        if self._running or self._applying_vision_defaults:
            return
        resolved = self._resolved_vision()
        self._applying_vision_defaults = True
        blockers = [QSignalBlocker(widget) for widget in
                    (self.observer_enabled, self.observer_model, self.observer_device, self.observer_context,
                     self.observer_temperature, self.observer_image_tokens, self.observer_max_tokens,
                     self.observer_threads)]
        try:
            observer = resolved['visual_observer_model']
            identifiers = tuple(self.model.currentData() or ())
            for index in range(self.observer_model.count()):
                candidate = self.observer_model.itemData(index)
                row = self._catalog_rows.get(candidate, {})
                duplicate = native_observer_is_redundant(self._vision_settings, identifiers,
                    list(self._catalog_rows.values()), candidate)
                self.observer_model.model().item(index).setEnabled(
                    bool(row) and row.get('available', True) and row.get('native_vision', False) and not duplicate)
                self.observer_model.setItemData(index, 'Already supplied by the selected model’s native vision.' if duplicate else '',
                                               Qt.ItemDataRole.ToolTipRole)
            if observer:
                index = self.observer_model.findData(observer)
                if index < 0:
                    self.observer_model.addItem(observer + ' (unavailable)', observer)
                    index = self.observer_model.count() - 1
                    self.observer_model.model().item(index).setEnabled(False)
                self.observer_model.setCurrentIndex(index)
            elif self.observer_model.currentIndex() < 0 or not self.observer_model.model().item(self.observer_model.currentIndex()).isEnabled():
                index = next((i for i in range(self.observer_model.count())
                              if self.observer_model.model().item(i).isEnabled()), -1)
                self.observer_model.setCurrentIndex(index)
            self.observer_enabled.setChecked(bool(observer))
            device = resolved['visual_observer_device']
            index = self.observer_device.findData(device)
            if index < 0:
                self.observer_device.addItem(device + ' (unavailable)', device)
                index = self.observer_device.count() - 1
                self.observer_device.model().item(index).setEnabled(False)
            self.observer_device.setCurrentIndex(index)
            self.observer_context.setValue(resolved['visual_observer_context'])
            self.observer_temperature.setValue(observer_temperature(observer, resolved.get('visual_observer_temperature')))
            performance = observer_performance(observer, resolved, self._vision_settings)
            self.observer_image_tokens.setCurrentIndex(self.observer_image_tokens.findData(performance['visual_observer_image_tokens']))
            self.observer_image_tokens.model().item(0).setEnabled(observer not in GEMMA_IDS)
            self.observer_max_tokens.setValue(performance['visual_observer_max_tokens'])
            self.observer_threads.setValue(performance['visual_observer_threads'])
            self.vision_description.setText(resolved['description'])
        finally:
            del blockers
            self._applying_vision_defaults = False
        self._refresh_control_modes()

    def _vision_control_changed(self, *_args):
        if self._running or self._applying_vision_defaults:
            return
        if (self.sender() is self.observer_model or
                (self.sender() is self.observer_enabled and self.observer_enabled.isChecked())):
            with QSignalBlocker(self.observer_temperature):
                self.observer_temperature.setValue(observer_temperature(self.observer_model.currentData() or ''))
            with QSignalBlocker(self.observer_image_tokens):
                default = observer_performance(self.observer_model.currentData() or '')['visual_observer_image_tokens']
                self.observer_image_tokens.setCurrentIndex(self.observer_image_tokens.findData(default))
        choice = dict(mode='manual',
            visual_observer_model=(self.observer_model.currentData() or '') if self.observer_enabled.isChecked() else '',
            visual_observer_device=self.observer_device.currentData() or 'auto',
            visual_observer_context=self.observer_context.value(),
            visual_observer_temperature=self.observer_temperature.value(),
            visual_observer_image_tokens=(self.observer_image_tokens.currentData() or 0)
                if self.observer_enabled.isChecked() else 0,
            visual_observer_max_tokens=self.observer_max_tokens.value(),
            visual_observer_threads=self.observer_threads.value())
        overrides = self._vision_settings.setdefault('visual_observer_overrides', {})
        for identifier in tuple(self.model.currentData() or ()):
            overrides[identifier] = deepcopy(choice)
        self._apply_vision_defaults()
        self.vision_defaults_changed.emit(deepcopy(overrides))

    def _restore_recommended_vision(self):
        if self._running:
            return
        overrides = self._vision_settings.setdefault('visual_observer_overrides', {})
        for identifier in tuple(self.model.currentData() or ()):
            overrides[identifier] = {'mode': 'auto'}
        self._apply_vision_defaults()
        self.vision_defaults_changed.emit(deepcopy(overrides))

    def set_observer_devices(self, rows):
        if self._running:
            self._pending_observer_devices = deepcopy(rows)
            return
        self._observer_devices = deepcopy(rows)
        blocker = QSignalBlocker(self.observer_device)
        while self.observer_device.count() > 2:
            self.observer_device.removeItem(2)
        for row in rows:
            self.observer_device.addItem(row['name'], row['uuid'])
        del blocker
        self._apply_vision_defaults()

    def _open_local_models(self):
        from .local_model_registry import CUSTOM_ROOT
        CUSTOM_ROOT.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(CUSTOM_ROOT.resolve())))

    def set_running(self, running, *, draining=False):
        if running and not self._running:
            self.tabs.setCurrentWidget(self.watch_page)
        self._running = running
        if not running:
            self._rehearsal_preview_live = False
            self._rehearsal_preview_episode_id = None
            if self._rehearsal_preview is not None:
                self._rehearsal_preview.end_run()
            if (not self._rehearsal_state and self.rehearsal_status.text().startswith('Enabled · ')
                    and self.rehearsal_status.text().endswith('waiting for assignment')):
                self.rehearsal_status.setText(self.rehearsal_status.text().replace(
                    'waiting for assignment', 'no assignment recorded'))
            if self._pending_environment_catalog is not None:
                rows, self._pending_environment_catalog = self._pending_environment_catalog, None
                self.set_catalog(rows)
            if self._pending_model_catalog is not None:
                rows, self._pending_model_catalog = self._pending_model_catalog, None
                self.set_model_catalog(rows)
            if self._pending_observer_devices is not None:
                rows, self._pending_observer_devices = self._pending_observer_devices, None
                self.set_observer_devices(rows)
            if self._catalog_rows:
                self._apply_vision_defaults()
        self._refresh_control_modes()
        self.pause_button.setEnabled(running and not draining)
        self.stop_button.setEnabled(running)
        self.resume_button.setEnabled(self._trial_hold and not running)
        self.manage_button.setEnabled(not running)
        self.load_button.setEnabled(not running)
        self.files_button.setEnabled(bool(self.output_dir))
        if not running:
            self.pause_button.blockSignals(True)
            self.pause_button.setChecked(False)
            self.pause_button.blockSignals(False)
            self.pause_button.setText('Pause')

    def set_hold(self, held, *, other_hold=''):
        self._trial_hold = bool(held and not other_hold)
        self.resume_button.setEnabled(self._trial_hold and not self._running)
        self.hold.setText(other_hold or ('Project work paused · agenda preserved' if held else
                                         'Project work follows your existing settings'))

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
        self._reasoning_decision_id = None
        self._reasoning_actual = False
        self.decision_effort.setText('Effort: —')
        self.decision_followup.setText('Next: —')
        self.totals.clear()
        self._reset_rehearsal_display()

    def _reset_rehearsal_display(self, config=None, *, saved=False):
        """Display recorded run configuration, never infer it from current controls."""
        self._rehearsal_state = {}
        self._rehearsal_preview_live = False
        self._rehearsal_preview_run_id = None
        self._rehearsal_preview_episode_id = None
        if self._rehearsal_preview is not None:
            self._rehearsal_preview.reset()
        self.rehearsal_details.clear()
        if config is None:
            label = 'No rehearsal yet'
        elif config.get('competition_mode') or config.get('competition_rehearsal'):
            label = 'Unavailable for this protocol'
        elif config.get('research_rehearsal') is True:
            label = 'Enabled · ' + ('each decision · ' if config.get('research_rehearsal_required') is True else '')
            label += 'no assignment recorded' if saved else 'waiting for assignment'
        elif config.get('research_rehearsal') is False:
            label = 'Disabled for this run'
        else:
            label = 'Availability not recorded'
        self.rehearsal_status.setText(label)
        self.rehearsal_panel.setVisible(config is not None)

    def set_catalog(self, rows):
        if self._running:
            self._pending_environment_catalog = deepcopy(rows)
            return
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
        if self._running:
            self._pending_model_catalog = deepcopy(rows)
            return
        model_blocker = QSignalBlocker(self.model)
        selected = tuple(self.model.currentData() or ())
        self._catalog_rows = {row['id']: row for row in rows if isinstance(row, dict) and isinstance(row.get('id'), str)}
        available = {row['id']: row.get('name') or row['id'] for row in rows
                     if isinstance(row, dict) and isinstance(row.get('id'), str) and row.get('available', True)}
        self._available_models = set(available)
        observer = self.observer_model.currentData()
        self.observer_model.blockSignals(True)
        self.observer_model.clear()
        for identifier, name in available.items():
            if self._catalog_rows[identifier].get('native_vision', True):
                self.observer_model.addItem(name, identifier)
        preferred_observer = observer or (GOOGLE_GEMMA_ID if GOOGLE_GEMMA_ID in available else GEMMA_ID)
        self.observer_model.setCurrentIndex(max(0, self.observer_model.findData(preferred_observer)))
        self.observer_model.blockSignals(False)
        while self.model.count() > 3:
            self.model.removeItem(3)
        visible = {identifier: row.get('name') or identifier for identifier, row in self._catalog_rows.items()}
        for identifier, name in sorted(visible.items()):
            if identifier not in {MODEL_27B, MODEL_9B}:
                self.model.addItem(name, (identifier,))
        for index in range(self.model.count()):
            identifiers = tuple(self.model.itemData(index) or ())
            enabled = bool(identifiers) and all(identifier in available for identifier in identifiers)
            self.model.model().item(index).setEnabled(enabled)
            details = [self._catalog_rows.get(identifier, {}).get('reason', '') for identifier in identifiers]
            self.model.setItemData(index, '' if enabled else '\n'.join(filter(None, details)) or 'Local model/runtime unavailable.',
                                   Qt.ItemDataRole.ToolTipRole)
        preferred = ((self._preferred_model,) if not self._model_user_changed and not self._running
                     and self._preferred_model in available else selected)
        index = next((i for i in range(self.model.count())
                      if tuple(self.model.itemData(i) or ()) == preferred
                      and self.model.model().item(i).isEnabled()), -1)
        if index < 0:
            index = next((i for i in range(self.model.count()) if self.model.model().item(i).isEnabled()), 0)
        self.model.setCurrentIndex(index)
        del model_blocker
        self._engine_selection = None
        self._update_engine_choices()
        self._apply_vision_defaults()

    def _show_rehearsal(self, event):
        """Keep branch evidence in its own bounded display, outside live metrics."""
        if event.get('status') in ('queued', 'scheduled'):
            self._rehearsal_state = {}
        state = self._rehearsal_state
        for key in ('status', 'question', 'result', 'reason', 'replayed_actions', 'branch_actions',
                    'assignment_mode', 'controller_calls', 'timing'):
            if key in event:
                state[key] = event[key]
        status = state.get('status')
        label = status.capitalize() if status in ('queued', 'scheduled', 'replaying', 'running',
            'completed', 'cancelled', 'failed', 'error', 'invalid', 'unavailable', 'busy', 'closed',
            'checkpoint', 'handoff') else 'Updated'
        result = state.get('result')
        if result in ('matched', 'mismatched', 'inconclusive'):
            label += ' · ' + result
        elif result == 'observed':
            label += ' · observation collected'
        self.rehearsal_status.setText(label)
        details = []
        for key, caption in (('question', 'Question'), ('reason', 'Reason')):
            value = state.get(key)
            if isinstance(value, str) and value:
                details.append(caption + ': ' + value[:600] + ('…' if len(value) > 600 else ''))
        counts = []
        for key, caption in (('replayed_actions', 'Replayed'), ('branch_actions', 'Branch')):
            value = state.get(key)
            if type(value) is int and value >= 0:
                counts.append(f'{caption}: {value} actions')
        if counts:
            details.append(' · '.join(counts))
        if state.get('assignment_mode') in ('fixed', 'adaptive'):
            details.append('Fixed action sequence' if state['assignment_mode'] == 'fixed' else 'Adaptive controller task')
        if type(state.get('controller_calls')) is int:
            details.append(f"Controller calls: {state['controller_calls']}")
        self.rehearsal_details.setText('\n'.join(details))
        self.rehearsal_panel.show()

    def set_rehearsal_preview_preferences(self, enabled=True, *, fcm_enabled=False, model_label='', max_workers=2):
        """Apply display preferences without editing run/model settings or emitting saves."""
        if type(enabled) is not bool or type(fcm_enabled) is not bool:
            raise ValueError('Rehearsal preview preferences must be explicit booleans.')
        if type(max_workers) is not int or not 1 <= max_workers <= 8:
            raise ValueError('Rehearsal preview task capacity must be from 1 to 8.')
        self._rehearsal_preview_fcm_enabled = fcm_enabled
        self._rehearsal_preview_max_workers = max_workers
        self._rehearsal_preview_model_label = model_label[:160] if isinstance(model_label, str) else ''
        blocker = QSignalBlocker(self.rehearsal_preview_enabled)
        self.rehearsal_preview_enabled.setChecked(enabled)
        del blocker
        if self._rehearsal_preview is not None:
            self._rehearsal_preview.set_model_label(self._rehearsal_preview_model_label)
            self._rehearsal_preview.set_max_workers(max_workers)
            if not enabled or not fcm_enabled:
                self._rehearsal_preview.reset()
        self._refresh_control_modes()

    def _rehearsal_preview_toggled(self, enabled):
        if not enabled and self._rehearsal_preview is not None:
            self._rehearsal_preview.reset()
        self.rehearsal_preview_changed.emit(enabled)

    def observe_rehearsal_preview(self, event):
        """Consume an ephemeral, latest-only frame event; saved history never calls this."""
        if (not isinstance(event, dict) or not self._rehearsal_preview_live
                or not self._rehearsal_preview_fcm_enabled or not self.rehearsal_preview_enabled.isChecked()):
            return
        if (self._rehearsal_preview_run_id is not None
                and event.get('run_id') != self._rehearsal_preview_run_id):
            return
        if (self._rehearsal_preview_episode_id is None
                or event.get('episode_id') != self._rehearsal_preview_episode_id):
            return
        if self._rehearsal_preview is None:
            from .rehearsal_preview import RehearsalPreview
            self._rehearsal_preview = RehearsalPreview(TrialFrame, self.parentWidget() or self,
                max_workers=self._rehearsal_preview_max_workers)
            self._rehearsal_preview.set_model_label(self._rehearsal_preview_model_label)
        self._rehearsal_preview.observe(event)

    def _show_reasoning(self, event):
        """Separate accepted workflow instructions from actual inference metadata."""
        identity = event.get('decision_id')
        if identity is None or identity != self._reasoning_decision_id:
            self.decision_effort.setText('Effort: —')
            self.decision_followup.setText('Next: —')
            self._reasoning_actual = False
        self._reasoning_decision_id = identity
        metrics = event.get('metrics')
        metrics = metrics if isinstance(metrics, dict) else {}
        actual = bool(event.get('reasoning_controls') or metrics.get('agent_request_controls')
            or any(key in metrics for key in ('agent_reasoning_effort', 'agent_dory_loops'))
            or type(event.get('thinking_enabled')) is bool)
        effort = generation_effort_label(event)
        if effort != '—' and (actual or not self._reasoning_actual):
            self.decision_effort.setText('Effort: ' + effort)
            self._reasoning_actual = actual
        if 'next_reasoning' in event:
            self.decision_followup.setText('Next: ' + workflow_reasoning_label(event['next_reasoning']))

    def observe(self, event):
        if event.get('type') == 'rehearsal' or event.get('kind') == 'rehearsal':
            self._show_rehearsal(event)
            return
        kind = event.get('type')
        episode_id = event.get('episode_id')
        if kind in ('preparing', 'observation') and isinstance(episode_id, str) and episode_id:
            if episode_id != self._rehearsal_preview_episode_id and self._rehearsal_preview is not None:
                self._rehearsal_preview.reset()
            self._rehearsal_preview_episode_id = episode_id
        elif kind == 'episode_finished' and episode_id == self._rehearsal_preview_episode_id:
            self._rehearsal_preview_episode_id = None
            if self._rehearsal_preview is not None:
                self._rehearsal_preview.end_run()
        if kind in ('decision', 'checkpoint'):
            self._show_reasoning(event)
        elif kind == 'started':
            config = event.get('config')
            self._reset_rehearsal_display(config if isinstance(config, dict) else {})
            self._rehearsal_preview_live = (isinstance(config, dict) and config.get('research_rehearsal') is True
                and not config.get('competition_mode') and not config.get('competition_rehearsal'))
            self._rehearsal_preview_run_id = event.get('run_id')
            self._reasoning_decision_id = None
            self._reasoning_actual = False
            self.decision_effort.setText('Effort: —')
            self.decision_followup.setText('Next: —')
        if kind == 'preparing':
            self.status.setText(str(event.get('message') or 'Preparing trial'))
        if kind in ('started', 'recovery_succeeded'):
            self.recovery_details.clear()
            self.recovery_box.hide()
        if kind in ('invalid_decision', 'inference_error', 'recovery_paused', 'error'):
            failure = event.get('failure') or {}
            # A pause summary must not replace the provider's actual diagnosis.
            # operator_action is often already contained in the pause message.
            parts = []
            for value in (event.get('error'), event.get('message'), failure.get('operator_action')):
                value = str(value or '').strip()
                if value and value not in '\n'.join(parts):
                    parts.append(value)
            detail = '\n'.join(parts)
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
            self.action.setText('\n\n'.join(filter(None, [action + '\n' + str(event.get('reason', '')), prediction_details(event)])))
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
            self.action.setText('\n\n'.join(filter(None, [summary + '\n' + str(event.get('reason', '')), prediction_details(event)])))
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
            self.status.setText('Trial started · ' + self.workflow.currentText())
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
        config = summary.get('config')
        self._reset_rehearsal_display(config if isinstance(config, dict) else {}, saved=True)
        for event in events:
            if event.get('type') == 'rehearsal':
                self._show_rehearsal(event)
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
        workflow = WORKFLOW_LABELS.get(config.get('visual_workflow', 'standard'), 'Unknown workflow')
        self.status.setText('Saved trial · ' + str(summary.get('status', 'unknown'))
            + f" recorded · {workflow} · {memory} · seed {config.get('seed', 'unavailable')}")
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
