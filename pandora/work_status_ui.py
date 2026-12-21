"""Persistent, public work summaries; separate from transient generation text."""
from datetime import datetime

from PyQt6.QtCore import Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QPainter
from PyQt6.QtWidgets import (
    QAbstractItemView, QDialog, QFrame, QHBoxLayout, QHeaderView, QLabel,
    QPushButton, QSizePolicy, QTableWidget, QTableWidgetItem, QVBoxLayout,
)

from .route_diagnostics import clear_rejections, recent_rejections


class _RouteDetails(QDialog):
    """Read-only view of rejected selections. Never asks the model to run."""

    def __init__(self, parent):
        super().__init__(parent)
        self.setWindowTitle('Action selection')
        self.resize(630, 320)
        layout = QVBoxLayout(self)
        self.table = QTableWidget(0, 3)
        self.table.setAccessibleName('Recent action selections rejected by the planner')
        self.table.setHorizontalHeaderLabels(['Time', 'Why the selection was rejected', 'Automatic retry'])
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setShowGrid(False)
        self.table.setAlternatingRowColors(True)
        self.table.verticalHeader().hide()
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        layout.addWidget(self.table, 1)
        footer = QHBoxLayout()
        info = QLabel('Last 30 minutes · In memory only · No prompt text')
        info.setObjectName('muted')
        footer.addWidget(info, 1)
        self.clear_button = QPushButton('Clear')
        self.clear_button.setObjectName('quiet')
        self.clear_button.setToolTip('Clear these diagnostics only. Your work and activity history stay intact.')
        self.clear_button.clicked.connect(self._clear)
        footer.addWidget(self.clear_button)
        done = QPushButton('Close')
        done.setDefault(True)
        done.clicked.connect(self.accept)
        footer.addWidget(done)
        layout.addLayout(footer)
        self._rows = None

    def refresh(self, rows):
        if self._rows == rows:
            return
        self._rows = rows
        self.clear_button.setEnabled(bool(rows))
        self.table.setRowCount(len(rows))
        for index, row in enumerate(rows):
            when = datetime.fromtimestamp(row['at']).strftime('%H:%M:%S')
            outcome = 'Skipped'
            if row['retry']:
                outcome = {None: 'Retrying', True: 'Recovered', False: 'Unresolved'}[row['recovered']]
            for col, value in enumerate((when, row['summary'], outcome)):
                cell = QTableWidgetItem(value)
                cell.setToolTip(value)
                self.table.setItem(index, col, cell)

    def _clear(self):
        clear_rejections()
        self.accept()


class _StatusLine(QLabel):
    def __init__(self, compact=False):
        super().__init__()
        self.compact = compact

    def paintEvent(self, event):
        if not self.compact:
            return super().paintEvent(event)
        painter = QPainter(self)
        painter.setPen(self.palette().color(self.foregroundRole()))
        text = self.fontMetrics().elidedText(self.text(), Qt.TextElideMode.ElideRight, self.contentsRect().width())
        painter.drawText(self.contentsRect(), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, text)


class TrialHoldStrip(QFrame):
    """Persistent admission state, independent of the latest turn's status."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName('card')
        self.setMaximumWidth(600)
        row = QHBoxLayout(self)
        row.setContentsMargins(8, 3, 8, 3)
        row.setSpacing(8)
        self.notice = _StatusLine(compact=True)
        self.notice.setText('Projects paused by trials')
        self.notice.setMinimumWidth(0)
        self.notice.setStyleSheet('font-weight:600;color:#EDC678;')
        row.addWidget(self.notice, 1)
        self.resume_button = QPushButton('Resume projects')
        self.resume_button.setProperty('headerAction', True)
        self.resume_button.setAccessibleDescription(self.notice.text())
        row.addWidget(self.resume_button)
        self._held = self._running = self._busy = False
        self._refresh()

    def set_hold(self, held, *, running=False):
        self._held, self._running = held, running
        self._refresh()

    def set_busy(self, busy):
        self._busy = busy
        self._refresh()

    def _refresh(self):
        self.resume_button.setEnabled(self._held and not self._running and not self._busy)
        tip = ('Finish or stop the active trial before resuming projects.' if self._running else
               'Wait for the current action to finish.' if self._busy else
               'Release the trial pause. Your saved agenda and Activity settings stay unchanged.')
        self.setToolTip(self.notice.text() + '. ' + tip)
        self.resume_button.setToolTip(tip)
        self.setVisible(self._held)


class WorkStatusStrip(QFrame):
    actionRequested = pyqtSignal(str)
    STATES = {'working': ('Working', '#A7C7FA'), 'paused': ('Paused', '#EDC678'),
              'retrying': ('Retrying', '#EDC678'),
              'error': ('Needs attention', '#F38B8B'), 'finished': ('Turn finished', '#86D5B5'),
              'waiting': ('Waiting', '#B9C8EF')}
    ACTIONS = {'activity': ('Review activity', 'Open Activity controls to review and explicitly resume work. Opening does not start it.'),
               'retry': ('Retry', 'Retry action selection for this request. Reuse the original message and any saved task.'),
               'kanban': ('View task', 'Open Kanban to inspect the saved goal, checks and next step.'),
               'prompt': ('Continue in chat', 'Open the prompt box. This does not send a message or retry a tool.')}

    def __init__(self, parent=None, *, compact=False):
        super().__init__(parent)
        self.compact = compact
        self.snapshot = {}
        self.setObjectName('card')
        self.setAccessibleName('Current work status')
        self.setMinimumWidth(0)
        outer = QHBoxLayout(self)
        outer.setContentsMargins(*(8, 3, 8, 3) if compact else (12, 8, 12, 8))
        outer.setSpacing(8 if compact else 12)
        self.state_label = QLabel(); self.state_label.setTextFormat(Qt.TextFormat.PlainText)
        outer.addWidget(self.state_label, alignment=Qt.AlignmentFlag.AlignTop)
        text = QVBoxLayout(); text.setSpacing(1 if compact else 3)
        self.summary = _StatusLine(compact); self.last_success = _StatusLine(compact); self.next_step = _StatusLine(compact)
        for label in (self.summary, self.last_success, self.next_step):
            label.setTextFormat(Qt.TextFormat.PlainText); label.setWordWrap(not compact)
            label.setMinimumWidth(0)
            label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
            label.setToolTipDuration(18000)
            text.addWidget(label)
        self.last_success.setObjectName('muted'); self.next_step.setObjectName('muted')
        outer.addLayout(text, 1)
        self.details = QPushButton('Details')
        self.details.setObjectName('quiet')
        self.details.setProperty('headerAction', compact)
        self.details.setToolTip('View rejected action selections and automatic retries from the last 30 minutes.')
        self.details.clicked.connect(self._show_details)
        self.details.hide()
        outer.addWidget(self.details, alignment=Qt.AlignmentFlag.AlignVCenter)
        self._dialog = None
        self._details_timer = QTimer(self)
        self._details_timer.timeout.connect(self._refresh_details)
        self.action = QPushButton(); self.action.setObjectName('quiet')
        if compact:
            self.action.setProperty('headerAction', True)
            self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
            self.setMaximumWidth(600)
        self.action.clicked.connect(self._action)
        outer.addWidget(self.action, alignment=Qt.AlignmentFlag.AlignVCenter)
        self.hide()

    def set_snapshot(self, value):
        # Only controller-authored public summaries belong here. Do not infer
        # status from model text, traces, incidental footer messages or receipts.
        if not isinstance(value, dict) or value.get('state') not in self.STATES:
            return False
        normalized = {key: value.get(key, '') if isinstance(value.get(key, ''), str) else ''
                      for key in ('state', 'summary', 'last_success', 'next_step', 'action', 'action_label')}
        if isinstance(value.get('task_id'), str) and value['task_id']:
            normalized['task_id'] = value['task_id']  # Navigation key only, never rendered.
        if normalized['state'] == 'paused' and value.get('hold_reason') == 'visual_trials':
            normalized['hold_reason'] = 'visual_trials'
        if normalized['action'] == 'retry' and normalized['state'] != 'error':
            normalized['action'] = ''
        self.snapshot = normalized
        name, color = self.STATES[normalized['state']]
        self.state_label.setText(name)
        self.state_label.setStyleSheet('font-weight:600;color:' + color + ';')
        self.summary.setText(normalized['summary'] or name)
        self.summary.setToolTip(normalized['summary'])
        for key, label, prefix in (('last_success', self.last_success, 'Last successful step: '),
                                    ('next_step', self.next_step, 'Next: ')):
            label.setText(prefix + normalized[key])
            label.setToolTip(label.text())
            label.setVisible(bool(normalized[key]) and not (self.compact and key == 'last_success'))
        route = normalized['action']
        self.action.setVisible(route in self.ACTIONS)
        if route in self.ACTIONS:
            title, tip = self.ACTIONS[route]
            if self.compact:
                title = {'activity': 'Review', 'kanban': 'Task', 'prompt': 'Prompt'}.get(route, title)
            self.action.setText((normalized['action_label'] or title).replace('&', '&&'))
            self.action.setToolTip(tip)
        if self.compact:
            detail = '\n'.join(part for part in (name, normalized['summary'],
                'Last successful step: ' + normalized['last_success'] if normalized['last_success'] else '',
                'Next: ' + normalized['next_step'] if normalized['next_step'] else '') if part)
            self.setToolTip(detail)
            self.setAccessibleDescription(detail)
            for label in (self.state_label, self.summary, self.next_step):
                label.setToolTip(detail)
        self._refresh_details()
        # The header's dedicated resume control already explains this pause.
        self.setVisible(not (self.compact and normalized.get('hold_reason') == 'visual_trials'))
        return True

    def _refresh_details(self):
        rows = recent_rejections()
        self.details.setVisible(bool(rows))
        if self._dialog is not None:
            self._dialog.refresh(rows)
        if rows or self._dialog is not None:
            self._details_timer.start(2000 if self._dialog is not None else 15000)
        else:
            self._details_timer.stop()

    def _show_details(self):
        if self._dialog is None:
            self._dialog = _RouteDetails(self)
            self._dialog.finished.connect(self._close_details)
        self._refresh_details()
        self._dialog.show()
        self._dialog.raise_()

    def _close_details(self):
        self._dialog.deleteLater()
        self._dialog = None
        self._refresh_details()

    def _action(self):
        if self.snapshot.get('action') in self.ACTIONS:
            self.actionRequested.emit(self.snapshot['action'])
