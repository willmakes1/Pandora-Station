"""Persistent, public work summaries; separate from transient generation text."""
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QPainter
from PyQt6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QSizePolicy, QVBoxLayout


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


class WorkStatusStrip(QFrame):
    actionRequested = pyqtSignal(str)
    STATES = {'working': ('Working', '#A7C7FA'), 'paused': ('Paused', '#EDC678'),
              'error': ('Needs attention', '#F38B8B'), 'finished': ('Turn finished', '#86D5B5'),
              'waiting': ('Waiting', '#B9C8EF')}
    ACTIONS = {'activity': ('Review activity', 'Open Activity controls to review and explicitly resume work. Opening does not start it.'),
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
                title = {'activity': 'Review', 'kanban': 'Task', 'prompt': 'Prompt'}[route]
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
        self.show()
        return True

    def _action(self):
        if self.snapshot.get('action') in self.ACTIONS:
            self.actionRequested.emit(self.snapshot['action'])
