"""Read-only view of Harley's saved agenda and recorded self-assessment actions."""
from datetime import datetime
from math import ceil

from PyQt6.QtCore import Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QTextOption
from PyQt6.QtWidgets import (QFrame, QHBoxLayout, QLabel, QPushButton, QScrollArea, QSizePolicy,
                             QTextEdit, QVBoxLayout, QWidget)


def _label(text='', name=''):
    widget = QLabel(text)
    widget.setObjectName(name)
    widget.setTextFormat(Qt.TextFormat.PlainText)
    widget.setWordWrap(True)
    widget.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    widget.setMinimumWidth(0)
    return widget


def _button(text, tip):
    widget = QPushButton(text)
    widget.setObjectName('quiet')
    widget.setToolTip(tip)
    widget.setCursor(Qt.CursorShape.PointingHandCursor)
    return widget


def _time_text(stamp):
    if not stamp:
        return ''
    try:
        moment = datetime.fromisoformat(stamp).astimezone()
    except (TypeError, ValueError, OSError, OverflowError):
        return ''
    if moment.date() == datetime.now().date():
        return moment.strftime('%H:%M')
    return moment.strftime('%d %b %H:%M')


def _compact(text, limit):
    line = ' '.join(text.split())
    if len(line) <= limit:
        return line
    excerpt = line[:limit].rsplit(' ', 1)[0] or line[:limit]
    return excerpt.rstrip() + '…'


class _Passage(QTextEdit):
    """Selectable plain text that wraps paths and other unbroken strings at panel width."""
    def __init__(self, *, muted=False):
        super().__init__()
        self.setReadOnly(True)
        self.setAcceptRichText(False)
        self.setWordWrapMode(QTextOption.WrapMode.WrapAtWordBoundaryOrAnywhere)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.document().setDocumentMargin(0)
        color = '#929FB5' if muted else '#E2E6EC'
        size = '12px' if muted else '13px'
        self.setStyleSheet(f'QTextEdit {{background: transparent; color: {color}; font-size: {size}; border: 0; padding: 0;}}')
        self.document().documentLayout().documentSizeChanged.connect(
            lambda extent: self.setFixedHeight(max(1, ceil(extent.height()))))

    def setText(self, text):
        if text != self.toPlainText():
            self.setPlainText(text)


class _Decision(QFrame):
    def __init__(self, entry, parent=None):
        super().__init__(parent)
        self.setObjectName('subtleCard')
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(4)
        top = QHBoxLayout()
        top.setSpacing(5)
        self.action = _label(name='section')
        self.action.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.when = _label(name='muted')
        top.addWidget(self.action, 1)
        top.addWidget(self.when)
        layout.addLayout(top)
        self.result = _Passage()
        layout.addWidget(self.result)
        self.detail = _Passage(muted=True)
        layout.addWidget(self.detail)
        self.expand = _button('Details', 'Show the recorded purpose, status, and outcome of this action.')
        self.expand.setCheckable(True)
        self.expand.setStyleSheet('padding: 2px 7px;')
        self.expand.toggled.connect(self._show_details)
        footer = QHBoxLayout()
        self.status = _label(name='muted')
        footer.addWidget(self.status, 1)
        footer.addWidget(self.expand)
        layout.addLayout(footer)
        self.entry = {}
        self.set_entry(entry)

    def set_entry(self, entry):
        if self.entry == entry:
            return
        self.entry = entry.copy()
        self.action.setText(entry['action'])
        self.when.setText(_time_text(entry.get('updated_at')))
        state = entry.get('status', '')
        labels = {'running': ('Running', '#91B5FF'), 'paused': ('Paused', '#E3C586'),
                  'completed': ('Completed', '#91DCC9'), 'failed': ('Failed', '#F1A2AA'),
                  'cancelled': ('Cancelled', '#B9C3D2')}
        title, color = labels.get(state, ('Recorded', '#B9C3D2'))
        origin = entry.get('origin', '')
        count = entry.get('attempts', 1)
        attempts = f'{count} attempts' if type(count) is int and count > 1 else ''
        self.status.setText(' · '.join(filter(None, [title, attempts, origin])))
        self.status.setStyleSheet(f'color: {color}; font-weight: 600; font-size: 11px;')
        self.expand.setAccessibleName('Details for ' + entry['action'])
        self._show_details(self.expand.isChecked())

    def _show_details(self, opened):
        intent = self.entry.get('intent') or ''
        outcome = self.entry.get('outcome') or ''
        summary = outcome or intent
        prefix = 'Intent · ' if intent and not outcome else ''
        self.result.setText(prefix + _compact(summary, 140))
        self.result.setVisible(bool(summary) and not opened)
        fields = []
        if self.entry.get('goal_choice'):
            reason = self.entry.get('goal_reason') or ''
            fields.append('Goal decision\n' + self.entry['goal_choice'] + ('\n' + reason if reason else ''))
        if intent:
            fields.append('Recorded intent\n' + intent)
        if outcome:
            fields.append('Observed outcome\n' + outcome)
        count = self.entry.get('attempts', 1)
        if type(count) is int and count > 1:
            first, last = (_time_text(self.entry.get(key)) for key in ('first_at', 'updated_at'))
            span = f' · {first} – {last}' if first and last else ''
            fields.append(f'{count} recorded attempts{span}')
        self.detail.setText('\n\n'.join(fields))
        self.detail.setVisible(bool(fields) and opened)
        self.expand.setVisible(bool(fields))
        self.expand.setText('Less' if opened else 'Details')


class ActivityOverview(QWidget):
    refresh_requested = pyqtSignal()
    questions_requested = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAccessibleName('Decisions and plans')
        self.refresh_timer = QTimer(self)
        self.refresh_timer.setInterval(8000)
        self.refresh_timer.timeout.connect(self.refresh_requested)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        outer.addWidget(self.scroll)
        body = QWidget()
        body.setObjectName('activityBody')
        body.setStyleSheet('QWidget#activityBody { background-color: #181D28; }')
        layout = QVBoxLayout(body)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(7)
        top = QHBoxLayout()
        top.addWidget(_label('Decisions & plans', 'section'), 1)
        self.refresh = _button('Refresh', 'Read the latest saved activity.')
        self.refresh.clicked.connect(self.refresh_requested)
        top.addWidget(self.refresh)
        layout.addLayout(top)
        self.scheduler = _Passage(muted=True)
        layout.addWidget(self.scheduler)
        self.plan_box = QFrame()
        self.plan_box.setObjectName('subtleCard')
        plan_layout = QVBoxLayout(self.plan_box)
        plan_layout.setContentsMargins(10, 9, 10, 9)
        plan_layout.setSpacing(5)
        plan_layout.addWidget(_label('Current agenda', 'section'))
        self.agenda_source = _label(name='muted')
        plan_layout.addWidget(self.agenda_source)
        self.goal = _Passage()
        plan_layout.addWidget(self.goal)
        self.more = _button('Read full agenda', 'Show the complete saved objective.')
        self.more.setStyleSheet('padding: 2px 7px;')
        self.more.setCheckable(True)
        self.more.toggled.connect(self._show_goal)
        plan_layout.addWidget(self.more, 0, Qt.AlignmentFlag.AlignLeft)
        layout.addWidget(self.plan_box)
        self.waiting_title = _label('Waiting for you', 'section')
        pending = QHBoxLayout()
        pending.addWidget(self.waiting_title, 1)
        self.answer = _button('Questions', 'Open your pending questions and answer one.')
        self.answer.setStyleSheet('padding: 2px 7px;')
        self.answer.clicked.connect(self.questions_requested)
        pending.addWidget(self.answer)
        layout.addLayout(pending)
        self.waiting = _Passage()
        layout.addWidget(self.waiting)
        self.external_title = _label('Needs external evidence', 'section')
        self.external = _Passage(muted=True)
        layout.addWidget(self.external_title)
        layout.addWidget(self.external)
        self.timeline_title = _label('Recent actions', 'section')
        layout.addWidget(self.timeline_title)
        self.timeline = QVBoxLayout()
        self.timeline.setSpacing(6)
        layout.addLayout(self.timeline)
        self.empty = _label(name='muted')
        layout.addWidget(self.empty)
        layout.addStretch(1)
        self.scroll.setWidget(body)
        self.rows = {}
        self.order = []
        self.agenda = ''
        self.set_snapshot({})

    def _show_goal(self, opened):
        brief = _compact(self.agenda, 148)
        self.goal.setText((self.agenda if opened else brief) or 'No open agenda.')
        self.more.setVisible(bool(brief and brief.endswith('…') and brief != self.agenda))
        self.more.setText('Show less' if opened else 'Read full agenda')

    def showEvent(self, event):
        super().showEvent(event)
        self.refresh_timer.start()
        self.refresh_requested.emit()

    def hideEvent(self, event):
        self.refresh_timer.stop()
        super().hideEvent(event)

    def set_snapshot(self, snapshot):
        error = snapshot.get('error') or ''
        if error:
            snapshot = {}
        self.scheduler.setText(error or snapshot.get('scheduler') or 'Waiting for activity status.')
        self.plan_box.setVisible(not error)
        self.timeline_title.setVisible(not error)
        plan = snapshot.get('agenda') or {}
        agenda = plan.get('text') or ''
        author = {'reflection': 'Set by Harley', 'user': 'Set by user'}.get(plan.get('source'), '')
        provenance = ' · '.join(filter(None, [author, _time_text(plan.get('created_at'))]))
        self.agenda_source.setText(provenance)
        self.agenda_source.setVisible(bool(agenda and provenance))
        if self.agenda != agenda:
            self.agenda = agenda
            self.more.setChecked(False)
        self._show_goal(self.more.isChecked())
        questions = [row['text'] for row in snapshot.get('questions', ()) if row.get('text')]
        self.waiting_title.setVisible(bool(questions))
        self.answer.setVisible(bool(questions))
        self.waiting.setVisible(bool(questions))
        heading = 'Waiting for you' + (f' ({len(questions)})' if len(questions) > 1 else '')
        self.waiting_title.setText(heading)
        self.waiting.setText(_compact(questions[0], 160) if questions else '')
        external = snapshot.get('external') or []
        self.external_title.setVisible(bool(external))
        self.external.setVisible(bool(external))
        self.external.setText('\n'.join(external))
        recent = [entry for entry in snapshot.get('recent', ()) if entry.get('id') and entry.get('action')]
        ids = [entry['id'] for entry in recent]
        for identifier in self.rows.keys() - set(ids):
            old = self.rows.pop(identifier)
            self.timeline.removeWidget(old)
            old.hide()
            old.deleteLater()
        reordered = ids != self.order
        for index, entry in enumerate(recent):
            identifier = entry['id']
            if identifier in self.rows:
                widget = self.rows[identifier]
                widget.set_entry(entry)
            else:
                widget = self.rows[identifier] = _Decision(entry)
            if reordered:
                self.timeline.insertWidget(index, widget)
        self.order = ids
        self.empty.setText('No saved actions to show.')
        self.empty.setVisible(not ids and not error)
