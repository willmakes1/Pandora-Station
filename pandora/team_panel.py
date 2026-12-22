"""Paired text review, enabled only by a local operator launch option."""
from datetime import datetime, timezone
import json
import os
import platform
import time
import uuid

from PyQt6.QtCore import Qt, QTimer, pyqtSignal
from PyQt6.QtWidgets import (QApplication, QCheckBox, QComboBox, QHBoxLayout, QLabel, QPlainTextEdit,
                             QPushButton, QScrollArea, QVBoxLayout, QWidget)

from .generation_stream import live_stream
from .team_session import PeerLink, TeamError, review


def _label(value, wrap=False):
    w = QLabel()
    w.setTextFormat(Qt.TextFormat.PlainText)
    w.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    w.setWordWrap(wrap)
    w.setText(value)
    return w


def usage_text(data):
    fields = ['—' if n is None else str(n) for n in data[:2]]
    duration = '—' if data[2] is None else f'{data[2]/1000:.1f}s'
    return f'{fields[0]} in  /  {fields[1]} out  ·  {duration}'


class TeamPanel(QScrollArea):
    update_run = pyqtSignal(str, str, object)

    def __init__(self, controller, config):
        super().__init__()
        self.controller, self.config = controller, config
        self.setWidgetResizable(True)
        self.setFrameShape(QScrollArea.Shape.NoFrame)
        body = QWidget()
        self.setWidget(body)
        layout = QVBoxLayout(body)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(7)
        bar = QHBoxLayout()
        self.mode = QComboBox()
        self.mode.addItems(['Both agents', 'Peer only'])
        self.mode.setToolTip('Both agents work independently, then the local model compares. Peer only coordinates without local inference.')
        self.role = QComboBox()
        self.role.addItems(['Review', 'Extract'])
        self.role.setToolTip('Ask for a second opinion or pull values from the text.')
        self.usage = QCheckBox('Show usage')
        self.usage.setToolTip('Per-call tokens and time, where reported. No prices, power estimates or tracing service.')
        bar.addWidget(self.mode)
        bar.addWidget(self.role)
        bar.addStretch()
        bar.addWidget(self.usage)
        layout.addLayout(bar)
        self.brief = QPlainTextEdit()
        self.brief.setPlaceholderText('Only the text here goes to your paired endpoint. Keep secrets out.')
        self.brief.setAccessibleName('Shared text')
        self.brief.setMinimumHeight(64)
        self.brief.setMaximumHeight(115)
        layout.addWidget(self.brief)
        row = QHBoxLayout()
        self.sample = QPushButton('Example')
        self.sample.clicked.connect(self.example)
        self.sample.setToolTip('Fill a blank brief with a sample. Nothing is sent.')
        self.size = _label('')
        self.run = QPushButton('Send to team')
        self.run.setObjectName('primary')
        self.run.setToolTip('Send this text to the paired SSH endpoint for this run. No conversation or files are included.')
        self.stop = QPushButton('Stop')
        self.stop.setToolTip('Cancel this run and discard late answers. An in-flight model call may finish on the peer.')
        self.stop.clicked.connect(self.stop_run)
        self.run.clicked.connect(self.start)
        for widget in (self.sample, self.size):
            row.addWidget(widget)
        row.addStretch()
        row.addWidget(self.stop)
        row.addWidget(self.run)
        layout.addLayout(row)
        self.state = _label('Paired text review · nothing sent', True)
        self.state.setStyleSheet('font-weight:600; color:#65dad1')
        layout.addWidget(self.state)
        self.results = {}
        for key, name in [('local','Local'), ('remote','Peer'), ('summary','Comparison')]:
            line = QHBoxLayout()
            title = _label(name)
            title.setFixedWidth(91)
            title.setStyleSheet('color:#92aac9')
            line.addWidget(title, 0, Qt.AlignmentFlag.AlignTop)
            self.results[key] = _label('—', True)
            line.addWidget(self.results[key], 1)
            layout.addLayout(line)
        self.counts = _label('', True)
        self.counts.setStyleSheet('color:#a8bbd6')
        self.counts.setToolTip('Model calls can overlap. Elapsed time includes connection and coordination. Missing counts stay blank.')
        line = QHBoxLayout()
        line.addWidget(self.counts, 1)
        self.copy_usage = QPushButton('Copy usage')
        self.copy_usage.setToolTip('Copy model names, capacity, elapsed time and reported token counts as JSON. Excludes the brief and answers.')
        self.copy_usage.clicked.connect(self.copy_report)
        line.addWidget(self.copy_usage)
        layout.addLayout(line)
        layout.addStretch()
        self.update_run.connect(self.event_received)
        self.brief.textChanged.connect(self.refresh)
        self.mode.currentIndexChanged.connect(self.refresh)
        self.usage.toggled.connect(self.refresh)
        self.timer = QTimer(self, interval=1000)
        self.timer.timeout.connect(self.tick)
        self.revision = 0
        self.calls = {}
        self.specs = {}
        self.busy = False
        self.refresh()

    def example(self):
        if not self.brief.toPlainText().strip():
            self.brief.setPlainText('Return only the code of the ready sample. K3 is on hold. R7 is ready. P2 is archived.')

    def refresh(self):
        size = len(self.brief.toPlainText().encode())
        self.size.setText(f'{size:,} / 2,800 bytes')
        self.run.setEnabled(not self.busy and size <= 2800 and bool(self.brief.toPlainText().strip()))
        self.run.setText('Send to peer' if self.mode.currentIndex() else 'Send to team')
        self.stop.setEnabled(self.busy)
        self.sample.setEnabled(not self.busy and not self.brief.toPlainText().strip())
        self.brief.setReadOnly(self.busy)
        for control in (self.mode, self.role, self.usage):
            control.setEnabled(not self.busy)
        self.counts.setVisible(self.usage.isChecked() and bool(self.calls))
        self.copy_usage.setVisible(self.usage.isChecked() and bool(self.calls) and not self.busy)

    def copy_report(self):
        if self.busy or not self.usage.isChecked() or not self.calls:
            return
        payload = {'run_id': self.run_id, 'revision': self.revision, 'role': self.sent_role,
                   'status': self.outcome, 'started_utc': self.started_utc, 'elapsed_ms': self.elapsed_ms,
                   'models': self.specs, 'calls': [
                       {'stage': stage, 'node': 'Peer' if stage == 'Peer' else 'Local',
                        'input_tokens': row[0], 'output_tokens': row[1], 'elapsed_ms': row[2]}
                       for stage, row in self.calls.items()]}
        QApplication.clipboard().setText(json.dumps(payload, ensure_ascii=False, indent=2))
        self.controller.window.set_status('Usage copied · no prompts or answers')

    def stop_run(self):
        if self.busy and self.controller.job_kind == 'team':
            self.controller.cancel.set()
            self.state.setText('Stopping · checking the handoff')
            self.stop.setEnabled(False)

    def tick(self):
        seconds = int(time.monotonic() - self.started)
        self.state.setText(f'{self.stage}   ·   {seconds//60}:{seconds%60:02d}')

    def start(self):
        if self.busy or not self.run.isEnabled():
            return
        c = self.controller
        idle = getattr(c, 'idle', None)
        if idle and (idle.working() or (idle.worker and idle.worker.is_alive())):
            self.state.setText('Pause autonomous work before sending a brief.')
            return
        settings = c.current()
        both = not self.mode.currentIndex()
        if both and (settings.get('agent_provider') != 'llama_cached' or not settings.get('agent_model')):
            self.state.setText('Choose a local cached model or use Peer only.')
            return
        text = self.brief.toPlainText()
        role = self.role.currentText().lower()
        metrics = self.usage.isChecked()
        revision = self.revision + 1
        def local():
            return c.reasoning_client(settings), settings['agent_model']
        def execute(cancel):
            report = self.update_run.emit
            try:
                outcome = review(PeerLink(self.config), text, role, revision, cancel, report,
                                 local=local if both else None, metrics=metrics)
            except Exception as exc:
                failure = str(exc) if isinstance(exc, TeamError) else f'Review failed ({type(exc).__name__}). Check the local runtime.'
                report('error', 'Stopped' if cancel.is_set() else failure, None)
                if not cancel.is_set():
                    raise TeamError(failure) from None
            else:
                report('finish', outcome, None)
        started_utc = datetime.now(timezone.utc).isoformat(timespec='milliseconds')
        started = time.monotonic()
        if not c.run(execute, 'Starting paired review', kind='team'):
            self.state.setText('Team review did not start. Check the status bar.')
            return
        self.busy = True
        c.window.generation_rain.set_team_active(True)
        self.revision = revision
        self.calls.clear()
        self.specs.clear()
        self.run_id = None
        self.sent_role = role
        self.started_utc = started_utc
        if metrics and both:
            self.specs['Local'] = dict(architecture=platform.machine(), logical_cpus=os.cpu_count(),
                                       context=settings.get('agent_context'))
        self.notice = ''
        for key, label in self.results.items():
            label.setText('Off' if not both and key != 'remote' else 'Waiting')
        self.started = started
        self.stage = f'Revision {revision} · connecting'
        self.state.setStyleSheet('color:#65dad1; font-weight:600')
        self.tick()
        self.timer.start()
        self.refresh()

    def event_received(self, kind, text, data):
        if not self.busy:
            return
        if kind == 'run':
            self.run_id = text
            return
        if kind == 'spec':
            self.specs.setdefault(text, {}).update(data)
            return
        if kind == 'usage':
            self.calls[text] = data
            self.counts.setText('\n'.join(f'{stage}    {usage_text(row)}' for stage, row in self.calls.items()))
            self.counts.show()
            return
        if kind in ('mine', 'theirs', 'summary'):
            self.results[{'mine':'local','theirs':'remote','summary':'summary'}[kind]].setText(text)
            if kind != 'theirs':
                return  # Local model output already streams in its own channel.
            self.stage = 'Peer replied'
        elif kind in ('local', 'remote'):
            self.results[kind].setText(text)
            self.stage = 'Working' if kind == 'local' else f'Peer · {text}'
        elif kind in ('finish', 'error'):
            self.timer.stop()
            self.outcome = 'completed' if kind == 'finish' else 'stopped' if text == 'Stopped' else 'failed'
            self.controller.window.generation_rain.set_team_active(False)
            self.elapsed_ms = round((time.monotonic() - self.started) * 1000)
            self.busy = False
            self.stage = f'{text} · {self.notice}' if self.notice else text
            self.controller.window.set_status('Team · ' + self.stage)
            if kind == 'error':
                self.state.setStyleSheet('color:#ffbf74; font-weight:600')
                for label in self.results.values():
                    if label.text() in ('Waiting','Running','Queued','Reviewing independently'):
                        label.setText('—')
            self.refresh()
        elif kind == 'warning':
            self.notice = text
        else:
            self.stage = text if kind == 'team' else 'Peer connected'
        self.tick()
        if kind == 'local':
            text = 'Local · '+text
        elif kind == 'remote':
            text = 'Peer · '+text
        live_stream.team_event(uuid.uuid4().hex, text, peer=kind in ('theirs','peer'))


def install_team_panel(controller):
    tabs = controller.window.harley_details
    panel = TeamPanel(controller, os.environ['PANDORA_TEAM_SSH_CONFIG'])
    tabs.addTab(panel, 'Team')
    tabs.setCurrentWidget(panel)
    controller.window.team_panel = panel
    return panel
