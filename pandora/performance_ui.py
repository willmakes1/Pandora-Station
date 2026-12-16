"""On-demand timing views, with no prompts or generated content."""
from datetime import datetime
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
                             QComboBox, QTableWidget, QTableWidgetItem, QHeaderView, QStyledItemDelegate)


class _DurationBar(QStyledItemDelegate):
    def paint(self, painter, option, index):
        super().paint(painter, option, index)
        ratio = index.data(Qt.ItemDataRole.UserRole)
        if type(ratio) in (int, float):
            painter.save()
            rect = option.rect.adjusted(4, option.rect.height() - 5, -4, -2)
            rect.setWidth(max(2, int(rect.width() * min(1, ratio))))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor('#68b6dd'))
            painter.drawRoundedRect(rect, 3, 3)
            painter.restore()


class PerformancePanel(QWidget):
    def __init__(self, parent=None, *, directory=None):
        super().__init__(parent)
        self.directory = directory
        layout = QVBoxLayout(self)
        top = QHBoxLayout()
        self.tasks = QComboBox()
        self.tasks.setToolTip('Filter measured work by its saved agenda ID. Older unlinked generations remain under All work.')
        self.tasks.addItem('All work', '')
        self.tasks.currentIndexChanged.connect(self.refresh)
        top.addWidget(self.tasks, 1)
        refresh = QPushButton('Refresh')
        refresh.setToolTip('Read saved timing receipts. No model call or work interruption.')
        refresh.clicked.connect(self.refresh)
        top.addWidget(refresh)
        layout.addLayout(top)
        self.summary = QLabel()
        self.summary.setTextFormat(Qt.TextFormat.PlainText)
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)
        self.metrics = QTableWidget(0, 3)
        self.metrics.setHorizontalHeaderLabels(['Measurement', 'Seconds / count', 'Samples'])
        self.metrics.verticalHeader().hide()
        self.metrics.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.metrics.setColumnWidth(1, 150)
        self.metrics.setColumnWidth(2, 80)
        self.metrics.setMaximumHeight(220)
        self.metrics.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        layout.addWidget(self.metrics)
        self.events = QTableWidget(0, 6)
        self.events.setHorizontalHeaderLabels(['Time', 'Stage / operation', 'Outcome', 'Seconds', 'Model', 'Task'])
        self.events.verticalHeader().hide()
        self.events.setColumnWidth(0, 145)
        self.events.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.events.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.events.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.events.setAlternatingRowColors(True)
        self.events.setItemDelegateForColumn(3, _DurationBar(self.events))
        self.events.setColumnWidth(3, 130)
        self.events.setToolTip('Bars compare observed durations within this page. Container calls are shown but excluded from totals to avoid counting their children twice.')
        layout.addWidget(self.events, 1)
        note = QLabel('Measured components may overlap. Missing measurements stay unknown. Recent inspection repeats are review signals, not proof of wasted work.')
        note.setWordWrap(True)
        note.setObjectName('muted')
        layout.addWidget(note)
        self.refresh()

    def refresh(self, *_):
        from .performance_timeline import snapshot
        task = self.tasks.currentData()
        try:
            data = snapshot(directory=self.directory, task_id=task)
        except Exception as exc:
            self.summary.setText('Timing records unavailable: ' + type(exc).__name__)
            return
        known = {self.tasks.itemData(i) for i in range(self.tasks.count())}
        self.tasks.blockSignals(True)
        for identifier in data['tasks']:
            if identifier not in known:
                self.tasks.addItem(identifier, identifier)
        self.tasks.blockSignals(False)
        totals = data['totals']
        generations = [r for r in totals if r['kind'] == 'generation']
        tools = [r for r in totals if r['kind'] == 'tool']
        count = sum(r['count'] for r in generations)
        rejected = sum(r['validation_failed'] for r in generations)
        self.summary.setText(f'{count} generations · {rejected} rejected structured responses · {sum(r["count"] for r in tools)} tool calls · {data.get("repeated_inspections", 0)} recent repeated inspections')
        rows = []
        for title, key, group in [('Generation wall time', 'seconds', generations),
             ('Worker load', 'load_seconds', generations), ('Prompt processing', 'prefill_seconds', generations),
             ('Token generation', 'generation_seconds', generations), ('Worker wait', 'wait_seconds', generations),
             ('Tool wall time', 'seconds', tools), ('Prompt tokens', 'prompt_tokens', generations),
             ('Output tokens', 'output_tokens', generations), ('Reused tokens', 'reused_tokens', generations)]:
            samples = sum(r.get(key + '_samples', 0) for r in group)
            total = sum(r.get(key, 0) for r in group)
            rows.append((title, f'{total:,.1f}' if samples else 'Unknown', str(samples)))
        self.metrics.setRowCount(len(rows))
        for i, row in enumerate(rows):
            for j, value in enumerate(row):
                self.metrics.setItem(i, j, QTableWidgetItem(value))
        self.events.setRowCount(len(data['events']))
        longest = max([e.get('seconds', 0) for e in data['events']] or [1]) or 1
        for i, event in enumerate(data['events']):
            row = [datetime.fromtimestamp(event['at']).strftime('%m-%d %H:%M:%S'),
                   event.get('operation') or event.get('phase') or event['kind'],
                   event.get('state', '') + (' (container)' if event.get('container') else ''),
                   f'{event["seconds"]:.2f}' if 'seconds' in event else 'Unknown',
                   event.get('model', ''), event.get('task_id', '')]
            for j, value in enumerate(row):
                item = QTableWidgetItem(value)
                item.setToolTip(value)
                if j == 3 and 'seconds' in event:
                    item.setData(Qt.ItemDataRole.UserRole, event['seconds'] / longest)
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                if j == 2:
                    item.setForeground(QColor('#ec929b' if event.get('state') == 'failed' else '#8ed9c4'))
                self.events.setItem(i, j, item)
