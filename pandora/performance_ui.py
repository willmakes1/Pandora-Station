"""On-demand harness performance from content-free receipts and local task labels."""
from datetime import datetime
from threading import Thread

from PyQt6.QtCore import Qt, pyqtSignal, QSignalBlocker
from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QComboBox, QTableWidget, QTableWidgetItem, QHeaderView, QStyledItemDelegate, QFrame)


_PHASES = {
    'idle_agenda_decision': 'Choose tool + inputs',
    'idle_agenda_step': 'Choose tool',
    'idle_agenda_arguments': 'Prepare inputs',
    'idle_agenda_resume': 'Resume task',
    'idle_read_continuation': 'Continue reading',
    'idle_goal_assessment': 'Review goal',
    'idle_agenda_effect_review': 'Review result',
    'idle_planning': 'Plan work',
}


def _duration(seconds):
    if seconds is None:
        return '—'
    if seconds < 60:
        return f'{seconds:.2f}s'
    minutes, seconds = divmod(round(seconds), 60)
    return f'{minutes}m {seconds:02d}s' if minutes < 60 else f'{minutes // 60}h {minutes % 60:02d}m'


def _length_tip(size):
    return (f"{size['tokens']:,.0f} output tokens · {size['tokens'] / size['median']:.1f}× "
            f"the median of {size['median']:,g} across {size['samples']} earlier completions.\n"
            "Same model, provider, phase and task label. Prompt sizes within a factor of two.\n"
            "Long means at least 4,096 tokens and 4× the usual output. Length alone cannot establish repetition.")


def _task_details(memory, task_id, data):
    """Use an already open profile. Keep titles and saved counts out of SQLite."""
    if memory is None or getattr(memory, '_graph', None) is None or getattr(memory, '_closed', False):
        return
    try:
        records = memory.harness_records('tasks', limit=500, include_phase=False)
        data['titles'] = {row['id']: ' '.join(row['title'].split())[:75] for row in records}
    except Exception:
        pass
    if not task_id:
        return
    facts = []
    try:
        brief = memory.work_brief(task_id, compact=True)
        checks = brief.get('checklist', {})
        if checks.get('total'):
            facts.append(f"{checks['supported']}/{checks['total']} criteria with evidence")
    except Exception:
        pass
    try:
        from .research_continuity import _bound
        from .research_workspace import _path, _load, research_root
        from .research_progress import stored_research_progress
        bound = _bound(memory, ['work:' + task_id])
        if bound:
            progress = stored_research_progress(_load(_path(research_root(memory), bound)))
            coverage = progress['coverage']
            facts.extend([f"{coverage['discovered']} candidates", f"{coverage['source_available']} with sources",
                          f"{coverage['assessed']} assessed"])
            if coverage.get('stale_assessments'):
                facts.append(f"{coverage['stale_assessments']} stale assessments")
            latest = progress.get('latest_ranking')
            facts.append(f"{latest['ranked']} ranked" + (' (stale)' if latest['stale'] else '') if latest else 'No ranking')
    except Exception:
        facts.append('Research coverage unavailable')
    data['progress'] = facts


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
    loaded = pyqtSignal(str, object, str)

    def __init__(self, parent=None, *, directory=None, memory=None):
        super().__init__(parent)
        self.directory, self.memory = directory, memory
        self._busy, self._data = False, None
        layout = QVBoxLayout(self)
        top = QHBoxLayout()
        self.tasks = QComboBox()
        self.tasks.setMinimumContentsLength(10)
        self.tasks.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.tasks.setToolTip('Filter by saved task. Unlinked events are included in All work.')
        self.tasks.addItem('All work', '')
        self.tasks.currentIndexChanged.connect(self.refresh)
        top.addWidget(self.tasks, 1)
        self.view = QComboBox()
        for label, key in [('Generation phases', 'phases'), ('Tool calls', 'tools'),
                           ('Recent events', 'events'), ('All-time totals', 'totals')]:
            self.view.addItem(label, key)
        self.view.setToolTip('View recent timings or cumulative counts for this task.')
        self.view.currentIndexChanged.connect(self._render)
        top.addWidget(self.view)
        self.reload = QPushButton('Refresh')
        self.reload.setToolTip('Read local measurements and saved progress without interrupting work.')
        self.reload.clicked.connect(self.refresh)
        top.addWidget(self.reload)
        layout.addLayout(top)
        self.cards = {}
        line = QHBoxLayout()
        for key, label, color, hint in (
            ('elapsed', 'Generation time', '#78c8ef', 'Sum of measured model call durations. Parallel calls may overlap.'),
            ('errors', 'Tool failures', '#eca48b', 'Failed executions / tool calls. Sequence and workflow wrappers are separate.'),
            ('steps', 'In sequences', '#baa8f2', 'Sequence steps / calls with known sequence membership. Replays are excluded.'),
            ('checks', 'Checks passed', '#8ed9c4', 'Passed / reported checks for projects, geometry, browser tests and nonempty ranking calculations. These checks do not certify project completion or forecast accuracy.')):
            card = QFrame()
            card.setObjectName('timingCard')
            card.setStyleSheet('QFrame#timingCard {background:#17212f; border:1px solid #33465a; border-radius:7px;}')
            card.setToolTip(hint)
            inside = QVBoxLayout(card)
            inside.setContentsMargins(10, 7, 10, 7)
            inside.setSpacing(2)
            value = QLabel('—')
            value.setStyleSheet(f'color:{color}; font-weight:600; font-size:18px;')
            title = QLabel(label)
            title.setObjectName('muted')
            inside.addWidget(value)
            inside.addWidget(title)
            self.cards[key] = value
            line.addWidget(card, 1)
        layout.addLayout(line)
        self.summary = QLabel()
        self.progress = QLabel()
        self.progress.setToolTip('Current saved records for this task. Reading existing data does not increase these counts.')
        for text in (self.summary, self.progress):
            text.setTextFormat(Qt.TextFormat.PlainText)
            text.setWordWrap(True)
            layout.addWidget(text)
        self.progress.hide()
        self.table = QTableWidget(0, 0)
        self.table.verticalHeader().hide()
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setAlternatingRowColors(True)
        self.table.setItemDelegate(_DurationBar(self.table))
        layout.addWidget(self.table, 1)
        self.note = QLabel()
        self.note.setObjectName('muted')
        self.note.setWordWrap(True)
        layout.addWidget(self.note)
        self.loaded.connect(self._loaded)

    def showEvent(self, event):
        super().showEvent(event)
        self.refresh()

    def refresh(self, *_):
        task = self.tasks.currentData()
        self._data = None
        self.table.setRowCount(0)
        self.progress.hide()
        self.note.clear()
        self.note.setToolTip('')
        self.summary.setText('Reading saved timings…')
        for value in self.cards.values():
            value.setText('—')
        if self._busy:
            return
        self._busy = True
        self.reload.setEnabled(False)
        directory, memory, signal = self.directory, self.memory, self.loaded

        def work():
            from .performance_timeline import snapshot
            try:
                data = snapshot(directory=directory, task_id=task, analyze=True)
                _task_details(memory, task, data)
                error = ''
            except Exception as exc:
                data, error = None, type(exc).__name__
            try:
                signal.emit(task, data, error)
            except RuntimeError:
                pass  # The dialog was closed while loading.

        Thread(target=work, name='Pandora timing view', daemon=True).start()

    def _loaded(self, task, data, error):
        self._busy = False
        self.reload.setEnabled(True)
        if self.tasks.currentData() != task:
            self.refresh()
            return
        if error:
            self.summary.setText('Timings unavailable (' + error + '). Try Refresh.')
            return
        self._data = data
        with QSignalBlocker(self.tasks):
            self.tasks.clear()
            self.tasks.addItem('All work', '')
            titles = data.get('titles', {})
            for key in sorted(data['tasks'], key=lambda k: (k not in titles, titles.get(k, k).casefold())):
                title = f'{titles[key]} · {key[:8]}' if titles.get(key) else key
                self.tasks.addItem(title, key)
                self.tasks.setItemData(self.tasks.count() - 1, key, Qt.ItemDataRole.ToolTipRole)
            index = self.tasks.findData(task)
            self.tasks.setCurrentIndex(max(0, index))
        if index < 0:
            self.refresh()
            return
        info = data['analysis']
        if any(row['samples'] for row in info['phases']):
            self.cards['elapsed'].setText(_duration(sum(row['seconds'] for row in info['phases'])))
        for key, num, den in [('errors', 'failures', 'calls'), ('steps', 'sequence_steps', 'linked_calls'),
                              ('checks', 'passed', 'checks')]:
            self.cards[key].setText(f'{info[num]} / {info[den]}' if info[den] else '—')
        saved = '  ·  '.join(data.get('progress', []))
        self.progress.setText('Saved now   ' + saved)
        self.progress.setVisible(bool(saved))
        self._render()

    def _render(self, *_):
        if self._data is None:
            return
        key = self.view.currentData()
        info = self._data['analysis']
        self.note.setToolTip('')
        for value in self.cards.values():
            value.parentWidget().setVisible(key != 'totals')
        repeats = f"{info['repeats']} repeat reads" if info['inspections'] else 'No tracked reads'
        self.summary.setText(f"{info['retained']:,} retained events   ·   {info['generations']:,} generations   ·   "
                             f"{info['rejected']} schema rejections   ·   {repeats}")
        if not info['retained']:
            self.summary.setText('No recent timings for this selection. See All-time totals for older work.')
        if key == 'totals':
            self._totals()
        elif key == 'events':
            self._recent()
        else:
            phases = key == 'phases'
            headers = [('Phase' if phases else 'Tool'), 'Calls', 'Time', 'Median', 'Failed']
            headers.extend(['Rejected'] if phases else ['Re-reads', 'Passed'])
            rows = []
            for group in info[key]:
                row = [(_PHASES.get(group['key'], group['key'].replace('_', ' ')) if phases else group['key']),
                       group['count'], group['seconds'] if group['samples'] else None, _duration(group['median']), group['failed']]
                row.extend([group['rejected']] if phases else [
                    group['repeats'] if group['inspections'] else '—',
                    f"{group['passed']}/{group['checks']}" if group['checks'] else '—'])
                rows.append(row)
            self._rows(headers, rows, 2, 0, groups=info[key])
            if phases:
                lengths = info.get('long_outputs', {})
                if lengths:
                    largest = max(lengths.values(), key=lambda size: size['tokens'])
                    self.note.setText(f"Long outputs · {len(lengths)}   Largest · {largest['tokens']:,.0f} tokens   "
                                      "Hover for comparison.")
                    self.note.setToolTip(_length_tip(largest))
                else:
                    self.note.setText('Sorted by total measured time. Rejected responses may also count as failures. A dash indicates missing measurements.')
            else:
                prefix = (f"{info['starts']} sequence starts · {info['sequence_failures']} failed requests of {info['sequence_requests']}. "
                          if info['sequence_requests'] else '')
                self.note.setText(prefix + 'Repeated reads match prior signatures and may be intentional. Wrappers appear in Recent events.')

    def _totals(self):
        totals = self._data['totals']
        gens = [r for r in totals if r['kind'] == 'generation']
        tools = [r for r in totals if r['kind'] == 'tool']
        self.summary.setText(f"{sum(r['count'] for r in gens):,} generations   ·   "
                             f"{sum(r['validation_failed'] for r in gens):,} schema rejections   ·   "
                             f"{sum(r['count'] for r in tools):,} tools   ·   {sum(r['failed'] for r in tools):,} failed tools")
        rows = []
        for title, metric, group in [('Generation wall time', 'seconds', gens), ('Worker load', 'load_seconds', gens),
                ('Prompt processing', 'prefill_seconds', gens), ('Token generation', 'generation_seconds', gens),
                ('Worker wait', 'wait_seconds', gens), ('Tool wall time', 'seconds', tools),
                ('Prompt tokens', 'prompt_tokens', gens), ('Output tokens', 'output_tokens', gens),
                ('Reused tokens', 'reused_tokens', gens)]:
            samples = sum(r.get(metric + '_samples', 0) for r in group)
            total = sum(r.get(metric, 0) for r in group)
            rows.append([title, f'{total:,.1f}' if samples else '—', samples])
        self._rows(['Measurement', 'Seconds / count', 'Samples'], rows, None, 0)
        self.note.setText('Includes older work beyond retained events. Timings can overlap. Missing samples stay unknown.')

    def _recent(self):
        rows, tips = [], {}
        lengths = self._data['analysis'].get('long_outputs', {})
        for event in self._data['events']:
            key = event.get('phase') or event.get('operation') or event['kind']
            title = _PHASES.get(key, key)
            if event.get('mode'):
                title += '.' + event['mode']
            state = event.get('state') or '—'
            if event.get('validation_failed'):
                state = 'rejected'
            elif 'passed' in event:
                state = 'passed' if event['passed'] else 'check failed'
            elif event.get('replayed'):
                state += ' · replay'
            elif event.get('id') in lengths:
                state += ' · long'
                tips[len(rows)] = _length_tip(lengths[event['id']])
            if event.get('sequence_step'):
                title = '↳ ' + title
            rows.append([datetime.fromtimestamp(event['at']).strftime('%m-%d %H:%M:%S'),
                         title, state, event.get('seconds'), event.get('model', ''), event.get('task_id', '')])
        self._rows(['Time', 'Phase / tool', 'Outcome', 'Duration', 'Model', 'Task'], rows, 3, 1)
        for index, tip in tips.items():
            item = self.table.item(index, 2)
            item.setForeground(QColor('#f0c67c'))
            item.setToolTip(tip)
        self.note.setText(f'Newest {len(rows)} records. ↳ marks a sequence step. A completed call alone does not confirm success.')

    def _rows(self, headers, rows, duration, stretch, *, groups=None):
        self.table.setColumnCount(len(headers))
        self.table.setHorizontalHeaderLabels(headers)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        header.setSectionResizeMode(stretch, QHeaderView.ResizeMode.Stretch)
        for j, name in enumerate(headers):
            if j != stretch:
                self.table.setColumnWidth(j, max(76, self.fontMetrics().horizontalAdvance(name) + 24,
                    138 if stretch and j in (0, 2, 4, 5) else 0))
        self.table.setRowCount(len(rows))
        longest = max((row[duration] or 0 for row in rows), default=0) if duration is not None else 0
        for i, row in enumerate(rows):
            for j, value in enumerate(row):
                text = _duration(value) if j == duration else str(value)
                item = QTableWidgetItem(text)
                tip = text
                if groups and j in (0, 2, 3):
                    tip = f"{groups[i]['key']} · {groups[i]['samples']} timed calls"
                if j == duration and value is not None:
                    if longest:
                        item.setData(Qt.ItemDataRole.UserRole, value / longest)
                    tip += f' · {value:,.3f}s'
                if (headers[j] in ('Failed', 'Rejected') and value) or text in {'failed', 'rejected', 'check failed'}:
                    item.setForeground(QColor('#ec929b'))
                if text == 'passed':
                    item.setForeground(QColor('#8ed9c4'))
                item.setToolTip(tip)
                self.table.setItem(i, j, item)
