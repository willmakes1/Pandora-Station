"""Compact, explicit review of measured helper changes and reusable lessons."""
import json
from threading import Thread

from PyQt6.QtCore import Qt, pyqtSignal, QSignalBlocker
from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import (QCheckBox, QComboBox, QDialog, QHBoxLayout, QLabel, QPlainTextEdit,
    QPushButton, QSplitter, QTabWidget, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
    QMessageBox, QLineEdit, QHeaderView, QFrame, QApplication)


class ImprovementDialog(QDialog):
    loaded = pyqtSignal(object, str)
    lesson_loaded = pyqtSignal(object, str)

    def __init__(self, memory, settings=None, parent=None, *, save_settings=None, run_operation=None):
        super().__init__(parent)
        self.memory, self.settings_source = memory, settings or {}
        self.save_settings, self.run_operation = save_settings, run_operation
        self.rows, self.lesson_rows = [], []
        self.offset = 0; self.next_offset = None; self.busy = False; self._closed = False
        self._lesson_ticket = 0
        self.setWindowTitle('Improve')
        available = QApplication.primaryScreen().availableGeometry()
        self.resize(min(1080, max(640, available.width() - 80)), min(720, max(480, available.height() - 100)))
        layout = QVBoxLayout(self)
        bar = QHBoxLayout()
        self.learn = QCheckBox('Learn reusable lessons')
        self.learn.setToolTip('Allow the agent to save scoped methods with retained evidence. Turning this off keeps existing lessons readable and does not erase project memory.')
        self.mode = QComboBox()
        for title, value in [('Experiments off', 'off'), ('Review adoption', 'propose'), ('Guarded adoption', 'automatic')]:
            self.mode.addItem(title, value)
        self.mode.setToolTip('Controls saved helper experiments only. Review adoption permits proposals and checks but reserves adoption to you. Guarded adoption still requires the existing tool grants and evidence checks; skill permissions remain separate.')
        current = self._settings()
        self._saved_controls = {'agent_reusable_lessons_enabled': current.get('agent_reusable_lessons_enabled', True),
                                'agent_improvement_mode': current.get('agent_improvement_mode', 'automatic')}
        self.learn.setChecked(current.get('agent_reusable_lessons_enabled', True))
        self.mode.setCurrentIndex(max(0, self.mode.findData(current.get('agent_improvement_mode', 'automatic'))))
        self.learn.setEnabled(save_settings is not None); self.mode.setEnabled(save_settings is not None)
        self.learn.toggled.connect(lambda _: self._save_controls('agent_reusable_lessons_enabled'))
        self.mode.currentIndexChanged.connect(lambda _: self._save_controls('agent_improvement_mode'))
        self.refresh_button = QPushButton('Refresh'); self.refresh_button.clicked.connect(self.refresh)
        self.refresh_button.setToolTip('Read saved evidence only. Does not run experiments, restart a model or interrupt work.')
        self.raw = QCheckBox('Raw details'); self.raw.setToolTip('Show full saved measurement fields and hashes. The default view explains results in plain language.')
        self.raw.toggled.connect(self._refresh_details)
        bar.addWidget(self.learn); bar.addWidget(self.mode); bar.addStretch(); bar.addWidget(self.raw); bar.addWidget(self.refresh_button)
        layout.addLayout(bar)
        self.summary = QLabel('Loading saved evidence…'); self.summary.setWordWrap(True); layout.addWidget(self.summary)
        self.tabs = QTabWidget(); layout.addWidget(self.tabs, 1)
        experiments = QWidget(); ex = QVBoxLayout(experiments)
        cards = QHBoxLayout(); self.metric_values = {}
        for key, label, color, tip in (
            ('saved', 'Saved', '#78b7f3', 'Total saved helper experiments across all pages.'),
            ('checked', 'Checked here', '#70d5b1', 'Experiments on this page with a recorded candidate result. A completed check is not necessarily a pass.'),
            ('adopted', 'Adopted here', '#c5a0f2', 'Experiments on this page whose recorded state is adopted.'),
            ('review', 'Review here', '#edba71', 'Experiments on this page awaiting an adoption decision or having a pending change.')):
            frame = QFrame(); frame.setObjectName('improveMetric')
            frame.setStyleSheet('QFrame#improveMetric {border: 1px solid palette(mid); border-radius: 6px;}')
            frame.setToolTip(tip); inside = QVBoxLayout(frame); inside.setContentsMargins(12, 8, 12, 8)
            number = QLabel('—'); number.setStyleSheet('font-size: 22px; font-weight: 600; color: ' + color + ';')
            title = QLabel(label); title.setObjectName('muted'); inside.addWidget(number); inside.addWidget(title)
            self.metric_values[key] = number; cards.addWidget(frame, 1)
        ex.addLayout(cards)
        splitter = QSplitter(Qt.Orientation.Vertical)
        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(['Experiment', 'State', 'Candidate checks', 'Baseline failures', 'Baseline time', 'Candidate time'])
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for column in range(1, 6):
            self.table.horizontalHeader().setSectionResizeMode(column, QHeaderView.ResizeMode.ResizeToContents)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        self.table.verticalHeader().setVisible(False)
        self.table.itemSelectionChanged.connect(self._select_experiment)
        self.table.setToolTip('Recorded frozen-test outcomes. Times are observed process durations; missing values remain unknown.')
        splitter.addWidget(self.table)
        self.detail = QPlainTextEdit(); self.detail.setReadOnly(True); splitter.addWidget(self.detail)
        self.detail.setPlaceholderText('Select a saved experiment to review the goal, frozen checks, measured results and change history.\n\nPropose → run baseline and candidate checks → compare evidence → adopt or reject. Applied changes retain a guarded rollback path.')
        self.detail.setToolTip('Findings, source hashes, sample counts and change/rollback history. These checks do not prove broad competence.')
        splitter.setSizes([280, 220]); ex.addWidget(splitter, 1)
        actions = QHBoxLayout()
        self.previous = QPushButton('Previous'); self.more = QPushButton('Next')
        self.previous.setToolTip('Read the previous page of saved experiments.')
        self.more.setToolTip('Read the next page of saved experiments.')
        self.previous.clicked.connect(lambda: self._page(max(0, self.offset - 30)))
        self.more.clicked.connect(lambda: self._page(self.next_offset))
        actions.addWidget(self.previous); actions.addWidget(self.more); actions.addStretch()
        self.adopt = QPushButton('Adopt'); self.reject_change = QPushButton('Reject'); self.rollback = QPushButton('Roll back')
        for button, decision in ((self.adopt, 'adopt'), (self.reject_change, 'reject'), (self.rollback, 'rollback')):
            button.clicked.connect(lambda _=False, d=decision: self._decision(d)); actions.addWidget(button)
            button.setToolTip('Request ' + decision + ' through the existing guarded workspace operation. Source hashes, current permissions and saved evidence are rechecked.')
        ex.addLayout(actions); self.tabs.addTab(experiments, 'Changes')
        lessons = QWidget(); ll = QVBoxLayout(lessons)
        search = QHBoxLayout(); self.query = QLineEdit(); self.query.setPlaceholderText('Search reusable lessons')
        self.query.setToolTip('Search local methods on demand. Lessons are not inserted into every model request.')
        self.search_button = QPushButton('Search'); self.search_button.clicked.connect(self.search_lessons)
        self.search_button.setToolTip('Find saved reusable methods by their title, summary and content.')
        self.query.returnPressed.connect(self.search_lessons)
        self.lesson_more = QPushButton('More'); self.lesson_more.setEnabled(False)
        self.lesson_more.setToolTip('Read the next page of matching lessons.')
        self.lesson_more.clicked.connect(lambda: self.search_lessons(offset=self.lesson_next))
        search.addWidget(self.query, 1); search.addWidget(self.search_button); search.addWidget(self.lesson_more); ll.addLayout(search)
        self.lesson_table = QTableWidget(0, 3); self.lesson_table.setHorizontalHeaderLabels(['Lesson', 'Revision', 'State'])
        self.lesson_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.lesson_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.lesson_table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.lesson_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.lesson_table.setAlternatingRowColors(True)
        self.lesson_table.verticalHeader().setVisible(False)
        self.lesson_table.itemSelectionChanged.connect(self._select_lesson)
        self.lesson_detail = QPlainTextEdit(); self.lesson_detail.setReadOnly(True)
        self.lesson_detail.setPlaceholderText('Select a lesson to see its method, scope, exceptions and evidence. Lessons are retrieved when needed, rather than added to every prompt.')
        ls = QSplitter(Qt.Orientation.Vertical); ls.addWidget(self.lesson_table); ls.addWidget(self.lesson_detail); ls.setSizes([230, 240]); ll.addWidget(ls, 1)
        self.retire = QPushButton('Retire lesson'); self.retire.clicked.connect(self._retire)
        self.retire.setToolTip('Retain history but remove this method from ordinary lesson search. No files or project memory are deleted.')
        ll.addWidget(self.retire); self.tabs.addTab(lessons, 'Lessons')
        from .performance_ui import PerformancePanel
        self.timing = PerformancePanel(self, memory=memory, directory=getattr(memory, '_owned_data_root', None))
        index = self.tabs.addTab(self.timing, 'Timing')
        self.tabs.setTabToolTip(index, 'Harness performance by task, generation phase, tool and check.')
        self.status = QLabel(); self.status.setWordWrap(True); self.status.setTextFormat(Qt.TextFormat.PlainText); layout.addWidget(self.status)
        close = QPushButton('Close'); close.clicked.connect(self.close); layout.addWidget(close, alignment=Qt.AlignmentFlag.AlignRight)
        self.loaded.connect(self._loaded); self.lesson_loaded.connect(self._lesson_loaded)
        self.tabs.currentChanged.connect(self._show_controls)
        self._buttons(); self.refresh()

    def _show_controls(self, *_):
        show = self.tabs.currentWidget() is not self.timing
        for widget in (self.learn, self.mode, self.raw, self.refresh_button, self.summary, self.status):
            widget.setVisible(show)

    def _settings(self):
        return dict(self.settings_source() if callable(self.settings_source) else self.settings_source)

    def _sync_controls(self, current=None):
        current = self._settings() if current is None else current
        self._saved_controls = {
            'agent_reusable_lessons_enabled': current.get('agent_reusable_lessons_enabled', True),
            'agent_improvement_mode': current.get('agent_improvement_mode', 'automatic')}
        with QSignalBlocker(self.learn), QSignalBlocker(self.mode):
            self.learn.setChecked(self._saved_controls['agent_reusable_lessons_enabled'])
            self.mode.setCurrentIndex(max(0, self.mode.findData(self._saved_controls['agent_improvement_mode'])))

    def _save_controls(self, key):
        if self.save_settings:
            try:
                value = self.learn.isChecked() if key == 'agent_reusable_lessons_enabled' else self.mode.currentData()
                new = {key: value}
                self.save_settings(new)
                if not callable(self.settings_source):
                    self.settings_source.update(new)
                self._sync_controls()
                self.status.setText('Saved for subsequent operations. Existing permissions still apply.')
            except Exception as exc:
                self._sync_controls()
                self.status.setText(str(exc))

    def _background(self, work, signal):
        def run():
            value, error = None, ''
            try: value = work()
            except Exception as exc: error = str(exc)
            if not self._closed:
                try: signal.emit(value, error)
                except RuntimeError: pass
        Thread(target=run, name='Pandora improvement view', daemon=True).start()

    def refresh(self):
        if self.busy: return
        from .improvement_dashboard import dashboard_snapshot
        self.busy = True; self.refresh_button.setEnabled(False)
        current = self._settings(); self._sync_controls(current); offset = self.offset
        self._background(lambda: dashboard_snapshot(self.memory, current, offset=offset), self.loaded)

    def _page(self, offset):
        if offset is None or self.busy: return
        self.offset = offset; self.refresh()

    @staticmethod
    def _seconds(value):
        seconds = value.get('seconds')
        return 'Unknown' if seconds is None else f'{seconds:.2f}s · n={value["measured"]}'

    def _loaded(self, value, error):
        self.busy = False; self.refresh_button.setEnabled(True)
        if error:
            self.status.setText(error); return
        self.rows = value['experiments']; self.next_offset = value['next_offset']
        self.summary.setText(f'{value["total"]} saved helper experiments · {len(self.rows)} shown. Select a change to review its evidence.')
        metrics = {'saved': value['total'], 'checked': sum(r['candidate_passes'] is not None for r in self.rows),
                   'adopted': sum(r['status'] == 'adopted' for r in self.rows),
                   'review': sum(bool(r.get('pending_mutation')) or r['status'] == 'evaluated' for r in self.rows)}
        for key, amount in metrics.items(): self.metric_values[key].setText(str(amount))
        self.table.setRowCount(len(self.rows))
        for index, row in enumerate(self.rows):
            cells = [row['id'], row['status'].replace('_', ' '), 'Not measured' if row['candidate_passes'] is None else f'{row["candidate_passes"]}/{row["test_count"]}',
                     'Not measured' if row['baseline_failures'] is None else str(row['baseline_failures']),
                     self._seconds(row['baseline']), self._seconds(row['candidate'])]
            for column, cell in enumerate(cells):
                item = QTableWidgetItem(str(cell)); self.table.setItem(index, column, item)
                if column == 1:
                    color = '#70d5b1' if row['status'] == 'adopted' else '#edba71' if row['status'] in {'evaluated', 'awaiting_trials'} else '#78b7f3'
                    item.setForeground(QColor(color))
                elif column == 2 and row['candidate_passes'] is not None:
                    item.setForeground(QColor('#70d5b1' if row['candidate_passes'] == row['test_count'] else '#edba71'))
        self.previous.setEnabled(self.offset > 0); self.more.setEnabled(self.next_offset is not None)
        self._set_lessons(value['lessons'])
        self.status.setText('; '.join(e['error'] for e in value['errors']) or value['scope'])
        self._buttons()

    def _select_experiment(self):
        index = self.table.currentRow()
        if not 0 <= index < len(self.rows):
            self.detail.clear()
        else:
            row = self.rows[index]
            if self.raw.isChecked():
                text = json.dumps(row, ensure_ascii=False, indent=2)
            else:
                lines = [row['goal'] or row['id'], '', 'State: ' + str(row['status']).replace('_', ' '),
                         'Frozen test cases: ' + str(row['test_count']),
                         'Candidate passing cases: ' + str(row['candidate_passes'] if row['candidate_passes'] is not None else 'not measured'),
                         'Baseline failing cases: ' + str(row['baseline_failures'] if row['baseline_failures'] is not None else 'not measured'),
                         'Baseline time: ' + self._seconds(row['baseline']),
                         'Candidate time: ' + self._seconds(row['candidate'])]
                if 'observed_time_change_percent' in row:
                    lines.append(f'Observed time change: {row["observed_time_change_percent"]:+.1f}% (this sample only)')
                lines += ['', 'Findings', *(['• ' + str(v) for v in row['findings']] or ['No comparison findings recorded.'])]
                lines += ['', 'Change history', *(['• ' + str(v.get('decision', 'decision')) + ' · ' + str(v.get('outcome', 'recorded'))
                            + ' · ' + str(v.get('completed_at', v.get('started_at', ''))) for v in row['decisions']] or ['No changes applied.'])]
                lines += ['', 'Passing these agent-authored cases does not establish general competence. Inspect test adequacy before relying on the method.']
                text = '\n'.join(lines)
            self.detail.setPlainText(text)
        self._buttons()

    def _refresh_details(self, *_):
        self._select_experiment()
        if hasattr(self, '_lesson_card'):
            self._show_lesson(self._lesson_card)

    def _buttons(self):
        index = self.table.currentRow(); row = self.rows[index] if 0 <= index < len(self.rows) else {}
        allowed = self.run_operation is not None and not row.get('pending_mutation', False)
        self.adopt.setEnabled(allowed and row.get('eligible') is True and row.get('status') == 'evaluated')
        self.reject_change.setEnabled(allowed and row.get('status') in {'awaiting_trials', 'evaluated', 'not_improved'})
        self.rollback.setEnabled(allowed and row.get('status') == 'adopted')
        i = self.lesson_table.currentRow(); lesson = self.lesson_rows[i] if 0 <= i < len(self.lesson_rows) else {}
        self.retire.setEnabled(bool(lesson and not lesson.get('retired')))

    def _decision(self, decision):
        index = self.table.currentRow()
        if not 0 <= index < len(self.rows) or not self.run_operation: return
        row = self.rows[index]
        if QMessageBox.question(self, 'Review change', f'{decision.capitalize()} experiment {row["id"]}?\nThe saved source and evidence checks still apply.') != QMessageBox.StandardButton.Yes:
            return
        try:
            self.run_operation({'operation': 'improvement_decide', 'id': row['id'], 'decision': decision,
                                'reason': 'Owner requested ' + decision + ' from the Improve panel.'})
            self.status.setText('Requested through the normal workspace controller. Refresh after it completes.')
        except Exception as exc: self.status.setText(str(exc))

    def _set_lessons(self, page):
        self.lesson_rows = page['rows']; self.lesson_next = page['next_offset']
        self.lesson_table.setRowCount(len(self.lesson_rows)); self.lesson_more.setEnabled(self.lesson_next is not None)
        for i, row in enumerate(self.lesson_rows):
            state = 'Retired' if row['retired'] else 'Review dependencies' if row['needs_review'] else 'Authored method'
            for c, value in enumerate((row['title'], row['revision'], state)):
                self.lesson_table.setItem(i, c, QTableWidgetItem(str(value)))
        self._buttons()

    def search_lessons(self, *_args, offset=0):
        from .reusable_lessons import execute_lesson
        query = self.query.text()
        self._lesson_ticket += 1; ticket = self._lesson_ticket
        self._background(lambda: {'ticket': ticket, 'page': execute_lesson(self.memory,
            {'mode': 'search', 'query': query, 'offset': offset, 'limit': 20, 'include_retired': True}, source='user')}, self.lesson_loaded)

    def _select_lesson(self):
        from .reusable_lessons import lesson_card
        index = self.lesson_table.currentRow(); self._buttons()
        self._lesson_ticket += 1; ticket = self._lesson_ticket
        if not 0 <= index < len(self.lesson_rows): return
        row = self.lesson_rows[index]
        self._background(lambda: {'ticket': ticket, 'detail': lesson_card(self.memory, row['id'], revision=row['revision'])}, self.lesson_loaded)

    def _lesson_loaded(self, value, error):
        if error: self.status.setText(error); return
        if value.get('ticket') != self._lesson_ticket: return
        if 'page' in value:
            self._set_lessons(value['page'])
        if 'detail' in value:
            if value.get('retired'):
                identifier = value['detail']['id']
                for row in self.lesson_rows:
                    if row['id'] == identifier:
                        row.update(revision=value['detail']['revision'], retired=True)
                with QSignalBlocker(self.lesson_table):
                    self._set_lessons({'rows': self.lesson_rows, 'next_offset': self.lesson_next})
                self.status.setText('Lesson retired. Saved history remains available.')
            self._show_lesson(value['detail'])

    def _show_lesson(self, card):
        self._lesson_card = card
        if self.raw.isChecked() or not card.get('found'):
            text = json.dumps(card, ensure_ascii=False, indent=2)
        else:
            lines = [card['title'], 'Revision ' + str(card['revision']) + (' · Retired' if card['retired'] else ''),
                     '', card['summary'], '', 'Where it applies', card['scope'], '', 'Method', card['method'], '', 'Exceptions',
                     *(['• ' + v for v in card['exceptions']] or ['None recorded; applicability is not guaranteed.']),
                     '', 'Dependencies', *(['• ' + d['kind'] + ' ' + d['id'] + ' · revision ' + str(d['revision'])
                         + (' · current' if d['current'] else ' · needs review') for d in card['dependencies']] or ['No versioned dependencies declared.']),
                     '', f'{len(card["evidence"])} retained activity receipts. The method is authored judgment, not a verified rule.']
            if card['retirement_reason']: lines += ['', 'Retirement: ' + card['retirement_reason']]
            text = '\n'.join(lines)
        self.lesson_detail.setPlainText(text)

    def _retire(self):
        from .reusable_lessons import execute_lesson, lesson_card
        index = self.lesson_table.currentRow()
        if not 0 <= index < len(self.lesson_rows): return
        row = self.lesson_rows[index]
        if QMessageBox.question(self, 'Retire lesson', f'Retire {row["title"]}? History stays available.') != QMessageBox.StandardButton.Yes:
            return
        self._lesson_ticket += 1; ticket = self._lesson_ticket
        def work():
            result = execute_lesson(self.memory, {'mode': 'retire', 'id': row['id'], 'expected_revision': row['revision'],
                'reason': 'Retired by owner from the Improve panel.'}, source='user')
            return {'ticket': ticket, 'retired': True,
                    'detail': lesson_card(self.memory, row['id'], revision=result['revision'])}
        self._background(work, self.lesson_loaded)

    def closeEvent(self, event):
        self._closed = True; super().closeEvent(event)
