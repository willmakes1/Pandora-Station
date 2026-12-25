"""Small editors for authored brief and checklist fields; no IO or inference."""
from html import escape
import uuid

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QFormLayout,
    QPlainTextEdit, QLineEdit, QLabel, QPushButton, QTableWidget, QTableWidgetItem,
    QComboBox, QHeaderView)

from .project_brief import ASSESSMENTS, goal_digest


class BriefEditor(QWidget):
    def __init__(self, value=None, parent=None):
        super().__init__(parent)
        value = value or {}
        layout = QVBoxLayout(self); form = QFormLayout()
        self.summary = QPlainTextEdit(value.get('summary', ''))
        self.summary.setMaximumHeight(110)
        self.summary.setToolTip('Short interpretation of the goal. The original goal remains authoritative; no extra model call is required.')
        self.milestone = QLineEdit(value.get('milestone', ''))
        self.milestone.setToolTip('The small outcome currently being worked toward. Next step is the action that advances or checks it.')
        self.next_step = QLineEdit(value.get('next_step', ''))
        self.next_step.setToolTip('The next meaningful milestone or action, kept current when progress changes.')
        self.constraints = QPlainTextEdit('\n'.join(value.get('constraints', [])))
        self.constraints.setToolTip('One constraint per line. Keep important scope, deadline and output requirements visible.')
        self.questions = QPlainTextEdit('\n'.join(value.get('open_questions', [])))
        self.questions.setToolTip('One unresolved question per line. These are working uncertainties, not automatic requests for user input.')
        for title, widget in (('Summary', self.summary), ('Milestone', self.milestone), ('Next step', self.next_step),
                              ('Constraints', self.constraints), ('Open questions', self.questions)):
            form.addRow(title, widget)
        layout.addLayout(form)

    def value(self):
        value = {'summary': self.summary.toPlainText().strip(), 'milestone': self.milestone.text().strip(),
                 'next_step': self.next_step.text().strip(),
                 'constraints': [line.strip() for line in self.constraints.toPlainText().splitlines() if line.strip()],
                 'open_questions': [line.strip() for line in self.questions.toPlainText().splitlines() if line.strip()]}
        return {key: val for key, val in value.items() if val}


class ChecksEditor(QWidget):
    def __init__(self, values=(), parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        note = QLabel('Define the finish line. Link evidence when reviewing results.')
        note.setToolTip('Assessments need saved checks or inspections bound to this task. Writing a file alone does not verify its contents.')
        note.setWordWrap(True); layout.addWidget(note)
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(['Criterion', 'Assessment', 'Evidence IDs', 'Review note'])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setColumnWidth(0, 250); self.table.setColumnWidth(1, 145); self.table.setColumnWidth(2, 140)
        self.table.verticalHeader().setDefaultSectionSize(48)
        self.table.verticalHeader().setMinimumSectionSize(42)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setToolTip('Evidence IDs are actual completed activities bound to this task. Separate IDs with commas. Notes explain the assessment; the host validates the evidence.')
        layout.addWidget(self.table, 1)
        buttons = QHBoxLayout()
        add = QPushButton('Add check'); add.setToolTip('Add a completion criterion without running anything.')
        remove = QPushButton('Remove'); remove.setToolTip('Remove the selected criterion. Agent edits cannot remove user-authored criteria.')
        add.clicked.connect(lambda: self.add_row({})); remove.clicked.connect(self.remove_selected)
        buttons.addWidget(add); buttons.addWidget(remove); buttons.addStretch(); layout.addLayout(buttons)
        for entry in values: self.add_row(entry)

    def add_row(self, value):
        row = self.table.rowCount(); self.table.insertRow(row)
        item = QTableWidgetItem(value.get('criterion', ''))
        item.setToolTip(value.get('criterion', ''))
        item.setData(Qt.ItemDataRole.UserRole, value.get('id') or 'c' + uuid.uuid4().hex[:10])
        self.table.setItem(row, 0, item)
        status = QComboBox()
        status.setToolTip('Your assessment. The Checklist view separately resolves whether saved evidence supports it.')
        for name in ASSESSMENTS: status.addItem(name.replace('_', ' ').title(), name)
        status.setCurrentIndex(max(0, status.findData(value.get('assessment', 'pending'))))
        self.table.setCellWidget(row, 1, status)
        self.table.setItem(row, 2, QTableWidgetItem(', '.join(value.get('evidence_ids', []))))
        self.table.setItem(row, 3, QTableWidgetItem(value.get('note', '')))

    def remove_selected(self):
        for row in sorted({index.row() for index in self.table.selectedIndexes()}, reverse=True):
            self.table.removeRow(row)

    def value(self):
        return [{'id': self.table.item(row, 0).data(Qt.ItemDataRole.UserRole),
                 'criterion': self.table.item(row, 0).text().strip(),
                 'assessment': self.table.cellWidget(row, 1).currentData(),
                 'evidence_ids': [part.strip() for part in self.table.item(row, 2).text().split(',') if part.strip()],
                 'note': self.table.item(row, 3).text().strip()} for row in range(self.table.rowCount())]


def task_progress_html(row, activities=()):
    """Display existing authored state and loaded receipts, without reads or inference.

    Activity cards are a paged sample. Never treat their absence as missing saved
    evidence, a completed receipt as a passing check, or revisions as iterations.
    """
    brief, phase = row.get('brief') or {}, row.get('phase_state') or {}
    checks = row.get('checks') or []
    brief_stale = bool(brief) and row.get('brief_goal_sha256') != goal_digest(row)
    checks_stale = bool(checks) and row.get('checks_goal_sha256') != goal_digest(row)
    usable_brief = {} if brief_stale else brief

    def text(value, maximum=360):
        if isinstance(value, (dict, list, tuple)):
            value = '\n'.join(str(v) for v in value) if not isinstance(value, dict) else 'See Record'
        value = str(value or '')
        return escape(value[:maximum] + ('…' if len(value) > maximum else '')).replace('\n', '<br>')

    rows = []
    focus = usable_brief.get('milestone') or phase.get('goal') or usable_brief.get('summary')
    if focus:
        rows.append(('Milestone' if usable_brief.get('milestone') else 'Current focus', focus))
    if row.get('output_plan'):
        from .output_plan import describe
        plan = describe(row)
        step = plan.get('next') or {}
        if step:
            rows.append(('Recheck' if step.get('review') else 'Ready', step['output']))
    next_step = usable_brief.get('next_step') or phase.get('next_step')
    rows.append(('Next step', next_step or ('Brief needs review after the goal changed.' if brief_stale else 'Not recorded yet.')))
    if phase:
        checkpoint = str(phase.get('phase_id') or 'Saved phase')
        if phase.get('revision') is not None:
            checkpoint += ' · checkpoint revision ' + str(phase['revision'])
        rows.append(('Checkpoint', checkpoint))

    from .task_progress import recent_task_progress
    observed = recent_task_progress(row, activities)
    if observed:
        rows.append(('Recent observations', observed))

    linked = {identifier for check in checks for identifier in check.get('evidence_ids', [])}
    cards = [item for item in activities if item.get('id') in linked]
    latest = max(cards, key=lambda item: str(item.get('updated_at') or ''), default=None)
    if latest:
        receipt = str(latest.get('title') or 'Saved check') + ' · ' + str(latest.get('status') or 'unknown').replace('_', ' ')
        if latest.get('updated_at'):
            receipt += '\n' + str(latest['updated_at'])
        rows.append(('Recent linked receipt', receipt))
    elif linked:
        rows.append(('Evidence', str(len(linked)) + ' linked receipts · open Checklist for their results.'))
    else:
        rows.append(('Evidence', 'No checks linked yet.'))

    unresolved = [check for check in checks if check.get('assessment') in {'unmet', 'uncertain'}]
    questions = phase.get('unresolved_questions') or usable_brief.get('open_questions') or []
    if row.get('status') == 'blocked':
        reason = row.get('reason') or row.get('error')
        if not reason and unresolved:
            reason = unresolved[0].get('note') or unresolved[0].get('criterion')
        rows.append(('Blocker / open issue', reason or questions or 'No reason recorded; inspect the latest task receipt.'))
    elif unresolved:
        rows.append(('Needs review', [str(check.get('criterion') or check['id']) +
                    (': ' + check['note'] if check.get('note') else '') for check in unresolved[:2]]))
    elif questions:
        rows.append(('Open issue', questions))

    assessed = sum(check.get('assessment') == 'met' for check in checks)
    summary = (f'{assessed} / {len(checks)} assessed met' if checks else 'No completion checks recorded')
    if checks_stale:
        summary += ' · scope changed; review required'
    lines = ['<h4>Progress</h4><p style="color:#a8c1e0">' + escape(summary) + '</p>',
             '<table width="100%" cellpadding="5" cellspacing="0" style="background-color:#182235">']
    for label, value in rows:
        lines.append('<tr><td valign="top" width="95"><b>' + escape(label) + '</b></td><td valign="top">' + text(value) + '</td></tr>')
    lines.append('</table><p style="color:#91a4be">Open Checklist for evidence. A preview or completed run alone does not verify the project.</p>')
    return ''.join(lines)


def brief_html(row):
    sections = []
    brief = row.get('brief') or {}
    if brief:
        sections.append('<h4>Project brief</h4>')
        if row.get('brief_goal_sha256') != goal_digest(row):
            sections.append('<p>Goal changed — review this brief.</p>')
        for key in ('summary', 'milestone', 'next_step', 'constraints', 'open_questions'):
            value = brief.get(key)
            if value:
                text = '\n'.join(value) if isinstance(value, list) else value
                sections.append('<p><b>' + escape(key.replace('_', ' ').title()) + '</b><br>' +
                                escape(text[:2000]).replace('\n', '<br>') + ('…' if len(text) > 2000 else '') + '</p>')
    if row.get('output_plan'):
        from .output_plan import describe
        plan = describe(row, compact=False)
        sections.append('<h4>Output plan</h4>')
        if plan.get('scope_changed'):
            sections.append('<p>Goal changed. Revisit the plan.</p>')
        for key, item in plan.get('steps', {}).items():
            state = 'Recheck' if item.get('review') else item['state'].title()
            color = {'Recheck': '#edc678', 'Linked': '#67d9b3', 'Ready': '#82caff'}.get(state, '#9bb2c8')
            details = [item.get('method'), item.get('artifact')]
            if item.get('needs'):
                details.append('Needs ' + ', '.join(item['needs']))
            if item.get('alternatives'):
                details.append('Alternatives · ' + ' / '.join(item['alternatives']))
            sections.append(f'<p><span style="color:{color}">{state}</span> · <b>{escape(key)}</b> · '
                            + escape(item['output']) + ''.join('<br>' + escape(v) for v in details if v) + '</p>')
    checks = row.get('checks') or []
    if checks:
        sections.append('<h4>Completion checklist</h4>')
        assessed = sum(check.get('assessment') == 'met' for check in checks)
        sections.append('<p><b>' + str(assessed) + ' / ' + str(len(checks)) + '</b> assessed met · evidence review required</p>')
        if row.get('checks_goal_sha256') != goal_digest(row):
            sections.append('<p>Goal changed — these assessments need review.</p>')
        for check in checks[:12]:
            color = {'met': '#67d9b3', 'unmet': '#f38b8b', 'uncertain': '#edc678'}.get(check.get('assessment'), '#9bb2c8')
            sections.append('<p><b>' + escape(check['criterion'][:360]) + '</b><br><span style="color:' + color + '">' +
                escape(check.get('assessment', 'pending').title()) + '</span> · ' + str(len(check.get('evidence_ids', []))) +
                ' linked observations<br>' + escape(check.get('note', '')[:500]) + '</p>')
        if len(checks) > 12: sections.append('<p>Additional checks are in the full record.</p>')
        sections.append('<p>Assessments are judgments. Open Checklist to inspect host-resolved evidence.</p>')
    return ''.join(sections)


def checklist_html(value):
    status = value.get('checklist') or {}
    supported, total = status.get('supported', 0), status.get('total', 0)
    lines = ['<h3>Completion checks</h3>', '<p><span style="font-size:24pt;color:#67d9b3">' + str(supported) +
             ' / ' + str(total) + '</span><br>Supported by saved observations</p>']
    if total:
        filled = round(24 * supported / total)
        cells = ['<td style="background-color:' + ('#369a7f' if i < filled else '#34475b') + ';height:8px">&nbsp;</td>' for i in range(24)]
        lines.append('<table width="100%" cellspacing="2"><tr>' + ''.join(cells) + '</tr></table>')
    for check in status.get('items', []):
        lines.append('<h4>' + escape(check['criterion']) + '</h4><p>' + escape(check['state'].replace('_', ' ')) + '</p>')
        if check.get('note'): lines.append('<p>' + escape(check['note']) + '</p>')
        for receipt in check.get('evidence', []):
            lines.append('<p>' + escape(receipt['id']) + ' · ' + escape(receipt['status'].replace('_', ' ')) + '</p>')
    lines.append('<p>' + escape(status.get('meaning', 'No completion checklist saved yet.')) + '</p>')
    return ''.join(lines)
