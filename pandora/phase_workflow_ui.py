"""Editors for reusable phase definitions and small task handoffs; no execution."""
from copy import deepcopy
import json

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (QWidget, QDialog, QVBoxLayout, QHBoxLayout, QFormLayout,
    QLabel, QLineEdit, QPlainTextEdit, QComboBox, QCheckBox, QPushButton,
    QDialogButtonBox, QScrollArea, QTableWidget, QHeaderView)


def _text(value='', tip=''):
    widget = QPlainTextEdit(value)
    widget.setMinimumHeight(75); widget.setMaximumHeight(145)
    widget.setToolTip(tip)
    widget.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
    widget.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
    return widget


def _lines(widget):
    return [line.strip() for line in widget.toPlainText().splitlines() if line.strip()]


class PayloadForm(QWidget):
    """Inner JSON request modes use normal schema controls, not a quoted blob."""
    def __init__(self, operation, values, *, readonly=False, parent=None):
        super().__init__(parent)
        self.operation, self.readonly = operation, readonly
        self.layout = QVBoxLayout(self); self.layout.setContentsMargins(0, 0, 0, 0)
        self.mode = QComboBox(); self.mode.setAccessibleName('Controller mode' if operation == 'controller_task' else 'Research mode')
        self.mode.setToolTip('Choose this node’s operation. Saving only edits the workflow; Run executes it.')
        if operation == 'controller_task':
            from .workspace_registry import operation_schema
            self.schema = operation_schema(operation)['properties']['payload']['contentSchema']
        else:
            from .research_tools import payload_schema
            self.schema = payload_schema(operation)
        self.variants = self.schema.get('oneOf', self.schema.get('anyOf', []))
        self.drafts = {}; self.form = None; self.active = ''
        initial = json.loads(values.get('payload') or '{}')
        if not isinstance(initial, dict):
            raise ValueError('Operation payload must be a JSON object.')
        self.initial, self.initial_text = deepcopy(initial), values.get('payload')
        for variant in self.variants:
            name = variant['properties']['mode']['const']
            self.mode.addItem(name.replace('_', ' ').title(), name)
        initial_mode = initial.get('mode') or self.mode.itemData(0)
        if self.mode.findData(initial_mode) < 0:
            raise ValueError('Unknown saved operation mode; inspect the request before editing.')
        self.drafts[initial_mode] = initial
        self.mode.setCurrentIndex(self.mode.findData(initial_mode))
        self.mode.setEnabled(not readonly); self.layout.addWidget(self.mode)
        self.feedback = QLabel(); self.feedback.setWordWrap(True); self.layout.addWidget(self.feedback)
        self._change(); self.mode.currentIndexChanged.connect(self._change)

    def _change(self, *_):
        from .harness_editor import _ValueForm
        if self.form is not None:
            try:
                self.drafts[self.active] = self.form.values()
            except ValueError as exc:
                self.mode.blockSignals(True); self.mode.setCurrentIndex(self.mode.findData(self.active)); self.mode.blockSignals(False)
                self.feedback.setText(str(exc)); return
            self.layout.removeWidget(self.form); self.form.deleteLater()
        self.active = self.mode.currentData()
        schema = deepcopy(next(v for v in self.variants if v['properties']['mode']['const'] == self.active))
        schema['properties'].pop('mode'); schema['required'] = [v for v in schema.get('required', []) if v != 'mode']
        if self.operation == 'controller_task':
            hints = {
                'sources': ('Sources', 'JSON list of source aliases with a read-only workspace request or a saved activity ID. '
                            'The host reads the evidence when this step runs; source text is not pasted here.'),
                'tasks': ('Tasks', 'JSON list of task IDs, roles, objectives, source_ids and requested fields or checks. '
                          'Use source aliases declared above. Unknowns and conflicts stay visible in the result.'),
                'id': ('Prepared job ID', 'The observed ID from a prior prepare receipt. Use a receipt binding to collect that job.'),
                'steps': ('Test steps', 'JSON list of exact authorized workspace operations to execute. The controller does not invent actions.'),
                'checks': ('Expected results', 'JSON list of zero-based step numbers, receipt JSON pointers and exact expected values.'),
            }
            for key, (title, description) in hints.items():
                if key in schema['properties']:
                    schema['properties'][key].update(title=title, description=description)
            if self.active in ('collect', 'cancel'):
                schema['properties']['id']['default'] = '0' * 32
                schema['properties']['id']['description'] += ' The zero ID is only a draft placeholder; replace it or bind the prepare receipt.'
        draft = {k: v for k, v in self.drafts.get(self.active, {}).items() if k != 'mode'}
        self.form = _ValueForm(schema, draft, readonly=self.readonly)
        self.fields = self.form.fields
        self.layout.addWidget(self.form); self.feedback.clear()

    def values(self):
        value = {'mode': self.active, **self.form.values()}
        if (self.initial_text and json.dumps(value, sort_keys=True, allow_nan=False)
                == json.dumps(self.initial, sort_keys=True, allow_nan=False)):
            return {'payload': self.initial_text}
        return {'payload': json.dumps(value, ensure_ascii=False, allow_nan=False)}


class BindingEditor(QWidget):
    def __init__(self, bindings, parameter_names, node_ids, *, readonly=False, parent=None):
        super().__init__(parent)
        self.names, self.nodes, self.readonly = list(parameter_names), list(node_ids), readonly
        layout = QVBoxLayout(self); layout.setContentsMargins(0, 6, 0, 0)
        caption = QLabel('Inputs from prior steps'); caption.setToolTip('Replace selected parameters with actual run inputs or an earlier receipt. Missing data stops the step. No expressions or code execute.')
        layout.addWidget(caption)
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(['Parameter', 'Source', 'Step', 'JSON pointer', 'Format'])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        self.table.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        self.table.setMinimumHeight(110); self.table.setMaximumHeight(240); layout.addWidget(self.table)
        buttons = QHBoxLayout()
        for title, callback in [('Add link', lambda: self.add()), ('Remove link', self.remove)]:
            button = QPushButton(title); button.setEnabled(not readonly); button.clicked.connect(callback); buttons.addWidget(button)
        layout.addLayout(buttons)
        for name, value in bindings.items(): self.add(name, value)

    def set_parameter_names(self, names):
        """Refresh typed destinations without discarding a user's existing links."""
        self.names = list(names)
        for row in range(self.table.rowCount()):
            target = self.table.cellWidget(row, 0)
            previous = target.currentText()
            target.clear(); target.addItems(self.names)
            if previous and target.findText(previous) < 0:
                target.addItem(previous)
            if previous:
                target.setCurrentText(previous)

    def add(self, name='', value=None):
        value = value or {}; row = self.table.rowCount(); self.table.insertRow(row)
        target = QComboBox(); target.addItems(self.names)
        if name and target.findText(name) < 0: target.addItem(name)
        if name: target.setCurrentText(name)
        source = QComboBox(); source.addItem('Run input', 'inputs'); source.addItem('Step result', 'receipt')
        source.setCurrentIndex(max(0, source.findData(value.get('source', 'inputs'))))
        node = QComboBox(); node.addItems(self.nodes)
        if value.get('node') and node.findText(value['node']) < 0: node.addItem(value['node'])
        if value.get('node'): node.setCurrentText(value['node'])
        pointer = QLineEdit(value.get('pointer', '')); pointer.setPlaceholderText('/result/id')
        pointer.setToolTip('JSON pointer into the selected source. Empty selects the whole object. Example: /result/candidates/0/id.')
        encoding = QComboBox(); encoding.addItem('Value', 'value'); encoding.addItem('JSON text', 'json')
        encoding.setCurrentIndex(max(0, encoding.findData(value.get('encoding', 'value'))))
        encoding.setToolTip('Value preserves the type. JSON text serializes an object into a payload string; it does not generate missing fields.')
        for column, widget in enumerate([target, source, node, pointer, encoding]):
            self.table.setCellWidget(row, column, widget); widget.setEnabled(not self.readonly)
        source.currentIndexChanged.connect(lambda _, w=node, s=source: w.setEnabled(not self.readonly and s.currentData() == 'receipt'))
        node.setEnabled(not self.readonly and source.currentData() == 'receipt')

    def remove(self):
        if self.table.currentRow() >= 0: self.table.removeRow(self.table.currentRow())

    def values(self):
        result = {}
        for row in range(self.table.rowCount()):
            target, source, node, pointer, encoding = [self.table.cellWidget(row, c) for c in range(5)]
            name = target.currentText()
            if not name or name in result: raise ValueError('Choose a distinct parameter for each input link.')
            value = {'source': source.currentData(), 'pointer': pointer.text()}
            if value['source'] == 'receipt': value['node'] = node.currentText()
            if encoding.currentData() != 'value': value['encoding'] = encoding.currentData()
            result[name] = value
        return result


class PhaseDefinitionDialog(QDialog):
    def __init__(self, phase=None, parent=None, *, readonly=False):
        super().__init__(parent); phase = phase or {}
        self.setWindowTitle('Reusable phase'); self.resize(620, 570)
        layout = QVBoxLayout(self); form = QFormLayout()
        self.enabled = QCheckBox('Use phase guidance'); self.enabled.setChecked(bool(phase))
        self.enabled.setEnabled(not readonly)
        self.enabled.setToolTip('Optional guidance for this workflow. It never forces another model call or changes ARC trials.')
        layout.addWidget(self.enabled)
        self.ident = QLineEdit(phase.get('id', '')); self.ident.setPlaceholderText('research')
        self.title = QLineEdit(phase.get('title', ''))
        self.guidance = _text(phase.get('guidance', ''), 'Short reusable instructions, read with this workflow. Exclude personal data and project-specific findings.')
        self.criteria = _text('\n'.join(phase.get('completion_criteria', [])), 'One completion criterion per line. These are goals to verify, not claims of success.')
        for widget in (self.ident, self.title, self.guidance, self.criteria): widget.setReadOnly(readonly)
        for label, widget in [('ID', self.ident), ('Title', self.title), ('Guidance', self.guidance), ('Completion criteria', self.criteria)]: form.addRow(label, widget)
        layout.addLayout(form); self.error = QLabel(); self.error.setWordWrap(True); layout.addWidget(self.error)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close if readonly else QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept); buttons.rejected.connect(self.reject); layout.addWidget(buttons)

    def value(self):
        if not self.enabled.isChecked(): return None
        from .harness_phases import workflow_phase_schema
        from .contract_validation import validate_contract
        result = {'id': self.ident.text().strip(), 'title': self.title.text().strip(),
                  'guidance': self.guidance.toPlainText(), 'completion_criteria': _lines(self.criteria)}
        validate_contract(result, workflow_phase_schema()); return result

    def accept(self):
        try: self.value()
        except ValueError as exc: self.error.setText(str(exc)); return
        super().accept()


class TaskPhaseDialog(QDialog):
    def __init__(self, task, workflows, parent=None):
        super().__init__(parent); self.task = deepcopy(task); self.workflows = workflows
        state = task.get('phase_state') or {}; self.state = state
        self.setWindowTitle('Task phase'); self.resize(660, 720)
        layout = QVBoxLayout(self)
        intro = QLabel('Save a handoff at a checkpoint. This does not start work or change the current agenda.')
        intro.setWordWrap(True); layout.addWidget(intro)
        previous = next((row for row in workflows if row['id'] == state.get('workflow_id')), None)
        if state.get('workflow_id'):
            current = QLabel('Current: ' + str((previous or {}).get('title', state['workflow_id']))
                + ' · r' + str(state.get('workflow_revision', '?'))
                + (' · ' + previous.get('lifecycle', 'active') if previous else ' · not on this page'))
            current.setTextFormat(Qt.TextFormat.PlainText); current.setWordWrap(True)
            current.setToolTip('Existing phase reference, shown for context. Draft and archived definitions cannot be selected for a new handoff; existing runs keep their saved revision.')
            layout.addWidget(current)
        area = QScrollArea(); area.setWidgetResizable(True)
        area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        area.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        content = QWidget(); form = QFormLayout(content); area.setWidget(content); layout.addWidget(area, 1)
        self.workflow = QComboBox()
        active = [row for row in workflows if row.get('lifecycle', 'active') == 'active']
        self.workflow.addItem('Select an active workflow…', None)
        for row in active: self.workflow.addItem(row['title'] + ' · r' + str(row['revision']), row)
        match = next((i + 1 for i, row in enumerate(active) if row['id'] == state.get('workflow_id')), 0 if state else 1 if active else 0)
        self.workflow.setCurrentIndex(match)
        self.workflow.setToolTip('Only Active workflows can receive a new phase handoff. Activate a draft in workflow Settings first. The current phase remains unchanged until Save.')
        self.guidance = _text('', 'Reusable guidance from the selected workflow. Edit it in the workflow’s Phase dialog.')
        self.guidance.setReadOnly(True)
        self.ident = QLineEdit(state.get('phase_id', ''))
        self.goal = _text(state.get('goal', task.get('goal', '')), 'The result this phase should deliver.')
        self.criteria = _text('\n'.join(state.get('completion_criteria', [])), 'One criterion per line.')
        self.summary = _text(state.get('summary', ''), 'Brief conclusions and why the task should move to this phase. No private reasoning trace is required.')
        self.refs = _text('\n'.join(state.get('reference_ids', [])), 'Observed evidence or artifact IDs, one per line. References do not automatically load their contents.')
        self.questions = _text('\n'.join(state.get('unresolved_questions', [])), 'Open questions to investigate, one per line. Saving these does not ask the user or block the agent.')
        self.next = _text(state.get('next_step', ''), 'The next meaningful step; no operation runs on Save.')
        for label, widget in [('Workflow', self.workflow), ('Guidance', self.guidance), ('Phase ID', self.ident), ('Goal', self.goal),
                              ('Completion criteria', self.criteria), ('Summary', self.summary), ('References', self.refs),
                              ('Open questions', self.questions), ('Next step', self.next)]: form.addRow(label, widget)
        self.error = QLabel(); self.error.setWordWrap(True); layout.addWidget(self.error)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        self.save_button = buttons.button(QDialogButtonBox.StandardButton.Save)
        self.save_button.setEnabled(bool(self.workflow.currentData()))
        buttons.accepted.connect(self.accept); buttons.rejected.connect(self.reject); layout.addWidget(buttons)
        self.workflow.currentIndexChanged.connect(self._defaults)
        current = self.workflow.currentData() or previous or {}
        self.guidance.setPlainText(current.get('graph', {}).get('phase', {}).get('guidance', ''))
        if not state: self._defaults()

    def _defaults(self, *_):
        row = self.workflow.currentData() or {}; phase = row.get('graph', {}).get('phase', {})
        self.save_button.setEnabled(bool(row))
        self.guidance.setPlainText(phase.get('guidance', ''))
        self.ident.setText(phase.get('id', ''))
        self.criteria.setPlainText('\n'.join(phase.get('completion_criteria', [])))

    def request(self):
        workflow = self.workflow.currentData()
        if not workflow or workflow.get('lifecycle', 'active') != 'active':
            raise ValueError('Select an active workflow; activate a saved draft in workflow Settings first.')
        fields = {'phase_id': self.ident.text().strip(), 'goal': self.goal.toPlainText(),
                  'completion_criteria': _lines(self.criteria), 'summary': self.summary.toPlainText(),
                  'reference_ids': _lines(self.refs), 'unresolved_questions': _lines(self.questions),
                  'next_step': self.next.toPlainText(), 'workflow_id': workflow['id'], 'workflow_revision': workflow['revision']}
        from .contract_validation import validate_contract
        from .harness_phases import phase_fields_schema
        validate_contract(fields, phase_fields_schema())
        return {'mode': 'handoff', 'task_id': self.task['id'],
                'expected_revision': self.state.get('revision', 0), 'fields': fields}

    def accept(self):
        try: self.request()
        except ValueError as exc: self.error.setText(str(exc)); return
        super().accept()


class WorkflowRunDialog(QDialog):
    def __init__(self, tasks=(), parent=None, *, graph=None):
        super().__init__(parent); self.setWindowTitle('Workflow inputs'); self.resize(660, 440)
        from .harness_editor import STYLE
        from .workflow_inputs_ui import WorkflowInputsEditor
        self.setStyleSheet(STYLE)
        self.graph = deepcopy(graph)
        layout = QVBoxLayout(self); form = QFormLayout()
        self.task = QComboBox(); self.task.addItem('Standalone run', '')
        for row in tasks:
            if row.get('status') == 'in_progress': self.task.addItem(row['title'], row['id'])
        self.task.setToolTip('A linked task must already be focused. Starting a workflow does not change the agenda.')
        form.addRow('Task', self.task); layout.addLayout(form)
        self.input_editor = WorkflowInputsEditor(graph, self)
        self.inputs = self.input_editor.raw
        layout.addWidget(self.input_editor, 1)
        self.error = QLabel(); self.error.setWordWrap(True); layout.addWidget(self.error)
        self.error.setTextFormat(Qt.TextFormat.PlainText)
        self.error.setStyleSheet('color:#F294A3;')
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept); buttons.rejected.connect(self.reject); layout.addWidget(buttons)

    def value(self):
        from .workflow_inputs import validate_inputs
        value = self.input_editor.value()
        validate_inputs(self.graph, value)
        return {'inputs': value, **({'task_id': self.task.currentData()} if self.task.currentData() else {})}

    def accept(self):
        try: self.value()
        except ValueError as exc: self.error.setText(str(exc)); return
        super().accept()
