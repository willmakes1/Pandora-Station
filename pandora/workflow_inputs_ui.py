"""Basic input controls with a lossless Advanced JSON view; no execution."""
from copy import deepcopy
import json

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QFormLayout,
    QLabel, QLineEdit, QPlainTextEdit, QComboBox, QCheckBox, QScrollArea, QTabWidget, QSizePolicy)

from .workflow_inputs import input_fields, initial_inputs, parse_inputs


def _json(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2)


class InputField(QWidget):
    def __init__(self, definition, present, value=None, parent=None):
        super().__init__(parent)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        self.definition, self.original, self.dirty = definition, deepcopy(value), False
        self.key = definition['key']
        rule = definition['schema']
        kind = rule.get('type')
        kind = kind if isinstance(kind, str) else None
        # Never coerce an Advanced value to a different type just by showing it.
        compatible = (not present or
            kind == 'string' and isinstance(value, str) or
            kind == 'boolean' and type(value) is bool or
            kind == 'integer' and type(value) is int or
            kind == 'number' and type(value) in (int, float) or
            kind == 'object' and isinstance(value, dict) or
            kind == 'array' and isinstance(value, list))
        if not compatible:
            kind = None
        layout = QHBoxLayout(self); layout.setContentsMargins(0, 0, 0, 0)
        layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.include = QCheckBox(); self.include.setChecked(present)
        self.include.setAccessibleName('Include ' + self.key)
        self.include.setToolTip('Include this input. Unchecking preserves its editor value but leaves it out of the run; required bindings still need a value.')
        layout.addWidget(self.include, 0, Qt.AlignmentFlag.AlignTop)
        choices = rule.get('enum')
        if isinstance(choices, list) and choices and (not present or any(_json(value) == _json(v) for v in choices)):
            editor = QComboBox(); editor.addItem('Choose value…')
            for choice in choices:
                editor.addItem(choice if isinstance(choice, str) else _json(choice), deepcopy(choice))
            if present:
                editor.setCurrentIndex(1 + next(i for i, v in enumerate(choices) if _json(value) == _json(v)))
            def get_choice():
                if editor.currentIndex() == 0:
                    raise ValueError('Choose a value.')
                return deepcopy(editor.currentData())
            getter = get_choice
            editor.currentIndexChanged.connect(self._changed)
        elif kind == 'boolean':
            editor = QCheckBox('Enabled'); editor.setChecked(value is True)
            getter = editor.isChecked; editor.toggled.connect(self._changed)
        elif kind == 'string':
            if present and ('\n' in value or len(value) > 160):
                editor = QPlainTextEdit(value); getter = editor.toPlainText
            else:
                editor = QLineEdit(value if present else ''); getter = editor.text
            editor.textChanged.connect(self._changed)
        elif kind in ('integer', 'number'):
            editor = QLineEdit(_json(value) if present else '')
            editor.setPlaceholderText(kind.capitalize())
            def get_number():
                result = json.loads(editor.text())
                if type(result) not in ((int,) if kind == 'integer' else (int, float)):
                    raise ValueError('Enter an ' + kind + '.')
                _json(result)
                return result
            getter = get_number; editor.textChanged.connect(self._changed)
        else:
            editor = QPlainTextEdit(_json(value) if present else '')
            editor.setPlaceholderText('JSON value' if kind is None else 'JSON ' + kind)
            def get_json():
                # Wrap a field so the shared parser checks duplicates/nonfinite
                # values without restricting this value to an object.
                return parse_inputs('{"value":' + editor.toPlainText() + '}')['value']
            getter = get_json; editor.textChanged.connect(self._changed)
        self.editor, self.getter = editor, getter
        if isinstance(editor, QLineEdit):
            # Qt's default 32767-character ceiling must not truncate pasted
            # input before the actual registered contract can validate it.
            editor.setMaxLength(2147483647)
        editor.setAccessibleName(self.key.replace('_', ' ').capitalize())
        editor.setToolTip(definition['description'])
        if isinstance(editor, QPlainTextEdit):
            editor.setMinimumHeight(82); editor.setMaximumHeight(180)
            editor.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
            editor.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
            editor.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        editor.setEnabled(present)
        self.include.toggled.connect(editor.setEnabled)
        layout.addWidget(editor, 1, Qt.AlignmentFlag.AlignTop)

    def _changed(self, *_):
        self.dirty = True

    def value(self):
        if not self.include.isChecked():
            return False, None
        try:
            # Untouched values keep their exact JSON types and precision.
            value = deepcopy(self.original) if not self.dirty and self.original is not None else self.getter()
            _json(value)
            return True, value
        except (ValueError, TypeError) as exc:
            pointer = '/' + self.key.replace('~', '~0').replace('/', '~1')
            raise ValueError(f'{pointer}: {exc}') from None


class WorkflowInputsEditor(QWidget):
    def __init__(self, graph=None, parent=None):
        super().__init__(parent)
        self.setObjectName('workflowInputs')
        self.setStyleSheet('''
            QWidget#workflowInputs, QWidget#workflowInputFields { background:#10141D; color:#DFE8F7; }
            QTabWidget::pane { border:1px solid #34445B; background:#10141D; }
            QTabBar::tab { background:#1B2636; color:#AEBBD0; padding:7px 15px; }
            QTabBar::tab:selected { background:#294465; color:#EDF5FF; }
            QScrollArea { border:0; background:#10141D; }
        ''')
        self.graph = deepcopy(graph)
        self.definitions, self.whole_object = input_fields(graph)
        self._base = initial_inputs(self.definitions, whole_object=self.whole_object)
        self.fields = {}
        layout = QVBoxLayout(self); layout.setContentsMargins(0, 0, 0, 0)
        self.tabs = QTabWidget(); layout.addWidget(self.tabs, 1)
        self.basic = QScrollArea(); self.basic.setWidgetResizable(True)
        self.basic.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.basic.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.tabs.addTab(self.basic, 'Basic')
        self.raw = QPlainTextEdit(_json(self._base)); self.raw.setAccessibleName('Run inputs JSON')
        self.raw.setToolTip('Complete run input object. Unknown and nested fields are retained when switching views. Values are local to this run.')
        self.raw.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.tabs.addTab(self.raw, 'Advanced')
        self.error = QLabel(); self.error.setWordWrap(True)
        self.error.setTextFormat(Qt.TextFormat.PlainText); self.error.setStyleSheet('color:#F294A3;')
        layout.addWidget(self.error)
        self._rebuild()
        self.active = 1 if self.whole_object or graph is None else 0
        self.tabs.setCurrentIndex(self.active)
        self.tabs.currentChanged.connect(self._change)

    def _rebuild(self):
        old = self.basic.takeWidget()
        if old is not None:
            old.deleteLater()
        host = QWidget(); host.setObjectName('workflowInputFields'); form = QFormLayout(host)
        form.setFormAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignTop)
        self.fields = {}
        if not self.definitions or self.whole_object:
            message = ('This workflow uses the whole input object. Edit it in Advanced.' if self.whole_object else
                       'No linked inputs. Use Advanced only if you need additional values.')
            note = QLabel(message); note.setWordWrap(True); form.addRow(note)
        for definition in self.definitions:
            key = definition['key']
            field = InputField(definition, key in self._base, self._base.get(key))
            label = QLabel(key.replace('_', ' ').capitalize() + ' *')
            label.setTextFormat(Qt.TextFormat.PlainText); label.setWordWrap(True)
            label.setToolTip(definition['description'] + '\nRequired by a saved input binding.')
            form.addRow(label, field); self.fields[key] = field
        known = set(self.fields)
        if any(key not in known for key in self._base):
            note = QLabel('Additional fields are preserved. Edit them in Advanced.'); note.setWordWrap(True)
            form.addRow(note)
        self.basic.setWidget(host)

    def _basic_value(self):
        result = deepcopy(self._base)
        for key, field in self.fields.items():
            present, value = field.value()
            if present:
                result[key] = value
            else:
                result.pop(key, None)
        return result

    def _change(self, target):
        try:
            self._base = self._basic_value() if self.active == 0 else parse_inputs(self.raw.toPlainText())
        except ValueError as exc:
            self.error.setText(str(exc)); self.tabs.blockSignals(True)
            self.tabs.setCurrentIndex(self.active); self.tabs.blockSignals(False)
            return
        if target == 0:
            self._rebuild()
        else:
            self.raw.setPlainText(_json(self._base))
        self.active = target; self.error.clear()

    def value(self):
        return self._basic_value() if self.active == 0 else parse_inputs(self.raw.toPlainText())
