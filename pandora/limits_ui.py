"""One editor for the optional character budgets used by runtime consumers."""
from PyQt6.QtCore import Qt, QRegularExpression, pyqtSignal, QSignalBlocker
from PyQt6.QtGui import QRegularExpressionValidator
from PyQt6.QtWidgets import (QWidget, QLabel, QVBoxLayout, QHBoxLayout, QGridLayout,
                             QComboBox, QLineEdit, QTabWidget, QPushButton, QScrollArea)

from .limits_policy import LIMIT_SPECS, LIMIT_MINIMUMS, limit_value, policy_from_settings


class CharacterValue(QLineEdit):
    """Positive integer input without QSpinBox's 32-bit artificial ceiling."""
    valueChanged = pyqtSignal(object)

    def __init__(self, value, minimum=1, parent=None):
        super().__init__(parent)
        self._value = int(value); self.minimum = minimum
        self.setValidator(QRegularExpressionValidator(QRegularExpression('[1-9][0-9]*'), self))
        self.setMaximumWidth(150); self.setText(str(value))
        self.textChanged.connect(self._changed)
        self.editingFinished.connect(lambda: self.setText(str(self._value)))

    def _changed(self, text):
        if text.isdecimal():
            try:
                value = int(text)
            except ValueError:
                return
            if value >= self.minimum and value != self._value:
                self._value = value; self.valueChanged.emit(value)

    def value(self):
        return self._value

    def setValue(self, value):
        previous = self._value
        self._value = max(self.minimum, int(value))
        self.setText(str(self._value))
        if previous != self._value:
            self.valueChanged.emit(self._value)


class LimitsPanel(QWidget):
    generationRequested = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.rows = {}; self._baseline = {}; self._loading = False
        layout = QVBoxLayout(self); layout.setContentsMargins(0, 0, 0, 0)
        intro = QLabel('Characters · Default keeps existing behavior. Off removes only the selected text cap.')
        intro.setWordWrap(True); intro.setObjectName('muted'); layout.addWidget(intro)
        intro.setToolTip('These are optional application text budgets, not token counts or generation targets. '
            'Model context, transport/resource guards, required fields and identifier/path validation remain in force. '
            'A custom prompt/schema can further restrict a field. Explicit per-call read sizes still select smaller pages. '
            'Save agent settings to persist changes; current work keeps its captured settings.')
        self.tabs = QTabWidget(); self.tabs.setAccessibleName('Character limit groups'); layout.addWidget(self.tabs)
        for group in ('Reads', 'Context', 'Tool fields'):
            scroll = QScrollArea(); scroll.setWidgetResizable(True); scroll.setMinimumHeight(290)
            scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
            scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
            body = QWidget(); grid = QGridLayout(body)
            grid.setContentsMargins(8, 10, 8, 10); grid.setVerticalSpacing(9)
            for column, title in enumerate(('Setting', 'Mode', 'Characters')):
                heading = QLabel(title); heading.setObjectName('muted'); grid.addWidget(heading, 0, column)
            row = 1
            for key, spec in LIMIT_SPECS.items():
                if spec.group != group:
                    continue
                title = QLabel(spec.label); title.setWordWrap(True)
                mode = QComboBox()
                for text, data in (('Default', 'default'), ('Custom', 'custom'), ('Off', 'off')):
                    mode.addItem(text, data)
                field = CharacterValue(spec.default, LIMIT_MINIMUMS.get(key, 1))
                mode.setAccessibleName(spec.label + ' mode'); field.setAccessibleName(spec.label + ' characters')
                tip = spec.description + f' Base default: {spec.default:,} characters; some operations inherit a different page default/range. '
                tip += 'Custom changes this text/page cap; Off removes it. It never extends model context or bypasses validation.'
                if key in LIMIT_MINIMUMS:
                    tip += f' Custom minimum: {LIMIT_MINIMUMS[key]:,} characters; Off is also available.'
                for item in (title, mode, field):
                    item.setToolTip(tip); item.setProperty('nextTurnPreference', True)
                self.rows[key] = (mode, field)
                mode.currentIndexChanged.connect(lambda _, k=key: self._mode_changed(k))
                field.valueChanged.connect(lambda _, k=key: self._edited(k))
                field.setEnabled(False)
                grid.addWidget(title, row, 0); grid.addWidget(mode, row, 1); grid.addWidget(field, row, 2)
                row += 1
            grid.setColumnStretch(0, 1); grid.setRowStretch(row, 1)
            scroll.setWidget(body); self.tabs.addTab(scroll, group)
        about = QWidget(); about_layout = QVBoxLayout(about)
        for text in (
            'Generation uses tokens, not characters. Context, output and thinking budgets remain in their existing model controls.',
            'Default preserves existing operation-specific page sizes and request ranges. A smaller explicit page request is still honored; Custom replaces the shared default/cap.',
            'Display buffering is separate: shortening the chat or animated readout does not delete memory or reduce the model response.',
            'Display-only guards remain: chat keeps 60 visible messages with 8,000 characters each; the animated stream buffers 32,768 characters. These are not model input limits.',
            'Visual/ARC evidence notes, belief fields and recall pages keep their trial contract limits. They are not controlled by these general text settings.',
            'Off does not mean unlimited RAM or context. Paging, context rollover, identifier rules and process/transport guards still apply.',
            'Settings save locally and travel with supported Harness exports. Active requests keep a snapshot; changes apply at the next safe boundary.'
        ):
            note = QLabel(text); note.setWordWrap(True); note.setObjectName('muted'); about_layout.addWidget(note)
        budgets = QPushButton('Model budgets…'); budgets.clicked.connect(self.generationRequested.emit)
        budgets.setToolTip('Go to the existing context-window controls. Output and thinking budgets are under Advanced sampling.')
        about_layout.addWidget(budgets, alignment=Qt.AlignmentFlag.AlignLeft); about_layout.addStretch()
        self.tabs.addTab(about, 'Tokens & display')
        footer = QHBoxLayout()
        self.summary = QLabel(); self.summary.setObjectName('muted'); self.summary.setWordWrap(True)
        footer.addWidget(self.summary, 1)
        reset = QPushButton('Use defaults')
        reset.setToolTip('Clear these optional overrides in the editor. Save agent settings to apply. Existing model settings stay unchanged.')
        reset.clicked.connect(self.reset_defaults); footer.addWidget(reset); layout.addLayout(footer)
        self.set_settings({})

    def _edited(self, key):
        if not self._loading:
            mode, _ = self.rows[key]
            mode.setCurrentIndex(mode.findData('custom')); self._refresh_summary()

    def _mode_changed(self, key):
        mode, field = self.rows[key]
        field.setEnabled(mode.currentData() == 'custom')
        if mode.currentData() == 'default':
            with QSignalBlocker(field):
                field.setValue(limit_value(key, self._baseline | {'character_limits': {}}))
        field.setVisible(mode.currentData() != 'off'); self._refresh_summary()

    def _refresh_summary(self):
        if not hasattr(self, 'summary'):
            return
        custom = sum(mode.currentData() == 'custom' for mode, _ in self.rows.values())
        off = sum(mode.currentData() == 'off' for mode, _ in self.rows.values())
        self.summary.setText(f'{custom} custom · {off} off · save agent settings to apply')

    def set_settings(self, settings):
        policy = policy_from_settings(settings)
        self._baseline = {'workspace_read_chars': policy.legacy.get('workspace_read_chars', 32000)}
        self._loading = True
        try:
            for key, (mode, field) in self.rows.items():
                value = policy.overrides.get(key)
                field.setValue(value or limit_value(key, self._baseline))
                mode.setCurrentIndex(mode.findData('default' if value is None else 'off' if value == 0 else 'custom'))
                self._mode_changed(key)
        finally:
            self._loading = False
        self._refresh_summary()

    def values(self):
        return {key: 0 if mode.currentData() == 'off' else field.value()
                for key, (mode, field) in self.rows.items() if mode.currentData() != 'default'}

    def legacy_workspace_value(self):
        return self._baseline.get('workspace_read_chars', 32000)

    def reset_defaults(self):
        self.set_settings(self._baseline)
