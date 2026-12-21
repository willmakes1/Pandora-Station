"""Edit text budgets, automatic recall counts and image tokens independently."""
from PyQt6.QtCore import Qt, QRegularExpression, pyqtSignal, QSignalBlocker
from PyQt6.QtGui import QRegularExpressionValidator
from PyQt6.QtWidgets import (QWidget, QLabel, QVBoxLayout, QHBoxLayout, QGridLayout,
                             QComboBox, QLineEdit, QTabWidget, QPushButton, QScrollArea, QSpinBox)

from .config import STRATA_VISION_TOKEN_BOUNDS, STRATA_VISION_TOKEN_DEFAULT, validate_strata_vision_tokens
from .limits_policy import (LIMIT_SPECS, LIMIT_MINIMUMS, limit_value, policy_from_settings,
                            WORKING_MEMORY_DEFAULTS, WORKING_MEMORY_MAX, validate_working_memory)


COMMON_LIMIT_GROUPS = (
    ('read_text', 'Read text', ('self_result_chars', 'self_source_chars', 'source_field_chars',
        'web_read_chars', 'web_json_page_chars', 'browser_read_chars', 'library_search_chars', 'knowledge_bridge_chars')),
    ('guides_records', 'Guides & records', ('library_read_chars', 'guide_read_chars', 'research_record_chars')),
    ('workspace_files', 'Workspace files', ('workspace_read_chars',)),
    ('context_previews', 'Context previews', ('research_context_chars', 'tool_result_chars')),
)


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
        self.rows = {}; self.common_rows = {}; self.common_titles = {}
        self._baseline = {}; self._loading = False; self._syncing_common = False
        layout = QVBoxLayout(self); layout.setContentsMargins(0, 0, 0, 0)
        intro = QLabel('Characters · Default keeps existing behavior. Off removes only the selected text cap.')
        intro.setWordWrap(True); intro.setObjectName('muted'); layout.addWidget(intro)
        intro.setToolTip('These are optional application text budgets, not token counts or generation targets. '
            'Model context, transport/resource guards, required fields and identifier/path validation remain in force. '
            'A custom prompt/schema can further restrict a field. Explicit per-call read sizes still select smaller pages. '
            'Save agent settings to persist changes; current work keeps its captured settings.')
        self.tabs = QTabWidget(); self.tabs.setAccessibleName('Limits and context'); layout.addWidget(self.tabs)
        self._build_common()
        detailed = QWidget(); detailed_layout = QVBoxLayout(detailed)
        detailed_layout.setContentsMargins(0, 0, 0, 0)
        self.detailed_tabs = QTabWidget(); self.detailed_tabs.setAccessibleName('Detailed character limit overrides')
        detailed_layout.addWidget(self.detailed_tabs)
        self.tabs.addTab(detailed, 'Detailed overrides')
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
            scroll.setWidget(body); self.detailed_tabs.addTab(scroll, group)
        self._build_vision()
        self._build_working_memory()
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
        budgets.setToolTip('Go to the existing context-window controls. Output and thinking budgets are under Advanced → Generation tuning.')
        about_layout.addWidget(budgets, alignment=Qt.AlignmentFlag.AlignLeft); about_layout.addStretch()
        self.tabs.addTab(about, 'Tokens && display')
        footer = QHBoxLayout()
        self.summary = QLabel(); self.summary.setObjectName('muted'); self.summary.setWordWrap(True)
        footer.addWidget(self.summary, 1)
        reset = QPushButton('Reset text limits')
        reset.setToolTip('Clear these optional overrides in the editor. Save agent settings to apply. Existing model settings stay unchanged.')
        reset.clicked.connect(self.reset_defaults); footer.addWidget(reset); layout.addLayout(footer)
        self.tabs.currentChanged.connect(lambda _: self._show_text_controls(intro, reset))
        self.set_settings({})

    def _show_text_controls(self, intro, reset):
        text_page = self.tabs.currentWidget() not in (self.vision_page, self.memory_page)
        for widget in (intro, self.summary, reset):
            widget.setVisible(text_page)

    def _build_working_memory(self):
        self.memory_page = QWidget()
        layout = QVBoxLayout(self.memory_page)
        layout.setSpacing(12)
        description = QLabel('Set how many items to recall automatically. When context is tight, the agent uses fewer.')
        description.setWordWrap(True)
        layout.addWidget(description)
        self.memory_fields = {}
        grid = QGridLayout()
        for row, (key, label, minimum, hint) in enumerate((
                ('working_memory_details', 'Detailed beliefs', 1, 'Relevant beliefs with supporting detail.'),
                ('working_memory_conclusions', 'Compact conclusions', 0, 'Additional supported findings in brief. Set to 0 to skip them.'))):
            field = QSpinBox()
            field.setRange(minimum, WORKING_MEMORY_MAX)
            if not minimum:
                field.setSpecialValueText('Off')
            field.setValue(WORKING_MEMORY_DEFAULTS[key])
            field.setKeyboardTracking(False)
            field.setAccessibleName(label)
            field.setProperty('nextTurnPreference', True)
            title = QLabel(label)
            title.setBuddy(field)
            tip = (f'{hint} Default {WORKING_MEMORY_DEFAULTS[key]}. Automatic recall can use fewer items. '
                   'Changing this limit leaves saved records intact.')
            field.setToolTip(tip)
            title.setToolTip(tip)
            grid.addWidget(title, row, 0)
            grid.addWidget(field, row, 1)
            self.memory_fields[key] = field
        grid.setColumnStretch(0, 1)
        layout.addLayout(grid)
        footer = QHBoxLayout()
        note = QLabel('Save agent settings to apply. Saved records stay available.')
        note.setWordWrap(True)
        note.setObjectName('muted')
        footer.addWidget(note, 1)
        reset = QPushButton('Reset counts')
        reset.setProperty('nextTurnPreference', True)
        reset.setToolTip('Restore both recall counts to their defaults. This does not clear memory.')
        reset.clicked.connect(lambda: self.set_working_memory(WORKING_MEMORY_DEFAULTS))
        footer.addWidget(reset)
        layout.addLayout(footer)
        layout.addStretch()
        self.tabs.addTab(self.memory_page, 'Working memory')

    def set_working_memory(self, settings):
        for key, field in self.memory_fields.items():
            if key in settings:
                with QSignalBlocker(field):
                    field.setValue(validate_working_memory(key, settings[key]))

    def memory_values(self):
        return {key: field.value() for key, field in self.memory_fields.items()}

    def _build_vision(self):
        self.vision_page = QWidget()
        layout = QVBoxLayout(self.vision_page)
        layout.setSpacing(12)
        layout.addWidget(QLabel('Qwen4 on Strata · tokens per image'))
        description = QLabel('Higher values can help with fine details. They use more context, time and GPU memory.')
        description.setWordWrap(True)
        description.setObjectName('muted')
        layout.addWidget(description)
        grid = QGridLayout()
        self.vision_min_tokens, self.vision_max_tokens = QSpinBox(), QSpinBox()
        for index, (field, name, hint) in enumerate((
                (self.vision_min_tokens, 'Minimum', 'Upscales small images before encoding.'),
                (self.vision_max_tokens, 'Maximum', 'Bounds encoding of larger images and determines the reader memory budget.'))):
            title = QLabel(name)
            title.setBuddy(field)
            title.setToolTip(hint)
            field.setAccessibleName(f'Qwen4 Strata vision {name.lower()} tokens per image')
            field.setRange(*STRATA_VISION_TOKEN_BOUNDS)
            field.setValue(STRATA_VISION_TOKEN_DEFAULT)
            field.setSingleStep(256)
            field.setKeyboardTracking(False)
            field.setProperty('nextTurnPreference', True)
            field.setToolTip(hint + ' Crossing the other value adjusts both. Other models and engines keep their own settings.')
            grid.addWidget(title, index, 0)
            grid.addWidget(field, index, 1)
        grid.setColumnStretch(0, 1)
        layout.addLayout(grid)
        low, high = self.vision_min_tokens, self.vision_max_tokens
        low.valueChanged.connect(lambda n: high.setValue(max(n, high.value())))
        high.valueChanged.connect(lambda n: low.setValue(min(n, low.value())))
        footer = QHBoxLayout()
        note = QLabel('Save agent settings to apply on the next worker load.')
        note.setObjectName('muted')
        note.setWordWrap(True)
        footer.addWidget(note, 1)
        reset = QPushButton('Reset vision')
        reset.setToolTip('Restore both image token settings to 1,024. Text limits stay unchanged.')
        reset.clicked.connect(lambda: self.set_vision_tokens(STRATA_VISION_TOKEN_DEFAULT, STRATA_VISION_TOKEN_DEFAULT))
        footer.addWidget(reset)
        layout.addLayout(footer)
        layout.addStretch()
        self.tabs.addTab(self.vision_page, 'Vision')

    def set_vision_tokens(self, minimum, maximum):
        minimum, maximum = validate_strata_vision_tokens(minimum, maximum)
        with QSignalBlocker(self.vision_min_tokens), QSignalBlocker(self.vision_max_tokens):
            self.vision_min_tokens.setValue(minimum)
            self.vision_max_tokens.setValue(maximum)

    def _build_common(self):
        scroll = QScrollArea(); scroll.setWidgetResizable(True); scroll.setMinimumHeight(290)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        body = QWidget(); layout = QVBoxLayout(body)
        layout.setContentsMargins(10, 12, 10, 12); layout.setSpacing(12)
        description = QLabel('Change related limits together. Mixed keeps your individual overrides.')
        description.setWordWrap(True); description.setObjectName('muted'); layout.addWidget(description)
        grid = QGridLayout(); grid.setHorizontalSpacing(12); grid.setVerticalSpacing(12)
        for column, title in enumerate(('Setting', 'Mode', 'Characters')):
            heading = QLabel(title); heading.setObjectName('muted'); grid.addWidget(heading, 0, column)
        for index, (key, title, members) in enumerate(COMMON_LIMIT_GROUPS, 1):
            label = QLabel(title); label.setWordWrap(True)
            mode = QComboBox()
            for text, data in (('Default', 'default'), ('Custom', 'custom'), ('Off', 'off'), ('Mixed', 'mixed')):
                mode.addItem(text, data)
            mode.model().item(mode.findData('mixed')).setEnabled(False)
            field = CharacterValue(LIMIT_SPECS[members[0]].default,
                                   max(LIMIT_MINIMUMS.get(member, 1) for member in members))
            mode.setAccessibleName(title + ' grouped mode'); field.setAccessibleName(title + ' grouped characters')
            for control in (label, mode, field):
                control.setProperty('nextTurnPreference', True)
                control.setToolTipDuration(18000)
            self.common_rows[key] = (mode, field); self.common_titles[key] = label
            mode.currentIndexChanged.connect(lambda _, k=key: self._common_mode_changed(k))
            field.valueChanged.connect(lambda _, k=key: self._common_value_changed(k))
            grid.addWidget(label, index, 0); grid.addWidget(mode, index, 1); grid.addWidget(field, index, 2)
        grid.setColumnStretch(0, 1); layout.addLayout(grid)
        footer = QHBoxLayout()
        self.common_model_budgets = QPushButton('Model budgets…')
        self.common_model_budgets.setToolTip('Open model context controls. Output and thinking token budgets are under Advanced → Generation tuning; character limits never change those values.')
        self.common_model_budgets.clicked.connect(self.generationRequested.emit)
        footer.addWidget(self.common_model_budgets)
        self.common_details = QPushButton('Detailed overrides')
        self.common_details.setToolTip('Adjust one reader, preview or tool field without changing the rest of its group.')
        self.common_details.clicked.connect(lambda: self.tabs.setCurrentIndex(1))
        footer.addWidget(self.common_details); footer.addStretch(); layout.addLayout(footer)
        layout.addStretch(); scroll.setWidget(body); self.tabs.addTab(scroll, 'Common')

    def _sync_common(self):
        if self._loading or self._syncing_common or not self.rows:
            return
        self._syncing_common = True
        try:
            for key, title, members in COMMON_LIMIT_GROUPS:
                states = [(self.rows[member][0].currentData(),
                           0 if self.rows[member][0].currentData() == 'off' else self.rows[member][1].value())
                          for member in members]
                common = states[0] if all(state == states[0] for state in states) else ('mixed', None)
                mode, field = self.common_rows[key]
                with QSignalBlocker(mode), QSignalBlocker(field):
                    mode.setCurrentIndex(mode.findData(common[0]))
                    # A later explicit Custom selection starts from the shared base default,
                    # never silently chooses one member's conflicting override.
                    field.setValue(common[1] or LIMIT_SPECS[members[0]].default)
                    field.setEnabled(common[0] == 'custom')
                    if common[0] in {'mixed', 'off'}:
                        field.setText('Varies' if common[0] == 'mixed' else 'No cap')
                details = []
                for member, (member_mode, value) in zip(members, states):
                    effective = 'Off' if member_mode == 'off' else f'{value:,} characters ({member_mode})'
                    details.append(f'{LIMIT_SPECS[member].label} [{member}]: {effective}')
                tip = (title + ' changes these existing limits together:\n' + '\n'.join(details)
                       + '\n\nMixed means the modes or values differ. Opening or saving this panel keeps each override.'
                         ' Choose Default, Custom or Off to change all listed members. Default retains operation-specific page ranges;'
                         ' explicit smaller read requests still apply. This does not change model context.')
                for control in (self.common_titles[key], mode, field):
                    control.setToolTip(tip)
        finally:
            self._syncing_common = False

    def _apply_common(self, key, mode_name, value=None):
        if self._loading or self._syncing_common or mode_name not in {'default', 'custom', 'off'}:
            return
        members = next(members for group, _, members in COMMON_LIMIT_GROUPS if group == key)
        self._loading = True
        try:
            for member in members:
                mode, field = self.rows[member]
                if mode_name == 'custom':
                    field.setValue(value)
                mode.setCurrentIndex(mode.findData(mode_name))
                self._mode_changed(member)
        finally:
            self._loading = False
        self._refresh_summary()

    def _common_mode_changed(self, key):
        mode, field = self.common_rows[key]
        self._apply_common(key, mode.currentData(), field.value())

    def _common_value_changed(self, key):
        mode, field = self.common_rows[key]
        if mode.currentData() == 'custom':
            self._apply_common(key, 'custom', field.value())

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
        if not hasattr(self, 'summary') or self._loading:
            return
        custom = sum(mode.currentData() == 'custom' for mode, _ in self.rows.values())
        off = sum(mode.currentData() == 'off' for mode, _ in self.rows.values())
        self.summary.setText(f'{custom} custom · {off} off · save agent settings to apply')
        self._sync_common()

    def set_settings(self, settings):
        policy = policy_from_settings(settings)
        self.set_working_memory(settings)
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
