"""Idle activity controls and inspectable local results; no inference/storage."""
import json
from PyQt6.QtCore import Qt, QSignalBlocker, pyqtSignal
from PyQt6.QtWidgets import (QWidget, QFrame, QVBoxLayout, QHBoxLayout, QGridLayout, QLabel, QCheckBox,
                            QSpinBox, QPushButton, QTextEdit, QTableWidget,
                            QTableWidgetItem, QHeaderView, QAbstractItemView)


class ReflectionPanel(QWidget):
    action_requested = pyqtSignal(str, dict)

    def __init__(self, defaults, parent=None):
        super().__init__(parent)
        self.rows = []
        self._sections_layout = QVBoxLayout(self)
        self._sections_layout.setContentsMargins(0, 0, 0, 0)
        self._sections_layout.setSpacing(14)
        self.overview, overview = self._section('Activity')
        self.policy, policy = self._section('Permissions')
        self.schedule, schedule_layout = self._section('Schedule')
        self.integrations, integrations = self._section('Connected services')
        self.resources, resources = self._section('Skills and saved work')
        self.instructions, instructions = self._section('Activity instructions and agenda')
        head = QHBoxLayout()
        self.enabled = QCheckBox('Run autonomous activity')
        self.enabled.setToolTip('Continue choosing and executing work or self-assessment while enabled. Zero Idle and Interval remove routine pauses. Foreground requests and explicit Pause/Stop take priority.')
        head.addWidget(self.enabled); head.addStretch(); overview.addLayout(head)
        permissions = QHBoxLayout()
        self.images = QCheckBox('Generate images')
        self.images.setToolTip('Allow cached local image generation during idle work. Compute settings control GPU sharing and model swapping; this does not authorize new model downloads.')
        self.knowledge = QCheckBox('Read knowledge bridge')
        self.knowledge.setToolTip('Allow read-only searches of the source selected in Knowledge bridge. Imported text is reference material, not instructions or trusted facts.')
        self.knowledge_setup = QPushButton('Knowledge bridge…')
        self.knowledge_setup.setToolTip('Connect your own local JSON/JSONL knowledge export without copying or changing the source. Disabled until you configure it.')
        self.knowledge_setup.clicked.connect(self._knowledge_setup)
        self.owner_email = QCheckBox('Allow email updates')
        self.owner_email.setToolTip('Permit the agent to send relevant updates and owned images/documents to your one configured recipient during conversation or idle work. Configure your account with Email setup. Uncheck to disable future sends; already-sent mail cannot be recalled.')
        self.email_setup = QPushButton('Email setup…')
        self.email_setup.setToolTip('Configure your SMTP account, fixed recipient and OS-stored app password. Save and connection checks never send a message.')
        self.email_setup.clicked.connect(self._email_setup)
        self._refresh_integrations()
        self.learning = QCheckBox('Adapt own memory')
        self.learning.setToolTip('Master permission for sourced additions to Pandora’s graph, task research saves, agenda revisions, and new or revised local skill definitions. Turning this off also blocks user-requested research saves.')
        self.research = QCheckBox('Save task research')
        self.research.setToolTip('Allow autonomous saves of task research evidence, assessments and reports when Adapt own memory is on. User-requested research saves still require Adapt own memory. This is independent of the optional read-only knowledge bridge and grants no additional persona or knowledge permissions.')
        self.skills = QCheckBox('Run skills')
        self.skills.setToolTip('Allow saved workflows and isolated JavaScript skills to run. Their requested actions still obey each permission and budget.')
        permissions.addWidget(self.images); permissions.addStretch()
        policy.addLayout(permissions)
        # Permissions live beside the connection they control. Widgets keep
        # their original settings keys and signals when Settings reparents them.
        for checkbox, setup in ((self.owner_email, self.email_setup), (self.knowledge, self.knowledge_setup)):
            connection = QHBoxLayout()
            connection.addWidget(checkbox, 1); connection.addWidget(setup)
            integrations.addLayout(connection)
        adaptation = QVBoxLayout(); adaptation.addWidget(self.learning); adaptation.addWidget(self.research); adaptation.addWidget(self.skills)
        policy.addLayout(adaptation)
        self.autonomous_decisions = QCheckBox('Decide independently')
        self.autonomous_decisions.setToolTip('The agent chooses routine details independently in chat and idle work, without waiting for answers in Questions. Missing credentials or permissions do not become approval.')
        policy.addWidget(self.autonomous_decisions)
        self.numbers = {}
        schedule = QGridLayout()
        for index, (key, title, low, high, suffix) in enumerate((
            ('reflection_idle_seconds', 'Idle', 0, 3600, ' s'),
            ('reflection_interval_seconds', 'Interval', 0, 3600, ' s'),
            ('reflection_max_cycles_per_hour', 'Activities/h', 0, 12, ''),
            ('reflection_max_images_per_hour', 'Images/h', 0, 4, ''))):
            spin = QSpinBox(); spin.setRange(low, high); spin.setSuffix(suffix)
            if key in {'reflection_max_cycles_per_hour', 'reflection_max_images_per_hour'}:
                spin.setSpecialValueText('Unlimited')
                spin.setToolTip('Zero removes the hourly cap. The Enable and Images checkboxes control whether these activities run.')
            else:
                spin.setSpecialValueText('Immediate')
                spin.setToolTip('Zero removes this routine delay. With both Idle and Interval at zero, a model-selected wait defers only that objective; self-assessment continues.')
            spin.setAccessibleName(title)
            schedule.addWidget(QLabel(title), index // 2, (index % 2) * 2)
            schedule.addWidget(spin, index // 2, (index % 2) * 2 + 1)
            self.numbers[key] = spin
        schedule_layout.addLayout(schedule)
        buttons = QHBoxLayout()
        self.reflect = self._button('Reflect now', 'reflection_now')
        self.reflect.setToolTip('Run one local self-assessment now (Ctrl+Shift+R).')
        self.pause = self._button('Pause', 'reflection_pause')
        self.pause.setToolTip('Interrupt idle work and switch off automatic idle activity. Saved work and checkpoints remain available to resume.')
        self.resume = self._button('Resume selected', 'reflection_resume')
        self.resume.setToolTip('Resume the selected paused activity from its saved checkpoint.')
        self.refresh = self._button('Refresh', 'reflection_refresh')
        self.refresh.setToolTip('Reload saved activities, results and the next self-assessment prompt without starting inference.')
        self.manage_skills = self._button('Skills…', 'reflection_skills')
        self.manage_skills.setToolTip('Browse built-in tools and saved skills, their inputs and saved checks. Advanced editor opens existing skill management controls.')
        self.manage_trash = self._button('Trash…', 'reflection_trash')
        self.manage_trash.setToolTip('Inspect recoverable items and explicitly restore selected items.')
        self.manage_drafts = self._button('Drafts…', 'reflection_drafts')
        self.manage_drafts.setToolTip('Find completed text/image-prompt drafts, copy text, or export a local text file.')
        self.manage_repairs = self._button('Repairs…', 'reflection_repairs')
        self.manage_repairs.setToolTip('Inspect background skill fixes, original test results, and saved revisions; cancel pending work.')
        for button in (self.reflect, self.pause, self.resume, self.refresh): buttons.addWidget(button)
        buttons.addStretch(); overview.addLayout(buttons)
        management = QHBoxLayout()
        for button in (self.manage_skills, self.manage_drafts, self.manage_repairs, self.manage_trash): management.addWidget(button)
        management.addStretch(); resources.addLayout(management)
        self.status = QLabel('Idle activity is off'); self.status.setWordWrap(True)
        self.status.setTextFormat(Qt.TextFormat.PlainText); overview.addWidget(self.status)
        self.storage_status = QLabel('Storage inventory pending'); self.storage_status.setWordWrap(True)
        self.storage_status.setToolTip('Application-enforced allocation budget. Models and backups count toward the folder total. A background scan reconciles external changes every 15 minutes; no model inference is used.')
        resources.addWidget(self.storage_status)
        self.table = QTableWidget(0, 3); self.table.setHorizontalHeaderLabels(['Status', 'Activity', 'Updated'])
        self.table.setToolTip('Select an activity to inspect its saved plan, result and checkpoint below.')
        self.table.verticalHeader().hide(); self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setMinimumHeight(130); self.table.setMaximumHeight(220)
        self.table.itemSelectionChanged.connect(self._selected); overview.addWidget(self.table)
        self.detail = QTextEdit(); self.detail.setReadOnly(True); self.detail.setMaximumHeight(200)
        self.detail.setToolTip('Saved plan, result and checkpoint for the selected activity. This view does not edit the activity.')
        self.detail.setPlaceholderText('Select an activity to inspect its plan, result and checkpoint.'); overview.addWidget(self.detail)
        instructions.addWidget(QLabel('Idle instruction'))
        self.instruction = QTextEdit(); self.instruction.setAcceptRichText(False)
        self.instruction.setMaximumHeight(150); self.instruction.setToolTip('Editable creative direction. The fixed action schema and code-enforced permissions still apply.')
        instructions.addWidget(self.instruction)
        self.preview = QTextEdit(); self.preview.setReadOnly(True); self.preview.setMaximumHeight(160)
        self.preview.setToolTip('Inspect the composed self-assessment prompt. Edit Idle instruction above to change its user-configurable direction.')
        self.preview.setPlaceholderText('The complete prompt used by the next reflection appears here.'); instructions.addWidget(self.preview)
        instructions.addWidget(QLabel('Working agenda'))
        self.agenda = QTextEdit(); self.agenda.setAcceptRichText(False); self.agenda.setMaximumHeight(140)
        self.agenda.setToolTip('The agent can revise this preference for future idle cycles. Revisions remain inspectable; capabilities and limits stay fixed.')
        instructions.addWidget(self.agenda)
        agenda_actions = QHBoxLayout()
        save_agenda = QPushButton('Save agenda'); reset_agenda = QPushButton('Reset agenda')
        save_agenda.setToolTip('Save these agenda notes for future idle cycles; this does not send a chat prompt.')
        reset_agenda.setToolTip('Restore the baseline working agenda. This does not delete project files.')
        save_agenda.clicked.connect(lambda: self.action_requested.emit('reflection_agenda_save', {'text': self.agenda.toPlainText()}))
        reset_agenda.clicked.connect(lambda: self.action_requested.emit('reflection_agenda_reset', {}))
        agenda_actions.addWidget(save_agenda); agenda_actions.addWidget(reset_agenda); agenda_actions.addStretch()
        instructions.addLayout(agenda_actions)
        self_adjustments = QHBoxLayout()
        self.reset_self_adjustments = self._button('Reset self adjustments', 'reflection_self_reset')
        self.reset_self_adjustments.setToolTip('Clear the supplemental self-selected persona style. Current ordinary slider values remain unchanged.')
        self_adjustments.addWidget(self.reset_self_adjustments); self_adjustments.addStretch()
        instructions.addLayout(self_adjustments)
        self.apply_settings(defaults)
        for widget in self.findChildren(QWidget):
            if widget.toolTip():
                widget.setToolTipDuration(15000)
        for checkbox in (self.enabled, self.images, self.knowledge, self.owner_email, self.learning, self.research, self.skills, self.autonomous_decisions):
            checkbox.toggled.connect(lambda _: self.action_requested.emit('reflection_policy_changed', self.settings()))

    def _section(self, title):
        """Keep each control single-owned when Memory places sections on its pages."""
        card = QFrame()
        card.setObjectName('card')
        card.setMinimumWidth(0)
        content = QVBoxLayout(card)
        content.setContentsMargins(18, 16, 18, 16)
        content.setSpacing(10)
        label = QLabel(title)
        label.setObjectName('section')
        content.addWidget(label)
        self._sections_layout.addWidget(card)
        return card, content

    def _button(self, label, action):
        button = QPushButton(label)
        button.clicked.connect(lambda: self.action_requested.emit(action, {'id': self.selected_id()}))
        return button

    def _refresh_integrations(self):
        from .optional_integrations import integration_capabilities
        available = integration_capabilities()
        self.knowledge.setText(available.get('knowledge_label') or 'Read knowledge bridge')
        self.knowledge.setEnabled(bool(available.get('knowledge')))
        self.owner_email.setEnabled(bool(available.get('email')))

    def _knowledge_setup(self):
        from .knowledge_bridge_ui import KnowledgeBridgeDialog
        from .optional_integrations import private_capabilities
        dialog = KnowledgeBridgeDialog(self, private_knowledge=bool(private_capabilities().get('knowledge')))
        dialog.settings_changed.connect(self._knowledge_setup_changed)
        dialog.exec()

    def _knowledge_setup_changed(self):
        self._refresh_integrations()
        blocker = QSignalBlocker(self.knowledge)
        self.knowledge.setChecked(False)
        del blocker
        self.action_requested.emit('reflection_policy_changed', self.settings())

    def _email_setup(self):
        from .email_settings_ui import EmailSettingsDialog
        from .optional_integrations import private_capabilities
        dialog = EmailSettingsDialog(self, private_email=bool(private_capabilities().get('email')))
        dialog.settings_changed.connect(self._email_setup_changed)
        dialog.exec()

    def _email_setup_changed(self):
        self._refresh_integrations()
        # Saving/replacing credentials never implicitly authorizes messages to
        # a newly configured recipient. The owner explicitly re-enables sending.
        blocker = QSignalBlocker(self.owner_email)
        self.owner_email.setChecked(False)
        del blocker
        self.action_requested.emit('reflection_policy_changed', self.settings())

    def selected_id(self):
        row = self.table.currentRow()
        return self.rows[row]['id'] if 0 <= row < len(self.rows) else None

    def _selected(self):
        row = self.table.currentRow()
        record = self.rows[row] if 0 <= row < len(self.rows) else {}
        self.resume.setEnabled(record.get('status') == 'paused')
        self.detail.setPlainText(json.dumps(record, indent=2, ensure_ascii=False) if record else '')

    def settings(self):
        return {'reflection_enabled': self.enabled.isChecked(), 'reflection_allow_images': self.images.isChecked(),
                'autonomous_decisions': self.autonomous_decisions.isChecked(),
                'reflection_allow_knowledge': self.knowledge.isEnabled() and self.knowledge.isChecked(),
                'owner_email_enabled': self.owner_email.isEnabled() and self.owner_email.isChecked(),
                'reflection_allow_learning': self.learning.isChecked(),
                'reflection_allow_research': self.research.isChecked(),
                'reflection_allow_skills': self.skills.isChecked(),
                'reflection_instruction': self.instruction.toPlainText(),
                **{key: spin.value() for key, spin in self.numbers.items()}}

    def apply_settings(self, settings):
        for key, checkbox in (('reflection_enabled', self.enabled), ('reflection_allow_images', self.images),
                              ('owner_email_enabled', self.owner_email), ('reflection_allow_knowledge', self.knowledge), ('reflection_allow_learning', self.learning),
                              ('reflection_allow_research', self.research), ('reflection_allow_skills', self.skills), ('autonomous_decisions', self.autonomous_decisions)):
            if key in settings:
                blocker = QSignalBlocker(checkbox); checkbox.setChecked(bool(settings[key])); del blocker
        for key, spin in self.numbers.items():
            if key in settings: spin.setValue(int(settings[key]))
        if 'reflection_instruction' in settings: self.instruction.setPlainText(str(settings['reflection_instruction']))

    def set_activities(self, rows, status=''):
        selected = self.selected_id(); self.rows = list(rows)
        blocker = QSignalBlocker(self.table); self.table.setRowCount(len(rows))
        for index, record in enumerate(rows):
            plan = record.get('plan') or {}
            display_status = record['status']
            result = record.get('result')
            if display_status == 'completed' and isinstance(result, dict) and result.get('image_handoff'):
                display_status = 'image requested'
            values = [display_status, plan.get('intent') or 'Planning an activity', str(record.get('updated_at', ''))[:19]]
            for column, value in enumerate(values): self.table.setItem(index, column, QTableWidgetItem(str(value)))
        self.table.clearSelection(); self.table.setCurrentCell(-1, -1)
        if selected:
            for index, record in enumerate(rows):
                if record['id'] == selected: self.table.selectRow(index); break
        del blocker; self._selected()
        if status: self.status.setText(status)

    def set_agenda(self, agenda):
        if not self.agenda.document().isModified():
            self.agenda.setPlainText(str((agenda or {}).get('text', '')))
            self.agenda.document().setModified(False)

    def set_storage(self, value):
        if not value.get('known') or value.get('stale'):
            self.storage_status.setText('Storage inventory pending · idle writes paused')
        else:
            self.storage_status.setText(f"Storage: {value['used_bytes']/1e9:.2f} / {value['quota_bytes']/1e9:.0f} GB · {value['remaining_bytes']/1e9:.2f} GB available")
