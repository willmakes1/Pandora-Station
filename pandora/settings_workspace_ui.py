"""Organize existing controls; the controller still owns state and persistence."""
from __future__ import annotations

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (QCheckBox, QFrame, QHBoxLayout, QLabel, QPushButton, QTabWidget,
                            QVBoxLayout, QWidget)
from .settings_sections import SettingsSections
from .profile_restore_ui import RestoreChecklist


class SettingsWorkspace(QWidget):
    save_requested = pyqtSignal()
    profiles_requested = pyqtSignal()
    setup_requested = pyqtSignal()
    location_requested = pyqtSignal(str)
    resume_imported_work_requested = pyqtSignal()

    def __init__(self, reflection, web_controls, websites_card, parent=None):
        super().__init__(parent)
        self.setMinimumWidth(0)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(27, 24, 27, 7)
        outer.setSpacing(16)
        heading = QHBoxLayout()
        title = QLabel('Settings')
        title.setObjectName('title')
        heading.addWidget(title, 1)
        self.save_button = QPushButton('Save settings')
        self.save_button.setObjectName('primary')
        self.save_button.setToolTip('Save the schedule, instructions, website preferences and other edited settings. Permission switches save immediately; saving does not start work or download models.')
        self.save_button.clicked.connect(self.save_requested.emit)
        heading.addWidget(self.save_button)
        outer.addLayout(heading)
        self.tabs = QTabWidget()
        self.tabs.setAccessibleName('Settings category')
        outer.addWidget(self.tabs, 1)
        self.categories = {}
        for key, title, tip in (
            ('activity', 'Activity', 'Autonomy, allowed work, results, schedule and instructions.'),
            ('connections', 'Connections', 'Web access, allowed sites, email, knowledge sources and credentials.'),
            ('workspace', 'Workspace', 'Agent profiles, visual previews, local project websites and installation resources.'),
        ):
            sections = SettingsSections()
            sections.setAccessibleName(title + ' settings')
            index = self.tabs.addTab(sections, title)
            self.tabs.setTabToolTip(index, tip)
            self.categories[key] = sections

        activity = self.categories['activity']
        self.import_review_card, review = self._card('Imported agent · review before resuming')
        self.import_review_checklist = RestoreChecklist()
        review.addWidget(self.import_review_checklist)
        self.import_review_message = QLabel()
        self.import_review_message.setTextFormat(Qt.TextFormat.PlainText)
        self.import_review_message.setWordWrap(True)
        review.addWidget(self.import_review_message)
        self.review_import_connections = QPushButton('Review connections')
        self.review_import_connections.setToolTip('Open web, email and connection permissions. Navigation grants no access.')
        self.review_import_connections.clicked.connect(lambda: self.show_category('connections'))
        self.import_review_checklist.add_action('connections', self.review_import_connections)
        self.review_import_models = QPushButton('Review model')
        self.review_import_models.setToolTip('Open Agent Config to check the reasoner and its hardware. Settings are preserved until saved.')
        self.review_import_models.clicked.connect(lambda: self.location_requested.emit('agent'))
        self.import_review_checklist.add_action('model', self.review_import_models)
        self.review_import_profiles = QPushButton('Manage agents…')
        self.review_import_profiles.clicked.connect(self.profiles_requested.emit)
        self.review_import_profiles.setToolTip('Open the profile manager to review sandbox setup. The current profile must be closed before setup.')
        self.import_review_checklist.add_action('sandbox', self.review_import_profiles)
        self.resume_imported_work = QPushButton('Resume saved work…')
        self.resume_imported_work.setObjectName('primary')
        self.resume_imported_work.setToolTip('After confirmation, remove only the import pause. No browser, email, autonomous decision or Activity permission is enabled. Existing Activity settings determine whether background work can run.')
        self.resume_imported_work.clicked.connect(self.resume_imported_work_requested.emit)
        self.import_review_checklist.add_action('activity', self.resume_imported_work)
        activity.add_card(self.import_review_card)
        self.import_review_card.hide()
        activity.add_card(reflection.policy)
        activity.add_card(reflection.overview)
        activity.add_card(reflection.schedule, advanced=True)
        activity.add_card(reflection.instructions, advanced=True)

        connections = self.categories['connections']
        connections.add_card(web_controls)
        connections.add_card(reflection.integrations)
        credentials, body = self._card('Credentials')
        text = QLabel('Manage website sign-ins separately from agent memory.')
        text.setObjectName('muted')
        text.setWordWrap(True)
        body.addWidget(text)
        self.credentials_button = QPushButton('Manage credentials…')
        self.credentials_button.setToolTip('Add or remove temporary website credentials. The browser fills secrets without exposing them to the model. Persistent entries use the operating system credential store; web permissions remain separate.')
        self.credentials_button.clicked.connect(self._manage_credentials)
        body.addWidget(self.credentials_button, alignment=Qt.AlignmentFlag.AlignLeft)
        connections.add_card(credentials, advanced=True)

        workspace = self.categories['workspace']
        agents, body = self._card('Agent profiles')
        self.profiles_button = QPushButton('Manage agents…')
        self.profiles_button.setToolTip('Create a clean agent profile, choose the profile for next launch, or import and export a private agent backup. Share reusable capabilities separately through Kanban → Harness export.')
        self.profiles_button.clicked.connect(self.profiles_requested.emit)
        body.addWidget(self.profiles_button, alignment=Qt.AlignmentFlag.AlignLeft)
        workspace.add_card(agents)
        monitor, body = self._card('Visual Monitor')
        self.visual_monitor_auto = QCheckBox('Automatically show visual previews')
        self.visual_monitor_auto.setChecked(True)
        self.visual_monitor_auto.setProperty('nextTurnPreference', True)
        self.visual_monitor_auto.setToolTip(
            'Open live previews and new visual results as the agent works. '
            'Turn this off to open Visual Monitor yourself with the monitor icon beside Code. '
            'Save settings to keep your choice.')
        body.addWidget(self.visual_monitor_auto)
        workspace.add_card(monitor)
        workspace.add_card(websites_card)
        resources, body = self._card('Installation and storage')
        self.setup_button = QPushButton('Installation setup…')
        self.setup_button.setToolTip('Review hardware, sandbox setup and optional components. Downloads require the existing setup approval flow. No change occurs merely by opening setup.')
        self.setup_button.clicked.connect(self.setup_requested.emit)
        body.addWidget(self.setup_button, alignment=Qt.AlignmentFlag.AlignLeft)
        destinations = QHBoxLayout()
        for text, key, tip in (
            ('Models', 'models', 'Open cached models and optional downloads.'),
            ('Memory storage', 'storage', 'Open graph RAM, checkpoint and cleanup controls in Memory → Advanced.'),
            ('Harness bundles', 'kanban', 'Open Kanban to manage and share reusable workflows, skills, prompts and schemas.'),
        ):
            action = QPushButton(text)
            action.setToolTip(tip)
            action.clicked.connect(lambda _checked=False, key=key: self.location_requested.emit(key))
            destinations.addWidget(action)
        destinations.addStretch()
        body.addLayout(destinations)
        workspace.add_card(resources, advanced=True)
        for control in self.findChildren(QWidget):
            if control.toolTip():
                control.setToolTipDuration(18000)

    @staticmethod
    def _card(title):
        card = QFrame()
        card.setObjectName('card')
        card.setMinimumWidth(0)
        body = QVBoxLayout(card)
        body.setContentsMargins(18, 16, 18, 16)
        body.setSpacing(10)
        heading = QLabel(title)
        heading.setObjectName('section')
        body.addWidget(heading)
        return card, body

    def show_category(self, key='activity', advanced=False):
        sections = self.categories.get(key, self.categories['activity'])
        self.tabs.setCurrentWidget(sections)
        sections.tabs.setCurrentIndex(1 if advanced else 0)

    def set_import_review(self, state):
        self.import_review_card.setVisible(bool(state.get('required')))
        self.import_review_message.setText(str(state.get('message', '')))
        self.import_review_checklist.set_state(imported=bool(state.get('imported')),
            sandbox_state=state.get('sandbox_state', 'unknown'), current=True,
            sandbox_verified=state.get('sandbox_verified'))
        self.resume_imported_work.setEnabled(bool(state.get('can_resume')))
        self.review_import_profiles.setVisible(not bool(state.get('can_resume')))

    def _manage_credentials(self):
        # Explicit user action only; constructing Settings opens no vault.
        from .agent_web_ui import SessionCredentialsDialog
        SessionCredentialsDialog(self).exec()
