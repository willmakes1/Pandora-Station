"""Local memory and character-state controls; no storage or inference imports."""
from __future__ import annotations

from PyQt6.QtCore import Qt, QSignalBlocker, pyqtSignal
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, QLabel, QPushButton, QCheckBox,
    QComboBox, QLineEdit, QTextEdit, QTableWidget, QTableWidgetItem,
    QHeaderView, QAbstractItemView, QSlider, QSpinBox, QFrame, QDialog,
    QDialogButtonBox,
)
from .reflection_ui import ReflectionPanel
from .speaker_ui import SpeakerPanel
from .settings_sections import SettingsSections


class ImportedMemoryDialog(QDialog):
    """An explicit disk-to-RAM choice, applied only on the next launch."""

    def __init__(self, *, ram_enabled=False, buffer_pool_mib=256, parent=None):
        super().__init__(parent)
        self.setWindowTitle('Review imported memory')
        self.resize(440, 260)
        layout = QVBoxLayout(self)
        explanation = QLabel(
            'Disk memory is the portable default. RAM mode loads the whole knowledge '
            'graph into RAM, in addition to this cache and your models. Check available '
            'system memory before enabling it. Changes apply after restarting Pandora.')
        explanation.setWordWrap(True)
        layout.addWidget(explanation)
        self.mode = QComboBox()
        self.mode.addItem('Keep disk memory', False)
        self.mode.addItem('Use RAM after restart', True)
        self.mode.setCurrentIndex(1 if ram_enabled else 0)
        self.mode.setToolTip('Disk-to-RAM migration is supported. Returning an active RAM graph to disk needs a separate conversion and is not offered here.')
        layout.addWidget(self.mode)
        row = QHBoxLayout()
        row.addWidget(QLabel('Graph cache'))
        self.pool = QSpinBox()
        self.pool.setRange(64, 65536)
        self.pool.setSingleStep(256)
        self.pool.setSuffix(' MiB')
        self.pool.setValue(buffer_pool_mib)
        self.pool.setToolTip('Cache budget only, not a cap on total graph or application RAM. The imported source budget is not selected automatically.')
        row.addWidget(self.pool)
        layout.addLayout(row)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def values(self):
        return {'memory_ram_enabled': self.mode.currentData(),
                'memory_buffer_pool_mib': self.pool.value()}


class MemoryPanel(QWidget):
    action_requested = pyqtSignal(str, dict)
    save_requested = pyqtSignal()
    settings_requested = pyqtSignal(str, bool)
    imported_memory_requested = pyqtSignal(dict)

    def __init__(self, defaults, parent=None, *, external_settings=False, updates_button=None):
        super().__init__(parent)
        self._external_settings = external_settings
        self._records = []
        self._state = {}
        self._busy = False
        self._active_memory_ram = None
        self._saved_memory_ram = bool(defaults.get('memory_ram_enabled', True))
        self._imported_memory_preferences = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(27, 24, 27, 7)
        header = QHBoxLayout()
        title = QLabel("Memory")
        title.setObjectName("title")
        header.addWidget(title, 1)
        save = QPushButton("Save settings")
        save.setToolTip('Save memory preferences and instructions. RAM budget and checkpoint interval take effect after restart. Activity and connections are managed in Settings.')
        save.setObjectName("primary")
        save.clicked.connect(self.save_requested.emit)
        header.addWidget(save)
        self.delete_memories = self._button('Delete conversation memories', 'purge_conversations')
        self.delete_memories.setToolTip(
            'Permanently delete active chats, prompts, notes, learned facts and speaker history in one click. '
            'Keeps startup prompts, configuration, persona and skills. Stops work and pauses idle/mic. '
            'Existing recovery archives and diagnostic logs remain; no new archive is created.')
        self.wipe_memory_button = QPushButton('Clean up projects…')
        self.wipe_memory_button.setToolTip('Choose project files and work records to delete, and retire their old requests from autonomous work. Keeps identity, initialization, skills and conversation history; requires CONFIRM WIPE.')
        self.wipe_memory_button.clicked.connect(self._wipe_project_dialog)
        layout.addLayout(header)
        self.sections = SettingsSections()
        layout.addWidget(self.sections, 1)
        content = self._card('Memory use')
        self.history_enabled = QCheckBox("Save conversation history locally")
        self.history_enabled.setToolTip("Save new conversations in Pandora's local graph. Existing history remains available until you forget it.")
        self.history_enabled.setChecked(bool(defaults.get("memory_history_enabled", True)))
        self.context_enabled = QCheckBox("Use memory and character state in replies")
        self.context_enabled.setToolTip("Include relevant saved notes, older conversations and simulated character state. Notes are user assertions; past assistant replies may be wrong.")
        self.context_enabled.setChecked(bool(defaults.get("memory_context_enabled", True)))
        content.addWidget(self.history_enabled)
        content.addWidget(self.context_enabled)
        self.status = QLabel('')
        self.status.setObjectName('muted')
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setWordWrap(True)
        content.addWidget(self.status)
        shortcuts = QHBoxLayout()
        self.activity_shortcut = QPushButton('Activity')
        self.activity_shortcut.setToolTip('Open activity, saved results and pause/resume controls in Settings.')
        self.activity_shortcut.clicked.connect(lambda: self._open_activity(False))
        self.activity_settings = QPushButton('Activity settings…')
        self.activity_settings.setToolTip('Open the activity schedule and instructions in Settings → Activity → Advanced.')
        self.activity_settings.clicked.connect(lambda: self._open_activity(True))
        shortcuts.addWidget(self.activity_shortcut)
        shortcuts.addWidget(self.activity_settings)
        self.timing_button = QPushButton('Timing…')
        self.timing_button.setToolTip('Review local model and tool timings. Hover over long completions for the comparison.')
        self.timing_button.clicked.connect(self._show_timing)
        shortcuts.addWidget(self.timing_button)
        shortcuts.addStretch()
        content.addLayout(shortcuts)
        storage = self._card('Storage and checkpoints', advanced=True)
        persistence = QHBoxLayout()
        self.buffer_pool_mib = QSpinBox()
        self.buffer_pool_mib.setRange(64, 65536)
        self.buffer_pool_mib.setSingleStep(256)
        self.buffer_pool_mib.setValue(int(defaults.get('memory_buffer_pool_mib', 1024)))
        self.buffer_pool_mib.setToolTip('Cache budget for the local knowledge graph; not an eager allocation or a total RAM cap. RAM mode also loads the whole graph. Save and restart to apply. GPU memory and the workspace disk quota are separate.')
        self.checkpoint_seconds = QSpinBox()
        self.checkpoint_seconds.setRange(5, 86400)
        self.checkpoint_seconds.setSuffix(' s')
        self.checkpoint_seconds.setValue(int(defaults.get('memory_ram_checkpoint_seconds', 60)))
        self.checkpoint_seconds.setToolTip('Periodic atomic disk checkpoint of changed RAM memories. Also saved before external work and on shutdown. Save and restart to apply.')
        persistence.addWidget(QLabel('Graph cache · MiB'))
        persistence.addWidget(self.buffer_pool_mib)
        persistence.addWidget(QLabel('Save interval'))
        persistence.addWidget(self.checkpoint_seconds)
        persistence.addStretch()
        storage.addLayout(persistence)
        self.persistence_status = QLabel('Memory · waiting to open')
        self.persistence_status.setTextFormat(Qt.TextFormat.PlainText)
        self.persistence_status.setWordWrap(True)
        self.persistence_status.setToolTip('Disk mode works directly with the saved graph. RAM mode keeps a working graph in memory and checkpoints it to disk. Switching an active RAM graph back requires an explicit conversion.')
        storage.addWidget(self.persistence_status)
        self.imported_memory_note = QLabel()
        self.imported_memory_note.setTextFormat(Qt.TextFormat.PlainText)
        self.imported_memory_note.setWordWrap(True)
        self.imported_memory_note.setObjectName('muted')
        storage.addWidget(self.imported_memory_note)
        self.imported_memory_review = QPushButton('Review imported memory…')
        self.imported_memory_review.clicked.connect(self._review_imported_memory)
        storage.addWidget(self.imported_memory_review)
        self._apply_imported_memory_settings(defaults)
        self.speakers = SpeakerPanel()
        self.speakers.action_requested.connect(self.action_requested.emit)
        self._card('Speaker attribution', advanced=True).addWidget(self.speakers)
        self.reflection = ReflectionPanel(defaults, self)
        self.reflection.action_requested.connect(self.action_requested.emit)
        # Reuse the same widgets and signal owner; there are no mirrored settings.
        self.reflection.hide()
        self.sections.add_card(self.reflection.resources, advanced=True)
        if not external_settings:
            for section in (self.reflection.policy, self.reflection.schedule,
                            self.reflection.integrations, self.reflection.instructions):
                self.sections.add_card(section, advanced=True)

        content = self._card('Conversations and knowledge')
        sessions = QHBoxLayout()
        self.sessions = QComboBox()
        self.sessions.setToolTip('Choose a saved conversation to view, resume or forget. Selecting it alone does not replace the current conversation.')
        self.sessions.setMinimumWidth(0)
        sessions.addWidget(self.sessions, 1)
        self.view_session = self._button("View", "view_session", lambda: {"session_id": self.sessions.currentData()})
        self.resume_session = self._button("Resume", "resume_session", lambda: {"session_id": self.sessions.currentData()})
        self.new_session = self._button("New conversation", "new_session")
        for button in (self.view_session, self.resume_session, self.new_session):
            sessions.addWidget(button)
        if updates_button is not None:
            sessions.addWidget(updates_button)
        content.addLayout(sessions)
        search = QHBoxLayout()
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search notes and conversation history")
        self.search.setToolTip('Search saved local notes and conversation history. Press Enter or Search; this does not send a chat prompt.')
        search.addWidget(self.search, 1)
        self.search_button = self._button("Search", "search", lambda: {"query": self.search.text()})
        self.search.returnPressed.connect(self.search_button.click)
        search.addWidget(self.search_button)
        self.notes_button = self._button("Show notes", "list_notes")
        content.addLayout(search)
        browse = QHBoxLayout()
        browse.addWidget(self.notes_button)
        browse.addWidget(self._button("Knowledge", "list_knowledge"))
        libraries = self._button('Libraries', 'libraries')
        libraries.setToolTip('Reusable expertise, sources and learned procedures. Retained during project cleanup by default.')
        browse.addWidget(libraries)
        assets = self._button('Assets', 'assets')
        assets.setToolTip('Find saved workspace files with revision and project provenance. Searching never resumes archived work.')
        browse.addWidget(assets)
        browse.addWidget(self._button("Types", "list_knowledge_types"))
        browse.addStretch()
        content.addLayout(browse)
        self.records = QTableWidget(0, 3)
        self.records.setToolTip('Select a saved record to inspect its full text and provenance below. Selecting a row does not change the active conversation.')
        self.records.setHorizontalHeaderLabels(["Kind / speaker", "Title or excerpt", "Recorded"])
        self.records.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.records.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.records.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self.records.verticalHeader().hide()
        self.records.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.records.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.records.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.records.setMinimumHeight(180)
        self.records.setMaximumHeight(260)
        self.records.itemSelectionChanged.connect(self._selection_changed)
        content.addWidget(self.records)
        content = self._card('Selected record and notes')
        self.provenance = QLabel("Select a record to inspect its text and source.")
        self.provenance.setWordWrap(True)
        self.provenance.setTextFormat(Qt.TextFormat.PlainText)
        content.addWidget(self.provenance)
        self.note_title = QLineEdit()
        self.note_title.setPlaceholderText("Note title (optional)")
        self.note_title.setToolTip('Optional title for a saved note. Use Add note for a new record or Save selected note to update an existing note.')
        self.note_content = QTextEdit()
        self.note_content.setAcceptRichText(False)
        self.note_content.setPlaceholderText("Write a note, or inspect the selected record…")
        self.note_content.setToolTip('Read the selected record or compose a note. Editing this field alone does not save changes or rewrite a conversation.')
        self.note_content.setMinimumHeight(100)
        self.note_content.setMaximumHeight(180)
        content.addWidget(self.note_title)
        content.addWidget(self.note_content)
        notes = QHBoxLayout()
        self.add_note = self._button("Add note", "add_note", self._note_values)
        self.update_note = self._button("Save selected note", "update_note", self._selected_values)
        self.delete_record = self._button("Delete selected", "delete_record", self._selected_values)
        for button in (self.add_note, self.update_note, self.delete_record):
            notes.addWidget(button)
        notes.addStretch()
        content.addLayout(notes)
        if not external_settings:
            self.sections.add_card(self.reflection.overview)
        cleanup = self._card('Danger Zone', advanced=True)
        self.cleanup_card = cleanup.parentWidget()
        cleanup_hint = QLabel('Cleanup can permanently delete saved data. Choose the scope carefully.')
        cleanup_hint.setObjectName('muted')
        cleanup_hint.setWordWrap(True)
        cleanup.addWidget(cleanup_hint)
        project_cleanup = QHBoxLayout()
        project_cleanup.addWidget(self.wipe_memory_button)
        project_scope = QLabel('Choose project work or saved research to remove. Review and type CONFIRM WIPE before deletion.')
        project_scope.setWordWrap(True)
        project_scope.setObjectName('muted')
        project_cleanup.addWidget(project_scope, 1)
        cleanup.addLayout(project_cleanup)
        self.recovery_toggle = QPushButton('▸ More recovery options')
        self.recovery_toggle.setObjectName('quiet')
        self.recovery_toggle.setCheckable(True)
        self.recovery_toggle.setAccessibleName('More recovery options')
        self.recovery_toggle.setToolTip('Show conversation and note deletion, behavior restore, and memory database reset. Expanding this section changes no data.')
        cleanup.addWidget(self.recovery_toggle, 0, Qt.AlignmentFlag.AlignLeft)
        self.recovery_options = QWidget()
        recovery = QGridLayout(self.recovery_options)
        recovery.setContentsMargins(0, 4, 0, 0)
        recovery.setHorizontalSpacing(12)
        recovery.setVerticalSpacing(10)
        recovery.setColumnStretch(1, 1)
        self.forget_session = self._button("Forget selected chat", "forget_session", lambda: {"session_id": self.sessions.currentData()})
        self.forget_all = self._button("Forget all chats", "forget_all")
        self.clear_notes = self._button("Clear saved notes", "clear_notes")
        self.restore_behavior = self._button('Restore behavior…', 'recovery_behavior')
        self.restore_behavior.setToolTip(
            'Restore baseline prompts, persona and simulated state; clear the working agenda and disable learned skills. '
            'Keep conversations, notes and learned knowledge. You will review a confirmation before anything changes.')
        self.reset_memories = self._button('Reset memory database…', 'recovery_memory')
        self.reset_memories.setToolTip(
            'Archive the current memory database and start a fresh one. Keep cached models, reference files, '
            'generated images, settings, and original/current initialization records and raw startup prompts in Kuzu. '
            'You will review a confirmation before anything changes.')
        for row, (button, scope) in enumerate((
                (self.forget_session, 'Remove the conversation selected in Conversations and knowledge.'),
                (self.forget_all, 'Remove saved conversations; keep saved notes.'),
                (self.clear_notes, 'Remove saved notes from local memory.'),
                (self.delete_memories, 'Immediately delete chats, notes, learned facts and speaker history. No new archive is created.'),
                (self.restore_behavior, 'Restore baseline prompts, persona and state; keep saved knowledge. Confirmation required.'),
                (self.reset_memories, 'Archive the current memory database and start fresh. Confirmation required.'),
        )):
            recovery.addWidget(button, row, 0, Qt.AlignmentFlag.AlignLeft)
            description = QLabel(scope)
            description.setWordWrap(True)
            description.setObjectName('muted')
            recovery.addWidget(description, row, 1)
        cleanup.addWidget(self.recovery_options)
        self.recovery_options.hide()
        self.recovery_toggle.toggled.connect(self._toggle_recovery_options)

        content = self._card('Character state · simulated presentation', advanced=True)
        self.character_state_card = content.parentWidget()
        state_head = QHBoxLayout()
        self.mood = QComboBox()
        self.mood.setToolTip('Select the simulated presentation mood, then Apply state. This affects character expression, not the accuracy of answers.')
        for mood in ("calm", "bright", "playful", "focused", "concerned", "subdued"):
            self.mood.addItem(mood.capitalize(), mood)
        state_head.addWidget(self.mood)
        self.frozen = QCheckBox("Freeze automatic changes")
        self.frozen.setToolTip('Prevent automatic character-state updates. This switch applies immediately; manual state controls remain available.')
        self.frozen.toggled.connect(lambda checked: self.action_requested.emit("state_freeze", {"frozen": checked}))
        state_head.addWidget(self.frozen)
        state_head.addStretch()
        content.addLayout(state_head)
        self.state_sliders = {}
        for key, title, minimum, default in (("energy", "Energy", 0, 65), ("engagement", "Engagement", 0, 60),
                                              ("arousal", "Animation intensity", 0, 35), ("valence", "Mood tone", -100, 20),
                                              ("curiosity", "Curiosity", 0, 60), ("confidence", "Expressive confidence", 0, 55),
                                              ("frustration", "Frustration", 0, 10), ("affinity", "Affinity", 0, 50),
                                              ("patience", "Patience", 0, 70)):
            row = QHBoxLayout()
            row.addWidget(QLabel(title))
            slider = QSlider(Qt.Orientation.Horizontal)
            slider.setRange(minimum, 100)
            slider.setValue(default)
            slider.setAccessibleName(title)
            descriptions = {
                'energy': 'Low to high expressive energy.',
                'engagement': 'Low to high conversational engagement.',
                'arousal': 'Calm to animated presentation intensity.',
                'valence': 'Negative to positive mood tone; zero is neutral.',
                'curiosity': 'Low to high expressed curiosity.',
                'confidence': 'Reserved to confident expression; this is not factual certainty.',
                'frustration': 'Low to high simulated frustration.',
                'affinity': 'Low to high interpersonal warmth.',
                'patience': 'Low to high expressed patience.',
            }
            slider.setToolTip(descriptions[key] + ' Select Apply state to save. This is simulated character state, not a reasoning-model accuracy setting.')
            row.addWidget(slider, 1)
            value = QLabel(str(default))
            value.setMinimumWidth(35)
            slider.valueChanged.connect(lambda number, field=value: field.setText(str(number)))
            row.addWidget(value)
            self.state_sliders[key] = slider
            content.addLayout(row)
        state_actions = QHBoxLayout()
        self.apply_state = self._button("Apply state", "state_values", self._state_values)
        self.reset_state = self._button("Reset state", "state_reset")
        state_actions.addWidget(self.apply_state)
        state_actions.addWidget(self.reset_state)
        state_actions.addStretch()
        content.addLayout(state_actions)
        self.state_note = QLabel("")
        self.state_note.setWordWrap(True)
        self.state_note.setTextFormat(Qt.TextFormat.PlainText)
        content.addWidget(self.state_note)

        content = self._card('Memory instruction and context', advanced=True)
        content.addWidget(QLabel('Full memory instruction'))
        self.instruction = QTextEdit()
        self.instruction.setAcceptRichText(False)
        self.instruction.setPlainText(defaults.get("memory_instruction", ""))
        self.instruction.setMinimumHeight(150)
        self.instruction.setMaximumHeight(230)
        self.instruction.setToolTip("Exact instruction appended with local context when enabled. Your main initialization prompt remains unchanged.")
        content.addWidget(self.instruction)
        context_header = QHBoxLayout()
        context_header.addWidget(QLabel("Composed context · next reply"), 1)
        self.preview_context = self._button("Refresh preview", "preview_context")
        context_header.addWidget(self.preview_context)
        content.addLayout(context_header)
        self.context_preview = QTextEdit()
        self.context_preview.setReadOnly(True)
        self.context_preview.setToolTip('Exact composed messages, including relevant app-managed architecture cards and their source citations when retrieved.')
        self.context_preview.setMinimumHeight(180)
        self.context_preview.setMaximumHeight(320)
        content.addWidget(self.context_preview)
        # Keep destructive operations last, away from everyday browsing controls.
        cleanup_card = cleanup.parentWidget()
        self.sections.advanced.removeWidget(cleanup_card)
        self.sections.advanced.addWidget(cleanup_card)
        for widget in self.findChildren(QWidget):
            if widget.toolTip():
                widget.setToolTipDuration(15000)
        self.set_busy(False)

    def _show_timing(self):
        from .performance_ui import PerformancePanel
        dialog = self.findChild(QDialog, 'activityTiming')
        if dialog is None:
            dialog = QDialog(self)
            dialog.setObjectName('activityTiming')
            dialog.setWindowTitle('Pandora Station · Timing')
            dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
            panel = PerformancePanel(dialog)
            panel.view.setCurrentIndex(panel.view.findData('events'))
            QVBoxLayout(dialog).addWidget(panel)
            bounds = self.screen().availableGeometry()
            dialog.resize(min(980, int(bounds.width() * .92)), min(600, int(bounds.height() * .85)))
        dialog.showNormal()
        dialog.raise_()
        dialog.activateWindow()

    def _open_activity(self, advanced):
        if self._external_settings:
            self.settings_requested.emit('activity', advanced)
        else:
            self.sections.reveal(self.reflection.policy if advanced else self.reflection.overview)

    def _toggle_recovery_options(self, expanded):
        self.recovery_options.setVisible(expanded)
        self.recovery_toggle.setText(('▾' if expanded else '▸') + ' More recovery options')

    def _card(self, title, *, advanced=False):
        card = QFrame()
        card.setObjectName('card')
        content = QVBoxLayout(card)
        content.setContentsMargins(18, 16, 18, 16)
        content.setSpacing(10)
        label = QLabel(title)
        label.setObjectName('section')
        content.addWidget(label)
        self.sections.add_card(card, advanced=advanced)
        return content

    def _wipe_project_dialog(self):
        from .project_cleanup_ui import ProjectCleanupDialog
        dialog = ProjectCleanupDialog(self.window())
        if dialog.exec() == dialog.DialogCode.Accepted:
            self.action_requested.emit('purge_projects', {
                'options': dialog.options(), 'confirmation': dialog.confirmation.text()})

    def _button(self, text, action, values=None):
        button = QPushButton(text)
        tips = {
            'view_session': 'Show the selected conversation in the records below.',
            'resume_session': 'Make the selected saved conversation the current chat.',
            'new_session': 'Start a new conversation while retaining saved conversations and knowledge.',
            'search': 'Find matching saved notes and conversation records.',
            'list_notes': 'List saved notes for reading, editing or deletion.',
            'list_knowledge': 'Browse saved knowledge and its recorded sources.',
            'list_knowledge_types': 'Inspect the types used to organize the agent’s knowledge graph.',
            'add_note': 'Save the current title and text as a new local note.',
            'update_note': 'Update the selected note with the current title and text.',
            'delete_record': 'Delete the selected saved record. Inspect its source and text before proceeding.',
            'forget_session': 'Remove the selected conversation from saved memory.',
            'forget_all': 'Remove saved conversations. Use the separate note controls to manage notes.',
            'clear_notes': 'Remove saved notes from local memory.',
            'state_values': 'Save the selected mood and state slider values.',
            'state_reset': 'Restore the simulated character-state defaults.',
            'preview_context': 'Refresh the composed memory context preview without asking the model for a reply.',
        }
        if action in tips:
            button.setToolTip(tips[action])
        button.clicked.connect(lambda: self.action_requested.emit(action, values() if values else {}))
        return button

    def _note_values(self):
        return {"title": self.note_title.text(), "content": self.note_content.toPlainText()}

    def _selected_values(self):
        row = self.records.currentRow()
        selected = self._records[row] if 0 <= row < len(self._records) else {}
        return {**self._note_values(), "id": selected.get("id"), "kind": selected.get("kind")}

    def _state_values(self):
        return {"mood": self.mood.currentData(), **{key: slider.value() / 100 for key, slider in self.state_sliders.items()}}

    def settings(self):
        return {"memory_history_enabled": self.history_enabled.isChecked(),
                "memory_context_enabled": self.context_enabled.isChecked(),
                "memory_buffer_pool_mib": self.buffer_pool_mib.value(),
                "memory_ram_checkpoint_seconds": self.checkpoint_seconds.value(),
                "memory_instruction": self.instruction.toPlainText(), **self.reflection.settings()}

    def apply_settings(self, settings):
        self.reflection.apply_settings(settings)
        for key, field in (('memory_buffer_pool_mib', self.buffer_pool_mib),
                           ('memory_ram_checkpoint_seconds', self.checkpoint_seconds)):
            if key in settings:
                field.setValue(int(settings[key]))
        for key, control in (("memory_history_enabled", self.history_enabled), ("memory_context_enabled", self.context_enabled)):
            if key in settings:
                control.setChecked(bool(settings[key]))
        if "memory_instruction" in settings:
            self.instruction.setPlainText(str(settings["memory_instruction"]))
        self._apply_imported_memory_settings(settings)

    def _apply_imported_memory_settings(self, settings):
        if 'memory_ram_enabled' in settings:
            self._saved_memory_ram = bool(settings['memory_ram_enabled'])
        if 'imported_memory_preferences' in settings:
            self._imported_memory_preferences = settings['imported_memory_preferences']
        source = self._imported_memory_preferences
        imported = isinstance(source, dict)
        self.imported_memory_note.setVisible(imported)
        self.imported_memory_review.setVisible(imported)
        if not imported:
            return
        source_mode = source.get('memory_ram_enabled')
        mode = 'RAM' if source_mode is True else 'disk' if source_mode is False else 'unspecified'
        pool = source.get('memory_buffer_pool_mib')
        budget = f'{pool:,} MiB cache' if type(pool) is int and 64 <= pool <= 65536 else 'unspecified cache'
        self.imported_memory_note.setText(f'Source preference: {mode}, {budget}. Imports start in disk mode for review on this machine.')
        running_ram = self._active_memory_ram if self._active_memory_ram is not None else self._saved_memory_ram
        self.imported_memory_review.setEnabled(not running_ram)
        self.imported_memory_review.setToolTip(
            'RAM mode is already active. Adjust its cache above; returning to disk requires a separate conversion.' if running_ram else
            'Keep disk memory or explicitly enable RAM for the next launch. Only memory settings change; source preferences stay recorded.')

    def _review_imported_memory(self):
        if not self.imported_memory_review.isEnabled():
            return
        dialog = ImportedMemoryDialog(ram_enabled=self._saved_memory_ram,
            buffer_pool_mib=self.buffer_pool_mib.value(), parent=self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self.imported_memory_requested.emit(dialog.values())

    def set_persistence_status(self, status):
        if status.get('mode') in ('ram', 'disk'):
            self._active_memory_ram = status['mode'] == 'ram'
            self._apply_imported_memory_settings({})
        mode = 'RAM memory' if status.get('mode') == 'ram' else 'Disk memory'
        if status.get('error'):
            summary = 'Save failed: ' + str(status['error'])
        elif not status.get('open'):
            summary = 'waiting to open'
        elif status.get('dirty'):
            summary = 'changes awaiting checkpoint'
        else:
            summary = 'saved'
        saved = status.get('checkpoint_at')
        if saved:
            from datetime import datetime
            try:
                saved = datetime.fromtimestamp(float(saved)).strftime('%H:%M:%S')
            except (TypeError, ValueError, OverflowError, OSError):
                saved = str(saved)
            summary += ' · last save ' + saved
        if status.get('used_previous_checkpoint'):
            summary += ' · recovered previous valid checkpoint'
        self.persistence_status.setText(mode + ' · ' + summary)

    def set_sessions(self, rows, active_session):
        selected = self.sessions.currentData() or active_session
        blocker = QSignalBlocker(self.sessions)
        self.sessions.clear()
        for row in rows:
            suffix = " · current" if row["id"] == active_session else ""
            recorded = str(row.get("created_at") or "")[:19].replace("T", " ")
            title = row.get("title") or "Conversation"
            self.sessions.addItem(title + (" · " + recorded if recorded else "") + suffix, row["id"])
        index = self.sessions.findData(selected)
        self.sessions.setCurrentIndex(index if index >= 0 else self.sessions.findData(active_session))
        del blocker

    def set_speakers(self, rows, selected_id=None):
        self.speakers.set_speakers(rows, selected_id)

    def set_records(self, records):
        self._records = [dict(row) for row in records]
        self.records.setRowCount(len(records))
        for index, row in enumerate(records):
            kind = row.get("role") if row.get("kind") == "message" else {
                "knowledge_claim": "Graph claim", "knowledge_type": "Graph type"}.get(row.get("kind"), "Saved note")
            if row.get('kind') == 'message' and row.get('role') == 'user':
                speaker = row.get('speaker_label') or row.get('label')
                if speaker: kind = 'user · ' + str(speaker)
            excerpt = row.get("title") or str(row.get("content", "")).replace("\n", " ")[:180]
            for column, value in enumerate((kind, excerpt, (row.get("created_at") or row.get("timestamp") or "")[:19])):
                self.records.setItem(index, column, QTableWidgetItem(str(value or "")))
        self.records.clearSelection()
        self.records.setCurrentCell(-1, -1)
        self._selection_changed()

    def _selection_changed(self):
        row = self.records.currentRow()
        selected = self._records[row] if 0 <= row < len(self._records) else None
        if selected:
            self.note_title.setText(str(selected.get("title", "")))
            self.note_content.setPlainText(str(selected.get("content", "")))
            self.provenance.setText(str(selected.get("provenance") or selected.get("assertion_kind")
                                        or selected.get("source") or selected.get("role") or "Local record"))
        self.update_note.setEnabled(not self._busy and bool(selected and selected.get("kind") == "note"))
        self.delete_record.setEnabled(not self._busy and bool(selected and selected.get("id") and selected.get("kind") in {"note", "message"}))

    def set_character_state(self, snapshot):
        self._state = dict(snapshot)
        for key, slider in self.state_sliders.items():
            if isinstance(snapshot.get(key), (float, int)):
                slider.setValue(round(snapshot[key] * 100))
        blocker = QSignalBlocker(self.frozen)
        self.frozen.setChecked(bool(snapshot.get("frozen")))
        del blocker
        index = self.mood.findData(snapshot.get("mood"))
        if index >= 0:
            self.mood.setCurrentIndex(index)
        self.state_note.setText("Simulated style only · last event: " + str(snapshot.get("last_event", "initial")))

    def set_busy(self, busy):
        self._busy = bool(busy)
        self.speakers.set_busy(busy)
        for control in (self.resume_session, self.new_session, self.add_note, self.forget_session,
                        self.forget_all, self.clear_notes, self.apply_state, self.reset_state, self.frozen,
                        self.restore_behavior, self.reset_memories):
            control.setEnabled(not busy)
        self._selection_changed()
