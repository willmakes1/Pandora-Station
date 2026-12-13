"""Owner-only project housekeeping confirmation; no filesystem or graph access."""
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (QDialog, QVBoxLayout, QLabel, QCheckBox, QLineEdit,
                            QDialogButtonBox, QScrollArea, QWidget, QMessageBox,
                            QComboBox, QListWidget, QListWidgetItem)


class ProjectCleanupDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle('Clear Project Work')
        self.resize(590, 570)
        layout = QVBoxLayout(self)
        intro = QLabel('Remove project work and retire its old requests. Identity, skills and conversation history stay intact.')
        intro.setWordWrap(True)
        layout.addWidget(intro)
        self.mode = QComboBox()
        self.mode.addItem('All project work', 'all')
        self.mode.addItem('Selected research', 'research')
        self.mode.setToolTip('Select individual saved research workspaces for a targeted reset, or use the existing category cleanup for all projects.')
        layout.addWidget(self.mode)
        self.research_list = QListWidget()
        self.research_list.setMaximumHeight(145)
        self.research_list.setToolTip('Check every research workspace you want to remove. IDs distinguish duplicates. Unchecked workspaces are retained.')
        from .research_cleanup import research_choices
        for row in research_choices():
            item = QListWidgetItem(f"{row['id']} · {row['records']} records — {row['title']}")
            item.setData(Qt.ItemDataRole.UserRole, row['id'])
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Unchecked)
            self.research_list.addItem(item)
        self.research_list.itemChanged.connect(self._validate)
        layout.addWidget(self.research_list)
        self.research_note = QLabel('Deletes selected saved research and its graph records and tool receipts; archives linked agenda cards and retires their queued updates. Shared chats, logs, raw web cache and VM files remain. No other projects, skills or settings are removed.')
        self.research_note.setWordWrap(True)
        layout.addWidget(self.research_note)
        scroll = QScrollArea(); scroll.setWidgetResizable(True)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        body = QWidget(); choices = QVBoxLayout(body)
        self.scopes = {}
        for key, label, tip in (
            ('projects', 'Project histories, renders and agendas', 'Remove project histories with their saved renders, drafts, task checkpoints and project tracking.'),
            ('generated_images', 'Image-generator outputs', 'Remove generated image files and their queue records. Original supplied references stay.'),
            ('project_knowledge', 'Project-related knowledge', 'Remove identified project knowledge and work-repair records. Personal notes and identity stay.'),
            ('vm_files', 'Project files in the local VM', 'Delete identified project files in the local workspace. System tools, references and avatar sources stay. Unknown files are retained and reported.'),
            ('owned_temps', 'Pandora’s temporary work files', 'Remove only known Pandora work caches. Other Windows temporary files are never swept.'),
        ):
            checkbox = QCheckBox(label); checkbox.setChecked(True); checkbox.setToolTip(tip)
            checkbox.toggled.connect(self._validate)
            self.scopes[key] = checkbox; choices.addWidget(checkbox)
        self.keep_tools = QCheckBox('Keep agent-created tools and skills')
        self.keep_tools.setChecked(True)
        self.keep_tools.setToolTip('Keep agent-created skills and known reusable VM tools with their dependencies. Uncheck to include identified agent-created tools in deletion; built-in tools remain protected.')
        self.keep_tools.toggled.connect(self._validate)
        choices.addSpacing(12); choices.addWidget(self.keep_tools)
        protected = QLabel('Always kept: startup and first-run data, original/current initialization prompts, '
            'persona and sliders, identity, conversations and personal notes, models, built-in skills, '
            'avatar/rig, installed outfits and animations, supplied references, and specialist libraries with their retained sources and evidence.')
        protected.setWordWrap(True); protected.setTextFormat(Qt.TextFormat.PlainText)
        choices.addSpacing(12); choices.addWidget(protected)
        warning = QLabel('Selected files are permanently deleted. No new backup is created. '
            'Existing recovery backups, diagnostic logs and retained tool experiments stay. '
            'Work pauses before cleanup and stays paused afterward.')
        warning.setWordWrap(True); choices.addSpacing(12); choices.addWidget(warning)
        choices.addStretch(); scroll.setWidget(body); layout.addWidget(scroll, 1)
        layout.addWidget(QLabel('Type CONFIRM WIPE to continue:'))
        self.confirmation = QLineEdit(); self.confirmation.setPlaceholderText('CONFIRM WIPE')
        self.confirmation.setToolTip('Enter CONFIRM WIPE exactly to enable deletion of the selected categories. Review the protected items and permanent-deletion notice first.')
        self.confirmation.setClearButtonEnabled(True)
        self.confirmation.textChanged.connect(self._validate); layout.addWidget(self.confirmation)
        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        self.ok_button = self.buttons.button(QDialogButtonBox.StandardButton.Ok)
        self.ok_button.setToolTip('Permanently remove the selected project data. Work remains paused afterward; protected identity and initialization data are kept.')
        self.ok_button.setEnabled(False)
        self.buttons.accepted.connect(self.accept); self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)
        self.mode.currentIndexChanged.connect(self._mode_changed)
        self._mode_changed()
        for widget in self.findChildren(QWidget):
            if widget.toolTip():
                widget.setToolTipDuration(15000)

    def options(self):
        if self.mode.currentData() == 'research':
            return {'research_task_ids': [self.research_list.item(i).data(Qt.ItemDataRole.UserRole)
                    for i in range(self.research_list.count())
                    if self.research_list.item(i).checkState() == Qt.CheckState.Checked]}
        return {key: checkbox.isChecked() for key, checkbox in self.scopes.items()} | {
            'agent_skills': not self.keep_tools.isChecked(), 'conversations': False, 'learned_memories': False}

    def _mode_changed(self, *_):
        selected = self.mode.currentData() == 'research'
        self.research_list.setVisible(selected)
        self.research_note.setVisible(selected)
        for checkbox in [*self.scopes.values(), self.keep_tools]:
            checkbox.setEnabled(not selected)
        self._validate()

    def _validate(self, *_):
        if not hasattr(self, 'ok_button'):
            return
        self.ok_button.setEnabled(self.confirmation.text() == 'CONFIRM WIPE' and any(self.options().values()))

    def accept(self):
        if self.confirmation.text() == 'CONFIRM WIPE' and any(self.options().values()):
            super().accept()


def show_cleanup_result(parent, result, error=None):
    """Report partial outcomes and intentionally retained files, with drill-down."""
    import json
    host, vm = result.get('host', {}), result.get('vm', {})
    host_count = host.get('files', 0)
    vm_count = len(vm.get('removed', ()))
    rows = [f'Files removed: {host_count} on this PC; {vm_count} in the local VM.',
            f'Work records removed: {sum(host.get("graph_counts", {}).values())}.',
            'Initialization, persona, conversations and protected assets were kept.',
            'Idle work and microphone are paused.']
    retained = len(vm.get('retained', ())) + len(vm.get('skipped', ()))
    if retained:
        rows.append(f'{retained} VM entries were retained or skipped. See details for reasons.')
    if host.get('diagnostics'):
        rows.append('Some unclassified knowledge or reusable-tool experiments were retained; see details.')
    if error:
        rows.insert(0, 'Cleanup incomplete: ' + error)
    dialog = QMessageBox(parent)
    dialog.setWindowTitle('Project cleanup')
    dialog.setIcon(QMessageBox.Icon.Warning if error else QMessageBox.Icon.Information)
    dialog.setTextFormat(Qt.TextFormat.PlainText)
    dialog.setText('\n\n'.join(rows))
    dialog.setDetailedText(json.dumps(result, ensure_ascii=False, indent=2))
    dialog.setStandardButtons(QMessageBox.StandardButton.Ok)
    dialog.open()
    return dialog


