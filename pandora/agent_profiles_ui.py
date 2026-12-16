"""Private agent management; no inference or live graph reads."""
from pathlib import Path
from threading import Thread
import argparse
from html import escape
import os
import sys
from PyQt6.QtCore import Qt, QTimer, pyqtSignal
from PyQt6.QtWidgets import (QApplication, QDialog, QVBoxLayout, QHBoxLayout,
    QLabel, QListWidget, QListWidgetItem, QPushButton, QTextBrowser,
    QFileDialog, QInputDialog, QMessageBox, QSplitter, QProgressBar, QWidget)
from .agent_profiles import ProfileStore
from .profile_restore_ui import RestoreChecklist


class AgentProfilesDialog(QDialog):
    completed = pyqtSignal(object, str)
    progressed = pyqtSignal(str)

    def __init__(self, parent=None, *, store=None, current_id=None, after_close=None):
        super().__init__(parent)
        self.store = store or ProfileStore()
        self.current_id, self.after_close = current_id, after_close
        self.busy, self.result_handler = False, None
        self.setWindowTitle('Manage agents')
        self.resize(820, 500); self.setMinimumSize(620, 420)
        layout = QVBoxLayout(self); layout.setContentsMargins(20, 20, 20, 16); layout.setSpacing(14)
        toolbar = QHBoxLayout()
        heading = QLabel('Agents'); heading.setObjectName('title')
        heading.setToolTip('Each agent keeps its own identity, memory and projects. Models are shared.')
        toolbar.addWidget(heading); toolbar.addStretch()
        for text, callback, tip in (
            ('New agent', self.create, 'Create a clean profile. Your existing agent is not moved or cleared.'),
            ('Import…', self.import_backup, 'Verify a private backup and restore it as a separate agent. Existing agents stay unchanged.'),
        ):
            toolbar.addWidget(self.button(text, callback, tip))
        layout.addLayout(toolbar)
        split = QSplitter(Qt.Orientation.Horizontal); split.setChildrenCollapsible(False)
        self.profiles = QListWidget(); self.profiles.setAccessibleName('Agent profiles')
        self.profiles.setMinimumWidth(190)
        self.profiles.setSpacing(3)
        self.profiles.setStyleSheet('QListWidget::item { padding: 13px 9px; border-radius: 6px; }')
        panel = QWidget(); panel_layout = QVBoxLayout(panel)
        panel_layout.setContentsMargins(16, 0, 0, 0); panel_layout.setSpacing(12)
        self.details = QTextBrowser(); self.details.setReadOnly(True)
        self.details.setOpenExternalLinks(False); self.details.setOpenLinks(False)
        self.details.setAccessibleName('Selected agent details')
        self.details.setStyleSheet('QTextBrowser { background: transparent; border: none; padding: 4px; }')
        panel_layout.addWidget(self.details, 1)
        self.restore_checklist = RestoreChecklist()
        self.restore_checklist.hide()
        panel_layout.addWidget(self.restore_checklist)
        actions = QHBoxLayout()
        self.rename_button = self.button('Rename', self.rename, 'Rename this profile. Its conversational name stays in Persona Lab.')
        self.rename_button.setObjectName('quiet'); actions.addWidget(self.rename_button)
        actions.addWidget(self.button('Export…', self.export_backup,
            'Back up this agent’s identity, memory, projects and sandbox work. Models and managed credentials are excluded; project files can still contain secrets. A running agent must save and close first.'))
        actions.addStretch(); panel_layout.addLayout(actions)
        split.addWidget(self.profiles); split.addWidget(panel); split.setSizes([270, 490])
        split.setStretchFactor(0, 0); split.setStretchFactor(1, 1)
        layout.addWidget(split, 1)
        self.privacy_notice = QLabel('Backups contain private data and are not encrypted.')
        self.privacy_notice.setObjectName('muted'); self.privacy_notice.setWordWrap(True)
        self.privacy_notice.setToolTip('For selected capabilities, use Kanban → Share → Export Harness. Review selected content before sharing; project files are not scrubbed for secrets.')
        layout.addWidget(self.privacy_notice)
        self.status = QLabel(''); self.status.setObjectName('status')
        self.status.setWordWrap(True); self.status.setMinimumHeight(18); layout.addWidget(self.status)
        self.progress = QProgressBar(); self.progress.setRange(0, 0); self.progress.hide(); layout.addWidget(self.progress)
        footer = QHBoxLayout()
        footer.addWidget(self.button('Done', self.reject, 'Close this manager without stopping work.'))
        footer.addStretch()
        self.sandbox_button = self.button('Set up sandbox…', self.setup_sandbox,
            'Install a separate sandbox for this profile and restore its verified workspace files. No AI models are downloaded.')
        footer.addWidget(self.sandbox_button)
        self.select_button = self.button('Use next launch', self.select,
            'Open this agent the next time Pandora starts. The running agent continues unchanged.')
        self.select_button.setObjectName('primary'); footer.addWidget(self.select_button)
        layout.addLayout(footer)
        self.profiles.currentItemChanged.connect(self.inspect)
        self.completed.connect(self.done_work, Qt.ConnectionType.QueuedConnection)
        self.progressed.connect(self.status.setText, Qt.ConnectionType.QueuedConnection)
        self.refresh()

    @staticmethod
    def button(text, callback, tip):
        button = QPushButton(text); button.setToolTip(tip); button.setToolTipDuration(18000)
        button.setAutoDefault(False)
        button.clicked.connect(callback); return button

    def selected(self):
        item = self.profiles.currentItem()
        return item.data(Qt.ItemDataRole.UserRole) if item else None

    def refresh(self, preferred=None):
        selected_id = self.store.selected_id()
        previous = preferred or (self.selected() or {}).get('id') or self.current_id or selected_id
        self.profiles.clear()
        for profile in self.store.list_profiles():
            tags = []
            if profile['id'] == self.current_id: tags.append('Running')
            if profile['id'] == selected_id: tags.append('Next launch')
            item = QListWidgetItem(profile['name'] + ('\n' + ' · '.join(tags) if tags else ''))
            item.setToolTip(profile['name'] + '\n' + profile['data_root'])
            item.setData(Qt.ItemDataRole.UserRole, profile); self.profiles.addItem(item)
            if profile['id'] == previous: self.profiles.setCurrentItem(item)
        if self.profiles.currentRow() < 0: self.profiles.setCurrentRow(0)

    def inspect(self, *_):
        p = self.selected()
        if not p:
            self.details.clear(); self.restore_checklist.hide()
            self.select_button.setEnabled(False); self.sandbox_button.setEnabled(False)
            self.rename_button.setEnabled(False)
            return
        self.rename_button.setEnabled(not self.busy and not p.get('legacy'))
        self.sandbox_button.setEnabled(not self.busy and not p.get('legacy')
            and p['id'] != self.current_id and p.get('sandbox_state') != 'ready')
        state = p.get('sandbox_state', 'not_configured')
        imported = bool(p.get('imported_application_version') is not None or
                        (not p.get('legacy') and (Path(p['data_root']).parent / 'restore_manifest.json').is_file()))
        pending_restore = imported and state in {'restore_pending', 'setup_incomplete'}
        self.select_button.setEnabled(not self.busy and not pending_restore)
        self.select_button.setToolTip('Finish Set up sandbox before selecting this imported profile.' if pending_restore else
            'Open this agent the next time Pandora starts. The running agent continues unchanged.')
        self.restore_checklist.setVisible(imported)
        if imported:
            self.restore_checklist.set_state(imported=True, sandbox_state=state,
                current=p['id'] == self.current_id, review_confirmed=not p.get('restore_review_required', True))
        sandbox_state = {'not_configured': 'No sandbox', 'restore_pending': 'Sandbox restore pending',
                         'setup_incomplete': 'Sandbox setup incomplete', 'ready': 'Sandbox ready',
                         'existing': 'Existing sandbox'}.get(state, 'Sandbox needs review')
        guidance = ''
        if p['id'] == self.current_id and state in {'not_configured', 'restore_pending', 'setup_incomplete'}:
            guidance = 'This profile is in use. Set up its sandbox from the launcher after closing Pandora.'
        elif pending_restore:
            guidance = 'Next: Set up sandbox, then Use next launch.'
        elif not p.get('legacy') and state != 'ready':
            guidance = 'Set up sandbox before Use next launch if you need code or file tools.'
        elif p.get('restore_review_required'):
            guidance = 'Next: Use next launch, then open Settings → Activity to review and resume.'
        self.details.setHtml(
            '<h2 style="font-size:22px; font-weight:600; margin-bottom:10px;">' + escape(p['name']) + '</h2>'
            + ('' if imported else '<p style="color:#A7B5F8;">' + escape(sandbox_state) + '</p>')
            + ('<p style="line-height:140%;">' + escape(guidance) + '</p>' if guidance else '')
            + ('' if imported else '<p style="color:#929FB5; font-size:11px; margin-top:24px;">'
               + escape(p['data_root']).replace('\\', '\\<wbr>').replace('/', '/<wbr>') + '</p>'))
        self.details.setToolTip('Profile files: ' + p['data_root'])

    def create(self):
        name, ok = QInputDialog.getText(self, 'New agent', 'Profile name:')
        if ok:
            try: self.refresh(self.store.create(name)['id']); self.status.setText('Clean profile created. Choose Use next launch when ready.')
            except Exception as exc: self.error(exc)

    def rename(self):
        p = self.selected()
        if not p: return
        name, ok = QInputDialog.getText(self, 'Rename profile', 'Profile name:', text=p['name'])
        if ok:
            try: self.store.rename(p['id'], name); self.refresh(p['id'])
            except Exception as exc: self.error(exc)

    def select(self):
        p = self.selected()
        if p:
            try:
                # Re-read metadata so a stale selection cannot bypass pending restore.
                fresh = self.store.get(p['id'])
                if fresh.get('sandbox_state') in {'restore_pending', 'setup_incomplete'} and (
                        fresh.get('imported_application_version') is not None or
                        (not fresh.get('legacy') and (Path(fresh['data_root']).parent / 'restore_manifest.json').is_file())):
                    self.refresh(p['id'])
                    self.status.setText('Finish Set up sandbox before Use next launch. No profile selection changed.')
                    return
                self.store.select_next(p['id']); self.refresh(p['id'])
                override = os.environ.get('PANDORA_AGENT_PROFILE')
                self.status.setText((p['name'] + ' is selected. Remove PANDORA_AGENT_PROFILE from your launcher to use this selection.'
                    if override and override != p['id'] else p['name'] + ' will open next launch. Current work is unchanged.'))
            except Exception as exc: self.error(exc)

    def setup_sandbox(self):
        profile = self.selected()
        if not profile or profile['id'] == self.current_id or profile.get('legacy'):
            self.error('Set up an inactive profile; the existing agent sandbox stays unchanged.'); return
        size, ok = QInputDialog.getInt(self, 'Sandbox disk',
            'Workspace file capacity in GiB (32 recommended):\nVM system files use additional space.', 32, 16, 372)
        if not ok: return
        answer = QMessageBox.question(self, 'Install separate sandbox',
            f'Create a separate sandbox for {profile["name"]} with {size} GiB for workspace files?\n\n'
            'VM system files and software use additional disk space. '
            'This may download and install sandbox software and require system permission. '
            'AI model weights are not downloaded. Saved workspace files are restored only into the new sandbox.',
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel, QMessageBox.StandardButton.Cancel)
        if answer != QMessageBox.StandardButton.Yes: return
        def task():
            from .profile_workspace import prepare_profile_workspace
            return prepare_profile_workspace(self.store, profile['id'], disk_gib=size,
                approve_software=True, progress=self.report_progress)
        def done(_):
            self.refresh(profile['id'])
            self.status.setText('Separate sandbox verified. Select Use next launch when ready.')
        self.work(task, done)

    def export_backup(self):
        p = self.selected()
        if not p: return
        path, _ = QFileDialog.getSaveFileName(self, 'Export private backup', 'Agent-backup.pandora-agent', 'Private agent backup (*.pandora-agent)')
        if not path: return
        if not path.lower().endswith('.pandora-agent'): path += '.pandora-agent'
        if p['id'] == self.current_id:
            if self.after_close is None: self.error('Close this agent before exporting.'); return
            answer = QMessageBox.question(self, 'Save and export',
                'Pandora will stop work, save memory and close before exporting. A backup window opens afterward. Continue?',
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel, QMessageBox.StandardButton.Cancel)
            if answer != QMessageBox.StandardButton.Yes: return
            self.accept(); self.after_close(p['id'], path); return
        self.start_export(p['id'], path)

    def start_export(self, identifier, destination):
        def task():
            from .agent_archive import export_archive
            from .workspace_snapshot import snapshot_workspace
            config = Path(self.store.get(identifier)['data_root']) / 'local_vm/config.json'
            factory = (lambda: snapshot_workspace(config, progress=self.report_progress)) if config.exists() else None
            return export_archive(self.store, identifier, destination, sandbox_snapshot=factory,
                                  progress=self.report_progress)
        self.work(task, lambda _: self.status.setText('Backup verified and saved: ' + str(destination)))

    def import_backup(self):
        path, _ = QFileDialog.getOpenFileName(self, 'Import private backup', '', 'Private agent backup (*.pandora-agent)')
        if not path: return
        name, ok = QInputDialog.getText(self, 'Import as new agent', 'New profile name:')
        if not ok: return
        def task():
            from .agent_archive import import_archive
            return import_archive(self.store, path, name, progress=self.report_progress)
        def done(p):
            self.refresh(p['id'])
            self.status.setText('Archive imported. Follow the restore checklist; saved work remains paused.')
        self.work(task, done)

    def work(self, task, callback):
        if self.busy: return
        self.busy = True; self.result_handler = callback
        for b in self.findChildren(QPushButton): b.setEnabled(False)
        self.profiles.setEnabled(False); self.progress.show(); self.status.setText('Preparing…')
        def run():
            try: result, error = task(), ''
            except Exception as exc: result, error = None, str(exc)
            try: self.completed.emit(result, error)
            except RuntimeError: pass  # App teardown may retire the view first.
        Thread(target=run, name='Pandora private backup', daemon=False).start()

    def report_progress(self, *values):
        try: self.progressed.emit(str(values[-1]))
        except RuntimeError: pass  # Finish atomic work even if Qt is shutting down.

    def done_work(self, result, error):
        self.busy = False; self.progress.hide()
        for b in self.findChildren(QPushButton): b.setEnabled(True)
        self.profiles.setEnabled(True); self.inspect()
        if error: self.error(error)
        elif self.result_handler: self.result_handler(result)
        self.result_handler = None

    def error(self, error):
        self.status.setText(str(error)); QMessageBox.warning(self, 'Agent profiles', str(error))

    def reject(self):
        if not self.busy: super().reject()

    def closeEvent(self, event):
        if self.busy: event.ignore()
        else: super().closeEvent(event)


def main():
    parser = argparse.ArgumentParser(description='Pandora Station agent manager')
    parser.add_argument('--export', dest='profile_id'); parser.add_argument('--destination')
    args = parser.parse_args()
    if bool(args.profile_id) != bool(args.destination): parser.error('--export and --destination go together')
    app = QApplication(sys.argv)
    from .ui_theme import apply_theme
    apply_theme(app)
    dialog = AgentProfilesDialog(); dialog.show()
    if args.profile_id: QTimer.singleShot(0, lambda: dialog.start_export(args.profile_id, args.destination))
    return app.exec()


if __name__ == '__main__':
    raise SystemExit(main())
