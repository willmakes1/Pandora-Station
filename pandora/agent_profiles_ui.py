"""Private agent management; no inference or live graph reads."""
from pathlib import Path
from threading import Thread
import argparse
import os
import sys
from PyQt6.QtCore import Qt, QTimer, pyqtSignal
from PyQt6.QtWidgets import (QApplication, QDialog, QVBoxLayout, QHBoxLayout,
    QLabel, QListWidget, QListWidgetItem, QPushButton, QPlainTextEdit,
    QFileDialog, QInputDialog, QMessageBox, QSplitter, QProgressBar)
from .agent_profiles import ProfileStore


class AgentProfilesDialog(QDialog):
    completed = pyqtSignal(object, str)
    progressed = pyqtSignal(str)

    def __init__(self, parent=None, *, store=None, current_id=None, after_close=None):
        super().__init__(parent)
        self.store = store or ProfileStore()
        self.current_id, self.after_close = current_id, after_close
        self.busy, self.result_handler = False, None
        self.setWindowTitle('Agent profiles')
        self.resize(880, 620); self.setMinimumSize(560, 400)
        layout = QVBoxLayout(self)
        heading = QLabel('One application. Separate agents.'); heading.setObjectName('section')
        layout.addWidget(heading)
        intro = QLabel('Keep identity, memory and projects together. Models stay in the shared cache.')
        intro.setWordWrap(True); intro.setObjectName('muted'); layout.addWidget(intro)
        toolbar = QHBoxLayout()
        for text, callback, tip in (
            ('New agent', self.create, 'Create a clean profile. Your existing agent is not moved or cleared.'),
            ('Import backup…', self.import_backup, 'Verify a private archive and restore a new, inactive profile. Never overwrite an existing agent.'),
            ('Export backup…', self.export_backup, 'Save private memories, projects and sandbox work. Active agents close and save first. Models and credentials are excluded.'),
        ):
            toolbar.addWidget(self.button(text, callback, tip))
        toolbar.addStretch(); layout.addLayout(toolbar)
        split = QSplitter(Qt.Orientation.Horizontal); split.setChildrenCollapsible(False)
        self.profiles = QListWidget(); self.profiles.setAccessibleName('Agent profiles')
        self.profiles.setSpacing(3)
        self.profiles.setStyleSheet('QListWidget::item { padding: 10px 9px; border-radius: 6px; }')
        self.details = QPlainTextEdit(); self.details.setReadOnly(True)
        split.addWidget(self.profiles); split.addWidget(self.details); split.setSizes([290, 520])
        layout.addWidget(split, 1)
        self.status = QLabel('Private backups contain personal data and are not encrypted. Use Kanban → Harness export to share capabilities.')
        self.status.setWordWrap(True); layout.addWidget(self.status)
        self.progress = QProgressBar(); self.progress.setRange(0, 0); self.progress.hide(); layout.addWidget(self.progress)
        footer = QHBoxLayout()
        self.rename_button = self.button('Rename', self.rename, 'Rename the profile label; the conversational name stays in Persona Lab.')
        footer.addWidget(self.rename_button); footer.addStretch()
        self.sandbox_button = self.button('Set up sandbox…', self.setup_sandbox,
            'Install a separate sandbox for this profile and restore its verified workspace files. No AI models are downloaded.')
        footer.addWidget(self.sandbox_button)
        footer.addWidget(self.button('Use next launch', self.select, 'Changes next launch only. Current work keeps its original profile.'))
        footer.addWidget(self.button('Close', self.reject, 'Close this manager without stopping work.'))
        layout.addLayout(footer)
        self.profiles.currentItemChanged.connect(self.inspect)
        self.completed.connect(self.done_work, Qt.ConnectionType.QueuedConnection)
        self.progressed.connect(self.status.setText, Qt.ConnectionType.QueuedConnection)
        self.refresh()

    @staticmethod
    def button(text, callback, tip):
        button = QPushButton(text); button.setToolTip(tip); button.setToolTipDuration(18000)
        button.clicked.connect(callback); return button

    def selected(self):
        item = self.profiles.currentItem()
        return item.data(Qt.ItemDataRole.UserRole) if item else None

    def refresh(self, preferred=None):
        previous = preferred or (self.selected() or {}).get('id'); self.profiles.clear()
        for profile in self.store.list_profiles():
            tags = []
            if profile['id'] == self.current_id: tags.append('This session')
            if profile['id'] == self.store.selected_id(): tags.append('Next launch')
            item = QListWidgetItem(profile['name'] + ('\n' + ' · '.join(tags) if tags else ''))
            item.setData(Qt.ItemDataRole.UserRole, profile); self.profiles.addItem(item)
            if profile['id'] == previous: self.profiles.setCurrentItem(item)
        if self.profiles.currentRow() < 0: self.profiles.setCurrentRow(0)

    def inspect(self, *_):
        p = self.selected()
        if not p: self.details.clear(); return
        self.rename_button.setEnabled(not self.busy and not p.get('legacy'))
        self.sandbox_button.setEnabled(not self.busy and not p.get('legacy')
            and p['id'] != self.current_id and p.get('sandbox_state') != 'ready')
        sandbox_state = str(p.get('sandbox_state', 'not_configured')).replace('_', ' ')
        if p['id'] == self.current_id and p.get('sandbox_state') in {'not_configured', 'restore_pending', 'setup_incomplete'}:
            sandbox_state += ('\nThis profile is in use. Close Pandora, reopen its launcher and choose '
                'Manage agents → Set up sandbox. Other inactive profiles can be set up here.')
        elif not p.get('legacy') and p.get('sandbox_state') != 'ready':
            sandbox_state += '\nChoose Set up sandbox before Use next launch when this agent needs code or file tools.'
        self.details.setPlainText('\n\n'.join((p['name'], 'Storage\n' + p['data_root'],
            'Sandbox\n' + sandbox_state,
            'Includes\nIdentity, knowledge, projects, workflow progress and agent-created capabilities.',
            'Shared resources\nModels and installed runtimes are reused on this machine.',
            'On import\nReconnect accounts and configure the sandbox before resuming. Importing does not start saved tasks.')))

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
            self.refresh(p['id']); self.status.setText('Verified and restored. Review sandbox setup and reconnect accounts before use.')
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
