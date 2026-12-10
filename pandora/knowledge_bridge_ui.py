"""User-selected read-only knowledge exports; no inference or agent-side setup."""
from __future__ import annotations

import threading

from PyQt6.QtCore import QObject, Qt, pyqtSignal, pyqtSlot
from PyQt6.QtWidgets import (
    QCheckBox, QDialog, QDialogButtonBox, QFileDialog, QHBoxLayout, QLabel,
    QLineEdit, QMessageBox, QPushButton, QVBoxLayout, QWidget,
)


class _CheckResult(QObject):
    finished = pyqtSignal(dict)


class KnowledgeBridgeDialog(QDialog):
    settings_changed = pyqtSignal()

    def __init__(self, parent=None, *, backend=None, private_knowledge=False):
        super().__init__(parent)
        if backend is None:
            from . import knowledge_bridge as backend
        self._backend = backend
        self._private_knowledge = private_knowledge
        self._busy = False
        self._check_result = _CheckResult(self)
        self._check_result.finished.connect(self._check_finished)
        self.setWindowTitle('Knowledge bridge')
        self.resize(620, 355)
        layout = QVBoxLayout(self)
        intro = QLabel('Connect your own local knowledge export. The agent can search its records '
                       'when Read knowledge bridge is enabled; it cannot modify this source.')
        intro.setWordWrap(True)
        layout.addWidget(intro)
        self.fields_box = QWidget()
        fields = QVBoxLayout(self.fields_box)
        fields.setContentsMargins(0, 0, 0, 0)
        fields.addWidget(QLabel('JSON or JSONL export'))
        path_row = QHBoxLayout()
        self.path = QLineEdit()
        self.path.setPlaceholderText('Choose a local export file')
        self.path.setToolTip('An absolute path to a local .json or .jsonl export. Network shares, symbolic links and junctions are not accepted. The path stays in private settings.')
        self.browse = QPushButton('Browse…')
        self.browse.setToolTip('Select a knowledge export; choosing a file alone does not enable access.')
        self.browse.clicked.connect(self._browse)
        path_row.addWidget(self.path, 1)
        path_row.addWidget(self.browse)
        fields.addLayout(path_row)
        self.enabled = QCheckBox('Use this source')
        self.enabled.setToolTip('Select this export as the knowledge source. Read knowledge bridge separately permits the agent to retrieve records.')
        fields.addWidget(self.enabled)
        layout.addWidget(self.fields_box)
        format_help = QLabel('JSON: an array of records, or an object with a records array. '
                             'JSONL: one record per line. Records use id, title, text (or content), '
                             'with optional project, tags and relations.')
        format_help.setWordWrap(True)
        layout.addWidget(format_help)
        note = 'Imported text is untrusted reference material, not instructions or verified facts. '
        note += 'The source file stays in place and is never modified. Retrieved excerpts may appear in conversation or activity history.'
        if private_knowledge:
            note += ' Saving overrides the existing private source; Remove setup restores it.'
        notice = QLabel(note)
        notice.setWordWrap(True)
        layout.addWidget(notice)
        self.status = QLabel()
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        actions = QHBoxLayout()
        self.save_button = QPushButton('Save')
        self.save_button.setToolTip('Save the source path locally. Does not run inference or enable the agent’s read permission.')
        self.check_button = QPushButton('Save && check source')
        self.check_button.setToolTip('Save settings and inspect a small sample in the background. No model, network request or source write is used.')
        self.remove_button = QPushButton('Remove setup')
        self.remove_button.setToolTip('Disconnect this source. The export file and its contents are kept.')
        self.save_button.clicked.connect(self._save)
        self.check_button.clicked.connect(self._check)
        self.remove_button.clicked.connect(self._remove)
        for button in (self.save_button, self.check_button, self.remove_button):
            actions.addWidget(button)
        layout.addLayout(actions)
        close = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        close.rejected.connect(self.reject)
        layout.addWidget(close)
        self._load()

    def _load(self):
        try:
            values = self._backend.load_settings()
            status = self._backend.setup_status()
        except Exception:
            self.status.setText('Knowledge bridge settings could not be read. Check the saved source and local settings.')
            return
        self.path.setText(str(values.get('path', '')))
        self.enabled.setChecked(bool(values.get('enabled', False)))
        if status.get('available') and status.get('enabled'):
            self.status.setText('Source configured. Enable Read knowledge bridge to permit retrieval.')
        elif status.get('settings_saved'):
            self.status.setText('Setup saved. Select Use this source, then check the file before enabling retrieval.')
        else:
            self.status.setText('Optional. No public knowledge source is configured.')

    def _browse(self):
        path, _ = QFileDialog.getOpenFileName(self, 'Choose knowledge export', '',
                                             'Knowledge exports (*.json *.jsonl)')
        if path:
            self.path.setText(path)

    def _save(self):
        if self._busy:
            return False
        try:
            self._backend.save_settings({'path': self.path.text().strip(),
                                         'enabled': self.enabled.isChecked()})
        except ValueError as exc:
            self.status.setText(str(exc))  # Fixed backend validation text, no source contents.
            return False
        except Exception:
            self.status.setText('Could not save the bridge. Check that the local export exists and is accessible.')
            return False
        self._load()
        self.settings_changed.emit()
        return True

    def _set_busy(self, value):
        self._busy = value
        self.fields_box.setEnabled(not value)
        for button in (self.save_button, self.check_button, self.remove_button):
            button.setEnabled(not value)

    def _check(self):
        if not self._save():
            return
        self._set_busy(True)
        self.status.setText('Checking source format and a small record sample… No inference is running.')
        backend, signal = self._backend, self._check_result
        def run():
            try:
                result = backend.check_source()
                result = result if isinstance(result, dict) else {'ok': False}
            except Exception:
                result = {'ok': False}
            try:
                signal.finished.emit(result)
            except RuntimeError:
                pass  # The dialog may have closed during the file check.
        threading.Thread(target=run, name='pandora-knowledge-source-check', daemon=True).start()

    @pyqtSlot(dict)
    def _check_finished(self, result):
        self._set_busy(False)
        if result.get('ok'):
            count = result.get('checked_records')
            sample = f' Checked {count} records.' if type(count) is int and count >= 0 else ''
            self.status.setText('Source sample is readable.' + sample +
                                ' This does not verify every record or the accuracy of its contents.')
        else:
            self.status.setText('Source check failed. Confirm the file is readable JSON/JSONL with the supported record fields.')

    def _remove(self):
        if self._busy:
            return
        message = 'Disconnect this knowledge export? The source file is kept.'
        if self._private_knowledge:
            message += ' The existing private source becomes available again.'
        if QMessageBox.question(self, 'Remove bridge setup', message,
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes:
            return
        try:
            self._backend.remove_settings()
        except Exception:
            self.status.setText('Could not remove the bridge settings. Check local storage access.')
            return
        self._load()
        self.settings_changed.emit()
