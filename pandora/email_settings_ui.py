"""Human-managed SMTP setup; passwords never enter agent settings or prompts."""
from __future__ import annotations

import threading

from PyQt6.QtCore import QObject, Qt, pyqtSignal, pyqtSlot
from PyQt6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFormLayout, QHBoxLayout,
    QLabel, QLineEdit, QMessageBox, QPushButton, QSpinBox, QVBoxLayout, QWidget,
)


class _ConnectionResult(QObject):
    finished = pyqtSignal(dict)


class EmailSettingsDialog(QDialog):
    settings_changed = pyqtSignal()

    def __init__(self, parent=None, *, backend=None, private_email=False):
        super().__init__(parent)
        if backend is None:
            from . import email_settings as backend
        self._backend = backend
        self._private_email = private_email
        self._busy = False
        self._connection_result = _ConnectionResult(self)
        self._connection_result.finished.connect(self._connection_finished)
        self.setWindowTitle('Email setup')
        self.resize(560, 570)
        layout = QVBoxLayout(self)
        introduction = QLabel('Configure one account and recipient for agent updates and attachments. '
                             'After saving, enable Email owner to permit automated sending.')
        introduction.setWordWrap(True)
        layout.addWidget(introduction)
        self.fields_box = QWidget()
        form = QFormLayout(self.fields_box)
        form.setContentsMargins(0, 0, 0, 0)
        self.host = QLineEdit()
        self.host.setPlaceholderText('SMTP server from your email provider')
        self.host.setToolTip('Use the SMTP hostname supplied by your provider. Credentials are sent only after a verified TLS connection.')
        self.port = QSpinBox()
        self.port.setRange(1, 65535)
        self.port.setValue(465)
        self.port.setToolTip('Common ports: 465 for TLS from connection start; 587 for STARTTLS. Follow your provider’s settings.')
        self.security = QComboBox()
        self.security.addItem('TLS (SSL) · usually port 465', 'ssl')
        self.security.addItem('STARTTLS · usually port 587', 'starttls')
        self.security.setToolTip('Encryption and certificate verification are required. Unencrypted SMTP is unavailable.')
        self.security.currentIndexChanged.connect(self._security_changed)
        self.username = QLineEdit()
        self.username.setPlaceholderText('Your SMTP sign-in name')
        self.username.setToolTip('The account used to authenticate to the SMTP server. Often your full email address.')
        self.sender = QLineEdit()
        self.sender.setPlaceholderText('Sender email address')
        self.sender.setToolTip('Use an address your provider permits this account to send from.')
        self.recipient = QLineEdit()
        self.recipient.setPlaceholderText('Your recipient email address')
        self.recipient.setToolTip('The only recipient the agent can email. The model cannot change it or add CC/BCC recipients.')
        self.password = QLineEdit()
        self.password.setEchoMode(QLineEdit.EchoMode.Password)
        self.password.setPlaceholderText('Provider app password')
        self.password.setToolTip('Stored in the operating system’s credential vault, outside memories and Harness exports. Use a provider app password where required. Leave blank to retain a saved password.')
        for label, field in (('SMTP server', self.host), ('Port', self.port),
                             ('Encryption', self.security), ('Username', self.username),
                             ('From', self.sender), ('To', self.recipient),
                             ('App password', self.password)):
            form.addRow(label, field)
        self.enabled = QCheckBox('Use this SMTP account')
        self.enabled.setToolTip('Select this account as the email transport. Email owner is a separate permission to send automated messages.')
        form.addRow('', self.enabled)
        layout.addWidget(self.fields_box)
        explanation = 'Password stays in the OS credential vault; connection details stay in local private settings. '
        if private_email:
            explanation += 'Saving SMTP settings replaces this installation’s private mail integration. Remove setup to return to it. '
        explanation += 'No message is sent by Save or Check connection.'
        notice = QLabel(explanation)
        notice.setWordWrap(True)
        layout.addWidget(notice)
        self.status = QLabel()
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        actions = QHBoxLayout()
        self.save_button = QPushButton('Save')
        self.save_button.setToolTip('Save this account and password locally. Does not enable Email owner or send a message.')
        self.check_button = QPushButton('Save && check connection')
        self.check_button.setToolTip('Save, connect with verified TLS, and check sign-in in the background. No email is sent.')
        self.remove_button = QPushButton('Remove setup')
        self.remove_button.setToolTip('Remove the saved SMTP settings and credential. Does not delete messages or agent memories.')
        self.save_button.clicked.connect(self._save)
        self.check_button.clicked.connect(self._check)
        self.remove_button.clicked.connect(self._remove)
        for button in (self.save_button, self.check_button, self.remove_button):
            actions.addWidget(button)
        layout.addLayout(actions)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self._load()

    def _security_changed(self):
        if self.port.value() in (465, 587):
            self.port.setValue(465 if self.security.currentData() == 'ssl' else 587)

    def _load(self):
        try:
            values = self._backend.load_settings()
            readiness = self._backend.setup_status()
        except Exception:
            self.status.setText('Email settings could not be read. Check local settings and credential-vault access.')
            return
        for key in ('host', 'username', 'sender', 'recipient'):
            getattr(self, key).setText(str(values.get(key, '')))
        self.security.setCurrentIndex(max(0, self.security.findData(values.get('security', 'ssl'))))
        self.port.setValue(int(values.get('port', 465)))
        self.enabled.setChecked(bool(values.get('enabled', False)))
        self.password.clear()
        stored = bool(readiness.get('password_stored'))
        self.password.setPlaceholderText('Saved password · leave blank to keep' if stored else 'Provider app password')
        if not readiness.get('credential_store_available', False):
            self.status.setText('The OS credential vault is unavailable. SMTP remains unavailable; no plaintext password fallback is used.')
        elif readiness.get('can_send'):
            self.status.setText('Account configured. Email owner controls automated sending; delivery has not been tested.')
        elif stored:
            self.status.setText('Account saved; SMTP is disabled until Use this SMTP account is selected.')
        else:
            self.status.setText('Email is optional. Enter your provider’s settings to configure it.')

    def _values(self):
        return {'host': self.host.text().strip(), 'port': self.port.value(),
                'security': self.security.currentData(), 'username': self.username.text().strip(),
                'sender': self.sender.text().strip(), 'recipient': self.recipient.text().strip(),
                'enabled': self.enabled.isChecked()}

    def _save(self):
        if self._busy:
            return False
        try:
            self._backend.save_settings(self._values(), password=self.password.text() or None)
        except ValueError as exc:
            # Backend validation messages are fixed explanations, never submitted values.
            self.status.setText(str(exc))
            return False
        except Exception:
            self.status.setText('Could not save email setup. Check credential-vault access and local storage.')
            return False
        self.password.clear()
        self._load()
        self.settings_changed.emit()
        return True

    def _set_busy(self, busy):
        self._busy = busy
        self.fields_box.setEnabled(not busy)
        for button in (self.save_button, self.check_button, self.remove_button):
            button.setEnabled(not busy)

    def _check(self):
        if not self._save():
            return
        self._set_busy(True)
        self.status.setText('Checking saved server and sign-in… No email is sent.')
        signal, backend = self._connection_result, self._backend
        def run():
            try:
                result = backend.test_connection()
                result = result if isinstance(result, dict) else {'ok': False}
            except Exception:
                result = {'ok': False}
            try:
                signal.finished.emit(result)
            except RuntimeError:
                pass  # The dialog may have closed while the network check finished.
        threading.Thread(target=run, name='pandora-email-connection-check', daemon=True).start()

    @pyqtSlot(dict)
    def _connection_finished(self, result):
        self._set_busy(False)
        if result.get('ok'):
            self.status.setText('TLS connection and sign-in succeeded. No email was sent; inbox delivery is not verified.')
        else:
            self.status.setText('Connection check failed. Check the server, port, encryption and app password with your provider.')

    def _remove(self):
        if self._busy:
            return
        message = 'Remove the saved SMTP account and password? '
        message += ('The existing private mail integration becomes available again.' if self._private_email else
                    'Configure another account before enabling automated email again.')
        if QMessageBox.question(self, 'Remove email setup', message,
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes:
            return
        try:
            self._backend.remove_settings()
        except Exception:
            self.status.setText('Could not remove email setup. Check credential-vault access and local storage.')
            return
        self._load()
        self.settings_changed.emit()
