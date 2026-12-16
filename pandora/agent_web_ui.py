"""Agent browser permissions and a memory-only, asynchronous browser monitor."""
from __future__ import annotations

import base64
import os
import threading
from urllib.parse import urlsplit, urlunsplit

from PyQt6.QtCore import Qt, QSignalBlocker, QTimer, pyqtSignal
from PyQt6.QtGui import QPixmap
from PyQt6.QtWidgets import (QCheckBox, QDialog, QDialogButtonBox, QFrame, QHBoxLayout,
    QLabel, QLineEdit, QListWidget, QListWidgetItem, QMessageBox, QPlainTextEdit, QPushButton, QSizePolicy,
    QSplitter, QVBoxLayout, QWidget)


WEB_WARNING = (
    'Agent Web Access lets Pandora’s dedicated browser contact allowed internet sites. '
    'Those sites receive network requests and information sent to them. '
    'This changes the browser’s internet boundary; the existing VM isolation stays in place. '
    'It does not grant other tools unrestricted network access.\n\n'
    'The allowed-sites list applies unless Allow all public domains is enabled. '
    'Autonomous clicking, typing and form submission remain disabled until enabled separately.')
INTERACTION_WARNING = (
    'Autonomous Web Interaction lets the agent click, type and submit forms on allowed sites. '
    'These actions can send information or change accounts, including accounts you signed into manually.\n\n'
    'Watch the Agent Browser monitor. Pause or Take control stops agent interaction; '
    'Stop closes the dedicated browser. Your selected domain policy still applies.')
ALL_DOMAINS_WARNING = (
    'Allowing all public domains bypasses your allowed-sites list for agent web requests. '
    'The agent may send task data to any public HTTPS site and encounter malicious or misleading content.\n\n'
    'Keep this off for tighter control. Web access must still be enabled; browser interaction '
    'requires its separate setting. Local/private network protections and VM isolation remain in place.')


def confirm_web_permission(parent, *, interaction=False, all_domains=False):
    dialog = QMessageBox(parent)
    dialog.setWindowTitle('Allow all public domains' if all_domains else
                         'Enable autonomous web interaction' if interaction else 'Enable Agent Web Access')
    dialog.setIcon(QMessageBox.Icon.Warning)
    dialog.setTextFormat(Qt.TextFormat.PlainText)
    dialog.setText(ALL_DOMAINS_WARNING if all_domains else INTERACTION_WARNING if interaction else WEB_WARNING)
    accept = dialog.addButton('Okay' if all_domains else 'I understand', QMessageBox.ButtonRole.AcceptRole)
    cancel = dialog.addButton('Cancel', QMessageBox.ButtonRole.RejectRole)
    dialog.setDefaultButton(cancel)
    dialog.setEscapeButton(cancel)
    dialog.exec()
    return dialog.clickedButton() is accept


class AllowedSitesDialog(QDialog):
    def __init__(self, sites, parent=None):
        super().__init__(parent)
        self.setWindowTitle('Agent browser · allowed sites')
        self.resize(560, 430)
        self.sites = list(sites)
        layout = QVBoxLayout(self)
        note = QLabel('One domain or HTTPS origin per line. When domain restrictions are on, '
            'an empty list blocks all sites. The list is retained while Allow all public domains is enabled.\n\n'
            '*.example.com allows subdomains; list example.com separately for the apex. '
            'Add required CDN and login hosts explicitly. Blocked hosts appear in the browser monitor.')
        note.setTextFormat(Qt.TextFormat.PlainText)
        note.setWordWrap(True)
        layout.addWidget(note)
        self.editor = QPlainTextEdit('\n'.join(self.sites))
        self.editor.setPlaceholderText('example.com\nhttps://login.example.com\n*.static.example.com')
        self.editor.setAccessibleName('Allowed sites, one per line')
        layout.addWidget(self.editor, 1)
        self.error = QLabel('')
        self.error.setTextFormat(Qt.TextFormat.PlainText)
        self.error.setWordWrap(True)
        layout.addWidget(self.error)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def accept(self):
        from .agent_web_policy import normalize_sites
        try:
            self.sites = normalize_sites(self.editor.toPlainText().splitlines())
        except (TypeError, ValueError, PermissionError) as exc:
            self.error.setText(str(exc))
            return
        super().accept()


class AgentWebControls(QFrame):
    policy_changed = pyqtSignal(dict)
    browser_requested = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName('card')
        self._sites = []
        layout = QVBoxLayout(self)
        layout.setContentsMargins(15, 15, 15, 15)
        heading = QLabel('Agent Web Access')
        heading.setObjectName('section')
        layout.addWidget(heading)
        self.access = QCheckBox('Enable Agent Web Access')
        self.all_domains = QCheckBox('Allow all public domains')
        self.interaction = QCheckBox('Enable Autonomous Web Interaction')
        self.access.setToolTip('Allow agent web requests under your selected domain policy. Disabled by default. Changes save immediately.')
        self.all_domains.setToolTip('Bypass the allowed-sites list for public HTTPS domains. Requires web access and risk acknowledgment. Local/private network protections remain.')
        self.interaction.setToolTip('Permit agent clicks, typing and form submissions on permitted sites. Requires web access and a separate confirmation.')
        for field in (self.access, self.all_domains, self.interaction):
            field.setProperty('nextTurnPreference', True)
            layout.addWidget(field)
        self.edit_sites = QPushButton('Edit Allowed Sites')
        self.edit_sites.setToolTip('Edit the saved domain restrictions. This list is preserved but not enforced while Allow all public domains is enabled.')
        self.open_browser = QPushButton('Open Agent Browser')
        self.open_browser.setToolTip('Open the live monitor and dedicated browser controls. Sign in manually in the actual browser window.')
        actions = QHBoxLayout()
        actions.addWidget(self.edit_sites)
        actions.addWidget(self.open_browser)
        self.connectors_button = QPushButton('Connectors')
        self.connectors_button.setToolTip('Browse native capabilities and configure optional approved remote tools. Remote connectors start disabled.')
        self.connectors_button.clicked.connect(self._connectors)
        actions.addWidget(self.connectors_button)
        layout.addLayout(actions)
        self.note = QLabel('')
        self.note.setWordWrap(True)
        self.note.setTextFormat(Qt.TextFormat.PlainText)
        layout.addWidget(self.note)
        self.access.toggled.connect(self._access_changed)
        self.all_domains.toggled.connect(self._all_domains_changed)
        self.interaction.toggled.connect(self._interaction_changed)
        self.edit_sites.clicked.connect(self._edit_sites)
        self.open_browser.clicked.connect(self.browser_requested.emit)
        self._sync()

    def _connectors(self):
        from .connector_ui import ConnectorsDialog
        self._connectors_dialog = ConnectorsDialog(self)
        self._connectors_dialog.show()

    def settings(self):
        return {'agent_web_access_enabled': self.access.isChecked(),
                'agent_web_allow_all_domains': self.all_domains.isChecked(),
                'agent_web_interaction_enabled': self.access.isChecked() and self.interaction.isChecked(),
                'agent_web_allowed_sites': list(self._sites)}

    def apply_settings(self, settings):
        from .agent_web_policy import normalize_sites
        if 'agent_web_allowed_sites' in settings:
            self._sites = normalize_sites(settings['agent_web_allowed_sites'])
        access = bool(settings.get('agent_web_access_enabled', self.access.isChecked()))
        interaction = access and bool(settings.get('agent_web_interaction_enabled', self.interaction.isChecked()))
        all_domains = settings.get('agent_web_allow_all_domains', self.all_domains.isChecked()) is True
        with QSignalBlocker(self.access), QSignalBlocker(self.interaction), QSignalBlocker(self.all_domains):
            self.access.setChecked(access)
            self.interaction.setChecked(interaction)
            self.all_domains.setChecked(all_domains)
        self._sync()

    def _sync(self):
        self.interaction.setEnabled(self.access.isChecked())
        self.all_domains.setEnabled(self.access.isChecked())
        self.open_browser.setEnabled(self.access.isChecked())
        sites = ('All public domains allowed; saved site rules are bypassed.' if self.all_domains.isChecked() else
                 f'{len(self._sites)} allowed site rule(s).' if self._sites else 'No allowed sites: all web requests are blocked.')
        if not self.access.isChecked():
            sites = 'Web access is off. ' + sites
        self.note.setText(sites + ' Changes save immediately. VM isolation remains in place.')

    def _access_changed(self, enabled):
        if enabled and not confirm_web_permission(self):
            with QSignalBlocker(self.access):
                self.access.setChecked(False)
            self._sync()
            return
        if not enabled:
            with QSignalBlocker(self.interaction):
                self.interaction.setChecked(False)
        self._sync()
        self.policy_changed.emit(self.settings())

    def _interaction_changed(self, enabled):
        if enabled and (not self.access.isChecked() or not confirm_web_permission(self, interaction=True)):
            with QSignalBlocker(self.interaction):
                self.interaction.setChecked(False)
            self._sync()
            return
        self._sync()
        self.policy_changed.emit(self.settings())

    def _all_domains_changed(self, enabled):
        if enabled and (not self.access.isChecked() or not confirm_web_permission(self, all_domains=True)):
            with QSignalBlocker(self.all_domains):
                self.all_domains.setChecked(False)
            self._sync()
            return
        self._sync()
        self.policy_changed.emit(self.settings())

    def _edit_sites(self):
        dialog = AllowedSitesDialog(self._sites, self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self._sites = list(dialog.sites)
            self._sync()
            self.policy_changed.emit(self.settings())


def _browser_service():
    from .agent_browser import get_browser_service
    return get_browser_service()


def _emergency_hotkey():
    from .desktop_control import WindowsEmergencyHotkey
    return WindowsEmergencyHotkey()


def _credential_vault():
    from .private_file_context import get_credential_vault
    return get_credential_vault()


class SessionCredentialsDialog(QDialog):
    """Explicit host-only credentials, separate from private file analysis."""
    def __init__(self, parent=None, *, vault=None):
        super().__init__(parent)
        self._vault = vault if vault is not None else _credential_vault()
        self._editing_id = None
        self.setWindowTitle('Session Credentials')
        self.resize(560, 620)
        layout = QVBoxLayout(self)
        notice = QLabel('Credentials are filled by the browser host; '
                        'the model sees only the website and a reference. Web access, interaction and allowed sites '
                        'must be enabled separately. Complete two-factor authentication in the browser. '
                        'Temporary credentials stay in RAM. Remember across sessions uses the operating system credential store.')
        notice.setTextFormat(Qt.TextFormat.PlainText)
        notice.setWordWrap(True)
        layout.addWidget(notice)
        layout.addWidget(QLabel('Stored credentials · select an entry to edit'))
        self.sites = QListWidget()
        self.sites.setAccessibleName('Stored credential websites, labels and storage')
        self.sites.setMaximumHeight(130)
        self.sites.currentItemChanged.connect(self._select)
        layout.addWidget(self.sites)
        list_actions = QHBoxLayout()
        self.add_button = QPushButton('Add')
        self.add_button.clicked.connect(self._new)
        self.edit_button = QPushButton('Edit selected')
        self.edit_button.setEnabled(False)
        self.edit_button.clicked.connect(lambda: self._select(self.sites.currentItem()))
        self.delete_button = QPushButton('Delete selected')
        self.delete_button.setToolTip('Deleting a credential does not sign out an existing browser session. Use Stop in Agent Browser to end the browser session; closing this monitor only pauses agent actions.')
        self.delete_button.setEnabled(False)
        self.delete_button.clicked.connect(self._delete)
        list_actions.addWidget(self.add_button)
        list_actions.addWidget(self.edit_button)
        list_actions.addWidget(self.delete_button)
        layout.addLayout(list_actions)
        self.website, self.username, self.password, self.label = QLineEdit(), QLineEdit(), QLineEdit(), QLineEdit()
        self.website.setPlaceholderText('https://example.com')
        self.password.setEchoMode(QLineEdit.EchoMode.Password)
        for label, field in (('Website', self.website), ('Label (optional)', self.label),
                             ('Username / email', self.username), ('Password', self.password)):
            layout.addWidget(QLabel(label))
            field.setAccessibleName(label)
            field.setMaxLength(4096)
            layout.addWidget(field)
        self.remember = QCheckBox('Remember across sessions')
        self.remember.setToolTip('Store this login in the operating system credential store. Off by default; no plaintext fallback.')
        layout.addWidget(self.remember)
        self.save_button = QPushButton('Use for this session')
        self.save_button.clicked.connect(self._save)
        layout.addWidget(self.save_button)
        self.status = QLabel('')
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        actions = QHBoxLayout()
        self.clear_button = QPushButton('Clear temporary credentials')
        self.clear_button.clicked.connect(self._clear)
        close = QPushButton('Close')
        close.clicked.connect(self.accept)
        actions.addWidget(self.clear_button)
        actions.addWidget(close)
        layout.addLayout(actions)
        self._refresh()

    def _refresh(self):
        try:
            rows = self._vault.list_credentials()
        except (ValueError, PermissionError, RuntimeError, OSError):
            self.status.setText('Saved credentials could not be read from the operating system store. No plaintext fallback is used.')
            return False
        with QSignalBlocker(self.sites):
            self.sites.clear()
            for row in rows:
                storage = 'OS credential store' if row.get('storage') == 'os_credential_store' else 'Temporary'
                item = QListWidgetItem(' · '.join(filter(None, (str(row['origin']), str(row.get('label', '')), storage))))
                item.setData(Qt.ItemDataRole.UserRole, {key: row.get(key) for key in ('id', 'origin', 'label', 'storage')})
                self.sites.addItem(item)
        return True

    def _new(self):
        self._editing_id = None
        with QSignalBlocker(self.sites):
            self.sites.clearSelection()
            self.sites.setCurrentItem(None)
        self._clear_fields()
        self.username.setPlaceholderText('')
        self.password.setPlaceholderText('')
        self.save_button.setText('Use for this session')
        self.edit_button.setEnabled(False)
        self.delete_button.setEnabled(False)

    def _select(self, item, previous=None):
        self._clear_fields()
        if item is None:
            self._editing_id = None
            self.edit_button.setEnabled(False)
            self.delete_button.setEnabled(False)
            return
        row = item.data(Qt.ItemDataRole.UserRole)
        self._editing_id = row['id']
        self.website.setText(row['origin'])
        self.label.setText(row.get('label') or '')
        self.remember.setChecked(row.get('storage') == 'os_credential_store')
        self.username.setPlaceholderText('Leave blank to keep the stored username')
        self.password.setPlaceholderText('Leave blank to keep the stored password')
        self.save_button.setText('Save changes')
        self.edit_button.setEnabled(True)
        self.delete_button.setEnabled(True)
        self.status.setText('Editing this login. Changing its website requires a new username and password.')

    def _clear_fields(self):
        self.website.clear()
        self.username.clear()
        self.password.clear()
        self.label.clear()
        self.remember.setChecked(False)

    def _save(self):
        if self.remember.isChecked() and not self._vault.persistent_available:
            self.status.setText('The operating system credential store is unavailable. Nothing was saved; there is no plaintext fallback.')
            return
        try:
            if self._editing_id:
                self._vault.update_credential(self._editing_id, url=self.website.text().strip(),
                    username=self.username.text(), password=self.password.text(),
                    label=self.label.text().strip(), remember=self.remember.isChecked())
            else:
                self._vault.add_credential(self.website.text().strip(), self.username.text(), self.password.text(),
                    label=self.label.text().strip(), remember=self.remember.isChecked())
        except (ValueError, TypeError, PermissionError, RuntimeError, OSError):
            self.status.setText('Could not save this login. Check the HTTPS website and credentials; remembered entries also require the operating system credential store.')
            return
        self._new()
        if self._refresh():
            self.status.setText('Ready for this session. Only the website and a reference are visible to the agent.')

    def _delete(self):
        if not self._editing_id:
            return
        try:
            self._vault.delete(self._editing_id)
        except (ValueError, PermissionError, RuntimeError, OSError):
            self.status.setText('Could not delete this login from its credential store. Try again.')
            return
        self._new()
        if self._refresh():
            self.status.setText('Selected login deleted.')

    def _clear(self):
        self._vault.clear()
        self._new()
        if self._refresh():
            self.status.setText('Temporary credentials cleared. Remembered entries can be deleted individually.')

    def done(self, result):
        self._clear_fields()
        self.sites.clear()
        super().done(result)


def _display_url(value):
    try:
        parsed = urlsplit(str(value or ''))
        host = parsed.hostname or ''
        port = parsed.port
        return urlunsplit((parsed.scheme, host + (f':{port}' if port else ''), parsed.path, '', ''))
    except ValueError:
        return 'URL unavailable'


class AgentBrowserView(QDialog):
    """A read-only screenshot mirror; browser actions always run outside Qt."""
    _worker_result = pyqtSignal(int, str, object)

    def __init__(self, parent=None, *, service_factory=None, hotkey_factory=None):
        super().__init__(parent)
        self.setWindowTitle('Pandora · Agent Browser')
        self.resize(1060, 760)
        self._service_factory = service_factory or _browser_service
        self._hotkey_factory = hotkey_factory or _emergency_hotkey
        self._hotkey = None
        self._generation = 0
        self._closed = True
        self._snapshot_pending = False
        self._open_pending = False
        self._cancels = set()
        self._source = QPixmap()
        layout = QVBoxLayout(self)
        self.status = QLabel('Browser monitor is ready.')
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        navigation = QHBoxLayout()
        self.url = QLineEdit()
        self.url.setPlaceholderText('Allowed HTTPS URL, or leave blank to open the browser')
        self.url.setAccessibleName('Agent browser URL')
        self.url.setMaxLength(4096)
        navigation.addWidget(self.url, 1)
        self.open_button = QPushButton('Open browser')
        self.open_button.setToolTip('Open or navigate the dedicated browser. This explicit request resumes a paused browser session.')
        self.open_button.clicked.connect(self._open)
        self.url.returnPressed.connect(self._open)
        navigation.addWidget(self.open_button)
        layout.addLayout(navigation)
        self.location = QLabel('')
        self.location.setTextFormat(Qt.TextFormat.PlainText)
        self.location.setWordWrap(True)
        layout.addWidget(self.location)
        split = QSplitter(Qt.Orientation.Horizontal)
        self.frame = QLabel('Open an allowed site to see the browser.')
        self.frame.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.frame.setMinimumSize(240, 180)
        self.frame.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        split.addWidget(self.frame)
        details = QWidget()
        detail_layout = QVBoxLayout(details)
        detail_layout.addWidget(QLabel('Action log'))
        self.action_log = QPlainTextEdit()
        self.action_log.setReadOnly(True)
        self.action_log.setMaximumBlockCount(150)
        detail_layout.addWidget(self.action_log, 2)
        detail_layout.addWidget(QLabel('Blocked hosts'))
        self.blocked_hosts = QPlainTextEdit()
        self.blocked_hosts.setReadOnly(True)
        self.blocked_hosts.setMaximumBlockCount(150)
        detail_layout.addWidget(self.blocked_hosts, 1)
        split.addWidget(details)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 1)
        layout.addWidget(split, 1)
        controls = QHBoxLayout()
        self.pause_button = QPushButton('Pause')
        self.resume_button = QPushButton('Resume')
        self.resume_button.setToolTip('Resume after checking access problems. Clears manual source holds; server cooldowns still apply.')
        self.take_control_button = QPushButton('Take control')
        self.take_control_button.setToolTip('Pause agent actions so you can handle login or an access check in the live browser. Allowed sites still apply.')
        self.stop_button = QPushButton('Stop')
        for button, operation in ((self.pause_button, 'pause'), (self.resume_button, 'resume'),
                                  (self.take_control_button, 'takeover'), (self.stop_button, 'stop')):
            button.clicked.connect(lambda _checked=False, action=operation: self._action(action))
            controls.addWidget(button)
        self.credentials_button = QPushButton('Session Credentials')
        self.credentials_button.clicked.connect(self._credentials)
        controls.addWidget(self.credentials_button)
        layout.addLayout(controls)
        self.emergency_notice = QLabel('Shift+Esc pauses the agent while the browser is focused.')
        self.emergency_notice.setWordWrap(True)
        layout.addWidget(self.emergency_notice)
        note = QLabel('This is a live mirror. Sign in and interact manually in the actual browser window. '
                      'Take control or closing this monitor pauses the agent. Screenshots are not saved. '
                      'Use Session Credentials for a login that stays separate from model prompts.')
        note.setWordWrap(True)
        layout.addWidget(note)
        self._timer = QTimer(self)
        self._timer.setInterval(1000)
        self._timer.timeout.connect(self._poll)
        self._worker_result.connect(self._receive)

    def showEvent(self, event):
        self._closed = False
        if os.name == 'nt' and self._hotkey is None:
            try:
                self._hotkey = self._hotkey_factory()
                self._hotkey.start(lambda: self._action('pause'))
                self.emergency_notice.setText('Global Shift+Esc pauses agent browser actions.')
            except (RuntimeError, OSError):
                if self._hotkey is not None:
                    self._hotkey.close()
                self._hotkey = None
                self.emergency_notice.setText('Global Shift+Esc is unavailable. Browser interaction is paused; use Pause, Take control or Stop here.')
                self._action('pause')
        self._timer.start()
        self._poll()
        super().showEvent(event)

    def _credentials(self):
        SessionCredentialsDialog(self).exec()

    def _poll(self):
        if not self._closed and not self._snapshot_pending:
            self._snapshot_pending = True
            self._start_worker('snapshot')

    def _open(self):
        if self._open_pending:
            return
        params = {'operation': 'browser_open'}
        if self.url.text().strip():
            params['url'] = self.url.text().strip()
        self._action('open', params)

    def _action(self, action, params=None):
        if self._closed:
            return
        if action == 'open':
            self._open_pending = True
            self.open_button.setEnabled(False)
        self.status.setText('Requesting browser ' + action + '…')
        self._start_worker(action, params)

    def _start_worker(self, action, params=None):
        generation, factory, signal = self._generation, self._service_factory, self._worker_result
        cancel = threading.Event()
        self._cancels.add(cancel)
        def work():
            payload = {'cancel': cancel}
            try:
                service = factory()
                if action == 'open':
                    service.resume()
                    service.execute(params, cancel)
                elif action != 'snapshot':
                    getattr(service, action)()
                payload['snapshot'] = service.snapshot()
            except Exception:
                # Browser exceptions can include page values. Display only the
                # service's redacted status/log, never the raw exception text.
                payload['error'] = 'Browser request failed or was blocked. Check allowed sites and blocked hosts.'
            try:
                signal.emit(generation, action, payload)
            except RuntimeError:
                pass  # The monitor may have been closed and deleted.
        threading.Thread(target=work, daemon=True, name='Pandora browser monitor').start()

    def _receive(self, generation, action, payload):
        self._cancels.discard(payload['cancel'])
        if generation != self._generation or self._closed:
            return
        if action == 'snapshot':
            self._snapshot_pending = False
        elif action == 'open':
            self._open_pending = False
            self.open_button.setEnabled(True)
        if payload.get('error'):
            self.status.setText(payload['error'])
        elif isinstance(payload.get('snapshot'), dict):
            self._render(payload['snapshot'])

    def _render(self, snapshot):
        self.status.setText(str(snapshot.get('status') or 'Browser ready'))
        self.location.setText(_display_url(snapshot.get('url')))
        events = snapshot.get('events', snapshot.get('action_log', []))
        self.action_log.setPlainText('\n'.join(
            ' · '.join(str(row.get(key, ''))[:500] for key in ('time', 'kind', 'message'))
            for row in events[-150:] if isinstance(row, dict)))
        lines = [str(host)[:255] for host in snapshot.get('blocked_hosts', [])[:150]]
        for block in snapshot.get('access_blocks', []):
            if not isinstance(block, dict):
                continue
            timing = block.get('retry_after_seconds')
            detail = ('retry after ' + str(int(timing)) + 's') if isinstance(timing, (int, float)) else 'operator review needed'
            lines.append(str(block.get('origin', '')) + ' · ' + str(block.get('reason', 'blocked')) + ' · ' + detail)
        self.blocked_hosts.setPlainText('\n'.join(lines))
        png = snapshot.get('screenshot_png')
        if isinstance(png, str) and len(png) <= 16 * 1024 * 1024:
            try:
                png = base64.b64decode(png, validate=True)
            except ValueError:
                png = None
        pixmap = QPixmap()
        if isinstance(png, bytes) and len(png) <= 12 * 1024 * 1024 and pixmap.loadFromData(png, 'PNG'):
            self._source = pixmap
            self._fit_frame()
        else:
            self._source = QPixmap()
            self.frame.clear()
            self.frame.setText('No browser screenshot available.')

    def _fit_frame(self):
        if not self._source.isNull():
            self.frame.setPixmap(self._source.scaled(self.frame.size(), Qt.AspectRatioMode.KeepAspectRatio,
                                                    Qt.TransformationMode.SmoothTransformation))

    def resizeEvent(self, event):
        self._fit_frame()
        super().resizeEvent(event)

    def _close_monitor(self):
        if self._closed:
            return
        if not self._closed:
            self._action('pause')
        self._closed = True
        self._generation += 1
        self._timer.stop()
        if self._hotkey is not None:
            self._hotkey.close()
            self._hotkey = None
        self._snapshot_pending = False
        self._open_pending = False
        self.open_button.setEnabled(True)
        for cancel in self._cancels:
            cancel.set()
        self._source = QPixmap()
        self.frame.clear()
        self.url.clear()
        self.location.clear()
        self.action_log.clear()
        self.blocked_hosts.clear()

    def done(self, result):
        self._close_monitor()
        super().done(result)

    def closeEvent(self, event):
        self._close_monitor()
        super().closeEvent(event)
