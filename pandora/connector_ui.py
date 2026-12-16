"""Compact operator-only connector management; no connection on dialog open."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import threading
import uuid

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (QCheckBox, QComboBox, QDialog, QFileDialog, QFormLayout, QFrame,
    QHBoxLayout, QLabel, QLineEdit, QListWidget, QListWidgetItem, QMessageBox, QPlainTextEdit,
    QPushButton, QScrollArea, QSplitter, QVBoxLayout, QWidget)

from .connectors import ConnectorRegistry, discover_tools, native_catalog, validate_definition


class ConnectorsDialog(QDialog):
    discovered = pyqtSignal(object, str)

    def __init__(self, parent=None, *, registry=None):
        super().__init__(parent)
        self.registry = registry or ConnectorRegistry()
        self.setWindowTitle('Connections · tools')
        self.resize(1040, 720); self.setMinimumSize(760, 520)
        self._cancel = threading.Event(); self._loading = False; self._row = None
        layout = QVBoxLayout(self); layout.setSpacing(12)
        title = QLabel('Connected tools'); title.setObjectName('section'); layout.addWidget(title)
        note = QLabel('Built-in tools use their existing permissions. Remote tools need your approval.')
        note.setWordWrap(True); layout.addWidget(note)
        native = QHBoxLayout(); native.setSpacing(8)
        for group in native_catalog():
            card = QFrame(); card.setObjectName('card'); box = QVBoxLayout(card)
            name = QLabel(group['name']); box.addWidget(name)
            count = QLabel(str(len(group['operations'])) + ' built-in tools'); count.setObjectName('muted'); box.addWidget(count)
            card.setToolTip('\n'.join(group['operations']) + '\n' + group['permissions'])
            native.addWidget(card)
        layout.addLayout(native)
        splitter = QSplitter(Qt.Orientation.Horizontal); layout.addWidget(splitter, 1)
        left = QWidget(); side = QVBoxLayout(left); side.setContentsMargins(0, 0, 0, 0)
        side.addWidget(QLabel('Optional MCP connections'))
        self.connections = QListWidget(); self.connections.setMinimumWidth(200)
        self.connections.setToolTip('Saved remote definitions only. Selecting one does not contact its server.')
        side.addWidget(self.connections, 1)
        row = QHBoxLayout(); self.add_button = QPushButton('New'); self.import_button = QPushButton('Import')
        row.addWidget(self.add_button); row.addWidget(self.import_button); side.addLayout(row)
        self.export_button = QPushButton('Export definition'); side.addWidget(self.export_button)
        self.export_button.setToolTip('Export without credentials or enabled permissions. The recipient must approve tools again.')
        splitter.addWidget(left)
        right_scroll = QScrollArea(); right_scroll.setWidgetResizable(True)
        right = QWidget(); panel = QVBoxLayout(right); panel.setSpacing(10)
        form = QFormLayout(); form.setLabelAlignment(Qt.AlignmentFlag.AlignRight)
        self.name = QLineEdit(); self.endpoint = QLineEdit(); self.endpoint.setPlaceholderText('https://service.example.com/mcp')
        self.endpoint.setToolTip('Public HTTPS on port443. No local servers, embedded credentials, query tokens, redirects or shell commands.')
        self.auth = QComboBox(); self.auth.addItem('No credentials', 'none'); self.auth.addItem('Basic authentication', 'basic'); self.auth.addItem('Bearer token', 'bearer')
        self.credentials = QComboBox(); self.credentials.setToolTip('Choose an existing origin-bound Session Credential. Bearer mode uses its password field as the token; secrets never enter this definition.')
        form.addRow('Name', self.name); form.addRow('Endpoint', self.endpoint); form.addRow('Authentication', self.auth); form.addRow('Credential', self.credentials)
        panel.addLayout(form)
        actions = QHBoxLayout(); self.fetch_button = QPushButton('Fetch tools'); self.enable = QCheckBox('Enable connection')
        self.fetch_button.setToolTip('Contact only this endpoint to preview tool definitions. No tool is executed or approved. Web access and the domain must be allowed.')
        self.enable.setToolTip('Allow the agent to call checked tools. Web access and autonomous interaction must also be enabled.')
        actions.addWidget(self.fetch_button); actions.addStretch(); actions.addWidget(self.enable); panel.addLayout(actions)
        self.status = QLabel(''); self.status.setWordWrap(True); self.status.setTextFormat(Qt.TextFormat.PlainText); self.status.setObjectName('muted'); panel.addWidget(self.status)
        tool_heading = QHBoxLayout(); tool_heading.addWidget(QLabel('Approved tools')); tool_heading.addStretch()
        self.details_button = QPushButton('Schema'); self.details_button.setCheckable(True)
        self.details_button.setToolTip('Inspect the selected tool definition before approving it.')
        self.details_button.setProperty('headerAction', True)
        tool_heading.addWidget(self.details_button); panel.addLayout(tool_heading)
        self.tools = QListWidget(); self.tools.setMinimumHeight(120)
        self.tools.setToolTip('Check only tools you understand and trust. Server descriptions and read-only claims are not security guarantees.')
        panel.addWidget(self.tools, 1)
        self.details = QPlainTextEdit(); self.details.setReadOnly(True); self.details.setMinimumHeight(130); self.details.hide(); panel.addWidget(self.details)
        buttons = QHBoxLayout(); self.remove_button = QPushButton('Remove'); self.save_button = QPushButton('Save'); self.close_button = QPushButton('Close')
        self.save_button.setObjectName('primary')
        buttons.addWidget(self.remove_button); buttons.addStretch(); buttons.addWidget(self.save_button); buttons.addWidget(self.close_button)
        right_scroll.setWidget(right); splitter.addWidget(right_scroll); splitter.setSizes([260, 700])
        layout.addLayout(buttons)
        self.add_button.clicked.connect(self._new); self.import_button.clicked.connect(self._import)
        self.export_button.clicked.connect(self._export); self.connections.currentItemChanged.connect(self._selected)
        self.tools.currentItemChanged.connect(self._show_details); self.details_button.toggled.connect(self.details.setVisible)
        self.save_button.clicked.connect(self._save); self.remove_button.clicked.connect(self._remove)
        self.close_button.clicked.connect(self.close); self.fetch_button.clicked.connect(self._fetch)
        self.discovered.connect(self._fetched, Qt.ConnectionType.QueuedConnection)
        self.auth.currentIndexChanged.connect(lambda: self.credentials.setEnabled(self.auth.currentData() != 'none'))
        self._refresh()

    def _refresh(self, selected=None):
        self.connections.blockSignals(True); self.connections.clear()
        try:
            rows = self.registry.read()
            for row in rows:
                approved = sum(tool['approved'] for tool in row['tools'])
                item = QListWidgetItem(row['name'] + '\n' + ('Enabled' if row['enabled'] else 'Off') + ' · ' + str(approved) + ' approved')
                item.setData(Qt.ItemDataRole.UserRole, row['id']); self.connections.addItem(item)
                if row['id'] == selected:
                    self.connections.setCurrentItem(item)
        except Exception as exc:
            self.status.setText(str(exc))
        self.connections.blockSignals(False)
        if self.connections.currentItem() is not None:
            self._selected(self.connections.currentItem(), None)
        elif self.connections.count():
            self.connections.setCurrentRow(0)
        else:
            self._new()

    def _new(self):
        self.connections.clearSelection()
        self._populate({'format': 'pandora-connector', 'version': 1, 'id': 'connection-' + uuid.uuid4().hex[:10],
            'name': '', 'endpoint': '', 'enabled': False, 'auth': 'none', 'credential_ref': '', 'tools': []})
        self.status.setText('Add an endpoint or import a definition. Nothing connects automatically.')

    def _selected(self, current, previous):
        if current is None or self._loading:
            return
        try:
            row = self.registry.get(current.data(Qt.ItemDataRole.UserRole)); self._populate(row)
            self.status.setText(' · '.join(self.registry.diagnostics(row)['checks']))
        except Exception as exc:
            self.status.setText(str(exc))

    def _populate(self, row):
        self._row = deepcopy(row)
        self.name.setText(row['name']); self.endpoint.setText(row['endpoint']); self.enable.setChecked(row['enabled'])
        self.auth.setCurrentIndex(max(0, self.auth.findData(row['auth'])))
        self.credentials.clear(); self.credentials.addItem('None selected', '')
        try:
            from .private_credential_vault import get_credential_vault
            for entry in get_credential_vault().list_credentials():
                self.credentials.addItem(entry.get('label') or entry.get('origin') or entry['id'], entry['id'])
        except Exception:
            pass
        index = self.credentials.findData(row.get('credential_ref', ''))
        if index < 0 and row.get('credential_ref'):
            self.credentials.addItem('Unavailable credential', row['credential_ref']); index = self.credentials.count() - 1
        self.credentials.setCurrentIndex(max(0, index)); self.credentials.setEnabled(row['auth'] != 'none')
        self._set_tools(row['tools'])

    def _set_tools(self, tools):
        self.tools.clear()
        for tool in tools:
            item = QListWidgetItem(tool['name']); item.setData(Qt.ItemDataRole.UserRole, deepcopy(tool))
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked if tool['approved'] else Qt.CheckState.Unchecked)
            item.setToolTip(tool['description']); self.tools.addItem(item)
        self.details.clear()

    def _show_details(self, current, previous):
        if current:
            self.details.setPlainText(json.dumps(current.data(Qt.ItemDataRole.UserRole), indent=2, ensure_ascii=False))

    def _definition(self, *, fetching=False):
        tools = []
        for index in range(self.tools.count()):
            item = self.tools.item(index); tool = deepcopy(item.data(Qt.ItemDataRole.UserRole))
            tool['approved'] = item.checkState() == Qt.CheckState.Checked; tools.append(tool)
        return validate_definition(dict(self._row, name=self.name.text().strip(), endpoint=self.endpoint.text().strip(),
            auth=self.auth.currentData(), credential_ref=self.credentials.currentData() or '',
            enabled=False if fetching else self.enable.isChecked(), tools=tools))

    def _save(self):
        try:
            row = self._definition()
            current = next((item for item in self.registry.read() if item['id'] == row['id']), None)
            if row['enabled'] and (current is None or current != row):
                answer = QMessageBox.warning(self, 'Enable remote tools',
                    'The agent may send task data and invoke the checked tools on this service. Tools may change remote accounts or incur provider charges. '
                    'Pandora contacts this endpoint; the remote service controls its own execution and network access. '
                    'No local files are shared automatically. Approve this endpoint and tool set?',
                    QMessageBox.StandardButton.Ok | QMessageBox.StandardButton.Cancel, QMessageBox.StandardButton.Cancel)
                if answer != QMessageBox.StandardButton.Ok:
                    return
            self.registry.save(row); self._refresh(row['id']); self.status.setText('Saved. Permission changes apply to the next call.')
        except Exception as exc:
            self.status.setText(str(exc))

    def _import(self):
        filename, _ = QFileDialog.getOpenFileName(self, 'Import connector definition', '', 'Connector JSON (*.json)')
        if not filename:
            return
        try:
            path = Path(filename)
            if path.stat().st_size > 2 * 1024**2:
                raise ValueError('Definition exceeds the import size budget')
            from .connectors import _load_json
            row = self.registry.save(_load_json(path.read_text('utf8')), imported=True)
            self._refresh(row['id']); self.status.setText('Imported disabled. Review the endpoint and schemas before approving any tools.')
        except Exception as exc:
            self.status.setText(str(exc))

    def _export(self):
        if not self._row:
            return
        try:
            value = self.registry.export_definition(self._row['id'])
            filename, _ = QFileDialog.getSaveFileName(self, 'Export connector definition', value['id'] + '.json', 'Connector JSON (*.json)')
            if filename:
                Path(filename).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
                self.status.setText('Exported without credentials or enabled permissions.')
        except Exception as exc:
            self.status.setText(str(exc))

    def _remove(self):
        if not self._row:
            return
        try:
            self.registry.remove(self._row['id']); self._refresh()
        except Exception as exc:
            self.status.setText(str(exc))

    def _fetch(self):
        if self._loading:
            return
        try:
            row = self._definition(fetching=True)
        except Exception as exc:
            self.status.setText(str(exc)); return
        answer = QMessageBox.question(self, 'Fetch tool definitions',
            'Contact this endpoint to read its tool list? No tool will run. Returned definitions remain unapproved.',
            QMessageBox.StandardButton.Ok | QMessageBox.StandardButton.Cancel, QMessageBox.StandardButton.Cancel)
        if answer != QMessageBox.StandardButton.Ok:
            return
        self._loading = True; self._cancel.clear(); self._set_busy(True)
        self.status.setText('Fetching tool definitions…')
        def run():
            try:
                result, error = discover_tools(row, cancel=self._cancel), ''
            except Exception as exc:
                result, error = None, str(exc)
            try:
                self.discovered.emit(result, error)
            except RuntimeError:
                pass
        threading.Thread(target=run, name='Pandora connector discovery', daemon=True).start()

    def _fetched(self, tools, error):
        self._loading = False; self._set_busy(False)
        if error:
            self.status.setText(error)
        else:
            self.enable.setChecked(False); self._set_tools(tools)
            self.status.setText('Review each schema, check the tools to allow, then Save. Nothing is approved automatically.')

    def _set_busy(self, busy):
        for widget in (self.fetch_button, self.save_button, self.remove_button, self.connections,
                       self.add_button, self.import_button, self.export_button, self.name, self.endpoint,
                       self.auth, self.credentials, self.enable, self.tools):
            widget.setEnabled(not busy)
        if not busy:
            self.credentials.setEnabled(self.auth.currentData() != 'none')

    def closeEvent(self, event):
        self._cancel.set(); super().closeEvent(event)
