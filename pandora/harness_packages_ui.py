"""Review portable definitions before exporting or importing; never execute them."""
from copy import deepcopy
import json
from pathlib import Path
from threading import Thread

from PyQt6.QtCore import Qt, pyqtSignal, QSignalBlocker
from PyQt6.QtWidgets import (QDialog, QVBoxLayout, QHBoxLayout, QSplitter, QListWidget,
    QListWidgetItem, QLabel, QPlainTextEdit, QPushButton, QCheckBox, QFileDialog,
    QLineEdit, QSpinBox)

ROLE = Qt.ItemDataRole.UserRole


class HarnessPackageDialog(QDialog):
    completed = pyqtSignal(int, object, str)

    def __init__(self, controller, *, mode='export', queue_changes=None):
        super().__init__(controller.window)
        self.controller = controller; self.mode = mode; self.queue_changes = queue_changes
        self.packet = {}; self.path = None; self.busy = False; self.callbacks = {}; self.ticket = 0
        self.imported = False
        self.setWindowTitle(('Export' if mode == 'export' else 'Import') + ' Harness'); self.resize(1140, 760)
        self.setMinimumSize(780, 520)
        layout = QVBoxLayout(self)
        intro = QLabel('Share reusable tools, workflows and reviewed tuning. Personal identity, models, projects and memories stay local.')
        intro.setWordWrap(True); layout.addWidget(intro)
        toolbar = QHBoxLayout(); self.search = QLineEdit(); self.search.setPlaceholderText('Filter definitions and settings…')
        toolbar.addWidget(self.search, 1); self.reload = QPushButton('Refresh' if mode == 'export' else 'Choose package')
        self.reload.clicked.connect(self.load); toolbar.addWidget(self.reload); layout.addLayout(toolbar)
        split = QSplitter(Qt.Orientation.Horizontal); split.setChildrenCollapsible(False)
        self.items = QListWidget(); self.items.setMinimumWidth(280); self.items.currentItemChanged.connect(self.inspect)
        self.detail = QPlainTextEdit(); self.detail.setReadOnly(True)
        split.addWidget(self.items); split.addWidget(self.detail); split.setSizes([360, 750]); layout.addWidget(split, 1)
        from .harness_import_conflicts_ui import ImportConflictChoice
        self.conflict_choice = ImportConflictChoice(self); layout.addWidget(self.conflict_choice)
        self.conflict_choice.changed.connect(self.selection_changed)
        self.conflict_status = QLabel(); self.conflict_status.setWordWrap(True); layout.addWidget(self.conflict_status)
        self.requirements = QLabel(); self.requirements.setWordWrap(True); layout.addWidget(self.requirements)
        self.minimum = QSpinBox(); self.minimum.setRange(0, 262144); self.minimum.setSingleStep(1024)
        self.minimum.setSpecialValueText('No declared minimum')
        self.minimum.setToolTip('Optional author-declared minimum context tokens. This is separate from the recommended context setting; it is not inferred from it.')
        if mode == 'export':
            row = QHBoxLayout(); row.addWidget(QLabel('Minimum context')); row.addWidget(self.minimum); row.addStretch(); layout.addLayout(row)
        else:
            self.minimum.hide()
        self.reviewed = QCheckBox('I reviewed the selected content and proposed changes.')
        self.reviewed.setToolTip('Custom code and instructions can contain your own private text. Review the actual content before sharing or importing.')
        layout.addWidget(self.reviewed)
        footer = QHBoxLayout(); self.status = QLabel(''); self.status.setWordWrap(True); footer.addWidget(self.status, 1)
        self.apply = QPushButton('Export selected' if mode == 'export' else 'Import selected')
        self.apply.clicked.connect(self.commit); footer.addWidget(self.apply)
        self.close_button = QPushButton('Close'); self.close_button.clicked.connect(self.reject)
        footer.addWidget(self.close_button); layout.addLayout(footer)
        for label in (self.status, self.requirements, self.conflict_status):
            label.setTextFormat(Qt.TextFormat.PlainText)
        self.minimum.valueChanged.connect(self.selection_changed)
        self.search.textChanged.connect(self.filter); self.reviewed.toggled.connect(self.update_button)
        self.items.itemChanged.connect(self.selection_changed)
        self.completed.connect(self.done_work, Qt.ConnectionType.QueuedConnection)
        self.setStyleSheet('QDialog{background:#0e151f;color:#dbe5f2;} QLabel,QCheckBox{color:#dbe5f2;} '
            'QListWidget,QPlainTextEdit,QLineEdit,QSpinBox{background:#151f2c;color:#e0e8f3;border:1px solid #354459;border-radius:4px;} '
            'QListWidget::item{padding:7px;} QListWidget::item:selected{background:#293c57;} '
            'QPushButton{background:#25354d;color:#edf3fa;padding:7px;border:1px solid #405570;border-radius:4px;} QPushButton:disabled{color:#758192;}')
        self.update_button(); self.load()

    def reject(self):
        if self.busy:
            self.status.setText('Finishing the current file operation…')
            return
        super().reject()

    def _set_busy(self, busy):
        self.busy = busy
        for control in (self.reload, self.minimum, self.reviewed, self.items, self.conflict_choice, self.close_button):
            control.setEnabled(not busy)
        if busy:
            self.status.setText('Working…')
            self.update_button()

    def work(self, task, callback):
        self.ticket += 1; ticket = self.ticket; self.callbacks[ticket] = callback
        self._set_busy(True)
        def run():
            result, error = None, ''
            try: result = task()
            except Exception as exc: error = str(exc)
            try: self.completed.emit(ticket, result, error)
            except RuntimeError: pass
        Thread(target=run, name='Pandora Harness package', daemon=True).start()

    def done_work(self, ticket, result, error):
        self._set_busy(False)
        callback = self.callbacks.pop(ticket, None)
        try:
            if callback: callback(result, error)
        except Exception as exc: self.status.setText('Package operation: ' + str(exc))
        self.update_button()

    def load(self):
        if self.busy: return
        from .harness_packages import inventory, preview_import
        settings = deepcopy(self.controller.current()); memory = self.controller.memory
        if self.mode == 'export':
            self.work(lambda: inventory(memory, settings), self.loaded)
        else:
            filename, _ = QFileDialog.getOpenFileName(self, 'Choose Harness package', '', 'Pandora Harness (*.pandora-harness.json);;JSON (*.json)')
            if not filename: return
            self.path = Path(filename)
            self.work(lambda: preview_import(memory, settings, self.path), self.loaded)

    def loaded(self, packet, error):
        blocker = QSignalBlocker(self.items)
        self.imported = False
        self.packet = {}; self.items.clear(); self.reviewed.setChecked(False); self.conflict_choice.reset()
        self.detail.clear(); self.requirements.clear()
        if error:
            self.status.setText(error)
            return
        self.packet = packet
        defaults = set(packet.get('default_selection', []))
        for row in packet['items']:
            status = row.get('status', 'available' if row.get('eligible') else 'excluded')
            item = QListWidgetItem(f"{row.get('name', row['id'])}\n{row['kind']} · {status}"); item.setData(ROLE, row)
            available = row.get('eligible', True) and status not in {'incompatible', 'identical', 'excluded'}
            if available:
                item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                selected = row['id'] in defaults if self.mode == 'export' else status in {'new', 'recommended', 'conflict'}
                item.setCheckState(Qt.CheckState.Checked if selected else Qt.CheckState.Unchecked)
            item.setToolTip(str(row.get('reason') or row.get('issues') or 'Inspect the exact saved definition.'))
            self.items.addItem(item)
        if self.mode == 'import':
            info = QListWidgetItem('Compatibility & runtime\nRequirements and effective settings')
            info.setData(ROLE, {'id': 'review:compatibility', 'kind': 'review',
                'requirements': packet.get('requirements', {}), 'context': packet.get('context', {}),
                'incompatible': packet.get('incompatible', []), 'warnings': packet.get('warnings', []),
                'runtime_tuning_difference': packet.get('runtime_tuning_difference')})
            self.items.addItem(info)
            # Large contract fingerprints stay in the scrollable details pane.
            requirements = packet.get('requirements', {})
            count = sum(len(requirements.get(k, {})) for k in ('workspace_operations', 'primitive_actions'))
            minimum = requirements.get('minimum_context')
            self.requirements.setText(f'{len(packet["items"])} definitions · {count} required tools'
                + (f' · {minimum:,} tokens minimum' if minimum else '') + ' · See Compatibility & runtime')
        issues = packet.get('incompatible', [])
        if issues:
            self.status.setText(str(issues[0].get('reason', issues[0]))[:220] +
                (f' (+{len(issues)-1} more)' if len(issues) > 1 else ''))
        elif self.mode == 'import':
            self.status.setText('Review permissions and tuning before use. Imported skills start disabled.')
        else:
            self.status.setText('Review code and prompts for private data. Automatic checks can miss personal details.')
        del blocker
        self.filter(); self.update_button()

    def inspect(self, item, previous=None):
        self.conflict_choice.inspect(item.data(ROLE) if item and self.mode == 'import' else None)
        if item:
            self.detail.setPlainText(json.dumps(item.data(ROLE), ensure_ascii=False, indent=2))

    def filter(self):
        needle = self.search.text().casefold()
        for index in range(self.items.count()):
            item = self.items.item(index); row = item.data(ROLE)
            item.setHidden(needle not in (item.text() + ' ' + str(row['id'])).casefold())

    def selection(self):
        return [self.items.item(i).data(ROLE)['id'] for i in range(self.items.count())
                if self.items.item(i).checkState() == Qt.CheckState.Checked]

    def update_button(self, *args):
        from .harness_import_conflicts_ui import selection_error
        error = selection_error(self.packet, self.selection(), self.conflict_choice.choices) if self.mode == 'import' else ''
        if self.mode == 'export' and 0 < self.minimum.value() < 1024:
            error = 'Use at least 1,024 tokens or set 0 for no minimum.'
        self.conflict_status.setText(error); self.conflict_status.setVisible(bool(error))
        self.apply.setEnabled(not self.busy and not self.imported and self.reviewed.isChecked() and bool(self.selection())
                              and not error and (self.mode == 'export' or self.packet.get('can_import', False)))

    def selection_changed(self, *args):
        self.reviewed.setChecked(False)
        self.update_button()

    def commit(self):
        if not self.apply.isEnabled(): return
        from .harness_packages import export_package, import_package
        memory = self.controller.memory; settings = deepcopy(self.controller.current()); selected = self.selection()
        choices = deepcopy(self.conflict_choice.choices)
        if self.mode == 'export':
            filename, _ = QFileDialog.getSaveFileName(self, 'Save Harness package', 'Pandora.pandora-harness.json', 'Pandora Harness (*.pandora-harness.json)')
            if not filename: return
            target = Path(filename)
            if not target.name.endswith('.pandora-harness.json'): target = target.with_name(target.name + '.pandora-harness.json')
            minimum = self.minimum.value() or None
            self.work(lambda: export_package(memory, settings, selected, target,
                expected_snapshot=self.packet['snapshot'], reviewed=True, minimum_context=minimum),
                lambda result, error: self.status.setText(error or 'Exported: ' + str(target)))
            return
        if not self.path: return
        # Import saves inert definitions only. Actual tuning/template activation
        # is queued by the workbench after the current turn/trial boundary.
        def task():
            owner = getattr(self.queue_changes, '__self__', None)
            if owner is not None and hasattr(owner, 'pending_path'):
                from .config import read_json
                if read_json(owner.pending_path, {}):
                    raise ValueError('Review or discard the existing pending Harness changes before importing another package.')
            return import_package(memory, settings, self.path, expected_snapshot=self.packet['snapshot'],
                expected_package_sha256=self.packet['package_sha256'], reviewed=True, selected_ids=selected, conflict_choices=choices)
        def done(result, error):
            self.reviewed.setChecked(False)
            if error: self.status.setText(error); return
            self.imported = True
            if result.get('errors'):
                self.detail.setPlainText(json.dumps(result, ensure_ascii=False, indent=2))
                self.status.setText('Partial import. Saved definitions were retained. Choose the package again to retry.')
                return
            changes = result.get('policy_changes', {}); templates = result.get('template_changes', [])
            if (changes or templates) and self.queue_changes:
                self.queue_changes({'settings': changes, 'baseline': {k: settings.get(k) for k in changes},
                                    'templates': templates})
            self.detail.setPlainText(json.dumps(result, ensure_ascii=False, indent=2))
            self.status.setText(f"Imported {len(result.get('imported', []))} definitions. Skipped {len(result.get('skipped', []))}. "
                + ('Review Pending changes in Kanban.' if changes or templates else 'No task or code was executed.'))
        self.work(task, done)
