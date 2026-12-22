"""Reviewed project examples; file work runs off the GUI thread, never inference."""
from copy import deepcopy
import json
from pathlib import Path
from threading import Thread

from PyQt6.QtCore import Qt, pyqtSignal, QSignalBlocker, QUrl
from PyQt6.QtGui import QDesktopServices
from PyQt6.QtWidgets import (QApplication, QWidget, QDialog, QVBoxLayout, QHBoxLayout, QFormLayout,
    QComboBox, QLineEdit, QLabel, QTabWidget, QPlainTextEdit, QTreeWidget, QTreeWidgetItem,
    QSplitter, QCheckBox, QPushButton, QFileDialog, QInputDialog, QProgressBar)

ROLE = Qt.ItemDataRole.UserRole


def _size(value):
    if not isinstance(value, (int, float)): return ''
    for unit in ('B', 'KiB', 'MiB', 'GiB'):
        if value < 1024 or unit == 'GiB': return f'{value:,.0f} {unit}'
        value /= 1024


class ProjectExampleDialog(QDialog):
    completed = pyqtSignal(int, object, str)

    def __init__(self, controller, *, mode='export', project_id=None, queue_changes=None):
        super().__init__(controller.window)
        if mode not in {'export', 'import'}: raise ValueError('Unknown project sharing mode.')
        self.controller = controller; self.mode = mode; self.queue_changes = queue_changes
        self.project_id = project_id; self.packet = {}; self.path = None; self.result = None
        self.extra_files = []; self.busy = False; self.ticket = 0; self.callbacks = {}
        self.setWindowTitle('Export Project as Example' if mode == 'export' else 'Import Project Example')
        self.resize(1060, 740); self.setMinimumSize(720, 500)
        layout = QVBoxLayout(self); layout.setContentsMargins(18, 16, 18, 16); layout.setSpacing(10)
        header = QHBoxLayout()
        self.projects = QComboBox(); self.projects.setMinimumContentsLength(26)
        self.projects.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.projects.setToolTip('Choose the saved task to share. Export does not pause or change its work.')
        self.package_name = QLabel('Choose a project example'); self.package_name.setWordWrap(True)
        header.addWidget(self.projects if mode == 'export' else self.package_name, 1)
        self.refresh = QPushButton('Refresh' if mode == 'export' else 'Choose file…')
        self.refresh.setToolTip('Refresh after files, definitions or the package change.')
        self.refresh.clicked.connect(self.reload); header.addWidget(self.refresh); layout.addLayout(header)
        self.notice = QLabel('Selected content is copied unchanged. Review it before sharing.' if mode == 'export'
            else 'Review the contents. Import does not start the agent or run code.')
        self.notice.setWordWrap(True); self.notice.setObjectName('ExampleHint'); layout.addWidget(self.notice)
        self.tabs = QTabWidget(); layout.addWidget(self.tabs, 1)
        prompt_page = QWidget(); prompt_layout = QVBoxLayout(prompt_page); prompt_layout.setContentsMargins(12, 12, 12, 12)
        self.name = QLineEdit(); self.name.setPlaceholderText('Example name')
        self.name.setToolTip('A short name for this reusable project example.')
        form = QFormLayout(); form.addRow('Name', self.name); prompt_layout.addLayout(form)
        self.prompt = QPlainTextEdit(); self.prompt.setPlaceholderText('The request another user can give their agent…')
        self.prompt.setToolTip('The complete starting prompt. Export preserves your text; it does not summarize or redact it.')
        prompt_layout.addWidget(self.prompt, 1)
        prompt_footer = QHBoxLayout(); self.copy = QPushButton('Copy prompt'); self.copy.clicked.connect(self.copy_prompt)
        self.copy.setToolTip('Copy the visible prompt. Nothing is submitted to the agent.')
        prompt_footer.addWidget(self.copy); self.open_files = QPushButton('Open files'); self.open_files.hide()
        self.open_files.clicked.connect(self.show_files); prompt_footer.addWidget(self.open_files)
        prompt_footer.addStretch(); prompt_layout.addLayout(prompt_footer)
        self.tabs.addTab(prompt_page, 'Prompt')
        self.tabs.setTabToolTip(0, 'The example name and the full starting request.')
        contents = QWidget(); contents_layout = QVBoxLayout(contents)
        tools = QHBoxLayout(); self.filter_box = QLineEdit(); self.filter_box.setPlaceholderText('Filter contents…')
        self.filter_box.setClearButtonEnabled(True); self.filter_box.textChanged.connect(self.filter_items)
        tools.addWidget(self.filter_box, 1)
        self.add_files = QPushButton('Files…'); self.add_folder = QPushButton('Folder…'); self.add_vm = QPushButton('Sandbox…')
        self.add_files.setToolTip('Add explicit local files unchanged, including any sensitive text they contain.')
        self.add_folder.setToolTip('Add a whole local folder. All regular files are included; no filename or content filtering.')
        self.add_vm.setToolTip('Add files or a folder from the agent sandbox using an exact /work/ or /data/ path.')
        for button in (self.add_files, self.add_folder, self.add_vm):
            tools.addWidget(button); button.setVisible(mode == 'export')
        self.add_files.clicked.connect(self.choose_files); self.add_folder.clicked.connect(self.choose_folder)
        self.add_vm.clicked.connect(self.choose_vm); contents_layout.addLayout(tools)
        split = QSplitter(Qt.Orientation.Horizontal); split.setChildrenCollapsible(False)
        self.items = QTreeWidget(); self.items.setHeaderLabels(['Content', 'Type / size'])
        self.items.setRootIsDecorated(True); self.items.setAlternatingRowColors(True); self.items.setColumnWidth(0, 420)
        self.items.setToolTip('Check the exact components to include. Filtering this view does not change your selection.')
        self.items.itemChanged.connect(self.changed); self.items.currentItemChanged.connect(self.inspect)
        self.detail = QPlainTextEdit(); self.detail.setReadOnly(True)
        self.detail.setPlaceholderText('Select an item to inspect its definition or file receipt.')
        split.addWidget(self.items); split.addWidget(self.detail); split.setSizes([590, 350])
        contents_layout.addWidget(split, 1)
        from .harness_import_conflicts_ui import ImportConflictChoice
        self.conflict_choice = ImportConflictChoice(self); contents_layout.addWidget(self.conflict_choice)
        self.conflict_choice.changed.connect(self.changed)
        self.counts = QLabel(); self.counts.setObjectName('ExampleHint'); contents_layout.addWidget(self.counts)
        self.tabs.addTab(contents, 'Contents'); self.tabs.setTabToolTip(1, 'Full definitions and file inventory; selection is explicit.')
        self.requirements = QPlainTextEdit(); self.requirements.setReadOnly(True)
        self.tabs.addTab(self.requirements, 'Requirements')
        self.tabs.setTabToolTip(2, 'Required tools, compatibility, file locations and import behavior.')
        self.reviewed = QCheckBox('I reviewed the selected contents.'); self.reviewed.toggled.connect(self.update_button)
        self.reviewed.setToolTip('No automatic privacy filter is applied. Selected files, prompts and definitions may contain credentials or personal data.')
        layout.addWidget(self.reviewed)
        self.conflict_status = QLabel(); self.conflict_status.setWordWrap(True); layout.addWidget(self.conflict_status)
        self.status = QLabel(); self.status.setWordWrap(True); self.status.setObjectName('ExampleHint'); layout.addWidget(self.status)
        footer = QHBoxLayout(); self.progress = QProgressBar(); self.progress.setRange(0, 0)
        self.progress.setMaximumWidth(170); self.progress.setTextVisible(False); self.progress.hide()
        footer.addWidget(self.progress); footer.addStretch(); self.apply = QPushButton('Export example' if mode == 'export' else 'Import example')
        self.apply.setObjectName('ExamplePrimary'); self.apply.clicked.connect(self.commit); footer.addWidget(self.apply)
        self.close_button = QPushButton('Close'); self.close_button.clicked.connect(self.reject); footer.addWidget(self.close_button)
        layout.addLayout(footer)
        for label in (self.status, self.package_name, self.conflict_status):
            label.setTextFormat(Qt.TextFormat.PlainText)
        self.name.setReadOnly(mode == 'import'); self.prompt.setReadOnly(mode == 'import')
        self.projects.currentIndexChanged.connect(self.load_project)
        self.name.textChanged.connect(self.changed); self.prompt.textChanged.connect(self.changed)
        self.completed.connect(self.done_work, Qt.ConnectionType.QueuedConnection)
        self.setStyleSheet('QDialog{background:#0f141c;color:#dce6f4;} QLabel,QCheckBox{color:#dce6f4;}'
            '#ExampleHint{color:#9eb0c9;} QLineEdit,QComboBox,QPlainTextEdit,QTreeWidget{background:#111923;color:#e0e8f3;'
            'border:1px solid #34445b;border-radius:5px;padding:5px;selection-background-color:#293c57;}'
            'QTreeWidget{alternate-background-color:#152030;} QHeaderView::section{background:#182333;color:#c6d5e8;padding:6px;border:0;}'
            'QPushButton{background:#233149;color:#e2eaf8;border:1px solid #41516b;border-radius:5px;padding:7px 12px;}'
            'QPushButton:hover{background:#334766;} QPushButton:disabled{color:#6d7a8d;background:#1c2330;}'
            '#ExamplePrimary{background:#713345;border-color:#a14e65;} QTabWidget::pane{border:1px solid #293444;}'
            'QTabBar::tab{background:#182231;color:#c6d5e8;padding:8px 14px;} QTabBar::tab:selected{background:#293c57;color:white;}'
            'QSplitter::handle{background:#26364c;} QToolTip{color:#eef3fa;background:#24334a;border:1px solid #596b88;padding:6px;}')
        self.update_button(); self.reload()

    def reject(self):
        if self.busy:
            self.status.setText('Finishing the current file operation…'); return
        super().reject()

    def work(self, task, callback):
        self.ticket += 1; ticket = self.ticket; self.callbacks[ticket] = callback
        self.busy = True; self.status.setText('Loading…'); self._busy_controls(); self.update_button()
        def run():
            result, error = None, ''
            try: result = task()
            except Exception as exc: error = str(exc)
            try: self.completed.emit(ticket, result, error)
            except RuntimeError: pass
        Thread(target=run, name='Pandora project example', daemon=True).start()

    def _busy_controls(self):
        self.progress.setVisible(self.busy)
        for widget in (self.projects, self.refresh, self.add_files, self.add_folder, self.add_vm,
                       self.name, self.prompt, self.items, self.reviewed, self.close_button, self.conflict_choice):
            widget.setEnabled(not self.busy)

    def done_work(self, ticket, result, error):
        self.busy = False; self._busy_controls()
        callback = self.callbacks.pop(ticket, None)
        try:
            if callback: callback(result, error)
        except Exception as exc: self.status.setText(str(exc))
        self.update_button()

    def reload(self):
        if self.busy: return
        from . import project_examples as service
        if self.mode == 'import':
            filename, _ = QFileDialog.getOpenFileName(self, 'Import project example', '',
                'Pandora Project (*.pandora-project.zip);;ZIP files (*.zip)')
            if not filename: return
            self.path = Path(filename); settings = deepcopy(self.controller.current())
            self.work(lambda: service.preview_import(self.controller.memory, settings, self.path), self.loaded)
            return
        def loaded(rows, error):
            if error: self.loaded(None, error); return
            with QSignalBlocker(self.projects):
                previous = self.projects.currentData() or self.project_id
                self.projects.clear()
                for row in rows:
                    self.projects.addItem(row.get('title') or row['id'], row['id'])
                    self.projects.setItemData(self.projects.count()-1, row.get('title') or row['id'], Qt.ItemDataRole.ToolTipRole)
                if self.projects.count(): self.projects.setCurrentIndex(max(0, self.projects.findData(previous)))
            if self.projects.count(): self.load_project()
            else:
                self.loaded(None, 'No saved project to export.')
        self.work(lambda: service.project_choices(self.controller.memory), loaded)

    def load_project(self, *args):
        if self.busy or self.mode != 'export' or not self.projects.currentData(): return
        from .project_examples import export_inventory
        self.extra_files = []; self.packet = {}; self.reviewed.setChecked(False)
        self.project_id = self.projects.currentData(); settings = deepcopy(self.controller.current())
        self.work(lambda: export_inventory(self.controller.memory, settings, self.project_id), self.loaded)

    def loaded(self, packet, error):
        self.result = None; self.open_files.hide(); self.reviewed.setChecked(False)
        self.packet = {}; self.conflict_choice.reset(); self.detail.clear()
        self.items.clear(); self.requirements.clear()
        with QSignalBlocker(self.name), QSignalBlocker(self.prompt):
            self.name.clear(); self.prompt.clear()
        if self.path: self.package_name.setText(self.path.name)
        if error:
            self.status.setText(error); return
        self.packet = packet
        with QSignalBlocker(self.name), QSignalBlocker(self.prompt):
            self.name.setText(packet.get('name', '')); self.prompt.setPlainText(packet.get('start_prompt', ''))
        self.requirements.setPlainText(json.dumps({key: packet[key] for key in
            ('requirements', 'warnings', 'problems', 'incompatible', 'file_mapping', 'destination',
             'workspace_roots_skipped') if packet.get(key)}, ensure_ascii=False, indent=2))
        permitted = packet.get('can_import' if self.mode == 'import' else 'can_export', True)
        self.populate(); self.status.setText('Review the prompt and contents.' if permitted
            else 'Requirements need attention. See Requirements.')
        if permitted and packet.get('workspace_roots_skipped'):
            self.status.setText('Whole workspaces excluded. Use Contents → Sandbox to add any other files or folders.')

    def populate(self):
        with QSignalBlocker(self.items):
            self.items.clear()
            for title, category, rows in (
                ('Workflows, skills & tuning', 'definition', self.packet.get('definitions', [])),
                ('Project files', 'file', self.packet.get('files', [])), ('Added files', 'extra', self.extra_files)):
                if not rows: continue
                group = QTreeWidgetItem([title, str(len(rows))]); self.items.addTopLevelItem(group); group.setExpanded(True)
                group.setFlags(group.flags() | Qt.ItemFlag.ItemIsAutoTristate | Qt.ItemFlag.ItemIsUserCheckable)
                for row in rows:
                    label = row.get('name') or row.get('path') or row.get('archive_path') or row.get('id', 'File')
                    secondary = row.get('kind', '') if category == 'definition' else _size(row.get('bytes'))
                    if row.get('unavailable'): secondary = 'Unavailable'
                    item = QTreeWidgetItem([str(label), str(secondary)]); group.addChild(item)
                    item.setData(0, ROLE, {'category': category, 'row': row})
                    status = row.get('status', '')
                    if self.mode == 'import' and category != 'definition':
                        item.setToolTip(0, 'Included in the isolated project folder unchanged.'); continue
                    if self.mode == 'import' and status in {'incompatible', 'identical', 'excluded'}:
                        item.setText(1, status); item.setToolTip(0, row.get('reason', status)); continue
                    item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                    item.setCheckState(0, Qt.CheckState.Checked if row.get('default_selected', True) else Qt.CheckState.Unchecked)
                    item.setToolTip(0, str(row.get('unavailable') or row.get('path') or row.get('description') or label))
        self.filter_items(); self.update_button()

    def rows(self):
        for index in range(self.items.topLevelItemCount()):
            group = self.items.topLevelItem(index)
            for child in range(group.childCount()): yield group.child(child)

    def selection(self, category):
        return [item.data(0, ROLE)['row'] for item in self.rows()
            if item.data(0, ROLE)['category'] == category and item.checkState(0) == Qt.CheckState.Checked]

    def changed(self, *args):
        self.reviewed.setChecked(False); self.update_button()

    def update_button(self, *args):
        from .harness_import_conflicts_ui import selection_error
        error = selection_error(self.packet.get('definition_preview'), [r['id'] for r in self.selection('definition')],
                                self.conflict_choice.choices) if self.mode == 'import' else ''
        self.conflict_status.setText(error); self.conflict_status.setVisible(bool(error))
        self.apply.setEnabled(not self.busy and bool(self.packet) and self.reviewed.isChecked()
            and bool(self.name.text().strip()) and bool(self.prompt.toPlainText().strip()) and self.result is None
            and not error
            and (self.packet.get('can_export', True) if self.mode == 'export' else self.packet.get('can_import', False)))
        self.copy.setEnabled(not self.busy and bool(self.prompt.toPlainText()))
        definitions = len(self.selection('definition'))
        files = self.selection('file') + self.selection('extra') if self.mode == 'export' else self.packet.get('files', [])
        self.counts.setText(f'{definitions} definitions · {len(files)} files · {_size(sum(r.get("bytes", 0) for r in files))}')

    def filter_items(self, *args):
        needle = self.filter_box.text().casefold()
        for index in range(self.items.topLevelItemCount()):
            group = self.items.topLevelItem(index); visible = False
            for child in range(group.childCount()):
                item = group.child(child); hidden = needle not in (item.text(0) + ' ' + item.text(1)).casefold()
                item.setHidden(hidden); visible |= not hidden
            group.setHidden(not visible)

    def inspect(self, item, previous=None):
        content = item.data(0, ROLE) if item else None
        self.conflict_choice.inspect(content['row'] if content and self.mode == 'import' else None)
        self.detail.setPlainText(json.dumps(content['row'], ensure_ascii=False, indent=2, default=str) if content else '')

    def _extras_loaded(self, rows, error):
        if error: self.status.setText(error); return
        checked = {item.data(0, ROLE)['row']['id']: item.checkState(0) == Qt.CheckState.Checked for item in self.rows()}
        known = {row['id'] for row in self.extra_files}
        self.extra_files.extend(row for row in rows if row['id'] not in known)
        for row in [*self.packet.get('definitions', []), *self.packet.get('files', []), *self.extra_files]:
            if row['id'] in checked: row['default_selected'] = checked[row['id']]
        self.reviewed.setChecked(False); self.populate(); self.status.setText('Added files unchanged. Review the complete inventory.')
        self.tabs.setCurrentIndex(1)

    def choose_files(self):
        filenames, _ = QFileDialog.getOpenFileNames(self, 'Add files', '', 'All files (*)')
        if filenames: self.load_extra(filenames)

    def choose_folder(self):
        folder = QFileDialog.getExistingDirectory(self, 'Add complete folder')
        if folder: self.load_extra([folder])

    def load_extra(self, paths):
        if self.busy: return
        from .project_examples import preview_extra_files
        self.work(lambda: preview_extra_files(paths), self._extras_loaded)

    def choose_vm(self):
        if self.busy: return
        path, accepted = QInputDialog.getText(self, 'Add sandbox files', 'File or folder (/work/… or /data/…)')
        if accepted and path.strip():
            from .project_examples import preview_workspace_files
            self.work(lambda: preview_workspace_files(self.controller.memory, [path.strip()]), self._extras_loaded)

    def commit(self):
        if not self.apply.isEnabled(): return
        from . import project_examples as service
        settings = deepcopy(self.controller.current()); memory = self.controller.memory
        definitions = [row['id'] for row in self.selection('definition')]
        choices = deepcopy(self.conflict_choice.choices)
        if self.mode == 'export':
            filename, _ = QFileDialog.getSaveFileName(self, 'Export project example', 'Project.pandora-project.zip',
                'Pandora Project (*.pandora-project.zip)')
            if not filename: return
            destination = Path(filename)
            if not destination.name.endswith('.pandora-project.zip'): destination = destination.with_name(destination.name + '.pandora-project.zip')
            values = dict(project_id=self.project_id, expected_snapshot=self.packet['snapshot'], name=self.name.text(),
                start_prompt=self.prompt.toPlainText(), definition_ids=definitions,
                file_ids=[row['id'] for row in self.selection('file')], extra_files=deepcopy(self.selection('extra')),
                reviewed_inventory=deepcopy(self.packet), reviewed=True)
            self.work(lambda: service.export_example(memory, settings, destination, **values),
                lambda result, error: self.exported(result, error, destination)); return
        path = self.path; packet = self.packet
        def task():
            owner = getattr(self.queue_changes, '__self__', None)
            if owner is not None and hasattr(owner, 'pending_path'):
                from .config import read_json
                if read_json(owner.pending_path, {}):
                    raise ValueError('Review or discard the pending Harness changes before importing another package.')
            return service.import_example(memory, settings, path, expected_package_sha256=packet['package_sha256'],
                expected_snapshot=packet['snapshot'], definition_ids=definitions, reviewed=True, conflict_choices=choices)
        self.work(task, lambda result, error: self.imported(result, error, settings))

    def exported(self, result, error, destination):
        if error: self.reviewed.setChecked(False); self.status.setText(error); return
        self.result = result; self.status.setText('Exported: ' + str(destination))

    def imported(self, result, error, settings):
        if error: self.reviewed.setChecked(False); self.status.setText(error); return
        self.reviewed.setChecked(False)
        if result.get('errors') or result.get('status') == 'partial':
            self.result = result
            self.open_files.setVisible(bool(result.get('folder')))
            self.status.setText('Import incomplete. See Requirements before retrying.')
            self.requirements.setPlainText(json.dumps(result, ensure_ascii=False, indent=2, default=str)); self.tabs.setCurrentIndex(2); return
        self.result = result
        changes, templates = result.get('policy_changes', {}), result.get('template_changes', [])
        if (changes or templates) and self.queue_changes:
            self.queue_changes({'settings': changes, 'baseline': {key: settings.get(key) for key in changes}, 'templates': templates})
        self.prompt.setPlainText(result.get('suggested_prompt') or result.get('start_prompt') or self.prompt.toPlainText())
        self.open_files.setVisible(bool(result.get('folder')))
        self.status.setText('Imported. Review permissions and enable any new skills, then copy the prompt when ready.')
        self.requirements.setPlainText(json.dumps(result, ensure_ascii=False, indent=2, default=str)); self.tabs.setCurrentIndex(0)

    def copy_prompt(self):
        QApplication.clipboard().setText(self.prompt.toPlainText())
        self.status.setText('Prompt copied. Nothing was started.')

    def show_files(self):
        if self.result and self.result.get('folder'):
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.result['folder'])))
