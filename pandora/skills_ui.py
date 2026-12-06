"""Explicit user editor for versioned local skills; source is always plain text."""
from __future__ import annotations

import json
from PyQt6.QtCore import Qt, QSignalBlocker, pyqtSignal
from PyQt6.QtGui import QFontDatabase
from PyQt6.QtWidgets import (QDialog, QVBoxLayout, QHBoxLayout, QSplitter, QListWidget,
                            QListWidgetItem, QPlainTextEdit, QPushButton, QLabel,
                            QTabWidget, QWidget, QComboBox)

_OPEN_DIALOGS = set()


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result: raise ValueError('Duplicate JSON field: ' + key)
        result[key] = value
    return result


def _editable(row, revision=None):
    result = {key:row[key] for key in ('id','name','description')}
    result['expected_revision'] = row['revision'] if revision is None else revision
    result['code' if 'code' in row else 'steps'] = row.get('code', row.get('steps'))
    return result


class SkillsDialog(QDialog):
    run_requested = pyqtSignal(dict)

    def __init__(self, memory, parent=None, *, storage_budget=None):
        super().__init__(parent)
        self.memory, self.storage = memory, storage_budget
        self.current_id = None
        self.current = None
        self.dirty = False
        self.drafts = {}
        self.history = []
        self.pending_allocations = []
        self.setWindowTitle('Local skills'); self.resize(900,620)
        self.setStyleSheet('''QPlainTextEdit, QListWidget { background:#111722; color:#E0E7F5;
            border:1px solid #313C51; selection-background-color:#465FA1; padding:8px; }
            QPlainTextEdit { font-family:'Consolas'; }
            QTabWidget::pane { border:1px solid #313C51; background:#111722; }
            QTabBar::tab { background:#1B2230; color:#AEBBD0; padding:8px 14px; border:1px solid #313C51; }
            QTabBar::tab:selected { background:#2E395C; color:#E3E8FF; }
            QSplitter::handle { background:#252D3C; }''')
        layout=QVBoxLayout(self)
        toolbar=QHBoxLayout()
        self.new_button=QPushButton('New'); self.save_button=QPushButton('Save')
        self.run_button=QPushButton('Run'); self.toggle_button=QPushButton('Disable')
        self.reload_button=QPushButton('Refresh'); close=QPushButton('Close')
        for button in (self.new_button,self.save_button,self.run_button,self.toggle_button,self.reload_button): toolbar.addWidget(button)
        toolbar.addStretch(); toolbar.addWidget(close); layout.addLayout(toolbar)
        self.new_button.setToolTip('Start an unsaved skill definition from a template. Give it a unique ID, then Save; creating the draft does not execute it.')
        self.save_button.setToolTip('Save a new immutable revision. expected_revision must match the current version; zero creates a new skill.')
        self.run_button.setToolTip('Run the saved skill through Pandora’s isolated runner and existing permissions. On History, runs the selected historical revision. Save edits first; the skill must be enabled.')
        self.toggle_button.setToolTip('Enable or disable all revisions of this skill. This appends a history revision.')
        self.reload_button.setToolTip('Reload saved skills and revisions. Unsaved drafts are retained while this editor stays open.')
        close.setToolTip('Close the editor. Save any changes first; unsaved drafts are not kept after this window closes.')
        self.list=QListWidget(); self.list.setMinimumWidth(200)
        self.list.setToolTip('Select a saved skill to inspect or edit. Disabled skills remain readable; selecting a skill does not run it.')
        self.tabs=QTabWidget()
        self.editor=QPlainTextEdit(); self.editor.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        self.editor.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        self.editor.setPlaceholderText('Select a skill or choose New.')
        self.editor.setToolTip('JSON metadata plus exactly one of code or steps. This editor never evaluates source.')
        self.tabs.addTab(self.editor,'Definition')
        history_tab=QWidget(); history_layout=QVBoxLayout(history_tab)
        history_bar=QHBoxLayout(); self.versions=QComboBox(); self.restore_button=QPushButton('Edit this version')
        self.versions.setToolTip('Select a saved revision to inspect its definition and provenance. Selecting it does not change the current skill.')
        self.restore_button.setToolTip('Copy this historical definition into the editor. Save creates a new revision; the historical record remains unchanged.')
        history_bar.addWidget(self.versions,1); history_bar.addWidget(self.restore_button); history_layout.addLayout(history_bar)
        self.history_view=QPlainTextEdit(); self.history_view.setReadOnly(True)
        self.history_view.setToolTip('Read-only definition and provenance of the selected historical revision. Use Edit this version to prepare a new revision from it.')
        self.history_view.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        self.history_view.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        history_layout.addWidget(self.history_view); self.tabs.addTab(history_tab,'History')
        splitter=QSplitter(); splitter.addWidget(self.list); splitter.addWidget(self.tabs); splitter.setStretchFactor(1,1)
        layout.addWidget(splitter,1)
        self.status=QLabel(''); self.status.setTextFormat(Qt.TextFormat.PlainText); self.status.setWordWrap(True); layout.addWidget(self.status)
        self.list.currentItemChanged.connect(self._selected)
        self.editor.textChanged.connect(self._changed)
        self.versions.currentIndexChanged.connect(self._history_selected)
        self.tabs.currentChanged.connect(self._buttons)
        self.new_button.clicked.connect(self.new_skill); self.save_button.clicked.connect(self.save_skill)
        self.run_button.clicked.connect(self.run_selected); self.toggle_button.clicked.connect(self.toggle_enabled)
        self.reload_button.clicked.connect(self.refresh); self.restore_button.clicked.connect(self.edit_history)
        close.clicked.connect(self.close)
        for widget in self.findChildren(QWidget):
            if widget.toolTip():
                widget.setToolTipDuration(15000)
        self.refresh()

    def _set_editor(self, text, modified=False):
        blocker=QSignalBlocker(self.editor); self.editor.setPlainText(text); self.editor.document().setModified(modified); self.dirty=modified; del blocker
        self._buttons()

    def _remember_draft(self):
        if self.current_id is not None and self.dirty:
            self.drafts[self.current_id]=self.editor.toPlainText()

    def _buttons(self, *_):
        self.save_button.setEnabled(bool(self.editor.toPlainText().strip()))
        self.toggle_button.setEnabled(self.current is not None and not self.dirty)
        enabled=bool(self.current and self.current.get('current_enabled',self.current.get('enabled')))
        self.run_button.setEnabled(enabled and not self.dirty)
        self.toggle_button.setText('Disable' if enabled else 'Enable')
        self.restore_button.setEnabled(bool(self.history))

    def _changed(self):
        self.editor.document().setModified(True); self.dirty=True
        self._buttons(); self.status.setText('Unsaved changes')

    def refresh(self, selected_id=None):
        self._remember_draft()
        selected_id=selected_id if isinstance(selected_id,str) else self.current_id
        try: rows=self.memory.list_skills(include_disabled=True,limit=200)
        except (ValueError,RuntimeError,OSError) as exc:
            self.status.setText(str(exc)); return
        blocker=QSignalBlocker(self.list); self.list.clear(); selected=None
        for row in rows:
            label=f"{row['name']} · v{row['revision']}" + ('' if row['enabled'] else ' · disabled')
            item=QListWidgetItem(label); item.setData(Qt.ItemDataRole.UserRole,row['id'])
            item.setToolTip(row.get('description','')); self.list.addItem(item)
            if row['id']==selected_id:selected=item
        del blocker
        if selected is not None:self.list.setCurrentItem(selected)
        elif self.list.count():self.list.setCurrentRow(0)
        else:
            self.current=None;self.current_id=None;self.history=[];self.versions.clear();self._set_editor('');self._history_selected(-1)
        self._buttons()

    def _selected(self,item,previous=None):
        if item is None:return
        self._remember_draft()
        identifier=item.data(Qt.ItemDataRole.UserRole)
        try:
            row=self.memory.get_skill(identifier)
            if row is None:raise ValueError('Skill no longer exists.')
            self.current_id=identifier;self.current=row
            self.history=self.memory.skill_history(identifier,limit=100)
            blocker=QSignalBlocker(self.versions);self.versions.clear()
            for version in self.history:
                self.versions.addItem(f"v{version['revision']} · {version['source']} · {version['created_at'][:19]}")
            del blocker;self._history_selected(0)
            text=self.drafts.get(identifier,json.dumps(_editable(row),indent=2,ensure_ascii=False))
            self._set_editor(text,modified=identifier in self.drafts)
            self.status.setText('Unsaved changes' if identifier in self.drafts else row['provenance'])
        except (ValueError,RuntimeError,OSError) as exc:self.status.setText(str(exc))

    def new_skill(self):
        self._remember_draft();self.list.setCurrentRow(-1);self.current_id='';self.current=None;self.history=[]
        self.versions.clear();self.history_view.clear();self.tabs.setCurrentIndex(0)
        value={'id':'new_skill','name':'New skill','description':'','expected_revision':0,
               'code':'function run(context) { return {text: String(2 + 2)}; }'}
        self._set_editor(self.drafts.get('',json.dumps(value,indent=2)),modified=True)
        self.status.setText('Edit, then Save')

    def _memory_size(self):
        total=0
        for path in self.memory.path.parent.glob(self.memory.path.name+'*'):
            try:
                if path.is_file():total+=path.stat().st_size
            except FileNotFoundError:pass
        return total

    def _settle(self):
        if self.storage is None:return
        for token,before in list(self.pending_allocations):
            self.storage.commit(token,max(128*1024,self._memory_size()-before))
            self.pending_allocations.remove((token,before))

    def _write(self,operation):
        self._settle()
        if self.storage is not None:
            before=self._memory_size();token=self.storage.reserve(128*1024**2)
            self.pending_allocations.append((token,before))
        try:return operation()
        finally:self._settle()

    def save_skill(self):
        try:
            value=json.loads(self.editor.toPlainText(),object_pairs_hook=_unique)
            saved=self._write(lambda:self.memory.update_skill(value,source='user'))
            self.drafts.pop(self.current_id,None);self.drafts.pop(saved['id'],None)
            self.editor.document().setModified(False);self.dirty=False;self.current_id=saved['id']
            self.refresh(saved['id']);self.status.setText(f"Saved v{saved['revision']}")
        except (ValueError,RuntimeError,OSError) as exc:self.status.setText(str(exc))

    def toggle_enabled(self):
        if self.current is None:return
        try:
            row=self.current
            result=self._write(lambda:self.memory.set_skill_enabled(row['id'],not row.get('current_enabled',row['enabled']),
                                                                    expected_revision=row['revision'],source='user'))
            self.refresh(row['id']);self.status.setText('Enabled' if result['enabled'] else 'Disabled')
        except (ValueError,RuntimeError,OSError) as exc:self.status.setText(str(exc))

    def run_selected(self):
        if self.current is None or self.dirty:return
        try:
            selected=(self.history[self.versions.currentIndex()] if self.tabs.currentIndex()==1 and
                      0<=self.versions.currentIndex()<len(self.history) else self.current)
            row=self.memory.resolve_skill(selected['id'],selected['revision'])
            self.run_requested.emit({'id':row['id'],'revision':row['revision']})
            self.accept()
        except (ValueError,RuntimeError,OSError) as exc:self.status.setText(str(exc))

    def _history_selected(self,index):
        row=self.history[index] if 0<=index<len(self.history) else {}
        self.history_view.setPlainText(json.dumps(row,indent=2,ensure_ascii=False) if row else '')
        self.restore_button.setEnabled(bool(row))

    def edit_history(self):
        index=self.versions.currentIndex()
        if self.current is None or not 0<=index<len(self.history):return
        self._set_editor(json.dumps(_editable(self.history[index],self.current['revision']),indent=2,ensure_ascii=False),modified=True)
        self.tabs.setCurrentIndex(0);self.status.setText('Save to create a new version')

    def closeEvent(self,event):
        try:self._settle()
        except (ValueError,RuntimeError,OSError):pass  # Persisted reservation reconciles at restart.
        super().closeEvent(event)


def show_skills(memory,parent=None,on_run=None,storage_budget=None):
    dialog=SkillsDialog(memory,parent,storage_budget=storage_budget)
    if on_run is not None:dialog.run_requested.connect(on_run)
    dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose,True)
    _OPEN_DIALOGS.add(dialog)
    dialog.finished.connect(lambda _: _OPEN_DIALOGS.discard(dialog))
    dialog.open()
    return dialog
