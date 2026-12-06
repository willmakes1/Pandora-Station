"""Plain-text creator library; exports never execute or publish their content."""
from PyQt6.QtCore import Qt, QUrl
from PyQt6.QtGui import QDesktopServices
from PyQt6.QtWidgets import (QApplication, QDialog, QVBoxLayout, QHBoxLayout,
                            QLineEdit, QPushButton, QListWidget, QListWidgetItem,
                            QPlainTextEdit, QSplitter, QLabel, QWidget)

from .drafts import list_drafts, get_draft, previous_draft, export_draft, export_folder

_OPEN_DIALOGS = set()


class DraftsDialog(QDialog):
    def __init__(self, memory, parent=None, *, storage_budget=None):
        super().__init__(parent)
        self.memory, self.storage = memory, storage_budget
        self.offset, self.current_id = 0, None
        self.setWindowTitle('Drafts'); self.resize(900, 600)
        self.setStyleSheet('QPlainTextEdit, QListWidget, QLineEdit {background:#111722;color:#E0E7F5;'
                          'border:1px solid #313C51;selection-background-color:#465FA1;padding:8px;}')
        layout = QVBoxLayout(self)
        search_row = QHBoxLayout()
        self.search = QLineEdit(); self.search.setPlaceholderText('Search drafts'); self.search.setMaxLength(300)
        self.search.setToolTip('Search saved text and image-prompt drafts. Press Enter or Search; this does not send a prompt or run a model.')
        self.search.returnPressed.connect(self.refresh)
        refresh = QPushButton('Search'); refresh.clicked.connect(self.refresh)
        refresh.setToolTip('Reload matching saved drafts. Leave the search blank to browse the library.')
        search_row.addWidget(self.search, 1); search_row.addWidget(refresh); layout.addLayout(search_row)
        split = QSplitter(); self.items = QListWidget(); self.preview = QPlainTextEdit(); self.preview.setReadOnly(True)
        self.items.setToolTip('Select a saved draft to read its exact text. Browsing does not publish or execute its content.')
        self.preview.setToolTip('Read-only text of the selected draft. Copy sends it to the clipboard; Export saves a local text file.')
        for widget in (self.items, self.preview):
            widget.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn); split.addWidget(widget)
        split.setStretchFactor(1, 2); layout.addWidget(split, 1)
        self.items.currentItemChanged.connect(self.selected)
        buttons = QHBoxLayout()
        self.more = QPushButton('Load more'); self.more.clicked.connect(self.load_more)
        self.more.setToolTip('Append the next page of drafts matching the current search.')
        self.copy = QPushButton('Copy'); self.copy.clicked.connect(self.copy_selected)
        self.copy.setToolTip('Copy the selected draft’s complete saved text to the clipboard, leaving the original unchanged.')
        self.export = QPushButton('Export .txt'); self.export.clicked.connect(self.export_selected)
        self.export.setToolTip('Save exact text in Pandora’s draft_exports folder. Existing edited files are preserved.')
        self.previous = QPushButton('Previous version'); self.previous.clicked.connect(self.show_previous)
        self.previous.setToolTip('Open the unchanged draft this revision was based on.')
        folder = QPushButton('Open folder'); folder.clicked.connect(self.open_folder)
        folder.setToolTip('Open Pandora’s draft_exports folder in the file browser. Export a draft first if the folder does not exist.')
        for button in (self.more, self.copy, self.export, self.previous, folder): buttons.addWidget(button)
        buttons.addStretch(); layout.addLayout(buttons)
        self.status = QLabel(); self.status.setTextFormat(Qt.TextFormat.PlainText); self.status.setWordWrap(True)
        layout.addWidget(self.status); self.selected(None); self.refresh()
        for widget in self.findChildren(QWidget):
            if widget.toolTip():
                widget.setToolTipDuration(15000)

    def refresh(self):
        self.offset = 0; self.active_query = self.search.text(); self.items.clear(); self.load_more()

    def load_more(self):
        if self.offset is None: return
        try:
            page = list_drafts(self.memory, query=self.active_query, offset=self.offset, limit=50)
            shown = {self.items.item(index).data(Qt.ItemDataRole.UserRole) for index in range(self.items.count())}
            for row in page['rows']:
                if row['id'] in shown: continue
                item = QListWidgetItem(row['title'] or 'Untitled'); item.setData(Qt.ItemDataRole.UserRole, row['id'])
                item.setToolTip(row['updated_at'] + ' · ' + row['kind'] + (' · revision' if row.get('revises') else '')); self.items.addItem(item)
            self.offset = page['next_offset']; self.more.setEnabled(self.offset is not None)
            self.status.setText(f'{self.items.count()} drafts' + (' · more history available' if self.offset is not None else ''))
            if self.items.currentRow() < 0 and self.items.count(): self.items.setCurrentRow(0)
        except (ValueError, RuntimeError, OSError) as exc: self.status.setText(str(exc))

    def selected(self, item, previous=None):
        self.current_id = item.data(Qt.ItemDataRole.UserRole) if item else None
        try:
            row = get_draft(self.memory, self.current_id)
            self.preview.setPlainText(row['text'] if row else '')
            self.copy.setEnabled(bool(row)); self.export.setEnabled(bool(row))
            self.previous.setEnabled(bool(row and row.get('revises')))
        except (ValueError, RuntimeError, OSError) as exc:
            self.preview.clear(); self.copy.setEnabled(False); self.export.setEnabled(False); self.previous.setEnabled(False); self.status.setText(str(exc))

    def show_previous(self):
        try:
            row = previous_draft(self.memory, self.current_id)
            for index in range(self.items.count()):
                item = self.items.item(index)
                if item.data(Qt.ItemDataRole.UserRole) == row['id']:
                    self.items.setCurrentItem(item); return
            # A parent may be outside the current search/page. Add only that
            # exact observed record without silently changing the search query.
            item = QListWidgetItem(row['title'] or 'Untitled')
            item.setData(Qt.ItemDataRole.UserRole, row['id'])
            item.setToolTip('Previous version · ' + row['updated_at'])
            self.items.addItem(item); self.items.setCurrentItem(item)
            self.status.setText('Previous version')
        except (ValueError, RuntimeError, OSError) as exc: self.status.setText(str(exc))

    def copy_selected(self):
        try:
            row = get_draft(self.memory, self.current_id)
            if row is None: raise ValueError('This draft is no longer available.')
            QApplication.clipboard().setText(row['text']); self.status.setText('Copied')
        except (ValueError, RuntimeError, OSError) as exc: self.status.setText(str(exc))

    def export_selected(self):
        try:
            result = export_draft(self.memory, self.current_id, storage_budget=self.storage)
            self.status.setText(('Already exported: ' if result['reused'] else 'Saved: ') + result['path'])
        except (ValueError, RuntimeError, OSError) as exc: self.status.setText(str(exc))

    def open_folder(self):
        try:
            folder = export_folder(self.memory)
            if not folder.exists(): raise ValueError('Export a draft first.')
            if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder))): raise ValueError('Could not open the export folder.')
        except (ValueError, RuntimeError, OSError) as exc: self.status.setText(str(exc))


def show_drafts(memory, parent=None, *, storage_budget=None):
    dialog = DraftsDialog(memory, parent, storage_budget=storage_budget)
    dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
    _OPEN_DIALOGS.add(dialog); dialog.finished.connect(lambda _: _OPEN_DIALOGS.discard(dialog))
    dialog.show()
    return dialog
