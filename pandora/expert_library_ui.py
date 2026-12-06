"""Explicit local library browsing/import; opening the dialog never runs a tool."""
from __future__ import annotations

import json
from pathlib import Path
import threading

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (QComboBox, QDialog, QDialogButtonBox, QFileDialog,
    QHBoxLayout, QLabel, QLineEdit, QListWidget, QMessageBox, QPlainTextEdit,
    QPushButton, QSplitter, QVBoxLayout, QWidget)

from .expert_library import (MAX_PACKAGE_BYTES, import_library, read_library,
                             search_library)


class ExpertLibraryDialog(QDialog):
    """Compact browser for cards, pinned sources and retained historical evidence."""
    import_finished = pyqtSignal(object)

    def __init__(self, memory, parent=None):
        super().__init__(parent)
        self.memory = memory
        self._rows = []
        self._next = None
        self._read_id = None
        self._read_offset = None
        self.import_finished.connect(self._import_finished)
        self.setWindowTitle('Specialist libraries')
        self.resize(1000, 680)
        layout = QVBoxLayout(self)
        note = QLabel('Persistent expertise for printing, clothing and coding. Libraries, source excerpts and saved evidence survive project cleanup and memory resets. Source material is reference data; a saved claim is not independent verification.')
        note.setWordWrap(True); layout.addWidget(note)
        bar = QHBoxLayout()
        self.query = QLineEdit(); self.query.setPlaceholderText('Search topics, materials, printers or procedures')
        self.query.setToolTip('Search retained specialist knowledge. Press Enter or Search; this does not run inference or an online search.')
        self.domain = QComboBox()
        self.domain.setToolTip('Narrow the library search to a topic area. All domains also includes other saved subject areas.')
        for title, value in [('All domains', ''), ('3D printing', '3d_printing'), ('Clothing', 'clothing'), ('Coding', 'coding')]:
            self.domain.addItem(title, value)
        search = QPushButton('Search'); search.clicked.connect(self.refresh)
        search.setToolTip('Refresh matching local knowledge cards for the entered query and selected domain.')
        self.query.returnPressed.connect(self.refresh)
        self.domain.currentIndexChanged.connect(self.refresh)
        bar.addWidget(self.query, 1); bar.addWidget(self.domain); bar.addWidget(search); layout.addLayout(bar)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        self.results = QListWidget(); self.results.currentRowChanged.connect(self.select_card)
        self.results.setToolTip('Select a knowledge card, then use the reference selector to inspect its sources, evidence and revisions.')
        splitter.addWidget(self.results)
        right = QWidget(); detail = QVBoxLayout(right); detail.setContentsMargins(0, 0, 0, 0)
        self.references = QComboBox(); self.references.currentIndexChanged.connect(self.select_reference)
        self.references.setToolTip('Choose the selected card, its library history, a retained source excerpt or saved supporting evidence.')
        detail.addWidget(self.references)
        self.content = QPlainTextEdit(); self.content.setReadOnly(True); detail.addWidget(self.content, 1)
        self.content.setToolTip('Read the selected knowledge card, source or evidence with provenance. Read next page appends any remaining text; browsing does not execute procedures.')
        self.more_text = QPushButton('Read next page'); self.more_text.clicked.connect(self.next_page); detail.addWidget(self.more_text)
        self.more_text.setToolTip('Append the next page of the selected record. Enabled only when more text remains.')
        splitter.addWidget(right); splitter.setSizes([330, 650]); layout.addWidget(splitter, 1)
        self.status = QLabel(); self.status.setWordWrap(True); layout.addWidget(self.status)
        footer = QHBoxLayout()
        self.more_results = QPushButton('More results'); self.more_results.clicked.connect(self.next_results)
        self.more_results.setToolTip('Append the next page of matching cards without replacing the current results.')
        self.import_button = QPushButton('Import library package…'); self.import_button.clicked.connect(self.import_package)
        self.import_button.setToolTip('Validate and import a local library JSON package (up to 4 MiB) as retained expertise. This writes knowledge and provenance, not executable tools.')
        close = QDialogButtonBox(QDialogButtonBox.StandardButton.Close); close.rejected.connect(self.reject)
        footer.addWidget(self.more_results); footer.addWidget(self.import_button); footer.addStretch(); footer.addWidget(close); layout.addLayout(footer)
        for widget in self.findChildren(QWidget):
            if widget.toolTip():
                widget.setToolTipDuration(15000)
        self.refresh()

    def _error(self, exc):
        self.status.setText('Library read failed: ' + str(exc))
        self.more_results.setEnabled(False); self.more_text.setEnabled(False)

    def refresh(self, *_):
        self._rows = []; self.results.clear(); self.content.clear(); self.references.clear()
        self._search(0)

    def _search(self, offset):
        try:
            result = search_library(self.query.text(), memory=self.memory, domain=self.domain.currentData(),
                                    limit=10, offset=offset, max_chars=20000)
            self._rows.extend(result['rows'])
            for row in result['rows']:
                self.results.addItem(f'{row["title"]}\n{row["library_id"]} · {row["kind"]} · {row["status"]}')
            self._next = result['next_offset']; self.more_results.setEnabled(self._next is not None)
            self.status.setText(f'{result["total_matches"]} matching cards. Select a card, then its sources or evidence. Nothing is executed by this browser.')
            if self.results.currentRow() < 0 and self._rows: self.results.setCurrentRow(0)
        except (OSError, ValueError, RuntimeError) as exc:
            self._error(exc)

    def next_results(self):
        if self._next is not None: self._search(self._next)

    def select_card(self, index):
        if not 0 <= index < len(self._rows): return
        row = self._rows[index]
        self.references.blockSignals(True); self.references.clear()
        self.references.addItem('Card and provenance', row['id'] + ':' + str(row['revision']))
        self.references.addItem('Library and revision history', row['library_id'])
        for key, title in (('source_ids', 'Source'), ('evidence_ids', 'Evidence')):
            for identifier in row[key]: self.references.addItem(title + ': ' + identifier.split(':')[2], identifier)
        self.references.blockSignals(False)
        self.select_reference(0)

    def select_reference(self, index):
        identifier = self.references.itemData(index)
        if not identifier: return
        self._read_id = identifier; self.content.clear(); self._read(0)

    def _read(self, offset):
        try:
            result = read_library(self._read_id, memory=self.memory, offset=offset, max_chars=8000)
            if not result.get('found'):
                self.content.setPlainText('The referenced record is unavailable.'); return
            text = result['content']
            if result['source_complete']:
                value = json.loads(text)
                # Human-readable content first; retain all metadata below it.
                if 'title' in value:
                    parts = [value.pop('title')]
                    for key in ('summary', 'content', 'excerpt'):
                        if key in value: parts.append(str(value.pop(key)))
                    text = '\n\n'.join(parts) + '\n\nProvenance and applicability\n' + json.dumps(value, ensure_ascii=False, indent=2)
                else:
                    text = json.dumps(value, ensure_ascii=False, indent=2)
            if offset: self.content.insertPlainText(text)
            else: self.content.setPlainText(text)
            self._read_offset = result.get('next_offset'); self.more_text.setEnabled(self._read_offset is not None)
        except (OSError, ValueError, RuntimeError) as exc:
            self._error(exc)

    def next_page(self):
        if self._read_offset is not None: self._read(self._read_offset)

    def import_package(self):
        path, _ = QFileDialog.getOpenFileName(self, 'Import a specialist library package', '', 'Library JSON (*.json)')
        if not path: return
        self.import_button.setEnabled(False)
        self.status.setText('Reading and validating the library package…')
        def work():
            try:
                source = Path(path)
                if source.stat().st_size > MAX_PACKAGE_BYTES: raise ValueError('Library import exceeds 4 MiB.')
                package = json.loads(source.read_text('utf8'))
                result = import_library(package, memory=self.memory, actor='user')
            except (OSError, ValueError, RuntimeError) as exc:
                result = {'error': str(exc)}
            try:
                self.import_finished.emit(result)
            except RuntimeError:
                pass  # The owner closed the browser while the atomic save finished.
        threading.Thread(target=work, name='expert-library-import', daemon=True).start()

    def _import_finished(self, result):
        self.import_button.setEnabled(True)
        if 'error' in result:
            QMessageBox.warning(self, 'Library import failed', result['error'])
            return
        try:
            self.refresh()
            self.status.setText(f'Saved {result["library_id"]}, revision {result["revision"]}. {result["counts"]["cards"]} cards; graph projection {result["projection"]}.')
        except (OSError, ValueError, RuntimeError) as exc:
            QMessageBox.warning(self, 'Library import failed', str(exc))


def show_expert_libraries(memory, parent=None):
    dialog = ExpertLibraryDialog(memory, parent)
    dialog.exec()
    return dialog
