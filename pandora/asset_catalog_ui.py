"""Search saved workspace identities without opening files or resuming projects."""
from threading import Thread
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (QDialog, QVBoxLayout, QHBoxLayout, QLineEdit, QPushButton,
                             QLabel, QTableWidget, QTableWidgetItem, QHeaderView,
                             QSplitter, QTextBrowser, QApplication, QCheckBox)
from html import escape


class AssetsDialog(QDialog):
    loaded = pyqtSignal(object, str)

    def __init__(self, memory, parent=None):
        super().__init__(parent)
        self.memory = memory
        self.offset = 0; self.next_offset = None; self.rows = []; self.busy = False
        self.setWindowTitle('Saved assets')
        available = QApplication.primaryScreen().availableGeometry()
        self.resize(min(960, max(640, available.width() - 80)), min(620, max(420, available.height() - 100)))
        layout = QVBoxLayout(self)
        top = QHBoxLayout()
        self.query = QLineEdit(); self.query.setPlaceholderText('Search files, projects or tool operations')
        self.query.setToolTip('Search compact Kuzu records. File contents remain in the workspace; searching does not activate old projects.')
        self.search = QPushButton('Search'); self.search.clicked.connect(self.start)
        self.query.returnPressed.connect(self.start)
        top.addWidget(self.query, 1); top.addWidget(self.search); layout.addLayout(top)
        self.archived = QCheckBox('Include archived work')
        self.archived.setToolTip('Show historical references only. This never resumes archived work or restores deleted files.')
        self.archived.toggled.connect(self.start); layout.addWidget(self.archived)
        split = QSplitter(Qt.Orientation.Horizontal)
        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(['File', 'Project', 'Observed'])
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().hide()
        self.table.setAlternatingRowColors(True)
        self.table.itemSelectionChanged.connect(self.selected)
        split.addWidget(self.table)
        self.detail = QTextBrowser(); self.detail.setOpenExternalLinks(False)
        self.detail.setToolTip('Historical receipt details. Availability and quality need a fresh check before reuse.')
        self.detail.setHtml('<h3>Saved assets</h3><p>Select a file to see its source, workspace and recorded revision.</p>')
        split.addWidget(self.detail); split.setSizes([590, 350]); layout.addWidget(split, 1)
        self.status = QLabel(); self.status.setWordWrap(True); self.status.setTextFormat(Qt.TextFormat.PlainText); layout.addWidget(self.status)
        bottom = QHBoxLayout()
        self.previous = QPushButton('Previous'); self.next = QPushButton('Next')
        self.previous.clicked.connect(lambda: self.fetch(max(0, self.offset - 30)))
        self.next.clicked.connect(lambda: self.fetch(self.next_offset))
        self.copy = QPushButton('Copy reference'); self.copy.clicked.connect(self.copy_reference)
        self.copy.setToolTip('Copy the artifact ID, original workspace session and saved content hash. Does not read or execute a file.')
        close = QPushButton('Close'); close.clicked.connect(self.close)
        for button in (self.previous, self.next, self.copy): bottom.addWidget(button)
        bottom.addStretch(); bottom.addWidget(close); layout.addLayout(bottom)
        self.loaded.connect(self.complete); self.start()

    def start(self, *_):
        self.fetch(0)

    def fetch(self, offset):
        if self.busy or offset is None: return
        self.busy = True; self.offset = offset; self.search.setEnabled(False)
        self.query.setEnabled(False); self.archived.setEnabled(False)
        self.previous.setEnabled(False); self.next.setEnabled(False)
        query, archived = self.query.text(), self.archived.isChecked()
        self.status.setText('Reading saved references…')
        def work():
            from .asset_catalog import search_assets
            try:
                result, error = search_assets(self.memory, query=query, offset=offset, limit=30, include_archived=archived), ''
            except Exception as exc:
                result, error = None, str(exc)
            try: self.loaded.emit(result, error)
            except RuntimeError: pass
        Thread(target=work, name='Pandora saved assets', daemon=True).start()

    def complete(self, value, error):
        self.busy = False; self.search.setEnabled(True)
        self.query.setEnabled(True); self.archived.setEnabled(True)
        if error: self.status.setText(error); return
        self.rows = value['rows']; self.next_offset = value['next_offset']
        self.table.setRowCount(len(self.rows))
        for i, row in enumerate(self.rows):
            for j, text in enumerate((row['path'], row.get('project_id') or row.get('task_id', ''), row.get('observed_at', ''))):
                item = QTableWidgetItem(text); item.setToolTip(text); self.table.setItem(i, j, item)
        self.previous.setEnabled(self.offset > 0); self.next.setEnabled(self.next_offset is not None)
        self.status.setText(f'{len(self.rows)} references on this page · original files stay in the workspace')
        if not self.rows:
            self.detail.setHtml('<h3>No matching assets</h3><p>New file saves and inspections add receipt-backed references here.</p>')
        self.selected()

    def selected(self):
        index = self.table.currentRow(); self.copy.setEnabled(0 <= index < len(self.rows))
        if not 0 <= index < len(self.rows): return
        row = self.rows[index]
        fields = [('Location', row['area'] + '/' + row['path']), ('Project', row.get('project_id', '')),
                  ('Task state', row.get('task_status') or 'Unlinked'), ('Operation', row.get('operation', '')),
                  ('SHA-256', row.get('sha256', '')), ('Workspace', row['session_id']), ('Activity', row['activity_id'])]
        body = ''.join('<p><b>' + escape(k) + '</b><br>' + escape(str(v)) + '</p>' for k, v in fields if v)
        self.detail.setHtml('<h3>Saved reference</h3><p style="color:#8aaedc">Historical · recheck before reuse</p>' + body)

    def copy_reference(self):
        index = self.table.currentRow()
        if 0 <= index < len(self.rows):
            row = self.rows[index]
            QApplication.clipboard().setText(f'{row["id"]}\n{row["area"]}/{row["path"]}\nWorkspace: {row["session_id"]}\nSHA256: {row.get("sha256", "unknown")}')
