"""Read-only revision comparison with explicit, versioned restoration."""
import difflib
import json

from PyQt6.QtCore import Qt, pyqtSignal, QSignalBlocker
from PyQt6.QtWidgets import (QDialog, QVBoxLayout, QHBoxLayout, QSplitter, QLabel,
    QListWidget, QListWidgetItem, QPlainTextEdit, QPushButton, QTabWidget)


class HarnessHistoryDialog(QDialog):
    load_requested = pyqtSignal(int)
    restore_requested = pyqtSignal(int)

    def __init__(self, row, parent=None, *, agent_name='Agent'):
        super().__init__(parent)
        from .harness_editor import STYLE
        self.setStyleSheet(STYLE)
        self.row, self.agent_name = row, agent_name
        self.offset = 0; self.rows = []; self._text = ''; self._text_page = 0
        self.setWindowTitle('Revision history'); self.resize(950, 650)
        layout = QVBoxLayout(self)
        title = QLabel(str(row.get('title', row['id']))); title.setTextFormat(Qt.TextFormat.PlainText)
        layout.addWidget(title)
        self.status = QLabel('Loading saved revisions…'); self.status.setWordWrap(True); layout.addWidget(self.status)
        split = QSplitter(); layout.addWidget(split, 1)
        self.revisions = QListWidget(); self.revisions.setMinimumWidth(200)
        self.revisions.setToolTip('Saved revisions, newest first. Select to compare with the preceding saved revision on this page.')
        self.revisions.currentRowChanged.connect(self._show_revision); split.addWidget(self.revisions)
        self.tabs = QTabWidget(); self.diff = QPlainTextEdit(); self.diff.setReadOnly(True)
        self.diff.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.tabs.addTab(self.diff, 'Changes')
        self.receipts = QPlainTextEdit(); self.receipts.setReadOnly(True)
        self.receipts.setToolTip('Verification notes and related runs from the loaded records. Open Runs for full saved receipts; this is not an exhaustive history of executions.')
        self.tabs.addTab(self.receipts, 'Evidence'); split.addWidget(self.tabs); split.setSizes([250, 650])
        for view in (self.revisions, self.diff, self.receipts):
            view.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
            view.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        pages = QHBoxLayout(); layout.addLayout(pages)
        self.previous = QPushButton('Newer'); self.next = QPushButton('Older')
        self.previous.setToolTip('Load the preceding page of revisions.'); self.next.setToolTip('Load older saved revisions.')
        self.previous.clicked.connect(lambda: self.load_requested.emit(max(0, self.offset - 100)))
        self.next.clicked.connect(lambda: self.load_requested.emit(self.offset + 100))
        self.refresh = QPushButton('Refresh')
        self.refresh.setToolTip('Reload the latest saved revision before restoring. Concurrent agent edits remain protected by revision checks.')
        self.refresh.clicked.connect(lambda: self.load_requested.emit(0))
        pages.addWidget(self.previous); pages.addWidget(self.next); pages.addWidget(self.refresh); pages.addStretch()
        self.text_previous = QPushButton('Previous text'); self.text_next = QPushButton('Next text')
        self.text_previous.setToolTip('Previous display page of the selected revision diff.')
        self.text_next.setToolTip('Next display page; the complete revision remains stored unchanged.')
        self.text_previous.clicked.connect(lambda: self._page(-1)); self.text_next.clicked.connect(lambda: self._page(1))
        pages.addWidget(self.text_previous); pages.addWidget(self.text_next)
        bottom = QHBoxLayout(); layout.addLayout(bottom)
        self.restore = QPushButton('Restore revision'); self.restore.setEnabled(False)
        self.restore.setToolTip('Create a new validated revision. Workflows restore as drafts, tasks as paused; old completion evidence is not restored. Existing runs are unaffected.')
        self.restore.clicked.connect(self._restore); bottom.addWidget(self.restore); bottom.addStretch()
        close = QPushButton('Close'); close.clicked.connect(self.reject); bottom.addWidget(close)

    def set_records(self, rows, offset, runs=()):
        self.offset = offset; self.rows = rows[:101]
        self._runs = list(runs)
        with QSignalBlocker(self.revisions):
            self.revisions.clear()
            for row in self.rows[:100]:
                actor = row.get('last_editor', row.get('source', 'unknown'))
                actor = self.agent_name if actor == 'agent' else str(actor).capitalize()
                item = QListWidgetItem(f"Revision {row['revision']} · {actor}\n{row.get('updated_at', '')}")
                changed = row.get('changed_fields')
                if changed: item.setToolTip('Changed: ' + ', '.join(changed))
                self.revisions.addItem(item)
            if self.rows: self.revisions.setCurrentRow(0)
        self.previous.setEnabled(offset > 0); self.next.setEnabled(len(rows) > 100)
        self.status.setText(f"Current revision {self.row.get('revision', '?')}. Restoring creates a new draft or paused task; active runs keep their saved revision.")
        if self.rows: self._show_revision(0)
        else:
            self.status.setText('No saved revision history on this page.'); self.restore.setEnabled(False)
            self._text = ''; self._text_page = 0; self._page(0); self.receipts.clear()

    def _show_revision(self, index):
        if not 0 <= index < len(self.rows):
            self.restore.setEnabled(False); return
        selected = self.rows[index]
        prior = self.rows[index + 1] if index + 1 < len(self.rows) else None
        def serialized(value):
            # changed_fields is read-time summary metadata, not part of the saved definition.
            return json.dumps({key: item for key, item in value.items() if key != 'changed_fields'},
                ensure_ascii=False, sort_keys=True, indent=2, default=str).splitlines(keepends=True)
        self._text = ''.join(difflib.unified_diff(serialized(prior), serialized(selected),
            fromfile=f"revision {prior['revision']}", tofile=f"revision {selected['revision']}")) if prior else ''.join(serialized(selected))
        self._text_page = 0; self._page(0)
        evidence = []
        for key in ('verification_source', 'completion_note', 'activity_ids', 'restored_from_revision', 'forked_from'):
            if selected.get(key): evidence.append(f'{key.replace("_", " ").title()}: {selected[key]}')
        relevant = [run for run in getattr(self, '_runs', []) if self.row.get('record_type') == 'task'
                    or run.get('workflow_revision') == selected['revision']]
        if relevant: evidence.append('Related runs from the loaded records:')
        for run in relevant:
            evidence.append(f"Run {run['id']} · {run.get('status', 'recorded')} · workflow revision {run.get('workflow_revision', '?')}")
        self.receipts.setPlainText('\n\n'.join(evidence) or 'No verification or run receipts recorded for this revision in the loaded view.')
        self.restore.setEnabled(selected['revision'] != self.row.get('revision'))

    def _page(self, delta):
        last = max(0, (len(self._text) - 1) // 20000)
        self._text_page = min(last, max(0, self._text_page + delta))
        self.diff.setPlainText(self._text[self._text_page * 20000:(self._text_page + 1) * 20000])
        self.text_previous.setEnabled(self._text_page > 0); self.text_next.setEnabled(self._text_page < last)

    def _restore(self):
        index = self.revisions.currentRow()
        if 0 <= index < len(self.rows):
            self.restore_requested.emit(self.rows[index]['revision'])
