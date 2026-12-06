"""Explicit recovery of Pandora-owned trash; no removal, purge, or code execution."""
from __future__ import annotations

import json
from PyQt6.QtCore import Qt, QSignalBlocker
from PyQt6.QtGui import QFontDatabase
from PyQt6.QtWidgets import (QDialog, QVBoxLayout, QHBoxLayout, QSplitter, QTableWidget,
                            QTableWidgetItem, QHeaderView, QAbstractItemView,
                            QPlainTextEdit, QPushButton, QLabel)

_OPEN_DIALOGS = set()
_GRAPH_RESERVATION = 128 * 1024**2
_GRAPH_ACCOUNTING_FLOOR = 128 * 1024


class TrashDialog(QDialog):
    def __init__(self, memory, parent=None, *, storage_budget=None):
        super().__init__(parent)
        self.memory, self.storage = memory, storage_budget
        self.rows = []
        self.current = None
        self.pending_allocations = []
        self.setWindowTitle('Recoverable trash')
        self.resize(840, 540)
        layout = QVBoxLayout(self)
        toolbar = QHBoxLayout()
        self.refresh_button = QPushButton('Refresh')
        self.restore_button = QPushButton('Restore selected')
        self.close_button = QPushButton('Close')
        self.restore_button.setToolTip('Restore this item to its previous state. Required knowledge dependencies must be restored first.')
        toolbar.addWidget(self.refresh_button); toolbar.addWidget(self.restore_button)
        toolbar.addStretch(); toolbar.addWidget(self.close_button); layout.addLayout(toolbar)
        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(['Kind', 'Item', 'State'])
        self.table.verticalHeader().hide()
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.detail = QPlainTextEdit()
        self.detail.setReadOnly(True)
        self.detail.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        self.detail.setPlaceholderText('Select an item to inspect its recovery record.')
        splitter = QSplitter(Qt.Orientation.Vertical)
        splitter.addWidget(self.table); splitter.addWidget(self.detail)
        layout.addWidget(splitter, 1)
        self.status = QLabel('')
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setWordWrap(True); layout.addWidget(self.status)
        self.table.itemSelectionChanged.connect(self._selected)
        self.refresh_button.clicked.connect(self.refresh)
        self.restore_button.clicked.connect(self.restore_selected)
        self.close_button.clicked.connect(self.close)
        self.refresh()

    def refresh(self, selected=None):
        if not isinstance(selected, tuple):
            selected = (self.current['kind'], self.current['item_id']) if self.current else None
        self.current = None; self.detail.clear(); self.restore_button.setEnabled(False)
        blocker = QSignalBlocker(self.table)
        self.table.setRowCount(0); self.rows = []
        try:
            self.rows = self.memory.list_trash(limit=50, include_restored=False)
            self.table.setRowCount(len(self.rows))
            selected_row = 0
            for index, row in enumerate(self.rows):
                for column, key in enumerate(('kind', 'id', 'state')):
                    self.table.setItem(index, column, QTableWidgetItem(str(row[key])))
                if (row['kind'], row['id']) == selected: selected_row = index
        except (ValueError, RuntimeError, OSError) as exc:
            self.status.setText(str(exc)); return
        finally:
            del blocker
        self.status.setText(f'{len(self.rows)} recoverable items (up to 50 shown).' if self.rows else 'No recoverable items.')
        if self.rows:
            self.table.selectRow(selected_row)
            self._selected()

    def _selected(self):
        self.current = None; self.restore_button.setEnabled(False); self.detail.clear()
        index = self.table.currentRow()
        if not 0 <= index < len(self.rows): return
        row = self.rows[index]
        try:
            record = self.memory.get_trash(row['kind'], row['id'])
            if record is None: raise ValueError('This recovery record no longer exists. Refresh the list.')
            self.detail.setPlainText(json.dumps(record, indent=2, ensure_ascii=False))
            if record['state'] != 'restored':
                self.current = record
                self.restore_button.setEnabled(True)
        except (ValueError, RuntimeError, OSError) as exc:
            self.status.setText(str(exc))

    def _memory_size(self):
        # Only Kuzu's known sibling files, never a recursive UI inventory.
        total = 0
        for path in self.memory.path.parent.glob(self.memory.path.name + '*'):
            try:
                if path.is_file(): total += path.stat().st_size
            except FileNotFoundError:
                pass
        return total

    def _settle(self):
        if self.storage is None: return
        for token, before in list(self.pending_allocations):
            self.storage.commit(token, max(_GRAPH_ACCOUNTING_FLOOR, self._memory_size() - before))
            self.pending_allocations.remove((token, before))

    def _write(self, operation):
        self._settle()
        if self.storage is not None:
            before = self._memory_size()
            token = self.storage.reserve(_GRAPH_RESERVATION)
            self.pending_allocations.append((token, before))
        try:
            return operation()
        finally:
            # Artifact renames remain within the budget root: only graph growth
            # needs accounting. A failed/partial operation also settles writes.
            self._settle()

    def restore_selected(self):
        if self.current is None: return
        kind, identifier = self.current['kind'], self.current['item_id']
        self.restore_button.setEnabled(False)
        try:
            self._write(lambda: self.memory.restore_trash(kind, identifier, source='user'))
        except (ValueError, RuntimeError, OSError) as exc:
            self.refresh((kind, identifier))
            self.status.setText(str(exc))
            return
        self.refresh()
        self.status.setText(f'Restored {kind}: {identifier}.')

    def closeEvent(self, event):
        try:
            self._settle()
        except (ValueError, RuntimeError, OSError):
            pass  # A persisted reservation remains available for reconciliation.
        super().closeEvent(event)


def show_trash(memory, parent=None, storage_budget=None):
    dialog = TrashDialog(memory, parent, storage_budget=storage_budget)
    dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
    _OPEN_DIALOGS.add(dialog)
    dialog.finished.connect(lambda _: _OPEN_DIALOGS.discard(dialog))
    dialog.show()  # Nonmodal; never starts a nested Qt event loop.
    return dialog
