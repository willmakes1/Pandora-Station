"""Read repair progress without invoking a model; cancel through the same service."""
import json

from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtWidgets import (QDialog, QVBoxLayout, QHBoxLayout, QPushButton,
                            QTableWidget, QTableWidgetItem, QHeaderView,
                            QAbstractItemView, QPlainTextEdit, QLabel, QWidget)

from .skill_repairs import ACTIVE


class RepairDialog(QDialog):
    def __init__(self, service, parent=None):
        super().__init__(parent)
        self.service = service
        self.rows = []
        self.setWindowTitle('Skill repairs'); self.resize(820, 560)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        layout = QVBoxLayout(self)
        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(['Skill', 'Status', 'Saved revision'])
        self.table.setToolTip('Select a repair to inspect its progress and saved evidence. This list refreshes every two seconds without starting inference.')
        self.table.verticalHeader().hide()
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.itemSelectionChanged.connect(self.show_selected)
        layout.addWidget(self.table)
        self.details = QPlainTextEdit(); self.details.setReadOnly(True)
        self.details.setToolTip('Read-only diagnostic record for the selected repair, including available test results, proposal and saved revision details.')
        self.details.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        self.details.setPlaceholderText('No repairs yet. Ask Harley to fix a saved skill against its original tests.')
        layout.addWidget(self.details)
        controls = QHBoxLayout()
        self.refresh_button = QPushButton('Refresh'); self.refresh_button.clicked.connect(self.refresh)
        self.refresh_button.setToolTip('Reload repair records now. This does not rerun tests or request a new repair.')
        self.cancel_button = QPushButton('Cancel repair'); self.cancel_button.clicked.connect(lambda: self.change('cancel'))
        self.cancel_button.setToolTip('Request cancellation of the selected active repair through its service. This does not delete the saved skill or original tests.')
        self.delete_button = QPushButton('Delete record'); self.delete_button.clicked.connect(lambda: self.change('delete'))
        self.delete_button.setToolTip('Remove the selected finished repair record. Saved skills, original tests and proposals remain.')
        for button in (self.refresh_button, self.cancel_button, self.delete_button): controls.addWidget(button)
        controls.addStretch(); layout.addLayout(controls)
        self.status = QLabel(); self.status.setWordWrap(True); self.status.setTextFormat(Qt.TextFormat.PlainText)
        layout.addWidget(self.status)
        self.timer = QTimer(self); self.timer.setInterval(2000); self.timer.timeout.connect(self.refresh)
        for widget in self.findChildren(QWidget):
            if widget.toolTip():
                widget.setToolTipDuration(15000)
        self.refresh(); self.timer.start()

    def selected(self):
        index = self.table.currentRow()
        return self.rows[index] if 0 <= index < len(self.rows) else None

    def refresh(self):
        previous = self.selected()
        try:
            rows = list(reversed(self.service.memory.list_skill_repairs()))
            self.table.blockSignals(True)
            try:
                self.rows = rows; self.table.setRowCount(len(rows))
                for index, row in enumerate(rows):
                    saved = row.get('saved_revision') if row.get('save_status') == 'saved' else ''
                    for col, value in enumerate((row['skill_id'], row['status'], saved or '—')):
                        self.table.setItem(index, col, QTableWidgetItem(str(value)))
                selected = next((i for i, r in enumerate(rows) if previous and r['id'] == previous['id']), 0)
                if rows: self.table.selectRow(selected)
            finally:
                self.table.blockSignals(False)
            self.show_selected()
        except Exception as exc:
            self.status.setText(str(exc)[:480]); self.cancel_button.setEnabled(False); self.delete_button.setEnabled(False)

    def show_selected(self):
        row = self.selected()
        self.cancel_button.setEnabled(bool(row and row['status'] in ACTIVE))
        self.delete_button.setEnabled(bool(row and row['status'] not in ACTIVE))
        if not row:
            self.details.clear(); return
        from .skill_repairs import public_repair
        text = json.dumps(public_repair(row), ensure_ascii=False, indent=2)
        if self.details.toPlainText() != text:
            scroll = self.details.verticalScrollBar().value()
            self.details.setPlainText(text); self.details.verticalScrollBar().setValue(scroll)

    def change(self, operation):
        row = self.selected()
        if not row: return
        try:
            self.service.submit_repair({'operation': operation, 'id': row['id']})
            self.status.setText('Repair cancelled.' if operation == 'cancel' else 'Repair record deleted.')
        except Exception as exc:
            self.status.setText(str(exc)[:480])
        self.refresh()

    def closeEvent(self, event):
        self.timer.stop()
        super().closeEvent(event)


def show_repairs(service, parent=None):
    dialog = RepairDialog(service, parent)
    dialog.show()
    return dialog
