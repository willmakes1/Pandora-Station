"""Small shared conflict controls for the two package review dialogs."""
from PyQt6.QtCore import pyqtSignal, QSignalBlocker
from PyQt6.QtWidgets import QWidget, QHBoxLayout, QLabel, QComboBox, QLineEdit


class ImportConflictChoice(QWidget):
    changed = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.choices = {}
        self.row = None
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 4, 0, 4)
        layout.addWidget(QLabel('Conflict'))
        self.action = QComboBox()
        self.action.setMinimumWidth(150)
        self.new_id = QLineEdit()
        self.new_id.setPlaceholderText('New definition ID')
        self.new_id.setToolTip('Unique local ID for the incoming copy. Existing definitions and files are not overwritten.')
        layout.addWidget(self.action)
        layout.addWidget(self.new_id, 1)
        self.action.currentIndexChanged.connect(self._changed)
        self.new_id.textEdited.connect(self._changed)
        self.hide()

    def reset(self):
        self.choices.clear()
        self.inspect(None)

    def inspect(self, row):
        self.row = row if row and row.get('status') == 'conflict' else None
        self.setVisible(self.row is not None)
        if self.row is None:
            return
        with QSignalBlocker(self.action), QSignalBlocker(self.new_id):
            self.action.clear()
            self.action.addItem('Choose…', '')
            self.action.addItem('Keep existing', 'keep')
            if row.get('copy_supported'):
                self.action.addItem('Import copy', 'copy')
            choice = self.choices.get(row['id'], {})
            self.action.setCurrentIndex(max(0, self.action.findData(choice.get('action', ''))))
            self.new_id.setText(choice.get('new_id', row.get('suggested_id', '')))
            self.new_id.setVisible(choice.get('action') == 'copy')
        self.setToolTip(row.get('conflict_help', 'Keep the local definition or import a supported copy.'))

    def _changed(self, *args):
        if self.row is None:
            return
        action = self.action.currentData()
        self.new_id.setVisible(action == 'copy')
        if not action:
            self.choices.pop(self.row['id'], None)
        else:
            self.choices[self.row['id']] = {'action': action, **({'new_id': self.new_id.text().strip()} if action == 'copy' else {})}
        self.changed.emit()


def selection_error(preview, selected_ids, choices):
    if not preview:
        return ''
    from .harness_import_conflicts import resolve_selection
    try:
        resolve_selection(preview, selected_ids, choices)
    except (ValueError, KeyError, TypeError) as exc:
        return str(exc)
    return ''
