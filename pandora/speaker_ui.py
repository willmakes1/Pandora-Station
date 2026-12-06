"""Manual speaker attribution controls; no storage, inference or voice matching."""
from PyQt6.QtCore import QSignalBlocker, pyqtSignal
from PyQt6.QtWidgets import QWidget, QVBoxLayout, QHBoxLayout, QComboBox, QLineEdit, QPushButton


class SpeakerPanel(QWidget):
    action_requested = pyqtSignal(str, dict)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._rows = {}; self._busy = False
        layout = QVBoxLayout(self); layout.setContentsMargins(0, 0, 0, 0)
        selection = QHBoxLayout()
        self.identity = QComboBox(); self.identity.setAccessibleName('Current speaker')
        self.identity.setMinimumWidth(0)
        self.identity.setToolTip('Explicit speaker for new user turns. Unidentified makes no identity assumption. Voice recognition is not used here.')
        self.identity.addItem('Unidentified', '')
        selection.addWidget(self.identity, 1)
        self.history = QPushButton('Speaker history')
        self.history.setToolTip('Show saved user turns explicitly attributed to this speaker. Unidentified shows unattributed turns.')
        self.assign_last = QPushButton('Assign last user turn')
        self.assign_last.setToolTip('Manually correct only the latest user turn to this selection. Unidentified clears its attribution.')
        selection.addWidget(self.history); selection.addWidget(self.assign_last)
        layout.addLayout(selection)
        edit = QHBoxLayout()
        self.name = QLineEdit(); self.name.setPlaceholderText('Speaker name')
        self.name.setAccessibleName('Speaker name'); self.name.setMaxLength(120)
        self.name.setToolTip('Enter a label for a new speaker, or rename the selected speaker. Labels are supplied by you, not inferred.')
        self.create = QPushButton('New speaker'); self.rename = QPushButton('Rename')
        self.create.setToolTip('Create a local speaker identity with the entered name. This does not train voice recognition.')
        self.rename.setToolTip('Change the selected speaker’s display name while keeping their saved history linked to the same identity.')
        edit.addWidget(self.name, 1); edit.addWidget(self.create); edit.addWidget(self.rename)
        layout.addLayout(edit)
        self.identity.currentIndexChanged.connect(self._selected)
        self.name.textChanged.connect(self._enabled)
        self.create.clicked.connect(lambda: self.action_requested.emit('speaker_create', {'label':self.name.text().strip()}))
        self.rename.clicked.connect(lambda: self.action_requested.emit('speaker_rename',
                                     {'speaker_id':self.selected_id(), 'label':self.name.text().strip()}))
        self.history.clicked.connect(lambda: self.action_requested.emit('speaker_history', {'id':self.selected_id()}))
        self.assign_last.clicked.connect(lambda: self.action_requested.emit('speaker_assign_last', {'id':self.selected_id()}))
        self._enabled()
        for widget in self.findChildren(QWidget):
            if widget.toolTip():
                widget.setToolTipDuration(15000)

    def selected_id(self):
        return self.identity.currentData() or ''

    def _selected(self, *_args):
        row = self._rows.get(self.selected_id())
        self.name.setText(str(row.get('label', '')) if row else '')
        self._enabled()
        self.action_requested.emit('speaker_select', {'speaker_id':self.selected_id()})

    def _enabled(self, *_args):
        named = bool(self.name.text().strip())
        self.identity.setEnabled(not self._busy)
        self.name.setEnabled(not self._busy)
        self.create.setEnabled(not self._busy and named)
        self.rename.setEnabled(not self._busy and named and bool(self.selected_id()))
        self.assign_last.setEnabled(not self._busy)
        self.history.setEnabled(not self._busy)

    def set_busy(self, busy):
        self._busy = bool(busy); self._enabled()

    def set_speakers(self, rows, selected_id=None):
        """Refresh without emitting a selection or inventing an identity."""
        self._rows = {row['id']:dict(row) for row in rows if isinstance(row,dict)
                      and isinstance(row.get('id'),str) and row['id']
                      and isinstance(row.get('label'),str)}
        blocker = QSignalBlocker(self.identity)
        self.identity.clear(); self.identity.addItem('Unidentified', '')
        for identifier, row in self._rows.items():
            text = row['label'] + (' · unconfirmed' if row.get('provisional') else '')
            self.identity.addItem(text, identifier)
        index = self.identity.findData(selected_id or '')
        self.identity.setCurrentIndex(index if index >= 0 else 0)
        del blocker
        self._enabled()
