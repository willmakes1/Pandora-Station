"""Local owner control for the facts that may be used in creator drafts."""

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QDialog, QDialogButtonBox, QFormLayout, QLabel, QPlainTextEdit, QTabWidget,
    QVBoxLayout, QWidget,
)

from .owner_facts import CATEGORIES, approved_facts, save_owner_facts


class OwnerFactsDialog(QDialog):
    def __init__(self, settings, data_root, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Approved facts")
        self.resize(560, 460)
        self.data_root = data_root
        catalog = approved_facts(settings, data_root=data_root)
        self.revision = catalog["revision"]
        self.available = catalog["availability"] == "available"
        layout = QVBoxLayout(self)
        instructions = QLabel("Add one approved public statement per line. Saving makes it available to Harley for drafts.")
        instructions.setWordWrap(True)
        layout.addWidget(instructions)
        tabs = QTabWidget()
        layout.addWidget(tabs, 1)
        self.editors = {}
        for name, fields in (("Offer", ("services", "prices")), ("Payment", ("payment_methods", "payment_links")),
                             ("Contact and quotes", ("contacts", "testimonials"))):
            page = QWidget()
            form = QFormLayout(page)
            for key in fields:
                editor = QPlainTextEdit()
                editor.setReadOnly(not self.available)
                editor.setPlainText("\n".join(catalog["facts"][key]))
                editor.setAccessibleName(CATEGORIES[key])
                self.editors[key] = editor
                form.addRow(CATEGORIES[key], editor)
            tabs.addTab(page, name)
        self.error = QLabel()
        self.error.setTextFormat(Qt.TextFormat.PlainText)
        self.error.setWordWrap(True)
        layout.addWidget(self.error)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.save)
        buttons.rejected.connect(self.reject)
        buttons.button(QDialogButtonBox.StandardButton.Save).setEnabled(self.available)
        if not self.available:
            self.error.setText("Could not read the saved catalog. Check owner_facts.json and reopen this window.")
        layout.addWidget(buttons)

    def edited_facts(self):
        return {key: [line.strip() for line in editor.toPlainText().splitlines() if line.strip()]
                for key, editor in self.editors.items()}

    def save(self):
        try:
            self.revision = save_owner_facts(self.edited_facts(), expected_revision=self.revision,
                                             data_root=self.data_root)
        except (OSError, ValueError, RecursionError) as exc:
            self.error.setText(str(exc))
            return
        self.accept()
