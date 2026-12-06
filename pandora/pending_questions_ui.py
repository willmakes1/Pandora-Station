"""Answer one of Harley's saved questions without interrupting other work."""
from PyQt6.QtWidgets import (QComboBox, QDialog, QDialogButtonBox, QLineEdit,
                             QPushButton, QTextEdit, QVBoxLayout)


class PendingQuestionsDialog(QDialog):
    def __init__(self, questions, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Questions from Harley")
        self.resize(470, 300)
        layout = QVBoxLayout(self)
        self.questions = QComboBox()
        self.questions.setAccessibleName("Pending question")
        for question in questions:
            self.questions.addItem(question.get("prompt") or question["text"], question)
        self.questions.setVisible(len(questions) > 1)
        layout.addWidget(self.questions)
        self.detail = QTextEdit()
        self.detail.setReadOnly(True)
        self.detail.setAccessibleName("Question and choices")
        layout.addWidget(self.detail)
        self.answer = QLineEdit()
        self.answer.setMaxLength(2000)
        self.answer.setPlaceholderText("Your answer")
        self.answer.setAccessibleName("Your answer")
        layout.addWidget(self.answer)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        self.save = QPushButton("Save answer")
        buttons.addButton(self.save, QDialogButtonBox.ButtonRole.AcceptRole)
        self.save.setEnabled(False)
        self.save.setDefault(True)
        self.answer.textChanged.connect(lambda text: self.save.setEnabled(bool(text.strip())))
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.questions.currentIndexChanged.connect(self.show_question)
        self.show_question()
        self.answer.setFocus()

    def show_question(self):
        row = self.questions.currentData() or {}
        self.detail.setPlainText(row.get("text", ""))
        self.answer.clear()
