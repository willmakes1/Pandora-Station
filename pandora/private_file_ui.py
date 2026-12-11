"""Temporary file conversations with no ordinary chat, import or history writes."""
from __future__ import annotations

import threading

from PyQt6.QtCore import Qt, QSignalBlocker, pyqtSignal
from PyQt6.QtWidgets import (QDialog, QFileDialog, QHBoxLayout, QLabel, QListWidget, QListWidgetItem,
    QPlainTextEdit, QPushButton, QSpinBox, QVBoxLayout)


FILE_FILTER = ('Supported files (*.pdf *.png *.jpg *.jpeg *.webp *.bmp *.gif *.txt *.md *.json *.log '
               '*.csv *.tsv *.docx *.xlsx *.pptx);;All files (*)')


def _new_session():
    from .private_file_context import PrivateFileSession
    return PrivateFileSession()


def _prepare_request(controller):
    from .private_analysis import prepare_private_request
    return prepare_private_request(controller)


class PrivateFileDialog(QDialog):
    _worker_result = pyqtSignal(int, str, object)
    shutdown_complete = pyqtSignal()

    def __init__(self, parent=None, *, controller, session_factory=None, answer=None):
        super().__init__(parent)
        self.setWindowTitle('Think About File · private session')
        self.resize(860, 720)
        self._controller = controller
        self.session = (session_factory or _new_session)()
        self._answer = answer
        self._lock = threading.Lock()
        self._cancel = threading.Event()
        self._generation = 0
        self._busy = False
        self._clearing = False
        self._closed = False
        self._shutdown_requested = False
        self._shutdown_drained = threading.Event()
        self._queued_files = []
        layout = QVBoxLayout(self)
        notice = QLabel('Session only · not imported into VM or memory\n'
                        'Files and this conversation are held temporarily for local analysis. '
                        'Clear Session or close this window to discard them. Recognized credential fields '
                        'are hidden from the model; use Session Credentials in the Agent Browser for logins.')
        notice.setTextFormat(Qt.TextFormat.PlainText)
        notice.setWordWrap(True)
        layout.addWidget(notice)
        self.files = QListWidget()
        self.files.setAccessibleName('Private session files')
        self.files.setMaximumHeight(110)
        self.files.currentItemChanged.connect(self._selection_changed)
        layout.addWidget(self.files)
        selection = QHBoxLayout()
        selection.addWidget(QLabel('Selected file · page'))
        self.page = QSpinBox()
        self.page.setRange(1, 1)
        selection.addWidget(self.page)
        selection.addWidget(QLabel('Start character'))
        self.offset = QSpinBox()
        self.offset.setRange(1, 1)
        self.offset.setSingleStep(12000)
        self.offset.setToolTip('A request supplies up to 12,000 characters from the selected page. Advance this value for a long page.')
        selection.addWidget(self.offset)
        selection.addStretch(1)
        layout.addLayout(selection)
        page_notice = QLabel('Each request uses the selected page and up to 12,000 characters. Select another file, page or starting character for more evidence.')
        page_notice.setWordWrap(True)
        layout.addWidget(page_notice)
        self.status = QLabel('Add files to begin a temporary conversation.')
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.conversation = QPlainTextEdit()
        self.conversation.setUndoRedoEnabled(False)
        self.conversation.setReadOnly(True)
        self.conversation.setAccessibleName('Private session conversation')
        layout.addWidget(self.conversation, 1)
        self.question = QPlainTextEdit()
        self.question.setUndoRedoEnabled(False)
        self.question.setPlaceholderText('Ask about the files in this session…')
        self.question.setAccessibleName('Private question')
        self.question.setMaximumHeight(110)
        layout.addWidget(self.question)
        actions = QHBoxLayout()
        self.add_button = QPushButton('Add files')
        self.add_button.clicked.connect(self._choose_files)
        self.send_button = QPushButton('Send')
        self.send_button.clicked.connect(self._send)
        self.clear_button = QPushButton('Clear Session')
        self.clear_button.clicked.connect(self.clear_session)
        self.close_button = QPushButton('Close')
        self.close_button.clicked.connect(self.close)
        for button in (self.add_button, self.send_button, self.clear_button, self.close_button):
            actions.addWidget(button)
        layout.addLayout(actions)
        self._worker_result.connect(self._receive)
        self._sync()

    def _sync(self):
        self.add_button.setEnabled(not self._busy)
        self.send_button.setEnabled(not self._busy and self.files.count() > 0)
        self.question.setEnabled(not self._busy)
        self.files.setEnabled(not self._busy)
        self.page.setEnabled(not self._busy)
        self.offset.setEnabled(not self._busy)

    def _selection_changed(self, item, previous=None):
        row = item.data(Qt.ItemDataRole.UserRole) if item is not None else {}
        with QSignalBlocker(self.page), QSignalBlocker(self.offset):
            self.page.setRange(1, max(1, int(row.get('pages', 1))))
            self.page.setValue(1)
            self.offset.setRange(1, max(1, min(2_000_000_000, int(row.get('characters', 1)))))
            self.offset.setValue(1)

    def _choose_files(self):
        paths, _ = QFileDialog.getOpenFileNames(self, 'Files for a private session', '', FILE_FILTER)
        self.add_files(paths)

    def add_files(self, paths):
        if self._shutdown_requested:
            return
        paths = list(dict.fromkeys(str(path) for path in paths if str(path)))
        if not paths:
            return
        if self._busy:
            self._queued_files = list(dict.fromkeys(self._queued_files + paths))
            return
        self.status.setText('Reading files into this session…')
        self._start('attach', paths)

    def _send(self):
        question = self.question.toPlainText().strip()
        if self._shutdown_requested or self._busy or not question or self.files.currentItem() is None:
            return
        self.conversation.appendPlainText('You\n' + question + '\n')
        self.question.clear()
        self.status.setText('Thinking about the session files…')
        row = self.files.currentItem().data(Qt.ItemDataRole.UserRole)
        self._start('answer', {'question': question, 'file_id': row['id'], 'page': self.page.value(),
                               'offset': self.offset.value() - 1, 'limit': 12000})

    def _start(self, action, value=None):
        request = None
        if action == 'answer' and self._answer is None:
            try:
                # Admission and the settings snapshot belong to the Qt thread.
                request = _prepare_request(self._controller)
            except Exception:
                self.status.setText('Private analysis is unavailable. Finish other activity and select a local model before trying again.')
                return
        self._shutdown_drained.clear()
        self._busy = True
        self._sync()
        generation, session, signal = self._generation, self.session, self._worker_result
        lock, answer, controller = self._lock, self._answer, self._controller
        drained = self._shutdown_drained
        cancel = self._cancel = threading.Event()
        def work():
            payload = {}
            try:
                with lock:
                    try:
                        if action == 'clear':
                            session.clear()
                        elif not cancel.is_set():
                            if action == 'attach':
                                session.attach(value, cancel=cancel)
                                if not cancel.is_set():
                                    payload['files'] = session.list_files()
                            else:
                                session.select(value['file_id'], page=value['page'], offset=value['offset'], limit=value['limit'])
                                response = (request.answer(session, value['question'], cancel) if request is not None else
                                            answer(controller, session, value['question'], cancel))
                                if not cancel.is_set():
                                    payload['answer'] = str(response)
                    finally:
                        if request is not None:
                            request.close()
            except Exception:
                # Parser/runtime errors can contain document text or credentials.
                payload['error'] = ('The private session could not be cleared.' if action == 'clear' else
                                    'The request could not be completed. Check the file format or local model and try again.')
            if action == 'clear':
                # No model/runtime code remains after this serialized clear.
                # The event does not depend on Qt processing the queued result.
                drained.set()
            try:
                signal.emit(generation, action, payload)
            except RuntimeError:
                pass
        try:
            threading.Thread(target=work, daemon=True, name='Pandora private file session').start()
        except RuntimeError:
            if request is not None:
                request.close()
            self._busy = False
            self._sync()
            self.status.setText('The private request could not start. Try again.')

    def _receive(self, generation, action, payload):
        if generation != self._generation:
            return
        self._busy = False
        self._clearing = False
        if not self._closed:
            if payload.get('error'):
                self.status.setText(payload['error'])
            elif action == 'clear':
                self.status.setText('Session cleared. Add files to start again.')
            elif action == 'attach':
                self._render_files(payload.get('files', []))
            elif 'answer' in payload:
                self.conversation.appendPlainText('Pandora\n' + payload['answer'] + '\n')
                self.status.setText('Ready. This conversation is held only in the current session.')
        self._sync()
        if action == 'clear' and self._shutdown_requested and self._shutdown_drained.is_set():
            self.shutdown_complete.emit()
        if self._queued_files and not self._closed:
            paths, self._queued_files = self._queued_files, []
            self.add_files(paths)

    def _render_files(self, rows):
        self.files.clear()
        credential_fields = False
        for row in rows:
            if not isinstance(row, dict):
                continue
            name = str(row.get('name', row.get('filename', 'File')))
            pages = row.get('pages', row.get('page_count', ''))
            item = QListWidgetItem(name + (f' · {pages} page(s)' if isinstance(pages, int) else ''))
            item.setData(Qt.ItemDataRole.UserRole, row)
            self.files.addItem(item)
            credential_fields = credential_fields or bool(row.get('credentials_detected'))
        message = f'{self.files.count()} file(s) ready in this private session.'
        if credential_fields:
            message += ' Recognized credential fields were hidden from the model; no browser login was created.'
        self.status.setText(message)
        if self.files.count():
            self.files.setCurrentRow(0)

    def clear_session(self):
        self._cancel.set()
        self._queued_files.clear()
        self.files.clear()
        self.question.clear()
        self.conversation.clear()
        if self._clearing:
            return
        self._generation += 1
        self._clearing = True
        self.status.setText('Clearing session after the current request stops…')
        self._start('clear')

    def showEvent(self, event):
        self._closed = False
        super().showEvent(event)

    def begin_shutdown(self):
        """Cancel on the GUI thread; return an event safe to await off-thread."""
        if not self._shutdown_requested:
            self._shutdown_requested = True
            self.close()
        return self._shutdown_drained

    def wait_for_shutdown(self, timeout=None):
        """Wait only from a shutdown worker, after begin_shutdown on Qt."""
        return self._shutdown_drained.wait(timeout)

    def closeEvent(self, event):
        self._closed = True
        self.clear_session()
        super().closeEvent(event)

    def done(self, result):
        if not self._closed:
            self._closed = True
            self.clear_session()
        super().done(result)
