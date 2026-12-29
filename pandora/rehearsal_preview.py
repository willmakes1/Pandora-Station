"""Bounded live branch tabs using existing PNGs; no capture, polling or inference."""
from collections import OrderedDict

from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QPixmap
from PyQt6.QtWidgets import QDialog, QHBoxLayout, QLabel, QTabWidget, QVBoxLayout, QWidget


def _label(text):
    value = QLabel(text)
    value.setTextFormat(Qt.TextFormat.PlainText)
    return value


class _BranchPage(QWidget):
    def __init__(self, frame_type, identity, number):
        super().__init__()
        self.identity, self.number = identity, number
        self.finished = False
        box = QVBoxLayout(self)
        box.setContentsMargins(0, 6, 0, 0)
        self.status = _label('')
        self.status.setProperty('muted', True)
        self.question = _label('')
        self.question.setWordWrap(True)
        self.frame = frame_type()
        box.addWidget(self.status)
        box.addWidget(self.question)
        box.addWidget(self.frame, 1)

    def clear_frame(self):
        self.frame._source = QPixmap()
        self.frame.clear()


class RehearsalPreview(QDialog):
    ACTIVE = frozenset(('replaying', 'running'))
    TERMINAL = frozenset(('completed', 'cancelled', 'failed', 'error', 'invalid',
                          'unavailable', 'closed', 'checkpoint', 'handoff'))
    FINAL_DWELL_MS = 1500
    RETIRED_IDS = 64

    def __init__(self, frame_type, parent=None, *, max_workers=2):
        super().__init__(parent, Qt.WindowType.Window | Qt.WindowType.WindowMinMaxButtonsHint
                         | Qt.WindowType.WindowCloseButtonHint)
        self.setWindowTitle('FCM rehearsal · Pandora Station')
        self.setObjectName('rehearsalPreview')
        self.setModal(False)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setMinimumSize(360, 300)
        self.resize(680, 590)
        self.setStyleSheet('''
            QDialog#rehearsalPreview { background: #0b1019; color: #edf2fa; }
            #rehearsalPreview QLabel { color: #edf2fa; background: transparent; }
            #rehearsalPreview QLabel[muted="true"] { color: #9aa8be; }
            #rehearsalPreview QTabWidget::pane { border: 0; }
            #rehearsalPreview QTabBar::tab { background: #121b29; color: #a9b9cf;
                border-bottom: 2px solid transparent; padding: 6px 10px; }
            #rehearsalPreview QTabBar::tab:selected { color: #edf2fa; border-bottom-color: #ee4259; }
        ''')
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 10, 12, 10)
        row = QHBoxLayout()
        self.title = _label('FCM rehearsal')
        self.title.setStyleSheet('font-size: 14px; font-weight: 600;')
        self.summary = _label('')
        self.summary.setProperty('muted', True)
        row.addWidget(self.title, 1)
        row.addWidget(self.summary)
        layout.addLayout(row)
        self.model = _label('')
        self.model.setProperty('muted', True)
        layout.addWidget(self.model)
        self.tabs = QTabWidget()
        self.tabs.setTabsClosable(True)
        self.tabs.setDocumentMode(True)
        self.tabs.setToolTip('Each tab is an independent task sharing the controller model. '
            'Close a tab to hide its preview; the task keeps running.')
        self.tabs.tabCloseRequested.connect(self._dismiss_tab)
        layout.addWidget(self.tabs, 1)
        note = _label('Isolated branches · live trial continues')
        note.setProperty('muted', True)
        layout.addWidget(note)
        self._frame_type = frame_type
        self.branches = OrderedDict()
        self.retired_ids = OrderedDict()
        self.dismissed_active_ids = set()
        self._next_number = 0
        self.max_workers = 2
        self.auto_hide = QTimer(self)
        self.auto_hide.setSingleShot(True)
        self.auto_hide.timeout.connect(self._hide_finished)
        self.set_max_workers(max_workers)

    @property
    def branch_id(self):
        page = self.tabs.currentWidget()
        return page.identity if page is not None else None

    @property
    def frame(self):
        page = self.tabs.currentWidget()
        return page.frame if page is not None else None

    @property
    def status(self):
        page = self.tabs.currentWidget()
        return page.status if page is not None else self.summary

    @property
    def finished(self):
        return bool(self.branches) and all(page.finished for page in self.branches.values())

    def set_model_label(self, value):
        self.model.setText(value[:160] if isinstance(value, str) else '')
        self.model.setVisible(bool(self.model.text()))

    def set_max_workers(self, value):
        if type(value) is not int or not 1 <= value <= 8:
            raise ValueError('Rehearsal preview task capacity must be from 1 to 8.')
        self.max_workers = value
        while len(self.branches) > value:
            identity = next((key for key, page in self.branches.items() if page.finished), next(iter(self.branches)))
            self._remove(identity, dismissed=True)
        self._update_summary()

    def _retire(self, identity):
        self.retired_ids[identity] = None
        self.retired_ids.move_to_end(identity)
        while len(self.retired_ids) > self.RETIRED_IDS:
            self.retired_ids.popitem(last=False)

    def _remove(self, identity, *, retire=True, dismissed=False):
        page = self.branches.pop(identity)
        if dismissed and not page.finished:
            # Keep active dismissals until terminal delivery, independently of
            # the bounded completed-ID history. No frame/event is retained.
            self.dismissed_active_ids.add(identity)
        if retire:
            self._retire(identity)
        self.tabs.removeTab(self.tabs.indexOf(page))
        page.clear_frame()
        page.setParent(None)
        page.deleteLater()

    def _update_summary(self):
        active = sum(not page.finished for page in self.branches.values())
        self.summary.setText(f'{active} active' if active else 'Completed' if self.branches else '')

    def observe(self, event):
        identity = event.get('request_id') or event.get('branch_id')
        status = event.get('status')
        if (not isinstance(identity, str) or not identity or not isinstance(status, str)
                or status not in self.ACTIVE | self.TERMINAL):
            return
        if identity in self.dismissed_active_ids:
            if status in self.TERMINAL:
                self.dismissed_active_ids.remove(identity)
                self._retire(identity)
            return
        if identity in self.retired_ids:
            return
        page = self.branches.get(identity)
        if page is not None and page.finished:
            return
        if page is None:
            active = sum(not existing.finished for existing in self.branches.values())
            if status in self.ACTIVE and active + len(self.dismissed_active_ids) >= self.max_workers:
                return
            if len(self.branches) >= self.max_workers:
                completed = next((key for key, existing in self.branches.items() if existing.finished), None)
                if completed is None:
                    return
                self._remove(completed)
            self._next_number += 1
            page = _BranchPage(self._frame_type, identity, self._next_number)
            self.branches[identity] = page
            index = self.tabs.addTab(page, f'Task {page.number}')
            if not self.isVisible():
                self.tabs.setCurrentIndex(index)
        self.auto_hide.stop()
        question = event.get('question')
        if isinstance(question, str):
            page.question.setText(question[:300] + ('…' if len(question) > 300 else ''))
        page.status.setText(status.capitalize())
        self.tabs.setTabText(self.tabs.indexOf(page), f'Task {page.number} · {status.capitalize()}')
        png = event.get('frame_png')
        if isinstance(png, bytes) and 0 < len(png) <= 16 * 1024 * 1024:
            page.frame.set_frame(png)
        if not page.frame._source.isNull() and not self.isVisible():
            self.show()
        page.finished = status in self.TERMINAL
        self._update_summary()
        if self.finished and self.isVisible():
            self.auto_hide.start(self.FINAL_DWELL_MS)

    def end_run(self):
        for page in self.branches.values():
            if not page.finished:
                page.finished = True
                page.status.setText('Stopped')
                self.tabs.setTabText(self.tabs.indexOf(page), f'Task {page.number} · Stopped')
        self._update_summary()
        if self.branches and self.isVisible():
            self.auto_hide.start(self.FINAL_DWELL_MS)

    def _hide_finished(self):
        self.auto_hide.stop()
        if any(not page.finished for page in self.branches.values()):
            return
        for identity in list(self.branches):
            self._remove(identity)
        self.hide()
        self._update_summary()

    def reset(self):
        self.auto_hide.stop()
        for identity in list(self.branches):
            self._remove(identity, retire=False)
        self.retired_ids.clear()
        self.dismissed_active_ids.clear()
        self._next_number = 0
        self.hide()
        self._update_summary()

    def _dismiss_tab(self, index):
        page = self.tabs.widget(index)
        if page is not None:
            self._remove(page.identity, dismissed=True)
        self._update_summary()
        if not self.branches:
            self.auto_hide.stop()
            self.hide()
        elif self.finished:
            self.auto_hide.start(self.FINAL_DWELL_MS)

    def _dismiss_visible(self):
        self.auto_hide.stop()
        for identity in list(self.branches):
            self._remove(identity, dismissed=True)
        self._update_summary()

    def closeEvent(self, event):
        self._dismiss_visible()
        super().closeEvent(event)

    def reject(self):
        self._dismiss_visible()
        super().reject()
