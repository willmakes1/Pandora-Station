"""One operator window across projects. Watching is independent of agent inference."""
from __future__ import annotations

from collections import deque
import threading
import time

from PyQt6.QtCore import Qt, QEvent, QObject, QTimer, pyqtSignal
from PyQt6.QtWidgets import QDialog, QHBoxLayout, QStackedWidget, QVBoxLayout

from .visual_gallery import Gallery, button, label
from .visual_history import History


def _client():
    from .project_client import ProjectClient
    from .peer_work import configured_sandbox_client
    from .workspace_backend import workspace_config_path
    # Viewing a run must not trigger provisioning or a runtime reinstall.
    return ProjectClient(configured_sandbox_client(workspace_config_path()))


class _Worker(QObject):
    result = pyqtSignal(str, object, object)

    def __init__(self, history, parent):
        super().__init__(parent)
        self.history = history
        self.lock, self.io = threading.Lock(), threading.Lock()
        self.pending = deque()
        self.closed = self.busy = False

    def push(self, op, arg=None):
        with self.lock:
            if self.closed:
                return
            # UI reads collapse. Bound the queue if a bulk renderer outpaces the VM.
            if op in ('items', 'client'):
                self.pending = deque(pair for pair in self.pending if pair[0] != op)
            if len(self.pending) >= 32:
                for i, (name, _) in enumerate(self.pending):
                    if name != 'clear':
                        del self.pending[i]
                        break
                else:
                    return
            self.pending.append((op, arg))
            if not self.busy:
                self.busy = True
                threading.Thread(target=self._run, name='Visual history', daemon=True).start()

    def _run(self):
        while True:
            with self.lock:
                if self.closed or not self.pending:
                    self.busy = False
                    return
                op, arg = self.pending.popleft()
            try:
                result = self._work(op, arg)
            except Exception:
                # A disappearing file or offline VM must never fail an agent action.
                result = None
            if not self.closed:
                try:
                    self.result.emit(op, arg, result)
                except RuntimeError:
                    return

    def _work(self, op, arg):
        if op == 'client':
            client = _client()
            return client if not arg or client.session_id == arg[0] else None
        if op == 'record':
            event, image = arg
            if event.get('kind') == 'review':
                with self.io:
                    found = not self.closed and self.history.mark_review(event)
                if found:
                    return found
            if image is None:
                from .visual_outputs import read_visual
                image = read_visual(event)
            with self.io:
                if not self.closed:
                    return self.history.record(event, image)
        with self.io:
            if not self.closed:
                if op == 'image':
                    return self.history.image(arg)
                if op == 'clear':
                    self.history.clear()
                if op == 'ended':
                    self.history.finish_run(*arg)
                    return
                return self.history.items()

    def shutdown(self):
        with self.lock:
            self.closed = True
            self.pending.clear()
        with self.io:
            pass  # Drain local writes before wipe/restore. Never wait for a remote read.


class MonitorWindow(QDialog):
    dismissed = pyqtSignal()
    minimized = pyqtSignal(bool)

    def __init__(self, window):
        super().__init__(window, Qt.WindowType.Window | Qt.WindowType.WindowMinMaxButtonsHint
                         | Qt.WindowType.WindowCloseButtonHint)
        from .visual_monitor_live import LivePreview
        self.setWindowTitle('Visual Monitor')
        self.setObjectName('visualMonitor')
        self.setMinimumSize(580, 405)
        self.resize(970, 650)
        self.setStyleSheet("""
            QDialog#visualMonitor {background:#0b1018; color:#dce8f5;}
            #visualMonitor QLabel {color:#bdd1e3; background:transparent;}
            #visualMonitor QLabel#monitorTitle {font-size:15px; font-weight:600; color:#eef6ff;}
            #visualMonitor QLabel#monitorNote {color:#86dec5;}
            #visualMonitor QLabel#monitorEmpty {color:#aebed2; border:1px solid #243347; border-radius:9px;}
            #visualMonitor QPushButton, #visualMonitor QComboBox {
              background:#141f2e; color:#dce9f7; border:1px solid #2d4259;
              border-radius:5px; padding:5px 10px; min-height:17px;}
            #visualMonitor QPushButton:hover {background:#233853; border-color:#55799a;}
            #visualMonitor QPushButton:checked {background:#153753; border-color:#52b7ec; color:#abdeff;}
            #visualMonitor QPushButton:disabled {color:#74849b; border-color:#212d3d;}
            #visualMonitor QComboBox QAbstractItemView {
              background:#111c2c; color:#e1efff; selection-background-color:#2c5275;}
            #monitorFilm {background:#090e16; color:#afc5d8; border:1px solid #213244; border-radius:6px;}
            #monitorFilm::item {border:1px solid transparent; padding:3px; border-radius:4px;}
            #monitorFilm::item:selected {border-color:#62c7fb; color:#fff; background:#16304a;}
        """)
        box = QVBoxLayout(self)
        row = QHBoxLayout()
        self.title = label('Visual Monitor')
        self.title.setObjectName('monitorTitle')
        self.title.setMinimumWidth(30)
        self.note = label()
        self.note.setObjectName('monitorNote')
        self.note.setMinimumWidth(1)
        row.addWidget(self.title, 2)
        row.addWidget(self.note, 2)
        self.watch = button('Live', 'Watch a running project in the sandbox.')
        self.history = button('History', 'Browse saved previews and compare builds.')
        self.snap = button('Capture', 'Save the current project frame locally, without a model call.', self._snap)
        self.expand = button('Full screen', 'Toggle full screen.', self._expand)
        for b in (self.watch, self.history, self.snap, self.expand):
            row.addWidget(b)
        self.watch.setCheckable(True)
        self.history.setCheckable(True)
        box.addLayout(row)
        self.pages = QStackedWidget()
        self.live, self.gallery = LivePreview(), Gallery()
        self.gallery.selected.connect(self._selection)
        self.pages.addWidget(self.live)
        self.pages.addWidget(self.gallery)
        box.addWidget(self.pages, 1)
        self.show_live(False)

    def _selection(self, row):
        if self.history.isChecked():
            path = row.get('project_path') or ''
            self.title.setText(path.split('/')[-1] or 'Visual history')
            self.title.setToolTip(path)
            if row:
                self.note.setText('Frame reviewed' if row.get('reviewed') else row.get('end_state', '').capitalize())

    def _expand(self):
        self.showNormal() if self.isFullScreen() else self.showFullScreen()

    def _snap(self):
        if not self.live.capture():
            self.note.setText('Capture unavailable while playing or connecting')

    def show_live(self, active):
        self.watch.setChecked(active)
        self.history.setChecked(not active)
        self.pages.setCurrentWidget(self.live if active else self.gallery)
        self.snap.setVisible(active)
        if active:
            self.gallery.stop()
        else:
            self.title.setText('Visual history')
            self.title.setToolTip('')

    def changeEvent(self, event):
        super().changeEvent(event)
        if event.type() == QEvent.Type.WindowStateChange and hasattr(self, 'live'):
            self.expand.setText('Restore' if self.isFullScreen() else 'Full screen')
            if self.isMinimized() != bool(event.oldState() & Qt.WindowState.WindowMinimized):
                self.minimized.emit(self.isMinimized())

    def reject(self):
        if self.isFullScreen():
            self.showNormal()
        else:
            super().reject()

    def hideEvent(self, event):
        super().hideEvent(event)
        if not self.isMinimized():
            self.dismissed.emit()


class MonitorController(QObject):
    """Lazy window and local cache. The operator's navigation always wins."""
    def __init__(self, app, root=None):
        super().__init__(app.window)
        if root is None:
            from .config import DATA
            root = DATA
        self.app, self.main = app, app.window
        self.storage = History(root, getattr(app, 'storage', None))
        self.dialog = self.worker = None
        self.active = self.pending = self.dismissed = None
        self.manual = False
        self.auto_hide = QTimer(self)
        self.auto_hide.setSingleShot(True)
        self.auto_hide.timeout.connect(self._hide_auto)
        self.main.visual_monitor_requested.connect(self.open)
        self.main.visual_monitor_auto.toggled.connect(self._preference)

    def _get_worker(self):
        if self.worker is None:
            self.worker = _Worker(self.storage, self)
            self.worker.result.connect(self._result)
        return self.worker

    def _window(self):
        if self.dialog is None:
            self.dialog = w = MonitorWindow(self.main)
            w.dismissed.connect(self._dismiss)
            w.minimized.connect(self._minimize)
            w.live.ready.connect(self._ready)
            w.live.ended.connect(self._ended)
            w.live.snapshot.connect(self._snapshot)
            w.live.problem.connect(w.note.setText)
            w.live.control.clicked.connect(self._pin)
            w.expand.clicked.connect(self._pin)
            w.watch.clicked.connect(self._watch)
            w.history.clicked.connect(self._history)
            w.gallery.browsing.connect(self._pin)
            w.gallery.source.connect(self._source)
            w.gallery.request.connect(self._request)
            from PyQt6.QtCore import QSettings
            geometry = QSettings('Pandora Station', 'Visual Monitor').value('geometry')
            if geometry:
                w.restoreGeometry(geometry)
        return self.dialog

    def _request(self, op, arg):
        self._get_worker().push(op, arg)

    def _allowed(self):
        return not any(getattr(self.app, flag, False) for flag in
                       ('_closed', '_private_analysis_active', '_recovery', '_deactivation'))

    def _auto(self):
        return (self._allowed() and not self.manual and self.main.visual_monitor_auto.isChecked()
                and self.main.isVisible() and not self.main.isMinimized()
                and not (self.dialog and self.dialog.isMinimized()))

    def _pin(self):
        self.manual = True
        self.auto_hide.stop()

    def _preference(self, enabled):
        if not enabled and not self.manual and self.dialog:
            self._dismiss()
            self.dialog.hide()

    def _show_auto(self):
        w = self._window()
        if not w.isVisible():
            w.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
            w.show()

    def _hide_auto(self):
        if self.dialog and not self.manual and not self.dialog.isMinimized():
            if self.dialog.underMouse() or self.dialog.isFullScreen():
                self.auto_hide.start(5000)
            else:
                self.dialog.hide()

    def open(self):
        if not self._allowed():
            return
        self._pin()
        self.dismissed = None
        w = self._window()
        shown = w.isVisible()
        w.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, False)
        if w.isMinimized():
            w.showNormal()
        w.show()
        w.raise_()
        w.activateWindow()
        if not shown:
            self._request('items', None)
            self.pending = ()
            self._request('client', ())

    def _history(self):
        self._pin()
        self.pending = None
        self.dialog.live.suspend()
        self.dialog.show_live(False)
        self.dialog.note.clear()
        self._request('items', None)

    def _watch(self):
        self._pin()
        self.dialog.show_live(True)
        self.dialog.note.clear()
        if not self.dialog.live.resume():
            self.pending = ()
            self._request('client', ())

    def _minimize(self, minimized):
        if not self.dialog:
            return
        if minimized:
            self._pin()
            self.dialog.gallery.stop()
            self.dialog.live.suspend()
        elif self.dialog.watch.isChecked():
            self.dialog.live.resume()

    def _dismiss(self):
        self.auto_hide.stop()
        self.dismissed = self.active or self.pending or self.dismissed
        self.active = self.pending = None
        self.manual = False
        if self.dialog:
            from PyQt6.QtCore import QSettings
            QSettings('Pandora Station', 'Visual Monitor').setValue('geometry', self.dialog.saveGeometry())
            self.dialog.gallery.stop()
            self.dialog.live.detach()
            self.dialog.show_live(False)

    def reset(self):
        if self.dialog:
            self._dismiss()
            self.dialog.hide()
            self.dialog.deleteLater()
            self.dialog = None
        if self.worker:
            self.worker.shutdown()
            self.worker.deleteLater()
            self.worker = None
        self.active = self.pending = self.dismissed = None

    def receive(self, message):
        if not self._allowed():
            return
        if message['type'] == 'visual_output':
            event = message.get('visual')
            if isinstance(event, dict) and event.get('kind') in ('review', 'capture'):
                self._request('record', (dict(event, time=time.time()), None))
            return
        key = (message.get('session_id'), message.get('run_id'))
        if not all(key):
            return
        if message.get('state') not in ('running', 'starting', 'launching', 'building'):
            if self.active == key and self.dialog:
                self.dialog.live.refresh()
            return
        if (self._auto() and key not in (self.active, self.pending, self.dismissed)
                and (not self.active or message.get('mode') == 'launch')):
            self.pending = key
            self._request('client', key)

    def _result(self, op, arg, value):
        if self.sender() is not self.worker or not self._allowed():
            return
        w = self.dialog
        if op == 'client':
            if self.pending != arg:
                return
            self.pending = None
            if not value:
                if w and w.isVisible() and w.watch.isChecked():
                    w.live.status.setText('No active workspace. Open Code to check the VM.')
                return
            if arg and self._auto():
                self.active = arg
                self._window().live.attach(value, arg[1])
            elif not arg and w and w.isVisible() and not w.isMinimized():
                w.live.discover(value)
        elif op == 'record':
            event, _ = arg
            if not value:
                if w and w.isVisible():
                    w.note.setText('Preview could not be cached')
                return
            if (self._auto() and not self.active and not self.pending and not event.get('run_id')
                    and not event.get('already_visible') and event.get('kind') != 'review'):
                w = self._window()
                w.gallery.follow = True
                w.gallery.project.setCurrentIndex(0)
                w.gallery.run.setCurrentIndex(0)
                w.show_live(False)
                self._show_auto()
                self.auto_hide.start(15000)
            if w and w.isVisible():
                same_run = event.get('run_id') == (w.live.run or {}).get('run_id')
                if not w.watch.isChecked() or same_run or event.get('kind') == 'review':
                    w.note.setText('Frame reviewed' if event.get('kind') == 'review' else
                                   'Preview saved' if event.get('source') == 'live' else 'Frame captured')
                if w.history.isChecked():
                    self._request('items', None)
        elif w and op in ('items', 'clear'):
            if value is not None:
                w.gallery.set_items(value)
                w.history.setText(f'History  {len(value)}' if value else 'History')
            else:
                w.note.setText('History unavailable')
        elif w and op == 'image' and value is not None:
            w.gallery.loaded(arg, value)

    def _ready(self, run):
        w = self.dialog
        if not w:
            return
        if not self._allowed() or w.isMinimized() or not (self.manual or self._auto()):
            self._dismiss()
            return
        self.auto_hide.stop()
        self.active = (w.live.client.session_id, run['run_id'])
        w.show_live(True)
        path = run.get('project_path') or run.get('runtime') or 'Project'
        w.title.setText(path.split('/')[-1])
        w.title.setToolTip('/work/' + path + '\n' + run.get('revision', ''))
        w.note.setText('Build ' + run.get('revision', '')[:7])
        if not self.manual:
            self._show_auto()

    def _ended(self, run):
        failed = run.get('state') in ('failed', 'timeout', 'lost') or (
            run.get('state') == 'exited' and run.get('exit_code') not in (None, 0))
        if self.active and self.active[1] == run.get('run_id') and run.get('state'):
            self._request('ended', (*self.active, 'failed' if failed else run['state']))
        self.active = None
        if not self.dialog or not self.dialog.isVisible():
            return
        if self.dialog.watch.isChecked():
            self.dialog.show_live(False)
            self.dialog.note.setText('Run failed' if failed else 'Run ended' if run.get('state') in ('stopped','exited')
                                     else self.dialog.note.text() if run else 'No active preview')
            self._request('items', None)
        if not self.manual:
            self.auto_hide.start(2500)

    def _snapshot(self, run, image):
        if not self._allowed() or not self.dialog or not self.dialog.live.client:
            return
        path = run.get('project_path', '')
        item = dict(source='live', session_id=self.dialog.live.client.session_id,
                    label=run.get('runtime', 'Project').capitalize() + ' · Preview',
                    operation='monitor', kind='capture', run_id=run['run_id'], project_path=path,
                    source_path='/'.join(filter(None, (path, run.get('entry', '')))),
                    runtime=run.get('runtime'), revision=run.get('revision'), time=time.time())
        self._request('record', (item, image))

    def _source(self, row):
        try:
            project, path = row.get('project_path', ''), row.get('source_path', '')
            if row.get('session_id') and row['session_id'] != _client().session_id:
                raise ValueError('Different workspace.')
            if project:
                path = path.removeprefix(project + '/')
            self.main.open_code_workspace().open_project_source(project, path)
        except (OSError, RuntimeError, ValueError, KeyError):
            self.dialog.note.setText('Source unavailable in this workspace')
