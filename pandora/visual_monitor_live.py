"""Watch an existing project run. No model calls, program launches, or VM desktop capture."""
from __future__ import annotations

import threading

from PyQt6.QtCore import Qt, QTimer, QUrl, pyqtSignal
from PyQt6.QtGui import QImage
from PyQt6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from .project_workspace_ui import ACTIVE_STATES, ProjectWorkspaceDialog


def _visual(run):
    return (run.get('state') in ACTIVE_STATES and run.get('runtime') != 'editor'
            and (run.get('preview') or {}).get('kind') in ('web', 'native'))


def _discover(client):
    """Manual discovery only. Prefer real displays over possible Python/Node servers."""
    runs = [r for r in client.files().get('active_runs', ()) if _visual(r)]
    if not runs:
        return ''
    return max(runs, key=lambda r: (r['preview']['kind'] == 'native' or r.get('runtime') == 'web',
                                    r.get('created', 0)))['run_id']


def _background(fn):
    threading.Thread(target=fn, name='Visual Monitor', daemon=True).start()


class LivePreview(QWidget):
    """A passive viewer. The parent controls visibility, minimization and history."""

    ready = pyqtSignal(dict)
    ended = pyqtSignal(dict)
    snapshot = pyqtSignal(dict, QImage)
    problem = pyqtSignal(str)
    _answer = pyqtSignal(int, object, str, object, str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.client = None
        self.run = {}
        self._target = ''
        self._epoch = 0
        self._suspended = True
        self._busy = self._announced = self._owned = self._web_input = self._captured = False
        self._operator_input = self._releasing = False
        self._errors = 0
        self._bridge = self._view = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        self.status = QLabel('Waiting for a live run')
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        row.addWidget(self.status, 1)
        self.control = QPushButton('Take control')
        self.control.setAutoDefault(False)
        self.control.clicked.connect(self._toggle_input)
        self.control.hide()
        row.addWidget(self.control)
        layout.addLayout(row)
        self.screen = QLabel('No live preview')
        self.screen.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.screen.setMinimumSize(1, 1)
        self.screen.setWordWrap(True)
        layout.addWidget(self.screen, 1)
        self._poll = QTimer(self)
        self._poll.setSingleShot(True)
        self._poll.timeout.connect(self.refresh)
        self._mirror = QTimer(self)
        self._mirror.setInterval(200)
        self._mirror.timeout.connect(self._paint_mirror)
        self._frame = QTimer(self)
        self._frame.setSingleShot(True)
        self._frame.timeout.connect(self.capture)
        self._answer.connect(self._receive)

    def attach(self, client, run_id):
        if (self._target == run_id and self.client is not None and
                self.client.session_id == client.session_id):
            self.resume()
            return
        self.detach()
        self.client, self._target = client, run_id
        self.resume()

    def discover(self, client):
        self.detach()
        self.client = client
        self.resume()

    def resume(self):
        if self.client is None:
            return False
        if self._suspended:
            self._suspended = False
            self._errors = 0
            self.status.setText('Connecting…')
            self.screen.setText('Waiting for the project window')
            self.refresh()
        return True

    def suspend(self):
        self._suspended = True
        self._epoch += 1
        self._poll.stop()
        self._busy = self._announced = self._web_input = False
        self._drop_view()
        self.control.hide()
        # Never alter input held by the Code workspace or the agent.
        if self._owned and not self._releasing:
            self._return_input(self.client, self._target)
        self._owned = self._releasing = False

    def detach(self):
        self.suspend()
        self.client, self.run, self._target = None, {}, ''
        self._operator_input = self._captured = False
        self.status.setText('Waiting for a live run')
        self.screen.setText('No live preview')

    def _drop_view(self):
        self._mirror.stop()
        self._frame.stop()
        self.screen.clear()
        self.screen.show()
        if self._view is not None:
            view, self._view = self._view, None
            self.layout().removeWidget(view)
            view.stop()
            view.setUrl(QUrl('about:blank'))
            view.hide()
            view.deleteLater()
        if self._bridge is not None:
            _background(self._bridge.close)
            self._bridge = None

    def _return_input(self, client, target):
        def release():
            try:
                client.takeover(target, 'agent')
            except (ValueError, OSError, RuntimeError):
                try:
                    self.problem.emit('Could not confirm input release. Check the run in Code.')
                except RuntimeError:
                    pass  # Application closed.
        _background(release)

    def refresh(self):
        if not self._suspended and not self._busy:
            self._submit('')

    def _submit(self, owner):
        """Only explicit clicks submit an ownership change. Ignore stale responses."""
        self._poll.stop()
        self._busy = True
        self._releasing = owner == 'agent'
        epoch, client, target = self._epoch, self.client, self._target

        def work():
            run, error = {}, ''
            try:
                ident = target or _discover(client)
                if ident:
                    response = client.takeover(ident, owner) if owner else client.status(ident)
                    run = response['run']
                    if run.get('run_id') != ident:
                        raise ValueError('Unexpected project identity.')
            except Exception:
                run = {}
                error = 'Input switch failed.' if owner else 'Could not read the live run.'
            try:
                self._answer.emit(epoch, client, owner, run, error)
            except RuntimeError:
                if owner == 'user' and run:
                    self._return_input(client, target)
        _background(work)

    def _receive(self, epoch, client, owner, run, error):
        if epoch != self._epoch:
            if owner == 'user' and run:
                self._return_input(client, run['run_id'])
            elif owner == 'agent' and error:
                self.problem.emit('Could not confirm input release. Check the run in Code.')
            return
        self._busy = self._releasing = False
        if error:
            self._errors += 1
            self.status.setText(error)
            self.control.setEnabled(True)
            if self._errors < 3:
                self._poll.start(1800)
            else:
                self._finish(self.run, error + ' Reopen Live to retry.')
            return
        self._errors = 0
        if not _visual(run):
            self._owned = False
            self._finish(run)
            return
        self.run, self._target = run, run['run_id']
        if owner:
            self._owned = owner == 'user'
        elif run.get('input_owner') == 'agent':
            self._owned = False
        self._operator_input |= run.get('input_owner') == 'user'
        display = run.get('display') or {}
        if display.get('transport') is False:
            self._finish(run, 'Viewer unavailable. Check the Code console.')
            return
        native = run['preview']['kind'] == 'native'
        if run['state'] != 'running' or (native and not display.get('ready', not run.get('visual_controls'))):
            self.status.setText('Waiting for the project window')
            self._poll.start(800)
            return
        source = self._workspace()
        if source is not None:
            # Do not open a second copy of a web game or interrupt an existing player.
            if self._view is not None:
                self._drop_view()
            if not native and not getattr(source.web_view, '_preview_loaded', True):
                if source.web_view._preview_loaded is False:
                    self._finish(run)
                else:
                    self._poll.start(800)
                return
            self._mirror.start()
            self._paint_mirror()
            self._announce()
        elif self._view is None:
            self._mirror.stop()
            self.screen.clear()
            try:
                self._bridge = ProjectWorkspaceDialog._bridge_for(client, run)
                if self._bridge:
                    self._view = ProjectWorkspaceDialog._web_view_for(self._bridge, self, monitor=True)
            except (OSError, ValueError, RuntimeError):
                self._finish(run, 'Could not open the project viewer.')
                return
            if self._view is None:
                self._finish(run, 'Live preview requires Qt WebEngine.')
                return
            view = self._view
            self.screen.hide()
            self.layout().addWidget(view, 1)
            view.setEnabled(False)
            view.loadFinished.connect(lambda ok: self._loaded(view, ok))
            view.show()
            if native:
                self._announce()
        if epoch != self._epoch:
            return
        self._controls()
        if owner == 'user' and self._view:
            self._view.setFocus()
        self._poll.start(1800)

    def _finish(self, run, error=''):
        self.detach()
        if error:
            self.status.setText(error)
            self.problem.emit(error)
        self.ended.emit(run)

    def _loaded(self, view, ok):
        if view is not self._view:
            return
        if not ok:
            # Plain Python and Node programs also advertise an HTTP preview
            # socket. A program that never serves a page needs no popup.
            optional = self.run.get('runtime') in ('python', 'node') and not self._announced
            self._finish(self.run, '' if optional else 'Preview failed to load. Check the Code console.')
            return
        self._announce()
        if self._view is view and not self._captured:
            self._controls()
            self._frame.start(1600 if self.run['preview']['kind'] == 'native' else 450)

    def _announce(self):
        if not self._announced:
            self._announced = True
            self.ready.emit(self.run)

    def _workspace(self):
        window = getattr(self.window().parent(), 'code_workspace_dialog', None)
        if (self.client and window and window.web_view is not None and window.bridge and
                getattr(window.client, 'session_id', None) == self.client.session_id
                and (window.run or {}).get('run_id') == self._target):
            return window
        return None

    def _paint_mirror(self):
        source = self._workspace()
        if not source or not self.isVisible():
            return
        image = source.web_view.grab()
        self.screen.setPixmap(image.scaled(self.screen.size(), Qt.AspectRatioMode.KeepAspectRatio))
        if (not self._captured and not self._operator_input
                and self.run['preview']['kind'] == 'native' and not self._frame.isActive()):
            self._frame.start(1200)

    def capture(self):
        """Grab only the isolated project view. No desktop or operator input capture."""
        if not self.isVisible() or self._suspended or self._operator_input:
            return False
        source = self._workspace()
        view = source.web_view if source else self._view
        if (view is None or not view.isVisible() or not getattr(view, '_preview_loaded', True)
                or (source and self.run['preview']['kind'] == 'web')):
            return False
        image = view.grab().toImage()
        if image.isNull():
            return False
        self._captured = True
        self.snapshot.emit(self.run, image)
        return True

    def _controls(self):
        shared = self.run.get('visual_controls') and self.run.get('input_owner') in ('agent', 'user')
        web = self.run['preview']['kind'] == 'web'
        if self._mirror.isActive():
            self.status.setText('Watching Code')
            self.control.setText('Show in Code')
            self.control.setToolTip('Use the existing preview and controls in Code.')
            self.control.show()
        else:
            mine = self._web_input if web else self._owned
            user = mine or self.run.get('input_owner') == 'user'
            loading = self._view is not None and getattr(self._view, '_preview_loaded', True) is None
            status = 'You have control' if mine else 'Connecting to display…' if loading else 'Watching live'
            if self.run.get('startup_notice') == 'scripts_present_no_main_scene_binding':
                status += '  ·  Scripts found, no script linked in the startup scene'
            self.status.setText(status)
            self.control.setText('Release control' if user else 'Take control')
            self.control.setToolTip('Return input to the agent.' if user else
                                    'Control returns to the agent when you leave live view.')
            self.control.setVisible(bool(web or shared))
            if self._view:
                self._view.setEnabled(mine)
        self.control.setEnabled(True)

    def _toggle_input(self):
        if self._suspended:
            return
        source = self._workspace()
        if source:
            source.popout()
        elif self._view and self.run['preview']['kind'] == 'web':
            self._web_input = not self._web_input
            self._operator_input = True
            self._controls()
            if self._web_input:
                self._view.setFocus()
        elif self._view and self.run.get('visual_controls'):
            self._operator_input = True
            self._epoch += 1  # Supersede an in-flight read, never a second mutation.
            self._view.clearFocus()
            self.control.setEnabled(False)
            self._submit('agent' if self.run.get('input_owner') == 'user' else 'user')
