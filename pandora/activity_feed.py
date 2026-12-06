"""Fetch the visible Activity panel's small read model without holding the GUI thread."""
from threading import Thread

from PyQt6.QtCore import QObject, Qt, QTimer, pyqtSignal

from .activity_overview import activity_overview, empty_overview


class ActivityFeed(QObject):
    completed = pyqtSignal(object, dict)

    def __init__(self, coordinator):
        super().__init__(coordinator)
        self.coordinator = coordinator
        self.window = coordinator.controller.window
        self.scope = None
        self.loading = False
        self.again = False
        self.completed.connect(self._apply, Qt.ConnectionType.QueuedConnection)
        self.window.activity_overview_requested.connect(self.refresh)
        QTimer.singleShot(0, self.refresh)

    def _scope(self):
        controller = self.coordinator.controller
        return (controller.memory, getattr(controller, 'memory_session_id', '') or '',
                getattr(controller, 'active_speaker_id', '') or '')

    def _status(self):
        idle = self.coordinator
        if not idle.engine.policy.enabled:
            status = 'Self-assessment off'
        elif idle.working():
            status = 'Self-assessment running'
        elif not idle.timer.isActive():
            status = 'Self-assessment paused'
        elif idle.status_text in {'Waiting for quiet time', 'Resting between activities', 'Hourly activity budget reached'}:
            status = 'Self-assessment · ' + idle.status_text
        else:
            status = 'Self-assessment waiting'
        controller = idle.controller
        job = getattr(controller, 'job', None)
        if job and job.is_alive():
            status += ' · ' + {'chat': 'Responding to conversation', 'live_asr': 'Transcribing speech',
                               'image_plan': 'Preparing an image', 'activation': 'Activating'}.get(
                                   getattr(controller, 'job_kind', ''), 'Foreground task running')
        return status

    def refresh(self, activities=None, agenda=None):
        if self.coordinator.closed or not self.window.activity_overview_visible():
            return
        scope = self._scope()
        status = self._status()
        if scope != self.scope:
            self.scope = scope
            self.window.set_activity_overview(empty_overview(status))
        if self.loading:
            self.again = True
            return
        self.loading = True

        def read():
            try:
                snapshot = activity_overview(*scope, status, activities=activities, agenda=agenda)
            except (OSError, RuntimeError, ValueError) as exc:
                message = 'Local activity records are unavailable.'
                if 'buffer pool is full' in str(exc).lower():
                    message = 'The local memory cache is too small to load activity history.'
                snapshot = empty_overview(status, error=message)
            try:
                self.completed.emit(scope, snapshot)
            except RuntimeError:
                pass  # The owning window was destroyed while the single read was finishing.
        Thread(target=read, name='Pandora activity overview', daemon=True).start()

    def _apply(self, scope, snapshot):
        self.loading = False
        if self.coordinator.closed or not self.window.activity_overview_visible():
            self.again = False
            return
        if scope == self._scope():
            snapshot['scheduler'] = self._status()
            self.window.set_activity_overview(snapshot)
        else:
            self.again = True
        if self.again:
            self.again = False
            self.refresh()
