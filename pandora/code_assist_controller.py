"""Qt-side policy snapshots and shutdown hooks for the independent coder."""
from PyQt6.QtCore import QTimer

from .code_assist_service import CodeAssistService


class CodeAssistControllerMixin:
    def initialize_code_assist(self):
        self.code_assist_service = CodeAssistService(self.memory, self.idle.storage,
            state_provider=self.character_state.snapshot,
            repair_observer=lambda params, result, before, activity_id: self.capture_graph_change(
                'update_skill', params, result, before=before, activity_id=activity_id))
        self.code_assist_timer = QTimer(self.window)
        self.code_assist_timer.setInterval(1000)
        self.code_assist_timer.timeout.connect(self.update_code_assist_policy)
        self.code_assist_timer.start()
        self.update_code_assist_policy()

    def update_code_assist_policy(self):
        service = getattr(self, 'code_assist_service', None)
        if service is None: return
        settings = self.current()  # Only called on Qt's thread.
        service.set_admission_hold(bool(settings.get('operator_activity_hold')))
        service.set_allowed(not (self._closed or self._recovery or self._deactivation)
            and settings.get('reflection_allow_learning', True) and settings.get('reflection_allow_skills', True),
            settings=settings, blocking=False)

    def stop_code_assist(self):
        timer = getattr(self, 'code_assist_timer', None)
        if timer is not None: timer.stop()
        service = getattr(self, 'code_assist_service', None)
        if service is not None: service.stop()

    def close_code_assist(self):
        self.stop_code_assist()
        service = getattr(self, 'code_assist_service', None)
        if service is not None: service.close()
