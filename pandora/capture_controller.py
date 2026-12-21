"""Qt lifecycle and provenance for optional local change capture."""
from contextlib import nullcontext
from functools import wraps
from pathlib import Path

from PyQt6.QtCore import QTimer

from .config import ROOT, DATA
from .modification_log import COMMIT_LOCK


def _current_prompt_id(controller):
    """Use the durable turn ID for chat, preserving older non-chat capture IDs."""
    epoch = getattr(controller, 'chat_epoch', 0)
    turn = getattr(controller, '_active_turn', None)
    if (isinstance(turn, dict) and turn.get('epoch') == epoch and turn.get('prompt_id')
            and turn.get('session_id') == (getattr(controller, 'memory_session_id', None) or '')):
        return turn['prompt_id']
    return str(epoch)


def capture_provenance(owner, actor, source, *, activity_id=None):
    """Freeze identifiers on the dispatching thread, before work can be delayed."""
    controller = getattr(owner, 'controller', owner)
    activity = getattr(owner, 'activity', None) or {}
    return {'actor': actor, 'source': source,
            'session_id': getattr(controller, 'memory_session_id', None) or '',
            'prompt_id': _current_prompt_id(controller),
            'activity_id': activity_id or activity.get('id')}


def capture_context(owner, actor, source, *, activity_id=None, frozen=None):
    controller = getattr(owner, 'controller', owner)
    capture = getattr(controller, 'configuration_capture', None)
    if capture is None:
        return nullcontext()
    return capture.context(**(dict(frozen) if frozen is not None else
                              capture_provenance(owner, actor, source, activity_id=activity_id)))


def capture_origin(actor, source):
    def decorate(method):
        @wraps(method)
        def wrapped(owner, *args, **kwargs):
            with capture_context(owner, actor, source):
                return method(owner, *args, **kwargs)
        return wrapped
    return decorate


class CaptureControllerMixin:
    def initialize_configuration_capture(self):
        self.configuration_capture = None
        self.window.modification_provenance = lambda actor, source: capture_provenance(self, actor, source)
        data = getattr(self.memory, '_owned_data_root', None)
        if data is None:
            parent = self.memory.path.parent
            data = parent.parent if parent.name == 'memory' else parent
        self.capture_timer = QTimer(self.window)
        # Durable atomic-save notifications are immediate. This timer only
        # reconciles GUI-derived state and external source-file edits, so it
        # need not stat the full source inventory on every UI second.
        self.capture_timer.setInterval(5000)
        self.capture_timer.timeout.connect(self.sync_configuration_capture)
        if not getattr(self, '_capture_signal_connected', False):
            self.window.state_dashboard.logging_toggled.connect(self.toggle_modification_capture)
            self._capture_signal_connected = True
        try:
            from .config_mirror import ConfigurationCapture
            self.configuration_capture = ConfigurationCapture(self.memory, Path(data), ROOT,
                storage=self.idle.storage if self._start_idle else None,
                status_callback=lambda status: self.emit('capture_status', **status))
            self.window.state_dashboard.logging.setEnabled(True)
            self.window.state_dashboard.set_capture_status(False)
            self.sync_configuration_capture()
            if self._start_idle: self.capture_timer.start()
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            self.window.state_dashboard.logging.setEnabled(False)
            self.window.state_dashboard.set_capture_status(False, 'Configuration sync unavailable: '+str(exc))

    def sync_configuration_capture(self):
        capture = getattr(self, 'configuration_capture', None)
        if capture is None or self._recovery is not None:
            return
        try:
            settings = self.current()
            from .persona import voice_options
            from .self_controls import current_self_controls
            prompts = {key: settings.get(key, '') for key in (
                'memory_instruction', 'reflection_instruction', 'avatar_instruction', 'image_prompt_instruction',
                'system_prompt_override', 'voice_prompt_override', 'cosyvoice_prompt_prefix')}
            prompts['effective_conversation_system'] = self.compose_chat_prompt(settings)
            prompts['effective_voice_description'] = voice_options(settings).get('voice_description', '')
            with capture_context(self, 'application', 'runtime_snapshot'):
                capture.sync(settings=settings,
                    runtime={'character_state': self.character_state.snapshot(),
                             'settings_scope': 'Current GUI configuration for next request; not proof of a resident model.'},
                    effective_prompts=prompts, gui_parameters=current_self_controls(self, path=capture.data_root/'self_style.json'), source='runtime_snapshot')
        except (OSError, RuntimeError, ValueError) as exc:
            self.window.state_dashboard.set_capture_status(capture.enabled, 'Configuration sync: '+str(exc))

    def toggle_modification_capture(self, enabled):
        capture = getattr(self, 'configuration_capture', None)
        if capture is None:
            self.window.state_dashboard.set_capture_status(False, 'Change capture unavailable')
            return
        try:
            self.sync_configuration_capture()
            with COMMIT_LOCK:
                if enabled:
                    capture.start(session_id=self.memory_session_id or '', prompt_id=_current_prompt_id(self))
                    self.record_turn_context('capture_start')
                else:
                    self.record_turn_context('capture_stop')
                    capture.stop()
            self.window.state_dashboard.set_capture_status(capture.enabled)
        except (OSError, RuntimeError, ValueError) as exc:
            self.window.state_dashboard.set_capture_status(capture.enabled, str(exc))

    def record_turn_context(self, phase):
        """Optional log context only; prompt text never enters the config mirror."""
        capture = getattr(self, 'configuration_capture', None)
        if capture is None:
            return False
        with COMMIT_LOCK:
            if not capture.enabled:
                return False
            turn = dict(getattr(self, '_active_turn', {}))
            if not turn:
                return False
            try:
                return capture.record_change('conversation_context', 'active_turn', None,
                    {'phase': phase, **turn}, actor='application', source='conversation_context',
                    session_id=turn.get('session_id', ''), prompt_id=turn.get('prompt_id', ''))
            except Exception as exc:
                try: capture._fail(exc)
                except Exception: pass
        return False

    def close_configuration_capture(self):
        timer = getattr(self, 'capture_timer', None)
        if timer is not None:
            timer.stop(); timer.deleteLater(); self.capture_timer = None
        capture = getattr(self, 'configuration_capture', None)
        if capture is not None:
            self.record_turn_context('capture_close')
            capture.close()
            self.configuration_capture = None
        self.window.state_dashboard.set_capture_status(False)

    def capture_graph_change(self, action, parameters, result, *, before=None, activity_id=None):
        capture = getattr(self, 'configuration_capture', None)
        if capture is not None and capture.enabled:
            try:
                # The worker carries the originating dispatch context. Reading
                # live controller IDs here can attach a commit to a later turn.
                return capture.record_change('graph_action', action, before,
                    {'parameters': parameters, 'committed_result': result,
                     'state': self.capture_graph_snapshot(action, parameters)}, actor='reflection', source='validated_idle_action',
                    activity_id=activity_id)
            except Exception as exc:
                # Capture is optional observation of an already committed tool.
                # Its failure must not make that successful tool appear failed.
                try: capture._fail(exc)
                except Exception: pass
        return False

    def capture_graph_snapshot(self, action, parameters):
        try:
            return self._capture_graph_snapshot(action, parameters)
        except Exception as exc:
            # Optional observation must not invalidate a successful tool action.
            return {'capture_error': str(exc)[:300]}

    def _capture_graph_snapshot(self, action, parameters):
        capture = getattr(self, 'configuration_capture', None)
        if capture is None or not capture.enabled:
            return None
        if action == 'update_agenda': return self.memory.current_agenda()
        if action in {'update_skill', 'remove_skill'}: return self.memory.get_skill(parameters['id'])
        selected = []
        if action == 'update_knowledge':
            for group, table, key in (('types', 'KnowledgeType', 'name'), ('entities', 'KnowledgeEntity', 'id'),
                                      ('claims', 'KnowledgeClaim', 'id')):
                selected.extend((table, key, row[key]) for row in parameters['patch'].get(group, []))
        elif action == 'remove_knowledge':
            table, key = {'type': ('KnowledgeType', 'name'), 'entity': ('KnowledgeEntity', 'id'),
                          'claim': ('KnowledgeClaim', 'id')}[parameters['kind']]
            selected.append((table, key, parameters['id']))
        if not selected: return None
        from .memory import _rows
        result = []
        with self.memory._operation() as conn:
            for table, key, value in selected[:18]:
                rows = _rows(conn, f'MATCH (n:{table} {{{key}:$value}}) RETURN n', {'value': value})
                record = {k:v for k,v in rows[0]['n'].items() if not k.startswith('_')} if rows else None
                result.append({'type': table, 'id': value, 'record': record})
        return result
