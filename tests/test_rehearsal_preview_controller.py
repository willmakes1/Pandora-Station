"""Preview orchestration with fake views and temporary settings only."""
from copy import deepcopy
from unittest.mock import Mock

import pytest

from pandora import config
from pandora.cache import LFM25_MODEL_ID, QWEN4_IQ4_XS_ID
from pandora.rehearsal_preview_mailbox import PreviewMailbox
from pandora.visual_trials_controller import VisualTrialsControllerMixin
import pandora.visual_trials_controller as controller_module


class Controller(VisualTrialsControllerMixin):
    def __init__(self):
        self._closed = False
        self._visual_trial_token = 'current-run'
        self.settings = dict(agent_model=QWEN4_IQ4_XS_ID, agent_fcm_enabled=True,
                             agent_fcm_model=LFM25_MODEL_ID, visual_trial_rehearsal_popup=True)
        self.next_settings = {}
        self._visual_trial_preview_settings = {
            key: self.settings[key] for key in ('agent_fcm_enabled', 'agent_fcm_model')}
        self._rehearsal_preview_mailbox = PreviewMailbox()
        self._rehearsal_preview_mailbox.bind(self._visual_trial_token)
        self.visual_trials_view = Mock()
        self.visual_trial_timer = Mock()
        self.visual_trials = Mock()
        self.window = Mock()
        self.emitted = []

    def current(self):
        return self.settings | self.next_settings

    def emit(self, kind, **event):
        self.emitted.append((kind, event))


def test_many_frames_emit_one_metadata_only_notice_and_deliver_latest():
    host = Controller()
    for step in range(100):
        host._queue_trial_rehearsal_preview('current-run', {'frame_png': bytes([step]), 'step': step})
    assert host.emitted == [('visual_trial_progress', {
        'token': 'current-run', 'rehearsal_preview_ready': True})]
    host.handle_visual_trial_event(host.emitted[0][1])
    host.visual_trials_view.observe_rehearsal_preview.assert_called_once_with({
        'frame_png': bytes([99]), 'step': 99})
    host.visual_trials_view.observe.assert_not_called()
    host.window.set_status.assert_not_called()
    host._queue_trial_rehearsal_preview('current-run', {'step': 100})
    assert len(host.emitted) == 2


def test_stale_ready_notice_does_not_drain_current_frame():
    host = Controller()
    host._queue_trial_rehearsal_preview('old-run', {'step': 'stale'})
    assert not host.emitted
    host._queue_trial_rehearsal_preview('current-run', {'step': 1})
    host.handle_visual_trial_event({'token': 'old-run', 'rehearsal_preview_ready': True})
    host.visual_trials_view.observe_rehearsal_preview.assert_not_called()
    host._queue_trial_rehearsal_preview('current-run', {'step': 2})
    assert len(host.emitted) == 1
    host.handle_visual_trial_event(host.emitted[0][1])
    host.visual_trials_view.observe_rehearsal_preview.assert_called_once_with({'step': 2})


def test_terminal_cleanup_invalidates_queued_and_late_frames():
    host = Controller()
    host._queue_trial_rehearsal_preview('current-run', {'step': 1})
    notice = host.emitted[0][1]
    host.handle_visual_trial_event({'token': 'current-run', 'terminal': True,
                                   'summary': {'status': 'complete'}})
    assert host._visual_trial_token is None and host._visual_trial_preview_settings is None
    assert host._rehearsal_preview_mailbox.take('current-run') is None
    host.visual_trials.release_benchmark.assert_called_once_with()
    host.visual_trials_view.set_running.assert_called_once_with(False)
    host.visual_trial_timer.stop.assert_called_once_with()
    host.handle_visual_trial_event(notice)
    host._queue_trial_rehearsal_preview('current-run', {'step': 'late'})
    host.visual_trials_view.observe_rehearsal_preview.assert_not_called()
    assert len(host.emitted) == 1


def test_live_toggle_persists_only_display_preference_and_uses_run_controller_snapshot(monkeypatch):
    host = Controller()
    host.next_settings = dict(agent_model='future-main', agent_fcm_enabled=False, agent_fcm_model='future-controller')
    disk = deepcopy(host.settings) | {'agent_context': 98304, 'agent_reasoning_effort': 'high'}
    original_disk = deepcopy(disk)
    original_current = deepcopy(host.settings)
    original_next = deepcopy(host.next_settings)
    snapshot = deepcopy(host._visual_trial_preview_settings)
    saved = []
    monkeypatch.setattr(controller_module, 'load_settings', lambda: deepcopy(disk))

    def save(values):
        saved.append(deepcopy(values))
        disk.clear()
        disk.update(deepcopy(values))

    monkeypatch.setattr(controller_module, 'save_settings', save)
    host._queue_trial_rehearsal_preview('current-run', {'step': 1})
    host._save_trial_rehearsal_preview(False)
    assert saved[-1] == original_disk | {'visual_trial_rehearsal_popup': False}
    assert host.settings == original_current | {'visual_trial_rehearsal_popup': False}
    preferences = host.visual_trials_view.set_rehearsal_preview_preferences.call_args.kwargs
    assert preferences['enabled'] is False and preferences['fcm_enabled'] is True
    assert 'LFM' in preferences['model_label']
    assert host._rehearsal_preview_mailbox.take('current-run') is None
    host._save_trial_rehearsal_preview(True)
    assert saved[-1] == original_disk and host.settings == original_current
    preferences = host.visual_trials_view.set_rehearsal_preview_preferences.call_args.kwargs
    assert preferences['enabled'] is True and preferences['fcm_enabled'] is True
    assert host.next_settings == original_next and host._visual_trial_preview_settings == snapshot
    host._queue_trial_rehearsal_preview('current-run', {'step': 2})
    assert len(host.emitted) == 2


def test_invalid_toggle_is_ignored_without_saving_or_changing_run(monkeypatch):
    host = Controller()
    save = Mock()
    monkeypatch.setattr(controller_module, 'save_settings', save)
    before = deepcopy(host.settings)
    host._save_trial_rehearsal_preview('false')
    save.assert_not_called()
    assert host.settings == before
    host.visual_trials_view.set_rehearsal_preview_preferences.assert_not_called()


@pytest.mark.parametrize('invalid', [None, 0, 1, 'false', [], {}])
def test_popup_boolean_validation_and_load_recovery_use_temporary_settings(monkeypatch, tmp_path, invalid):
    monkeypatch.setattr(config, 'DATA', tmp_path)
    path = tmp_path / 'settings.json'
    original = dict(agent_model=QWEN4_IQ4_XS_ID, agent_context=98304,
                    agent_reasoning_effort='high', sampling_revision=1)
    config.atomic_json(path, original | {'visual_trial_rehearsal_popup': invalid})
    before = path.read_bytes()
    loaded = config.load_settings()
    assert loaded['visual_trial_rehearsal_popup'] is config.DEFAULTS['visual_trial_rehearsal_popup']
    assert {key: loaded[key] for key in original} == original
    assert path.read_bytes() == before
    with pytest.raises(ValueError, match='Show rehearsal window'):
        config.save_settings(original | {'visual_trial_rehearsal_popup': invalid})
    assert path.read_bytes() == before
