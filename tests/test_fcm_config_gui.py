"""Fast-controller controls stay independent from existing reasoner profiles."""
import os
from copy import deepcopy

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import pytest
from PyQt6.QtWidgets import QApplication

from pandora import config
from pandora.cache import DORY2_MODEL_ID, QWEN4_IQ4_XS_ID
from pandora.gui import MainWindow

LFM = config.FCM_DEFAULTS['agent_fcm_model']
CONTROLLER_GPU = 'GPU-11111111-1111-1111-1111-111111111111'
MISSING_GPU = 'GPU-22222222-2222-2222-2222-222222222222'


@pytest.fixture
def window(monkeypatch, tmp_path):
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(config, 'DATA', tmp_path)
    monkeypatch.setattr('pandora.gpu_devices.gpu_inventory', lambda **kwargs: [])
    monkeypatch.setattr('pandora.vision_defaults.local_vision_catalog', lambda *args, **kwargs: [])
    monkeypatch.setattr('pandora.dory_runtime.native_available', lambda: True)
    widget = MainWindow()
    yield widget
    widget.close()
    widget.deleteLater()
    app.processEvents()


def test_defaults_validate_and_recover_without_changing_saved_reasoner(monkeypatch, tmp_path):
    monkeypatch.setattr(config, 'DATA', tmp_path)
    original = dict(agent_provider='llama_cached', agent_model=QWEN4_IQ4_XS_ID,
                    agent_context=98304, agent_temperature=.39, agent_qwen4_engine='strata', sampling_revision=1)
    path = tmp_path / 'settings.json'
    config.atomic_json(path, original)
    before = path.read_bytes()
    loaded = config.load_settings()
    assert {key: loaded[key] for key in original} == original
    assert {key: loaded[key] for key in config.FCM_DEFAULTS} == config.FCM_DEFAULTS
    assert path.read_bytes() == before and loaded['agent_fcm_enabled'] is False
    for changes in ({'agent_fcm_enabled': 1}, {'agent_fcm_model': '../private.gguf'},
                    {'agent_fcm_device': 'cuda:0'},
                    {'agent_fcm_effort_mode': 'inherit'}, {'agent_fcm_effort_mode': []},
                    {'agent_fcm_reasoning_effort': 'medium'}, {'agent_fcm_reasoning_effort': True},
                    {'agent_fcm_threads': True}, {'agent_fcm_context': 131072},
                    {'agent_fcm_max_workers': True}, {'agent_fcm_max_workers': 0},
                    {'agent_fcm_max_workers': 9}, {'agent_fcm_max_workers': 2.5},
                    {'agent_fcm_context': 1024, 'agent_fcm_max_tokens': 1024}):
        with pytest.raises(ValueError):
            config.save_settings(original | changes)
    config.atomic_json(path, original | {'agent_fcm_enabled': 'true', 'agent_fcm_context': -1,
                                       'agent_fcm_max_tokens': 99999, 'agent_fcm_threads': 0,
                                       'agent_fcm_effort_mode': [], 'agent_fcm_reasoning_effort': 'medium'})
    recovered = config.load_settings()
    assert {key: recovered[key] for key in config.FCM_DEFAULTS} == config.FCM_DEFAULTS
    assert {key: recovered[key] for key in original} == original


@pytest.mark.parametrize('enabled', [False, True])
def test_explicit_saved_controller_choice_survives_default_change(monkeypatch, tmp_path, enabled):
    monkeypatch.setattr(config, 'DATA', tmp_path)
    path = tmp_path / 'settings.json'
    config.atomic_json(path, {'agent_fcm_enabled': enabled})
    before = path.read_bytes()
    assert config.load_settings()['agent_fcm_enabled'] is enabled
    assert path.read_bytes() == before


def test_controller_controls_are_advanced_cached_only_and_round_trip(window):
    assert window.settings()['enable_thinking'] is True
    assert window.settings()['agent_reasoning_effort'] == 'high'
    window.set_cached_agent_models([DORY2_MODEL_ID, LFM, 'unregistered-model'])
    available = [window.agent_fcm_model.itemData(i) for i in range(window.agent_fcm_model.count())]
    assert available[0] == LFM and 'unregistered-model' not in available
    assert not window.agent_fcm_enabled.isChecked() and not window.agent_fcm_model.isEnabled()
    assert 'experimental' in window.agent_fcm_enabled.text()
    for field in (window.agent_fcm_enabled, window.agent_fcm_model,
                  window.agent_fcm_context, window.agent_fcm_max_tokens, window.agent_fcm_threads,
                  window.agent_fcm_max_workers,
                  window.agent_fcm_device, window.agent_fcm_effort_mode, window.agent_fcm_reasoning_effort):
        assert window.agent_sections.advanced_scroll.isAncestorOf(field)
        assert field.toolTip() and field.property('nextTurnPreference')
    saved = dict(agent_fcm_enabled=True, agent_fcm_model=DORY2_MODEL_ID,
                 agent_fcm_context=4096, agent_fcm_max_tokens=512, agent_fcm_threads=3,
                 agent_fcm_max_workers=8)
    window.apply_settings(saved)
    assert window.agent_fcm_model.isEnabled()
    assert window.agent_fcm_threads.isEnabled() and window.agent_fcm_threads.value() == 3
    assert window.agent_fcm_max_workers.minimum() == 1 and window.agent_fcm_max_workers.maximum() == 8
    assert 'full configured context' in window.agent_fcm_max_workers.toolTip()
    assert {key: window.settings()[key] for key in saved} == saved
    window.set_cached_agent_models([LFM])
    assert 'Unavailable' in window.agent_fcm_model.currentText()
    assert window.settings()['agent_fcm_model'] == DORY2_MODEL_ID
    window.agent_sections.tabs.setCurrentIndex(1)
    window.agent_sections.tabs.setCurrentIndex(0)
    assert {key: window.settings()[key] for key in saved} == saved


def test_controller_device_is_independent_and_preserves_missing_uuid(window, monkeypatch):
    monkeypatch.setattr('pandora.gpu_devices.gpu_inventory', lambda **kwargs: [dict(
        uuid=CONTROLLER_GPU, name='Controller GPU', total_mib=6144)])
    other = MainWindow()
    try:
        assert other.agent_fcm_device.currentData() == 'cpu'
        assert other.agent_fcm_device.findData(CONTROLLER_GPU) >= 0
        other.apply_settings(dict(agent_fcm_enabled=True, agent_fcm_device=CONTROLLER_GPU,
                                  reasoning_gpu_device='cpu'))
        assert other.agent_fcm_device.isEnabled()
        assert other.settings()['agent_fcm_device'] == CONTROLLER_GPU
        assert other.settings()['reasoning_gpu_device'] == 'cpu'
        other.apply_settings({'agent_fcm_device': MISSING_GPU})
        assert 'Unavailable' in other.agent_fcm_device.currentText()
        assert other.settings()['agent_fcm_device'] == MISSING_GPU
        other.agent_fcm_enabled.setChecked(False)
        assert not other.agent_fcm_device.isEnabled()
        assert other.settings()['agent_fcm_device'] == MISSING_GPU
        config.save_settings(other.settings())
        assert config.load_settings()['agent_fcm_device'] == MISSING_GPU
    finally:
        other.close()
        other.deleteLater()
        QApplication.instance().processEvents()


def test_standalone_lfm_has_32k_and_restores_qwen_and_dory_tuning(window):
    window.set_cached_agent_models([QWEN4_IQ4_XS_ID, DORY2_MODEL_ID, LFM])
    original = dict(agent_provider='llama_cached', agent_model=QWEN4_IQ4_XS_ID,
                    agent_context=98304, agent_temperature=.39, agent_top_p=.91, agent_top_k=21,
                    agent_min_p=.04, enable_thinking=True, agent_strata_prompt_cache=True,
                    agent_qwen4_engine='strata', dory_preferences_initialized=True)
    window.apply_settings(original)
    window.agent_model.setCurrentIndex(window.agent_model.findData(LFM))
    assert window.agent_context.value() == 32768
    assert not window.settings()['enable_thinking']
    assert window.settings()['agent_fcm_enabled'] is config.FCM_DEFAULTS['agent_fcm_enabled']
    window.agent_context.setValue(16384)
    window.agent_samplers['agent_temperature'].setValue(27)
    window.agent_model.setCurrentIndex(window.agent_model.findData(DORY2_MODEL_ID))
    window.agent_context.setValue(49152)
    window.agent_samplers['agent_temperature'].setValue(83)
    window.agent_model.setCurrentIndex(window.agent_model.findData(QWEN4_IQ4_XS_ID))
    assert {key: window.settings()[key] for key in original} == original
    window.agent_model.setCurrentIndex(window.agent_model.findData(LFM))
    assert window.agent_context.value() == 16384 and window.agent_samplers['agent_temperature'].value() == 27
    window.agent_model.setCurrentIndex(window.agent_model.findData(DORY2_MODEL_ID))
    assert window.agent_context.value() == 49152 and window.agent_samplers['agent_temperature'].value() == 83
    snapshot = deepcopy(window.settings())
    config.save_settings(snapshot)
    assert {key: config.load_settings()[key] for key in config.FCM_DEFAULTS} == config.FCM_DEFAULTS
    assert config.load_settings()['agent_model_tuning'] == snapshot['agent_model_tuning']


def test_first_other_family_does_not_inherit_lfm_context():
    original = dict(agent_model=LFM, agent_context=8192, agent_strata_prompt_cache=False,
                    agent_model_tuning={'shared': {'agent_context': 98304, 'agent_strata_prompt_cache': True}})
    assert config.model_tuning_for(original, DORY2_MODEL_ID)['agent_context'] == 98304
    fresh = config.model_tuning_for(dict(agent_model=LFM, agent_context=32768), QWEN4_IQ4_XS_ID)
    assert fresh['agent_context'] == config.DEFAULTS['agent_context']


def test_harness_validates_controller_fields_as_one_setting_group(monkeypatch):
    from pandora.harness_profiles import harness_profile, validate_profile_changes
    from pandora.harness_packages import PORTABLE_SETTINGS
    monkeypatch.setattr('pandora.gpu_devices.gpu_inventory', lambda **kwargs: [])
    values = dict(config.DEFAULTS)
    node = next(node for node in harness_profile(values)['graph']['nodes'] if node['id'] == 'fast_controller')
    assert node['attributes'] == config.FCM_DEFAULTS
    assert config.FCM_DEFAULTS.keys() - {'agent_fcm_device'} <= PORTABLE_SETTINGS
    assert 'agent_fcm_device' not in PORTABLE_SETTINGS
    assert validate_profile_changes(values, {'agent_fcm_device': CONTROLLER_GPU}) == {'agent_fcm_device': CONTROLLER_GPU}
    changes = dict(agent_fcm_enabled=True, agent_fcm_context=2048, agent_fcm_max_tokens=512, agent_fcm_max_workers=4)
    assert validate_profile_changes(values, changes) == changes
    with pytest.raises(ValueError, match='smaller'):
        validate_profile_changes(values, dict(agent_fcm_context=1024, agent_fcm_max_tokens=1024))
    effort = {'agent_fcm_effort_mode': 'auto', 'agent_fcm_reasoning_effort': 'high'}
    assert validate_profile_changes(values, effort) == effort
    assert node['attribute_schema']['agent_fcm_max_workers']['default'] == 2
    assert node['attribute_schema']['agent_fcm_max_workers']['maximum'] == 8
    for key in effort:
        assert node['attribute_schema'][key]['type'] == 'string'


def test_agent_archive_restores_controller_preferences_without_machine_paths(monkeypatch):
    from pandora import agent_archive
    monkeypatch.setattr(agent_archive, '_import_memory_pool', lambda *args: 1024)
    saved = config.FCM_DEFAULTS | {'agent_fcm_enabled': True, 'agent_fcm_threads': 3, 'agent_fcm_max_workers': 6,
        'agent_fcm_model': QWEN4_IQ4_XS_ID, 'agent_fcm_effort_mode': 'auto', 'agent_fcm_reasoning_effort': 'high'}
    restored = agent_archive._restore_settings(agent_archive._scrub_settings(deepcopy(saved)))
    assert {key: restored[key] for key in saved} == saved


def test_controller_toggle_refreshes_native_reasoner_observer(window):
    from pandora.vision_defaults import GEMMA_ID
    window.set_cached_agent_models([QWEN4_IQ4_XS_ID, LFM])
    window.apply_settings(dict(agent_provider='llama_cached', agent_model=QWEN4_IQ4_XS_ID,
                               agent_fcm_enabled=False))
    window._vision_observer_catalog = [dict(id=QWEN4_IQ4_XS_ID, native_vision=True),
                                       dict(id=GEMMA_ID, native_vision=True)]
    window._sync_vision_observer_controls()
    assert window.agent_observer_model.currentData() == ''
    window.agent_fcm_enabled.setChecked(True)
    assert window.agent_observer_model.currentData() == GEMMA_ID
    window.agent_fcm_enabled.setChecked(False)
    assert window.agent_observer_model.currentData() == ''


def test_controller_effort_modes_are_independent_and_unsupported_selection_survives(window):
    window.set_cached_agent_models([QWEN4_IQ4_XS_ID, DORY2_MODEL_ID, LFM])
    original = dict(agent_provider='llama_cached', agent_model=QWEN4_IQ4_XS_ID,
                    agent_reasoning_effort='low', agent_routine_reasoning_effort='inherit',
                    enable_thinking=True, agent_context=98304)
    window.apply_settings(original | dict(agent_fcm_enabled=True, agent_fcm_model=QWEN4_IQ4_XS_ID,
        agent_fcm_effort_mode='user', agent_fcm_reasoning_effort='high'))
    level = window.agent_fcm_reasoning_effort
    assert level.currentData() == 'high'
    assert level.model().item(level.findData('high')).isEnabled()
    assert not level.model().item(level.findData('on')).isEnabled()
    assert window.agent_fcm_effort_label.text() == 'Reasoning level'
    window.agent_fcm_effort_mode.setCurrentIndex(window.agent_fcm_effort_mode.findData('auto'))
    assert window.agent_fcm_effort_label.text() == 'Effort ceiling'
    assert level.currentData() == 'high'
    window.agent_fcm_model.setCurrentIndex(window.agent_fcm_model.findData(LFM))
    assert level.currentData() == 'high' and 'unsupported' in level.currentText()
    assert not level.model().item(level.findData('high')).isEnabled()
    assert level.model().item(level.findData('off')).isEnabled()
    values = window.settings()
    assert values['agent_fcm_effort_mode'] == 'auto' and values['agent_fcm_reasoning_effort'] == 'high'
    assert {key: values[key] for key in original} == original
    config.save_settings(values)
    assert config.load_settings()['agent_fcm_reasoning_effort'] == 'high'
    level.setCurrentIndex(level.findData('off'))
    assert window.settings()['agent_fcm_reasoning_effort'] == 'off'
    window.agent_fcm_model.setCurrentIndex(window.agent_fcm_model.findData(DORY2_MODEL_ID))
    assert level.currentData() == 'off'
    assert level.model().item(level.findData('on')).isEnabled()
    assert not level.model().item(level.findData('low')).isEnabled()
    window.agent_fcm_enabled.setChecked(False)
    assert not level.isEnabled() and not window.agent_fcm_effort_mode.isEnabled()
