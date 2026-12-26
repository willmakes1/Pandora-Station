"""Scoped recommendations and saved preferences, without inference."""
import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import pytest
from PyQt6.QtWidgets import QApplication
from pandora import config
from pandora.cache import DORY2_MODEL_ID as DORY, QWEN4_IQ4_XS_ID as QWEN
from pandora.gui import MainWindow


def test_recommended_patch_is_scoped_and_preserves_model_maps():
    saved = dict(config.DEFAULTS, agent_model=DORY, agent_model_engines={QWEN: 'strata'})
    patch = config.recommended_dory_settings(saved, platform_name='win32')
    assert {key: patch[key] for key in config.DORY_RECOMMENDED_DEFAULTS} == config.DORY_RECOMMENDED_DEFAULTS
    assert patch['agent_model_engines'] == {QWEN: 'strata', DORY: 'strata_dory'}
    assert saved['agent_model_engines'] == {QWEN: 'strata'}
    assert 'agent_temperature' not in patch
    assert config.DEFAULTS['agent_context'] == 65536
    assert config.DEFAULTS['agent_strata_prompt_cache'] is False
    for key in ('agent_web_access_enabled', 'agent_web_interaction_enabled', 'agent_web_allow_all_domains'):
        assert config.DEFAULTS[key] is False
    assert config.DEFAULTS['agent_web_allowed_sites'] == []
    for platform in ('darwin', 'linux'):
        with pytest.raises(ValueError, match='Windows'):
            config.recommended_dory_settings(saved, platform_name=platform)


def test_legacy_saved_preferences_are_recognized_without_rewriting(tmp_path, monkeypatch):
    monkeypatch.setattr(config, 'DATA', tmp_path)
    saved = {'agent_model': DORY, 'dory_loops': 4, 'agent_dory_self_draft': True,
             'agent_dory_adaptive_draft': True, 'agent_dory_draft_window_max': 16}
    path = tmp_path / 'settings.json'
    config.atomic_json(path, saved)
    before = path.read_bytes()
    loaded = config.load_settings()
    assert loaded['dory_preferences_initialized'] is True
    assert all(loaded[key] == value for key, value in saved.items())
    assert path.read_bytes() == before
    assert not config.has_dory_preferences(config.DEFAULTS)
    assert config.has_dory_preferences(config.DEFAULTS | {'agent_dory_self_draft': True})


@pytest.fixture
def window(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(config, 'DATA', tmp_path)
    monkeypatch.setattr('pandora.gpu_devices.gpu_inventory', lambda **kwargs: [])
    monkeypatch.setattr('pandora.vision_defaults.local_vision_catalog', lambda *args, **kwargs: [])
    monkeypatch.setattr('pandora.dory_runtime.native_available', lambda: True)
    widget = MainWindow()
    widget._platform_name = 'win32'
    widget.set_cached_agent_models([QWEN, DORY])
    try:
        yield widget
    finally:
        widget.close()
        widget.deleteLater()
        app.processEvents()


@pytest.mark.parametrize('memory_mib,expected_context', [(0, 24576), (8192, 24576), (12288, 98304)])
def test_first_selection_context_guard_and_other_model_restore(window, memory_mib, expected_context):
    original = dict(config.DEFAULTS, agent_provider='llama_cached', agent_model=QWEN,
                    agent_context=24576, agent_temperature=.39, agent_strata_prompt_cache=False)
    window.apply_settings(original)
    window._dory_gpu_devices = ([{'uuid': 'GPU-00000000-0000-0000-0000-000000000000',
                                  'total_mib': memory_mib}] if memory_mib else [])
    window.agent_tab_model.setCurrentIndex(window.agent_tab_model.findData(DORY))
    expected = config.DORY_RECOMMENDED_DEFAULTS | {'agent_context': expected_context}
    saved = window.settings()
    assert {key: saved[key] for key in expected} == expected
    assert saved['agent_model_engines'][DORY] == 'strata_dory'
    window.apply_settings({'dory_loops': 3, 'agent_dory_lookahead': 17,
                           'agent_context': 128000, 'agent_strata_prompt_cache': False})
    window.agent_tab_model.setCurrentIndex(window.agent_tab_model.findData(QWEN))
    restored = window.settings()
    for key in ('agent_context', 'agent_temperature', 'agent_strata_prompt_cache'):
        assert restored[key] == original[key]
    window.agent_tab_model.setCurrentIndex(window.agent_tab_model.findData(DORY))
    restored = window.settings()
    assert restored['dory_loops'] == 3 and restored['agent_dory_lookahead'] == 17
    assert restored['agent_context'] == 128000 and not restored['agent_strata_prompt_cache']
    window.agent_dory_recommended.click()
    saved = window.settings()
    assert {key: saved[key] for key in config.DORY_RECOMMENDED_DEFAULTS} == config.DORY_RECOMMENDED_DEFAULTS
    assert saved['agent_temperature'] == restored['agent_temperature']


@pytest.mark.parametrize('platform,device', [('darwin', 'auto'), ('linux', 'auto'), ('win32', 'cpu')])
def test_unavailable_preset_does_not_replace_runtime(window, platform, device):
    window._platform_name = platform
    window.apply_settings(dict(config.DEFAULTS, agent_provider='llama_cached', agent_model=QWEN,
                               agent_context=24576, reasoning_gpu_device=device))
    window.agent_tab_model.setCurrentIndex(window.agent_tab_model.findData(DORY))
    assert window.agent_qwen4_engine.currentData() == 'auto'
    assert not window.agent_dory_recommended.isEnabled()
    before = window.settings()
    window._apply_dory_recommended()
    assert window.settings() == before


@pytest.mark.parametrize('current_mode', ('agent_dory_lookup_draft', 'agent_dory_q4_lanes', 'agent_dory_plain_q4'))
def test_legacy_adaptive_roundtrip_and_explicit_replacement(window, current_mode):
    saved = dict(config.DEFAULTS, agent_provider='llama_cached', agent_model=DORY,
                 agent_model_engines={DORY: 'strata_dory'}, dory_loops=4,
                 agent_dory_self_draft=True, agent_dory_adaptive_draft=True,
                 agent_dory_draft_window_max=16)
    window.apply_settings(saved)
    config.save_settings(window.settings())
    window.apply_settings(config.load_settings())
    assert window.settings()['agent_dory_adaptive_draft'] is True
    assert window.settings()['agent_dory_draft_window_max'] == 16
    assert not window.agent_dory_legacy_notice.isHidden()
    for key in ('agent_dory_self_draft', 'agent_dory_adaptive_draft', 'agent_dory_parallel_draft'):
        assert getattr(window, key).isHidden()
    getattr(window, current_mode).setChecked(True)
    current = window.settings()
    assert window.agent_dory_legacy_notice.isHidden()
    for key in ('agent_dory_self_draft', 'agent_dory_adaptive_draft', 'agent_dory_parallel_draft'):
        assert current[key] is False
    from pandora.cached_llama import cached_runtime_options
    effective = cached_runtime_options(current)
    assert effective['dory_self_draft'] is False
    assert not effective.get('dory_adaptive_draft')
    assert not effective.get('dory_parallel_draft')
