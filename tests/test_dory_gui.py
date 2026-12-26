"""Local-only GUI settings checks. No model, device or server is required."""
import os

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import pytest
from PyQt6.QtWidgets import QApplication

from pandora import config
from pandora.cache import DORY2_MODEL_ID, QWEN4_IQ4_XS_ID
from pandora.gui import MainWindow


def test_dory_loop_setting_validates_and_recovers(monkeypatch, tmp_path):
    monkeypatch.setattr(config, 'DATA', tmp_path)
    for invalid in [True, 0, 5, 2.0, '4', 'AUTO']:
        with pytest.raises(ValueError, match='Dory loops'):
            config.save_settings({'dory_loops': invalid})
    config.atomic_json(tmp_path / 'settings.json', {'dory_loops': 5})
    assert config.load_settings()['dory_loops'] == 4
    for n in (1, 2, 3, 4, 'auto'):
        config.save_settings({'dory_loops': n})
        assert config.load_settings()['dory_loops'] == n
    with pytest.raises(ValueError, match='self-draft'):
        config.save_settings({'agent_dory_self_draft': 'false'})
    config.atomic_json(tmp_path / 'settings.json', {'agent_dory_self_draft': 'true'})
    assert config.load_settings()['agent_dory_self_draft'] is False
    assert config.load_settings()['agent_dory_draft_tokens'] == 2
    for invalid in (True, 0, 5, '2', 2.0):
        with pytest.raises(ValueError, match='draft tokens'):
            config.save_settings({'agent_dory_draft_tokens': invalid})
    config.atomic_json(tmp_path / 'settings.json', {'agent_dory_draft_tokens': 5})
    assert config.load_settings()['agent_dory_draft_tokens'] == 2
    assert config.load_settings()['agent_dory_adaptive_draft'] is False
    assert config.load_settings()['agent_dory_draft_window_max'] == 8
    with pytest.raises(ValueError, match='adaptive draft'):
        config.save_settings({'agent_dory_adaptive_draft': 'true'})
    for invalid in (True, 0, 3, 17, '8', 8.0):
        with pytest.raises(ValueError, match='window maximum'):
            config.save_settings({'agent_dory_draft_window_max': invalid})
    for ceiling in (4, 8, 16):
        config.save_settings({'agent_dory_adaptive_draft': True, 'agent_dory_draft_window_max': ceiling})
        assert config.load_settings()['agent_dory_adaptive_draft'] is True
        assert config.load_settings()['agent_dory_draft_window_max'] == ceiling
    config.atomic_json(tmp_path / 'settings.json', {'agent_dory_adaptive_draft': 'true', 'agent_dory_draft_window_max': 17})
    assert config.load_settings()['agent_dory_adaptive_draft'] is False
    assert config.load_settings()['agent_dory_draft_window_max'] == 8


def test_dory_switch_and_restore_preserve_primary_settings(monkeypatch, tmp_path):
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(config, 'DATA', tmp_path)
    monkeypatch.setattr('pandora.gpu_devices.gpu_inventory', lambda **kwargs: [])
    monkeypatch.setattr('pandora.vision_defaults.local_vision_catalog', lambda *args, **kwargs: [])
    monkeypatch.setattr('pandora.dory_runtime.hybrid_available', lambda: True)
    monkeypatch.setattr('pandora.dory_runtime.native_available', lambda: True)
    original = dict(agent_model=QWEN4_IQ4_XS_ID, agent_provider='llama_cached', agent_context=98304,
                    agent_temperature=.39, agent_top_k=21, agent_min_p=.04, agent_top_p=.91,
                    agent_qwen4_engine='strata', agent_strata_prompt_cache=True, enable_thinking=False,
                    agent_reasoning_effort='xhigh', agent_routine_reasoning_effort='inherit')
    first = MainWindow()
    second = MainWindow()
    first._platform_name = second._platform_name = 'win32'
    try:
        first.set_cached_agent_models([QWEN4_IQ4_XS_ID, DORY2_MODEL_ID])
        first.apply_settings(original)
        assert first.dory_loops.isHidden()
        first.agent_tab_model.setCurrentIndex(first.agent_tab_model.findData(DORY2_MODEL_ID))
        assert not first.dory_loops.isHidden() and first.dory_loops.isEnabled()
        assert first.dory_loops.currentData() == 1
        assert 'Dory' in first.agent_tab_model.currentText()
        assert first.agent_reasoning_level.isHidden() and not first.enable_thinking.isHidden()
        assert first.effort_controls.isHidden()
        assert not first.dory_routine_thinking.isHidden() and first.dory_routine_thinking.isChecked()
        assert first.dory_routine_thinking.isEnabled() and first.dory_routine_thinking.toolTip()
        assert first.agent_sections.basic_scroll.isAncestorOf(first.dory_routine_thinking)
        assert first.agent_sections.advanced_scroll.isAncestorOf(first.dory_loops)
        assert first.agent_qwen4_mtp.isHidden()
        assert first.agent_dory_self_draft.isHidden()
        assert [first.dory_loops.itemData(i) for i in range(first.dory_loops.count())] == [1, 2, 3, 4, 'auto']
        assert first.dory_loops.property('nextTurnPreference')
        assert 'shared layers' in first.dory_loops.toolTip()
        saved = first.settings()
        assert saved['agent_context'] == 98304
        assert {k: saved[k] for k in config.DORY_TUNING_DEFAULTS} == config.DORY_TUNING_DEFAULTS
        assert first.agent_qwen4_engine.currentData() == 'strata_dory'
        assert first.agent_qwen4_engine.currentText() == 'Strata · Dory CUDA'
        assert first.agent_dory_self_draft.isHidden() and not first.agent_dory_self_draft.isChecked()
        assert not first.agent_dory_lookup_draft.isHidden()
        assert first.agent_dory_q4_lanes.isChecked()
        assert first.agent_dory_lane_count.currentData() == 4
        tokens = first.agent_dory_draft_tokens
        assert not tokens.isHidden() and not tokens.isEnabled() and tokens.currentData() == 2
        assert [tokens.itemData(i) for i in range(tokens.count())] == [1, 2, 3, 4]
        first.agent_dory_lookup_draft.setChecked(True)
        assert first.agent_strata_prompt_cache.isEnabled() and tokens.isEnabled()
        tokens.setCurrentIndex(tokens.findData(3))
        assert first.settings()['agent_dory_draft_tokens'] == 3
        assert first.settings()['agent_model_engines'][DORY2_MODEL_ID] == 'strata_dory'
        adaptive, maximum = first.agent_dory_parallel_draft, first.agent_dory_parallel_window
        assert first.agent_dory_adaptive_draft.isHidden() and first.agent_dory_draft_window_max.isHidden()
        assert adaptive.isHidden() and maximum.isHidden()
        assert tokens.accessibleName() == 'Lookup batch (Experimental)'
        # Existing saved neural drafting remains readable without reviving its controls.
        first.apply_settings({'agent_dory_self_draft': True, 'agent_dory_parallel_draft': True,
                              'agent_dory_lookup_draft': False, 'agent_dory_q4_lanes': False,
                              'agent_dory_parallel_window': 16, 'dory_loops': 4})
        assert first.settings()['agent_dory_parallel_draft'] is True
        assert first.settings()['agent_dory_adaptive_draft'] is False
        assert first.settings()['agent_dory_parallel_window'] == 16
        first.dory_loops.setCurrentIndex(first.dory_loops.findData(1))
        assert not first.agent_dory_self_draft.isEnabled()
        assert not tokens.isEnabled()
        assert not adaptive.isEnabled() and not maximum.isEnabled()
        assert first.agent_strata_prompt_cache.isEnabled()
        first.dory_loops.setCurrentIndex(first.dory_loops.findData('auto'))
        assert not tokens.isEnabled() and tokens.currentData() == 3
        assert tokens.accessibleName() == 'Lookup batch (Experimental)'
        first.agent_qwen4_engine.setCurrentIndex(first.agent_qwen4_engine.findData('strata'))
        assert first.agent_dory_self_draft.isHidden() and tokens.isHidden()
        assert adaptive.isHidden() and maximum.isHidden()
        assert first.settings()['agent_model_engines'][DORY2_MODEL_ID] == 'strata'
        assert first.agent_strata_prompt_cache.isEnabled()
        assert first.settings()['agent_strata_prompt_cache'] is True
        assert not first.agent_strata_vision_gpu_device.isEnabled()
        first.dory_loops.setCurrentIndex(first.dory_loops.findData('auto'))
        assert not first.agent_reasoning_level.isHidden() and first.enable_thinking.isHidden()
        assert first.dory_routine_thinking.isHidden()
        assert not first.effort_controls.isHidden() and first.effort_controls.isEnabled()
        assert first.agent_routine_reasoning_effort.currentData() == 'low'
        first.agent_reasoning_level.setCurrentIndex(first.agent_reasoning_level.findData('low'))
        assert first.settings()['dory_loops'] == 'auto'
        first.dory_loops.setCurrentIndex(first.dory_loops.findData(2))
        assert first.agent_reasoning_level.isHidden() and not first.enable_thinking.isHidden()
        assert first.dory_routine_thinking.isChecked()
        assert first.settings()['agent_routine_reasoning_effort'] == 'low'
        first.dory_routine_thinking.setChecked(False)
        assert first.settings()['agent_routine_reasoning_effort'] == 'off'
        assert first.enable_thinking.isChecked() and first.settings()['dory_loops'] == 2
        first.agent_context.setValue(24576)
        first.agent_samplers['agent_temperature'].setValue(78)
        first.enable_thinking.setChecked(False)
        assert not first.dory_routine_thinking.isEnabled() and not first.dory_routine_thinking.isChecked()
        assert first.dory_loops.currentData() == 2
        config.save_settings(first.settings())
        second.set_agent_models([DORY2_MODEL_ID])
        second.apply_settings(config.load_settings())
        second.set_cached_agent_models([QWEN4_IQ4_XS_ID, DORY2_MODEL_ID])
        assert second.agent_model.currentData() == DORY2_MODEL_ID
        assert second.agent_qwen4_engine.currentData() == 'strata'
        assert second.agent_dory_self_draft.isHidden() and second.agent_dory_self_draft.isChecked()
        assert second.agent_dory_draft_tokens.isHidden() and second.agent_dory_draft_tokens.currentData() == 3
        assert second.agent_dory_parallel_draft.isHidden() and second.agent_dory_parallel_draft.isChecked()
        assert second.agent_dory_adaptive_draft.isHidden() and not second.agent_dory_adaptive_draft.isChecked()
        assert second.agent_dory_parallel_window.isHidden() and second.agent_dory_parallel_window.currentData() == 16
        assert second.agent_context.value() == 24576 and second.dory_loops.currentData() == 2
        assert second.settings()['agent_routine_reasoning_effort'] == 'off'
        assert not second.dory_routine_thinking.isChecked() and not second.dory_routine_thinking.isEnabled()
        second.agent_model.setCurrentIndex(second.agent_model.findData(QWEN4_IQ4_XS_ID))
        saved = second.settings()
        assert {k: saved[k] for k in original} == original
        assert second.agent_strata_prompt_cache.isEnabled()
        assert second.agent_dory_draft_tokens.isHidden()
        assert second.dory_loops.isHidden() and second.enable_thinking.isHidden()
        assert second.dory_routine_thinking.isHidden()
        assert config.model_tuning_for(saved, DORY2_MODEL_ID)['agent_context'] == 24576
        second.apply_settings({'agent_model': DORY2_MODEL_ID})
        assert second.agent_samplers['agent_temperature'].value() == 78
        assert second.enable_thinking.isChecked() is False
        assert second.agent_context.value() == 24576
        assert second.settings()['agent_routine_reasoning_effort'] == 'off'
        second.enable_thinking.setChecked(True)
        assert second.dory_routine_thinking.isEnabled() and not second.dory_routine_thinking.isChecked()
        second.dory_routine_thinking.setChecked(True)
        assert second.settings()['agent_routine_reasoning_effort'] == 'inherit'
        assert second.settings()['dory_loops'] == 2
        second.apply_settings({'dory_loops': 'auto', 'enable_thinking': True})
        assert second.agent_reasoning_level.currentData() == 'low'
        assert second.dory_loops.currentData() == 'auto'
    finally:
        for widget in (first, second):
            widget.close()
            widget.deleteLater()
        app.processEvents()


def test_native_dory_runtime_recipe_and_portable_settings(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from pandora import dory_runtime, harness_packages
    from pandora.harness_profiles import harness_profile, validate_profile_changes
    from pandora.harness_runtime_manifest import runtime_tuning_manifest
    from pandora.model_runtimes import runtime_engine_for
    from pandora.trial_models import selected_profile
    monkeypatch.setattr(dory_runtime, 'native_available', lambda: True)
    monkeypatch.setattr('pandora.gpu_devices.gpu_inventory', lambda: [])
    monkeypatch.setattr(harness_packages, '_all_skills', lambda memory: [])
    monkeypatch.setattr(harness_packages, '_templates', lambda: {})
    memory = SimpleNamespace(_graph=None, path=tmp_path / 'unused')
    profile = selected_profile(dict(config.DEFAULTS, agent_context=16384, agent_strata_prompt_cache=True,
                                    agent_dory_self_draft=True, agent_dory_draft_tokens=4), DORY2_MODEL_ID, engine='strata_dory')
    assert validate_profile_changes(profile, {'agent_dory_self_draft': False}) == {'agent_dory_self_draft': False}
    assert runtime_engine_for(profile) == 'strata_dory'
    native = runtime_tuning_manifest(profile)
    assert native['effective']['backend'] == dory_runtime.NATIVE_BACKEND
    assert native['effective']['kv_cache'] == 'q8_0'
    assert native['effective']['prompt_cache'] is True and native['effective']['dory_draft_tokens'] == 4
    cli = native['cli_recipe']['tokens']
    assert {'--native', '--self-draft', '--prompt-cache'} <= set(cli)
    assert cli[cli.index('--draft-tokens') + 1] == '4'
    one = runtime_tuning_manifest(dict(profile, dory_loops=1))
    assert one['effective']['dory_draft_tokens'] == 0 and '--draft-tokens' not in one['cli_recipe']['tokens']
    selection = harness_packages.inventory(memory, profile)['default_selection']
    assert 'setting:agent_dory_self_draft' in selection and 'setting:agent_dory_draft_tokens' in selection
    node = next(n for n in harness_profile(profile)['graph']['nodes'] if n['id'] == 'runtime')
    assert node['attributes']['agent_dory_self_draft'] is True
    assert node['attributes']['agent_dory_draft_tokens'] == 4
    assert 'Experimental' in node['attribute_schema']['agent_dory_self_draft']['title']
    assert node['attribute_schema']['agent_dory_draft_tokens']['enum'] == [1, 2, 3, 4]
    assert validate_profile_changes(profile, {'agent_dory_draft_tokens': 1}) == {'agent_dory_draft_tokens': 1}
    with pytest.raises(ValueError, match='draft tokens'):
        validate_profile_changes(profile, {'agent_dory_draft_tokens': 2.0})
    fallback = dict(profile, agent_model_engines={})
    fallback_selection = harness_packages.inventory(memory, fallback)['default_selection']
    assert 'setting:agent_dory_self_draft' not in fallback_selection
    assert 'setting:agent_dory_draft_tokens' not in fallback_selection
    adaptive_profile = dict(profile, agent_dory_adaptive_draft=True, agent_dory_draft_window_max=16)
    adaptive = runtime_tuning_manifest(adaptive_profile)
    assert adaptive['effective']['dory_adaptive_draft'] is True
    assert adaptive['effective']['dory_draft_window_max'] == 16
    assert adaptive['effective']['dory_draft_tokens'] == 4
    cli = adaptive['cli_recipe']['tokens']
    assert '--adaptive-draft' in cli and cli[cli.index('--draft-window-max') + 1] == '16'
    assert adaptive['fingerprint'] != native['fingerprint']
    one = runtime_tuning_manifest(dict(adaptive_profile, dory_loops=1))
    assert one['effective']['dory_adaptive_draft'] is False and one['effective']['dory_draft_window_max'] == 0
    assert '--adaptive-draft' not in one['cli_recipe']['tokens']
    disabled = runtime_tuning_manifest(dict(adaptive_profile, agent_dory_self_draft=False))
    assert disabled['effective']['dory_adaptive_draft'] is False
    selection = harness_packages.inventory(memory, adaptive_profile)['default_selection']
    assert {'setting:agent_dory_adaptive_draft', 'setting:agent_dory_draft_window_max'} <= set(selection)
    assert 'setting:agent_dory_adaptive_draft' not in fallback_selection
    assert 'setting:agent_dory_draft_window_max' not in fallback_selection
    node = next(n for n in harness_profile(adaptive_profile)['graph']['nodes'] if n['id'] == 'runtime')
    assert 'agent_dory_adaptive_draft' not in node['attributes']
    assert 'agent_dory_draft_window_max' not in node['attributes']
    assert validate_profile_changes(adaptive_profile, {'agent_dory_adaptive_draft': False}) == {'agent_dory_adaptive_draft': False}
    with pytest.raises(ValueError, match='window maximum'):
        validate_profile_changes(adaptive_profile, {'agent_dory_draft_window_max': 32})
    monkeypatch.setattr(dory_runtime, 'native_available', lambda: False)
    with pytest.raises(ValueError, match='not supported'):
        runtime_engine_for(profile)
