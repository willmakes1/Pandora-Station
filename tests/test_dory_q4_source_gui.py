"""Direct Dory Q4 source discovery, controls and portable metadata; no inference."""
import os
from types import SimpleNamespace

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import pytest
from PyQt6.QtWidgets import QApplication

from pandora import config, dory_runtime, harness_packages, trial_models
from pandora.cache import (DORY2_MODEL_ID as Q8, DORY2_Q4_MODEL_ID as Q4,
                           DORY2_MODEL_IDS, SPECS, is_dory_model, is_dory_q4_model)
from pandora.coding_specialist import available_specialists
from pandora.gui import MainWindow
from pandora.harness_profiles import harness_profile, validate_profile_changes
from pandora.harness_runtime_manifest import runtime_tuning_manifest
from pandora.model_runtimes import runtime_choices, runtime_engine_for


def settings(**overrides):
    return config.DEFAULTS | dict(agent_provider='llama_cached', agent_model=Q4,
        agent_model_engines={Q4: 'strata_dory', Q8: 'strata_dory'},
        agent_context=98304, dory_loops=1, reasoning_gpu_device='auto',
        agent_dory_plain_q4=False, agent_dory_q4_lanes=False, agent_dory_lookup_draft=False,
        agent_dory_self_draft=False, agent_dory_adaptive_draft=False,
        agent_dory_parallel_draft=False) | overrides


def test_direct_q4_is_pinned_and_registered_for_reasoning_and_coding(monkeypatch):
    monkeypatch.setattr(dory_runtime, 'native_available', lambda: True)
    monkeypatch.setattr(dory_runtime, 'hybrid_available', lambda: True)
    spec = SPECS[Q4]
    assert spec.repo == 'ai-laboratories/Dory2.0-4B-GGUF'
    assert spec.revision == '9986f32e06d8a681d2ae16dd700e5a9b1ed42bf7'
    assert spec.files == (('Dory2.0-4B-Q4_K_M.gguf', 2693927648,
        '33983d7eaee7fb9617af05f98b6cad81e636153d6cb4bd12c90c115f014ddd99'),)
    assert spec.required == (spec.files[0][0],)
    assert DORY2_MODEL_IDS == {Q8, Q4}
    assert all(is_dory_model(model) for model in (Q8, Q4))
    assert is_dory_q4_model(Q4) and not is_dory_q4_model(Q8)
    assert not is_dory_model(None)
    assert {key for key, _ in runtime_choices(Q4)} == {'auto', 'strata', 'strata_dory'}
    assert runtime_engine_for(settings()) == 'strata_dory'
    assert set(available_specialists([Q8, Q4])) == {Q8, Q4}
    assert config.model_tuning_for(settings(agent_model=Q8), Q4) == {}


def test_direct_q4_arc_catalog_uses_dory_capabilities(tmp_path, monkeypatch):
    model = tmp_path / SPECS[Q4].required[0]
    model.write_bytes(b'catalog fixture')
    monkeypatch.setattr('pandora.cached_llama.cached_models', lambda: {Q4: model})
    monkeypatch.setattr('pandora.cached_llama.cached_projector', lambda _: None)
    monkeypatch.setattr('pandora.local_model_registry.custom_model_catalog', lambda: [])
    monkeypatch.setattr('pandora.gemma_runtime.GemmaAgentClient.status', lambda _self: {'ready': False})
    monkeypatch.setattr(dory_runtime, 'native_available', lambda: True)
    monkeypatch.setattr(dory_runtime, 'hybrid_available', lambda: True)
    rows = trial_models.trial_model_catalog(settings(), include_ollama=False)
    row = next(row for row in rows if row['id'] == Q4)
    assert row['thinking'] is True and row['native_vision'] is False
    assert row['name'] == SPECS[Q4].name
    assert row['model_file']['manifest_sha256'] == SPECS[Q4].files[0][2]
    assert ('strata_dory', 'Strata · Dory CUDA') in row['engines']


def test_direct_q4_gui_preserves_family_tuning_and_optional_modes(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(config, 'DATA', tmp_path)
    monkeypatch.setattr('pandora.gpu_devices.gpu_inventory', lambda **kwargs: [])
    monkeypatch.setattr('pandora.vision_defaults.local_vision_catalog', lambda *args, **kwargs: [])
    monkeypatch.setattr(dory_runtime, 'native_available', lambda: True)
    window = MainWindow()
    try:
        window.set_cached_agent_models([Q8, Q4])
        window.apply_settings(settings(agent_model=Q8, agent_dory_self_draft=True))
        before = window.settings()
        window.agent_tab_model.setCurrentIndex(window.agent_tab_model.findData(Q4))
        assert window.agent_model.currentData() == Q4
        assert window.agent_model.currentText() == SPECS[Q4].name
        assert window._dory_selected()
        assert window.agent_dory_plain_q4.isHidden()
        assert not window.agent_dory_plain_q4.isEnabled()
        assert not window.agent_dory_self_draft.isChecked()
        assert not window.agent_dory_q4_lanes.isChecked()
        assert not window.agent_dory_lookup_draft.isChecked()
        for key in ('dory_loops', 'agent_context', 'agent_temperature', 'agent_top_p',
                    'agent_top_k', 'agent_min_p', 'enable_thinking'):
            assert window.settings()[key] == before[key]
        window.agent_dory_lookup_draft.setChecked(True)
        window.agent_dory_q4_lanes.setChecked(True)
        config.save_settings(window.settings())
        window.apply_settings(config.load_settings())
        assert window.agent_dory_q4_lanes.isChecked()
        assert window.agent_dory_lookup_draft.isChecked()
        assert window.agent_dory_plain_q4.isHidden()
        window.agent_tab_model.setCurrentIndex(window.agent_tab_model.findData(Q8))
        assert not window.agent_dory_plain_q4.isHidden()
        assert window.agent_dory_lookup_draft.isChecked()
        assert window.agent_dory_q4_lanes.isChecked()
    finally:
        window.close()
        window.deleteLater()
        app.processEvents()


@pytest.mark.parametrize('shared,lookup', [(False, False), (False, True), (True, False), (True, True)])
def test_direct_q4_manifest_and_harness_use_actual_source(tmp_path, monkeypatch, shared, lookup):
    monkeypatch.setattr(dory_runtime, 'native_available', lambda: True)
    monkeypatch.setattr('pandora.gpu_devices.gpu_inventory', lambda **kwargs: [])
    monkeypatch.setattr(harness_packages, '_all_skills', lambda _memory: [])
    monkeypatch.setattr(harness_packages, '_templates', lambda: {})
    saved = settings(agent_dory_q4_lanes=shared, agent_dory_lookup_draft=lookup)
    recipe = runtime_tuning_manifest(saved, env={})
    assert recipe['model_family'] == 'dory2'
    assert recipe['effective']['weight_format'] == 'q4_k_m'
    assert recipe['effective']['dory_plain_q4'] is (not shared)
    assert recipe['configurable']['agent_dory_plain_q4']['value'] is False
    assert recipe['constraints']['weight_quantization']['value'] == 'Q4_K_M'
    assert recipe['effective']['requested_context_tokens'] == 98304
    expected = 'shared_q4_lookup' if shared and lookup else 'shared_q4' if shared else 'lookup_q4' if lookup else 'plain_q4'
    assert recipe['effective']['dory_mode'] == expected
    node = next(n for n in harness_profile(saved)['graph']['nodes'] if n['id'] == 'runtime')
    assert node['attributes']['dory_loops'] == 1
    memory = SimpleNamespace(_graph=None, path=tmp_path / 'unused')
    selection = harness_packages.inventory(memory, saved)['default_selection']
    assert 'setting:agent_dory_lookup_draft' in selection


@pytest.mark.parametrize('flag', ('agent_dory_self_draft', 'agent_dory_adaptive_draft', 'agent_dory_parallel_draft'))
def test_direct_q4_cannot_inherit_incompatible_legacy_drafting(tmp_path, monkeypatch, flag):
    monkeypatch.setattr(config, 'DATA', tmp_path)
    with pytest.raises(ValueError, match='Q4 weights cannot'):
        config.save_settings(settings(**{flag: True}))
    assert not (tmp_path / 'settings.json').exists()
    with pytest.raises(ValueError, match='Q4 weights cannot'):
        validate_profile_changes(settings(), {flag: True})
