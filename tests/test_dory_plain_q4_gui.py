"""Plain Q4 controls and portable preferences, without loading a model."""
import os

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import pytest
from PyQt6.QtWidgets import QApplication

from pandora import benchmark_manifest, config, dory_runtime
from pandora.cache import DORY2_MODEL_ID as DORY
from pandora.gui import MainWindow
from pandora.harness_profiles import harness_profile, validate_profile_changes
from pandora.harness_runtime_manifest import runtime_tuning_manifest


def profile(**overrides):
    return dict(config.DEFAULTS, **(dict(
        agent_provider='llama_cached', agent_model=DORY,
        agent_model_engines={DORY: 'strata_dory'}, reasoning_gpu_device='auto',
        agent_context=98304, dory_loops=1, agent_dory_plain_q4=True,
        agent_dory_q4_lanes=False, agent_dory_self_draft=False,
        agent_dory_lookup_draft=False, agent_dory_adaptive_draft=False,
        agent_dory_parallel_draft=False, agent_dory_draft_tokens=3,
        agent_dory_lane_count=4, agent_dory_lookahead=24) | overrides))


def test_plain_q4_ui_roundtrip_preserves_fast_path_preferences(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(config, 'DATA', tmp_path)
    monkeypatch.setattr('pandora.gpu_devices.gpu_inventory', lambda **kwargs: [])
    monkeypatch.setattr('pandora.vision_defaults.local_vision_catalog', lambda *args, **kwargs: [])
    monkeypatch.setattr(dory_runtime, 'native_available', lambda: True)
    window = MainWindow()
    try:
        window.set_cached_agent_models([DORY])
        window.apply_settings(profile(agent_dory_plain_q4=False, agent_dory_q4_lanes=True))
        window.agent_dory_plain_q4.setChecked(True)
        assert not window.agent_dory_q4_lanes.isChecked()
        assert window.agent_dory_lane_count.isHidden()
        assert window.agent_dory_lookahead.isHidden()
        saved = window.settings()
        config.save_settings(saved)
        window.apply_settings(config.load_settings())
        assert window.agent_dory_plain_q4.isChecked()
        assert window.agent_dory_plain_q4.isEnabled()
        for key in ('agent_context', 'dory_loops', 'agent_dory_draft_tokens',
                    'agent_dory_lane_count', 'agent_dory_lookahead'):
            assert window.settings()[key] == profile()[key]
        with pytest.raises(ValueError, match='Q4 weights cannot'):
            window.apply_settings({'agent_dory_q4_lanes': True})
        window.agent_dory_q4_lanes.setChecked(True)
        assert not window.agent_dory_plain_q4.isChecked()
        assert not window.agent_dory_lane_count.isHidden()
        window.agent_dory_lookup_draft.setChecked(True)
        assert window.agent_dory_q4_lanes.isChecked()
        assert window.agent_dory_draft_tokens.isEnabled()
        assert 'repeated-text seed' in window.agent_dory_draft_tokens.toolTip()
        window.agent_dory_plain_q4.setChecked(True)
        assert window.agent_dory_plain_q4.isChecked()
        assert window.agent_dory_lookup_draft.isChecked()
        assert not window.agent_dory_q4_lanes.isChecked()
        for key in ('agent_dory_self_draft', 'agent_dory_adaptive_draft', 'agent_dory_parallel_draft',
                    'agent_dory_draft_window_max', 'agent_dory_parallel_window'):
            assert getattr(window, key).isHidden()
        assert window.agent_dory_draft_tokens.currentData() == 3
        # Loading a legacy profile keeps its backend preference without showing its retired controls.
        window.apply_settings(profile(agent_dory_plain_q4=False, agent_dory_self_draft=True, dory_loops=4))
        assert window.agent_dory_self_draft.isChecked()
        assert window.agent_dory_self_draft.isHidden()
        assert window.settings()['agent_dory_self_draft'] is True
        window.agent_dory_lookup_draft.setChecked(True)
        assert not window.agent_dory_self_draft.isChecked()
        window.agent_dory_q4_lanes.setChecked(True)
        assert window.agent_dory_lookup_draft.isChecked()
        assert window.agent_dory_q4_lanes.isChecked()
        window.dory_loops.setCurrentIndex(window.dory_loops.findData(1))
        assert window.agent_dory_draft_tokens.isEnabled()
        window.reasoning_gpu_device.setCurrentIndex(window.reasoning_gpu_device.findData('cpu'))
        assert not window.agent_dory_plain_q4.isEnabled()
        window.agent_qwen4_engine.setCurrentIndex(window.agent_qwen4_engine.findData('auto'))
        assert window.agent_dory_plain_q4.isHidden()
    finally:
        window.close()
        window.deleteLater()
        app.processEvents()


@pytest.mark.parametrize('mode', ('q4_lanes', 'self_draft', 'adaptive_draft', 'parallel_draft'))
def test_plain_q4_conflicts_fail_before_persisting(tmp_path, monkeypatch, mode):
    monkeypatch.setattr(config, 'DATA', tmp_path)
    with pytest.raises(ValueError, match='Q4 weights cannot'):
        config.save_settings(profile(**{'agent_dory_' + mode: True}))
    assert not (tmp_path / 'settings.json').exists()
    with pytest.raises(ValueError, match='Q4 weights cannot'):
        validate_profile_changes(profile(), {'agent_dory_' + mode: True})


def test_plain_q4_metadata_and_portable_package(tmp_path, monkeypatch):
    from pandora import harness_packages as packages
    from pandora.memory import MemoryStore

    monkeypatch.setattr(config, 'DATA', tmp_path)
    monkeypatch.setattr(packages, '_templates', lambda: {})
    monkeypatch.setattr(dory_runtime, 'native_available', lambda: True)
    monkeypatch.setattr('pandora.gpu_devices.gpu_inventory', lambda **kwargs: [])
    monkeypatch.setattr('pandora.harness_profiles._import_context_evidence', lambda _: {
        'native_context_length': 262144, 'weights_loaded': False})
    saved = profile()
    config.save_settings(saved)
    assert config.load_settings()['agent_dory_plain_q4'] is True
    with pytest.raises(ValueError, match='true or false'):
        config.save_settings(saved | {'agent_dory_plain_q4': 1})
    recipe = runtime_tuning_manifest(saved, env={})
    assert recipe['effective']['dory_plain_q4'] is True
    assert recipe['effective']['dory_mode'] == 'plain_q4'
    assert recipe['effective']['weight_format'] == 'q4_0-derived'
    assert recipe['effective']['requested_context_tokens'] == 98304
    assert recipe['effective']['dory_lane_count'] == recipe['effective']['dory_lookahead'] == 0
    assert recipe['effective']['dory_draft_tokens'] == 0
    assert '--plain-q4' in recipe['cli_recipe']['tokens']
    assert '--q4-lanes' not in recipe['cli_recipe']['tokens']
    node = next(n for n in harness_profile(saved)['graph']['nodes'] if n['id'] == 'runtime')
    assert node['attributes']['agent_dory_plain_q4'] is True
    assert node['attribute_schema']['agent_dory_plain_q4']['type'] == 'boolean'
    collectors = {name: lambda _: {} for name in ('hardware', 'software', 'models', 'runtime', 'harness')}
    manifest = benchmark_manifest.capture_benchmark_manifest({DORY: saved}, saved, collectors=collectors)
    assert manifest['profiles'][DORY]['agent_dory_plain_q4'] is True
    source = MemoryStore(tmp_path / 'source' / 'memory.kuzu', owned_data_root=tmp_path / 'source')
    target = MemoryStore(tmp_path / 'target' / 'memory.kuzu', owned_data_root=tmp_path / 'target')
    try:
        destination = profile(agent_dory_plain_q4=False)
        inventory = packages.inventory(source, saved)
        selected = ['setting:agent_dory_plain_q4']
        assert selected[0] in inventory['default_selection']
        path = tmp_path / 'plain-q4.pandora-harness.json'
        packages.export_package(source, saved, selected, path,
            expected_snapshot=inventory['snapshot'], reviewed=True)
        preview = packages.preview_import(target, destination, path)
        assert preview['can_import'], preview['incompatible']
        result = packages.import_package(target, destination, path,
            expected_snapshot=preview['snapshot'], expected_package_sha256=preview['package_sha256'], reviewed=True)
        assert result['policy_changes']['agent_dory_plain_q4'] is True
        assert not result['settings_applied']
        assert destination['agent_dory_plain_q4'] is False
    finally:
        source.close()
        target.close()


@pytest.mark.parametrize('q4,lanes,draft,lookup,loops,mode', (
    (True,False,False,True,1,'lookup_q4'),
    (True,False,False,True,4,'lookup_q4'),
    (False,True,False,True,4,'shared_q4_lookup'),
    (False,True,False,True,1,'shared_q4_lookup'),
    (False,True,False,False,1,'shared_q4'),
    (False,False,True,False,4,'loopdraft_q8'),
    (False,False,False,True,1,'lookup_q8'),
    (False,False,False,False,1,'q8'),
))
def test_q4_draft_modes_are_portable_and_keep_target_settings(tmp_path, monkeypatch, q4, lanes, draft, lookup, loops, mode):
    monkeypatch.setattr(config, 'DATA', tmp_path)
    saved = profile(agent_dory_plain_q4=q4, agent_dory_q4_lanes=lanes,
                    agent_dory_self_draft=draft, agent_dory_lookup_draft=lookup, dory_loops=loops)
    config.save_settings(saved)
    changes = {k: saved[k] for k in ('agent_dory_plain_q4', 'agent_dory_q4_lanes',
                                   'agent_dory_self_draft', 'agent_dory_lookup_draft')}
    assert validate_profile_changes(profile(), changes) == changes
    recipe = runtime_tuning_manifest(config.load_settings(), env={})
    effective, cli = recipe['effective'], recipe['cli_recipe']['tokens']
    assert effective['dory_mode'] == mode
    assert effective['dory_loops'] == loops
    assert effective['requested_context_tokens'] == 98304
    assert effective['weight_format'] == ('q4_0-derived' if q4 or lanes else 'q8_0')
    assert ('--plain-q4' in cli) is q4
    assert ('--q4-lanes' in cli) is lanes
    assert ('--self-draft' in cli) is (draft and loops > 1)
    assert ('--lookup-draft' in cli) is lookup
    assert effective['dory_draft_tokens'] == (3 if lookup or draft and loops > 1 else 0)
