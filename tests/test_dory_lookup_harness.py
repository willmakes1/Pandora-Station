"""Lookup recipes and portable metadata use mocks, without loading a model."""
from copy import deepcopy

import pytest

from pandora import benchmark_manifest, config, dory_runtime, harness_reports
from pandora.cache import DORY2_MODEL_ID as DORY
from pandora.harness_profiles import harness_profile, validate_import_context, validate_profile_changes
from pandora.harness_runtime_manifest import runtime_tuning_manifest


@pytest.fixture
def profile(monkeypatch):
    monkeypatch.setattr(dory_runtime, 'native_available', lambda: True)
    monkeypatch.setattr('pandora.gpu_devices.gpu_inventory', lambda: [])
    monkeypatch.setattr('pandora.harness_profiles._import_context_evidence', lambda _: {
        'native_context_length': 131072, 'weights_loaded': False})
    return dict(config.DEFAULTS, agent_provider='llama_cached', agent_model=DORY,
                agent_model_engines={DORY: 'strata_dory'}, agent_context=98304,
                agent_dory_lookup_draft=True, agent_dory_self_draft=False,
                agent_dory_adaptive_draft=False, agent_dory_parallel_draft=False,
                agent_dory_draft_tokens=3, reasoning_gpu_device='auto')


@pytest.mark.parametrize('loops', [1, 2, 3, 4, 'auto'])
def test_lookup_recipe_preserves_target_depth_and_context(profile, loops):
    saved = profile | {'dory_loops': loops}
    original = deepcopy(saved)
    recipe = runtime_tuning_manifest(saved, env={})
    effective, flags = recipe['effective'], recipe['cli_recipe']['tokens']
    assert effective['requested_context_tokens'] == 98304
    assert effective['dory_loops'] == loops and effective['dory_lookup_draft'] is True
    assert effective['dory_self_draft'] is False and effective['dory_draft_tokens'] == 3
    assert '--lookup-draft' in flags and '--self-draft' not in flags
    assert flags[flags.index('--draft-tokens') + 1] == '3'
    assert recipe['configurable']['agent_dory_lookup_draft']['value'] is True
    assert recipe['fingerprint'] != runtime_tuning_manifest(saved | {'agent_dory_lookup_draft': False})['fingerprint']
    assert saved == original


@pytest.mark.parametrize('conflict', ['agent_dory_self_draft', 'agent_dory_adaptive_draft', 'agent_dory_parallel_draft'])
def test_lookup_import_and_recipe_reject_combined_draft_modes(profile, conflict):
    with pytest.raises(ValueError, match='Lookup|lookup'):
        validate_profile_changes(profile, {conflict: True})
    with pytest.raises(ValueError, match='Lookup|lookup'):
        runtime_tuning_manifest(profile | {conflict: True})
    report = validate_import_context(profile, {conflict: True})
    assert not report['valid'] and any('lookup' in error.lower() for error in report['errors'])


def test_lookup_harness_explains_token_batch_and_accepts_one_loop_import(profile):
    saved = profile | {'dory_loops': 1}
    runtime = next(n for n in harness_profile(saved)['graph']['nodes'] if n['id'] == 'runtime')
    assert runtime['attributes']['agent_dory_lookup_draft'] is True
    assert runtime['attribute_schema']['agent_dory_lookup_draft']['title'] == 'Lookup Drafting (Experimental)'
    assert runtime['attribute_schema']['agent_dory_draft_tokens']['title'] == 'Lookup batch (Experimental)'
    report = validate_import_context(saved, {'agent_dory_draft_tokens': 4})
    assert report['valid'] and not any('draft' in warning.lower() for warning in report['warnings'])
    assert 'agent_dory_lookup_draft' in harness_reports.PROFILE_FIELDS


def test_lookup_benchmark_records_frozen_one_loop_configuration(profile, tmp_path, monkeypatch):
    executable = tmp_path / 'python.exe'
    executable.write_bytes(b'fixture-runtime')
    (tmp_path / 'native').mkdir()
    (tmp_path / 'native' / 'dory_cuda.dll').write_bytes(b'fixture-library')
    monkeypatch.setattr(dory_runtime, 'runtime_files', lambda _engine: executable)
    monkeypatch.setattr(dory_runtime, 'ROOT', tmp_path)
    monkeypatch.setattr('pandora.compute_policy.reasoning_gpu_conflict', lambda *_a, **_kw: False)
    monkeypatch.setattr('pandora.gpu_devices.resolve_gpu', lambda *_a, **_kw: None)
    options = {'runtime_engine': 'strata_dory', 'dory_loops': 1, 'dory_lookup_draft': True,
               'dory_self_draft': False, 'dory_draft_tokens': 3}
    saved = profile | {'dory_loops': 1, 'cached_runtime_options': options}
    row = benchmark_manifest._runtime({'settings': {}, 'profiles': {DORY: saved}})[DORY]
    assert row['status'] == 'available', row
    assert row['runtime_options']['dory_lookup_draft'] is True
    assert row['launch_policy']['dory_lookup_draft'] is True
    assert row['launch_policy']['dory_draft_tokens'] == 3 and row['launch_policy']['dory_loops'] == 1
    collectors = {name: lambda _context: {} for name in ('hardware', 'software', 'models', 'runtime', 'harness')}
    captured = benchmark_manifest.capture_benchmark_manifest({DORY: saved}, saved, collectors=collectors)
    assert captured['profiles'][DORY]['agent_dory_lookup_draft'] is True
    assert captured['profiles'][DORY]['cached_runtime_options']['dory_lookup_draft'] is True
