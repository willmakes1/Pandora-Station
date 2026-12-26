"""Parallel proposals remain a separate, portable local worker configuration."""
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import pytest

from pandora import cached_llama, config, dory_runtime
from pandora.cache import DORY2_MODEL_ID as DORY
from pandora.strata_tools import StrataToolClient


def health(enabled=True, window=64):
    return dict(status='ready', service='strata', api_key=True, loaded=True, model=DORY,
                max_context=98304, images=False, family='dory2', loops=4, adaptive=False,
                backend=dory_runtime.NATIVE_BACKEND, kv_type='q8_0', kv_mode='per_loop',
                device='cuda', self_draft=True, draft_tokens=3, adaptive_draft=False,
                draft_window_max=0, parallel_draft=enabled,
                parallel_window=window if enabled else 0, prompt_cache=True)


def test_parallel_launch_health_and_conflicts(tmp_path):
    kw = dict(port=34567, context=98304, gpu=True, threads=8, threads_batch=12,
              loops=4, alias=DORY, secret='local-test', prompt_cache=True, native=True,
              self_draft=True, draft_tokens=3, parallel_draft=True, parallel_window=64, env={})
    command = dory_runtime.hybrid_launch(Path('python'), tmp_path/'model.gguf', **kw).command
    assert command[command.index('--parallel-window')+1] == '64'
    assert command[command.index('--draft-tokens')+1] == '3'
    assert '--parallel-draft' in command and '--adaptive-draft' not in command
    for change in ({'loops': 1}, {'self_draft': False}, {'parallel_draft': False}):
        cmd = dory_runtime.hybrid_launch(Path('python'), tmp_path/'model.gguf', **(kw|change)).command
        assert '--parallel-draft' not in cmd and '--parallel-window' not in cmd
    expected = {k: kw[k] for k in ('context', 'alias', 'loops', 'native', 'self_draft',
                                   'draft_tokens', 'parallel_draft', 'parallel_window', 'prompt_cache')}
    dory_runtime.validate_health(health(), **expected)
    for change in ({'parallel_draft': False}, {'parallel_window': 32}, {'parallel_window': 64.0}):
        with pytest.raises(ValueError):
            dory_runtime.validate_health(health()|change, **expected)
    with pytest.raises(ValueError, match='either adaptive or parallel'):
        dory_runtime.hybrid_launch(Path('python'), tmp_path/'model.gguf', **(kw|{'adaptive_draft': True}))
    for value in (0, 8, 65, True, '64', 64.0):
        with pytest.raises(ValueError):
            config.validate_dory_parallel_window(value)


def test_parallel_worker_reloads_only_for_effective_changes(tmp_path, monkeypatch):
    server = cached_llama.CachedLlamaServer()
    starts = []
    monkeypatch.setattr(cached_llama, 'sys', SimpleNamespace(platform='win32'))
    monkeypatch.setattr(cached_llama, 'cached_models', lambda: {DORY: tmp_path/'model.gguf'})
    monkeypatch.setattr(cached_llama, 'resolve_gpu', lambda *a, **k: {'uuid': 'GPU-1'})
    monkeypatch.setattr(cached_llama, 'capped_context', lambda n, path: (n, n))
    monkeypatch.setattr(server, 'close', lambda **k: None)
    def start(identity, path):
        starts.append(identity)
        server.identity = identity
        server.process = SimpleNamespace(poll=lambda: None)
        server.endpoint, server.secret = 'http://127.0.0.1:1234', 'x'*32
    monkeypatch.setattr(server, '_start', start)
    monkeypatch.setattr(StrataToolClient, 'models', lambda self: [DORY])
    for enabled, window, count in [(False,64,1), (False,32,1), (True,64,2),
                                    (True,64,2), (True,32,3), (False,64,4)]:
        monkeypatch.setattr(StrataToolClient, '_json', lambda self, path: health(enabled, window))
        with server.connect(DORY, {'context_size':98304}, True, 8, Event(), runtime_engine='strata_dory',
                            dory_loops=4, dory_self_draft=True, dory_draft_tokens=3,
                            dory_parallel_draft=enabled, dory_parallel_window=window, prompt_cache=True):
            pass
        assert len(starts) == count
        assert starts[-1][1] == 98304 and starts[-1][10] == 4
        assert len(starts[-1]) == (17 if enabled else 13)


def test_parallel_runtime_recipe_and_import_preserve_preferences(monkeypatch):
    from copy import deepcopy
    from pandora.harness_profiles import validate_profile_changes, harness_profile, profile_updates
    from pandora.harness_runtime_manifest import runtime_tuning_manifest
    from pandora.trial_models import selected_profile
    monkeypatch.setattr(dory_runtime, 'native_available', lambda: True)
    monkeypatch.setattr('pandora.gpu_devices.gpu_inventory', lambda: [])
    profile = selected_profile(dict(config.DEFAULTS, agent_context=98304, agent_dory_self_draft=True,
                                    agent_dory_draft_tokens=3, agent_dory_parallel_draft=True,
                                    agent_dory_parallel_window=64), DORY, engine='strata_dory')
    recipe = runtime_tuning_manifest(profile)
    effective = recipe['effective']
    assert effective['dory_parallel_draft'] and effective['dory_parallel_window'] == 64
    assert effective['requested_context_tokens'] == 98304 and effective['dory_loops'] == 4
    assert '--parallel-draft' in recipe['cli_recipe']['tokens']
    changes = {'agent_dory_parallel_draft': True, 'agent_dory_parallel_window': 32}
    assert validate_profile_changes(profile, changes) == changes
    with pytest.raises(ValueError, match='either adaptive or parallel'):
        runtime_tuning_manifest(profile | {'agent_dory_adaptive_draft': True})
    one = runtime_tuning_manifest(profile | {'dory_loops': 1})
    assert not one['effective']['dory_parallel_draft'] and '--parallel-draft' not in one['cli_recipe']['tokens']
    graph = harness_profile(profile)
    node = next(n for n in graph['graph']['nodes'] if n['id'] == 'runtime')
    assert node['attribute_schema']['agent_dory_draft_tokens']['title'] == 'Verify batch (Experimental)'
    edited = deepcopy(graph)
    next(n for n in edited['graph']['nodes'] if n['id'] == 'runtime')['attributes']['agent_dory_parallel_draft'] = False
    assert profile_updates(graph, edited) == {'agent_dory_parallel_draft': False, 'agent_dory_adaptive_draft': False}
