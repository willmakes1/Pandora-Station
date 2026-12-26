"""Adaptive launch configuration cannot leak across resident local workers."""
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import pytest

from pandora import cached_llama, dory_runtime
from pandora.cache import DORY2_MODEL_ID as DORY
from pandora.strata_tools import StrataToolClient


def test_adaptive_launch_and_identity_validation(tmp_path):
    kw = dict(port=34567, context=98304, gpu=True, threads=8, threads_batch=12,
              loops=4, alias=DORY, secret='local-test', prompt_cache=True,
              native=True, self_draft=True, draft_tokens=3, adaptive_draft=True,
              draft_window_max=16, env={})
    launch = dory_runtime.hybrid_launch(Path('python'), tmp_path/'model.gguf', **kw)
    assert '--adaptive-draft' in launch.command
    assert launch.command[launch.command.index('--draft-window-max')+1] == '16'
    assert launch.command[launch.command.index('--draft-tokens')+1] == '3'
    for changed in ({'loops': 1}, {'self_draft': False}, {'adaptive_draft': False}):
        command = dory_runtime.hybrid_launch(Path('python'), tmp_path/'model.gguf', **(kw|changed)).command
        assert '--adaptive-draft' not in command and '--draft-window-max' not in command
    health = dict(service='strata', api_key=True, loaded=True, model=DORY, max_context=98304,
                  images=False, family='dory2', loops=4, adaptive=False, backend=dory_runtime.NATIVE_BACKEND,
                  kv_type='q8_0', kv_mode='per_loop', device='cuda', self_draft=True, draft_tokens=3,
                  adaptive_draft=True, draft_window_max=16, prompt_cache=True)
    expected = {k: kw[k] for k in ('context', 'alias', 'loops', 'native', 'self_draft',
                                  'draft_tokens', 'adaptive_draft', 'draft_window_max', 'prompt_cache')}
    dory_runtime.validate_health(health, **expected)
    for change in ({'adaptive_draft': False}, {'draft_window_max': 8}, {'draft_window_max': 16.0}):
        with pytest.raises(ValueError):
            dory_runtime.validate_health(health|change, **expected)


def test_adaptive_worker_reloads_only_for_effective_window_changes(tmp_path, monkeypatch):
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
    for enabled, ceiling, count in [(False,8,1), (False,16,1), (True,8,2), (True,8,2),
                                    (True,16,3), (False,16,4)]:
        health = dict(status='ready', service='strata', api_key=True, loaded=True, model=DORY,
                      family='dory2', max_context=98304, images=False, backend=dory_runtime.NATIVE_BACKEND,
                      loops=4, adaptive=False, device='cuda', self_draft=True, draft_tokens=3,
                      adaptive_draft=enabled, draft_window_max=ceiling if enabled else 0,
                      kv_type='q8_0', kv_mode='per_loop', prompt_cache=True)
        monkeypatch.setattr(StrataToolClient, '_json', lambda self, path: health)
        with server.connect(DORY, {'context_size':98304}, True, 8, Event(), runtime_engine='strata_dory',
                            dory_loops=4, dory_self_draft=True, dory_draft_tokens=3,
                            dory_adaptive_draft=enabled, dory_draft_window_max=ceiling, prompt_cache=True):
            pass
        assert len(starts) == count
