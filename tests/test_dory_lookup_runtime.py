"""Lookup drafting controls use a separate worker identity at every target depth."""
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from pandora import cached_llama, config, dory_runtime
from pandora.cache import DORY2_MODEL_ID as DORY
from pandora.strata_tools import StrataToolClient


def health(loops=1, enabled=True, batch=3):
    return dict(status='ready', service='strata', api_key=True, loaded=True, model=DORY,
                max_context=98304, images=False, family='dory2', loops=loops, adaptive=False,
                backend=dory_runtime.NATIVE_BACKEND, kv_type='q8_0', kv_mode='per_loop',
                device='cuda', self_draft=False, lookup_draft=enabled,
                draft_tokens=batch if enabled else 0, prompt_cache=True)


@pytest.mark.parametrize('loops', (1, 2, 3, 4))
def test_lookup_launch_and_health_preserve_target_and_context(tmp_path, loops):
    kw = dict(port=34567, context=98304, gpu=True, threads=8, threads_batch=12,
              loops=loops, alias=DORY, secret='local-test', prompt_cache=True, native=True,
              lookup_draft=True, draft_tokens=3, env={})
    command = dory_runtime.hybrid_launch(Path('python'), tmp_path / 'model.gguf', **kw).command
    assert '--lookup-draft' in command and '--self-draft' not in command
    assert command[command.index('--draft-tokens') + 1] == '3'
    assert command[command.index('--loops') + 1] == str(loops)
    assert command[command.index('--ctx-size') + 1] == '98304'
    expected = {key: kw[key] for key in ('context', 'alias', 'loops', 'native',
                                         'lookup_draft', 'draft_tokens', 'prompt_cache')}
    dory_runtime.validate_health(health(loops), **expected)
    for wrong in ({'lookup_draft': False}, {'lookup_draft': 1}, {'draft_tokens': 2}):
        with pytest.raises(ValueError):
            dory_runtime.validate_health(health(loops) | wrong, **expected)
    old = health(loops)
    del old['lookup_draft']
    with pytest.raises(ValueError, match='lookup_draft'):
        dory_runtime.validate_health(old, **expected)
    old['draft_tokens'] = 0
    dory_runtime.validate_health(old, **(expected | {'lookup_draft': False}))


@pytest.mark.parametrize('conflict', ('self_draft', 'adaptive_draft', 'parallel_draft'))
def test_lookup_conflicts_rejected_before_launch_even_at_one_loop(tmp_path, monkeypatch, conflict):
    monkeypatch.setattr(config, 'DATA', tmp_path)
    settings = {'agent_dory_lookup_draft': True, 'agent_dory_' + conflict: True, 'dory_loops': 1}
    with pytest.raises(ValueError, match='Lookup Drafting cannot'):
        config.save_settings(settings)
    assert not (tmp_path / 'settings.json').exists()
    kw = dict(port=34567, context=98304, gpu=True, threads=8, threads_batch=12,
              loops=1, alias=DORY, secret='local-test', native=True, lookup_draft=True,
              draft_tokens=3, env={})
    with pytest.raises(ValueError, match='Lookup Drafting cannot'):
        dory_runtime.hybrid_launch(Path('python'), tmp_path / 'model.gguf', **(kw | {conflict: True}))
    with pytest.raises(ValueError, match='Lookup Drafting cannot'):
        cached_llama.CachedLlamaClient(SimpleNamespace(), model_id=DORY, gpu=True, threads=8,
                                      runtime_engine='strata_dory', dory_loops=1,
                                      dory_lookup_draft=True, **{'dory_' + conflict: True})


def test_lookup_settings_and_client_controls_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setattr(config, 'DATA', tmp_path)
    monkeypatch.setattr(dory_runtime, 'native_available', lambda: True)
    monkeypatch.setattr(cached_llama, 'cached_models', lambda: {})
    settings = dict(config.DEFAULTS, agent_model=DORY, agent_provider='llama_cached',
                    agent_model_engines={DORY: 'strata_dory'}, agent_context=98304,
                    dory_loops=1, agent_dory_lookup_draft=True, agent_dory_draft_tokens=3)
    config.save_settings(settings)
    saved = config.load_settings()
    assert saved['agent_dory_lookup_draft'] is True
    assert saved['agent_context'] == 98304 and saved['agent_dory_draft_tokens'] == 3
    options = cached_llama.cached_runtime_options(saved)
    assert options['dory_lookup_draft'] and options['dory_draft_tokens'] == 3
    assert options['dory_loops'] == 1 and not options['dory_self_draft']
    client = cached_llama.CachedLlamaClient(SimpleNamespace(), model_id=DORY, gpu=True, threads=8,
                                          runtime_engine='strata_dory', dory_loops=1,
                                          dory_lookup_draft=True, dory_draft_tokens=3)
    assert client.options['dory_lookup_draft'] and client.options['dory_draft_tokens'] == 3
    for value in (1, 'true', None):
        with pytest.raises(ValueError, match='lookup drafting'):
            config.validate_dory_lookup_draft(value)
    assert config.DEFAULTS['agent_dory_lookup_draft'] is False
    assert config.DORY_DRAFT_TOKENS_DEFAULT == 2


def test_lookup_worker_reloads_only_for_effective_changes(tmp_path, monkeypatch):
    server = cached_llama.CachedLlamaServer()
    starts = []
    monkeypatch.setattr(cached_llama, 'sys', SimpleNamespace(platform='win32'))
    monkeypatch.setattr(cached_llama, 'cached_models', lambda: {DORY: tmp_path / 'model.gguf'})
    monkeypatch.setattr(cached_llama, 'resolve_gpu', lambda *a, **k: {'uuid': 'GPU-1'})
    monkeypatch.setattr(cached_llama, 'capped_context', lambda n, path: (n, n))
    monkeypatch.setattr(server, 'close', lambda **k: None)
    def start(identity, path):
        starts.append(identity)
        server.identity = identity
        server.process = SimpleNamespace(poll=lambda: None)
        server.endpoint, server.secret = 'http://127.0.0.1:1234', 'x' * 32
    monkeypatch.setattr(server, '_start', start)
    monkeypatch.setattr(StrataToolClient, 'models', lambda self: [DORY])
    for enabled, batch, count in [(False, 3, 1), (False, 4, 1), (True, 3, 2),
                                   (True, 3, 2), (True, 4, 3), (False, 3, 4)]:
        monkeypatch.setattr(StrataToolClient, '_json', lambda self, path: health(1, enabled, batch))
        with server.connect(DORY, {'context_size': 98304}, True, 8, Event(), runtime_engine='strata_dory',
                            dory_loops=1, dory_lookup_draft=enabled, dory_draft_tokens=batch, prompt_cache=True):
            pass
        assert len(starts) == count
        assert starts[-1][1] == 98304 and starts[-1][10] == 1
        assert len(starts[-1]) == (18 if enabled else 13)
        assert starts[-1][11] is False
        if enabled:
            assert starts[-1][17] is True and starts[-1][12] == batch


def test_lookup_requires_native_cuda(tmp_path):
    kw = dict(port=34567, context=98304, gpu=True, threads=8, threads_batch=12,
              loops=1, alias=DORY, secret='local-test', lookup_draft=True, env={})
    with pytest.raises(ValueError, match='requires Dory CUDA'):
        dory_runtime.hybrid_launch(Path('python'), tmp_path / 'model.gguf', **kw)
    with pytest.raises(ValueError, match='reasoning GPU'):
        dory_runtime.hybrid_launch(Path('python'), tmp_path / 'model.gguf', **(kw | {'native': True, 'gpu': False}))


def test_lookup_identity_launches_and_records_the_same_configuration(tmp_path, monkeypatch):
    path = tmp_path / 'model.gguf'
    path.write_bytes(b'model')
    server, process = cached_llama.CachedLlamaServer(), Mock()
    process.poll.return_value = None
    launch = Mock(return_value=process)
    monkeypatch.setattr(dory_runtime, 'runtime_files', lambda engine: Path('python.exe'))
    monkeypatch.setattr(cached_llama, 'cached_projector', lambda name: None)
    monkeypatch.setattr(cached_llama, 'worker_gpu_environment', lambda *a, env, **k: env)
    monkeypatch.setattr(cached_llama.subprocess, 'Popen', launch)
    monkeypatch.setattr(cached_llama, 'OwnedProcessJob', Mock())
    monkeypatch.setattr(cached_llama.threading, 'Thread', Mock())
    identity = (DORY, 98304, True, 8, 'GPU-1', 12, 2048, 'strata_dory', False, 'cpu',
                1, False, 3, False, 0, False, 0, True)
    try:
        server._start(identity, path)
        command = launch.call_args.args[0]
        assert '--lookup-draft' in command and '--self-draft' not in command
        assert '--parallel-draft' not in command and '--adaptive-draft' not in command
        assert command[command.index('--draft-tokens') + 1] == '3'
        assert command[command.index('--ctx-size') + 1] == '98304'
        metadata = server._worker_diagnostic['metadata']
        assert metadata['dory_lookup_draft'] is True and metadata['dory_self_draft'] is False
        assert metadata['dory_draft_tokens'] == 3 and metadata['dory_loops'] == 1
    finally:
        server.close()
