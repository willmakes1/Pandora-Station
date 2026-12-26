"""Q4 precision is explicit and supports optional LookupDraft."""
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from pandora import cached_llama, config, dory_runtime
from pandora.cache import DORY2_MODEL_ID as DORY
from pandora.strata_tools import StrataToolClient


def health(mode='plain_q4', loops=1, count=3):
    shared = mode in ('shared_q4', 'shared_q4_lookup')
    draft = mode == 'loopdraft_q8' and loops != 1
    lookup = mode.startswith('lookup_') or mode == 'shared_q4_lookup'
    return dict(status='ready', service='strata', api_key=True, loaded=True, model=DORY,
                max_context=98304, images=False, family='dory2', loops=loops, adaptive=False,
                backend=dory_runtime.NATIVE_BACKEND, kv_type='q8_0', kv_mode='per_loop',
                device='cuda', self_draft=draft, lookup_draft=lookup, draft_tokens=count if draft or lookup else 0,
                q4_lanes=shared, lanes=4 if shared else 0, lookahead=16 if shared else 0,
                plain_q4=mode in ('plain_q4', 'lookup_q4'),
                weight_format='q8_0' if mode in ('q8', 'loopdraft_q8', 'lookup_q8') else 'q4_0-derived', prompt_cache=True)


@pytest.mark.parametrize('loops', [1, 4])
def test_plain_q4_launch_has_no_drafting_or_lane_flags(tmp_path, loops):
    kwargs = dict(port=34567, context=98304, gpu=True, threads=8, threads_batch=12,
                  loops=loops, alias=DORY, secret='fixture', prompt_cache=True, native=True,
                  plain_q4=True, env={})
    command = dory_runtime.hybrid_launch(Path('python'), tmp_path/'model.gguf', **kwargs).command
    assert '--plain-q4' in command and '--native' in command
    assert command[command.index('--loops')+1] == str(loops)
    assert command[command.index('--ctx-size')+1] == '98304'
    assert not {'--q4-lanes', '--lanes', '--lookahead', '--self-draft', '--lookup-draft',
                '--adaptive-draft', '--parallel-draft'} & set(command)
    with pytest.raises(ValueError, match='Plain Q4 requires Dory CUDA'):
        dory_runtime.hybrid_launch(Path('python'), tmp_path/'model.gguf', **(kwargs | {'native': False}))


@pytest.mark.parametrize('conflict', ['q4_lanes', 'self_draft', 'adaptive_draft', 'parallel_draft'])
def test_plain_q4_rejects_conflicting_runtime_modes(tmp_path, monkeypatch, conflict):
    monkeypatch.setattr(cached_llama, 'cached_models', lambda: {})
    with pytest.raises(ValueError, match='Q4'):
        dory_runtime.hybrid_launch(Path('python'), tmp_path/'model.gguf', port=34567,
            context=98304, gpu=True, threads=8, threads_batch=12, loops=1, alias=DORY,
            secret='fixture', env={}, native=True, plain_q4=True, **{conflict: True})
    with pytest.raises(ValueError, match='Q4'):
        cached_llama.CachedLlamaClient(SimpleNamespace(), model_id=DORY, gpu=True, threads=8,
            runtime_engine='strata_dory', dory_loops=1, dory_plain_q4=True, **{'dory_'+conflict: True})


def test_plain_q4_health_checks_precision_and_retains_older_q8_workers():
    kwargs = dict(context=98304, alias=DORY, loops=1, prompt_cache=True, native=True, plain_q4=True)
    row = health()
    dory_runtime.validate_health(row, **kwargs)
    for change in ({'plain_q4': False}, {'plain_q4': 1}, {'weight_format': 'q8_0'}, {'q4_lanes': True}):
        with pytest.raises(ValueError):
            dory_runtime.validate_health(row | change, **kwargs)
    old = {k: v for k, v in health('q8').items()
           if k not in {'plain_q4', 'q4_lanes', 'lanes', 'lookahead', 'weight_format'}}
    dory_runtime.validate_health(old, **(kwargs | {'plain_q4': False}))
    with pytest.raises(ValueError):
        dory_runtime.validate_health(old, **kwargs)
    with pytest.raises(ValueError, match='weight_format'):
        dory_runtime.validate_health(health('q8') | {'weight_format': 'q4_0-derived'},
                                     **(kwargs | {'plain_q4': False}))


def test_plain_q4_settings_and_client_options_propagate_without_lane_controls(monkeypatch):
    monkeypatch.setattr(cached_llama, 'cached_models', lambda: {})
    monkeypatch.setattr(dory_runtime, 'native_available', lambda: True)
    settings = dict(config.DEFAULTS, agent_model=DORY, agent_provider='llama_cached',
                    agent_model_engines={DORY: 'strata_dory'}, dory_loops=1,
                    agent_dory_plain_q4=True, agent_dory_lane_count=4, agent_dory_lookahead=128)
    options = cached_llama.cached_runtime_options(settings)
    assert options['dory_plain_q4'] and not options['dory_q4_lanes']
    assert 'dory_lane_count' not in options and 'dory_lookahead' not in options
    client = cached_llama.CachedLlamaClient(SimpleNamespace(), model_id=DORY, gpu=True,
        threads=8, runtime_engine='strata_dory', dory_loops=1, dory_plain_q4=True, context_size=98304)
    assert client.options['dory_plain_q4'] and client.options['context_size'] == 98304
    assert client.options['dory_loops'] == 1 and 'dory_lane_count' not in client.options
    for bad in ('true', 1, None):
        with pytest.raises(ValueError):
            cached_llama.CachedLlamaClient(SimpleNamespace(), model_id=DORY, gpu=True,
                threads=8, runtime_engine='strata_dory', dory_plain_q4=bad)


def test_plain_q4_identity_is_separate_and_ignores_inactive_lane_knobs(tmp_path, monkeypatch):
    server = cached_llama.CachedLlamaServer()
    starts, notices = [], []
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
    for mode, lookahead, count, length in [('q8', 16, 1, 13), ('plain_q4', 16, 2, 22),
        ('plain_q4', 128, 2, 22), ('shared_q4', 16, 3, 21), ('q8', 16, 4, 13)]:
        monkeypatch.setattr(StrataToolClient, '_json', lambda self, path: health(mode))
        with server.connect(DORY, {'context_size': 98304}, True, 8, Event(),
                runtime_engine='strata_dory', dory_loops=1, dory_plain_q4=mode == 'plain_q4',
                dory_q4_lanes=mode == 'shared_q4', dory_lane_count=4, dory_lookahead=lookahead,
                prompt_cache=True, status_callback=notices.append) as client:
            assert client.generation_runtime_metrics['agent_dory_mode'] == mode
            assert client.generation_runtime_metrics['agent_weight_format'] == health(mode)['weight_format']
        assert len(starts) == count and len(starts[-1]) == length
        if mode == 'plain_q4':
            assert starts[-1][18:] == (False, 0, 0, True)
    assert 'Plain Q4 · no drafting' in notices


@pytest.mark.parametrize('mode', ['plain_q4', 'lookup_q4'])
def test_plain_q4_identity_launch_and_metadata(tmp_path, monkeypatch, mode):
    path = tmp_path/'model.gguf'
    path.write_bytes(b'fixture')
    server, process = cached_llama.CachedLlamaServer(), Mock()
    process.poll.return_value = None
    launch = Mock(return_value=process)
    monkeypatch.setattr(dory_runtime, 'runtime_files', lambda engine: Path('python.exe'))
    monkeypatch.setattr(cached_llama, 'cached_projector', lambda name: None)
    monkeypatch.setattr(cached_llama, 'worker_gpu_environment', lambda *a, env, **k: env)
    monkeypatch.setattr(cached_llama.subprocess, 'Popen', launch)
    monkeypatch.setattr(cached_llama, 'OwnedProcessJob', Mock())
    monkeypatch.setattr(cached_llama.threading, 'Thread', Mock())
    lookup = mode == 'lookup_q4'
    identity = (DORY, 98304, True, 8, 'GPU-1', 12, 2048, 'strata_dory', False, 'cpu', 4,
                False, 3 if lookup else 0, False, 0, False, 0, lookup, False, 0, 0, True)
    try:
        server._start(identity, path)
        command = launch.call_args.args[0]
        assert '--plain-q4' in command and '--q4-lanes' not in command
        assert '--self-draft' not in command
        assert ('--lookup-draft' in command) == lookup
        metadata = server._worker_diagnostic['metadata']
        assert metadata['dory_plain_q4'] and not metadata['dory_q4_lanes']
        assert metadata['weight_format'] == 'q4_0-derived' and metadata['dory_mode'] == mode
        assert metadata['dory_lane_count'] == metadata['dory_lookahead'] == 0
    finally:
        server.close()


@pytest.mark.parametrize('kind,loops', [('lookup_draft', 1), ('lookup_draft', 2), ('lookup_draft', 4),
                                      ('shared_lookup', 1), ('shared_lookup', 4)])
def test_q4_drafting_launch_health_and_options(tmp_path, monkeypatch, kind, loops):
    monkeypatch.setattr(cached_llama, 'cached_models', lambda: {})
    monkeypatch.setattr(dory_runtime, 'native_available', lambda: True)
    shared = kind == 'shared_lookup'
    mode = 'shared_q4_lookup' if shared else 'lookup_q4'
    kwargs = dict(context=98304, loops=loops, alias=DORY, prompt_cache=True, native=True,
                  plain_q4=not shared, q4_lanes=shared, lanes=4, lookahead=16,
                  draft_tokens=3, self_draft=False, lookup_draft=True)
    command = dory_runtime.hybrid_launch(Path('python'), tmp_path/'model.gguf', **kwargs,
        gpu=True, threads=8, threads_batch=8, port=12345, secret='fixture', env={}).command
    assert ('--plain-q4' in command) != shared
    assert ('--q4-lanes' in command) == shared
    assert '--self-draft' not in command and '--lookup-draft' in command
    dory_runtime.validate_health(health(mode, loops), **kwargs)
    with pytest.raises(ValueError):
        dory_runtime.validate_health(health(mode, loops) | {'weight_format': 'q8_0'}, **kwargs)
    settings = dict(config.DEFAULTS, agent_model=DORY, agent_provider='llama_cached',
        agent_model_engines={DORY: 'strata_dory'}, dory_loops=loops,
        agent_dory_plain_q4=not shared, agent_dory_q4_lanes=shared,
        agent_dory_self_draft=False, agent_dory_lookup_draft=True,
        agent_dory_draft_tokens=3, agent_dory_lane_count=4, agent_dory_lookahead=16)
    options = cached_llama.cached_runtime_options(settings)
    assert options['dory_plain_q4'] != shared and options['dory_q4_lanes'] == shared
    assert not options['dory_self_draft'] and options['dory_lookup_draft']
    assert options['dory_draft_tokens'] == 3
    client = cached_llama.CachedLlamaClient(SimpleNamespace(), model_id=DORY, gpu=True,
        threads=8, runtime_engine='strata_dory', dory_loops=loops, dory_plain_q4=not shared,
        dory_q4_lanes=shared, dory_self_draft=False, dory_lookup_draft=True,
        dory_draft_tokens=3, context_size=98304)
    assert client.options['dory_plain_q4'] != shared
    assert not client.options['dory_self_draft'] and client.options['dory_lookup_draft']
    assert client.options['context_size'] == 98304 and client.options['dory_loops'] == loops


def test_q4_draft_worker_identity_includes_precision_and_effective_mode(tmp_path, monkeypatch):
    server, starts = cached_llama.CachedLlamaServer(), []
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
    for mode, loops, draft_count, lookahead, count, length in [
        ('loopdraft_q8', 4, 3, 16, 1, 13), ('lookup_q4', 4, 3, 16, 2, 22),
        ('lookup_q4', 4, 3, 128, 2, 22), ('lookup_q4', 4, 1, 16, 3, 22),
        ('lookup_q8', 4, 3, 16, 4, 18), ('shared_q4_lookup', 4, 3, 16, 5, 21),
        ('shared_q4', 4, 3, 16, 6, 21), ('plain_q4', 1, 3, 16, 7, 22),
        ('plain_q4', 1, 1, 16, 7, 22)]:
        shared = mode.startswith('shared_')
        q4 = mode.endswith('_q4') and not shared
        lookup = mode.startswith('lookup_') or mode == 'shared_q4_lookup'
        self_draft = mode == 'loopdraft_q8'
        monkeypatch.setattr(StrataToolClient, '_json',
            lambda self, path: health(mode, loops, draft_count))
        with server.connect(DORY, {'context_size': 98304}, True, 8, Event(),
                runtime_engine='strata_dory', dory_loops=loops, dory_plain_q4=q4,
                dory_q4_lanes=shared, dory_lane_count=4, dory_self_draft=self_draft,
                dory_lookup_draft=lookup, dory_draft_tokens=draft_count,
                dory_lookahead=lookahead, prompt_cache=True) as client:
            assert client.generation_runtime_metrics['agent_dory_mode'] == mode
            assert client.generation_runtime_metrics['agent_weight_format'] == health(mode)['weight_format']
        assert len(starts) == count and len(starts[-1]) == length
        if q4:
            assert starts[-1][18:] == (False, 0, 0, True)
        if shared:
            assert starts[-1][18:] == (True, 4, 16)
        assert starts[-1][11] == (self_draft and loops > 1)
        assert (len(starts[-1]) > 17 and starts[-1][17]) == lookup
