from pathlib import Path
from threading import Event, Lock
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from pandora import cached_llama, dory_runtime
from pandora.cache import DORY2_MODEL_ID as DORY, QWEN4_IQ4_XS_ID as QWEN
from pandora.harness_runtime_manifest import runtime_tuning_manifest
from pandora.model_runtimes import runtime_choices, runtime_engine_for
from pandora.strata_tools import StrataToolClient
from pandora.trial_models import selected_profile


def _fake_hybrid(cls=None):
    from tools.dory_strata.server import DoryEngine
    engine = DoryEngine.__new__(cls or DoryEngine)
    engine.ctx = object()
    engine.lib = Mock()
    # Model an older native ABI unless a test explicitly provides the new
    # optional batching/continuation entry points.
    del engine.lib.ds_draft_many
    del engine.lib.ds_settle
    engine.lib.ds_checkpoint.return_value = 8
    engine.lib.ds_restore.side_effect = lambda ctx, buf, size, n: n
    engine.lib.ds_reset.return_value = engine.lib.ds_eval.return_value = 0
    engine.lib.ds_prefill.return_value = 0
    engine.lib.ds_sample.return_value = 7
    engine.points = {}
    engine.special_ids = {'eos': 2}
    engine.active_loops, engine.max_context = 4, 98304
    engine.owner, engine.lock = None, Lock()
    engine.request = SimpleNamespace(loops=4, cache=True, identity=object(), prefix=[])
    return engine


def test_cuda_prefill_only_projects_final_chunk_even_after_resume():
    from tools.dory_strata.server import NativeEngine
    engine = _fake_hybrid(NativeEngine)
    engine.lib.ds_sync.return_value = 0
    for length, expected in [(1024, [(512, False), (512, True)]),
                             (1025, [(512, False), (1, True)]),
                             (1025, [(1, True)])]:
        engine.request.identity = object()
        engine.request.prefix = []
        engine.lib.ds_prefill.reset_mock()
        assert list(engine.generate([1] * length, 1, {}, Event())) == [7]
        assert [c.args[-2:] for c in engine.lib.ds_prefill.call_args_list] == expected


def test_native_draft_restores_only_matched_prefix_and_checks_each_draw():
    from tools.dory_strata.server import NativeEngine
    from tools.dory_strata.self_draft import draft_tokens
    engine = _fake_hybrid(NativeEngine)
    engine.self_draft, engine.draft_tokens, engine.draft_count = True, draft_tokens, 2
    lib = engine.lib
    lib.ds_sync.return_value = lib.ds_verify.return_value = lib.ds_commit.return_value = 0
    lib.ds_draft.return_value = 8
    lib.ds_draw.side_effect = [8, 8, 8, 0, 2]
    prompt = [1] * 512 + [3]
    assert list(engine.generate(prompt, 10, {}, Event())) == [7, 8, 8, 7, 8, 0, 2]
    assert [c.args[1] for c in lib.ds_draft.call_args_list] == [7, 8, 7, 8, 0, 8]
    assert [c.args[1] for c in lib.ds_commit.call_args_list] == [3, 2]
    assert [c.args[1] for c in lib.ds_draw.call_args_list] == [0, 1, 0, 1, 0]
    assert (engine.last['drafts_accepted'], engine.last['drafts_offered']) == (3, 6)
    assert engine.owner is None and set(engine.points) == {512}
    # An EOS in the middle of a verified batch can reuse a prompt checkpoint,
    # but cannot append directly to a speculative decode suffix.
    assert list(engine.generate(prompt + [7, 8], 1, {}, Event())) == [7]
    assert engine.last['reused'] == 512
    assert lib.ds_reset.call_args.args[-2:] == (4, 512)
    engine.request.loops = 1
    assert list(engine.generate(prompt, 2, {}, Event())) == [7, 7]
    assert lib.ds_reset.call_args.args[-2:] == (1, 0)
    assert lib.ds_draft.call_count == 6 and 'drafts_offered' not in engine.last


def test_hybrid_checkpoint_requires_same_prefix_depth_and_healthy_restore():
    engine = _fake_hybrid()
    def generate(ids):
        engine.request.identity = object()
        engine.request.prefix = []
        assert list(engine.generate(ids, 2, {}, Event())) == [7, 7]
        assert engine.last['prompt_read'] + engine.last['reused'] == len(ids)
        assert engine.last['generated'] == 2
        return engine.last['reused']

    first = [11] * 1220
    assert generate(first) == 0 and generate(first) == 1024
    assert generate(first[:1024]) == 512  # always refresh final logits
    assert generate(first[:700] + [99] * 450) == 512
    assert generate([13] + first[1:]) == 0
    engine.request.loops = 2
    assert generate([13] + first[1:]) == 0
    engine.lib.ds_restore.side_effect = lambda *args: 0
    assert generate([13] + first[1:]) == 0
    assert engine.lib.ds_reset.call_args.args[-1] == 0
    engine.request.cache = False
    assert generate(first) == 0 and not engine.points


def test_hybrid_stream_close_continues_only_on_exact_append_and_cancel_clears():
    engine = _fake_hybrid()
    ids = [11] * 610
    cancel = Event()
    gen = engine.generate(ids, 3, {}, cancel)
    assert next(gen) == 7
    gen.close()
    assert engine.last['generated'] == 1
    assert list(engine.generate(ids + [7, 8], 1, {}, cancel)) == [7]
    assert engine.last['reused'] == len(ids) + 1
    cancel.set()
    assert list(engine.generate(ids, 1, {}, cancel)) == []
    assert not engine.points and engine.owner is None


def test_profile_never_inherits_qwen_runtime(monkeypatch):
    monkeypatch.setattr(dory_runtime, 'hybrid_available', lambda: True)
    qwen_engine = runtime_choices(QWEN)[-1][0]
    previous = dict(agent_model=QWEN, agent_context=98304, agent_qwen4_engine=qwen_engine,
                    agent_qwen4_mtp=True, agent_strata_prompt_cache=True, agent_max_tokens=65536,
                    dory_loops=4)
    for engine in ('auto', 'strata'):
        profile = selected_profile(previous, DORY, engine=engine)
        launch = cached_llama.cached_runtime_options(profile)
        assert profile['agent_context'] == 98304 and profile['agent_max_tokens'] == 0
        assert launch['runtime_engine'] == engine and launch['dory_loops'] == 4
        assert not launch.get('mtp_enabled')
        assert bool(launch.get('prompt_cache')) == (engine == 'strata')
        assert 'helper_gpu_device' not in launch and 'vision_gpu_device' not in launch
        recipe = runtime_tuning_manifest(profile)
        assert recipe['model_family'] == 'dory2' and recipe['effective']['dory_loops'] == 4
        assert recipe['effective']['expert_helper_placement'] == 'off'
        if engine == 'strata':
            assert recipe['effective']['conversation_cache_mib'] == 256
            assert cached_llama.cached_runtime_options(dict(profile, agent_strata_prompt_cache=False))['prompt_cache'] is False
        assert runtime_engine_for(profile, QWEN) == qwen_engine
    assert previous['agent_context'] == 98304 and 'agent_model_engines' not in previous
    monkeypatch.setattr(dory_runtime, 'hybrid_available', lambda: False)
    with pytest.raises(ValueError):
        runtime_engine_for(profile)


def test_hybrid_is_local_authenticated_and_checks_loop_mode(tmp_path):
    launch = dory_runtime.hybrid_launch(Path('python'), tmp_path / 'model.gguf',
        port=34567, context=98304, gpu=False, threads=8, threads_batch=12,
        loops='auto', alias=DORY, secret='private-test-key', prompt_cache=True,
        env={'STRATA_API_KEY': 'wrong', 'STRATA_MODEL': 'other', 'HF_TOKEN': 'unused', 'PYTHONPATH': 'unused'})
    assert launch.endpoint == 'http://127.0.0.1:34567'
    assert '--cpu' in launch.command and '--adaptive' in launch.command
    assert '--prompt-cache' in launch.command
    assert launch.command[launch.command.index('--loops') + 1] == '4'
    assert 'private-test-key' not in launch.command and launch.env['STRATA_API_KEY'] == 'private-test-key'
    assert not {'HF_TOKEN', 'PYTHONPATH', 'STRATA_MODEL'}.intersection(launch.env)
    assert launch.command[launch.command.index('--kv-type') + 1] == 'q8_0'
    health = dict(service='strata', api_key=True, loaded=True, model=DORY, family='dory2',
                  max_context=98304, images=False, backend=dory_runtime.BACKEND, loops=4, adaptive=True,
                  kv_type='q8_0', kv_mode='per_loop')
    dory_runtime.validate_health(health, context=98304, alias=DORY, loops='auto')
    with pytest.raises(ValueError, match='prompt_cache'):
        dory_runtime.validate_health(dict(health, prompt_cache=False), context=98304, alias=DORY,
                                     loops='auto', prompt_cache=True)
    for key, value in [('loops', 2), ('adaptive', False), ('api_key', False), ('model', QWEN)]:
        with pytest.raises(ValueError):
            dory_runtime.validate_health({**health, key: value}, context=98304, alias=DORY, loops='auto')


def test_auto_follows_pass_without_exposing_effort_in_template():
    client = StrataToolClient('http://127.0.0.1:1234', reasoning_effort='high', routine_reasoning_effort='low')
    client.dory_loops = 'auto'
    for thinking, routine, expected in [(True, None, 4), (False, None, 1), (True, 'routine_route', 2), (True, None, 4)]:
        client._routine_reasoning_scope = routine
        _, request = client._completion_request(dict(model=DORY, chat_template_kwargs={'enable_thinking': thinking}), Event())
        assert request['dory_loops'] == expected
        assert 'reasoning_effort' not in request
        assert request['chat_template_kwargs'] == {'enable_thinking': thinking}
        assert request['cache_prompt'] is False
        assert client.last_metrics['agent_dory_loops'] == expected
    client.dory_loops = 4
    client.dory_prompt_cache = True
    _, request = client._completion_request({'model': DORY}, Event())
    assert request['dory_loops'] == 4
    assert request['cache_prompt'] is True


def test_native_switches_only_at_lease_boundaries(tmp_path, monkeypatch):
    monkeypatch.setattr(cached_llama, 'cached_models', lambda: {DORY: tmp_path / 'model.gguf'})
    server = Mock()
    wrapper = cached_llama.CachedLlamaClient(server, gpu=False, threads=8, model_id=DORY, dory_loops='auto',
                                            enable_thinking=True, reasoning_effort='high')
    for phase, expected in [({}, 4), ({'phase': 'route', 'routine_route': True}, 2), ({'decision_review': True}, 4)]:
        wrapper.generation_progress_context = phase
        wrapper._connect(DORY, Event())
        assert server.connect.call_args.kwargs['dory_loops'] == expected
        args = dory_runtime.native_args(expected, 98304)
        assert f'dory2.num_loops=int:{expected}' in args and args.count('q8_0') == 2
    wrapper._connect(DORY, Event(), thinking=False)
    assert server.connect.call_args.kwargs['dory_loops'] == 1
    assert wrapper.options['dory_loops'] == 'auto'
    for value in ('auto', 0, True, 5, '4'):
        with pytest.raises(ValueError):
            dory_runtime.native_args(value, 98304)


@pytest.mark.parametrize('main,routine,depth', [
    ('low', 'xhigh', 2), ('high', 'xhigh', 4), ('xhigh', 'low', 2),
    ('high', 'off', 1), ('low', 'inherit', 2),
])
def test_llama_auto_routine_ceiling_and_fixed_depth_are_independent(monkeypatch, main, routine, depth):
    monkeypatch.setattr(cached_llama, 'cached_models', lambda: {})
    server = Mock()
    wrapper = cached_llama.CachedLlamaClient(server, gpu=False, threads=8, model_id=DORY,
        dory_loops='auto', enable_thinking=True, reasoning_effort=main,
        routine_reasoning_effort=routine)
    wrapper.generation_progress_context = {'phase': 'route', 'routine_route': True}
    wrapper._connect(DORY, Event())
    assert server.connect.call_args.kwargs['dory_loops'] == depth
    wrapper._connect(DORY, Event(), thinking=False)
    assert server.connect.call_args.kwargs['dory_loops'] == 1
    wrapper.generation_progress_context = {'phase': 'route', 'decision_review': True}
    wrapper._connect(DORY, Event())
    assert server.connect.call_args.kwargs['dory_loops'] == (2 if main == 'low' else 4)
    for fixed in (1, 2, 3, 4):
        assert dory_runtime.pass_loops(fixed, thinking=False, effort=main,
            routine=True, routine_effort=routine) == fixed


def test_cuda_launch_requires_gpu_q8_and_verified_backend(tmp_path):
    kw = dict(port=34567, context=16384, gpu=True, threads=8, threads_batch=8, loops='auto',
              alias=DORY, secret='key', prompt_cache=True, native=True, self_draft=True, env={})
    launch = dory_runtime.hybrid_launch(Path('python'), tmp_path / 'model.gguf', **kw)
    assert {'--native', '--self-draft', '--adaptive'} <= set(launch.command)
    assert '--prompt-cache' in launch.command and '--cpu' not in launch.command
    assert launch.command[launch.command.index('--draft-tokens') + 1] == '2'
    one = dory_runtime.hybrid_launch(Path('python'), tmp_path / 'model.gguf', **dict(kw, loops=1))
    assert '--prompt-cache' in one.command and '--self-draft' not in one.command and '--draft-tokens' not in one.command
    with pytest.raises(ValueError, match='draft tokens'):
        dory_runtime.hybrid_launch(Path('python'), tmp_path / 'model.gguf', **dict(kw, draft_tokens=True))
    assert launch.command[launch.command.index('--kv-type') + 1] == 'q8_0'
    assert launch.cwd == dory_runtime.ROOT / 'native'
    with pytest.raises(ValueError, match='GPU'):
        dory_runtime.hybrid_launch(Path('python'), tmp_path / 'model.gguf', **dict(kw, gpu=False))
    with pytest.raises(ValueError, match='Self-draft'):
        dory_runtime.hybrid_launch(Path('python'), tmp_path / 'model.gguf', **dict(kw, native=False))
    health = dict(service='strata', api_key=True, loaded=True, model=DORY, family='dory2', max_context=16384,
                  images=False, backend=dory_runtime.NATIVE_BACKEND, loops=4, adaptive=True,
                  kv_type='q8_0', kv_mode='per_loop', device='cuda', self_draft=True, prompt_cache=True, draft_tokens=2)
    expected = dict(context=16384, alias=DORY, loops='auto', native=True, self_draft=True, prompt_cache=True)
    dory_runtime.validate_health(health, **expected)
    for key, wrong in [('device', 'cpu'), ('backend', dory_runtime.BACKEND), ('self_draft', False),
                       ('kv_type', 'f16'), ('prompt_cache', False), ('draft_tokens', 1), ('draft_tokens', 2.0)]:
        with pytest.raises(ValueError, match=key):
            dory_runtime.validate_health(health | {key: wrong}, **expected)


def test_native_files_need_only_the_verified_cuda_libraries(tmp_path, monkeypatch):
    import hashlib
    import json
    import sys
    from pandora import strata_runtime
    from pandora.cache import CacheMissing
    monkeypatch.setattr(dory_runtime, 'ROOT', tmp_path)
    monkeypatch.setattr(dory_runtime, '_terminal', lambda: tmp_path)
    monkeypatch.setattr(dory_runtime, 'sys', SimpleNamespace(platform='win32', executable=sys.executable))
    monkeypatch.setattr(strata_runtime, 'runtime_files', lambda: None)
    deps = tmp_path / dory_runtime.COMMIT[:7]
    for directory, files in [(tmp_path / 'native', ['dory_cuda.dll']),
                             (deps, ['cublas64_12.dll', 'cublasLt64_12.dll'])]:
        directory.mkdir()
        hashes = {}
        for name in files:
            (directory / name).write_bytes(name.encode())
            hashes[name] = hashlib.sha256(name.encode()).hexdigest()
        if directory == deps:
            hashes['llama-server.exe'] = 'missing-and-unneeded'
        (directory / 'manifest.json').write_text(json.dumps(dict(commit=dory_runtime.COMMIT, files=hashes)))
    assert dory_runtime.runtime_files('strata_dory') == Path(sys.executable)
    (deps / 'cublasLt64_12.dll').write_bytes(b'unexpected')
    with pytest.raises(CacheMissing, match='cublasLt64'):
        dory_runtime.runtime_files('strata_dory')


def test_native_dory_client_keeps_auto_depth_and_draft_out_of_prompt(monkeypatch):
    monkeypatch.setattr(dory_runtime, 'native_available', lambda: True)
    monkeypatch.setattr(cached_llama, 'cached_models', lambda: {})
    profile = selected_profile(dict(agent_model=QWEN, agent_context=98304, agent_qwen4_engine='strata',
        agent_strata_prompt_cache=True, agent_dory_self_draft=True, dory_loops='auto'), DORY, engine='strata_dory')
    opts = cached_llama.cached_runtime_options(profile)
    assert opts['dory_self_draft'] and opts['prompt_cache'] and opts['dory_draft_tokens'] == 2
    server = Mock()
    client = cached_llama.CachedLlamaClient(server, model_id=DORY, gpu=True, threads=8, **opts)
    assert client._uses_strata(DORY)
    client._connect(DORY, Event(), thinking=False)
    assert server.connect.call_args.kwargs['dory_loops'] == 'auto'
    assert server.connect.call_args.kwargs['dory_self_draft']
    assert server.connect.call_args.kwargs['dory_draft_tokens'] == 2
    assert server.connect.call_args.kwargs['prompt_cache'] is True
    one = cached_llama.cached_runtime_options(dict(profile, dory_loops=1))
    assert not one['dory_self_draft'] and one['prompt_cache']
    assert 'dory_draft_tokens' not in one
    adapter = StrataToolClient('http://127.0.0.1:1234')
    adapter.dory_loops, adapter.dory_prompt_cache, adapter.dory_self_draft = 4, True, True
    _, request = adapter._completion_request({'model': DORY}, Event())
    assert request['dory_loops'] == 4 and request['cache_prompt'] is True
    assert 'dory_self_draft' not in request and 'dory_draft_tokens' not in request
    adapter.dory_prompt_cache = False
    _, request = adapter._completion_request({'model': DORY}, Event())
    assert request['cache_prompt'] is False


def test_cuda_worker_identity_prevents_cross_runtime_reuse(tmp_path, monkeypatch):
    server = cached_llama.CachedLlamaServer()
    starts = []
    monkeypatch.setattr(cached_llama, 'sys', SimpleNamespace(platform='win32'))
    monkeypatch.setattr(cached_llama, 'cached_models', lambda: {DORY: tmp_path / 'model.gguf'})
    monkeypatch.setattr(cached_llama, 'resolve_gpu', lambda *args, **kwargs: {'uuid': 'GPU-1'})
    monkeypatch.setattr(cached_llama, 'capped_context', lambda n, path: (n, n))
    monkeypatch.setattr(server, 'close', lambda **kwargs: None)

    def fake_start(identity, path):
        starts.append(identity)
        server.identity = identity
        server.process = SimpleNamespace(poll=lambda: None)
        server.endpoint, server.secret = 'http://127.0.0.1:1234', 'x' * 32

    monkeypatch.setattr(server, '_start', fake_start)
    monkeypatch.setattr(StrataToolClient, 'models', lambda self: [DORY])
    for engine, draft, tokens, cached, count in [
        ('strata', False, 2, True, 1), ('strata_dory', False, 2, True, 2),
        ('strata_dory', False, 4, True, 2), ('strata_dory', True, 2, True, 3),
        ('strata_dory', True, 2, True, 3), ('strata_dory', True, 4, True, 4),
        ('strata_dory', True, 4, False, 5),
    ]:
        backend = dory_runtime.NATIVE_BACKEND if engine == 'strata_dory' else dory_runtime.BACKEND
        health = dict(status='ready', service='strata', api_key=True, loaded=True, model=DORY, family='dory2',
                      max_context=98304, images=False, backend=backend, loops=4, adaptive=True, device='cuda',
                      self_draft=draft, draft_tokens=tokens if draft else 0,
                      kv_type='q8_0', kv_mode='per_loop', prompt_cache=cached)
        monkeypatch.setattr(StrataToolClient, '_json', lambda self, path: health)
        with server.connect(DORY, {'context_size': 98304}, True, 8, Event(), runtime_engine=engine,
                            dory_loops='auto', dory_self_draft=draft, dory_draft_tokens=tokens,
                            prompt_cache=cached) as adapter:
            assert type(adapter) is StrataToolClient
            assert adapter.dory_loops == 'auto' and adapter.dory_prompt_cache is cached
            assert adapter.generation_runtime_metrics['runtime'] == backend
        assert len(starts) == count
    with pytest.raises(cached_llama.LocalServiceError, match='GPU'):
        with server.connect(DORY, {}, False, 8, Event(), runtime_engine='strata_dory'):
            pytest.fail('CPU execution must not silently substitute a different worker')


@pytest.mark.parametrize('runtime', ['auto', 'strata_dory'])
def test_fixed_depth_thinking_changes_reuse_resident_worker(tmp_path, monkeypatch, runtime):
    from pandora.qwen_reasoned_tools import QwenReasonedToolClient

    server = cached_llama.CachedLlamaServer()
    starts = []
    monkeypatch.setattr(cached_llama, 'sys', SimpleNamespace(platform='win32'))
    monkeypatch.setattr(cached_llama, 'cached_models', lambda: {DORY: tmp_path / 'model.gguf'})
    monkeypatch.setattr(cached_llama, 'resolve_gpu', lambda *args, **kwargs: {'uuid': 'GPU-1'})
    monkeypatch.setattr(cached_llama, 'capped_context', lambda n, path: (n, n))
    monkeypatch.setattr(server, 'close', lambda **kwargs: None)

    def fake_start(identity, path):
        starts.append(identity)
        server.identity = identity
        server.process = SimpleNamespace(poll=lambda: None)
        server.endpoint, server.secret = 'http://127.0.0.1:1234', 'x' * 32

    monkeypatch.setattr(server, '_start', fake_start)
    health = dict(status='ready', service='strata', api_key=True, loaded=True,
                  model=DORY, family='dory2', max_context=98304, images=False,
                  backend=dory_runtime.NATIVE_BACKEND, loops=4, adaptive=False,
                  device='cuda', self_draft=False, draft_tokens=0,
                  kv_type='q8_0', kv_mode='per_loop', prompt_cache=False)
    for cls in (QwenReasonedToolClient, StrataToolClient):
        monkeypatch.setattr(cls, 'models', lambda self: [DORY])
        monkeypatch.setattr(cls, '_json', lambda self, path: health)

    wrapper = cached_llama.CachedLlamaClient(server, gpu=True, threads=8,
        model_id=DORY, runtime_engine=runtime, context_size=98304,
        dory_loops=4, enable_thinking=True, reasoning_effort='high')
    for index, (thinking, routine) in enumerate([(True, False), (False, False),
                                                (True, True), (True, False)]):
        wrapper.enable_thinking = thinking
        wrapper.routine_reasoning_effort = 'off' if routine else 'low'
        wrapper.generation_progress_context = {'phase': 'route', 'routine_route': True} if routine else {}
        with wrapper._connect(DORY, Event(), thinking=None if routine else thinking) as adapter:
            assert adapter.dory_loops == 4
            assert adapter.generation_runtime_metrics['agent_dory_loops'] == 4
            assert adapter.generation_runtime_metrics['agent_worker_reused'] is bool(index)
            if runtime == 'strata_dory':
                adapter._routine_reasoning_scope = 'routine_route' if routine else None
                _, request = adapter._completion_request(
                    dict(model=DORY, chat_template_kwargs={'enable_thinking': thinking}), Event())
                assert request['dory_loops'] == 4
                assert request['chat_template_kwargs']['enable_thinking'] is thinking
        assert len(starts) == 1
        assert server.identity == starts[0] and server.identity[10] == 4
