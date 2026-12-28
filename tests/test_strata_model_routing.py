"""Engine choice and schema dispatch use mocks, never model loading."""
from contextlib import contextmanager
import threading
from unittest.mock import Mock, patch

import pytest

from pandora.cached_llama import CachedLlamaClient, CachedLlamaServer, cached_runtime_options
from pandora.conversation import LocalServiceError
from pandora.strata_tools import StrataToolClient


MODEL = 'qwen36-35b-a3b-q4'


def test_q36_setting_is_per_model_and_does_not_leak_qwen4_mtp():
    settings = {'agent_model': MODEL, 'agent_qwen4_engine': 'rustingstrata', 'agent_qwen4_mtp': True,
                'agent_model_engines': {MODEL: 'strata'}}
    assert cached_runtime_options(settings)['runtime_engine'] == 'strata'
    assert cached_runtime_options(settings)['mtp_enabled'] is False
    assert 'runtime_engine' not in cached_runtime_options(dict(settings, agent_model='qwen35-9b-q4'))
    assert 'runtime_engine' not in cached_runtime_options(dict(settings, agent_model_engines={}))


def test_q36_resident_strata_client_uses_schemas_and_retains_worker(tmp_path):
    server = CachedLlamaServer()
    server.identity = (MODEL, 65536, False, 8, 'cpu', 8, 2048, 'strata', False)
    server.process = Mock()
    server.process.poll.return_value = None
    server.secret, server.endpoint = 'x' * 32, 'http://127.0.0.1:9876'
    with patch('pandora.cached_llama.cached_models', return_value={MODEL: tmp_path / 'model.gguf'}), \
            patch.object(server, '_start') as start:
        wrapper = CachedLlamaClient(server, gpu=False, threads=8, model_id=MODEL,
                                    context_size=65536, runtime_engine='strata')
        with wrapper._connect(MODEL, threading.Event()) as client:
            assert isinstance(client, StrataToolClient)
            assert client.supports_images
            assert client.generation_runtime_metrics['runtime'] == 'strata'
            assert client.generation_runtime_metrics['agent_worker_reused']
        start.assert_not_called()


def test_q36_typed_tool_intent_reaches_strata_before_any_grammar():
    class Server:
        @contextmanager
        def connect(self, model, options, gpu, threads, cancel, **kwargs):
            self.kwargs = kwargs
            yield self.client
    server = Server()
    server.client = Mock(last_metrics={'agent_structured_validation': 'accepted'})
    server.client.stream_route.return_value = iter(['{"action":"read_self"}'])
    wrapper = CachedLlamaClient(server, gpu=False, threads=8, model_id=MODEL,
                                context_size=65536, runtime_engine='strata')
    assert ''.join(wrapper.stream_route(MODEL, [{'role': 'user', 'content': 'Read memory.'}],
                                       threading.Event(), ['read_self'])) == '{"action":"read_self"}'
    assert server.kwargs['runtime_engine'] == 'strata'
    server.client.stream_route.assert_called_once()
    assert wrapper.last_metrics['agent_structured_validation'] == 'accepted'


@pytest.mark.parametrize('model', ['qwen35-9b-q4', 'qwen38-27b-ai3', 'gpt-oss-20b-mxfp4', 'gemma-4-12b-qat'])
def test_explicit_unsupported_strata_never_silently_runs_native(model):
    server = CachedLlamaServer()
    with pytest.raises(LocalServiceError, match='architecture'):
        with server.connect(model, {'context_size': 65536}, True, 8, threading.Event(), runtime_engine='strata'):
            pytest.fail('Unsupported architecture was admitted')


def test_strata_prompt_reuse_is_opt_in_and_only_reaches_strata_launches():
    qwen4 = {'agent_model': 'qwen4-35b-a3b-q4', 'agent_qwen4_engine': 'strata'}
    assert cached_runtime_options(qwen4)['prompt_cache'] is False
    assert cached_runtime_options(dict(qwen4, agent_strata_prompt_cache=True))['prompt_cache'] is True
    assert 'prompt_cache' not in cached_runtime_options(dict(qwen4, agent_qwen4_engine='llama_cpp_qwen4',
                                                             agent_strata_prompt_cache=True))
    qwen36 = {'agent_model': MODEL, 'agent_model_engines': {MODEL: 'strata'}, 'agent_strata_prompt_cache': True}
    assert cached_runtime_options(qwen36)['prompt_cache'] is True
    assert 'prompt_cache' not in cached_runtime_options(dict(qwen36, agent_model_engines={}))


def test_strata_prompt_reuse_choice_is_forwarded_as_a_launch_control_not_sampling():
    server = Mock()
    wrapper = CachedLlamaClient(server, gpu=False, threads=8, context_size=65536,
                                runtime_engine='strata', prompt_cache=True)
    wrapper._connect(MODEL, threading.Event())
    args, kwargs = server.connect.call_args
    assert kwargs['prompt_cache'] is True and wrapper.options['prompt_cache'] is True
    assert 'prompt_cache' not in args[1] and 'prompt_cache' not in wrapper.sampling
    assert CachedLlamaClient(Mock(), gpu=False, threads=8).prompt_cache is False


def test_qwen4_vision_profile_change_restarts_image_worker_only_on_change(tmp_path):
    model = 'qwen4-35b-a3b-q4'
    server, process, inner = CachedLlamaServer(), Mock(), Mock()
    process.poll.return_value = None
    inner._json.return_value = {'status': 'ok', 'loaded': True}
    inner.models.return_value = [model]
    launches = []

    def start(identity, path):
        launches.append(identity[-3:])
        server.identity, server.process = identity, process
        server.endpoint, server.secret = 'http://127.0.0.1:9876', 'x' * 32

    with patch('pandora.cached_llama.cached_models', return_value={model: tmp_path / 'model.gguf'}), \
            patch('pandora.cached_llama.capped_context', return_value=(65536, None)), \
            patch('pandora.strata_tools.StrataToolClient', return_value=inner), \
            patch('pandora.strata_runtime.validate_health'), \
            patch.object(server, '_start', side_effect=start):
        for minimum, maximum, prefill in ((1024, 1024, 4096), (1024, 1024, 4096),
                                         (512, 1024, 4096), (512, 2048, 4096), (512, 2048, 512)):
            options = cached_runtime_options(dict(agent_model=model, agent_qwen4_engine='strata',
                agent_strata_vision_min_tokens=minimum, agent_strata_vision_max_tokens=maximum,
                agent_strata_prefill=prefill, agent_qwen4_mtp=True))
            assert not options['mtp_enabled'] and 'mtp_depth' not in options
            wrapper = CachedLlamaClient(server, gpu=False, threads=8, model_id=model,
                                        context_size=65536, **options)
            with wrapper._connect(model, threading.Event()) as client:
                assert client is inner
                assert client.generation_runtime_metrics['agent_strata_prefill'] == prefill
    assert launches == [(1024, 1024, 4096), (512, 1024, 4096), (512, 2048, 4096), (512, 2048, 512)]


def test_strata_mtp_identity_reuses_only_same_active_depth(tmp_path):
    model = 'qwen4-35b-a3b-iq4-xs'
    server, process, inner = CachedLlamaServer(), Mock(), Mock()
    process.poll.return_value = None
    inner._json.return_value = {'status': 'ok', 'loaded': True}
    inner.models.return_value = [model]
    launches = []

    def start(identity, path):
        launches.append(identity[15:] if identity[8] else ())
        server.identity, server.process = identity, process
        server.endpoint, server.secret = 'http://127.0.0.1:9876', 'x' * 32

    with patch('pandora.cached_llama.cached_models', return_value={model: tmp_path / 'model.gguf'}), \
            patch('pandora.cached_llama.capped_context', return_value=(98304, None)), \
            patch('pandora.strata_tools.StrataToolClient', return_value=inner), \
            patch('pandora.strata_runtime.validate_health'), \
            patch.object(server, '_start', side_effect=start):
        for active, depth in [(False, 1), (False, 3), (True, 2), (True, 2), (True, 3), (False, 1)]:
            options = cached_runtime_options(dict(agent_model=model, agent_qwen4_engine='strata',
                agent_qwen4_mtp=True, agent_strata_qwen4_mtp=active, agent_qwen4_mtp_depth=depth))
            wrapper = CachedLlamaClient(server, gpu=False, threads=8, model_id=model,
                                        context_size=98304, **options)
            assert wrapper.options.get('mtp_depth') == (depth if active else None)
            with wrapper._connect(model, threading.Event()) as client:
                assert client.generation_runtime_metrics.get('agent_qwen4_mtp_depth') == (depth if active else None)
    assert launches == [(), (2,), (3,), ()]


def test_strata_prompt_reuse_change_restarts_worker_and_same_choice_reuses_it(tmp_path):
    server, process = CachedLlamaServer(), Mock()
    process.poll.return_value = None
    inner = Mock()
    inner._json.return_value = {'status': 'ok', 'loaded': True}
    inner.models.return_value = [MODEL]
    launches, reused = [], []

    def start(identity, path):
        launches.append(server.prompt_cache)
        server.identity, server.process = identity, process
        server.endpoint, server.secret = 'http://127.0.0.1:9876', 'x' * 32

    with patch('pandora.cached_llama.cached_models', return_value={MODEL: tmp_path / 'model.gguf'}), \
            patch('pandora.cached_llama.capped_context', return_value=(65536, None)), \
            patch('pandora.strata_tools.StrataToolClient', return_value=inner), \
            patch('pandora.strata_qwen36.validate_health'), \
            patch.object(server, '_start', side_effect=start):
        for choice in (False, False, True, True, False):
            wrapper = CachedLlamaClient(server, gpu=False, threads=8, model_id=MODEL, context_size=65536,
                                        runtime_engine='strata', prompt_cache=choice)
            with wrapper._connect(MODEL, threading.Event()) as client:
                assert client is inner
                reused.append(client.generation_runtime_metrics['agent_worker_reused'])
    assert launches == [False, True, False]
    assert reused == [False, True, False, True, False]
    assert server.prompt_cache is False
