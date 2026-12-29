"""Controller construction preserves independent effort and local worker options."""
from contextlib import ExitStack
from copy import deepcopy
from types import SimpleNamespace

import pytest

from pandora import cached_llama, model_runtimes
from pandora.cache import DORY2_MODEL_ID, QWEN4_IQ4_XS_ID
from pandora.config import FCM_DEFAULTS
from pandora.fast_controller_runtime import build_controller


LFM = FCM_DEFAULTS['agent_fcm_model']


@pytest.fixture
def local_worker(monkeypatch):
    seen = SimpleNamespace(servers=[], clients=[], closed=[])

    class Server:
        def __init__(self, *, parallel_slots=1):
            self.parallel_slots = parallel_slots
            seen.servers.append(self)

        def close(self):
            seen.closed.append(self)

    class Client:
        def __init__(self, server, **options):
            self.server = server
            self.model_id = options['model_id']
            self.options = deepcopy(options)
            seen.clients.append(self)

        def stream_structured_chat(self, *args, **kwargs):
            raise AssertionError('Construction must not run inference.')

    monkeypatch.setattr(cached_llama, 'cached_models', lambda: [LFM, QWEN4_IQ4_XS_ID, DORY2_MODEL_ID])
    monkeypatch.setattr(cached_llama, 'CachedLlamaServer', Server)
    monkeypatch.setattr(cached_llama, 'CachedLlamaClient', Client)
    monkeypatch.setattr(model_runtimes, 'runtime_choices', lambda model: (
        ('llama_cpp_qwen4' if model == QWEN4_IQ4_XS_ID else 'auto', 'llama.cpp · local fixture'),))
    return seen


@pytest.mark.parametrize(('model', 'mode', 'level', 'thinking', 'native_effort'), [
    (QWEN4_IQ4_XS_ID, 'user', 'off', False, 'low'),
    (QWEN4_IQ4_XS_ID, 'user', 'low', True, 'low'),
    (QWEN4_IQ4_XS_ID, 'user', 'high', True, 'high'),
    (QWEN4_IQ4_XS_ID, 'user', 'xhigh', True, 'xhigh'),
    (QWEN4_IQ4_XS_ID, 'auto', 'xhigh', False, 'low'),
    (DORY2_MODEL_ID, 'user', 'on', True, 'low'),
    (LFM, 'user', 'off', False, 'low'),
])
def test_build_controller_applies_independent_effort_and_local_options(
        local_worker, model, mode, level, thinking, native_effort):
    device = 'GPU-11111111-1111-1111-1111-111111111111'
    settings = FCM_DEFAULTS | dict(agent_fcm_model=model, agent_fcm_effort_mode=mode,
        agent_fcm_reasoning_effort=level, agent_fcm_device=device, agent_fcm_threads=3,
        agent_fcm_context=4096, agent_fcm_max_tokens=512,
        agent_model='unrelated-main-model', agent_context=98304, enable_thinking=False,
        agent_reasoning_effort='low', agent_routine_reasoning_effort='off',
        agent_temperature=.98, agent_top_p=.95)
    before = deepcopy(settings)
    with ExitStack() as resources:
        controller = build_controller(settings, resources)
        assert controller.pool.max_workers == settings['agent_fcm_max_workers'] == 2
        assert controller.client.server.parallel_slots == 2
        assert (controller.effort_mode, controller.effort_level) == (mode, level)
        options = controller.client.options
        assert options == dict(model_id=model, gpu=True, gpu_device=device, threads=3,
            context_size=4096, max_tokens=512, enable_thinking=thinking,
            reasoning_effort=native_effort, routine_reasoning_effort='inherit',
            temperature=.1, top_p=1., top_k=50, min_p=0.,
            runtime_engine='llama_cpp_qwen4' if model == QWEN4_IQ4_XS_ID else 'auto',
            gpu_reserve_mib=768, prompt_cache=True)
        assert settings == before
        assert len(local_worker.servers) == len(local_worker.clients) == 1
        assert not local_worker.closed
    assert local_worker.closed == local_worker.servers


@pytest.mark.parametrize(('model', 'level', 'message'), [
    (LFM, 'low', 'does not support effort'),
    (QWEN4_IQ4_XS_ID, 'on', 'does not support effort'),
    (DORY2_MODEL_ID, 'high', 'does not support effort'),
    ('unregistered-fixture', 'off', 'not cached'),
])
def test_unsupported_model_or_effort_fails_before_server_setup(local_worker, model, level, message):
    settings = FCM_DEFAULTS | dict(agent_fcm_model=model, agent_fcm_reasoning_effort=level)
    with ExitStack() as resources, pytest.raises(ValueError, match=message):
        build_controller(settings, resources)
    assert not local_worker.servers and not local_worker.clients and not local_worker.closed


def test_unavailable_local_runtime_fails_before_server_setup(local_worker, monkeypatch):
    monkeypatch.setattr(model_runtimes, 'runtime_choices', lambda model: (('strata', 'Strata'),))
    with ExitStack() as resources, pytest.raises(ValueError, match='compatible local CPU runtime'):
        build_controller(FCM_DEFAULTS, resources)
    assert not local_worker.servers and not local_worker.clients
