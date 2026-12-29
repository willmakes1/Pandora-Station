"""Controller policy and transport tests without launching model workers."""
from contextlib import ExitStack, contextmanager
from copy import deepcopy
import json
import threading
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from pandora.cache import DORY2_MODEL_ID, DORY2_MODEL_IDS, QWEN4_MODEL_ID, QWEN4_MODEL_IDS
from pandora.cached_llama import CachedLlamaClient
from pandora.config import FCM_DEFAULTS, validate_fcm_settings
from pandora.conversation import LocalServiceError
from pandora.fast_controller import ControllerRequest, FastController
from pandora.fast_controller_runtime import build_controller
from pandora.fcm_effort import resolve_effort, supported_efforts
from pandora.qwen_reasoned_tools import QWEN_MODELS


ACTION = {'type': 'object', 'properties': {'operation': {'const': 'inspect'}},
          'required': ['operation'], 'additionalProperties': False}
SCHEMA = {'type': 'object', 'properties': {
    'actions': {'type': 'array', 'items': ACTION, 'minItems': 1}},
    'required': ['actions'], 'additionalProperties': False}
RESPONSE = {'actions': [{'operation': 'inspect'}]}


@pytest.mark.parametrize('model', sorted(QWEN4_MODEL_IDS))
def test_qwen4_has_graded_effort_and_no_on_alias(model):
    assert supported_efforts(model) == ('off', 'low', 'high', 'xhigh')
    with pytest.raises(ValueError):
        resolve_effort(model, 'auto', 'xhigh', 'on')


@pytest.mark.parametrize('model', sorted((QWEN_MODELS - QWEN4_MODEL_IDS) | DORY2_MODEL_IDS))
def test_binary_models_advertise_only_off_and_on(model):
    assert supported_efforts(model) == ('off', 'on')
    assert resolve_effort(model, 'auto', 'on', 'on') == 'on'
    with pytest.raises(ValueError):
        resolve_effort(model, 'auto', 'on', 'low')


@pytest.mark.parametrize('model', ['lfm25-350m-q8-0', 'arbitrary-local-model'])
def test_other_models_have_no_invented_thinking_capability(model):
    assert supported_efforts(model) == ('off',)
    assert resolve_effort(model, 'auto', 'off') == 'off'
    with pytest.raises(ValueError):
        resolve_effort(model, 'user', 'on')


@pytest.mark.parametrize('model,level', [(QWEN4_MODEL_ID, 'off'), (QWEN4_MODEL_ID, 'high'),
                                      (DORY2_MODEL_ID, 'on')])
def test_user_mode_is_fixed_and_auto_omission_starts_off(model, level):
    assert resolve_effort(model, 'user', level) == level
    assert resolve_effort(model, 'auto', level) == 'off'
    for requested in (level, 'off'):
        with pytest.raises(ValueError, match='Auto mode'):
            resolve_effort(model, 'user', level, requested)


@pytest.mark.parametrize('ceiling', ['off', 'low', 'high', 'xhigh'])
def test_auto_request_cannot_exceed_graded_ceiling(ceiling):
    levels = ('off', 'low', 'high', 'xhigh')
    for requested in levels:
        if levels.index(requested) <= levels.index(ceiling):
            assert resolve_effort(QWEN4_MODEL_ID, 'auto', ceiling, requested) == requested
        else:
            with pytest.raises(ValueError, match='ceiling'):
                resolve_effort(QWEN4_MODEL_ID, 'auto', ceiling, requested)


def test_off_ceiling_cannot_turn_on_binary_model():
    with pytest.raises(ValueError, match='ceiling'):
        resolve_effort(DORY2_MODEL_ID, 'auto', 'off', 'on')


@pytest.mark.parametrize('mode,level,requested', [
    ('Auto', 'high', None), ('auto', 'HIGH', None), ('auto', 'on', None),
    ('auto', 'high', True), ('auto', 'high', 'medium'), ('auto', 'high', 1),
])
def test_policy_does_not_coerce_unknown_values(mode, level, requested):
    with pytest.raises(ValueError):
        resolve_effort(QWEN4_MODEL_ID, mode, level, requested)


class EffortClient:
    model_id = QWEN4_MODEL_ID

    def __init__(self):
        self.calls, self.last_metrics = [], {}

    def stream_structured_chat(self, *args, **kwargs):
        raise AssertionError('Explicit controller transport must be used.')

    def stream_controller_response(self, model, messages, cancel, *, response_schema,
                                   reasoning_effort):
        self.calls.append((reasoning_effort, deepcopy(response_schema)))
        self.last_metrics = {'agent_output_tokens': 4}
        yield json.dumps(RESPONSE)


def controller_request(effort=None):
    return ControllerRequest(scope='fixture', revision='observation-1', objective='Inspect.',
        observation={'description': 'The control is visible.'}, response_schema=deepcopy(SCHEMA),
        action_affordances=deepcopy(ACTION), reasoning_effort=effort)


def test_controller_effort_is_request_scoped_and_preserves_schema_and_request():
    client = EffortClient()
    controller = FastController(client, client.model_id, effort_mode='auto', effort_level='high')
    request = controller_request('low')
    before = deepcopy(request)
    assert controller.propose(request).response == RESPONSE
    assert controller.last_metrics['agent_fcm_reasoning_effort'] == 'low'
    assert controller.propose(controller_request()).response == RESPONSE
    assert controller.last_metrics['agent_fcm_reasoning_effort'] == 'off'
    assert [effort for effort, schema in client.calls] == ['low', 'off']
    assert client.calls[0][1] == client.calls[1][1]
    assert client.calls[0][1]['anyOf'][0] == SCHEMA
    assert (controller.effort_mode, controller.effort_level) == ('auto', 'high')
    assert request == before


@pytest.mark.parametrize('mode,level,requested', [('auto', 'off', 'low'),
    ('auto', 'high', 'xhigh'), ('auto', 'high', 'on'), ('user', 'high', 'low')])
def test_controller_denies_invalid_request_before_transport(mode, level, requested):
    client = EffortClient()
    controller = FastController(client, client.model_id, effort_mode=mode, effort_level=level)
    result = controller.propose(controller_request(requested))
    assert result.route == 'escalate' and result.reason == 'controller_effort_denied'
    assert client.calls == []


def cached_client(model=QWEN4_MODEL_ID):
    server = Mock()
    with patch('pandora.cached_llama.cached_models', return_value={}):
        client = CachedLlamaClient(server, gpu=False, gpu_device='cpu', threads=2,
            model_id=model, enable_thinking=True, reasoning_effort='xhigh',
            routine_reasoning_effort='low', runtime_engine='llama_cpp_qwen4',
            context_size=8192, max_tokens=384, temperature=.2)
    return client, server


@pytest.mark.parametrize('model,effort', [
    (QWEN4_MODEL_ID, 'low'), (QWEN4_MODEL_ID, 'high'), (QWEN4_MODEL_ID, 'xhigh'),
    (QWEN4_MODEL_ID, 'off'), (DORY2_MODEL_ID, 'on'), (DORY2_MODEL_ID, 'off'),
    ('qwen35-9b-q4', 'on'), ('lfm25-350m-q8-0', 'off'),
])
def test_cached_transport_keeps_original_settings_and_exact_response_contract(model, effort):
    client, server = cached_client(model)
    options_before, sampling_before = deepcopy(client.options), deepcopy(client.sampling)
    messages, schema = [{'role': 'user', 'content': 'Inspect the visible control.'}], deepcopy(SCHEMA)
    input_before = deepcopy((messages, schema))
    cancel, calls = threading.Event(), []
    inner = SimpleNamespace(last_metrics={}, last_generation_text='', last_generation_id=None)

    def structured(received_model, received_messages, received_cancel, received_schema, *, visual, thinking):
        assert (received_model, received_cancel) == (model, cancel)
        assert received_messages is messages and received_schema is schema
        assert visual is False and thinking is (effort != 'off')
        inner.last_metrics = {'agent_output_tokens': 4}
        inner.last_generation_text, inner.last_generation_id = json.dumps(RESPONSE), 'fixture-generation'
        return deepcopy(RESPONSE)

    inner._structured_json = structured

    @contextmanager
    def connect(received_model, options, gpu, threads, received_cancel, **launch):
        calls.append(deepcopy(options))
        assert received_model == model and received_cancel is cancel
        assert gpu is False and launch['gpu_device'] == 'cpu' and threads == 2
        yield inner

    server.connect.side_effect = connect
    text = ''.join(client.stream_controller_response(model, messages, cancel,
        response_schema=schema, reasoning_effort=effort))
    assert json.loads(text) == RESPONSE
    assert calls[0]['enable_thinking'] is (effort != 'off')
    assert calls[0]['routine_reasoning_effort'] == 'inherit'
    if effort in ('low', 'high', 'xhigh'):
        assert calls[0]['reasoning_effort'] == effort
    assert client.options == options_before and client.sampling == sampling_before
    assert (messages, schema) == input_before
    assert client.last_metrics == inner.last_metrics
    assert client.last_metrics is not inner.last_metrics
    assert client.last_generation_id == 'fixture-generation'
    assert client.last_generation_text == json.dumps(RESPONSE)


def test_cached_transport_unsupported_effort_never_connects():
    client, server = cached_client(DORY2_MODEL_ID)
    before = deepcopy(client.options)
    with pytest.raises(LocalServiceError) as error:
        list(client.stream_controller_response(DORY2_MODEL_ID, [], threading.Event(),
             response_schema=SCHEMA, reasoning_effort='high'))
    assert error.value.failure_kind == 'configuration'
    server.connect.assert_not_called()
    assert client.options == before


def test_cached_controller_request_remains_cancellable_through_original_client():
    client, server = cached_client()
    cancel = threading.Event()
    inner = SimpleNamespace(last_metrics={})

    def structured(*args, **kwargs):
        client.cancel()
        assert cancel.is_set()
        return RESPONSE

    inner._structured_json = structured

    @contextmanager
    def connect(*args, **kwargs):
        yield inner

    server.connect.side_effect = connect
    assert list(client.stream_controller_response(QWEN4_MODEL_ID, [], cancel,
        response_schema=SCHEMA, reasoning_effort='low')) == []
    assert client._active_cancel is None


def test_default_controller_effort_is_off_without_altering_settings():
    settings = {'unrelated_setting': 'preserved'}
    before = deepcopy(settings)
    values = validate_fcm_settings(settings)
    assert (values['agent_fcm_effort_mode'], values['agent_fcm_reasoning_effort']) == ('user', 'off')
    assert (FCM_DEFAULTS['agent_fcm_effort_mode'], FCM_DEFAULTS['agent_fcm_reasoning_effort']) == ('user', 'off')
    assert settings == before


@pytest.mark.parametrize('model,mode,level,thinking', [
    (QWEN4_MODEL_ID, 'user', 'off', False), (QWEN4_MODEL_ID, 'user', 'high', True),
    (QWEN4_MODEL_ID, 'auto', 'high', False), (DORY2_MODEL_ID, 'user', 'on', True),
])
def test_build_controller_preserves_policy_but_initializes_effective_baseline(model, mode, level, thinking):
    settings = {'agent_fcm_model': model, 'agent_fcm_effort_mode': mode,
                'agent_fcm_reasoning_effort': level}
    before = deepcopy(settings)
    server, resident = Mock(), EffortClient()
    resident.model_id = model
    with patch('pandora.cached_llama.cached_models', return_value={model: 'fixture.gguf'}), \
         patch('pandora.fast_controller.compatible_controller_models', return_value={model}), \
         patch('pandora.model_runtimes.runtime_choices', return_value=[('auto', 'llama.cpp fixture')]), \
         patch('pandora.cached_llama.CachedLlamaServer', return_value=server), \
         patch('pandora.cached_llama.CachedLlamaClient', return_value=resident) as make_client:
        with ExitStack() as resources:
            controller = build_controller(settings, resources)
            assert (controller.effort_mode, controller.effort_level) == (mode, level)
            assert make_client.call_args.kwargs['enable_thinking'] is thinking
            assert make_client.call_args.kwargs['routine_reasoning_effort'] == 'inherit'
            assert make_client.call_args.kwargs['gpu'] is False
            server.close.assert_not_called()
        server.close.assert_called_once_with()
    assert settings == before
