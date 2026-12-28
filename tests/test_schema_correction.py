"""Isolated enum correction checks: fake transports, no model or environment."""
from copy import deepcopy
from contextlib import contextmanager
import io
import json
from threading import Event

import pytest

from pandora.agent_runtime import current_planning_reasoning, planning_reasoning
from pandora.conversation import LocalServiceError
from pandora.schema_correction import (STRUCTURED_RESPONSE_CORRECTION_PROMPT, correction_plan,
    repair_schema_response, schema_correction_fingerprint)
from tests.test_strata_tools import FakeClient, MODEL, delta


SCHEMA = {'type': 'object', 'properties': {
    'actions': {'type': 'array', 'items': {'type': 'object'}},
    'claim': {'type': 'string'},
    'status': {'type': 'string', 'enum': ['pending', 'complete']}},
    'required': ['actions', 'claim', 'status'], 'additionalProperties': False}
VALUE = {'actions': [{'id': 'public-action', 'parameters': {'x': 2}}],
         'claim': 'The work is pending.', 'status': 'work'}
RAW = json.dumps(VALUE)
PATCH = {'corrections': [{'pointer': '/status', 'value': 'pending'}]}


class DirectClient:
    def __init__(self, patch=PATCH, *, finish='stop', cancel=False):
        self.patch = deepcopy(patch)
        self.finish = finish
        self.cancel = cancel
        self.enable_thinking = True
        self.requests = []
        self.last_metrics = {'agent_total_seconds': 10., 'agent_prompt_tokens': 100,
                             'agent_output_tokens': 50}
        self.last_generation_text = 'PRIVATE stale provider output'

    def _structured_json(self, model, messages, cancel, schema, *, visual=False, thinking=None):
        self.requests.append({'messages': deepcopy(messages), 'schema': deepcopy(schema),
            'thinking': thinking, 'visual': visual, 'enabled': self.enable_thinking,
            'context_thinking': current_planning_reasoning(), 'phase': self.generation_progress_context['phase']})
        self.last_metrics = {'agent_total_seconds': 2., 'agent_prompt_tokens': 10,
                             'agent_output_tokens': 5}
        if self.finish is not None:
            self.last_metrics['agent_provider_finish_reason'] = self.finish
        if self.cancel:
            cancel.set()
        return deepcopy(self.patch)


def test_model_selects_only_declared_enum_field_and_keeps_actions_and_all_other_values():
    client = DirectClient()
    before = deepcopy(VALUE)
    with planning_reasoning(True):
        result = repair_schema_response(client, MODEL, RAW, SCHEMA, Event(), protected_roots=('actions',))
    assert result == dict(VALUE, status='pending')
    assert VALUE == before and result['actions'] == VALUE['actions']
    assert len(client.requests) == 1 and client.enable_thinking is True
    request = client.requests[0]
    assert request['thinking'] is False and request['visual'] is False
    assert request['enabled'] is False and request['context_thinking'] is False
    assert request['phase'] == 'schema_correction'
    assert request['messages'][0]['content'] == STRUCTURED_RESPONSE_CORRECTION_PROMPT
    assert all(isinstance(message['content'], str) for message in request['messages'])
    packet = json.loads(request['messages'][1]['content'])
    assert set(packet) == {'public_response', 'fields'} and packet['public_response'] == RAW
    assert packet['fields'] == [{'path': ['status'], 'pointer': '/status', 'allowed_values': ['pending', 'complete']}]
    assert 'PRIVATE' not in json.dumps(request)


def test_actual_strata_fake_transport_requests_text_only_without_private_reasoning():
    client = FakeClient(json.dumps(PATCH), supports_images=False)
    result = repair_schema_response(client, MODEL, RAW, SCHEMA, Event())
    assert result['status'] == 'pending' and len(client.requests) == 1
    body = client.requests[0][1]
    assert body['reasoning_effort'] == 'none'
    assert body['chat_template_kwargs']['enable_thinking'] is False
    assert all(isinstance(row['content'], str) for row in body['messages'])
    assert client.enable_thinking is True


@pytest.mark.parametrize('patch', [
    {'corrections': [{'pointer': '/actions/0/id', 'value': 'changed'}]},
    {'corrections': [{'pointer': '/claim', 'value': 'changed'}]},
    {'corrections': [{'pointer': '', 'value': {}}]},
    {'corrections': [{'pointer': '/status', 'value': ['pending']}]},
    {'corrections': [{'pointer': '/status', 'value': 'invented'}]},
    {'corrections': [{'pointer': '/status', 'value': 'pending', 'extra': 'field'}]},
    {'corrections': [{'pointer': '/status', 'value': 'pending'}], 'actions': []},
    {'status': 'pending'},
])
def test_rejected_patches_cannot_rewrite_actions_insert_delete_or_replace_other_fields(patch):
    client = DirectClient(patch)
    with pytest.raises(LocalServiceError) as caught:
        repair_schema_response(client, MODEL, RAW, SCHEMA, Event())
    assert caught.value.public_response == RAW
    assert len(client.requests) == 1
    assert client.last_metrics['agent_schema_correction']['accepted'] is False


def test_duplicate_pointers_rejected_even_when_length_and_all_values_are_schema_valid():
    schema = deepcopy(SCHEMA)
    schema['properties']['other'] = {'enum': ['fixed']}
    value = dict(VALUE, other='bad')
    client = DirectClient({'corrections': PATCH['corrections'] * 2})
    with pytest.raises(LocalServiceError) as caught:
        repair_schema_response(client, MODEL, json.dumps(value), schema, Event())
    assert caught.value.response_validation['category'] == 'invalid_correction'


def test_partial_patch_still_validates_all_of_original_schema():
    schema = deepcopy(SCHEMA)
    schema['properties']['other'] = {'enum': ['fixed']}
    value = dict(VALUE, other='bad')
    client = DirectClient()
    with pytest.raises(LocalServiceError) as caught:
        repair_schema_response(client, MODEL, json.dumps(value), schema, Event())
    assert caught.value.response_validation['category'] == 'schema_violation'
    assert caught.value.response_validation['pointer'] == '/other'
    assert value['status'] == 'work' and len(client.requests) == 1


def test_enum_candidates_must_also_satisfy_original_non_enum_constraints():
    schema = deepcopy(SCHEMA)
    schema['properties']['status']['maxLength'] = 7
    client = DirectClient({'corrections': [{'pointer': '/status', 'value': 'complete'}]})
    with pytest.raises(LocalServiceError) as caught:
        repair_schema_response(client, MODEL, RAW, schema, Event())
    assert caught.value.response_validation['validator'] == 'maxLength'


@pytest.mark.parametrize('value,schema', [
    ({'status': 'bad'}, SCHEMA),
    (dict(VALUE, extra=True), SCHEMA),
    (dict(VALUE, status=[]), SCHEMA),
    (dict(VALUE, status=9), SCHEMA),
    ('bad', {'enum': ['good']}),
    ({'missing': 'bad'}, {'type': 'object', 'properties': {'missing': {'enum': [{'a': 1}]}}}),
    ({'status': 'bad'}, {'anyOf': [
        {'properties': {'status': {'enum': ['a']}}}, {'properties': {'status': {'enum': ['b']}}}]}),
    ({'status': 'bad'}, {'properties': {'status': {'const': 'good'}}}),
])
def test_structural_type_root_ambiguous_union_and_const_errors_skip_without_call(value, schema):
    client = DirectClient()
    assert correction_plan(value, schema) == []
    assert repair_schema_response(client, MODEL, json.dumps(value), schema, Event()) is None
    assert not client.requests


def test_unique_anyof_branch_uses_concrete_leaf_through_local_refs():
    schema = {'$defs': {'state': {'type': 'string', 'enum': ['pending', 'complete']}},
        'anyOf': [{'type': 'object', 'properties': {
            'actions': {'type': 'array', 'minItems': 1}, 'status': {'$ref': '#/$defs/state'}},
            'required': ['actions', 'status']},
            {'type': 'object', 'properties': {'actions': {'type': 'array', 'maxItems': 0},
                'status': {'$ref': '#/$defs/state'}}, 'required': ['actions', 'status']}]}
    assert correction_plan(VALUE, schema) == [{'path': ['status'], 'pointer': '/status',
                                              'allowed_values': ['pending', 'complete']}]
    assert repair_schema_response(DirectClient(), MODEL, RAW, schema, Event())['status'] == 'pending'


def test_nested_nullable_anyof_does_not_change_container_to_null():
    schema = {'properties': {'record': {'anyOf': [{'type': 'null'}, {
        'type': 'object', 'properties': {'status': {'enum': ['pending']}}}]}}}
    value = {'record': {'status': 'work'}}
    assert correction_plan(value, schema)[0]['pointer'] == '/record/status'
    patch = {'corrections': [{'pointer': '/record', 'value': None}]}
    with pytest.raises(LocalServiceError):
        repair_schema_response(DirectClient(patch), MODEL, json.dumps(value), schema, Event())


def test_protected_roots_and_wildcard_prefixes_exclude_reference_enum_errors():
    schema = {'properties': {'updates': {'type': 'array', 'items': {
        'properties': {'id': {'enum': ['b1']}, 'status': {'enum': ['pending']}}}}}}
    value = {'updates': [{'id': 'unknown', 'status': 'work'}]}
    assert correction_plan(value, schema, protected_roots=(('updates', '*', 'id'),)) == []
    assert correction_plan(VALUE, SCHEMA, protected_roots=('status',)) == []
    value['updates'][0]['id'] = 'b1'
    assert correction_plan(value, schema, protected_roots=(('updates', '*', 'id'),))[0]['pointer'] == '/updates/0/status'


def test_json_pointer_escaping_and_array_indices_are_bound_to_existing_paths():
    schema = {'properties': {'a/b~c': {'type': 'array', 'items': {'enum': ['allowed']}}}}
    raw = json.dumps({'a/b~c': ['rejected']})
    patch = {'corrections': [{'pointer': '/a~1b~0c/0', 'value': 'allowed'}]}
    assert repair_schema_response(DirectClient(patch), MODEL, raw, schema, Event()) == {'a/b~c': ['allowed']}


def test_no_boolean_numeric_enum_confusion_or_schema_valid_float_coercion():
    schema = {'properties': {'n': {'enum': [1]}}}
    for replacement in (True, 1.0):
        client = DirectClient({'corrections': [{'pointer': '/n', 'value': replacement}]})
        with pytest.raises(LocalServiceError):
            repair_schema_response(client, MODEL, '{"n":2}', schema, Event())


def test_model_can_abstain_without_mutation_or_retry():
    client = DirectClient({'corrections': []})
    assert repair_schema_response(client, MODEL, RAW, SCHEMA, Event()) is None
    assert len(client.requests) == 1
    receipt = client.last_metrics['agent_schema_correction']
    assert receipt['abstained'] and receipt['accepted'] is False


@pytest.mark.parametrize('finish', [None, 'length', 'disconnect', 'timeout', 'error', 'cancel'])
def test_incomplete_correction_rejected_even_if_patch_json_is_complete(finish):
    client = DirectClient(finish=finish)
    with pytest.raises(LocalServiceError) as caught:
        repair_schema_response(client, MODEL, RAW, SCHEMA, Event())
    assert caught.value.response_validation['category'] == 'incomplete'
    assert client.last_metrics['agent_schema_correction']['accepted'] is False


def test_real_provider_incomplete_stream_keeps_original_rejected_public_output():
    client = FakeClient(events=[delta(json.dumps(PATCH)), '[DONE]'])
    with pytest.raises(LocalServiceError) as caught:
        repair_schema_response(client, MODEL, RAW, SCHEMA, Event())
    assert caught.value.public_response == RAW
    assert client.last_metrics['agent_schema_correction']['accepted'] is False


def test_cancellation_before_and_during_inference_never_accepts_patch():
    cancel = Event(); cancel.set()
    client = DirectClient()
    assert repair_schema_response(client, MODEL, RAW, SCHEMA, cancel) is None
    assert not client.requests
    client = DirectClient(cancel=True)
    assert repair_schema_response(client, MODEL, RAW, SCHEMA, Event()) is None
    assert len(client.requests) == 1
    assert client.last_metrics['agent_schema_correction']['accepted'] is False


@pytest.mark.parametrize('raw', ['', '{"status":', '{"status":"a","status":"b"}', '<tool_call>'])
def test_missing_or_unparseable_public_response_does_not_start_inference(raw):
    client = DirectClient()
    assert repair_schema_response(client, MODEL, raw, SCHEMA, Event()) is None
    assert not client.requests


def test_absent_structured_endpoint_abstains_and_ignores_stale_private_text():
    class NoEndpoint:
        last_generation_text = 'PRIVATE stale text'
    assert repair_schema_response(NoEndpoint(), MODEL, RAW, SCHEMA, Event()) is None


def test_fingerprint_includes_exact_raw_and_full_schema_and_skips_repeated_failure():
    fingerprint = schema_correction_fingerprint(RAW, SCHEMA)
    assert fingerprint != schema_correction_fingerprint(RAW + ' ', SCHEMA)
    assert fingerprint != schema_correction_fingerprint(RAW, dict(SCHEMA, title='changed'))
    assert fingerprint == schema_correction_fingerprint(RAW, dict(reversed(list(SCHEMA.items()))))
    client = DirectClient()
    assert repair_schema_response(client, MODEL, RAW, SCHEMA, Event(), failed_fingerprints={fingerprint}) is None
    assert not client.requests


def test_metrics_add_original_and_correction_cost_without_nested_receipt_growth():
    client = DirectClient()
    client.last_metrics['agent_schema_correction'] = {'metrics': {'agent_schema_correction': {'old': True}}}
    repair_schema_response(client, MODEL, RAW, SCHEMA, Event())
    metrics = client.last_metrics
    assert (metrics['agent_total_seconds'], metrics['agent_prompt_tokens'], metrics['agent_output_tokens']) == (12., 110, 55)
    receipt = metrics['agent_schema_correction']
    assert receipt['thinking_enabled'] is False and receipt['image_count'] == 0
    assert receipt['elapsed_seconds'] >= 0 and receipt['fingerprint'] == schema_correction_fingerprint(RAW, SCHEMA)
    assert 'agent_schema_correction' not in receipt['metrics']
    repair_schema_response(client, MODEL, RAW, SCHEMA, Event())
    assert client.last_metrics['agent_total_seconds'] == 14.
    assert 'agent_schema_correction' not in client.last_metrics['agent_schema_correction']['metrics']


class StreamClient:
    def __init__(self, raw, *, finish='stop', cancel_during=False):
        self.raw = raw
        self.finish = finish
        self.cancel_during = cancel_during
        self.enable_thinking = True
        self.calls = []
        self.closed = []
        self.last_metrics = {'agent_total_seconds': 10.}

    def stream_structured_chat(self, model, messages, cancel, *, response_schema):
        self.calls.append((deepcopy(messages), deepcopy(response_schema), self.enable_thinking,
                           current_planning_reasoning()))
        try:
            yield self.raw[:5]
            if self.cancel_during:
                cancel.set()
            yield self.raw[5:]
        finally:
            self.closed.append(True)
            self.last_metrics = {'agent_finish_reason': self.finish, 'agent_output_tokens': 3}


def test_stream_endpoint_preserves_parent_settings_closes_and_accounts_for_missing_provider_elapsed():
    client = StreamClient(json.dumps(PATCH))
    result = repair_schema_response(client, MODEL, RAW, SCHEMA, Event())
    assert result == dict(VALUE, status='pending')
    assert len(client.calls) == len(client.closed) == 1
    assert client.calls[0][2:] == (False, False) and client.enable_thinking is True
    assert client.last_metrics['agent_total_seconds'] >= 10.
    assert client.last_metrics['agent_output_tokens'] == 3


def test_stream_cancellation_closes_generator_without_accepting_complete_json():
    client = StreamClient(json.dumps(PATCH), cancel_during=True)
    assert repair_schema_response(client, MODEL, RAW, SCHEMA, Event()) is None
    assert len(client.closed) == 1
    assert client.last_metrics['agent_schema_correction']['accepted'] is False


def test_duplicate_json_fields_in_stream_patch_are_rejected_without_retry():
    client = StreamClient('{"corrections":[],"corrections":[{"pointer":"/status","value":"pending"}]}')
    with pytest.raises(LocalServiceError) as caught:
        repair_schema_response(client, MODEL, RAW, SCHEMA, Event())
    assert caught.value.public_response == RAW
    assert len(client.calls) == len(client.closed) == 1


class WrappedStreamClient(StreamClient):
    def __init__(self):
        super().__init__(json.dumps(PATCH))
        self.model_id = MODEL
        self.supports_images = True
        self.sampling = {'context_size': 65536, 'max_tokens': 0, 'temperature': 0.7}
        self.generation_progress_context = {'phase': 'live_child'}
        self.child_requests = []

    def stream_structured_chat(self, model, messages, cancel, *, response_schema):
        self.child_requests.append({'phase': self.generation_progress_context['phase'],
            'thinking': self.enable_thinking, 'metrics_before': deepcopy(self.last_metrics),
            'sampling': deepcopy(self.sampling), 'callback': getattr(self, 'generation_progress_callback', None)})
        yield from super().stream_structured_chat(model, messages, cancel, response_schema=response_schema)


@pytest.mark.parametrize('observer_id', [MODEL, 'separate-observer'])
def test_observer_wrapper_copies_reasoner_settings_metrics_and_progress_for_both_routes(observer_id):
    from pandora.trial_models import ObserverReasonerClient
    child = WrappedStreamClient()
    before = deepcopy(child.last_metrics)
    wrapper = ObserverReasonerClient(child, object(), model_id=MODEL, observer_id=observer_id)
    callback = lambda event: None
    wrapper.generation_progress_callback = callback
    wrapper.generation_progress_context = {'phase': 'live_wrapper'}
    assert repair_schema_response(wrapper, MODEL, RAW, SCHEMA, Event()) == dict(VALUE, status='pending')
    request = child.child_requests[0]
    assert request == {'phase': 'schema_correction', 'thinking': False, 'metrics_before': {},
                       'sampling': child.sampling, 'callback': callback}
    assert child.enable_thinking is True and child.last_metrics == before
    assert child.generation_progress_context == {'phase': 'live_child'}
    assert wrapper.enable_thinking is True and wrapper.generation_progress_context == {'phase': 'live_wrapper'}


def test_nested_alias_and_observer_wrappers_preserve_every_live_child():
    from pandora.trial_models import AliasedClient, ObserverReasonerClient
    child = WrappedStreamClient()
    native = ObserverReasonerClient(child, object(), model_id=MODEL, observer_id=MODEL)
    native.last_metrics = {'existing_observer_metrics': True}
    wrapper = AliasedClient(native, 'public-alias')
    before = deepcopy(child.last_metrics)
    assert repair_schema_response(wrapper, 'public-alias', RAW, SCHEMA, Event())['status'] == 'pending'
    assert child.child_requests[0]['phase'] == 'schema_correction'
    assert child.child_requests[0]['thinking'] is False
    assert child.last_metrics == before and child.enable_thinking is True
    assert native.last_metrics == {'existing_observer_metrics': True} and native.enable_thinking is True
    assert wrapper.client is native and native.reasoner is child


@pytest.mark.parametrize('runtime', ['strata', 'llama', 'qwen'])
def test_cached_schema_correction_stays_on_selected_runtime_and_never_inherited_ollama(monkeypatch, runtime):
    from pandora.cached_llama import CachedLlamaClient
    from pandora.conversation import LlamaCppClient, OllamaClient
    from pandora.qwen_reasoned_tools import QwenReasonedToolClient

    class NativeTransport:
        def models(self):
            return [MODEL]

        @contextmanager
        def _open(self, path, payload=None, *, cancel=None):
            self.requests.append((path, deepcopy(payload)))
            assert path == '/v1/chat/completions'
            wire = 'data: ' + json.dumps(delta(json.dumps(PATCH), finish='stop')) + '\n\ndata: [DONE]\n\n'
            with io.BytesIO(wire.encode()) as stream:
                yield stream

    class NativeClient(NativeTransport, LlamaCppClient):
        pass

    class QwenClient(NativeTransport, QwenReasonedToolClient):
        pass

    if runtime == 'strata':
        child = FakeClient(json.dumps(PATCH), supports_images=False)
    else:
        child = (QwenClient if runtime == 'qwen' else NativeClient)(supports_images=False, context_size=65536)
        child.requests = []
    connections = []

    class Server:
        @contextmanager
        def connect(self, model, options, gpu, threads, cancel, **kwargs):
            connections.append((model, deepcopy(options), kwargs))
            child.enable_thinking = options['enable_thinking']
            yield child

    def forbidden(*args, **kwargs):
        raise AssertionError('Recovery bypassed the selected cached runtime.')

    monkeypatch.setattr('pandora.cached_llama.cached_models', lambda: {})
    monkeypatch.setattr(CachedLlamaClient, '_open', forbidden)
    monkeypatch.setattr(OllamaClient, '_ollama_chat', forbidden)
    wrapper = CachedLlamaClient(Server(), gpu=False, threads=2, model_id=MODEL,
        runtime_engine='strata' if runtime == 'strata' else 'llama_cpp_qwen4',
        enable_thinking=True, context_size=65536)
    wrapper.generation_progress_context = {'phase': 'idle_goal_assessment'}
    wrapper.last_metrics = {'agent_total_seconds': 10.}
    result = repair_schema_response(wrapper, MODEL, RAW, SCHEMA, Event())
    assert result == dict(VALUE, status='pending')
    assert len(connections) == len(child.requests) == 1
    assert connections[0][0] == MODEL and connections[0][1]['enable_thinking'] is False
    assert connections[0][2]['runtime_engine'] == wrapper.runtime_engine
    assert child.generation_progress_context['phase'] == 'schema_correction'
    body = child.requests[0][1]
    assert body['chat_template_kwargs']['enable_thinking'] is False
    if runtime != 'strata':
        assert body['response_format']['json_schema']['schema']['properties']['corrections']
    assert wrapper.enable_thinking is True
    assert wrapper.generation_progress_context == {'phase': 'idle_goal_assessment'}
    assert wrapper.last_metrics['agent_schema_correction']['accepted'] is True
    assert wrapper.last_metrics['agent_total_seconds'] >= 10.
    assert wrapper._active_cancel is None


def test_cached_structured_cancellation_does_not_connect_or_leave_active_request(monkeypatch):
    from pandora.cached_llama import CachedLlamaClient

    class Server:
        def connect(self, *args, **kwargs):
            raise AssertionError('Cancelled correction must not connect.')

    monkeypatch.setattr('pandora.cached_llama.cached_models', lambda: {})
    wrapper = CachedLlamaClient(Server(), gpu=False, threads=2, model_id=MODEL, runtime_engine='strata')
    cancel = Event()
    cancel.set()
    assert wrapper._structured_json(MODEL, [], cancel, SCHEMA) is None
    assert wrapper._active_cancel is None
