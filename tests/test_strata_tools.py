"""Strata contract/transport tests without launching models or executing tools."""
from contextlib import contextmanager
from copy import deepcopy
import io
import hashlib
import json
import traceback
from threading import Event

import pytest

from pandora.conversation import LocalServiceError
from pandora.conversation_tools import validate_tool_call
from pandora.strata_tools import StrataToolClient

MODEL = 'qwen4-35b-a3b-q4'
MESSAGES = [{'role': 'user', 'content': 'Choose the next action using the observed evidence.'}]
PNG = 'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGP4////fwAJ+wP9KobjigAAAABJRU5ErkJggg=='


def test_coordinated_receipt_observes_only_current_request(tmp_path, monkeypatch):
    from pandora.conversation import LlamaCppClient
    from pandora.strata_runtime import coordinated_request_probe
    log = tmp_path / 'engine.log'
    marker = b'strata coordinated: active\n'
    log.write_bytes(marker)
    probe = coordinated_request_probe(log)
    assert probe() is False  # A previous request cannot activate this one.
    marker_for_request = [True]

    @contextmanager
    def transport(self, path, payload=None, timeout=None, *, cancel=None):
        if marker_for_request[0]:
            with log.open('ab') as stream:
                stream.write(marker)
        yield io.BytesIO(b'{}')

    monkeypatch.setattr(LlamaCppClient, '_open', transport)
    client = StrataToolClient()
    client._coordinated_log_path = log
    client.generation_runtime_metrics = {'agent_strata_coordinated_requested': True,
                                         'agent_strata_coordinated_effective': False}
    with client._open('/v1/chat/completions', {'model': MODEL}):
        assert client.generation_runtime_metrics['agent_strata_coordinated_effective'] is False
    assert client.generation_runtime_metrics['agent_strata_coordinated_effective'] is True
    marker_for_request[0] = False
    with client._open('/v1/chat/completions', {'model': MODEL}):
        pass
    assert client.generation_runtime_metrics['agent_strata_coordinated_effective'] is False
    assert coordinated_request_probe(tmp_path / 'absent.log')() is False


def test_coordinated_receipt_reaches_completed_generation_metrics(tmp_path, monkeypatch):
    from pandora.conversation import LlamaCppClient
    log = tmp_path / 'engine.log'
    log.write_bytes(b'')

    @contextmanager
    def transport(self, path, payload=None, timeout=None, *, cancel=None):
        with log.open('ab') as stream:
            stream.write(b'strata coordinated: active\n')
        event = {'choices': [{'delta': {'content': 'Ready.'}, 'finish_reason': 'stop'}]}
        yield io.BytesIO(('data: ' + json.dumps(event) + '\n\ndata: [DONE]\n\n').encode())

    monkeypatch.setattr(LlamaCppClient, '_open', transport)
    receipts = []
    monkeypatch.setattr('pandora.generation_metrics.persist_generation',
                        lambda snapshot, metrics, **_: receipts.append(dict(metrics)) or True)
    client = StrataToolClient(enable_thinking=False)
    monkeypatch.setattr(client, 'models', lambda: [MODEL])
    client.generation_metrics_enabled = True
    client._coordinated_log_path = log
    client.generation_runtime_metrics = {'agent_strata_coordinated_requested': True,
                                         'agent_strata_coordinated_effective': False}
    assert ''.join(client._stream_chat(MODEL, MESSAGES, Event())) == 'Ready.'
    assert client.last_metrics['agent_strata_coordinated_requested'] is True
    assert client.last_metrics['agent_strata_coordinated_effective'] is True
    assert receipts[-1]['agent_strata_coordinated_effective'] is True


def delta(content=None, *, reasoning=None, finish=None):
    row = {}
    if content is not None:
        row['content'] = content
    if reasoning is not None:
        row['reasoning_content'] = reasoning
    return {'choices': [{'index': 0, 'delta': row, 'finish_reason': finish}]}


class FakeClient(StrataToolClient):
    def __init__(self, public='{"action":"read_self"}', *, events=None, cancel_on_read=False, **kwargs):
        options = dict(enable_thinking=True, context_size=65536, supports_images=True,
                       max_tokens=0, reasoning_budget_tokens=8192)
        super().__init__(**dict(options, **kwargs))
        self.events = events if events is not None else [delta(public, finish='stop'), '[DONE]']
        self.requests = []
        self.closed = []
        self.cancel_on_read = cancel_on_read

    def models(self):
        return [MODEL]

    @contextmanager
    def _open(self, path, payload=None, *, cancel=None):
        self.requests.append((path, deepcopy(payload)))
        assert path == '/v1/chat/completions'
        wire = ''.join('data: ' + (row if isinstance(row, str) else json.dumps(row)) + '\n\n'
                       for row in self.events)
        stream = io.BytesIO(wire.encode('utf8'))
        if self.cancel_on_read:
            original = stream.readline
            def readline(*args):
                result = original(*args)
                cancel.set()
                return result
            stream.readline = readline
        try:
            yield stream
        finally:
            stream.close()
            self.closed.append(path)


def tool(action='read_self', **parameters):
    return json.dumps({'action': action, 'parameters': parameters})


def request_schema(body):
    assert 'response_format' not in body  # Host buffers and validates before emission.
    return json.loads(body['messages'][0]['content'].split('JSON Schema:\n', 1)[1])


def request_route_labels(body):
    assert 'response_format' not in body and 'grammar' not in body
    system = body['messages'][0]['content']
    assert 'JSON Schema:' not in system
    return system.split('Valid names for this step:\n', 1)[1].split('\n', 1)[0].split()


def test_route_uses_one_finite_menu_and_one_native_request_with_private_reasoning():
    client = FakeClient(events=[delta(reasoning='private reasoning'), delta('{"action":"vm_read"}', finish='stop'), '[DONE]'])
    assert ''.join(client.stream_route(MODEL, MESSAGES, Event(), ['vm_read'])) == 'vm_read'
    body = client.requests[0][1]
    assert len(client.requests) == 1
    assert 'grammar' not in body and 'thinking_budget_tokens' not in body
    assert body['reasoning_effort'] == 'xhigh'
    assert body['reasoning_budget_tokens'] == 8192
    assert request_route_labels(body) == ['reply', 'vm_read']
    assert client.last_metrics['agent_route_choice_count'] == 2
    assert client.last_metrics['agent_route_menu_source'] == 'inline'
    assert body['messages'][1:] == MESSAGES
    assert client.last_generation_text == '{"action":"vm_read"}'
    assert client.last_metrics['agent_reasoning_characters'] == len('private reasoning')


@pytest.mark.parametrize('raw, protocol', [('  vm_read\n', 'exact_label'), ('"vm_read"', 'quoted_label')])
def test_exact_route_label_uses_the_same_enabled_enum_without_extra_inference(raw, protocol):
    from pandora.conversation_router import routing_messages
    client = FakeClient(raw)
    rows = routing_messages(MESSAGES, ['mini_task'], operation_choices=True, tool_argument_format='json')
    assert list(client.stream_route(MODEL, rows, Event(), ['vm_read'])) == ['vm_read']
    assert len(client.requests) == 1
    system = client.requests[0][1]['messages'][0]['content']
    assert 'Return one enabled action name alone' in system
    assert 'Return exactly {"action":' not in system
    assert client.last_metrics['agent_structured_validation'] == 'accepted'
    assert client.last_metrics['agent_route_protocol'] == protocol


@pytest.mark.parametrize('raw', ['{"action":"vm_read","reason":"PRIVATE_REASON"}',
                                 '{"route":"vm_read"}', '{"tool":"vm_read","parameters":{}}'])
def test_rejected_route_gets_one_isolated_confirmation(raw):
    from pandora.conversation import route_repair_notice
    client = FakeClient(raw)
    initial = dict(client.sampling)
    progress = []
    client.generation_progress_callback = progress.append
    client.generation_progress_context = {'phase': 'route'}
    notices = []
    def correct():
        notices.append(True)
        client.events[:] = [delta('{"action":"vm_read"}', finish='stop'), '[DONE]']
    messages = [{'role': 'user', 'content': 'PRIVATE_TASK'}]
    with route_repair_notice(correct):
        assert list(client.stream_route(MODEL, messages, Event(), ['vm_read'])) == ['vm_read']
    assert len(client.requests) == 2 and notices == [True]
    payload = client.requests[1][1]
    assert 'PRIVATE' not in json.dumps(payload)
    assert payload['messages'][1]['content'] == 'vm_read'
    assert request_schema(payload)['properties']['action']['enum'] == ['vm_read']
    assert payload['reasoning_effort'] == 'none' and payload['max_tokens'] == 128
    assert client.last_metrics['agent_route_correction']['accepted']
    assert client.last_metrics['agent_structured_validation'] == 'accepted'
    assert progress[-1]['phase'] == 'route_correction'
    assert client.sampling == initial and client.enable_thinking
    assert client.generation_progress_context == {'phase': 'route'}


@pytest.mark.parametrize('raw', ['read_self reply', 'vm_delete', '{"action":"vm_delete","reason":"bad"}',
    '{"action":"read_self","route":"reply"}', '{"action":"read_self","parameters":{"section":"skills"}}',
    '{"action":"reply","action":"read_self"}', '{"action":"read_self","reason":"oops"',
    '{"action":"read_self"} {"action":"reply"}'])
def test_route_correction_abstains_on_ambiguous_incomplete_or_unavailable_choices(raw):
    client = FakeClient(raw)
    with pytest.raises(LocalServiceError):
        list(client.stream_route(MODEL, MESSAGES, Event(), ['read_self']))
    assert len(client.requests) == 1


@pytest.mark.parametrize('replacement', ['{"action":"reply"}', '{"action":"read_self","reason":"loop"}'])
def test_route_confirmation_cannot_change_the_choice_or_recurse(replacement):
    from pandora.conversation import route_repair_notice
    client = FakeClient('{"action":"read_self","reason":"extra"}')
    def correct():
        client.events[:] = [delta(replacement, finish='stop'), '[DONE]']
    emitted = []
    with route_repair_notice(correct), pytest.raises(LocalServiceError) as caught:
        emitted.extend(client.stream_route(MODEL, MESSAGES, Event(), ['read_self']))
    assert caught.value.failure_kind == 'response_format'
    assert len(client.requests) == 2 and not emitted
    assert not client.last_metrics['agent_route_correction']['accepted']


def test_route_correction_honors_cancellation_at_the_boundary():
    from pandora.conversation import route_repair_notice
    client = FakeClient('{"action":"read_self","reason":"extra"}')
    cancel = Event()
    with route_repair_notice(cancel.set):
        assert list(client.stream_route(MODEL, MESSAGES, cancel, ['read_self'])) == []
    assert len(client.requests) == 1


def test_missing_action_reselects_once_from_original_evidence_without_rejected_text():
    from pandora.conversation import route_repair_notice
    client = FakeClient('{"error":"PRIVATE_FAKE_QUOTA_MESSAGE"}')
    original = [{'role': 'system', 'content': 'Choose a step.'}, *MESSAGES]
    before = deepcopy(original)
    initial = dict(client.sampling)
    notices, progress = [], []
    client.generation_progress_callback = progress.append
    client.generation_progress_context = {'phase': 'route'}
    def retry():
        notices.append(True)
        client.events[:] = [delta('vm_read', finish='stop'), '[DONE]']
    with route_repair_notice(retry):
        assert list(client.stream_route(MODEL, original, Event(), ['vm_read'])) == ['vm_read']
    assert notices == [True] and len(client.requests) == 2
    first, second = (body for _, body in client.requests)
    assert first['model'] == second['model'] == MODEL
    assert request_route_labels(first) == request_route_labels(second) == ['reply', 'vm_read']
    assert second['messages'][1:] == MESSAGES and original == before
    assert 'PRIVATE_FAKE' not in json.dumps(second)
    assert 'Choose a step.' in second['messages'][0]['content']
    assert second['reasoning_effort'] == 'none' and second['max_tokens'] == 128
    assert client.last_metrics['agent_route_correction']['mode'] == 'reselect'
    assert client.last_metrics['agent_route_correction']['accepted']
    assert any(row['phase'] == 'route' and row['state'] == 'failed' for row in progress)
    assert progress[-1]['phase'] == 'route_correction' and progress[-1]['state'] == 'complete'
    assert client.sampling == initial and client.enable_thinking


def test_completed_reasoning_only_route_reselects_without_using_reasoning(monkeypatch):
    from pandora import generation_stream
    from pandora.conversation import route_repair_notice
    bus = generation_stream.GenerationStream()
    bus.watch('test', True)
    monkeypatch.setattr(generation_stream, 'live_stream', bus)
    client = FakeClient(events=[delta(reasoning='PRIVATE vm_read', finish='stop'), '[DONE]'])
    client.generation_progress_context = {'phase': 'route'}
    def retry():
        client.events[:] = [delta('reply', finish='stop'), '[DONE]']
    with route_repair_notice(retry):
        assert list(client.stream_route(MODEL, MESSAGES, Event(), ['vm_read'])) == ['reply']
    assert len(client.requests) == 2
    assert request_route_labels(client.requests[1][1]) == ['reply', 'vm_read']
    assert 'PRIVATE' not in json.dumps(client.requests[1])
    assert client.requests[0][1]['reasoning_effort'] == 'xhigh'
    assert client.last_metrics['agent_route_correction']['mode'] == 'reselect'
    assert [msg for _, channel, msg in bus.take()[0] if channel == 'system'] == ['No action returned']


@pytest.mark.parametrize('finish', [None, 'length'])
def test_incomplete_reasoning_only_route_does_not_reselect(finish):
    client = FakeClient(events=[delta(reasoning='PRIVATE', finish=finish), '[DONE]'])
    with pytest.raises(LocalServiceError):
        list(client.stream_route(MODEL, MESSAGES, Event(), ['vm_read']))
    assert len(client.requests) == 1


@pytest.mark.parametrize('raw', ['', '  ', '{}', '{"action":null}', '{"action":""}', '{"message":"No selection"}'])
def test_missing_action_never_recurses_or_dispatches_invalid_retry(raw):
    client = FakeClient(raw)
    with pytest.raises(LocalServiceError) as caught:
        list(client.stream_route(MODEL, MESSAGES, Event(), ['read_self']))
    assert len(client.requests) == 2 and caught.value.failure_kind == 'response_format'
    assert not client.last_metrics['agent_route_correction']['accepted']


def test_real_service_error_and_cancelled_selection_are_not_retried():
    from pandora.conversation import route_repair_notice
    client = FakeClient(events=[{'error': 'local service unavailable'}])
    with pytest.raises(LocalServiceError):
        list(client.stream_route(MODEL, MESSAGES, Event(), ['read_self']))
    assert len(client.requests) == 1
    client = FakeClient('{}')
    cancel = Event()
    with route_repair_notice(cancel.set):
        assert list(client.stream_route(MODEL, MESSAGES, cancel, ['read_self'])) == []
    assert len(client.requests) == 1


def test_missing_action_retry_obeys_operator_menu_and_never_confirms_again(monkeypatch):
    from pandora import harness_templates
    from pandora.conversation import route_repair_notice
    def narrow(schema, snapshot=None):
        rule = deepcopy(schema)
        if rule and 'action' in rule.get('properties', {}):
            rule['properties']['action']['enum'] = ['reply']
        return rule
    monkeypatch.setattr(harness_templates, 'compile_schema', narrow)
    client = FakeClient('{}')
    def retry():
        client.events[:] = [delta('{"action":"read_self"}', finish='stop'), '[DONE]']
    with route_repair_notice(retry), pytest.raises(LocalServiceError):
        list(client.stream_route(MODEL, MESSAGES, Event(), ['read_self']))
    assert len(client.requests) == 2
    assert request_route_labels(client.requests[1][1]) == ['reply']


def test_route_correction_cannot_restore_a_choice_removed_by_an_operator(monkeypatch):
    from pandora import harness_templates
    def narrow(schema, snapshot=None):
        rule = deepcopy(schema)
        rule['properties']['action']['enum'] = ['reply']
        return rule
    monkeypatch.setattr(harness_templates, 'compile_schema', narrow)
    client = FakeClient('{"route":"read_self"}')
    with pytest.raises(LocalServiceError):
        list(client.stream_route(MODEL, MESSAGES, Event(), ['read_self']))
    assert len(client.requests) == 1


def test_ollama_route_confirmation_uses_same_gate_without_altering_normal_thinking():
    from pandora.conversation import OllamaClient
    requests = []
    class Offline(OllamaClient):
        def _structured_json(self, model, messages, cancel, schema):
            requests.append((self.enable_thinking, messages, schema))
            return {'action': 'read_self', 'reason': 'PRIVATE'} if len(requests) == 1 else {'action': 'read_self'}
    client = Offline(enable_thinking=True)
    assert list(client.stream_route(MODEL, MESSAGES, Event(), ['read_self'])) == ['read_self']
    assert len(requests) == 2
    assert requests[0][0] and not requests[1][0] and client.enable_thinking
    assert 'PRIVATE' not in json.dumps(requests[1])


def test_local_ollama_missing_choice_retries_once_and_reports_host_rejection(monkeypatch):
    from pandora import generation_stream
    from pandora.conversation import OllamaClient
    stream = generation_stream.GenerationStream()
    stream.watch('test', True)
    monkeypatch.setattr(generation_stream, 'live_stream', stream)
    requests = []
    class Offline(OllamaClient):
        def _validate_model(self, model):
            assert model == 'local'
        @contextmanager
        def _open(self, path, payload=None, *, cancel=None):
            assert path == '/api/chat' and payload['model'] == 'local'
            requests.append(payload)
            raw = '{"error":"unverified model message"}' if len(requests) == 1 else '{"action":"reply"}'
            yield io.BytesIO(json.dumps({'message': {'content': raw}, 'done': True}).encode())
    client = Offline(enable_thinking=True)
    client.generation_progress_context = {'phase': 'route'}
    assert list(client.stream_route('local', MESSAGES, Event(), ['read_self'])) == ['reply']
    assert len(requests) == 2 and 'unverified' not in json.dumps(requests[-1])
    chunks, status = stream.take()
    assert [channel for _, channel, _ in chunks] == ['output', 'system', 'output']
    assert 'unverified' not in chunks[1][2] and status['state'] == 'complete'


def test_tool_emits_only_complete_validated_public_envelope_and_binds_operation():
    public = tool('mini_task', operation='read', path='fixture.txt')
    client = FakeClient(events=[delta(reasoning='not executable'), delta(public[:20]), delta(public[20:], finish='stop'), '[DONE]'])
    output = list(client.stream_reasoned_tool(MODEL, MESSAGES, Event(), 'mini_task', operation='read'))
    assert len(output) == 1 and output[0].startswith('[tool]')
    assert validate_tool_call(output[0][6:], ['mini_task'])['parameters']['path'] == 'fixture.txt'
    assert client.last_metrics['agent_structured_validation'] == 'accepted'
    assert client.last_metrics['agent_reasoning_budget_tokens'] == 8192


def test_routed_strata_tool_asks_for_json_then_host_adds_marker():
    from pandora.conversation_router import routing_messages
    client = FakeClient(tool('update_agenda', text='A new synthetic research task.'))
    messages = routing_messages(MESSAGES, ['update_agenda'], selected='update_agenda',
        tool_argument_format=client.tool_argument_format, allow_reconsider=True)
    output = ''.join(client.stream_tool(MODEL, messages, Event(), 'update_agenda', allow_reconsider=True))
    assert output.startswith('[tool]{')
    instruction = client.requests[0][1]['messages'][0]['content']
    assert 'OUTPUT FORMAT REQUIREMENT' in instruction
    assert '[tool]' not in instruction and '[reconsider]' not in instruction
    assert 'one JSON object with action="update_agenda" and parameters' in instruction
    assert '"parameters":{...}' not in instruction
    assert request_schema(client.requests[0][1])['anyOf'][0]['properties']['action']['enum'] == ['update_agenda']
    assert validate_tool_call(output[6:], ['update_agenda'])['parameters']['text'] == 'A new synthetic research task.'


def test_selected_lookup_uses_one_json_call_contract_and_retains_routine_policy():
    from pandora.conversation_router import routing_messages
    client = FakeClient(tool('mini_task', operation='tool_help', id='mini_task'), routine_reasoning_effort='low')
    client.generation_progress_context = {'phase': 'idle_agenda_arguments', 'action': 'mini_task', 'operation': 'tool_help'}
    messages = routing_messages(MESSAGES, ['mini_task'], selected='mini_task', operation='tool_help',
        tool_argument_format='json', allow_reconsider=True)
    output = ''.join(client.stream_tool(MODEL, messages, Event(), 'mini_task', operation='tool_help', allow_reconsider=True))
    assert len(client.requests) == 1
    body = client.requests[0][1]
    assert body['reasoning_effort'] == 'low' and client.routine_reasoning_effort == 'low'
    instruction = body['messages'][0]['content']
    assert instruction.count('OUTPUT FORMAT REQUIREMENT') == 1
    assert 'Use double quotes for property names and string values' in instruction
    assert '[tool]' not in instruction and '[reconsider]' not in instruction
    assert json.loads(output[6:]) == {'action': 'mini_task', 'parameters': {'operation': 'tool_help', 'id': 'mini_task'}}


@pytest.mark.parametrize('invalid', ['', '{"action":"mini_task" "parameters":{}}'])
def test_pinned_call_rejection_uses_only_one_cheaper_correction(invalid):
    from pandora.conversation_controller import ConversationControllerMixin
    from pandora.generation_diagnostics import private_generation_scope
    valid = tool('mini_task', operation='execute_code', path='sample.py',
                 content='print(1)', expected_sha256='new')
    responses = iter(['vm_execute_code', invalid, valid])
    class Scripted(FakeClient):
        def _open(self, *args, **kwargs):
            self.events = [delta(reasoning='private sample'), delta(next(responses), finish='stop'), '[DONE]']
            return super()._open(*args, **kwargs)
    client = Scripted(reasoning_budget_tokens=40000, lookup_reasoning_budget_tokens=2048)
    host = ConversationControllerMixin()
    host.chat_epoch = 1
    with private_generation_scope(), pytest.raises(StopIteration) as done:
        next(host._stream_conversation_choice(client, {'agent_model': MODEL}, MESSAGES,
             Event(), 1, ('mini_task',)))
    assert done.value.value == json.loads(valid)
    route, original, correction = [body for _, body in client.requests]
    assert [b['reasoning_effort'] for b in (route, original, correction)] == ['xhigh','xhigh','low']
    assert correction['reasoning_budget_tokens'] == 2048
    assert original['reasoning_budget_tokens'] == 40000
    assert request_schema(original) == request_schema(correction)
    assert 'private sample' not in json.dumps(correction)
    for body in (original, correction):
        system = body['messages'][0]['content']
        assert system.count('"expected_sha256":{') == 1
        assert 'Use the parameters schema below' in system
    assert not getattr(client, 'generation_progress_context', None)


def test_malformed_lookup_records_syntax_shape_without_public_values(tmp_path, monkeypatch):
    from pandora import generation_metrics, generation_diagnostics
    monkeypatch.setattr(generation_metrics, 'DIRECTORY', tmp_path)
    monkeypatch.setattr(generation_diagnostics, 'FAILURE_DIRECTORY', tmp_path)
    raw = "{'action':'mini_task','parameters':{'operation':'tool_help','id':'PRIVATE_ID'}}"
    client = FakeClient(raw)
    client.generation_metrics_enabled = True
    client.generation_progress_context = {'phase': 'idle_agenda_arguments', 'action': 'mini_task', 'operation': 'tool_help'}
    with pytest.raises(LocalServiceError) as caught:
        list(client.stream_tool(MODEL, MESSAGES, Event(), 'mini_task', operation='tool_help'))
    assert caught.value.public_response == raw and len(client.requests) == 1
    assert caught.value.response_validation['repairable'] is False
    for filename in ('last_generation_failure.json', 'generation_metrics.json'):
        saved = json.loads((tmp_path / filename).read_text(encoding='utf-8'))
        rendered = json.dumps(saved)
        assert 'object_key_expected' in rendered and 'single_quote' in rendered
        assert 'PRIVATE_ID' not in rendered and 'parameters' not in rendered


@pytest.mark.parametrize('public,accepted', [('{"action":"read_self"}', True),
                                          ('{"action":"PRIVATE_UNKNOWN_ACTION"}', False)])
def test_route_telemetry_records_validation_after_generation(public, accepted, tmp_path, monkeypatch):
    from pandora import generation_metrics, generation_diagnostics
    monkeypatch.setattr(generation_metrics, 'DIRECTORY', tmp_path)
    monkeypatch.setattr(generation_diagnostics, 'FAILURE_DIRECTORY', tmp_path)
    client = FakeClient(events=[delta(reasoning='PRIVATE_REASONING'), delta(public, finish='stop'), '[DONE]'])
    client.generation_metrics_enabled = True
    client.generation_progress_context = {'phase': 'route'}
    snapshots = []
    client.generation_progress_callback = snapshots.append
    if accepted:
        assert list(client.stream_route(MODEL, MESSAGES, Event(), ['read_self'])) == ['read_self']
    else:
        with pytest.raises(LocalServiceError) as caught:
            list(client.stream_route(MODEL, MESSAGES, Event(), ['read_self']))
        assert caught.value.response_validation_summary['path'] == ['action']
        assert snapshots[-1]['state'] == 'failed'
        failure = json.loads((tmp_path / 'last_generation_failure.json').read_text())
        assert failure['finish_reason'] == 'response_format'
        assert failure['response_validation']['validator'] == 'enum'
    rows = json.loads((tmp_path / 'generation_metrics.json').read_text())['generations']
    assert len(rows) == 1 and rows[0]['generation_id'] == client.last_generation_id
    assert rows[0]['state'] == ('complete' if accepted else 'failed')
    assert rows[0]['agent_structured_validation'] == ('accepted' if accepted else 'rejected')
    if not accepted:
        assert rows[0]['generation_finish_reason'] == 'stop'
        assert rows[0]['response_validation']['path'] == ['action']
    assert 'PRIVATE' not in ''.join(p.read_text() for p in tmp_path.glob('*.json'))


def test_private_route_validation_does_not_persist_output_or_metrics(tmp_path, monkeypatch):
    from pandora import generation_metrics, generation_diagnostics
    monkeypatch.setattr(generation_metrics, 'DIRECTORY', tmp_path)
    monkeypatch.setattr(generation_diagnostics, 'FAILURE_DIRECTORY', tmp_path)
    client = FakeClient('{"action":"PRIVATE"}')
    client.generation_metrics_enabled = True
    with generation_diagnostics.private_generation_scope(), pytest.raises(LocalServiceError):
        list(client.stream_route(MODEL, MESSAGES, Event(), ['read_self']))
    assert list(tmp_path.glob('*.json')) == []
    assert client.last_generation_snapshot is None


@pytest.mark.parametrize('wrap,kinds', [
    (lambda raw: '{' + raw + '}', ['redundant_outer_braces']),
    (lambda raw: '```json\n' + raw + '\n```', ['markdown_json_fence']),
    (lambda raw: raw[:-1] + ',}', ['trailing_commas']),
    (lambda raw: 'A brief "quoted" explanation.\n```json\n' + raw + '\n```', ['prose_json_fence']),
    (lambda raw: raw + '\n}', ['surplus_closing_brace']),
    (lambda raw: raw + ']', ['surplus_closing_bracket']),
    (lambda raw: raw + '\n]\n}', ['surplus_closing_delimiters']),
])
def test_exact_syntax_repairs_emit_validated_tool_without_another_request(wrap, kinds):
    public = wrap(tool('mini_task', operation='read', path='fixture.txt'))
    client = FakeClient(public)
    output = list(client.stream_tool(MODEL, MESSAGES, Event(), 'mini_task', operation='read'))
    assert len(client.requests) == len(output) == 1
    assert validate_tool_call(output[0][6:], ['mini_task'])['parameters']['path'] == 'fixture.txt'
    assert client.last_generation_text == public
    audit = client.last_metrics['agent_structured_json']
    assert audit['original_sha256'] == hashlib.sha256(public.encode()).hexdigest()
    assert audit['repair_kinds'] == kinds and audit['syntax_status'] == 'repaired'


@pytest.mark.parametrize('wrap', [lambda raw: '{' + raw + '}',
    lambda raw: raw + '\n]\n}',
    lambda raw: 'A brief "quoted" explanation.\n```json\n' + raw + '\n```', lambda raw: raw + '\n}'])
@pytest.mark.parametrize('public', [
    '{"action":"read_self","parameters":{"limit":"three"}}',
    '{"action":"journal","parameters":{"text":"wrong action"}}',
    '{"action":"read_self","parameters":{},"extra":true}',
    '{"parameters":{}}',
])
def test_repaired_json_still_obeys_every_schema_constraint(public, wrap):
    public = wrap(public)
    client = FakeClient(public)
    emitted = []
    with pytest.raises(LocalServiceError) as caught:
        emitted.extend(client.stream_tool(MODEL, MESSAGES, Event(), 'read_self'))
    assert emitted == [] and len(client.requests) == 1
    assert caught.value.public_response == public
    assert caught.value.response_validation['category'] == 'schema_violation'
    assert client.last_metrics['agent_structured_json']['syntax_status'] == 'repaired'
    assert client.last_metrics['agent_structured_validation'] == 'rejected'


@pytest.mark.parametrize('wrap', [lambda raw: '{' + raw + '}',
    lambda raw: raw + '\n]\n}',
    lambda raw: 'A brief "quoted" explanation.\n```json\n' + raw + '\n```', lambda raw: raw + '\n}'])
@pytest.mark.parametrize('finish', ['length', 'content_filter', None])
def test_repair_never_runs_on_incomplete_or_abnormal_public_response(finish, wrap):
    public = wrap('{"action":"read_self"}')
    client = FakeClient(events=[delta(public, finish=finish), '[DONE]'])
    emitted = []
    with pytest.raises(LocalServiceError):
        emitted.extend(client.stream_route(MODEL, MESSAGES, Event(), ['read_self']))
    assert emitted == [] and len(client.requests) == 1
    assert 'agent_structured_json' not in client.last_metrics


@pytest.mark.parametrize('public', [
    tool(section='skills', limit='three'),
    tool(section='skills', limit=True),
    tool('journal', text='wrong selected action'),
    '{"action":"read_self","action":"read_self","parameters":{"section":"skills"}}',
    '[tool]{"action":"read_self","parameters":{"section":"skills"}}',
    '{"action":"read_self","parameters":',
])
def test_bad_json_types_action_or_envelope_never_emit_tool_bytes(public):
    client = FakeClient(public)
    output = []
    with pytest.raises(LocalServiceError, match='invalid structured data'):
        output.extend(client.stream_tool(MODEL, MESSAGES, Event(), 'read_self'))
    assert output == [] and len(client.requests) == 1
    assert client.last_metrics['agent_structured_validation'] == 'rejected'


@pytest.mark.parametrize('events', [
    [delta('{"action":"read_self"}', finish='length'), '[DONE]'],
    [delta('{"action":"read_self"}')],
    [delta('{"action":"read_self"}', finish='content_filter'), '[DONE]'],
])
def test_truncation_and_abnormal_finish_cannot_be_accepted_even_with_valid_json(events):
    client = FakeClient(events=events)
    emitted = []
    with pytest.raises(LocalServiceError):
        emitted.extend(client.stream_route(MODEL, MESSAGES, Event(), ['read_self']))
    assert not emitted and client._active_cancel is None


def test_cancel_before_and_during_response_never_emits_and_closes_transport():
    client = FakeClient(cancel_on_read=True)
    cancel = Event()
    cancel.set()
    assert list(client.stream_route(MODEL, MESSAGES, cancel, ['read_self'])) == []
    assert client.requests == []
    cancel.clear()
    assert list(client.stream_route(MODEL, MESSAGES, cancel, ['read_self'])) == []
    assert client.closed == ['/v1/chat/completions']
    assert client._active_cancel is None


def test_reconsideration_is_validated_and_not_dispatched_as_a_tool():
    client = FakeClient('{"reconsider":{"reason":"missing_prerequisite","detail":"Read the saved source first."}}')
    result = ''.join(client.stream_tool(MODEL, MESSAGES, Event(), 'read_self', allow_reconsider=True))
    assert result.startswith('[reconsider]') and not result.startswith('[tool]')
    assert json.loads(result[12:])['reason'] == 'missing_prerequisite'


@pytest.mark.parametrize('wrap', [lambda raw: raw,
    lambda raw: raw + '\n]\n}',
    lambda raw: 'A brief explanation.\n```json\n' + raw + '\n```', lambda raw: raw + '\n}'])
def test_grounded_catalog_and_pinned_draft_cannot_invent_references(wrap):
    catalog = {'skills': [], 'tasks': [], 'drafts': []}
    client = FakeClient(wrap(tool('write_draft', title='test', text='draft', revises='f' * 32)))
    with pytest.raises(LocalServiceError):
        list(client.stream_tool(MODEL, MESSAGES, Event(), 'write_draft', catalog=catalog))
    catalog['skills'] = [{'id': 'saved_skill', 'name': 'Saved', 'revision': 1, 'enabled': True}]
    client = FakeClient(wrap(tool('read_skill', id='saved_skill', revision=2)))
    with pytest.raises(ValueError, match='has not been saved'):
        list(client.stream_tool(MODEL, MESSAGES, Event(), 'read_skill', catalog=catalog))


def test_idle_plan_checks_selected_actions_and_appraisal_before_emission():
    raw = {'intent': 'Inspect memory.', 'action': 'read_self', 'parameters': {'section': 'state'},
           'appraisal': {'curiosity': .02}, 'summary': 'Read current state.'}
    client = FakeClient(json.dumps(raw))
    output = ''.join(client.stream_grounded_plan(MODEL, MESSAGES, Event(),
                    catalog={'skills': [], 'tasks': []}, actions=['read_self']))
    assert json.loads(output)['action'] == 'read_self'
    raw['appraisal']['curiosity'] = .5
    client = FakeClient(json.dumps(raw))
    with pytest.raises(LocalServiceError):
        list(client.stream_grounded_plan(MODEL, MESSAGES, Event(),
             catalog={'skills': [], 'tasks': []}, actions=['read_self']))


def test_idle_full_catalog_fits_with_all_evidence_after_goal_review():
    from jsonschema import Draft202012Validator
    from pandora.conversation import conversation_budget
    from pandora.prompt_layout import planner_json
    from pandora.reflection import validate_plan
    raw = {'intent': 'Inspect memory.', 'action': 'read_self', 'parameters': {'section': 'state'},
           'appraisal': {}, 'summary': 'Read current state.'}
    client = FakeClient(json.dumps(raw), context_size=98304)
    catalog = {'skills': [{'id': 'skill_' + str(i), 'name': 'Saved', 'revision': 1, 'enabled': True}
                          for i in range(12)], 'tasks': [],
               'knowledge_targets': [{'kind': kind, 'id': kind + str(i).zfill(26)}
                                     for kind in ('claim', 'entity') for i in range(24)]}
    data = {'type': 'untrusted_reflection_context', 'agenda': {'text': 'Check all saved evidence.'},
            'context': {'source_messages': [{'role': 'user', 'content': 'Keep this request.'}],
                        'workspace_receipts': []}}
    # Reproduce the system and evidence sizes of the fallback with no pinned
    # action. The old repeated five-field envelopes overflowed this window.
    data['context']['workspace_receipts'].append('r' * (69296 - len(planner_json(data)) - 2))
    messages = [{'role': 'system', 'content': 's' * 30297}, {'role': 'user', 'content': planner_json(data)}]
    before = deepcopy(messages)
    output = ''.join(client.stream_grounded_plan(MODEL, messages, Event(), catalog=catalog))
    assert json.loads(output) == validate_plan(raw)
    assert len(client.requests) == 1 and messages == before
    body = client.requests[0][1]
    assert body['messages'][1] == before[1] and body['messages'][0]['content'].startswith(before[0]['content'])
    total = sum(len(row['content']) for row in body['messages'])
    assert total <= conversation_budget(client.sampling)['max_chars'] == 269568
    assert total + client.last_metrics['agent_schema_characters_saved'] > 269568
    validator = Draft202012Validator(request_schema(body))
    assert validator.is_valid(raw)
    assert validator.is_valid(dict(raw, action='mini_task', parameters={'operation': 'read', 'path': 'work.txt'}))
    assert not validator.is_valid(dict(raw, action='read_self', parameters={'seconds': 1}))
    assert not validator.is_valid(dict(raw, action='remove_knowledge',
                                       parameters=dict(catalog['knowledge_targets'][0], kind='entity')))


def test_idle_plan_reserves_final_schema_without_shortening_steering_or_current_evidence():
    from pandora.conversation import conversation_budget
    from pandora.prompt_layout import planner_json
    from pandora.reflection import validate_plan
    raw = {'intent': 'Inspect memory.', 'action': 'read_self', 'parameters': {'section': 'state'},
           'appraisal': {}, 'summary': 'Read current state.'}
    client = FakeClient(json.dumps(raw), context_size=4096)
    budget = conversation_budget(client.sampling)['max_chars']
    data = {'type': 'untrusted_reflection_context', 'agenda': {'text': 'Verify the work.'},
            'activity_preferences': 'Keep evidence attributable.', 'user_updates': [{'text': 'Preserve notes.'}],
            'context': {'source_messages': [{'role': 'user', 'content': 'Keep this request.'}],
                        'user_updates': [{'id': 'now', 'text': 'Use the newest results.'}],
                        'owner_request': {'text': 'Review every item.'},
                        'question_state': {'answered': [{'answer': 'Complete answer. ' * 50}]},
                        'workspace_runs': [{'activity_id': 'current', 'exit_code': 1}],
                        'inspection_result': {'content': 'Latest observation.'},
                        'historical_recall': {'records': [{'id': 'old', 'excerpt': ''}]}}}
    system = {'role': 'system', 'content': 'Keep every current instruction.'}
    data['context']['historical_recall']['records'][0]['excerpt'] = 'x' * (
        budget - len(system['content']) - len(planner_json(data)))
    messages = [system, {'role': 'user', 'content': planner_json(data)}]
    before = deepcopy(messages)
    output = ''.join(client.stream_grounded_plan(MODEL, messages, Event(),
                     catalog={'skills': [], 'tasks': []}, actions=['read_self']))
    assert json.loads(output) == validate_plan(raw) and len(client.requests) == 1 and messages == before
    sent = client.requests[0][1]['messages']
    assert sum(len(row['content']) for row in sent) <= budget
    assert sent[0]['content'].startswith(system['content'])
    actual = json.loads(sent[1]['content'])
    history = actual['context'].pop('historical_recall')
    assert history['records'][0]['id'] == 'old' and 'excerpt' in history['records'][0]['truncated_fields']
    assert history['history_read']
    data['context'].pop('historical_recall')
    assert actual == data


@pytest.mark.parametrize('alias', [None, {'_prompt_parts': [{'_prompt_ref': '/context/self_controls'}]},
                                    {'_context_ref': '/self_controls'}])
def test_idle_plan_refuses_to_cut_user_text_or_break_local_references(alias):
    client = FakeClient(context_size=4096)
    context = {'owner_request': {'text': 'x' * 8000}} if alias is None else {
        'self_controls': 'x' * 8000, 'inspection_result': alias}
    messages = [{'role': 'system', 'content': 'Plan.'}, {'role': 'user', 'content': json.dumps(
        {'type': 'untrusted_reflection_context', 'context': context})}]
    before = deepcopy(messages)
    with pytest.raises(LocalServiceError) as failure:
        list(client.stream_grounded_plan(MODEL, messages, Event(),
             catalog={'skills': [], 'tasks': []}, actions=['read_self']))
    assert failure.value.failure_kind == 'context' and client.requests == [] and messages == before


def test_idle_selected_operation_uses_small_schema_and_existing_lookup_reasoning_policy():
    from pandora.operation_routes import PinnedOperationActions
    raw = {'intent': 'Read the saved source.', 'action': 'mini_task',
           'parameters': {'operation': 'read', 'path': 'source.py'},
           'appraisal': {}, 'summary': 'Inspect source before editing.'}
    client = FakeClient(json.dumps(raw))
    client.generation_progress_context = {'phase': 'idle_agenda_arguments',
        'action': 'mini_task', 'operation': 'read'}
    output = ''.join(client.stream_grounded_plan(MODEL, MESSAGES, Event(),
        catalog={'skills': [], 'tasks': []}, actions=PinnedOperationActions('read')))
    assert json.loads(output) == raw
    body = client.requests[-1][1]
    schema = request_schema(body)
    assert schema['anyOf'][0]['properties']['parameters']['properties']['operation']['enum'] == ['read']
    assert len(json.dumps(schema)) < 3000
    assert body['chat_template_kwargs']['enable_thinking'] is True
    assert body['chat_template_kwargs']['reasoning_effort'] == 'low'
    assert body['reasoning_budget_tokens'] == 8192
    assert client.last_metrics['agent_reasoning_budget_scope'] == 'metadata_arguments'


def test_idle_selected_operation_still_rejects_other_operation_and_invalid_paths():
    from pandora.operation_routes import PinnedOperationActions
    for parameters in ({'operation': 'write', 'path': 'source.py', 'content': 'x=1'},
                       {'operation': 'read', 'path': '../outside.py'}):
        raw = {'intent': 'Read source.', 'action': 'mini_task', 'parameters': parameters,
               'appraisal': {}, 'summary': 'Inspect source.'}
        client = FakeClient(json.dumps(raw))
        with pytest.raises((LocalServiceError, ValueError)):
            list(client.stream_grounded_plan(MODEL, MESSAGES, Event(),
                catalog={'skills': [], 'tasks': []}, actions=PinnedOperationActions('read')))


def test_idle_descriptive_metadata_keeps_content_without_blocking_valid_action():
    raw = {'intent': 'Inspect the saved source. ' * 30, 'action': 'read_self',
           'parameters': {'section': 'state'}, 'appraisal': {},
           'summary': 'A tentative next effect. ' * 70}
    client = FakeClient(json.dumps(raw))
    output = ''.join(client.stream_grounded_plan(MODEL, MESSAGES, Event(),
                    catalog={'skills': [], 'tasks': []}, actions=['read_self']))
    saved = json.loads(output)
    assert {key: saved[key] for key in ('intent', 'summary', 'action', 'appraisal')} == {
        key: raw[key] for key in ('intent', 'summary', 'action', 'appraisal')}
    assert saved['parameters']['section'] == 'state'
    props = request_schema(client.requests[-1][1])['anyOf'][0]['properties']
    assert 'maxLength' not in props['intent'] and 'maxLength' not in props['summary']


def test_visual_schema_keeps_images_and_validates_before_emission():
    schema = {'type': 'object', 'properties': {'answer': {'type': 'string'}},
              'required': ['answer'], 'additionalProperties': False}
    messages = [{'role': 'user', 'content': [{'type': 'text', 'text': 'Inspect this image.'},
        {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + PNG}}]}]
    original = deepcopy(messages)
    client = FakeClient('{"answer":"white"}')
    assert json.loads(''.join(client.stream_structured_chat(MODEL, messages, Event(), response_schema=schema))) == {'answer': 'white'}
    assert client.requests[-1][1]['messages'][1:] == original == messages
    assert client.requests[-1][1]['reasoning_budget_tokens'] == 8192
    client = FakeClient('{"answer":23}')
    with pytest.raises(LocalServiceError):
        list(client.stream_structured_chat(MODEL, messages, Event(), response_schema=schema))


def test_shared_visual_rules_stay_ahead_of_growing_reference_lists():
    from os.path import commonprefix
    from pandora.strata_tools import _schema_prompt_messages
    from pandora.visual_response_schema import build_response_schema
    from tests.test_visual_response_schema import base_schema

    messages = [{'role': 'system', 'content': 'Inspect.'}, {'role': 'user', 'content': [
        {'type': 'text', 'text': 'Current image'},
        {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + PNG}}]}]
    original = deepcopy(messages)
    prompts = []
    for ids in (['b1'], ['b1', 'b2']):
        schema = build_response_schema(base_schema(), {'belief_ids': ids,
            'reviewable_decision_ids': ['d1']}, allow_preview=True)
        before = json.dumps(schema)
        sent = _schema_prompt_messages(messages, schema)
        assert request_schema({'messages': sent}) == schema and json.dumps(schema) == before
        assert sent[1:] == original[1:] and messages == original
        prompts.append(sent[0]['content'])
    shared = commonprefix(prompts)
    assert '"recall_value":{' in shared and '"preview":{' in shared
    assert '"b2"' not in prompts[0] and '"b2"' in prompts[1]


def test_visual_enum_survives_nested_transport_and_is_validated_before_emission():
    schema = {'type': 'object', 'properties': {
        'color': {'type': 'string', 'enum': ['red', 'green', 'blue', 'yellow']}},
        'required': ['color'], 'additionalProperties': False}
    original = deepcopy(schema)
    client = FakeClient('{"color":"blue"}')
    assert json.loads(''.join(client.stream_structured_chat(MODEL, MESSAGES, Event(),
                      response_schema=schema))) == {'color': 'blue'}
    assert request_schema(client.requests[-1][1]) == schema == original
    client = FakeClient('{"color":"#0000FF"}')
    emitted = []
    with pytest.raises(LocalServiceError) as caught:
        emitted.extend(client.stream_structured_chat(MODEL, MESSAGES, Event(), response_schema=schema))
    assert emitted == [] and caught.value.failure_kind == 'response_format'
    assert caught.value.response_validation['validator'] == 'enum'
    assert request_schema(client.requests[-1][1]) == schema == original


def test_routine_policy_and_planner_overrides_apply_per_turn_not_checkbox():
    from pandora.agent_runtime import planning_reasoning
    client = FakeClient(tool(section='state'))
    client.generation_progress_context = {'phase': 'arguments', 'action': 'read_self'}
    list(client.stream_tool(MODEL, MESSAGES, Event(), 'read_self'))
    assert client.requests[-1][1]['reasoning_effort'] == 'low'
    assert client.requests[-1][1]['reasoning_budget_tokens'] == 8192
    assert client.last_metrics['agent_reasoning_budget_scope'] == 'metadata_arguments'
    client.generation_progress_context = None
    with planning_reasoning(False):
        list(client.stream_chat(MODEL, MESSAGES, Event()))
    assert client.requests[-1][1]['reasoning_effort'] == 'none'
    list(client.stream_chat(MODEL, MESSAGES, Event()))
    assert client.requests[-1][1]['reasoning_effort'] == 'xhigh'
    assert client.enable_thinking is True
    client.enable_thinking = False
    with planning_reasoning(True):
        list(client.stream_chat(MODEL, MESSAGES, Event()))
    assert client.requests[-1][1]['reasoning_effort'] == 'xhigh'
    assert client.enable_thinking is False


def test_finite_generation_budget_preserves_sampling_and_reserves_public_answer():
    client = FakeClient(max_tokens=100, temperature=.6, min_p=.02, top_k=17)
    list(client.stream_route(MODEL, MESSAGES, Event(), ['read_self']))
    body = client.requests[-1][1]
    assert body['reasoning_budget_tokens'] == 75 and body['max_tokens'] == 100
    assert (body['temperature'], body['min_p'], body['top_k']) == (.6, .02, 17)


@pytest.mark.parametrize('policy,expected', [('low', 'low'), ('high', 'high'), ('xhigh', 'high'),
                                          ('inherit', 'high'), ('off', 'none')])
def test_configurable_routine_effort_and_large_stage_budgets_do_not_leak(policy, expected):
    client = FakeClient(tool(section='state'), reasoning_effort='high', reasoning_budget_tokens=90000,
                        routine_reasoning_effort=policy)
    client.generation_progress_context = {'phase': 'arguments', 'action': 'read_self'}
    assert json.loads(''.join(client.stream_tool(MODEL, MESSAGES, Event(), 'read_self'))[6:])['action'] == 'read_self'
    body = client.requests[-1][1]
    # Routine requests retain the configured main effort as their ceiling.
    assert body['reasoning_effort'] == body['chat_template_kwargs']['reasoning_effort'] == expected
    assert body['chat_template_kwargs']['enable_thinking'] is (policy != 'off')
    if policy != 'off': assert body['reasoning_budget_tokens'] == 16384
    else: assert 'reasoning_budget_tokens' not in body
    client.generation_progress_context = None
    client.events = [delta('{"action":"read_self"}', finish='stop'), '[DONE]']
    assert ''.join(client.stream_route(MODEL, MESSAGES, Event(), ['read_self'])) == 'read_self'
    assert client.requests[-1][1]['reasoning_effort'] == 'high'
    assert client.requests[-1][1]['reasoning_budget_tokens'] == 65536
    assert client.reasoning_effort == 'high' and client.enable_thinking is True
    assert len(client.requests) == 2


def test_routine_mode_does_not_override_explicit_thinking_or_global_off():
    schema = {'type': 'object', 'properties': {'value': {'type': 'string'}},
              'required': ['value'], 'additionalProperties': False}
    client = FakeClient('{"value":"accepted"}', reasoning_effort='high')
    client.generation_progress_context = {'phase': 'idle_agenda_effect_review'}
    assert client._structured_json(MODEL, MESSAGES, Event(), schema, thinking=True) == {'value': 'accepted'}
    assert client.requests[-1][1]['reasoning_effort'] == 'high'
    client._structured_json(MODEL, MESSAGES, Event(), schema, thinking=False)
    assert client.requests[-1][1]['reasoning_effort'] == 'none'
    client.enable_thinking = False
    client._structured_json(MODEL, MESSAGES, Event(), schema)
    assert client.requests[-1][1]['reasoning_effort'] == 'none'
    assert 'reasoning_budget_tokens' not in client.requests[-1][1]


@pytest.mark.parametrize('phase', ['idle_read_continuation', 'idle_agenda_effect_review'])
def test_routine_nested_route_uses_lookup_budget_and_low_effort(phase):
    client = FakeClient(reasoning_budget_tokens=90000, reasoning_effort='high')
    client.generation_progress_context = {'phase': phase}
    list(client.stream_route(MODEL, MESSAGES, Event(), ['read_self']))
    body = client.requests[-1][1]
    assert body['reasoning_budget_tokens'] == 16384
    assert body['reasoning_effort'] == 'low'
    assert client._reasoning_budget_scope is None


def test_raw_grammar_or_missing_context_fails_before_inference():
    client = FakeClient()
    with pytest.raises(LocalServiceError, match='raw GBNF'):
        list(client._stream_chat(MODEL, MESSAGES, Event(), grammar='root ::= "read_self"'))
    with pytest.raises(LocalServiceError, match='context'):
        list(client.stream_route(MODEL, [{'role': 'user', 'content': 'x' * 2_000_000}], Event(), ['read_self']))
    assert client.requests == []


@pytest.mark.parametrize('method,args,public', [
    ('stream_requirements', (['read_self'],), '{"steps":[],"unhandled":[]}'),
    ('stream_draft_operation', (2,), '{"operation":"replace_passages"}'),
    ('stream_draft_edits', (), '{"edits":[{"first":1,"last":1,"replacement":"clean"}]}'),
    ('stream_goal_assessment', (['keep'], ['evidence-1']), '{"choice":"keep","reason":"Observed work remains.","evidence_ids":["evidence-1"],"goal":""}'),
])
def test_other_typed_contracts_share_buffered_schema_transport(method, args, public):
    client = FakeClient(public)
    output = ''.join(getattr(client, method)(MODEL, MESSAGES, Event(), *args))
    assert output
    assert request_schema(client.requests[-1][1])


@pytest.fixture
def goal_reason_240():
    # This boundary test chooses a cap explicitly; public defaults and a local
    # operator's saved Limits settings are independent of the tested contract.
    from pandora.limits_policy import limit_scope
    with limit_scope({'character_limits': {'goal_reason_chars': 240}}):
        yield


@pytest.mark.parametrize('choice,reason,goal,accepted', [
    ('keep', 'r' * 8, '', True),
    ('keep', 'r' * 240, '', True),
    ('keep', 'r' * 7, '', False),
    ('keep', 'r' * 241, '', False),
    ('keep', '        ', '', False),
    ('keep', 'Useful work.\n', '', False),
    ('keep', 'Continue the useful work.', 'A replacement goal.', False),
    ('revise', 'Continue the useful work.', '', False),
    ('revise', 'Continue the useful work.', 'Verify the current research sources.', True),
    ('choose', 'Choose useful new work.', 'Inspect the available tools.', True),
    ('park', 'The prerequisite is unavailable.', '', True),
    ('abandon', 'The old objective is no longer useful.', '', True),
    ('wait', 'Wait for the needed prerequisite.', '', True),
])
def test_goal_assessment_schema_matches_host_reason_and_choice_contract(choice, reason, goal, accepted,
                                                                        tmp_path, monkeypatch, goal_reason_240):
    from pandora.goal_review import assess_goal, review_context, validate_change
    from pandora import generation_metrics

    monkeypatch.setattr(generation_metrics, 'DIRECTORY', tmp_path)
    agenda = {'id': 'goal', 'source': 'reflection', 'text': '' if choice == 'choose' else 'Research public sources.'}
    context = {'goal_reconsideration': review_context(agenda, {}, [], [])}
    response = dict(choice=choice, reason=reason, evidence_ids=['goal'], goal=goal)
    client = FakeClient(json.dumps(response))
    recorded = []
    args = (client, MODEL, {'context': context}, Event(), ['update_agenda'], lambda *args: None, recorded.append)
    if accepted:
        decision = assess_goal(*args)
        assert recorded[0]['choice'] == choice
        assert (decision is None) == (choice == 'keep')
    else:
        with pytest.raises(LocalServiceError, match='invalid structured data'):
            assess_goal(*args)
        assert recorded == []
    length_correction = choice == 'keep' and len(reason) > 240 and goal == ''
    assert len(client.requests) == (2 if length_correction else 1)
    if length_correction:
        # This fixture repeats the invalid assessment as the patch. The one
        # permitted reason rewrite must fail without accepting or recording it.
        correction = client.requests[1][1]
        fields = request_schema(correction)['properties']['corrections']['items']['properties']
        assert fields['pointer']['enum'] == ['/reason']
        assert fields['value'] == {'type': 'string', 'maxLength': 240}
        assert correction['reasoning_effort'] == 'none'
        assert client.last_metrics['agent_schema_correction']['accepted'] is False
    prompt = client.requests[0][1]['messages'][0]['content']
    from pandora.goal_review import MIN_REASON_CHARS, reason_limit
    assert 'concise single-line reason' in prompt
    reason_schema = request_schema(client.requests[0][1])['properties']['reason']
    assert reason_schema['minLength'] == MIN_REASON_CHARS
    assert reason_schema['maxLength'] == reason_limit()
    if not 8 <= len(reason.strip()) <= 240:
        with pytest.raises(ValueError, match=f'received {len(reason.strip())}'):
            validate_change(dict(text='', disposition='park', reason=reason,
                                 evidence_ids=[], expected_agenda_id='goal'))


def test_provider_schema_rejection_is_recoverable_format_error_but_other_errors_are_not():
    for code, expected in [('structured_output_failed', 'response_format'), ('queue_wait_timeout', None)]:
        client = FakeClient(events=[{'error': {'type': code, 'code': code, 'message': 'The request failed.'}}, '[DONE]'])
        with pytest.raises(LocalServiceError) as caught:
            list(client.stream_route(MODEL, MESSAGES, Event(), ['read_self']))
        assert caught.value.failure_kind == expected
        if expected:
            assert caught.value.public_response == ''
            assert caught.value.response_validation == {'validator': 'provider_schema', 'path': [], 'category': 'unknown'}


DIAGNOSTIC_SCHEMA = {'type': 'object', 'properties': {
    'steps': {'type': 'array', 'maxItems': 5, 'items': {'type': 'object', 'properties': {
        'action': {'type': 'string', 'enum': ['read', 'wait']},
        'count': {'type': 'integer', 'minimum': 1}}, 'required': ['action'], 'additionalProperties': False}},
    'note': {'type': 'string', 'maxLength': 20}}, 'required': ['steps'], 'additionalProperties': False}


@pytest.mark.parametrize('message,expected', [
    ('model did not return valid JSON: duplicate JSON key: PRIVATE',
     {'category': 'invalid_json', 'validator': 'json', 'path': []}),
    ('structured output was incomplete (finish_reason=length); increase the output budget',
     {'category': 'incomplete', 'validator': 'provider_schema', 'path': [], 'finish_reason': 'length'}),
    ('structured output was incomplete (finish_reason=PRIVATE); increase the output budget',
     {'category': 'incomplete', 'validator': 'provider_schema', 'path': []}),
    ("model output failed the JSON Schema at /steps/0: 'action' is a required property",
     {'category': 'schema_violation', 'validator': 'required', 'path': ['steps', 0]}),
    ("model output failed the JSON Schema at /steps/0/action: 'PRIVATE' is not one of ['read', 'wait']",
     {'category': 'schema_violation', 'validator': 'enum', 'path': ['steps', 0, 'action']}),
    ("model output failed the JSON Schema at /steps/0/count: 'PRIVATE' is not of type 'integer'",
     {'category': 'schema_violation', 'validator': 'type', 'path': ['steps', 0, 'count']}),
    ('model output failed the JSON Schema at /steps/0/count: -5 is less than the minimum of 1',
     {'category': 'schema_violation', 'validator': 'minimum', 'path': ['steps', 0, 'count']}),
    ("model output failed the JSON Schema at /: Additional properties are not allowed ('PRIVATE' was unexpected)",
     {'category': 'schema_violation', 'validator': 'additionalProperties', 'path': []}),
    ("model output failed the JSON Schema at /steps: ['PRIVATE'] is too long",
     {'category': 'schema_violation', 'validator': 'maxItems', 'path': ['steps']}),
    ("model output failed the JSON Schema at /note: 'PRIVATE' is too long",
     {'category': 'schema_violation', 'validator': 'maxLength', 'path': ['note']}),
    ("model output failed the JSON Schema at /PRIVATE: 'PRIVATE' is not of type 'string'",
     {'category': 'schema_violation', 'validator': 'provider_schema', 'path': []}),
    ('model output failed the JSON Schema at /steps/0/action: PRIVATE unknown wording',
     {'category': 'schema_violation', 'validator': 'provider_schema', 'path': ['steps', 0, 'action']}),
    ('could not validate structured output: PRIVATE',
     {'category': 'unknown', 'validator': 'provider_schema', 'path': []}),
    ('PRIVATE model did not return valid JSON: bogus',
     {'category': 'unknown', 'validator': 'provider_schema', 'path': []}),
    (None, {'category': 'unknown', 'validator': 'provider_schema', 'path': []}),
])
@pytest.mark.parametrize('transport', ['sse', 'http'])
def test_provider_diagnostics_are_sanitized_and_exact(message, expected, transport):
    error = {'code': 'structured_output_failed', 'type': 'structured_output_failed', 'message': message}
    client = FakeClient(events=[delta(reasoning='PRIVATE reasoning'), {'error': error}, '[DONE]'])
    if transport == 'http':
        @contextmanager
        def failed_open(*args, **kwargs):
            raise LocalServiceError('Local Strata returned HTTP 500: ' + json.dumps({'error': error}), status_code=500)
            yield
        client._open = failed_open
    emitted = []
    with pytest.raises(LocalServiceError) as caught:
        emitted.extend(client.stream_structured_chat(MODEL, MESSAGES, Event(), response_schema=DIAGNOSTIC_SCHEMA))
    failure = caught.value
    assert not emitted and failure.failure_kind == 'response_format'
    assert failure.public_response == '' and failure.response_validation == expected
    assert client.last_metrics['agent_response_validation'] == expected
    assert 'PRIVATE' not in json.dumps(failure.response_validation)
    assert 'PRIVATE' not in ''.join(traceback.format_exception(failure))
    assert failure.status_code == (500 if transport == 'http' else None)


def test_provider_ambiguous_keyword_does_not_invent_branch_diagnostics():
    schema = {'type': 'object', 'anyOf': [{'required': ['first']}], 'oneOf': [{'required': ['second']}]}
    error = {'code': 'structured_output_failed', 'type': 'structured_output_failed',
             'message': 'model output failed the JSON Schema at /: PRIVATE is not valid under any of the given schemas'}
    client = FakeClient(events=[{'error': error}])
    with pytest.raises(LocalServiceError) as caught:
        list(client.stream_structured_chat(MODEL, MESSAGES, Event(), response_schema=schema))
    assert caught.value.response_validation == {'validator': 'provider_schema', 'path': [], 'category': 'schema_violation'}


def test_host_schema_boundary_still_rejects_non_object_contracts_before_inference():
    client = FakeClient('[]')
    with pytest.raises(LocalServiceError) as caught:
        list(client.stream_structured_chat(MODEL, MESSAGES, Event(), response_schema={'type': 'array'}))
    assert caught.value.failure_kind == 'configuration' and not client.requests


@pytest.mark.parametrize('error', [
    {'code': 'structured_output_failed', 'type': 'invalid_request_error', 'message': 'model did not return valid JSON: bogus'},
    {'code': 'queue_wait_timeout', 'type': 'structured_output_failed', 'message': 'model did not return valid JSON: bogus'},
    {'message': 'structured_output_failed'},
    "__import__('os').system('never run provider text')",
])
def test_other_provider_errors_are_not_reclassified(error):
    client = FakeClient(events=[{'error': error}])
    with pytest.raises(LocalServiceError) as caught:
        list(client.stream_structured_chat(MODEL, MESSAGES, Event(), response_schema=DIAGNOSTIC_SCHEMA))
    assert caught.value.failure_kind is None
    assert not hasattr(caught.value, 'response_validation')


def test_provider_diagnostics_ignore_existing_failure_kind():
    client = FakeClient()
    @contextmanager
    def failed_open(*args, **kwargs):
        raise LocalServiceError(json.dumps({'type': 'structured_output_failed', 'code': 'structured_output_failed'}),
                                failure_kind='configuration')
        yield
    client._open = failed_open
    with pytest.raises(LocalServiceError) as caught:
        list(client.stream_route(MODEL, MESSAGES, Event(), ['read_self']))
    assert caught.value.failure_kind == 'configuration'
    assert not hasattr(caught.value, 'response_validation')


@pytest.mark.parametrize('public,category,validator,path', [
    ('{"steps":', 'invalid_json', 'json', []),
    ('{"steps":[{"action":"PRIVATE"}]}', 'schema_violation', 'enum', ['steps', 0, 'action']),
])
def test_local_validation_uses_same_sanitized_metadata(public, category, validator, path):
    client = FakeClient(public)
    with pytest.raises(LocalServiceError) as caught:
        list(client.stream_structured_chat(MODEL, MESSAGES, Event(), response_schema=DIAGNOSTIC_SCHEMA))
    assert caught.value.public_response == public  # Public deltas remain available to recovery.
    assert caught.value.response_complete is True
    detail = caught.value.response_validation
    assert {key: detail[key] for key in ('category', 'validator', 'path')} == {
        'category': category, 'validator': validator, 'path': path}
    if category == 'invalid_json':
        assert (detail['line'], detail['column'], detail['offset']) == (1, 10, 9)
    else:
        assert detail['pointer'] == '/steps/0/action'
        assert detail['allowed_values'] == ['read', 'wait']
    assert client.last_metrics['agent_response_validation'] == caught.value.response_validation
    assert 'PRIVATE' not in ''.join(traceback.format_exception(caught.value))


@pytest.mark.parametrize('system', [
    None,
    {'role': 'system', 'content': 'Use only supplied evidence.'},
    {'role': 'developer', 'content': 'Use only supplied evidence.'},
    {'role': 'system', 'content': [{'type': 'text', 'text': 'First.'}, {'type': 'text', 'text': 'Second.'}]},
])
def test_host_schema_prompt_matches_pinned_upstream_template_input(system):
    """Compare against real pinned pure-Python formatting; no model is loaded."""
    from pathlib import Path
    import runpy
    from pandora.strata_tools import _schema_prompt_messages
    source = Path(__file__).resolve().parents[1] / 'user_data/runtime/alternative/strata/source-v0.2.26/terminal/serve'
    if not (source / 'frontend.py').is_file():
        pytest.skip('Optional pinned Strata source is not installed.')
    frontend = runpy.run_path(str(source / 'frontend.py'))
    structured = runpy.run_path(str(source / 'structured.py'))
    messages = ([deepcopy(system)] if system else []) + deepcopy(MESSAGES)
    original = deepcopy(messages)
    converted, tools, _ = frontend['openai_to_messages']({'messages': messages})
    expected, _ = structured['prepare_format']({'type': 'json_schema', 'json_schema': {
        'name': 'pandora_response', 'strict': True, 'schema': DIAGNOSTIC_SCHEMA}}, converted, with_tools=bool(tools))
    actual, _, _ = frontend['openai_to_messages']({'messages': _schema_prompt_messages(messages, DIAGNOSTIC_SCHEMA)})
    # Host wording is shorter and distinguishes schema JSON from native tool
    # calls. Schema, caller instructions and remaining messages still match.
    host_prefix, host_format = actual[0]['content'].split('OUTPUT FORMAT REQUIREMENT: ', 1)
    upstream_prefix, upstream_format = expected[0]['content'].split('OUTPUT FORMAT REQUIREMENT: ', 1)
    assert host_prefix == upstream_prefix
    assert json.loads(host_format.split('JSON Schema:\n', 1)[1]) == json.loads(
        upstream_format.split('JSON Schema:\n', 1)[1])
    directive = host_format.split('JSON Schema:\n', 1)[0]
    assert all(rule in directive for rule in ('exactly one JSON object matching this schema',
        'double quotes', 'Write each key once'))
    assert 'all top-level fields inside this single object' in directive
    assert 'No repeated object' in directive and 'tool-call markup' in directive
    assert len(directive) < 350
    assert {k: v for k, v in actual[0].items() if k != 'content'} == {
        k: v for k, v in expected[0].items() if k != 'content'}
    assert actual[1:] == expected[1:] and messages == original


@pytest.mark.parametrize('bad', [
    {'actions': [{'kind': 'invented'}], 'notes': '', 'reason': 'Inspect.'},
    {'actions': [{'kind': 'read'}], 'notes': '', 'reason': 'Inspect.', 'extra': 'unrequested'},
])
def test_same_frame_repair_reuses_only_well_shaped_public_drafts(bad):
    from pandora.visual_decision import CachedVisualDecisionAdapter, VisualDecisionError
    from tests.test_visual_decision import frame
    schema = {'oneOf': [
        {'type': 'object', 'properties': {'kind': {'const': kind}},
         'required': ['kind'], 'additionalProperties': False}
        for kind in ('read', 'wait')]}
    raw = json.dumps(bad)
    client = FakeClient(events=[delta(reasoning='PRIVATE hidden reasoning'), delta(raw, finish='stop'), '[DONE]'])
    planner = CachedVisualDecisionAdapter(client, MODEL)
    observation = frame()
    with pytest.raises(VisualDecisionError) as caught:
        planner.decide(observation, action_schema=schema, goal='Inspect.')
    assert planner.last_receipt['response_text'] == raw
    assert planner.last_receipt['action_selected'] is False
    assert planner.last_receipt['response_validation']['validator'] == ('oneOf' if 'extra' not in bad else 'additionalProperties')
    assert 'PRIVATE' not in ''.join(traceback.format_exception(caught.value))
    client.events = [delta(json.dumps({'actions': [{'kind': 'read'}], 'notes': '', 'reason': 'Inspect.'}), finish='stop'), '[DONE]']
    result = planner.decide(observation, action_schema=schema, goal='Inspect.', correction=str(caught.value))
    assert result['actions'] == [{'kind': 'read'}]
    data = json.loads(client.requests[-1][1]['messages'][1]['content'][0]['text'].split('\n', 1)[0])
    assert data['rejected_response_applied'] is False
    if 'extra' in bad:
        assert 'rejected_response' not in data
        assert 'unrequested' not in json.dumps(data)
        focus = data['correction_focus']
        assert 'fresh response object' in focus['instruction']
        assert any(field.get('validator') == 'additionalProperties' and 'extra' in field['extra_fields']
                   for field in focus['fields'])
    else:
        assert data['rejected_response'] == raw
    assert 'PRIVATE' not in json.dumps(client.requests[-1][1])

