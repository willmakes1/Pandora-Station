"""Malformed output stays rejected; a retry uses evidence rather than a bad template."""
from copy import deepcopy
import json

import pytest

from pandora.visual_decision import CachedVisualDecisionAdapter, VisualDecisionError
from pandora.visual_evidence import VisualEvidenceLedger
from tests.test_strata_tools import FakeClient, MODEL, delta, request_schema
from tests.test_visual_decision import ACTION_SCHEMA, frame


@pytest.mark.parametrize('workflow', ['standard', 'compact'])
@pytest.mark.parametrize('location', ['prediction', 'rehearsal'])
def test_wrong_measure_result_retries_with_precise_intent_preserving_feedback(workflow, location):
    field = {'expected': 'A generic observable result.',
             'measure': {'expr': 'count(a!=b)', 'expected': True}}
    if location == 'rehearsal':
        field.update(question='Does this change the observation?', actions=[{'id': 'ACTION1'}], max_actions=1)
    draft = dict(actions=[{'id': 'ACTION1'}], notes='', reason='Inspect.', **{location: field})
    client = FakeClient(events=[delta(json.dumps(draft), finish='stop'), '[DONE]'])
    adapter = CachedVisualDecisionAdapter(client, MODEL, workflow=workflow)
    adapter.rehearsal_enabled = location == 'rehearsal'
    image = frame()
    ledger = VisualEvidenceLedger()
    ledger.start(image)
    before = deepcopy(ledger._rows)
    sampling = deepcopy(client.sampling)
    args = dict(action_schema=ACTION_SCHEMA, goal='Inspect.', evidence_ledger=ledger)
    with pytest.raises(VisualDecisionError) as error:
        adapter.decide(image, **args)
    detail = deepcopy(adapter.last_receipt['response_validation'])
    assert detail['pointer'] == f'/{location}/measure/expected'
    assert detail['operation'] == 'count' and detail['received_type'] == 'boolean'
    assert adapter.last_receipt['action_selected'] is False
    assert ledger._rows == before and len(client.requests) == 1
    # The stub model chooses a boolean query instead; the host never converts true to 1.
    field['measure']['expr'] = 'any(a!=b)'
    client.events = [delta(json.dumps(draft), finish='stop'), '[DONE]']
    result = adapter.decide(image, correction=str(error.value), **args)
    packet = json.JSONDecoder().raw_decode(client.requests[-1][1]['messages'][1]['content'][0]['text'])[0]
    focus = packet['correction_focus']
    assert focus['fields'][0]['pointer'] == f'/{location}/measure/expected'
    assert focus['fields'][0]['expected_type'] == 'integer'
    assert focus['fields'][0]['operation'] == 'count'
    assert f'/{location}/measure/expr and /{location}/measure/expected together' in focus['instruction']
    assert result[location]['measure'] == {'expr': 'any(a!=b)', 'expected': True}
    assert client.sampling == sampling and ledger._rows == before and len(client.requests) == 2


@pytest.mark.parametrize('expr', ['count(a==#123456)', 'count(#123456)'])
def test_bad_color_expression_retries_only_the_reported_field(expr):
    draft = dict(actions=[{'id': 'ACTION1'}], notes='', reason='Inspect.',
                 prediction=dict(expected='no match', measure=dict(expr=expr, expected=0)))
    client = FakeClient(events=[delta(json.dumps(draft), finish='stop'), '[DONE]'])
    adapter = CachedVisualDecisionAdapter(client, MODEL, workflow='compact')
    image = frame()
    ledger = VisualEvidenceLedger()
    ledger.start(image)
    before = deepcopy(ledger._rows)
    args = dict(action_schema=ACTION_SCHEMA, goal='Inspect.', evidence_ledger=ledger)
    with pytest.raises(VisualDecisionError) as failure:
        adapter.decide(image, **args)
    assert adapter.last_receipt['action_selected'] is False
    assert 'hexadecimal color literals must be quoted' in str(failure.value)
    draft['prediction']['measure']['expr'] = "count(a=='#123456')"
    client.events = [delta(json.dumps(draft), finish='stop'), '[DONE]']
    assert adapter.decide(image, correction=str(failure.value), **args)['prediction'] == draft['prediction']
    packet = json.loads(client.requests[-1][1]['messages'][1]['content'][0]['text'].split('\n', 1)[0])
    field = packet['correction_focus']['fields'][0]
    assert field['pointer'] == '/prediction/measure/expr' and field['validator'] == 'measure_expression'
    assert field['received_token'] == '#'
    assert field['syntax_issue'] == 'invalid_operand' and field['parser_message']
    assert not packet['rejected_response_applied'] and ledger._rows == before


@pytest.mark.parametrize('thinking', [False, True])
def test_duplicate_output_retry_reconstructs_without_copying_ambiguous_draft(thinking):
    raw = '{"actions":[{"id":"ACTION1"}],"notes":"","reason":"first","reason":"second"}'
    client = FakeClient(events=[delta(raw, finish='stop'), '[DONE]'], enable_thinking=thinking)
    adapter = CachedVisualDecisionAdapter(client, MODEL)
    observation = frame()
    ledger = VisualEvidenceLedger()
    ledger.start(observation)
    before = deepcopy(ledger._rows)
    sampling = deepcopy(client.sampling)
    with pytest.raises(VisualDecisionError) as error:
        adapter.decide(observation, action_schema=ACTION_SCHEMA, goal='Inspect.', evidence_ledger=ledger)
    receipt = deepcopy(adapter.last_receipt)
    assert receipt['response_text'] == raw and receipt['action_selected'] is False
    assert ledger._rows == before and len(client.requests) == 1
    valid = {'actions': [{'id': 'ACTION1'}], 'notes': '', 'reason': 'Inspect.'}
    client.events = [delta(json.dumps(valid), finish='stop'), '[DONE]']
    result = adapter.decide(observation, action_schema=ACTION_SCHEMA, goal='Inspect.',
                            evidence_ledger=ledger, correction=str(error.value))
    body = client.requests[-1][1]
    packet = json.loads(body['messages'][1]['content'][0]['text'].split('\n', 1)[0])
    assert result['actions'] == valid['actions']
    assert 'rejected_response' not in packet
    assert packet['rejected_response_applied'] is False
    assert 'fresh response object' in packet['correction_focus']['instruction']
    assert packet['correction_focus']['fields'][0]['pointer'] == '/reason'
    assert receipt['response_validation']['duplicate_key'] == 'reason'
    assert 'Input packets are context, not response templates.' in body['messages'][0]['content']
    assert request_schema(body)['anyOf']  # Original typed decision union is still submitted.
    assert client.enable_thinking is thinking and client.sampling == sampling
    assert ledger._rows == before  # Adapter selects; it never executes or commits.


def test_changed_observation_does_not_reuse_parse_failure_focus():
    raw = '{"actions":[],"notes":"","reason":"first","reason":null}'
    client = FakeClient(events=[delta(raw, finish='stop'), '[DONE]'])
    adapter = CachedVisualDecisionAdapter(client, MODEL)
    with pytest.raises(VisualDecisionError) as error:
        adapter.decide(frame(), action_schema=ACTION_SCHEMA, goal='Inspect.')
    client.events = [delta('{"actions":[{"id":"ACTION1"}],"notes":"","reason":"Inspect."}', finish='stop'), '[DONE]']
    adapter.decide(frame((1, 2, 3, 255)), action_schema=ACTION_SCHEMA, goal='Inspect.', correction=str(error.value))
    text = client.requests[-1][1]['messages'][1]['content'][0]['text']
    assert 'correction_focus' not in text and 'rejected_response' not in text


@pytest.mark.parametrize('options', [{}, {'next_reasoning': 'auto', 'memory_commit': 'atomic'}])
def test_empty_provider_decision_reselects_without_replaying_rejected_claims(options, monkeypatch):
    # Compact renders a reference instead of serializing the validation schema.
    # Compare the effective schemas across preflight and transmission, on
    # both the first decision and the retry.
    from pandora import strata_tools
    schemas = []
    present = strata_tools._schema_prompt_messages
    def capture(messages, schema, **kwargs):
        schemas.append(deepcopy(schema))
        return present(messages, schema, **kwargs)
    monkeypatch.setattr(strata_tools, '_schema_prompt_messages', capture)
    raw = json.dumps(dict(actions=[], notes='UNCOMMITTED', reason='REJECTED-RATIONALE', **options))
    client = FakeClient(events=[delta(raw, finish='stop'), '[DONE]'])
    adapter = CachedVisualDecisionAdapter(client, MODEL, workflow='compact')
    observation = frame()
    ledger = VisualEvidenceLedger()
    ledger.start(observation)
    args = dict(action_schema=ACTION_SCHEMA, goal='Inspect.', evidence_ledger=ledger)
    with pytest.raises(VisualDecisionError) as error:
        adapter.decide(observation, **args)
    assert adapter.last_receipt['response_text'] == raw and len(client.requests) == 1
    first_count = len(schemas)
    before = deepcopy(ledger._rows)
    retry = dict(actions=[], notes='Read evidence.', reason='Check source.',
                 recall=dict(kind='frames', ids=['f1'], offset=0, limit=1))
    client.events = [delta(json.dumps(retry), finish='stop'), '[DONE]']
    result = adapter.decide(observation, correction=str(error.value), **args)
    assert result['actions'] == [] and result['recall'] == retry['recall']
    body = client.requests[-1][1]
    packet = json.loads(body['messages'][1]['content'][0]['text'].split('\n', 1)[0])
    assert 'rejected_response' not in packet and packet['rejected_response_applied'] is False
    assert 'UNCOMMITTED' not in str(body) and 'REJECTED-RATIONALE' not in str(body)
    assert packet['correction_focus']['fields'] == [{'pointer': '/actions', 'validator': 'minItems'}]
    assert packet['previous_output_error'] == 'No operation selected. Nothing was applied.'
    assert 0 < first_count < len(schemas)
    assert all(schema == schemas[0] for schema in schemas)
    assert schemas[0]['$defs']['actions']['minItems'] == 1
    assert body['messages'][0]['content'] == client.requests[0][1]['messages'][0]['content']
    assert ledger._rows == before and len(client.requests) == 2


def test_nested_extra_fields_require_fresh_shape_without_changing_action_checks():
    invalid = {'actions': [{'id': 'ACTION1', 'kind': 'frames', 'ids': []}],
               'notes': '', 'reason': 'Inspect.'}
    client = FakeClient(events=[delta(json.dumps(invalid), finish='stop'), '[DONE]'], enable_thinking=False)
    adapter = CachedVisualDecisionAdapter(client, MODEL)
    with pytest.raises(VisualDecisionError) as error:
        adapter.decide(frame(), action_schema=ACTION_SCHEMA, goal='Inspect.')
    assert adapter.last_receipt['action_selected'] is False
    client.events = [delta('{"actions":[{"id":"ACTION1"}],"notes":"","reason":"Inspect."}', finish='stop'), '[DONE]']
    adapter.decide(frame(), action_schema=ACTION_SCHEMA, goal='Inspect.', correction=str(error.value))
    packet = json.loads(client.requests[-1][1]['messages'][1]['content'][0]['text'].split('\n', 1)[0])
    assert 'rejected_response' not in packet
    focus = packet['correction_focus']
    assert 'fresh response object' in focus['instruction']
    fields = [r for r in focus['fields'] if r['validator'] == 'additionalProperties']
    assert fields and fields[0]['pointer'] == '/actions/0'
    assert 'id' in fields[0]['allowed_fields'] and 'kind' in fields[0]['extra_fields']
    assert len(client.requests) == 2  # No hidden context-free action rewrite.


@pytest.mark.parametrize('workflow', ['standard', 'compact'])
def test_incomplete_revision_retry_keeps_row_guidance_without_replaying_draft(workflow):
    invalid = dict(actions=[{'id': 'ACTION1'}], notes='UNCOMMITTED', reason='REJECTED-RATIONALE',
                   belief_updates=[{'id': 'b1', 'confidence': .6}])
    client = FakeClient(events=[delta(json.dumps(invalid), finish='stop'), '[DONE]'])
    ledger = VisualEvidenceLedger()
    ledger.start(frame())
    ledger.begin_decision('', belief_updates=[{'claim': 'Earlier record.', 'status': 'hypothesis'}])
    before = deepcopy(ledger._rows)
    adapter = CachedVisualDecisionAdapter(client, MODEL, workflow=workflow)
    args = dict(action_schema=ACTION_SCHEMA, goal='Inspect.', evidence_ledger=ledger)
    with pytest.raises(VisualDecisionError) as error:
        adapter.decide(frame(), **args)
    assert len(client.requests) == 1 and not adapter.last_receipt['action_selected']
    client.events = [delta('{"actions":[{"id":"ACTION1"}],"notes":"","reason":"Observe."}', finish='stop'), '[DONE]']
    adapter.decide(frame(), correction=str(error.value), **args)
    text = client.requests[-1][1]['messages'][1]['content'][0]['text']
    packet = json.JSONDecoder().raw_decode(text)[0]
    focus = packet['correction_focus']
    assert 'fresh response object' in focus['instruction'] and 'claim and status' in focus['instruction']
    assert focus['fields'] == [{'pointer': '/belief_updates/0', 'validator': 'required',
                                'missing_fields': ['claim', 'status']}]
    assert 'rejected_response' not in packet and 'UNCOMMITTED' not in text and 'REJECTED-RATIONALE' not in text
    assert ledger._rows == before
