"""Malformed output stays rejected; a retry uses evidence rather than a bad template."""
from copy import deepcopy
import json

import pytest

from pandora.visual_decision import CachedVisualDecisionAdapter, VisualDecisionError
from pandora.visual_evidence import VisualEvidenceLedger
from tests.test_strata_tools import FakeClient, MODEL, delta, request_schema
from tests.test_visual_decision import ACTION_SCHEMA, frame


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
