"""FCM prompt contracts and the real transport gate, without models or tools."""
from copy import deepcopy
import json
from threading import Event

import pytest

from pandora.conversation import LocalServiceError
from pandora.controller_delegation import CONTROLLER_GUIDANCE
from pandora.strata_tools import _schema_prompt_messages
from pandora.visual_response_schema import evidence_response_schema, with_controller_delegation
from pandora.visual_workflow import _built_in_prompt
from test_strata_tools import FakeClient, MODEL, PNG


def request(*, fixed=False, native=False, beliefs=('b2', 'b7'), reviews=('d4',)):
    action = {'type': 'object', 'properties': {'id': {
        'type': 'string', 'enum': ['inspect_sample', 'advance_sample']}},
        'required': ['id'], 'additionalProperties': False}
    choices = ('user-setting', 'deep') if fixed else ('auto', 'deep', 'routine')
    schema = with_controller_delegation(evidence_response_schema(action,
        {'belief_ids': beliefs, 'reviewable_decision_ids': reviews}, choices), action)
    text = json.dumps({'action_schema': action,
        'response_shape': {'controller': CONTROLLER_GUIDANCE}}) + '\nObserved data.'
    content = ([{'type': 'text', 'text': text}, {'type': 'image_url',
        'image_url': {'url': 'data:image/png;base64,' + PNG}}] if native else text)
    return [{'role': 'system', 'content': _built_in_prompt(fixed, True, True)},
            {'role': 'user', 'content': content}], schema


def response():
    return {'actions': [{'id': 'inspect_sample'}], 'notes': '', 'reason': 'Observe.',
        'controller': {'goal': 'Inspect the sample.', 'allowed_operations': ['inspect_sample'],
            'expected_outcome': 'The sample is visible.',
            'return_when': ['The sample is visible.', 'The operation cannot finish.'], 'max_steps': 4}}


@pytest.mark.parametrize('fixed', [False, True])
@pytest.mark.parametrize('native', [False, True])
def test_canonical_fcm_contract_is_compact_and_preserves_input(fixed, native):
    rows, schema = request(fixed=fixed, native=native)
    before = deepcopy((rows, schema))
    metrics = {}
    result = _schema_prompt_messages(rows, schema, metrics=metrics)
    guide = result[0]['content']
    assert 'JSON Schema:\n' not in guide
    assert guide.count('Return one JSON object') == 1
    for field in ('controller', 'goal', 'allowed_operations', 'expected_outcome',
                  'return_when', 'max_steps'):
        assert field in guide
    assert '1..4' in guide
    assert 'BeliefID = "b2"|"b7"' in guide and 'DecisionID = "d4"' in guide
    assert ('"routine"' in guide) is not fixed
    assert len(guide) < 5000 and metrics['agent_schema_characters_saved'] > 5000
    assert result[1:] == rows[1:]
    assert (rows, schema) == before


@pytest.mark.parametrize('beliefs', [(), ('b2',)])
def test_initial_fcm_guide_separates_new_and_existing_belief_identifiers(beliefs):
    from pandora.visual_workflow import NEW_BELIEF_ROW, REVISED_BELIEF_ROW

    rows, schema = request(beliefs=beliefs, reviews=())
    guide = _schema_prompt_messages(rows, schema)[0]['content']
    assert 'JSON Schema:\n' not in guide
    assert 'New: host assigns id; omit id.' in guide
    assert 'Revise: existing id, no alias.' in guide
    assert NEW_BELIEF_ROW in guide
    assert 'id' not in json.loads(NEW_BELIEF_ROW)
    assert '"alias":"name" for "depends_on":["@name"] in this reply' in guide
    assert (REVISED_BELIEF_ROW in guide) is bool(beliefs)
    if beliefs:
        assert 'Copy the exact existing ID from BeliefID' in guide
        assert 'never allocate or increment bN' in guide
    else:
        assert 'BeliefID' not in guide
        assert 'id?:' not in next(line for line in guide.splitlines() if line.startswith('belief_updates:'))


@pytest.mark.parametrize('native', [False, True])
def test_fcm_observer_and_handoff_context_stays_out_of_cached_guide(native):
    rows, schema = request(native=native)
    original_guide = _schema_prompt_messages(rows, schema)[0]['content']
    rows.extend([
        {'role': 'user', 'content': 'Observer report (model observations; check against the attached original images):\n'
            'Public sample marker is visible.'},
        {'role': 'assistant', 'content': 'Previous public observation: sample marker.'},
        {'role': 'user', 'content': 'Controller returned control: Need a new sample observation.\n'
            'Last controller note (unverified): Public marker changed.'},
    ])
    before = deepcopy((rows, schema))
    result = _schema_prompt_messages(rows, schema)
    assert result[0]['content'] == original_guide
    assert result[1:] == rows[1:]
    assert (rows, schema) == before
    assert 'sample marker' not in result[0]['content']


@pytest.mark.parametrize('role', ['system', 'developer', 'tool', 'unknown'])
def test_fcm_additional_instruction_or_unknown_role_uses_full_schema(role):
    rows, schema = request()
    rows.append({'role': role, 'content': 'Additional decision instructions.'})
    before = deepcopy((rows, schema))
    result = _schema_prompt_messages(rows, schema)
    assert 'JSON Schema:\n' in result[0]['content']
    assert result[1:] == rows[1:]
    assert (rows, schema) == before


@pytest.mark.parametrize('change', [
    'bounds', 'extra_field', 'required_field', 'operation_menu', 'branch_required',
    'missing_branch', 'preview_authority', 'unknown_constraint', 'custom_prompt',
])
def test_modified_fcm_contract_retains_full_schema_presentation(change):
    rows, schema = request()
    controller = schema['$defs']['controller']
    if change == 'bounds':
        controller['properties']['max_steps']['maximum'] = 3
    elif change == 'extra_field':
        controller['properties']['priority'] = {'type': 'integer'}
    elif change == 'required_field':
        controller['required'].remove('return_when')
    elif change == 'operation_menu':
        controller['properties']['allowed_operations']['items']['enum'].append('custom_operation')
    elif change == 'branch_required':
        schema['anyOf'][0]['required'].append('controller')
    elif change == 'missing_branch':
        schema['anyOf'][0]['properties'].pop('controller')
    elif change == 'preview_authority':
        schema['anyOf'][-1]['properties']['controller'] = {'$ref': '#/$defs/controller'}
    elif change == 'unknown_constraint':
        controller['allOf'] = [{'properties': {'max_steps': {'multipleOf': 2}}}]
    else:
        rows[0]['content'] += '\nCustom decision guidance.'
    before = deepcopy((rows, schema))
    result = _schema_prompt_messages(rows, schema)
    assert result[0]['content'].startswith(rows[0]['content'])
    assert 'JSON Schema:\n' in result[0]['content']
    assert result[1:] == rows[1:]
    assert (rows, schema) == before


def test_fcm_transport_accepts_exact_revision_and_same_response_alias_without_retuning():
    rows, schema = request(native=True)
    output = response()
    output['belief_updates'] = [
        {'id': 'b2', 'claim': 'The sample is visible.', 'status': 'hypothesis'},
        {'alias': 'sample', 'claim': 'The sample has a label.', 'status': 'hypothesis'},
        {'claim': 'The label can be inspected.', 'status': 'hypothesis', 'depends_on': ['@sample']},
    ]
    client = FakeClient(json.dumps(output), temperature=.67, top_p=.93, top_k=23)
    client.reasoning_effort = 'high'
    before = deepcopy((rows, schema, client.sampling, client.enable_thinking, client.reasoning_effort))
    received = ''.join(client.stream_structured_chat(MODEL, rows, Event(), response_schema=schema))
    assert json.loads(received) == output
    sent = client.requests[0][1]
    assert 'JSON Schema:\n' not in sent['messages'][0]['content']
    assert sent['messages'][1] == rows[1]
    assert (sent['temperature'], sent['top_p'], sent['top_k']) == (.67, .93, 23)
    assert sent['chat_template_kwargs']['enable_thinking'] is True
    assert (rows, schema, client.sampling, client.enable_thinking, client.reasoning_effort) == before


@pytest.mark.parametrize('invalid', [
    'invented_belief', 'revision_alias', 'operation', 'minimum', 'maximum',
    'missing_goal', 'empty_return', 'extra_field', 'preview_authority',
])
def test_fcm_transport_rejects_invalid_public_output_before_yielding(invalid):
    rows, schema = request()
    output = response()
    if invalid == 'invented_belief':
        output['belief_updates'] = [{'id': 'b999', 'claim': 'The sample is visible.', 'status': 'hypothesis'}]
    elif invalid == 'revision_alias':
        output['belief_updates'] = [{'id': 'b2', 'alias': 'sample',
            'claim': 'The sample is visible.', 'status': 'hypothesis'}]
    elif invalid == 'operation':
        output['controller']['allowed_operations'] = ['not_available']
    elif invalid in ('minimum', 'maximum'):
        output['controller']['max_steps'] = 0 if invalid == 'minimum' else 5
    elif invalid == 'missing_goal':
        output['controller'].pop('goal')
    elif invalid == 'empty_return':
        output['controller']['return_when'] = []
    elif invalid == 'extra_field':
        output['controller']['priority'] = 1
    else:
        output['preview'], output['actions'] = output['actions'], []
    client = FakeClient(json.dumps(output))
    emitted = []
    with pytest.raises(LocalServiceError):
        emitted.extend(client.stream_structured_chat(MODEL, rows, Event(), response_schema=schema))
    assert emitted == []
    assert 'JSON Schema:\n' not in client.requests[0][1]['messages'][0]['content']
