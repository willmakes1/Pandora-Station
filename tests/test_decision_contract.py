"""Public synthetic contracts only. No models, game state or tools needed."""
from copy import deepcopy
import json
from threading import Event

import pytest

from pandora.conversation import LocalServiceError
from pandora.strata_tools import _schema_prompt_messages
from pandora.visual_response_schema import evidence_response_schema
from pandora.visual_workflow import _built_in_prompt
from test_strata_tools import FakeClient, MODEL


def request(beliefs=(), reviews=(), fixed=False):
    action = {'type': 'object', 'properties': {'id': {'const': 'inspect_sample'}},
              'required': ['id'], 'additionalProperties': False}
    choices = ('user-setting', 'deep') if fixed else ('auto', 'deep', 'routine')
    schema = evidence_response_schema(action, {'belief_ids': beliefs, 'reviewable_decision_ids': reviews}, choices)
    rows = [{'role': 'system', 'content': _built_in_prompt(fixed, True, True)},
            {'role': 'user', 'content': json.dumps({'action_schema': action}) + '\nObserved data.'}]
    return rows, schema


@pytest.mark.parametrize('fixed', [False, True])
def test_built_in_guide_keeps_every_operation_and_exact_user_menu(fixed):
    rows, schema = request(fixed=fixed)
    if fixed:
        rows[-1]['content'] = [{'type': 'text', 'text': rows[-1]['content']}]
    before = deepcopy((rows, schema))
    metrics = {}
    result = _schema_prompt_messages(rows, schema, metrics=metrics)
    text = result[0]['content']
    for piece in ('ordered array', 'preview', 'measure?', 'each?', 'operation:"replay"', 'next_reasoning:',
                  'belief_updates:', 'recall:', 'memory_commit:'):
        assert piece in text
    assert text.count('Return one JSON object') == 1
    assert '"alias":"name"' in text and '"depends_on":["@name"]' in text
    assert text.index('Optional fields') < text.index('Return one JSON object per the response contract.')
    assert 'outcome_review:' not in text and schema['$defs']['outcome_review'] == {'type': 'null'}
    assert len(text) < 3500
    assert ('"routine"' in text) != fixed
    assert 'BeliefID' not in text and 'DecisionID' not in text
    assert 'inspect_sample' not in text and result[1] == rows[1]
    assert metrics['agent_schema_characters_saved'] > 5000
    assert (rows, schema) == before


def test_archive_growth_changes_only_the_trailing_menus():
    def guide(ids, decisions):
        return _schema_prompt_messages(*request(ids, decisions))[0]['content']
    first = guide(['b2'], ['d4'])
    second = guide(['b2', 'b7'], ['d4', 'd9'])
    large = guide([f'b{i + 7}' for i in range(129)], ['d9'])
    assert 'outcome_review: {decision_id:DecisionID' in second
    assert 'depends_on?:[BeliefID|@name]' in second
    assert first.split('BeliefID =')[0] == second.split('BeliefID =')[0] == large.split('BeliefID =')[0]
    assert second.endswith('BeliefID = "b2"|"b7"\nDecisionID = "d4"|"d9"')
    assert 'BeliefID = str/^b[1-9][0-9]*$/' in large
    assert '"b1"' not in large and '"b7"' not in large


def test_compact_belief_shapes_show_disjoint_keys_and_review_eligibility():
    from jsonschema import Draft202012Validator
    rows, schema = request(['b1'], ['d2'])
    text = _schema_prompt_messages(rows, schema)[0]['content']
    assert 'Beliefs always need claim and status' in text
    assert 'support/counter: f/o/t/d IDs. Omit to retain, [] to clear.' in text
    assert 'New: host assigns id' in text and 'Revise: add id:BeliefID, no alias' in text
    assert 'only for an executed prediction' in text
    shape = next(line for line in text.splitlines() if line.startswith('belief_updates:'))
    assert 'claim:str' in shape and 'status:' in shape
    assert 'id?:' not in shape and 'alias?:' not in shape
    from pandora.visual_workflow import NEW_BELIEF_ROW, REVISED_BELIEF_ROW
    assert NEW_BELIEF_ROW in text and REVISED_BELIEF_ROW in text
    assert REVISED_BELIEF_ROW not in _schema_prompt_messages(*request())[0]['content']
    validator = Draft202012Validator(schema)
    validator.validate(dict(actions=[], notes='', reason='', belief_updates=[
        json.loads(NEW_BELIEF_ROW), json.loads(REVISED_BELIEF_ROW.replace('"bN"', '"b1"'))]))
    claim = dict(claim='The sample changed.', status='hypothesis')
    valid = dict(actions=[], notes='', reason='', belief_updates=[dict(claim, id='b1'), dict(claim, alias='new')])
    validator.validate(valid)
    for invalid in (dict(status='supported', id='b1'), dict(claim, id='b1', alias='updated'),
                    dict(claim, id='b2')):
        assert not validator.is_valid(dict(valid, belief_updates=[invalid]))
    assert not validator.is_valid(dict(valid, outcome_review={
        'decision_id': 'd3', 'outcome': 'uncertain', 'observed': 'The sample changed.'}))


@pytest.mark.parametrize('change', ['system', 'action_menu', 'field', 'branch'])
def test_edited_contract_uses_existing_full_schema_presentation(change):
    rows, schema = request()
    if change == 'system':
        rows[0]['content'] += 'Custom instructions.'
    elif change == 'action_menu':
        rows[1]['content'] = '{"action_schema":{}}'
    elif change == 'field':
        schema['$defs']['actions']['maxItems'] = 2
    else:
        schema['anyOf'].pop()
    result = _schema_prompt_messages(rows, schema)
    assert result[0]['content'].startswith(rows[0]['content'])
    assert 'JSON Schema:\n' in result[0]['content']


def test_prompt_guide_still_validates_every_element_before_yielding():
    rows, schema = request()
    output = dict(actions=[{'id': 'inspect_sample'}] * 12, notes='', reason='Observe.')
    client = FakeClient(json.dumps(output))
    assert json.loads(''.join(client.stream_structured_chat(MODEL, rows, Event(), response_schema=schema))) == output
    assert 'ordered array' in client.requests[0][1]['messages'][0]['content']
    for invalid in ({'actions': [*output['actions'], {'id': 'not_available'}]},
                    {'actions': []}, {'prediction': {'expected': 'change', 'depends_on': ['b999']}}):
        client = FakeClient(json.dumps(dict(output, **invalid)))
        emitted = []
        with pytest.raises(LocalServiceError):
            emitted.extend(client.stream_structured_chat(MODEL, rows, Event(), response_schema=schema))
        assert emitted == []


@pytest.mark.parametrize('presentation', ['compact', 'full_schema'])
@pytest.mark.parametrize('framing', ['duplicate', 'appended_field', 'tool_markup'])
def test_single_object_boundary_keeps_ambiguous_output_rejected(presentation, framing):
    from pandora.decision_contract import OBJECT_RESPONSE_FRAMING
    rows, schema = request()
    if presentation == 'full_schema':
        rows[0]['content'] += ' Custom source guidance.'
    valid = dict(actions=[{'id': 'inspect_sample'}], notes='', reason='Inspect the sample.')
    public = json.dumps(valid)
    raw = {
        'duplicate': public + '\n\n' + public,
        'appended_field': public + ',"belief_updates":[]}',
        'tool_markup': '<tool_call>\n<function=recall>\n</function>\n</tool_call>',
    }[framing]
    client = FakeClient(raw)
    emitted = []
    with pytest.raises(LocalServiceError):
        emitted.extend(client.stream_structured_chat(MODEL, rows, Event(), response_schema=schema))
    assert emitted == []
    prompt = client.requests[0][1]['messages'][0]['content']
    assert prompt.count(OBJECT_RESPONSE_FRAMING) == 1
    assert 'tools' not in client.requests[0][1]
    accepted = FakeClient(json.dumps(dict(valid, belief_updates=[])))
    result = ''.join(accepted.stream_structured_chat(MODEL, rows, Event(), response_schema=schema))
    assert json.loads(result) == dict(valid, belief_updates=[])


@pytest.mark.parametrize('available', [0, 2])
@pytest.mark.parametrize('with_actions', [False, True])
@pytest.mark.parametrize('delegated', [False, True])
def test_rehearsal_review_contract_is_compact_and_keeps_exact_references(available, with_actions, delegated):
    from pandora.rehearsal_contract import with_rehearsal_schema
    from pandora.rehearsal_findings import with_rehearsal_review_schema
    rows, schema = request()
    packet, _ = json.JSONDecoder().raw_decode(rows[1]['content'])
    action = packet['action_schema']
    packet['rehearsal'] = {
        'capacity': {'maximum': 2, 'active': 2 - available, 'available': available},
        'assignment_required': bool(available),
        'reports': [{'request_id': 'branch-new'}],
        'findings': [{'request_id': 'branch-retained'}],
    }
    rows[1]['content'] = json.dumps(packet)
    if delegated:
        from pandora.visual_response_schema import with_controller_delegation
        schema = with_controller_delegation(schema, action)
    schema = with_rehearsal_schema(schema, action, require_assignment=bool(available),
                                  max_assignments=available)
    schema = with_rehearsal_review_schema(schema, ['branch-new', 'branch-retained'])
    before = deepcopy((rows, schema))
    guide = _schema_prompt_messages(rows, schema)[0]['content']
    assert 'JSON Schema:\n' not in guide
    assert 'rehearsal_review:' in guide and 'unverified branch evidence' in guide
    assert 'RehearsalID = "branch-new"|"branch-retained"' in guide
    assert (rows, schema) == before
    response = dict(actions=[{'id': 'inspect_sample'}] if with_actions else [], notes='', reason='',
        rehearsal_review=[{'request_id': 'branch-retained', 'disposition': 'needs_confirmation',
                           'finding': 'The earlier sample differed; inspect the current sample.'}])
    if with_actions and available:
        response['rehearsal'] = {'question': 'Does the sample remain visible?',
            'actions': [{'id': 'inspect_sample'}], 'expected': 'The sample is visible.', 'max_actions': 1}
    client = FakeClient(json.dumps(response))
    assert json.loads(''.join(client.stream_structured_chat(MODEL, rows, Event(),
                                                          response_schema=schema))) == response
    invalid = deepcopy(response)
    invalid['rehearsal_review'][0]['request_id'] = 'unseen-branch'
    emitted = []
    with pytest.raises(LocalServiceError):
        emitted.extend(FakeClient(json.dumps(invalid)).stream_structured_chat(
            MODEL, rows, Event(), response_schema=schema))
    assert emitted == []
    changed = deepcopy(schema)
    changed['$defs']['rehearsal_review']['items']['properties']['finding']['maxLength'] = 12
    assert 'JSON Schema:\n' in _schema_prompt_messages(rows, changed)[0]['content']


def test_workspace_sequence_shares_only_builtin_receipt_bindings():
    from pandora.conversation_router import routing_messages
    from pandora.harness_templates import snapshot_scope
    from pandora.operation_routes import operation_schema
    from pandora.strata_tools import _single_contract, _workspace_transport
    from jsonschema import Draft202012Validator

    operation = 'action_sequence'
    params = operation_schema(operation)
    rows = routing_messages([{'role': 'user', 'content': 'Check the work.'}], ['mini_task'],
        selected='mini_task', operation=operation, tool_argument_format='json')
    rows = _single_contract(rows, params)
    schema = _workspace_transport({'type': 'object', 'properties': {'parameters': params,
        'action': {'type': 'string', 'enum': ['mini_task']}}}, operation)
    original = deepcopy(schema)
    with snapshot_scope({'entries': []}):
        sent = _schema_prompt_messages(rows, schema)
    view = json.loads(sent[0]['content'].split('JSON Schema:\n')[1])
    assert schema == original and len(json.dumps(view)) + 1000 < len(json.dumps(schema))
    for step, accepted in ((1, True), (0, False)):
        call = {'action': 'mini_task', 'parameters': {'operation': operation,
            'payload': {'mode': 'start', 'steps': [{'operation': 'list'}, {'operation': 'read',
                'bindings': {'path': {'step': step, 'pointer': '/result/path'}}}]}}}
        for rule in (view, schema):
            assert Draft202012Validator(rule).is_valid(call) is accepted
    with snapshot_scope({'entries': [{'kind': 'prompt'}]}):
        custom = _schema_prompt_messages(rows, schema)
    assert 'receipt_binding' not in custom[0]['content']
