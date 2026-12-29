"""Compact rehearsal presentation keeps the complete effective validation gate."""
from copy import deepcopy
import json
from threading import Event

import pytest

from pandora.conversation import LocalServiceError
from pandora.rehearsal_contract import REHEARSAL_GUIDANCE, with_rehearsal_schema
from pandora.strata_tools import _schema_prompt_messages
from pandora.visual_response_schema import evidence_response_schema, with_controller_delegation
from pandora.visual_workflow import _built_in_prompt
from test_strata_tools import FakeClient, MODEL


def request(*, delegated=False, rehearsed=True, fixed=False, policy=None, required=False):
    action = {'type': 'object', 'properties': {'operation': {'enum': ['inspect', 'select']}},
              'required': ['operation'], 'additionalProperties': False}
    followup = ('user-setting', 'deep') if fixed else ('auto', 'deep', 'routine')
    schema = evidence_response_schema(action,
        {'belief_ids': ['b2'], 'reviewable_decision_ids': ['d3']}, followup)
    if delegated:
        schema = with_controller_delegation(schema, action)
    if rehearsed:
        schema = with_rehearsal_schema(schema, action, controller_effort_policy=policy,
                                      require_assignment=required)
    packet = {'action_schema': action}
    if policy is not None or required:
        packet['rehearsal'] = {'assignment_required': required}
        if policy is not None:
            packet['rehearsal']['controller_effort_policy'] = policy
    rows = [{'role': 'system', 'content': _built_in_prompt(fixed, True, True)},
            {'role': 'user', 'content': json.dumps(packet)}]
    return rows, schema


def response():
    return {'actions': [{'operation': 'inspect'}], 'notes': '', 'reason': 'Observe.',
            'rehearsal': {'question': 'Does selecting the panel change its pixels?',
                          'actions': [{'operation': 'select'}],
                          'expected': 'The panel pixels change.', 'max_actions': 2,
                          'measure': {'expr': 'any(a!=b)', 'expected': True}}}


@pytest.mark.parametrize('delegated', [False, True])
@pytest.mark.parametrize('fixed', [False, True])
def test_canonical_rehearsal_guide_is_compact_and_optional(delegated, fixed):
    rows, schema = request(delegated=delegated, fixed=fixed)
    before = deepcopy((rows, schema))
    metrics = {}
    result = _schema_prompt_messages(rows, schema, metrics=metrics)
    guide = result[0]['content']
    assert 'JSON Schema:\n' not in guide
    assert REHEARSAL_GUIDANCE in guide
    assert guide.count('Return one JSON object') == 1
    assert 'BeliefID = "b2"' in guide and 'DecisionID = "d3"' in guide
    assert ('"routine"' in guide) is not fixed
    assert len(guide) < 5600 and metrics['agent_schema_characters_saved'] > 5000
    assert result[1:] == rows[1:] and (rows, schema) == before
    disabled = _schema_prompt_messages(*request(delegated=delegated, rehearsed=False, fixed=fixed))
    assert REHEARSAL_GUIDANCE not in disabled[0]['content']


@pytest.mark.parametrize('change', [
    'bounds', 'extra_field', 'required_field', 'nested_action', 'measure', 'controller',
    'branch_required', 'missing_branch', 'preview_authority', 'memory_authority',
    'unknown_constraint', 'custom_prompt', 'new_action_menu_with_old_nested_actions',
])
def test_custom_rehearsal_extensions_never_bypass_full_schema_fallback(change):
    rows, schema = request(delegated=True)
    contract = schema['$defs']['rehearsal']
    if change == 'bounds':
        contract['properties']['max_actions']['maximum'] = 4
    elif change == 'extra_field':
        contract['properties']['priority'] = {'type': 'integer'}
    elif change == 'required_field':
        contract['required'].remove('question')
    elif change == 'nested_action':
        contract['properties']['actions']['items']['properties']['operation']['enum'] = ['inspect']
    elif change == 'measure':
        contract['properties']['measure']['properties']['expected'] = {'type': 'boolean'}
    elif change == 'controller':
        contract['properties']['controller']['properties']['max_steps']['maximum'] = 3
    elif change == 'branch_required':
        schema['anyOf'][0]['required'].append('rehearsal')
    elif change == 'missing_branch':
        schema['anyOf'][0]['properties'].pop('rehearsal')
    elif change == 'preview_authority':
        schema['anyOf'][-1]['properties']['rehearsal'] = {'$ref': '#/$defs/rehearsal'}
    elif change == 'memory_authority':
        schema['anyOf'][1]['properties']['rehearsal'] = {'$ref': '#/$defs/rehearsal'}
    elif change == 'unknown_constraint':
        contract['allOf'] = [{'properties': {'max_actions': {'multipleOf': 2}}}]
    elif change == 'new_action_menu_with_old_nested_actions':
        action = schema['$defs']['action_item']
        action['properties']['operation']['enum'].append('custom')
        rows[1]['content'] = json.dumps({'action_schema': action})
    else:
        rows[0]['content'] += '\nCustom assignment instructions.'
    before = deepcopy((rows, schema))
    result = _schema_prompt_messages(rows, schema)
    assert 'JSON Schema:\n' in result[0]['content']
    assert result[0]['content'].startswith(rows[0]['content'])
    assert result[1:] == rows[1:] and (rows, schema) == before


def test_rehearsal_prompt_transport_still_checks_exact_public_actions_and_references():
    rows, schema = request(delegated=True)
    output = response()
    client = FakeClient(json.dumps(output))
    received = ''.join(client.stream_structured_chat(MODEL, rows, Event(), response_schema=schema))
    assert json.loads(received) == output
    assert 'JSON Schema:\n' not in client.requests[0][1]['messages'][0]['content']
    variants = [
        dict(output, rehearsal=dict(output['rehearsal'], actions=[{'operation': 'unknown'}])),
        dict(output, rehearsal=dict(output['rehearsal'], max_actions=65)),
        dict(output, actions=[], preview=output['actions']),
        dict(output, belief_updates=[{'id': 'b999', 'claim': 'Unknown claim.', 'status': 'supported'}]),
    ]
    for invalid in variants:
        emitted = []
        client = FakeClient(json.dumps(invalid))
        with pytest.raises(LocalServiceError):
            emitted.extend(client.stream_structured_chat(MODEL, rows, Event(), response_schema=schema))
        assert emitted == []


@pytest.mark.parametrize('required', [False, True])
def test_policy_aware_rehearsal_schema_keeps_compact_exact_contract(required):
    from test_rehearsal_contract import effort_policy
    rows, schema = request(delegated=True, policy=effort_policy(), required=required)
    original = deepcopy((rows, schema))
    guide = _schema_prompt_messages(rows, schema)[0]['content']
    assert 'JSON Schema:\n' not in guide
    assert 'controller_effort_policy.allowed_requests' in guide
    assert ('Required rehearsal tests' in guide) is required
    assert ('Optional rehearsal tests' in guide) is not required
    assert (rows, schema) == original


@pytest.mark.parametrize('change', ['effort_enum', 'effort_requires_controller', 'required_assignment', 'policy_menu'])
def test_modified_effort_or_required_contract_uses_full_schema(change):
    from test_rehearsal_contract import effort_policy
    rows, schema = request(policy=effort_policy(), required=True)
    effort = schema['$defs']['rehearsal']['anyOf'][1]
    if change == 'effort_enum':
        effort['properties']['controller_effort']['enum'].append('xhigh')
    elif change == 'effort_requires_controller':
        effort['required'].remove('controller')
    elif change == 'required_assignment':
        schema['anyOf'][0]['required'].remove('rehearsal')
    else:
        packet = json.loads(rows[1]['content'])
        packet['rehearsal']['controller_effort_policy']['allowed_requests'].append('xhigh')
        rows[1]['content'] = json.dumps(packet)
    assert 'JSON Schema:\n' in _schema_prompt_messages(rows, schema)[0]['content']


@pytest.mark.parametrize('level', ['off', 'high'])
def test_omitted_user_effort_metadata_still_matches_exact_compact_contract(level):
    from test_rehearsal_contract import effort_policy
    rows, schema = request(policy=effort_policy(mode='user', level=level))
    packet = json.loads(rows[1]['content'])
    del packet['rehearsal']['controller_effort_policy']
    rows[1]['content'] = json.dumps(packet)
    guide = _schema_prompt_messages(rows, schema)[0]['content']
    assert 'JSON Schema:\n' not in guide
    assert 'controller_effort_policy.allowed_requests' not in guide
