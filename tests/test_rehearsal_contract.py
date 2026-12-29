"""Rehearsal authority and public pixel checks with fabricated panels only."""
from copy import deepcopy
import io

from jsonschema import Draft202012Validator
from PIL import Image
import pytest

from pandora.rehearsal_contract import (
    compare_rehearsal_measure, make_controller_effort_policy,
    rehearsal_schema, validate_rehearsal, with_rehearsal_schema)
from pandora.visual_response_schema import evidence_response_schema, with_controller_delegation


SCHEMA = {'type': 'object', 'properties': {
    'operation': {'enum': ['inspect', 'select']},
    'index': {'type': 'integer', 'minimum': 0, 'maximum': 2}},
    'required': ['operation', 'index'], 'additionalProperties': False}
PLAN = {'goal': 'Inspect the selected panel.', 'allowed_operations': ['inspect'],
        'expected_outcome': 'The selected panel remains visible.',
        'return_when': ['The panel changes.', 'The controls differ.'], 'max_steps': 2}
ASSIGNMENT = {'question': 'Does selecting a panel change the display?',
              'actions': [{'operation': 'select', 'index': 1}],
              'expected': 'The displayed pixels change.', 'max_actions': 3}


def frame(color='black', size=(4, 4)):
    buffer = io.BytesIO()
    Image.new('RGB', size, color).save(buffer, format='PNG')
    return {'frame_png': buffer.getvalue(), 'width': size[0], 'height': size[1]}


def test_assignment_preserves_exact_actions_and_existing_controller_authority():
    assignment = dict(ASSIGNMENT, controller=PLAN,
                      measure={'expr': 'any(a!=b)', 'expected': True, 'each': True})
    original = deepcopy(assignment)
    result = validate_rehearsal(assignment, SCHEMA)
    assert result == original
    result['actions'][0]['index'] = 0
    assert assignment == original
    assert Draft202012Validator(rehearsal_schema(SCHEMA)).is_valid(assignment)


@pytest.mark.parametrize('change', [
    {'actions': []}, {'actions': [{'operation': 'unknown', 'index': 1}]},
    {'actions': [{'operation': 'select', 'index': 3}]},
    {'actions': [{'operation': 'select'}]},
    {'actions': [ASSIGNMENT['actions'][0]] * 4},
    {'question': ' '}, {'expected': ''}, {'max_actions': True}, {'max_actions': 0},
    {'max_actions': 65}, {'max_actions': 1.0}, {'max_actions': 1.5}, {'max_seconds': 2},
    {'controller': dict(PLAN, max_steps=5)},
    {'controller': dict(PLAN, allowed_operations=['unknown'])},
    {'measure': {'expr': 'count(a!=b)', 'expected': True}},
    {'measure': {'expr': 'count(hidden)', 'expected': 0}},
    {'measure': {'expr': 'count(a!=b)', 'expected': 0, 'ids': ['f1']}},
])
def test_assignment_rejects_unbounded_or_invalid_work(change):
    with pytest.raises(ValueError):
        validate_rehearsal(dict(ASSIGNMENT, **change), SCHEMA)


def test_sequence_only_rehearsal_supports_schemas_without_a_controller_discriminator():
    schema = {'type': 'object', 'properties': {'x': {'type': 'integer'}},
              'required': ['x'], 'additionalProperties': False}
    assignment = dict(ASSIGNMENT, actions=[{'x': 1}])
    assert validate_rehearsal(assignment, schema) == assignment
    assert 'controller' not in rehearsal_schema(schema)['properties']
    with pytest.raises(ValueError):
        validate_rehearsal(dict(assignment, controller=PLAN), schema)


def test_nonfinite_values_never_enter_a_branch_even_with_permissive_action_schema():
    assignment = dict(ASSIGNMENT, actions=[{'value': float('nan')}])
    with pytest.raises(ValueError, match='finite JSON'):
        validate_rehearsal(assignment, {'type': 'object'})


def test_schema_exposes_rehearsal_only_on_normal_action_turns_and_preserves_references():
    base = evidence_response_schema(SCHEMA, {'belief_ids': [], 'reviewable_decision_ids': []}, ['auto', 'deep'])
    base = with_controller_delegation(base, SCHEMA)
    original = deepcopy(base)
    check = Draft202012Validator(with_rehearsal_schema(base, SCHEMA))
    response = {'actions': [{'operation': 'inspect', 'index': 0}], 'notes': '', 'reason': '',
                'rehearsal': ASSIGNMENT, 'controller': PLAN}
    assert check.is_valid(response)
    assert not Draft202012Validator(base).is_valid(response)
    assert base == original
    for optional in ({}, {'next_reasoning': 'deep'}, {'preview': ASSIGNMENT['actions']},
                     {'belief_updates': [{'claim': 'A possibility.', 'status': 'hypothesis'}]}):
        assert not check.is_valid(dict(response, actions=[], **optional))
    assert not check.is_valid(dict(response, belief_updates=[
        {'id': 'b999', 'claim': 'Unknown saved claim.', 'status': 'supported'}]))


def test_flat_schema_has_optional_rehearsal_without_mutating_original():
    base = {'type': 'object', 'properties': {
        'actions': {'type': 'array', 'items': SCHEMA, 'minItems': 1},
        'notes': {'type': 'string'}, 'reason': {'type': 'string'}},
        'required': ['actions', 'notes', 'reason'], 'additionalProperties': False}
    original = deepcopy(base)
    response = {'actions': ASSIGNMENT['actions'], 'notes': '', 'reason': '', 'rehearsal': ASSIGNMENT}
    assert Draft202012Validator(with_rehearsal_schema(base, SCHEMA)).is_valid(response)
    assert base == original
    base['properties']['actions']['minItems'] = 0
    assert with_rehearsal_schema(base, SCHEMA) == base


@pytest.mark.parametrize(('expected', 'verdict'), [(True, 'matched'), (False, 'mismatched')])
def test_mechanical_comparison_reuses_public_measurements(expected, verdict):
    test = {'expr': 'any(a!=b)', 'expected': expected}
    assert compare_rehearsal_measure(test, frame(), frame('white')) == {
        'result': verdict, 'observed': True, 'scope': 'branch_pixels'}


def test_missing_measure_and_incompatible_frames_remain_inconclusive():
    assert compare_rehearsal_measure(None, frame(), frame()) == {
        'result': 'inconclusive', 'reason': 'no_measure', 'scope': 'branch_pixels'}
    assert compare_rehearsal_measure({'expr': 'any(a!=b)', 'expected': True},
                                     frame(), frame(size=(3, 3))) == {
        'result': 'inconclusive', 'reason': 'different_frame_sizes', 'scope': 'branch_pixels'}


def test_measurement_rejects_private_state_and_bad_expected_types():
    with pytest.raises(ValueError):
        compare_rehearsal_measure({'expr': 'count(a!=b)', 'expected': 0},
                                  dict(frame(), private_state='hidden'), frame())
    with pytest.raises(ValueError):
        compare_rehearsal_measure({'expr': 'count(a!=b)', 'expected': False}, frame(), frame())


def effort_policy(*, mode='auto', level='high'):
    from types import SimpleNamespace
    return make_controller_effort_policy(SimpleNamespace(
        model_id='qwen4-35b-a3b-q4', effort_mode=mode, effort_level=level))


def test_controller_effort_is_an_explicit_scoped_choice_with_exact_policy_authority():
    policy = effort_policy()
    assignment = dict(ASSIGNMENT, controller=PLAN, controller_effort='low')
    original = deepcopy((assignment, policy))
    assert validate_rehearsal(assignment, SCHEMA, controller_effort_policy=policy) == assignment
    check = Draft202012Validator(rehearsal_schema(SCHEMA, controller_effort_policy=policy))
    assert check.is_valid(assignment) and check.is_valid(ASSIGNMENT)
    assert not check.is_valid(dict(ASSIGNMENT, controller_effort='low'))
    for requested in ('xhigh', 'on', 'unknown', None, True):
        candidate = dict(assignment, controller_effort=requested)
        assert not check.is_valid(candidate)
        with pytest.raises(ValueError):
            validate_rehearsal(candidate, SCHEMA, controller_effort_policy=policy)
    assert (assignment, policy) == original


@pytest.mark.parametrize('policy', [None, {'mode': 'user', 'level': 'high'}, {'mode': 'auto', 'level': 'off'}])
def test_missing_user_or_off_policy_cannot_authorize_a_model_effort_increase(policy):
    policy = effort_policy(**policy) if policy else None
    with pytest.raises(ValueError):
        validate_rehearsal(dict(ASSIGNMENT, controller=PLAN, controller_effort='low'), SCHEMA,
                           controller_effort_policy=policy)


def test_effort_menu_cannot_broaden_the_host_policy():
    policy = effort_policy(level='low')
    policy['allowed_requests'].append('xhigh')
    with pytest.raises(ValueError, match='menu differs'):
        rehearsal_schema(SCHEMA, controller_effort_policy=policy)


def test_required_assignment_changes_only_main_action_branches():
    base = evidence_response_schema(SCHEMA, {'belief_ids': [], 'reviewable_decision_ids': []}, ['auto', 'deep'])
    original = deepcopy(base)
    schema = with_rehearsal_schema(base, SCHEMA, require_assignment=True)
    check = Draft202012Validator(schema)
    reply = {'actions': ASSIGNMENT['actions'], 'notes': '', 'reason': ''}
    assert not check.is_valid(reply)
    assert check.is_valid(dict(reply, rehearsal=ASSIGNMENT))
    assert check.is_valid(dict(reply, actions=[], next_reasoning='deep'))
    assert check.is_valid(dict(reply, actions=[], preview=ASSIGNMENT['actions']))
    assert base == original
