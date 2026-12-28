from copy import deepcopy
import json
from types import SimpleNamespace

import pytest

from pandora.visual_recovery import RepeatedInvalidResponse, is_empty_decision_rejection, recovery_state


def receipt():
    return {'response_text': '{"next_reasoning":"auto","next_reasoning":null}',
            'response_validation': {'category': 'invalid_json', 'message': 'Duplicate JSON fields.'},
            'metrics': {'agent_provider_finish_reason': 'stop'}}


def empty_receipt(i, *, host=False):
    issue = dict(validator='minItems', path=['actions'], constraint=1)
    validation = (dict(category='missing_operation', path=['actions']) if host else
                  dict(issue, category='schema_violation', errors=[issue], more_errors=False))
    value = dict(actions=[], notes=f'Note {i}', reason=f'Reason {i}')
    return dict(response_text=json.dumps(value), response_validation=validation,
                metrics={'agent_provider_finish_reason': 'stop'})


@pytest.mark.parametrize('host', [False, True])
def test_equivalent_empty_decisions_pause_without_claiming_identical_output(host):
    guard = RepeatedInvalidResponse()
    hashes = set()
    for i in range(1, 4):
        current = empty_receipt(i, host=host)
        if i == 2:
            current['response_text'] = json.dumps(dict(json.loads(current['response_text']),
                belief_updates=[], recall=None, prediction=None, outcome_review=None,
                next_reasoning='auto', memory_commit='atomic'))
        original = deepcopy(current)
        diagnostic = guard.observe(current, 'No operation.', before='state', after='state')
        assert current == original
        assert diagnostic['consecutive_identical'] == 1
        assert diagnostic['consecutive_equivalent'] == i
        assert guard.should_pause is (i == 3)
        assert 'Note' not in str(diagnostic) and 'Reason' not in str(diagnostic)
        hashes.add(diagnostic['response_sha256'])
    assert len(hashes) == 3
    guard.reset()
    assert not guard.should_pause
    assert guard.observe(current, 'No operation.', before='state', after='state')['consecutive_equivalent'] == 1


@pytest.mark.parametrize('patch', [
    {'actions': [{'id': 'one'}]}, {'actions': None}, {'actions': {}}, {'notes': 4}, {'reason': None},
    {'unknown': None}, {'preview': [{'id': 'one'}]}, {'recall': {'kind': 'beliefs'}},
    {'belief_updates': [{}]}, {'outcome_review': {}}, {'next_reasoning': 'deep'}, {'prediction': {}},
])
def test_invalid_types_and_other_operations_never_merge_with_empty_responses(patch):
    for host in (False, True):
        current = empty_receipt(1, host=host)
        raw = json.dumps(dict(json.loads(current['response_text']), **patch))
        assert not is_empty_decision_rejection(raw, current['response_validation'])


@pytest.mark.parametrize('change', ['state', 'during_step', 'error', 'category', 'truncated', 'another_error',
                                    'syntax', 'duplicate_key', 'trailing_comma', 'incomplete', 'other_path'])
def test_equivalent_rejections_need_same_unchanged_state_and_single_complete_failure(change):
    guard = RepeatedInvalidResponse()
    for i in (1, 2):
        guard.observe(empty_receipt(i), 'No operation.', before='state', after='state')
    current = empty_receipt(3)
    validation = current['response_validation']
    before = after = 'state'
    error = 'No operation.'
    if change == 'state':
        before = after = 'other'
    elif change == 'during_step':
        after = 'other'
    elif change == 'error':
        error = 'Other error.'
    elif change == 'category':
        current = empty_receipt(3, host=True)
    elif change == 'truncated':
        validation['more_errors'] = True
    elif change == 'another_error':
        validation['errors'].append(dict(path=['notes'], validator='maxLength'))
    elif change == 'syntax':
        current['response_text'] = current['response_text'][:-1]
    elif change == 'duplicate_key':
        current['response_text'] = '{"actions":[{}],' + current['response_text'][1:]
    elif change == 'trailing_comma':
        current['response_text'] = current['response_text'][:-1] + ',}'
    elif change == 'incomplete':
        current['metrics']['agent_provider_finish_reason'] = 'cancelled'
    elif change == 'other_path':
        validation['path'] = ['belief_updates']
    guard.observe(current, error, before=before, after=after)
    assert not guard.should_pause
    assert guard.observe(empty_receipt(4), 'No operation.', before='state', after='state')['consecutive_equivalent'] == 1


def test_only_third_identical_completed_rejection_on_unchanged_state_pauses():
    guard = RepeatedInvalidResponse()
    for count in range(1, 4):
        diagnostic = guard.observe(receipt(), 'Duplicate fields.', before='state', after='state')
        assert diagnostic['consecutive_identical'] == count
        assert guard.should_pause is (count == 3)
    assert set(diagnostic) == {'consecutive_identical', 'threshold', 'response_sha256', 'validation_sha256'}
    assert all(len(diagnostic[key]) == 64 for key in ('response_sha256', 'validation_sha256'))
    guard.reset()
    assert not guard.should_pause
    assert guard.observe(receipt(), 'Duplicate fields.', before='state', after='state')['consecutive_identical'] == 1


@pytest.mark.parametrize('change', ['response', 'validation', 'error', 'state', 'during_step',
                                   'missing_response', 'missing_validation', 'missing_finish',
                                   'incomplete', 'empty_response', 'unsupported_state'])
def test_changed_or_unproven_rejection_breaks_identical_streak(change):
    guard = RepeatedInvalidResponse()
    for _ in range(2):
        guard.observe(receipt(), 'Duplicate fields.', before='state', after='state')
    current, error, before, after = receipt(), 'Duplicate fields.', 'state', 'state'
    if change == 'response':
        current['response_text'] += ' '
    elif change == 'validation':
        current['response_validation']['message'] = 'Different validation error.'
    elif change == 'error':
        error = 'Different failure.'
    elif change == 'state':
        before = after = 'new-state'
    elif change == 'during_step':
        after = 'new-state'
    elif change == 'missing_response':
        del current['response_text']
    elif change == 'missing_validation':
        del current['response_validation']
    elif change == 'missing_finish':
        current['metrics'] = {}
    elif change == 'incomplete':
        current['metrics']['agent_provider_finish_reason'] = 'length'
    elif change == 'empty_response':
        current['response_text'] = ' \n'
    elif change == 'unsupported_state':
        before = after = None
    guard.observe(current, error, before=before, after=after)
    assert not guard.should_pause
    assert guard.observe(receipt(), 'Duplicate fields.', before='state', after='state')['consecutive_identical'] == 1


@pytest.mark.parametrize('change', ['pixels', 'sequence', 'epoch', 'schema', 'notes', 'actions'])
def test_recovery_state_includes_observation_controls_and_session_progress(change):
    session = SimpleNamespace(state={'observation': {'frame_png': b'original'}, 'sequence': 0,
                                     'observation_epoch': 1, 'action_schema': {'required': ['id']}},
                              notes='saved notes', total_actions=0, moves=0, resets=0)
    same = deepcopy(session)
    assert recovery_state(session) == recovery_state(same)
    if change == 'pixels':
        same.state['observation']['frame_png'] = b'changed'
    elif change == 'sequence':
        same.state['sequence'] = 1
    elif change == 'epoch':
        same.state['observation_epoch'] = 2
    elif change == 'schema':
        same.state['action_schema']['required'].append('x')
    elif change == 'notes':
        same.notes = 'different notes'
    elif change == 'actions':
        same.total_actions = 1
    assert recovery_state(session) != recovery_state(same)
