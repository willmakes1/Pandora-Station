from copy import deepcopy
from types import SimpleNamespace

import pytest

from pandora.visual_recovery import RepeatedInvalidResponse, recovery_state


def receipt():
    return {'response_text': '{"next_reasoning":"auto","next_reasoning":null}',
            'response_validation': {'category': 'invalid_json', 'message': 'Duplicate JSON fields.'},
            'metrics': {'agent_provider_finish_reason': 'stop'}}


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
