"""Rehearsal replay uses fabricated public observations, never games or models."""
from copy import deepcopy
import threading

import pytest

from pandora.rehearsal_environment import (
    ReplayMismatch, ReplayRehearsal, RehearsalCancelled, RehearsalError,
    get_rehearsal_capabilities, public_checkpoint, public_signature,
)


ACTION = {'id': 'MOVE'}
SCHEMA = {'type': 'object', 'properties': {'id': {'const': 'MOVE'}},
          'required': ['id'], 'additionalProperties': False}


def state(number, **extras):
    frame = {'frame_png': f'public-{number}'.encode(), 'width': 2, 'height': 3}
    return {'observation': frame, 'observation_frames': [dict(frame)],
            'action_schema': deepcopy(SCHEMA), 'game_id': 'fabricated-v1',
            'adapter_metadata': {'game_version': '1', 'seed': 7, 'source_sha256': 'fixture',
                                 'cached_human_baseline': 'never retain'},
            'terminal': False, 'arc_scoring': {'baseline': 'never retain'}, **extras}


class Environment:
    def __init__(self, states=None, *, after_step=None, failure=None):
        self.states = deepcopy(states if states is not None else [state(0), state(1), state(2), state(3)])
        self.after_step, self.failure = after_step, failure
        self.actions = []
        self.reset_count = self.close_count = 0

    def reset(self):
        self.reset_count += 1
        return deepcopy(self.states[0])

    def step(self, action, request_id):
        if self.failure is not None:
            raise self.failure
        self.actions.append((deepcopy(action), request_id))
        if self.after_step:
            self.after_step()
        return deepcopy(self.states[len(self.actions)])

    def close(self):
        self.close_count += 1


def rehearsal(environment, *, count=2, cancel=None, checkpoint=None, **kwargs):
    return ReplayRehearsal(lambda: environment, public_signature(state(0)),
                          [{'action': ACTION, 'signature': public_signature(state(n))}
                           for n in range(1, count + 1)],
                          state(count) if checkpoint is None else checkpoint,
                          cancel=cancel, **kwargs)


def test_public_checkpoint_excludes_evaluator_fields_and_copies_every_frame():
    source = state(0)
    source['observation_frames'].insert(0, {'frame_png': b'earlier', 'width': 4, 'height': 5})
    checkpoint = public_checkpoint(source)
    assert set(checkpoint) == {'observation', 'observation_frames', 'action_schema'}
    assert [row['frame_png'] for row in checkpoint['observation_frames']] == [b'earlier', b'public-0']
    checkpoint['action_schema']['properties']['id']['const'] = 'OTHER'
    checkpoint['observation_frames'][0]['width'] = 99
    assert source['action_schema'] == SCHEMA
    assert source['observation_frames'][0]['width'] == 4
    signature = public_signature(source)
    assert 'cached_human_baseline' not in repr(signature)
    assert 'arc_scoring' not in signature
    assert 'frame_png' not in repr(signature)
    assert signature['identity']['adapter_metadata']['seed'] == 7


def test_replays_all_accepted_actions_then_exposes_isolated_checkpoint():
    live = Environment()
    isolated = Environment()
    request = rehearsal(isolated, live_environment=live)
    with request as branch:
        assert branch.replayed_actions == 2
        assert [row[0] for row in isolated.actions] == [ACTION, ACTION]
        assert branch.reset() == state(2)
        assert isolated.reset_count == 1
        with pytest.raises(RehearsalError, match='once'):
            branch.reset()
        result = branch.step(ACTION, 'chosen-action')
        assert result == state(3)
        assert len(branch.receipts) == 1
        receipt = branch.receipts[0]
        assert receipt['scope'] == 'rehearsal'
        assert receipt['branch_id'] == branch.branch_id
        assert receipt['before'] == public_checkpoint(state(2))
        assert receipt['after'] == public_checkpoint(state(3))
        assert 'arc_scoring' not in repr(receipt)
        assert branch.step(ACTION, 'chosen-action') == state(3)
        assert len(isolated.actions) == 3 and len(branch.receipts) == 1
        with pytest.raises(ValueError, match='different action'):
            branch.step({'id': 'OTHER'}, 'chosen-action')
    request.close()
    assert isolated.close_count == 1
    assert live.reset_count == live.close_count == 0 and live.actions == []


@pytest.mark.parametrize('change', ['initial', 'intermediate', 'schema', 'frames', 'frame_order',
                                   'dimensions', 'game_version', 'seed', 'source_sha256', 'identity_removed'])
def test_any_prefix_mismatch_discards_branch_before_later_convergence(change):
    states = [state(n) for n in range(4)]
    expected = [state(n) for n in range(3)]
    if change == 'initial':
        states[0]['observation']['frame_png'] = b'wrong'
    elif change == 'intermediate':
        states[1]['observation']['frame_png'] = b'wrong'
    elif change == 'schema':
        states[1]['action_schema']['title'] = 'changed'
    elif change == 'frames':
        states[1]['observation_frames'].insert(0, {'frame_png': b'additional', 'width': 2, 'height': 3})
    elif change == 'frame_order':
        extra = {'frame_png': b'earlier', 'width': 2, 'height': 3}
        states[1]['observation_frames'].insert(0, extra)
        expected[1]['observation_frames'].append(extra)
    elif change == 'dimensions':
        states[1]['observation']['width'] = 5
    elif change == 'identity_removed':
        del states[1]['adapter_metadata']['seed']
    else:
        states[1]['adapter_metadata'][change] = 'changed'
    isolated = Environment(states)
    request = ReplayRehearsal(lambda: isolated, public_signature(expected[0]),
                             [{'action': ACTION, 'signature': public_signature(row)} for row in expected[1:]],
                             expected[-1])
    with pytest.raises(ReplayMismatch, match='diverged'):
        request.open()
    assert isolated.close_count == 1
    assert len(isolated.actions) == (0 if change == 'initial' else 1)
    assert request.branch is None


def test_requested_checkpoint_must_match_replayed_prefix():
    isolated = Environment()
    with pytest.raises(ReplayMismatch, match='requested checkpoint'):
        rehearsal(isolated, checkpoint=state(9)).open()
    assert isolated.close_count == 1


def test_sanitized_checkpoint_does_not_require_host_identity_metadata():
    isolated = Environment()
    with rehearsal(isolated, checkpoint=public_checkpoint(state(2))) as branch:
        assert branch.observe() == state(2)


def test_cancellation_before_open_never_creates_an_environment():
    cancel = threading.Event()
    cancel.set()
    request = ReplayRehearsal(lambda: pytest.fail('must not create'), public_signature(state(0)), [],
                             state(0), cancel=cancel)
    with pytest.raises(RehearsalCancelled):
        request.open()


def test_cancellation_during_replay_closes_owned_branch_and_stops_prefix():
    cancel = threading.Event()
    isolated = Environment(after_step=cancel.set)
    with pytest.raises(RehearsalCancelled):
        rehearsal(isolated, cancel=cancel).open()
    assert len(isolated.actions) == 1 and isolated.close_count == 1


def test_factory_cannot_return_or_close_live_environment():
    live = Environment()
    with pytest.raises(RehearsalError, match='live environment'):
        rehearsal(live, live_environment=live).open()
    assert live.reset_count == live.close_count == 0 and live.actions == []


def test_uncertain_replay_failure_closes_without_retry():
    isolated = Environment(failure=RuntimeError('unknown transport outcome'))
    with pytest.raises(RuntimeError, match='unknown transport outcome'):
        rehearsal(isolated).open()
    assert isolated.close_count == 1 and isolated.actions == []


def test_cancellation_after_accepted_branch_action_preserves_only_branch_receipt():
    cancel = threading.Event()
    isolated = Environment()
    branch = rehearsal(isolated, cancel=cancel).open()
    branch.reset()
    isolated.after_step = cancel.set
    with pytest.raises(RehearsalCancelled):
        branch.step(ACTION, 'branch-action')
    assert isolated.close_count == 1
    assert len(branch.receipts) == 1
    assert branch.receipts[0]['after'] == public_checkpoint(state(3))


def test_accepted_action_with_invalid_observation_closes_branch():
    isolated = Environment()
    isolated.states[3]['observation']['frame_png'] = None
    branch = rehearsal(isolated).open()
    branch.reset()
    with pytest.raises(ValueError, match='PNG bytes'):
        branch.step(ACTION, 'branch-action')
    assert isolated.close_count == 1


def test_public_schema_rejects_corrupt_journal_before_step():
    isolated = Environment()
    request = ReplayRehearsal(lambda: isolated, public_signature(state(0)),
                             [{'action': {'id': 'OTHER'}, 'signature': public_signature(state(1))}], state(1))
    with pytest.raises(ReplayMismatch, match='action schema'):
        request.open()
    assert isolated.actions == [] and isolated.close_count == 1


def test_explicit_unaccepted_action_is_not_a_replay_journal():
    with pytest.raises(ValueError, match='Only accepted actions'):
        ReplayRehearsal(Environment, public_signature(state(0)),
                        [{'action': ACTION, 'signature': public_signature(state(1)), 'accepted': False}], state(1))


def test_capabilities_require_explicit_isolation_reset_replay_and_protocol_permission():
    environment = Environment()
    environment.create_rehearsal_environment = Environment
    assert not get_rehearsal_capabilities(environment)['available']
    environment.rehearsal_capabilities = {'isolated_copy': True, 'reset': True, 'replay': True}
    assert get_rehearsal_capabilities(environment)['available']
    assert not get_rehearsal_capabilities(environment, competition=True)['available']
    environment.rehearsal_capabilities['competition'] = True
    assert get_rehearsal_capabilities(environment, competition=True)['available']
    environment.rehearsal_capabilities['reset'] = False
    assert not get_rehearsal_capabilities(environment)['available']


def test_arc_factory_reuses_public_version_seed_and_transport_factory():
    from pandora.arc_environment import ArcEnvironment
    transports = []

    class Transport:
        def __init__(self):
            self.calls = []
            self.closed = 0
            transports.append(self)

        def call(self, request):
            self.calls.append(deepcopy(request))
            return state(0)

        def close(self):
            self.closed += 1

    live = ArcEnvironment('fabricated', 7, transport_factory=Transport)
    assert get_rehearsal_capabilities(live)['available']
    branch = live.create_rehearsal_environment()
    assert len(transports) == 2
    assert transports[1].calls == []
    branch.reset()
    assert transports[1].calls == [{'op': 'open', 'game_id': 'fabricated-v1', 'seed': 7}, {'op': 'reset'}]
    branch.close()
    assert transports[0].closed == 0
    live.close()
    assert not get_rehearsal_capabilities(live)['available']
    with pytest.raises(ValueError, match='closed'):
        live.create_rehearsal_environment()

    competition = ArcEnvironment('fabricated', 7, competition_rehearsal=True, transport_factory=Transport)
    assert not get_rehearsal_capabilities(competition)['available']
    with pytest.raises(ValueError, match='does not permit branches'):
        competition.create_rehearsal_environment()
    assert len(transports) == 3
    competition.close()
