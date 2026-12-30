"""Asynchronous rehearsal with fabricated pixels and local fake adapters."""
from copy import deepcopy
import io
import threading

from PIL import Image
import pytest

from pandora.rehearsal_runtime import RehearsalService


ACTION = {'id': 'MOVE'}
SCHEMA = {'type': 'object', 'properties': {'id': {'enum': ['MOVE', 'OTHER']}},
          'required': ['id'], 'additionalProperties': False}
PLAN = {'goal': 'Check public changes.', 'allowed_operations': ['MOVE'],
        'expected_outcome': 'Public pixels change.', 'return_when': ['The panel changes.'], 'max_steps': 2}
ASSIGNMENT = {'question': 'Does the panel change?', 'actions': [ACTION],
              'expected': 'The panel changes.', 'max_actions': 4}


def state(number, **extras):
    png = io.BytesIO()
    Image.new('RGB', (2, 2), (number % 256, 0, 0)).save(png, format='PNG')
    frame = {'frame_png': png.getvalue(), 'width': 2, 'height': 2}
    return {'observation': frame, 'observation_frames': [deepcopy(frame)],
            'action_schema': deepcopy(SCHEMA), 'game_id': 'fabricated-v1',
            'observation_epoch': 0, 'terminal': False,
            'arc_scoring': {'baseline': 'PRIVATE EVALUATOR DATA'}, **extras}


class Environment:
    def __init__(self, *, states=None, after_step=None, reset_gate=None, step_gate=None):
        self.states = deepcopy(states if states is not None else [state(n) for n in range(70)])
        self.after_step, self.reset_gate, self.step_gate = after_step, reset_gate, step_gate
        self.actions = []
        self.close_count = self.cancel_count = 0
        self.aborted = threading.Event()
        self.children = []
        self.factory_options = {}

    def rehearsal_capabilities(self):
        return {'isolated_copy': True, 'reset': True, 'replay': True, 'competition': False}

    def create_rehearsal_environment(self):
        child = Environment(**self.factory_options)
        self.children.append(child)
        return child

    def reset(self):
        if self.reset_gate:
            self.reset_gate.wait(3)
        return deepcopy(self.states[0])

    def step(self, action, request_id):
        if self.step_gate:
            self.step_gate.set()
            self.aborted.wait(3)
            raise RuntimeError('PRIVATE TRANSPORT DIAGNOSTIC')
        self.actions.append(deepcopy(action))
        if self.after_step:
            self.after_step()
        return deepcopy(self.states[len(self.actions)])

    def cancel(self):
        self.cancel_count += 1
        self.aborted.set()

    def close(self):
        self.close_count += 1


def submit(service, assignment=None, current=None, *, cancel=None, origin=None):
    return service.submit(deepcopy(ASSIGNMENT if assignment is None else assignment),
                          state(0) if current is None else current,
                          origin={'frame_id': 'f1', 'decision_id': 'd1'} if origin is None else origin,
                          cancel=threading.Event() if cancel is None else cancel)


def finish(service):
    service._worker.join(3)
    assert not service._worker.is_alive(), 'Synthetic rehearsal did not complete.'
    reports = service.drain()
    assert len(reports) == 1
    return reports[0]


def test_fixed_rehearsal_scoped_public_result_without_prose_truth():
    live, events = Environment(), []
    service = RehearsalService(live, state(0), callback=events.append)
    assert submit(service)['status'] == 'scheduled'
    report = finish(service)
    service.close()
    assert report['scope'] == 'rehearsal'
    assert report['origin'] == {'frame_id': 'f1', 'decision_id': 'd1'}
    assert report['result'] == 'observed' and report['measurement']['reason'] == 'no_measure'
    assert report['measurement']['result'] == 'inconclusive'
    assert report['status'] == 'completed' and report['completed']
    assert report['branch_actions'] == 1 and report['replayed_actions'] == 0
    assert report['accepted_runs'] == [{'action': ACTION, 'count': 1}]
    assert len(report['keyframes']) == 2
    assert 'PRIVATE' not in repr(report) and 'observation_epoch' not in repr(report)
    assert live.actions == [] and live.close_count == live.cancel_count == 0
    assert live.children[0].actions == [ACTION] and live.children[0].close_count == 1
    assert set(events[0]) == {'status', 'question', 'request_id', 'emitted_at'}
    assert set(events[1]) == {'status', 'question', 'result', 'reason', 'replayed_actions', 'branch_actions', 'keyframes',
                              'request_id', 'branch_id', 'emitted_at'}
    assert events[-1]['assignment_mode'] == 'fixed' and events[-1]['controller_calls'] == 0
    assert events[-1]['adaptive_steps'] == 0 and events[-1]['measurement_reason'] == 'no_measure'
    assert events[0]['emitted_at'] <= events[-1]['emitted_at']
    assert report['timing']['total_seconds'] >= report['timing']['replay_seconds'] >= 0
    assert report['timing']['branch_seconds'] >= 0
    assert [event['status'] for event in events] == ['scheduled', 'replaying', 'running', 'completed']
    assert service.stats == {'jobs': 1, 'replay_actions': 0, 'branch_actions': 1}


def test_frozen_prefix_survives_later_live_advancement_and_busy_request():
    gate = threading.Event()
    live = Environment()
    live.factory_options = {'reset_gate': gate}
    service = RehearsalService(live, state(0))
    current = live.step(ACTION, 'live-1')
    service.record(ACTION, current)
    assert submit(service, current=current, origin={'frame_id': 'f2', 'accepted_actions': 1})['status'] == 'scheduled'
    assert submit(service, current=current)['status'] == 'busy'
    service.record(ACTION, live.step(ACTION, 'live-2'))
    gate.set()
    report = finish(service)
    service.close()
    assert report['replayed_actions'] == 1 and report['branch_actions'] == 1
    assert report['origin'] == {'frame_id': 'f2', 'accepted_actions': 1}
    assert report['keyframes'] == [state(1)['observation'], state(2)['observation']]
    assert len(live.actions) == 2 and len(live.children[0].actions) == 2


def test_adaptive_memory_is_host_selected_frozen_and_not_a_proposal_field():
    gate, seen = threading.Event(), []
    live = Environment()
    live.factory_options = {'reset_gate': gate}
    def propose(public, assignment, feedback, cancel):
        seen.append(deepcopy(feedback))
        return {'handoff': 'Return the collected observations.'}
    service = RehearsalService(live, state(0), proposer=propose)
    context = {'notes': 'Original public premise.', 'beliefs': [{'id': 'b1', 'claim': 'Public claim.'}]}
    try:
        assert service.submit(dict(ASSIGNMENT, controller=PLAN), state(0),
            origin={'frame_id': 'f1'}, cancel=threading.Event(), context=context)['status'] == 'scheduled'
        context['notes'] = 'Later live note.'
        context['beliefs'][0]['claim'] = 'Later live claim.'
        gate.set()
        report = finish(service)
        assert seen[0]['origin_context'] == {
            'notes': 'Original public premise.', 'beliefs': [{'id': 'b1', 'claim': 'Public claim.'}]}
        assert 'timing' not in seen[0] and 'controller_calls' not in seen[0]
        assert 'origin_context' not in report  # No duplicate retained memory or event payload.
        assert submit(service, dict(ASSIGNMENT, origin_context=context))['status'] == 'invalid'
    finally:
        gate.set()
        service.close()


def test_invalid_host_memory_cannot_admit_a_branch():
    live = Environment()
    service = RehearsalService(live, state(0))
    try:
        for context in ({'notes': 1}, {'beliefs': {'hidden': 'state'}}, {'notes': 'data:image/png;base64,AAAA'},
                        {'notes': '', 'raw_environment': {}}):
            assert service.submit(ASSIGNMENT, state(0), origin={}, cancel=threading.Event(),
                                  context=context)['status'] == 'invalid'
        assert not live.children and service.stats['jobs'] == 0
    finally:
        service.close()


@pytest.mark.parametrize(('expected', 'result'), [(True, 'matched'), (False, 'mismatched')])
def test_endpoint_measure_is_mechanical(expected, result):
    service = RehearsalService(Environment(), state(0))
    assignment = dict(ASSIGNMENT, actions=[ACTION, ACTION], measure={'expr': 'any(a!=b)', 'expected': expected})
    submit(service, assignment)
    report = finish(service)
    service.close()
    assert report['result'] == result and report['measurement']['observed'] is True
    assert report['branch_actions'] == 2


def test_each_measure_stops_first_counterexample_before_later_convergence():
    live = Environment()
    live.factory_options = {'states': [state(0), state(0), state(2)]}
    service = RehearsalService(live, state(0))
    submit(service, dict(ASSIGNMENT, actions=[ACTION, ACTION],
                         measure={'expr': 'any(a!=b)', 'expected': True, 'each': True}))
    report = finish(service)
    service.close()
    assert report['result'] == 'mismatched' and report['status'] == 'checkpoint'
    assert report['measurement']['step'] == report['branch_actions'] == 1
    assert not report['completed']


@pytest.mark.parametrize('checkpoint', ['terminal', 'schema', 'epoch'])
def test_host_checkpoint_stops_without_exposing_private_status(checkpoint):
    states = [state(n) for n in range(3)]
    if checkpoint == 'terminal':
        states[1]['terminal'] = True
    elif checkpoint == 'schema':
        states[1]['action_schema']['title'] = 'changed'
    else:
        states[1]['observation_epoch'] = 1
    live = Environment()
    live.factory_options = {'states': states}
    service = RehearsalService(live, state(0))
    submit(service, dict(ASSIGNMENT, actions=[ACTION, ACTION], measure={'expr': 'any(a!=b)', 'expected': True}))
    report = finish(service)
    service.close()
    assert report['branch_actions'] == 1
    assert report['result'] == 'inconclusive' and report['measurement']['reason'] == 'incomplete_execution'
    assert report['status'] == 'checkpoint' and not report['completed']
    assert 'observation_epoch' not in repr(report) and 'arc_scoring' not in repr(report)


@pytest.mark.parametrize('checkpoint', ['terminal', 'schema', 'epoch'])
def test_final_requested_action_at_checkpoint_still_evaluates_endpoint(checkpoint):
    states = [state(n) for n in range(3)]
    if checkpoint == 'terminal':
        states[1]['terminal'] = True
    elif checkpoint == 'schema':
        states[1]['action_schema']['title'] = 'changed'
    else:
        states[1]['observation_epoch'] = 1
    live = Environment()
    live.factory_options = {'states': states}
    service = RehearsalService(live, state(0), proposer=lambda *a: pytest.fail('No action after boundary'))
    submit(service, dict(ASSIGNMENT, controller=PLAN, measure={'expr': 'any(a!=b)', 'expected': True}))
    report = finish(service)
    service.close()
    assert report['status'] == 'checkpoint' and report['completed']
    assert report['result'] == 'matched' and report['measurement']['observed'] is True
    assert report['branch_actions'] == 1 and report['adaptive_steps'] == 0
    assert live.children[0].actions == [ACTION] and live.actions == []


def test_adaptive_proposer_public_state_action_history_and_step_allowance():
    calls = []

    def propose(public, assignment, feedback, cancel):
        calls.append(deepcopy((public, assignment, feedback)))
        assert set(public) == {'observation', 'observation_frames', 'action_schema'}
        assert not cancel.is_set()
        return {'actions': [ACTION], 'notes': 'A hypothesis.', 'reason': 'Check the next panel.'}

    service = RehearsalService(Environment(), state(0), proposer=propose)
    submit(service, dict(ASSIGNMENT, controller=PLAN))
    report = finish(service)
    service.close()
    assert len(calls) == report['adaptive_steps'] == 2
    assert report['branch_actions'] == 3
    assert report['model_assessment']['verified'] is False
    assert report['result'] == 'observed'
    assert [call[2]['remaining_actions'] for call in calls] == [3, 2]
    assert all(call[2]['branch_id'] == report['branch_id'] for call in calls)
    assert calls[1][2]['accepted_runs'] == [{'action': ACTION, 'count': 2}]
    assert calls[1][2]['previous_controller_note_unverified'] == {
        'verified': False, 'notes': 'A hypothesis.', 'reason': 'Check the next panel.'}


def test_effort_authority_is_revalidated_before_creating_any_branch():
    from test_rehearsal_contract import effort_policy
    calls = []

    def propose(public, assignment, feedback, cancel):
        calls.append(deepcopy(assignment))
        return {'handoff': 'Done.'}

    propose.controller_effort_policy = effort_policy(level='low')
    live = Environment()
    service = RehearsalService(live, state(0), proposer=propose)
    try:
        assignment = dict(ASSIGNMENT, controller=PLAN, controller_effort='high')
        assert submit(service, assignment)['status'] == 'invalid'
        assert not live.children and service.stats['jobs'] == 0
        assignment['controller_effort'] = 'low'
        assert submit(service, assignment)['status'] == 'scheduled'
        report = finish(service)
        assert report['status'] == 'handoff' and calls[0]['controller_effort'] == 'low'
        assert live.actions == []
    finally:
        service.close()


@pytest.mark.parametrize('actions', [[{'id': 'OTHER'}], [ACTION] * 4, [{'id': 'MOVE', 'extra': True}]])
def test_entire_adaptive_batch_validated_before_any_action(actions):
    live = Environment()
    proposer = lambda *args: {'actions': actions, 'notes': 'Claimed success', 'reason': 'Claimed authority'}
    service = RehearsalService(live, state(0), proposer=proposer)
    submit(service, dict(ASSIGNMENT, controller=PLAN))
    report = finish(service)
    service.close()
    assert report['status'] == 'invalid' and report['branch_actions'] == 1
    assert live.children[0].actions == [ACTION] and report['result'] == 'inconclusive'


def test_adaptive_handoff_unverified_and_cannot_turn_prose_into_success():
    service = RehearsalService(Environment(), state(0), proposer=lambda *args: {'handoff': 'I proved success.'})
    submit(service, dict(ASSIGNMENT, controller=PLAN))
    report = finish(service)
    service.close()
    assert report['status'] == 'handoff' and report['result'] == 'observed'
    assert report['measurement']['result'] == 'inconclusive'
    assert report['model_assessment'] == {'verified': False, 'handoff': 'I proved success.'}


def test_total_action_allowance_never_exceeds_64():
    service = RehearsalService(Environment(), state(0), proposer=lambda *args: pytest.fail('No allowance left'))
    assignment = dict(ASSIGNMENT, actions=[ACTION] * 64, max_actions=64, controller=PLAN)
    assert submit(service, assignment)['status'] == 'scheduled'
    report = finish(service)
    assert report['branch_actions'] == 64
    assert submit(service, dict(assignment, max_actions=65))['status'] == 'invalid'
    service.close()


def test_cancellation_after_accepted_action_retains_public_prefix_and_counts():
    cancel = threading.Event()
    live = Environment()
    live.factory_options = {'after_step': cancel.set}
    service = RehearsalService(live, state(0))
    submit(service, cancel=cancel)
    report = finish(service)
    service.close()
    assert report['status'] == 'cancelled' and report['branch_actions'] == 1
    assert report['keyframes'] == [state(0)['observation'], state(1)['observation']]
    assert service.stats['branch_actions'] == 1 and live.children[0].close_count == 1
    assert report['accepted_runs'] == [{'action': ACTION, 'count': 1}]


def test_close_cancels_and_joins_controller_without_closing_live():
    entered = threading.Event()

    def propose(public, assignment, feedback, cancel):
        entered.set()
        assert cancel.wait(3)
        return {'handoff': 'Cancelled'}

    live = Environment()
    service = RehearsalService(live, state(0), proposer=propose)
    submit(service, dict(ASSIGNMENT, controller=PLAN))
    assert entered.wait(3)
    service.close()
    assert not service._worker.is_alive()
    report = service.drain()[0]
    assert report['status'] == 'cancelled' and report['result'] == 'inconclusive'
    assert live.cancel_count == live.close_count == 0 and live.children[0].close_count == 1
    assert service.status['status'] == 'closed'


def test_close_aborts_only_owned_transport_during_blocked_action():
    entered = threading.Event()
    live = Environment()
    live.factory_options = {'step_gate': entered}
    service = RehearsalService(live, state(0))
    submit(service)
    assert entered.wait(3)
    service.close()
    assert not service._worker.is_alive()
    report = service.drain()[0]
    assert report['status'] == 'cancelled' and 'PRIVATE' not in repr(report)
    assert live.cancel_count == 0 and live.children[0].cancel_count == 1


def test_close_aborts_branch_during_deferred_arc_open_without_touching_live_transport():
    from pandora.arc_environment import ArcEnvironment

    entered = threading.Event()
    transports, events = [], []

    class Transport:
        def __init__(self):
            self.calls = []
            self.aborted = threading.Event()
            self.aborts = self.closed = 0
            self.branch = bool(transports)
            transports.append(self)

        def call(self, request):
            self.calls.append(deepcopy(request))
            if self.branch and request['op'] == 'open':
                entered.set()
                assert self.aborted.wait(3), 'Branch initialization was not interrupted.'
                raise RuntimeError('Synthetic open interrupted')
            return state(0)

        def abort(self):
            self.aborts += 1
            self.aborted.set()

        def close(self):
            self.closed += 1

    live = ArcEnvironment('fabricated', transport_factory=Transport)
    initial = live.reset()
    service = RehearsalService(live, initial, callback=events.append)
    assert submit(service, current=initial)['status'] == 'scheduled'
    assert entered.wait(3)
    service.close()
    assert not service._worker.is_alive()
    assert len(transports) == 2
    assert transports[0].aborts == transports[0].closed == 0
    assert transports[1].aborts == transports[1].closed == 1
    assert [request['op'] for request in transports[1].calls] == ['open']
    report = service.drain()[0]
    assert report['status'] == 'cancelled'
    assert report['branch_actions'] == report['replayed_actions'] == 0
    assert [event['status'] for event in events] == ['scheduled', 'replaying', 'cancelled']
    live.close()
    assert transports[0].closed == 1


def test_divergent_replay_reports_safe_failure_category_without_branch_actions():
    live = Environment()
    live.factory_options = {'states': [state(0), state(9)]}
    service = RehearsalService(live, state(0))
    service.record(ACTION, state(1))
    submit(service, current=state(1))
    report = finish(service)
    service.close()
    assert report['status'] == 'error' and report['result'] == 'inconclusive'
    assert report['failure_category'] == 'replay_mismatch'
    assert report['replayed_actions'] == 1 and report['branch_actions'] == 0
    assert live.children[0].close_count == 1


def test_finished_report_queue_bounded_and_drains_once_despite_display_failure():
    def broken_display(event):
        raise ValueError('UI error')

    service = RehearsalService(Environment(), state(0), callback=broken_display)
    for index in range(6):
        submit(service, origin={'frame_id': f'f{index + 1}'})
        service._worker.join(3)
        assert not service._worker.is_alive()
    reports = service.drain()
    service.close()
    assert [row['origin']['frame_id'] for row in reports] == ['f3', 'f4', 'f5', 'f6']
    assert all(len(row['keyframes']) <= 2 for row in reports)
    assert service.drain() == [] and service.stats['jobs'] == 6


def test_unavailable_stale_cancelled_closed_requests_never_open_branch():
    live = Environment()
    service = RehearsalService(live, state(0))
    assert submit(service, current=state(1))['status'] == 'unavailable'
    live.rehearsal_capabilities = lambda: {}
    assert submit(service)['status'] == 'unavailable'
    live.rehearsal_capabilities = lambda: {'isolated_copy': True, 'reset': True, 'replay': True}
    cancel = threading.Event()
    cancel.set()
    assert submit(service, cancel=cancel)['status'] == 'cancelled'
    service.close()
    assert submit(service)['status'] == 'closed' and live.children == []


def test_origin_copies_only_public_scalar_identifiers_and_premise_digest():
    service = RehearsalService(Environment(), state(0))
    submit(service, origin={'frame_id': 'f1', 'premise_revision': 'public-revision-hash',
                            'arc_scoring': {'baseline': 'PRIVATE'}, 'game_id': {'hidden': True}})
    report = finish(service)
    service.close()
    assert report['origin'] == {'frame_id': 'f1', 'premise_revision': 'public-revision-hash'}
    assert 'PRIVATE' not in repr(report)
