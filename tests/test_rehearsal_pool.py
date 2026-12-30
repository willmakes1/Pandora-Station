"""Independent synthetic rehearsal tasks use shared, bounded admission."""
from concurrent.futures import Future
from copy import deepcopy
import json
import threading
from types import SimpleNamespace

from jsonschema import Draft202012Validator
import pytest

from pandora.fast_controller_pool import BoundedTaskPool, FastControllerPool
from pandora.rehearsal_contract import validate_rehearsal_request, with_rehearsal_schema
from pandora.rehearsal_model import RehearsalProposer, InferencePriority, wire_rehearsal_models
from pandora.rehearsal_runtime import RehearsalService
from pandora.strata_tools import _schema_prompt_messages
from pandora.visual_decision import VisualDecisionError
from pandora.visual_response_schema import evidence_response_schema
from pandora.visual_workflow import _built_in_prompt, required_action_guidance
from test_rehearsal_runtime import ACTION, ASSIGNMENT, PLAN, SCHEMA, Environment, state, submit
from test_rehearsal_session import start, finish
from test_rehearsal_model import bridge_fixture, ACTION as MODEL_ACTION, PLAN as MODEL_PLAN, _thread
from test_rehearsal_visual_decision import setup, decide, RESPONSE


class Proposer:
    def __init__(self, pool):
        self.pool = pool
        self.forks = []

    def fork(self):
        child = SimpleNamespace(calls=[])
        self.forks.append(child)
        def propose(state, assignment, feedback, cancel):
            child.calls.append(deepcopy(feedback))
            return {'handoff': 'Assigned check complete.'}
        return propose

    def __call__(self, *args):
        raise AssertionError('Mutable source proposer must never be used by a branch.')


def join(service):
    service._worker.join(3)
    assert not service._worker.is_alive()


@pytest.mark.parametrize('maximum', [1, 2, 8])
def test_schema_and_compact_contract_agree_on_bounded_object_or_array(maximum):
    base = evidence_response_schema(SCHEMA, {}, ('auto', 'deep', 'routine'))
    schema = with_rehearsal_schema(base, SCHEMA, max_assignments=maximum, require_assignment=True)
    packet = {'action_schema': SCHEMA, 'rehearsal': {'assignment_required': True,
        'capacity': {'maximum': maximum, 'active': 0, 'available': maximum}}}
    rows = [{'role': 'system', 'content': _built_in_prompt(False, True, True)},
            {'role': 'user', 'content': json.dumps(packet)}]
    result = _schema_prompt_messages(rows, schema)
    assert 'JSON Schema:\n' not in result[0]['content']
    assert '{} one object; [] array;' in result[0]['content']
    assert f'array of 1..{maximum} independent assignments' in result[0]['content']
    assert 'Capacity is a ceiling, not a target' in result[0]['content']
    example = required_action_guidance(schema)
    assert '"rehearsal":{' in example and '"rehearsal":[' not in example
    validator = Draft202012Validator(schema)
    output = {'actions': [ACTION], 'notes': '', 'reason': '', 'rehearsal': ASSIGNMENT}
    assert validator.is_valid(output)
    assert validator.is_valid(dict(output, rehearsal=[ASSIGNMENT] * maximum))
    assert not validator.is_valid(dict(output, rehearsal=[ASSIGNMENT] * (maximum + 1)))
    assert not validator.is_valid(dict(output, rehearsal=[]))
    narrowed = deepcopy(schema)
    narrowed['$defs']['rehearsal']['anyOf'][-1]['maxItems'] = maximum + 1
    assert 'JSON Schema:\n' in _schema_prompt_messages(rows, narrowed)[0]['content']


def test_zero_capacity_removes_assignment_but_preserves_live_contract():
    base = evidence_response_schema(SCHEMA, {}, ('auto', 'deep', 'routine'))
    assert with_rehearsal_schema(base, SCHEMA, max_assignments=0) == base
    with pytest.raises(ValueError):
        validate_rehearsal_request(ASSIGNMENT, SCHEMA, max_assignments=0)
    planner, client, frame, ledger = setup({k: v for k, v in RESPONSE.items() if k != 'rehearsal'})
    planner.rehearsal_required = True
    planner.rehearsal_context.update(capacity={'maximum': 2, 'active': 2, 'available': 0})
    assert decide(planner, frame, ledger)['actions']
    assert 'rehearsal' not in client.calls[-1][2]['$defs']
    assert 'No rehearsal capacity is available' in json.dumps(client.calls[-1][1])


def test_available_slot_requires_one_assignment_even_with_an_active_task():
    planner, client, frame, ledger = setup()
    planner.rehearsal_required = True
    planner.rehearsal_context.update(status={'status': 'running'},
        capacity={'maximum': 2, 'active': 1, 'available': 1})
    client.response = dict(RESPONSE, rehearsal=[RESPONSE['rehearsal']])
    assert decide(planner, frame, ledger) == client.response
    assert Draft202012Validator(client.calls[-1][2]).is_valid(client.response)
    client.response = {k: v for k, v in RESPONSE.items() if k != 'rehearsal'}
    with pytest.raises(VisualDecisionError, match='rehearsal assignment'):
        decide(planner, frame, ledger)


def test_batch_is_atomic_isolated_and_bounded_by_shared_pool():
    pool, gate = BoundedTaskPool(2), threading.Event()
    live = Environment()
    live.factory_options = {'reset_gate': gate}
    proposer = Proposer(pool)
    events, frames = [], []
    service = RehearsalService(live, state(0), proposer=proposer,
        callback=events.append, preview_callback=frames.append)
    try:
        bad = dict(ASSIGNMENT, actions=[{'id': 'UNDECLARED'}])
        assert submit(service, [ASSIGNMENT, bad])['status'] == 'invalid'
        assert not live.children and not proposer.forks and service.stats['jobs'] == 0
        rows = [dict(ASSIGNMENT, question=f'Check {n}', controller=PLAN) for n in range(2)]
        result = submit(service, rows)
        assert result['status'] == 'scheduled' and len(set(result['request_ids'])) == 2
        assert service.capacity == {'maximum': 2, 'active': 2, 'available': 0}
        assert len(service.active_tasks) == 2
        assert submit(service)['status'] == 'busy'
        assert [row['status'] for row in events[:2]] == ['scheduled', 'scheduled']
        rows[0]['actions'] = [{'id': 'OTHER'}]
        live.step(ACTION, 'live')
        service.record(ACTION, state(1))
        gate.set()
        join(service)
        reports = service.drain()
        assert len(reports) == 2 and len(live.children) == 2
        assert all(child.actions == [ACTION] and child.close_count == 1 for child in live.children)
        assert all(report['replayed_actions'] == 0 and report['branch_actions'] == 1 for report in reports)
        assert {row['request_id'] for row in reports} == set(result['request_ids'])
        assert len({row['branch_id'] for row in reports}) == 2
        assert all(len(child.calls) == 1 for child in proposer.forks)
        assert not service.active_tasks and service.stats['jobs'] == 2
        assert len([row for row in frames if row['frame_role'] == 'final']) == 2
    finally:
        gate.set()
        service.close()
        pool.close()


def test_cancel_one_job_and_close_service_leave_unrelated_pool_work_alone():
    pool, unrelated_gate = BoundedTaskPool(3), threading.Event()
    unrelated_started, step_entered = threading.Event(), threading.Event()
    def unrelated(cancel):
        unrelated_started.set()
        assert unrelated_gate.wait(3)
        return cancel.is_set()
    handle, = pool.submit_batch([unrelated], scope='other')
    assert unrelated_started.wait(2)
    live = Environment()
    live.factory_options = {'step_gate': step_entered}
    previews = []
    service = RehearsalService(live, state(0), proposer=Proposer(pool), preview_callback=previews.append)
    result = submit(service, [ASSIGNMENT, ASSIGNMENT])
    try:
        assert step_entered.wait(2)
        assert service.cancel(result['request_ids'][0])
        service.close()
        assert not handle.future.done() and not pool._closed
        reports = service.drain()
        assert len(reports) == 2 and all(row['status'] == 'cancelled' for row in reports)
        assert len([row for row in previews if row['frame_role'] == 'final']) == 2
        assert all(child.close_count == 1 for child in live.children)
        unrelated_gate.set()
        assert handle.future.result(2) is False
    finally:
        unrelated_gate.set()
        service.close()
        pool.close()


def test_prestart_pool_cancellation_still_delivers_terminal_reports():
    class CancelledPool(BoundedTaskPool):
        def submit_batch(self, workers, *, scope, cancel=None):
            handles = []
            for _ in workers:
                future = Future()
                future.cancel()
                handles.append(SimpleNamespace(future=future, cancel=lambda: False))
            return tuple(handles)
    pool, frames = CancelledPool(2), []
    service = RehearsalService(Environment(), state(0), proposer=Proposer(pool), preview_callback=frames.append)
    try:
        assert submit(service, [ASSIGNMENT, ASSIGNMENT])['status'] == 'scheduled'
        join(service)
        assert not service.active_tasks
        assert [row['status'] for row in service.drain()] == ['cancelled', 'cancelled']
        assert len([row for row in frames if row['frame_role'] == 'final']) == 2
    finally:
        service.close()
        pool.close()


def test_eight_completed_branches_are_delivered_without_silent_report_loss():
    pool = BoundedTaskPool(8)
    session, environment, planner, _ = start(proposer=Proposer(pool), required=True)
    planner.response['rehearsal'] = [dict(ASSIGNMENT, question=f'Check {n}') for n in range(8)]
    try:
        session.step(threading.Event())
        finish(session)
        session._refresh_rehearsal()
        assert len(planner.rehearsal_context['reports']) == 8
        assert len(planner.rehearsal_images) == 8
        assert session.total_actions == 1 and len(environment.children) == 8
        assert session.evidence.lookup('transitions')['total'] == 1
        assert 'frame_png' not in json.dumps(planner.rehearsal_context)
    finally:
        session.close()
        pool.close()


def test_session_invalid_second_assignment_changes_neither_memory_nor_environment():
    pool = BoundedTaskPool(2)
    session, environment, planner, _ = start(proposer=Proposer(pool))
    planner.response['rehearsal'] = [ASSIGNMENT, dict(ASSIGNMENT, max_actions=0)]
    try:
        with pytest.raises(VisualDecisionError):
            session.step(threading.Event())
        assert not environment.actions and not environment.children
        assert session.rehearsal.stats['jobs'] == 0
        assert session.evidence.lookup('transitions')['total'] == 0
    finally:
        session.close()
        pool.close()


def test_forked_controllers_share_weights_but_not_guidance_or_observer_cache():
    bridge, main, observer, small, state_value = bridge_fixture()
    pool = FastControllerPool(bridge.controller, 2)
    bridge.controller.pool = pool
    foreground_progress = lambda value: None
    observer.generation_progress_callback = foreground_progress
    observer.runtime_status_callback = foreground_progress
    observer.generation_progress_context = {'phase': 'visual_decision'}
    observer._active_cancel = threading.Event()
    source = RehearsalProposer(bridge, InferencePriority())
    first, second = source.fork(), source.fork()
    try:
        assert first.controller is not second.controller
        assert first.controller.client is not second.controller.client
        assert first.controller.client.server is second.controller.client.server is small.server
        assert first.observer._observations is not second.observer._observations
        assert first.observer.observer.generation_progress_callback is None
        assert first.observer.observer.runtime_status_callback is None
        assert first.observer.observer.generation_progress_context is None
        assert first.observer.observer._active_cancel is None
        for index, proposer in enumerate((first, second)):
            assert proposer(state_value, {'controller': MODEL_PLAN}, {'branch_id': f'b{index}'},
                            threading.Event()) == MODEL_ACTION
        packets = [json.loads(row['messages'][-1]['content']) for row in small.server.calls]
        assert [row['planner_guidance']['scope'] for row in packets] == ['b0', 'b1']
        assert not source.controller._guidance and not source.observer._observations
        assert len(observer.server.calls) == 2 and not main.server.calls
        assert observer.generation_progress_callback is foreground_progress
        assert first.observer.observer.generation_progress_callback is None
    finally:
        pool.close()


def test_background_controller_can_overlap_foreground_vision_on_distinct_worker():
    bridge, main, observer, small, state_value = bridge_fixture()
    planner = SimpleNamespace()
    wire_rehearsal_models(planner, bridge)
    proposer = planner.rehearsal_proposer.fork()
    controller_entered, release_controller = threading.Event(), threading.Event()
    errors, results = [], []
    def hold_controller(cancel):
        controller_entered.set()
        assert release_controller.wait(3)
    small.on_call = hold_controller
    worker = _thread(lambda: results.append(proposer(state_value, {'controller': MODEL_PLAN},
        {'branch_id': 'b1'}, threading.Event())), errors)
    try:
        assert controller_entered.wait(2)
        # Independent text inference must not hold the shared observer lease.
        with planner.rehearsal_priority.acquire(threading.Event(), foreground=True) as acquired:
            assert acquired
        assert not errors and worker.is_alive()
    finally:
        release_controller.set()
        worker.join(3)
    assert results == [MODEL_ACTION] and not errors


def test_two_adaptive_requests_and_foreground_main_can_overlap_distinct_workers():
    from pandora.visual_decision import _frame
    bridge, main, observer, small, state_value = bridge_fixture()
    pool = FastControllerPool(bridge.controller, 2)
    bridge.controller.pool = pool
    planner = SimpleNamespace()
    wire_rehearsal_models(planner, bridge)
    proposers = [planner.rehearsal_proposer.fork() for _ in range(2)]
    entered, release = threading.Barrier(3), threading.Event()
    def pause(cancel):
        entered.wait(3)
        assert release.wait(3)
    small.on_call = pause
    jobs = []
    for index, proposer in enumerate(proposers):
        jobs.append(lambda cancel, proposer=proposer, index=index:
            proposer(state_value, {'controller': MODEL_PLAN}, {'branch_id': f'branch-{index}'}, cancel))
    handles = pool.submit_batch(jobs, scope='synthetic')
    try:
        entered.wait(3)
        image, _ = _frame(state_value['observation'])
        reply = ''.join(bridge.main.stream_structured_chat(main.model_id,
            [{'role': 'user', 'content': [{'type': 'text', 'text': 'Current live image.'}, image]}],
            threading.Event(), response_schema={'type': 'object'}))
        assert json.loads(reply) == MODEL_ACTION
        assert all(not handle.future.done() for handle in handles)
        assert len(small.server.calls) == 2 and len(main.server.calls) == 1
        release.set()
        assert [handle.future.result(3) for handle in handles] == [MODEL_ACTION, MODEL_ACTION]
    finally:
        release.set()
        pool.close()


def test_terminal_callback_may_close_service_without_joining_its_own_pool_thread():
    pool = BoundedTaskPool(1)
    closed = threading.Event()
    service = None
    def preview(event):
        if event['frame_role'] == 'final':
            service.close()
            closed.set()
    service = RehearsalService(Environment(), state(0), proposer=Proposer(pool), preview_callback=preview)
    try:
        assert submit(service)['status'] == 'scheduled'
        assert closed.wait(2)
        join(service)
        assert len(service.drain()) == 1
    finally:
        service.close()
        pool.close()


def test_cancelling_one_assignment_does_not_cancel_its_peer_or_origin():
    pool, origin_cancel, entered = BoundedTaskPool(2), threading.Event(), threading.Event()
    running = {}
    def status_changed(event):
        if event['status'] == 'scheduled':
            running[event['request_id']] = threading.Event()
        elif event['status'] == 'running':
            running[event['request_id']].set()
    live = Environment()
    live.factory_options = {'step_gate': entered}
    service = RehearsalService(live, state(0), proposer=Proposer(pool), callback=status_changed)
    try:
        result = submit(service, [ASSIGNMENT, ASSIGNMENT], cancel=origin_cancel)
        first, second = [service._jobs[key] for key in result['request_ids']]
        assert entered.wait(2)
        # The peer can enter first; wait for this assignment before cancelling it.
        assert running[first['id']].wait(2)
        assert service.cancel(first['id'])
        first['handle'].future.result(2)
        assert not origin_cancel.is_set()
        assert not second['handle'].future.done()
        assert [row['request_id'] for row in service.active_tasks] == [second['id']]
        report, = service.drain()
        assert report['request_id'] == first['id'] and report['status'] == 'cancelled'
    finally:
        service.close()
        pool.close()


def test_scheduled_callback_can_close_before_workers_start():
    service = None
    def scheduled(event):
        if event['status'] == 'scheduled':
            service.close()
    service = RehearsalService(Environment(), state(0), callback=scheduled)
    results, errors = [], []
    worker = _thread(lambda: results.append(submit(service)), errors)
    worker.join(2)
    assert not worker.is_alive() and not errors
    assert results[0]['status'] == 'scheduled'
    assert service.pool._closed and not service.active_tasks
    assert service.drain()[0]['status'] == 'cancelled'
