"""Shared-worker rehearsal checks with fake providers and synthetic pixels only."""
from copy import deepcopy
import io
import json
import threading
from types import SimpleNamespace

from PIL import Image
import pytest

from pandora.fast_controller import FastController
from pandora.fast_controller_runtime import VisualControllerBridge
from pandora.rehearsal_model import InferencePriority, RehearsalProposer, wire_rehearsal_models
from pandora.trial_models import ObserverReasonerClient


ACTION_SCHEMA = {'type': 'object', 'properties': {'id': {'enum': ['inspect', 'advance']}},
    'required': ['id'], 'additionalProperties': False}
ACTION = {'actions': [{'id': 'inspect'}], 'notes': 'The square is visible.', 'reason': 'Inspect the square.'}
PLAN = {'goal': 'Inspect the square.', 'allowed_operations': ['inspect'],
    'expected_outcome': 'The square stays visible.', 'return_when': ['The square is unclear.'], 'max_steps': 1}
EVIDENCE = {'description': 'Blue square.', 'elements': [{'label': 'square', 'appearance': 'solid blue',
    'position': 'estimated bbox 0,0,1,1'}], 'visible_text': [], 'uncertainties': []}


def _thread(target, errors):
    def run():
        try:
            target()
        except BaseException as exc:
            errors.append(exc)
    result = threading.Thread(target=run, daemon=True)
    result.start()
    return result


def test_foreground_waiter_precedes_background_without_interrupting_active_call(monkeypatch):
    priority = InferencePriority()
    foreground_waiting, background_waiting = threading.Event(), threading.Event()
    foreground_entered, background_entered = threading.Event(), threading.Event()
    release_foreground = threading.Event()
    original_wait = priority._condition.wait
    workers, errors, order = [], [], []

    def wait(timeout=None):
        if threading.current_thread() is workers[0]:
            background_waiting.set()
        else:
            foreground_waiting.set()
        return original_wait(timeout)

    # Name the waiting calls explicitly to avoid relying on thread start order.
    background_ready = threading.Event()
    def background():
        assert background_ready.wait(2)
        with priority.acquire(threading.Event()) as acquired:
            assert acquired
            order.append('background')
            background_entered.set()
    def foreground():
        with priority.acquire(threading.Event(), foreground=True) as acquired:
            assert acquired
            order.append('foreground')
            foreground_entered.set()
            assert release_foreground.wait(2)

    monkeypatch.setattr(priority._condition, 'wait', wait)
    try:
        with priority.acquire(threading.Event()) as acquired:
            assert acquired
            workers.append(_thread(background, errors))
            background_ready.set()
            assert background_waiting.wait(2)
            workers.append(_thread(foreground, errors))
            assert foreground_waiting.wait(2)
            assert not foreground_entered.is_set() and not background_entered.is_set()
        assert foreground_entered.wait(2)
        assert not background_entered.is_set()
        release_foreground.set()
        assert background_entered.wait(2)
    finally:
        background_ready.set()
        release_foreground.set()
        for worker in workers:
            worker.join(2)
    assert not errors and all(not worker.is_alive() for worker in workers)
    assert order == ['foreground', 'background']


def test_cancelling_waiting_foreground_releases_its_priority_reservation(monkeypatch):
    priority, cancel = InferencePriority(), threading.Event()
    waiting, finished = threading.Event(), threading.Event()
    errors, result = [], []
    original_wait = priority._condition.wait
    def wait(timeout=None):
        waiting.set()
        return original_wait(timeout)
    def foreground():
        with priority.acquire(cancel, foreground=True) as acquired:
            result.append(acquired)
        finished.set()
    monkeypatch.setattr(priority._condition, 'wait', wait)
    with priority.acquire(threading.Event()) as acquired:
        assert acquired
        worker = _thread(foreground, errors)
        assert waiting.wait(2)
        cancel.set()
        assert finished.wait(2)
        assert priority._active and priority._foreground_waiting == 0
    worker.join(2)
    assert result == [False] and not errors and not worker.is_alive()
    with priority.acquire(threading.Event()) as acquired:
        assert acquired


@pytest.mark.parametrize('foreground', [False, True])
def test_cancelled_request_never_acquires_or_blocks_later_calls(foreground):
    priority, cancel = InferencePriority(), threading.Event()
    cancel.set()
    with priority.acquire(cancel, foreground=foreground) as acquired:
        assert not acquired
    with pytest.raises(RuntimeError, match='provider failed'):
        with priority.acquire(threading.Event()) as acquired:
            assert acquired
            raise RuntimeError('provider failed')
    with priority.acquire(threading.Event()) as acquired:
        assert acquired


class FakeResidentClient:
    def __init__(self, model_id, value, *, vision=False):
        self.model_id, self.value, self.supports_images = model_id, deepcopy(value), vision
        self.server = SimpleNamespace(calls=[], efforts=[])
        self.sampling = {'context_size': 32768, 'max_tokens': 0, 'temperature': .67, 'top_p': .93}
        self.options = {'threads': 3}
        self.enable_thinking = not vision
        self.reasoning_effort = 'high'
        self.last_metrics = {}
        self.on_call = None

    def stream_structured_chat(self, model, messages, cancel, *, response_schema):
        self.server.calls.append({'model': model, 'messages': deepcopy(messages),
            'schema': deepcopy(response_schema), 'client': id(self)})
        if self.on_call:
            self.on_call(cancel)
        self.last_metrics = {'agent_total_seconds': .01, 'agent_output_tokens': 10}
        yield json.dumps(self.value)

    def stream_controller_response(self, model, messages, cancel, *, response_schema, reasoning_effort):
        self.server.efforts.append(reasoning_effort)
        yield from self.stream_structured_chat(model, messages, cancel, response_schema=response_schema)


def bridge_fixture(*, compact=True, controller_model='controller-fixture', effort_mode='user', effort_level='off'):
    main = FakeResidentClient('dory2-text-fixture', ACTION)
    observer = FakeResidentClient('vision-fixture', EVIDENCE, vision=True)
    small = FakeResidentClient(controller_model, ACTION)
    controller = FastController(small, small.model_id, effort_mode=effort_mode, effort_level=effort_level)
    controller.prepare_residency = lambda cancel: not cancel.is_set()
    composed = ObserverReasonerClient(main, observer, model_id=main.model_id,
        observer_id=observer.model_id, compact_pixels=compact)
    bridge = VisualControllerBridge(composed, controller)
    bridge.begin_turn('live-session')
    bridge.main_notes = 'Live note only.'
    controller.set_guidance(scope='live-session', version=1, text='Live assignment only.')
    encoded = io.BytesIO()
    Image.new('RGBA', (8, 8), 'blue').save(encoded, format='PNG')
    state = {'observation': {'frame_png': encoded.getvalue(), 'width': 8, 'height': 8},
             'action_schema': deepcopy(ACTION_SCHEMA)}
    return bridge, main, observer, small, state


@pytest.mark.parametrize('compact', [False, True])
def test_dory_like_bridge_borrows_workers_with_separate_cache_and_controller_scope(compact):
    from pandora.visual_decision import _frame

    bridge, main, observer, small, state = bridge_fixture(compact=compact)
    image, _ = _frame(state['observation'])
    bridge.main.perception.observe_messages([{'role': 'user', 'content': [
        {'type': 'text', 'text': 'Current live image.'}, image]}], threading.Event(), sampling=bridge.sampling)
    assert len(observer.server.calls) == 1
    source_cache = deepcopy(bridge.main.perception._observations)
    source_guidance = deepcopy(bridge.controller._guidance)
    source_generation = bridge.controller._generation
    source_state = deepcopy(bridge._state)
    preferences = deepcopy([(client.sampling, client.options, client.enable_thinking, client.reasoning_effort)
                            for client in (main, observer, small)])
    proposer = RehearsalProposer(bridge, InferencePriority())
    assert proposer.controller is not bridge.controller
    assert proposer.controller._lock is not bridge.controller._lock
    assert proposer.controller.client is not small and proposer.controller.client.server is small.server
    assert proposer.observer is not bridge.main.perception
    assert proposer.observer.observer is not observer and proposer.observer.observer.server is observer.server
    assert proposer.observer.compact_pixels is compact
    assert not proposer.observer._observations and not small.server.calls and not main.server.calls
    feedback = {'scope': 'rehearsal', 'branch_id': 'branch-a', 'branch_actions': 1,
        'remaining_actions': 3, 'steps_remaining': 1, 'measurement': {'result': 'inconclusive'}}
    assignment = {'controller': deepcopy(PLAN)}
    before = deepcopy((state, assignment, feedback))
    result = proposer(state, assignment, feedback, threading.Event())
    assert result == ACTION
    assert len(observer.server.calls) == 2 and len(small.server.calls) == 1 and not main.server.calls
    packet = json.loads(small.server.calls[-1]['messages'][-1]['content'])
    assert packet['feedback'] == feedback
    assert packet['planner_guidance']['scope'] == feedback['branch_id']
    assert json.loads(packet['planner_guidance']['text']) == PLAN
    assert 'Blue square.' in packet['observation'] and 'data:image/' not in packet['observation']
    assert 'Live note only.' not in json.dumps(packet)
    assert 'Live assignment only.' not in json.dumps(packet)
    assert packet['action_affordances']['properties']['id']['enum'] == ['inspect']
    assert proposer(state, assignment, feedback, threading.Event()) == ACTION
    assert len(observer.server.calls) == 2  # Only the branch's own exact-image cache can satisfy this call.
    assert (state, assignment, feedback) == before
    next_plan = dict(PLAN, goal='Inspect the new branch.')
    proposer(state, {'controller': next_plan}, dict(feedback, branch_id='branch-b'), threading.Event())
    packet = json.loads(small.server.calls[-1]['messages'][-1]['content'])
    assert packet['planner_guidance']['scope'] == 'branch-b'
    assert json.loads(packet['planner_guidance']['text']) == next_plan
    assert bridge.main.perception._observations == source_cache
    assert bridge.controller._guidance == source_guidance and bridge.controller._generation == source_generation
    assert bridge._state == source_state
    assert [(client.sampling, client.options, client.enable_thinking, client.reasoning_effort)
            for client in (main, observer, small)] == preferences


def test_cancel_between_observer_and_controller_prevents_controller_call():
    bridge, main, observer, small, state = bridge_fixture()
    observer.on_call = lambda cancel: cancel.set()
    proposer = RehearsalProposer(bridge, InferencePriority())
    result = proposer(state, {'controller': PLAN}, {'scope': 'rehearsal', 'branch_id': 'branch-a'}, threading.Event())
    assert result == {'handoff': 'Cancelled.'}
    assert len(observer.server.calls) == 1 and not small.server.calls and not main.server.calls
    assert proposer.inference_calls == 0


def test_frozen_branch_premises_use_existing_controller_packet_without_duplication():
    bridge, main, observer, small, state = bridge_fixture()
    proposer = RehearsalProposer(bridge, InferencePriority())
    context = {'notes': 'Original task premise.',
               'beliefs': [{'id': 'b1', 'claim': 'The earlier square was blue.', 'verified': False}]}
    feedback = {'scope': 'rehearsal', 'branch_id': 'branch-a', 'origin_context': deepcopy(context),
                'previous_controller_note_unverified': {'notes': 'Possible movement.', 'verified': False}}
    assignment = {'controller': PLAN, 'question': 'Does the square remain visible?',
                  'expected': 'The square remains visible.'}
    before = deepcopy((assignment, feedback))
    assert proposer(state, assignment, feedback, threading.Event()) == ACTION
    packet = json.loads(small.server.calls[-1]['messages'][-1]['content'])
    assert packet['beliefs'] == context['beliefs'] and packet['notes'] == context['notes']
    assert 'origin_context' not in packet['feedback']
    assert packet['feedback']['previous_controller_note_unverified']['verified'] is False
    guidance = json.loads(packet['planner_guidance']['text'])
    assert guidance['question'] == assignment['question'] and guidance['expected'] == assignment['expected']
    assert 'Live note only.' not in json.dumps(packet)
    assert proposer.inference_calls == 1 and (assignment, feedback) == before
    assert not main.server.calls


def test_context_handoff_does_not_count_as_model_inference():
    bridge, main, observer, small, state = bridge_fixture()
    proposer = RehearsalProposer(bridge, InferencePriority())
    proposer.controller.max_input_chars = 1
    result = proposer(state, {'controller': PLAN}, {'scope': 'rehearsal', 'branch_id': 'branch-a'},
                      threading.Event())
    assert result == {'handoff': 'controller_context_budget'}
    assert proposer.inference_calls == 0 and not small.server.calls


def test_optional_wiring_does_not_start_a_provider_or_replace_live_objects():
    bridge, main, observer, small, _ = bridge_fixture()
    planner = SimpleNamespace(client=bridge)
    wire_rehearsal_models(planner, bridge)
    assert isinstance(planner.rehearsal_priority, InferencePriority)
    assert isinstance(planner.rehearsal_proposer, RehearsalProposer)
    assert planner.client is bridge and not any(client.server.calls for client in (main, observer, small))
    without_controller = SimpleNamespace()
    wire_rehearsal_models(without_controller, None)
    assert isinstance(without_controller.rehearsal_priority, InferencePriority)
    assert without_controller.rehearsal_proposer is None


def test_runtime_feedback_carries_the_actual_branch_id_into_adaptive_controller_scope():
    from pandora.rehearsal_runtime import RehearsalService

    bridge, main, observer, small, state = bridge_fixture()
    class Environment:
        rehearsal_capabilities = {'isolated_copy': True, 'reset': True, 'replay': True}
        def __init__(self):
            self.actions, self.children, self.closed = [], [], False
        def reset(self):
            return deepcopy(state)
        def step(self, action, *, request_id):
            self.actions.append((deepcopy(action), request_id))
            return deepcopy(state)
        def create_rehearsal_environment(self):
            child = Environment()
            self.children.append(child)
            return child
        def close(self):
            self.closed = True
    live = Environment()
    service = RehearsalService(live, state, proposer=RehearsalProposer(bridge, InferencePriority()))
    assignment = {'question': 'Does the square remain visible?', 'actions': [{'id': 'inspect'}],
        'expected': 'The square remains visible.', 'max_actions': 3, 'controller': deepcopy(PLAN)}
    try:
        scheduled = service.submit(assignment, state, origin={'decision_id': 'd1', 'frame_id': 'f1'},
                                   cancel=threading.Event())
        assert scheduled['status'] == 'scheduled'
        service._worker.join(3)
        assert not service._worker.is_alive()
        report, = service.drain()
        assert report['status'] == 'completed' and report['adaptive_steps'] == 1
        assert report['controller_calls'] == 1 and report['assignment_mode'] == 'adaptive'
        assert report['branch_actions'] == 2 and report['scope'] == 'rehearsal'
        packet = json.loads(small.server.calls[-1]['messages'][-1]['content'])
        assert packet['feedback']['branch_id'] == report['branch_id']
        assert packet['feedback']['scope'] == 'rehearsal'
        assert packet['planner_guidance']['scope'] == report['branch_id']
        assert packet['feedback']['branch_actions'] == 1
        assert packet['feedback']['remaining_actions'] == 2
        assert packet['feedback']['steps_remaining'] == 1
        guidance = json.loads(packet['planner_guidance']['text'])
        assert guidance['question'] == assignment['question']
        assert guidance['expected'] == assignment['expected']
        assert not live.actions and not live.closed and not main.server.calls
        assert len(live.children) == 1 and live.children[0].closed
    finally:
        service.close()


def test_rehearsal_effort_request_is_scoped_and_preserves_source_controller_policy():
    bridge, main, observer, small, state = bridge_fixture(
        controller_model='qwen4-35b-a3b-q4', effort_mode='auto', effort_level='high')
    proposer = RehearsalProposer(bridge, InferencePriority())
    assert proposer.controller.effort_mode == bridge.controller.effort_mode == 'auto'
    assert proposer.controller.effort_level == bridge.controller.effort_level == 'high'
    assert 'low' in proposer.controller_effort_policy['allowed_requests']
    seen = []
    original = proposer.controller.propose
    def capture(request, cancel, *, is_current):
        seen.append(request.reasoning_effort)
        return original(request, cancel, is_current=is_current)
    proposer.controller.propose = capture
    feedback = {'scope': 'rehearsal', 'branch_id': 'branch-a'}
    assert proposer(state, {'controller': PLAN, 'controller_effort': 'low'}, feedback, threading.Event()) == ACTION
    assert proposer(state, {'controller': PLAN}, dict(feedback, branch_id='branch-b'), threading.Event()) == ACTION
    assert seen == ['low', None]
    assert small.server.efforts == ['low', 'off']
    before = (len(observer.server.calls), len(small.server.calls))
    with pytest.raises(ValueError):
        proposer(state, {'controller': PLAN, 'controller_effort': 'xhigh'}, feedback, threading.Event())
    assert (len(observer.server.calls), len(small.server.calls)) == before
    assert bridge.controller.effort_mode == 'auto' and bridge.controller.effort_level == 'high'
    assert not main.server.calls
