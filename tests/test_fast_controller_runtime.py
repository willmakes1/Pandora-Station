import io
import json
import threading
from copy import copy, deepcopy
from types import SimpleNamespace

from PIL import Image
import pytest

from pandora.fast_controller import ControllerDecision
from pandora.fast_controller_runtime import VisualControllerBridge, visual_observation
from pandora.visual_decision import CachedVisualDecisionAdapter, VisualDecisionError


SCHEMA = {'type': 'object', 'properties': {'id': {'enum': ['inspect', 'activate']}},
          'required': ['id'], 'additionalProperties': False}
GOOD = {'actions': [{'id': 'inspect'}, {'id': 'activate'}],
        'notes': 'Check the visible panel.', 'reason': 'The current panel is available.'}
PLAN = {'goal': 'Check the visible panel.', 'allowed_operations': ['inspect', 'activate'],
        'expected_outcome': 'A confirmed panel state.', 'return_when': ['The panel state is uncertain.'],
        'max_steps': 2}
DELEGATED = dict(GOOD, controller=PLAN)


class Main:
    model_id = 'any-main-model'
    enable_thinking = True
    reasoning_effort = 'high'
    sampling = {'context_size': 98304, 'max_tokens': 0}

    def __init__(self):
        self.calls = []
        self.last_metrics = {}
        self.response = DELEGATED

    def stream_structured_chat(self, model, messages, cancel, *, response_schema):
        self.calls.append(deepcopy(messages))
        yield json.dumps(self.response)
        self.last_metrics = {'agent_output_tokens': 12}


class Perception:
    def __init__(self):
        self.calls = 0

    def observe_messages(self, messages, cancel, *, sampling):
        self.calls += 1
        result = deepcopy(messages)
        result[-1]['content'] = result[-1]['content'][0]['text'] + '\nObserved current panel: inactive.'
        return result, {'agent_vision_observer_calls': 1}


class Controller:
    model_id = 'small-local-model'

    def __init__(self, verdict):
        self.verdict = verdict
        self.requests = []
        self.last_metrics = {}
        self.client = SimpleNamespace(last_metrics={})

    def reset(self):
        pass

    def set_guidance(self, **guidance):
        self.guidance = guidance

    def propose(self, request, cancel, *, is_current):
        assert is_current()
        self.requests.append(request)
        return self.verdict


def make(verdict):
    reasoner, perception, controller = Main(), Perception(), Controller(verdict)
    composed = SimpleNamespace(reasoner=reasoner, perception=perception,
        model_id=reasoner.model_id, observer_id=reasoner.model_id, supports_images=True, sampling=reasoner.sampling,
        enable_thinking=True, reasoning_effort='high')
    bridge = VisualControllerBridge(composed, controller)
    planner = CachedVisualDecisionAdapter(bridge, reasoner.model_id)
    planner.fast_controller_bridge = bridge
    raw = io.BytesIO()
    Image.new('RGBA', (8, 8), 'gray').save(raw, format='PNG')
    frame = {'frame_png': raw.getvalue(), 'width': 8, 'height': 8}
    return planner, bridge, reasoner, perception, controller, frame


def test_shared_observer_priority_covers_only_main_inference():
    from contextlib import contextmanager
    planner, bridge, main, observer, controller, frame = make(ControllerDecision('act', GOOD))
    active = []
    class Priority:
        @contextmanager
        def acquire(self, cancel, *, foreground=False):
            assert foreground and not active
            active.append(True)
            try:
                yield True
            finally:
                active.pop()
    bridge.main.rehearsal_reasoner_priority = Priority()
    original_generate = main.stream_structured_chat
    def generate(*args, **kwargs):
        assert active
        yield from original_generate(*args, **kwargs)
    main.stream_structured_chat = generate
    original_observe = observer.observe_messages
    def observe(*args, **kwargs):
        assert not active
        return original_observe(*args, **kwargs)
    observer.observe_messages = observe
    planner.decide(frame, action_schema=SCHEMA, goal='Inspect the panel.')
    assert main.calls and not active


def test_controller_sequence_uses_current_observation_without_main_generation():
    planner, bridge, main, observer, controller, frame = make(ControllerDecision('act', GOOD))
    planner.decide(frame, action_schema=SCHEMA, goal='Inspect the panel.', notes='Existing public note')
    main.calls.clear()
    observer.calls = 0
    result = planner.decide(frame, action_schema=SCHEMA, goal='Inspect the panel.', notes='Existing public note')
    assert result['actions'] == GOOD['actions']
    assert not main.calls
    assert observer.calls == 1
    request = controller.requests[0]
    assert 'Observed current panel: inactive.' in request.observation
    assert 'data:image' not in request.observation
    assert request.notes == GOOD['notes']
    assert request.objective == PLAN['goal'] and request.require_guidance
    assert json.loads(controller.guidance['text']) == PLAN
    assert planner.last_receipt['fast_controller']['route'] == 'controller'
    assert main.sampling['context_size'] == 98304 and main.reasoning_effort == 'high'


def test_escalation_main_receives_same_current_observation_and_notes():
    planner, bridge, main, observer, controller, frame = make(ControllerDecision('escalate', reason='Need a plan.'))
    planner.decide(frame, action_schema=SCHEMA, goal='Inspect the panel.', notes='Keep this note')
    main.calls.clear()
    observer.calls = 0
    assert planner.decide(frame, action_schema=SCHEMA, goal='Inspect the panel.', notes='Keep this note') == DELEGATED
    assert len(main.calls) == 1 and observer.calls == 1
    content = json.dumps(main.calls[0])
    assert 'Observed current panel: inactive.' in content and 'Keep this note' in content
    assert 'Need a plan.' in content
    assert planner.last_receipt['fast_controller']['route'] == 'main'


def test_invalid_controller_action_reselects_main_once_before_execution():
    invalid = dict(GOOD, actions=[{'id': 'invented'}])
    planner, bridge, main, observer, controller, frame = make(ControllerDecision('act', invalid))
    planner.decide(frame, action_schema=SCHEMA, goal='Inspect the panel.')
    main.calls.clear()
    observer.calls = 0
    assert planner.decide(frame, action_schema=SCHEMA, goal='Inspect the panel.') == DELEGATED
    assert len(controller.requests) == len(main.calls) == 1
    assert observer.calls == 1  # Main retries the exact frozen observer evidence.
    assert planner.last_receipt['metrics']['agent_fcm_escalation'] == 'assignment_operations_rejected'
    assert planner.last_receipt['fast_controller']['route'] == 'main'


def test_cancellation_does_not_fall_back_or_dispatch():
    planner, bridge, main, observer, controller, frame = make(ControllerDecision('act', GOOD))
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(VisualDecisionError, match='cancelled'):
        planner.decide(frame, action_schema=SCHEMA, goal='Inspect.', cancel=cancel)
    assert not main.calls and not controller.requests


def test_effort_copy_shares_routing_but_preserves_original_configuration():
    _, bridge, main, _, _, _ = make(ControllerDecision('act', GOOD))
    request = copy(bridge)
    request.reasoning_effort = 'low'
    request.last_route = 'controller'
    assert bridge.last_route == 'controller'
    assert bridge.reasoning_effort == main.reasoning_effort == 'high'
    bridge.begin_turn('new-session')
    assert request.turn == bridge.turn and request.last_route is None


def test_observation_extraction_keeps_all_observer_evidence_without_host_packet():
    rows = [{'role': 'system', 'content': 'instructions'}, {'role': 'user', 'content':
        '{"goal":"read","notes":"retained separately"}\nCurrent image.\nIMAGE OBSERVATION: {"label":"A"}'}]
    observed = visual_observation(rows)
    assert '"label":"A"' in observed and 'retained separately' not in observed
    assert visual_observation([{'role': 'user', 'content': [{'type': 'image_url'}]}]) is None


def test_new_scope_starts_with_main_reasoner_and_observation():
    planner, bridge, main, observer, controller, frame = make(ControllerDecision('act', GOOD))
    planner.decide(frame, action_schema=SCHEMA, goal='Inspect the panel.')
    assert len(main.calls) == 1 and not controller.requests
    assert planner.last_receipt['fast_controller']['route'] == 'main'
    assert planner.last_receipt['metrics']['agent_fcm_escalation'] == 'initial_main_decision'
    planner.decide(frame, action_schema=SCHEMA, goal='A different objective.')
    assert len(main.calls) == 2 and not controller.requests


def test_observer_failure_keeps_its_stage_and_never_calls_either_reasoner():
    _, bridge, main, observer, controller, _ = make(ControllerDecision('act', GOOD))
    observer.last_metrics = {'agent_failure_stage': 'vision_observer', 'agent_failure_model': 'observer'}
    def fail(*args, **kwargs):
        raise ValueError('observation rejected')
    observer.observe_messages = fail
    with pytest.raises(ValueError, match='observation rejected'):
        list(bridge.stream_structured_chat(main.model_id, [], threading.Event(), response_schema=SCHEMA))
    assert bridge.last_metrics == observer.last_metrics
    assert not main.calls and not controller.requests


def test_controller_residency_precedes_observation_once_without_generation():
    planner, bridge, main, observer, controller, frame = make(ControllerDecision('act', GOOD))
    order = []
    def ready(cancel):
        order.append('resident')
        return True
    controller.prepare_residency = ready
    observe = observer.observe_messages
    def observed(*args, **kwargs):
        order.append('observation')
        return observe(*args, **kwargs)
    observer.observe_messages = observed
    planner.decide(frame, action_schema=SCHEMA, goal='Inspect.')
    assert order == ['resident', 'observation'] and not controller.requests
    planner.decide(frame, action_schema=SCHEMA, goal='Inspect.')
    assert order == ['resident', 'observation', 'observation']


def test_observer_and_controller_progress_carry_source_and_restore_callbacks():
    planner, bridge, main, observer, controller, frame = make(ControllerDecision('act', GOOD))
    events = []
    original = lambda event: None
    source = SimpleNamespace(model_id='local-vision', last_metrics={},
                             generation_progress_callback=original,
                             generation_progress_context={'phase': 'old'}, runtime_status_callback=original)
    observer.observer = source
    observe = observer.observe_messages
    def observed(*args, **kwargs):
        assert source.generation_progress_context['phase'] == 'vision_observer'
        source.runtime_status_callback('Loading vision model')
        return observe(*args, **kwargs)
    observer.observe_messages = observed
    bridge.generation_progress_callback = events.append
    planner.decide(frame, action_schema=SCHEMA, goal='Inspect.')
    assert any(e.get('model') == 'local-vision' and e.get('phase') == 'vision_observer' for e in events)
    assert any(e.get('stage') == 'Loading vision model' for e in events)
    assert source.generation_progress_callback is original
    assert source.runtime_status_callback is original
    assert source.generation_progress_context == {'phase': 'old'}


def test_cancelled_residency_never_enters_vision_or_main():
    planner, bridge, main, observer, controller, frame = make(ControllerDecision('act', GOOD))
    controller.prepare_residency = lambda cancel: (cancel.set() or False)
    cancel = threading.Event()
    with pytest.raises(VisualDecisionError):
        planner.decide(frame, action_schema=SCHEMA, goal='Inspect.', cancel=cancel)
    assert observer.calls == 0 and not main.calls and not controller.requests


def test_no_explicit_assignment_keeps_main_in_control():
    planner, bridge, main, observer, controller, frame = make(ControllerDecision('act', GOOD))
    main.response = GOOD
    for _ in range(3):
        planner.decide(frame, action_schema=SCHEMA, goal='Inspect.')
    assert len(main.calls) == 3 and not controller.requests
    assert bridge.delegation is None


def test_assignment_expires_without_controller_self_escalation():
    planner, bridge, main, observer, controller, frame = make(ControllerDecision('act', GOOD))
    main.response = dict(GOOD, controller=dict(PLAN, max_steps=1))
    for _ in range(3):
        planner.decide(frame, action_schema=SCHEMA, goal='Inspect.')
    assert len(main.calls) == 2 and len(controller.requests) == 1
    assert planner.last_receipt['metrics']['agent_fcm_escalation'] == 'assignment_review_due'


@pytest.mark.parametrize('signal', [
    {'decision_support': {'active_conflict': True}},
    {'decision_support': {'review_causes': ['prediction_mismatch']}},
    {'decision_support': {'local_repeat': True}},
    {'previous_execution': {'status': 'failed'}},
    {'prediction_review': {'needs_review': True}},
    {'repetition_feedback': {'recurring_transitions': [{'count': 3}]}},
])
def test_existing_review_signals_return_control_before_fcm_inference(signal):
    planner, bridge, main, observer, controller, frame = make(ControllerDecision('act', GOOD))
    planner.decide(frame, action_schema=SCHEMA, goal='Inspect.')
    prepare = bridge.prepare
    def reviewed(data, **kwargs):
        data.update({k: v for k, v in signal.items() if k != 'decision_support'})
        kwargs['decision_support'] = signal.get('decision_support', {})
        prepare(data, **kwargs)
    bridge.prepare = reviewed
    planner.decide(frame, action_schema=SCHEMA, goal='Inspect.')
    assert len(main.calls) == 2 and not controller.requests


def test_controller_notes_do_not_replace_main_memory_and_compact_claims_are_shared():
    local = dict(GOOD, notes='Unverified controller observation.')
    planner, bridge, main, observer, controller, frame = make(ControllerDecision('act', local))
    planner.decide(frame, action_schema=SCHEMA, goal='Inspect.')
    prepare = bridge.prepare
    def memory(data, **kwargs):
        data['working_memory'] = {'items': [{'id': 'b1', 'text': 'Detailed claim'}],
            'supported_context': {'items': [{'id': 'b2', 'text': 'Compact retained claim'}]}}
        prepare(data, **kwargs)
    bridge.prepare = memory
    result = planner.decide(frame, action_schema=SCHEMA, goal='Inspect.')
    assert result['notes'] == GOOD['notes']
    assert bridge.controller_notes == local['notes']
    assert {row['id'] for row in controller.requests[-1].beliefs} == {'b1', 'b2'}


def test_native_main_keeps_original_pixels_without_duplicate_observer_generation():
    planner, bridge, main, observer, controller, frame = make(ControllerDecision('escalate', reason='Need review.'))
    main.supports_images = True
    planner.decide(frame, action_schema=SCHEMA, goal='Inspect.')
    assert observer.calls == 0 and 'data:image/png;base64,' in json.dumps(main.calls[0])
    planner.decide(frame, action_schema=SCHEMA, goal='Inspect.')
    assert observer.calls == 1 and len(controller.requests) == 1
    handoff = json.dumps(main.calls[-1])
    assert 'data:image/png;base64,' in handoff and 'Observed current panel: inactive.' in handoff
    assert 'Need review.' in handoff
    assert 'data:image/' not in json.dumps(controller.requests[-1].observation)


def test_selected_external_observer_is_preserved_for_image_capable_main():
    planner, bridge, main, observer, controller, frame = make(ControllerDecision('act', GOOD))
    main.supports_images = True
    bridge.main.observer_id = 'separate-reader'
    planner.decide(frame, action_schema=SCHEMA, goal='Inspect.')
    assert observer.calls == 1
    assert 'data:image/' not in json.dumps(main.calls[0])


def test_pending_comparison_is_delegated_but_not_a_failed_expectation():
    planner, bridge, main, observer, controller, frame = make(ControllerDecision('act', GOOD))
    planner.decide(frame, action_schema=SCHEMA, goal='Inspect.')
    prepare = bridge.prepare
    def pending(data, **kwargs):
        data['prediction_review'] = {'needs_review': True, 'items': [
            {'review_state': 'pending', 'execution_complete': True, 'unresolved_belief_ids': []}]}
        kwargs['decision_support'] = {'pending': True, 'review_causes': ['pending_prediction']}
        prepare(data, **kwargs)
    bridge.prepare = pending
    planner.decide(frame, action_schema=SCHEMA, goal='Inspect.')
    assert len(main.calls) == 1 and len(controller.requests) == 1


def test_deferred_memory_cannot_authorize_controller_assignment():
    _, bridge, _, _, controller, _ = make(ControllerDecision('act', GOOD))
    bridge.begin_turn('task')
    bridge.prepare({'action_schema': SCHEMA})
    bridge.last_route = 'main'
    bridge.accept(DELEGATED, {'deferred_memory': {'needs_review': True}})
    assert bridge.delegation is None and not hasattr(controller, 'guidance')


def test_required_rehearsal_preserves_valid_delegation_until_review():
    planner, bridge, main, observer, controller, frame = make(ControllerDecision('act', GOOD))
    planner.rehearsal_enabled = planner.rehearsal_required = True
    planner.rehearsal_context = {'status': {'status': 'idle'}}
    rehearsal = {'question': 'Does inspecting leave the panel available?',
                 'actions': [{'id': 'inspect'}], 'expected': 'The panel remains available.', 'max_actions': 1}
    main.response = dict(DELEGATED, rehearsal=rehearsal)
    for _ in range(3):
        planner.decide(frame, action_schema=SCHEMA, goal='Inspect.')
    assert len(main.calls) == 1 and len(controller.requests) == 2
    assert planner.last_receipt['fast_controller']['route'] == 'controller'
    planner.decide(frame, action_schema=SCHEMA, goal='Inspect.')
    assert len(main.calls) == 2 and len(controller.requests) == 2
    assert planner.last_receipt['metrics']['agent_fcm_escalation'] == 'assignment_review_due'


def test_delegated_rehearsal_turn_still_checks_custom_schema(monkeypatch):
    from pandora import harness_templates
    planner, bridge, main, observer, controller, frame = make(ControllerDecision('act', GOOD))
    planner.rehearsal_enabled = planner.rehearsal_required = True
    planner.rehearsal_context = {'capacity': {'maximum': 2, 'active': 0, 'available': 2}}
    main.response = dict(DELEGATED, rehearsal={
        'question': 'Does the panel remain available?', 'actions': [{'id': 'inspect'}],
        'expected': 'The panel remains available.', 'max_actions': 1})
    planner.decide(frame, action_schema=SCHEMA, goal='Inspect.')
    monkeypatch.setattr(harness_templates, 'compile_schema', lambda schema: {
        'allOf': [schema, {'properties': {'actions': {'maxItems': 1}}}]})
    main.response = dict(main.response, actions=[{'id': 'inspect'}])
    result = planner.decide(frame, action_schema=SCHEMA, goal='Inspect.')
    assert result['actions'] == [{'id': 'inspect'}]
    assert len(controller.requests) == 1 and len(main.calls) == 2
    assert bridge.last_route == 'main'
    assert planner.last_receipt['fast_controller']['rejected']


def test_required_rehearsal_remains_required_after_controller_handoff():
    planner, bridge, main, observer, controller, frame = make(
        ControllerDecision('escalate', reason='Uncertain current panel.'))
    planner.rehearsal_enabled = planner.rehearsal_required = True
    planner.rehearsal_context = {'status': {'status': 'idle'}}
    rehearsal = {'question': 'Does inspecting leave the panel available?',
                 'actions': [{'id': 'inspect'}], 'expected': 'The panel remains available.', 'max_actions': 1}
    main.response = dict(DELEGATED, rehearsal=rehearsal)
    planner.decide(frame, action_schema=SCHEMA, goal='Inspect.')
    main.response = GOOD
    with pytest.raises(VisualDecisionError, match='rehearsal assignment'):
        planner.decide(frame, action_schema=SCHEMA, goal='Inspect.')
    assert len(main.calls) == 2 and len(controller.requests) == 1
    assert bridge.last_route == 'main'


@pytest.mark.parametrize('result', ['observed', 'inconclusive', 'matched'])
def test_completed_rehearsal_findings_wait_for_bounded_delegation_review(result):
    planner, bridge, main, observer, controller, frame = make(ControllerDecision('act', GOOD))
    planner.decide(frame, action_schema=SCHEMA, goal='Inspect.')
    report = {'status': 'completed', 'completed': True, 'result': result,
              'measurement': {'result': 'inconclusive' if result != 'matched' else 'matched'},
              'request_id': 'branch-one', 'question': 'Is the panel available?'}
    prepare = bridge.prepare
    def with_report(data, **kwargs):
        data['rehearsal'] = {'assignment_required': True, 'reports': [deepcopy(report)]}
        prepare(data, **kwargs)
    bridge.prepare = with_report
    for _ in range(2):
        planner.decide(frame, action_schema=SCHEMA, goal='Inspect.')
    assert len(main.calls) == 1 and len(controller.requests) == 2
    assert bridge.data['rehearsal']['reports'] == [report]
    planner.decide(frame, action_schema=SCHEMA, goal='Inspect.')
    assert len(main.calls) == 2 and len(controller.requests) == 2
    assert planner.last_receipt['metrics']['agent_fcm_escalation'] == 'assignment_review_due'


@pytest.mark.parametrize('report', [
    {'status': 'completed', 'completed': True, 'result': 'mismatched'},
    {'status': 'completed', 'completed': True, 'result': 'inconclusive',
     'measurement': {'result': 'mismatched'}},
    {'status': 'completed', 'completed': True, 'result': 'inconclusive',
     'model_assessment': {'handoff': 'Uncertain observation.'}},
    {'status': 'checkpoint', 'completed': False, 'result': 'inconclusive'},
    {'status': 'error', 'completed': False, 'result': 'inconclusive'},
    {'status': 'invalid', 'completed': False, 'result': 'inconclusive'},
    {'status': 'completed', 'completed': False, 'result': 'inconclusive'},
    {},
])
def test_rehearsal_failure_or_uncertainty_still_returns_to_main(report):
    planner, bridge, main, observer, controller, frame = make(ControllerDecision('act', GOOD))
    planner.decide(frame, action_schema=SCHEMA, goal='Inspect.')
    prepare = bridge.prepare
    def with_report(data, **kwargs):
        data['rehearsal'] = {'reports': [deepcopy(report)]}
        prepare(data, **kwargs)
    bridge.prepare = with_report
    planner.decide(frame, action_schema=SCHEMA, goal='Inspect.')
    assert len(main.calls) == 2 and not controller.requests
    assert planner.last_receipt['metrics']['agent_fcm_escalation'] == 'rehearsal_report_ready'


@pytest.mark.parametrize('effort', ['off', 'low'])
def test_controller_receipt_uses_its_effort_not_the_main_effort(effort):
    planner, bridge, main, observer, controller, frame = make(ControllerDecision('act', GOOD))
    planner.decide(frame, action_schema=SCHEMA, goal='Inspect.')
    controller.last_metrics = {'agent_fcm_reasoning_effort': effort}
    planner.decide(frame, action_schema=SCHEMA, goal='Inspect.')
    assert planner.last_receipt['metrics']['agent_visual_thinking_enabled'] is (effort != 'off')
    assert planner.last_receipt['thinking_enabled'] is (effort != 'off')
    assert main.reasoning_effort == bridge.reasoning_effort == 'high'
