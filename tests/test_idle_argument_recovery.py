"""Cheap corrections require host proof of validation before plan acceptance."""
from copy import deepcopy
import json
import os
from threading import Event, RLock
from types import SimpleNamespace

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import pytest
from PyQt6.QtCore import QObject
from PyQt6.QtWidgets import QApplication

from pandora.contract_validation import ArgumentValidationError, validate_contract
from pandora.conversation_tools import ConversationToolError
from pandora.goal_review import preexecution_argument_rejection, review_context
from pandora.idle_runtime import IdleCoordinator, _argument_preflight_diagnostic, _plan_rejection_feedback
from pandora.reflection import ReflectionError


def test_rejected_multiple_outputs_prompt_for_single_object():
    diagnostic = {'category': 'invalid_json', 'syntax_issue': 'extra_data', 'token_kind': 'open_object'}
    row = {'id': 'failed', 'status': 'failed', 'result': {'planner_rejection': {'response_validation': diagnostic}}}
    feedback = _plan_rejection_feedback(row)
    assert 'single object' in feedback['recovery']
    assert feedback['response_validation'] == diagnostic


def argument_error():
    return ArgumentValidationError('Expected a lowercase SHA-256 hash.', validator='project_request',
                                   path='parameters.payload.expected_sha256')


def recorded_failure():
    return {'id': 'rejected', 'run_token': 'run', 'status': 'failed', 'plan': None, 'context': {},
        'result': {'planner_rejection': {
            'provenance': 'assistant_generated_untrusted_diagnostic',
            'reason': 'Expected a lowercase SHA-256 hash.', 'output_excerpt': '', 'truncated': False,
            'argument_validation': dict(argument_error().diagnostic(), plan_accepted=False, action_executed=False)}}}


def assessed_goal():
    agenda = {'id': 'goal', 'source': 'user', 'text': 'Build and check a useful local app.'}
    context = {'source_messages': [{'id': 'request', 'role': 'user', 'content': agenda['text']}]}
    key = review_context(agenda, context, [], [])['context_key']
    saved = {'id': 'assessed', 'status': 'completed', 'context': {'goal_assessment': {
        'agenda_id': 'goal', 'context_key': key, 'choice': 'keep',
        'reason': 'Continue the accepted project.', 'evidence_ids': []}}}
    return agenda, context, saved


@pytest.mark.parametrize('wrapper', [None, ReflectionError, ConversationToolError])
def test_only_pure_contract_type_and_known_wrappers_classify(wrapper):
    error = argument_error()
    if wrapper:
        wrapped = wrapper('Public validation failed.')
        wrapped.__cause__ = error
        error = wrapped
    assert _argument_preflight_diagnostic(error) == argument_error().diagnostic()


@pytest.mark.parametrize('kind', [ValueError, RuntimeError, PermissionError, FileNotFoundError])
def test_prose_attributes_and_runtime_cause_chains_cannot_claim_preflight(kind):
    error = kind('Expected a lowercase SHA-256 hash.')
    error.argument_validation = argument_error().diagnostic()
    error.__cause__ = argument_error()
    assert _argument_preflight_diagnostic(error) is None


def test_registry_contract_retains_valueerror_compatibility_and_exact_field():
    with pytest.raises(ValueError) as caught:
        validate_contract({'limit': 'bad'}, {'type': 'object', 'properties': {'limit': {'type': 'integer'}}})
    assert isinstance(caught.value, ArgumentValidationError)
    assert caught.value.diagnostic()['path'] == 'parameters.limit'
    assert 'bad' not in json.dumps(caught.value.diagnostic())


def test_argument_rejection_keeps_goal_and_field_evidence_without_mutation():
    agenda, context, saved = assessed_goal()
    failed = recorded_failure()
    original = deepcopy(failed)
    state = review_context(agenda, context, [failed, saved], [])
    assert not state['due'] and state['continue_current_goal']
    assert state['recent_experience'][0]['status'] == 'failed'
    feedback = _plan_rejection_feedback(failed)
    assert feedback['argument_validation']['path'] == 'parameters.payload.expected_sha256'
    assert feedback['argument_validation']['action_executed'] is False
    assert feedback['reason'] == failed['result']['planner_rejection']['reason']
    assert feedback['full_evidence']['parameters']['id'] == failed['id']
    assert feedback['recovery'].startswith('No action executed.')
    assert failed == original
    changed = deepcopy(context)
    changed['source_messages'].append({'id': 'new', 'role': 'user', 'content': 'Change the objective.'})
    assert review_context(agenda, changed, [failed, saved], [])['due']


@pytest.mark.parametrize('change', ['accepted', 'executed', 'missing_execution_flag', 'claimed_source',
                                   'runtime_phase', 'unknown_validator', 'cancelled', 'plan', 'no_receipt'])
def test_uncertain_or_execution_failure_still_reassesses(change):
    agenda, context, saved = assessed_goal()
    failed = recorded_failure()
    detail = failed['result']['planner_rejection']['argument_validation']
    if change == 'accepted': detail['plan_accepted'] = True
    elif change == 'executed': detail['action_executed'] = True
    elif change == 'missing_execution_flag': del detail['action_executed']
    elif change == 'claimed_source': detail['source'] = 'model_claim'
    elif change == 'runtime_phase': detail['phase'] = 'execution'
    elif change == 'unknown_validator': detail['validator'] = 'permission_check'
    elif change == 'cancelled': failed['status'] = 'cancelled'
    elif change == 'plan': failed['plan'] = {'action': 'mini_task'}
    else: failed['result'] = {}
    assert not preexecution_argument_rejection(failed)
    assert review_context(agenda, context, [failed, saved], [])['due']


class FailureRecorder(IdleCoordinator):
    def __init__(self):
        QObject.__init__(self)
        self.row = {'id': 'failed', 'run_token': 'run', 'status': 'running', 'plan': None, 'result': {}}
        self.activity = deepcopy(self.row)
        self.cancel = Event()
        self.closed = False
        self.events, self.runtime_failures = [], []
        self.engine = SimpleNamespace(_lock=RLock(), fail=lambda *a, **kw: self.runtime_failures.append(a))
        def transition(identifier, **changes):
            self.row.update({key: value for key, value in changes.items() if key != 'now'})
        self.controller = SimpleNamespace(window=SimpleNamespace(),
            memory=SimpleNamespace(get_activity=lambda identifier: self.row, transition_activity=transition),
            emit=lambda kind, **kw: self.events.append({'type': kind, **kw}))


@pytest.fixture
def recorder():
    app = QApplication.instance() or QApplication([])
    value = FailureRecorder()
    yield value
    value.deleteLater()
    app.processEvents()


def test_planning_failure_persists_proof_of_no_execution(recorder):
    wrapper = ReflectionError('Contract rejected.')
    wrapper.__cause__ = argument_error()
    recorder._fail(recorder.activity, recorder.cancel, wrapper, planning_output='')
    assert preexecution_argument_rejection(recorder.row)
    assert recorder.row['result']['planner_rejection']['output_excerpt'] == ''
    assert not recorder.runtime_failures
    assert recorder.events[-1]['idle_id'] == 'failed'


def test_idle_rejection_scopes_correction_to_same_task_and_exact_tool(recorder):
    from pandora.routing_effort import rejected_selection, same_rejected_selection
    from pandora.conversation import LocalServiceError
    from pandora.generation_diagnostics import private_generation_scope, record_structured_result
    metadata = dict(phase='idle_agenda_arguments', task_id='a', action='mini_task',
                    operation='project', payload_mode='save', argument_recovery=True)
    error = LocalServiceError('Invalid response', failure_kind='response_format')
    error.response_validation = dict(category='invalid_json', phase='parse',
                                     protocol_mismatch='empty_public_output')
    client = SimpleNamespace(last_metrics={}, generation_progress_context=metadata)
    with private_generation_scope():
        record_structured_result(client, error=error, schema={})
    recorder.row['harness_work_item_id'] = 'a'
    recorder._fail(recorder.activity, recorder.cancel, error, planning_output='')
    feedback = _plan_rejection_feedback(recorder.row)
    assert 'Change method' in feedback['recovery']
    context = dict(last_plan_rejection=feedback)
    assert same_rejected_selection(context, metadata)
    for key, value in (('task_id','b'), ('action','read_self'), ('operation','research'),
                       ('payload_mode','launch')):
        assert not same_rejected_selection(context, dict(metadata, **{key: value}))
    assert not same_rejected_selection(dict(context, user_updates=[{}]), metadata)
    assert not same_rejected_selection({'last_plan_rejection': {'reason': str(metadata)}}, metadata)
    assert not rejected_selection(dict(metadata, phase='route'), error.response_validation)
    assert not rejected_selection(metadata, {'category': 'incomplete'})
    recorder.row['plan'] = {'action': 'mini_task'}
    assert 'rejected_selection' not in _plan_rejection_feedback(recorder.row)


@pytest.mark.parametrize('state', ['accepted', 'other_run', 'completed'])
def test_durable_activity_state_overrules_stale_worker_snapshot(recorder, state):
    if state == 'accepted': recorder.row['plan'] = {'action': 'mini_task'}
    elif state == 'other_run': recorder.row['run_token'] = 'new-run'
    else: recorder.row['status'] = 'completed'
    recorder._fail(recorder.activity, recorder.cancel, argument_error(), planning_output='')
    assert 'argument_validation' not in recorder.row['result']['planner_rejection']


def test_runtime_typed_error_never_gets_planning_exemption(recorder):
    recorder._fail(recorder.activity, recorder.cancel, argument_error())
    assert recorder.runtime_failures
    assert recorder.row['result'] == {}


def test_typed_feedback_reaches_compact_next_operation_arguments():
    from pandora.idle_agenda import agenda_step
    agenda, context, saved = assessed_goal()
    failure = recorded_failure()
    context['last_plan_rejection'] = _plan_rejection_feedback(failure)
    context['goal_reconsideration'] = review_context(agenda, context, [failure, saved], [])
    class Client:
        supports_operation_routes = True
        supports_payload_mode_routes = True
        sampling = {'context_size': 65536}
        def stream_route_summary(self, *args, **kwargs):
            raise AssertionError('The existing goal should use the cheap continuation route.')
        def stream_goal_assessment(self, *args, **kwargs):
            raise AssertionError('Argument rejection must not reassess the saved valid goal.')
        def stream_route(self, model, messages, cancel, actions):
            yield 'vm_project'
    phases = []
    result = agenda_step(Client(), 'fixture', [{'role': 'system', 'content': 'Plan using saved evidence.'},
        {'role': 'user', 'content': json.dumps({'agenda': agenda, 'context': context})}],
        Event(), ['mini_task', 'read_self', 'wait'], lambda phase, messages: phases.append((phase, messages)))
    assert result is not None
    prepared, selected = result
    assert selected.operation == 'project'
    assert not any(phase == 'goal_assessment' for phase, _ in phases)
    encoded = json.dumps(prepared)
    assert 'parameters.payload.expected_sha256' in encoded and 'No action executed.' in encoded
