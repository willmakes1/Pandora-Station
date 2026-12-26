"""Session chaining and tool admission without live models, guests or graph writes."""
from copy import deepcopy
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from pandora.conversation import LocalServiceError
from pandora.visual_decision import VisualDecisionError, VisualInferenceError
from pandora.visual_interaction import VisualSession, VisualInteractionService
from pandora.mini_task_contract import validate_mini_task, HOST_ONLY_OPERATIONS
from tests.test_visual_decision import frame, ACTION_SCHEMA, VALID


class Environment:
    def __init__(self, *args, **kwargs):
        self.actions, self.closed, self.reset_count = [], False, 0
        self.current = {'observation':frame(), 'observation_frames':[frame()], 'action_schema':deepcopy(ACTION_SCHEMA),
                        'terminal':False, 'outcome':'running', 'levels_completed':99, 'secret':'not model input'}
        self.current['action_schema']['oneOf'].append({'type':'object','properties':{'id':{'const':'RESET'}},
                                                      'required':['id'],'additionalProperties':False})

    def reset(self):
        self.reset_count += 1
        return deepcopy(self.current)

    def step(self, action, request_id):
        self.actions.append((action, request_id))
        self.current['observation'] = frame((4,5,6,255))
        self.current['observation_frames'] = [self.current['observation']]
        return deepcopy(self.current)

    def close(self):
        self.closed = True


class Planner:
    model_id = 'fixture'
    limits = SimpleNamespace(recent_actions=8)
    last_receipt = {'metrics':{'agent_prompt_tokens':10}}

    def __init__(self):
        self.calls = []
        self.fail = self.stop = False
        self.action = {'id':'ACTION1'}

    def decide(self, observation, **kwargs):
        self.calls.append((deepcopy(observation), {k:deepcopy(v) for k,v in kwargs.items() if k!='cancel'}))
        if self.fail:
            raise VisualDecisionError('Invalid action schema.')
        if self.stop:
            kwargs['cancel'].set()
        return dict(VALID, action=self.action)


def test_session_uses_only_pixels_actions_own_notes_and_counts_accepted_steps():
    environment, planner = Environment(), Planner()
    session = VisualSession(environment, planner)
    assert session.start()['levels_completed'] == 99
    assert session.total_actions == session.resets == 0
    first = session.step(threading.Event())
    assert session.moves == session.total_actions == 1
    assert session.notes == VALID['notes']
    obs, data = planner.calls[0]
    assert set(obs) == {'frame_png','width','height'}
    assert set(data) == {'goal','action_schema','recent','notes','correction','observation_frames'}
    assert data['notes'] == '' and data['recent'] == []
    planner.action = {'id':'RESET'}
    session.step(threading.Event())
    assert session.moves == 1 and session.resets == 1 and session.total_actions == 2
    assert planner.calls[1][1]['notes'] == VALID['notes']
    assert planner.calls[1][1]['recent'][0]['action'] == {'id':'ACTION1'}
    assert environment.actions[0][1] != environment.actions[1][1]
    assert first['inference_seconds'] >= 0 and first['environment_seconds'] >= 0
    session.close(); session.close()
    assert environment.closed


def test_invalid_decision_retains_frame_then_carries_only_format_correction():
    environment, planner = Environment(), Planner()
    session = VisualSession(environment, planner)
    session.start()
    original = deepcopy(session.state)
    planner.fail = True
    with pytest.raises(VisualDecisionError): session.step(threading.Event())
    assert not environment.actions and session.state == original and session.invalid_decisions == 1
    planner.fail = False
    session.step(threading.Event())
    assert planner.calls[-1][1]['correction'] == 'Invalid action schema.'
    assert session.correction == '' and session.total_actions == 1


def test_cancellation_after_decision_has_no_action_or_notes_change():
    environment, planner = Environment(), Planner()
    session = VisualSession(environment, planner)
    session.start()
    planner.stop = True
    assert session.step(threading.Event()) is None
    assert not environment.actions and session.notes == '' and session.total_actions == 0
    cancelled = threading.Event(); cancelled.set()
    assert session.step(cancelled) is None
    assert len(planner.calls) == 1 and session.invalid_decisions == 0


def test_planner_disconnect_keeps_committed_state_notes_and_execution_for_next_decision():
    environment, planner = Environment(), Planner()
    session = VisualSession(environment, planner)
    session.start()
    session.step(threading.Event())
    original = deepcopy((session.state, session.notes, session.recent, session.last_execution))
    original_decide = planner.decide
    failure = LocalServiceError('Connection reset by local inference server.')
    failure.native_runtime_diagnostic = {'id':'crash1', 'path':'diagnostics/crash1.json',
        'event':'unexpected_exit', 'exit_code':1, 'exit_code_hex':'0x00000001', 'raw_log':'private'}
    planner.decide = Mock(side_effect=failure)
    with pytest.raises(VisualInferenceError) as caught:
        session.step(threading.Event())
    assert caught.value.__cause__ is failure
    assert caught.value.native_runtime_diagnostic['id'] == 'crash1'
    assert 'raw_log' not in caught.value.native_runtime_diagnostic
    assert (session.state, session.notes, session.recent, session.last_execution) == original
    assert session.transport_failures == 1 and session.invalid_decisions == 0
    assert len(environment.actions) == session.total_actions == 1 and not session._uncertain
    assert environment.reset_count == 1 and not environment.closed
    planner.decide = original_decide
    session.step(threading.Event())
    assert planner.calls[-1][1]['notes'] == original[1]
    assert planner.calls[-1][1]['execution'] == original[3]
    assert len(environment.actions) == session.total_actions == 2 and environment.reset_count == 1


def test_cancelled_planner_disconnect_has_no_failure_or_action():
    environment, planner, cancel = Environment(), Planner(), threading.Event()
    def fail(*args, **kwargs):
        cancel.set()
        raise LocalServiceError('Cancelled connection.')
    planner.decide = fail
    session = VisualSession(environment, planner)
    session.start()
    assert session.step(cancel) is None
    assert session.transport_failures == session.invalid_decisions == session.total_actions == 0


@pytest.mark.parametrize('kind', ['provider_finish', 'async_cancel'])
def test_typed_planner_cancellation_sets_stop_without_failure_or_action(kind):
    from asyncio import CancelledError
    from pandora.conversation import LocalGenerationError
    environment, planner, cancel = Environment(), Planner(), threading.Event()
    error = CancelledError() if kind == 'async_cancel' else LocalGenerationError('Stop', finish_reason='cancelled')
    planner.decide = Mock(side_effect=error)
    session = VisualSession(environment, planner)
    session.start()
    assert session.step(cancel) is None and cancel.is_set()
    assert session.inference_failures == session.transport_failures == session.invalid_decisions == session.total_actions == 0


def test_local_service_error_from_environment_is_uncertain_and_never_reclassified():
    environment, planner = Environment(), Planner()
    environment.step = Mock(side_effect=LocalServiceError('Action acknowledgement lost.'))
    session = VisualSession(environment, planner)
    session.start()
    with pytest.raises(LocalServiceError, match='acknowledgement lost'):
        session.step(threading.Event())
    assert session._uncertain and session.transport_failures == 0
    with pytest.raises(RuntimeError, match='unavailable'):
        session.step(threading.Event())
    assert environment.step.call_count == 1 and len(planner.calls) == 1


def test_unknown_environment_failure_blocks_stale_replay_and_close_does_not_hide_results():
    environment, planner = Environment(), Planner()
    environment.step = Mock(side_effect=RuntimeError('Transport lost.'))
    environment.close = Mock(side_effect=OSError('Already closed.'))
    session = VisualSession(environment, planner)
    session.start()
    with pytest.raises(RuntimeError,match='Transport lost'): session.step(threading.Event())
    with pytest.raises(RuntimeError,match='unavailable'): session.step(threading.Event())
    assert len(planner.calls) == 1
    session.close()
    assert session.close_error == 'Already closed.'


class SequencePlanner(Planner):
    def __init__(self, count=3):
        super().__init__()
        self.count = count

    def decide(self, observation, **kwargs):
        super().decide(observation, **kwargs)
        return {'actions':[{'id':'ACTION1'} for _ in range(self.count)], 'notes':'Planned inputs; inspect afterward.',
                'reason':'Use a chosen sequence before the next observation.'}


def test_sequence_uses_one_inference_counts_every_action_and_keeps_all_actual_frames():
    environment, planner = Environment(), SequencePlanner()
    session = VisualSession(environment, planner)
    session.start()
    detail = session.step(threading.Event())
    assert len(planner.calls) == 1 and session.moves == session.total_actions == 3
    assert environment.reset_count == 1 and session.resets == 0
    assert len(detail['sequence_receipts']) == 3
    assert [r['moves'] for r in detail['sequence_receipts']] == [1,2,3]
    assert all('observation_frames' in r['state'] for r in detail['sequence_receipts'])
    assert detail['sequence']['completed'] == 3 and detail['sequence']['remaining_actions'] == []
    session.step(threading.Event())
    assert planner.calls[-1][1]['execution']['completed'] == 3


@pytest.mark.parametrize('stage_changes', [False, True])
def test_environment_stage_checkpoint_requires_fresh_decision_without_leaking_metadata(stage_changes):
    environment, planner = Environment(), SequencePlanner()
    environment.current['observation_epoch'] = 'workspace-a'
    original_step = environment.step

    def step(action, request_id):
        state = original_step(action, request_id)
        if stage_changes:
            environment.current['observation_epoch'] = state['observation_epoch'] = 'workspace-b'
        return state

    environment.step = step
    session = VisualSession(environment, planner)
    initial = deepcopy(session.start())
    detail = session.step(threading.Event())
    completed = 1 if stage_changes else 3
    assert session.state['action_schema'] == initial['action_schema']
    assert detail['sequence']['status'] == ('checkpoint' if stage_changes else 'completed')
    assert detail['sequence']['completed'] == detail['sequence']['next_index'] == completed
    assert detail['sequence']['remaining_actions'] == [{'id': 'ACTION1'}] * (3 - completed)
    assert len(detail['sequence_receipts']) == len(environment.actions) == completed
    assert environment.reset_count == 1 and session.resets == session.invalid_decisions == 0
    assert len(planner.calls) == 1

    observed = deepcopy(session.state['observation'])
    assert observed != initial['observation']
    planner.count = 1  # Fresh choice, never automatic replay of the old tail.
    session.step(threading.Event())
    assert len(planner.calls) == 2 and len(environment.actions) == completed + 1
    observation, data = planner.calls[-1]
    assert observation == observed
    assert data['execution']['completed'] == completed
    assert data['execution']['remaining_actions'] == detail['sequence']['remaining_actions']
    assert data['sequence_checkpoint']['after_observation'] == observed
    for hidden in ('observation_epoch', 'workspace-a', 'workspace-b', 'levels_completed', 'secret'):
        assert hidden not in repr(planner.calls)


@pytest.mark.parametrize('change_after_checkpoint', [False, True])
def test_batch_reuses_schema_validator_without_missing_late_control_changes(change_after_checkpoint):
    from pandora.visual_decision import _validator
    environment, planner = Environment(), SequencePlanner()
    session = VisualSession(environment, planner)
    session.start()
    if change_after_checkpoint:
        def change_controls():
            # Simulate a caller changing controls after the post-action check.
            # ACTION1 remains valid; a newly changed interface still needs an
            # observation before the rest of the old plan may execute.
            session.state['action_schema'] = {
                'type': 'object', 'properties': {'id': {'const': 'ACTION1'}},
                'required': ['id'], 'additionalProperties': False}
        session.checkpoint_callback = change_controls
    with patch('pandora.visual_decision._validator', wraps=_validator) as compile_schema:
        detail = session.step(threading.Event())
    assert compile_schema.call_count == 1
    completed = 1 if change_after_checkpoint else 3
    assert len(environment.actions) == session.total_actions == completed
    assert detail['sequence']['completed'] == detail['sequence']['next_index'] == completed
    assert len(detail['sequence']['remaining_actions']) == 3 - completed
    assert detail['sequence']['status'] == ('error' if change_after_checkpoint else 'completed')
    assert not session._uncertain and environment.reset_count == 1


@pytest.mark.parametrize('stop_kind', ['terminal', 'controls', 'cancel'])
def test_sequence_stops_early_on_known_execution_boundaries_without_replaying(stop_kind):
    environment, planner, cancel = Environment(), SequencePlanner(), threading.Event()
    original = environment.step
    def step(action, request_id):
        state = original(action, request_id)
        if stop_kind == 'terminal':
            state.update(terminal=True,outcome='win')
        elif stop_kind == 'controls':
            state['action_schema'] = {'type':'object','properties':{'id':{'const':'ACTION2'}},
                                      'required':['id'],'additionalProperties':False}
        else:
            cancel.set()
        return state
    environment.step = step
    session = VisualSession(environment, planner)
    session.start()
    detail = session.step(cancel)
    assert len(environment.actions) == len(detail['sequence_receipts']) == 1
    assert detail['sequence']['completed'] == 1 and len(detail['sequence']['remaining_actions']) == 2
    assert session.total_actions == 1 and session.resets == 0 and environment.reset_count == 1
    assert len(planner.calls) == 1


def test_partial_transport_failure_retains_committed_prefix_and_blocks_replay():
    environment, planner = Environment(), SequencePlanner()
    original = environment.step
    def step(action, request_id):
        if environment.actions:
            raise RuntimeError('Second action acknowledgement lost.')
        return original(action, request_id)
    environment.step = step
    session = VisualSession(environment, planner)
    session.start()
    with pytest.raises(RuntimeError,match='acknowledgement lost'):
        session.step(threading.Event())
    assert session.moves == 1 and len(session.last_sequence_receipts) == 1
    assert session.last_execution['completed'] == 1
    with pytest.raises(RuntimeError,match='unavailable'):
        session.step(threading.Event())
    assert len(planner.calls) == len(environment.actions) == 1
    assert session.export_learning_checkpoint() is None


def test_long_sequence_retains_batch_start_all_accepted_actions_and_cumulative_omissions():
    environment, planner = Environment(), Planner()
    actual = ([{'id':'ACTION1'}]*9 + [{'id':'ACTION6', 'x':3, 'y':7}]*6
              + [{'id':'ACTION6', 'x':4, 'y':7}]*8 + [{'id':'ACTION1'}])
    original_decide, original_step = planner.decide, environment.step
    def decide(observation, **kwargs):
        result = original_decide(observation, **kwargs)
        return {'actions':deepcopy(actual), 'notes':result['notes'], 'reason':result['reason']}
    def step(action, request_id):
        state = original_step(action, request_id)
        state['observation'] = frame((len(environment.actions), 0, 0, 255))
        state['observation_frames'] = [state['observation']]
        return state
    planner.decide, environment.step = decide, step
    session = VisualSession(environment, planner)
    initial = deepcopy(session.start()['observation'])
    session.step(threading.Event())
    assert len(session.recent) == 8 and session.total_actions == 24
    final = deepcopy(session.state['observation'])
    planner.decide = original_decide
    session.step(threading.Event())
    observation, data = planner.calls[-1]
    checkpoint = data['sequence_checkpoint']
    assert checkpoint['before_observation'] == initial
    assert checkpoint['after_observation'] == observation == final
    assert data['recent'][-1]['observation'] == frame((23,0,0,255))
    expanded = [r['action'] for r in checkpoint['executed_action_runs'] for _ in range(r['count'])]
    assert expanded == actual and len(checkpoint['executed_action_runs']) == 4
    assert data['history_actions_omitted'] == 16
    assert data['execution']['completed'] == 24
    session.step(threading.Event())
    assert planner.calls[-1][1]['history_actions_omitted'] == 17


def test_learning_checkpoint_carries_terminal_feedback_with_no_tail_replay_and_is_detached():
    environment, planner = Environment(), SequencePlanner()
    original_step = environment.step
    def terminal_step(action, request_id):
        state = original_step(action, request_id)
        if len(environment.actions) == 2:
            state.update(terminal=True, outcome='secret loss', levels_completed=888)
            state['observation'] = frame((90,40,20,255))
            state['observation_frames'] = [state['observation']]
        return state
    environment.step = terminal_step
    previous = VisualSession(environment, planner)
    previous.start()
    previous.step(threading.Event())
    checkpoint = previous.export_learning_checkpoint()
    assert checkpoint['last_execution']['completed'] == 2
    assert checkpoint['last_execution']['remaining_actions'] == [{'id':'ACTION1'}]
    assert checkpoint['executed_action_runs'] == [{'action':{'id':'ACTION1'}, 'count':2}]
    assert checkpoint['final_observation'] == frame((90,40,20,255))
    assert checkpoint['notes'] == 'Planned inputs; inspect afterward.'
    assert checkpoint['terminal_observed'] and checkpoint['session_ended']
    assert not {'outcome', 'levels_completed', 'secret', 'score'} & checkpoint.keys()
    checkpoint['executed_action_runs'][0]['action']['id'] = 'changed copy'
    assert previous.export_learning_checkpoint()['executed_action_runs'][0]['action']['id'] == 'ACTION1'
    checkpoint = previous.export_learning_checkpoint()
    new_environment, new_planner = Environment(), Planner()
    current = VisualSession(new_environment, new_planner)
    current.start()
    current.import_learning_checkpoint(checkpoint)
    checkpoint['last_execution']['remaining_actions'][0]['id'] = 'changed caller copy'
    assert current.previous_session['last_execution']['remaining_actions'] == [{'id':'ACTION1'}]
    new_planner.fail = True
    with pytest.raises(VisualDecisionError):
        current.step(threading.Event())
    assert current.previous_session is not None and not new_environment.actions
    new_planner.fail = False
    current.step(threading.Event())
    observation, data = new_planner.calls[-1]
    assert observation == frame() and data['previous_session']['final_observation'] == frame((90,40,20,255))
    assert data['notes'] == previous.notes and data['recent'] == []
    assert 'execution' not in data and 'sequence_checkpoint' not in data
    assert len(new_environment.actions) == 1 and len(environment.actions) == 2
    assert current.previous_session is None
    current.step(threading.Event())
    assert 'previous_session' not in new_planner.calls[-1][1]
    with pytest.raises(ValueError, match='fresh'):
        current.import_learning_checkpoint(previous.export_learning_checkpoint())


def test_learning_checkpoint_requires_initialized_known_state():
    session = VisualSession(Environment(), Planner())
    assert session.export_learning_checkpoint() is None
    with pytest.raises(ValueError, match='initialized'):
        session.import_learning_checkpoint({})
    session.start()
    session._uncertain = True
    assert session.export_learning_checkpoint() is None


def test_known_midsequence_rejection_returns_checkpoint_with_unexecuted_tail():
    environment, planner = Environment(), SequencePlanner()
    original = environment.step
    def step(action, request_id):
        if environment.actions:
            raise ValueError('Unavailable now.')
        return original(action, request_id)
    environment.step = step
    session = VisualSession(environment, planner)
    session.start()
    detail = session.step(threading.Event())
    assert detail['sequence']['status'] == 'error'
    assert detail['sequence']['completed'] == 1 and session.invalid_decisions == 1
    assert len(detail['sequence']['remaining_actions']) == 2
    assert not session._uncertain and environment.reset_count == 1


def test_action_journal_callback_completes_before_next_action_and_failure_stops_tail():
    environment, planner = Environment(), SequencePlanner()
    session = VisualSession(environment, planner)
    journal = []
    original = environment.step
    def step(action, request_id):
        assert len(journal) == len(environment.actions)
        return original(action, request_id)
    environment.step = step
    def record(receipt):
        journal.append(receipt)
        assert receipt['moves'] == session.moves == len(environment.actions)
        if receipt['index'] == 1:
            raise OSError('Journal storage failed.')
    session.action_callback = record
    session.start()
    with pytest.raises(RuntimeError,match='could not be recorded'):
        session.step(threading.Event())
    assert session._uncertain and len(environment.actions) == session.moves == len(journal) == 2
    assert len(session.last_sequence_receipts) == 2 and session.last_execution['next_index'] == 2
    with pytest.raises(RuntimeError,match='unavailable'):
        session.step(threading.Event())


@pytest.fixture
def service():
    controller = SimpleNamespace(settings={'agent_model':'fixture'}, _closed=False, _visual_trial_token=None)
    planner = Planner()
    instance = VisualInteractionService(controller, environment_factory=Environment,
        catalog_provider=lambda:[{'game_id':'local-test','license':'MIT'}], planner_factory=lambda settings:planner)
    yield instance
    instance.close()
    assert instance.cleanup_complete.wait(2)


def call(service, command, **kwargs):
    return service.interact({'operation':'visual_interact','command':command,**kwargs}, threading.Event())


def test_service_catalog_session_step_status_close_and_request_dedup(service):
    assert call(service,'catalog')['offline_only'] is True
    started = call(service,'start',environment='local-test')
    identifier = started['interaction_id']
    params = {'operation':'visual_interact','command':'step','interaction_id':identifier}
    result = service.interact(params, threading.Event(), request_id='request-one')
    assert service.interact(params, threading.Event(), request_id='request-one') == result
    assert result['total_actions'] == 1 and len(service._session.environment.actions) == 1
    assert 'observation' not in result and 'state' not in result
    assert call(service,'status',interaction_id=identifier)['total_actions'] == 1
    assert call(service,'close',interaction_id=identifier)['closed'] is True
    assert not service.active


def test_mutual_exclusion_and_fixed_catalog_prevent_arbitrary_host_control(service):
    service.reserve_benchmark()
    with pytest.raises(RuntimeError,match='benchmark'): call(service,'catalog')
    service.release_benchmark()
    with pytest.raises(ValueError,match='catalog'): call(service,'start',environment='not-allowed')
    call(service,'start',environment='local-test')
    with pytest.raises(RuntimeError,match='Close'): service.reserve_benchmark()
    with pytest.raises(ValueError): call(service,'status',interaction_id='f'*32)


def test_benchmark_reservation_never_waits_for_running_interaction(service):
    locked, release = threading.Event(), threading.Event()
    def worker():
        with service._lock:
            locked.set(); release.wait(2)
    thread = threading.Thread(target=worker)
    thread.start(); assert locked.wait(1)
    try:
        with pytest.raises(RuntimeError,match='still running'): service.reserve_benchmark()
    finally:
        release.set(); thread.join()


def test_shutdown_returns_immediately_during_blocked_inference_then_closes_owned_environment(service):
    started = call(service,'start',environment='local-test')
    session = service._session
    entered, release = threading.Event(), threading.Event()
    original_decide = session.planner.decide
    def blocked(observation, **kwargs):
        entered.set()
        assert release.wait(2)
        return original_decide(observation, **kwargs)
    session.planner.decide = blocked
    errors = []
    def action_worker():
        try:
            call(service,'step',interaction_id=started['interaction_id'])
        except RuntimeError as exc:
            errors.append(str(exc))
    worker = threading.Thread(target=action_worker)
    worker.start(); assert entered.wait(1)
    try:
        before = time.perf_counter()
        service.close()
        assert time.perf_counter()-before < .2
        assert not service.cleanup_complete.is_set()
        assert not session.environment.closed
        with pytest.raises(RuntimeError, match='closing'): call(service,'catalog')
        with pytest.raises(RuntimeError, match='closing'): service.reserve_benchmark()
        cleanup = service.cleanup_thread
        service.close()
        assert service.cleanup_thread is cleanup
    finally:
        release.set(); worker.join(2)
    assert not worker.is_alive() and service.cleanup_complete.wait(2)
    service.cleanup_thread.join(1)
    assert not service.cleanup_thread.is_alive()
    assert not session.environment.actions and session.environment.closed
    assert errors and not service.active


def test_idle_shutdown_never_waits_for_slow_environment_close(service):
    call(service,'start',environment='local-test')
    session = service._session
    entered, release = threading.Event(), threading.Event()
    def slow_close():
        entered.set(); assert release.wait(2)
    session.environment.close = slow_close
    before = time.perf_counter()
    service.close()
    assert time.perf_counter()-before < .2
    try:
        assert entered.wait(1) and not service.cleanup_complete.is_set()
    finally:
        release.set()
    assert service.cleanup_complete.wait(2)


def test_tool_contract_discovery_and_early_dispatch_do_not_open_workspace(service):
    from pandora.workspace_registry import operation_schema
    from pandora.operation_routes import OPERATION_ROUTES
    from pandora.tool_manual import workspace_operation_manual
    from pandora.mini_task import execute_mini_task
    assert 'visual_interact' in HOST_ONLY_OPERATIONS
    assert OPERATION_ROUTES['vm_visual_interact'] == 'visual_interact'
    assert operation_schema('visual_interact')['properties']['command']['enum'] == ['catalog','start','step','status','close']
    manual = workspace_operation_manual('visual_interact',['mini_task'])
    assert 'one action or an ordered sequence' in manual['use_when']
    controller = SimpleNamespace(visual_trials=service,_closed=False,_group_mode='awake')
    store = SimpleNamespace(status=lambda:{'valid':True,'mode':'awake','review_required':False})
    with patch('pandora.mini_task._config',side_effect=AssertionError('No VM workspace config for visual tool')):
        result = execute_mini_task({'operation':'visual_interact','command':'catalog'},activity_id='test',
            cancel=threading.Event(),controller=controller,store=store)
    assert result['ok'] and result['execution_scope'] == 'fixed_offline_visual_environment'
    assert result['correctness_verified'] is False


@pytest.mark.parametrize('fields', [
    {'command':'start'}, {'command':'catalog','environment':'local-test'}, {'command':'step'},
    {'command':'step','interaction_id':'f'*32,'goal':'new goal'},
    {'command':'start','environment':'../../host'}, {'command':'status','interaction_id':'host'},
    {'command':'catalog','code':'danger'}, {'command':'shell'}])
def test_tool_contract_rejects_wrong_command_fields_and_authority(fields):
    with pytest.raises(ValueError): validate_mini_task({'operation':'visual_interact',**fields})
