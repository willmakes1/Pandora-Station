"""Background status display using fake receipts only; no profile/VM/model startup."""
import os
import threading
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import pytest
from PyQt6.QtCore import QObject
from PyQt6.QtWidgets import QApplication

from pandora.idle_runtime import IdleCoordinator, _idle_failure_status


@contextmanager
def available_memory():
    yield True


class StatusIdle(IdleCoordinator):
    def __init__(self):
        QObject.__init__(self)
        self.shown, self.events, self.paused, self.failures = [], [], [], []
        window = SimpleNamespace(set_work_status=lambda row: self.shown.append((threading.get_ident(), row)),
                                 set_character_state=lambda row: None)
        self.controller = SimpleNamespace(window=window, chat_epoch=3, job=None,
            settings={'agent_model': 'fixture-local'}, history=[],
            character_state=SimpleNamespace(snapshot=lambda: {}), memory=SimpleNamespace(),
            emit=lambda kind, **kw: self.events.append({'type': kind, **kw}))
        self.controller.current = lambda: self.controller.settings
        self.engine = SimpleNamespace(policy=SimpleNamespace(continuous=False),
            fail=lambda *a, **kw: self.failures.append(a), pause=lambda *a: self.paused.append(a),
            begin=lambda *a, **kw: record())
        self.closed = False
        self.activity = None
        self.worker = self._pause_worker = None
        self._work_status_epoch = None
        self._work_status_last_success = ''
        self.cancel = threading.Event()
        self.pending = []
        self._idle_speaking = False
        self._planned_user_update_ids = {}
        self._deferred_user_update_context = None
        self._selection_recovery = None
        self.phase = ''
        self.status_text = ''
        self.next_check = self.not_before = 0.
        self.refresh = lambda: None
        self.busy = lambda: False
        self._ui_memory_access = available_memory
        self._settle_storage = self._maintain_storage_state = self._reserve_activity = lambda: None
        self._decay_state_for_cycle = lambda: None
        self.update_policy = lambda: True
        self.context = lambda: {}
        self._with_context_budget = lambda context, fn: (context, fn(context))
        self._plan_activity = lambda context: True
        self._carry_activity_user_updates = lambda activity: None


def record(action=None, result=None):
    return {'id': 'activity-one', 'run_token': 'run-one', 'step': 2,
            'plan': {'action': action, 'parameters': {}, 'intent': 'fixture'} if action else None,
            'status': 'completed' if result is not None else 'running', 'result': result or {}}


def completion(activity, result):
    return {'type': 'idle_complete', 'idle_id': activity['id'], 'run_token': activity['run_token'],
            'activity': activity, 'result': result}


@pytest.fixture
def idle():
    app = QApplication.instance() or QApplication([])
    coordinator = StatusIdle()
    yield coordinator
    coordinator.deleteLater()
    app.processEvents()


def test_start_shows_planning_and_retains_prior_success(idle):
    idle._work_status_last_success = 'A prior tool returned successfully.'
    assert idle._start_ready(manual=True)
    row = idle.shown[-1][1]
    assert row['state'] == 'working'
    assert 'Choosing' in row['summary']
    assert row['last_success'] == 'A prior tool returned successfully.'
    assert idle._work_status_epoch == 3


def test_manual_missing_model_and_policy_failure_are_actionable(idle):
    idle.controller.settings = {}
    assert not idle._start_ready(manual=True)
    assert idle.shown[-1][1]['state'] == 'waiting'
    assert 'Agent Config' in idle.shown[-1][1]['next_step']
    idle.controller.settings = {'agent_model': 'fixture-local'}
    idle.engine.begin = lambda *a, **kw: (_ for _ in ()).throw(ValueError('Disabled by policy'))
    assert not idle._start_ready(manual=True)
    assert idle.shown[-1][1]['state'] == 'error'
    assert idle.shown[-1][1]['action'] == 'activity'


def test_execute_reports_tool_start_without_launching_worker(idle):
    idle.activity = record('wait')
    idle.activity['plan']['parameters'] = {'seconds': 2}
    idle._needs_user_update_plan = lambda activity: False
    fake_thread = SimpleNamespace(start=lambda: None)
    with patch('pandora.idle_runtime.validate_plan', side_effect=lambda plan: plan), \
         patch('pandora.work_eligibility.assert_work_eligible'), \
         patch('pandora.idle_runtime.capture_provenance', return_value={}), \
         patch('pandora.idle_runtime.threading.Thread', return_value=fake_thread):
        idle._execute_with_limits()
    assert idle.shown[-1][1]['state'] == 'working'
    assert idle.shown[-1][1]['summary'] == 'Running wait.'


def test_worker_failure_only_updates_widget_when_fenced_event_is_handled(idle):
    activity = idle.activity = record()
    idle._work_status_epoch = 3
    thread = threading.Thread(target=lambda: idle._fail(activity, idle.cancel, ValueError('PRIVATE RAW ERROR')))
    thread.start()
    thread.join(2)
    assert not thread.is_alive()
    assert not idle.shown
    event = idle.events[-1]
    assert event['idle_id'] == activity['id'] and event['run_token'] == activity['run_token']
    assert 'PRIVATE' not in str(event['work_status'])
    idle.handle(event)
    assert idle.shown[-1][0] == threading.get_ident()
    assert idle.shown[-1][1]['state'] == 'error'
    assert 'no next action was accepted' in idle.shown[-1][1]['summary']


def test_gui_failure_shows_before_activity_is_cleared(idle):
    activity = idle.activity = record()
    idle._fail(activity, idle.cancel, RuntimeError('fixture error'))
    idle.activity = None
    idle.handle(idle.events[-1])
    assert len(idle.shown) == 1
    assert idle.shown[-1][1]['state'] == 'error'


@pytest.mark.parametrize('stale', ['activity', 'run', 'cancelled', 'foreground_epoch', 'foreground_live'])
def test_stale_background_status_cannot_replace_foreground(idle, stale):
    activity = idle.activity = record()
    idle._work_status_epoch = 3
    event = {'type': 'idle_status', 'text': 'Old error', 'idle_id': activity['id'],
             'run_token': activity['run_token'], 'work_status': _idle_failure_status(activity)}
    if stale == 'activity':
        event['idle_id'] = 'old-activity'
    elif stale == 'run':
        event['run_token'] = 'old-run'
    elif stale == 'cancelled':
        idle.cancel.set()
    elif stale == 'foreground_epoch':
        idle.controller.chat_epoch += 1
    else:
        idle.controller.job = SimpleNamespace(is_alive=lambda: True)
    idle.handle(event)
    assert not idle.shown


def test_ordinary_footer_and_refresh_cannot_hide_error(idle):
    activity = idle.activity = record()
    idle._show_work_status(_idle_failure_status(activity), begin=True)
    idle.handle({'type': 'idle_status', 'text': 'Waiting for quiet time',
                 'idle_id': activity['id'], 'run_token': activity['run_token']})
    idle.handle({'type': 'idle_refresh'})
    idle.handle({'type': 'idle_status', 'text': 'Unfenced update',
                 'work_status': {'state': 'waiting', 'summary': 'Wrong'}})
    assert len(idle.shown) == 1
    assert idle.shown[-1][1]['state'] == 'error'


def test_completed_step_is_progress_not_project_completion(idle):
    activity = idle.activity = record('write_draft', {'stored_as': 'activity_result'})
    idle.handle(completion(activity, activity['result']))
    row = idle.shown[-1][1]
    assert row['state'] == 'waiting'
    assert 'Background step completed' in row['summary']
    assert 'project verification is separate' in row['last_success']
    assert idle.activity is None
    idle._show_work_status({'state': 'working', 'summary': 'Planning again'}, begin=True)
    assert idle.shown[-1][1]['last_success'] == row['last_success']


@pytest.mark.parametrize('action,result', [
    ('mini_task', {'ok': False, 'operation': 'read'}),
    ('mini_task', {'ok': True, 'operation': 'run', 'exit_code': 1}),
    ('test_skill', {'passed': False}),
    ('run_skill', {'stopped_after_vm_failure': True}),
])
def test_failed_receipt_does_not_replace_last_success(idle, action, result):
    activity = idle.activity = record(action, result)
    idle._work_status_last_success = 'Previous saved step.'
    idle.handle(completion(activity, result))
    row = idle.shown[-1][1]
    assert row['state'] == 'error'
    assert row['last_success'] == 'Previous saved step.'


def test_pause_keeps_progress_and_question_waits_for_answer(idle):
    idle.activity = record()
    idle._work_status_last_success = 'Saved source.'
    idle.interrupt('User paused this activity.')
    assert idle.shown[-1][1]['state'] == 'paused'
    assert idle.shown[-1][1]['last_success'] == 'Saved source.'
    assert idle.paused
    idle.cancel.clear()
    activity = idle.activity = record('ask_user', {'already_asked': True})
    idle.handle(completion(activity, activity['result']))
    assert idle.shown[-1][1]['state'] == 'waiting'
    assert idle.shown[-1][1]['action'] == 'prompt'


def test_autonomous_decision_reconsideration_is_not_a_user_question(idle):
    activity = idle.activity = record('ask_user', {'status': 'decision_needed'})
    idle.handle(completion(activity, activity['result']))
    assert 'no question was sent' in idle.shown[-1][1]['summary']
    assert idle.shown[-1][1]['action'] == 'activity'
