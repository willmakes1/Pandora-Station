"""Workflow integration over fake host receipts and explicit fake pool futures."""
from concurrent.futures import Future
from contextlib import ExitStack
from copy import deepcopy
import json
import threading
from types import SimpleNamespace

import pytest

from pandora.config import FCM_DEFAULTS
from pandora.controller_job_contract import validate_request
from pandora.controller_jobs import execute_controller_job
from pandora.fast_controller import ControllerDecision
from pandora.fast_controller_pool import FCMPoolBusy


def task(ident='facts', role='source_facts', field='release'):
    return {'id': ident, 'role': role, 'objective': 'Extract the recorded value.',
            'source_ids': ['saved'], 'fields': [field]}


def payload(*tasks, mode='run'):
    return {'mode': mode, 'sources': [{'id': 'saved', 'activity_id': 'activity-1'}],
            'tasks': list(tasks) or [task()]}


def receipt(operation='read', content='Release: 2.1\nFailure: timeout', **changes):
    return dict({'ok': True, 'actor': 'harley-pc', 'operation': operation,
                 'request_id': 'request-1', 'session_id': 'session-1', 'result': content}, **changes)


class FakePool:
    def __init__(self, *, automatic=True):
        self.max_workers, self.automatic = 2, automatic
        self._lock = threading.RLock()
        self.changed = threading.Condition(self._lock)
        self.requests, self.active, self.cancelled_scopes = [], {}, []

    def _response(self, request):
        observation = request.observation
        source = observation['sources'][0]
        items = []
        for field in observation['fields']:
            value, quote = ('2.1', 'Release: 2.1') if field == 'release' else ('timeout', 'Failure: timeout')
            items.append({'field': field, 'status': 'known', 'value': value,
                          'evidence': [{'source_id': source['source_id'], 'quote': quote}]})
        for field in observation['checks']:
            items.append({'field': field, 'status': 'known', 'value': 'pass',
                          'evidence': [{'source_id': source['source_id'], 'quote': '"passed":true'}]})
        return ControllerDecision('act', {'items': items})

    def submit(self, request, *, cancel, is_current):
        with self._lock:
            if len(self.active) >= self.max_workers:
                raise FCMPoolBusy('Fake pool is full.')
            future = Future()
            handle = SimpleNamespace(future=future, request=deepcopy(request), cancel=cancel)
            self.requests.append(handle)
            self.active[id(handle)] = handle
            def completed(_):
                with self._lock:
                    self.active.pop(id(handle), None)
                    self.changed.notify_all()
            future.add_done_callback(completed)
            self.changed.notify_all()
            if self.automatic:
                future.set_result(self._response(request))
            return handle

    def wait_requests(self, count):
        with self.changed:
            assert self.changed.wait_for(lambda: len(self.requests) >= count, timeout=2)

    def finish(self):
        with self._lock:
            for handle in list(self.active.values()):
                handle.future.set_result(self._response(handle.request))

    def cancel_scope(self, scope):
        with self._lock:
            self.cancelled_scopes.append(scope)
            handles = [handle for handle in self.active.values() if handle.request.scope == scope]
            for handle in handles:
                handle.cancel.set()
                handle.future.set_result(ControllerDecision('cancelled'))
            return len(handles)


class FakeMemory:
    def __init__(self):
        self.agenda = {'id': 'project-1', 'goal': 'Inspect this project.', 'status': 'active'}
        self.activities = {'activity-1': {'status': 'completed', 'result': receipt()}}

    def current_agenda(self):
        return deepcopy(self.agenda)

    def get_activity(self, ident):
        return deepcopy(self.activities.get(ident))


class Environment:
    def __init__(self, automatic=True):
        self.pool = FakePool(automatic=automatic)
        self.host = SimpleNamespace(settings=dict(FCM_DEFAULTS, agent_fcm_enabled=True),
                                    chat_epoch=1, memory=FakeMemory(), _closed=False)
        self.host.current = lambda: deepcopy(self.host.settings)
        self.controller = SimpleNamespace(pool=self.pool, model_id=FCM_DEFAULTS['agent_fcm_model'])
        self.owner = SimpleNamespace(controller=self.controller, scope='foreground', resources=ExitStack())
        self.ensure_calls, self.dispatches = [], []
        def ensure(settings, scope):
            self.ensure_calls.append((deepcopy(settings), scope))
            return self.controller, 1, ()
        self.owner._ensure = ensure
        self.host._conversation_fcm = self.owner

    def dispatch(self, step, child):
        self.dispatches.append((deepcopy(step), child))
        return receipt(step['operation'], request_id=child)

    def call(self, request, *, cancel=None, dispatch=None):
        return execute_controller_job(request, host=self.host, dispatch=dispatch or self.dispatch,
            cancel=cancel or threading.Event(), invocation='invocation', check=lambda: None)

    def close(self):
        self.owner.resources.close()
        self.pool.finish()


@pytest.fixture
def env():
    environment = Environment()
    yield environment
    environment.close()


def test_two_roles_use_actual_evidence_share_pool_and_reuse_detached_saved_result(env):
    request = payload(task(), task('diagnostics', 'run_diagnostics', 'error'))
    report = env.call(request)
    assert report['status'] == 'completed' and len(report['tasks']) == 2
    assert report['correctness_verified'] is False and report['verification'] == 'references_only'
    assert report['source_scope'] == 'captured_tool_receipts'
    assert not env.dispatches and len(env.pool.requests) == 2
    assert all(handle.request.observation['sources'][0]['content'] == 'Release: 2.1\nFailure: timeout'
               for handle in env.pool.requests)
    assert {row['role'] for row in report['tasks']} == {'source_facts', 'run_diagnostics'}
    assert report['tasks'][0]['result']['items'][0]['evidence'][0]['revision'] == report['sources'][0]['revision']
    report['tasks'][0]['result']['items'][0]['value'] = 'consumer mutation'
    reused = env.call(request)
    assert reused['id'] == report['id'] and len(env.pool.requests) == 2
    assert reused['tasks'][0]['result']['items'][0]['value'] == '2.1'
    assert all(scope == 'foreground' for _, scope in env.ensure_calls)


def test_prepare_reads_before_async_work_collects_and_cancels_without_extra_dispatch(env):
    env.pool.automatic = False
    request = payload(mode='prepare')
    request['sources'] = [{'id': 'saved', 'read': {'operation': 'read', 'path': 'notes.txt'}}]
    prepared = env.call(request)
    assert prepared['status'] == 'running' and len(env.dispatches) == 1
    env.pool.wait_requests(1)
    assert env.call({'mode': 'collect', 'id': prepared['id']})['status'] == 'running'
    env.pool.finish()
    env.pool._workflow_jobs.report(prepared['id'], wait=True)
    assert env.call({'mode': 'collect', 'id': prepared['id']})['status'] == 'completed'
    other = env.call(payload(task('pending'), mode='prepare'))
    env.pool.wait_requests(2)
    assert env.call({'mode': 'cancel', 'id': other['id']})['status'] == 'cancelled'
    assert env.call({'mode': 'collect', 'id': other['id']})['status'] == 'cancelled'
    assert len(env.dispatches) == 1 and env.pool.cancelled_scopes


def test_bounded_batches_are_denied_without_partial_submission(env):
    env.pool.automatic = False
    first = env.call(payload(task('one'), task('two'), mode='prepare'))
    env.pool.wait_requests(2)
    denied = env.call(payload(task('three'), mode='prepare'))
    assert denied['status'] == 'busy' and denied['available'] == 0
    assert len(env.pool.requests) == 2
    env.call({'mode': 'cancel', 'id': first['id']})
    env.pool._workflow_jobs.report(first['id'], wait=True)
    oversized = env.call(payload(task('a'), task('b'), task('c')))
    assert oversized['status'] == 'busy' and len(env.pool.requests) == 2


@pytest.mark.parametrize('change', ['settings', 'project', 'current_only'])
def test_collect_rejects_stale_settings_or_work_scope(env, change):
    result = env.call(payload())
    if change == 'project':
        env.host.memory.agenda['id'] = 'project-2'
    elif change == 'settings':
        env.host.settings['agent_fcm_threads'] += 1
    else:
        live = deepcopy(env.host.settings)
        env.host.current = lambda: deepcopy(live)
        del env.host.settings
        live['agent_fcm_threads'] += 1
    collected = env.call({'mode': 'collect', 'id': result['id']})
    assert collected['status'] == 'stale' and 'tasks' not in collected


def test_stale_prior_parent_does_not_prevent_fresh_identical_request(env):
    parent = threading.Event()
    first = env.call(payload(), cancel=parent)
    parent.set()
    second = env.call(payload())
    assert second['status'] == 'completed' and second['id'] != first['id']


def test_cancelling_one_batch_does_not_cancel_identical_task_in_another_batch(env):
    env.pool.automatic = False
    env.pool.max_workers = 3
    env.host.settings['agent_fcm_max_workers'] = 3
    first = env.call(payload(mode='prepare'))
    second_request = payload(task(), task('diagnostics', 'run_diagnostics', 'error'), mode='prepare')
    second = env.call(second_request)
    env.pool.wait_requests(3)
    env.call({'mode': 'cancel', 'id': first['id']})
    assert all(not handle.future.done() for handle in env.pool.requests[1:])
    env.pool.finish()
    assert env.pool._workflow_jobs.report(second['id'], wait=True)['status'] == 'completed'


def test_start_failure_settles_unstarted_futures_and_releases_batch_capacity(env, monkeypatch):
    original, started = threading.Thread.start, []
    def start(thread):
        if started:
            raise RuntimeError('synthetic start failure')
        started.append(thread)
        original(thread)
    monkeypatch.setattr(threading.Thread, 'start', start)
    with pytest.raises(RuntimeError, match='start failure'):
        env.call(payload(task('one'), task('two')))
    session = env.pool._workflow_jobs
    batch = next(iter(session._batches.values()))
    assert session.report(batch['id'], wait=True)['status'] == 'cancelled'
    assert all(future.done() for future in batch['futures']) and not env.pool.requests


def test_disabled_controller_rejects_before_reads_or_runtime_preparation(env):
    env.host.settings['agent_fcm_enabled'] = False
    with pytest.raises(ValueError, match='Enable Fast controller'):
        env.call(payload())
    assert not env.ensure_calls and not env.dispatches and not env.pool.requests


def test_worker_uses_published_settings_without_reading_gui_widgets(env):
    def widget_settings():
        raise AssertionError('A worker must not access Qt widgets.')
    env.host.current = widget_settings
    report = env.call(payload())
    assert report['status'] == 'completed'
    assert env.call({'mode': 'collect', 'id': report['id']})['status'] == 'completed'
    env.host.settings = dict(env.host.settings, agent_fcm_threads=5)
    assert env.call({'mode': 'collect', 'id': report['id']})['status'] == 'stale'


@pytest.mark.parametrize('boundary', ['next_turn', 'cancel', 'close'])
def test_prepared_work_is_retired_at_turn_cancellation_or_session_boundary(env, boundary):
    env.pool.automatic = False
    parent = threading.Event()
    prepared = env.call(payload(mode='prepare'), cancel=parent)
    env.pool.wait_requests(1)
    if boundary == 'next_turn':
        env.host.chat_epoch += 1
    elif boundary == 'cancel':
        parent.set()
    else:
        env.owner.resources.close()
    report = env.call({'mode': 'collect', 'id': prepared['id']})
    assert report['status'] == ('cancelled' if boundary == 'close' else 'stale')
    assert 'tasks' not in report and env.pool.requests[0].future.done()
    assert env.pool.cancelled_scopes


def test_deterministic_failure_and_project_change_stop_before_next_effect(env):
    request = {'mode': 'test', 'objective': 'Inspect then activate the observed button.',
        'steps': [{'operation': 'read', 'path': 'state.txt'},
                  {'operation': 'browser_action', 'kind': 'click', 'element_id': 'button-1'}],
        'checks': [{'step': 0, 'pointer': '/result/state', 'equals': 'ready'}]}
    calls = []
    def mismatch(step, child):
        calls.append(step)
        return receipt(step['operation'], content={'state': 'blocked'})
    failed = env.call(request, dispatch=mismatch)
    assert failed['status'] == 'review' and failed['checks_passed'] is False
    assert len(calls) == 1 and not env.pool.requests
    calls.clear()
    def replaced(step, child):
        calls.append(step)
        env.host.memory.agenda['id'] = 'project-2'
        return receipt(step['operation'], content={'state': 'ready'})
    stale = env.call(request, dispatch=replaced)
    assert stale['status'] == 'stale' and len(calls) == 1 and not env.pool.requests


def test_successful_specified_checks_are_only_reference_checked_by_controller(env):
    request = {'mode': 'test', 'objective': 'Check the recorded state.',
        'steps': [{'operation': 'read', 'path': 'state.txt'}],
        'checks': [{'step': 0, 'pointer': '/result/state', 'equals': 'ready'}]}
    result = env.call(request, dispatch=lambda step, child: receipt('read', content={'state': 'ready'}))
    assert result['status'] == 'completed' and result['checks_passed'] is True
    assert result['correctness_verified'] is False
    assert result['verification'] == 'specified_receipt_checks_only'
    assert len(env.pool.requests) == 1


@pytest.mark.parametrize('operation', ['controller_task', 'action_sequence', 'harness', 'lesson', 'write'])
def test_recursive_and_write_operations_are_rejected_before_dispatch(env, operation):
    request = payload()
    request['sources'] = [{'id': 'saved', 'read': {'operation': operation, 'payload': '{}'}}]
    with pytest.raises(ValueError):
        env.call(request)
    assert not env.dispatches and not env.ensure_calls and not env.pool.requests


def test_wrapper_is_strict_and_saved_activity_must_be_actual_host_evidence(env):
    with pytest.raises(ValueError, match='Duplicate'):
        validate_request('{"mode":"collect","mode":"cancel","id":"' + 'a' * 32 + '"}')
    invalid = payload()
    invalid['sources'][0]['content'] = 'caller-authored evidence'
    with pytest.raises(ValueError):
        env.call(invalid)
    env.host.memory.activities['activity-1']['result']['actor'] = 'model'
    with pytest.raises(ValueError, match='actual host tool receipt'):
        env.call(payload())
    assert not env.pool.requests
