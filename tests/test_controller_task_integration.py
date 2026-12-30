"""Host integration checks without a live model, VM, browser or user profile."""
import json
import threading
import uuid
from types import SimpleNamespace

import pytest

from pandora.controller_job_contract import validate_request
from pandora.mini_task_contract import validate_mini_task
from pandora.workspace_sequences import review_checkpoint


def payload():
    return {'mode': 'run', 'sources': [{'id': 'source', 'read': {'operation': 'list'}}],
            'tasks': [{'id': 'facts', 'role': 'source_facts', 'objective': 'Extract listed names.',
                       'source_ids': ['source'], 'fields': ['name']}]}


def test_unused_or_excess_sources_reject_before_any_read():
    request = payload()
    request['sources'].append({'id': 'unused', 'read': {'operation': 'list_artifacts'}})
    with pytest.raises(ValueError, match='only the evidence sources used'):
        validate_request(request)
    request['sources'] = [{'id': 'source' + str(i), 'read': {'operation': 'list'}} for i in range(129)]
    with pytest.raises(ValueError, match='sources'):
        validate_request(request)


@pytest.mark.parametrize('mode,fields', [
    ('capabilities', {}), ('list', {}), ('inspect', {'path': 'input.txt'}),
    ('status', {'run_id': str(uuid.UUID('a' * 32))}), ('logs', {'run_id': str(uuid.UUID('a' * 32))}),
    ('changes', {'run_id': str(uuid.UUID('a' * 32))}), ('observe', {'run_id': str(uuid.UUID('a' * 32))})])
def test_native_inspection_modes_use_the_registered_contract(mode, fields):
    request = payload()
    request['sources'][0]['read'] = {'operation': 'project', 'payload': json.dumps({'mode': mode, **fields})}
    assert validate_request(request)['sources'][0]['read']['operation'] == 'project'


@pytest.mark.parametrize('operation', ['write', 'delete', 'action_sequence', 'controller_task', 'harness'])
def test_effects_and_recursive_programs_cannot_be_hidden_in_sources(operation):
    request = payload()
    request['sources'][0]['read'] = {'operation': operation}
    with pytest.raises(ValueError, match='read-only operation'):
        validate_request(request)


@pytest.mark.parametrize('mode,status,blocked', [
    ('prepare', 'running', False), ('collect', 'running', True),
    ('run', 'review', True), ('run', 'stale', True), ('run', 'completed', False)])
def test_sequence_checks_distinguish_preparation_from_consumption(mode, status, blocked):
    receipt = {'operation': 'controller_task', 'result': {'mode': mode, 'status': status}}
    assert bool(review_checkpoint(receipt)) is blocked


def test_mini_task_registration_and_host_dispatch_keep_authorization(monkeypatch):
    from pandora import mini_task, controller_jobs
    original = mini_task.execute_mini_task
    calls, authorizations = [], []
    request = {'operation': 'controller_task', 'payload': json.dumps(payload())}
    assert validate_mini_task(request) == request
    host = SimpleNamespace(_group_mode='awake', _closed=False, memory=None)
    def child(step, **kwargs):
        kwargs['authorize']()
        calls.append((step, kwargs))
        return {'ok': True, 'operation': step['operation'], 'actor': 'harley-pc',
                'request_id': str(uuid.uuid5(uuid.NAMESPACE_URL, 'pandora:mini-task:' + kwargs['activity_id'])),
                'session_id': str(uuid.UUID('c' * 32)), 'result': {}, 'correctness_verified': False}
    def job(value, **kwargs):
        kwargs['check']()
        receipt = kwargs['dispatch']({'operation': 'list'}, 'b' * 32)
        assert receipt['request_id'] == str(uuid.uuid5(uuid.NAMESPACE_URL, 'pandora:mini-task:' + 'b' * 32))
        return {'status': 'completed'}
    monkeypatch.setattr(mini_task, 'execute_mini_task', child)
    monkeypatch.setattr(controller_jobs, 'execute_controller_job', job)
    result = original(request, activity_id='a' * 32, cancel=threading.Event(), controller=host,
                      authorize=lambda: authorizations.append(True), invocation_source='conversation')
    assert result['ok'] and result['result']['mode'] == 'run'
    assert result['correctness_verified'] is False
    assert calls[0][1]['invocation_source'] == 'conversation'
    assert calls[0][1]['parent_activity_id'] == 'a' * 32
    assert len(authorizations) >= 3


def test_paused_host_cannot_start_controller_work(monkeypatch):
    from pandora import mini_task, controller_jobs
    def job(value, **kwargs):
        kwargs['check']()
        pytest.fail('Paused work must not proceed.')
    monkeypatch.setattr(controller_jobs, 'execute_controller_job', job)
    with pytest.raises(PermissionError, match='paused'):
        mini_task.execute_mini_task({'operation': 'controller_task', 'payload': json.dumps(payload())},
            activity_id='a' * 32, cancel=threading.Event(),
            controller=SimpleNamespace(_group_mode='paused', _closed=False))
