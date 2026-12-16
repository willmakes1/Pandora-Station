"""Project adapter checks without opening live memory, models or VM work."""
import io
import json
import socket
import threading
import uuid
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from pandora.mini_harley_worker import MiniHarleyWorker
from pandora.mini_task import execute_mini_task, task_outcome
from pandora.mini_task_contract import validate_mini_task
from pandora.project_transport import relay_preview
from pandora.tool_documentation import prepare_guide, uses_host_documentation
from pandora.tool_manual import workspace_operation_manual


def test_project_guide_is_discoverable_and_mode_scoped():
    assert uses_host_documentation('project')
    guide = workspace_operation_manual('project', ['mini_task'])
    scoped = prepare_guide(guide, 'launch')
    assert scoped['selected_mode'] == 'launch'
    assert scoped['enabled']
    assert validate_mini_task({'operation': 'project', 'payload': '{"mode":"list"}'})
    with pytest.raises(ValueError):
        validate_mini_task({'operation': 'project', 'payload': '{"mode":"save","path":"../host"}'})


def worker():
    instance = MiniHarleyWorker.__new__(MiniHarleyWorker)
    instance.work_enabled, instance.review_required, instance.config = True, False, {}
    instance._executor = Mock(return_value=object())
    instance._require_work = Mock()
    return instance


def test_rpc_requires_admission_for_mutation_and_preserves_launch_identity(monkeypatch):
    instance = worker()
    execute = Mock(return_value={'ok': True})
    monkeypatch.setattr('pandora.project_runtime.execute_project', execute)
    session, request_id = str(uuid.uuid4()), str(uuid.uuid4())
    request = {'op': 'project_control', 'session_id': session, 'request_id': request_id,
               'payload': {'mode': 'launch', 'runtime': 'web', 'expected_revision': 'a' * 64}}
    assert instance.handle(request) == {'ok': True}
    assert instance._require_work.call_count == 2  # Before and after launch.
    instance._require_work.assert_called_with(session)
    assert execute.call_args.kwargs['request_id'] == request_id
    instance._require_work.side_effect = PermissionError('paused')
    execute.reset_mock()
    with pytest.raises(PermissionError):
        instance.handle(request)
    execute.assert_not_called()
    with pytest.raises(ValueError):
        instance.handle(dict(request, socket_path='/tmp/arbitrary'))


def test_preview_rpc_accepts_only_run_identity(monkeypatch):
    instance = worker()
    connect, relay = Mock(), Mock()
    monkeypatch.setattr('pandora.project_runtime.connect_run_socket', connect)
    monkeypatch.setattr('pandora.project_transport.relay_preview', relay)
    request = {'op': 'project_stream', 'session_id': str(uuid.uuid4()), 'run_id': str(uuid.uuid4())}
    instance.handle(request, import_stream=io.BytesIO(), file_stream=io.BytesIO())
    instance._require_work.assert_called_once_with(request['session_id'])
    connect.assert_called_once_with(instance._executor.return_value, request['session_id'], request['run_id'])
    relay.assert_called_once()
    with pytest.raises(ValueError):
        instance.handle(dict(request, socket_path='/tmp/other'), import_stream=io.BytesIO(), file_stream=io.BytesIO())


def test_project_conflict_keeps_diagnostic_without_overwriting(monkeypatch):
    from pandora.workspace_edits import SourceEditError
    instance = worker()
    execute = Mock(side_effect=SourceEditError('Shared source changed; refresh before saving.',
        'stale_source', 'newer source', expected_sha256='a' * 64, observed_sha256='b' * 64))
    monkeypatch.setattr('pandora.project_runtime.execute_project', execute)
    result = instance.handle({'op': 'project_control', 'session_id': str(uuid.uuid4()),
        'payload': {'mode': 'save', 'path': 'main.py', 'content': 'old edit', 'expected_sha256': 'a' * 64}})
    assert result['ok'] is False and result['error'] == 'source_conflict'
    assert result['source_edit']['workspace_changed'] is False
    assert result['source_edit']['observed_sha256'] == 'b' * 64
    assert 'context' not in result['source_edit']


def test_duplex_relay_preserves_payload_and_half_close():
    connection, remote = socket.socketpair()
    received, outgoing = [], io.BytesIO()
    def peer():
        with remote:
            while chunk := remote.recv(65536):
                received.append(chunk)
            remote.sendall(b'HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nOK')
    thread = threading.Thread(target=peer, daemon=True)
    thread.start()
    relay_preview(connection, io.BytesIO(b'GET / HTTP/1.1\r\n\r\n'), outgoing)
    thread.join(2)
    assert not thread.is_alive()
    assert b''.join(received) == b'GET / HTTP/1.1\r\n\r\n'
    assert outgoing.getvalue() == b'{"ok":true}\nHTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nOK'


def test_agent_launch_uses_rpc_once_not_blocking_task_executor(tmp_path):
    from pandora.group_control import GroupControlStore
    session = str(uuid.uuid4())
    config = tmp_path / 'config.json'
    config.write_text(json.dumps({'executor_available': True, 'task_session_id': session}))
    store = GroupControlStore(tmp_path / 'control.json')
    store.set_review_required(False, source='test-owner')
    client = Mock()
    client.status.return_value = {'execution_available': True, 'active_work_session': session}
    client.open.return_value = {'opened': True, 'session_id': session, 'review_required': False}
    client.remote.request.return_value = {'ok': True, 'run': {'state': 'running', 'run_id': str(uuid.uuid4())}}
    params = {'operation': 'project', 'payload': json.dumps({'mode': 'launch', 'runtime': 'web', 'expected_revision': 'a' * 64})}
    options = dict(activity_id='project-launch', cancel=threading.Event(), client=client, store=store, config_path=config)
    first = execute_mini_task(params, **options)
    second = execute_mini_task(params, **options)
    assert first['request_id'] == second['request_id']
    assert client.remote.request.call_args.args[0]['request_id'] == first['request_id']
    client.invoke.assert_not_called()
    outcome = task_outcome({'action': 'mini_task', 'parameters': params}, first)
    assert outcome['status'] == 'execution_running' and not outcome['correctness_verified']


def test_dynamic_project_reads_do_not_replay_launches():
    from pandora.conversation_tools import ToolCallBudget, DuplicateToolCallError
    budget = ToolCallBudget(max_calls=0)
    status = {'action': 'mini_task', 'parameters': {'operation': 'project', 'payload': json.dumps({'mode': 'status', 'run_id': str(uuid.uuid4())})}}
    budget.consume(status)
    budget.consume(status)
    launch = {'action': 'mini_task', 'parameters': {'operation': 'project', 'payload': json.dumps({'mode': 'launch', 'runtime': 'web', 'expected_revision': 'a' * 64})}}
    budget.consume(launch)
    with pytest.raises(DuplicateToolCallError):
        budget.consume(launch)
