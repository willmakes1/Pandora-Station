"""Offline transport checks for the optional text peer. No model, SSH or private state."""
from contextlib import closing
from io import BytesIO
import json
import sqlite3
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from pandora import team_worker as worker


ANSWER = {'answer': 'R7', 'certainty': 'high'}


def completion(answer=ANSWER):
    return {'choices': [{'finish_reason': 'stop', 'message': {'content': json.dumps(answer)}}],
            'usage': {'prompt_tokens': 41, 'completion_tokens': 12, 'internal': 'private'}}


@pytest.fixture
def endpoint(tmp_path, monkeypatch):
    (tmp_path / 'inbox').mkdir()
    monkeypatch.setattr(worker, 'ROOT', tmp_path)
    monkeypatch.setattr(worker, 'time', SimpleNamespace(time=lambda: 5000., monotonic=lambda: 500.))
    monkeypatch.setattr(worker, '_request', Mock(return_value=completion()))
    return dict(id='b' * 32, revision=3, role='extract', type='application/json',
                text='{"request":"Return only the code","code":"R7"}', expires=6000)


def send(job, action='submit'):
    return worker.rpc({'op': action, 'job': job})


def status(job, action='status'):
    return worker.rpc({'op': action, 'id': job['id']})


def test_legacy_wire_duplicate_and_lease(endpoint):
    card = worker.rpc({'op': 'card'})
    assert card['model_ready'] and card['metrics'] and not card['busy']
    assert not any((card['tools'], card['external_web'], card['memory_sharing']))
    quote = send(endpoint, 'quote')
    assert quote['eligible'] and quote['estimated_seconds'] is None
    sent = send(endpoint)
    assert sent['status'] == 'queued' and sent['digest'] == quote['digest']
    assert send(endpoint) == dict(sent, duplicate=True)
    assert send(dict(endpoint, revision=4)) == {'error': 'id_conflict'}
    assert send(dict(endpoint, id='a' * 32)) == {'error': 'busy'}
    worker.work()
    worker.work()
    assert status(endpoint) == dict(sent, status='done', result=ANSWER)
    assert send(endpoint) == dict(sent, status='done', result=ANSWER, duplicate=True)
    posts = [args[0] for args in worker._request.call_args_list if args[0][0] != '/health']
    assert len(posts) == 1 and posts[0][2]['messages'][-1]['content'] == endpoint['text']
    assert 'tools' not in posts[0][2]


@pytest.mark.parametrize('metrics', [True, False])
def test_metrics_are_opt_in_and_purged_together(endpoint, metrics):
    job = dict(endpoint, metrics=metrics)
    send(job)
    worker.work()
    done = status(job)
    assert done['result'] == ANSWER
    if metrics:
        assert done['metrics'] == {'prompt_tokens': 41, 'completion_tokens': 12, 'elapsed_ms': 0}
    else:
        assert 'metrics' not in done
    assert 'metrics' not in send(job)
    assert 'metrics' not in status(job, 'cancel')
    worker.time.time = lambda: 6000.
    expired = status(job)
    assert expired['status'] == 'expired' and not {'result', 'metrics'}.intersection(expired)
    with closing(sqlite3.connect(worker.ROOT / 'queue.db')) as db:
        assert db.execute('SELECT payload,result FROM jobs').fetchone() == (None, None)
    worker.time.time = lambda: 6000. + 86400
    assert status(job) == {'error': 'unknown'}


@pytest.mark.parametrize('usage', [None, {'completion_tokens': -1, 'prompt_tokens': 3.14},
                                  {'completion_tokens': True, 'prompt_tokens': 1 << 45}])
def test_usage_never_estimated(endpoint, usage):
    worker._request.return_value = dict(completion(), usage=usage)
    send(dict(endpoint, metrics=True))
    worker.work()
    assert status(endpoint)['metrics'] == {'elapsed_ms': 0}


@pytest.mark.parametrize('patch,expected', [
    ({'role': 'admin'}, 'role'), ({'metrics': 1}, 'schema'), ({'url': 'file:///tmp'}, 'schema'),
    ({'type': 'image/png'}, 'type'), ({'id': '../peer'}, 'id'), ({'text': '🦋' * 701}, 'input'),
    ({'revision': True}, 'revision'), ({'revision': -1}, 'revision'), ({'expires': 5000}, 'expired'),
    ({'expires': 8601}, 'expired'), ({'expires': False}, 'expired'),
])
def test_rejected_before_inference(endpoint, patch, expected):
    assert send(dict(endpoint, **patch)) == {'error': expected}
    assert status(endpoint) == {'error': 'unknown'}
    worker._request.assert_not_called()


def test_cancel_before_start(endpoint):
    send(endpoint)
    assert status(endpoint, 'cancel')['status'] == 'cancelled'
    worker.work()
    assert status(endpoint)['status'] == 'cancelled'
    assert not worker.rpc({'op': 'card'})['busy']
    assert all(call.args[0] == '/health' for call in worker._request.call_args_list)


@pytest.mark.parametrize('terminal', ['expired', 'cancelled'])
def test_late_completion_is_discarded(endpoint, terminal):
    send(endpoint)

    def respond(path, *_):
        assert status(endpoint)['status'] == 'running'
        worker.work()  # The same slot cannot be claimed twice.
        if terminal == 'expired':
            worker.time.time = lambda: 6001.
        else:
            status(endpoint, 'cancel')
        assert send(dict(endpoint, id='a' * 32, expires=7000)) == {'error': 'busy'}
        return completion()

    worker._request.side_effect = respond
    worker.work()
    reply = status(endpoint)
    assert reply['status'] == terminal and 'result' not in reply


def test_crash_recovery_and_tampering(endpoint):
    send(endpoint)
    trigger = worker.ROOT / 'inbox' / 'wake'
    trigger.unlink()
    assert status(endpoint)['status'] == 'queued' and trigger.exists()
    with worker._queue() as db:
        db.execute("UPDATE jobs SET state='running', payload=NULL")
    assert status(endpoint)['status'] == 'failed'
    job = dict(endpoint, id='c' * 32)
    send(job)
    with worker._queue() as db:
        db.execute("UPDATE jobs SET payload=? WHERE id=?", (json.dumps(endpoint), job['id']))
    worker.work()
    assert status(job)['status'] == 'failed'
    assert all(call.args[0] == '/health' for call in worker._request.call_args_list)


def test_offline(endpoint):
    worker._request.side_effect = ConnectionRefusedError()
    assert not send(endpoint, 'quote')['eligible']
    assert send(endpoint) == {'error': 'offline'}
    assert status(endpoint) == {'error': 'unknown'}


@pytest.mark.parametrize('output', [
    completion(dict(ANSWER, command='run')), completion(dict(ANSWER, answer='  ')),
    completion(dict(ANSWER, certainty='YES')), completion(dict(ANSWER, answer='x' * 1025)),
    {'choices': [{'finish_reason': 'length', 'message': {'content': json.dumps(ANSWER)}}]},
    {'choices': [{'finish_reason': 'stop', 'message': {'content': json.dumps(ANSWER), 'tool_calls': [{}]}}]},
    {'choices': []},
])
def test_bad_response_never_reaches_owner(endpoint, output):
    worker._request.return_value = output
    send(endpoint)
    worker.work()
    result = status(endpoint)
    assert result['status'] == 'failed' and 'result' not in result


@pytest.mark.parametrize('raw', [b'{"op":"card","op":"card"}', b'{"n":1e999}', b'{"n":NaN}',
                                 b'[' * 5000, b' ' * 20000, b'{}{}'])
def test_rpc_rejects_invalid_json(endpoint, monkeypatch, capsys, raw):
    monkeypatch.delenv('SSH_ORIGINAL_COMMAND', raising=False)
    monkeypatch.setattr(worker.os, 'umask', lambda _mode: None)
    monkeypatch.setattr(worker.sys, 'stdin', SimpleNamespace(buffer=BytesIO(raw)))
    worker.main(['rpc'])
    assert json.loads(capsys.readouterr().out) == {'error': 'invalid'}
    worker._request.assert_not_called()


def test_restricted_command(endpoint, monkeypatch, capsys):
    monkeypatch.setenv('SSH_ORIGINAL_COMMAND', 'work')
    monkeypatch.setattr(worker.os, 'umask', lambda _mode: None)
    worker.main(['rpc'])
    assert json.loads(capsys.readouterr().out) == {'error': 'restricted'}
    worker._request.assert_not_called()
