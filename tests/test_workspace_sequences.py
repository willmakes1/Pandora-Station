import json
from pathlib import Path
import threading

import pytest

from pandora.workspace_sequences import execute_workspace_sequence, validate_sequence_payload


def request(**extra):
    return dict(mode='start', steps=[{'operation': 'list'}, {'operation': 'list_artifacts'},
                                    {'operation': 'read', 'path': 'example.py'}], **extra)


def call(tmp_path, payload, dispatch, activity_id='start', cancel=None, **extra):
    return execute_workspace_sequence(payload, activity_id=activity_id,
        cancel=cancel or threading.Event(), dispatch=dispatch, root=tmp_path, **extra)


def test_saved_receipt_chain_across_checkpoint(tmp_path):
    run_id = '12345678-1234-1234-1234-123456789012'
    frame = 'preview-frames/' + 'b' * 64 + '.png'
    def project(mode, **kwargs):
        return dict(operation='project', payload=json.dumps(dict(mode=mode, **kwargs)))
    plan = dict(mode='start', checkpoints=[2], steps=[
        project('list', project_path='app'),
        dict(project('launch', runtime='godot', project_path='/work/app'), bindings={
            'payload.expected_revision': dict(step=1, pointer='/result/project/revision')}),
        dict(project('observe'), bindings={'payload.run_id': dict(step=2, pointer='/result/run/run_id')}),
        dict(operation='review_artifact', goal='Compare', bindings={
            'before_path': dict(step=3, pointer='/result/frame/path'),
            'path': dict(step=3, pointer='/result/frame/path')})])
    effects = []
    def dispatch(step, identity):
        effects.append(step)
        assert 'bindings' not in step
        response = [dict(project=dict(revision='a'*64, project_path='app')),
                    dict(run=dict(run_id=run_id)), dict(frame=dict(path=frame)), {}][len(effects)-1]
        return dict(operation=step['operation'], ok=True, result=response)
    saved = call(tmp_path, plan, dispatch)
    assert saved['status'] == 'checkpoint' and len(effects) == 2
    assert json.loads(effects[1]['payload'])['expected_revision'] == 'a'*64
    done = call(tmp_path, dict(mode='continue', id=saved['id']), dispatch, 'resume')
    assert done['status'] == 'completed' and len(effects) == 4
    assert json.loads(effects[2]['payload'])['run_id'] == run_id
    assert effects[-1]['path'] == effects[-1]['before_path'] == frame


def test_missing_binding_blocks_before_effect_and_preserves_receipts(tmp_path):
    seen = []
    def dispatch(params, identity):
        seen.append(params)
        return dict(ok=True, operation=params['operation'], result={})
    plan = dict(mode='start', steps=[dict(operation='list'), dict(operation='read',
        bindings=dict(path=dict(step=1, pointer='/result/files/0/path')))])
    saved = call(tmp_path, plan, dispatch)
    assert saved['status'] == 'blocked' and saved['completed_steps'] == 1 and len(seen) == 1
    assert saved['steps'][1]['status'] == 'blocked'
    assert call(tmp_path, dict(mode='continue', id=saved['id']), dispatch, 'retry')['continuation_blocked']
    assert len(seen) == 1


def test_bad_binding_or_unsafe_destination_fails_before_first_step(tmp_path):
    for operation, number, key in [('read', 2, 'path'), ('write', 1, 'path'), ('read', 1, 'operation')]:
        plan = dict(mode='start', steps=[dict(operation='list'), dict(operation=operation,
            bindings={key: dict(step=number, pointer='/path')})])
        with pytest.raises(ValueError):
            call(tmp_path, plan, lambda *args: pytest.fail('Unexpected dispatch'))
    assert not list(tmp_path.iterdir())


def test_checkpoint_and_durable_continue_never_repeat_completed_steps(tmp_path):
    seen = []
    def dispatch(params, identity):
        seen.append((params, identity))
        return {'ok': True, 'operation': params['operation'], 'result': {'text': 'actual data'}}
    first = call(tmp_path, request(checkpoints=[2]), dispatch)
    assert first['status'] == 'checkpoint' and first['completed_steps'] == 2
    assert first['remaining_steps'] == 1 and len(seen) == 2
    assert all('receipt' not in step for step in first['steps'])
    repeated = call(tmp_path, request(checkpoints=[2]), dispatch)
    assert repeated['deduplicated'] and len(seen) == 2
    status = call(tmp_path, {'mode': 'status', 'id': first['id'], 'offset': 1, 'limit': 1}, dispatch)
    assert status['steps'][0]['receipt']['result']['text'] == 'actual data'
    assert status['next_offset'] == 2
    last = call(tmp_path, {'mode': 'continue', 'id': first['id']}, dispatch, 'continue')
    assert last['status'] == 'completed' and last['completed_steps'] == 3
    assert [row[0]['operation'] for row in seen] == ['list', 'list_artifacts', 'read']
    assert len({row[1] for row in seen}) == 3
    call(tmp_path, {'mode': 'continue', 'id': first['id']}, dispatch, 'continue')
    assert len(seen) == 3


def test_invalid_tail_or_nested_sequence_fails_before_dispatch_or_journal(tmp_path):
    seen = []
    for bad in ({'operation': 'unknown'}, {'operation': 'action_sequence', 'payload': '{}'},
                {'operation': 'read', 'path': '../outside'}):
        payload = request()
        payload['steps'].append(bad)
        with pytest.raises(ValueError):
            call(tmp_path, payload, lambda *args: seen.append(args))
    assert not seen and not list(tmp_path.iterdir())
    with pytest.raises(ValueError):
        validate_sequence_payload(request(checkpoints=[4]))


@pytest.mark.parametrize('receipt', [
    {'ok': False}, {'ok': True, 'exit_code': 1}, {'ok': True, 'result': {'ok': False}},
    {'ok': True, 'result': {'status': 'blocked'}}, {'ok': True, 'verification': {'passed': False}},
    {'ok': True, 'result': {'source_geometry': {'passed': False}}},
    {'ok': True, 'editable_scene': {'passed': False}}])
def test_semantic_failure_blocks_tail_and_cannot_be_continued(tmp_path, receipt):
    seen = []
    def dispatch(params, identity):
        seen.append(params)
        return receipt
    result = call(tmp_path, request(), dispatch)
    assert result['status'] == 'failed' and result['completed_steps'] == 0
    assert result['next_index'] == 1 and len(seen) == 1
    resumed = call(tmp_path, {'mode': 'continue', 'id': result['id']}, dispatch, 'retry')
    assert resumed['continuation_blocked'] and len(seen) == 1


def test_unknown_side_effect_is_not_replayed_after_restart(tmp_path):
    seen = []
    def dispatch(params, identity):
        seen.append(params)
        raise ConnectionError('Connection lost after request.')
    result = call(tmp_path, request(), dispatch)
    assert result['status'] == 'uncertain' and result['next_index'] == 0
    status = json.loads((tmp_path/result['id']/'state.json').read_text())
    assert status['phase'] == 'inflight'
    resumed = call(tmp_path, {'mode': 'continue', 'id': result['id']}, dispatch, 'retry')
    assert resumed['continuation_blocked'] and len(seen) == 1


def test_cancel_preserves_completed_prefix_and_resume_starts_next_step(tmp_path):
    cancel, seen = threading.Event(), []
    def dispatch(params, identity):
        seen.append(params)
        cancel.set()
        return {'ok': True}
    result = call(tmp_path, request(), dispatch, cancel=cancel)
    assert result['status'] == 'interrupted' and result['next_index'] == 1
    def resume(params, identity):
        seen.append(params)
        return {'ok': True}
    result = call(tmp_path, {'mode': 'continue', 'id': result['id']}, resume, 'resume')
    assert result['status'] == 'completed' and len(seen) == 3


def test_concurrent_continue_is_rejected_while_status_remains_readable(tmp_path):
    started, release = threading.Event(), threading.Event()
    initial = call(tmp_path, request(checkpoints=[1]), lambda *args: {'ok': True})
    result = []
    def blocking(params, identity):
        started.set()
        assert release.wait(3)
        return {'ok': True}
    thread = threading.Thread(target=lambda: result.append(call(tmp_path,
        {'mode': 'continue', 'id': initial['id']}, blocking, 'resume')))
    thread.start()
    try:
        assert started.wait(3)
        status = call(tmp_path, {'mode': 'status', 'id': initial['id']}, blocking)
        assert status['phase'] == 'inflight'
        with pytest.raises(RuntimeError, match='already executing'):
            call(tmp_path, {'mode': 'continue', 'id': initial['id']}, blocking, 'other')
    finally:
        release.set()
        thread.join(3)
    assert result[0]['status'] == 'completed'


def test_production_journaling_requires_existing_storage_budget():
    with pytest.raises(RuntimeError, match='storage budget'):
        execute_workspace_sequence(request(), activity_id='fixture', cancel=threading.Event(),
                                   dispatch=lambda *args: {'ok': True})


def test_journal_writes_reserve_storage_and_linked_root_is_rejected(tmp_path):
    class Budget:
        def __init__(self): self.reserved, self.committed = [], []
        def reserve(self, size): self.reserved.append(size); return len(self.reserved)
        def commit(self, token, size): self.committed.append((token, size))
    budget = Budget()
    call(tmp_path/'real', request(), lambda *args: {'ok': True}, storage=budget)
    assert len(budget.reserved) == len(budget.committed)
    assert all(size <= budget.reserved[token-1] for token, size in budget.committed)
    link = tmp_path/'linked'
    try:
        link.symlink_to(tmp_path/'real', target_is_directory=True)
    except OSError:
        pytest.skip('Local symlink creation unavailable.')
    with pytest.raises(ValueError, match='symlink|reparse'):
        call(link, request(), lambda *args: {'ok': True})
