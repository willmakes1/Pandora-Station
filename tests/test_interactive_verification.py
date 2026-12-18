"""Local mocks of a guest build and its public frame receipt."""
import hashlib
from threading import Event
from types import SimpleNamespace

import pytest

from pandora.mini_task_contract import validate_mini_task
from pandora.project_brief import evidence_observation
from pandora.project_verification import completion_guard, record_workspace_result, verify_project
from pandora.workspace_progress import BuildFollowThrough, WorkspaceProgress
from tests.test_coding_project_followthrough import observation, REQUEST, SESSION


def native(mode, *, build='b'*64):
    receipt, raw = observation(mode)
    data = raw['result']['result']
    data['run'].update(preview={'kind':'native'}, build_id=build, assets=[
        dict(path='mesh.glb', target='model.glb', sha256=hashlib.sha256(b'mesh').hexdigest(), bytes=4)])
    if mode == 'observe':
        data['frame'] = dict(path='frame.png', sha256=hashlib.sha256(b'frame').hexdigest(), width=640, height=480)
    return receipt, raw


def test_run_logs_dont_replace_native_frame_or_carry_to_another_build():
    guard = BuildFollowThrough(REQUEST, WorkspaceProgress())
    guard.observe(*native('launch'))
    guard.observe(*native('logs'))
    assert 'observe_native_project_frame' in str(guard.missing())
    guard.observe(*native('observe'))
    guard.observe(*native('status'))
    assert not guard.missing()
    assert guard.coding_projects['demo']['run']['frame']['activity_id'] == 'a'*32
    guard.observe(*native('logs', build='c'*64))
    assert 'observe_native_project_frame' in str(guard.missing())


def test_interactive_verification_checks_sources_assets_and_frames(tmp_path):
    receipt, raw = native('observe')
    activity = dict(harness_work_item_id='task', plan=receipt['call'], **raw)
    assert evidence_observation(activity, 'task')['frame']['width'] == 640
    memory = SimpleNamespace(_owned_data_root=tmp_path,
        current_agenda=lambda: {'id':'test', 'text':'Build app'}, get_activity=lambda _: activity)
    params = dict(operation='verify_project', kind='interactive', path='demo',
                  required_files=['main.gd'], evidence_ids=['a'*32])
    validate_mini_task(dict(params, path='/work'))
    validate_mini_task(params)
    data = {'mesh.glb': b'mesh', 'frame.png': b'frame'}
    project = native('launch')[1]['result']['result']['project']
    project['files'][0]['bytes'] = 80
    def copy(session, area, path, sink):
        assert area == 'data' and session == SESSION
        return sink.write(data[path])
    files = SimpleNamespace(copy=copy, remote=SimpleNamespace(request=lambda req:
        {'ok':True, 'run':raw['result']['result']['run'], 'project':project}))
    def verify():
        return verify_project(params, memory=memory, files=files, session_id=SESSION,
                              cancel=Event(), check=lambda: None)
    record_workspace_result(memory, native('launch')[1]['result'])
    result = verify()
    assert result['passed'] and not result['behavior_verified'] and len(result['evidence']) == 3
    completion_guard(memory)
    for path in data:
        original = data[path]
        data[path] = b'changed'
        assert not verify()['passed']
        data[path] = original
    project['revision'] = 'd'*64
    assert not verify()['passed']
    project['revision'] = 'a'*64
    assert verify()['passed']
    record_workspace_result(memory, native('launch', build='f'*64)[1]['result'])
    with pytest.raises(ValueError, match='current completion evidence'):
        completion_guard(memory)
    assert not verify()['passed']
