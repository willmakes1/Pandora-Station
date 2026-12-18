"""Project RPC payloads and source protection; no real guest or code execution."""
from types import SimpleNamespace
import uuid

import pytest

from pandora.project_client import ProjectClient, ProjectError
from pandora.project_contract import validate_project


SESSION = str(uuid.uuid4())
RUN = str(uuid.uuid4())
SHA = 'a' * 64


class Sandbox:
    session_id = SESSION
    def __init__(self):
        self.calls, self.opened = [], []
        self.active = SESSION
        self.response = {'ok': True}
        self.remote = SimpleNamespace(request=self.request)
    def request(self, request):
        assert request['op'] == 'project_control'
        assert request['session_id'] == SESSION
        validate_project(request['payload'])
        self.calls.append(request['payload'])
        return self.response
    def status(self):
        return dict(execution_available=True, review_required=False, active_work_session=self.active)
    def open(self, session):
        self.opened.append(session)
        return dict(opened=True, session_id=session, review_required=False)


def test_all_rpc_modes_match_guest_contract():
    sandbox = Sandbox()
    client = ProjectClient(sandbox)
    client.capabilities()
    client.files('game')
    client.save('game', 'main.py', 'print(1)', SHA)
    client.launch('game', 'python', SHA, entry='main.py', args=['--debug'])
    client.status(RUN)
    client.logs(RUN)
    client.stop(RUN)
    client.control('changes', run_id=RUN)
    client.control('apply', run_id=RUN, paths=['main.py'], expected_changes_revision=SHA)
    assert sandbox.calls[0] == {'mode': 'capabilities'}
    assert all('project_path' not in row for row in sandbox.calls[4:])
    assert sandbox.calls[2]['expected_sha256'] == SHA
    assert sandbox.calls[3]['expected_revision'] == SHA


def test_read_only_browsing_never_admits_or_starts_work():
    sandbox = Sandbox()
    sandbox.active = None
    client = ProjectClient(sandbox)
    client.capabilities()
    client.files()
    assert sandbox.opened == []
    client.save('', 'main.py', '', 'new')
    assert sandbox.opened == [SESSION]


def test_cannot_replace_another_active_workspace():
    sandbox = Sandbox()
    sandbox.active = str(uuid.uuid4())
    with pytest.raises(PermissionError, match='Another workspace'):
        ProjectClient(sandbox).launch('', 'web', SHA)
    assert sandbox.calls == []
    assert sandbox.opened == []


def test_conflict_is_reported_without_retry():
    sandbox = Sandbox()
    sandbox.response = {'ok': False, 'message': 'Source conflict'}
    with pytest.raises(ProjectError, match='Source conflict'):
        ProjectClient(sandbox).save('', 'main.py', 'changed', SHA)
    assert len(sandbox.calls) == 1


def test_operator_takeover_is_outside_agent_contract_and_checks_confirmation():
    sandbox = Sandbox()
    client = ProjectClient(sandbox)
    with pytest.raises(ValueError):
        validate_project({'mode': 'takeover', 'run_id': RUN, 'owner': 'user'})
    def transfer(request):
        assert request == {'op': 'project_takeover', 'session_id': SESSION, 'run_id': RUN, 'owner': 'user'}
        return {'ok': True, 'run': {'run_id': RUN, 'input_owner': 'user'}}
    sandbox.remote.request = transfer
    assert client.takeover(RUN, 'user')['run']['input_owner'] == 'user'
    sandbox.remote.request = lambda request: {'ok': True, 'run': {'run_id': str(uuid.uuid4()), 'input_owner': 'user'}}
    with pytest.raises(OSError, match='not confirmed'):
        client.takeover(RUN, 'user')


def test_read_rejects_changes_between_pages():
    sandbox = Sandbox()
    responses = iter([
        {'file': {'sha256': SHA, 'bytes': 10, 'content': 'first', 'next_offset': 5}},
        {'file': {'sha256': 'b' * 64, 'bytes': 10, 'content': 'later', 'next_offset': None}},
    ])
    sandbox.remote.request = lambda request: next(responses)
    with pytest.raises(OSError, match='changed while being read'):
        ProjectClient(sandbox).read('', 'main.py')


def test_read_combines_complete_pages():
    sandbox = Sandbox()
    responses = iter([
        {'file': {'sha256': SHA, 'bytes': 10, 'content': 'first', 'next_offset': 5}},
        {'file': {'sha256': SHA, 'bytes': 10, 'content': 'later', 'next_offset': None}},
    ])
    sandbox.remote.request = lambda request: next(responses)
    assert ProjectClient(sandbox).read('', 'main.py')['file']['content'] == 'firstlater'


def test_asset_snapshot_declarations_are_explicit_and_contract_checked():
    sandbox = Sandbox()
    assets = [{'path': 'models/scene.glb', 'target': 'assets/scene.glb', 'expected_sha256': SHA}]
    ProjectClient(sandbox).launch('game', 'godot', SHA, assets=assets)
    assert sandbox.calls[-1]['assets'] == assets
