"""Code path/identity contracts and strict save preconditions; no live runtime."""
from copy import deepcopy
import json
from pathlib import Path
import runpy
from threading import Event

from jsonschema import Draft202012Validator
import pytest

from pandora.contract_validation import ArgumentValidationError
from pandora.project_contract import MODES, project_path, schema, validate_project
from pandora.operation_routes import (PAYLOAD_MODE_ROUTES, PinnedOperationActions,
    operation_schema, resolve_route, route_choices, validate_operation_binding)
from pandora.mini_task_executor import MiniTaskExecutor
from pandora.project_runtime import execute_project
from pandora.workspace_edits import SourceEditError, source_sha256


def branch(mode):
    return next(part for part in schema()['oneOf'] if part['properties']['mode']['const'] == mode)


@pytest.mark.parametrize('supplied,canonical', [
    ('', ''), ('/work', ''), ('/work/', ''), ('demo', 'demo'),
    ('/work/demo', 'demo'), ('/work/demo/nested', 'demo/nested'),
    ('work/demo', 'work/demo'), ('space name/part.py', 'space name/part.py'),
])
def test_project_folder_has_one_canonical_virtual_root(supplied, canonical):
    request = {'mode': 'list', 'project_path': supplied}
    original = deepcopy(request)
    Draft202012Validator(branch('list')).validate(request)
    assert project_path(supplied) == canonical
    assert validate_project(request)['project_path'] == canonical
    assert request == original


@pytest.mark.parametrize('path', [
    '/data/demo', '/other/demo', '/workspace/demo', '../demo', '/work/../demo',
    '/work//demo', '/work/./demo', '/work/demo/', 'C:/demo', 'demo\\child',
    'demo\n', 'demo\0part', '/work/' + 'x' * 1025, 'x' * 1025,
])
def test_project_folder_schema_and_validator_reject_the_same_unsafe_paths(path):
    request = {'mode': 'list', 'project_path': path}
    assert not Draft202012Validator(branch('list')).is_valid(request)
    with pytest.raises(ArgumentValidationError) as caught:
        validate_project(request)
    assert caught.value.diagnostic()['path'] == 'parameters.payload.project_path'


@pytest.mark.parametrize('path', ['', '/work/demo/main.py', '/data/main.py', '../main.py', 'a//b.py', 'main.py\n'])
def test_child_file_paths_stay_relative_to_project_folder(path):
    request = {'mode': 'inspect', 'project_path': '/work/demo', 'path': path}
    assert not Draft202012Validator(branch('inspect')).is_valid(request)
    with pytest.raises(ArgumentValidationError):
        validate_project(request)


def test_schema_explains_distinct_preconditions_and_omitted_not_empty_entry():
    save = branch('save')
    props = save['properties']
    assert 'new' in props['expected_sha256']['description']
    assert 'project revision' in props['expected_sha256']['description']
    request = {'mode': 'save', 'path': 'main.py', 'content': '', 'expected_sha256': 'new'}
    Draft202012Validator(save).validate(request)
    assert validate_project(request)['content'] == ''
    for value in ('', 'new\n', 'A' * 64, 'guess'):
        bad = dict(request, expected_sha256=value)
        assert not Draft202012Validator(save).is_valid(bad)
        with pytest.raises(ArgumentValidationError) as caught:
            validate_project(bad)
        assert caught.value.diagnostic()['path'] == 'parameters.payload.expected_sha256'
    launch = {'mode': 'launch', 'runtime': 'python', 'expected_revision': 'a' * 64}
    Draft202012Validator(branch('launch')).validate(launch)
    assert 'entry' not in validate_project(launch)
    for change in ({'expected_revision': 'new'}, {'entry': ''}):
        bad = dict(launch, **change)
        assert not Draft202012Validator(branch('launch')).is_valid(bad)
        with pytest.raises(ArgumentValidationError):
            validate_project(bad)


def test_project_mode_choices_use_only_the_canonical_selected_schema():
    offered = {mode for operation, mode in PAYLOAD_MODE_ROUTES.values() if operation == 'project'}
    assert offered == set(MODES)
    for mode in MODES:
        label = 'vm_project_' + mode
        assert label not in route_choices(['mini_task'])
        assert label in route_choices(['mini_task'], payload_modes=True)
        assert resolve_route(label, ['mini_task'], payload_modes=True) == ('mini_task', 'project')
        with pytest.raises(ValueError):
            resolve_route(label, ['read_self'], payload_modes=True)
        selected = operation_schema('project', payload_mode=mode)
        assert selected['properties']['payload']['contentSchema'] == branch(mode)
    call = {'action': 'mini_task', 'parameters': {'operation': 'project',
            'payload': json.dumps({'mode': 'list', 'project_path': '/work/demo'})}}
    original = deepcopy(call)
    assert validate_operation_binding(call, 'project', payload_mode='list') is call
    assert call == original
    with pytest.raises(ValueError, match='selected payload mode'):
        validate_operation_binding(call, 'project', payload_mode='save')


def test_guest_project_contract_matches_host_without_host_runtime(monkeypatch):
    import pandora.project_contract as contract
    source = Path(contract.__file__)
    monkeypatch.syspath_prepend(str(source.parent))
    guest = runpy.run_path(str(source))
    assert guest['schema']() == schema()
    assert guest['validate_project']({'mode': 'list', 'project_path': '/work/demo'})['project_path'] == 'demo'


def test_missing_existing_and_empty_files_have_distinct_truthful_conflicts(tmp_path):
    import uuid
    executor = MiniTaskExecutor(tmp_path, enabled=True)
    session = str(uuid.uuid4())
    executor.register_workspace(session)
    original = {'demo/empty.py': '', 'demo/main.py': 'old source'}
    executor._save_files(session, original)
    for name, expected, exists in [('missing.py', 'a' * 64, False),
                                   ('empty.py', 'new', True), ('main.py', 'a' * 64, True)]:
        with pytest.raises(SourceEditError) as caught:
            execute_project(executor, session, {'mode': 'save', 'project_path': '/work/demo',
                'path': name, 'content': 'replacement', 'expected_sha256': expected})
        receipt = caught.value.details
        assert receipt['exists'] is exists and receipt['workspace_changed'] is False
        assert receipt['project_path'] == 'demo' and receipt['path'] == name
        assert receipt['reason'] == ('stale_source' if exists else 'missing_source')
        observed = source_sha256(original['demo/' + name]) if exists else None
        assert receipt['observed_sha256'] == receipt['content_sha256'] == observed
        assert executor._files(session) == original
    saved = execute_project(executor, session, {'mode': 'save', 'project_path': '/work/demo',
        'path': 'missing.py', 'content': '', 'expected_sha256': 'new'})
    assert saved['file']['sha256'] == source_sha256('')
    assert executor._files(session)['demo/missing.py'] == ''


def test_inspect_absence_is_a_failed_read_with_exact_current_file_state(tmp_path):
    import uuid
    from tests.test_project_integration import worker
    from pandora.project_client import ProjectClient, ProjectError
    from tests.test_project_client import Sandbox
    executor = MiniTaskExecutor(tmp_path, enabled=True)
    session = str(uuid.uuid4())
    executor.register_workspace(session)
    executor._save_files(session, {'demo/empty.py': ''})
    revision = execute_project(executor, session, {'mode': 'list', 'project_path': 'demo'})['project']['revision']
    instance = worker()
    instance._executor.return_value = executor
    missing = instance.handle({'op': 'project_control', 'session_id': session,
        'payload': {'mode': 'inspect', 'project_path': '/work/demo', 'path': 'missing.py'}})
    assert missing['ok'] is False and missing['error'] == 'FileNotFoundError'
    assert missing['file_state'] == {'source': 'pandora.project_runtime', 'exists': False,
        'project_path': 'demo', 'path': 'missing.py', 'sha256': None, 'project_revision': revision}
    assert missing['code_executed'] is False and 'source_edit' not in missing and 'file' not in missing
    instance._require_work.assert_not_called()
    sandbox = Sandbox()
    sandbox.response = missing
    with pytest.raises(ProjectError):
        ProjectClient(sandbox).read('demo', 'missing.py')
    empty = instance.handle({'op': 'project_control', 'session_id': session,
        'payload': {'mode': 'inspect', 'project_path': '/work/demo', 'path': 'empty.py'}})
    assert empty['ok'] is True and empty['file']['content'] == ''
    assert empty['file']['sha256'] == source_sha256('') and 'file_state' not in empty


def test_generic_filesystem_failure_is_not_claimed_as_known_absence(monkeypatch):
    import uuid
    from tests.test_project_integration import worker
    def failure(*args, **kwargs):
        raise FileNotFoundError('An unrelated internal file could not be read.')
    monkeypatch.setattr('pandora.project_runtime.execute_project', failure)
    result = worker().handle({'op': 'project_control', 'session_id': str(uuid.uuid4()),
        'payload': {'mode': 'inspect', 'path': 'main.py'}})
    assert result['ok'] is False and 'file_state' not in result


def test_fake_strata_generates_small_project_mode_and_rejects_bad_hash():
    from tests.test_strata_tools import FakeClient, MODEL, MESSAGES, request_schema
    from pandora.reflection import ReflectionError
    raw = {'intent': 'Save chosen source.', 'action': 'mini_task', 'parameters': {
        'operation': 'project', 'payload': json.dumps({'mode': 'save', 'project_path': '/work/demo',
            'path': 'main.py', 'content': 'print(1)', 'expected_sha256': 'new'})},
        'appraisal': {}, 'summary': 'Save the source for verification.'}
    selected = PinnedOperationActions('project', payload_mode='save')
    client = FakeClient(json.dumps(raw))
    output = ''.join(client.stream_grounded_plan(MODEL, MESSAGES, Event(),
        catalog={'skills': [], 'tasks': []}, actions=selected))
    assert json.loads(output) == raw
    sent = request_schema(client.requests[-1][1])
    content = sent['anyOf'][0]['properties']['parameters']['properties']['payload']
    assert content['type'] == 'object'
    assert content['properties']['mode']['const'] == 'save'
    assert len(json.dumps(content)) < len(json.dumps(schema())) / 2
    bad = json.loads(raw['parameters']['payload'])
    bad['expected_sha256'] = ''
    raw['parameters']['payload'] = json.dumps(bad)
    emitted = []
    client = FakeClient(json.dumps(raw))
    with pytest.raises(ReflectionError) as caught:
        emitted.extend(client.stream_grounded_plan(MODEL, MESSAGES, Event(),
            catalog={'skills': [], 'tasks': []}, actions=selected))
    assert isinstance(caught.value.__cause__, ArgumentValidationError)
    assert caught.value.__cause__.diagnostic()['path'] == 'parameters.payload.expected_sha256'
    assert emitted == []
