"""Saved Code receipts only: no VM, model, process, or game execution."""
import copy
import hashlib
import json
import uuid

import pytest

from pandora.capability_focus import capability_focus, focused_route_menu
from pandora.conversation_router import PURPOSES
from pandora.conversation_tools import tool_result_message
from pandora.operation_routes import route_menu
from pandora.task_handoff import TaskHandoff, pending_project_handoff, resumed_build_handoff
from pandora.workspace_progress import (BuildFollowThrough, WorkspaceProgress,
    coding_project_observation, requested_build_kind)


SESSION = str(uuid.uuid4())
RUN = str(uuid.uuid4())
REQUEST = 'Build a small original 3D Godot game and test the saved project.'


def observation(mode, *, revision='a'*64, run_revision=None, state='running', exit_code=None,
                run_id=RUN, session=SESSION, content='', activity='a'*32, runtime='godot'):
    payload = {'mode': mode}
    result = {'ok': True}
    if mode in {'save', 'list', 'inspect', 'launch'}:
        payload['project_path'] = 'demo'
        result['project'] = {'project_path': 'demo', 'revision': revision,
                             'files': [{'path': 'main.gd', 'sha256': 'f'*64}]}
    if mode == 'save':
        payload.update(path='main.gd', content=content, expected_sha256='new')
        result['file'] = {'path': 'main.gd', 'sha256': hashlib.sha256(content.encode()).hexdigest()}
    if mode == 'inspect':
        payload['path'] = 'main.gd'
        result['file'] = {'path': 'main.gd', 'content': content, 'sha256': 'f'*64, 'offset': 0}
    if mode == 'launch':
        payload.update(runtime=runtime, expected_revision=run_revision or revision)
    if mode in {'launch', 'status', 'logs', 'stop', 'observe'}:
        if mode != 'launch':
            payload['run_id'] = run_id
        # The guest's _public_run strips session_id. The host binds it below.
        result['run'] = {'run_id': run_id, 'project_path': 'demo',
            'revision': run_revision or revision, 'runtime': runtime, 'state': state}
        if exit_code is not None:
            result['run']['exit_code'] = exit_code
    if mode == 'logs':
        result['logs'] = {'content': content, 'offset': 0, 'next_offset': len(content), 'truncated': False}
    call = {'action': 'mini_task', 'parameters': {'operation': 'project', 'payload': json.dumps(payload)}}
    raw = {'status': 'completed', 'activity_id': activity, 'result': {
        'ok': True, 'operation': 'project', 'session_id': session, 'request_id': str(uuid.uuid4()),
        'execution_scope': 'isolated_vm_project', 'correctness_verified': False, 'result': result}}
    message = tool_result_message(call, raw)
    return message['_tool_receipt'], raw


def test_building_and_playing_have_distinct_focus_without_hiding_tools():
    focus = capability_focus(REQUEST)
    assert focus[0] == 'code' and 'interaction' not in focus
    assert 'interaction' in capability_focus('Play the existing ARC-AGI game.')
    assert 'code' in capability_focus('Continue.', [{'call': {'action': 'mini_task', 'parameters': {'operation': 'project'}}}])
    actions = ['mini_task', 'read_self']
    before = route_menu(actions, PURPOSES, operations=True).splitlines()
    after = focused_route_menu(actions, PURPOSES, operations=True, focus=focus)
    assert sorted(line for line in after.splitlines() if line in before) == sorted(before)
    assert after.index('vm_project:') < after.index('vm_visual_interact:')


@pytest.mark.parametrize('prompt,kind', [(REQUEST, 'software'),
    ('Build a Python app and run its tests.', 'software'),
    ('Start a fresh coding project named Glide in /work/glide.\n\nDesign and build a 3D Godot game. Inspect the controls.', 'software'),
    ('Start a new project: Create a Blender mesh and verify the export.', 'geometry'),
    ('Start a new project. Explain how you would build and test an app.', None),
    ('Start a new project. Create a plan to build and test a Python app.', None),
    ('Start a fresh coding project. Do not build or run the app yet.', None),
    ('Build a 3D Godot game with imported .glb assets and test it.', 'software'),
    ('Create a Blender mesh with Python and verify its saved output.', 'geometry'),
    ('Build and verify a printable game token in Blender.', 'geometry'),
    ('Build a 3D model and inspect its exported STL.', 'geometry'),
    ('Explain how you would create a Godot game and test it.', None),
    ('Create a plan to build a game and test it.', None)])
def test_deliverable_kind_preserves_cad_without_treating_3d_software_as_geometry(prompt, kind):
    assert requested_build_kind(prompt) == kind


def test_saved_revision_launch_status_and_logs_are_separate_evidence():
    guard = BuildFollowThrough(REQUEST, WorkspaceProgress(), suggestion=True)
    guard.observe(*observation('list'))
    assert not guard.adopted
    guard.observe(*observation('save'))
    assert guard.adopted and 'run_current_saved_project_revision' in str(guard.missing())
    guard.observe(*observation('launch'))
    assert 'inspect_project_run_status' in str(guard.missing())
    guard.observe(*observation('status'))
    assert 'inspect_project_run_output' in str(guard.missing())
    guard.observe(*observation('logs', content='All tests passed!'))
    assert not guard.missing()  # Runtime evidence only; the log claim is not a verdict.
    snapshot = guard.snapshot()
    assert snapshot['goal_completion_verified'] is False
    assert snapshot['pending_work'][0]['needed_evidence'] == 'review_original_acceptance_criteria'
    assert 'geometry' not in str(snapshot['missing_necessary_evidence'])
    assert 'All tests passed' not in json.dumps(snapshot)
    guard.observe(*observation('save', revision='b'*64))
    assert 'run_current_saved_project_revision' in str(guard.missing())
    guard.observe(*observation('logs', revision='a'*64))
    assert 'run_current_saved_project_revision' in str(guard.missing())


def test_failed_or_editor_run_and_an_old_run_do_not_verify_new_source():
    guard = BuildFollowThrough(REQUEST, WorkspaceProgress())
    guard.observe(*observation('launch'))
    guard.observe(*observation('logs', state='failed', exit_code=1, content='All done'))
    assert 'resolve_project_run_failure' in str(guard.missing())
    guard.observe(*observation('inspect'))
    assert 'resolve_project_run_failure' in str(guard.missing())
    next_run = str(uuid.uuid4())
    guard.observe(*observation('launch', revision='b'*64, run_id=next_run))
    guard.observe(*observation('logs', revision='b'*64, run_id=next_run, state='exited', exit_code=0))
    assert not guard.missing()
    guard.observe(*observation('logs', state='failed', exit_code=1))
    assert not guard.missing()  # Inspecting an old run cannot replace the current one.
    guard.observe(*observation('launch', revision='b'*64, run_id=str(uuid.uuid4()), runtime='editor'))
    assert 'run_project_outside_editor' in str(guard.missing())


def test_launch_that_already_exited_still_needs_an_output_check():
    guard = BuildFollowThrough(REQUEST, WorkspaceProgress())
    guard.observe(*observation('launch', state='exited', exit_code=0))
    assert guard.missing()
    guard.observe(*observation('logs', state='exited', exit_code=0))
    assert not guard.missing()


@pytest.mark.parametrize('mutation', ['wrong_scope', 'wrong_run', 'traversal', 'wrong_session', 'claimed_success'])
def test_unmatched_or_untrusted_receipts_do_not_become_progress(mutation):
    receipt, raw = observation('status')
    if mutation == 'wrong_scope':
        receipt['outcome']['scope'] = 'model_authored'
    elif mutation == 'wrong_run':
        raw['result']['result']['run']['run_id'] = str(uuid.uuid4())
    elif mutation == 'traversal':
        raw['result']['result']['run']['project_path'] = '../outside'
    elif mutation == 'wrong_session':
        raw['result']['result']['run']['session_id'] = str(uuid.uuid4())
    else:
        raw['result']['correctness_verified'] = True
    assert coding_project_observation(receipt, raw) is None


def test_handoff_persists_compact_state_and_resume_rechecks_current_evidence():
    workspace = WorkspaceProgress()
    guard = BuildFollowThrough(REQUEST, workspace)
    tracker = TaskHandoff(REQUEST, session_id='chat', prompt_id='prompt', speaker_id='owner')
    for mode in ('save', 'launch', 'logs'):
        receipt, raw = observation(mode, content='large authored content '*500)
        guard.observe(receipt, raw)
        saved = tracker.capture(receipt, raw, workspace, guard)
    assert saved['evidence']['coding_projects'][0]['creation_activity_id'] == 'a'*32
    assert len(json.dumps(saved)) < 7000
    assert not saved['goal_completion_verified'] and not saved['execution_authorized']
    tracker.acknowledge('c'*32, saved['evidence_revision'])
    assert tracker.capture(receipt, raw, workspace, guard) is None
    resumed = BuildFollowThrough(REQUEST, WorkspaceProgress(), suggestion=True)
    resumed.resume_pending({'activity_id': 'c'*32, 'payload': saved})
    assert 'reinspect_current_project_source' in str(resumed.missing())
    resumed.observe(*observation('list'))
    assert 'recheck_saved_run_status_and_output' in str(resumed.missing())
    resumed.observe(*observation('status'))
    assert 'inspect_project_run_output' in str(resumed.missing())
    resumed.observe(*observation('logs'))
    assert not resumed.missing()
    resumed_tracker = TaskHandoff(REQUEST, session_id='newchat', prompt_id='prompt', speaker_id='owner')
    resumed_tracker.checkpoint_id = 'c'*32
    again_receipt, again_raw = observation('list', activity='d'*32)
    again = resumed_tracker.capture(again_receipt, again_raw, resumed.workspace, resumed)
    assert again['evidence']['coding_projects'][0]['creation_activity_id'] == 'a'*32


def test_coding_handoff_is_available_to_existing_pending_and_explicit_resume_paths():
    workspace = WorkspaceProgress()
    tracker = TaskHandoff(REQUEST, session_id='chat', prompt_id='prompt', speaker_id='owner')
    receipt, raw = observation('save')
    saved = tracker.capture(receipt, raw, workspace)
    class Memory:
        def list_activities(self, **kwargs):
            return [{'id': 'c'*32, 'status': 'completed', 'context': {'phase': 'task_handoff'}, 'result': saved}]
    memory = Memory()
    pending = pending_project_handoff(memory, speaker_id='owner')
    assert pending['projects'][0]['kind'] == 'coding_project'
    assert pending['projects'][0]['project_path'] == 'demo'
    assert pending['acceptance_id'] == 'a'*32
    assert pending_project_handoff(memory, speaker_id='other') is None
    resumed = resumed_build_handoff(memory, 'Continue the original Godot game.', speaker_id='owner')
    assert resumed['original_request'] == REQUEST


def test_session_switch_discards_old_project_run_evidence():
    guard = BuildFollowThrough(REQUEST, WorkspaceProgress())
    guard.observe(*observation('launch'))
    guard.observe(*observation('logs'))
    assert not guard.missing()
    guard.observe(*observation('save', session=str(uuid.uuid4())))
    assert 'run_current_saved_project_revision' in str(guard.missing())


@pytest.mark.parametrize('mode,usable', [('save', False), ('launch', False), ('list', False),
    ('inspect', True), ('status', True), ('logs', True)])
def test_task_bound_checklist_accepts_observations_not_launch_or_save(mode, usable):
    from pandora.project_brief import evidence_observation
    receipt, raw = observation(mode)
    activity = {'status': 'completed', 'harness_work_item_id': 'task',
                'plan': receipt['call'], 'result': raw['result']}
    result = evidence_observation(activity, 'task')
    assert result['usable'] is usable
    assert evidence_observation(activity, 'other')['usable'] is False
    if usable:
        assert result['status'] == 'inspected_output'
    activity['result']['execution_scope'] = 'model_authored'
    assert evidence_observation(activity, 'task')['usable'] is False


def test_failed_process_logs_cannot_support_a_met_check():
    from pandora.project_brief import evidence_observation
    receipt, raw = observation('logs', state='failed', exit_code=1, content='All checks passed')
    assert evidence_observation({'status': 'completed', 'harness_work_item_id': 'task',
        'plan': receipt['call'], 'result': raw['result']}, 'task')['usable'] is False


def test_stop_after_observed_output_preserves_check_but_unchecked_stop_does_not():
    guard = BuildFollowThrough(REQUEST, WorkspaceProgress())
    guard.observe(*observation('launch'))
    guard.observe(*observation('stop', state='stopped', exit_code=-15))
    assert guard.missing()
    guard.observe(*observation('launch', run_id=str(uuid.uuid4())))
    active = guard.coding_projects['demo']['run']['run_id']
    guard.observe(*observation('logs', run_id=active))
    guard.observe(*observation('stop', run_id=active, state='stopped', exit_code=-15))
    assert not guard.missing()
