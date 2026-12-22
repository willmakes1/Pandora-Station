"""Receipt projections only; no live memory, guest or model execution."""
import json
import uuid

import pytest

from pandora.code_execution_context import execution_context, with_execution_context
from pandora.project_brief import conversation_context
from tests.test_coding_project_followthrough import observation, SESSION, RUN

TASK = 'task-one'


def saved(mode, *, task=TASK, **kwargs):
    receipt, raw = observation(mode, **kwargs)
    return {'id': raw['activity_id'], 'status': 'completed', 'plan': receipt['call'],
        'result': raw['result'], 'harness_work_item_id': task,
        'created_at': '2026-12-15T22:00:00+00:00', 'updated_at': '2026-12-15T22:00:01+00:00'}


def missing(*, digest='a'*64):
    row = saved('inspect')
    row['result']['ok'] = False
    row['result']['result'] = {'ok': False, 'error': 'FileNotFoundError', 'file_state': {
        'source': 'pandora.project_runtime', 'exists': False, 'sha256': None,
        'project_path': 'demo', 'path': 'main.gd', 'project_revision': digest}}
    return row


def conflict(*, exists=False):
    row = saved('save')
    row['result']['ok'] = False
    row['result']['result'] = {'ok': False, 'error': 'source_conflict', 'source_edit': {
        'source': 'pandora.workspace_edits', 'status': 'rejected', 'workspace_changed': False,
        'reason': 'stale_source' if exists else 'missing_source', 'exists': exists,
        'project_path': 'demo', 'path': 'main.gd', 'expected_sha256': 'new',
        'observed_sha256': 'c'*64 if exists else None}}
    return row


def test_saved_history_restores_compact_source_and_run_without_code_or_completion_claim(tmp_path):
    history = [saved('logs', content='SECRET RAW OUTPUT', activity='d'*32),
        saved('status', activity='c'*32), saved('launch', activity='b'*32),
        saved('save', content='SECRET SOURCE', activity='a'*32)]
    path = tmp_path / 'activities.json'
    path.write_text(json.dumps(history))
    context = execution_context(json.loads(path.read_text()), TASK)
    row = context['projects'][0]
    assert row['source_revision'] == 'a'*64
    assert row['run']['run_id'] == RUN and row['run']['logs_observed']
    assert row['run']['matches_observed_source']
    assert not row['goal_completion_verified'] and not context['history_complete']
    assert row['files'][0]['path'] == 'main.gd' and row['inventory_complete']
    assert 'SECRET' not in json.dumps(context)
    assert row['source_observation']['activity_id'] == 'b'*32


def test_edit_changes_revision_and_old_run_does_not_verify_new_source():
    context = execution_context([saved('save', revision='b'*64), saved('logs'), saved('launch')], TASK)
    row = context['projects'][0]
    assert row['source_revision'] == 'b'*64
    assert row['run']['revision'] == 'a'*64 and not row['run']['matches_observed_source']


def test_revision_refusal_requires_refresh_and_never_promotes_the_supplied_hash():
    from pandora.mini_task import task_outcome
    rejected = saved('launch', activity='d'*32)
    rejected['result'].update(ok=False, result=dict(ok=False, error='ProjectRevisionConflict'))
    old = saved('launch')
    state = execution_context([rejected, old], TASK)
    row = state['projects'][0]
    assert not row.get('source_revision') and not row['run']['matches_observed_source']
    assert 'before_launch' in state
    outcome = task_outcome(rejected['plan'], rejected['result'])
    assert outcome['execution_started'] is False and 'project.revision' in outcome['recovery']
    updated = execution_context([saved('list', revision='c'*64), rejected, old], TASK)
    assert updated['projects'][0]['source_revision'] == 'c'*64 and 'before_launch' not in updated


def test_typed_missing_file_distinct_from_empty_file_and_from_unknown():
    row = execution_context([missing()], TASK)['projects'][0]
    assert row['source_revision'] == 'a'*64
    assert row['files'][0]['exists'] is False and row['files'][0]['expected_sha256'] == 'new'
    empty = execution_context([saved('save', content='')], TASK)['projects'][0]['files'][0]
    assert empty['exists'] is True and len(empty['sha256']) == 64
    bad = missing()
    bad['result']['result'].pop('file_state')
    unknown = execution_context([bad], TASK)['projects'][0]
    assert not unknown['files'] and 'source_revision' not in unknown


@pytest.mark.parametrize('exists', [False, True])
def test_host_cas_conflict_keeps_observed_file_state_but_invalidates_tree_hash(exists):
    row = execution_context([conflict(exists=exists), saved('launch')], TASK)['projects'][0]
    assert 'source_revision' not in row and not row['run']['matches_observed_source']
    assert row['files'][0]['exists'] is exists
    assert row['last_failure']['kind'] == 'source_conflict'
    if exists:
        assert row['files'][0]['sha256'] == 'c'*64
    else:
        assert row['files'][0]['expected_sha256'] == 'new'


@pytest.mark.parametrize('change', ['path', 'project_path', 'source'])
def test_mismatched_missing_metadata_cannot_create_missing_file_fact(change):
    value = missing()
    value['result']['result']['file_state'][change] = 'other'
    row = execution_context([value], TASK)['projects'][0]
    assert not row['files'] and 'source_revision' not in row


def test_failed_run_remains_failure_and_logs_do_not_become_verdict():
    row = execution_context([saved('logs', state='failed', exit_code=1, content='ALL TESTS PASS'),
        saved('launch')], TASK)['projects'][0]
    assert row['last_failure']['state'] == 'failed'
    assert row['run']['exit_code'] == 1 and not row['goal_completion_verified']
    assert 'ALL TESTS PASS' not in json.dumps(row)


def test_other_task_receipts_not_reused_and_new_session_excludes_old_workspace():
    assert execution_context([saved('list', task='other')], TASK) == {}
    other = saved('list', task='other', session=str(uuid.uuid4()))
    assert execution_context([other, saved('save')], TASK) == {}
    current = saved('list', session=other['result']['session_id'])
    assert execution_context([current, saved('launch')], TASK)['projects'][0].get('run') is None


def test_held_and_reset_tasks_do_not_inject_saved_work():
    held = {'restricted_work': [{'work_item_id': TASK, 'project_ids': [], 'agenda_ids': [], 'source_message_ids': []}]}
    assert execution_context([saved('save')], TASK, eligibility=held) == {}
    assert execution_context([saved('save')], TASK,
        eligibility={'reset_at': '2026-12-16T01:00:00+00:00'}) == {}


@pytest.mark.parametrize('operation', ['write', 'append', 'edit', 'delete', 'replace_lines',
                                     'execute_code', 'action_sequence', 'import_source'])
def test_workspace_mutation_invalidates_old_file_hashes_even_for_other_task(operation):
    change = saved('list', task='other')
    change['plan']['parameters'] = {'operation': operation, 'path': 'demo/main.gd'}
    change['result'].update(operation=operation)
    row = execution_context([change, saved('launch')], TASK)['projects'][0]
    assert 'source_revision' not in row and not row['files']
    assert row['source_state'] == 'unknown_after_workspace_change'


def test_apply_without_valid_new_snapshot_and_unknown_reported_mutation_invalidate():
    apply = saved('list')
    apply['plan']['parameters']['payload'] = json.dumps({'mode': 'apply', 'run_id': RUN,
        'paths': ['main.gd'], 'expected_changes_revision': 'c'*64})
    apply['result']['result'] = {'ok': True, 'applied': ['main.gd']}
    row = execution_context([apply, saved('launch')], TASK)['projects'][0]
    assert 'source_revision' not in row and not row['files']
    changed = saved('list', task='other')
    changed['result']['workspace_changed'] = True
    row = execution_context([changed, saved('launch')], TASK)['projects'][0]
    assert 'source_revision' not in row


def test_capabilities_retained_without_machine_paths_or_unrelated_tasks():
    capability = saved('list')
    capability['plan']['parameters']['payload'] = json.dumps({'mode': 'capabilities'})
    capability['result']['result'] = {'ok': True, 'profiles': {
        'godot': {'available': True, 'executable': '/private/executable'},
        'unknown': {'available': True}}, 'native': {'available': True}}
    context = execution_context([capability], TASK)
    assert context['runtime_capabilities']['profiles'] == {'godot': True}
    assert context['runtime_capabilities']['native_available']
    assert '/private' not in json.dumps(context)
    capability['harness_work_item_id'] = 'other'
    assert execution_context([capability], TASK) == {}


def test_partial_inventory_names_omissions_and_exact_saved_receipt():
    value = saved('list')
    value['result']['result']['project']['files'] = [
        {'path': f'part{i}.gd', 'sha256': 'f'*64} for i in range(20)]
    context = execution_context([value], TASK, file_limit=2)
    row = context['projects'][0]
    assert len(row['files']) == 2 and row['files_omitted'] == 18 and not row['inventory_complete']
    assert context['activity_ids'] == [value['id']]


def test_automatic_inventory_adapts_but_explicit_file_pages_do_not():
    from pandora.decision_context import reduce_recall
    from pandora.limits_policy import limit_scope
    value = saved('list')
    value['result']['result']['project']['files'] = [
        {'path': f'part{i}.gd', 'sha256': 'f'*64} for i in range(35)]
    with limit_scope({}):
        context = {'project_brief': {'code_execution': execution_context([value], TASK)}}
        row = context['project_brief']['code_execution']['projects'][0]
        reduced = reduce_recall(context)['project_brief']['code_execution']['projects'][0]
        assert reduced['files'] == row['files'][:1] and reduced['files_omitted'] == 34
        assert 'file_refs' not in reduced and not reduced['inventory_complete']
        assert len(row['files']) == 16 and row['files_omitted'] == 19
        assert [f['path'] for f in row['file_refs']] == [f'part{i}.gd' for i in range(16, 28)]
        assert all(set(f) == {'path', 'exists', 'activity_id'} for f in row['file_refs'])
    with limit_scope({'working_memory_details': 1, 'working_memory_conclusions': 0}):
        row = execution_context([value], TASK)['projects'][0]
        assert len(row['files']) == 1 and 'file_refs' not in row
        explicit = execution_context([value], TASK, file_limit=3)['projects'][0]
        assert len(explicit['files']) == 3 and 'file_refs' not in explicit


def test_limited_inventory_prefers_recent_direct_file_reads_only_for_current_revision():
    def observed(path, activity):
        receipt = saved('inspect', activity=activity * 32)
        params = receipt['plan']['parameters']
        params['payload'] = json.dumps(dict(json.loads(params['payload']), path=path))
        data = receipt['result']['result']
        data['file']['path'] = path
        data['project']['files'] = [{'path': f'part{i}.gd', 'sha256': 'f' * 64} for i in range(20)]
        return receipt
    history = [observed('part18.gd', 'b'), observed('part17.gd', 'a')]
    row = execution_context(history, TASK, file_limit=2)['projects'][0]
    assert [f['path'] for f in row['files']] == ['part18.gd', 'part17.gd']
    assert row['files_omitted'] == 18 and not row['inventory_complete']
    assert 'direct_paths' not in row
    refresh = saved('list', activity='c' * 32)
    current = refresh['result']['result']['project']
    current['files'] = [{'path': f'part{i}.gd', 'sha256': 'f' * 64} for i in range(20)]
    updated = execution_context([refresh, *history], TASK, file_limit=1)['projects'][0]['files'][0]
    assert updated['path'] == 'part18.gd' and updated['activity_id'] == refresh['id']
    current['revision'] = 'b' * 64
    row = execution_context([refresh, *history], TASK, file_limit=1)['projects'][0]
    assert row['files'][0]['path'] == 'part0.gd'


def test_recent_confirmed_missing_file_is_retained_with_large_inventory():
    value = saved('list')
    value['result']['result']['project']['files'] = [
        {'path': f'part{i}.gd', 'sha256': 'f'*64} for i in range(20)]
    row = execution_context([missing(), value], TASK, file_limit=1)['projects'][0]
    assert row['files'][0]['path'] == 'main.gd' and row['files'][0]['exists'] is False
    assert row['files_omitted'] == 20


class Memory:
    def __init__(self, history):
        self.history = history
        self.reads = 0
    def current_agenda(self):
        return {'id': 'agenda', 'text': 'Build a project.'}
    def work_brief(self, **kwargs):
        return {'task_id': TASK, 'revision': 1, 'status': 'in_progress', 'brief': {},
                'read_full': {'section': 'work_items', 'id': TASK}}
    def list_activities(self, limit):
        self.reads += 1
        return self.history[:limit]


def pending_project(*history):
    memory = Memory(history)
    brief = dict(memory.work_brief(), checklist={'total': 1, 'supported': 0, 'unresolved': [
        {'id': 'c1', 'criterion': 'Runs correctly and looks good', 'state': 'pending'}]})
    projected = with_execution_context(memory, brief, history=history, agenda_id='agenda')
    assert not memory.reads and 'observed' not in brief['checklist']
    assert projected['checklist']['supported'] == 0
    assert projected['checklist']['unresolved'] == brief['checklist']['unresolved']
    return projected['checklist'].get('observed', [])


def test_progress_is_scoped_to_current_receipts_and_cannot_grade_a_criterion():
    from tests.test_code_checkpoints import visual_receipts
    _, capture, launch = visual_receipts()
    for row in (capture, launch):
        row['result']['actor'] = 'harley-pc'
    files = [{'project': 'demo', 'facts': ['source_files_present']}]
    assert pending_project(launch) == files  # launch alone is not a status check
    assert pending_project(capture, launch) == [
        {'project': 'demo', 'facts': ['source_files_present', 'running', 'frame_captured']}]
    assert not pending_project(dict(launch, harness_agenda_id='other'))
    assert not pending_project(dict(capture, context={'user_updates': ['new goal']}), launch)
    assert not pending_project(dict(capture, context={'project_brief': {'revision': 42}}), launch)
    assert pending_project(dict(capture, status='failed'), launch) == files
    assert pending_project(dict(capture, result=dict(capture['result'], replayed=True)), launch) == files
    edit = saved('save', activity='e'*32, revision='1'*64)
    edit['result']['actor'] = 'harley-pc'
    assert pending_project(edit, capture, launch) == files
    assert not pending_project(missing(), launch)


def test_input_progress_distinguishes_wait_from_interaction():
    from tests.test_code_checkpoints import visual_receipts
    _, capture, launch = visual_receipts()
    for row in (capture, launch):
        row['result']['actor'] = 'harley-pc'
    params = capture['plan']['parameters']
    capture['result']['result']['executed'] = 1
    for action in ({'type': 'wait', 'duration_ms': 50}, {'type': 'key', 'key': 'space'}):
        params['payload'] = json.dumps({'mode': 'interact', 'run_id': RUN, 'actions': [action]})
        facts = pending_project(capture, launch)[0]['facts']
        assert 'frame_captured' in facts and ('input_sent' in facts) == (action['type'] == 'key')


def test_conversation_and_idle_reuse_same_receipts_without_requery_when_history_supplied():
    history = [saved('save')]
    memory = Memory(history)
    result = conversation_context(memory, 'Build a project.', history=history)
    assert result['code_execution']['task_id'] == TASK and memory.reads == 0
    assert conversation_context(memory, 'Different request.') == {}
    assert with_execution_context(memory, {'task_id': TASK, 'status': 'archived'}) == {
        'task_id': TASK, 'status': 'archived'}
    assert conversation_context(memory, 'Build a project.')['code_execution'] == result['code_execution']
    assert memory.reads == 1


def test_saved_idle_context_drops_completed_task_execution_without_new_inference(monkeypatch):
    from pandora.idle_evidence import eligible_planning_context
    monkeypatch.setattr('pandora.drafts.eligible_saved_outputs', lambda memory, context: context)
    memory = Memory([saved('save')])
    brief = conversation_context(memory, 'Build a project.')
    assert brief['code_execution']
    monkeypatch.setattr(memory, 'work_brief', lambda **kwargs: {'task_id': TASK, 'status': 'completed'})
    result = eligible_planning_context(memory, {'project_brief': brief})
    assert 'code_execution' not in result['project_brief']
    assert brief['code_execution']  # Projection never rewrites stored context.
