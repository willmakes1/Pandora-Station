"""Synthetic receipt tests. No workspace, runtime, model or network required."""
import json
import uuid

from pandora.agenda_decision import _assemble, _options
from pandora.code_execution_context import execution_context
from pandora.visual_review_contract import REVIEW_CONTRACT_ID
from tests.test_code_execution_context import saved, TASK
from tests.test_coding_project_followthrough import SESSION


def project(*rows):
    return execution_context(list(rows), TASK)['projects'][0]


def options(*rows):
    context = {'decision_context': {'work_item_id': TASK},
               'project_brief': {'task_id': TASK, 'code_execution': execution_context(list(rows), TASK)}}
    return dict(_options(context, ['vm_project_inspect', 'vm_read_lines']))


def read(name, menu):
    choice = {'call': name, 'inputs': {}, 'intent': 'Inspect the relevant source.'}
    return _assemble(choice, menu, ['mini_task']).plan['parameters']


def test_log_shortcut_reads_only_the_next_confirmed_page_for_this_run():
    launch = saved('launch')
    logs = saved('logs', activity='d'*32, content='ready')
    def routes(*rows, mode='logs'):
        context = {'decision_context': {'work_item_id': TASK,
                                        'operations_newest_first': [{'operation': 'project', 'mode': mode}]},
                   'project_brief': {'task_id': TASK, 'code_execution': execution_context(list(rows), TASK)}}
        return dict(_options(context, ['vm_project_logs']))
    assert 'continue_logs' not in routes(logs, launch)
    logs['result']['result']['logs']['has_more'] = True
    menu = routes(logs, launch)
    assert 'continue_logs' not in routes(logs, launch, mode='inspect')
    assert 'vm_project_logs' in menu
    assert json.loads(read('continue_logs', menu)['payload']) == dict(
        mode='logs', run_id=logs['result']['result']['run']['run_id'], offset=5, limit=2048)
    assert 'continue_logs' not in routes(saved('save', revision='f'*64), logs, launch)
    logs['result']['result']['logs']['next_offset'] = 0
    assert 'continue_logs' not in routes(logs, launch)


def test_current_diagnostic_offers_precise_source_read_but_never_log_text_or_an_edit():
    logs = saved('logs', state='failed', exit_code=1, activity='d'*32,
                 content='main.gd:55:3: error: PRIVATE\nFile "/unrelated/main.gd", line 9')
    launch = saved('launch')
    row = project(logs, launch)
    diagnostic = row['checkpoint']['diagnostic']
    assert (diagnostic['line'], diagnostic['column'], diagnostic['activity_id']) == (55, 3, logs['id'])
    assert 'PRIVATE' not in json.dumps(row)
    assert read('inspect_log_location', options(logs, launch)) == {
        'operation': 'read_lines', 'path': 'demo/main.gd', 'start_line': 43, 'limit': 25}
    edit = saved('save', revision='b'*64)
    updated = project(edit, logs, launch)
    assert 'diagnostic' not in updated['checkpoint'] and not updated['last_failure']['current_run']
    assert 'inspect_log_location' not in options(edit, logs, launch)
    assert 'diagnostic' not in project(dict(logs, harness_work_item_id='another'), launch)['checkpoint']


def test_source_cursor_uses_characters_and_hash_changes_invalidate_hints():
    initial = saved('inspect', content='# π\nfunc hello():\n')
    file = initial['result']['result']['file']
    file['next_offset'] = len(file['content'])
    page = project(initial)['checkpoint']['source_page']
    assert page['declaration_hints_1based'] == [['hello', 2]]
    params = read('continue_source', options(initial))
    assert json.loads(params['payload']) == {'mode': 'inspect', 'path': 'main.gd',
        'project_path': 'demo', 'offset': len(file['content'])}
    edit = saved('save', content='changed', revision='b'*64)
    assert 'continue_source' not in options(edit, initial)
    assert 'source_page' not in project(edit, initial).get('checkpoint', {})


def test_exact_read_suppresses_optional_repeat_but_different_hash_or_undelivered_step_does_not():
    logs = saved('logs', state='failed', exit_code=1, content='main.gd:5:3: error')
    launch = saved('launch')
    page = saved('list')
    page['plan']['parameters'] = dict(operation='read_lines', path='demo/main.gd', start_line=5)
    page['result'].update(operation='read_lines', path='demo/main.gd', content_sha256='f'*64,
        offset_unit='lines', start_line=5, end_line=5, character_offset=5, characters_read=3,
        lines=[{'line': 5, 'text': 'abc'}], total_lines=8, next_line=6)
    assert 'inspect_log_location' not in options(page, logs, launch)
    assert 'inspect_log_location' in options(dict(page, context={'delivered_to_model': False}), logs, launch)
    page['result']['content_sha256'] = 'a'*64
    assert 'inspect_log_location' in options(page, logs, launch)


def test_host_agenda_save_and_dry_run_do_not_switch_workspace_sessions():
    host = saved('list', session=str(uuid.uuid4()))
    host['plan']['parameters'] = {'operation': 'harness'}
    host['result'].update(operation='harness', execution_scope='existing_workspace_operations')
    preview = saved('list', session=str(uuid.uuid4()))
    preview['plan']['parameters'] = {'operation': 'action_sequence'}
    preview['result'].update(operation='action_sequence', execution_scope='sequence_preview',
                             result={'status': 'preview'}, execution_started=False)
    assert project(host, preview, saved('launch'))['run']['matches_observed_source']
    preview['result'].update(execution_scope='existing_workspace_operations', result={'status': 'uncertain'})
    assert not project(host, preview, saved('launch'))['run']['matches_observed_source']


def test_process_change_requires_comparable_launch_and_actual_status():
    current = str(uuid.uuid4())
    previous = [saved('status', state='exited', exit_code=0, activity='b'*32), saved('launch')]
    launch = saved('launch', run_id=current, revision='b'*64, activity='c'*32)
    failure = saved('status', run_id=current, revision='b'*64, state='failed', exit_code=1, activity='d'*32)
    row = project(failure, launch, *previous)
    assert row['checkpoint']['exit_change']['signal'] == 'possible_regression'
    assert not row['goal_completion_verified']
    assert 'exit_change' not in project(launch, *previous)['checkpoint']
    params = launch['plan']['parameters']
    params['payload'] = json.dumps(dict(json.loads(params['payload']), args=['secret']))
    row = project(failure, launch, *previous)
    assert 'exit_change' not in row['checkpoint'] and 'secret' not in json.dumps(row)


def test_source_and_frame_patterns_distinguish_workspace_from_artifacts():
    from pandora.mini_task_contract import validate_mini_task
    launch, logs = saved('launch'), saved('logs')
    for receipt in (launch, logs):
        receipt['result']['result']['run'].update(preview={'kind': 'native'}, build_id='d'*64,
                                                display={'ready': True})
    context = execution_context([logs, launch], TASK)
    hint = context['source_read']
    assert all(word in hint for word in ('/work', 'vm_project_inspect', 'project_path', '/data', 'inspect_artifact'))
    row = context['projects'][0]
    assert row['checkpoint']['process_check'] == 'observe_native_project_frame'
    params = validate_mini_task(row['checkpoint']['capture_when_ready'])
    assert params['operation'] == 'project'
    assert json.loads(params['payload']) == {'mode': 'observe', 'run_id': row['run']['run_id']}
    assert 'capture_when_ready' not in project(saved('save', revision='b'*64), logs, launch)['checkpoint']
    logs['result']['result']['run']['state'] = 'stopped'
    assert 'capture_when_ready' not in project(logs, launch)['checkpoint']


def visual_receipts():
    capture = saved('observe', activity='f'*32)
    result = capture['result']['result']
    result['run'].update(preview={'kind': 'native'}, build_id='d'*64)
    path = 'preview-frames/' + 'b'*64 + '.png'
    result['frame'] = dict(path=path, sha256='b'*64, width=42, height=42)
    review = {'harness_work_item_id': TASK, 'id': '1'*32, 'status': 'completed',
              'plan': {'action': 'mini_task', 'parameters': {'operation': 'review_artifact', 'path': path}},
              'result': dict(operation='review_artifact', ok=True, request_id=str(uuid.uuid4()), session_id=SESSION,
                execution_scope='read_only_visual_review', correctness_verified=False, path=path,
                artifact={'sha256': 'b'*64, 'image_decoded': True},
                visual_review=dict(review_stage='artifact', review_contract=REVIEW_CONTRACT_ID,
                                   judgment_verified=False, issues=[], summary='PRIVATE'))}
    return review, capture, saved('launch')


def visual_menu(*rows, changed=False, updates=()):
    context = {'decision_context': {'work_item_id': TASK},
               'user_updates': updates,
               'project_brief': {'task_id': TASK, 'brief_scope_changed': changed,
                                 'code_execution': execution_context(list(rows), TASK)}}
    return dict(_options(context, ['vm_review_artifact']))


def test_visual_review_binds_only_current_task_build_and_exact_frame():
    review, *rows = visual_receipts()
    check = project(review, *rows)['checkpoint']
    assert 'capture_when_ready' not in check
    assert check['visual']['status'] == 'model_review' and not check['visual']['judgment_verified']
    assert check['visual']['reviewed'] and 'review_if_available' not in check
    assert not visual_menu(review, *rows)
    assert 'PRIVATE' not in json.dumps(check)
    assert project(dict(review, harness_work_item_id='other'), *rows)['checkpoint']['visual']['status'] == 'captured'
    review['result']['artifact']['sha256'] = 'a'*64
    assert project(review, *rows)['checkpoint']['visual']['status'] == 'captured'


def test_capture_offers_optional_pinned_inspection_only_for_current_source():
    from pandora.mini_task_contract import validate_mini_task
    review, *rows = visual_receipts()
    check = project(*rows)['checkpoint']
    target = validate_mini_task(check['review_if_available'])
    assert not check['visual']['reviewed']
    assert target['path'] == review['result']['path']
    menu = visual_menu(*rows)
    goal = 'Check the visible layout.'
    choice = {'call': 'review_current_frame', 'intent': goal, 'inputs': {'goal': goal}}
    assert _assemble(choice, menu, ['mini_task']).plan['parameters'] == dict(target, goal=goal)
    assert not visual_menu(*rows, changed=True)
    assert not visual_menu(saved('save', revision='c'*64), *rows)
    rows[0]['result']['result']['frame']['path'] = 'preview-frames/' + 'c'*64 + '.png'
    assert not visual_menu(*rows)


def test_metadata_cache_and_conflicting_image_inputs_are_not_visual_review():
    review, *rows = visual_receipts()
    result = review['result']
    inputs = [dict(role='candidate', label=result['path'], sha256='b'*64)]
    assert project(dict(review, result=dict(result, image_inputs=inputs)), *rows)['checkpoint']['visual']['reviewed']
    for override in (dict(no_new_evidence=True), dict(reused=True), dict(visual_review={}),
                     dict(image_inputs=[]), dict(image_inputs=[dict(inputs[0], sha256='a'*64)])):
        check = project(dict(review, result=dict(result, **override)), *rows)['checkpoint']
        assert not check['visual']['reviewed']


def test_failed_visual_review_does_not_repeat_the_shortcut_or_claim_success():
    review, *rows = visual_receipts()
    for result in ({}, dict(review['result'], ok=False)):
        failure = dict(review, status='failed', result=result)
        visual = project(failure, *rows)['checkpoint']['visual']
        assert visual['review_failed'] and not visual['reviewed']
        assert visual['review_error'] == 'unavailable'
        assert not visual_menu(failure, *rows)


def test_rejected_report_preserves_capture_without_a_defect_and_later_review_clears_error():
    review, *rows = visual_receipts()
    rejected = dict(review, id='2'*32, result=dict(review['result'], ok=False, review_error='report_format'))
    rejected['result'].pop('visual_review')
    state = project(rejected, *rows)['checkpoint']
    assert state['visual']['review_error'] == 'report_format'
    assert not state['visual']['reviewed'] and state['visual']['status'] == 'captured'
    assert 'reported_issues' not in state['visual'] and 'failure_review' not in state
    assert not visual_menu(rejected, *rows)
    reviewed = project(review, rejected, *rows)['checkpoint']['visual']
    assert reviewed['reviewed'] and 'review_error' not in reviewed and 'note' not in reviewed


def test_identical_reobservation_does_not_claim_a_new_review_or_repeat_by_default():
    review, capture, launch = visual_receipts()
    _, repeated, _ = visual_receipts()
    repeated['id'] = '9'*32
    for receipt in (review, dict(review, status='failed', result={})):
        rows = [repeated, receipt, capture, launch]
        visual = project(*rows)['checkpoint']['visual']
        assert not visual['reviewed'] and visual['same_pixels_prior_review']
        assert not visual_menu(*rows)
        assert visual_menu(*rows, updates=[{'text': 'Check the layout again.'}])
    repeated['result']['result']['run']['build_id'] = '4'*64
    assert visual_menu(repeated, review, capture, launch)


def test_interaction_compares_only_bound_frames_and_current_build():
    review, current, launch = visual_receipts()
    _, prior, _ = visual_receipts()
    prior['id'] = 'c'*32
    before = 'preview-frames/' + 'c'*64 + '.png'
    prior['result']['result']['frame'].update(path=before, sha256='c'*64)
    params = current['plan']['parameters']
    params['payload'] = json.dumps(dict(json.loads(params['payload']), mode='interact',
                                         actions=[{'type': 'key', 'key': 'space'}]))
    current['result']['result']['executed'] = 1
    rows = [current, prior, launch]
    assert visual_menu(*rows)['review_current_frame'][1]['before_path'] == before
    result = review['result']
    review['plan']['parameters']['before_path'] = before
    result['comparison'] = dict(path=before, sha256='c'*64)
    result['image_inputs'] = [dict(role='candidate', label=result['path'], sha256='b'*64),
                              dict(role='reference', **result['comparison'])]
    assert project(review, *rows)['checkpoint']['visual']['status'] == 'model_comparison'
    result['image_inputs'][1]['sha256'] = 'e'*64
    assert not project(review, *rows)['checkpoint']['visual']['reviewed']
    prior['result']['result']['run']['build_id'] = 'e'*64
    assert 'before_path' not in visual_menu(*rows)['review_current_frame'][1]
