"""Compact Code facts projected from task-bound host Activity receipts.

No filesystem scan, new database, inferred test verdict or authored code enters
this projection. Saved Activities remain the durable source and full readback.
"""
from copy import deepcopy
import json
import re

from .project_contract import PROFILES, identifier, relative_path, validate_project
from .project_preflight import checked_missing
from .code_checkpoints import CodeCheckpoints
from .workspace_progress import coding_project_observation, merge_coding_project


def _digest(value):
    return isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value) is not None


def _envelope(activity):
    plan, result = activity.get('plan') or {}, activity.get('result') or {}
    if (activity.get('status') not in {'completed', 'failed'} or plan.get('action') != 'mini_task'
            or not isinstance(result, dict) or not result.get('request_id')
            or type(result.get('ok')) is not bool
            or result.get('operation') != (plan.get('parameters') or {}).get('operation')):
        return None
    try:
        identifier(result.get('session_id'))
    except (TypeError, ValueError):
        return None
    return result


def _vm_session(result):
    # These tools use private host/browser identities. Only the individual
    # executed steps of a sequence carry the real guest workspace identity.
    return (result['operation'] not in ('lesson', 'harness', 'action_sequence', 'research',
            'market_research', 'connector_list', 'connector_call', 'benchmark_report', 'visual_interact')
            and result.get('execution_scope') not in ('read_only_host_tool_documentation',
                                                       'operator_allowed_web_session'))


def _project_call(activity, result):
    if (result['operation'] != 'project' or result.get('execution_scope') != 'isolated_vm_project'
            or result.get('correctness_verified') is not False):
        return None
    try:
        payload = validate_project(json.loads(activity['plan']['parameters']['payload']))
        data = result['result']
        if not isinstance(data, dict) or data.get('ok') is not result['ok']:
            return None
        return payload, data
    except (KeyError, TypeError, ValueError):
        return None


def _stamp(activity):
    return {'activity_id': activity['id'], 'observed_at': activity.get('updated_at', activity.get('created_at', ''))}


def _invalidate(projects, activity):
    for row in projects.values():
        if row.get('last_failure', {}).get('kind') == 'project_preflight':
            row.pop('last_failure')
        row.pop('source_revision', None)
        row.pop('source_observation', None)
        row.pop('observed_active_runs', None)
        row.pop('file', None)
        row.pop('direct_paths', None)
        row['files'] = {}
        row['inventory_complete'] = False
        row['source_state'] = 'unknown_after_workspace_change'
        row['invalidated_by'] = _stamp(activity)
        if row.get('run'):
            row['run']['matches_observed_source'] = False


def _remember_file(row, file):
    """Keep attention order only. The current inventory still owns file facts."""
    path = file['path']
    row.setdefault('files', {})[path] = file
    direct = row.setdefault('direct_paths', {})
    direct.pop(path, None)
    direct[path] = None


def _inventory(data, row, stamp):
    project = data.get('project')
    if not isinstance(project, dict) or not isinstance(project.get('files'), list):
        return
    files = {}
    try:
        for item in project['files']:
            path = relative_path(item['path'])
            if path in files or not _digest(item.get('sha256')):
                return
            files[path] = dict(path=path, exists=True, sha256=item['sha256'], **stamp)
    except (ValueError, TypeError, KeyError):
        return
    row['files'] = files
    row['inventory_complete'] = True
    row['inventory_observation'] = stamp


def _conflict(payload, data):
    """Only typed host CAS evidence; never infer absence from an error string."""
    edit = data.get('source_edit')
    if (payload['mode'] != 'save' or data.get('error') != 'source_conflict'
            or not isinstance(edit, dict) or edit.get('source') != 'pandora.workspace_edits'
            or edit.get('status') != 'rejected' or edit.get('workspace_changed') is not False
            or edit.get('project_path') != payload['project_path'] or edit.get('path') != payload['path']
            or edit.get('expected_sha256') != payload['expected_sha256']):
        return None
    exists, digest = edit.get('exists'), edit.get('observed_sha256')
    if exists is True and edit.get('reason') == 'stale_source' and _digest(digest):
        return {'path': payload['path'], 'exists': True, 'sha256': digest}
    if exists is False and edit.get('reason') == 'missing_source' and digest is None:
        return {'path': payload['path'], 'exists': False, 'expected_sha256': 'new'}
    return None


def _missing_file(payload, data):
    state = data.get('file_state')
    if (payload['mode'] == 'inspect' and data.get('error') == 'FileNotFoundError'
            and isinstance(state, dict) and state.get('source') == 'pandora.project_runtime'
            and state.get('exists') is False and state.get('sha256') is None
            and state.get('project_path') == payload['project_path'] and state.get('path') == payload['path']
            and _digest(state.get('project_revision'))):
        return {'path': state['path'], 'exists': False, 'expected_sha256': 'new'}, state['project_revision']
    return None


def execution_context(history, task_id, *, eligibility=None, project_limit=4, file_limit=None):
    """Read newest-first saved history; retain only the latest observed VM session.

    Broader workspace writes invalidate facts even when another task performed
    them. Their contents are never imported into this task's context.
    """
    from .work_eligibility import assert_activity_eligible, assert_goal_eligible
    eligibility = eligibility or {}
    try:
        assert_goal_eligible({'work_item_id': task_id}, eligibility)
    except ValueError:
        return {}
    history = [row for row in history if isinstance(row, dict)]
    session = next((result['session_id'] for row in history
                    if (result := _envelope(row)) and _vm_session(result)), None)
    if not session or not task_id:
        return {}
    from .workspace_effects import _SOURCE_MUTATIONS
    from .mini_task_contract import RUN_OPERATIONS
    projects, capabilities = {}, None
    checks = CodeCheckpoints()
    for index in reversed(range(len(history))):
        activity = history[index]
        result = _envelope(activity)
        if result is None:
            # A failed review can stop before a VM receipt is issued. Allow it
            # to retire a pending offer only, never to establish a review.
            plan = activity.get('plan') or {}
            failed = activity.get('result') or {}
            if (activity.get('status') == 'failed' and activity.get('harness_work_item_id') == task_id
                    and plan.get('action') == 'mini_task'
                    and (plan.get('parameters') or {}).get('operation') == 'review_artifact'
                    and isinstance(failed, dict) and failed.get('session_id') in (None, session)):
                try:
                    assert_activity_eligible(activity, eligibility)
                except ValueError:
                    continue
                checks.review(activity, {})
            # Skills may change source without exposing a project receipt.
            if (projects and (activity.get('plan') or {}).get('action') == 'run_skill'
                    and activity.get('status') in {'completed', 'failed'}):
                _invalidate(projects, activity)
            continue
        if result['session_id'] != session and result['operation'] != 'action_sequence':
            continue
        operation = result['operation']
        # Run snapshots are isolated. Ordinary source execution is not.
        manifests_changed = (isinstance(result.get('before_manifest'), dict)
            and isinstance(result.get('after_manifest'), dict)
            and result['before_manifest'] != result['after_manifest'])
        if (operation == 'action_sequence' and result.get('execution_scope') == 'sequence_preview'
                and result.get('execution_started') is False and result.get('ok') is True
                and isinstance(result.get('result'), dict) and result['result'].get('status') == 'preview'
                and not manifests_changed and result.get('workspace_changed') is not True):
            continue  # Historical read-only projection, no step was dispatched.
        if (operation == 'action_sequence' and index + 1 < len(history) and not manifests_changed
                and result.get('workspace_changed') is not True):
            from .project_decision import _checkpoint_wrapper
            child = history[index + 1]
            if (_checkpoint_wrapper(activity, child)
                    and child['result']['session_id'] == session
                    and child.get('harness_work_item_id') == activity.get('harness_work_item_id') == task_id):
                continue  # Already accounted for by the matching saved endpoint.
        if (operation in _SOURCE_MUTATIONS | RUN_OPERATIONS | {'action_sequence', 'import_source'}
                or result.get('workspace_changed') is True or manifests_changed):
            edit = result.get('source_edit') or {}
            if not (edit.get('status') == 'rejected' and edit.get('workspace_changed') is False):
                _invalidate(projects, activity)
        if operation in ('review_artifact', 'read_lines') and activity.get('harness_work_item_id') == task_id:
            try:
                assert_activity_eligible(activity, eligibility)
            except ValueError:
                continue
            if operation == 'review_artifact':
                checks.review(activity, result)
            else:
                checks.read_lines(activity, result)
            continue
        call = _project_call(activity, result)
        if call is None:
            continue
        payload, data = call
        if payload['mode'] in {'save', 'apply'} and result['ok']:
            # An apply reply need not include a complete new snapshot. Drop
            # old hashes first; validated new project facts may restore them.
            _invalidate(projects, activity)
        bound = activity.get('harness_work_item_id') == task_id
        if not bound:
            continue
        try:
            assert_activity_eligible(activity, eligibility)
        except ValueError:
            continue
        stamp = _stamp(activity)
        if payload['mode'] == 'capabilities':
            profiles = data.get('profiles')
            if result['ok'] and isinstance(profiles, dict):
                available = {name: entry['available'] for name, entry in profiles.items()
                             if name in PROFILES and isinstance(entry, dict) and type(entry.get('available')) is bool}
                if available:
                    capabilities = dict(profiles=available, **stamp)
                    native = data.get('native') or {}
                    if type(native.get('available')) is bool:
                        capabilities['native_available'] = native['available']
            continue
        from .mini_task import task_outcome
        receipt = {'type': 'completed_tool_observation', 'ok': result['ok'], 'call': activity['plan'],
                   'outcome': task_outcome(activity['plan'], result)}
        observation = coding_project_observation(receipt, {'result': result, 'activity_id': activity['id']})
        if observation is not None:
            path = observation['project_path']
            prior = projects.get(path) or {}
            row = merge_coding_project(prior, observation)
            if payload['mode'] == 'list' and 'active_runs' in receipt['outcome']:
                row['observed_active_runs'] = dict(runs=receipt['outcome']['active_runs'], **stamp)
            elif observation.get('run') or observation.get('source_revision') != prior.get('source_revision'):
                row.pop('observed_active_runs', None)
            if observation.get('source_revision'):
                if prior.get('source_revision') != observation['source_revision']:
                    row['files'] = {}
                    row.pop('file', None)
                    row.pop('direct_paths', None)
                    row['inventory_complete'] = False
                row['source_state'] = 'observed'
                row.pop('invalidated_by', None)
                row['source_observation'] = stamp
                _inventory(data, row, stamp)
            if observation.get('file'):
                file = dict(observation['file'], exists=True, **stamp)
                _remember_file(row, file)
            # Launch options (including supplied assets) may change even
            # without a source edit. A new launch supersedes the old check.
            failure = row.get('last_failure', {})
            if failure.get('kind') == 'ProjectRevisionConflict' and observation.get('source_revision'):
                row.pop('last_failure', None)
            if failure.get('kind') == 'project_preflight' and (
                    payload['mode'] == 'launch' or row.get('source_revision') != failure['source_revision']
                    or any(row['files'].get(item['path'], {}).get('exists') for item in failure['missing'])):
                row.pop('last_failure')
            row.update(stamp)
            if observation.get('run') and row.get('run', {}).get('run_id') == observation['run']['run_id']:
                row['run'].update(stamp)
                if row.get('last_failure', {}).get('kind') != 'project_preflight' and (
                        row['run']['state'] in {'failed', 'lost', 'timeout'}
                        or type(row['run'].get('exit_code')) is int and row['run']['exit_code'] != 0
                           and row['run']['state'] != 'stopped'):
                    row['last_failure'] = dict(mode=payload['mode'], run_id=row['run']['run_id'],
                        state=row['run']['state'], source_revision=row['run']['revision'], **stamp)
                    if payload['mode'] in ('status', 'logs'):
                        row['last_failure'].update(observed_via=payload['mode'], read_succeeded=True)
                    diagnostic = (data.get('run') or {}).get('error')
                    if isinstance(diagnostic, str) and diagnostic:
                        row['last_failure']['message'] = diagnostic[:400]
            if row.get('run'):
                row['run']['matches_observed_source'] = row['run']['revision'] == row.get('source_revision')
            checks.remember(row, observation, payload, data, stamp, inspection=receipt['outcome'].get('inspection'))
            projects.pop(path, None)
            projects[path] = row
        elif not result['ok']:
            # An unstructured failure may retain its call identity, never a
            # guessed source hash or fabricated missing-file observation.
            path = payload.get('project_path')
            if path is None:
                path = next((name for name, row in projects.items()
                             if row.get('run', {}).get('run_id') == payload.get('run_id')), None)
            if path is None:
                continue
            row = projects.setdefault(path, {'project_path': path, 'session_id': session,
                'goal_completion_verified': False, 'source_state': 'unknown', 'files': {}})
            if payload['mode'] == 'launch' and data.get('error') == 'ProjectRevisionConflict':
                # Never substitute a newer revision into an attempted launch.
                # A new observation and a new decision are required.
                _invalidate({path: row}, activity)
            file = _conflict(payload, data)
            if file:
                _invalidate({path: row}, activity)
                _remember_file(row, dict(file, **stamp))
            missing = _missing_file(payload, data)
            if missing:
                file, revision = missing
                if row.get('source_revision') != revision:
                    _invalidate({path: row}, activity)
                row.update(source_revision=revision, source_state='observed', source_observation=stamp)
                row.pop('invalidated_by', None)
                _remember_file(row, dict(file, **stamp))
                if row.get('run'):
                    row['run']['matches_observed_source'] = row['run']['revision'] == revision
            row['last_failure'] = dict(mode=payload['mode'], **stamp)
            if isinstance(data.get('error'), str):
                row['last_failure']['kind'] = data['error'][:120]
            dependencies = checked_missing(payload, data)
            if dependencies:
                revision = payload['expected_revision']
                if row.get('source_revision') != revision:
                    _invalidate({path: row}, activity)
                row.update(source_revision=revision, source_state='observed', source_observation=stamp)
                row.pop('invalidated_by', None)
                if row.get('run'):
                    row['run']['matches_observed_source'] = row['run']['revision'] == revision
                row['last_failure'] = dict(mode='launch', kind='project_preflight', source_revision=revision,
                    runtime=payload['runtime'], entry=data['preflight']['entry'], missing=dependencies,
                    execution_started=False, **stamp)
                for dep in dependencies:
                    _remember_file(row, dict(path=dep['path'], exists=False, expected_sha256='new', **stamp))
            elif row['last_failure'].get('kind') == 'project_preflight':
                row['last_failure']['kind'] = 'unverified_preflight'
            row.update(stamp)
            projects.pop(path, None)
            projects[path] = row
    if not projects and capabilities is None:
        return {}
    # The automatic view shares one allowance across projects, newest first.
    # Explicit file pages retain their per-project size and no extra file refs.
    if file_limit is None:
        from .limits_policy import working_memory_budget
        budget = working_memory_budget()
        details, refs = budget.details, budget.conclusions
    else:
        details, refs = file_limit, 0
    rows = []
    for row in reversed(list(projects.values())):
        item = {key: deepcopy(row[key]) for key in ('project_path', 'source_revision', 'source_state',
            'source_observation', 'invalidated_by', 'run', 'observed_active_runs', 'last_failure',
            'activity_id', 'observed_at') if key in row}
        if item.get('run') and not item['run'].get('matches_observed_source'):
            item['run'].pop('startup_observation', None)
        files = row.get('files', {})
        direct = row.get('direct_paths', {})
        checkpoint = ({'process_check': 'resolve_missing_dependencies'}
                      if item.get('last_failure', {}).get('kind') == 'project_preflight'
                      else checks.project(row, refs))
        if checkpoint:
            item['checkpoint'] = checkpoint
        if item.get('last_failure', {}).get('run_id'):
            failure, run = item['last_failure'], item.get('run') or {}
            failure['current_run'] = bool(run.get('matches_observed_source')
                and run.get('run_id') == failure['run_id'] and run.get('revision') == failure['source_revision'])
        # An inventory refresh may replace all hashes. Promote only paths still
        # present at this revision and use the newest receipt for each one.
        if direct and (file_limit is None or len(files) > details):
            paths = [path for path in reversed(direct) if path in files]
            paths.extend(path for path in files if path not in direct)
        else:
            paths = list(files)
        location = checkpoint.get('diagnostic')
        if file_limit is None and location:
            paths.remove(location['path'])
            paths.insert(0, location['path'])
        item['files'] = [files[path] for path in paths[:details]]
        item['files_omitted'] = len(files) - len(item['files'])
        if refs and item['files_omitted']:
            # These receipts identify omitted files without providing edit
            # hashes or implying that a partial inventory is complete.
            item['file_refs'] = [{key: files[path][key] for key in ('path', 'exists', 'activity_id')}
                                 for path in paths[details:details + refs]]
            refs -= len(item['file_refs'])
        if file_limit is None:
            details -= len(item['files'])
        item['inventory_complete'] = bool(row.get('inventory_complete')) and not item['files_omitted']
        item['goal_completion_verified'] = False
        rows.append(item)
        if len(rows) >= project_limit:
            break
    context = {'source': 'host_saved_code_receipts', 'task_id': task_id, 'session_id': session,
        'history_complete': False, 'projects': rows, 'projects_omitted': max(0, len(projects)-len(rows)),
        'meaning': 'Launch expected_revision = source_revision. Save expected_sha256 = file.sha256. '
                   'Verify behavior on the matching build.'}
    if rows:
        if any(not row.get('source_revision') for row in rows):
            context['before_launch'] = 'Missing source_revision? List the project first. Use project.revision.'
        context['source_read'] = ('Source is under /work. vm_project_inspect (project mode=inspect) takes '
            'project_path and file path relative to that folder. inspect_artifact reads /data outputs only.')
    if capabilities is not None:
        context['runtime_capabilities'] = capabilities
    if any((item.get('run') or {}).get('native') or any(run.get('native') for run in
           item.get('observed_active_runs', {}).get('runs', ())) for item in rows):
        context['visual_check'] = ('Match revision and window_ready (display.ready). vm_project_observe saves frame.path. '
            'Interact only under agent control. Predict then review_artifact(path,goal,before_path optional). '
            'Keep finding and frame Activity ID. Repeated feedback? Guide code.interactive_testing.')
    # Only retain the IDs supporting delivered facts, rather than every turn
    # used while reconstructing them. Each links to the complete saved receipt.
    identifiers = []
    def collect(value):
        if isinstance(value, dict):
            if value.get('activity_id'):
                identifiers.append(value['activity_id'])
            for child in value.values():
                collect(child)
        elif isinstance(value, list):
            for child in value:
                collect(child)
    collect(rows)
    collect(capabilities)
    context['activity_ids'] = list(dict.fromkeys(identifiers))
    if context['activity_ids']:
        context['read_saved'] = {'section': 'activities', 'id': context['activity_ids'][0], 'pointer': '/result'}
    return context


def reduce_code_recall(context):
    """Shed optional inventory on a tight prompt, retaining run and failure evidence."""
    brief = context.get('project_brief') or {}
    execution = brief.get('code_execution') or {}
    projects = execution.get('projects') or ()
    reduced = []
    for row in projects:
        files = row.get('files') or ()
        # Direct observations lead the automatic inventory. Preserve explicit
        # absence too, as it may be the reason a source edit was rejected.
        keep = [item for i, item in enumerate(files) if not i or item.get('exists') is False]
        if row.get('file_refs') or len(keep) < len(files):
            row = dict(row)
            row.pop('file_refs', None)
            if len(keep) < len(files):
                row.update(files=keep, inventory_complete=False,
                           files_omitted=row.get('files_omitted', 0) + len(files) - len(keep))
        reduced.append(row)
    if reduced == list(projects):
        return context
    return dict(context, project_brief=dict(brief, code_execution=dict(execution, projects=reduced)))


def _observed_progress(context, bound):
    """Surface recorded facts beside pending criteria without interpreting their prose."""
    from .code_checkpoints import _frame_path
    from .project_brief import fresh_receipt

    current = {}
    for row in bound:
        if row.get('harness_work_item_id') != context['task_id']:
            continue
        params, receipt = fresh_receipt(row) or ({}, {})
        data = receipt.get('result')
        if (receipt.get('operation') == 'project' and receipt.get('session_id') == context['session_id']
                and isinstance(data, dict) and data.get('ok') is True):
            current[row['id']] = params
    observed = []
    for project in context['projects']:
        if (project.get('source_observation') or {}).get('activity_id') not in current:
            continue
        facts = []
        if any(f.get('exists') and f.get('activity_id') in current for f in project['files']):
            facts.append('source_files_present')
        run = project.get('run') or {}
        if (run.get('matches_observed_source') and run.get('status_observed')
                and run.get('activity_id') in current and run.get('runtime') != 'editor'
                and not run.get('historical_observation')):
            if run['state'] == 'running' and run.get('exit_code') is None:
                facts.append('running')
            elif run['state'] == 'exited' and run.get('exit_code') == 0:
                facts.append('exit_zero')
            frame = run.get('frame') or {}
            if (run.get('native') and run.get('build_id') and _frame_path(frame)
                    and frame.get('activity_id') in current and project.get('checkpoint', {}).get('visual')):
                facts.append('frame_captured')
                # A wait alone is not input. The call was already validated
                # and matched to the execution count in coding_project_observation.
                if frame.get('executed', 0) > 0:
                    call = json.loads(current[frame['activity_id']]['payload'])
                    if ((call['mode'] == 'interact' and any(a['type'] != 'wait' for a in call['actions']))
                            or (call['mode'] in ('test', 'replay') and frame.get('inputs', 0) > 0)):
                        facts.append('input_sent')
        if facts:
            observed.append({'project': project['project_path'], 'facts': facts})
    return observed


def with_execution_context(memory, brief, *, history=None, agenda_id=''):
    if not brief or brief.get('status') != 'in_progress' or not brief.get('task_id'):
        return brief
    from .work_eligibility import eligibility_context
    if history is None:
        read = getattr(memory, 'list_activities', None)
        history = read(limit=64) if callable(read) else ()
    if not isinstance(history, (list, tuple)):
        history = list(history)
    from .project_decision import bound_history, project_review
    from .decision_context import output_review, reconcile_checkpoint
    eligibility = eligibility_context(memory, limit=None)
    context = execution_context(history, brief['task_id'], eligibility=eligibility)
    bound = bound_history(brief, history, eligibility, agenda_id)
    review = project_review(brief, history, eligibility, agenda_id=agenda_id, bound=bound,
                            receipts=getattr(memory, 'decision_receipts', None))
    value = dict(brief, decision_review=review) if review else brief
    if bound:
        gap = output_review(brief, bound, agenda_id=agenda_id)
        if gap:
            value = dict(value, output_review=gap)
    if context:
        if (brief.get('brief') or {}).get('milestone') and not brief.get('brief_scope_changed'):
            context['compare_to'] = 'project_brief.brief.milestone'
        value = dict(value, code_execution=context)
        checklist = brief.get('checklist') or {}
        if bound and checklist.get('unresolved') and context['projects']:
            observed = _observed_progress(context, bound)
            if observed:
                value['checklist'] = dict(checklist, observed=observed)
    return reconcile_checkpoint(value, bound)
