"""Compact Code facts projected from task-bound host Activity receipts.

No filesystem scan, new database, inferred test verdict or authored code enters
this projection. Saved Activities remain the durable source and full readback.
"""
from copy import deepcopy
import json
import re

from .project_contract import PROFILES, identifier, relative_path, validate_project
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
        row.pop('source_revision', None)
        row.pop('observed_active_runs', None)
        row.pop('file', None)
        row['files'] = {}
        row['inventory_complete'] = False
        row['source_state'] = 'unknown_after_workspace_change'
        row['invalidated_by'] = _stamp(activity)
        if row.get('run'):
            row['run']['matches_observed_source'] = False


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


def execution_context(history, task_id, *, eligibility=None, project_limit=4, file_limit=12):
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
    session = next((result['session_id'] for row in history if (result := _envelope(row))), None)
    if not session or not task_id:
        return {}
    from .workspace_effects import _SOURCE_MUTATIONS
    from .mini_task_contract import RUN_OPERATIONS
    projects, capabilities = {}, None
    for activity in reversed(history):
        result = _envelope(activity)
        if result is None:
            # Skills may change source without exposing a project receipt.
            if (projects and (activity.get('plan') or {}).get('action') == 'run_skill'
                    and activity.get('status') in {'completed', 'failed'}):
                _invalidate(projects, activity)
            continue
        if result['session_id'] != session:
            continue
        operation = result['operation']
        # Run snapshots are isolated. Ordinary source execution is not.
        manifests_changed = (isinstance(result.get('before_manifest'), dict)
            and isinstance(result.get('after_manifest'), dict)
            and result['before_manifest'] != result['after_manifest'])
        if (operation in _SOURCE_MUTATIONS | RUN_OPERATIONS | {'action_sequence', 'import_source'}
                or result.get('workspace_changed') is True or manifests_changed):
            edit = result.get('source_edit') or {}
            if not (edit.get('status') == 'rejected' and edit.get('workspace_changed') is False):
                _invalidate(projects, activity)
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
                    row['inventory_complete'] = False
                row['source_state'] = 'observed'
                row.pop('invalidated_by', None)
                row['source_observation'] = stamp
                _inventory(data, row, stamp)
            if observation.get('file'):
                file = dict(observation['file'], exists=True, **stamp)
                row.setdefault('files', {})[file['path']] = file
            row.update(stamp)
            if observation.get('run') and row.get('run', {}).get('run_id') == observation['run']['run_id']:
                row['run'].update(stamp)
                if (row['run']['state'] in {'failed', 'lost', 'timeout'}
                        or type(row['run'].get('exit_code')) is int and row['run']['exit_code'] != 0
                           and row['run']['state'] != 'stopped'):
                    row['last_failure'] = dict(mode=payload['mode'], run_id=row['run']['run_id'],
                        state=row['run']['state'], source_revision=row['run']['revision'], **stamp)
                    diagnostic = (data.get('run') or {}).get('error')
                    if isinstance(diagnostic, str) and diagnostic:
                        row['last_failure']['message'] = diagnostic[:400]
            if row.get('run'):
                row['run']['matches_observed_source'] = row['run']['revision'] == row.get('source_revision')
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
            file = _conflict(payload, data)
            if file:
                _invalidate({path: row}, activity)
                row['files'][file['path']] = dict(file, **stamp)
            missing = _missing_file(payload, data)
            if missing:
                file, revision = missing
                if row.get('source_revision') != revision:
                    _invalidate({path: row}, activity)
                row.update(source_revision=revision, source_state='observed', source_observation=stamp)
                row.pop('invalidated_by', None)
                row.setdefault('files', {})[file['path']] = dict(file, **stamp)
                if row.get('run'):
                    row['run']['matches_observed_source'] = row['run']['revision'] == revision
            row['last_failure'] = dict(mode=payload['mode'], **stamp)
            if isinstance(data.get('error'), str):
                row['last_failure']['kind'] = data['error'][:120]
            row.update(stamp)
            projects.pop(path, None)
            projects[path] = row
    if not projects and capabilities is None:
        return {}
    rows = []
    for row in reversed(list(projects.values())):
        item = {key: deepcopy(row[key]) for key in ('project_path', 'source_revision', 'source_state',
            'source_observation', 'invalidated_by', 'run', 'observed_active_runs', 'last_failure',
            'activity_id', 'observed_at') if key in row}
        files = list(row.get('files', {}).values())
        item['files'] = files[:file_limit]
        item['files_omitted'] = max(0, len(files)-file_limit)
        item['inventory_complete'] = bool(row.get('inventory_complete')) and not item['files_omitted']
        item['goal_completion_verified'] = False
        rows.append(item)
        if len(rows) >= project_limit:
            break
    context = {'source': 'host_saved_code_receipts', 'task_id': task_id, 'session_id': session,
        'history_complete': False, 'projects': rows, 'projects_omitted': max(0, len(projects)-len(rows)),
        'meaning': 'Observed saved state, not a live scan or completion proof. Reuse paths/hashes for the same '
                   'revision; CAS checks still apply. Missing facts stay unknown. Read saved receipts for omitted '
                   'source/logs; refresh when source or runtime changes, not just to rediscover known paths.'}
    if capabilities is not None:
        context['runtime_capabilities'] = capabilities
    if any((item.get('run') or {}).get('native') or any(run.get('native') for run in
           item.get('observed_active_runs', {}).get('runs', ())) for item in rows):
        context['visual_check'] = ('Check status for a matching live revision and display.ready. project observe saves frame.path. '
            'Predict a visible effect, interact when agent owns input, review_artifact with optional before_path. '
            'Record the finding and frame Activity ID. Check logs for startup failures before revising code.')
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


def with_execution_context(memory, brief, *, history=None):
    if not brief or brief.get('status') != 'in_progress' or not brief.get('task_id'):
        return brief
    from .work_eligibility import eligibility_context
    if history is None:
        read = getattr(memory, 'list_activities', None)
        if not callable(read):
            return brief
        history = read(limit=64)
    context = execution_context(history, brief['task_id'], eligibility=eligibility_context(memory, limit=None))
    return dict(brief, code_execution=context) if context else brief
