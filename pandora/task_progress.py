"""Read-only Kanban facts from the already loaded activity and workflow pages."""
import json

from .mini_task_contract import OPERATIONS, RUN_OPERATIONS, source_workspace_path
from .project_brief import evidence_observation, fresh_receipt
from .workspace_run_history import _host_receipt, _saved_artifacts


def _research(row, params, result):
    data = result['result']
    # Bulk saves can contain large research payloads. Only a read, check
    # or calculation with its own record identity needs further inspection.
    if not any(key in data for key in ('task', 'workspace_revision', 'record_id', 'ranking_id')):
        return
    request = json.loads(params['payload'])
    mode, workspace = request['mode'], request['task_id']
    active = (row.get('context') or {}).get('active_research') or {}
    if (result.get('execution_scope') != 'local_research_workspace' or active.get('task_id', workspace) != workspace
            or not workspace or data.get('task_id') != workspace):
        return
    if mode in ('read', 'context'):
        from .research_observations import research_read_observation
        page = research_read_observation(row['plan'], result, include_payload=False)
        if page:
            coverage = page['coverage']
            detail = f" · {coverage['id']} r{coverage['record_revision']}" if coverage.get('id') else ''
            return f"Retrieved research · {workspace} r{page['workspace_revision']}" + detail
    elif mode == 'verify':
        fact = evidence_observation(row, row.get('harness_work_item_id'))
        if fact['status'] == 'saved_arithmetic_checked':
            rev = data['record_revision'] if request.get('kind') == 'analyses' else data['ranking_revision']
            return f"Checked saved arithmetic · {workspace}/{request['id']} r{rev}"
    elif mode in ('cost', 'screen', 'calibration', 'sensitivity', 'rank'):
        revision = data.get('revision')
        if (type(revision) is not int or revision < 1 or type(request.get('expected_revision')) is not int
                or revision != request['expected_revision'] + 1):
            return
        if mode == 'rank':
            if data.get('ranking_id') != request['id']:
                return
        elif (data.get('saved') is not True or data.get('record_kind') != 'analyses'
                or data.get('record_id') != request['id'] or data.get('analysis_type') != mode
                or type(data.get('record_revision')) is not int or data['record_revision'] < 1):
            return
        return f"Saved {mode} calculation · {workspace}/{request['id']} · workspace r{revision}"


def _activity(row):
    params, result = _host_receipt(row) or ({}, {})
    if (not result or not row.get('id') or row.get('status') not in ('completed', 'failed')
            or result.get('status') == 'uncertain'
            or type(result.get('ok')) is not bool or result.get('activity_id', row['id']) != row['id']
            or any(result.get(k) for k in ('uncertain', 'replayed', 'reused', 'no_new_evidence', 'truncated'))):
        return
    op = result['operation']
    if op in RUN_OPERATIONS:
        # A nonzero exit can be recorded on a failed Activity. Exit zero
        # describes the process only. Never read assertions from stdout.
        code, path = result.get('exit_code'), result.get('path')
        if (result.get('execution_started') is not True or type(code) is not int
                or path != source_workspace_path(params['path'])):
            return
        artifacts, _ = _saved_artifacts(result)
        output = ' · Read back /data/' + artifacts[0]['path'] if artifacts else ''
        return f'Program exited with code {code} · /work/{path}' + output
    if op in ('verify_project', 'browser_test', 'geometry_check'):
        passed = result.get('passed')
        if (type(passed) is not bool or not isinstance(params.get('path'), str) or result.get('path') != params['path']
                or result.get('ok') is not True or passed and not fresh_receipt(row)):
            return
        if (op == 'verify_project' and result.get('completion_verified') is not passed
                or op == 'browser_test' and result.get('browser_executed') is not True
                or op == 'geometry_check' and result.get('geometry_executed') is not True):
            return
        verdict = 'passed' if passed else 'failed'
        name = {'verify_project': 'Project check', 'browser_test': 'Browser test', 'geometry_check': 'Geometry check'}
        return f"{name[op]} {verdict} · {params['path']}"
    if not fresh_receipt(row):
        return
    if op == 'research':
        return _research(row, params, result)
    if op in ('write', 'append', 'edit', 'replace_lines'):
        from .mini_task import _workspace_read_evidence
        save = _workspace_read_evidence(row['plan'], result).get('source_save')
        if save:
            return 'Saved ' + save['canonical_path']
    if op in ('read', 'read_lines', 'read_web'):
        from .mini_task import _line_read_progress, _text_read_progress, _web_read_progress
        read = {'read': _text_read_progress, 'read_lines': _line_read_progress, 'read_web': _web_read_progress}
        page = read[op](row['plan'], result)
        if page:
            return 'Retrieved web data' if op == 'read_web' else 'Read ' + page['canonical_path']
    if op in ('inspect_artifact', 'import_asset', 'project'):
        from .deliverable_observations import observed_outputs
        label = {'inspect_artifact': 'Inspected', 'import_asset': 'Imported'}.get(op)
        if op == 'project':
            mode = json.loads(params['payload'])['mode']
            if mode in ('launch', 'status', 'logs'):
                from .workspace_progress import coding_project_observation
                from .mini_task import task_outcome
                call = row['plan']
                project = coding_project_observation({'type': 'completed_tool_observation', 'ok': True,
                    'call': call, 'outcome': task_outcome(call, result)}, {'result': result})
                run = (project or {}).get('run') or {}
                if run.get('state') in ('failed', 'lost', 'timeout', 'exited'):
                    code = f" · exit code {run['exit_code']}" if 'exit_code' in run else ''
                    return f"Program {run['state']} · /work/{project['project_path']}" + code
                return
            label = {'save': 'Saved', 'inspect': 'Inspected'}.get(mode)
        if label:
            for path, version in observed_outputs(row).items():
                if version and path.startswith(('/work/', '/data/')):
                    return label + ' ' + path
    if op in ('document_build', 'document_edit', 'document_calculate', 'document_inspect'):
        from .document_verification import document_receipt
        doc = document_receipt(result, params)
        label = 'Recalculated' if doc['calculated'] else 'Inspected' if op == 'document_inspect' else 'Saved'
        return label + ' /data/' + doc['identity']['path']


def _steps(run):
    """Show only actual recorded effects on this pinned run. Branches have no receipt."""
    from .workspace_sequences import _failure
    if type(run.get('workflow_revision')) is not int or run['workflow_revision'] < 1:
        return
    lines = []
    for event in reversed(run['history'][-8:]):
        receipt = run['receipts'].get(event['node'])
        if (not receipt or not event.get('activity_id') or event['activity_id'] != receipt.get('activity_id')
                or receipt.get('actor') != 'harley-pc' or not receipt.get('request_id')
                or any(receipt.get(k) for k in ('replayed', 'reused', 'no_new_evidence', 'uncertain'))
                or type(receipt.get('ok')) is not bool or receipt.get('execution_started') is False
                or receipt.get('operation') not in OPERATIONS or receipt['operation'] == 'harness'
                or type(event.get('step')) is not int or event['step'] < 0
                or event.get('ok') is not (_failure(receipt) is None)):
            continue
        state = 'Executed' if event['ok'] else 'Failed'
        operation = receipt['operation'].replace('_', ' ').capitalize()
        lines.append(f"Step {event['step'] + 1} · {operation} · {state}")
        if len(lines) == 3:
            break
    return '\n'.join(lines)


def receipt_progress(row, kind):
    """Never copy an execution tree into Qt or guess which task owns an observation."""
    try:
        fact = _steps(row) if kind == 'run' else _activity(row)
        if not fact:
            return {}
        card = {'observed': fact if len(fact) <= 240 else fact[:239] + '…'}
        task = row.get('harness_work_item_id')
        if kind == 'activity' and task:
            from .inspection_continuity import same_objective
            context = row.get('context') or {}
            brief = context.get('project_brief') or {}
            revision = row.get('harness_work_item_revision')
            if revision is None and brief.get('task_id') == task:
                revision = brief.get('revision')  # Legacy host-generated task brief.
            project, agenda = row.get('project_id', ''), row.get('harness_agenda_id', '')
            if (type(revision) is int and revision > 0 and same_objective(context, task, revision)
                    and brief.get('project_id', project) == project
                    and context.get('working_agenda_id', agenda) == agenda):
                card['observed_scope'] = (task, revision, project, agenda)
        return card
    except (KeyError, TypeError, ValueError, AttributeError, RecursionError):
        # Older and partial receipts remain inspectable in their original form.
        return {}


def recent_task_progress(row, cards):
    """The activity page is newest first. Repeated receipts do not imply more progress."""
    if type(row.get('revision')) is not int or not row.get('id'):
        return []
    scope = (row['id'], row['revision'], row.get('project_id', ''), row.get('agenda_id', ''))
    return list(dict.fromkeys(card['observed'] for card in cards if card.get('observed_scope') == scope))[:3]
