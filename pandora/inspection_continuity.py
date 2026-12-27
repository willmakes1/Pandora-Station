"""Keep an inspection's purpose separate from its observed result.

The durable record is the existing Activity, including its public plan. No new
queue, generated summaries, live tool reads or private model text are needed.
"""
from __future__ import annotations

import json

from .workspace_run_history import _host_receipt, _sha


_READ_MODES = {
    'project': {'inspect', 'logs', 'list', 'status'},
    'harness': {'brief', 'list', 'history', 'discover'},
    'library': {'read', 'search'},
    'research': {'read', 'context'},
    'market_research': {'read', 'context'},
}
_FILE_READS = {'read', 'read_lines', 'read_web', 'list', 'list_artifacts', 'inspect_artifact',
               'blender_inspect', 'document_inspect', 'tool_help', 'web_search'}
_MEMORY_READS = {'read_skill', 'read_self', 'read_knowledge'}
FINDING_PREFIX = 'Tentative finding from the previous inspection: '


def same_objective(context, task, revision):
    """Steering, handoff and edits to the brief start a new decision scope."""
    if not isinstance(context, dict):
        return False
    saved = context.get('project_brief') or {}
    if not isinstance(saved, dict):
        return False
    checklist, question = saved.get('checklist') or {}, context.get('question_state') or {}
    return (saved.get('task_id', task) == task and saved.get('revision', revision) == revision
            and not saved.get('brief_scope_changed') and isinstance(checklist, dict)
            and not checklist.get('scope_changed') and not context.get('user_updates')
            and not context.get('accepted_project_handoff') and isinstance(question, dict)
            and not question.get('parked_agenda_id'))


def finding_source(context):
    """Only offer a takeaway when the host exposed a matching read on this turn."""
    result = context.get('inspection_result') or {}
    prior = (context.get('decision_context') or {}).get('prior_inspections') or ()
    if (isinstance(result, dict) and result.get('ok') is True and result.get('activity_id')
            and not result.get('truncated')
            and not context.get('user_updates') and not context.get('accepted_project_handoff')
            and not (context.get('question_state') or {}).get('parked_agenda_id')
            and any(isinstance(item, dict) and item.get('activity_id') == result['activity_id'] for item in prior)):
        return result['activity_id']


def _read(row):
    """Classify a successful, saved read. Never treat a plan alone as evidence."""
    if (row.get('status') != 'completed' or (row.get('context') or {}).get('delivered_to_model') is False):
        return
    plan, result = row.get('plan') or {}, row.get('result')
    if not isinstance(plan, dict) or not isinstance(result, dict) or result.get('truncated'):
        return
    if plan.get('action') in _MEMORY_READS:
        if result.get('external_read_error') or result.get('ok') is False:
            return
        return plan['action'], plan.get('parameters', {}), result
    bound = _host_receipt(row)
    if (not bound or result.get('ok') is not True or result.get('uncertain')
            or result.get('replayed') or result.get('workspace_changed')):
        return
    params, receipt = bound
    op = params['operation']
    if op in _FILE_READS:
        return 'vm_' + op, params, receipt
    if op not in _READ_MODES:
        return
    payload = json.loads(params['payload'])
    data = receipt.get('result')
    if (not isinstance(payload, dict) or payload.get('mode') not in _READ_MODES[op]
            or not isinstance(data, dict) or data.get('ok') is False
            or data.get('uncertain') or data.get('replayed') or data.get('truncated')):
        return
    return 'vm_' + op + '_' + payload['mode'], payload, data


def observation(row, event, key):
    """Opaque equality for readback only. Never used to predict or skip a call."""
    observed = _read(row)
    if not observed:
        return
    route, params, data = observed
    receipt = row['result']
    session = receipt.get('session_id', '')
    if route.startswith('vm_project_'):
        mode = params['mode']
        run_read = mode in ('logs', 'status')
        source = data.get('run' if run_read else 'project') or {}
        path, rev = source.get('project_path'), source.get('revision')
        if not isinstance(path, str) or not _sha(rev):
            return
        scope = key('project', session, path, rev)
        if run_read:
            run = source.get('run_id')
            state = source.get('state')
            if not run or run != params.get('run_id'):
                return
            page = data.get('logs') if mode == 'logs' else {}
            if mode == 'logs' and (not isinstance(page, dict) or page.get('truncated')
                                   or not isinstance(page.get('content'), str)):
                return
            if state not in ('running', 'exited', 'failed', 'stopped', 'lost', 'timeout'):
                return
            # Compare returned pages, not requested limits. A smaller page,
            # a new offset or newly appended output supplies different evidence.
            return scope, key(route, data), route
        from .project_contract import project_path
        if project_path(params.get('project_path', '')) != path:
            return
        if mode == 'inspect':
            file = data.get('file') or {}
            if (not file.get('path') or file['path'] != params.get('path') or not _sha(file.get('sha256'))
                    or not isinstance(file.get('content'), str)):
                return
            return scope, key(route, file['path'], file['sha256'], file.get('offset', 0),
                              file.get('next_offset'), file['content']), route
        return scope, key(route, source, data.get('active_runs')), route
    if route.startswith(('vm_research_', 'vm_market_research_')):
        task = data.get('task_id')
        revision = data.get('workspace_revision', data.get('revision'))
        if not task or task != params.get('task_id') or type(revision) is not int:
            return
        return key('workspace', session, task, revision), key(route, params, data), route
    if route in _MEMORY_READS and event.after and event.after == event.before:
        return key('reads', session), key(event.operation, event.after), route
    if receipt.get('operation') in _FILE_READS:
        data = {k: v for k, v in receipt.items()
                if k not in ('activity_id', 'request_id', 'elapsed_seconds', 'duration_seconds', 'created_at')}
    return key('reads', session), key(route, params, data), route


def prior_purposes(rows, brief, agenda_id, eligibility, *, limit=2, workspace=None):
    """Retain a question and a revisable answer within the same evidence scope."""
    from .project_preflight import LEGACY_STARTUP_NOTICE
    from .project_brief import fresh_receipt
    from .work_eligibility import assert_activity_eligible
    task = brief.get('task_id')
    if (not task or brief.get('status') != 'in_progress' or brief.get('brief_scope_changed')
            or (brief.get('checklist') or {}).get('scope_changed') or not limit):
        return []
    recent, findings, seen, versions = [], [], set(), {}
    scope = pending = run = None
    session = operation_boundary = None
    log_pages = {}
    for row in rows:
        try:
            ctx = row.get('context') or {}
            if (row.get('harness_work_item_id') != task
                    or (brief.get('project_id') and row.get('project_id')
                        and brief['project_id'] != row['project_id'])
                    or (row.get('harness_agenda_id') or ctx.get('working_agenda_id')) != agenda_id
                    or ctx.get('working_agenda_id', agenda_id) != agenda_id
                    or not same_objective(ctx, task, brief.get('revision'))):
                break
            assert_activity_eligible(row, eligibility, source_refs=(task,))
            read = _read(row)
            if not read:
                # An accepted operation can carry a finding about the read it
                # followed. It cannot certify that finding after its effects.
                _, receipt = fresh_receipt(row) or ({}, {})
                if not receipt or ctx.get('delivered_to_model') is False:
                    break
                if session is not None and session != receipt['session_id']:
                    break
                session = receipt['session_id']
                operation_boundary = operation_boundary or row['id']
                scope = run = pending = None
                versions, log_pages = {}, {}
                summary = row['plan'].get('summary')
                if isinstance(summary, str) and summary.startswith(FINDING_PREFIX):
                    text = summary[len(FINDING_PREFIX):].strip()
                    if text and len(text) <= 320:
                        pending = (finding_source(ctx), text, row['id'])
                continue
            route, params, result = read
            receipt_session = row['result'].get('session_id')
            if receipt_session is not None:
                if session is not None and session != receipt_session:
                    break
                session = receipt_session
            if route.startswith(('vm_research_', 'vm_market_research_')) and (
                    not workspace or params.get('task_id') != workspace.get('task_id')
                    or result.get('task_id') != workspace.get('task_id')):
                break
            source = result.get('project') or result.get('run') or {}
            identity = (row['result'].get('session_id'), source.get('project_path'),
                        source.get('revision'), params.get('task_id'),
                        result.get('workspace_revision', result.get('revision')) if params.get('task_id') else None)
            if scope is not None and scope != identity:
                break
            scope = identity
            if route in ('vm_read', 'vm_read_lines'):
                path, digest = result.get('path'), result.get('content_sha256')
                if not isinstance(path, str) or not path or not _sha(digest):
                    break
                if versions.setdefault(path.removeprefix('/work/'), digest) != digest:
                    break
            if route in ('vm_project_status', 'vm_project_logs'):
                # A process can exit or append output without changing the source revision.
                if not source.get('run_id') or source['run_id'] != params.get('run_id'):
                    break
                if run is not None and run != source:
                    break
                run = source
                if route == 'vm_project_logs':
                    page = result.get('logs') or {}
                    offset = page.get('offset')
                    if (page.get('truncated') or not isinstance(page.get('content'), str)
                            or type(offset) is not int or log_pages.setdefault(offset, page) != page):
                        break
            # A decision can describe only the earlier read it actually saw.
            # Check both adjacent records before recalling that public note.
            if pending and pending[0] == row.get('id') and LEGACY_STARTUP_NOTICE not in pending[1]:
                finding = {'activity_id': row['id'], 'read': route, 'tentative_finding': pending[1]}
                if operation_boundary is not None:
                    # Keep the authored takeaway addressable, without silently
                    # treating pre-action evidence as current after an edit/run.
                    finding.update(source='model', verified=False, authored_in_activity=pending[2],
                        applicability={'current': False, 'reason': 'operation_since_inspection',
                                       'after_activity_id': operation_boundary})
                    revision = source.get('revision', result.get('workspace_revision', result.get('revision')))
                    if type(revision) is int or _sha(revision):
                        finding['source_revision'] = revision
                    file = result.get('file') or result
                    digest = file.get('sha256', file.get('content_sha256'))
                    if _sha(digest):
                        finding['source_content_sha256'] = digest
                findings.append(finding)
                if len(findings) >= limit:
                    break
            pending = None
            summary = row['plan'].get('summary')
            if isinstance(summary, str) and summary.startswith(FINDING_PREFIX):
                text = summary[len(FINDING_PREFIX):].strip()
                if text and len(text) <= 320:
                    pending = (finding_source(ctx), text, row['id'])
            intent = row['plan'].get('intent')
            if (operation_boundary is not None or len(recent) >= limit or route in seen
                    or not isinstance(intent, str) or not intent.strip()
                    or route.startswith('vm_project_') and LEGACY_STARTUP_NOTICE in intent):
                continue
            if intent == 'Fulfill the current conversation request.' or intent.startswith('Selected action: '):
                continue  # Host labels do not describe what the model plans to do next.
            seen.add(route)
            text = ' '.join(intent.split())
            # Only the view is abbreviated. The complete public plan stays in Activity.
            if len(text) > 320:
                text = text[:150] + ' … ' + text[-160:]
            recent.append({'activity_id': row['id'], 'read': route, 'purpose': text})
        except (ValueError, TypeError, KeyError, AttributeError, RecursionError):
            break
    # One latest question leaves room for a new finding on the next turn.
    return (recent[:1] + findings + recent[1:])[:limit]


def drop_purposes(context):
    """Steering or changed task scope invalidates old plans, not the original records."""
    decision = context.get('decision_context') or {}
    brief = context.get('project_brief') or {}
    checks = brief.get('checklist') or {}
    if brief.get('decision_review') or brief.get('previous_plan') or brief.get('output_review') or checks.get('observed'):
        brief = {k: v for k, v in brief.items() if k not in ('decision_review', 'previous_plan', 'output_review')}
        if checks.get('observed'):
            brief['checklist'] = {k: v for k, v in checks.items() if k != 'observed'}
        context = dict(context, project_brief=brief)
    if not decision.get('prior_inspections') and not decision.get('belief_review'):
        return context
    return dict(context, decision_context={k: v for k, v in decision.items()
                                         if k not in ('prior_inspections', 'task_revision', 'continuation', 'belief_review')})
