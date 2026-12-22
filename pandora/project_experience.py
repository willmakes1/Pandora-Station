"""Project observations from scoped, newest-first Activity rows. No tool calls or IO."""
from __future__ import annotations

from dataclasses import replace
import hashlib
from itertools import islice
import json
import re

from .mini_task_contract import RUN_OPERATIONS
from .problem_solving import Experience
from .project_contract import project_path
from .workspace_run_history import _host_receipt, _sha, rejected_review


_WINDOW = 32
_MAX_INPUT = 256 * 1024
_CHECKS = {'audit_project': 'checks_passed', 'browser_test': 'passed',
           'geometry_check': 'passed', 'verify_project': 'passed'}


def _key(*parts):
    """Never compare prefixes, or retain source, prompts, diagnostics or paths."""
    remaining = _MAX_INPUT

    def count(value, depth):
        nonlocal remaining
        remaining -= len(value) + 1 if isinstance(value, str) else 1
        if remaining < 0 or depth > 24:
            raise ValueError('Oversized activity identity')
        if isinstance(value, dict):
            for k, v in value.items():
                count(k, depth + 1)
                count(v, depth + 1)
        elif isinstance(value, (list, tuple)):
            for v in value:
                count(v, depth + 1)

    count(parts, 0)
    raw = json.dumps(parts, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()[:32]


def _operation(params, session_id):
    op = params.get('operation')
    if not isinstance(op, str) or not op or not isinstance(session_id, str):
        raise ValueError('Missing operation or session')
    body = {}
    if op in {'research', 'market_research', 'project'}:
        payload = params.get('payload')
        if not isinstance(payload, str) or len(payload) > _MAX_INPUT:
            raise ValueError('Invalid payload')
        body = json.loads(payload)
        if not isinstance(body, dict):
            raise ValueError('Invalid payload')
        params = dict(params, payload=body)
    return _key('mini_task', session_id, params), body


def proposed_operation(params, session_id='') -> str:
    """Use the same identity for a proposed call as for the saved host receipt."""
    if not isinstance(params, dict):
        return ''
    try:
        return _operation(params, session_id)[0]
    except (ValueError, TypeError, RecursionError):
        return ''


def _workspace(receipt, side):
    files = receipt.get(side + '_manifest')
    data = receipt.get('data_' + side)
    if (not isinstance(files, dict) or len(files) > 2048
            or any(not isinstance(k, str) or not _sha(v) for k, v in files.items())
            or 'data_' + side in receipt and data != 'no_volume' and not _sha(data)):
        return ''
    return _key('workspace', receipt['session_id'], files, data)


def _checked_files(receipt):
    """Use only file identities actually read back by the host check."""
    evidence = receipt.get('evidence')
    if not isinstance(evidence, list) or not 0 < len(evidence) <= 512:
        return ''
    files = []
    for item in evidence:
        if (not isinstance(item, dict) or not _sha(item.get('sha256'))
                or not isinstance(item.get('path'), str) or not item['path']):
            return ''
        files.append((item.get('area', receipt.get('area', '')), item['path'], item['sha256']))
    return _key('checked', receipt['session_id'], sorted(files))


def _project(event, body, result, session):
    project = result.get('project')
    mode = body.get('mode')
    if not isinstance(project, dict) or mode not in ('inspect', 'list', 'save', 'apply'):
        return event  # Launch acceptance and run status are not test results.
    path = project.get('project_path')
    if not isinstance(path, str) or mode != 'apply' and path != project_path(body.get('project_path', '')):
        return event
    file = result.get('file')
    if (mode in ('inspect', 'save') and isinstance(file, dict) and file.get('path') == body.get('path')
            and isinstance(file.get('path'), str) and _sha(file.get('sha256'))):
        target = ('project_file', session, path, file['path'])
        after = _key(*target, file['sha256'])
        if mode == 'inspect':
            return replace(event, before=after, after=after)
        edit = result.get('source_edit')
        if (isinstance(edit, dict) and edit.get('status') == 'committed'
                and edit.get('content_sha256') == file['sha256']):
            old = edit.get('before_sha256')
            return replace(event, before=_key(*target, old) if _sha(old) else '', after=after)
    if _sha(project.get('revision')):
        state = _key('project', session, path, project['revision'])
        return replace(event, before=state if mode in ('inspect', 'list') else '', after=state)
    return event


def _research(event, body, result, session):
    task = result.get('task_id')
    if not isinstance(task, str) or not task or task != body.get('task_id', task):
        return event
    mode = body.get('mode')
    if mode == 'verify' and event.check is not False:
        # These checks concern saved arithmetic and freshness only.
        checks = result.get('arithmetic_reproducible'), result.get('inputs_current')
        if all(type(c) is bool for c in checks):
            event = replace(event, check=all(checks))
    revision = result.get('workspace_revision', result.get('revision'))
    if type(revision) is int and revision > 0:
        state = _key('research', session, task, revision)
        return replace(event, before=state if mode in ('read', 'context', 'verify') else '', after=state)
    return event


def _mini_task(row, ref):
    # Executed sequence children can have failed status with a full host
    # receipt. Planned suffixes in a parent sequence are never expanded here.
    bound = _host_receipt(row)
    if not bound and row['status'] == 'failed':
        from .decision_context import precondition
        miss = precondition(row)
        if miss:
            op, body = _operation(row['plan']['parameters'], '')
            if body.get('task_id') == miss['request']['task_id']:
                return Experience(ref, op, check=False)
        return None
    if not bound:
        return None
    params, receipt = bound
    if type(receipt.get('ok')) is not bool:
        return None
    session, op = receipt['session_id'], receipt['operation']
    signature, body = _operation(params, session)
    nested = receipt.get('result')
    result = nested if isinstance(nested, dict) else {}
    if op == 'action_sequence' and result.get('status') == 'preview':
        return None  # A forecast supplies no new operation or state evidence.
    if op == 'review_artifact' and row['status'] == 'completed' and rejected_review(row['plan'], receipt):
        return Experience(ref, signature)  # No check verdict or state transition.
    complete = not any(r.get('status') in ('uncertain', 'interrupted', 'partial')
                       or any(r.get(k) is True for k in ('uncertain', 'truncated', 'source_truncated'))
                       for r in (receipt, result))
    check = None
    if op in RUN_OPERATIONS and (receipt.get('execution_started') is not True
                                 or type(receipt.get('exit_code')) is not int):
        complete = False
    elif row['status'] == 'failed' or not receipt['ok']:
        check = False
    elif op in _CHECKS:
        verdict = receipt.get(_CHECKS[op])
        if type(verdict) is bool:
            check = verdict
        else:
            complete = False
        if op == 'audit_project' and receipt.get('complete') is not True:
            complete = False
    elif op in RUN_OPERATIONS and receipt['exit_code'] != 0:
        check = False
    if not complete:
        return Experience(ref, signature, complete=False)
    event = Experience(ref, signature, check=check)
    if op == 'project':
        return _project(event, body, result, session)
    if op in ('research', 'market_research'):
        return _research(event, body, result, session)
    before, after = _workspace(receipt, 'before'), _workspace(receipt, 'after')
    if before or after:
        return replace(event, before=before, after=after)
    state = ''
    if op in _CHECKS:
        state = _checked_files(receipt)
    elif receipt['ok']:
        if op in ('read', 'read_lines', 'read_web', 'tool_help') and _sha(receipt.get('content_sha256')):
            state = _key('read', signature, receipt['content_sha256'])
        elif op == 'web_search' and isinstance(receipt.get('results'), list):
            state = _key('search', signature, receipt['results'])
    return replace(event, before=state, after=state)


def _observation(row):
    ref, plan, result = row.get('id'), row.get('plan'), row.get('result')
    if (not isinstance(ref, str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,80}', ref)
            or row.get('status') not in ('completed', 'failed')
            or not isinstance(plan, dict) or not isinstance(result, dict)
            or not isinstance(plan.get('parameters'), dict)):
        return None
    action, params = plan.get('action'), plan['parameters']
    if action == 'mini_task':
        return _mini_task(row, ref)
    if row['status'] != 'completed':
        return None
    if action == 'test_skill':
        from .tool_outcomes import skill_outcome
        outcome = skill_outcome(plan, result, test_id=ref)
        if outcome['status'] in ('tests_passed', 'tests_failed'):
            state = _key('skill', params['id'], params['revision'], result.get('definition_sha256'))
            return Experience(ref, _key(action, params), state, state, check=result['passed'])
    if ((action == 'read_knowledge' and isinstance(result.get('references'), list))
            or (action == 'read_self' and result.get('source') == 'pandora.own_memory.self_inspection'
                and params.get('section') == result.get('section'))
            or (action == 'read_skill' and result.get('id') == params.get('id')
                and result.get('revision') == params.get('revision') and result.get('id'))):
        signature = _key(action, params)
        complete = not result.get('external_read_error') and result.get('truncated') is not True
        state = _key('read', signature, result) if complete else ''
        return Experience(ref, signature, state, state, complete=complete)
    return None


def project_events(rows) -> list[Experience]:
    """Rebuild a bounded chronological window. Missing evidence stays unknown."""
    events, seen, scope = [], set(), {}
    for row in islice(rows, _WINDOW):
        if not isinstance(row, dict):
            continue
        current = {k: row[k] for k in ('harness_work_item_id', 'project_id') if row.get(k)}
        if any(k in scope and scope[k] != v for k, v in current.items()):
            break
        scope.update(current)
        try:
            event = _observation(row)
        except (ValueError, TypeError, KeyError, AttributeError, RecursionError):
            continue  # Malformed or oversized historical records cannot authorize guesses.
        if not event or event.ref in seen:
            continue
        if event.complete and event.check is not False:
            from .inspection_continuity import observation
            try:
                read = observation(row, event, _key)
                if read:
                    live = (read[2] in ('vm_project_logs', 'vm_project_status')
                            and row['result']['result']['run']['state'] == 'running')
                    event = replace(event, inspection=read, live_poll=live)
            except (TypeError, ValueError, AttributeError, KeyError, RecursionError):
                pass  # Optional comparison must never drop the underlying event.
        seen.add(event.ref)
        events.append(event)
    events.reverse()
    return events
