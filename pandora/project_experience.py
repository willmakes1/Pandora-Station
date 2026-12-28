"""Project observations from scoped, newest-first Activity rows. No tool calls or IO."""
from __future__ import annotations

from dataclasses import replace
import hashlib
from itertools import islice
from threading import Lock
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


def _outcome_target(params, body, session, signature):
    """Keep the checked subject stable across edits, paging and retry IDs."""
    op = params['operation']
    if op == 'research' and body.get('task_id'):
        return _key(op, body['task_id'], body.get('mode'), body.get('kind'),
                    body.get('id'), body.get('revision'))
    if op == 'project' and body.get('project_path'):
        return _key(session, op, body['project_path'], body.get('mode'), body.get('path'))
    if params.get('path'):
        return _key(session, op, params.get('area'), params['path'], params.get('kind'))
    return signature


def _observed_outcome(event, params, body, receipt, result):
    """Only explicit host outcomes. Never classify stdout, logs or assistant text."""
    op = params['operation']
    if op == 'action_sequence' or body.get('mode') in ('logs', 'status', 'preview'):
        return None
    target = _outcome_target(params, body, receipt['session_id'], event.operation)
    issue = ''
    if event.check is False:
        detail = {key: d[key] for d in (result, receipt)
                  for key in ('failure_stage', 'error_type', 'error_code', 'failure', 'error',
                              'document_preflight', 'stderr', 'inputs_current', 'arithmetic_reproducible')
                  if key in d and d[key] is not None and d[key] != ''}
        if detail:
            issue = _key('failed', detail)
    elif result.get('found') is False:
        issue = _key('not_found')
    elif body.get('mode') != 'read' and (result.get('full_fill') is False or result.get('stale') is True):
        issue = _key('unresolved', result.get('full_fill'), result.get('stale'))
    return target, issue


def _mini_task(row, ref):
    # Executed sequence children can have failed status with a full host
    # receipt. Planned suffixes in a parent sequence are never expanded here.
    bound = _host_receipt(row)
    if not bound and row['status'] == 'failed':
        from .decision_context import precondition
        miss = precondition(row)
        if miss:
            params = row['plan']['parameters']
            op, body = _operation(params, '')
            if body.get('task_id') == miss['request']['task_id']:
                return Experience(ref, op, check=False, outcome=(
                    _outcome_target(params, body, '', op),
                    _key('precondition', miss['code'], miss.get('fields'), miss.get('current_revision'))))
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
    if op == 'action_sequence' and (result.get('status') == 'preview' or result.get('deduplicated')):
        return None  # A forecast supplies no new operation or state evidence.
    if op == 'action_sequence' and result.get('continuation_blocked'):
        return Experience(ref, signature, complete=False)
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
        event = _project(event, body, result, session)
    elif op in ('research', 'market_research'):
        event = _research(event, body, result, session)
    try:
        event = replace(event, outcome=_observed_outcome(event, params, body, receipt, result))
    except (ValueError, TypeError, RecursionError):
        pass  # An oversized diagnostic must not discard a verified transition.
    if op in ('project', 'research', 'market_research'):
        return event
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


def observed_check(row, event):
    """Retain only the identity and typed verdict of a fresh, completed check."""
    if not event.complete or not event.operation or event.ref != row.get('id'):
        return None
    params, receipt = _host_receipt(row) or ({}, {})
    operation = receipt.get('operation')
    result = receipt.get('result')
    result = result if isinstance(result, dict) else {}
    if (not receipt or receipt.get('activity_id', event.ref) != event.ref
            or any(r.get(k) for r in (receipt, result) for k in
                   ('replayed', 'deduplicated', 'reused', 'no_new_evidence', 'continuation_blocked'))
            or any(r.get('status') in ('pending', 'running', 'cancelled', 'blocked', 'unavailable')
                   for r in (receipt, result))):
        return None
    if operation in RUN_OPERATIONS:
        from .mini_task_contract import source_workspace_path
        try:
            if receipt.get('path') != source_workspace_path(params.get('path')):
                return None
        except (ValueError, TypeError):
            return None
        if receipt.get('execution_started') is not True or type(receipt.get('exit_code')) is not int:
            return None
        verdict = 'exit_zero' if receipt['exit_code'] == 0 else 'exit_nonzero'
        if verdict == 'exit_zero' and event.check is False:
            return None
    elif operation in _CHECKS or operation in ('research', 'market_research'):
        from .decision_checks import usable_receipt
        if event.check is None or row.get('status') != 'completed' or not usable_receipt(receipt):
            return None
        if operation in _CHECKS and (not params.get('path') or receipt.get('path') != params['path']):
            return None
        verdict = 'passed' if event.check else 'failed'
    else:
        return None
    return _key(receipt['request_id']), verdict


def failure_comparison(observations):
    """One nearest exact-call comparison for an existing review. No causal claim."""
    if not observations or not observations[-1][1] or observations[-1][0].check is not False:
        return {}
    latest, (request, verdict) = observations[-1]
    for earlier, check in reversed(observations[:-1]):
        if not earlier.complete:
            break
        if earlier.operation != latest.operation:
            continue
        if not check or check[0] == request or earlier.ref == latest.ref:
            break
        value = dict(previous_activity=earlier.ref, previous=check[1], latest=verdict)
        if earlier.before and latest.before:
            value['snapshot'] = 'same' if earlier.before == latest.before else 'changed'
        return {'same_call': value}
    return {}


class ReceiptWindow:
    """One store's small projection of immutable, terminal Activity records.

    The caller still reads the journal and checks eligibility and revision on
    every use. Retain only opaque experience, never the Activity or payload.
    Replacing the window atomically lets simultaneous readers see whole pages.
    """
    def __init__(self):
        self._lock = Lock()
        self._window = (None, {})

    def clear(self):
        with self._lock:
            self._window = (None, {})

    def events(self, rows, scope):
        with self._lock:
            previous = self._window
        retained = {}
        values = project_events(rows, previous=previous[1] if previous[0] == scope else None, retain=retained)
        with self._lock:
            if previous is self._window:
                self._window = (scope, retained)
        return values


def _terminal_key(row):
    if row.get('status') not in ('completed', 'failed') or row.get('run_token') != '':
        return None
    saved = _host_receipt(row)
    if not saved:
        return None
    _, receipt = saved
    key = (row.get('id'), row.get('updated_at'), row['status'], receipt['operation'],
           receipt['session_id'], receipt['request_id'])
    return key if all(isinstance(item, str) and 0 < len(item) <= 128 for item in key) else None


def project_events(rows, *, previous=None, retain=None) -> list[Experience]:
    """Rebuild a bounded chronological window. Missing evidence stays unknown."""
    events, seen, scope = [], set(), {}
    for row in islice(rows, _WINDOW):
        if not isinstance(row, dict):
            continue
        current = {k: row[k] for k in ('harness_work_item_id', 'project_id') if row.get(k)}
        if any(k in scope and scope[k] != v for k, v in current.items()):
            break
        scope.update(current)
        key = _terminal_key(row) if retain is not None else None
        if key and previous and key in previous:
            event = previous[key]
            if event.ref not in seen:
                seen.add(event.ref)
                events.append(event)
                retain[key] = event
            continue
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
        if key:
            retain[key] = event
    events.reverse()
    return events
