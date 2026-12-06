"""Deterministic, evidence-linked execution recoveries in the semantic graph.

These are historical examples, not inferred fixes, verified products, or new
instructions. No model call, source execution, file access or schema DDL occurs.
"""
from copy import deepcopy
import hashlib
import json
import re

from .workspace_run_history import recent_workspace_runs, MAX_ACTIVITIES, _host_receipt

PREDICATE = 'observed_execution_recovery'
DESCRIPTION = 'A historical failed run followed by a changed-source successful run; not a general fix or verified task.'
SCOPE = 'historical_execution_recovery_not_project_verification'


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def _digest(value):
    return hashlib.sha256(_json(value).encode('utf8')).hexdigest()


def _run(activity):
    if not isinstance(activity, dict) or activity.get('status') not in {'completed', 'failed'}:
        return None
    groups = recent_workspace_runs([activity])
    if not groups:
        return None
    result = groups[0]
    # An exit code alone cannot erase an executor/readback failure.
    result['operation_ok'] = (activity.get('result') or {}).get('ok') is True
    return result


def _same_work(before, after):
    return all(before.get(key) == after.get(key) for key in
               ('session_id', 'path', 'resolved_operation', 'args', 'args_sha256'))


def _diagnostic(run):
    text = run.get('diagnostic', '') or '\n'.join(row['text'] for row in run.get('terminal_problem_excerpts', []))
    return ''.join(char for char in text if ord(char) >= 32 or char in '\n\r\t')[-1200:]


def _signature(run):
    """Match an actual exception and API/message, not a shared project or word."""
    lines = [line.strip() for line in _diagnostic(run).splitlines() if line.strip()]
    errors = [line for line in lines if re.match(r'^[\w.]+(?:Error|Exception):', line)]
    text = errors[-1] if errors else (lines[-1] if lines else '')
    if not text:
        return None
    text = re.sub(r'0x[0-9a-fA-F]+\b', '<address>', text)
    text = re.sub(r'\bline \d+\b', 'line <number>', text)
    text = ' '.join(text.split())
    return dict(tool='mini_task', operation=run['resolved_operation'],
                args_sha256=run.get('args_sha256') or _digest(run.get('args', [])),
                error_sha256=_digest(text), error=text[:320], error_excerpt=len(text) > 320)


def matching_problem(history):
    """Latest unresolved run; a read/edit is not a rerun or a successful repair."""
    seen, session = set(), None
    for activity in history[:MAX_ACTIVITIES]:
        receipt = _host_receipt(activity)
        if receipt and session is None:
            session = receipt[1]['session_id']
        run = _run(activity)
        if run is None:
            continue
        if session is None:
            session = run['session_id']
        if run['session_id'] != session:
            continue
        key = (run['path'], run['resolved_operation'], run.get('args_sha256') or _digest(run.get('args', [])))
        if key in seen:
            continue
        seen.add(key)
        if (run['exit_code'] != 0 or not run['operation_ok']) and _signature(run):
            return activity
    return None


def _lesson(failed, recovered, *, version=2):
    before, after = _run(failed), _run(recovered)
    if (not before or not after or recovered.get('status') != 'completed' or not _same_work(before, after)
            or before['activity_id'] == after['activity_id']
            or before['request_id'] == after['request_id']
            or before['exit_code'] == 0 or after['exit_code'] != 0
            or not after['operation_ok'] or after.get('terminal_problem_excerpts')
            or before['source_sha256'] == after['source_sha256']):
        return None
    ended, started = failed.get('updated_epoch'), recovered.get('started_epoch')
    if (type(ended) not in (int, float) or type(started) not in (int, float)
            or not 0 <= ended <= started):
        return None
    signature = _signature(before)
    if version == 2 and signature is None:
        return None
    core = dict(version=version, scope=SCOPE, failure_activity_id=before['activity_id'],
        recovery_activity_id=after['activity_id'], workspace_session=after['session_id'],
        path_sha256=_digest(after['path']), old_source_sha256=before['source_sha256'],
        new_source_sha256=after['source_sha256'], runtime=after['resolved_operation'],
        correctness_verified=False)
    if version == 2:
        core['signature_sha256'] = _digest(signature)
    identifier = 'repair.' + _digest(core)[:40]
    diagnostic = _diagnostic(before)[-700:]
    outputs = []
    omitted = bool(after.get('host_observed_artifacts_omitted'))
    for row in after.get('host_observed_artifacts', []):
        item = {key: row[key] for key in ('path', 'sha256', 'bytes', 'area', 'correctness_verified')}
        if len(_json(outputs + [item])) <= 850:
            outputs.append(item)
        else:
            omitted = True
    return dict(id=identifier, record=core, path=after['path'], diagnostic=diagnostic, signature=signature,
                diagnostic_scope='untrusted_historical_terminal_text',
                outputs=outputs, outputs_omitted=omitted,
                meaning='Source changed after the observed failure and the later process exited successfully. '
                        'Outputs are historical host readbacks, not current correctness checks. '
                        'The exact repair and its general applicability are not established. '
                        'Read the linked activities and saved source before reusing the example.')


def _remedy(lesson, failed, recovered, history):
    """Link only hash-contiguous committed edits; never invent how a fix worked."""
    source = lesson['record']['old_source_sha256']
    edits = []
    path = lesson['path']
    for row in sorted((r for r in history[:MAX_ACTIVITIES] if isinstance(r, dict)),
                      key=lambda r: r.get('updated_epoch', 0)):
        result = row.get('result') or {}
        params = (row.get('plan') or {}).get('parameters') or {}
        proof = result.get('source_edit') or {}
        if (row.get('status') != 'completed' or result.get('actor') != 'harley-pc'
                or result.get('session_id') != lesson['record']['workspace_session']
                or result.get('ok') is not True or result.get('path') != path
                or params.get('path') != path or (row.get('plan') or {}).get('action') != 'mini_task'
                or params.get('operation') != result.get('operation')
                or proof.get('source') != 'pandora.workspace_edits' or proof.get('status') != 'committed'
                or proof.get('workspace_changed') is not True or proof.get('before_sha256') != source
                or not failed['updated_epoch'] <= row.get('started_epoch', -1)
                or not row.get('updated_epoch', float('inf')) <= recovered['started_epoch']):
            continue
        changed = proof.get('content_sha256')
        if not isinstance(changed, str) or re.fullmatch('[0-9a-f]{64}', changed) is None:
            continue
        item = {'activity_id': row['id'], 'operation': result.get('operation')}
        if result.get('operation') == 'edit' and all(isinstance(params.get(k), str) and len(params[k]) <= 160 for k in ('old', 'new')):
            item['old'], item['new'] = params['old'], params['new']
        edits.append(item)
        source = changed
        if source == lesson['record']['new_source_sha256']:
            break
    if source != lesson['record']['new_source_sha256'] or len(_json(edits)) > 700:
        edits = []
    return dict(scope='observed_source_change_and_runtime_rerun_only', edits=edits,
                exact_edit_known=bool(edits),
                summary='Recorded source edits followed by a clean matching rerun.' if edits else
                        'Source changed and the matching rerun exited cleanly; inspect linked source activities for the actual change.',
                correctness_verified=False)


def _patch(lesson):
    identifier = lesson['id']
    parts = {'record': _json(lesson['record']), 'path': lesson['path'],
             'diagnostic': lesson['diagnostic'] or 'No diagnostic text was retained.',
             'outputs': _json(dict(records=lesson['outputs'], omitted=lesson['outputs_omitted'],
                                   scope='historical_host_readback_not_correctness'))}
    if lesson['record']['version'] >= 2:
        parts['signature'] = _json(lesson['signature'])
        parts['remedy'] = _json(lesson['remedy'])
    # Semantic fields have an existing 1000-character contract. Never truncate
    # identities or paths into references to different files.
    if any(len(value) > 1000 for value in parts.values()):
        return None
    return {'types': [dict(name=PREDICATE, kind='relation', description=DESCRIPTION)],
            'entities': [dict(id=identifier, type='topic', name='Execution recovery ' + identifier[7:19],
                             description=DESCRIPTION)],
            'claims': [dict(id=identifier+'.'+key, subject=identifier, predicate=PREDICATE,
                            object=value, source='inferred') for key, value in parts.items()]}


def _stored_lessons(memory, conn, *, signature=None, path=None, session=None):
    from .memory import _rows
    params = {'predicate': PREDICATE}
    match = ''
    if signature is not None:
        # Filter before LIMIT: an older matching repair must not be crowded out
        # by a long stream of unrelated recent repairs. Keep legacy v1 readable.
        match += " AND (c.object CONTAINS $signature OR c.object CONTAINS '\"version\":1')"
        params['signature'] = '"signature_sha256":"' + _digest(signature) + '"'
    if path is not None:
        match += ' AND c.object CONTAINS $path'
        params['path'] = '"path_sha256":"' + _digest(path) + '"'
    if session is not None:
        match += ' AND c.object CONTAINS $session'
        params['session'] = '"workspace_session":' + _json(session)
    records = _rows(conn, 'MATCH (c:KnowledgeClaim) WHERE c.predicate=$predicate '
        "AND c.id ENDS WITH '.record' AND c.source='inferred' "
        + match + ' RETURN c.subject AS subject,c.object AS object ORDER BY c.created_at DESC,c.id LIMIT 32', params)
    valid = []
    for row in records:
        try:
            core = json.loads(row['object'])
            if core.get('version') not in (1, 2):
                continue
            failed = memory.get_activity(core['failure_activity_id'])
            recovered = memory.get_activity(core['recovery_activity_id'])
            lesson = _lesson(failed, recovered, version=core['version'])
        except (KeyError, TypeError, ValueError):
            continue
        if lesson is not None and lesson['id'] == row['subject'] and lesson['record'] == core:
            valid.append((lesson, failed, recovered))
    return sorted(valid, key=lambda row: row[2]['updated_epoch'], reverse=True)


def _contradicts(lesson, recovered, later):
    before, after = _run(recovered), _run(later)
    return bool(before and after and _same_work(before, after)
                and later.get('started_epoch', -1) >= recovered['updated_epoch']
                and later.get('id') != recovered.get('id')
                and after['source_sha256'] == lesson['record']['new_source_sha256']
                and (after['exit_code'] != 0 or not after['operation_ok'] or after.get('terminal_problem_excerpts')))


def _retire_previous(memory, conn, current, replacement=None):
    """Persist only evidence-backed invalidation; no failed attempt is a fix."""
    from .memory import _rows
    from .owned_trash import is_trashed
    count = 0
    current_run = _run(current)
    for old, _, recovered in _stored_lessons(memory, conn, path=current_run['path'], session=current_run['session_id']):
        identifier = old['id']
        if is_trashed(conn, 'entity', identifier) or is_trashed(conn, 'claim', identifier+'.validity'):
            continue
        if _contradicts(old, recovered, current):
            value = dict(status='invalidated', activity_id=current['id'],
                         reason='The same repaired source failed a later matching runtime check.')
        elif (replacement and identifier != replacement['id'] and old['signature'] == replacement['signature']
              and _same_work(_run(recovered), _run(current))
              and recovered['updated_epoch'] < current['updated_epoch']):
            value = dict(status='superseded', replacement_id=replacement['id'], activity_id=current['id'])
        else:
            continue
        existing = _rows(conn, 'MATCH (c:KnowledgeClaim {id:$id}) RETURN c.object AS object',
                         {'id': identifier+'.validity'})
        if existing and existing[0]['object'] == _json(value):
            continue
        memory.apply_knowledge_patch({'types': [], 'entities': [], 'claims': [dict(
            id=identifier+'.validity', subject=identifier, predicate=PREDICATE,
            object=_json(value), source='inferred')]})
        count += 1
    return count


def _invalidated(memory, conn, lesson, recovered, history, records):
    from .memory import _rows
    if any(_contradicts(lesson, recovered, row) for row in history[:MAX_ACTIVITIES]):
        return True
    rows = _rows(conn, 'MATCH (c:KnowledgeClaim {id:$id}) RETURN c.object AS object',
                 {'id': lesson['id']+'.validity'})
    if rows:
        try:
            value = json.loads(rows[0]['object'])
            later = memory.get_activity(value['activity_id'])
            # A forged graph claim cannot manufacture execution evidence.
            if value.get('status') == 'invalidated' and _contradicts(lesson, recovered, later):
                return True
            if value.get('status') == 'superseded':
                replacement = _run(later)
                if (replacement and replacement['exit_code'] == 0 and replacement['operation_ok']
                        and _same_work(_run(recovered), replacement)
                        and later['updated_epoch'] > recovered['updated_epoch']):
                    # The replacement record itself is checked by retrieval.
                    return any(row[0]['id'] == value.get('replacement_id')
                               and row[0]['signature'] == lesson['signature']
                               and row[2]['id'] == later['id'] for row in records)
        except (KeyError, TypeError, ValueError):
            pass
    return False


def consolidate_repair(memory, activity, history=None, *, enabled=True):
    """Record one actual recovery once; no backfill or writes when disabled.

    Call after an executed Activity has been committed. Failed reruns can
    invalidate an earlier repaired source but never create a remedy. Hold the existing
    reentrant graph lock while checking receipts and writing, so memory reset
    cannot interleave and resurrect an old episode.
    """
    if not enabled:
        return {'status': 'disabled'}
    result = activity.get('result') if isinstance(activity, dict) else None
    if (not isinstance(result, dict) or result.get('execution_started') is not True
            or type(result.get('exit_code')) is not int):
        return {'status': 'not_a_recovery'}
    from .memory import _rows
    from .owned_trash import is_trashed
    with memory._operation() as conn:
        current = memory.get_activity(activity.get('id', '')) if isinstance(activity, dict) else None
        after = _run(current)
        if not after:
            return {'status': 'not_a_recovery'}
        if after['exit_code'] != 0 or not after['operation_ok'] or after.get('terminal_problem_excerpts'):
            count = _retire_previous(memory, conn, current)
            return {'status': 'invalidated' if count else 'not_a_recovery', 'invalidated': count}
        history = memory.list_activities(limit=MAX_ACTIVITIES) if history is None else history
        lesson = None
        for row in history[:MAX_ACTIVITIES]:
            if not isinstance(row, dict) or row.get('id') == current['id']:
                continue
            candidate = _run(row)
            if not candidate or not _same_work(candidate, after):
                continue
            # Use the nearest previous run. Never skip a successful run to
            # attribute an unrelated later edit to an older failure.
            saved = memory.get_activity(candidate['activity_id'])
            lesson = _lesson(saved, current)
            break
        if lesson is None:
            return {'status': 'not_a_recovery'}
        lesson['remedy'] = _remedy(lesson, saved, current, history)
        patch = _patch(lesson)
        if patch is None:
            return {'status': 'metadata_too_large'}
        if (is_trashed(conn, 'entity', lesson['id']) or is_trashed(conn, 'type', PREDICATE)
                or any(is_trashed(conn, 'claim', row['id']) for row in patch['claims'])):
            return {'status': 'removed_by_user', 'id': lesson['id']}
        saved = _rows(conn, 'MATCH (c:KnowledgeClaim {id:$id}) RETURN c.object AS object',
                      {'id': lesson['id']+'.record'})
        if saved:
            return {'status': 'already_recorded' if saved[0]['object'] == _json(lesson['record'])
                    else 'conflicting_record', 'id': lesson['id']}
        memory.apply_knowledge_patch(patch)
        superseded = _retire_previous(memory, conn, current, lesson)
        return {'status': 'recorded', 'id': lesson['id'], 'scope': SCOPE,
                'failure_activity_id': lesson['record']['failure_activity_id'],
                'recovery_activity_id': lesson['record']['recovery_activity_id'], 'superseded': superseded}


def relevant_repair_lessons(memory, *, paths=(), query='', problem=None, history=None,
                            limit=3, max_chars=3500, enabled=True):
    """Inject only a matched failure's compact remedy, with original evidence links.

    Explicit multiword diagnostic searches remain available for historical
    inspection. A path/project name alone never injects lessons into a prompt.
    """
    if not enabled or not (problem or query or history):
        return []
    from .memory import _rows
    from .mini_task_contract import source_workspace_path
    from .owned_trash import is_trashed
    history = history or []
    if problem is None and history:
        problem = matching_problem(history)
        if problem is None:
            return []
    normalized = set()
    for path in paths:
        try:
            normalized.add(source_workspace_path(path))
        except (ValueError, TypeError, UnicodeError):
            continue
    tokens = set(re.findall(r'[A-Za-z_][A-Za-z0-9_]{3,}', str(query)[:3000].casefold()))
    tokens -= {'traceback', 'file', 'line', 'most', 'recent', 'call', 'last', 'module',
               'attribute', 'error', 'failed', 'saved', 'source'}
    result, seen = [], set()
    with memory._operation() as conn:
        current = None
        if problem is not None:
            current = _run(memory.get_activity(problem.get('id', '')))
            if not current or (current['exit_code'] == 0 and current['operation_ok']):
                return []
            signature = _signature(current)
            if signature is None:
                return []
        elif len(tokens) < 2:
            return []
        records = _stored_lessons(memory, conn, signature=signature if current is not None else None)
        for lesson, failed, recovered in records:
            core = lesson['record']
            if current is not None:
                if lesson['signature'] != signature:
                    continue
            else:
                diagnostic_tokens = set(re.findall(r'[A-Za-z_][A-Za-z0-9_]{3,}', lesson['diagnostic'].casefold()))
                if not tokens <= diagnostic_tokens or (normalized and lesson['path'] not in normalized):
                    continue
            if (is_trashed(conn, 'entity', lesson['id']) or is_trashed(conn, 'type', PREDICATE)
                    or any(is_trashed(conn, 'claim', lesson['id']+'.'+part)
                           for part in ('record', 'path', 'diagnostic', 'outputs', 'signature', 'remedy'))):
                continue
            if _invalidated(memory, conn, lesson, recovered, history, records):
                continue
            key = (core['workspace_session'], lesson['path'], _digest(lesson['signature']))
            if key in seen:
                continue  # A newer verified version supersedes the historical one.
            seen.add(key)
            edits = []
            stored = _rows(conn, 'MATCH (c:KnowledgeClaim {id:$id}) RETURN c.object AS object',
                           {'id': lesson['id']+'.remedy'})
            if stored:
                try:
                    value = json.loads(stored[0]['object'])
                    edits = [memory.get_activity(row['activity_id']) for row in value.get('edits', [])[:8]]
                except (ValueError, TypeError, KeyError):
                    edits = []
            remedy = _remedy(lesson, failed, recovered, edits)
            # Exact edit text remains quoted evidence, never executable instructions.
            shown = dict(id=lesson['id'], scope=SCOPE, signature=lesson['signature'],
                         path=lesson['path'], source_versions={
                             'failed': core['old_source_sha256'], 'repaired': core['new_source_sha256']},
                         remedy=remedy, verification={
                             'scope': 'matching_runtime_rerun', 'exit_code': 0,
                             'source_changed': True, 'correctness_verified': False},
                         read_activities=[{'section': 'activities', 'id': core[key]}
                                          for key in ('failure_activity_id', 'recovery_activity_id')],
                         applicability='Historical runtime recovery; validate current source and rerun. '
                             'No environment-version equivalence or design/task success is asserted.')
            if current:
                shown['current_source_matches_failed_version'] = current['source_sha256'] == core['old_source_sha256']
            if len(_json(result + [shown])) <= max_chars:
                result.append(deepcopy(shown))
            if len(result) >= max(1, min(int(limit), 5)):
                break
    return result
