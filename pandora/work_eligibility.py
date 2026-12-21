"""Host-owned work holds and request-reset boundaries keyed by observed identity."""
from datetime import datetime
import json
import re


def _read(conn, ident):
    from .harness_store import _load
    return _load(conn, 'WorkEligibility', ident) or {}


def _write(conn, row):
    from .harness_store import _save
    _save(conn, 'WorkEligibility', row)


def _refs(row):
    """Typed host references only; never infer provenance from prose."""
    provenance = row.get('work_provenance') or {}
    return {
        'project_ids': set(filter(None, [row.get('project_id')])) | set(provenance.get('project_ids', [])),
        'agenda_ids': set(filter(None, [row.get('agenda_id')])) | set(provenance.get('agenda_ids', [])),
        'source_message_ids': set(provenance.get('source_message_ids', [])),
    }


def _all_holds(conn):
    from .memory import _rows
    saved = [json.loads(r['payload']) for r in _rows(conn,
        'MATCH(n:WorkEligibility) RETURN n.payload AS payload')]
    by_id = {r['work_item_id']: r for r in saved if r.get('work_item_id')}
    # Read-only compatibility for older owner-parked cards.
    for result in _rows(conn, 'MATCH(n:WorkItem) RETURN n.payload AS payload'):
        row = json.loads(result['payload'])
        if row['id'] not in by_id and row.get('status') in {'paused', 'archived'}:
            if row.get('last_editor', row.get('source')) == 'user':
                by_id[row['id']] = dict(work_item_id=row['id'], status=row['status'],
                    held_at=row.get('updated_at', ''), title=row.get('title', '')[:120],
                    **{k: sorted(v) for k, v in _refs(row).items()})
    return [r for r in by_id.values() if not r.get('released_at')]


def hold_work(conn, row, *, reason='user_status'):
    """Owner actions preserve identities across subsequent metadata edits."""
    from .memory import _now, _rows
    references = _refs(row)
    for result in _rows(conn, "MATCH(n:HarnessRevision {owner_id:$id,kind:'WorkItem'}) RETURN n.payload AS payload",
                        {'id': row['id']}):
        for key, values in _refs(json.loads(result['payload'])).items():
            references[key].update(values)
    previous = _read(conn, 'work_' + row['id'])
    for key in references:
        references[key].update(previous.get(key, []))
    hold = dict(id='work_' + row['id'], work_item_id=row['id'],
        status=row['status'] if row['status'] in {'paused', 'archived'} else 'archived',
        held_at=_now(), title=row.get('title', '')[:120], reason=reason,
        **{k: sorted(v) for k, v in references.items()})
    _write(conn, hold)
    return hold


def release_work(conn, row):
    """An explicit owner reopen releases this work and its project-level hold."""
    from .memory import _now
    projects = _refs(row)['project_ids']
    for hold in _all_holds(conn):
        if hold['work_item_id'] == row['id'] or projects.intersection(hold['project_ids']):
            hold.update(id='work_' + hold['work_item_id'], released_at=_now())
            _write(conn, hold)


def bind_source_message(conn, row, message_id):
    """Host-only binding to an actual user Message, never a prompt sequence number."""
    from .memory import _rows
    messages = _rows(conn, "MATCH(m:Message {id:$id,role:'user'}) RETURN m.id AS id", {'id': message_id})
    if not messages:
        raise ValueError('Work provenance must reference an existing user message.')
    provenance = dict(row.get('work_provenance') or {})
    provenance['source_message_ids'] = sorted(set(provenance.get('source_message_ids', [])) | {message_id})
    row['work_provenance'] = provenance


def bind_accepted_request(conn, row, activity_id):
    """Carry only the handoff actually accepted by the recorded goal assessment."""
    from .harness_store import _load
    from .memory import _rows
    from .task_handoff import validate_task_handoff
    activity = _load(conn, 'Activity', activity_id) if activity_id else None
    context = (activity or {}).get('context') or {}
    accepted = context.get('accepted_project_handoff') or {}
    assessment = context.get('goal_assessment') or {}
    if (not accepted.get('activity_id') or assessment.get('choice') not in {'choose', 'revise'}
            or assessment.get('accepted_project_handoff_id') != accepted.get('acceptance_id')):
        return
    handoff = _load(conn, 'Activity', accepted['activity_id'])
    if not handoff or (handoff.get('context') or {}).get('phase') != 'task_handoff':
        return
    saved = validate_task_handoff(handoff.get('result'))
    projects = {p['project'] for p in saved['evidence'].get('design_requests', [])
                if isinstance(p.get('project'), str) and p.get('project')}
    provenance = dict(row.get('work_provenance') or {})
    provenance['project_ids'] = sorted(set(provenance.get('project_ids', [])) | projects)
    provenance['handoff_activity_ids'] = sorted(set(provenance.get('handoff_activity_ids', [])) | {handoff['id']})
    if saved['evidence'].get('coding_projects'):
        # Carry the actual requirements pointer even when the authored goal
        # uses a workspace path instead of repeating an opaque Activity ID.
        provenance['coding_handoff_id'] = handoff['id']
    row['work_provenance'] = provenance
    if not row.get('project_id') and len(projects) == 1:
        row['project_id'] = next(iter(projects))
    original = saved['original_request']
    if original.get('session_id') and original.get('text'):
        matches = _rows(conn, "MATCH(m:Message {session_id:$session,role:'user',content:$text}) "
                        "WHERE m.created_at <= $created RETURN m.id AS id ORDER BY m.created_at DESC LIMIT 1",
                        {'session': original['session_id'], 'text': original['text'], 'created': handoff['created_at']})
        if matches:
            bind_source_message(conn, row, matches[0]['id'])


def _snapshot(conn, *, limit=None):
    rows = sorted(_all_holds(conn), key=lambda r: r.get('held_at', ''), reverse=True)
    return {'reset_at': _read(conn, 'reset').get('reset_at', ''),
            'restricted_work': rows if limit is None else rows[:limit],
            'restricted_count': len(rows),
            'policy': 'User parked, archived or cleared work requires an explicit user reopen or fresh request. '
                      'Past requests are history, never fresh authorization. New independent agent goals remain allowed.'}


def eligibility_context(memory, *, limit=12):
    if not hasattr(memory, '_operation'):
        return {'reset_at': '', 'restricted_work': [], 'restricted_count': 0}
    if getattr(memory, '_graph', None) is None and not memory.path.exists() and not memory._closed:
        return {'reset_at': '', 'restricted_work': [], 'restricted_count': 0}
    with memory._operation() as conn:
        return _snapshot(conn, limit=limit)


def _before(stamp, cutoff):
    if not cutoff:
        return False
    if not stamp:
        return True
    try:
        return datetime.fromisoformat(stamp.replace('Z', '+00:00')) <= datetime.fromisoformat(cutoff.replace('Z', '+00:00'))
    except (TypeError, ValueError):
        return True


def filter_goal_request_records(memory, records, *, eligibility=None):
    """Filter goal candidates, never delete or alter their underlying history."""
    if eligibility is None or eligibility.get('restricted_count', 0) > len(eligibility.get('restricted_work', [])):
        if not hasattr(memory, '_operation'):
            return list(records)
        with memory._operation() as conn:
            eligibility = _snapshot(conn)
    held = {mid for row in eligibility.get('restricted_work', []) for mid in row.get('source_message_ids', [])}
    result = []
    for row in records:
        is_request = row.get('role') in {'user', 'assistant'} or row.get('kind') == 'message'
        stamp = row.get('created_at', row.get('timestamp', ''))
        if row.get('id') in held or is_request and _before(stamp, eligibility.get('reset_at', '')):
            continue
        result.append(row)
    return result


def assert_goal_eligible(goal, eligibility, *, source_refs=()):
    """Validate observed IDs, never guesses from project names or prose."""
    refs = set(source_refs)
    if isinstance(goal, dict):
        refs.update(goal.get(k) for k in ('work_item_id', 'project_id', 'agenda_id', 'harness_work_item_id', 'harness_agenda_id') if goal.get(k))
    for row in eligibility.get('restricted_work', []):
        identities = {row['work_item_id'], *row.get('project_ids', []), *row.get('agenda_ids', []), *row.get('source_message_ids', [])}
        mentioned = isinstance(goal, str) and any(re.search(r'(?<![\w-])' + re.escape(ident) + r'(?![\w-])', goal) for ident in identities)
        if refs.intersection(identities) or mentioned:
            raise ValueError('This work is parked or archived by the user; an explicit user reopen or fresh request is required.')


def assert_activity_eligible(activity, eligibility, *, source_refs=()):
    """Pure check for already prepared host activity metadata."""
    refs = set(source_refs)
    if activity:
        if _before(activity.get('created_at', ''), eligibility.get('reset_at', '')):
            raise ValueError('This pending work predates the user reset; start from a fresh request or a new goal.')
        refs.update(activity.get(k) for k in ('harness_work_item_id', 'harness_agenda_id', 'project_id') if activity.get(k))
        params = (activity.get('plan') or {}).get('parameters') or {}
        refs.update(params.get(k) for k in ('work_item_id', 'project_id', 'project') if isinstance(params.get(k), str) and params[k])
        refs.update((activity.get('work_provenance') or {}).get('source_message_ids', []))
        context = activity.get('context') or {}
        if context.get('working_agenda_id'):
            refs.add(context['working_agenda_id'])
        result = activity.get('result') or {}
        if isinstance(result, dict):
            refs.update(result.get(k) for k in ('project_id', 'project') if isinstance(result.get(k), str) and result[k])
        agenda = context.get('agenda') or {}
        if isinstance(agenda, dict) and agenda.get('id'):
            refs.add(agenda['id'])
    assert_goal_eligible({}, eligibility, source_refs=refs)


def assert_work_eligible(memory, *, work_item_id='', project_id='', activity=None, source_refs=(), conn=None):
    if not hasattr(memory, '_operation'):
        return
    if conn is None:
        with memory._operation() as connection:
            return assert_work_eligible(memory, work_item_id=work_item_id, project_id=project_id,
                                        activity=activity, source_refs=source_refs, conn=connection)
    refs = set(source_refs) | set(filter(None, (work_item_id, project_id)))
    from .harness_store import _load
    task_ids = set(filter(None, (work_item_id, (activity or {}).get('harness_work_item_id'))))
    for task_id in task_ids:
        task = _load(conn, 'WorkItem', task_id)
        if task:
            for values in _refs(task).values():
                refs.update(values)
    assert_activity_eligible(activity, _snapshot(conn), source_refs=refs)


def record_work_reset(memory, *, conn=None, reason='user_reset', retain_tasks=True):
    """Retain cards and revisions while removing authority from earlier requests."""
    if conn is None:
        with memory._operation(write=True) as connection:
            return record_work_reset(memory, conn=connection, reason=reason, retain_tasks=retain_tasks)
    from .memory import _now, _rows
    from .harness_store import _save, _revision
    stamp = _now()
    _write(conn, {'id': 'reset', 'reset_at': stamp, 'reason': reason})
    for result in _rows(conn, 'MATCH(n:WorkItem) RETURN n.payload AS payload'):
        row = json.loads(result['payload'])
        if retain_tasks and row.get('status') not in {'completed', 'archived'}:
            row.update(status='paused' if reason == 'user_agenda_reset' else 'archived',
                       revision=row['revision'] + 1, updated_at=stamp,
                       source='user', last_editor='user')
            _save(conn, 'WorkItem', row)
            _revision(conn, 'WorkItem', row)
        hold_work(conn, row, reason=reason)
    return stamp
