"""Host-owned research identity across turns; never inferred topic matching."""
from copy import deepcopy
from datetime import datetime, timedelta, timezone
import hashlib
import json
import threading

from .owned_trash import _clean
from .owner_facts import catalog_root

_LOCK = threading.RLock()
_SUMMARIES = {}


def _summary_now():
    return datetime.now(timezone.utc)


def links_path(memory):
    return _clean(catalog_root(memory) / 'research_workspace_links.json', directory=False)


def read_research_links(memory):
    path = links_path(memory)
    if not path.exists():
        return {'version': 1, 'bindings': []}
    if path.stat().st_size > 4 * 1024**2:
        raise ValueError('Research workspace links require maintenance.')
    value = json.loads(path.read_text('utf8'))
    if (not isinstance(value, dict) or value.get('version') != 1
            or not isinstance(value.get('bindings'), list)):
        raise ValueError('Invalid research workspace links.')
    from .research_workspace import _id
    for row in value['bindings']:
        _id(row.get('task_id'))
        if (not isinstance(row.get('scope_keys'), list) or not row['scope_keys']
                or any(not isinstance(key, str) or not key.startswith(('work:', 'turn:'))
                       or len(key) > 180 for key in row['scope_keys'])):
            raise ValueError('Invalid research workspace scope.')
    return value


def _save_links(memory, value, *, check=None, budget=None):
    from .research_workspace import _atomic_bytes, _json
    path = links_path(memory)
    data = _json(value).encode('utf8')
    before = path.stat().st_size if path.exists() else 0
    reservation = budget.reserve(len(data)) if budget else None
    written = False
    try:
        if check:
            check()
        _atomic_bytes(path, data)
        written = True
    finally:
        if reservation is not None:
            budget.commit(reservation, max(0, len(data) - before) if written else 0)


def remove_research_links(memory, task_ids):
    """Explicit owner cleanup; not an agent tool."""
    with _LOCK:
        state = read_research_links(memory)
        keep = [row for row in state['bindings'] if row['task_id'] not in set(task_ids)]
        if len(keep) != len(state['bindings']):
            _save_links(memory, dict(state, bindings=keep))


def _turn_key(context):
    session, prompt = context.get('session_id'), context.get('prompt_id')
    if session and prompt is not None:
        return 'turn:' + hashlib.sha256(json.dumps([session, prompt]).encode()).hexdigest()[:32]
    return None


def research_scope(memory, *, activity_id='', agenda_id='', foreground=False):
    """Use only host-recorded card and conversation handoff identities."""
    if not callable(getattr(memory, '_operation', None)):
        return []
    from .harness_store import _load
    from .memory import _rows
    with memory._operation() as conn:
        activity = _load(conn, 'Activity', activity_id) if activity_id else None
        context = (activity or {}).get('context') or {}
        if foreground:
            key = _turn_key(context)
            return [key] if key else []
        agenda_id = agenda_id or (activity or {}).get('harness_agenda_id') or context.get('working_agenda_id')
        task_id = (activity or {}).get('harness_work_item_id')
        row = _load(conn, 'WorkItem', task_id) if task_id else None
        if row is None and agenda_id:
            matches = [json.loads(r['payload']) for r in _rows(conn,
                'MATCH(n:WorkItem) RETURN n.payload AS payload')]
            matches = [r for r in matches if r.get('agenda_id') == agenda_id
                       and r.get('status') in {'queued', 'in_progress'}]
            row = matches[0] if len(matches) == 1 else None
        if row is None or row.get('status') not in {'queued', 'in_progress'}:
            return []
        from .work_eligibility import assert_work_eligible
        assert_work_eligible(memory, work_item_id=row['id'], project_id=row.get('project_id', ''), conn=conn)
        keys = ['work:' + row['id']]
        for identifier in (row.get('work_provenance') or {}).get('handoff_activity_ids', []):
            handoff = _load(conn, 'Activity', identifier)
            saved_context = (handoff or {}).get('context') or {}
            if saved_context.get('phase') == 'task_handoff':
                key = _turn_key(saved_context)
                if key:
                    keys.append(key)
        return list(dict.fromkeys(keys))


def _bound(memory, keys, *, links=None):
    from .research_workspace import research_root, _path
    state = read_research_links(memory) if links is None else links
    for key in keys:
        matches = [r for r in state['bindings'] if key in r['scope_keys']]
        if len(matches) > 1:
            raise ValueError('Conflicting research workspace links; review the selected research workspace.')
        if matches and _path(research_root(memory), matches[0]['task_id']).exists():
            return matches[0]['task_id']
    return None


def _bind(memory, keys, task_id, *, check=None, budget=None):
    state = read_research_links(memory)
    rows = []
    for row in state['bindings']:
        remaining = [key for key in row['scope_keys'] if key not in keys]
        if remaining:
            rows.append(dict(row, scope_keys=remaining))
    rows.append({'task_id': task_id, 'scope_keys': list(keys)})
    _save_links(memory, dict(state, bindings=rows), check=check, budget=budget)


def assert_bound_write(memory, keys, task_id):
    """A write must use this work item's workspace even when another ID was recalled."""
    with _LOCK:
        links = read_research_links(memory)
        bound = _bound(memory, keys, links=links)
        if bound and task_id != bound:
            from .decision_context import NoEffectError
            raise NoEffectError('This work item is linked to a different research workspace. '
                                'Read its current revision before writing.', code='wrong_workspace',
                                fields=('task_id',), options=(bound,))
        if not bound and any(row['task_id'] == task_id for row in links['bindings']):
            from .decision_context import NoEffectError
            raise NoEffectError('That workspace belongs to another work item. '
                                'Check the active task before saving.', code='wrong_workspace', fields=('task_id',))


def execute_bound_research(request, *, memory, scope_keys, **kwargs):
    from .research_workspace import execute_research
    from .research_tools import parse_request, research_updates
    if kwargs.get('validate_page') is not None:
        # Pinned reads can recheck a coverage cursor. Keep the same lock order
        # as creation and capture (task binding, then canonical workspace).
        if request.get('mode') not in {'context', 'read'} or not request.get('task_id'):
            raise ValueError('A pinned page must read one saved research workspace.')
        with _LOCK:
            return execute_research(request, memory=memory, **kwargs)
    if request.get('mode') != 'create' or not scope_keys:
        if scope_keys and research_updates('research', request.get('mode')):
            with _LOCK:
                assert_bound_write(memory, scope_keys, request.get('task_id'))
                return execute_research(request, memory=memory, **kwargs)
        return execute_research(request, memory=memory, **kwargs)
    parse_request('research', json.dumps(request, allow_nan=False))
    with _LOCK:
        bound = _bound(memory, scope_keys)
        if bound and not request.get('separate_workspace', False):
            if type(request.get('expected_revision')) is not int or request['expected_revision'] != 0:
                raise ValueError('Creation requires expected_revision=0; updates require the saved workspace revision.')
            result = execute_research({'mode': 'read', 'task_id': bound}, memory=memory, **kwargs)
            result.update(reused=True, requested_task_id=request['task']['id'],
                continuity='Existing workspace for this task; nothing was replaced or created.',
                next_request={'mode': 'read', 'task_id': bound})
        else:
            result = execute_research(request, memory=memory, **kwargs)
        # A successful file write remains a successful receipt if cancellation
        # arrives immediately after it. Finish its tiny continuity commit; do
        # not report the dataset as failed or encourage recreating it.
        try:
            _bind(memory, scope_keys, result['task_id'], budget=kwargs.get('budget'))
        except (OSError, ValueError, RuntimeError) as exc:
            result['continuity_warning'] = 'Research saved, but its task link could not be saved: ' + str(exc)[:200]
            result['next_request'] = {'mode': 'read', 'task_id': result['task_id']}
        return result


def active_research_context(memory, *, agenda_id, history=(), inspection_result=None, verified_state=None):
    """One pointer/count receipt, without raw data or history in every prompt."""
    keys = research_scope(memory, agenda_id=agenda_id)
    if not keys:
        return None
    from .limits_policy import limit_scope, limit_value, working_memory_budget
    with _LOCK, limit_scope(None):
        task_id = _bound(memory, keys)
        if not task_id:
            return None
        if verified_state is not None and verified_state['task']['id'] != task_id:
            raise ValueError('Research binding changed during the saved read.')
        from .research_workspace import _path, _load, _receipt, research_root
        path = _path(research_root(memory), task_id)
        stat = path.stat()
        # The cache includes the display projection. Rebuild on an effective
        # settings change, even when the workspace itself has not changed.
        signature = (stat.st_ino, stat.st_ctime_ns, stat.st_mtime_ns, stat.st_size,
                     working_memory_budget(), limit_value('research_context_chars'))
        cached = _SUMMARIES.get(str(path))
        now = _summary_now()
        if (cached is None or cached[0] != signature or len(cached) < 5
                or verified_state is not None and cached[2]['sha256'] != verified_state['sha256']
                or now < cached[3] or now >= cached[4]):
            state = verified_state if verified_state is not None else _load(path)
            receipt = _receipt(state)
            from .research_progress import stored_research_progress
            from .research_observations import assessment_pins
            # Retain only version pins, not source documents, for cheap coverage
            # checks across an unrelated workspace mutation.
            pins = {'task': {'id': task_id}, 'revision': state['revision'], 'sha256': state['sha256'],
                    'assessment_pins': assessment_pins(state),
                    'records': {kind: {identifier: [{key: versions[-1][key]
                        for key in ('revision', 'sha256')}] for identifier, versions in records.items()}
                        for kind, records in state['records'].items()}}
            progress = stored_research_progress(state, now=now)
            # Source/assessment TTLs also advance without a file write. Rebuild
            # at most once a minute, or exactly at an earlier screen boundary.
            deadline = now + timedelta(seconds=60)
            if progress.get('recheck_at'):
                from .research_workspace import _timestamp
                deadline = min(deadline, _timestamp(progress['recheck_at']))
            cached = (signature, dict({key: receipt[key] for key in ('task_id', 'revision', 'counts')},
                                      workspace_sha256=state['sha256'], progress=progress), pins, now, deadline)
            if len(_SUMMARIES) >= 128:
                _SUMMARIES.clear()
            _SUMMARIES[str(path)] = cached
        context = dict(deepcopy(cached[1]), source='host_task_binding',
            read={'action': 'mini_task', 'parameters': {'operation': 'research',
                  'payload': json.dumps({'mode': 'read', 'task_id': task_id}, separators=(',', ':'))}},
            meaning='Continue this saved workspace. Counts are stored records, not verified findings. '
                    'Use operation=research with payload.mode=read for saved records; operation=read reads sandbox files.')
        from .research_progress import research_inspection_checkpoint, research_activity_progress
        from .read_progress import activity_in_scope
        work_ids = [key[5:] for key in keys if key.startswith('work:')]
        history = [row for row in history if activity_in_scope(row, work_ids, agenda_id)]
        inspections = research_inspection_checkpoint(history, task_id=task_id, revision=context['revision'],
                                                     state=cached[2], inspection_result=inspection_result)
        if inspections:
            context['inspections'] = inspections
        activity_progress = research_activity_progress(history,
            updated_at=context['progress'].get('last_saved_at'), revision=context['revision'], task_id=task_id,
            work_item_ids=work_ids, agenda_id=agenda_id)
        if activity_progress:
            context['activity_progress'] = activity_progress
        return context
