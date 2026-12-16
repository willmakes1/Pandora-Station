"""Persist explicit build requests before inference, without planning their work.

Call only for a newly submitted, ordinary user instruction. Private-file and
queued steering inputs remain the caller's responsibility. No model, settings,
runtime, milestones or generated design are involved here.
"""
import hashlib
import json

from .workspace_progress import requested_artifact_build


def _request_id(session_id, prompt_id):
    if (not isinstance(session_id, str) or not session_id.strip() or len(session_id) > 256
            or type(prompt_id) not in (str, int) or not str(prompt_id).strip()
            or len(str(prompt_id)) > 256 or type(prompt_id) is int and prompt_id < 0):
        raise ValueError('A submitted request needs stable session and prompt identifiers.')
    identity = json.dumps([session_id, str(prompt_id)], ensure_ascii=False, separators=(',', ':'))
    return 'request_' + hashlib.sha256(identity.encode('utf-8')).hexdigest()[:32]


def _task(memory, ident):
    rows = memory.harness_records('tasks', ident=ident, include_phase=False)
    return rows[0] if rows else None


def _receipt(status, row=None, agenda=None, *, error=None):
    result = {'status': status, 'focused': False}
    if row:
        result.update(work_item_id=row['id'], task_status=row['status'])
        if (agenda and agenda.get('text', '').strip() and row.get('agenda_id') == agenda['id']
                and row['status'] == 'in_progress'):
            result.update(focused=True, agenda_id=agenda['id'])
    if error:
        result['error'] = error
    return result


def _existing(memory, row, request, agenda):
    # Later edits may refine the live goal. Compare the original saved request,
    # and never reopen or refocus a card merely because its prompt is replayed.
    from .harness_store import _load
    with memory._operation() as conn:
        first = _load(conn, 'HarnessRevision', f"WorkItem:{row['id']}:1")
    if not first or first.get('created_by') != 'user' or first.get('goal') != request:
        return _receipt('deferred', error='request_identity_conflict')
    return _receipt('existing', row, agenda)


def find_build_request(memory, request, *, session_id, prompt_id):
    """Read an original intake for continuation; never recreate missing work.

    IDs come from the validated historical request, not the new resume turn.
    Legacy checkpoints without those IDs have no matching intake to discover.
    The caller must separately check the checkpoint's work/reset eligibility.
    """
    if not session_id or prompt_id is None or prompt_id == '':
        return _receipt('not_found')
    try:
        ident = _request_id(session_id, prompt_id)
        row = _task(memory, ident)
        return _existing(memory, row, request, memory.current_agenda()) if row else _receipt('not_found')
    except (ValueError, TypeError, UnicodeError):
        return _receipt('deferred', error='invalid_request')
    except (RuntimeError, OSError):
        return _receipt('deferred', error='memory_unavailable')


def record_build_request(memory, request, *, session_id, prompt_id, source_message_id=None):
    """Save the exact explicit goal, focus only an empty unchanged agenda.

    The task ID is stable across retries. Task creation and agenda focus use
    existing separate CAS operations: if another agenda wins between them, the
    one saved request stays queued, and this helper reports deferred. It never
    retries a focus, reactivates a held task, or replaces another agenda.

    source_message_id is optional and must identify the exact user Message in
    this session. A prompt sequence ID is never treated as a Message ID.
    Results contain compact status/identity only, not the request's contents.
    """
    if not requested_artifact_build(request):
        return _receipt('not_applicable')
    try:
        ident = _request_id(session_id, prompt_id)
        from .agenda_limits import validate_agenda_text
        validate_agenda_text(request)
    except (ValueError, TypeError, UnicodeError):
        return _receipt('deferred', error='invalid_request')
    row = None
    try:
        agenda = memory.current_agenda()
        existing = _task(memory, ident)
        if existing:
            return _existing(memory, existing, request, agenda)
        if agenda.get('text', '').strip():
            return _receipt('deferred', error='agenda_occupied')
        if source_message_id is not None:
            from .memory import _rows
            from .work_eligibility import filter_goal_request_records
            if not isinstance(source_message_id, str) or not source_message_id:
                return _receipt('deferred', error='invalid_source_message')
            with memory._operation() as conn:
                messages = _rows(conn, "MATCH(m:Message {id:$id,session_id:$session,role:'user',content:$text}) "
                    "RETURN m.id AS id,m.role AS role,m.created_at AS created_at",
                    {'id': source_message_id, 'session': session_id, 'text': request})
            if not messages:
                return _receipt('deferred', error='invalid_source_message')
            if not filter_goal_request_records(memory, messages):
                return _receipt('deferred', error='source_request_held')
        try:
            row = memory.save_work_item({'id': ident, 'title': request.strip().splitlines()[0][:120],
                'goal': request, 'status': 'queued'}, expected_revision=0, source='user',
                source_message_id=source_message_id)
        except ValueError:
            # Another intake of this same host request may have just won its
            # create CAS. Return its identity without another write or focus.
            existing = _task(memory, ident)
            if existing:
                return _existing(memory, existing, request, memory.current_agenda())
            return _receipt('deferred', error='task_not_saved')
        try:
            focused = memory.update_agenda(request, source='user', expected_agenda_id=agenda['id'],
                work_item_id=row['id'], work_item_revision=row['revision'])
        except ValueError:
            return _receipt('deferred', _task(memory, ident) or row, memory.current_agenda(), error='focus_changed')
        return _receipt('accepted', _task(memory, ident) or row, focused)
    except (ValueError, RuntimeError, OSError):
        # Do not turn a failed intake into authority to replace work. A caller
        # can show this compact failure and keep its ordinary conversation path.
        return _receipt('deferred', row, error='memory_unavailable')
