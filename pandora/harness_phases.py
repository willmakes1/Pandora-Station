"""Explicit task handoffs with small durable receipts; never an agenda router."""
from contextlib import contextmanager
from copy import deepcopy


def workflow_phase_schema():
    """Reusable advisory phase definition, carried with the saved graph."""
    return {'type': 'object', 'required': ['id'], 'additionalProperties': False,
            'properties': {'id': {'type': 'string', 'pattern': '^[A-Za-z0-9_-]{1,96}$'},
                           'title': {'type': 'string'}, 'guidance': {'type': 'string'},
                           'completion_criteria': {'type': 'array', 'items': {'type': 'string'}}}}


def phase_fields_schema():
    """Shared tool/UI contract. Notes are authored context, not verification."""
    text = {'type': 'string'}
    texts = {'type': 'array', 'items': text}
    ident = {'type': 'string', 'pattern': '^[A-Za-z0-9_-]{1,96}$'}
    return {'type': 'object', 'additionalProperties': False,
            'required': ['phase_id', 'goal', 'completion_criteria', 'summary', 'next_step',
                         'workflow_id', 'workflow_revision'],
            'properties': {'phase_id': ident, 'goal': {'type': 'string', 'minLength': 1},
                'completion_criteria': texts, 'summary': text, 'reference_ids': texts,
                'unresolved_questions': texts, 'next_step': text, 'workflow_id': ident,
                'workflow_revision': {'type': 'integer', 'minimum': 1}}}


def _folder(memory, task_id):
    from .harness_store import identifier
    from .owner_facts import catalog_root
    from .workspace_sequences import _safe
    return _safe(catalog_root(memory) / 'harness_runs' / '_phases' / identifier(task_id))


@contextmanager
def task_session_lock(memory, task_id):
    from .workspace_sequences import _exclusive
    folder = _folder(memory, task_id)
    folder.mkdir(parents=True, exist_ok=True)
    with _exclusive(folder, getattr(memory, '_checkpoint_storage', None)):
        yield


def read_phase(memory, task_id):
    from .workspace_sequences import _read, _safe
    path = _safe(_folder(memory, task_id) / 'state.json')
    if not path.exists():
        return None
    row = _read(path)
    if (row.get('task_id') != task_id or row.get('schema_version') != 1
            or type(row.get('revision')) is not int or row['revision'] < 1):
        raise ValueError('Task phase journal identity/version mismatch.')
    return row


def _write_phase(memory, row):
    from .workspace_sequences import _write, _read, _safe
    from .memory import _now
    row = deepcopy(row)
    row['updated_at'] = _now()
    folder = _folder(memory, row['task_id'])
    storage = getattr(memory, '_checkpoint_storage', None)
    # Archive only committed state. A crash before the atomic state replacement
    # must not leave an apparently committed newer handoff or overwrite history.
    previous = read_phase(memory, row['task_id'])
    if row['revision'] != (previous or {}).get('revision', 0) + 1:
        raise ValueError('This task phase changed; refresh before writing.')
    if previous:
        archive = _safe(folder / 'revisions' / f"{previous['revision']}.json")
        if archive.exists():
            if _read(archive) != previous:
                raise ValueError('The task phase history disagrees with its current revision.')
        else:
            _write(archive, previous, storage)
    _write(folder / 'state.json', row, storage)
    return row


def save_handoff(memory, request, *, source):
    """CAS notes and workflow selection without dispatch or agenda changes."""
    if source not in {'user', 'agent'}:
        raise ValueError('Unknown task phase author.')
    task_id = request['task_id']
    with task_session_lock(memory, task_id):
        tasks = memory.harness_records('tasks', ident=task_id)
        if not tasks:
            raise ValueError('The selected task does not exist.')
        from .harness_store import assert_editable
        assert_editable(tasks[0], source)
        if tasks[0]['status'] in {'completed', 'archived'}:
            raise ValueError('Reopen the saved task before changing its phase.')
        from .work_eligibility import assert_work_eligible
        assert_work_eligible(memory, work_item_id=task_id, project_id=tasks[0].get('project_id', ''))
        prior = read_phase(memory, task_id)
        if request['expected_revision'] != (prior or {}).get('revision', 0):
            raise ValueError('This task phase changed; refresh before handing off.')
        fields = deepcopy(request['fields'])
        definition = memory.harness_workflow_version(fields['workflow_id'], fields['workflow_revision'])
        if not definition:
            raise ValueError('The selected workflow revision does not exist.')
        current = memory.harness_records('workflows', ident=fields['workflow_id'])
        if (not current or current[0].get('lifecycle', 'active') != 'active'
                or definition.get('lifecycle', 'active') != 'active'):
            raise ValueError('Select an active workflow revision for the next phase.')
        predecessor = (prior or {}).get('active_run_id', '')
        if not prior:
            runs = [r for r in memory.harness_all_records('runs') if r.get('task_id') == task_id]
            unsafe = [r for r in runs if r.get('phase') == 'inflight' or r.get('status') in {'running', 'ready', 'paused', 'failed', 'uncertain'}]
            if unsafe:
                raise ValueError('Inspect the existing task runs before handing off; use a safe checkpoint or completed run.')
            if runs:
                predecessor = max(runs, key=lambda r: (r.get('updated_at', ''), r['id']))['id']
        receipt = None
        if predecessor or request.get('from_run_id'):
            if request.get('from_run_id') != predecessor or 'from_run_revision' not in request:
                raise ValueError('Handoff needs the current source run ID and revision.')
            found = memory.harness_records('runs', ident=predecessor)
            if (not found or found[0]['revision'] != request['from_run_revision']
                    or found[0].get('task_id') != task_id):
                raise ValueError('The source run changed or belongs to a different task.')
            run = found[0]
            if run['status'] not in {'checkpoint', 'completed'} or run['phase'] != 'ready':
                raise ValueError('Handoff requires a safe checkpoint or completed source run.')
            receipt = {'run_id': run['id'], 'run_revision': run['revision'],
                       'workflow_id': run['workflow_id'], 'workflow_revision': run['workflow_revision'],
                       'status': run['status'], 'step': run['step']}
        elif 'from_run_revision' in request:
            raise ValueError('from_run_revision requires the current source run ID.')
        row = fields | {'schema_version': 1, 'task_id': task_id,
            'revision': request['expected_revision'] + 1, 'source': source,
            'reference_ids': fields.get('reference_ids', []),
            'unresolved_questions': fields.get('unresolved_questions', []),
            'previous_phase_revision': (prior or {}).get('revision', 0),
            'from_run': receipt, 'active_run_id': '',
            'meaning': 'Authored task context and workflow selection; not execution or completion evidence.'}
        return _write_phase(memory, row)


def register_run(memory, phase, run_id):
    """Caller holds the task lock; reservation is durable before any effect."""
    if phase.get('active_run_id'):
        if phase['active_run_id'] == run_id:
            return phase  # Interrupted reservation before a run/effect was saved.
        raise ValueError('This task phase already has a run; continue it or explicitly hand off at a safe checkpoint.')
    return _write_phase(memory, phase | {'revision': phase['revision'] + 1,
                                       'active_run_id': run_id})


def check_run_phase(memory, state):
    tasks = memory.harness_records('tasks', ident=state['task_id'])
    if not tasks:
        raise ValueError('The selected task does not exist.')
    from .work_eligibility import assert_work_eligible
    assert_work_eligible(memory, work_item_id=state['task_id'], project_id=tasks[0].get('project_id', ''))
    if tasks[0]['status'] in {'completed', 'archived'}:
        raise ValueError('Reopen the saved task before continuing its workflow.')
    phase = read_phase(memory, state['task_id'])
    if phase and (phase.get('active_run_id') != state['id'] or state.get('task_phase_revision') != phase['revision']):
        raise ValueError('This task was handed off; its previous run cannot continue or replay.')
    return phase
