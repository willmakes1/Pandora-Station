"""Graph workflows over existing sandbox operations; no new execution authority."""
from copy import deepcopy
import json
import re
import uuid

from .harness_store import validate_workflow


def harness_request_schema():
    """Exact shared request contract for discovery and deterministic checking."""
    from .harness_store import STATUSES
    ident = {'type': 'string', 'pattern': '^[A-Za-z0-9_-]{1,96}$'}
    revision = {'type': 'integer', 'minimum': 0}
    task_fields = {key: {'type': 'string'} for key in
                   ('title', 'goal', 'project_id', 'workflow_id', 'agenda_id', 'completion_note')}
    task_fields.update(id=ident, status={'enum': list(STATUSES)}, priority={'type': 'integer'},
                       dependencies={'type': 'array', 'uniqueItems': True, 'items': ident},
                       activity_ids={'type': 'array', 'uniqueItems': True, 'items': ident},
                       owner_verified={'type': 'boolean'})
    variants = []
    def mode(name, required=(), **properties):
        variants.append({'type': 'object', 'properties': {'mode': {'const': name}, **properties},
                         'required': ['mode', *required], 'additionalProperties': False})
    mode('list', kind={'enum': ['tasks', 'workflows', 'runs']}, id=ident,
         offset={'type': 'integer', 'minimum': 0}, limit={'type': 'integer', 'minimum': 1, 'maximum': 500})
    mode('save_task', ('fields', 'expected_revision'), expected_revision=revision,
         fields={'type': 'object', 'properties': task_fields, 'additionalProperties': False})
    mode('save_workflow', ('fields', 'expected_revision'), expected_revision=revision,
         fields={'type': 'object', 'required': ['title', 'graph'], 'additionalProperties': False,
                 'properties': {'id': ident, 'title': {'type': 'string', 'minLength': 1},
                     'description': {'type': 'string'}, 'graph': {'type': 'object', 'required': ['nodes', 'edges'],
                         'properties': {'start': ident, 'nodes': {'type': 'array', 'minItems': 1, 'items': {'type': 'object'}},
                                        'edges': {'type': 'array', 'items': {'type': 'object'}}}}}})
    mode('focus_task', ('id', 'expected_revision'), id=ident, expected_revision=revision)
    mode('run', ('id', 'revision'), id=ident, revision=revision, task_id=ident)
    mode('continue', ('id', 'revision'), id=ident, revision=revision)
    return {'oneOf': variants}


def validate_request(request):
    if not isinstance(request, dict):
        raise ValueError('Harness payload must be a JSON object.')
    fields = {
        'list': ({'mode'}, {'kind', 'id', 'offset', 'limit'}),
        'save_task': ({'mode', 'fields', 'expected_revision'}, set()),
        'save_workflow': ({'mode', 'fields', 'expected_revision'}, set()),
        'focus_task': ({'mode', 'id', 'expected_revision'}, set()),
        'run': ({'mode', 'id', 'revision'}, {'task_id'}),
        'continue': ({'mode', 'id', 'revision'}, set()),
    }
    mode = request.get('mode')
    if mode not in fields:
        raise ValueError('Harness mode: list, save_task, save_workflow, focus_task, run or continue.')
    required, optional = fields[mode]
    if not required <= set(request) <= required | optional:
        raise ValueError(f'{mode}: required fields {sorted(required)}, optional fields {sorted(optional)}.')
    from jsonschema import Draft202012Validator
    selected = next(v for v in harness_request_schema()['oneOf'] if v['properties']['mode']['const'] == mode)
    errors = list(Draft202012Validator(selected).iter_errors(request))
    if errors:
        error = errors[0]
        pointer = ''.join('/' + str(v).replace('~', '~0').replace('/', '~1') for v in error.path)
        raise ValueError(f'Harness {pointer or "/"}: {error.message}')
    for name in ('revision', 'expected_revision'):
        if name in request and (type(request[name]) is not int or request[name] < 0):
            raise ValueError(f'{name} must be a nonnegative integer.')
    for name in ('id', 'task_id'):
        if name in request:
            from .harness_store import identifier
            identifier(request[name])
    if mode in {'save_task', 'save_workflow'} and not isinstance(request['fields'], dict):
        raise ValueError('Saved fields must be an object.')
    if mode == 'save_workflow':
        validate_workflow(request['fields'].get('graph'))
    return request


def _pointer(value, path):
    if not path:
        return True, value
    try:
        for part in path[1:].split('/'):
            part = part.replace('~1', '/').replace('~0', '~')
            if isinstance(value, list):
                if not re.fullmatch(r'0|[1-9][0-9]*', part):
                    return False, None
                value = value[int(part)]
            else:
                value = value[part]
        return True, value
    except (KeyError, TypeError, IndexError, ValueError):
        return False, None


def _branch(node, receipts):
    condition = node['condition']
    if condition['source'] not in receipts:
        raise ValueError('The branch source has not executed on this path; no result was guessed.')
    exists, value = _pointer(receipts[condition['source']], condition.get('pointer', ''))
    op = condition['operator']
    if op == 'exists':
        result = exists
    elif not exists:
        raise ValueError('The branch pointer is absent; use an exists branch or inspect the actual receipt.')
    elif op == 'truthy':
        result = bool(value)
    else:
        result = (value == condition.get('value')) == (op == 'equals')
    return 'true' if result else 'false'


def run_workflow(memory, request, *, dispatch, cancel, invocation_id):
    """Serialize actual execution; tiny fsynced journals survive RAM graph loss."""
    from .owner_facts import catalog_root
    from .workspace_sequences import _safe, _exclusive, _read
    if request['mode'] == 'run' and not invocation_id:
        raise ValueError('Execution needs a stable host invocation identity.')
    ident = (uuid.uuid5(uuid.NAMESPACE_URL, 'pandora:harness:' + invocation_id).hex
             if request['mode'] == 'run' else request['id'])
    folder = _safe(catalog_root(memory) / 'harness_runs' / ident)
    folder.mkdir(parents=True, exist_ok=True)
    storage = getattr(memory, '_checkpoint_storage', None)
    with _exclusive(folder, storage):
        journal = _safe(folder / 'state.json')
        if journal.exists():
            prior = _read(journal)
            if prior.get('id') != ident:
                raise ValueError('Workflow journal identity mismatch.')
            memory.harness_restore_run(prior)
            if request['mode'] == 'run':
                if (prior['workflow_id'] != request['id'] or prior['workflow_revision'] != request['revision']
                        or prior.get('task_id', '') != request.get('task_id', '')):
                    raise ValueError('This invocation already started different work; inspect its saved run.')
                return dict(prior, deduplicated=True)
        return _run_workflow(memory, request, dispatch=dispatch, cancel=cancel,
                             invocation_id=invocation_id, journal=journal, storage=storage)


def _run_workflow(memory, request, *, dispatch, cancel, invocation_id, journal, storage):
    """Pin a graph revision and journal every effect before ordinary dispatch.

    A crash with an in-flight effect requires inspection; continuing cannot
    execute that node twice. Checkpoints yield to the caller, never add delays.
    """
    if request['mode'] == 'run':
        found = memory.harness_records('workflows', ident=request['id'])
        if not found or found[0]['revision'] != request['revision']:
            raise ValueError('Workflow revision changed; refresh before running.')
        ident = uuid.uuid5(uuid.NAMESPACE_URL, 'pandora:harness:' + invocation_id).hex
        previous = memory.harness_records('runs', ident=ident)
        if previous:
            return dict(previous[0], deduplicated=True)
        definition = found[0]
        graph = validate_workflow(definition['graph'])
        if request.get('task_id'):
            tasks = memory.harness_records('tasks', ident=request['task_id'])
            if not tasks or tasks[0]['status'] != 'in_progress' or tasks[0].get('agenda_id') != memory.current_agenda().get('id'):
                raise ValueError('Focus the selected task before running its workflow.')
        state = memory.harness_run_write({'id': ident, 'title': definition['title'],
            'workflow_id': definition['id'], 'workflow_revision': definition['revision'], 'graph': graph,
            'status': 'ready', 'phase': 'ready', 'cursor': graph['start'], 'step': 0,
            'receipts': {}, 'history': [], 'task_id': request.get('task_id', ''),
            'verification': 'Execution receipts only; the completed design/task still needs verification.'})
    else:
        found = memory.harness_records('runs', ident=request['id'])
        if not found or found[0]['revision'] != request['revision']:
            raise ValueError('Workflow run changed; refresh before continuing.')
        state = found[0]
        if state['phase'] == 'inflight' or state['status'] in {'failed', 'uncertain'}:
            raise ValueError('Inspect the failed/uncertain effect before creating a revised run; nothing was replayed.')
        if state['status'] == 'completed':
            return state
        graph = validate_workflow(state['graph'])
    index = {node['id']: node for node in graph['nodes']}
    edges = {(e['source'], e.get('port', 'next')): e['target'] for e in graph['edges']}
    def commit(**updates):
        nonlocal state
        from .memory import _now
        from .workspace_sequences import _write
        # Write ahead before effects; never snapshot the entire Kuzu graph per node.
        intended = state | updates | {'revision': state['revision'] + 1, 'updated_at': _now()}
        _write(journal, intended, storage)
        state = memory.harness_restore_run(intended)
    while state['cursor']:
        if cancel.is_set():
            commit(status='paused', phase='ready')
            return state
        node = index[state['cursor']]
        next_node = edges.get((node['id'], 'next'), '')
        if node['kind'] == 'checkpoint':
            commit(cursor=next_node, status='checkpoint' if next_node else 'completed', phase='ready')
            return state
        try:
            if node['kind'] == 'branch':
                port = _branch(node, state['receipts'])
                commit(cursor=edges[node['id'], port], status='running', phase='ready',
                       history=state['history'] + [{'node': node['id'], 'branch': port, 'step': state['step']}])
                continue
            commit(status='running', phase='inflight')
            child = uuid.uuid5(uuid.NAMESPACE_URL, f"pandora:harness:{state['id']}:{state['step']}:{node['id']}").hex
            receipt = dispatch(deepcopy(node['parameters']), child)
            receipt = json.loads(json.dumps(receipt, ensure_ascii=False, allow_nan=False))
            from .workspace_sequences import _failure
            failed = bool(_failure(receipt))
            if state.get('task_id') and isinstance(receipt, dict) and receipt.get('activity_id'):
                memory.harness_bind_activity(state['task_id'], receipt['activity_id'])
            commit(cursor=next_node, step=state['step'] + 1, phase='ready',
                   status='failed' if failed else 'running',
                   receipts=state['receipts'] | {node['id']: receipt},
                   history=state['history'] + [{'node': node['id'], 'step': state['step'], 'activity_id': child, 'ok': not failed}])
            if failed:
                return state
        except Exception as exc:
            commit(status='uncertain' if state['phase'] == 'inflight' else 'failed', error=str(exc))
            raise
    commit(status='completed', phase='ready')
    return state


def execute_harness(memory, request, *, dispatch=None, cancel=None, invocation_id='', source='agent', activity_id=None):
    request = validate_request(request)
    mode = request['mode']
    if mode == 'list':
        return {'records': memory.harness_records(request.get('kind', 'tasks'), ident=request.get('id', ''),
            offset=request.get('offset', 0), limit=request.get('limit', 20)),
            'meaning': 'Saved task/workflow/run data. Saving never executes. Run requires a pinned workflow revision.'}
    if mode == 'save_task':
        return memory.save_work_item(request['fields'], expected_revision=request['expected_revision'], source=source)
    if mode == 'save_workflow':
        return memory.save_harness_workflow(request['fields'], expected_revision=request['expected_revision'], source=source)
    if mode == 'focus_task':
        rows = memory.harness_records(ident=request['id'])
        if not rows or rows[0]['revision'] != request['expected_revision']:
            raise ValueError('Task changed; refresh before selecting it.')
        row = rows[0]
        current = memory.current_agenda()
        memory.update_agenda(row.get('goal') or row['title'], expected_agenda_id=current.get('id', ''),
            source='reflection' if source == 'agent' else 'user', activity_id=(activity_id or invocation_id) if source == 'agent' else None,
            work_item_id=row['id'], work_item_revision=row['revision'])
        if row.get('agenda_id'):
            from .project_verification import carry_agenda_revision
            carry_agenda_revision(memory, row['agenda_id'])
        return memory.harness_records('tasks', ident=row['id'])[0]
    if dispatch is None or cancel is None:
        raise ValueError('Execution needs the ordinary authorized sandbox dispatcher.')
    return run_workflow(memory, request, dispatch=dispatch, cancel=cancel, invocation_id=invocation_id)
