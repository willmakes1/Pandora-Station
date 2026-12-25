"""Graph workflows over existing sandbox operations; no new execution authority."""
from contextlib import nullcontext
import json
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
                       owner_verified={'type': 'boolean'},
                       managed_by={'enum': ['user', 'agent', 'shared'],
                                   'description': 'Only the user can change management of an existing item.'})
    from .project_brief import brief_schema, checks_schema, brief_change_schema, check_change_schema
    task_fields.update(brief=brief_schema(), checks=checks_schema())
    variants = []
    def mode(name, required=(), **properties):
        variants.append({'type': 'object', 'properties': {'mode': {'const': name}, **properties},
                         'required': ['mode', *required], 'additionalProperties': False})
    mode('list', kind={'enum': ['tasks', 'workflows', 'runs', 'templates']}, id=ident,
         offset={'type': 'integer', 'minimum': 0}, limit={'type': 'integer', 'minimum': 1, 'maximum': 500})
    mode('brief', ('id',), id=ident, compact={'type': 'boolean'})
    from .output_plan import step_schema
    step = step_schema()
    mode('discover', ('output',), output={'type': 'string', 'minLength': 1})
    mode('plan', ('id', 'expected_revision', 'steps'), id=ident,
         expected_revision={'type': 'integer', 'minimum': 1}, root=step['properties']['id'],
         steps={'type': 'array', 'minItems': 1, 'items': step})
    mode('history', ('kind', 'id'), kind={'enum': ['tasks', 'workflows']}, id=ident,
         offset={'type': 'integer', 'minimum': 0}, limit={'type': 'integer', 'minimum': 1, 'maximum': 500})
    mode('fork_workflow', ('id', 'revision'), id=ident, revision={'type': 'integer', 'minimum': 1},
         title={'type': 'string', 'minLength': 1})
    mode('restore_revision', ('kind', 'id', 'revision', 'expected_revision'),
         kind={'enum': ['tasks', 'workflows']}, id=ident, revision={'type': 'integer', 'minimum': 1},
         expected_revision={'type': 'integer', 'minimum': 1})
    mode('save_task', ('fields', 'expected_revision'), expected_revision=revision,
         fields={'type': 'object', 'properties': task_fields, 'additionalProperties': False})
    existing = {'id': ident, 'expected_revision': {'type': 'integer', 'minimum': 1}}
    mode('patch_task', ('id', 'expected_revision', 'changes'), **existing, changes=brief_change_schema())
    mode('update_check', ('id', 'expected_revision', 'check'), **existing, check=check_change_schema())
    from .harness_phases import workflow_phase_schema
    from .harness_bindings import binding_schema
    from .workflow_portability import resource_schema
    mode('save_workflow', ('fields', 'expected_revision'), expected_revision=revision,
         fields={'type': 'object', 'anyOf': [{'required': ['id']}, {'required': ['title', 'graph']}],
                 'additionalProperties': False,
                 'properties': {'id': ident, 'title': {'type': 'string', 'minLength': 1},
                     'managed_by': task_fields['managed_by'],
                     'lifecycle': {'enum': ['draft', 'active', 'archived']},
                     'description': {'type': 'string'}, 'graph': {'type': 'object', 'required': ['nodes', 'edges'],
                         'properties': {'start': ident, 'phase': workflow_phase_schema(), 'resources': resource_schema(), 'nodes': {'type': 'array', 'minItems': 1,
                            'items': {'type': 'object', 'properties': {'bindings': {'type': 'object', 'additionalProperties': binding_schema()}}}},
                                        'edges': {'type': 'array', 'items': {'type': 'object'}}}}}})
    mode('focus_task', ('id', 'expected_revision'), id=ident, expected_revision=revision)
    from .harness_phases import phase_fields_schema
    mode('handoff', ('task_id', 'expected_revision', 'fields'), task_id=ident,
         expected_revision=revision, fields=phase_fields_schema(),
         from_run_id=ident, from_run_revision=revision)
    mode('run', ('id', 'revision'), id=ident, revision=revision, task_id=ident,
         inputs={'type': 'object'})
    mode('continue', ('id', 'revision'), id=ident, revision=revision)
    return {'oneOf': variants}


def validate_request(request):
    if not isinstance(request, dict):
        raise ValueError('Harness payload must be a JSON object.')
    fields = {
        'brief': ({'mode', 'id'}, {'compact'}),
        'discover': ({'mode', 'output'}, set()),
        'plan': ({'mode', 'id', 'expected_revision', 'steps'}, {'root'}),
        'list': ({'mode'}, {'kind', 'id', 'offset', 'limit'}),
        'history': ({'mode', 'kind', 'id'}, {'offset', 'limit'}),
        'fork_workflow': ({'mode', 'id', 'revision'}, {'title'}),
        'restore_revision': ({'mode', 'kind', 'id', 'revision', 'expected_revision'}, set()),
        'save_task': ({'mode', 'fields', 'expected_revision'}, set()),
        'patch_task': ({'mode', 'id', 'expected_revision', 'changes'}, set()),
        'update_check': ({'mode', 'id', 'expected_revision', 'check'}, set()),
        'save_workflow': ({'mode', 'fields', 'expected_revision'}, set()),
        'focus_task': ({'mode', 'id', 'expected_revision'}, set()),
        'handoff': ({'mode', 'task_id', 'expected_revision', 'fields'}, {'from_run_id', 'from_run_revision'}),
        'run': ({'mode', 'id', 'revision'}, {'task_id', 'inputs'}),
        'continue': ({'mode', 'id', 'revision'}, set()),
    }
    mode = request.get('mode')
    if mode not in fields:
        raise ValueError('Harness mode: ' + ', '.join(fields) + '.')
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
    for name in ('revision', 'expected_revision', 'from_run_revision'):
        if name in request and (type(request[name]) is not int or request[name] < 0):
            raise ValueError(f'{name} must be a nonnegative integer.')
    for name in ('id', 'task_id', 'from_run_id'):
        if name in request:
            from .harness_store import identifier
            identifier(request[name])
    if mode in {'save_task', 'save_workflow'} and not isinstance(request['fields'], dict):
        raise ValueError('Saved fields must be an object.')
    if mode == 'save_workflow' and 'graph' in request['fields']:
        validate_workflow(request['fields']['graph'])
    return request


def _pointer(value, path):
    from .harness_bindings import json_pointer
    return json_pointer(value, path)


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


def _same_run_request(prior, request):
    if (prior['workflow_id'] != request['id'] or prior['workflow_revision'] != request['revision']
            or prior.get('task_id', '') != request.get('task_id', '')
            or prior.get('inputs', {}) != request.get('inputs', {})):
        raise ValueError('This invocation already started different work; inspect its saved run.')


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
    task_id = request.get('task_id', '')
    if request['mode'] == 'continue':
        found = memory.harness_records('runs', ident=ident)
        task_id = found[0].get('task_id', '') if found else ''
    from .harness_phases import task_session_lock
    with task_session_lock(memory, task_id) if task_id else nullcontext(), _exclusive(folder, storage):
        journal = _safe(folder / 'state.json')
        if journal.exists():
            prior = _read(journal)
            if prior.get('id') != ident:
                raise ValueError('Workflow journal identity mismatch.')
            memory.harness_restore_run(prior)
            if request['mode'] == 'run':
                _same_run_request(prior, request)
                return dict(prior, deduplicated=True)
        return _run_workflow(memory, request, dispatch=dispatch, cancel=cancel,
                             invocation_id=invocation_id, journal=journal, storage=storage)


def _run_workflow(memory, request, *, dispatch, cancel, invocation_id, journal, storage):
    """Pin a graph revision and journal every effect before ordinary dispatch.

    A crash with an in-flight effect requires inspection; continuing cannot
    execute that node twice. Checkpoints yield to the caller, never add delays.
    """
    if request['mode'] == 'run':
        ident = uuid.uuid5(uuid.NAMESPACE_URL, 'pandora:harness:' + invocation_id).hex
        previous = memory.harness_records('runs', ident=ident)
        if previous:
            _same_run_request(previous[0], request)
            return dict(previous[0], deduplicated=True)
        from .harness_phases import read_phase, register_run
        phase = read_phase(memory, request['task_id']) if request.get('task_id') else None
        if phase:
            if (phase['workflow_id'], phase['workflow_revision']) != (request['id'], request['revision']):
                raise ValueError('Run the workflow revision selected by this task handoff.')
            definition = memory.harness_workflow_version(request['id'], request['revision'])
        else:
            found = memory.harness_records('workflows', ident=request['id'])
            definition = found[0] if found and found[0]['revision'] == request['revision'] else None
        if not definition:
            raise ValueError('Workflow revision changed; refresh before running.')
        current = memory.harness_records('workflows', ident=request['id'])
        if (not current or current[0].get('lifecycle', 'active') != 'active'
                or definition.get('lifecycle', 'active') != 'active'):
            raise ValueError('Activate the saved workflow before starting a new run; existing runs keep their pinned revision.')
        graph = validate_workflow(definition['graph'])
        inputs = json.loads(json.dumps(request.get('inputs', {}), ensure_ascii=False, allow_nan=False))
        from .harness_bindings import validate_run_inputs
        # All input bindings are knowable now, including nodes after checkpoints.
        validate_run_inputs(graph, inputs)
        if request.get('task_id'):
            tasks = memory.harness_records('tasks', ident=request['task_id'])
            from .work_eligibility import assert_work_eligible
            assert_work_eligible(memory, work_item_id=request['task_id'],
                                 project_id=tasks[0].get('project_id', '') if tasks else '')
            if not tasks or tasks[0]['status'] != 'in_progress' or tasks[0].get('agenda_id') != memory.current_agenda().get('id'):
                raise ValueError('Focus the selected task before running its workflow.')
        if phase:
            phase = register_run(memory, phase, ident)
        state = memory.harness_run_write({'id': ident, 'title': definition['title'],
            'workflow_id': definition['id'], 'workflow_revision': definition['revision'], 'graph': graph,
            'status': 'ready', 'phase': 'ready', 'cursor': graph['start'], 'step': 0,
            'receipts': {}, 'history': [], 'task_id': request.get('task_id', ''), 'inputs': inputs,
            'task_phase_revision': phase['revision'] if phase else 0,
            'verification': 'Execution receipts only; the completed design/task still needs verification.'})
    else:
        found = memory.harness_records('runs', ident=request['id'])
        if not found or found[0]['revision'] != request['revision']:
            raise ValueError('Workflow run changed; refresh before continuing.')
        state = found[0]
        if state.get('task_id'):
            from .harness_phases import check_run_phase
            check_run_phase(memory, state)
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
        if state.get('task_id'):
            from .harness_phases import check_run_phase
            try:
                check_run_phase(memory, state)
            except ValueError as exc:
                # A newly parked task stops before its next effect. Its prior
                # receipt stays committed and can resume after an owner reopen.
                commit(status='paused', phase='ready', error=str(exc))
                raise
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
            from .harness_bindings import bound_parameters
            parameters = bound_parameters(node, state.get('inputs', {}), state['receipts'], index=index)
            commit(status='running', phase='inflight', checkpoint_reason=None)
            child = uuid.uuid5(uuid.NAMESPACE_URL, f"pandora:harness:{state['id']}:{state['step']}:{node['id']}").hex
            receipt = dispatch(parameters, child)
            receipt = json.loads(json.dumps(receipt, ensure_ascii=False, allow_nan=False))
            from .workspace_sequences import _failure, review_checkpoint
            failed = bool(_failure(receipt))
            if state.get('task_id') and isinstance(receipt, dict) and receipt.get('activity_id'):
                memory.harness_bind_activity(state['task_id'], receipt['activity_id'])
            # Explicit branches and checkpoints own their own routing.
            reason = (review_checkpoint(receipt) if not failed and next_node
                      and index[next_node]['kind'] == 'operation' else None)
            commit(cursor=next_node, step=state['step'] + 1, phase='ready', checkpoint_reason=reason,
                   status='failed' if failed else 'checkpoint' if reason else 'running',
                   receipts=state['receipts'] | {node['id']: receipt},
                   history=state['history'] + [{'node': node['id'], 'step': state['step'], 'activity_id': child, 'ok': not failed}])
            if failed or reason:
                return state
        except Exception as exc:
            commit(status='uncertain' if state['phase'] == 'inflight' else 'failed', error=str(exc))
            raise
    commit(status='completed', phase='ready')
    return state


def execute_harness(memory, request, *, dispatch=None, cancel=None, invocation_id='', source='agent', activity_id=None):
    request = validate_request(request)
    mode = request['mode']
    if mode == 'brief':
        brief = memory.work_brief(request['id'], compact=request.get('compact', False))
        return {k: v for k, v in brief.items() if k not in {'brief_author', 'brief_saved_at'}}
    if mode == 'discover':
        from .output_capabilities import find_capabilities
        return {'options': find_capabilities(request['output'], memory=memory),
                'usage': 'Choose the simplest adequate route. Guides: read_self workflows. Check availability before use.'}
    if mode == 'plan':
        return memory.save_output_plan(request, source=source)
    if mode == 'list':
        if request.get('kind') == 'templates':
            from .research_workflows import phase_starters
            rows = phase_starters(request.get('id', ''))
            offset, limit = request.get('offset', 0), request.get('limit', 20)
            return {'records': rows[offset:offset + limit], 'total': len(rows),
                    'meaning': 'Inert reusable starters. Save a definition before running. No agenda or permission is changed.'}
        return {'records': memory.harness_records(request.get('kind', 'tasks'), ident=request.get('id', ''),
            offset=request.get('offset', 0), limit=request.get('limit', 20)),
            'meaning': 'Saved task/workflow/run data. Saving never executes. Run requires a pinned workflow revision.'}
    if mode == 'save_task':
        saved = memory.save_work_item(request['fields'], expected_revision=request['expected_revision'], source=source)
        if saved.get('output_plan'):
            from .output_plan import describe
            saved = dict(saved, output_plan=describe(saved))
        return saved
    if mode in ('patch_task', 'update_check'):
        saved = memory.patch_work_item(request['id'], expected_revision=request['expected_revision'],
                                       changes=request.get('changes'), check_change=request.get('check'), source=source)
        # A checkpoint records an edit. It cannot establish work or satisfy a check.
        return {'mode': mode, 'id': saved['id'], 'revision': saved['revision'], 'status': saved['status'],
                'changed': saved['revision'] != request['expected_revision'],
                **({'check_id': request['check']['id']} if mode == 'update_check'
                   else {'fields': sorted(request['changes'])}), 'correctness_verified': False}
    if mode == 'save_workflow':
        return memory.save_harness_workflow(request['fields'], expected_revision=request['expected_revision'], source=source)
    if mode == 'history':
        offset, limit = request.get('offset', 0), request.get('limit', 20)
        rows = memory.harness_history(request['kind'], request['id'], offset=offset, limit=limit)
        return {'records': rows, 'offset': offset,
                'next_offset': offset + len(rows) if len(rows) == limit else None,
                'meaning': 'Saved revisions, not proof of successful execution. Restoring creates a new revision.'}
    if mode == 'fork_workflow':
        return memory.fork_harness_workflow(request['id'], request['revision'], source=source, title=request.get('title'))
    if mode == 'restore_revision':
        return memory.restore_harness_revision(request['kind'], request['id'], request['revision'],
            expected_revision=request['expected_revision'], source=source)
    if mode == 'handoff':
        from .harness_phases import save_handoff
        return save_handoff(memory, request, source=source)
    if mode == 'focus_task':
        rows = memory.harness_records(ident=request['id'])
        if not rows or rows[0]['revision'] != request['expected_revision']:
            raise ValueError('Task changed; refresh before selecting it.')
        row = rows[0]
        from .harness_store import assert_editable
        assert_editable(row, source)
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
