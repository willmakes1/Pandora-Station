"""Durable checkpoints over ordinary, already authorized workspace operations.

No model inference, agenda or privileged command interpreter lives here. The
caller dispatches each operation through the same normal tool boundary.
"""
from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import threading
import time
import uuid

from .action_sequences import run_action_sequence
from .decision_checks import compare, usable_receipt
from .harness_bindings import PAYLOAD_FIELDS, json_pointer, resolve_payload_bindings
from .structured_json import _strict_loads

_LOCKS = {}
_LOCKS_GUARD = threading.Lock()
_ID = re.compile(r'[0-9a-f]{32}')


def _json(value):
    try:
        return json.loads(json.dumps(value, ensure_ascii=False, allow_nan=False))
    except (TypeError, ValueError, RecursionError) as exc:
        raise ValueError('Sequence data must be finite JSON.') from exc


def sequence_payload_schema():
    reference = {'type': 'object', 'required': ['step', 'pointer'], 'additionalProperties': False,
                 'properties': {'step': {'type': 'integer', 'minimum': 1},
                                'pointer': {'type': 'string', 'pattern': r'^/(?:[^~]|~[01])*$'}}}
    bindings = {'type': 'object', 'minProperties': 1, 'additionalProperties': False,
                'description': 'Copy values from earlier successful step receipts by 1-based number and JSON Pointer. '
                               'Omit the corresponding literal. Each destination is validated again before use.',
                'properties': {key: reference for key in ('path', 'before_path', *PAYLOAD_FIELDS)}}
    check = {'type': 'object', 'required': ['pointer', 'op', 'value'], 'additionalProperties': False,
             'description': 'Continue on a match in this successful receipt. Missing or ambiguous evidence stops. '
                            'Only the penultimate step can name an otherwise operation to replace the final step '
                            'on definite mismatch. Otherwise takes a literal step without checks or bindings.',
             'properties': {
                 'pointer': {'type': 'string', 'pattern': r'^(?:/(?:[^~/\x00-\x1f]|~[01])+)+(?![\s\S])'},
                 'op': {'enum': ['eq', 'ne', 'gt', 'gte', 'lt', 'lte']},
                 'value': {'anyOf': [{'type': 'number'}, {'type': 'boolean'}, {'type': 'string'}]},
                 'otherwise': {'type': 'object', 'required': ['operation'],
                               'properties': {'operation': {'type': 'string'}, 'check': False, 'bindings': False}}}}
    return {'oneOf': [
        {'type': 'object', 'properties': {'mode': {'enum': ['start', 'preview']},
            'steps': {'type': 'array', 'minItems': 1, 'items': {'type': 'object', 'required': ['operation'],
                      'properties': {'operation': {'type': 'string'}, 'bindings': bindings, 'check': check}}},
            'checkpoints': {'type': 'array', 'uniqueItems': True,
                            'items': {'type': 'integer', 'minimum': 1}},
            'label': {'type': 'string'}},
            'required': ['mode', 'steps'], 'additionalProperties': False},
        {'type': 'object', 'properties': {'mode': {'const': 'continue'},
            'id': {'type': 'string', 'pattern': '^[0-9a-f]{32}$'}},
            'required': ['mode', 'id'], 'additionalProperties': False},
        {'type': 'object', 'properties': {'mode': {'const': 'status'},
            'id': {'type': 'string', 'pattern': '^[0-9a-f]{32}$'},
            'offset': {'type': 'integer', 'minimum': 0},
            'limit': {'type': 'integer', 'minimum': 1}},
            'required': ['mode', 'id'], 'additionalProperties': False}]}


_PATH_READERS = {'read', 'read_lines', 'inspect_artifact', 'review_artifact', 'geometry_check',
                 'audit_project', 'document_inspect', 'document_render', 'document_calculate'}


def _resolve_step(step, index, steps, read_receipt=None):
    """Preflight with type witnesses, then bind only data, never an executable operation."""
    from .mini_task_contract import validate_mini_task
    fields = dict(step)
    fields.pop('check', None)
    bindings = fields.pop('bindings', {})
    operation = fields.get('operation')
    if not bindings:
        return validate_mini_task(fields)
    references, receipts = {}, {}
    for target, ref in bindings.items():
        source_index = ref['step'] - 1
        if type(ref['step']) is not int or not 0 <= source_index < index:
            raise ValueError(f'Step {index+1} must reference an earlier step.')
        source = steps[source_index]
        pointer = ref['pointer']
        if read_receipt is not None and source_index not in receipts:
            receipts[source_index] = read_receipt(source_index)
        if target in PAYLOAD_FIELDS:
            references[target] = (source, pointer, receipts.get(source_index))
            continue
        if target in ('path', 'before_path'):
            if operation not in _PATH_READERS or (target == 'before_path' and operation != 'review_artifact'):
                raise ValueError('Path bindings require a local inspection or document operation.')
            witness = ('preview-frames/' + '0' * 64 + '.png' if operation == 'review_artifact'
                       else 'shape.stl' if operation == 'geometry_check' else 'input.txt')
        else:
            raise ValueError('Unsupported binding destination.')
        if target in fields:
            raise ValueError(f'Omit the literal {target} when supplying a binding.')
        if read_receipt is None:
            value = witness
        else:
            exists, value = json_pointer(receipts[source_index], pointer)
            if not exists or not isinstance(value, str) or not value:
                raise ValueError(f'Step {index+1}: missing or invalid {target} from step {source_index+1} at {pointer}.')
        fields[target] = value
    resolve_payload_bindings(fields, references, preflight=read_receipt is None)
    validated = validate_mini_task(fields)
    if validated['operation'] != operation:
        raise ValueError('A binding may not change the operation.')
    return validated


def _decode(payload):
    # A repeated mode must never turn a preview into an execution.
    if not isinstance(payload, str):
        return payload
    try:
        return _strict_loads(payload)
    except (json.JSONDecodeError, RecursionError) as exc:
        raise ValueError('Sequence payload must be a JSON object.') from exc


def _checked_operation(step, index, steps):
    if step.get('operation') == 'action_sequence':
        raise ValueError('Nested action sequences are not supported.')
    if 'payload' in step:
        _decode(step['payload'])  # Nested JSON modes must also be unambiguous.
    checked = _resolve_step(step, index, steps)
    # Type witnesses are never journaled or sent to a tool.
    return step if 'bindings' in step else checked


def validate_sequence_payload(payload):
    """Validate every operation before any journal or workspace mutation."""
    from jsonschema import Draft202012Validator
    value = _json(_decode(payload))
    error = next(Draft202012Validator(sequence_payload_schema()).iter_errors(value), None)
    if error is not None:
        raise ValueError('Sequence payload needs preview/start with steps/checkpoints, or status/continue with id.')
    if value['mode'] in ('start', 'preview'):
        steps = []
        for index, step in enumerate(value['steps']):
            steps.append(_checked_operation(step, index, steps))
            if 'check' in step:
                check = step['check']
                if check['op'] not in ('eq', 'ne') and type(check['value']) not in (int, float):
                    raise ValueError('Ordered receipt checks require a number.')
                if 'otherwise' in check:
                    if index != len(value['steps']) - 2:
                        raise ValueError('Only the penultimate step can select an alternative final operation.')
                    check['otherwise'] = _checked_operation(check['otherwise'], index + 1, steps)
                steps[-1]['check'] = check
        points = value.get('checkpoints', [])
        if any(type(point) is not int or point > len(steps) for point in points):
            raise ValueError('Checkpoints are completed-step counts within this sequence.')
        value.update(steps=steps, checkpoints=sorted(points))
    return value


def _safe(path):
    path = Path(path).absolute()
    for item in (path, *path.parents):
        try:
            info = item.lstat()
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400:
            raise ValueError('Sequence journals refuse symlinks and reparse paths.')
    return path


def _write(path, value, storage):
    path = _safe(path)
    data = json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(',', ':')).encode('utf8')
    prior = path.stat().st_size if path.exists() else 0
    token = storage.reserve(max(1, len(data))) if storage is not None else None
    temporary = _safe(path.with_name(path.name + '.tmp'))
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        _safe(path.parent)
        with temporary.open('wb') as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        _safe(path)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            _safe(temporary).unlink()
        if token is not None:
            storage.commit(token, max(0, (path.stat().st_size if path.exists() else 0) - prior))


def _read(path):
    return _json(json.loads(_safe(path).read_text('utf8')))


@contextmanager
def _exclusive(folder, storage):
    key = os.path.normcase(str(folder))
    with _LOCKS_GUARD:
        lock = _LOCKS.setdefault(key, threading.Lock())
    if not lock.acquire(blocking=False):
        raise RuntimeError('This sequence is already executing; use status to inspect it.')
    stream = None
    locked = False
    try:
        path = _safe(folder/'execution.lock')
        if not path.exists():
            token = storage.reserve(1) if storage is not None else None
            created = False
            try:
                try:
                    descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
                except FileExistsError:
                    pass
                else:
                    created = True
                    with os.fdopen(descriptor, 'wb') as lock_file:
                        lock_file.write(b'0')
            finally:
                if token is not None:
                    storage.commit(token, 1 if created else 0)
        stream = path.open('r+b')
        if os.name == 'nt':
            import msvcrt
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        locked = True
        yield
    except BlockingIOError as exc:
        raise RuntimeError('This sequence is already executing in another process.') from exc
    finally:
        if stream is not None:
            if locked:
                stream.seek(0)
                if os.name == 'nt':
                    import msvcrt
                    msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
            stream.close()
        lock.release()


def _failure(receipt):
    """Only explicit machine-readable failures, never prose-based guessing."""
    if not isinstance(receipt, dict):
        return 'The tool did not return an object receipt.'
    pending = [receipt]
    while pending:
        row = pending.pop()
        if row.get('uncertain') is True or row.get('status') == 'uncertain':
            return 'The tool reported an uncertain outcome.'
        run = row.get('run')
        if isinstance(run, dict) and run.get('state') in ('failed', 'lost', 'timeout'):
            return 'Run state: ' + run['state']
        for key in ('ok', 'success', 'passed'):
            if row.get(key) is False:
                return f'The tool reported {key}=false.'
        if type(row.get('exit_code')) is int and row['exit_code'] != 0:
            return f"The tool returned exit code {row['exit_code']}."
        if isinstance(row.get('status'), str) and row['status'] in {'error', 'failed', 'failure', 'blocked', 'cancelled', 'interrupted', 'unavailable'}:
            return 'The tool reported status=' + row['status'] + '.'
        # Check explicit execution/verification envelopes, not arbitrary user
        # files, source dictionaries or successful diagnostic test fixtures.
        for key in ('result', 'verification', 'execution', 'checks', 'source_geometry', 'editable_scene'):
            if isinstance(row.get(key), dict):
                pending.append(row[key])
    return None


def review_checkpoint(receipt):
    """Pause before another effect when an executed check explicitly did not pass.

    A successful tool call can still report stale inputs or no usable output.
    Do not infer failure from omitted fields, arbitrary content, or prose.
    """
    if not isinstance(receipt, dict):
        return None
    result = receipt.get('result')
    if not isinstance(result, dict):
        return None
    if receipt.get('operation') == 'controller_task':
        if result.get('status') in {'review', 'unknown', 'invalid', 'stale'}:
            return 'Review unresolved controller evidence before continuing.'
        if result.get('mode') == 'collect' and result.get('status') == 'running':
            return 'Controller work is still running; collect its result at a later decision boundary.'
        if result.get('checks_passed') is False:
            return 'Review the failed observable check before continuing.'
    for key in ('inputs_current', 'arithmetic_reproducible', 'full_fill', 'found'):
        if result.get(key) is False:
            return f'Review {key}=false before continuing.'
    if result.get('stale') is True:
        return 'Review stale inputs before continuing.'
    coverage = result.get('coverage')
    if isinstance(coverage, dict) and type(coverage.get('ranked_count')) is int and coverage['ranked_count'] == 0:
        return 'Review empty results before continuing.'
    return None


def _receipt_check(index, step, receipt, child_id):
    """Use a successful, matching receipt only. No guessing from text or truthiness."""
    check = step['check']
    outcome = 'unknown'
    if (usable_receipt(receipt) and receipt.get('operation') == step['operation']
            and ('request_id' not in receipt or receipt['request_id'] == str(
                uuid.uuid5(uuid.NAMESPACE_URL, 'pandora:mini-task:' + child_id)))
            and ('activity_id' not in receipt or receipt['activity_id'] == uuid.UUID(child_id).hex)):
        exists, actual = json_pointer(receipt, check['pointer'])
        if exists:
            outcome = compare(actual, check['op'], check['value'])
    route = ('next' if outcome == 'matched' else
             'otherwise' if outcome == 'mismatch' and 'otherwise' in check else 'stop')
    return dict(step=index+1, pointer=check['pointer'], op=check['op'], outcome=outcome, route=route)


def _active_steps(plan, state):
    """A terminal alternative occupies the same single cursor slot and child identity."""
    steps = plan['steps']
    if (state.get('receipt_check') or {}).get('route') == 'otherwise':
        return [*steps[:-1], steps[-2]['check']['otherwise']]
    return steps


def _guard_scope(memory, parent):
    """A conditional choice belongs to the objective that authorized it."""
    lookup = getattr(memory, 'get_activity', None)
    if not callable(lookup):
        return None
    activity = lookup(parent)
    if not activity:
        return None
    from .work_eligibility import assert_work_eligible
    context = activity.get('context') or {}
    agenda = activity.get('harness_agenda_id') or context.get('working_agenda_id')
    brief = context.get('project_brief') or {}
    task = activity.get('harness_work_item_id') or brief.get('task_id')
    project = activity.get('project_id') or brief.get('project_id')
    if not (agenda or task or project):
        return None
    assert_work_eligible(memory, activity=activity, work_item_id=task, project_id=project)
    if agenda and memory.current_agenda().get('id') != agenda:
        raise ValueError('The active agenda changed before the conditional step.')
    revision = None
    if task:
        current = memory.work_brief(agenda_id=agenda) if agenda else memory.work_brief(ident=task)
        revision = current.get('revision') if current else None
        if (not current or current.get('task_id') != task or current.get('status') != 'in_progress'
                or current.get('brief_scope_changed') or (current.get('checklist') or {}).get('scope_changed')
                or brief.get('revision', revision) != revision or brief.get('task_id', task) != task):
            raise ValueError('The task changed before the conditional step.')
    return hashlib.sha256(json.dumps([agenda, task, project, revision]).encode()).hexdigest()


def _snapshot(folder, plan, state, *, offset=0, limit=20, receipts=False):
    steps = _active_steps(plan, state)
    total = len(steps)
    rows = []
    for index in range(offset, min(total, offset+limit)):
        path = _safe(folder/'steps'/f'{index}.json')
        record = _read(path) if path.exists() else {'index': index, 'status': 'planned'}
        if state.get('status') == 'blocked' and index == state['next_index']:
            record.update(status='blocked', error=state.get('error'))
        if state.get('phase') == 'inflight' and index == state['next_index'] and not path.exists():
            record['status'] = 'inflight'
        item = {'index': index, 'step': index+1, 'operation': steps[index]['operation'],
                'status': record['status']}
        if 'receipt_check' in record:
            item['receipt_check'] = record['receipt_check']
        if receipts:
            item['parameters'] = steps[index]
            item.update({k: v for k, v in record.items() if k in {'receipt', 'error', 'activity_id'}})
            if (record.get('receipt') or {}).get('activity_id'):
                item['activity_id'] = record['receipt']['activity_id']
        rows.append(item)
    blocked = (state.get('phase') == 'inflight' or state['status'] in {'failed', 'uncertain', 'blocked'}
               or state.get('continuation_blocked'))
    continuation = {'mode': 'continue', 'id': folder.name}
    read = {'mode': 'status', 'id': folder.name, 'offset': offset, 'limit': limit}
    next_call = read if blocked or state['status'] == 'completed' else continuation
    if state.get('continuation_blocked'):
        next_call = dict(read, offset=max(0, state['next_index'] - 1), limit=1)
    result = {'id': folder.name, 'label': plan.get('label', ''), 'status': state['status'],
        'phase': state.get('phase'), 'next_index': state['next_index'],
        'completed_steps': state['next_index'] - int(state['status'] == 'failed'), 'total_steps': total,
        'remaining_steps': total - state['next_index'],
        'next_checkpoint': min((p for p in plan['checkpoints'] if p > state['next_index']), default=total),
        'checkpoints': plan['checkpoints'], 'error': state.get('error'),
        'steps': rows, 'offset': offset, 'next_offset': offset+len(rows) if offset+len(rows) < total else None,
        'read_receipts': read,
        'next_call': {'action': 'mini_task', 'parameters': {'operation': 'action_sequence',
                                                        'payload': json.dumps(next_call)}},
        'correctness_verified': False,
        'meaning': 'Executed operations are receipts, not proof that the overall task or design is correct.'}
    if state.get('checkpoint_reason'):
        result['checkpoint_reason'] = state['checkpoint_reason']
    if 'receipt_check' in state:
        result['receipt_check'] = state['receipt_check']
    if state.get('continuation_blocked'):
        result['continuation_blocked'] = True
    # Deliver the chosen endpoint's actual evidence, without dumping every
    # intermediate tool result. Existing tools already paginate their outputs.
    if not receipts and state['next_index']:
        index = state['next_index'] - 1
        last_path = _safe(folder/'steps'/f'{index}.json')
        if last_path.exists():
            last = _read(last_path)
            result['checkpoint_result'] = {'index': index, 'step': index+1,
                'operation': steps[index]['operation'], 'status': last['status'],
                'receipt': last.get('receipt'),
                'read_saved': {'mode': 'status', 'id': folder.name, 'offset': index, 'limit': 1}}
    return result


def execute_workspace_sequence(payload, *, activity_id, cancel, dispatch, root=None, storage=None,
                               memory=None, parent_activity_id=None):
    """Execute until a model-selected checkpoint; never repeat an uncertain step."""
    request = validate_sequence_payload(payload)
    if not isinstance(activity_id, str) or not activity_id:
        raise ValueError('Sequence execution needs its host activity identity.')
    if request['mode'] == 'preview':
        if cancel.is_set():
            raise InterruptedError('Sequence preview interrupted.')
        from .project_decision import preview_steps
        return preview_steps(request, memory=memory, activity_id=parent_activity_id or activity_id)
    if root is None:
        from .config import DATA
        root = DATA/'action_sequences'
        if request['mode'] != 'status' and storage is None:
            raise RuntimeError('Sequence journal writes require the existing workspace storage budget.')
    root = _safe(root)
    mode = request['mode']
    identifier = (uuid.uuid5(uuid.NAMESPACE_URL, 'pandora:action-sequence:'+activity_id).hex
                  if mode == 'start' else request['id'])
    if not _ID.fullmatch(identifier):
        raise ValueError('Invalid sequence identity.')
    folder = _safe(root/identifier)
    if mode == 'status':
        plan, state = _read(folder/'plan.json'), _read(folder/'state.json')
        return _snapshot(folder, plan, state, offset=request.get('offset', 0),
                         limit=request.get('limit', 20), receipts=True)
    if cancel.is_set():
        return {'status': 'interrupted', 'id': identifier, 'executed_steps': 0}
    if mode == 'continue' and not (folder/'plan.json').exists():
        raise ValueError('No saved sequence exists for this identity.')
    from .project_decision import sequence_preflight
    parent = parent_activity_id or activity_id
    folder.mkdir(parents=True, exist_ok=True)
    with _exclusive(folder, storage):
        plan_path, state_path = folder/'plan.json', folder/'state.json'
        if mode == 'start':
            digest = hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()
            if plan_path.exists():
                plan, state = _read(plan_path), _read(state_path)
                if plan['request_sha256'] != digest:
                    raise ValueError('This activity identity already created a different sequence.')
                return dict(_snapshot(folder, plan, state), deduplicated=True)
            plan = dict(request, id=identifier, request_sha256=digest, created_at=time.time())
            scope, preflight = sequence_preflight(plan, memory=memory, activity_id=parent,
                start=0, boundary=min(plan['checkpoints'], default=len(plan['steps'])), continuing=False)
            if scope:
                plan['preflight_scope'] = scope
            if any('check' in step for step in plan['steps']):
                plan['guard_scope'] = _guard_scope(memory, parent)
            _write(plan_path, plan, storage)
            state = {'status': 'ready', 'phase': 'ready', 'next_index': 0}
            _write(state_path, state, storage)
        else:
            plan, state = _read(plan_path), _read(state_path)
            # Changes in the tool registry cannot bypass current authority.
            original = {k: plan[k] for k in ('mode', 'steps', 'checkpoints', 'label') if k in plan}
            validate_sequence_payload(original)
            if any('check' in step for step in plan['steps']) and 'guard_scope' not in plan:
                raise ValueError('Missing decision scope. Review the receipts before replanning.')
            if hashlib.sha256(json.dumps(original, sort_keys=True).encode()).hexdigest() != plan['request_sha256']:
                raise ValueError('Saved sequence parameters changed; review receipts before replanning.')
        if (state.get('continuation_blocked') or state.get('phase') == 'inflight'
                or state['status'] in {'failed', 'uncertain', 'blocked'}):
            return dict(_snapshot(folder, plan, state), continuation_blocked=True,
                        recovery='Inspect saved receipts and actual workspace state; create a revised sequence. No step was replayed.')
        if state['status'] == 'completed':
            return _snapshot(folder, plan, state)
        invocation = hashlib.sha256(activity_id.encode()).hexdigest()
        request_path = folder/'requests'/(invocation+'.json')
        if request_path.exists():
            return dict(_snapshot(folder, plan, state), deduplicated=True)
        start = state['next_index']
        boundary = min((p for p in plan['checkpoints'] if p > start), default=len(plan['steps']))

        def read_receipt(index):
            record = _read(folder/'steps'/f'{index}.json')
            receipt = record.get('receipt')
            child = str(uuid.uuid5(uuid.NAMESPACE_URL, f'pandora:sequence:{identifier}:{index}'))
            if (record.get('status') != 'completed' or record.get('index') != index
                    or record.get('activity_id') != child or _failure(receipt) or receipt.get('ok') is not True
                    or receipt.get('operation') != plan['steps'][index]['operation']):
                raise ValueError(f'Step {index+1} has no matching successful receipt.')
            return receipt

        if mode == 'continue':
            if start and 'check' in plan['steps'][start-1]:
                # A crash or stale journal must never silently choose a different endpoint.
                child = str(uuid.uuid5(uuid.NAMESPACE_URL, f'pandora:sequence:{identifier}:{start-1}'))
                confirmed = _receipt_check(start-1, plan['steps'][start-1], read_receipt(start-1), child)
                if confirmed != state.get('receipt_check') or confirmed['route'] == 'stop':
                    raise ValueError('Saved receipt check does not confirm this continuation.')
            _, preflight = sequence_preflight(dict(plan, steps=_active_steps(plan, state)),
                memory=memory, activity_id=parent, start=start, boundary=boundary, continuing=True)
        _write(request_path, {'started_at': time.time(), 'from_index': start}, storage)
        failure = None
        # The immutable journal retains both authorized choices. Only the local
        # execution list can replace its final item, before that item is visited.
        steps = list(_active_steps(plan, state))
        check = state.get('receipt_check')

        def execute(params, index):
            nonlocal state
            if cancel.is_set():
                raise InterruptedError('Sequence interrupted before the next operation.')
            if 'guard_scope' in plan and (index or mode == 'continue'):
                try:
                    if plan['guard_scope'] != _guard_scope(memory, parent):
                        raise ValueError('The conditional sequence belongs to a different task or revision.')
                except Exception as exc:
                    state.update(status='blocked', phase='ready', error=str(exc), updated_at=time.time())
                    raise
            if 'bindings' in params:
                try:
                    params = _resolve_step(params, index, plan['steps'], read_receipt)
                except (ValueError, TypeError, KeyError, OSError) as exc:
                    # No dispatched action or unknown effect at this index.
                    state.update(status='blocked', phase='ready', error=str(exc), updated_at=time.time())
                    raise
            elif 'check' in params:
                params = {k: v for k, v in params.items() if k != 'check'}
            child_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f'pandora:sequence:{identifier}:{index}'))
            # Write-ahead marker commits BEFORE any potential side effect.
            state = {'status': 'running', 'phase': 'inflight', 'next_index': index,
                     'updated_at': time.time(), 'activity_id': child_id}
            if check:
                state['receipt_check'] = check
            _write(state_path, state, storage)
            return dispatch(deepcopy(params), child_id)

        def record(index, params, receipt):
            nonlocal state, failure, check
            receipt = _json(receipt)
            failure = _failure(receipt)
            record_status = 'failed' if failure else 'completed'
            row = {'index': index, 'status': record_status,
                   'receipt': receipt, 'error': failure, 'activity_id': state.get('activity_id')}
            if not failure and 'check' in params:
                check = _receipt_check(index, params, receipt, row['activity_id'])
                row['receipt_check'] = check
                if check['route'] == 'otherwise':
                    steps[-1] = params['check']['otherwise']
            _write(folder/'steps'/f'{index}.json', row, storage)
            state = {'status': 'failed' if failure else 'running', 'phase': 'ready',
                     'next_index': index+1, 'updated_at': time.time(), 'error': failure}
            if check:
                state['receipt_check'] = check
            if check and check['route'] == 'stop':
                state.update(status='checkpoint', continuation_blocked=True,
                             checkpoint_reason=f"Step {index+1} check {check['outcome']}. Inspect the receipt and replan.")
            elif not failure and index+1 < len(plan['steps']):
                reason = review_checkpoint(receipt)
                if reason:
                    state.update(status='checkpoint', checkpoint_reason=reason)
            _write(state_path, state, storage)

        def checkpoint():
            if failure:
                return failure
            if state.get('checkpoint_reason'):
                return state['checkpoint_reason']
            if state['next_index'] == boundary and boundary < len(plan['steps']):
                return 'Model-selected checkpoint reached.'
            return None

        outcome = run_action_sequence(steps, execute=execute, cancel=cancel,
            start_index=start, should_stop=checkpoint, on_result=record)
        if outcome['status'] in {'error', 'uncertain'}:
            if state['status'] != 'blocked':
                state.update(status='uncertain', error=outcome.get('error'), updated_at=time.time())
        elif failure:
            state['status'] = 'failed'
        elif state.get('continuation_blocked'):
            state['status'] = 'checkpoint'
        elif outcome['status'] == 'completed':
            state.update(status='completed', phase='ready')
        elif outcome['status'] == 'interrupted':
            state.update(status='interrupted', phase='ready')
        else:
            state.update(status='checkpoint', phase='ready')
        _write(state_path, state, storage)
        _write(request_path, {'finished_at': time.time(), 'from_index': start,
                              'next_index': state['next_index'], 'status': state['status']}, storage)
        return dict(_snapshot(folder, plan, state, offset=start),
                    executed_this_call=state['next_index']-start,
                    **({'preflight': preflight} if preflight is not None else {}),
                    recovery=('Inspect receipts before creating a revised sequence.'
                              if state['status'] in {'failed', 'uncertain', 'blocked'} else None))
