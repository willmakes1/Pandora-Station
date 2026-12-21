"""Store executed sequence steps as terminal evidence, never autonomous tasks."""
from __future__ import annotations

from copy import deepcopy
import json
import time
import uuid


ORIGIN = 'action_sequence_step'


def record_sequence_step(memory, child_activity_id, params, receipt, *, parent_request_activity_id,
                         parent_activity_id=None):
    """Bind a normal executor receipt to a stable Activity evidence identifier.

    The host calls this after its authorized dispatcher returns. No pending
    agenda, running activity, model prompt or retry is created. The parent
    request identity is provenance only; it need not name an Activity node.
    """
    from .memory import MemoryStore, _rows, _now
    from .mini_task_contract import validate_mini_task
    from .modification_log import COMMIT_LOCK
    from .workspace_sequences import _failure
    params = validate_mini_task(params)
    if params['operation'] == 'action_sequence':
        raise ValueError('A sequence child must be an ordinary tool operation.')
    if not isinstance(child_activity_id, str):
        raise ValueError('Sequence evidence requires its host child identity.')
    try:
        identifier = uuid.UUID(child_activity_id).hex
    except (ValueError, AttributeError) as exc:
        raise ValueError('Sequence child identity must be a UUID.') from exc
    if not isinstance(parent_request_activity_id, str) or not parent_request_activity_id:
        raise ValueError('Sequence evidence needs its parent request identity.')
    try:
        output = json.loads(json.dumps(receipt, allow_nan=False, ensure_ascii=False))
    except (TypeError, ValueError, RecursionError) as exc:
        raise ValueError('Sequence evidence must be a finite JSON receipt.') from exc
    expected_request = str(uuid.uuid5(uuid.NAMESPACE_URL, 'pandora:mini-task:'+child_activity_id))
    if (not isinstance(output, dict) or type(output.get('ok')) is not bool
            or output.get('operation') != params['operation'] or output.get('actor') != 'harley-pc'
            or output.get('request_id') != expected_request or output.get('correctness_verified') is not False):
        raise ValueError('Sequence evidence does not match its executed host tool request.')
    try:
        uuid.UUID(output['session_id'])
    except (ValueError, TypeError, KeyError, AttributeError) as exc:
        raise ValueError('Sequence evidence lacks its actual execution session identity.') from exc
    # Never construct/open a default production graph or accept duck-typed mocks.
    if not issubclass(type(memory), MemoryStore):
        output['sequence_evidence'] = {'status': 'unavailable',
            'reason': 'No existing local MemoryStore was supplied. The journal still retains this receipt.'}
        return output
    failure = _failure(output)
    output.update(activity_id=identifier, stored_as='activity_result', provenance='host_observed_tool_receipt',
                  sequence_evidence={'status': 'stored', 'origin': ORIGIN,
                                     'parent_request_activity_id': parent_request_activity_id})
    plan = {'intent': 'Record an executed sequence operation', 'action': 'mini_task',
            'parameters': params, 'appraisal': {}, 'summary': 'Saved tool execution evidence.'}
    context = {'origin': ORIGIN, 'parent_request_activity_id': parent_request_activity_id}
    with COMMIT_LOCK, memory._operation(write=True) as conn:
        rows = _rows(conn, 'MATCH(a:Activity {id:$id}) RETURN a.payload AS payload', {'id': identifier})
        if rows:
            previous = json.loads(rows[0]['payload'])
            if (previous.get('plan') != plan or previous.get('result') != output
                    or previous.get('context') not in (context, dict(context, delivered_to_model=False))
                    or previous.get('status') != ('failed' if failure else 'completed')):
                raise ValueError('An existing sequence evidence identity has different content; it was not overwritten.')
            return deepcopy(previous['result'])
        # The parent may show a checkpoint to the model. An intermediate
        # execution by itself is not evidence that the model saw its data.
        context['delivered_to_model'] = False
        parents = _rows(conn, 'MATCH(a:Activity {id:$id}) RETURN a.payload AS payload',
                        {'id': parent_activity_id or parent_request_activity_id})
        parent = json.loads(parents[0]['payload']) if parents else {}
        scope = {key: parent[key] for key in ('harness_agenda_id', 'harness_work_item_id') if parent.get(key)}
        agenda_id = (parent.get('context') or {}).get('working_agenda_id')
        if agenda_id:
            scope.setdefault('harness_agenda_id', agenda_id)
        now, stamp = time.time(), _now()
        child = {'id': identifier, 'status': 'failed' if failure else 'completed', 'step': 1,
            'result': output, 'plan': plan,
            'context': context, **scope,
            'run_token': '', 'created_at': stamp, 'updated_at': stamp,
            'created_epoch': now, 'updated_epoch': now, 'started_epoch': now,
            'attempts': [], 'manual': False, 'reason': failure or '',
            'provenance': 'host_observed_tool_receipt'}
        memory._save_activity(conn, child)
    return deepcopy(output)
