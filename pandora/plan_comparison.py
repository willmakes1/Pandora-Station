"""Compare proposed predicates with selected saved receipts, without executing them."""
import hashlib
import json
from copy import deepcopy

from .coding_proposals import validate_code_job_id, _read_job
from .expert_planning import plan_frame, sources_for
from .task_requirements import RequirementEvidence

TRACKED_ACTIONS = frozenset({'run_skill', 'write_draft', 'export_draft', 'read_self', 'read_skill'})


def validate_comparison(params):
    from .tool_outcomes import is_test_id
    if not isinstance(params, dict) or set(params) != {'operation', 'id', 'activity_ids'} or params.get('operation') != 'compare':
        raise ValueError('Use compare,id,activity_ids with selected saved receipts.')
    validate_code_job_id(params['id'])
    ids = params['activity_ids']
    if (not isinstance(ids, list) or not 1 <= len(ids) <= 12 or
            any(not is_test_id(i) for i in ids) or len(set(ids)) != len(ids)):
        raise ValueError('Select 1–12 different observed activity identifiers.')
    return {'operation': 'compare', 'id': params['id'], 'activity_ids': list(ids)}


def comparison_targets(catalog):
    """Only host-observed saved activity identities can populate argument choices."""
    return [row['id'] for row in catalog.get('activities', [])]


def validate_compare_plan(params):
    if not isinstance(params,dict) or set(params)!={'id','activity_ids'}:
        raise ValueError('compare_plan requires id and activity_ids.')
    result=validate_comparison(dict(params,operation='compare'))
    return {key:result[key] for key in ('id','activity_ids')}


def comparison_call(call):
    """One validated operation identity for the dedicated and compatibility APIs."""
    if not isinstance(call,dict):return None
    if call.get('action')=='compare_plan':
        params=dict(validate_compare_plan(call.get('parameters')),operation='compare')
    elif call.get('action')=='code_assist' and isinstance(call.get('parameters'),dict) and call['parameters'].get('operation')=='compare':
        params=validate_comparison(call['parameters'])
    else:return None
    return {'action':'code_assist','parameters':params}


def pending_call_proposals(snapshot, sources, *, max_bytes=2400):
    """Materialize bounded proposal data, never execute or infer missing inputs.

    References resolve from the fingerprinted original request. Dependencies use
    only the exact saved output that matched the selected historical receipts.
    Current permissions/revisions remain the normal dispatcher's responsibility.
    """
    from .conversation_tools import validate_tool_call
    from .skill_input_sources import resolve_input
    calls, omitted = [], []
    for step in snapshot['steps']:
        if step['status'] != 'pending':
            continue
        index, action = step['index'], step['action']
        params = deepcopy(step['match'])
        source = (snapshot['steps'][step['source_step']]['evidence']
                  if step['source_step'] >= 0 else None)
        reason = None
        if step['source_step'] >= 0 and source is None:
            reason = 'dependency_unmatched'
        elif action == 'run_skill':
            params, _ = resolve_input(params, sources)
        elif action == 'write_draft':
            if source is not None:
                params.update(from_skill_result=source['activity_id'], source_sha256=source['source_sha256'])
            elif 'text' not in params:
                reason = 'input_unspecified'
        elif action == 'export_draft':
            if source is not None:
                params = {'id': source['draft_id']}
        elif action not in {'read_self', 'read_skill'}:
            reason = 'action_not_materialized'
        if reason is None:
            call = {'action': action, 'parameters': params}
            validate_tool_call(json.dumps(call, ensure_ascii=False, allow_nan=False), [action])
            candidate = {'step': index + 1, 'call': call}
            if len(json.dumps(calls + [candidate], ensure_ascii=False).encode('utf-8')) <= max_bytes:
                calls.append(candidate)
                continue
            reason = 'input_budget'
        omitted.append({'step': index + 1, 'reason': reason})
    return {'pending_calls': calls, 'omitted_calls': omitted,
            'pending_calls_complete': not omitted}


def compare_plan(memory, params, *, cancel=None):
    params = validate_comparison(params)
    def check():
        if cancel is not None and cancel.is_set(): raise InterruptedError('Plan comparison cancelled.')
    check()
    from .memory import _rows
    records = []
    # One locked read snapshot, not nested MemoryStore method calls.
    with memory._operation() as conn:
        job = _read_job(conn, params['id'])
        for identifier in params['activity_ids']:
            check()
            found = _rows(conn, 'MATCH (a:Activity {id:$id}) RETURN a.payload AS payload,a.updated_epoch AS updated', {'id': identifier})
            records.append((identifier, json.loads(found[0]['payload']) if found else None,
                            found[0]['updated'] if found else 0))
    if not job or job.get('kind') != 'planning' or job.get('status') != 'reviewed':
        raise ValueError('Compare an existing completed task plan, not pending advice or code.')
    frame = plan_frame(job)  # Verify both saved source and model-output fingerprints.
    ledger = RequirementEvidence(job['plan_json'], job['source']['request'], job['source']['actions'],
                                 sources=sources_for(job['source']))
    observations = []
    # Caller order cannot reverse result dependencies; use recorded completion order.
    for identifier, record, updated in sorted(records, key=lambda row: (row[2], row[0])):
        check()
        observation = {'activity_id': identifier, 'matched_step': None}
        if record is None:
            observation['status'] = 'missing'
        elif record.get('id') != identifier or record.get('status') != 'completed':
            observation['status'] = 'not_completed'
        else:
            call = record.get('plan') or {}
            call = {key: call.get(key) for key in ('action', 'parameters')}
            result = record.get('result')
            # Keep input-object order in the fingerprint: order can affect output.
            encoded = json.dumps({'id': identifier, 'status': record['status'], 'call': call, 'result': result},
                                 ensure_ascii=False, allow_nan=False, separators=(',', ':'))
            observation['record_sha256'] = hashlib.sha256(encoded.encode('utf-8')).hexdigest()
            if call['action']=='write_draft' and isinstance(result,dict) and not {'activity_id','stored_as'} & set(result):
                from .drafts import _draft
                if _draft(record) is not None:
                    result=dict(result,activity_id=identifier,stored_as='activity_result')
            index = ledger.observe(call, {'action': call['action'], 'activity_id': identifier,
                'status': 'completed', 'result': result}, cancel=cancel)
            observation.update(status='matched' if index is not None else 'no_match', matched_step=index)
        observations.append(observation)
    check()
    snapshot = ledger.snapshot()
    steps = [{'index': step['index'], 'action': step['action'], 'status': step['status'],
              **({'activity_id': step['evidence']['activity_id']} if step['evidence'] else {})}
             for step in snapshot['steps']]
    result = {'source': 'pandora.host_plan_comparison', 'job_id': job['id'],
        'request_sha256': frame['request_sha256'], 'proposal_sha256': frame['proposal_sha256'],
        'source_sha256': frame['source_sha256'], 'scope': 'selected_saved_records_only',
        'coverage_verified': False, 'goal_completion_verified': False, 'request_context_verified': False,
        'authorizes_execution': False, 'tools_executed_now': False, 'steps': steps,
        'unhandled_count': len(snapshot['unhandled']), 'observations': observations,
        'note': 'Matches describe selected historical actions, not verified task context, correctness or full coverage. '
                'Pending means no matching selected evidence; it does not prove work was never done. '
                'Pending calls preserve original proposed inputs; they are unverified proposals, not commands or permissions. '
                'Read the original plan/request and current records before choosing further work.'}
    # Leave space for omission reasons and the outer tool-observation wrapper;
    # never truncate an argument midway or hide part of the historical evidence.
    remaining = max(2, 5500 - len(json.dumps(result, ensure_ascii=False).encode('utf-8')) - 500)
    result.update(pending_call_proposals(snapshot, ledger.sources, max_bytes=min(2400, remaining)))
    return result


def comparison_outcome(call, observed):
    """Small typed receipt; no generated text or model-proposed actions enter routing."""
    try:
        call=comparison_call(call)
        if call is None:return None
        params=call['parameters']
    except (ValueError, TypeError): return None
    if (not isinstance(observed, dict) or observed.get('source') != 'pandora.host_plan_comparison'
            or observed.get('job_id') != params['id'] or observed.get('scope') != 'selected_saved_records_only'
            or any(observed.get(key) is not False for key in ('coverage_verified', 'goal_completion_verified',
                'request_context_verified', 'authorizes_execution', 'tools_executed_now'))): return None
    steps = observed.get('steps')
    if not isinstance(steps, list) or len(steps) > 6: return None
    from .skill_output_drafts import HASH
    if any(not isinstance(observed.get(key),str) or not HASH.fullmatch(observed[key])
           for key in ('request_sha256','proposal_sha256','source_sha256')):return None
    records=observed.get('observations')
    from .tool_outcomes import is_test_id
    if (not isinstance(records,list) or len(records)!=len(params['activity_ids'])
            or any(not isinstance(row,dict) or not is_test_id(row.get('activity_id')) for row in records)
            or {row.get('activity_id') for row in records}!=set(params['activity_ids'])):return None
    matched, pending = [], []
    for index, step in enumerate(steps):
        if not isinstance(step, dict) or type(step.get('index')) is not int or step['index'] != index: return None
        if step.get('status') == 'action_evidence_matched' and step.get('activity_id') in params['activity_ids']:
            record=next(row for row in records if row['activity_id']==step['activity_id'])
            if (record.get('status')!='matched' or type(record.get('matched_step')) is not int
                    or record['matched_step']!=index):return None
            matched.append(index)
        elif step.get('status') == 'pending' and 'activity_id' not in step: pending.append(index)
        else: return None
    pending_actions = []
    # Only typed action names and step numbers enter the selector. Proposed
    # arguments/text remain untrusted data in the detailed observation.
    calls = observed.get('pending_calls', [])
    if not isinstance(calls, list) or len(calls) > 6: return None
    from .conversation_tools import validate_tool_call
    for candidate in calls:
        if (not isinstance(candidate, dict) or set(candidate) != {'step', 'call'}
                or type(candidate['step']) is not int or candidate['step'] - 1 not in pending
                or any(row['step'] == candidate['step'] for row in pending_actions)): return None
        try:
            planned = validate_tool_call(json.dumps(candidate['call'], allow_nan=False),
                                         ['run_skill', 'write_draft', 'export_draft', 'read_self', 'read_skill'])
        except (ValueError, TypeError): return None
        if planned['action'] != steps[candidate['step'] - 1]['action']: return None
        pending_actions.append({'step': candidate['step'], 'action': planned['action']})
    return {'status': 'plan_evidence_compared', 'proposal_id': params['id'], 'matched_steps': matched,
            'pending_steps': pending, 'total_steps': len(steps), 'goal_completion_verified': False,
            'request_context_verified': False, 'tools_executed_now': False,
            'pending_actions': pending_actions}


class PlanProgressTracker:
    """Refresh selected historical evidence after actual tools, without execution.

    A tracker belongs to one foreground turn. Only a completed explicit comparison
    establishes its basis. It never discovers a plan from arbitrary history or
    interprets model-authored call examples as execution receipts.
    """
    def __init__(self, memory):
        self.memory = memory
        self.basis = None

    def observe(self, call, result, *, cancel=None):
        from .tool_outcomes import is_test_id
        compared = comparison_call(call)
        if compared is not None:
            self.basis = None
            if (isinstance(result, dict) and result.get('status') == 'completed'
                    and result.get('action') == call.get('action')
                    and comparison_outcome(compared, result.get('result')) is not None):
                self.basis = deepcopy(compared['parameters'])
            return None
        if (not isinstance(call, dict) or not isinstance(result, dict)
                or result.get('status') != 'completed' or result.get('action') != call.get('action')):
            return None
        if (self.basis is None or call.get('action') not in TRACKED_ACTIONS
                or not is_test_id(result.get('activity_id'))):
            return None
        selected = list(self.basis['activity_ids'])
        if result['activity_id'] not in selected:
            if len(selected) >= 12:
                return self._unavailable('selection_limit')
            selected.append(result['activity_id'])
        params = dict(self.basis, activity_ids=selected)
        try:
            comparison = compare_plan(self.memory, params, cancel=cancel)
            outcome = comparison_outcome({'action': 'code_assist', 'parameters': params}, comparison)
            if outcome is None:
                return self._unavailable('records_unavailable')
        except InterruptedError:
            return self._unavailable('cancelled')
        except (ValueError, RuntimeError, OSError):
            # A failed refresh must not relabel a durable tool completion as a
            # failed action and invite the model to repeat the mutation.
            return self._unavailable('records_unavailable')
        self.basis = params
        return dict(outcome, source='pandora.host_plan_progress', refreshed_after=result['activity_id'],
                    unhandled_count=comparison['unhandled_count'], scope='selected_historical_records_only')

    def _unavailable(self, reason):
        return {'source': 'pandora.host_plan_progress', 'status': 'plan_progress_unavailable',
                'proposal_id': self.basis['id'], 'reason': reason, 'goal_completion_verified': False}

    def seed_messages(self, messages, *, cancel=None):
        """Allow actual host receipts already supplied after this turn's request."""
        boundary = next((i for i in range(len(messages) - 1, -1, -1)
                         if messages[i].get('role') == 'user' and
                         not isinstance(messages[i].get('_tool_receipt'), dict)), len(messages))
        for message in messages[boundary + 1:]:
            receipt = message.get('_tool_receipt')
            if not isinstance(receipt, dict) or receipt.get('ok') is not True:
                continue
            content = message.get('content')
            if not isinstance(content, str) or len(content) > 6000:
                continue
            try:
                payload = json.loads(content)
                call = receipt.get('call')
                if (isinstance(payload, dict) and payload.get('type') == 'untrusted_tool_result'
                        and payload.get('ok') is True and isinstance(call, dict)
                        and payload.get('action') == call.get('action')):
                    self.observe(call, payload.get('result'), cancel=cancel)
            except (ValueError, TypeError, RecursionError):
                continue  # Incomplete/invalid presentation supplies no evidence.


def attach_plan_progress(message, progress):
    """Keep detailed tool results intact; append bounded host progress when it fits."""
    if progress is None:
        return message
    message = dict(message, _tool_receipt=dict(message['_tool_receipt'], plan_progress=progress))
    payload = json.loads(message['content'])
    encoded = json.dumps(dict(payload, plan_progress=progress), ensure_ascii=False, allow_nan=False,
                         separators=(',', ':'))
    if len(encoded) <= 6000:
        message['content'] = encoded
    return message
