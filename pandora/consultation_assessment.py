"""Host-selected evidence for an unscoped expert consultation.

This is a labeled projection, not a complete history or an authority source.
Graph reads share the job-creation transaction; no nested MemoryStore operations.
"""
from copy import deepcopy
import hashlib
import json
import math


def activity_evidence_sha256(activity):
    """Pin material evidence, excluding scheduling/replay timestamps and tokens."""
    value = {key: activity.get(key) for key in ('id', 'status', 'plan', 'result', 'reason')}
    encoded = json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(',', ':'))
    return hashlib.sha256(encoded.encode('utf-8')).hexdigest()


def runtime_evidence(state=None, storage=None):
    from .character_state import MOODS, NUMERIC_FIELDS
    result = {'presentation_state': {'available': False}, 'storage': {'available': False}}
    if state is not None:
        if not isinstance(state, dict) or state.get('mood') not in MOODS:
            raise ValueError('Invalid host presentation-state snapshot.')
        values = {}
        for key in NUMERIC_FIELDS:
            value = state.get(key)
            if (type(value) not in (int, float) or not math.isfinite(value)
                    or not (-1 if key == 'valence' else 0) <= value <= 1):
                raise ValueError('Invalid host presentation-state value.')
            values[key] = value
        result['presentation_state'] = dict(available=True, simulated=True,
            influence='presentation_only_not_factual_confidence', mood=state['mood'], **values)
    if storage is not None:
        if not isinstance(storage, dict) or any(type(storage.get(key)) is not bool for key in ('known', 'stale')):
            raise ValueError('Invalid host storage snapshot.')
        value = {'available': True, 'known': storage['known'], 'stale': storage['stale']}
        for key in ('quota_bytes', 'used_bytes', 'remaining_bytes'):
            number = storage.get(key)
            if key != 'quota_bytes' and (not storage['known'] or storage['stale']):
                value[key] = None
                continue
            if type(number) is not int or number < 0:
                raise ValueError('Invalid host storage byte count.')
            # A stale/unknown zero is not evidence that the disk is full.
            value[key] = number
        result['storage'] = value
    return result


def _outcome(activity):
    from .tool_outcomes import skill_outcome
    from .drafts import draft_outcome
    plan = activity.get('plan') or {}
    result = activity.get('result')
    if activity['status'] != 'completed': return None
    try:
        outcome = skill_outcome(plan, result, test_id=activity['id'])
        if outcome is None:
            if plan.get('action') == 'write_draft' and isinstance(result, dict):
                result = dict(result, activity_id=activity['id'], stored_as='activity_result')
            outcome = draft_outcome(plan, result)
        return outcome
    except (ValueError, TypeError, KeyError):
        return None


def capture_assessment(conn, runtime=None):
    from .memory import _rows
    result = deepcopy(runtime if runtime is not None else runtime_evidence())
    result['scope'] = ('Partial host projection. Agenda is preference, diagnostics/generated text are unverified. '
        'Activity completion alone proves neither passing tests nor finished queued work. '
        'Read exact activities/agenda with read_self for details; read_knowledge is external.')
    agenda = _rows(conn, 'MATCH (a:AgendaRevision) RETURN a.id AS id,a.text AS text,a.provenance AS provenance,'
                         'a.seq AS revision ORDER BY a.seq DESC LIMIT 1')
    if agenda:
        row = agenda[0]; text = row.pop('text')
        result['agenda'] = dict(row, text_excerpt=text[:600], text_complete=len(text) <= 600,
            text_sha256=hashlib.sha256(text.encode('utf-8')).hexdigest())
    else:
        result['agenda'] = {'present': False}
    rows = _rows(conn, "MATCH (a:Activity) WHERE a.status='completed' OR a.status='failed' "
        'RETURN a.payload AS payload ORDER BY a.updated_epoch DESC LIMIT 25')
    records = []
    omitted = {'read_self', 'read_skill', 'read_knowledge', 'wait', 'code_assist'}
    for row in rows[:24]:
        activity = json.loads(row['payload']); plan = activity.get('plan') or {}
        if plan.get('action') in omitted: continue
        record = {'id': activity['id'], 'action': plan.get('action'), 'activity_status': activity['status'],
                  'activity_evidence_sha256': activity_evidence_sha256(activity)}
        outcome = _outcome(activity)
        if outcome is not None:
            # Keep typed outcome semantics, not arbitrary user/model result text.
            record['outcome'] = outcome
        else:
            record['outcome_available'] = False
        if activity['status'] == 'failed':
            reason = str(activity.get('reason', ''))
            record.update(error_excerpt=reason[:240], error_complete=len(reason) <= 240,
                          error_provenance='untrusted_operation_diagnostic')
        records.append(record)
        if len(records) == 3: break
    result['recent_work'] = {'records': records, 'history_complete': False,
        'selection': 'Latest 3 substantive completed/failed operations within at most24recent terminal activities; reads/wait/expert requests omitted.',
        'window_examined': min(len(rows), 24), 'older_terminal_activities_exist': len(rows) > 24}
    return result
