"""Durable public drafts from completed skill primitives, fenced by their parent.

Children are terminal output records, not new autonomous cycles. Only the host
runner calls this module; it cannot turn arbitrary nested text into a draft.
"""
from copy import deepcopy
import json
import math
import hashlib
import re
import time
import uuid

from .modification_log import COMMIT_LOCK

PUBLIC_DRAFT_ACTIONS = frozenset({'write_draft', 'image_draft'})
ORIGIN = 'workflow_output'


def _check(cancel):
    if cancel is not None and cancel.is_set():
        raise RuntimeError('Workflow draft persistence cancelled.')


def _parent(conn, identifier, token, index, step):
    from .memory import _rows
    from .local_skills import validate_skill_steps
    if type(index) is not int or not 0 <= index < 4:
        raise ValueError('Invalid workflow step index.')
    validate_skill_steps([step])
    if step['action'] not in PUBLIC_DRAFT_ACTIONS:
        raise ValueError('Only explicit draft primitives enter the draft library.')
    rows = _rows(conn, 'MATCH(a:Activity {id:$id}) RETURN a.payload AS payload', {'id': identifier})
    if not rows: raise ValueError('Workflow parent no longer exists.')
    parent = json.loads(rows[0]['payload'])
    if parent['status'] != 'running' or not token or parent['run_token'] != token:
        raise ValueError('Workflow parent is paused, terminal or has a stale run token.')
    if (parent.get('plan') or {}).get('action') != 'run_skill':
        raise ValueError('A draft output requires a running skill parent.')
    progress = parent.get('result') or {}
    steps = progress.get('resolved_steps', [])
    if not isinstance(steps, list) or index >= len(steps) or steps[index] != step:
        raise ValueError('Draft primitive differs from the saved workflow step.')
    return parent, progress


def _existing(conn, parent, progress, index):
    from .memory import _rows
    from .drafts import _draft
    link = (progress.get('workflow_drafts') or {}).get(str(index))
    if link is None: return None
    expected = uuid.uuid5(uuid.NAMESPACE_URL, f'pandora.workflow-draft:{parent["id"]}:{index}').hex
    if not isinstance(link, dict) or link.get('id') != expected:
        raise ValueError('Invalid saved workflow draft reference.')
    rows = _rows(conn, 'MATCH(a:Activity {id:$id}) RETURN a.payload AS payload', {'id': expected})
    if not rows:
        raise ValueError('The previously saved workflow draft was removed; it will not be recreated.')
    child = json.loads(rows[0]['payload']); draft = _draft(child)
    context = child.get('context') or {}
    if (not draft or draft['sha256'] != link.get('sha256') or context.get('origin') != ORIGIN
            or context.get('parent_activity_id') != parent['id'] or context.get('workflow_step') != index
            or child['plan']['action'] != progress['resolved_steps'][index]['action']
            or child['plan']['parameters'] != progress['resolved_steps'][index]['parameters']):
        raise ValueError('Saved workflow draft identity or content changed.')
    return deepcopy(child['result'])


def load_workflow_draft(memory, parent_id, run_token, index, step, *, cancel=None):
    """Resume an already committed output without rerunning or resurrecting it."""
    _check(cancel)
    with memory._operation() as conn:
        parent, progress = _parent(conn, parent_id, run_token, index, step)
        result = _existing(conn, parent, progress, index)
    _check(cancel)
    return result


def draft_reference(result):
    # The result hash is returned by persistence, never taken from model text.
    return {'id': result['activity_id'], 'sha256': result['workflow_draft_sha256']}


def export_workflow_draft(memory, parent_id, run_token, index, step, *, storage_budget=None, cancel=None):
    """Resolve a prior output only inside its current frozen workflow, then export."""
    from .memory import _rows
    from .local_skills import validate_skill_steps
    from .drafts import export_draft
    _check(cancel)
    with COMMIT_LOCK:
        with memory._operation() as conn:
            rows = _rows(conn, 'MATCH(a:Activity {id:$id}) RETURN a.payload AS payload', {'id': parent_id})
            if not rows: raise ValueError('Workflow parent no longer exists.')
            parent = json.loads(rows[0]['payload'])
            progress = parent.get('result') or {}
            steps = validate_skill_steps(progress.get('resolved_steps'))
            if (type(index) is not int or not 0 <= index < len(steps) or steps[index] != step
                    or type(progress.get('next_step')) is not int or progress['next_step'] != index):
                raise ValueError('Export differs from the current saved workflow step.')
            if step['action'] != 'export_draft' or set(step['parameters']) != {'from_step'}:
                raise ValueError('A workflow output export requires only from_step.')
            source = step['parameters']['from_step']
            parent, progress = _parent(conn, parent_id, run_token, source, steps[source])
            draft = _existing(conn, parent, progress, source)
            completed = progress.get('results')
            if (draft is None or not isinstance(completed, list) or len(completed) != index
                    or not isinstance(completed[source], dict)
                    or completed[source].get('action') != steps[source]['action']
                    or completed[source].get('draft_id') != draft['activity_id']):
                raise ValueError('The referenced workflow draft step has not completed.')
        _check(cancel)
        # Keep the commit fence while the existing exporter rechecks the record,
        # reserves bytes and writes/reuses its fixed path. No nested graph calls.
        return export_draft(memory, draft['activity_id'], storage_budget=storage_budget, cancel=cancel)


def workflow_export_receipt(step, result):
    """Retain full typed export evidence instead of a possibly clipped excerpt."""
    if step.get('action') != 'export_draft' or set(step.get('parameters') or {}) != {'from_step'}:
        return {}
    from .drafts import draft_outcome
    outcome = draft_outcome({'action': 'export_draft', 'parameters': {'id': result.get('id')}}, result)
    if not outcome or outcome['status'] == 'draft_evidence_unavailable':
        raise ValueError('Workflow export did not return a valid completion receipt.')
    return {'exported_draft': outcome}


def persist_workflow_draft(memory, parent_id, run_token, index, step, result, *, cancel=None, now=None):
    """Atomically save a terminal child and its parent reference exactly once."""
    from .memory import _rows, _now
    from .drafts import _draft
    from .reflection import validate_plan
    _check(cancel)
    now = time.time() if now is None else now
    if type(now) not in (int, float) or not math.isfinite(now) or now < 0:
        raise ValueError('Invalid workflow draft timestamp.')
    if not isinstance(result, dict): raise ValueError('Draft result must be an object.')
    params = step['parameters']; action = step['action']
    if action == 'write_draft':
        if result.get('title') != params.get('title'):
            raise ValueError('Draft title differs from the executed primitive.')
        if 'text' in params and result.get('text') != params['text']:
            raise ValueError('Draft text differs from the executed primitive.')
    elif action == 'image_draft' and result.get('prompt') != params.get('prompt'):
        raise ValueError('Image prompt differs from the executed primitive.')
    with COMMIT_LOCK, memory._operation(write=True) as conn:
        _check(cancel)
        parent, progress = _parent(conn, parent_id, run_token, index, step)
        existing = _existing(conn, parent, progress, index)
        if existing is not None:
            # The existing record is immutable; changed replay output is an error.
            for key in ('title', 'text', 'prompt', 'revises', 'revises_sha256', 'from_skill_result', 'source_sha256'):
                if existing.get(key) != result.get(key):
                    raise ValueError('A repeated workflow step produced different draft content.')
            return existing
        if type(progress.get('next_step')) is not int or progress.get('next_step') != index:
            raise ValueError('Only the current workflow step may create an output.')
        identifier = uuid.uuid5(uuid.NAMESPACE_URL, f'pandora.workflow-draft:{parent_id}:{index}').hex
        if _rows(conn, 'MATCH(a:Activity {id:$id}) RETURN a.id AS id', {'id': identifier}):
            raise ValueError('Workflow output identity already exists without its parent reference.')
        stamp = _now()
        output = deepcopy(result)
        output.update(activity_id=identifier, stored_as='activity_result', provenance='assistant_generated_unverified')
        plan = validate_plan({'intent': 'Preserve an executed workflow draft', 'action': action,
            'parameters': params, 'appraisal': {}, 'summary': 'Saved a workflow draft in the local library.'})
        context = {key: value for key, value in (parent.get('context') or {}).items()
                   if key in {'session_id', 'speaker_id', 'prompt_id'}}
        context.update(origin=ORIGIN, parent_activity_id=parent_id, workflow_step=index,
                       skill_id=parent['plan']['parameters']['id'], revision=parent['plan']['parameters']['revision'])
        child = {'id': identifier, 'status': 'completed', 'step': 1, 'result': output, 'plan': plan,
            'context': context, 'run_token': '', 'created_at': stamp, 'updated_at': stamp,
            'created_epoch': float(now), 'updated_epoch': float(now), 'started_epoch': float(now),
            'attempts': [], 'manual': parent['manual'], 'reason': '', 'provenance': 'assistant_generated_unverified'}
        draft = _draft(child)
        if draft is None: raise ValueError('Workflow output does not satisfy the public draft contract.')
        if 'source_sha256' in params and draft['sha256'] != params['source_sha256']:
            raise ValueError('Copied workflow draft does not match its pinned source hash.')
        output['workflow_draft_sha256'] = draft['sha256']
        updated = deepcopy(parent)
        updated['result'].setdefault('workflow_drafts', {})[str(index)] = draft_reference(output)
        updated.update(updated_at=stamp, updated_epoch=float(now))
        _check(cancel)
        memory._save_activity(conn, child)
        memory._save_activity(conn, updated)
        _check(cancel)
        return deepcopy(output)


def saved_workflow_drafts(call, result):
    """Small routing evidence from host-created links, not nested model prose."""
    if (not isinstance(call, dict) or call.get('action') != 'run_skill' or not isinstance(result, dict)
            or result.get('status') != 'completed'):
        return []
    parent_id = result.get('activity_id'); progress = result.get('result'); params = call.get('parameters') or {}
    if (not isinstance(parent_id, str) or not re.fullmatch('[a-f0-9]{32}', parent_id)
            or not isinstance(progress, dict) or progress.get('skill_id') != params.get('id')
            or progress.get('revision') != params.get('revision')):
        return []
    steps, completed, links = progress.get('resolved_steps'), progress.get('results'), progress.get('workflow_drafts')
    count = progress.get('next_step')
    if (not isinstance(steps, list) or not 1 <= len(steps) <= 4 or not isinstance(completed, list)
            or type(count) is not int or not 0 <= count <= len(steps) or len(completed) != count
            or not isinstance(links, dict) or not 1 <= len(links) <= 4):
        return []
    rows = []
    for key, link in sorted(links.items()):
        if not isinstance(key, str) or key not in {'0', '1', '2', '3'} or int(key) >= count: return []
        index = int(key); step = steps[index]; entry = completed[index]
        if not isinstance(step, dict) or not isinstance(entry, dict): return []
        action = step.get('action'); arguments = step.get('parameters') or {}
        if action not in PUBLIC_DRAFT_ACTIONS or not isinstance(arguments, dict): return []
        identifier = uuid.uuid5(uuid.NAMESPACE_URL, f'pandora.workflow-draft:{parent_id}:{index}').hex
        if (not isinstance(link, dict) or set(link) != {'id', 'sha256'} or link.get('id') != identifier
                or entry.get('action') != action or entry.get('draft_id') != identifier): return []
        text = arguments.get('text' if action == 'write_draft' else 'prompt')
        digest = hashlib.sha256(text.encode('utf-8')).hexdigest() if isinstance(text, str) else arguments.get('source_sha256')
        if not isinstance(digest, str) or not re.fullmatch('[a-f0-9]{64}', digest) or link['sha256'] != digest: return []
        title = arguments.get('title', 'Image prompt')
        if not isinstance(title, str) or len(title) > 120: return []
        rows.append({'id': identifier, 'title': title, 'kind': action, 'sha256': digest})
    return rows


def saved_workflow_exports(call, result):
    """Verify export evidence against the same completed run's public outputs."""
    drafts = {row['id']: row for row in saved_workflow_drafts(call, result)}
    if not drafts: return []
    progress = result['result']; rows = []
    from .drafts import draft_outcome
    for index, entry in enumerate(progress['results']):
        step = progress['resolved_steps'][index]
        if step.get('action') != 'export_draft' or set(step.get('parameters') or {}) != {'from_step'}: continue
        source = step['parameters']['from_step']
        if type(source) is not int or not 0 <= source < index: return []
        link = progress['workflow_drafts'].get(str(source)) or {}
        draft = drafts.get(link.get('id')); outcome = entry.get('exported_draft')
        if (not draft or entry.get('action') != 'export_draft' or not isinstance(outcome, dict)
                or outcome.get('draft_id') != draft['id'] or outcome.get('sha256') != draft['sha256']
                or outcome.get('status') not in {'draft_exported', 'draft_export_reused'}): return []
        observed = {'id': draft['id'], 'path': outcome.get('path'), 'bytes': outcome.get('bytes'),
            'sha256': outcome['sha256'], 'reused': outcome['status'] == 'draft_export_reused',
            'published': False, 'format': 'text/plain; charset=utf-8'}
        verified = draft_outcome({'action': 'export_draft', 'parameters': {'id': draft['id']}}, observed)
        if verified != outcome: return []
        rows.append(outcome)
    return rows
