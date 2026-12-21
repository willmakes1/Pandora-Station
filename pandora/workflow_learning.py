"""Recognize repeated, checked local sequences. A suggestion is never installed or run."""
from __future__ import annotations

from hashlib import sha256
import json
import re

from .harness_store import validate_workflow
from .workspace_run_history import _host_receipt
from .workspace_sequences import _failure, _resolve_step, review_checkpoint, validate_sequence_payload


_LOCAL = {'list', 'read', 'read_lines', 'list_artifacts', 'inspect_artifact',
          'audit_project', 'geometry_check', 'browser_test'}
_OPTIONS = {'area', 'kind', 'view', 'start_line', 'offset', 'limit', 'content_limit', 'content_offset'}
_CHECKS = {'audit_project', 'geometry_check', 'browser_test'}


def _checked(snapshot, steps):
    """Execution alone is insufficient. The last operation must have checked something."""
    end = snapshot.get('checkpoint_result') or {}
    receipt = end.get('receipt') or {}
    operation = steps[-1]['operation']
    if (len(steps) < 2 or snapshot.get('completed_steps') != len(steps)
            or snapshot.get('total_steps') != len(steps) or snapshot.get('remaining_steps') != 0
            or end.get('step') != len(steps) or end.get('status') != 'completed'
            or end.get('operation') != operation or receipt.get('operation') != operation
            or receipt.get('ok') is not True or _failure(receipt) or review_checkpoint(receipt)):
        return False
    result = receipt.get('result') or {}
    if operation == 'research':
        return (json.loads(steps[-1]['payload'])['mode'] == 'verify'
                and result.get('arithmetic_reproducible') is True and result.get('inputs_current') is True)
    return operation in _CHECKS and any(
        row.get('passed') is True or row.get('checks_passed') is True
        for row in (receipt, result) if isinstance(row, dict))


def _draft(plan):
    """Retain operation structure and checked links; expose project data as inputs.

    Fail closed on unrecognized options. Never capture source, logs, executable
    commands, URLs, arbitrary pointer names, selectors, or the sequence label.
    """
    nodes, inputs = [], {}
    for i, step in enumerate(plan['steps']):
        operation = step['operation']
        params = _resolve_step(step, i, plan['steps'])
        nested = operation == 'research'
        if not nested and operation not in _LOCAL:
            return None
        data = json.loads(params['payload']) if nested else params
        if nested and data['mode'] not in ('read', 'rank', 'verify'):
            return None
        bindings = {}
        for key in sorted(data):
            field = 'payload.' + key if nested else key
            reference = step.get('bindings', {}).get(field)
            if reference:
                pointer = reference['pointer']
                if key == 'path' and not re.fullmatch(
                        r'/(?:result/)?(?:(?:entries|artifacts|files|rows)/[0-9]+/|frame/)?path', pointer):
                    return None
                bindings[field] = dict(source='receipt', node=f"step_{reference['step']}", pointer=pointer)
                continue
            if key in _OPTIONS or key in ('operation', 'mode'):
                continue
            if key == 'path':
                placeholder = {'geometry_check': 'shape.stl', 'browser_test': 'index.html'}.get(operation, 'input.txt')
            elif nested and key in ('task_id', 'id', 'expected_revision', 'policy'):
                if key == 'expected_revision':
                    placeholder = 1
                elif key == 'policy':
                    # Keep only the operation's declared enums. Do not copy
                    # budgets, time settings or any original economic data.
                    placeholder = dict(method=data[key]['method'], metric=data[key]['metric'],
                                       max_price_age_seconds=1, max_evidence_age_seconds=1)
                else:
                    placeholder = 'workspace' if key == 'task_id' else 'record'
            else:
                return None
            # Equal literals of the same role stay linked, even across nodes.
            # Neither literals nor hashes of them leave this temporary map.
            group = inputs.setdefault(key, {})
            label = key if key != 'id' else 'record_id'
            identity = json.dumps(data[key], sort_keys=True, allow_nan=False)
            if identity not in group:
                group[identity] = label if not group else f'{label}_{len(group)+1}'
            bindings[field] = dict(source='inputs', pointer='/' + group[identity])
            data[key] = placeholder
        if nested:
            params['payload'] = json.dumps(data, separators=(',', ':'), sort_keys=True, allow_nan=False)
        nodes.append(dict(id=f'step_{i+1}', kind='operation', parameters=params, bindings=bindings))
        if i+1 in plan['checkpoints'] and i+1 < len(plan['steps']):
            nodes.append(dict(id=f'review_{i+1}', kind='checkpoint'))
    edges = [dict(source=a['id'], target=b['id']) for a, b in zip(nodes, nodes[1:])]
    graph = validate_workflow(dict(start=nodes[0]['id'], nodes=nodes, edges=edges))
    fingerprint = sha256(json.dumps(graph, sort_keys=True, allow_nan=False).encode()).hexdigest()[:16]
    labels = [step['operation'].replace('_', ' ') if step['operation'] != 'research'
              else json.loads(step['payload'])['mode'] for step in plan['steps']]
    return dict(id='pattern_' + fingerprint, lifecycle='draft', graph=graph,
                title=f'{labels[0].capitalize()} → {labels[-1]}',
                description='Review the steps and enter fresh inputs. The final check passed on previous runs.')


def suggestion(rows):
    """Return one repeated draft from newest-first scoped activity rows, or None.

    Match one distinct start per completed sequence ID, including a later
    continuation. Status reads, partial runs and duplicate receipts add no votes.
    """
    completed, seen, groups = {}, set(), {}
    for row in rows:
        try:
            host = _host_receipt(row)
            if not host or row.get('status') != 'completed' or not row.get('id'):
                continue
            params, receipt = host
            if params['operation'] != 'action_sequence' or receipt.get('ok') is not True:
                continue
            plan = json.loads(params['payload'])
            if plan['mode'] not in ('start', 'continue'):
                continue
            snapshot = receipt['result']
            identifier = snapshot['id']
            if not identifier or identifier in seen:
                continue
            scope = (row.get('harness_work_item_id'), row.get('harness_agenda_id'))
            if snapshot['status'] == 'completed':
                completed.setdefault((scope, identifier), snapshot)
            if plan['mode'] != 'start' or (scope, identifier) not in completed:
                continue
            seen.add(identifier)
            if not _checked(completed[scope, identifier], plan['steps']):
                continue
            definition = _draft(validate_sequence_payload(plan))
            if not definition:
                continue
            group = groups.setdefault((scope, definition['id']), dict(definition=definition, activity_ids=[], repeats=0))
            if row['id'] not in group['activity_ids']:
                group['activity_ids'].append(row['id'])
                group['repeats'] += 1
        except (ValueError, KeyError, IndexError, TypeError, AttributeError, RecursionError):
            # A retired tool contract or malformed record cannot seed a draft.
            continue
    return max((item for item in groups.values() if item['repeats'] >= 2),
               key=lambda item: item['repeats'], default=None)
