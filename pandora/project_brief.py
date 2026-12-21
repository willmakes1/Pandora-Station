"""Authored task briefs and checklists over existing versioned work records.

Assessments remain judgments. Evidence is resolved by the host against the same
work item; neither a checklist nor a receipt expands permissions or proves all
of a project's semantics. Reads never create or reactivate a project.
"""
from copy import deepcopy
import hashlib
import json


ASSESSMENTS = ('pending', 'met', 'unmet', 'uncertain')

# Shared by foreground projects and autonomous continuation. This is guidance,
# not an executable recipe or a host-authored design for a particular task.
PROJECT_ITERATION_GUIDE = (
    'Work toward the saved goal in small, checkable milestones. Keep brief.milestone as the current '
    'outcome and brief.next_step as the next concrete action. Save them with harness save_task before '
    'substantial implementation, and update them after a meaningful check or change of direction. '
    'Prefer the simplest adequate method. For missing inputs work backward with harness plan; '
    'discover by output, drop unnecessary steps or switch methods if blocked. Build, '
    'inspect/test the saved result, then revise and check again as needed. Advance when the evidence '
    'supports it; revisit earlier work when new evidence requires it. Record unresolved questions '
    'and task-bound checklist observations without claiming a launch or file write proves success. '
    'Reuse saved files and current receipts; retrieve older detail only when needed. During tool '
    'selection decide only the next step, not the entire design or implementation. Keep summaries '
    'compact; generate complete code for one coherent component in its execution step.'
)


def brief_schema():
    return {'type': 'object', 'additionalProperties': False, 'properties': {
        'summary': {'type': 'string', 'description': 'Compact interpretation, not a replacement for the original goal.'},
        'milestone': {'type': 'string', 'description': 'Current checkable outcome; may be revised or revisited. Not a completion claim.'},
        'constraints': {'type': 'array', 'items': {'type': 'string'}},
        'next_step': {'type': 'string'},
        'open_questions': {'type': 'array', 'items': {'type': 'string'}}}}


def checks_schema():
    return {'type': 'array', 'items': {'type': 'object', 'additionalProperties': False,
        'required': ['id', 'criterion'], 'properties': {
            'id': {'type': 'string', 'pattern': '^[A-Za-z][A-Za-z0-9_-]{0,63}$'},
            'criterion': {'type': 'string', 'minLength': 1},
            'assessment': {'enum': list(ASSESSMENTS)},
            'note': {'type': 'string', 'description': 'Explain how the saved observation addresses this criterion.'},
            'evidence_ids': {'type': 'array', 'uniqueItems': True,
                'items': {'type': 'string', 'pattern': '^[A-Za-z0-9_-]{1,96}$'}}}}}


def goal_digest(row):
    scope = {key: row.get(key, '') for key in ('goal', 'project_id', 'workflow_id')}
    return hashlib.sha256(json.dumps(scope, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def validate_fields(row, fields, old, *, source, lookup):
    """Validate authored content and stamp its scope; never accept claimed proof."""
    from jsonschema import Draft202012Validator
    for key, schema in (('brief', brief_schema()), ('checks', checks_schema())):
        if key not in fields:
            continue
        error = next(Draft202012Validator(schema).iter_errors(fields[key]), None)
        if error:
            pointer = '/'.join(map(str, error.path))
            raise ValueError(f'{key}/{pointer}: {error.message}')
        row[key] = deepcopy(fields[key])
        row[key + '_goal_sha256'] = goal_digest(row)
    if 'checks' not in fields:
        return
    identifiers = [entry['id'] for entry in row['checks']]
    if len(identifiers) != len(set(identifiers)):
        raise ValueError('Checklist IDs must be unique within this task.')
    previous = {entry['id']: entry for entry in (old or {}).get('checks', [])}
    authors = dict((old or {}).get('check_authors') or {})
    current = {entry['id']: entry for entry in row['checks']}
    if source == 'agent':
        for identifier, entry in previous.items():
            if authors.get(identifier) == 'user' and (
                    identifier not in current or current[identifier]['criterion'] != entry['criterion']):
                raise ValueError('Only the user may remove or redefine a user-authored completion criterion.')
    row['check_authors'] = {identifier: (source if identifier not in previous or
        current[identifier]['criterion'] != previous[identifier]['criterion'] else authors.get(identifier, source))
        for identifier in current}
    for entry in row['checks']:
        entry.setdefault('assessment', 'pending')
        entry.setdefault('note', '')
        entry.setdefault('evidence_ids', [])
        for identifier in entry['evidence_ids']:
            receipt = lookup(identifier)
            if not receipt or receipt.get('harness_work_item_id') != row['id']:
                raise ValueError('Checklist evidence must reference observed activities bound to this task: ' + identifier)


def evidence_observation(activity, task_id):
    """Summarize fixed receipt fields, never stdout or agent-written assertions."""
    if not activity or activity.get('harness_work_item_id') != task_id:
        return {'status': 'unavailable', 'usable': False}
    if activity.get('status') != 'completed':
        return {'status': activity.get('status', 'unavailable'), 'usable': False}
    plan, result = activity.get('plan') or {}, activity.get('result') or {}
    if not isinstance(result, dict):
        return {'status': 'no_structured_observation', 'usable': False}
    if plan.get('action') == 'test_skill':
        from .tool_outcomes import skill_outcome
        observed = skill_outcome(plan, result, test_id=activity.get('id')) or {}
        passed = observed.get('status') == 'tests_passed'
        return {'status': 'checks_passed' if passed else 'checks_not_passed', 'usable': passed}
    if plan.get('action') != 'mini_task':
        return {'status': 'action_receipt_only', 'usable': False}
    operation = result.get('operation')
    if (operation != (plan.get('parameters') or {}).get('operation') or result.get('ok') is not True
            or any(result.get(key) for key in ('error', 'failure'))):
        return {'status': 'failed_or_mismatched', 'usable': False}
    if operation == 'document_inspect':
        from .document_verification import document_receipt
        try:
            document_receipt(result, plan.get('parameters') or {})
        except (ValueError, TypeError, KeyError):
            return {'status': 'checks_not_passed', 'operation': operation, 'usable': False}
        return {'status': 'inspected_output', 'operation': operation, 'usable': True}
    if operation == 'project':
        from .mini_task import task_outcome
        from .workspace_progress import coding_project_observation
        try:
            observed = coding_project_observation({'type': 'completed_tool_observation', 'ok': True,
                'call': plan, 'outcome': task_outcome(plan, result)}, {'result': result})
        except (ValueError, TypeError, KeyError):
            observed = None
        if observed is None:
            return {'status': 'failed_or_mismatched', 'operation': operation, 'usable': False}
        mode, run = observed['mode'], observed.get('run') or {}
        inspected = (mode == 'inspect' and observed.get('source_inspected') is True
            or mode in {'status', 'logs', 'observe', 'interact'} and run.get('status_observed') is True
            and (run.get('state') == 'running' or run.get('state') == 'exited' and run.get('exit_code') == 0)
            and (mode != 'logs' or run.get('logs_observed') is True))
        return {'status': 'inspected_output' if inspected else 'action_receipt_only',
                'operation': operation, 'usable': bool(inspected),
                'project_path': observed['project_path'],
                **({'source_revision': observed['source_revision']} if 'source_revision' in observed else {}),
                **({'run_id': run['run_id'], 'run_revision': run['revision']} if run else {}),
                **({'build_id': run['build_id']} if run.get('build_id') else {}),
                **({'frame': run['frame']} if run.get('frame') else {}),
                'meaning': 'Observed source or process output only; authored checklist assessment must cover the actual behavior.'}
    if operation in {'verify_project', 'geometry_check', 'browser_test'}:
        passed = result.get('passed') is True
        return {'status': 'checks_passed' if passed else 'checks_not_passed', 'operation': operation, 'usable': passed}
    # Inspection establishes an observation; the criterion's authored note is
    # still a judgment and cannot supersede current-file verification.
    if operation == 'research':
        from .research_tools import parse_request
        try:
            request = parse_request(operation, (plan.get('parameters') or {}).get('payload'))
        except (ValueError, TypeError):
            return {'status': 'failed_or_mismatched', 'operation': operation, 'usable': False}
        observed = result.get('result')
        if (result.get('execution_scope') != 'local_research_workspace' or not isinstance(observed, dict)
                or not request.get('task_id') or observed.get('task_id') != request['task_id']
                or observed.get('ok') is False or observed.get('error')):
            return {'status': 'failed_or_mismatched', 'operation': operation, 'usable': False}
        if request['mode'] == 'verify':
            analysis = request.get('kind') == 'analyses'
            identity_key, revision_key = ('record_id', 'record_revision') if analysis else ('ranking_id', 'ranking_revision')
            passed = (observed.get(identity_key) == request['id']
                      and type(observed.get(revision_key)) is int and observed[revision_key] > 0
                      and (not analysis or observed.get('record_kind') == 'analyses')
                      and observed.get('arithmetic_reproducible') is True
                      and observed.get('inputs_current') is True and observed.get('stale_reasons') == []
                      and observed.get('forecast_verified') is False)
            return {'status': 'saved_arithmetic_checked' if passed else 'checks_not_passed',
                    'operation': operation, 'usable': passed,
                    'meaning': 'Saved arithmetic and input freshness only; not source truth or forecast accuracy.'}
        if request['mode'] not in {'read', 'context'} or observed.get('found') is False:
            return {'status': 'action_receipt_only', 'operation': operation, 'usable': False}
        return {'status': 'inspected_output', 'operation': operation, 'usable': True}
    if operation in {'inspect_artifact', 'blender_inspect', 'read', 'read_lines'}:
        return {'status': 'inspected_output', 'operation': operation, 'usable': True}
    return {'status': 'action_receipt_only', 'operation': operation, 'usable': False}


def checklist_status(row, lookup):
    checks = row.get('checks') or []
    stale = bool(checks) and row.get('checks_goal_sha256') != goal_digest(row)
    superseded = {n['previous'] for n in (row.get('output_plan') or {}).get('steps', {}).values()
                  if n.get('previous')}
    superseded.update((row.get('output_plan') or {}).get('stale_checks', []))
    items = []
    for entry in checks:
        receipts = [dict(id=identifier, **evidence_observation(lookup(identifier), row['id']))
                    for identifier in entry.get('evidence_ids', [])]
        changed = any(r['id'] in superseded for r in receipts)
        supported = (not stale and not changed and entry.get('assessment') == 'met' and bool(entry.get('note', '').strip())
                     and bool(receipts) and all(r['usable'] for r in receipts))
        assessment = entry.get('assessment', 'pending')
        state = ('scope_changed' if stale else 'input_changed' if changed else 'supported_assessment' if supported else
                 'needs_evidence_or_review_note' if assessment == 'met' else assessment)
        items.append(dict(deepcopy(entry), evidence=receipts, supported=supported, state=state))
    return {'items': items, 'total': len(items), 'supported': sum(r['supported'] for r in items),
            'scope_changed': stale, 'ready': bool(items) and all(r['supported'] for r in items),
            'meaning': 'Authored assessments with task-bound observations; not an independent proof of subjective quality.'}


def require_checks(row, lookup):
    if not row.get('checks'):
        return
    status = checklist_status(row, lookup)
    if not status['ready']:
        missing = [entry['id'] for entry in status['items'] if not entry['supported']]
        raise ValueError('Completion checklist has unresolved or stale criteria: ' + ', '.join(missing) +
                         '. Review the saved outputs and link actual task-bound checks/inspections; a write alone is not verification.')


def projection(row, lookup, *, compact=False):
    """One shared task record for UI, planning, websites and later reuse."""
    brief = deepcopy(row.get('brief') or {})
    status = checklist_status(row, lookup)
    value = {'task_id': row['id'], 'revision': row['revision'], 'status': row['status'],
             'goal': row.get('goal', ''), 'brief': brief, 'checklist': status,
             'brief_scope_changed': bool(brief) and row.get('brief_goal_sha256') != goal_digest(row),
             'read_full': {'section': 'work_items', 'id': row['id']}}
    handoff = (row.get('work_provenance') or {}).get('coding_handoff_id')
    if handoff:
        value['requirements_read'] = {'section': 'activities', 'id': handoff, 'pointer': '/result/original_request'}
    if row.get('output_plan'):
        from .output_plan import describe
        value['plan'] = describe(row, compact=compact)
    if not compact:
        return value
    # Display bounds, not save limits. The complete version stays retrievable.
    def excerpt(text, limit):
        return text if len(text) <= limit else text[:limit] + '… [excerpt]'
    value.pop('goal')  # The exact active goal is already in the planner request.
    value['brief'] = {key: [excerpt(v, 160) for v in val[:4]] if isinstance(val, list)
                      else excerpt(val, 400 if key == 'summary' else 240) for key, val in brief.items()}
    if any(isinstance(val, list) and len(val) > 4 for val in brief.values()):
        value['brief_excerpt'] = True
    pending = [entry for entry in status['items'] if not entry['supported']]
    value['checklist'] = {'total': status['total'], 'supported': status['supported'], 'scope_changed': status['scope_changed'],
                         'unresolved': [{'id': entry['id'], 'criterion': excerpt(entry['criterion'], 220), 'state': entry['state']}
                                        for entry in pending[:4]], 'omitted': max(0, len(pending)-4)}
    value['update'] = 'mini_task harness save_task: brief/checks; keep summaries concise and full requirements in the goal.'
    return value


def conversation_context(memory, request, *, task_id='', history=None):
    """Read only the explicitly bound task; never import an unrelated agenda."""
    if not callable(getattr(type(memory), 'work_brief', None)):
        return {}
    kwargs = {'ident': task_id}
    if not task_id:
        agenda = memory.current_agenda()
        if not agenda.get('id') or agenda.get('text', '').strip() != request.strip():
            return {}
        kwargs = {'agenda_id': agenda['id']}
    value = memory.work_brief(**kwargs, compact=True)
    if value:
        from .code_execution_context import with_execution_context
        return with_execution_context(memory, value, history=history, agenda_id=kwargs.get('agenda_id', ''))
    # Newly accepted work has no model-authored brief yet. Supply its identity
    # so saving a first checkpoint updates this card rather than duplicating it.
    value = memory.work_brief(**kwargs)
    if not value:
        return {}
    from .code_execution_context import with_execution_context
    return with_execution_context(memory,
        {key: value[key] for key in ('task_id', 'revision', 'status', 'brief', 'read_full', 'requirements_read')
         if key in value},
        history=history, agenda_id=kwargs.get('agenda_id', ''))


def active_context(memory, agenda, *, history=None):
    if not agenda.get('id') or not agenda.get('text') or not callable(getattr(memory, 'work_brief', None)):
        return {}
    from .code_execution_context import with_execution_context
    return with_execution_context(memory, memory.work_brief(agenda_id=agenda['id'], compact=True),
                                  history=history, agenda_id=agenda['id'])


def guard_active_checks(memory):
    agenda = memory.current_agenda()
    if not agenda.get('id') or not callable(getattr(memory, 'work_brief', None)):
        return
    value = memory.work_brief(agenda_id=agenda['id'])
    if value and value['checklist']['total'] and not value['checklist']['ready']:
        missing = [entry['id'] for entry in value['checklist']['items'] if not entry['supported']]
        raise ValueError('Completion checklist needs review and task-bound evidence: ' + ', '.join(missing))
