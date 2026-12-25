"""Authored task briefs and checklists over existing versioned work records.

Assessments remain judgments. Evidence is resolved by the host against the same
work item; neither a checklist nor a receipt expands permissions or proves all
of a project's semantics. Reads never create or reactivate a project.
"""
from copy import deepcopy
from datetime import datetime
import hashlib
import json


ASSESSMENTS = ('pending', 'met', 'unmet', 'uncertain')

# Shared by foreground projects and autonomous continuation. This is guidance,
# not an executable recipe or a host-authored design for a particular task.
PROJECT_ITERATION_GUIDE = (
    'Work toward the saved goal in small, checkable milestones. Keep brief.milestone as the current '
    'outcome and brief.next_step as the next concrete action. Use harness patch_task for changes and '
    'update_check for one existing criterion. Update after a meaningful check or change of direction. '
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


def brief_change_schema():
    return dict(brief_schema(), minProperties=1)


def check_change_schema():
    schema = checks_schema()['items']
    schema['required'] = ['id']
    schema['minProperties'] = 2
    del schema['properties']['criterion']
    schema['properties']['evidence_ids'].update(minItems=1,
        description='Append task-bound activity IDs. Already linked IDs are retained once.')
    return schema


def goal_digest(row):
    scope = {key: row.get(key, '') for key in ('goal', 'project_id', 'workflow_id')}
    return hashlib.sha256(json.dumps(scope, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _plan(row):
    brief = row.get('brief') or {}
    return brief.get('milestone'), brief.get('next_step')


def _editor(row):
    editor = row.get('last_editor', row.get('source'))
    if editor in ('agent', 'user') and row.get('source', editor) == editor:
        return editor


def _valid_plan_stamp(stamp):
    editor, saved_at = stamp
    if not editor or not isinstance(saved_at, str):
        return False
    try:
        return datetime.fromisoformat(saved_at.replace('Z', '+00:00')).tzinfo is not None
    except ValueError:
        return False


def plan_stamp(row, revision, *, cached=None):
    """Trace the exact plan back to its edit. A task's last editor may only have paused it."""
    fallback = ('user', row.get('brief_saved_at', '')) if row.get('brief_author') == 'user' else ('unknown', '')
    plan, scope = _plan(row), goal_digest(row)
    current = row
    while True:
        number = current['revision']
        if cached and cached[:2] == (number, current.get('updated_at')):
            return cached[2]
        if (type(number) is not int or number < 1 or current.get('restored_from_revision')
                or current.get('brief_goal_sha256') != scope
                or goal_digest(current) != scope):
            return fallback
        prior = revision(number - 1) if number > 1 else {}
        if prior is None or not isinstance(prior.get('brief', {}), dict):
            return fallback
        stamp = current.get('brief_author'), current.get('brief_saved_at')
        if _plan(prior) != plan:
            editor = _editor(current)
            if stamp == (None, None):
                stamp = editor, current.get('updated_at')
            return stamp if stamp[0] == editor and _valid_plan_stamp(stamp) else fallback
        previous = prior.get('brief_author'), prior.get('brief_saved_at')
        # The first rollout copied the preceding card editor and time onto
        # unchanged, unstamped plans. Only cross that exact transition.
        if stamp != previous and not (previous == (None, None) and _valid_plan_stamp(stamp)
                and stamp == (_editor(prior), prior.get('updated_at'))):
            return fallback
        current = prior


def _validate(key, schema, value):
    from jsonschema import Draft202012Validator
    error = next(Draft202012Validator(schema).iter_errors(value), None)
    if error:
        pointer = '/'.join(map(str, error.path))
        raise ValueError(f'{key}/{pointer}: {error.message}')


def patch_fields(row, changes, check_change):
    """Merge into the saved, unabridged record without re-stamping stale content."""
    if (changes is None) == (check_change is None):
        raise ValueError('Supply exactly one brief change or checklist change.')
    key = 'brief' if changes is not None else 'checks'
    if row.get(key) and row.get(key + '_goal_sha256') != goal_digest(row):
        raise ValueError(f'Task scope changed. Review the full {key} and use save_task before patching it.')
    if changes is not None:
        _validate('changes', brief_change_schema(), changes)
        return {'brief': {**row.get('brief', {}), **changes}}
    _validate('check_change', check_change_schema(), check_change)
    checks = deepcopy(row.get('checks', []))
    for entry in checks:
        if entry['id'] == check_change['id']:
            evidence = entry.get('evidence_ids', [])
            entry.update(check_change)
            if 'evidence_ids' in check_change:
                entry['evidence_ids'] = list(dict.fromkeys(evidence + check_change['evidence_ids']))
            return {'checks': checks}
    raise ValueError('Choose an existing check ID from this task.')


def validate_fields(row, fields, old, *, source, lookup, restoring=False):
    """Validate authored content and stamp its scope; never accept claimed proof."""
    for key, schema in (('brief', brief_schema()), ('checks', checks_schema())):
        if key not in fields:
            continue
        _validate(key, schema, fields[key])
        row[key] = deepcopy(fields[key])
        row[key + '_goal_sha256'] = goal_digest(row)
    # Checklist and status edits must not make an older plan look new.
    # The author and timestamp come from the host, never from tool input.
    plan = _plan(row)
    if not any(plan):
        row.pop('brief_saved_at', None)
        row.pop('brief_author', None)
    elif restoring or plan != _plan(old or {}):
        from .memory import _now
        # A user choosing an earlier plan is explicit even when it matches.
        # An agent restoring past text cannot claim it as its own.
        row.update(brief_saved_at=_now(), brief_author='unknown' if restoring and source == 'agent' else source)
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


def fresh_receipt(row):
    """A completed, non-replayed host call. Callers still check scope and typed evidence."""
    from .workspace_run_history import _host_receipt
    call = _host_receipt(row)
    if not call or not isinstance(row.get('id'), str) or not row['id'] or row.get('status') != 'completed':
        return None
    _, receipt = call
    data = receipt.get('result')
    data = data if isinstance(data, dict) else {}
    if (receipt.get('ok') is not True or data.get('ok') is False
            or any(r.get(k) for r in (receipt, data) for k in (
                'uncertain', 'replayed', 'reused', 'no_new_evidence', 'error', 'failure', 'truncated'))
            or isinstance(data.get('run'), dict) and data['run'].get('replayed')):
        return None
    return call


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
            or mode in {'status', 'logs', 'observe', 'interact', 'test', 'replay'} and run.get('status_observed') is True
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
    if row.get('project_id'):
        value['project_id'] = row['project_id']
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
    if brief.get('milestone') or brief.get('next_step'):
        value['brief_saved_at'] = row.get('brief_saved_at', '')
        value['brief_author'] = row.get('brief_author', 'unknown')
    if value['brief'] != brief:
        value['brief_excerpt'] = True
    pending = [entry for entry in status['items'] if not entry['supported']]
    unresolved = []
    for entry in pending[:4]:
        check = {'id': entry['id'], 'criterion': excerpt(entry['criterion'], 220), 'state': entry['state']}
        if entry['state'] not in {'scope_changed', 'input_changed'}:
            linked = list(dict.fromkeys(r['status'] for r in entry['evidence'] if r['usable']))
            if linked:
                check['linked'] = linked
        unresolved.append(check)
    value['checklist'] = {'total': status['total'], 'supported': status['supported'], 'scope_changed': status['scope_changed'],
                          'unresolved': unresolved, 'omitted': max(0, len(pending)-4)}
    value['update'] = (
        'Scope changed. Treat affected notes as history. Check the current request before reusing them. '
        'To replace a stale section, review it in full before save_task.'
        if value['brief_scope_changed'] or status['scope_changed'] else
        'Use patch_task for changed brief fields or update_check for one check. Never copy excerpts back.')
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
        {key: value[key] for key in ('task_id', 'project_id', 'revision', 'status', 'brief', 'read_full', 'requirements_read')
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
