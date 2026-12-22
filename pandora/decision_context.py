"""Compact host evidence for the next decision. Never a source of tool permissions."""
from __future__ import annotations

import json
import re


class NoEffectError(ValueError):
    """Raised only by a host precondition that failed before any operation ran."""

    def __init__(self, message, *, code, fields=(), options=()):
        super().__init__(message)
        self.code = code
        self.fields = tuple(fields)
        self.options = tuple(options)


_ID = re.compile(r'[A-Za-z0-9_./:@-]{1,160}')
_SOURCE = 'pandora.host.precondition'


def _request(row):
    plan = row.get('plan') or {}
    args = plan.get('parameters') or {}
    if plan.get('action') != 'mini_task' or not isinstance(args, dict):
        return {}, {}
    try:
        body = json.loads(args.get('payload') or '{}')
    except (TypeError, ValueError):
        return args, {}
    return args, body if isinstance(body, dict) else {}


def precondition_receipt(row, error):
    # Only an error from the directly invoked host operation is evidence of
    # zero effects. An identical child error after other steps is insufficient.
    args, body = _request(row)
    if not isinstance(error, NoEffectError) or args.get('operation') != 'research':
        return None
    if not body.get('mode') or not body.get('task_id'):
        return None
    options = [s for s in error.options if isinstance(s, str) and _ID.fullmatch(s)]
    request = {k: body[k] for k in ('mode', 'task_id', 'kind', 'expected_revision') if k in body}
    if request['mode'] == 'verify':
        request.setdefault('kind', 'rankings')
    return {'source': _SOURCE, 'effects': 'none', 'code': error.code,
            'fields': list(error.fields), 'saved_ids': options[:8],
            'more_ids': len(options) > 8,
            **({'current_revision': error.options[0]} if error.code == 'stale_revision'
                and error.options and type(error.options[0]) is int else {}),
            'request': request}


def precondition(row):
    result = row.get('result')
    value = result.get('tool_failure') if isinstance(result, dict) else None
    if (row.get('status') == 'failed' and isinstance(value, dict)
            and value.get('source') == _SOURCE and value.get('effects') == 'none'
            and value.get('code') and isinstance(value.get('request'), dict) and value['request'].get('task_id')
            and _request(row)[0].get('operation') == 'research'):
        return value
    return None


def first_miss(row, older):
    """Do not spend a full goal review on the first correctable lookup miss."""
    miss = precondition(row)
    if not miss:
        return False
    for prev in older:
        earlier = precondition(prev)
        if earlier and earlier['code'] == miss['code'] and earlier['request'] == miss['request']:
            return False
        if prev.get('status') == 'completed' and _request(prev)[0].get('operation') == 'research':
            result = prev.get('result') or {}
            data = result.get('result') if isinstance(result, dict) else None
            if (isinstance(data, dict) and data.get('task_id') == miss['request'].get('task_id')
                    and _request(prev)[1].get('mode') == miss['request'].get('mode') and result.get('ok') is True):
                break
    return True


def knowledge_topic(agenda, context):
    """Use unresolved work ahead of generic boilerplate in the lexical search."""
    text = agenda.get('text', '').strip()
    brief = context.get('project_brief') or {}
    if brief.get('brief_scope_changed') or not text:
        return text[:4096]
    pending = (brief.get('checklist') or {}).get('unresolved') or []
    # Leave most search terms available to the active objective. Never use
    # diagnostic messages, tool output, or another project's paths as a query.
    terms = re.findall(r'[^\W_]{4,}', str(pending[0].get('criterion', '')))[:3] if pending else []
    return ' '.join([*terms, text])[:4096]


def scoped_history(agenda, rows, brief=None):
    """Prefer durable card identity across agenda edits. Never mix two bound cards."""
    aid = agenda.get('id')
    if not aid or not agenda.get('text'):
        return rows
    def anchor(row):
        return row.get('harness_agenda_id') or (row.get('context') or {}).get('working_agenda_id')
    task = (brief or {}).get('task_id') or next((r['harness_work_item_id'] for r in rows
        if anchor(r) == aid and r.get('harness_work_item_id')), None)
    def related(row):
        card = row.get('harness_work_item_id')
        if task and card:
            return card == task
        if agenda.get('activity_id') and row.get('id') == agenda['activity_id']:
            return True
        if anchor(row):
            return anchor(row) == aid
        return not card and not task  # legacy, unbound agenda
    return [r for r in rows if related(r)]


def _later_observation(brief, bound, saved_at):
    """Use existing host observations only. A successful request alone proves nothing."""
    from .project_brief import evidence_observation, fresh_receipt
    from .work_eligibility import _before

    execution = brief.get('code_execution') or {}
    sources = set()
    for project in execution.get('projects', ()):
        if project.get('source_state') == 'observed' and project.get('source_revision'):
            sources.add((project.get('source_observation') or {}).get('activity_id'))
            run = project.get('run') or {}
            if (run.get('matches_observed_source') and run.get('status_observed')
                    and not run.get('historical_observation') and run.get('runtime') != 'editor'):
                sources.add(run.get('activity_id'))
                sources.add((run.get('frame') or {}).get('activity_id'))
    for row in bound:
        stamp = row.get('created_at')
        if (not row.get('id') or row.get('status') != 'completed'
                or row.get('harness_work_item_id') != brief['task_id']
                or not isinstance(stamp, str) or _before(stamp, saved_at)):
            continue
        _, receipt = fresh_receipt(row) or ({}, {})
        if not receipt:
            if (row.get('plan') or {}).get('action') != 'test_skill':
                continue
        else:
            if row['id'] in sources or receipt.get('workspace_changed') is True:
                return row['id']
            if receipt['operation'] not in ('verify_project', 'geometry_check', 'browser_test',
                                             'document_inspect', 'research'):
                continue
        fact = evidence_observation(row, brief['task_id'])
        if fact['usable'] and fact['status'] in ('checks_passed', 'saved_arithmetic_checked', 'inspected_output'):
            return row['id']


def reconcile_checkpoint(brief, bound):
    """Present earlier agent plans as history without rewriting the authored record."""
    if 'brief_saved_at' not in brief and 'brief_author' not in brief:
        return brief
    value = dict(brief)
    author = value.pop('brief_author', None)
    stamp = value.pop('brief_saved_at', None)
    plan = value.get('brief') or {}
    previous = {k: plan[k] for k in ('milestone', 'next_step') if plan.get(k)}
    if (not previous or not bound or author != 'agent' or not isinstance(stamp, str) or not stamp
            or value.get('brief_scope_changed') or (value.get('checklist') or {}).get('scope_changed')):
        return value
    later = _later_observation(value, bound, stamp)
    if later:
        value['brief'] = {k: v for k, v in plan.items() if k not in previous}
        value['previous_plan'] = dict(previous, newer_observation=later,
            meaning='Prefer newer evidence on conflicts. Keep unmet requirements.')
        if 'compare_to' in (value.get('code_execution') or {}):
            value['code_execution'] = {k: v for k, v in value['code_execution'].items() if k != 'compare_to'}
    return value


def decision_memory(agenda, context, rows, *, working_memory=None):
    """Rebuild observed facts and separately labelled tentative plans from saved activities."""
    brief = context.get('project_brief') or {}
    research = context.get('active_research') or {}
    if not agenda.get('id') or not agenda.get('text'):
        return {}
    value = {'agenda_id': agenda['id']}
    if brief.get('task_id'):
        value['work_item_id'] = brief['task_id']
    checks = brief.get('checklist') or {}
    if checks.get('total'):
        value['checks'] = {k: checks[k] for k in ('total', 'supported', 'scope_changed') if k in checks}
        value['checks']['unresolved'] = [r.get('id') for r in checks.get('unresolved', ())]
    if research.get('task_id'):
        value['workspace'] = {k: research[k] for k in ('task_id', 'revision') if k in research}
        progress = research.get('progress') or {}
        value['workspace'].update({k: progress[k] for k in ('stage', 'recent_result_ids') if k in progress})
    from .limits_policy import working_memory_budget
    budget = working_memory or working_memory_budget()
    calls = []
    for row in rows[:budget.details]:
        args, body = _request(row)
        if not args.get('operation'):
            continue
        miss = precondition(row)
        if body.get('task_id') and args['operation'] == 'research' and (
                research.get('task_id') and research['task_id'] != body['task_id']) and not miss:
            continue
        entry = {'operation': args['operation'], 'status': row.get('status')}
        if isinstance(body.get('mode'), str) and _ID.fullmatch(body['mode']):
            entry['mode'] = body['mode']
        result = row.get('result')
        if isinstance(result, dict) and isinstance(result.get('ok'), bool):
            entry['tool_ok'] = result['ok']
        if miss:
            entry['precondition'] = miss
        if calls and all(calls[-1].get(k) == v for k, v in entry.items()) and (
                set(calls[-1]) - {'activity_id', 'count'} == set(entry)):
            calls[-1]['count'] = calls[-1].get('count', 1) + 1
        # The most recent operation is live feedback even with summaries off.
        elif not calls or len(calls) < budget.conclusions:
            calls.append(dict(entry, activity_id=row['id']))
        else:
            break
    if (not context.get('user_updates') and not context.get('accepted_project_handoff')
            and not (context.get('question_state') or {}).get('parked_agenda_id')):
        from .inspection_continuity import prior_purposes
        plans = prior_purposes(rows[:budget.details], brief, agenda['id'], context.get('work_eligibility') or {},
                               limit=min(2, budget.conclusions), workspace=research)
        if plans:
            value['prior_inspections'] = plans
            value['task_revision'] = brief.get('revision')
            value['continuation'] = ('Prior purposes are questions. Findings are tentative. '
                                     'Use observed answers and revise on new evidence.')
        # Make room for readback by grouping routine receipts. Retain the
        # latest ID per operation and never collapse precondition failures.
        review = brief.get('decision_review') or {}
        if ((review.get('rechecked') or review.get('unchanged_reads') or review.get('unchanged_run_reads')
             or review.get('covered_files'))
                and not any(entry.get('precondition') for entry in calls)):
            distinct = {}
            for entry in calls:
                ident = (entry['operation'], entry.get('mode'), entry.get('status'), entry.get('tool_ok'))
                if ident in distinct:
                    kept = distinct[ident]
                    kept['count'] = kept.get('count', 1) + entry.get('count', 1)
                else:
                    distinct[ident] = entry
            calls = list(distinct.values())
    if calls:
        value['operations_newest_first'] = calls
    return value if calls or 'checks' in value or 'workspace' in value or 'prior_inspections' in value else {}


def reduce_recall(context):
    """Shed optional history before dropping current receipts or a source page."""
    from .code_execution_context import reduce_code_recall
    from .research_progress import reduce_research_recall
    reduced = context
    decision = context.get('decision_context') or {}
    if len(decision.get('prior_inspections', ())) > 1:
        reduced = dict(context, decision_context=dict(decision, prior_inspections=decision['prior_inspections'][:1]))
    brief = context.get('project_brief') or {}
    review = brief.get('decision_review') or {}
    if review.get('unchanged_reads') or review.get('unchanged_run_reads') or review.get('covered_files'):
        lean = {k: v for k, v in review.items()
                if k not in ('unchanged_reads', 'unchanged_run_reads', 'covered_files', 'guidance')}
        reduced = dict(reduced, project_brief=dict(brief, decision_review=lean))
    for key, field in ((None, 'knowledge_claims'), ('historical_recall', 'knowledge_claims'),
                       ('decision_context', 'operations_newest_first')):
        source = context if key is None else context.get(key)
        if not isinstance(source, dict):
            continue
        rows = source.get(field) or ()
        if isinstance(rows, list) and len(rows) > 1:
            if reduced is context:
                reduced = dict(context)
            if key is None:
                reduced[field] = rows[:1]
            else:
                reduced[key] = dict(reduced[key], **{field: rows[:1]})
    return reduce_research_recall(reduce_code_recall(reduced))
