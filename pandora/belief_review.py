"""Read-only comparisons between saved judgments and scoped observations.

Keep the original judgment and the evidence separately addressable. A changed
input, a newly visible field and a failed check have different implications.
None of these comparisons decides the author's conclusion or edits memory.
"""
from __future__ import annotations


def _pin(kind, record):
    return {'kind': kind, 'id': record['payload']['id'], 'revision': record.get('revision')}


def _available_field(state, candidate, cache):
    """A missing-field note might refer to this source. Check only exact paths."""
    review = candidate.get('review') or {}
    if review.get('state') != 'missing' or not review.get('fields'):
        return
    from .research_status import field_state
    from .research_views import _linked_source, _pointer
    from .research_workspace import _latest
    metadata = candidate.get('metadata') or {}
    key = metadata.get('source_evidence_id')
    if not isinstance(key, str):
        return
    source = _latest(state, 'evidence', key)
    value, status = _linked_source(source, metadata, cache)
    if status != 'available':
        return
    for index, pointer in enumerate(review['fields']):
        try:
            field = _pointer(value, pointer)
        except (ValueError, KeyError, IndexError, TypeError):
            continue
        if field_state(field) is None:
            # Do not put arbitrary source text in a host review. Pin the
            # author's field list by index even for very long JSON Pointers.
            return dict(reason='missing_field_present_in_linked_source', field_index=index,
                        evidence=_pin('evidence', source))


def _stale_observation(state, record, reasons):
    """Resolve the affected pin using the same freshness decision as coverage."""
    from .research_workspace import _latest

    if 'invalid_saved_freshness' in reasons:
        return dict(reason='stale_input', freshness='invalid_saved_freshness')
    affected = set(reasons)
    for pin in record.get('dependencies', ()):
        kind, key = pin['kind'], pin['id']
        if (f'changed_dependency:{kind}:{key}' in affected or
                pin.get('scope') == 'forecast' and f'changed_forecast_context:{key}' in affected or
                pin.get('scope') == 'cost' and f'changed_cost_context:{key}' in affected):
            current = _latest(state, kind, key)
            return dict(reason='changed_dependency' if current else 'missing_dependency',
                        pinned_revision=pin.get('revision'),
                        evidence=_pin(kind, current) if current else dict(kind=kind, id=key))
    return dict(reason='stale_input', freshness=reasons[0])


def research_review(state, stale, screens, source_cache):
    """Use cached source objects and newest comparable screens, never old pages."""
    from .limits_policy import working_memory_budget
    from .research_workspace import _latest, _timestamp

    limit = min(3, working_memory_budget().details)
    issues, items = set(), []
    for key, versions in state['records'].get('candidates', {}).items():
        record = versions[-1]
        candidate = record['payload']
        if ('candidates', key) in stale:
            continue
        problem = _available_field(state, candidate, source_cache)
        status, screen = screens.get(key, (None, None))
        if status == 'fail' and candidate.get('eligibility') == 'eligible':
            try:
                newer = _timestamp(screen.get('created_at')) > _timestamp(record.get('created_at'))
            except (ValueError, TypeError, OverflowError):
                newer = False
            if newer:
                problem = dict(reason='eligible_but_later_screen_failed', evidence=_pin('analyses', screen))
        if problem:
            issues.add(('candidates', key))
            if len(items) < limit:
                items.append(dict(_pin('candidates', record), **problem))

    for (kind, key), reasons in stale.items():
        record = _latest(state, kind, key)
        value = record['payload']
        if kind == 'candidates' and value.get('eligibility') not in ('eligible', 'ineligible') and not (
                (value.get('review') or {}).get('state') in ('reviewed', 'missing')):
            continue
        if kind == 'evidence' and not value.get('summary'):
            continue
        issues.add((kind, key))
        if len(items) >= limit:
            continue
        item = _pin(kind, record)
        if kind == 'assessments':
            item['candidate_id'] = value['candidate_id']
        items.append(dict(item, **_stale_observation(state, record, reasons)))

    # A copied summary on a replacement source is a prompt to compare both
    # records. Identical text alone does not tell us whether the claim changed.
    for key, versions in state['records'].get('evidence', {}).items():
        if len(versions) < 2 or ('evidence', key) in stale:
            continue
        old, current = versions[-2:]
        before, after = old['payload'], current['payload']
        if (after.get('summary') and before.get('summary') == after['summary']
                and before.get('caveats') == after.get('caveats')
                and any(before.get(k) != after.get(k) for k in ('content', 'source_sha256', 'library_pin'))):
            issues.add(('evidence', key))
            if len(items) < limit:
                items.append(dict(_pin('evidence', current), reason='unchanged_summary_on_changed_source',
                                  prior_revision=old.get('revision')))
    if not issues:
        return None, ()
    return dict(items=items, omitted=len(issues) - len(items),
                guidance='Recheck these conclusions before reuse. Compare the cited revisions and criteria. '
                         'A field or numeric check alone cannot settle eligibility. Keep unresolved claims uncertain.'), issues


def _source_fields(row, workspace):
    """Index only complete, current host projections. Do not parse source prose."""
    from .read_progress import page_delivery_eligible
    from .research_observations import research_read_observation
    from .research_status import field_state

    observed = research_read_observation(row['plan'], row['result'], include_payload=False)
    if (not observed or not page_delivery_eligible(row)
            or observed['coverage'].get('kind') != 'candidates'
            or observed['coverage'].get('unit') != 'records'
            or observed['task_id'] != workspace.get('task_id')
            or observed['workspace_revision'] != workspace.get('revision')
            or not observed['workspace_sha256'] or observed['workspace_sha256'] != workspace.get('workspace_sha256')):
        return
    result = row['result']['result']
    if result.get('view') != 'source' or result.get('projection_complete') is not True:
        return
    columns = {c['name']: c['pointer'] for c in result.get('columns', ()) if c['source'] == 'evidence'}
    by_id = {}
    for record in result['rows']:
        ref = (record.get('source') or {}).get('ref')
        source = result.get('sources', {}).get(ref)
        if (not source or record.get('source_status') != 'available' or source.get('stale_reasons') != []
                or record.get('stale_reasons') != [] or record.get('projection_omitted')):
            return
        by_id[record['id']] = {columns[name] for name, value in record['values'].items()
                               if name in columns and field_state(value) is None}
    if by_id:
        return set(columns.values()), by_id


def _finding_change(rows, plans, workspace, inspection):
    """A finding about one inspected page may not generalize to another."""
    from .research_progress import _visible_inspections
    from .project_brief import fresh_receipt
    if workspace.get('source') != 'host_task_binding':
        return
    previous = next((p['activity_id'] for p in plans if p.get('tentative_finding')
                     and p.get('read') == 'vm_research_read'), None)
    if not previous:
        return
    latest = rows[0]
    earlier = next((row for row in rows[1:] if row.get('id') == previous), None)
    visible = _visible_inspections(rows, inspection)
    if (not earlier or not visible.get(previous) or not visible.get(latest['id'])
            or not fresh_receipt(earlier) or not fresh_receipt(latest)
            or latest['result']['request_id'] == earlier['result']['request_id']):
        return
    before = _source_fields(earlier, workspace)
    after = _source_fields(latest, workspace)
    if not before or not after:
        return
    selected, prior = before
    unseen = selected.difference(*prior.values())
    for key, fields in after[1].items():
        # A new column on the same record, or one previously missing across
        # the entire sample. Another record's value cannot refute the first.
        added = fields - prior[key] if key in prior else fields & unseen
        if added:
            pointer = min(added)
            return dict(kind='tentative_finding', id=previous, evidence_activity_id=latest['id'],
                        candidate_id=key, reason='new_field_on_same_record' if key in prior else
                        'field_present_on_another_record',
                        **({'source_pointer': pointer} if len(pointer) <= 96 else {}))


def _check_change(rows, brief, agenda_id, eligibility):
    """Compare the newest check only with its nearest identical request."""
    from .inspection_continuity import same_objective
    from .project_brief import fresh_receipt
    from .project_experience import _CHECKS, project_events
    from .work_eligibility import assert_activity_eligible

    params, result = fresh_receipt(rows[0]) or ({}, {})
    if (params.get('operation') not in _CHECKS or not params.get('path') or result.get('path') != params['path']):
        return
    task = brief['task_id']
    for row in rows:
        context = row.get('context') or {}
        if (row.get('harness_work_item_id') != task
                or (row.get('harness_agenda_id') or context.get('working_agenda_id')) != agenda_id
                or context.get('working_agenda_id', agenda_id) != agenda_id
                or brief.get('project_id') and row.get('project_id') != brief['project_id']
                or not same_objective(context, task, brief.get('revision'))):
            return
        assert_activity_eligible(row, eligibility, source_refs=(task,))
        if row is rows[0] or (row.get('plan') or {}).get('parameters') != params:
            continue
        _, earlier = fresh_receipt(row) or ({}, {})
        if (earlier.get('session_id') != result['session_id'] or earlier.get('request_id') == result['request_id']
                or earlier.get('path') != params['path'] or earlier.get('area') != result.get('area')):
            return
        checks = project_events([rows[0], row])
        if (len(checks) != 2 or any(not event.complete or event.check is None for event in checks)
                or checks[0].operation != checks[1].operation or checks[0].check == checks[1].check):
            return
        return dict(kind=params['operation'], id=row['id'], reason='check_result_changed',
                    previously_passed=checks[0].check, evidence_activity_id=rows[0]['id'], passed=checks[1].check)


def task_review(rows, brief, agenda_id, eligibility, plans, workspace, inspection):
    """One advisory comparison scoped to the newest observed activity."""
    if (len(rows) < 2 or not brief.get('task_id') or brief.get('status') != 'in_progress'
            or brief.get('brief_scope_changed') or (brief.get('checklist') or {}).get('scope_changed')):
        return
    try:
        item = (_check_change(rows, brief, agenda_id, eligibility)
                or _finding_change(rows, plans, workspace, inspection))
    except (ValueError, TypeError, KeyError, AttributeError, RecursionError):
        return  # Incomplete legacy records cannot establish a comparison.
    if item:
        return dict(items=[item], omitted=0, guidance='Compare these activities before reusing the earlier result. '
                    'Revise the finding or checklist if warranted. Keep the claim scoped to what was checked.')
