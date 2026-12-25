"""Compact checkpoints derived from saved research, never new agent judgments."""
from collections import Counter
from copy import deepcopy
from datetime import datetime, timedelta, timezone
import hashlib
import json
import re


def saved_result_ids(state, kind, limit=3):
    """IDs belong to one record collection in the currently bound workspace."""
    from heapq import nlargest
    records = state['records'].get(kind, {})
    return nlargest(limit, records, key=lambda key: (records[key][-1].get('created_at', ''), key))


def result_directory(state):
    return {kind: saved_result_ids(state, kind) for kind in ('rankings', 'analyses')
            if state['records'].get(kind)}


def ranking_gaps(payload):
    """Count each exclusion code once per row. Never inline individual source IDs."""
    counts = Counter()
    for row in payload.get('skipped', []):
        codes = {reason.partition(':')[0] for reason in row.get('reasons', []) if isinstance(reason, str)}
        counts.update(sorted(code for code in codes if re.fullmatch('[a-z][a-z0-9_]{0,63}', code)))
    return dict(counts.most_common(8))


def _ranking_stale(state, row, now):
    if _record_stale_reasons(state, row, now):
        return True
    # A new record cannot invalidate an existing dependency pin. Both ranking
    # methods also depend on the full candidate and assessment populations.
    for kind in ('candidates', 'assessments'):
        pinned = {pin['id'] for pin in row.get('dependencies', ()) if pin['kind'] == kind}
        if pinned != state['records'][kind].keys():
            return True
    return False


def _stored_findings(state, max_chars=None, *, stale_ids=(), conflicts=(), review_ids=()):
    """Retain authored conclusions with exact record reads, never infer them."""
    selected = []
    for kind, fields in (
        ('candidates', ('eligibility', 'skip_reason')),
        ('assessments', ('candidate_id', 'status', 'skip_reason', 'rationale', 'evidence_ids')),
        ('evidence', ('summary', 'caveats')),
    ):
        for revisions in state['records'].get(kind, {}).values():
            record = revisions[-1]
            payload = record['payload']
            if kind == 'assessments' and payload.get('status') == 'superseded':
                continue
            if kind == 'candidates' and payload.get('eligibility') not in {'eligible', 'ineligible'}:
                continue
            values = {key: deepcopy(payload[key]) for key in fields if key in payload}
            if not values:
                continue
            row = dict(kind=kind, id=payload['id'], revision=record.get('revision'), values={})
            if (kind, payload['id']) in stale_ids:
                row['stale'] = True
            if (kind, payload['id']) in review_ids:
                row['needs_review'] = True
            if kind == 'assessments' and payload.get('candidate_id') in conflicts:
                row['conflicting_assessments'] = True
            row['read'] = {'mode': 'read', 'task_id': state.get('task', {}).get('id'),
                           'kind': kind, 'id': payload['id']}
            if record.get('revision'):
                row['read']['revision'] = record['revision']
            for key, value in values.items():
                if len(json.dumps(value, ensure_ascii=False)) <= 360:
                    row['values'][key] = value
                else:
                    row.setdefault('omitted_fields', []).append(key)
            # Keep citations as identities, without asserting that their contents
            # support the author's interpretation or remain fresh.
            if kind == 'candidates':
                citations = (payload.get('rules') or {}).get('evidence_ids') or []
                source = (payload.get('metadata') or {}).get('source_evidence_id')
                if source:
                    citations = list(dict.fromkeys([*citations, source]))
                if citations and len(json.dumps(citations)) <= 360:
                    row['evidence_ids'] = citations
            selected.append((record.get('created_at', ''), row))
    if not selected:
        return None
    from .limits_policy import limit_value, working_memory_budget
    if max_chars is None:
        max_chars = limit_value('research_context_chars')
    budget = working_memory_budget()
    result = {'source': 'saved_authored_records', 'rows': [], 'omitted_records': len(selected),
              'meaning': 'Saved judgments and citations, not independently verified facts. '
                         'Omitted text remains in each exact research record; use operation=research to read it.'}
    # Count each serialized row once. The initial omission count reserves at
    # least as many digits as the final one, even when a record doesn't fit.
    def size(value):
        return len(json.dumps(value, ensure_ascii=False, separators=(',', ':')))
    used = size(result)
    seen = set()
    for _, row in sorted(selected, key=lambda item: (
            not item[1].get('stale'), item[0], item[1]['id']), reverse=True):
        identity = (row['kind'], row['values'].get('candidate_id', row['id']))
        if identity in seen:
            continue
        seen.add(identity)  # Never substitute an older sibling to fit.
        key = 'rows'
        if len(result['rows']) >= budget.details:
            if len(result.get('compact', ())) >= budget.conclusions:
                break
            # Include only current authored labels or whole summaries with
            # their caveats. The work binding plus kind/id/revision pins a read.
            if row.get('stale') or row.get('conflicting_assessments') or row.get('needs_review'):
                continue
            if row['kind'] == 'evidence' and row.get('omitted_fields'):
                continue
            values = {name: value for name, value in row['values'].items()
                      if name in ('candidate_id', 'status', 'eligibility', 'summary', 'caveats')}
            if not values:
                continue
            row = dict(kind=row['kind'], id=row['id'], revision=row['revision'], values=values)
            key = 'compact'
        added = size(row) + (int(bool(result[key])) if key in result else len(',"compact":[]'))
        if max_chars is not None and used + added > max_chars:
            continue
        used += added
        result.setdefault(key, []).append(row)
        result['omitted_records'] -= 1
    return result


def reduce_research_recall(context):
    """Drop optional findings on prompt overflow without changing cached records."""
    active = context.get('active_research') or {}
    progress = active.get('progress') or {}
    findings = progress.get('saved_findings') or {}
    rows = findings.get('rows') or ()
    cited = {(item.get('kind'), item.get('id')) for item in (progress.get('belief_review') or {}).get('items', ())}
    keep = [row for i, row in enumerate(rows) if not i or row.get('stale') or row.get('conflicting_assessments')
            or row.get('needs_review') and (row.get('kind'), row.get('id')) in cited]
    omitted = len(rows) - len(keep) + len(findings.get('compact', ()))
    if not omitted:
        return context
    reduced = dict(findings, rows=keep, omitted_records=findings.get('omitted_records', 0) + omitted)
    reduced.pop('compact', None)
    return dict(context, active_research=dict(active, progress=dict(progress, saved_findings=reduced)))


def _source_field_inventory(state, max_chars=2000, *, source_states=None, source_cache=None):
    """Describe saved source structure without injecting its contents or claims.

    Calculated with the workspace summary cache, not on every inference. Null,
    empty, unavailable sources and fields absent from a valid source differ.
    """
    from .research_views import _linked_source
    cache = {} if source_cache is None else source_cache
    fields, unavailable = {}, {}
    available = linked = 0
    for revisions in state['records'].get('candidates', {}).values():
        candidate = revisions[-1]['payload']
        metadata = candidate.get('metadata') or {}
        identifier = metadata.get('source_evidence_id')
        if not isinstance(identifier, str):
            continue
        linked += 1
        source_rows = state['records'].get('evidence', {}).get(identifier)
        value, status = _linked_source(source_rows[-1] if source_rows else None, metadata, cache)
        if status == 'available' and not isinstance(value, dict):
            status = 'source_not_object'
        if status != 'available':
            if source_states is not None:
                source_states[candidate['id']] = status
            unavailable[status] = unavailable.get(status, 0) + 1
            continue
        if source_states is not None:
            source_states[candidate['id']] = status
        available += 1
        for name, value in value.items():
            counts = fields.setdefault(name, {'present': 0, 'nonempty': 0})
            counts['present'] += 1
            if value is not None and not (isinstance(value, (str, list, dict)) and not value):
                counts['nonempty'] += 1
    if not linked:
        return None
    result = {'source': 'saved_source_structure', 'linked_candidates': linked,
              'available_source_objects': available, 'unavailable_sources': unavailable,
              'fields': {}, 'omitted_fields': len(fields),
              'meaning': 'Saved structure only. Use source=evidence and JSON Pointers relative to the linked object. '
                         'Read kind=candidates view=source. The preview wraps fields in values. Omitted fields may still exist.'}
    for name, counts in sorted(fields.items()):
        result['fields'][name] = dict(counts, absent=available - counts['present'])
        result['omitted_fields'] -= 1
        if len(json.dumps(result, ensure_ascii=False, separators=(',', ':'))) > max_chars:
            del result['fields'][name]
            result['omitted_fields'] += 1
    return result


def _saved_screen_counts(analyses):
    screens = [row for row in analyses if row.get('analysis_type') == 'screen']
    if not screens:
        return None
    latest = max(screens, key=lambda row: (row.get('as_of', ''), row.get('request', {}).get('expected_revision', -1)))
    rows = latest.get('rows', [])
    return {'id': latest['id'], 'as_of': latest.get('as_of'),
            'candidates_screened': len(rows),
            'criteria_count': len(latest.get('criteria', [])),
            **{status: sum(row.get('status') == status for row in rows) for status in ('pass', 'fail', 'unknown')},
            'meaning': 'Saved numeric checks only; pass does not establish full eligibility. Verify inputs before reuse.'}


def _record_stale_reasons(state, record, now, *, max_age=None):
    from .research_workspace import _freshness
    # Older fixtures/records can have no dependencies; absence does not invent
    # provenance. Malformed freshness data must never become current evidence.
    try:
        return _freshness(state, dict(record, dependencies=record.get('dependencies', [])),
                          now, max_age=max_age, check_library=False)
    except (ValueError, TypeError, KeyError, OverflowError, RecursionError):
        return ['invalid_saved_freshness']


def _screen_coverage(state, now):
    """Combine pages only for the newest exact criterion set, without judging.

    Per-candidate newest rows win, including newer unknown/stale rows. Retained
    versions allow paging under one analysis ID without losing earlier pages.
    """
    from .research_screen_validity import screen_time_validity
    from .research_workspace import _timestamp
    screens = []
    for identifier, versions in state['records'].get('analyses', {}).items():
        for version in versions:
            payload = version['payload']
            if payload.get('analysis_type') != 'screen':
                continue
            criteria = sorted(payload.get('criteria', []), key=lambda row: json.dumps(row, sort_keys=True))
            contract = [criteria, payload.get('max_age_seconds')]
            if 'source_resolution' in payload:
                contract.append(payload['source_resolution'])
            key = json.dumps(contract, sort_keys=True, separators=(',', ':'))
            try:
                observed = _timestamp(payload.get('as_of', version.get('created_at')))
            except (ValueError, TypeError):
                observed = datetime.min.replace(tzinfo=timezone.utc)
            screens.append((observed, identifier, version.get('revision', 0), key, version))
    population = set(state['records']['candidates'])
    if not screens:
        return {'screened': 0, 'current': 0, 'pass': 0, 'fail': 0, 'unknown': 0,
                'stale': 0, 'unscreened': len(population), 'other_criteria_only': 0}, None, {}
    screens.sort(key=lambda row: row[:3])
    group = screens[-1][3]
    selected, other, deadlines, pages = {}, set(), [], 0
    for _, _, _, key, version in screens:
        payload = version['payload']
        rows = payload.get('rows', [])
        if key != group:
            other.update(row.get('candidate_id') for row in rows)
            continue
        pages += 1
        validity = screen_time_validity(payload, now)
        stale = bool(validity['stale'] or _record_stale_reasons(
            state, version, now, max_age=payload.get('max_age_seconds')))
        for field, extra in (('valid_until', timedelta(microseconds=1)), ('recheck_at', timedelta(0))):
            value = validity.get(field, payload.get(field))
            if value:
                try:
                    deadline = _timestamp(value) + extra
                    if deadline > now:
                        deadlines.append(deadline)
                except (ValueError, TypeError, OverflowError):
                    stale = True
        for row in rows:
            identifier = row.get('candidate_id')
            if identifier in population:
                status = 'stale' if stale else (
                    row['status'] if row.get('status') in {'pass', 'fail', 'unknown'} else 'unknown')
                selected[identifier] = (status, version)
    counts = {status: sum(value == status for value, _ in selected.values())
              for status in ('pass', 'fail', 'unknown', 'stale')}
    latest = screens[-1][4]['payload']
    result = {'criteria_key': hashlib.sha256(group.encode()).hexdigest()[:16],
              'latest_id': latest['id'], 'criteria_count': len(latest.get('criteria', [])),
              'compatible_pages': pages, 'other_criteria_groups': len({row[3] for row in screens}) - 1,
              'screened': len(selected), 'current': len(selected) - counts['stale'], **counts,
              'unscreened': len(population - selected.keys()),
              'other_criteria_only': len((other & population) - selected.keys()),
              'meaning': 'Newest row per candidate for matching criteria and freshness policy. '
                         'Other criteria are separate; numeric pass is not confirmed eligibility.'}
    return result, min(deadlines) if deadlines else None, selected


def stored_research_progress(state, *, now=None):
    """Saved facts plus clock-aware validity; no assessments or data are changed."""
    from .research_workspace import _timestamp
    from .research_status import candidate_review_state
    now = _timestamp(now) if isinstance(now, str) else now or datetime.now(timezone.utc)
    records = state['records']
    candidates = {key: rows[-1]['payload'] for key, rows in records['candidates'].items()}
    assessments = [rows[-1]['payload'] for rows in records['assessments'].values()
                   if rows[-1]['payload'].get('status') != 'superseded']
    stale_ids = {('assessments', row['payload']['id']): reasons for versions in records['assessments'].values()
                 for row in versions[-1:] if row['payload'].get('status') != 'superseded'
                 and (reasons := _record_stale_reasons(state, row, now))}
    stale_assessments = {item['candidate_id'] for item in assessments
                         if ('assessments', item['id']) in stale_ids}
    decisions = {}
    for item in assessments:
        decisions.setdefault(item['candidate_id'], []).append(item['id'])
    conflicts = {key: sorted(ids) for key, ids in decisions.items() if len(ids) > 1}
    assessed = {row['candidate_id'] for row in assessments if row.get('status') == 'assessed'} & candidates.keys()
    skipped = {row['candidate_id'] for row in assessments if row.get('status') == 'skipped'} & candidates.keys()
    pending = candidates.keys() - assessed - skipped
    conflicting_status = len(assessed & skipped)
    assessed.difference_update(conflicts)
    skipped.difference_update(conflicts)
    analyses = [rows[-1]['payload'] for rows in records.get('analyses', {}).values()]
    source_states, source_cache = {}, {}
    fields = _source_field_inventory(state, source_states=source_states, source_cache=source_cache)
    review_states, source_freshness = {}, {}
    for identifier, candidate in candidates.items():
        record = records['candidates'][identifier][-1]
        source_id = (candidate.get('metadata') or {}).get('source_evidence_id')
        if source_id and source_id not in source_freshness:
            versions = records.get('evidence', {}).get(source_id)
            source_freshness[source_id] = _record_stale_reasons(state, versions[-1], now) if versions else []
        stale_reasons = _record_stale_reasons(state, record, now) + source_freshness.get(source_id, [])
        if stale_reasons:
            stale_ids['candidates', identifier] = stale_reasons
        label = candidate_review_state(candidate, source_status=source_states.get(identifier),
            stale_reasons=stale_reasons, assessed=identifier in assessed)
        review_states[label] = review_states.get(label, 0) + 1
    screening, deadline, selected_screens = _screen_coverage(state, now)
    ranked = {row.get('candidate_id') for versions in records['rankings'].values()
              for version in versions for row in version['payload'].get('rows', [])} & candidates.keys()
    targets = result_directory(state)
    stale = {key for key, rows in records['rankings'].items() if _ranking_stale(state, rows[-1], now)}
    latest = None
    if 'rankings' in targets:
        key = targets['rankings'][0]
        row = records['rankings'][key][-1]
        payload = row['payload']
        latest = {'id': key, 'revision': row.get('revision'), 'stale': key in stale,
                  'ranked': len(payload.get('rows', [])), 'skipped': len(payload.get('skipped', [])),
                  'saved_exclusion_counts': ranking_gaps(payload)}
    stage = ('ranking_empty' if latest and not latest['ranked'] else
             'ranking_stale' if latest and latest['stale'] else
             'rankings_saved' if latest else 'assessments_saved' if assessments
             else 'analysis_saved' if analyses else 'candidates_collected' if candidates
             else 'sources_collected' if records['evidence'] else 'empty')
    eligibility = {label: sum(row.get('eligibility') == label for row in candidates.values())
                   for label in ('eligible', 'ineligible')}
    result = {
        'source': 'saved_research_records', 'stage': stage,
        'workspace_revision': state.get('revision'), 'last_saved_at': state.get('updated_at'),
        'candidate_population': {'stored': len(candidates), 'marked_eligible': eligibility['eligible'],
                                 'marked_ineligible': eligibility['ineligible'],
                                 'unknown': len(candidates) - sum(eligibility.values())},
        'assessed_candidates': len(assessed), 'skipped_candidates': len(skipped),
        'conflicting_dispositions': conflicting_status, 'unassessed_candidates': len(pending),
        'assessment_coverage': {'live_records': len(assessments), 'distinct_candidates': len(decisions),
                                'ambiguous_candidates': len(conflicts)},
        'unknown_eligibility': len(candidates) - sum(eligibility.values()),
        'saved_analyses': len(analyses), 'saved_rankings': len(records['rankings']),
        'review_states': review_states,
        'coverage': {'discovered': len(candidates), 'source_linked': (fields or {}).get('linked_candidates', 0),
                     'source_available': (fields or {}).get('available_source_objects', 0),
                     'explicitly_eligible': eligibility['eligible'], 'assessed': len(assessed - stale_assessments),
                     'ranked': latest['ranked'] if latest and not latest['stale'] else 0,
                     'historical_ranked': len(ranked), 'stale_assessments': len(stale_assessments),
                     'stale_rankings': len(stale)},
        'screening': screening,
        'meaning': 'Saved labels, not verified truth or freshness. Inventory size is not discovery coverage; '
                   'a discovery-pool target counts candidates meeting requested discovery criteria, not the first raw page. '
                   'Keep unknowns separate. Reads do not advance these counts.',
        'next_decision': (
            'No ranked rows. Check saved exclusion counts against current evidence. Source fields and assessments '
            'do not fill candidate fields. Save supported changes with upsert kind=candidates update_mode=merge '
            'or report a shortfall. Verification cannot fill gaps.' if stage == 'ranking_empty' else
            'Ranking inputs changed or expired. Review current evidence before recomputing.' if stage == 'ranking_stale' else
            'Check saved ranking coverage and verify the exact ranking ID before reporting.' if latest else
            'Saved checks need rechecking against current inputs or clock; reuse recorded criteria, not expired outcomes.'
            if screening['stale'] else
            'Reuse saved screening; choose missing evidence or another source page if discovery coverage is short. '
            'Keep exclusions compact. Rank only supported candidates; report a shortfall rather than fill the requested list.'
            if candidates else 'Choose the next needed source or candidate to save.'),
        'research_modes': {'read': 'Inspect saved fields', 'context': 'Select by query or focus',
                           'screen': 'Apply chosen numeric criteria', 'assess': 'Save supported decisions or exclusions',
                           'rank': 'Compare saved assessments'},
    }
    if targets:
        result['recent_result_ids'] = targets
    if latest:
        result['latest_ranking'] = latest
    if conflicts:
        key = min(conflicts)
        result['assessment_conflict'] = dict(candidate_id=key, ids=conflicts[key][:8],
                                              omitted=len(conflicts[key][8:]))
        result['next_decision'] = ('Conflicting IDs block ranking for these candidates. Read their assessments. '
            'To reconcile, revise one existing ID with supersedes listing all other live IDs for that candidate.')
    elif assessments and not assessed:
        result['next_decision'] = ('No assessed candidates yet. A skip records a gap once. Revisit it only with '
            'changed evidence or criteria, using the same ID. Check remaining coverage or report a shortfall.')
    screen = _saved_screen_counts(analyses)
    if screen is not None:
        from .research_screen_validity import screen_time_validity
        record = records['analyses'][screen['id']][-1]
        payload = record['payload']
        screen['stale'] = bool(screen_time_validity(payload, now)['stale'] or
            _record_stale_reasons(state, record, now, max_age=payload.get('max_age_seconds')))
        screen['historical_counts'] = True
        if screen['unknown']:
            from .research_analytics import screen_feedback
            feedback = screen_feedback(state, record, source_cache=source_cache)
            # The old measurement remains historical. Only path existence is
            # checked in today's saved records, using the inventory's parsed data.
            paths = feedback.pop('sample_paths_by_source', None)
            if paths:
                screen['current_sample_paths_by_source'] = paths
            screen.update(feedback)
            if (not latest and not conflicts and not assessments and
                    screen['unknown'] == screen['candidates_screened'] and feedback):
                result['next_decision'] = ('All rows were unresolved. Check source, pointer, units and freshness '
                                           'before reusing criteria. Keep missing measurements unknown.')
        result['latest_screen'] = screen
    if deadline is not None:
        result['recheck_at'] = deadline.isoformat()
    # Also check authored summaries not linked from any candidate. Reuse the
    # source checks above rather than walking the same dependencies twice.
    for key, versions in records['evidence'].items():
        if (key not in source_freshness and versions
                and any(versions[-1]['payload'].get(field) for field in ('summary', 'caveats'))):
            source_freshness[key] = _record_stale_reasons(state, versions[-1], now)
    stale_ids.update({('evidence', key): reasons for key, reasons in source_freshness.items() if reasons})
    from .belief_review import research_review
    review, review_ids = research_review(state, stale_ids, selected_screens, source_cache)
    if review:
        result['belief_review'] = review
    findings = _stored_findings(state, stale_ids=stale_ids, conflicts=conflicts, review_ids=review_ids)
    if findings is not None:
        result['saved_findings'] = findings
    if fields is not None:
        result['source_fields'] = fields
    return result


def _selection_group(observation):
    # Page size/budget affect how much is returned, not the selected population.
    # Views, columns, focus, known revisions and record revisions remain bound.
    request = {key: value for key, value in observation['request'].items()
               if key not in {'offset', 'content_offset', 'limit', 'content_limit', 'budget_chars', 'expected_revision'}}
    coverage = observation['coverage']
    if coverage.get('unit') == 'records':
        request.setdefault('view', 'source' if request.get('kind') == 'candidates' else 'index')
    if coverage.get('unit') == 'characters':
        request.setdefault('revision', coverage['record_revision'])
    return json.dumps([request, coverage.get('unit'), coverage.get('total')], sort_keys=True, separators=(',', ':'))


def _unseen_page_requests(observations):
    from .research_observations import next_research_read
    from .research_tools import parse_request
    groups = {}
    for observation in observations:
        coverage = observation['coverage']
        if type(coverage.get('offset')) is int and type(coverage.get('end')) is int:
            groups.setdefault(_selection_group(observation), []).append((coverage['offset'], coverage['end']))
    offered = set()
    for observation in observations:
        request = next_research_read(observation)
        if request is None:
            continue
        group = _selection_group(observation)
        if group in offered:
            continue
        coverage = observation['coverage']
        cursor = coverage['next_offset']
        # Skip only ranges actually delivered for the identical selection at
        # this workspace revision. A different projection is not equivalent.
        for start, end in sorted(groups.get(group, [])):
            if start <= cursor < end:
                cursor = end
        if cursor >= coverage['total']:
            offered.add(group)
            continue
        key = 'content_offset' if coverage['unit'] == 'characters' else 'offset'
        request[key] = cursor
        try:
            request = parse_request('research', json.dumps(request, ensure_ascii=False, allow_nan=False))
        except (ValueError, TypeError):
            continue
        offered.add(group)
        yield {'after_activity_id': observation['activity_id'], 'request': request}


def _compact_selection(request):
    selected = {key: deepcopy(value) for key, value in request.items()
                if key in {'mode', 'kind', 'id', 'revision', 'view', 'offset', 'content_offset'}}
    columns = request.get('columns')
    if columns is not None:
        selected['column_names'] = [column['name'] for column in columns]
    # Full predicates and long columns stay in the exact Activity receipt.
    if any(key in request for key in ('columns', 'focus', 'query', 'known')):
        selected['selection_key'] = hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()[:16]
    return selected


def _visible_inspections(history, current):
    """Check host presentation receipts, not the contents of retrieved pages."""
    from itertools import chain
    visible = {}
    prior = ((row.get('context') or {}).get('inspection_result') for row in history)
    for receipt in chain((current,), prior):
        if not isinstance(receipt, dict) or not isinstance(receipt.get('activity_id'), str):
            continue
        outcome = receipt.get('outcome') or {}
        research = outcome.get('research') if isinstance(outcome, dict) else None
        if isinstance(research, dict) and outcome.get('operation') == 'research' and research.get('mode') in {'read', 'context'}:
            visible.setdefault(receipt['activity_id'], not receipt.get('truncated') and
                               research.get('visible_complete') is True)
        elif receipt.get('truncated'):
            visible.setdefault(receipt['activity_id'], False)
    return visible


def research_inspection_checkpoint(history, *, task_id, revision, max_chars=4000, state=None, inspection_result=None):
    """Summarize actual saved page coverage without replaying source documents.

    The durable Activity ledger is bounded here. Historical pages can survive an
    unrelated workspace write only after record/source hashes are checked.
    """
    from .research_observations import research_read_observation, current_read_observation
    from .read_progress import page_delivery_eligible
    visible = _visible_inspections(history, inspection_result)
    pages, seen, candidate_ids, checked_reads = [], {}, set(), []
    observations = 0
    empty_selections = 0
    stale_reads = retained_reads = fetched_only = 0
    for activity in history:
        if activity.get('status') != 'completed':
            continue
        observation = research_read_observation(activity.get('plan') or {}, activity.get('result') or {})
        if not observation or observation['task_id'] != task_id:
            continue
        delivered = (activity.get('context') or {}).get('delivered_to_model', activity.get('delivered_to_model'))
        if (not page_delivery_eligible(activity)
                or not visible.get(activity['id'], delivered is True or state is None)
                or observation['result'].get('projection_complete') is False):
            fetched_only += 1
            continue
        if state is not None:
            observation = current_read_observation(observation, state)
        if observation is None or observation['workspace_revision'] != revision:
            stale_reads += 1
            continue
        if 'observed_workspace_revision' in observation:
            retained_reads += 1
        request, result = observation['request'], observation['result']
        checked_reads.append(dict({key: observation[key] for key in ('request', 'coverage', 'workspace_revision')},
                                  activity_id=activity['id']))
        observations += 1
        selection_required = bool(result.get('selection_required')) or any(
            isinstance(item, dict) and item.get('code') == 'selection_required'
            for item in result.get('diagnostics', []))
        if selection_required:
            empty_selections += 1
        if request.get('kind') == 'candidates':
            candidate_ids.update(row['id'] for row in result.get('rows', [])
                                 if isinstance(row, dict) and isinstance(row.get('id'), str))
            if result.get('found') and request.get('id'):
                candidate_ids.add(request['id'])
        selection = {key: value for key, value in request.items()
                     if key not in {'limit', 'content_limit', 'budget_chars', 'expected_revision'}}
        coverage = deepcopy(observation.get('coverage') or {})
        key = json.dumps([selection, coverage], sort_keys=True, separators=(',', ':'))
        if key in seen:
            seen[key]['observations'] += 1
            continue
        page = {'activity_id': activity['id'], 'selection': _compact_selection(selection),
                'coverage': coverage, 'observations': 1}
        if 'observed_workspace_revision' in observation:
            page['observed_workspace_revision'] = observation['observed_workspace_revision']
        if selection_required:
            page['selection_required'] = True
        seen[key] = page
        pages.append(page)
    if not pages:
        return None
    checkpoint = {
        'source': 'saved_activity_receipts', 'workspace_revision': revision,
        'history_scope': 'recent_activities_with_checked_record_versions', 'history_complete': False,
        'read_operations': observations, 'distinct_pages': len(pages),
        'fetched_without_complete_visibility': fetched_only,
        'retained_unchanged_reads': retained_reads, 'outdated_or_unverifiable_reads': stale_reads,
        'repeat_reads': observations - len(pages), 'candidate_ids_returned': len(candidate_ids),
        'empty_context_selections': empty_selections, 'pages': [], 'omitted_pages': len(pages),
        'next_pages': [],
        'meaning': 'Retrieved coverage, not proof of understanding. Source text is not repeated here. '
                   'Reuse saved findings; reopen only for a specific missing fact or changed revision. '
                   'If more of this selection is needed, choose a next page below; paging is optional.',
        'read_saved': {'action': 'read_self', 'parameters': {'section': 'activities', 'id': '<activity_id>'}},
    }
    # Keep the latest selection's optional forward cursor even when a long
    # request cannot fit. Never derive it from a source-supplied next_call.
    proposals = list(_unseen_page_requests(checked_reads))
    if proposals and proposals[0]['after_activity_id'] == checked_reads[0]['activity_id']:
        proposal = proposals[0]
        request = proposal['request']
        checkpoint['cursor'] = {'after_activity_id': proposal['after_activity_id'],
                                'offset': request.get('content_offset', request.get('offset'))}
    # Limit displayed examples only. Counts, version checks and continuation
    # cursors above still cover every delivered page in the scoped history.
    from .limits_policy import working_memory_budget
    for page in pages[:working_memory_budget().details]:
        checkpoint['pages'].append(page)
        checkpoint['omitted_pages'] = len(pages) - len(checkpoint['pages'])
        if len(json.dumps(checkpoint, ensure_ascii=False, separators=(',', ':'))) > max_chars:
            checkpoint['pages'].pop()
            break
    checkpoint['omitted_pages'] = len(pages) - len(checkpoint['pages'])
    for proposal in proposals:
        checkpoint['next_pages'].append(proposal)
        if len(json.dumps(checkpoint, ensure_ascii=False, separators=(',', ':'))) > max_chars:
            checkpoint['next_pages'].pop()
            continue
        if len(checkpoint['next_pages']) == 3:
            break
    return checkpoint


def research_activity_progress(history, *, updated_at, revision, work_item_ids=(), agenda_id='', task_id=None):
    """Neutral recent activity since the last durable research save."""
    from .read_progress import history_read_observation, activity_in_scope, page_delivery_eligible
    try:
        boundary = datetime.fromisoformat(updated_at.replace('Z', '+00:00')).timestamp()
    except (ValueError, TypeError, AttributeError):
        return None
    work_ids, completed, reads, latest = set(work_item_ids), 0, 0, boundary
    checks = Counter()
    for row in history:
        if (row.get('status') not in ('completed', 'failed') or row.get('updated_epoch', 0) <= boundary
                or not activity_in_scope(row, work_ids, agenda_id)):
            continue
        call, observed = row.get('plan') or {}, row.get('result') or {}
        params = call.get('parameters') or {}
        if task_id and call.get('action') == 'mini_task' and params.get('operation') == 'research':
            try:
                request = json.loads(params.get('payload'))
            except (TypeError, ValueError, RecursionError):
                request = None
            if not isinstance(request, dict) or request.get('task_id') not in (None, task_id):
                continue
            if request.get('task_id') == task_id and request.get('mode') == 'verify':
                checks[row['status']] += 1
                latest = max(latest, row['updated_epoch'])
        if row['status'] != 'completed' or not page_delivery_eligible(row):
            continue
        completed += 1
        latest = max(latest, row['updated_epoch'])
        if history_read_observation(call, observed) is not None:
            reads += 1
        else:
            from .research_observations import research_read_observation
            if research_read_observation(call, observed) is not None:
                reads += 1
    if not completed and not checks:
        return None
    return {'workspace_revision': revision, 'last_saved_at': updated_at,
            **({'verification_calls_since_save_in_window': dict(checks),
                'verification_note': 'Checks do not change records. Use exact recent_result_ids or read the kind index. '
                                     'A completed check alone does not establish current inputs.'} if checks else {}),
            'completed_activities_since_save_in_window': completed,
            'read_activities_since_save_in_window': reads,
            'observed_seconds_without_research_save': round(latest - boundary),
            'history_complete': False,
            'meaning': 'Current saved-state facts supersede older progress counts in agenda prose. '
                       'Reads do not save findings. Consider whether the next action fills a specific gap '
                       'or records a conclusion; these counts do not decide the task or require a write.'}
