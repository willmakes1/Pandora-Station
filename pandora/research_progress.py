"""Compact checkpoints derived from saved research, never new agent judgments."""
from copy import deepcopy
from datetime import datetime, timedelta, timezone
import hashlib
import json


def _stored_findings(state, max_chars=2000):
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
    result = {'source': 'saved_authored_records', 'rows': [], 'omitted_records': len(selected),
              'meaning': 'Saved judgments and citations, not independently verified facts. '
                         'Omitted text remains in each exact research record; use operation=research to read it.'}
    shown = set()
    for _, row in sorted(selected, key=lambda item: (item[0], item[1]['id']), reverse=True):
        identity = (row['kind'], row['values'].get('candidate_id', row['id']))
        if identity in shown:
            continue
        result['rows'].append(row)
        result['omitted_records'] -= 1
        if len(json.dumps(result, ensure_ascii=False, separators=(',', ':'))) > max_chars:
            result['rows'].pop()
            result['omitted_records'] += 1
        else:
            shown.add(identity)
    return result


def _source_field_inventory(state, max_chars=2000, *, source_states=None):
    """Describe saved source structure without injecting its contents or claims.

    Calculated with the workspace summary cache, not on every inference. Null,
    empty, unavailable sources and fields absent from a valid source differ.
    """
    from .research_views import _pointer, _source_json
    cache, fields, unavailable = {}, {}, {}
    available = linked = 0
    for revisions in state['records'].get('candidates', {}).values():
        candidate = revisions[-1]['payload']
        metadata = candidate.get('metadata') or {}
        identifier = metadata.get('source_evidence_id')
        if not isinstance(identifier, str):
            continue
        linked += 1
        source_rows = state['records'].get('evidence', {}).get(identifier)
        source = source_rows[-1]['payload'] if source_rows else None
        status = 'missing_source'
        if source is not None:
            if identifier not in cache:
                try:
                    cache[identifier] = _source_json(source.get('content', ''))
                except (ValueError, TypeError, RecursionError):
                    cache[identifier] = None
            status = 'invalid_source_json' if cache[identifier] is None else 'available'
            if metadata.get('source_sha256') and metadata['source_sha256'] != source.get('source_sha256'):
                status = 'source_binding_changed'
            if status == 'available':
                try:
                    value = _pointer(cache[identifier], metadata.get('source_locator', ''))
                    if not isinstance(value, dict):
                        status = 'source_not_object'
                except (ValueError, KeyError, IndexError, TypeError):
                    status = 'missing_source_locator'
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
              'meaning': 'Field presence in saved source objects, not current truth or model inspection. '
                         'Empty values are not absent fields. A field omitted from a prompt is not missing from storage. '
                         'Read selected evidence columns through research kind=candidates view=source.'}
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
    latest = max(screens, key=lambda row: row.get('as_of', ''))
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
            key = json.dumps([criteria, payload.get('max_age_seconds')], sort_keys=True, separators=(',', ':'))
            try:
                observed = _timestamp(payload.get('as_of', version.get('created_at')))
            except (ValueError, TypeError):
                observed = datetime.min.replace(tzinfo=timezone.utc)
            screens.append((observed, identifier, version.get('revision', 0), key, version))
    population = set(state['records']['candidates'])
    if not screens:
        return {'screened': 0, 'current': 0, 'pass': 0, 'fail': 0, 'unknown': 0,
                'stale': 0, 'unscreened': len(population), 'other_criteria_only': 0}, None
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
                selected[identifier] = 'stale' if stale else (
                    row['status'] if row.get('status') in {'pass', 'fail', 'unknown'} else 'unknown')
    counts = {status: sum(value == status for value in selected.values())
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
    return result, min(deadlines) if deadlines else None


def stored_research_progress(state, *, now=None):
    """Saved facts plus clock-aware validity; no assessments or data are changed."""
    from .research_workspace import _timestamp
    from .research_status import candidate_review_state
    now = _timestamp(now) if isinstance(now, str) else now or datetime.now(timezone.utc)
    records = state['records']
    candidates = {key: rows[-1]['payload'] for key, rows in records['candidates'].items()}
    assessments = [rows[-1]['payload'] for rows in records['assessments'].values()
                   if rows[-1]['payload'].get('status') != 'superseded']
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
    source_states = {}
    fields = _source_field_inventory(state, source_states=source_states)
    review_states, source_freshness = {}, {}
    for identifier, candidate in candidates.items():
        record = records['candidates'][identifier][-1]
        source_id = (candidate.get('metadata') or {}).get('source_evidence_id')
        if source_id and source_id not in source_freshness:
            versions = records.get('evidence', {}).get(source_id)
            source_freshness[source_id] = _record_stale_reasons(state, versions[-1], now) if versions else []
        stale_reasons = _record_stale_reasons(state, record, now) + source_freshness.get(source_id, [])
        label = candidate_review_state(candidate, source_status=source_states.get(identifier),
            stale_reasons=stale_reasons, assessed=identifier in assessed)
        review_states[label] = review_states.get(label, 0) + 1
    screening, deadline = _screen_coverage(state, now)
    ranked = {row.get('candidate_id') for versions in records['rankings'].values()
              for row in versions[-1]['payload'].get('rows', [])} & candidates.keys()
    stale_assessments = sum(bool(_record_stale_reasons(state, rows[-1], now))
                            for rows in records['assessments'].values())
    stale_rankings = sum(bool(_record_stale_reasons(state, rows[-1], now))
                        for rows in records['rankings'].values())
    stage = ('rankings_saved' if records['rankings'] else 'assessments_saved' if assessments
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
                     'explicitly_eligible': eligibility['eligible'], 'assessed': len(assessed),
                     'ranked': len(ranked), 'stale_assessments': stale_assessments,
                     'stale_rankings': stale_rankings},
        'screening': screening,
        'meaning': 'Saved labels, not verified truth or freshness. Inventory size is not discovery coverage; '
                   'a discovery-pool target counts candidates meeting requested discovery criteria, not the first raw page. '
                   'Keep unknowns separate. Reads do not advance these counts.',
        'next_decision': (
            'Review saved ranking inputs and verification before reporting completion.' if records['rankings'] else
            'Saved checks need rechecking against current inputs or clock; reuse recorded criteria, not expired outcomes.'
            if screening['stale'] else
            'Reuse saved screening; choose missing evidence or another source page if discovery coverage is short. '
            'Keep exclusions compact. Rank only supported candidates; report a shortfall rather than fill the requested list.'
            if candidates else 'Choose the next needed source or candidate to save.'),
        'research_modes': {'read': 'Inspect saved fields', 'context': 'Select by query or focus',
                           'screen': 'Apply chosen numeric criteria', 'assess': 'Save supported decisions or exclusions',
                           'rank': 'Compare saved assessments'},
    }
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
        result['latest_screen'] = screen
    if deadline is not None:
        result['recheck_at'] = deadline.isoformat()
    findings = _stored_findings(state)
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
    if any(key in request for key in ('columns', 'focus', 'query', 'known_revisions')):
        selected['selection_key'] = hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()[:16]
    return selected


def research_inspection_checkpoint(history, *, task_id, revision, max_chars=4000, state=None):
    """Summarize actual saved page coverage without replaying source documents.

    The durable Activity ledger is bounded here. Historical pages can survive an
    unrelated workspace write only after record/source hashes are checked.
    """
    from .research_observations import research_read_observation, current_read_observation
    pages, seen, candidate_ids, checked_reads = [], {}, set(), []
    observations = 0
    empty_selections = 0
    stale_reads = retained_reads = 0
    for activity in history:
        if activity.get('status') != 'completed':
            continue
        observation = research_read_observation(activity.get('plan') or {}, activity.get('result') or {})
        if not observation or observation['task_id'] != task_id:
            continue
        if observation['workspace_revision'] != revision:
            observation = current_read_observation(observation, state) if state is not None else None
            if observation is None:
                stale_reads += 1
                continue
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
        'retained_unchanged_reads': retained_reads, 'outdated_or_unverifiable_reads': stale_reads,
        'repeat_reads': observations - len(pages), 'candidate_ids_returned': len(candidate_ids),
        'empty_context_selections': empty_selections, 'pages': [], 'omitted_pages': len(pages),
        'next_pages': [],
        'meaning': 'Retrieved coverage, not proof of understanding. Source text is not repeated here. '
                   'Reuse saved findings; reopen only for a specific missing fact or changed revision. '
                   'If more of this selection is needed, choose a next page below; paging is optional.',
        'read_saved': {'action': 'read_self', 'parameters': {'section': 'activities', 'id': '<activity_id>'}},
    }
    # Coverage takes priority over optional next-call envelopes. Previously three
    # large projected calls consumed the budget and hid every inspected page.
    for page in pages:
        checkpoint['pages'].append(page)
        checkpoint['omitted_pages'] = len(pages) - len(checkpoint['pages'])
        if len(json.dumps(checkpoint, ensure_ascii=False, separators=(',', ':'))) > max_chars:
            checkpoint['pages'].pop()
            break
    checkpoint['omitted_pages'] = len(pages) - len(checkpoint['pages'])
    for proposal in _unseen_page_requests(checked_reads):
        checkpoint['next_pages'].append(proposal)
        if len(json.dumps(checkpoint, ensure_ascii=False, separators=(',', ':'))) > max_chars:
            checkpoint['next_pages'].pop()
            continue
        if len(checkpoint['next_pages']) == 3:
            break
    return checkpoint


def research_activity_progress(history, *, updated_at, revision, work_item_ids=(), agenda_id=''):
    """Neutral recent activity since the last durable research save."""
    from .read_progress import history_read_observation, activity_in_scope
    try:
        boundary = datetime.fromisoformat(updated_at.replace('Z', '+00:00')).timestamp()
    except (ValueError, TypeError, AttributeError):
        return None
    work_ids, completed, reads, latest = set(work_item_ids), 0, 0, boundary
    for row in history:
        if (row.get('status') != 'completed' or row.get('updated_epoch', 0) <= boundary
                or not activity_in_scope(row, work_ids, agenda_id)):
            continue
        completed += 1
        latest = max(latest, row['updated_epoch'])
        call, observed = row.get('plan') or {}, row.get('result') or {}
        if history_read_observation(call, observed) is not None:
            reads += 1
        else:
            from .research_observations import research_read_observation
            if research_read_observation(call, observed) is not None:
                reads += 1
    if not completed:
        return None
    return {'workspace_revision': revision, 'last_saved_at': updated_at,
            'completed_activities_since_save_in_window': completed,
            'read_activities_since_save_in_window': reads,
            'observed_seconds_without_research_save': round(latest - boundary),
            'history_complete': False,
            'meaning': 'Current saved-state facts supersede older progress counts in agenda prose. '
                       'Reads do not save findings. Consider whether the next action fills a specific gap '
                       'or records a conclusion; these counts do not decide the task or require a write.'}
