"""On-demand research calculations, durable inputs and compact receipts."""
from collections import Counter
from copy import deepcopy
from importlib import import_module


BUILDERS = {
    'cost': ('research_costs', 'build_cost', 'analyses'),
    'screen': ('research_analysis', 'build_screen', 'analyses'),
    'sensitivity': ('research_analysis', 'build_sensitivity', 'analyses'),
    'forecast': ('research_calibration', 'build_forecast', 'forecasts'),
    'resolve': ('research_calibration', 'build_resolution', 'resolutions'),
    'calibration': ('research_calibration', 'build_calibration', 'analyses'),
}


def request_variants():
    variants = []
    for module in dict.fromkeys(item[0] for item in BUILDERS.values()):
        variants.extend(import_module('.' + module, __package__).request_variants())
    return variants


def build(state, request, *, now, check):
    from .research_workspace import _pin
    module, function, kind = BUILDERS[request['mode']]
    value, dependencies = getattr(import_module('.' + module, __package__), function)(
        state, request, now=now, check=check)
    if request['mode'] == 'cost':
        dependencies.append(_pin(state, 'candidates', request['candidate_id'], scope='cost'))
    return value, dependencies, kind


def input_snapshot(state, dependencies):
    """Reconstruct pinned record heads without copying the whole archive.

    A forecast-scope pin can coexist with a newer quote revision of its candidate.
    Keep the newest required head and all earlier versions for historical reads.
    """
    from .research_workspace import KINDS, _hash, _forecast_context
    snapshot = dict(state, records={kind: {} for kind in KINDS})
    pending, visited = list(dependencies), set()
    while pending:
        pin = pending.pop()
        key = (pin['kind'], pin['id'], pin['revision'])
        if key in visited:
            continue
        visited.add(key)
        versions = state['records'].get(key[0], {}).get(key[1], [])
        if not 1 <= key[2] <= len(versions):
            raise ValueError('Calculation dependency revision is unavailable.')
        row = versions[key[2] - 1]
        digest = row['sha256']
        if pin.get('scope') == 'forecast':
            digest = _hash(_forecast_context(row['payload']))
        elif pin.get('scope') == 'cost':
            from .research_costs import candidate_cost_context
            digest = _hash(candidate_cost_context(row['payload']))
        if digest != pin['sha256']:
            raise ValueError('Calculation dependency hash mismatch.')
        kept = snapshot['records'][key[0]].get(key[1], [])
        if len(kept) < key[2]:
            snapshot['records'][key[0]][key[1]] = versions[:key[2]]
        pending.extend(row['dependencies'])
    return snapshot


def _same_unresolved_screen(state, row):
    """Compare actual outcomes on the same pinned inputs, never just two equal totals."""
    value = row['payload']
    prior_to = value.get('request', {}).get('expected_revision')
    if type(prior_to) is not int or not row.get('dependencies'):
        return False
    previous, newest = None, -1
    for versions in state['records'].get('analyses', {}).values():
        for old in reversed(versions):
            payload = old['payload']
            if payload.get('analysis_type') != 'screen':
                continue
            revision = payload.get('request', {}).get('expected_revision')
            if type(revision) is int and revision < prior_to:
                if revision > newest:
                    previous, newest = old, revision
                break
    if (not previous or previous['dependencies'] != row['dependencies']
            or previous['payload'].get('source_resolution') != value.get('source_resolution')):
        return False
    def outcomes(screen):
        return {item['candidate_id']: (item['status'], tuple(item.get('reasons', ())),
                sorted((m['status'], m.get('reason', ''), str(m.get('value')))
                       for m in item['metrics'])) for item in screen['rows']}
    return outcomes(previous['payload']) == outcomes(value)


def screen_feedback(state, row, *, discover=False, source_cache=None):
    """Derived, bounded feedback only. No changes to saved decisions or replay inputs."""
    from .research_analysis import LEGACY_MEASUREMENT_REASON
    value = row['payload']
    coverage = value.get('coverage', {})
    counts, missing, samples = Counter(), set(), []
    linked = 0
    for item in value['rows']:
        counts.update(item.get('reasons', ()))
        for metric in item.get('metrics', ()):
            if metric.get('resolved_source') == 'evidence':
                linked += 1
            if metric.get('status') != 'unknown':
                continue
            reason = metric.get('reason', LEGACY_MEASUREMENT_REASON)
            counts[reason] += 1
            if reason in ('missing_path', 'wrong_pointer', 'wrong_source', LEGACY_MEASUREMENT_REASON):
                missing.add(metric['id'])
                if len(samples) < 6 and item['candidate_id'] not in samples:
                    samples.append(item['candidate_id'])
    feedback = {'unknown_measurements': dict(counts)} if counts else {}
    if coverage.get('unknown') and _same_unresolved_screen(state, row):
        feedback['screen_repeat'] = 'Same unresolved results on the same inputs. Check the cause before retrying.'
    guidance = []
    if linked:
        guidance.append(f'Used the same pointer in linked evidence for {linked} candidate lookups.')
    if missing:
        legacy_candidate = 'source_resolution' not in value and any(
            c.get('source') == 'candidate' and c['id'] in missing for c in value.get('criteria', ()))
        if legacy_candidate:
            guidance.append('Historical candidate lookups omitted linked evidence. Sample paths reflect current records. '
                            'Re-screen the same criteria at the current revision.')
        guidance.append('Check paths relative to each object. The preview adds /values. Keep absent fields unknown.')
        if discover or source_cache is not None or legacy_candidate:
            from .research_views import field_paths
            paths = (c[key] for c in value['criteria'] if c['id'] in missing
                     for key in ('pointer', 'observed_at_pointer') if key in c)
            found = field_paths(state, samples, paths, cache=source_cache, matches_only=not discover)
            if found:
                feedback['sample_paths_by_source'] = found
    if counts.keys() & {'missing_source', 'missing_source_locator', 'invalid_source_json',
                        'unverified_source_binding', 'source_not_object'}:
        guidance.append('Check the saved evidence, locator and unique source identity before retrying.')
    if counts.get('stale_input'):
        guidance.append('Refresh stale evidence and check observation times.')
    if counts.keys() & {'unit_mismatch', 'invalid_timestamp', 'non_numeric'}:
        guidance.append('Check units, numeric types and timezone-aware timestamps.')
    if guidance:
        feedback['pointer_basis'] = ' '.join(guidance)
    return feedback


def result_page(state, row, *, offset=0, limit=20, just_saved=False):
    from .research_workspace import _receipt, _page
    value = row['payload']
    # Saved records retain complete rows and inputs; replies page them and never
    # echo an entire order book, evidence source or frozen forecast population.
    result = dict(_receipt(state), record_id=value['id'], record_revision=row['revision'],
                  record_kind='analyses', analysis_type=value.get('analysis_type'), saved=True,
                  read_request={'mode': 'read', 'task_id': state['task']['id'], 'kind': 'analyses',
                                'id': value['id'], 'revision': row['revision']})
    if value.get('analysis_type') == 'screen' and (just_saved or not offset):
        result.update(screen_feedback(state, row, discover=just_saved))
    result.update({key: deepcopy(item) for key, item in value.items()
                   if key not in {'id', 'request', 'rows', 'dependencies', 'candidate_ids', 'missing_refs', 'scenarios'}})
    if isinstance(value.get('rows'), list):
        result.update(_page(value['rows'], offset, limit))
    for key in ('scenarios', 'missing_refs'):
        if isinstance(value.get(key), list):
            result[key] = _page(value[key], offset, limit)
    remaining = [result['next_offset']] if result.get('next_offset') is not None else []
    remaining += [result[key]['next_offset'] for key in ('scenarios', 'missing_refs')
                  if isinstance(result.get(key), dict) and result[key].get('next_offset') is not None]
    if remaining:
        result['next_offset'] = min(remaining)
        result['next_request'] = {'mode': 'read', 'task_id': state['task']['id'], 'kind': 'analyses',
                                  'id': value['id'], 'revision': row['revision'],
                                  'offset': result['next_offset'], 'limit': limit, 'view': 'summary'}
    return result


def _restore_legacy_screen_reasons(rebuilt, saved):
    """Match only old, undifferentiated unknowns in a fresh replay result."""
    if saved.get('analysis_type') != 'screen':
        return
    from .research_analysis import LEGACY_MEASUREMENT_REASON, SCREEN_DETAIL_REASONS
    for row, original in zip(rebuilt.get('rows', []), saved.get('rows', [])):
        if row.get('candidate_id') != original.get('candidate_id'):
            continue
        for metric, old in zip(row.get('metrics', []), original.get('metrics', [])):
            if (metric.get('id') == old.get('id') and
                    metric.get('status') == old.get('status') == 'unknown' and
                    old.get('reason') == LEGACY_MEASUREMENT_REASON and
                    metric.get('reason') in SCREEN_DETAIL_REASONS):
                metric['reason'] = LEGACY_MEASUREMENT_REASON


def _historical_screen_contract(regenerated, expected):
    """Replay old saved screens under their original derived-clock shape."""
    if expected.get('analysis_type') != 'screen' or 'recheck_at' not in regenerated or any(
            key in expected for key in ('recheck_at', 'time_basis')):
        return regenerated
    from datetime import timedelta
    from .research_workspace import _timestamp
    result = deepcopy(regenerated)
    result.pop('recheck_at', None)
    result.pop('time_basis', None)
    # The previous builder used the earliest observed source/metric time plus
    # its requested TTL. Derive it, never accept a stored expiry as authority.
    if result.get('observed_at') is not None:
        result['valid_until'] = (_timestamp(result['observed_at']) +
                                 timedelta(seconds=result['max_age_seconds'])).isoformat()
    else:
        result.pop('valid_until', None)
    return result


def _current_inputs_result(value):
    """Compare inputs/classifications, allowing only expected clock drift."""
    result = deepcopy(value)
    result.pop('as_of', None)
    time_criteria = {row['id'] for row in result.get('criteria', [])
                     if row.get('transform') == 'days_until'} if result.get('analysis_type') == 'screen' else set()
    if time_criteria:
        for key in ('recheck_at', 'time_basis', 'valid_until'):
            result.pop(key, None)
        for row in result.get('rows', []):
            for metric in row.get('metrics', []):
                if metric.get('id') in time_criteria:
                    metric.pop('value', None)
        # Status, timestamp, units, criteria, observations and dependencies all
        # remain compared. Historical arithmetic separately checks exact values.
    return result


def verify_analysis(state, row, *, now, check, memory=None, data_root=None):
    from .research_workspace import _freshness, _timestamp
    value = row['payload']
    request = value.get('request')
    if not isinstance(request, dict) or request.get('mode') not in BUILDERS:
        raise ValueError('Saved analysis lacks reproducible inputs.')
    snapshot = input_snapshot(state, row['dependencies'])
    snapshot['revision'] = request['expected_revision']
    legacy_screen = request['mode'] == 'screen' and 'source_resolution' not in value
    if legacy_screen:
        # Old candidate paths never read linked evidence and therefore did
        # not pin it. Replaying against today's source would invent an input.
        from .research_analysis import build_screen
        regenerated, _ = build_screen(snapshot, request, now=_timestamp(value['as_of']), check=check, legacy=True)
    else:
        regenerated, _, _ = build(snapshot, request, now=_timestamp(value['as_of']), check=check)
    expected = {key: item for key, item in value.items() if key != 'request'}
    regenerated = _historical_screen_contract(regenerated, expected)
    _restore_legacy_screen_reasons(regenerated, expected)
    stale = _freshness(state, row, now, memory=memory, data_root=data_root)
    try:
        current, dependencies, _ = build(state, dict(request, expected_revision=state['revision']), now=now, check=check)
        if legacy_screen:
            current.pop('source_resolution', None)
        _restore_legacy_screen_reasons(current, expected)
        # The clock is expected to advance. Freshness, data and membership are not.
        def semantic_pins(pins):
            return [{k: v for k, v in pin.items() if not (k == 'revision' and pin.get('scope') in {'cost', 'forecast'})}
                    for pin in pins]
        if semantic_pins(dependencies) != semantic_pins(row['dependencies']) or _current_inputs_result(current) != _current_inputs_result(expected):
            stale.append('calculation_inputs_or_population_changed')
    except (ValueError, KeyError) as exc:
        stale.append('calculation_inputs_unavailable:' + type(exc).__name__)
    return {'task_id': state['task']['id'], 'record_id': value['id'], 'record_kind': 'analyses',
            'record_revision': row['revision'], 'arithmetic_reproducible': regenerated == expected,
            'inputs_current': not stale, 'stale_reasons': sorted(set(stale)),
            'forecast_verified': False, 'meaning': 'Replays saved arithmetic, not source truth or future performance.'}
