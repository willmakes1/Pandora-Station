"""On-demand research calculations, durable inputs and compact receipts."""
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


def result_page(state, row, *, offset=0, limit=20):
    from .research_workspace import _receipt, _page
    value = row['payload']
    # Saved records retain complete rows and inputs; replies page them and never
    # echo an entire order book, evidence source or frozen forecast population.
    result = dict(_receipt(state), record_id=value['id'], record_revision=row['revision'],
                  record_kind='analyses', analysis_type=value.get('analysis_type'), saved=True,
                  read_request={'mode': 'read', 'task_id': state['task']['id'], 'kind': 'analyses',
                                'id': value['id'], 'revision': row['revision']})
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


def verify_analysis(state, row, *, now, check, memory=None, data_root=None):
    from .research_workspace import _freshness, _timestamp
    value = row['payload']
    request = value.get('request')
    if not isinstance(request, dict) or request.get('mode') not in BUILDERS:
        raise ValueError('Saved analysis lacks reproducible inputs.')
    snapshot = input_snapshot(state, row['dependencies'])
    snapshot['revision'] = request['expected_revision']
    regenerated, _, _ = build(snapshot, request, now=_timestamp(value['as_of']), check=check)
    expected = {key: item for key, item in value.items() if key != 'request'}
    stale = _freshness(state, row, now, memory=memory, data_root=data_root)
    try:
        current, dependencies, _ = build(state, dict(request, expected_revision=state['revision']), now=now, check=check)
        # The clock is expected to advance. Freshness, data and membership are not.
        ignore = {'as_of'}
        def semantic_pins(pins):
            return [{k: v for k, v in pin.items() if not (k == 'revision' and pin.get('scope') in {'cost', 'forecast'})}
                    for pin in pins]
        if semantic_pins(dependencies) != semantic_pins(row['dependencies']) or {k: v for k, v in current.items() if k not in ignore} != {
                k: v for k, v in expected.items() if k not in ignore}:
            stale.append('calculation_inputs_or_population_changed')
    except (ValueError, KeyError) as exc:
        stale.append('calculation_inputs_unavailable:' + type(exc).__name__)
    return {'task_id': state['task']['id'], 'record_id': value['id'], 'record_kind': 'analyses',
            'record_revision': row['revision'], 'arithmetic_reproducible': regenerated == expected,
            'inputs_current': not stale, 'stale_reasons': sorted(set(stale)),
            'forecast_verified': False, 'meaning': 'Replays saved arithmetic, not source truth or future performance.'}
