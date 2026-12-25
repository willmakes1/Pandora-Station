"""Deterministic screening and sensitivity from saved research, never forecasts.

No network, model, policy changes or writes. Builders return a derived record
and exact source pins for the ordinary revision-checked research dispatcher.
"""
from copy import deepcopy
from datetime import timedelta
from decimal import Decimal, InvalidOperation, localcontext
import json
import re

from .research_status import field_state


LEGACY_MEASUREMENT_REASON = 'missing_invalid_or_unit_mismatched_measurement'
SCREEN_SOURCE_RESOLUTION = 'candidate_then_linked_v1'
# Only these reasons replace the legacy catch-all. Staleness has always had
# its own reason and is still checked exactly when replaying saved analyses.
SCREEN_DETAIL_REASONS = frozenset({
    'missing_path', 'null_value', 'empty_value', 'non_numeric', 'invalid_timestamp',
    'unit_mismatch', 'missing_source', 'invalid_source_json', 'missing_source_locator',
})
_INVALID_JSON = object()


class _UnknownMeasurement(Exception):
    """Carry a fixed diagnostic code, never a saved value or parser message."""

    def __init__(self, reason):
        self.reason = reason


def _number(value, name):
    if type(value) not in (str, int, float, Decimal):
        raise ValueError(name + ' must be a finite decimal.')
    try:
        number = Decimal(str(value))
    except InvalidOperation as exc:
        raise ValueError(name + ' must be a finite decimal.') from exc
    if not number.is_finite() or len(number.as_tuple().digits) > 40 or abs(number.as_tuple().exponent) > 40:
        raise ValueError(name + ' must be a finite decimal with bounded precision.')
    return number


def _pointer(value, path, *, reason='missing_path', measurement=False, candidate=False):
    # An empty pointer selects the root. Retain the original freshness and
    # citation checks for root measurements, even after a failed JSON parse.
    if value is _INVALID_JSON and path:
        raise _UnknownMeasurement('invalid_source_json')
    if not isinstance(path, str) or len(path) > 512 or path and not path.startswith('/'):
        raise _UnknownMeasurement(reason)
    if not path:
        return value
    parts = path[1:].split('/')
    for index, raw in enumerate(parts):
        if re.search(r'~(?![01])', raw):
            raise _UnknownMeasurement(reason)
        key = raw.replace('~1', '/').replace('~0', '~')
        if measurement:
            # A present, unusable parent is not permission to replace an
            # authored value. Report null even for a nested /amount/value.
            if value is None:
                raise _UnknownMeasurement('null_value')
            if candidate and index and field_state(value):
                raise _UnknownMeasurement('empty_value')
            if not isinstance(value, (dict, list)):
                raise _UnknownMeasurement('wrong_pointer')
            # Selecting a typed measurement's scalar must not discard its
            # unit or citation. This still requires the exact /value key.
            if (index == len(parts) - 1 and key == 'value' and isinstance(value, dict)
                    and value.keys() & {'unit', 'currency', 'evidence_id'}):
                if 'value' in value:
                    return value
                if candidate:
                    raise _UnknownMeasurement('wrong_pointer')
        if isinstance(value, dict) and key in value:
            value = value[key]
        elif isinstance(value, list) and re.fullmatch(r'0|[1-9][0-9]*', key):
            position = int(key)
            if position >= len(value):
                raise _UnknownMeasurement(reason)
            value = value[position]
        elif measurement and isinstance(value, list):
            raise _UnknownMeasurement('wrong_pointer')
        else:
            raise _UnknownMeasurement(reason)
    return value


def _linked_measurement(source, candidate, path, *, legacy):
    try:
        return _pointer(source, path, measurement=not legacy)
    except _UnknownMeasurement as exc:
        if legacy or exc.reason != 'missing_path':
            raise
        # Diagnose demonstrable root or preview mistakes only. No alternate
        # path or reverse lookup ever supplies a measurement.
        checks = [(candidate, path, 'wrong_source')]
        if path.startswith('/values/'):
            checks.append((source, path.removeprefix('/values'), 'wrong_pointer'))
        for obj, pointer, reason in checks:
            try:
                _pointer(obj, pointer)
            except _UnknownMeasurement:
                continue
            raise _UnknownMeasurement(reason) from None
        raise


def _same_currency(source, requested):
    if source == requested:
        return True
    return (isinstance(source, str) and re.fullmatch('[A-Za-z]{3}', source) is not None
            and re.fullmatch('[A-Za-z]{3}', requested) is not None and source.upper() == requested.upper())


def _measurement_number(value, criterion, metric, current, *, legacy=False):
    from .research_workspace import _timestamp
    relative = criterion.get('transform') == 'days_until'
    invalid = 'invalid_timestamp' if relative else 'non_numeric'
    source_unit = None
    if isinstance(value, dict):
        # Only an explicit currency field can identify a currency code.
        # Ordinary units can be case sensitive even at three characters.
        source_unit = value.get('unit', value.get('currency') if legacy else None)
        if not relative and source_unit is not None and source_unit != criterion['unit']:
            raise _UnknownMeasurement('unit_mismatch')
        if not relative and not legacy and value.get('currency') is not None:
            if not _same_currency(value['currency'], criterion['unit']):
                raise _UnknownMeasurement('unit_mismatch')
            source_unit = value['currency']
        if 'value' not in value:
            raise _UnknownMeasurement(invalid if value else 'empty_value')
        value = value['value']
    if not relative:
        metric['unit_basis'] = 'source' if source_unit is not None else 'declared'
    if value is _INVALID_JSON:
        raise _UnknownMeasurement('invalid_source_json')
    state = field_state(value)
    if state:
        raise _UnknownMeasurement(state + '_value')
    try:
        if not relative:
            return _number(value, 'metric')
        timestamp = _timestamp(value)
    except ValueError:
        raise _UnknownMeasurement(invalid) from None
    delta = timestamp - current
    with localcontext() as precision:
        precision.prec = 80
        seconds = Decimal(delta.days * 86400 + delta.seconds) + Decimal(delta.microseconds) / Decimal(1000000)
        number = seconds / Decimal(86400)
    metric['transform'] = 'days_until'
    metric['timestamp'] = timestamp.isoformat()
    metric['unit_basis'] = 'calculated_days_from_timestamp'
    return number


def _ratio(numerator, denominator):
    with localcontext() as precision:
        precision.prec = 80
        return numerator / denominator


def _json_content(text):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError('Duplicate source JSON field.')
            result[key] = value
        return result
    def invalid(text):
        raise ValueError('Nonfinite source value.')
    return json.loads(text, object_pairs_hook=pairs, parse_float=Decimal, parse_constant=invalid)


def request_variants():
    ident = {'type': 'string', 'pattern': r'^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$'}
    number = {'anyOf': [{'type': 'number'}, {'type': 'string', 'pattern': r'^-?[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?$'}]}
    def obj(required, **fields):
        return {'type': 'object', 'required': list(required), 'properties': fields, 'additionalProperties': False}
    common = {'task_id': ident, 'id': ident, 'expected_revision': {'type': 'integer', 'minimum': 0},
              'offset': {'type': 'integer', 'minimum': 0}, 'limit': {'type': 'integer', 'minimum': 1, 'maximum': 100}}
    criterion = obj(('id', 'source', 'pointer', 'unit'), id=ident,
                    source={'enum': ['evidence', 'candidate'],
                            'description': 'Evidence addresses the linked source object. Candidate checks its payload first, then only an absent path at the identical pointer in its current linked object. Explicit null or invalid values stay unknown.'},
                    pointer={'type': 'string', 'maxLength': 512, 'pattern': r'^(?:/.*)?$'},
                    transform={'enum': ['identity', 'days_until'], 'default': 'identity',
                               'description': 'days_until converts a timezone-aware source timestamp into signed fractional days from calculation time; requires unit=days.'},
                    observed_at_pointer={'type': 'string', 'maxLength': 512, 'pattern': r'^(?:/.*)?$',
                                         'description': 'Optional source timestamp pointer relative to the same candidate/source object.'},
                    unit={'type': 'string', 'minLength': 1, 'maxLength': 40}, minimum=number, maximum=number)
    criterion['anyOf'] = [{'required': ['minimum']}, {'required': ['maximum']}]
    criterion['allOf'] = [{'if': {'required': ['transform'], 'properties': {'transform': {'const': 'days_until'}}},
                           'then': {'properties': {'unit': {'const': 'days'}}}}]
    screen = obj(('mode', 'task_id', 'id', 'expected_revision', 'criteria', 'max_age_seconds'),
                 mode={'const': 'screen'}, **common,
                 criteria={'type': 'array', 'minItems': 1, 'maxItems': 64, 'items': criterion},
                 candidate_ids={'type': 'array', 'minItems': 1, 'maxItems': 2000, 'uniqueItems': True, 'items': ident},
                 max_age_seconds={'type': 'integer', 'minimum': 1, 'maximum': 315360000})
    scenario = obj(('id',), id=ident, probability_shift=number, unit_cost_shift=number,
                   candidate_ids={'type': 'array', 'minItems': 1, 'maxItems': 2000, 'uniqueItems': True, 'items': ident})
    scenario['anyOf'] = [{'required': ['probability_shift']}, {'required': ['unit_cost_shift']}]
    sensitivity = obj(('mode', 'task_id', 'id', 'expected_revision', 'ranking_id', 'scenarios'),
                      mode={'const': 'sensitivity'}, **common, ranking_id=ident,
                      scenarios={'type': 'array', 'minItems': 1, 'maxItems': 64, 'items': scenario},
                      top_n={'type': 'integer', 'minimum': 1, 'maximum': 100, 'default': 10})
    return [screen, sensitivity]


def _validate(request, mode):
    from jsonschema import Draft202012Validator
    schema = next(row for row in request_variants() if row['properties']['mode']['const'] == mode)
    error = next(Draft202012Validator(schema).iter_errors(request), None)
    if error is not None:
        raise ValueError('Research ' + mode + ': ' + error.message)


def build_screen(state, request, *, now, check=None, legacy=False):
    from .research_workspace import _latest, _pin, _ds, _timestamp, _freshness, _id
    _validate(request, 'screen')
    current = _timestamp(now) if isinstance(now, str) else now
    if current.tzinfo is None:
        raise ValueError('Screening clock must have a timezone.')
    criteria, seen = [], set()
    for source in request['criteria']:
        if source['id'] in seen:
            raise ValueError('Screening criterion IDs must be unique.')
        seen.add(source['id'])
        row = deepcopy(source)
        for field in ('minimum', 'maximum'):
            if field in row:
                row[field] = _number(row[field], field)
        if row.get('minimum', Decimal('-Infinity')) > row.get('maximum', Decimal('Infinity')):
            raise ValueError('Criterion minimum exceeds maximum.')
        # Validate pointer syntax independently of the source's shape.
        if any(re.search(r'~(?![01])', row[field]) for field in ('pointer', 'observed_at_pointer') if field in row):
            raise ValueError('Invalid JSON Pointer escape.')
        criteria.append(row)
    identifiers = request.get('candidate_ids', sorted(state['records']['candidates']))
    dependencies, cache, evidence_cache, freshness_cache, missing = {}, {}, {}, {}, set()
    expirations, source_deadlines = [], []
    def observed_expiry(value):
        timestamp = _timestamp(value)
        # A future observation remains unknown; do not manufacture a future
        # freshness lease from it. Missing/invalid timestamps raise to the
        # per-measurement unknown path below.
        if timestamp <= current:
            try:
                expirations.append(timestamp + timedelta(seconds=request['max_age_seconds']))
            except OverflowError as exc:
                raise ValueError('Observation expiry is outside the timestamp range.') from exc
        return timestamp
    def evidence(identifier):
        try:
            _id(identifier)
        except ValueError:
            raise _UnknownMeasurement('missing_source') from None
        if identifier not in evidence_cache:
            item = _latest(state, 'evidence', identifier)
            evidence_cache[identifier] = item
            if item is not None:
                dependencies[('evidence', identifier)] = _pin(state, 'evidence', identifier)
            else:
                missing.add(('evidence', identifier))
        if evidence_cache[identifier] is None:
            raise _UnknownMeasurement('missing_source')
        return evidence_cache[identifier]
    def fresh(row):
        key = row['sha256']
        if key not in freshness_cache:
            freshness_cache[key] = _freshness(state, row, current, max_age=request['max_age_seconds'], check_library=False)
        return freshness_cache[key]
    def linked_object(source, metadata, *, fallback):
        key = source['sha256']
        if fallback:
            if 'source_locator' not in metadata:
                raise _UnknownMeasurement('missing_source_locator')
            if 'source_sha256' in metadata and not metadata['source_sha256']:
                raise _UnknownMeasurement('unverified_source_binding')
            # An unpinned index cannot identify the same object across
            # revisions. A declared, unique identity can establish that.
            if (source['revision'] > 1 and not metadata.get('source_sha256')
                    and 'source_identity' not in metadata):
                raise _UnknownMeasurement('unverified_source_binding')
        if key not in cache:
            try:
                cache[key] = _json_content(source['payload']['content'])
            except (ValueError, TypeError, KeyError, RecursionError, InvalidOperation):
                cache[key] = _INVALID_JSON
        document = cache[key]
        locator = metadata.get('source_locator', '')
        item = _pointer(document, locator, reason='missing_source_locator')
        if not legacy:
            if document is _INVALID_JSON:
                raise _UnknownMeasurement('invalid_source_json')
            if 'source_identity' in metadata:
                from .research_provenance import located_identity_matches
                try:
                    matches = located_identity_matches(document, locator, metadata['source_identity'], cache, key)
                except (ValueError, KeyError, IndexError, TypeError, RecursionError):
                    matches = False
                if not matches:
                    raise _UnknownMeasurement('unverified_source_binding')
            if fallback and not isinstance(item, dict):
                raise _UnknownMeasurement('source_not_object')
        return item
    rows = []
    for identifier in identifiers:
        if check:
            check()
        record = _latest(state, 'candidates', identifier)
        if record is None:
            missing.add(('candidates', identifier))
            rows.append({'candidate_id': identifier, 'status': 'unknown', 'reasons': ['missing_candidate'], 'metrics': []})
            continue
        dependencies[('candidates', identifier)] = _pin(state, 'candidates', identifier)
        candidate = record['payload']
        metrics = []
        metadata = candidate.get('metadata') or {}
        for criterion in criteria:
            if check:
                check()
            metric = {'id': criterion['id'], 'unit': criterion['unit'], 'status': 'unknown', 'value': None}
            try:
                evidence_id = metadata.get('source_evidence_id')
                linked = criterion['source'] == 'evidence'
                if not linked:
                    source_value = candidate
                    try:
                        value = _pointer(candidate, criterion['pointer'], measurement=not legacy, candidate=True)
                    except _UnknownMeasurement as exc:
                        if legacy or exc.reason != 'missing_path':
                            raise
                        linked = True
                    else:
                        if isinstance(value, dict):
                            evidence_id = value.get('evidence_id', evidence_id)
                source_record = evidence(evidence_id)
                if linked:
                    fallback = criterion['source'] == 'candidate'
                    if not legacy and (fresh(record) or fresh(source_record)):
                        metric['evidence_id'] = evidence_id
                        observed_expiry(source_record['payload'].get('observed_at'))
                        metric['stale_reasons'] = sorted(set(fresh(record) + fresh(source_record)))
                        raise _UnknownMeasurement('stale_input')
                    source_value = linked_object(source_record, metadata, fallback=fallback)
                    value = _linked_measurement(source_value, candidate, criterion['pointer'], legacy=legacy)
                    metric['basis'] = 'source_observation'
                    if fallback:
                        metric['resolved_source'] = 'evidence'
                else:
                    metric['basis'] = 'authored_measurement_with_citation'
                metric['evidence_id'] = evidence_id
                observed_expiry(source_record['payload'].get('observed_at'))
                if not legacy and source_record['payload'].get('valid_until'):
                    source_deadlines.append(_timestamp(source_record['payload']['valid_until']))
                stale = sorted(set(fresh(record) + fresh(source_record)))
                metric['freshness_basis'] = 'evidence_observed_at'
                if 'observed_at_pointer' in criterion:
                    timestamp = observed_expiry(_pointer(source_value, criterion['observed_at_pointer']))
                    metric['source_observed_at'] = timestamp.isoformat()
                    metric['freshness_basis'] = 'source_and_evidence_observed_at'
                    if not 0 <= (current - timestamp).total_seconds() <= request['max_age_seconds']:
                        stale.append('stale_or_future_metric_observation')
                if stale:
                    metric['reason'] = 'stale_input'
                    metric['stale_reasons'] = stale
                else:
                    number = _measurement_number(value, criterion, metric, current, legacy=legacy)
                    metric['value'] = _ds(number)
                    passed = (('minimum' not in criterion or number >= criterion['minimum']) and
                              ('maximum' not in criterion or number <= criterion['maximum']))
                    metric['status'] = 'pass' if passed else 'fail'
            except _UnknownMeasurement as exc:
                metric['reason'] = exc.reason
            except ValueError:
                # A retained observation or freshness timestamp failed validation.
                metric['reason'] = 'invalid_timestamp'
            except (TypeError, KeyError, IndexError, RecursionError):
                metric['reason'] = 'missing_source'
            metrics.append(metric)
        status = 'fail' if any(m['status'] == 'fail' for m in metrics) else (
                 'unknown' if any(m['status'] == 'unknown' for m in metrics) else 'pass')
        rows.append({'candidate_id': identifier, 'title': candidate.get('title', identifier),
                     'status': status, 'metrics': metrics})
    result = {'id': request['id'], 'analysis_type': 'screen', 'as_of': current.isoformat(),
             **({'valid_until': min(expirations).isoformat(),
                 'observed_at': (min(expirations) - timedelta(seconds=request['max_age_seconds'])).isoformat(),
                 'observation_basis': 'Earliest retained source or declared metric timestamp; as_of is calculation time.'}
                if expirations else {}),
             'criteria': deepcopy(request['criteria']), 'max_age_seconds': request['max_age_seconds'],
             'candidate_ids': list(identifiers),
             'missing_refs': [{'kind': kind, 'id': identifier} for kind, identifier in sorted(missing)],
             'rows': rows, 'coverage': {'examined': len(rows), **{status: sum(r['status'] == status for r in rows)
                                                               for status in ('pass', 'fail', 'unknown')}},
             'meaning': 'Numerical screening under declared units and thresholds; no candidate eligibility, forecast or rank was changed. '
                        'Scalar units are supplied assumptions, not converted or independently verified. Source truth is unverified.'}
    from .research_screen_validity import screen_recheck_at
    if not legacy:
        result['source_resolution'] = SCREEN_SOURCE_RESOLUTION
    recheck = screen_recheck_at(result)
    if recheck is not None:
        result['recheck_at'] = recheck.isoformat()
        result['valid_until'] = min([recheck, *expirations]).isoformat()
        result['time_basis'] = 'Relative-time checks must be recalculated at recheck_at; source freshness is separate.'
    if source_deadlines and 'valid_until' in result:
        # The source's own expiry can precede both the chosen TTL and the
        # first threshold crossing. It never changes the observation time.
        result['valid_until'] = min(_timestamp(result['valid_until']), min(source_deadlines)).isoformat()
    return result, list(dependencies.values())


_METRICS = {'expected_value', 'conservative_value', 'expected_profit', 'conservative_profit',
            'return_on_cost', 'conservative_return_on_cost'}


def build_sensitivity(state, request, *, now, check=None):
    from .research_workspace import _latest, _pin, _ds, _timestamp, _freshness
    _validate(request, 'sensitivity')
    current = _timestamp(now) if isinstance(now, str) else now
    ranking = _latest(state, 'rankings', request['ranking_id'])
    if ranking is None:
        raise ValueError('The saved ranking does not exist.')
    stale = _freshness(state, ranking, current, check_library=False)
    if stale:
        raise ValueError('Ranking inputs changed or expired; recompute the ranking before sensitivity analysis.')
    saved = ranking['payload']
    metric = saved['policy']['metric']
    if metric not in _METRICS:
        raise ValueError('This ranking metric has no declared sensitivity calculation.')
    if not saved.get('rows'):
        raise ValueError('Sensitivity requires at least one ranked candidate.')
    scenarios, seen = [], set()
    for row in request['scenarios']:
        if row['id'] in seen:
            raise ValueError('Sensitivity scenario IDs must be unique.')
        seen.add(row['id'])
        scenarios.append((row['id'], _number(row.get('probability_shift', 0), 'probability shift'),
                          _number(row.get('unit_cost_shift', 0), 'unit cost shift'),
                          set(row['candidate_ids']) if 'candidate_ids' in row else None))
    top_n = request.get('top_n', 10)
    source_rows = saved['rows']
    summaries = {}
    for row in source_rows:
        identifier = row['candidate_id']
        if identifier in summaries:
            raise ValueError('Ranking contains duplicate candidate IDs.')
        quantity = _number(row.get('quantity', 1), 'quantity')
        total = _number(row['total_cost'], 'total cost') if 'total_cost' in row else (
                _number(row['price'], 'price') + _number(row['fee_per_contract'], 'fee')) * quantity
        if quantity <= 0 or total < 0:
            raise ValueError('Ranking costs and quantities are invalid.')
        unit_cost = _ratio(total, quantity)
        summaries[identifier] = {'candidate_id': identifier, 'title': row.get('title', identifier),
                                 'baseline_rank': row['rank'], 'rank_min': None, 'rank_max': None,
                                 'top_n_count': 0, 'valid_scenarios': 0, 'invalid_scenarios': 0,
                                 'break_even_probability': _ds(unit_cost),
                                 'probability_margin_to_break_even': _ds(_number(row['probability'], 'probability') - unit_cost),
                                 'score_min': None, 'score_max': None}
    scenario_summaries = []
    with localcontext() as precision:
        precision.prec = 80
        for name, probability_shift, cost_shift, targets in scenarios:
            if targets is not None and targets - summaries.keys():
                raise ValueError('Sensitivity target is not in the saved ranking.')
            scored, invalid = [], 0
            for row in source_rows:
                if check:
                    check()
                item = summaries[row['candidate_id']]
                applied = targets is None or row['candidate_id'] in targets
                delta_p, delta_cost = (probability_shift, cost_shift) if applied else (Decimal(0), Decimal(0))
                probability = _number(row['probability'], 'probability') + delta_p
                low = _number(row['probability_low'], 'probability low') + delta_p
                high = _number(row['probability_high'], 'probability high') + delta_p
                quantity = _number(row.get('quantity', 1), 'quantity')
                total = _number(row['total_cost'], 'total cost') if 'total_cost' in row else (
                        _number(row['price'], 'price') + _number(row['fee_per_contract'], 'fee')) * quantity
                cost = total / quantity + delta_cost
                if not 0 <= low <= probability <= high <= 1 or cost < 0 or ('return_on_cost' in metric and cost == 0):
                    item['invalid_scenarios'] += 1
                    invalid += 1
                    continue
                expected, conservative = probability - cost, low - cost
                score = {'expected_value': expected, 'conservative_value': conservative,
                         'expected_profit': quantity * expected, 'conservative_profit': quantity * conservative,
                         'return_on_cost': expected / cost if cost else None,
                         'conservative_return_on_cost': conservative / cost if cost else None}[metric]
                scored.append((score, row['candidate_id']))
            scored.sort(key=lambda pair: (-pair[0], pair[1]))
            for rank, (score, identifier) in enumerate(scored, 1):
                item = summaries[identifier]
                item['valid_scenarios'] += 1
                item['rank_min'] = min(item['rank_min'] or rank, rank)
                item['rank_max'] = max(item['rank_max'] or rank, rank)
                item['top_n_count'] += rank <= top_n
                item['score_min'] = score if item['score_min'] is None else min(score, item['score_min'])
                item['score_max'] = score if item['score_max'] is None else max(score, item['score_max'])
            scenario_summaries.append({'id': name, 'probability_shift': _ds(probability_shift),
                                       'unit_cost_shift': _ds(cost_shift), 'valid_count': len(scored),
                                       'candidate_ids': sorted(targets) if targets is not None else 'all_ranked',
                                       'invalid_count': invalid, 'top_candidate_ids': [key for _, key in scored[:top_n]],
                                       'cutoff_score': _ds(scored[min(top_n, len(scored))-1][0]) if scored else None})
    rows = sorted(summaries.values(), key=lambda row: (row['baseline_rank'], row['candidate_id']))
    for row in rows:
        for field in ('score_min', 'score_max'):
            if row[field] is not None:
                row[field] = _ds(row[field])
        row['always_top_n'] = row['top_n_count'] == len(scenarios)
    return ({'id': request['id'], 'analysis_type': 'sensitivity', 'ranking_id': request['ranking_id'],
             'as_of': current.isoformat(), 'metric': metric, 'top_n': top_n,
             'rows': rows, 'scenarios': scenario_summaries,
             'coverage': {'candidate_count': len(rows), 'scenario_count': len(scenarios)},
             'meaning': 'Explicit scenario arithmetic, not a forecast or confidence interval. Probability shifts apply to '
                        'the selected outcome and its supplied bounds. Cost shifts change all-in unit cost; fees are not '
                        're-estimated. Invalid domains are excluded, never clipped. Ties use candidate ID. Top-N stability '
                        'does not establish positive value, independent exposures or future performance.'},
            [_pin(state, 'rankings', request['ranking_id'])])
