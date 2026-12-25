"""Clock validity for saved numerical screens, including older stored records.

No new measurements, classifications or writes: a boundary only says that a
saved calculation must be run again with the caller's existing criteria.
"""
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation, ROUND_CEILING, ROUND_FLOOR, localcontext


_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
_DAY_US = Decimal(86400000000)


def _time(value):
    result = datetime.fromisoformat(value.replace('Z', '+00:00')) if isinstance(value, str) else value
    if not isinstance(result, datetime) or result.tzinfo is None or result.utcoffset() is None:
        raise ValueError('Screen timestamps must include a timezone.')
    return result.astimezone(timezone.utc)


def _number(value):
    if type(value) not in (str, int, float, Decimal):
        raise ValueError('Screen threshold must be a finite decimal.')
    try:
        result = Decimal(str(value))
    except InvalidOperation as exc:
        raise ValueError('Screen threshold must be a finite decimal.') from exc
    if not result.is_finite() or len(result.as_tuple().digits) > 40 or abs(result.as_tuple().exponent) > 40:
        raise ValueError('Screen threshold must be a bounded finite decimal.')
    return result


def _crossing(timestamp, threshold, *, lower):
    """First representable instant at which an inclusive bound changes truth."""
    delta = timestamp - _EPOCH
    timestamp_us = (delta.days * 86400 + delta.seconds) * 1000000 + delta.microseconds
    with localcontext() as precision:
        precision.prec = 100
        crossing_us = Decimal(timestamp_us) - _number(threshold) * _DAY_US
        # days_until <= maximum starts passing AT the boundary. >= minimum
        # remains passing AT the boundary and fails immediately afterwards.
        crossing_us = (crossing_us.to_integral_value(rounding=ROUND_FLOOR) + 1 if lower else
                       crossing_us.to_integral_value(rounding=ROUND_CEILING))
    try:
        return _EPOCH + timedelta(microseconds=int(crossing_us))
    except OverflowError:
        # A finite bound outside datetime's supported range cannot change its
        # truth during a representable clock instant.
        return None


def _time_dependent(payload):
    return payload.get('analysis_type') == 'screen' and any(
        isinstance(row, dict) and row.get('transform') == 'days_until'
        for row in payload.get('criteria', []))


def screen_source_validity(state, payload):
    """Flag old unresolved lookups and newly available records without replay."""
    from .research_analysis import LEGACY_MEASUREMENT_REASON, SCREEN_SOURCE_RESOLUTION
    from .research_workspace import _latest
    if any(_latest(state, ref['kind'], ref['id']) for ref in payload.get('missing_refs', ())):
        return 'screen_missing_input_available'
    if 'source_resolution' in payload:
        if payload['source_resolution'] != SCREEN_SOURCE_RESOLUTION:
            return 'unknown_screen_source_resolution'
        return None
    candidates = {c['id'] for c in payload.get('criteria', ()) if c.get('source') == 'candidate'}
    if candidates:
        for item in payload.get('rows', ()):
            if not any(m.get('id') in candidates and m.get('status') == 'unknown' and
                       m.get('reason') in ('missing_path', LEGACY_MEASUREMENT_REASON) and not m.get('basis')
                       for m in item.get('metrics', ())):
                continue
            row = _latest(state, 'candidates', item['candidate_id'])
            metadata = (row['payload'].get('metadata') or {}) if row else {}
            if metadata.get('source_evidence_id') and 'source_locator' in metadata:
                return 'screen_source_resolution_changed'
    return None


def screen_recheck_at(payload):
    """Earliest future threshold crossing relative to this screen's as_of.

    Derive from retained inputs rather than trusting a stored deadline, so
    screens saved before deadline tracking also expire without migration.
    Unknown measurements have no known crossing; they remain unknown.
    """
    if not _time_dependent(payload):
        return None
    calculated = _time(payload.get('as_of'))
    criteria = {row['id']: row for row in payload['criteria']
                if row.get('transform') == 'days_until'}
    crossings = []
    for row in payload.get('rows', []):
        for metric in row.get('metrics', []):
            criterion = criteria.get(metric.get('id'))
            if criterion is None or metric.get('status') not in {'pass', 'fail'}:
                continue
            if criterion.get('unit') != 'days' or not any(k in criterion for k in ('minimum', 'maximum')):
                raise ValueError('A time screen needs explicit day bounds.')
            timestamp = _time(metric.get('timestamp'))
            for name in ('minimum', 'maximum'):
                if name in criterion:
                    crossing = _crossing(timestamp, criterion[name], lower=name == 'minimum')
                    if crossing is not None and crossing > calculated:
                        crossings.append(crossing)
    return min(crossings) if crossings else None


def screen_time_validity(payload, now):
    """Small read-time receipt; does not recompute or change the saved result."""
    result = {'time_dependent': _time_dependent(payload), 'stale': False}
    if not result['time_dependent']:
        return result
    try:
        current, calculated = _time(now), _time(payload.get('as_of'))
        recheck = screen_recheck_at(payload)
        if recheck is not None:
            result['recheck_at'] = recheck.isoformat()
        if current < calculated:
            result.update(stale=True, reason='screen_clock_precedes_calculation')
        elif recheck is not None and current >= recheck:
            result.update(stale=True, reason='screen_time_boundary_crossed')
    except (ValueError, TypeError, KeyError, OverflowError, InvalidOperation):
        result.update(stale=True, reason='invalid_screen_time_basis')
    return result
