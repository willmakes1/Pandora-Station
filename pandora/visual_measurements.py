"""Model-chosen pixel tests over public observations only. No environment access."""
from __future__ import annotations

from copy import deepcopy
from functools import lru_cache

from .vision_messages import MAX_EDGE
from .visual_expression import measure, parse_measure, parse_measure_field
from .visual_inspection import INSPECTION_SCHEMA, known_frame


_FIELDS = {
    'expr': deepcopy(INSPECTION_SCHEMA['properties']['expr']),
    'expected': {'anyOf': [
        {'type': 'boolean'}, {'type': 'integer', 'minimum': 0, 'maximum': MAX_EDGE ** 2},
        {'type': 'array', 'minItems': 4, 'maxItems': 4,
         'items': {'type': 'integer', 'minimum': 0, 'maximum': MAX_EDGE}},
        {'type': 'null'}]},
}
MEASURE_SCHEMA = {'type': 'object', 'required': ['expr', 'expected'], 'additionalProperties': False,
    'properties': {**_FIELDS, 'each': {'type': 'boolean'}}}
REPLAY_SCHEMA = {'type': 'object', 'required': ['kind', 'operation', 'ids', 'expr', 'expected'],
    'additionalProperties': False, 'properties': {
        'kind': {'type': 'string', 'const': 'inspect'},
        'operation': {'type': 'string', 'const': 'replay'},
        'ids': {'type': 'array', 'minItems': 1, 'maxItems': 8,
                'items': {'type': 'string', 'pattern': '^t[1-9][0-9]*$'}}, **_FIELDS}}

# Exact types matter here: a boolean must never pass as a pixel count.
_RESULT_TYPES = {'count': (int,), 'any': (bool,), 'all': (bool,), 'box': (list, type(None))}
_TYPE_NAMES = {bool: 'bool', int: 'int>=0', list: 'xywh', type(None): 'null'}
EXPECTED_GUIDE = 'expected: ' + ', '.join(
    key + '=' + '|'.join(_TYPE_NAMES[t] for t in types) for key, types in _RESULT_TYPES.items())


def validate_measure(test, *, expr_path=('prediction', 'measure', 'expr')):
    """Check types as well as grammar before committing a decision or action."""
    if (type(test) is not dict or not _FIELDS.keys() <= test.keys()
            or test.keys() - MEASURE_SCHEMA['properties'].keys()
            or type(test.get('each', False)) is not bool):
        raise ValueError('Prediction measure requires expr, expected and optionally each (boolean).')
    parsed = parse_measure_field(test['expr'], expr_path)
    reduction = parsed[1][0]
    value = test['expected']
    valid = type(value) in _RESULT_TYPES[reduction]
    if valid and reduction == 'count':
        valid = 0 <= value <= MAX_EDGE ** 2
    elif valid and reduction == 'box' and value is not None:
        valid = (len(value) == 4
            and all(type(i) is int for i in value) and min(value[:2]) >= 0 and min(value[2:]) > 0
            and value[0] + value[2] <= MAX_EDGE and value[1] + value[3] <= MAX_EDGE)
    if not valid:
        raise ValueError('Measure expected: count needs a nonnegative integer, any/all a boolean, '
                         'box [x,y,width,height] or null for no selected pixels.')
    return parsed


def comparison(pixels, test, before, after):
    """A lone a reads the result. A pair binds a to the input and b to the result."""
    return _compare(pixels, test['expected'], parse_measure(test['expr']), before, after)


def _compare(pixels, expected, parsed, before, after, decode=None):
    from .decision_checks import compare
    from .visual_changes import _pixels
    arity, plan = parsed
    ids = [before, after] if arity == 2 else [after]
    if not all(known_frame(pixels, key) for key in ids):
        raise ValueError('Measurements require known public frame IDs.')
    if arity == 2 and any(pixels[before][k] != pixels[after][k] for k in ('width', 'height')):
        return {'result': 'inconclusive', 'reason': 'different_frame_sizes'}
    frames = [decode(key) if decode else _pixels(pixels[key]) for key in ids]
    observed = measure(plan, frames, 0, 0)
    if plan[0] == 'box':
        result = 'matched' if observed == expected else 'mismatch'
    else:
        result = compare(observed, 'eq', expected)
    return {'result': 'inconclusive' if result == 'unknown' else result, 'observed': observed}


def measurement_receipt(pixels, test, receipt, transitions, ids):
    """Show a single counterexample or the final result, with exact evidence handles."""
    each = test.get('each', False)
    result = dict(deepcopy(test), source='host', scope='step_pixels' if each else 'endpoint_pixels')
    previous = receipt['before_observation_id']
    for index, key in enumerate(ids, 1):
        row = transitions[key]
        if previous != row['before_observation_id']:
            return dict(result, result='inconclusive', reason='observation_gap')
        previous = row['after_observation_id']
        if each and (row['measurement']['result'] != 'matched' or key == ids[-1]):
            result.update(row['measurement'], transition_id=key, step=index,
                          before_id=row['before_id'], after_id=row['after_id'])
            if result['result'] != 'matched' or receipt['status'] == 'completed':
                return result
    if receipt['status'] != 'completed':
        return dict(result, result='inconclusive', reason='incomplete_sequence')
    result.update(comparison(pixels, test, receipt['before_id'], receipt['after_id']),
                  first_transition_id=ids[0], last_transition_id=ids[-1],
                  before_id=receipt['before_id'], after_id=receipt['after_id'])
    return result


def replay(pixels, transitions, request, *, validate_only=False):
    """Retrospective checks use exact accepted transition IDs, never proposed controls."""
    ids = request.get('ids')
    if (request.keys() != REPLAY_SCHEMA['properties'].keys()
            or request['kind'] != 'inspect' or request['operation'] != 'replay'
            or type(ids) is not list or not 1 <= len(ids) <= 8
            or any(type(key) is not str or key not in transitions for key in ids)
            or len(set(ids)) != len(ids)):
        raise ValueError('Inspect replay requires 1–8 distinct recorded transition IDs, expr and expected.')
    test = {k: deepcopy(request[k]) for k in _FIELDS}
    parsed = validate_measure(test, expr_path=('recall', 'expr'))
    if validate_only:
        return
    # Consecutive transitions share an endpoint. Retain one frame for this call only.
    from .visual_changes import _pixels
    @lru_cache(maxsize=1)
    def decode(key):
        return _pixels(pixels[key])

    items = []
    for key in ids:
        row = transitions[key]
        result = _compare(pixels, test['expected'], parsed, row['before_id'], row['after_id'], decode)
        items.append(dict(result, transition_id=key, before_id=row['before_id'], after_id=row['after_id']))
    from .decision_checks import history_summary
    summary = history_summary((row['transition_id'], row['result']) for row in items)
    return dict(test, kind='inspect', operation='replay', scope='recorded_pixels_only', items=items,
                summary=summary, total=len(items), offset=0, next_offset=None)
