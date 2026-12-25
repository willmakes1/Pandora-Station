"""Read-only counts and cross-tabs over projected JSON rows. No storage or I/O."""
from collections import Counter
from decimal import Decimal, InvalidOperation
import hashlib
import json
import operator
import re


_ORDER = {'lt': operator.lt, 'lte': operator.le, 'gt': operator.gt, 'gte': operator.ge}
_STATES = ('value', 'absent', 'null', 'empty', 'unavailable', 'stale')


def exploration_schema():
    name = {'type': 'string', 'minLength': 1, 'maxLength': 64}
    return {
        'group_by': {'type': 'array', 'minItems': 1, 'maxItems': 4, 'uniqueItems': True,
                     'items': name, 'description': 'view=explore counts groups of column names. Use two for a cross-tab.'},
        'filters': {'type': 'array', 'minItems': 1, 'maxItems': 16,
                    'description': 'view=explore ANDs column filters. Exact equality, numeric order (including decimal strings), '
                                   'or state: ' + ', '.join(_STATES) + '.',
                    'items': {'type': 'object', 'required': ['column', 'op', 'value'], 'additionalProperties': False,
                              'properties': {'column': name, 'op': {'enum': ['eq', 'ne', *_ORDER, 'state']},
                                             'value': {'anyOf': [{'type': 'string', 'maxLength': 512},
                                                                 {'type': 'number'}, {'type': 'boolean'}]}}}}}


def _number(value):
    if type(value) in (float, int):
        return Decimal(str(value))
    if isinstance(value, str) and len(value) <= 128 and re.fullmatch(
            r'[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?', value):
        try:
            return Decimal(value)
        except InvalidOperation:
            pass
    return None


def _scalar_key(value):
    # Python equality otherwise silently merges False with 0 and True with 1.
    return ('number' if type(value) in (int, float) else type(value)), value


def _predicate(condition):
    op, target = condition['op'], condition['value']
    if op == 'state':
        if target not in _STATES:
            raise ValueError('Use a field state: ' + ', '.join(_STATES))
        return lambda value, state: state == target
    if op in _ORDER:
        threshold = _number(target)
        if threshold is None:
            raise ValueError('Ordered filters need a numeric threshold.')
        def ordered(value, state):
            number = _number(value)
            return number is not None and _ORDER[op](number, threshold)
        return ordered
    if op not in ('eq', 'ne'):
        raise ValueError('Unknown filter operator.')
    # In particular, a missing or null field never satisfies "not equal".
    expected = _scalar_key(target)
    return lambda value, state: value is not None and (_scalar_key(value) == expected) == (op == 'eq')


def explore_rows(rows, names, *, filters=(), group_by=()):
    """Stream (id, values, field_states) triples. Names refer to projected columns.

    The caller supplies stable input order and explicit states for missing,
    stale, unavailable, null or empty cells. Groups tie-break by first sighting.
    Retain one example ID per group so a value can be checked in its source.
    """
    if (set(group_by) | {item['column'] for item in filters}) - set(names):
        raise ValueError('group_by and filters must use names from columns.')
    tests = [(item['column'], _predicate(item)) for item in filters]
    distinct = {name: set() for name in names}
    states = {name: Counter() for name in names}
    groups, collections = {}, {}

    def key_for(value):
        if not isinstance(value, (list, dict)):
            return _scalar_key(value)
        # Multiple pointers may select the same large nested document. Keep one
        # digest per borrowed object, retaining the reference to prevent ID reuse.
        if id(value) not in collections:
            encoded = json.dumps(value, allow_nan=False, sort_keys=True, separators=(',', ':'))
            collections[id(value)] = value, hashlib.sha256(encoded.encode('ascii')).digest()
        return type(value), collections[id(value)][1]

    scanned = matched = 0
    for identifier, values, labels in rows:
        scanned += 1
        for name in names:
            states[name][labels.get(name, 'value')] += 1
        if not all(test(values.get(name), labels.get(name, 'value')) for name, test in tests):
            continue
        matched += 1
        keys = {name: key_for(value) for name, value in values.items() if value is not None}
        for name, key in keys.items():
            distinct[name].add(key)
        group = tuple(keys.get(name, labels.get(name)) for name in group_by)
        if group not in groups:
            row = {'values': {name: values[name] for name in group_by if name in values},
                   'count': 0, 'sample_id': identifier}
            missing = {name: labels[name] for name in group_by if name in labels}
            if missing:
                row['field_states'] = missing
            groups[group] = row
        groups[group]['count'] += 1
    return {'coverage': {'scanned': scanned, 'matched': matched},
            'field_states': {name: dict(counts) for name, counts in states.items()},
            'distinct': {name: len(keys) for name, keys in distinct.items()},
            'rows': sorted(groups.values(), key=lambda row: -row['count'])}
