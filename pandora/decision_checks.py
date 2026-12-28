"""Typed comparisons of public observations for short-lived decision guards."""
from __future__ import annotations

from math import isfinite
import operator


_OPS = {'eq': operator.eq, 'ne': operator.ne, 'lt': operator.lt,
        'lte': operator.le, 'gt': operator.gt, 'gte': operator.ge}


def compare(observed, op, expected):
    """An unobserved or incompatible value cannot establish even inequality."""
    if type(op) is not str or op not in _OPS:
        return 'unknown'
    if type(expected) in (str, bool):
        if type(observed) is not type(expected) or op not in ('eq', 'ne'):
            return 'unknown'
    else:
        for value in (observed, expected):
            if type(value) not in (int, float) or type(value) is float and not isfinite(value):
                return 'unknown'
    return 'matched' if _OPS[op](observed, expected) else 'mismatch'


def history_summary(observations):
    """Count distinct accepted samples. A single exception stays visible."""
    seen = set()
    counts = {'matched': 0, 'mismatch': 0, 'unknown': 0}
    counter = None
    for ref, outcome in observations:
        if not ref or ref in seen:
            continue
        seen.add(ref)
        counts[outcome if outcome in counts else 'unknown'] += 1
        if outcome == 'mismatch' and not counter:
            counter = ref
    if counter:
        counts['counterexample'] = counter
    return counts


def usable_receipt(receipt):
    """Status/identity checks belong to the host, outside the model predicate."""
    if not isinstance(receipt, dict) or receipt.get('ok') is not True:
        return False
    body = receipt.get('result')
    body = body if isinstance(body, dict) else {}
    for row in (receipt, body, receipt.get('run'), body.get('run'), body.get('test')):
        if not isinstance(row, dict):
            continue
        if (row.get('status') in ('partial', 'pending', 'queued', 'starting', 'running', 'blocked',
                                  'uncertain', 'error', 'failed', 'cancelled', 'interrupted')
                or row.get('state') in ('starting', 'running', 'lost', 'failed', 'timeout')
                or any(row.get(flag) for flag in ('replayed', 'deduplicated', 'reused', 'no_new_evidence',
                    'uncertain', 'truncated', 'source_truncated', 'continuation_blocked', 'error', 'failure'))):
            return False
    return True
