"""Validate a native test's host receipt. Controller judgments are never proof."""
from __future__ import annotations

import re

from .project_contract import MAX_TEST_STEPS, identifier
from .project_display import HEIGHT, MAX_ACTIONS, WIDTH, validate_actions


def _integer(value, lo, hi):
    return type(value) is int and lo <= value <= hi


def _box(box):
    if not isinstance(box, list) or len(box) != 4:
        return False
    x, y, width, height = box
    return (_integer(x, 0, WIDTH - 1) and _integer(y, 0, HEIGHT - 1)
            and _integer(width, 1, WIDTH - x) and _integer(height, 1, HEIGHT - y))


def _digest(value):
    return isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value) is not None


def _metrics(values):
    return (isinstance(values, dict) and len(values) <= 16 and all(
        isinstance(name, str) and re.fullmatch('[A-Za-z][A-Za-z0-9_]{0,39}', name)
        and type(value) in (float, int) and abs(value) <= 1e15
        for name, value in values.items()))


def _frames(samples, steps, final):
    if not isinstance(samples, list) or not 1 <= len(samples) <= 4:
        return False
    previous = -1
    for item in samples:
        if not isinstance(item, dict):
            return False
        step, digest, boxes = item.get('step'), item.get('sha256'), item.get('boxes', [])
        if (not _integer(step, previous + 1, steps) or (previous == -1 and step != 0)
                or not _digest(digest) or item.get('path') != f'preview-frames/{digest}.png'
                or not _integer(item.get('width'), WIDTH, WIDTH)
                or not _integer(item.get('height'), HEIGHT, HEIGHT)
                or not _integer(item.get('bytes'), 1, 5 * 1024**2)
                or not isinstance(boxes, list) or len(boxes) > 24 or not all(map(_box, boxes))):
            return False
        if 'input' in item:
            validate_actions([item['input']])
        previous = step
    # The ordinary final receipt is the one used by the build verification path.
    return (previous == steps and isinstance(final, dict) and len(final) == 5
            and all(type(final.get(key)) is type(samples[-1][key]) and final[key] == samples[-1][key]
                    for key in ('path', 'sha256', 'width', 'height', 'bytes')))


def valid_test_result(payload, data):
    """Check the validated request against a complete guest test or replay reply."""
    try:
        mode, run, test = payload['mode'], data['run'], data['test']
        if (data.get('ok') is not True or data.get('uncertain') or data.get('error')
                or run.get('input_owner') != 'agent' or run['run_id'] != identifier(payload['run_id'])
                or run.get('state') != 'running' or (run.get('preview') or {}).get('kind') != 'native'
                or run.get('runtime') == 'editor'):
            return False
        identifier(test['id'])
        steps = test['steps']
        if (not _integer(steps, 0, MAX_TEST_STEPS) or not _integer(data['executed'], 0, MAX_ACTIONS * steps)
                or not _integer(test.get('inputs', 0), 0, data['executed'])
                or not _integer(test['seed'], 0, 2**32 - 1) or not _digest(test['controller_sha256'])
                or not _metrics(test['metrics'])):
            return False
        if mode == 'test':
            if (test['status'] not in ('observed', 'window_end') or steps > payload.get('steps', 120)
                    or test['controller_sha256'] != payload['expected_sha256']
                    or test['seed'] != payload.get('seed', 0)):
                return False
        elif mode == 'replay':
            if (test['status'] != 'replayed' or test['from_run_id'] != identifier(payload['from_run_id'])
                    or test['test_id'] != identifier(payload['test_id'])):
                return False
        else:
            return False
        return _frames(test['frames'], steps, data['frame'])
    except (AttributeError, KeyError, TypeError, ValueError):
        return False
