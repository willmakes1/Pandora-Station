"""Short-lived operator diagnostics. Never retain arbitrary model text."""
from collections import deque
import re
import threading
import time

from .generation_diagnostics import _PRIVATE_GENERATION

_RECENT = deque(maxlen=32)
_LOCK = threading.Lock()
_LIFETIME = 30 * 60
_VALIDATORS = {
    'enum': 'Unavailable action', 'required': 'Missing action',
    'additionalProperties': 'Extra fields', 'type': 'Wrong data type',
    'const': 'Unexpected action', 'json': 'Unreadable response',
}


def _summary(raw, validator):
    """Describe only registered vocabulary or coarse syntax. No excerpts."""
    from .conversation_tools import CONVERSATION_ACTIONS
    from .operation_routes import OPERATION_ROUTES, PAYLOAD_MODE_ROUTES
    issue = _VALIDATORS.get(validator, 'Invalid selection')
    if not isinstance(raw, str):
        return issue
    item = raw.strip()
    if not item:
        return 'Empty selection'
    match = re.fullmatch(r'([a-zA-Z][a-zA-Z0-9_]*)([.!?]?)', item)
    if match:
        word, punctuation = match.groups()
        if word in CONVERSATION_ACTIONS or word in ('reply', 'more_tools') or word in OPERATION_ROUTES or word in PAYLOAD_MODE_ROUTES:
            issue = 'Action with punctuation' if punctuation else 'Unavailable action'
            return f'{issue} · {word}'
        if word in OPERATION_ROUTES.values() or any(word == mode for _, mode in PAYLOAD_MODE_ROUTES.values()):
            return f'Short operation name · {word}'
        issue = 'Unknown single label'
    elif validator == 'json' and item.startswith('<'):
        issue = 'Unrecognized markup'
    elif validator == 'json':
        issue = 'Malformed structured selection' if item[0] in '{["' else 'Unrecognized output format'
    return f'{issue} · {len(raw)} characters'


def record_rejection(client, error, *, wrapped=False):
    if _PRIVATE_GENERATION.get():
        return None
    detail = getattr(error, 'response_validation', None) or {}
    identifier = getattr(client, 'last_generation_id', '') or ''
    entry = dict(at=time.time(), generation_id=identifier if re.fullmatch('[0-9a-f]{32}', identifier) else '',
                 summary='Wrapped action name' if wrapped else _summary(getattr(error, 'public_response', None), detail.get('validator')),
                 retry=False, recovered=False)
    with _LOCK:
        _RECENT.appendleft(entry)
    return entry


def mark_retry(entry, *, recovered=None):
    """None while the retry is running, then True or False once complete."""
    if entry is not None:
        with _LOCK:
            entry.update(retry=True, recovered=recovered)


def recent_rejections():
    """Newest first. Give the UI copies so it cannot edit the live records."""
    cutoff = time.time() - _LIFETIME
    with _LOCK:
        while _RECENT and _RECENT[-1]['at'] < cutoff:
            _RECENT.pop()
        return tuple(row.copy() for row in _RECENT)


def clear_rejections():
    with _LOCK:
        _RECENT.clear()
