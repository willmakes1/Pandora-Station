"""Turn-local references to literal user JSON; data, never executable authority."""
import hashlib
import json
import re
from copy import deepcopy

INPUT_REF = re.compile(r'user-json:[a-f0-9]{16}')


def current_request(messages):
    from .vision_messages import text_only_content
    anchored = [m for m in messages if m.get('_request_anchor') is True]
    for message in reversed(anchored or messages):
        if message.get('role') != 'user' or message.get('_tool_receipt'):
            continue
        content = text_only_content(message.get('content', ''))
        try:
            payload = json.loads(content)
        except (ValueError, RecursionError):
            payload = None
        if isinstance(payload, dict) and payload.get('type') == 'pandora_context_data':
            continue
        return (payload['text'] if isinstance(payload, dict) and payload.get('type') == 'speaker_turn'
                and isinstance(payload.get('text'), str) else content)
    return ''


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('Duplicate JSON key.')
        result[key] = value
    return result


def _nonfinite(value):
    raise ValueError('Nonfinite JSON number.')


def _spans(text):
    """Skip complete containers, including rejected ones; never extract their children."""
    start = None
    stack = []
    quoted = escaped = False
    for index, char in enumerate(text):
        if start is None:
            if char in '{[':
                start, stack = index, [char]
            continue
        if quoted:
            if escaped:
                escaped = False
            elif char == '\\':
                escaped = True
            elif char == '"':
                quoted = False
        elif char == '"':
            quoted = True
        elif char in '{[':
            stack.append(char)
        elif char in '}]':
            if not stack or (stack[-1], char) not in (('{', '}'), ('[', ']')):
                return
            stack.pop()
            if not stack:
                yield text[start:index + 1]
                start = None


def input_sources(messages):
    """At most four bounded literal objects from this request, not history or tool text."""
    from .local_skills import validate_skill_run
    request = current_request(messages)
    if len(request) > 24000:
        return {}
    sources = {}
    for literal in _spans(request):
        if not literal.startswith('{') or len(literal) > 12000:
            continue
        try:
            value = json.loads(literal, object_pairs_hook=_pairs, parse_constant=_nonfinite)
            value = validate_skill_run({'id': 'input_source', 'revision': 1, 'input': value})['input']
            pending = [value]
            while pending:
                item = pending.pop()
                if isinstance(item, dict):
                    pending.extend(item.values())
                elif isinstance(item, list):
                    pending.extend(item)
                elif type(item) is int and abs(item) > 9007199254740991:
                    raise ValueError('Integer cannot be represented exactly by the JavaScript VM.')
            # Preserve insertion order; it can be meaningful to a CSV converter.
            encoded = json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode('utf-8')
            digest = hashlib.sha256(encoded).hexdigest()
            ref = 'user-json:' + digest[:16]
            if ref in sources and sources[ref]['sha256'] != digest:
                return {}
            sources[ref] = {'input': value, 'sha256': digest}
            if len(sources) > 4:
                return {}
        except (ValueError, TypeError, RecursionError, UnicodeError):
            continue
    return sources


def input_catalog(sources):
    return [{'ref': ref, 'keys': list(row['input'])[:12]} for ref, row in sources.items()]


def resolve_input(params, sources):
    """Resolve explicitly selected data before an Activity is created; persist actual input."""
    from .local_skills import validate_skill_run
    params = validate_skill_run(params)
    if 'input_ref' not in params:
        return params, None
    ref = params['input_ref']
    source = sources.get(ref)
    if source is None:
        raise ValueError('That input_ref is not available in this user turn. Use input or inspect the current data.')
    resolved = validate_skill_run({'id': params['id'], 'revision': params['revision'], 'input': deepcopy(source['input'])})
    return resolved, {'ref': ref, 'sha256': source['sha256'], 'source': 'current_user_json'}
