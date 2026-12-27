"""Strict JSON decoding with bounded, value-preserving presentation repairs.

Only complete public responses belong here. Callers still own completion checks,
schema validation and execution. No fields, values, quotes or closing delimiters
are invented; a repair must leave exactly one strict JSON document.
"""
from dataclasses import dataclass
import hashlib
import json
import math
import re
from typing import Any


@dataclass(frozen=True)
class StructuredJSONResult:
    value: Any
    audit: dict


class StructuredJSONError(ValueError):
    def __init__(self, audit):
        super().__init__('Expected one complete strict JSON document.')
        self.audit = audit
        candidate = audit.get('candidate_diagnostic', {})
        # A permitted frame/punctuation pass can expose a semantic ambiguity.
        # Report that decisive rejection rather than suggesting separators fix it.
        self.diagnostic = dict(candidate if 'duplicate_key' in candidate else audit.get('diagnostic', {}))


class _DuplicateKeyError(ValueError):
    def __init__(self, path, key, count):
        super().__init__('Duplicate JSON fields are not permitted.')
        location, pointer = [], ''
        for part in path:
            token = '/' + str(part).replace('~', '~0').replace('/', '~1')
            if len(location) >= 32 or len(pointer) + len(token) > 2048:
                break
            location.append(part)
            pointer += token
        # Oversized locations name an exact ancestor, never a fabricated key.
        # Only the key preview is clipped; no duplicate value is retained.
        self.detail = {'path': location, 'pointer': pointer,
                       'duplicate_key': key[:256], 'duplicate_count': count}
        if len(location) != len(path) or len(key) > 256:
            self.detail['diagnostic_truncated'] = True


def _syntax_diagnostic(error):
    """Keep positions and parser explanations, never copy rejected content."""
    detail = {'category': 'invalid_json', 'validator': 'json', 'path': [],
              'pointer': '', 'phase': 'parse'}
    if isinstance(error, _DuplicateKeyError) or getattr(error, 'duplicate_detail', None):
        detail['message'] = 'Duplicate JSON fields are not permitted.'
        detail.update(error.detail if isinstance(error, _DuplicateKeyError) else error.duplicate_detail)
    elif isinstance(error, json.JSONDecodeError):
        detail.update(line=error.lineno, column=error.colno, offset=error.pos,
                      message=error.msg)
    elif isinstance(error, RecursionError):
        detail['message'] = 'JSON nesting exceeds the parser capacity.'
    elif 'Nonfinite' in str(error):
        detail['message'] = 'Nonfinite JSON numbers are not permitted.'
    else:
        detail['message'] = 'Expected one complete strict JSON document.'
    return detail


def _sha256(text):
    return hashlib.sha256(text.encode('utf-8', errors='surrogatepass')).hexdigest()


class _ObjectPairs(list):
    """Distinguish decoded objects from arrays until uniqueness is checked."""


def _unique_document(value):
    """Materialize once, retaining parent locations without recursive traversal."""
    if not isinstance(value, list):
        return value
    result = {} if isinstance(value, _ObjectPairs) else []
    stack = [(value, result, iter(enumerate(value)), [])]
    while stack:
        source, target, entries, path = stack[-1]
        try:
            index, item = next(entries)
        except StopIteration:
            stack.pop()
            continue
        if isinstance(source, _ObjectPairs):
            key, child = item
            if key in target:
                # Only an invalid object needs this key-only count pass.
                count = sum(name == key for name, _ in source)
                raise _DuplicateKeyError(path + [key], key, count)
        else:
            key, child = index, item
        converted = ({} if isinstance(child, _ObjectPairs) else []) if isinstance(child, list) else child
        if isinstance(source, _ObjectPairs):
            target[key] = converted
        else:
            target.append(converted)
        if isinstance(child, list):
            stack.append((child, converted, iter(enumerate(child)), path + [key]))
    return result


def _finite_float(raw):
    value = float(raw)
    if not math.isfinite(value):
        raise ValueError('Nonfinite JSON number.')
    return value


def _nonfinite(raw):
    raise ValueError('Nonfinite JSON number.')


def _strict_loads(text):
    objects = []
    def retain_pairs(pairs):
        value = _ObjectPairs(pairs)
        objects.append(value)
        return value
    try:
        value = json.loads(text, object_pairs_hook=retain_pairs,
                           parse_float=_finite_float, parse_constant=_nonfinite)
    except json.JSONDecodeError as exc:
        # Match the old hook's rejection of a duplicate in a completed inner
        # object even when an outer separator/suffix also fails. Only invalid
        # input needs this scan. Incomplete parents cannot supply an exact path.
        for pairs in objects:
            seen = set()
            for key, _ in pairs:
                if key in seen:
                    duplicate = _DuplicateKeyError([], key, sum(name == key for name, _ in pairs))
                    exc.duplicate_detail = dict(duplicate.detail, diagnostic_truncated=True)
                    raise
                seen.add(key)
        raise
    return _unique_document(value)


def _unambiguous_preamble(prefix):
    """Allow embedded quoted prose, not competing values or partial structures."""
    if not prefix.strip() or any(char in prefix for char in '{}[]`<>'):
        return False
    quoted = escaped = False
    for index, char in enumerate(prefix):
        if quoted:
            if char in '\r\n':
                return False
            if escaped:
                escaped = False
            elif char == '\\':
                escaped = True
            elif char == '"':
                quoted = False
                after = index + 1
                while after < len(prefix) and prefix[after].isspace():
                    after += 1
                if after < len(prefix) and prefix[after] == ':':
                    return False  # A JSON member fragment, even across lines.
        elif char == '"':
            quoted = True
    if quoted:
        return False
    for line in prefix.splitlines():
        try:
            # Keep scalar detection on the original text: masking quoted prose
            # could hide a competing string value. Detection is permissive;
            # actual payload decoding remains strict.
            json.JSONDecoder().raw_decode(line.lstrip())
        except (ValueError, RecursionError):
            continue
        return False
    return True


def _framed_object(raw, *, extra_start=None):
    """Recognize one explicit object frame, never search for plausible answers.

    New frames require an already strict object: they do not combine with
    punctuation repair. Prefix prose cannot contain another structured candidate,
    markup or a standalone JSON value. Anything after a fence remains ambiguous.
    """
    text = raw.strip(' \t\r\n')
    if extra_start is not None and text.startswith('{'):
        # Only the decoder's exact end of a complete document is a boundary.
        # Permit one spare closer of each kind, with JSON whitespace only.
        # Repeated delimiters, new values and combined repairs stay rejected.
        suffix = raw[extra_start:].translate(str.maketrans('', '', ' \t\r\n'))
        if suffix in ('}', ']', ']}', '}]'):
            candidate = raw[:extra_start].strip(' \t\r\n')
            value = _strict_loads(candidate)
            kind = {'}': 'surplus_closing_brace', ']': 'surplus_closing_bracket'}.get(
                suffix, 'surplus_closing_delimiters')
            return candidate, value, kind

    # An explicit JSON fence must be the sole block and the final output.
    # Whole-response fences (including unlabelled ones) keep the legacy path.
    if '```' not in text:
        return None
    fence = re.fullmatch(r'([\s\S]+?\n)[ \t]*```json[ \t]*\r?\n'
                         r'([\s\S]*?)\r?\n[ \t]*```', text, flags=re.IGNORECASE)
    if fence is None:
        return None
    prefix, candidate = fence.groups()
    if not _unambiguous_preamble(prefix):
        return None
    candidate = candidate.strip(' \t\r\n')
    try:
        value = _strict_loads(candidate)
    except _DuplicateKeyError:
        raise
    except (ValueError, RecursionError):
        return None
    if isinstance(value, dict):
        return candidate, value, 'prose_json_fence'
    return None


def _without_trailing_commas(text):
    """Remove only commas following a value and preceding a close delimiter.

    Visit the original text once, preserving quoted/escaped content. In
    particular, empty slots such as [,] or [1,,] cannot turn into valid arrays.
    The strict decoder subsequently checks all grammar and nesting.
    """
    removed = set()
    quoted = escaped = False
    previous = ''
    for index, char in enumerate(text):
        if quoted:
            if escaped:
                escaped = False
            elif char == '\\':
                escaped = True
            elif char == '"':
                quoted = False
            previous = char
            continue
        if char == '"':
            quoted = True
        elif char == ',' and previous and previous not in '{[,:':
            after = index + 1
            while after < len(text) and text[after] in ' \t\r\n':
                after += 1
            if after < len(text) and text[after] in '}]':
                removed.add(index)
        if char not in ' \t\r\n':
            previous = char
    return ''.join(char for index, char in enumerate(text) if index not in removed)


def parse_structured_json(raw):
    """Decode one document with bounded, value-preserving framing repairs.

    A strict object may have one spare closer of each kind or a final explicit JSON
    fence after plain prose. Neither frame combines with punctuation repair.
    Existing repairs remain an enclosing JSON/unlabelled fence, one redundant
    enclosing brace pair and trailing commas outside strings. Strict input is
    unchanged. Ambiguous candidates, duplicate keys, nonfinite numbers and
    incomplete output fail closed; no field, value or missing delimiter is added.
    Audit data contains hashes, categories and bounded duplicate-key locations,
    never rejected values.
    """
    if not isinstance(raw, str):
        raise TypeError('Structured JSON input must be text.')
    audit = {'original_sha256': _sha256(raw), 'repair_kinds': [], 'syntax_status': 'rejected'}
    try:
        value = _strict_loads(raw)
    except json.JSONDecodeError as exc:
        audit['diagnostic'] = _syntax_diagnostic(exc)
        extra_start = exc.pos if exc.msg == 'Extra data' else None
    except (ValueError, RecursionError) as exc:
        audit['diagnostic'] = _syntax_diagnostic(exc)
        raise StructuredJSONError(audit) from None
    else:
        audit.update(normalized_sha256=audit['original_sha256'], syntax_status='strict')
        return StructuredJSONResult(value, audit)

    try:
        framed = _framed_object(raw, extra_start=extra_start)
    except _DuplicateKeyError as exc:
        audit['candidate_diagnostic'] = _syntax_diagnostic(exc)
        raise StructuredJSONError(audit) from None
    if framed is not None:
        candidate, value, kind = framed
        audit.update(normalized_sha256=_sha256(candidate), syntax_status='repaired', repair_kinds=[kind])
        return StructuredJSONResult(value, audit)

    candidate = raw.strip(' \t\r\n')
    fence = re.fullmatch(r'```(?:json)?[ \t]*\r?\n([\s\S]*)\r?\n```[ \t]*', candidate)
    if fence:
        candidate = fence[1].strip(' \t\r\n')
        audit['repair_kinds'].append('markdown_json_fence')
    if candidate.startswith('{') and candidate.endswith('}'):
        inner = candidate[1:-1].strip(' \t\r\n')
        if inner.startswith('{') and inner.endswith('}'):
            candidate = inner
            audit['repair_kinds'].append('redundant_outer_braces')
    without_commas = _without_trailing_commas(candidate)
    if without_commas != candidate:
        candidate = without_commas
        audit['repair_kinds'].append('trailing_commas')
    try:
        if not audit['repair_kinds']:
            raise ValueError('No permitted repair.')
        value = _strict_loads(candidate)
    except (ValueError, RecursionError) as exc:
        if audit['repair_kinds']:
            audit['candidate_diagnostic'] = _syntax_diagnostic(exc)
        raise StructuredJSONError(audit) from None
    audit.update(normalized_sha256=_sha256(candidate), syntax_status='repaired')
    return StructuredJSONResult(value, audit)
