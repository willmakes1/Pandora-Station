"""Bounded exact-text patches of owned JavaScript skills, never host files."""
import hashlib
import json
import re

from .local_skills import (MAX_CODE_CHARS, SkillConflictError, _revision, _text,
                          validate_skill_id, validate_skill_definition)

MAX_PATCH_BYTES = 1048576
MAX_PATCH_EDITS = 3


def _encoded(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(',', ':'))


def _sha(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def validate_patch_request(params):
    fields = {'id', 'expected_revision', 'edits'}
    if not isinstance(params, dict) or set(params) not in (fields, fields | {'from_test'}):
        raise ValueError('A skill patch requires id, expected_revision, edits and optional from_test only.')
    validate_skill_id(params['id']); _revision(params['expected_revision'])
    edits = params['edits']
    if not isinstance(edits, list) or not 1 <= len(edits) <= MAX_PATCH_EDITS:
        raise ValueError('Supply one to three exact skill edits.')
    for edit in edits:
        if not isinstance(edit, dict) or set(edit) != {'old', 'new'}:
            raise ValueError('Each exact edit needs only old and new text.')
        _text(edit['old'], 'Exact old text', 2000)
        _text(edit['new'], 'Replacement text', MAX_CODE_CHARS, empty=True)
        if edit['old'] == edit['new']:
            raise ValueError('An exact edit must change the matched text.')
    if 'from_test' in params and (not isinstance(params['from_test'], str) or not re.fullmatch(r'[a-f0-9]{32}', params['from_test'])):
        raise ValueError('from_test must identify a completed saved test activity.')
    try:
        text = _encoded(params)
        if len(text.encode('utf-8')) > MAX_PATCH_BYTES:
            raise ValueError(f'The exact skill patch exceeds {MAX_PATCH_BYTES} UTF-8 bytes.')
        return json.loads(text)
    except (TypeError, RecursionError, UnicodeError) as exc:
        raise ValueError('The exact skill patch must be finite valid Unicode JSON.') from exc


def materialize_skill_patch(current, request):
    """Resolve every fragment against the SAME original source, then replace."""
    request = validate_patch_request(request)
    if not current or current['id'] != request['id'] or current['revision'] != request['expected_revision']:
        raise SkillConflictError('Skill head changed before applying the exact patch.')
    if current['kind'] != 'javascript':
        raise ValueError('Exact patches apply only to existing JavaScript skills; use steps for workflows.')
    source = current['code']
    spans = []
    for index, edit in enumerate(request['edits'], 1):
        start = source.find(edit['old'])
        if start < 0:
            raise SkillConflictError(f'Edit {index} old text was not found. Read the current source and preserve its exact whitespace.')
        if source.find(edit['old'], start + 1) >= 0:
            raise SkillConflictError(f'Edit {index} old text is ambiguous. Include more surrounding source.')
        spans.append((start, start + len(edit['old']), edit['new']))
    spans.sort(key=lambda item: item[0])
    cursor, parts = 0, []
    for start, end, replacement in spans:
        if start < cursor:
            raise SkillConflictError('Exact edits overlap; use distinct original-source fragments.')
        parts.extend((source[cursor:start], replacement)); cursor = end
    parts.append(source[cursor:])
    candidate = ''.join(parts)
    if candidate == source:
        raise ValueError('The exact patch does not change the skill source.')
    definition = validate_skill_definition({'id': current['id'], 'name': current['name'],
        'description': current['description'], 'expected_revision': current['revision'], 'code': candidate})
    candidate_digest = _sha(_encoded({'id': current['id'], 'revision': current['revision'] + 1,
                                      'kind': 'javascript', 'code': candidate}))
    receipt = {'mode': 'exact_unique_nonoverlapping', 'source_revision': current['revision'],
        'request_sha256': _sha(_encoded(request)), 'source_sha256': _sha(source),
        'candidate_sha256': _sha(candidate), 'candidate_definition_sha256': candidate_digest,
        'edit_count': len(spans), 'source_characters': len(source), 'candidate_characters': len(candidate)}
    return definition | ({'from_test': request['from_test']} if 'from_test' in request else {}), receipt


def patch_receipt_matches(params, receipt, candidate_digest):
    """Check the host receipt binds the compact request to the tested definition."""
    try:
        request = validate_patch_request(params)
    except (ValueError, TypeError):
        return False
    fields = {'mode', 'source_revision', 'request_sha256', 'source_sha256', 'candidate_sha256',
              'candidate_definition_sha256', 'edit_count', 'source_characters', 'candidate_characters'}
    if not isinstance(receipt, dict) or set(receipt) != fields:
        return False
    return (receipt['mode'] == 'exact_unique_nonoverlapping' and
        type(receipt['source_revision']) is int and receipt['source_revision'] == request['expected_revision'] and
        type(receipt['edit_count']) is int and receipt['edit_count'] == len(request['edits']) and
        all(type(receipt[key]) is int and 1 <= receipt[key] <= MAX_CODE_CHARS for key in ('source_characters', 'candidate_characters')) and
        all(isinstance(receipt[key], str) and re.fullmatch(r'[a-f0-9]{64}', receipt[key]) for key in
            ('request_sha256', 'source_sha256', 'candidate_sha256', 'candidate_definition_sha256')) and
        receipt['request_sha256'] == _sha(_encoded(request)) and
        receipt['candidate_definition_sha256'] == candidate_digest)
