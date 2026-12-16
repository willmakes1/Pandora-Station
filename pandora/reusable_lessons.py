"""Explicit, revisioned methods backed by retained evidence, not standing prompts.

Lessons use the specialist-library store and its Kuzu projection. The method is
authored judgment; only the captured activity metadata is host-observed.
"""
from copy import deepcopy
import hashlib
import json
import re

from . import expert_library as library

PREFIX = 'lesson-'
DOMAIN = 'reusable_lessons'


from .lesson_contract import request_schema, validate_request


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    allow_nan=False, separators=(',', ':')).encode()).hexdigest()


def _package(memory, identifier, revision=None):
    path = library.library_root(memory) / (PREFIX + identifier + '.json')
    with library._LOCK:
        if not path.exists():
            return None, 0
        history = library._read(path)
        current = len(history['revisions'])
        selected = current if revision is None else revision
        if not 1 <= selected <= current:
            raise ValueError('Unknown lesson revision.')
        return deepcopy(history['revisions'][selected - 1]['package']), selected


def _dependency(memory, requested, *, require_current=False):
    kind, ident, revision = requested['kind'], requested['id'], requested['revision']
    if kind == 'skill':
        saved = memory.get_skill(ident, revision)
        current = memory.get_skill(ident)
        content = lambda row: {k: row[k] for k in ('id', 'kind', 'code', 'steps') if k in row}
        usable = bool(current and current.get('current_enabled', current.get('enabled', False)))
    else:
        saved = memory.harness_workflow_version(ident, revision)
        rows = memory.harness_records('workflows', ident=ident)
        current = rows[0] if rows else None
        content = lambda row: row.get('graph', {})
        usable = bool(current and current.get('lifecycle', 'active') == 'active')
    if not saved:
        raise ValueError('Lesson dependency does not exist: ' + ident)
    matching = bool(current and current.get('revision') == revision and usable)
    if require_current and not matching:
        raise ValueError('Lesson dependency changed or is disabled: ' + ident)
    return dict(requested, sha256=_digest(content(saved))), matching


def _evidence(memory, identifier):
    activity = memory.get_activity(identifier)
    if not isinstance(activity, dict) or activity.get('id') != identifier or activity.get('status') != 'completed':
        raise ValueError('Lesson evidence must identify a completed saved Activity: ' + identifier)
    plan, result = activity.get('plan') or {}, activity.get('result') or {}
    if not isinstance(result, dict) or result.get('ok') is False or result.get('failure') or result.get('error'):
        raise ValueError('The cited Activity did not report a successful result: ' + identifier)
    action = plan.get('action', '')
    params = plan.get('parameters') or {}
    observation = {'activity_id': identifier, 'action': action, 'status': 'completed',
                   'result_sha256': _digest(result), 'request_sha256': _digest(plan),
                   'created_at': activity.get('created_at'), 'updated_at': activity.get('updated_at')}
    if action == 'mini_task':
        observation['operation'] = params.get('operation')
    if action in {'test_skill', 'adopt_skill', 'update_skill'}:
        from .tool_outcomes import skill_outcome
        observed = skill_outcome(plan, result, test_id=identifier) or {}
        observation['checks'] = {k: observed[k] for k in
            ('status', 'skill_id', 'revision', 'tests_total', 'tests_passed', 'tests_failed') if k in observed}
    observation['meaning'] = 'Saved operation metadata only; the lesson and its general applicability remain authored judgments.'
    return {'id': identifier, 'title': 'Saved activity ' + identifier,
            'activity_id': identifier, 'observation': 'host_observed',
            'content': json.dumps(observation, ensure_ascii=False, sort_keys=True)}


def lesson_card(memory, identifier, *, revision=None):
    if not isinstance(identifier, str) or re.fullmatch(r'[a-z][a-z0-9_-]{0,47}', identifier) is None:
        raise ValueError('Use a short saved lesson ID.')
    package, number = _package(memory, identifier, revision)
    if package is None:
        return {'found': False, 'id': identifier}
    card = package['cards'][0]
    applicable = card.get('applicability', {})
    dependencies, stale = [], []
    for dependency in applicable.get('dependencies', []):
        reference = {k: dependency[k] for k in ('kind', 'id', 'revision')}
        try:
            observed, current = _dependency(memory, reference)
            current = current and observed['sha256'] == dependency.get('sha256')
        except (ValueError, AttributeError):
            current = False
        dependencies.append(dict(dependency, current=current))
        if not current:
            stale.append(reference)
    return {'found': True, 'id': identifier, 'revision': number, 'title': card['title'],
            'summary': card['summary'], 'method': card['content'],
            'scope': applicable.get('scope', ''), 'exceptions': applicable.get('exceptions', []),
            'domains': [d for d in card['domains'] if d != DOMAIN],
            'retired': card['status'] == 'retracted', 'retirement_reason': card.get('retraction_reason', ''),
            'dependencies': dependencies, 'needs_review': bool(stale),
            'evidence': [row for row in package['evidence'] if row['id'] in card['evidence_ids']],
            'author': applicable.get('author', 'unknown'), 'verified': False,
            'meaning': 'Reusable authored method with retained operation evidence; check scope and dependencies before use.'}


def execute_lesson(memory, request, *, settings=None, source='agent', budget=None, check=None):
    validate_request(request)
    if source not in {'agent', 'user'}:
        raise ValueError('Unknown lesson author.')
    if check is not None:
        check()
    mode = request['mode']
    if mode == 'read':
        row = lesson_card(memory, request['id'], revision=request.get('revision'))
        if not row.get('found'):
            return row
        from .limits_policy import request_limit
        limit = request_limit('library_read_chars', request.get('limit'), maximum=12000)
        start = request.get('offset', 0); method = row['method']
        stop = len(method) if limit is None else min(len(method), start + limit)
        return dict(row, method=method[start:stop], full_method_characters=len(method), offset=start,
                    next_offset=stop if stop < len(method) else None, method_complete=start == 0 and stop == len(method))
    if mode == 'search':
        page = library.search_library(request.get('query', ''), memory=memory, domain=DOMAIN,
            limit=request.get('limit', 10), offset=request.get('offset', 0),
            include_retracted=request.get('include_retired', False))
        rows = []
        for row in page['rows']:
            if not row['library_id'].startswith(PREFIX) or row['id'] != row['library_id'] + ':card:method':
                continue
            ident = row['library_id'][len(PREFIX):]
            card = lesson_card(memory, ident)
            rows.append({k: card[k] for k in ('id', 'revision', 'title', 'summary', 'retired', 'needs_review')})
        return dict(page, rows=rows, read_hint='Use lesson mode=read with an exact ID for method, scope and retained evidence.')
    settings = settings or {}
    if source == 'agent' and mode == 'save' and settings.get('agent_reusable_lessons_enabled', True) is not True:
        raise PermissionError('Learning reusable lessons is disabled. Existing lessons remain readable and can be retired.')
    package, revision = _package(memory, request['id'])
    if request['expected_revision'] != revision:
        raise ValueError('Lesson revision changed; read its current revision before editing.')
    if mode == 'retire':
        if package is None:
            raise ValueError('Unknown lesson.')
        card = deepcopy(package['cards'][0])
        card.update(status='retracted', retraction_reason=request['reason'])
        update = {'schema_version': 1, 'library': package['library'], 'cards': [card]}
    else:
        dependencies = [_dependency(memory, row, require_current=True)[0] for row in request.get('dependencies', [])]
        evidence = [_evidence(memory, ident) for ident in request['evidence_ids']]
        domains = list(dict.fromkeys([DOMAIN, *request.get('domains', [])]))
        card = {'id': 'method', 'title': request['title'], 'kind': 'procedure', 'summary': request['summary'],
                'content': request['method'], 'domains': domains, 'status': 'inferred',
                'tags': ['reusable-method'], 'evidence_ids': request['evidence_ids'],
                'applicability': {'retrieval': 'explicit_only', 'scope': request['scope'],
                    'exceptions': request.get('exceptions', []), 'dependencies': dependencies, 'author': source}}
        update = {'schema_version': 1, 'library': {'id': PREFIX + request['id'], 'name': request['title'],
            'description': 'Explicitly retrieved reusable method; retained evidence is not proof of general correctness.',
            'domains': domains}, 'cards': [card], 'evidence': evidence}
    receipt = library.import_library(update, memory=memory, actor='host', expected_revision=revision, budget=budget, check=check)
    return {'id': request['id'], 'revision': receipt['revision'], 'changed': receipt['changed'],
            'retired': mode == 'retire', 'retention': receipt['retention'], 'projection': receipt['projection'],
            'verified': False, 'read': {'mode': 'read', 'id': request['id']}}
