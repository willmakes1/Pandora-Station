"""Explicit task-scoped capture of public observations with compact receipts.

The GET adapter owns transport and provenance. Research workspace owns validation,
atomic writes, budget accounting and revision checks. Captures never fill trading
inputs or replace authored candidate decisions or assessments.
"""
import hashlib
import json
import re

from . import market_research, public_web, research_workspace

_TASK_ID = re.compile(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,63}')


def _stable_id(prefix, value):
    return prefix + hashlib.sha256(value.encode('utf8')).hexdigest()[:64 - len(prefix)]


def market_candidate_id(market):
    """Provider-qualified source identity; never a title or array position."""
    if market.get('id'):
        identity = 'id:' + market['id']
    elif market.get('slug'):
        identity = 'slug:' + market['slug']
    else:
        raise ValueError('Captured market has no source identity.')
    return _stable_id('pmus-', identity)


def _call(operation, request):
    return {'action': 'mini_task', 'parameters': {
        'operation': operation, 'payload': json.dumps(request, separators=(',', ':'))}}


def _request(request):
    if (not isinstance(request, dict) or set(request) != {'mode', 'task_id', 'expected_revision', 'query'}
            or request.get('mode') != 'capture'):
        raise ValueError('Capture requires mode, task_id, expected_revision and query only.')
    if not isinstance(request['task_id'], str) or not _TASK_ID.fullmatch(request['task_id']):
        raise ValueError('Capture task_id must be a research workspace identifier.')
    if type(request['expected_revision']) is not int or request['expected_revision'] < 0:
        raise ValueError('Capture expected_revision must be a nonnegative integer.')
    # Validate before reading local state or contacting any public source. Capture
    # cannot recursively capture or select a custom URL through its query.
    return market_research._request(request['query'])


def _records(snapshot, query):
    provenance = snapshot['provenance']
    evidence_id = _stable_id('pmus-source-', provenance['source_url'])
    retained = {key: snapshot[key] for key in (
        'schema_version', 'provider', 'api_version', 'mode', 'provenance', 'coverage',
        'source_trust', 'authority', 'correctness_verified')}
    for key in ('markets', 'market', 'book', 'raw_source'):
        if key in snapshot:
            retained[key] = snapshot[key]
    evidence = {'id': evidence_id, 'title': 'Polymarket US ' + snapshot['mode'] + ' observation',
                'source_url': provenance['source_url'], 'source_sha256': provenance['source_sha256'],
                'observed_at': provenance['observed_at'], 'source_kind': 'public_market_snapshot',
                'publisher': 'Polymarket US',
                'content': json.dumps(retained, allow_nan=False, ensure_ascii=False, separators=(',', ':')),
                'metadata': {'capture_schema_version': 1, 'provider': 'polymarket_us',
                             'query': query, 'market_count': len(snapshot.get('markets', []))}}
    candidates = {}
    identities = {}
    for market in snapshot.get('markets', []):
        identifier = market_candidate_id(market)
        identities[identifier] = identities.get(identifier, 0) + 1
    evidence['metadata']['ambiguous_source_identity_count'] = sum(count > 1 for count in identities.values())
    for index, market in enumerate(snapshot.get('markets', [])):
        identifier = market_candidate_id(market)
        if identities[identifier] != 1:
            continue
        candidates.setdefault(identifier, {
            'id': identifier,
            'title': market.get('title') or market.get('question') or 'Polymarket US market ' + (market.get('id') or market['slug']),
            'eligibility': 'unknown',
            'skip_reason': 'Public listing only; outcome, eligibility, price, fees and probability require explicit assessment.',
            'metadata': {'provider': 'polymarket_us', 'market_id': market.get('id'), 'slug': market.get('slug'),
                         'source_market_type': market.get('market_type'), 'source_evidence_id': evidence_id,
                         'source_sha256': provenance['source_sha256'], 'observed_at': provenance['observed_at'],
                         'source_identity': {'namespace': 'polymarket_us:market',
                                             'pointer': '/id' if market.get('id') else '/slug',
                                             'value': market.get('id') or market['slug']},
                         'source_locator': '/markets/' + str(index)}})
    return evidence, list(candidates.values())


def execute_market_capture(request, config=None, memory=None, *, cancel=None, check=None, data_root=None, budget=None,
                           scope_keys=None, poll=None):
    """One GET followed by one atomic local batch; no automatic replay or polling."""
    result = {'ok': False, 'operation': 'market_research', 'mode': 'capture', 'saved': False,
              'provider': 'polymarket_us', 'execution_scope': 'public_market_data_and_local_research_workspace',
              'correctness_verified': False}
    stage = 'invalid_request'
    try:
        public_web._active(cancel, check)
        query = _request(request)
        task_id = request['task_id']
        result['task_id'] = task_id
        stage = 'workspace_unavailable'
        prior = research_workspace.execute_research({'mode': 'read', 'task_id': task_id},
                    memory=memory, data_root=data_root, cancel=cancel, check=check)
        if prior['revision'] != request['expected_revision']:
            result['revision'] = prior['revision']
            raise ValueError('Research revision changed; read the task before retrying capture.')
        stage = 'source_unavailable'
        snapshot = market_research.execute_market_research(query, config=config, memory=memory,
                                                           cancel=cancel, check=check, data_root=data_root, budget=budget)
        if not snapshot['ok']:
            for key in ('error', 'error_code', 'requested_url', 'provenance', 'retry_after_seconds', 'coverage'):
                if key in snapshot:
                    result[key] = snapshot[key]
            return result
        public_web._active(cancel, check)
        evidence, candidates = _records(snapshot, query)
        stage = 'workspace_save_failed'
        # A binding may have changed during a slow fetch. Lock only the local
        # commit, never the network, and recheck before touching saved data.
        from .research_continuity import _LOCK, assert_bound_write
        from contextlib import nullcontext
        with _LOCK if scope_keys is not None else nullcontext():
            if scope_keys is not None:
                assert_bound_write(memory, scope_keys, task_id)
            saved = research_workspace.capture_research_records(task_id, request['expected_revision'], [evidence], candidates,
                        memory=memory, data_root=data_root, budget=budget, cancel=cancel, check=check, poll=poll)
        # No cancellation or permission check follows a committed local write:
        # callers must receive its receipt even if control changed at that point.
        result.update(ok=True, saved=True, workspace=saved, revision=saved['revision'],
                      source_evidence_ids=[evidence['id']], source_sha256=evidence['source_sha256'],
                      observed_at=evidence['observed_at'], source_url=evidence['source_url'],
                      coverage=snapshot['coverage'], query_mode=query['mode'],
                      captured_market_count=len(snapshot.get('markets', [])),
                      ambiguous_source_identity_count=evidence['metadata']['ambiguous_source_identity_count'],
                      read_next_calls=[
                          _call('research', {'mode': 'read', 'task_id': task_id, 'kind': 'evidence', 'id': evidence['id']}),
                          _call('research', {'mode': 'read', 'task_id': task_id, 'kind': 'candidates', 'limit': 100})])
        result['cached'] = snapshot.get('cached', False)
        if 'fetch_cache' in snapshot:
            result['fetch_cache'] = snapshot['fetch_cache']
        next_query = snapshot.get('next_request')
        next_request = ({'mode': 'capture', 'task_id': task_id, 'expected_revision': saved['revision'],
                         'query': next_query} if next_query else None)
        result.update(next_request=next_request, next_call=_call('market_research', next_request) if next_request else None)
        return result
    except (InterruptedError, PermissionError):
        raise
    except (OSError, ValueError, RecursionError) as exc:
        result.update(error=str(exc)[:1000], error_code=stage)
        return result
