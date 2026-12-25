"""Deterministic, bounded context from existing task research; never inference.

Lexical relevance is a retrieval aid, not a truth/confidence score. All source
and authored text remains untrusted. Incomplete cards require their expansion
reference before treating the omitted claims or qualifications as understood.
"""
from collections import OrderedDict, deque
from hashlib import sha256
from copy import deepcopy
from datetime import datetime, timezone
import re


_LABELS = {'evidence': 'retained source; unverified', 'candidates': 'authored candidate; unverified',
           'assessments': 'authored assessment; unverified', 'rankings': 'derived arithmetic; forecasts unverified',
           'analyses': 'derived numerical analysis; assumptions unverified',
           'forecasts': 'frozen prospective estimate; unverified', 'resolutions': 'sourced outcome assertion; unverified'}
_STOP = frozenset('a an and are as at be by for from in is it of on or that the this to with'.split())


def _terms(text):
    return {word for word in re.findall(r'[^\W_]+', text.casefold()) if word not in _STOP}


def _refs(values, name):
    if not isinstance(values, list) or len(values) > 100:
        raise ValueError(f'{name} must be a list of at most 100 references.')
    result = []
    for value in values:
        required = {'kind', 'id', 'revision'} if name == 'known' else {'kind', 'id'}
        if not isinstance(value, dict) or set(value) != required:
            raise ValueError(f'{name} references need ' + ', '.join(sorted(required)))
        if any(not isinstance(value[key], str) or not value[key] or len(value[key]) > 64 for key in ('kind', 'id')):
            raise ValueError('Reference kinds and IDs must be nonempty strings of at most 64 characters.')
        if name == 'known' and (type(value['revision']) is not int or value['revision'] < 1):
            raise ValueError('Known revisions must be positive integers.')
        result.append(value)
    return result


# The caller supplies an index key only after _load validates the entire workspace.
# Access is serialized by the existing workspace lock. Keep identifiers, edges and
# a few hashed search results only. Never retain source text, cards or freshness.
_INDEXES = OrderedDict()


def _index(latest, check, index_key):
    if index_key is not None and index_key in _INDEXES:
        _INDEXES.move_to_end(index_key)
        return _INDEXES[index_key]
    # Only explicit structured relationships count. Text does not create edges.
    links = {key: set() for key in latest}
    missing = set()
    def link(origin, target, *, reverse=False):
        if target in latest:
            links[origin].add(target)
            if reverse:
                links[target].add(origin)
        else:
            missing.add((origin, target))
    for key, row in latest.items():
        check()
        value = row['payload']
        for pin in row['dependencies']:
            link(key, (pin['kind'], pin['id']))
        if key[0] == 'assessments' and value.get('candidate_id'):
            link(key, ('candidates', value['candidate_id']), reverse=True)
        evidence = list(value.get('evidence_ids', []))
        evidence += value.get('rules', {}).get('evidence_ids', [])
        if value.get('price'):
            evidence.append(value['price']['evidence_id'])
        metadata_ref = value.get('metadata', {}).get('source_evidence_id')
        if isinstance(metadata_ref, str) and metadata_ref:
            evidence.append(metadata_ref)
        for identifier in evidence:
            link(key, ('evidence', identifier))
    # Evidence roots also expose directly citing authors, without expanding from
    # every shared source into an unrelated population of candidate records.
    authors = {}
    for key, targets in links.items():
        for target in targets:
            if target[0] == 'evidence' and key[0] in {'candidates', 'assessments'}:
                authors.setdefault(target, set()).add(key)
    index = links, authors, missing, OrderedDict()
    if index_key is not None and len(latest) <= 20000:
        _INDEXES[index_key] = index
        while len(_INDEXES) > 4:
            _INDEXES.popitem(last=False)
    return index


def _selection(state, request, latest, kinds, dumps, check, index_key=None):
    """Order roots, authored neighbors, then explicit dependencies; dedupe IDs."""
    diagnostics, roots, known = [], [], {}
    for name in ('focus', 'known'):
        for value in _refs(request.get(name, []), name):
            key = (value['kind'], value['id'])
            code = 'unknown_kind' if key[0] not in kinds else 'missing_record' if key not in latest else None
            if name == 'known' and code is None and value['revision'] > latest[key]['revision']:
                code = 'unknown_revision'
            if code:
                diagnostics.append({'code': code, 'input': name, 'ref': value})
            elif name == 'focus':
                roots.append(key)
            else:
                if key in known and known[key] != value['revision']:
                    raise ValueError('Known references must not give conflicting revisions for the same record.')
                known[key] = value['revision']
    query = request.get('query', '')
    if not isinstance(query, str):
        raise ValueError('Context query must be text.')
    terms = _terms(query)
    links, authors, missing, searches = _index(latest, check, index_key)
    if terms:
        digest = sha256(dumps(sorted(terms)).encode('utf8')).digest()
        if digest not in searches:
            matches = []
            for key, row in latest.items():
                check()
                payload = row['payload']
                title = _terms(str(payload.get('title', '')) + ' ' + key[1])
                body = _terms(dumps(payload))
                score = 5 * len(terms & title) + len(terms & body)
                if score:
                    matches.append((-score, key))
            searches[digest] = tuple(key for _, key in sorted(matches))
            if len(searches) > 8:
                searches.popitem(last=False)
        roots.extend(searches[digest])
        if not searches[digest]:
            diagnostics.append({'code': 'no_lexical_matches'})
    if not roots and not diagnostics:
        diagnostics.append({'code': 'selection_required', 'message': 'Provide a query or focus references; no archive content selected.'})
    root_set = set(roots)
    # Mark records on enqueue. Shared dependencies can otherwise fill the
    # queue once per incoming edge before their first visit.
    selected, seen, queue = [], root_set.copy(), deque(dict.fromkeys(roots))
    priority = {kind: i for i, kind in enumerate(dict.fromkeys(('assessments', 'candidates', 'evidence', 'rankings', *kinds)))}
    while queue:
        check()
        key = queue.popleft()
        selected.append(key)
        targets = links[key] - seen
        if key in root_set and key in authors:
            targets.update(authors[key] - seen)
        seen.update(targets)
        queue.extend(sorted(targets, key=lambda ref: (priority.get(ref[0], len(priority)), ref)))
    for origin, target in sorted(missing):
        if origin in seen:
            diagnostics.append({'code': 'missing_dependency', 'from': {'kind': origin[0], 'id': origin[1]},
                                'ref': {'kind': target[0], 'id': target[1]}})
    return selected, diagnostics, known


def _display_title(state, key, row):
    value = row['payload']
    if value.get('title'):
        return value['title']
    if key[0] == 'assessments':
        if value.get('status') == 'superseded':
            return 'Historical assessment replaced by ' + value['replaced_by']
        identifier = value.get('candidate_id', key[1])
        versions = state['records']['candidates'].get(identifier, [])
        pin = next((pin for pin in row['dependencies'] if pin['kind'] == 'candidates' and pin['id'] == identifier), None)
        candidate = (versions[pin['revision'] - 1] if pin and 1 <= pin['revision'] <= len(versions)
                     else versions[-1] if versions else None)
        return 'Assessment: ' + (candidate['payload']['title'] if candidate else identifier)
    return 'Ranking: ' + state['task'].get('title', key[1]) if key[0] == 'rankings' else key[1]


def _card(task_id, key, row, stale, *, title, unchanged=False, compact=False, excerpt_chars=0, summary=False):
    value = row['payload']
    card = {'ref': {'kind': key[0], 'id': key[1], 'revision': row['revision'], 'sha256': row['sha256']},
            'label': _LABELS[key[0]], 'stale': bool(stale), 'stale_reasons': stale,
            'title': title[:160], 'title_complete': len(title) <= 160,
            'expand': {'mode': 'read', 'task_id': task_id, 'kind': key[0], 'id': key[1], 'revision': row['revision']},
            'complete': not compact and not unchanged}
    if key[0] == 'candidates':
        from .research_status import candidate_review_state
        card['review_state'] = candidate_review_state(value, stale_reasons=stale)
    if len(title) > 160:
        card['title_total_chars'] = len(title)
    if not compact and not unchanged:
        card.update(payload=deepcopy(value), dependencies=deepcopy(row['dependencies']), created_at=row['created_at'])
        return card
    card['omitted_fields'] = ['payload', 'dependencies', 'created_at']
    if unchanged:
        card['unchanged'] = True
        card['omission_reason'] = 'Same supplied revision; omitted contents must come from prior context or expand.'
    else:
        card['omission_reason'] = 'Whole record exceeds the remaining packet budget; expand before relying on its meaning.'
    card['critical_omissions'] = 'Claims, assumptions, uncertainty, contradiction and negation may be absent.'
    critical = {'evidence': ('content', 'caveats'),
                'assessments': ('probability', 'probability_low', 'probability_high', 'rationale', 'assumptions', 'uncertainties'),
                'candidates': ('forecast_context', 'rules', 'price', 'fee_assumptions', 'metadata', 'review'),
                'rankings': ('rows', 'skipped', 'policy', 'coverage', 'budget_check'),
                'analyses': ('rows', 'summary', 'criteria', 'scenarios', 'fee_policy', 'meaning', 'coverage',
                             'total_cost', 'budget', 'unspent_budget', 'sizing'),
                'forecasts': tuple(value), 'resolutions': tuple(value)}
    card['critical_omitted_fields'] = ['payload.' + field for field in critical[key[0]] if field in value]
    if len(stale) > 2:
        card['stale_reasons'] = stale[:2]
        card['omitted_stale_reason_count'] = len(stale) - 2
    if key[0] == 'evidence' and (excerpt_chars or summary):
        card['provenance'] = {field: value[field] for field in
                              ('source_url', 'source_sha256', 'locator', 'publisher', 'source_kind', 'observed_at',
                               'valid_until', 'library_ref', 'library_pin') if field in value}
        if summary and value.get('summary'):
            card['omission_reason'] = 'Full source omitted; expand for original wording or unresolved source context.'
            card['authored_summary'] = {'text': value['summary'], 'label': 'Authored summary; not a verbatim source excerpt',
                                        'caveats_status': 'supplied' if 'caveats' in value else 'not_supplied'}
            if 'caveats' in value:
                card['authored_summary']['caveats'] = deepcopy(value['caveats'])
                card['critical_omitted_fields'].remove('payload.caveats')
        elif value.get('content'):
            card['excerpt'] = {'field': 'content', 'text': value['content'][:excerpt_chars], 'complete': False,
                               'meaning': 'Partial source text; omitted portions may qualify or contradict this excerpt.'}
    return card


def context_packet(state, request, *, now, memory=None, data_root=None, check=None, index_key=None):
    """Retrieve explicit references or lexical matches without reads/writes to state.

    offset/limit page the stable ordered selection (diagnostics first). A
    continuation reuses the same query/focus/known and must restart if the task
    revision changes. budget_chars includes the entire serialized packet.
    """
    from .research_workspace import KINDS, _freshness, _json, _timestamp
    allowed = {'mode', 'task_id', 'query', 'focus', 'known', 'offset', 'limit', 'budget_chars', 'expected_revision'}
    if not isinstance(request, dict) or request.keys() - allowed or request.get('mode') != 'context':
        raise ValueError('Invalid research context request.')
    if request.get('task_id') != state['task']['id']:
        raise ValueError('Context task identity mismatch.')
    if 'expected_revision' in request and (type(request['expected_revision']) is not int or request['expected_revision'] != state['revision']):
        from .decision_context import NoEffectError
        raise NoEffectError('Research context revision changed; restart retrieval before continuing.',
                            code='stale_revision', fields=('expected_revision',), options=(state['revision'],))
    from .research_read_limits import context_page_schema, read_budget
    offset, limit = request.get('offset', 0), request.get('limit', 8)
    budget = read_budget(request, 'budget_chars', context_page_schema())
    if type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= 100:
        raise ValueError('Context requires a nonnegative offset and limit of 1–100.')
    current = _timestamp(now) if isinstance(now, str) else now
    if not isinstance(current, datetime) or current.tzinfo is None:
        raise ValueError('Context clock must be a timezone-aware timestamp.')
    current = current.astimezone(timezone.utc)
    checked = check or (lambda: None)
    checked()
    latest = {(kind, identifier): revisions[-1] for kind in KINDS
              for identifier, revisions in state['records'][kind].items() if revisions}
    selected, diagnostics, known = _selection(state, request, latest, KINDS, _json, checked, index_key)
    entries = [('diagnostic', item) for item in diagnostics] + [('record', key) for key in selected]
    packet = {'task_id': state['task']['id'], 'workspace_revision': state['revision'],
              'selection': 'explicit references and lexical relevance; not truth or confidence ranking',
              'completeness_scope': 'Each record only; related evidence can be absent from this packet.',
              'cards': [], 'diagnostics': [], 'trusted_instruction': False, 'truth_verified': False}
    if 'sha256' in state:
        packet['sha256'] = state['sha256']
    position = min(offset, len(entries))
    def finish(next_position):
        packet['coverage'] = {'selected_records': len(selected), 'returned_records': len(packet['cards']),
                              'records_not_in_packet': len(selected) - len(packet['cards']),
                              'incomplete_cards': sum(not card['complete'] for card in packet['cards']),
                              'diagnostics_not_in_packet': len(diagnostics) - len(packet['diagnostics'])}
        packet['next_offset'] = next_position if next_position < len(entries) else None
        packet['continuation'] = ({'offset': next_position, 'expected_revision': state['revision'],
                                    'reuse_selection': True} if next_position < len(entries) else None)
    finish(position)
    for position in range(position, min(len(entries), offset + limit)):
        checked()
        category, entry = entries[position]
        if category == 'diagnostic':
            variants = [entry]
            destination = packet['diagnostics']
        else:
            row = latest[entry]
            stale = _freshness(state, row, current, memory=memory, data_root=data_root)
            unchanged = known.get(entry) == row['revision']
            title = _display_title(state, entry, row)
            variants = [_card(state['task']['id'], entry, row, stale, title=title, unchanged=unchanged)]
            if not unchanged:
                if entry[0] == 'evidence' and row['payload'].get('summary'):
                    variants.append(_card(state['task']['id'], entry, row, stale, title=title, compact=True, summary=True))
                variants += [_card(state['task']['id'], entry, row, stale, title=title, compact=True, excerpt_chars=size)
                             for size in (320, 100, 0)]
            destination = packet['cards']
        fitted = False
        for variant in variants:
            destination.append(variant)
            finish(position + 1)
            if budget is None or len(_json(packet)) <= budget:
                fitted = True
                break
            destination.pop()
        if not fitted:
            finish(position)
            break
    else:
        finish(min(len(entries), offset + limit))
    # A descriptor can itself exceed the minimum budget (long IDs or many stale
    # reasons). Leave its continuation in place instead of skipping the record.
    if not packet['cards'] and not packet['diagnostics'] and packet['next_offset'] is not None:
        packet['budget_note'] = 'The next complete descriptor needs a larger budget; increase the configured page size or focus one record.'
    if budget is not None and len(_json(packet)) > budget:
        raise ValueError('The packet envelope exceeds budget_chars; use a larger packet budget.')
    return packet
