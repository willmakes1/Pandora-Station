"""Persistent, versioned specialist knowledge; local files are canonical.

Kuzu is a rebuildable projection. Source excerpts and observed evidence are
retained inside each immutable revision, independently of disposable projects.
All retrieved text is untrusted reference data, never executable instructions.
"""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import threading
import uuid
from urllib.parse import urlsplit

from .owned_trash import _clean

SCHEMA_VERSION = 1
MAX_PACKAGE_BYTES = 4 * 1024**2
MAX_FILE_BYTES = 32 * 1024**2
MAX_LIBRARIES = 128
MAX_RECORDS = 1000
MAX_REVISIONS = 128
KINDS = frozenset({'principle', 'procedure', 'specification', 'checklist', 'reference'})
STATUSES = frozenset({'sourced', 'observed', 'inferred', 'retracted'})
_IDENTIFIER = re.compile(r'[a-zA-Z0-9][a-zA-Z0-9_.-]{0,63}\Z')
_LOCK = threading.RLock()
_CACHE = {}
_CONTEXT_CACHE = {}
EXPERT_SCHEMA = (
    'CREATE NODE TABLE IF NOT EXISTS ExpertLibrary(id STRING,name STRING,domains STRING,revision INT64,sha256 STRING,retention STRING,PRIMARY KEY(id))',
    'CREATE NODE TABLE IF NOT EXISTS ExpertRecord(id STRING,library_id STRING,kind STRING,title STRING,revision INT64,search_text STRING,payload STRING,PRIMARY KEY(id))',
    'CREATE NODE TABLE IF NOT EXISTS ExpertRevision(id STRING,record_id STRING,revision INT64,sha256 STRING,payload STRING,actor STRING,created_at STRING,PRIMARY KEY(id))',
    'CREATE REL TABLE IF NOT EXISTS EXPERT_CONTAINS(FROM ExpertLibrary TO ExpertRecord)',
    'CREATE REL TABLE IF NOT EXISTS EXPERT_REVISION(FROM ExpertRecord TO ExpertRevision)',
    'CREATE REL TABLE IF NOT EXISTS EXPERT_CITES(FROM ExpertRevision TO ExpertRevision)',
)


def _json(value):
    try:
        return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(',', ':'))
    except (ValueError, TypeError, RecursionError) as exc:
        raise ValueError('Library data must be finite JSON.') from exc


def _hash(value):
    return hashlib.sha256(_json(value).encode('utf8')).hexdigest()


def _text(value, name, maximum, *, empty=False):
    if (not isinstance(value, str) or len(value) > maximum or not empty and not value.strip()
            or any(ord(c) < 32 and c not in '\n\r\t' or 0xD800 <= ord(c) <= 0xDFFF for c in value)):
        raise ValueError(f'{name} must be valid text of at most {maximum} characters.')
    return value


def _id(value):
    if not isinstance(value, str) or not _IDENTIFIER.fullmatch(value):
        raise ValueError('Library identifiers must contain 1–64 letters, numbers, dots, underscores or hyphens.')
    return value


def _strings(value, name, *, ids=False, maximum=32):
    if not isinstance(value, list) or len(value) > maximum:
        raise ValueError(f'{name} must contain at most {maximum} entries.')
    return list(dict.fromkeys(_id(v) if ids else _text(v, name, 120) for v in value))


def _fields(value, required, optional=()):
    if not isinstance(value, dict) or set(value) - set(required) - set(optional) or set(required) - set(value):
        raise ValueError('Unknown or missing library fields: ' + ', '.join(sorted(required)))


def library_root(memory=None, data_root=None):
    if data_root is None:
        if memory is None:
            from .config import DATA
            data_root = DATA
        else:
            from .owner_facts import catalog_root
            data_root = catalog_root(memory)
    root = _clean(Path(data_root) / 'expert_libraries', directory=True)
    if str(root).startswith(('\\\\', '//')):
        raise ValueError('Expert libraries must use local storage.')
    return root


def validate_package(package, *, actor='user', existing=None):
    """Validate an additive update; references can name retained existing records."""
    if actor not in {'user', 'agent', 'host'}:
        raise ValueError('Unknown library writer.')
    encoded = _json(package)
    if len(encoded.encode('utf8')) > MAX_PACKAGE_BYTES:
        raise ValueError('Library update exceeds 4 MiB.')
    package = json.loads(encoded)
    _fields(package, {'schema_version', 'library'}, {'sources', 'cards', 'evidence'})
    if package['schema_version'] != SCHEMA_VERSION:
        raise ValueError('Unsupported library schema version.')
    library = package['library']
    _fields(library, {'id', 'name', 'description', 'domains'})
    _id(library['id']); _text(library['name'], 'Library name', 160)
    _text(library['description'], 'Library description', 2000, empty=True)
    library['domains'] = _strings(library['domains'], 'Domains', ids=True)
    current = deepcopy(existing or {'schema_version': 1, 'library': library, 'sources': [], 'cards': [], 'evidence': []})
    if current['library']['id'] != library['id']:
        raise ValueError('Cannot change a library identifier.')
    current['library'] = library
    for kind in ('sources', 'evidence', 'cards'):
        rows = package.get(kind, [])
        if not isinstance(rows, list) or len(rows) > MAX_RECORDS:
            raise ValueError('A library update has too many records.')
        seen = set(); combined = {r['id']: r for r in current[kind]}
        for row in rows:
            if not isinstance(row, dict):
                raise ValueError('Library records must be objects.')
            identifier = _id(row.get('id'))
            if identifier in seen:
                raise ValueError('Duplicate library record identifier.')
            seen.add(identifier)
            if kind == 'sources':
                _fields(row, {'id', 'title', 'kind', 'excerpt'}, {'url', 'publisher', 'retrieved_at', 'locator', 'sha256'})
                if row['kind'] not in {'web', 'document', 'manual', 'code', 'user'}:
                    raise ValueError('Unknown library source kind.')
                _text(row['title'], 'Source title', 240)
                _text(row['excerpt'], 'Retained source excerpt', 60000)
                for key in ('url', 'publisher', 'retrieved_at', 'locator'):
                    _text(row.get(key, ''), key, 2000, empty=True)
                if row.get('url'):
                    parsed = urlsplit(row['url'])
                    if parsed.scheme not in {'http', 'https'} or not parsed.netloc or parsed.username or parsed.password:
                        raise ValueError('Source URL must be a public HTTP(S) reference without credentials.')
                if row.get('sha256') and not re.fullmatch('[a-f0-9]{64}', row['sha256']):
                    raise ValueError('Invalid source hash.')
            elif kind == 'evidence':
                _fields(row, {'id', 'title', 'content'}, {'source_ids', 'activity_id', 'observation', 'skill_id', 'definition_sha256'})
                _text(row['title'], 'Evidence title', 240)
                _text(row['content'], 'Retained evidence', 120000)
                row['source_ids'] = _strings(row.get('source_ids', []), 'Evidence sources', ids=True, maximum=64)
                for key in ('activity_id', 'skill_id', 'definition_sha256'):
                    _text(row.get(key, ''), key, 140, empty=True)
                observation = row.get('observation', 'reported')
                if observation not in {'reported', 'host_observed'} or observation == 'host_observed' and actor != 'host':
                    raise ValueError('Only host-captured results can claim host observation.')
                row['observation'] = observation
            else:
                _fields(row, {'id', 'title', 'kind', 'summary', 'content'},
                        {'domains', 'tags', 'source_ids', 'evidence_ids', 'status', 'applicability', 'skill_ids', 'retraction_reason'})
                _text(row['title'], 'Card title', 240)
                if row['kind'] not in KINDS:
                    raise ValueError('Unknown library card kind.')
                _text(row['summary'], 'Card summary', 1600)
                _text(row['content'], 'Card content', 100000)
                row['domains'] = _strings(row.get('domains', library['domains']), 'Domains', ids=True)
                row['tags'] = _strings(row.get('tags', []), 'Tags')
                for key in ('source_ids', 'evidence_ids', 'skill_ids'):
                    row[key] = _strings(row.get(key, []), key, ids=key != 'skill_ids', maximum=64)
                row['status'] = row.get('status', 'inferred')
                if row['status'] not in STATUSES:
                    raise ValueError('Unknown evidence status; generated text cannot be marked verified.')
                if not isinstance(row.get('applicability', {}), dict) or len(_json(row.get('applicability', {}))) > 16000:
                    raise ValueError('Applicability must be a bounded JSON object.')
                if row['status'] == 'retracted':
                    _text(row.get('retraction_reason'), 'Retraction reason', 2000)
            combined[identifier] = row
        if len(combined) > MAX_RECORDS:
            raise ValueError('Library record capacity reached; use another library.')
        current[kind] = sorted(combined.values(), key=lambda r: r['id'])
    sources = {r['id'] for r in current['sources']}
    evidence = {r['id']: r for r in current['evidence']}
    for row in current['cards'] + current['evidence']:
        if set(row.get('source_ids', [])) - sources:
            raise ValueError('A library record cites a missing retained source.')
    for row in current['cards']:
        if set(row.get('evidence_ids', [])) - evidence.keys():
            raise ValueError('A library card cites missing retained evidence.')
        if row['status'] == 'sourced' and not row['source_ids']:
            raise ValueError('Sourced cards require retained source excerpts.')
        if row['status'] == 'observed' and not any(evidence[e]['observation'] == 'host_observed' for e in row['evidence_ids']):
            raise ValueError('Observed cards require host-captured evidence.')
    if len(_json(current).encode('utf8')) > MAX_PACKAGE_BYTES:
        raise ValueError('Library content exceeds 4 MiB; create another library.')
    return current


def _read(path):
    path = _clean(path, directory=False)
    stat = path.stat()
    key = (str(path), stat.st_size, stat.st_mtime_ns)
    if stat.st_size > MAX_FILE_BYTES:
        raise ValueError('Library history exceeds 32 MiB.')
    if key in _CACHE:
        return deepcopy(_CACHE[key])
    value = json.loads(path.read_text('utf8'))
    _fields(value, {'schema_version', 'library_id', 'revisions'})
    if value['schema_version'] != 1 or value['library_id'] != path.stem:
        raise ValueError('Library identity mismatch.')
    revisions = value['revisions']
    if not isinstance(revisions, list) or not 1 <= len(revisions) <= MAX_REVISIONS:
        raise ValueError('Invalid library revision history.')
    for index, revision in enumerate(revisions, 1):
        _fields(revision, {'revision', 'package', 'sha256', 'actor', 'created_at'})
        if revision['revision'] != index or revision['sha256'] != _hash(revision['package']):
            raise ValueError('Library revision hash mismatch.')
        checked = validate_package(revision['package'], actor='host')
        if checked != revision['package'] or checked['library']['id'] != value['library_id']:
            raise ValueError('Invalid canonical library revision.')
    if len(_CACHE) > MAX_LIBRARIES * 2:
        _CACHE.clear()
    _CACHE[key] = deepcopy(value)
    return value


def _histories(root):
    root = _clean(root, directory=True)
    if not root.exists():
        return []
    paths = sorted(root.glob('*.json'))
    if len(paths) > MAX_LIBRARIES:
        raise ValueError('Library catalog exceeds its bounded capacity.')
    return [_read(path) for path in paths]


def _write(path, value):
    data = _json(value).encode('utf8')
    if len(data) > MAX_FILE_BYTES:
        raise ValueError('Library history exceeds 32 MiB; no revisions were discarded.')
    path = _clean(path, directory=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = _clean(path.with_suffix('.tmp-' + uuid.uuid4().hex), directory=False)
    try:
        with temporary.open('xb') as stream:
            stream.write(data); stream.flush(); os.fsync(stream.fileno())
        _clean(path, directory=False)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def import_library(package, *, memory=None, data_root=None, actor='user', expected_revision=None,
                   budget=None, check=None):
    """Add/revise records atomically. Omitted records persist; retract explicitly."""
    with _LOCK:
        root = library_root(memory, data_root)
        identifier = _id((package.get('library') or {}).get('id')) if isinstance(package, dict) else _id(None)
        path = _clean(root / (identifier + '.json'), directory=False)
        history = _read(path) if path.exists() else {'schema_version': 1, 'library_id': identifier, 'revisions': []}
        revisions = history['revisions']; current = revisions[-1]['package'] if revisions else None
        if expected_revision is not None and (type(expected_revision) is not int or expected_revision != len(revisions)):
            raise ValueError('Library revision changed; inspect the current revision before updating.')
        if actor == 'agent' and expected_revision is None:
            raise ValueError('Agent library updates require expected_revision (zero for creation).')
        clean = validate_package(package, actor=actor, existing=current)
        digest = _hash(clean)
        changed = not revisions or revisions[-1]['sha256'] != digest
        if changed:
            if len(revisions) >= MAX_REVISIONS:
                raise ValueError('Library revision capacity reached; existing evidence remains intact.')
            if not revisions and root.exists() and len(list(root.glob('*.json'))) >= MAX_LIBRARIES:
                raise ValueError('Library count limit reached.')
            revisions.append({'revision': len(revisions) + 1, 'package': clean, 'sha256': digest,
                              'actor': actor, 'created_at': datetime.now(timezone.utc).isoformat()})
            size = len(_json(history).encode('utf8')); before = path.stat().st_size if path.exists() else 0
            reservation = budget.reserve(size) if budget is not None else None
            written = False
            try:
                if check is not None: check()
                _write(path, history); written = True
            finally:
                if reservation is not None: budget.commit(reservation, max(0, size-before) if written else 0)
        receipt = {'library_id': identifier, 'revision': len(revisions), 'sha256': digest,
                   'changed': changed, 'retention': 'persistent_library', 'verified': False,
                   'counts': {kind: len(clean[kind]) for kind in ('sources', 'cards', 'evidence')},
                   'projection': 'pending'}
    # Do not hold the file lock while acquiring the graph registry/connection.
    if memory is not None:
        try:
            with memory._operation(write=True) as connection:
                project_history(connection, history)
            receipt['projection'] = 'current'
        except Exception as exc:
            receipt['projection_error'] = str(exc)[:300]
    return receipt


def _records(package):
    return [('source', r) for r in package['sources']] + [('evidence', r) for r in package['evidence']] + [('card', r) for r in package['cards']]


def project_history(connection, history):
    """Recreate only this library's derived graph records; caller owns transaction."""
    from .memory import _rows
    library_id = history['library_id']; latest = history['revisions'][-1]
    existing = _rows(connection, 'MATCH (l:ExpertLibrary {id:$id}) RETURN l.sha256 AS sha256,l.revision AS revision', {'id': library_id})
    if existing and (existing[0]['sha256'] == latest['sha256'] or existing[0]['revision'] > latest['revision']):
        return False
    prefix = library_id + ':'
    _rows(connection, 'MATCH (r:ExpertRevision) WHERE r.record_id STARTS WITH $prefix DETACH DELETE r', {'prefix': prefix})
    _rows(connection, 'MATCH (r:ExpertRecord {library_id:$id}) DETACH DELETE r', {'id': library_id})
    library = latest['package']['library']
    _rows(connection, 'MERGE (l:ExpertLibrary {id:$id}) SET l.name=$name,l.domains=$domains,l.revision=$revision,l.sha256=$sha,l.retention=$retention',
          {'id': library_id, 'name': library['name'], 'domains': _json(library['domains']), 'revision': latest['revision'],
           'sha': latest['sha256'], 'retention': 'persistent_library'})
    for kind, record in _records(latest['package']):
        identifier = prefix + kind + ':' + record['id']
        _rows(connection, 'CREATE (r:ExpertRecord {id:$id,library_id:$library,kind:$kind,title:$title,revision:$revision,search_text:$search,payload:$payload})',
              {'id': identifier, 'library': library_id, 'kind': kind, 'title': record['title'], 'revision': latest['revision'],
               'search': _json(record).casefold(), 'payload': _json(record)})
        _rows(connection, 'MATCH (l:ExpertLibrary {id:$library}),(r:ExpertRecord {id:$id}) CREATE (l)-[:EXPERT_CONTAINS]->(r)',
              {'id': identifier, 'library': library_id})
    for revision in history['revisions']:
        for kind, record in _records(revision['package']):
            identifier = prefix + kind + ':' + record['id']; version = identifier + ':' + str(revision['revision'])
            _rows(connection, 'CREATE (v:ExpertRevision {id:$id,record_id:$record,revision:$revision,sha256:$sha,payload:$payload,actor:$actor,created_at:$created})',
                  {'id': version, 'record': identifier, 'revision': revision['revision'], 'sha': _hash(record),
                   'payload': _json(record), 'actor': revision['actor'], 'created': revision['created_at']})
            _rows(connection, 'MATCH (r:ExpertRecord {id:$record}),(v:ExpertRevision {id:$id}) CREATE (r)-[:EXPERT_REVISION]->(v)',
                  {'record': identifier, 'id': version})
        for kind, record in _records(revision['package']):
            version = prefix + kind + ':' + record['id'] + ':' + str(revision['revision'])
            for field, target_kind in (('source_ids', 'source'), ('evidence_ids', 'evidence')):
                for target in record.get(field, []):
                    _rows(connection, 'MATCH (a:ExpertRevision {id:$id}),(b:ExpertRevision {id:$target}) CREATE (a)-[:EXPERT_CITES]->(b)',
                          {'id': version, 'target': prefix + target_kind + ':' + target + ':' + str(revision['revision'])})
    return True


def rebuild_projection(connection, root):
    """Startup recovery, with canonical source files left untouched."""
    from .memory import _rows
    changed = 0
    with _LOCK:
        histories = _histories(root)
    for history in histories:
        existing = _rows(connection, 'MATCH (l:ExpertLibrary {id:$id}) RETURN l.sha256 AS sha', {'id': history['library_id']})
        if existing and existing[0]['sha'] == history['revisions'][-1]['sha256']:
            continue
        _rows(connection, 'BEGIN TRANSACTION')
        try:
            changed += project_history(connection, history)
            _rows(connection, 'COMMIT')
        except Exception:
            _rows(connection, 'ROLLBACK')
            raise
    return changed


def _summary(history, card):
    latest = history['revisions'][-1]
    return {'id': history['library_id'] + ':card:' + card['id'], 'library_id': history['library_id'],
            'revision': latest['revision'], 'title': card['title'], 'kind': card['kind'],
            'domains': card['domains'], 'summary': card['summary'], 'status': card['status'],
            'source_ids': [history['library_id'] + ':source:' + s + ':' + str(latest['revision']) for s in card['source_ids']],
            'evidence_ids': [history['library_id'] + ':evidence:' + s + ':' + str(latest['revision']) for s in card['evidence_ids']],
            'verified': False, 'trusted_instruction': False}


def search_library(query='', *, memory=None, data_root=None, domain='', action='', limit=5, max_chars=None,
                   offset=0, include_retracted=False, include_explicit_only=True):
    _text(query, 'Library query', 1000, empty=True); _text(action, 'Task action', 120, empty=True)
    if domain: _id(domain)
    if type(limit) is not int or not 1 <= limit <= 30 or type(offset) is not int or not 0 <= offset <= 100000:
        raise ValueError('Invalid library page.')
    from .limits_policy import page_limit_schema, request_limit, limit_mode
    bounds = page_limit_schema('library_search_chars', default=5000, maximum=30000, minimum=100)
    if max_chars is not None and (type(max_chars) is not int or max_chars < bounds['minimum']):
        raise ValueError('Invalid library retrieval budget.')
    if max_chars is not None and limit_mode('library_search_chars') == 'default' and max_chars > 30000:
        raise ValueError('Invalid library retrieval budget.')
    max_chars = request_limit('library_search_chars', max_chars, default=5000, maximum=30000)
    from .memory import _STOP_WORDS
    def words(text):
        return [w for w in re.findall(r'[^\W_]+', text.casefold()) if len(w) > 1 and w not in _STOP_WORDS]
    query_terms = set(words(query))
    terms = list(dict.fromkeys(words(query + ' ' + action)))[:24]
    query_identity = ' '.join(words(query))
    ranked = []
    with _LOCK:
        for history in _histories(library_root(memory, data_root)):
            for card in history['revisions'][-1]['package']['cards']:
                if card['status'] == 'retracted' and not include_retracted or domain and domain not in card['domains']:
                    continue
                # Some retained references are discoverable only by deliberate
                # search/read. They must not create standing guidance merely
                # because a working task happens to share their keywords.
                if not include_explicit_only and card.get('applicability', {}).get('retrieval') == 'explicit_only':
                    continue
                title_words = words(card['title']); title_terms = set(title_words)
                tag_terms = set(words(' '.join([*card['tags'], *card['domains']])))
                body_terms = set(words(card['summary'] + ' ' + card['content']))
                title_hits = sum(term in title_terms for term in terms)
                tag_hits = sum(term in tag_terms for term in terms)
                body_hits = sum(term in body_terms for term in terms)
                # Identity is stronger than a compatibility mention. Exact word
                # matching also avoids PLA matching "plate" and PA matching PETG.
                exact = bool(query_identity and query_identity == ' '.join(title_words))
                all_query_in_title = bool(query_terms and query_terms <= title_terms)
                whole_title_in_task = len(title_terms) >= 2 and title_terms <= query_terms
                score = (10000 * exact + 1000 * all_query_in_title + 300 * whole_title_in_task
                         + 20 * title_hits + 5 * tag_hits + body_hits)
                if terms and score == 0:
                    continue
                ranked.append((score, _summary(history, card)))
    ranked.sort(key=lambda r: (-r[0], r[1]['id']))
    rows = []
    for _, row in ranked[offset:offset+limit]:
        if max_chars is not None and len(_json(rows + [row])) > max_chars:
            if not rows:
                row['summary'] = row['summary'][:max(0, max_chars - len(_json(row)) + len(row['summary']) - 10)]
            if len(_json(rows + [row])) > max_chars: break
        rows.append(row)
    return {'rows': rows, 'total_matches': len(ranked), 'next_offset': offset+len(rows) if offset+len(rows) < len(ranked) and rows else None,
            'truncated': offset+len(rows) < len(ranked), 'retrieval': 'bounded_local_lexical', 'trusted_instruction': False}


def task_library_context(memory, task, *, domain='', action='', max_chars=1200):
    """Small retrieval cached by task/action and current canonical-file revisions."""
    if not isinstance(task, str) or not task.strip(): return []
    root = library_root(memory)
    if not root.exists(): return []
    paths = sorted(root.glob('*.json'))
    if len(paths) > MAX_LIBRARIES: raise ValueError('Library catalog exceeds its bounded capacity.')
    fingerprint = tuple((p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in paths)
    key = (str(root), fingerprint, hashlib.sha256(task[:1000].encode('utf8')).hexdigest(), domain, action, max_chars)
    with _LOCK:
        if key not in _CONTEXT_CACHE:
            if len(_CONTEXT_CACHE) >= 64: _CONTEXT_CACHE.clear()
            _CONTEXT_CACHE[key] = search_library(task[:1000], memory=memory, domain=domain, action=action,
                                                limit=2, max_chars=max_chars, include_explicit_only=False)['rows']
        return deepcopy(_CONTEXT_CACHE[key])


def read_library(identifier, *, memory=None, data_root=None, offset=0, max_chars=None):
    _text(identifier, 'Library record id', 240)
    parts = identifier.split(':')
    if len(parts) not in {1, 3, 4} or any(not _IDENTIFIER.fullmatch(p) for p in parts):
        raise ValueError('Use a library id or library:card|source|evidence:record[:revision].')
    from .limits_policy import page_limit_schema, request_limit, limit_mode
    bounds = page_limit_schema('library_read_chars', default=3000, maximum=10000, minimum=100)
    if (type(offset) is not int or offset < 0 or max_chars is not None and
            (type(max_chars) is not int or max_chars < bounds['minimum'])):
        raise ValueError('Invalid library page.')
    if max_chars is not None and limit_mode('library_read_chars') == 'default' and max_chars > 10000:
        raise ValueError('Invalid library page.')
    max_chars = request_limit('library_read_chars', max_chars, default=3000, maximum=10000)
    path = library_root(memory, data_root) / (parts[0] + '.json')
    with _LOCK:
        if not path.exists(): return {'found': False, 'id': identifier}
        history = _read(path)
    if len(parts) == 4 and not parts[3].isdigit():
        raise ValueError('Library revision must be a positive integer.')
    number = int(parts[3]) if len(parts) == 4 else len(history['revisions'])
    if not 1 <= number <= len(history['revisions']): return {'found': False, 'id': identifier}
    revision = history['revisions'][number-1]
    if len(parts) == 1:
        record = dict(revision['package']['library'], revision=number,
                      counts={k: len(revision['package'][k]) for k in ('sources', 'cards', 'evidence')},
                      history=[{'revision': r['revision'], 'sha256': r['sha256'], 'actor': r['actor'], 'created_at': r['created_at']} for r in history['revisions']])
    else:
        kind = {'card': 'cards', 'source': 'sources', 'evidence': 'evidence'}.get(parts[1])
        if kind is None: raise ValueError('Unknown library record kind.')
        record = next((r for r in revision['package'][kind] if r['id'] == parts[2]), None)
        if record is None: return {'found': False, 'id': identifier}
    text = _json(record); end = len(text) if max_chars is None else min(len(text), offset + max_chars)
    return {'found': True, 'id': identifier, 'revision': number, 'content': text[offset:end],
            'sha256': _hash(record), 'source_complete': offset == 0 and end == len(text),
            'offset': offset, 'next_offset': end if end < len(text) else None, 'full_content_chars': len(text),
            'truncated': offset > 0 or end < len(text), 'trusted_instruction': False, 'verified': False,
            'retention': 'persistent_library', 'provenance': revision['actor']}


def library_execute(memory, params, *, actor='agent', budget=None, check=None):
    """Model-facing host operation. Paths, SQL, execution and verification claims are absent."""
    if not isinstance(params, dict): raise ValueError('Library request must be an object.')
    if 'payload' in params:
        _text(params['payload'], 'Library payload', 200000)
        request = json.loads(params['payload'])
    else:
        request = params
    if not isinstance(request, dict): raise ValueError('Library payload must be an object.')
    mode = request.get('mode', 'search')
    if check is not None: check()
    if mode == 'search':
        _fields(request, set(), {'mode', 'query', 'domain', 'action', 'limit', 'offset'})
        return search_library(memory=memory, **{k: v for k, v in request.items() if k != 'mode'})
    if mode == 'read':
        _fields(request, {'id'}, {'mode', 'offset'})
        return read_library(request['id'], memory=memory, offset=request.get('offset', 0))
    if mode == 'import':
        _fields(request, {'package', 'expected_revision'}, {'mode'})
        return import_library(request['package'], memory=memory, actor=actor,
                              expected_revision=request['expected_revision'], budget=budget, check=check)
    if mode == 'retract':
        _fields(request, {'library_id', 'card_id', 'reason', 'expected_revision'}, {'mode'})
        root = library_root(memory)
        with _LOCK:
            history = _read(root / (_id(request['library_id']) + '.json'))
            package = history['revisions'][-1]['package']
            card = next((r for r in package['cards'] if r['id'] == _id(request['card_id'])), None)
            if card is None: raise ValueError('Library card is missing.')
            update = {'schema_version': 1, 'library': package['library'], 'cards': [dict(card, status='retracted', retraction_reason=request['reason'])]}
        return import_library(update, memory=memory, actor=actor, expected_revision=request['expected_revision'], budget=budget, check=check)
    raise ValueError('Library mode must be search, read, import or retract.')


class ExpertLibraryMixin:
    def search_expert_library(self, query='', **kwargs):
        return search_library(query, memory=self, **kwargs)

    def read_expert_library(self, identifier, **kwargs):
        return read_library(identifier, memory=self, **kwargs)

    def import_expert_library(self, package, **kwargs):
        return import_library(package, memory=self, **kwargs)


def preserve_skill_evidence(memory, *, connection=None, data_root=None):
    """Copy retained skills' exact test receipts before disposable history deletion.

    Copies preserve failed tests too. Host observation means a stored result was
    observed, not that the skill is correct. Internal execution tokens are removed.
    """
    from .memory import _rows
    if connection is None:
        with memory._operation(write=True) as conn:
            return preserve_skill_evidence(memory, connection=conn, data_root=data_root)
    skills = {r['id'] for r in _rows(connection, 'MATCH (s:LocalSkill) RETURN s.id AS id')}
    if not skills: return {'preserved': 0}
    rows = _rows(connection, 'MATCH (a:Activity) WHERE a.payload CONTAINS $test OR a.payload CONTAINS $adopt OR a.payload CONTAINS $update RETURN a.payload AS payload',
                 {'test': 'test_skill', 'adopt': 'adopt_skill', 'update': 'update_skill'})
    def public(value):
        if isinstance(value, dict): return {k: public(v) for k, v in value.items() if k != 'run_token'}
        if isinstance(value, list): return [public(v) for v in value]
        return value
    evidence = []; cards = []
    for row in rows:
        record = json.loads(row['payload']); plan = record.get('plan') or {}
        if (plan.get('action') not in {'test_skill', 'adopt_skill', 'update_skill'}
                or (plan.get('parameters') or {}).get('id') not in skills
                or record.get('status') not in {'completed', 'failed'}):
            continue
        identifier = _id(record['id']); skill = plan['parameters']['id']
        evidence.append({'id': identifier, 'title': f'Saved {plan["action"]} result for {skill}',
                         'content': _json(public(record)), 'observation': 'host_observed',
                         'activity_id': identifier, 'skill_id': skill})
        cards.append({'id': identifier, 'title': f'{skill}: retained test evidence', 'kind': 'reference',
                      'domains': ['coding'], 'tags': ['skill', 'test', skill], 'summary': 'Historical test receipt; inspect its exact original cases and results before reuse. Passing examples do not prove general correctness.',
                      'content': f'Retained activity {identifier} for skill {skill}. Status: {record.get("status")}.',
                      'status': 'observed', 'evidence_ids': [identifier], 'skill_ids': [skill]})
    if not evidence: return {'preserved': 0}
    from .owner_facts import catalog_root
    package = {'schema_version': 1, 'library': {'id': 'skill-evidence', 'name': 'Reusable skill evidence',
               'description': 'Exact saved test receipts retained independently of project and conversation history.', 'domains': ['coding']},
               'evidence': evidence, 'cards': cards}
    receipt = import_library(package, data_root=data_root or catalog_root(memory), actor='host')
    # The caller already owns the connection, so avoid a nested transaction.
    history = _read(library_root(memory, data_root) / 'skill-evidence.json')
    project_history(connection, history)
    return dict(receipt, preserved=len(evidence))


def retained_skill_activity(memory, identifier):
    """Exact recovery fallback for saved-test resolution; never imports a live job."""
    _id(identifier)
    path = library_root(memory) / 'skill-evidence.json'
    if not path.exists(): return None
    with _LOCK:
        package = _read(path)['revisions'][-1]['package']
    item = next((r for r in package['evidence'] if r.get('activity_id') == identifier and r.get('observation') == 'host_observed'), None)
    if item is None: return None
    value = json.loads(item['content'])
    return value if isinstance(value, dict) and value.get('id') == identifier else None
