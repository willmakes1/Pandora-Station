"""Reusable local continuity for exact public requests and immutable source pages.

Callers own authorization, response validation, TTL and cursor semantics. This
module never fetches, invents a cursor, deletes source pages or upgrades freshness.
"""
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import threading
import time
import uuid

from .owned_trash import _clean

MAX_INDEX_BYTES = 2 * 1024**2
MAX_PAGE_BYTES = 8 * 1024**2
MAX_CACHE_BYTES = 128 * 1024**2
MAX_SNAPSHOTS = 512
_LOCK = threading.RLock()


def _json(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(',', ':'))


def _hash(value):
    return hashlib.sha256(_json(value).encode('utf8')).hexdigest()


def _age(observed_at, now):
    try:
        observed = datetime.fromisoformat(observed_at.replace('Z', '+00:00'))
        if observed.tzinfo is None:
            return None
        age = now - observed.timestamp()
        return round(age, 3) if age >= 0 else None
    except (TypeError, ValueError, OverflowError, AttributeError):
        return None


def _atomic_bytes(path, data):
    path = _clean(path, directory=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = _clean(path.with_suffix('.tmp-' + uuid.uuid4().hex), directory=False)
    try:
        with temporary.open('xb') as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        _clean(path, directory=False)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def cache_for(memory=None, data_root=None, *, budget=None):
    """No implicit production writes when a caller has no owned data context."""
    if data_root is None:
        if memory is None:
            return None
        from .owner_facts import catalog_root
        data_root = catalog_root(memory)
    from .storage_budget import _network_path
    root = _clean(Path(data_root) / 'public_fetch_cache', directory=True)
    if _network_path(root):
        raise ValueError('Public fetch snapshots require local owned storage.')
    return PagedFetchCache(root, budget=budget)


class PagedFetchCache:
    def __init__(self, root, *, budget=None, clock=None):
        self.root = _clean(Path(root), directory=True)
        self.budget = budget
        self.clock = clock or time.time

    def _path(self, ident):
        if len(ident) != 64 or any(c not in '0123456789abcdef' for c in ident):
            raise ValueError('Invalid saved fetch identity.')
        return _clean(self.root / (ident + '.json'), directory=False)

    def _index(self):
        path = _clean(self.root / 'index.json', directory=False)
        if not path.exists():
            return {'schema_version': 1, 'snapshots': {}, 'fetch_count': 0, 'cache_hit_count': 0}
        if path.stat().st_size > MAX_INDEX_BYTES:
            raise ValueError('Saved fetch index exceeds its storage bound.')
        value = json.loads(path.read_text('utf8'))
        if (value.get('schema_version') != 1 or not isinstance(value.get('snapshots'), dict)
                or len(value['snapshots']) > MAX_SNAPSHOTS
                or value.get('sha256') != _hash({k: v for k, v in value.items() if k != 'sha256'})):
            raise ValueError('Saved fetch index identity or hash mismatch.')
        return value

    def _write(self, path, value, *, check=None, maximum):
        data = _json(value).encode('utf8')
        if len(data) > maximum:
            raise ValueError('Saved fetch exceeds its storage bound.')
        before = path.stat().st_size if path.exists() else 0
        reservation = self.budget.reserve(len(data)) if self.budget is not None else None
        written = False
        try:
            if check is not None:
                check()
            _atomic_bytes(path, data)
            written = True
        finally:
            if reservation is not None:
                self.budget.commit(reservation, max(0, len(data) - before) if written else 0)

    def _write_index(self, index, *, check=None):
        index['sha256'] = _hash({k: v for k, v in index.items() if k != 'sha256'})
        self._write(_clean(self.root / 'index.json', directory=False), index, check=check, maximum=MAX_INDEX_BYTES)

    def _receipt(self, index, scope, request, row, ttl, *, hit=False, pinned=False):
        scope_id, request_id = _hash(scope), _hash(request)
        rows = [r for r in index['snapshots'].values() if r['scope_id'] == scope_id]
        latest = {}
        for item in sorted(rows, key=lambda r: r['saved_at']):
            latest[item['request_id']] = item
        age = _age(row.get('observed_at'), self.clock()) if row else None
        recent = sorted(latest.values(), key=lambda r: r['saved_at'], reverse=True)[:8]
        pages = []
        for item in recent:
            seen_age = _age(item.get('observed_at'), self.clock())
            pages.append({**{k: item[k] for k in ('request_id', 'snapshot_id', 'observed_at', 'page')},
                          'age_seconds': seen_age, 'within_reuse_ttl': seen_age is not None and seen_age < ttl})
        return {'hit': hit, 'saved': row is not None, 'scope_id': scope_id, 'request_id': request_id,
            'snapshot_id': row.get('snapshot_id') if row else None,
            'observed_at': row.get('observed_at') if row else None, 'age_seconds': age,
            'ttl_seconds': ttl, 'freshness': 'pinned_historical_snapshot' if pinned else
                'within_reuse_ttl' if age is not None and age < ttl else 'expired_or_unknown',
            'live': False, 'network_fetch_count': index['fetch_count'], 'cache_hit_count': index['cache_hit_count'],
            'continuity': {'scope': deepcopy(scope), 'saved_pages': len(latest), 'saved_observations': len(rows),
                'pages_omitted': max(0, len(latest) - len(recent)),
                'recent_pages': pages,
                'complete': False, 'note': 'Saved observations only. Requested pages are never skipped; changing sources can shift cursors.'}}

    def lookup(self, scope, request, *, ttl_seconds, refresh=False, source_sha256=None, check=None):
        """Return only the exact request, or an explicitly pinned saved source."""
        if check is not None:
            check()
        with _LOCK:
            index = self._index()
            rows = sorted((r for r in index['snapshots'].values() if r['scope_id'] == _hash(scope)
                           and r['request_id'] == _hash(request)), key=lambda r: r['saved_at'], reverse=True)
            if source_sha256:
                rows = [r for r in rows if r['source_sha256'] == source_sha256]
            row = rows[0] if rows else None
            age = _age(row.get('observed_at'), self.clock()) if row else None
            usable = row and not refresh and (source_sha256 or age is not None and age < ttl_seconds)
            if not usable:
                return None, self._receipt(index, scope, request, row, ttl_seconds)
            path = self._path(row['snapshot_id'])
            if path.stat().st_size > MAX_PAGE_BYTES:
                raise ValueError('Saved source page exceeds its storage bound.')
            saved = json.loads(path.read_text('utf8'))
            if _hash(saved) != row['snapshot_id'] or saved['scope'] != scope or saved['request'] != request:
                raise ValueError('Saved source page identity or hash mismatch.')
            if check is not None:
                check()
            index['cache_hit_count'] += 1
            self._write_index(index, check=check)
            return deepcopy(saved['response']), self._receipt(index, scope, request, row, ttl_seconds,
                                                              hit=True, pinned=bool(source_sha256))

    def save(self, scope, request, response, *, ttl_seconds, page, check=None):
        """Retain complete validated response plus caller-observed page metadata."""
        with _LOCK:
            index = self._index()
            saved = {'schema_version': 1, 'scope': scope, 'request': request, 'response': response}
            ident = _hash(saved)
            size = len(_json(saved).encode('utf8'))
            retained = [_clean(p, directory=False) for p in self.root.glob('*.json') if p.name != 'index.json']
            if ident not in index['snapshots'] and (len(index['snapshots']) >= MAX_SNAPSHOTS
                    or len(retained) >= MAX_SNAPSHOTS
                    or sum(p.stat().st_size for p in retained) + size > MAX_CACHE_BYTES):
                raise ValueError('Saved fetch capacity reached; existing source pages were retained.')
            path = self._path(ident)
            if not path.exists():
                self._write(path, saved, check=check, maximum=MAX_PAGE_BYTES)
            elif path.stat().st_size > MAX_PAGE_BYTES or _hash(json.loads(path.read_text('utf8'))) != ident:
                raise ValueError('Existing saved source page identity or hash mismatch.')
            row = {'snapshot_id': ident, 'request_id': _hash(request), 'scope_id': _hash(scope),
                   'source_sha256': response.get('source_sha256'), 'observed_at': response.get('fetched_at'),
                   'saved_at': datetime.fromtimestamp(self.clock(), timezone.utc).isoformat(),
                   'bytes': size, 'page': deepcopy(page)}
            index['snapshots'][ident] = row
            index['fetch_count'] += 1
            self._write_index(index, check=check)
            return self._receipt(index, scope, request, row, ttl_seconds)
