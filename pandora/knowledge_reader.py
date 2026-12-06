"""Narrow read-only access to KairoGraph's existing local knowledge index.

No KairoGraph Python code is imported: its normal store initializes/writes the
database. This adapter exposes text search only, never SQL, paths or MCP tools
to model output. Results are untrusted reference data, not instructions.
"""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import re
import sqlite3
import time

from .config import ROOT


class KnowledgeReadError(RuntimeError):
    pass


class _CheckpointChanged(KnowledgeReadError):
    """A discarded attempt; no rows from this connection may reach the caller."""


def _file_identity(path):
    stat = path.stat()
    return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


class KairoGraphReader:
    def __init__(self, root=None):
        # Optional root is for application configuration/tests, never a plan parameter.
        self.root = Path(root or ROOT.parent / 'KairoGraph').absolute()

    def _path(self):
        root = self.root.resolve(strict=True)
        path = self.root / 'data' / 'knowledge.sqlite3'
        # Reject junction/symlink indirection at either descendant component.
        for part in (self.root / 'data', path):
            if part.is_symlink() or (hasattr(part, 'is_junction') and part.is_junction()):
                raise KnowledgeReadError('KairoGraph knowledge path must not use links or junctions.')
        resolved = path.resolve(strict=True)
        if not resolved.is_relative_to(root) or not resolved.is_file():
            raise KnowledgeReadError('KairoGraph knowledge file is outside its configured root.')
        if str(resolved).startswith(('\\\\', '//')):
            raise KnowledgeReadError('KairoGraph knowledge must be a local file.')
        return resolved

    @contextmanager
    def _connect(self):
        connection = None
        path = before = None
        try:
            path = self._path()
            before = _file_identity(path)
            # Immutable access does not create or write SQLite WAL/SHM sidecars.
            # Only the last checkpoint is visible; pending WAL entries are omitted.
            connection = sqlite3.connect(path.as_uri() + '?mode=ro&immutable=1&cache=private',
                                         uri=True, timeout=.4)
            connection.row_factory = sqlite3.Row
            connection.enable_load_extension(False)
            connection.execute('PRAGMA query_only=ON')
            connection.execute('PRAGMA trusted_schema=OFF')
            deadline = time.monotonic() + 1.0
            connection.set_progress_handler(lambda: int(time.monotonic() > deadline), 1000)
            # Secondary defense, including against future accidental broadening.
            forbidden = {getattr(sqlite3, name) for name in (
                'SQLITE_INSERT', 'SQLITE_UPDATE', 'SQLITE_DELETE', 'SQLITE_ATTACH',
                'SQLITE_DETACH', 'SQLITE_ALTER_TABLE', 'SQLITE_DROP_TABLE',
                'SQLITE_CREATE_TABLE', 'SQLITE_CREATE_INDEX', 'SQLITE_DROP_INDEX',
                'SQLITE_CREATE_TRIGGER', 'SQLITE_DROP_TRIGGER', 'SQLITE_PRAGMA')}
            def authorize(action, arg1, arg2, database, trigger):
                if action in forbidden:
                    return sqlite3.SQLITE_DENY
                if action == sqlite3.SQLITE_FUNCTION and str(arg2).lower() in {'load_extension', 'writefile', 'readfile'}:
                    return sqlite3.SQLITE_DENY
                return sqlite3.SQLITE_OK
            connection.set_authorizer(authorize)
            yield connection
            if before != _file_identity(path):
                raise _CheckpointChanged('KairoGraph checkpoint changed during the read; results discarded.')
        except (OSError, sqlite3.Error) as exc:
            if path is not None and before is not None:
                try:
                    changed = before != _file_identity(path)
                except OSError:
                    changed = True  # An index replaced/removed during this attempt.
                if changed:
                    raise _CheckpointChanged('KairoGraph checkpoint changed during the read; results discarded.') from exc
            raise KnowledgeReadError('Read-only KairoGraph knowledge is unavailable: ' + str(exc)) from exc
        finally:
            if connection is not None:
                connection.close()

    def _read_checkpoint(self, read):
        # Each attempt opens a fresh immutable handle and runs the whole query.
        # Never mix rows from two checkpoints or retry a stable SQL/path error.
        for attempt in range(3):
            try:
                with self._connect() as connection:
                    result = read(connection)
                return result
            except _CheckpointChanged as exc:
                if attempt == 2:
                    raise KnowledgeReadError('KairoGraph checkpoint kept changing across 3 read attempts; '
                                             'no results were returned. Try the read later.') from exc

    def status(self):
        try:
            self._read_checkpoint(lambda connection: connection.execute(
                'SELECT external_key,project,title,content FROM items LIMIT 0').fetchall())
            return {'available': True, 'read_only': True, 'source': 'KairoGraph local knowledge',
                    'freshness': 'last SQLite checkpoint; pending WAL changes excluded'}
        except (KnowledgeReadError, ValueError) as exc:
            return {'available': False, 'read_only': True, 'error': str(exc)}

    def search(self, query, project='', *, limit=5, max_chars=4000):
        if not isinstance(query, str) or not 1 <= len(query.strip()) <= 300:
            raise ValueError('Knowledge query must contain 1–300 characters.')
        if not isinstance(project, str) or len(project) > 120:
            raise ValueError('Knowledge project must be at most 120 characters.')
        if type(limit) is not int or not 1 <= limit <= 8:
            raise ValueError('Knowledge result limit must be 1–8.')
        if type(max_chars) is not int or not 200 <= max_chars <= 6000:
            raise ValueError('Knowledge context budget must be 200–6000 characters.')
        terms = list(dict.fromkeys(re.findall(r'\w{2,}', query.casefold())))[:12]
        if not terms:
            return []
        fields = 'i.external_key,i.project,i.kind,i.role,i.title,i.content,i.observed_at'
        def read(connection):
            # Fixed parameterized SQL only. Match terms cannot be interpreted as SQL.
            # LIKE avoids relying on optional FTS extensions or writable setup.
            conditions = ' OR '.join('(lower(i.title) LIKE ? OR lower(i.content) LIKE ?)' for _ in terms)
            values = [pattern for word in terms for pattern in ('%' + word + '%',) * 2]
            return connection.execute(
                f"SELECT {fields} FROM items i WHERE i.status='active' AND (?='' OR i.project=?) "
                f'AND ({conditions}) ORDER BY i.observed_at DESC LIMIT ?',
                [project, project, *values, limit]).fetchall()
        rows = self._read_checkpoint(read)
        result, remaining = [], max_chars
        for row in rows:
            title = str(row['title'])[:180]
            content = str(row['content'])[:min(1000, max(0, remaining - len(title) - 100))]
            if not content:
                break
            result.append({'source': 'KairoGraph · read-only checkpoint reference',
                           'id': str(row['external_key'])[:220], 'project': str(row['project'])[:120],
                           'kind': str(row['kind'])[:60], 'role': str(row['role'])[:60],
                           'title': title, 'content': content,
                           'observed_at': str(row['observed_at'])[:40], 'trusted_instruction': False})
            remaining -= len(title) + len(content) + 100
        return result
