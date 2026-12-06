"""Read-only operator access to Mini's saved session files."""
from contextlib import closing, contextmanager, ExitStack
import io
import hashlib
import json
import os
import re
import stat
import time
import uuid


MAX_FILE_SIZE = 4 * 1024**3
PAGE_SIZE = 100


def workspace_path(path, *, allow_empty=False):
    if allow_empty and path == '':
        return ''
    if not isinstance(path, str) or not 1 <= len(path) <= 4096 or '\\' in path:
        raise ValueError('Invalid workspace path')
    if any(part in ('', '.', '..') for part in path.split('/')) or any(
            ord(c) < 32 or 0xD800 <= ord(c) <= 0xDFFF for c in path):
        raise ValueError('Invalid workspace path')
    return path


def _validate_scope(executor, session, area):
    try:
        from .mini_task_executor import identifier
    except ImportError:
        from mini_task_executor import identifier
    identifier(session)
    if area not in ('work', 'data'):
        raise ValueError('Choose /work or /data')
    with closing(executor._db()) as db:
        if not db.execute('SELECT 1 FROM sessions WHERE id=?', (session,)).fetchone():
            raise FileNotFoundError('Unknown Mini workspace')


@contextmanager
def _directory(executor, session, path):
    """Walk from the owned mount using descriptors and reject all links."""
    if executor.data_mount is None or not os.path.ismount(executor.data_mount):
        # An unavailable volume is not an empty workspace. The root listing
        # intentionally tolerates a session directory that has not been made yet.
        raise OSError('Mini data volume is unavailable')
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    with ExitStack() as stack:
        fd = os.open(executor.data_mount, flags)
        stack.callback(os.close, fd)
        for part in ['sessions', session, *path.split('/')] if path else ['sessions', session]:
            fd = os.open(part, flags, dir_fd=fd)
            stack.callback(os.close, fd)
        yield fd


def workspace_sessions(executor):
    with closing(executor._db()) as db:
        rows = db.execute('''SELECT s.id, MAX(r.created) AS last_used
            FROM sessions s LEFT JOIN requests r ON r.session=s.id
            GROUP BY s.id ORDER BY last_used DESC, s.id''').fetchall()
    return [{'id': row['id'], 'last_used': row['last_used']} for row in rows]


def workspace_entries(executor, session, area, path, offset):
    _validate_scope(executor, session, area)
    workspace_path(path, allow_empty=True)
    if type(offset) is not int or offset < 0:
        raise ValueError('Invalid listing offset')
    rows = {}
    if area == 'work':
        prefix = path + '/' if path else ''
        for name, content in executor._files(session).items():
            if not name.startswith(prefix):
                continue
            head, separator, _ = name[len(prefix):].partition('/')
            rows[head] = {'name': head, 'directory': bool(separator),
                          'bytes': 0 if separator else len(content.encode('utf8'))}
    else:
        try:
            with _directory(executor, session, path) as fd, os.scandir(fd) as entries:
                for item in entries:
                    try:
                        workspace_path(item.name)
                        info = item.stat(follow_symlinks=False)
                    except (FileNotFoundError, ValueError):
                        continue
                    directory = stat.S_ISDIR(info.st_mode)
                    if directory or stat.S_ISREG(info.st_mode):
                        rows[item.name] = {'name': item.name, 'directory': directory,
                                           'bytes': 0 if directory else info.st_size,
                                           'modified': info.st_mtime}
        except FileNotFoundError:
            if path:
                raise
    ordered = sorted(rows.values(), key=lambda item: (not item['directory'], item['name'].casefold(), item['name']))
    end = offset + PAGE_SIZE
    return {'entries': ordered[offset:end], 'next_offset': end if end < len(ordered) else None,
            'total_entries': len(ordered)}


@contextmanager
def _file(executor, session, area, path):
    if area == 'work':
        data = executor._files(session).get(path)
        if data is None:
            raise FileNotFoundError(path)
        raw = data.encode('utf8')
        with io.BytesIO(raw) as source:
            yield source, len(raw)
        return
    directory, _, name = path.rpartition('/')
    with _directory(executor, session, directory) as fd:
        file_fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd)
        with os.fdopen(file_fd, 'rb') as source:
            before = os.fstat(source.fileno())
            if not stat.S_ISREG(before.st_mode) or before.st_size > MAX_FILE_SIZE:
                raise ValueError('Only regular workspace files up to 4 GiB are supported')
            yield source, before.st_size
            after = os.fstat(source.fileno())
            if (before.st_ctime_ns, before.st_size) != (after.st_ctime_ns, after.st_size):
                raise OSError('Workspace file changed during the read')


def stream_workspace_file(executor, session, area, path, maximum, output):
    _validate_scope(executor, session, area)
    workspace_path(path)
    if type(maximum) is not int or not 1 <= maximum <= MAX_FILE_SIZE:
        raise ValueError('Invalid file read size')
    with _file(executor, session, area, path) as (source, size):
        remaining = min(size, maximum)
        header = {'ok': True, 'size': size, 'bytes': remaining}
        output.write(json.dumps(header).encode('ascii') + b'\n')
        while remaining:
            chunk = source.read(min(remaining, 256 * 1024))
            if not chunk:
                raise OSError('Workspace file ended early')
            output.write(chunk)
            remaining -= len(chunk)
        output.flush()


def validate_import(request):
    """The transport chooses bytes; destination is always derived by the host."""
    if not isinstance(request, dict) or set(request) != {'op', 'session_id', 'request_id', 'name', 'size', 'sha256'}:
        raise ValueError('Invalid asset import fields')
    if request['op'] != 'vm_file_import':
        raise ValueError('Invalid import operation')
    for key in ('session_id', 'request_id'):
        if not isinstance(request[key], str) or str(uuid.UUID(request[key])) != request[key]:
            raise ValueError('Import needs canonical session and request UUIDs')
    name = workspace_path(request['name'])
    if '/' in name or ':' in name or name.startswith('.') or len(name.encode('utf8')) > 240:
        raise ValueError('Import requires one safe filename, without directories')
    if type(request['size']) is not int or not 0 <= request['size'] <= MAX_FILE_SIZE:
        raise ValueError('Asset exceeds the private volume file limit')
    if not isinstance(request['sha256'], str) or re.fullmatch('[0-9a-f]{64}', request['sha256']) is None:
        raise ValueError('Import needs its verified source SHA256')
    return f"imports/{request['sha256']}/{name}"


def stream_workspace_import(executor, request, source, output, *, check):
    """Atomically receive one verified asset, never extract or execute its contents."""
    try:
        from .mini_task_executor import digest
    except ImportError:
        from mini_task_executor import digest
    path = validate_import(request)
    session, request_id = request['session_id'], request['request_id']
    request_digest = digest(request)
    check()
    if not executor.enabled or not executor._available():
        raise PermissionError('The verified workspace executor is unavailable')
    with closing(executor._db()) as db:
        db.execute('BEGIN IMMEDIATE')
        existing = db.execute('SELECT digest FROM requests WHERE id=?', (request_id,)).fetchone()
        if existing:
            if existing['digest'] != request_digest:
                raise ValueError('Import UUID belongs to different source metadata')
            return dict(executor.receipt(session, request_id), replayed=True)
        if db.execute("SELECT 1 FROM requests WHERE session=? AND state='running'", (session,)).fetchone():
            raise RuntimeError('Workspace already has an unfinished operation')
        directory = executor._data_directory(session)
        if directory is None:
            raise RuntimeError('The persistent /data volume is unavailable')
        db.execute('INSERT OR IGNORE INTO sessions VALUES(?)', (session,))
        db.execute("INSERT INTO requests(id,session,actor,digest,state,created) VALUES(?,?,?,?,?,?)",
                   (request_id, session, 'harley-pc', request_digest, 'running', time.time()))
        db.commit()
    result = {'ok': False, 'operation': 'import_asset', 'session_id': session,
              'request_id': request_id, 'actor': 'harley-pc', 'status': 'complete',
              'path': path, 'area': '/data', 'bytes': request['size'], 'sha256': request['sha256'],
              'data_before': executor._data_revision(directory), 'correctness_verified': False,
              'artifact_origin': 'verified_source_bytes_import', 'extracted': False, 'executed': False,
              'bytes_written': 0}
    def active():
        check()
        with closing(executor._db()) as db:
            cancelled = db.execute('SELECT cancelled FROM requests WHERE id=?', (request_id,)).fetchone()[0]
        if cancelled:
            raise InterruptedError('Asset import cancelled')
    try:
        with _directory(executor, session, '') as root_fd, ExitStack() as stack:
            parent_fd = root_fd
            for folder in ('imports', request['sha256']):
                try:
                    os.mkdir(folder, 0o700, dir_fd=parent_fd)
                except FileExistsError:
                    pass
                parent_fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent_fd)
                stack.callback(os.close, parent_fd)
            # Reusing a path requires hashing its actual current contents.
            cached = False
            try:
                descriptor = os.open(request['name'], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent_fd)
            except FileNotFoundError:
                descriptor = None
            if descriptor is not None:
                with os.fdopen(descriptor, 'rb') as previous:
                    info = os.fstat(previous.fileno())
                    if not stat.S_ISREG(info.st_mode):
                        raise ValueError('Import cache destination is not a regular file')
                    if info.st_size == request['size']:
                        hasher = hashlib.sha256()
                        while chunk := previous.read(1024 * 1024):
                            active()
                            hasher.update(chunk)
                        cached = hasher.hexdigest() == request['sha256']
            if not cached:
                usage = os.fstatvfs(parent_fd)
                if request['size'] > usage.f_bavail * usage.f_frsize:
                    raise OSError('Private VM data volume lacks space for the complete asset')
                temporary = '.import-' + request_id
                descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                                     0o600, dir_fd=parent_fd)
                try:
                    output.write(b'{"ok":true,"ready":true}\n');output.flush()
                    hasher, remaining = hashlib.sha256(), request['size']
                    with os.fdopen(descriptor, 'wb') as target:
                        while remaining:
                            active()
                            chunk = source.read(min(remaining, 256 * 1024))
                            if not chunk:
                                raise OSError('Asset import stream ended before its declared size')
                            target.write(chunk)
                            hasher.update(chunk)
                            remaining -= len(chunk)
                        # EOF is part of the framing: no trailing hidden payload.
                        if source.read(1) or hasher.hexdigest() != request['sha256']:
                            raise ValueError('Asset import bytes do not match the declared hash and size')
                        active()
                        target.flush();os.fsync(target.fileno())
                    os.replace(temporary, request['name'], src_dir_fd=parent_fd, dst_dir_fd=parent_fd)
                    os.fsync(parent_fd)
                    result['bytes_written'] = request['size']
                finally:
                    try:
                        os.unlink(temporary, dir_fd=parent_fd)
                    except FileNotFoundError:
                        pass
            active()
            result.update(ok=True, cached=cached)
    except Exception as exc:
        result.update(error_type=type(exc).__name__, error=str(exc)[:1000])
    result['data_after'] = executor._data_revision(directory)
    with closing(executor._db()) as db:
        db.execute("UPDATE requests SET state='complete',result=? WHERE id=?", (json.dumps(result), request_id))
        db.commit()
    return result
