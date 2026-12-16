"""Fixed operator transfer helper; never installed as an agent tool.

Only explicitly selected /work source and /data files from one session are read.
Import stages a new isolated /data tree. Explicit dependency restoration can
publish absent /data files; source-bundle writes use the ordinary host client.
"""
from contextlib import contextmanager
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import tarfile
import uuid

MAX_MANIFEST = 64 * 1024**2
MAX_FILES = 200_000
MAX_BYTES = 1024**4


def relative(name):
    if (not isinstance(name, str) or not name or any(c in name for c in '\\:<>"|?*')
            or any(ord(c) < 32 for c in name)):
        raise ValueError('Use portable relative paths.')
    path = PurePosixPath(name)
    if path.is_absolute() or path.as_posix() != name or any(p in ('', '.', '..') or p.endswith((' ', '.')) for p in path.parts):
        raise ValueError('Path traversal or ambiguous name rejected.')
    reserved = {'CON', 'PRN', 'AUX', 'NUL', *(f'COM{i}' for i in range(1, 10)), *(f'LPT{i}' for i in range(1, 10))}
    if any(p.split('.')[0].upper() in reserved for p in path.parts):
        raise ValueError('Reserved filename rejected.')
    return path


def selection(value):
    if not isinstance(value, str) or not value.startswith(('/work', '/data')):
        raise ValueError('Select an explicit /work or /data path.')
    parts = value.split('/', 2)
    if len(parts) < 2 or parts[1] not in ('work', 'data'):
        raise ValueError('Select an explicit /work or /data path.')
    child = parts[2] if len(parts) == 3 else ''
    if child:
        relative(child)
    return parts[1], child


@contextmanager
def directory(path):
    """Hold every resolved directory by fd; concurrent symlinks cannot escape."""
    path = Path(path).absolute()
    fd = os.open(path.anchor, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        for part in path.parts[1:]:
            child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
            os.close(fd)
            fd = child
        yield fd
    finally:
        os.close(fd)


@contextmanager
def source(root, name):
    parts = relative(name).parts
    with directory(root) as base:
        parent = os.dup(base)
        try:
            for part in parts[:-1]:
                child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
                os.close(parent)
                parent = child
            fd = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW, dir_fd=parent)
            with os.fdopen(fd, 'rb') as stream:
                info = os.fstat(stream.fileno())
                if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                    raise ValueError('Linked or special project file rejected.')
                yield stream
        finally:
            os.close(parent)


def stamp(info):
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def digest_stream(stream):
    before = os.fstat(stream.fileno())
    digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    if stamp(before) != stamp(os.fstat(stream.fileno())):
        raise ValueError('A selected file changed during inspection. Refresh the inventory.')
    return before.st_size, digest, before.st_mode & 0o777


def work_files(state, session):
    name = 'workspaces/' + session + '.json'
    try:
        with source(state, name) as stream:
            before = os.fstat(stream.fileno())
            raw = stream.read(MAX_MANIFEST + 1)
            if len(raw) > MAX_MANIFEST or stamp(before) != stamp(os.fstat(stream.fileno())):
                raise ValueError('Source bundle changed or exceeds the transfer metadata budget.')
    except FileNotFoundError:
        return {}
    files = json.loads(raw)
    if not isinstance(files, dict) or any(not isinstance(v, str) for v in files.values()):
        raise ValueError('Malformed saved source bundle.')
    for name in files:
        relative(name)
    return files


def data_names(root, selected):
    """Walk selected entries only; unsupported files fail rather than disappear."""
    with directory(root) as root_fd:
        def visit(fd, name, prefix):
            info = os.stat(name, dir_fd=fd, follow_symlinks=False)
            path = prefix + name
            relative(path)
            if stat.S_ISREG(info.st_mode) and info.st_nlink == 1:
                yield path
            elif stat.S_ISDIR(info.st_mode):
                child = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
                try:
                    for entry in sorted(os.listdir(child)):
                        yield from visit(child, entry, path + '/')
                finally:
                    os.close(child)
            else:
                raise ValueError('Linked or special file in selected project path: ' + path)
        if not selected:
            for entry in sorted(os.listdir(root_fd)):
                yield from visit(root_fd, entry, '')
            return
        parts = relative(selected).parts
        parent = os.dup(root_fd)
        try:
            for part in parts[:-1]:
                child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
                os.close(parent)
                parent = child
            yield from visit(parent, parts[-1], '/'.join(parts[:-1]) + ('/' if len(parts) > 1 else ''))
        finally:
            os.close(parent)


def inventory(state, data, session, paths):
    if not isinstance(paths, list) or not paths:
        raise ValueError('Select project files or folders first.')
    files, rows = None, {}
    data = Path(data) / 'sessions' / session
    for path in paths:
        area, selected = selection(path)
        if area == 'work':
            if files is None:
                files = work_files(state, session)
            names = [n for n in files if not selected or n == selected or n.startswith(selected + '/')]
            if selected and not names:
                raise FileNotFoundError(path)
            values = ((name, len(files[name].encode('utf-8')), hashlib.sha256(files[name].encode('utf-8')).hexdigest(), 0o600) for name in names)
        else:
            def values_from_data():
                for name in data_names(data, selected):
                    with source(data, name) as stream:
                        size, digest, mode = digest_stream(stream)
                    yield name, size, digest, mode
            values = values_from_data()
        for name, size, digest, mode in values:
            relative_name = area + '/' + name
            rows[relative_name] = {'relative': relative_name, 'path': '/' + relative_name,
                'bytes': size, 'sha256': digest, 'mode': mode, 'session_id': session}
            if len(rows) > MAX_FILES:
                raise ValueError('Selected project has too many files for one package.')
    result = sorted(rows.values(), key=lambda row: row['relative'])
    if len({r['relative'].casefold() for r in result}) != len(result):
        raise ValueError('Selected files contain a case-insensitive name collision.')
    if sum(r['bytes'] for r in result) > MAX_BYTES:
        raise ValueError('Selected project exceeds the transfer size budget.')
    return result


def validate_rows(rows, session=None, *, any_paths=False):
    if not isinstance(rows, list) or len(rows) > MAX_FILES:
        raise ValueError('Invalid project transfer inventory.')
    seen, total = set(), 0
    for row in rows:
        name = row.get('relative') if isinstance(row, dict) else None
        parts = relative(name).parts
        if (not any_paths and (len(parts) < 2 or parts[0] not in ('work', 'data'))) or name.casefold() in seen:
            raise ValueError('Ambiguous project transfer path.')
        seen.add(name.casefold())
        if type(row.get('bytes')) is not int or row['bytes'] < 0:
            raise ValueError('Invalid file size.')
        if 'mode' in row and (type(row['mode']) is not int or not 0 <= row['mode'] <= 0o777):
            raise ValueError('Invalid portable file mode.')
        digest = row.get('sha256')
        if not isinstance(digest, str) or len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest):
            raise ValueError('Invalid file hash.')
        if session is not None and row.get('session_id') != session:
            raise ValueError('Workspace session changed since the file selection.')
        total += row['bytes']
    if total > MAX_BYTES:
        raise ValueError('Project transfer exceeds its size budget.')
    return rows


def stream_files(state, data, session, rows, output):
    rows = validate_rows(rows, session)
    work = work_files(state, session) if any(r['relative'].startswith('work/') for r in rows) else {}
    output.write(json.dumps({'ok': True, 'files': rows}).encode('utf8') + b'\n')
    output.flush()
    with tarfile.open(fileobj=output, mode='w|') as archive:
        for row in rows:
            area, name = row['relative'].split('/', 1)
            item = tarfile.TarInfo(row['relative'])
            item.size, item.mode = row['bytes'], row.get('mode', 0o600)
            if area == 'work':
                content = work[name].encode('utf8')
                if len(content) != row['bytes'] or hashlib.sha256(content).hexdigest() != row['sha256']:
                    raise ValueError('Selected source changed; refresh before export.')
                archive.addfile(item, io.BytesIO(content))
            else:
                with source(Path(data)/'sessions'/session, name) as stream:
                    size, digest, _ = digest_stream(stream)
                    if (size, digest) != (row['bytes'], row['sha256']):
                        raise ValueError('Selected data changed; refresh before export.')
                    before = os.fstat(stream.fileno())
                    stream.seek(0)
                    archive.addfile(item, stream)
                    if stamp(before) != stamp(os.fstat(stream.fileno())):
                        raise ValueError('Selected data changed during export.')


def install(data, session, rows, stream, *, identifier=None, owner=None):
    """New namespace only. A partial import remains marked, never executable."""
    rows = validate_rows(rows, any_paths=True)
    identifier = identifier or str(uuid.uuid4())
    if str(uuid.UUID(identifier)) != identifier:
        raise ValueError('Invalid example import identity.')
    session_root = Path(data)/'sessions'/session
    if shutil.disk_usage(session_root).free < sum(row['bytes'] for row in rows) + 16 * 1024**2:
        raise OSError('Not enough workspace space for the complete project import.')
    expected, seen = {r['relative']:r for r in rows}, set()
    with directory(session_root) as session_fd:
        try:
            os.mkdir('project-examples', mode=0o700, dir_fd=session_fd)
        except FileExistsError:
            pass
        parent = os.open('project-examples', os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=session_fd)
        target = None
        marker = '.' + identifier + '.import-incomplete'
        try:
            os.mkdir(identifier, mode=0o700, dir_fd=parent)
            target = os.open(identifier, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
            marker_fd = os.open(marker, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=parent)
            os.close(marker_fd)
            with tarfile.open(fileobj=stream, mode='r|') as archive:
                for item in archive:
                    parts = relative(item.name).parts
                    row = expected.get(item.name)
                    if row is None or item.name in seen or not item.isfile() or item.size != row['bytes']:
                        raise ValueError('Unexpected or linked file in project transfer.')
                    current = os.dup(target)
                    try:
                        for part in parts[:-1]:
                            try:
                                os.mkdir(part, mode=0o700, dir_fd=current)
                            except FileExistsError:
                                pass
                            child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=current)
                            if owner is not None:
                                # Keep the root-only top directory until verification.
                                os.fchown(child, *owner)
                            os.close(current)
                            current = child
                        fd = os.open(parts[-1], os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=current)
                        digest, count = hashlib.sha256(), 0
                        with archive.extractfile(item) as src, os.fdopen(fd, 'wb') as out:
                            while chunk := src.read(1024**2):
                                count += len(chunk)
                                if count > row['bytes']:
                                    raise ValueError('Imported project file exceeds its declared size.')
                                out.write(chunk)
                                digest.update(chunk)
                            if count != row['bytes'] or digest.hexdigest() != row['sha256']:
                                raise ValueError('Imported project checksum mismatch.')
                            os.fchmod(out.fileno(), 0o700 if row.get('mode', 0) & 0o111 else 0o600)
                            if owner is not None:
                                os.fchown(out.fileno(), *owner)
                        seen.add(item.name)
                    finally:
                        os.close(current)
            if seen != set(expected):
                raise ValueError('Project transfer ended before all files arrived.')
            for directory_fd, base_fd, name in ((parent, session_fd, 'project-examples'), (target, parent, identifier)):
                actual, named = os.fstat(directory_fd), os.stat(name, dir_fd=base_fd, follow_symlinks=False)
                if (actual.st_dev, actual.st_ino) != (named.st_dev, named.st_ino):
                    raise ValueError('Import destination changed during transfer.')
            os.unlink(marker, dir_fd=parent)
            if owner is not None:
                os.fchown(target, *owner)
                os.fchown(parent, *owner)
        finally:
            if target is not None:
                os.close(target)
            os.close(parent)
    return {'ok': True, 'files': len(rows), 'bytes': sum(r['bytes'] for r in rows),
        'root': '/data/project-examples/' + identifier, 'executed': False,
        'paths': {r['path'] if 'path' in r else '/' + r['relative']:
            '/data/project-examples/' + identifier + '/' + r['relative'] for r in rows}}


def target_status(state, data, session, rows):
    """Inspect exact original names; never replace a different recipient file."""
    rows = validate_rows(rows)
    work = work_files(state, session) if any(r['relative'].startswith('work/') for r in rows) else {}
    result = []
    for row in rows:
        area, name = row['relative'].split('/', 1)
        if area == 'work':
            content = work.get(name)
            observed = None if content is None else (len(content.encode('utf8')), hashlib.sha256(content.encode('utf8')).hexdigest())
        else:
            try:
                with source(Path(data)/'sessions'/session, name) as stream:
                    size, digest, _ = digest_stream(stream)
                    observed = size, digest
            except FileNotFoundError:
                observed = None
        state_name = 'new' if observed is None else 'identical' if observed == (row['bytes'], row['sha256']) else 'conflict'
        result.append({'relative': row['relative'], 'status': state_name})
    return {'ok': True, 'targets': result, 'executed': False}


def restore_data(data, session, rows, imported_root, *, owner=None):
    """Publish verified staged bytes at original names without overwriting."""
    rows = validate_rows(rows)
    if any(not row['relative'].startswith('data/') for row in rows):
        raise ValueError('Data restoration only accepts /data files.')
    area, staged = selection(imported_root)
    if area != 'data' or not staged.startswith('project-examples/') or len(staged.split('/')) != 2:
        raise ValueError('Use the isolated imported project folder.')
    if str(uuid.UUID(staged.split('/')[1])) != staged.split('/')[1]:
        raise ValueError('Invalid imported project identity.')
    root = Path(data)/'sessions'/session
    restored = []
    for row in rows:
        name = row['relative'].removeprefix('data/')
        parts = relative(name).parts
        staged_name = staged + '/vm/' + row['relative']
        with source(root, staged_name) as src, directory(root) as root_fd:
            if digest_stream(src)[:2] != (row['bytes'], row['sha256']):
                raise ValueError('Staged resource changed before restoration.')
            src.seek(0)
            current, chain = os.dup(root_fd), []
            temporary = '.pandora-import-' + uuid.uuid4().hex
            created_temp = False
            try:
                for part in parts[:-1]:
                    created = False
                    try:
                        os.mkdir(part, mode=0o700, dir_fd=current)
                        created = True
                    except FileExistsError:
                        pass
                    child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=current)
                    if created and owner is not None:
                        os.fchown(child, *owner)
                    chain.append((current, part, child))
                    current = child
                # Existing identical bytes are safe to share; never update them.
                try:
                    fd = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW, dir_fd=current)
                except FileNotFoundError:
                    fd = None
                if fd is not None:
                    with os.fdopen(fd, 'rb') as existing:
                        if (not stat.S_ISREG(os.fstat(existing.fileno()).st_mode)
                                or digest_stream(existing)[:2] != (row['bytes'], row['sha256'])):
                            raise FileExistsError('A different workspace resource exists at /data/' + name)
                    restored.append({'path': '/data/' + name, 'status': 'identical'})
                    continue
                fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=current)
                created_temp = True
                with os.fdopen(fd, 'wb') as out:
                    digest, count = hashlib.sha256(), 0
                    while chunk := src.read(1024**2):
                        count += len(chunk)
                        if count > row['bytes']:
                            raise ValueError('Resource changed during restoration.')
                        out.write(chunk); digest.update(chunk)
                    if (count, digest.hexdigest()) != (row['bytes'], row['sha256']):
                        raise ValueError('Resource checksum changed during restoration.')
                    out.flush(); os.fsync(out.fileno())
                    os.fchmod(out.fileno(), 0o700 if row.get('mode', 0) & 0o111 else 0o600)
                    if owner is not None: os.fchown(out.fileno(), *owner)
                for parent_fd, child_name, child_fd in chain:
                    actual, named = os.fstat(child_fd), os.stat(child_name, dir_fd=parent_fd, follow_symlinks=False)
                    if (actual.st_dev, actual.st_ino) != (named.st_dev, named.st_ino):
                        raise ValueError('Workspace resource directory changed during restoration.')
                # link() is atomic and fails if ANY destination already exists.
                os.link(temporary, parts[-1], src_dir_fd=current, dst_dir_fd=current, follow_symlinks=False)
                restored.append({'path': '/data/' + name, 'status': 'created'})
            finally:
                if created_temp:
                    os.unlink(temporary, dir_fd=current)
                os.close(current)
                for parent_fd, _, _ in reversed(chain): os.close(parent_fd)
    return {'ok': True, 'files': len(restored), 'restored': restored, 'executed': False}


def main(request=None):
    import pwd
    import sys
    if request is None:
        request = json.loads(sys.stdin.buffer.readline(MAX_MANIFEST + 1))
    session = request['session_id']
    if not isinstance(session, str) or str(uuid.UUID(session)) != session:
        raise ValueError('Invalid workspace session.')
    marker = Path('/var/lib/pandora-install/instance')
    if marker.is_symlink() or marker.read_text().strip() != request['instance_id']:
        raise ValueError('Project transfer requires the configured owned workspace.')
    state, data = Path('/var/lib/mini-harley/tasks'), Path('/srv/mini-harley-data')
    if not os.path.ismount(data):
        raise RuntimeError('Open the local workspace before transferring project files.')
    mode = request['mode']
    if mode == 'inventory':
        print(json.dumps({'ok': True, 'files': inventory(state,data,session,request['paths'])}))
    elif mode == 'export':
        stream_files(state,data,session,request['files'],sys.stdout.buffer)
    elif mode == 'import':
        user = pwd.getpwnam('miniharley')
        print(json.dumps(install(data,session,request['files'],sys.stdin.buffer,
            identifier=request['identifier'],owner=(user.pw_uid,user.pw_gid))))
    elif mode == 'targets':
        print(json.dumps(target_status(state,data,session,request['files'])))
    elif mode == 'restore_data':
        user = pwd.getpwnam('miniharley')
        print(json.dumps(restore_data(data,session,request['files'],request['imported_root'],
            owner=(user.pw_uid,user.pw_gid))))
    else:
        raise ValueError('Unknown project transfer operation.')
