"""Fixed operator-only cleanup for the local Pandora VM; standard library only.

Never imported by the agent tool registry. The Windows operator adapter supplies
this exact source to a fixed Python entry point, not model-authored source.
"""
import ast
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import sqlite3
import stat
import uuid


PROTECTED = {'imports', 'references', 'reference', 'reference_images', 'avatar', 'avatars', 'rig', 'rigs',
             'models', 'checkpoints', 'runtime', 'runtimes', 'venv', '.venv', 'bin', 'site-packages', '.git'}
TOOL_ROOTS = {'tools', 'skills', 'lib', 'libraries', 'modules', 'helpers'}


def relative(value):
    if not isinstance(value, str) or not value or '\\' in value or ':' in value or '\x00' in value:
        raise ValueError('Cleanup paths must be relative POSIX paths.')
    if any(part in {'', '.', '..'} for part in value.split('/')) or any(ord(c) < 32 for c in value):
        raise ValueError('Cleanup paths must not traverse the workspace.')
    return value


def _regular(info):
    return stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and not getattr(info, 'st_file_attributes', 0) & 1024


def _root(path):
    path = Path(path).absolute()
    for candidate in [*reversed(path.parents), path]:
        info = candidate.lstat()
        if not stat.S_ISDIR(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 1024:
            raise ValueError('Cleanup directories cannot be symlinks, junctions or non-directories.')
    return path


def _open_directory(path):
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    parts = Path(path).absolute().parts
    fd = os.open(parts[0], flags)
    try:
        for part in parts[1:]:
            next_fd = os.open(part, flags, dir_fd=fd)
            os.close(fd); fd = next_fd
        return fd
    except BaseException:
        os.close(fd)
        raise


def _stamp(info):
    return [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns]


def _json_file(path):
    _root(path.parent)
    info = path.lstat()
    if not _regular(info):
        raise ValueError('Workspace metadata must be a regular, unlinked file.')
    raw = path.read_bytes()
    after = path.lstat()
    if _stamp(info) != _stamp(after):
        raise ValueError('Workspace changed during cleanup preview.')
    data = json.loads(raw)
    if not isinstance(data, dict) or any(not isinstance(k, str) or not isinstance(v, str) for k, v in data.items()):
        raise ValueError('Unrecognized workspace source bundle; nothing was removed.')
    for name in data:
        relative(name)
    return data, {'stamp': _stamp(info), 'sha256': hashlib.sha256(raw).hexdigest()}


def _db(state):
    path = state / 'receipts.sqlite'
    if not _regular(path.lstat()):
        raise ValueError('Workspace receipt database cannot be linked.')
    return sqlite3.connect(path.as_uri() + '?mode=ro', uri=True, timeout=5)


def _owned(db, session):
    work, data = set(), set()
    for (raw,) in db.execute('SELECT result FROM requests WHERE session=? AND result IS NOT NULL', (session,)):
        try:
            row = json.loads(raw)
            before, after = row.get('before_manifest') or {}, row.get('after_manifest') or {}
            if isinstance(before, dict) and isinstance(after, dict):
                work.update(path for path, digest in after.items() if before.get(path) != digest)
            for key in ('artifact_observations', 'outputs'):
                for item in row.get(key) or []:
                    if isinstance(item, dict) and isinstance(item.get('path'), str) and item.get('sha256'):
                        data.add(item['path'].removeprefix('/data/'))
        except (ValueError, TypeError, AttributeError):
            continue
    return work, data


def _protected(path, keep_tools, explicit):
    parts = PurePosixPath(path).parts
    return (any(part.lower() in PROTECTED or part.startswith('.') for part in parts)
            or keep_tools and any(part.lower() in TOOL_ROOTS for part in parts)
            or any(path == name or path.startswith(name + '/') for name in explicit))


def _dependencies(files, preserved):
    """Keep static local Python dependencies of retained modules; never import them."""
    pending, seen = list(preserved), set(preserved)
    while pending:
        path = pending.pop()
        if path not in files or not path.endswith('.py'):
            continue
        try:
            tree = ast.parse(files[path])
        except SyntaxError:
            continue
        parent = str(PurePosixPath(path).parent)
        for node in ast.walk(tree):
            names = ([a.name for a in node.names] if isinstance(node, ast.Import) else
                     [node.module or '', *[a.name for a in node.names]] if isinstance(node, ast.ImportFrom) else [])
            for name in names:
                module = name.replace('.', '/')
                for candidate in (module + '.py', module + '/__init__.py',
                                  (parent + '/' if parent != '.' else '') + module + '.py'):
                    if candidate in files and candidate not in seen:
                        seen.add(candidate); pending.append(candidate)
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                candidate = node.value.removeprefix('/work/')
                if candidate in files and candidate not in seen:
                    seen.add(candidate); pending.append(candidate)
    return seen


def _inventory(root):
    if not root.exists():
        return [], []
    _root(root)
    rows, skipped = [], []
    if os.name == 'posix':
        flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        first = _open_directory(root)
        root_device = os.fstat(first).st_dev
        pending = [(first, '')]
        try:
            while pending:
                descriptor, prefix = pending.pop()
                try:
                    with os.scandir(descriptor) as entries:
                        for entry in entries:
                            name = prefix + entry.name
                            try:
                                relative(name)
                                info = os.stat(entry.name, dir_fd=descriptor, follow_symlinks=False)
                                if stat.S_ISDIR(info.st_mode) and info.st_dev == root_device:
                                    pending.append((os.open(entry.name, flags, dir_fd=descriptor), name + '/'))
                                elif _regular(info) and info.st_dev == root_device:
                                    rows.append({'path': name, 'bytes': info.st_size, 'stamp': _stamp(info)})
                                else:
                                    skipped.append({'path': name, 'reason': 'Linked, mounted or special file preserved'})
                            except (OSError, ValueError) as exc:
                                skipped.append({'path': name, 'reason': str(exc)[:160]})
                finally:
                    os.close(descriptor)
        finally:
            for descriptor, _ in pending: os.close(descriptor)
        return rows, skipped
    pending = [(root, '')]
    while pending:
        directory, prefix = pending.pop()
        _root(directory)
        with os.scandir(directory) as entries:
            for entry in entries:
                name = prefix + entry.name
                try:
                    relative(name)
                    # Windows scandir metadata omits inode/link-count fields;
                    # full lstat is needed for identity and hard-link rejection.
                    info = Path(entry.path).lstat()
                    if stat.S_ISDIR(info.st_mode) and not getattr(info, 'st_file_attributes', 0) & 1024:
                        pending.append((Path(entry.path), name + '/'))
                    elif _regular(info):
                        rows.append({'path': name, 'bytes': info.st_size, 'stamp': _stamp(info)})
                    else:
                        skipped.append({'path': name, 'reason': 'Linked or special file preserved'})
                except (OSError, ValueError) as exc:
                    skipped.append({'path': name, 'reason': str(exc)[:160]})
    return rows, skipped


def _require_data_volume(data_mount):
    if not os.path.ismount(data_mount):
        raise RuntimeError('Workspace data volume is not mounted. No cleanup can continue; retry after the volume is available.')


def plan_cleanup(state_root, data_mount, *, project_roots=(), keep_tools=True, preserve_work=(), preserve_data=(),
                 preserve_unknown_tool_dependencies=False, require_mount=False):
    if require_mount:
        _require_data_volume(data_mount)
    if type(keep_tools) is not bool or type(preserve_unknown_tool_dependencies) is not bool:
        raise ValueError('Cleanup options must be booleans.')
    state, data = _root(state_root), _root(data_mount)
    projects = sorted({relative(name) for name in project_roots})
    preserve_work = {relative(name) for name in preserve_work}
    preserve_data = {relative(name) for name in preserve_data}
    targets, retained, skipped = [], [], []
    with _db(state) as db:
        sessions = [row[0] for row in db.execute('SELECT id FROM sessions ORDER BY id')]
        running = db.execute("SELECT COUNT(*) FROM requests WHERE state='running'").fetchone()[0]
        for session in sessions:
            if str(uuid.UUID(session)) != session:
                raise ValueError('Unrecognized workspace session identifier.')
            owned_work, owned_data = _owned(db, session)
            bundle = state / 'workspaces' / (session + '.json')
            files, source_meta = _json_file(bundle) if bundle.exists() else ({}, None)
            protected = _dependencies(files, {p for p in files if _protected(p, keep_tools, preserve_work)})
            def belongs(name, owned):
                return name in owned or any(name == p or name.startswith(p + '/') for p in projects)
            remove = []
            for name, text in files.items():
                if (name in protected or keep_tools and preserve_unknown_tool_dependencies
                        or not belongs(name, owned_work)):
                    retained.append({'session': session, 'area': 'work', 'path': name,
                        'reason': 'Protected tool/source/reference or unknown ownership/dependency'})
                else:
                    remove.append(name)
            if remove:
                targets.append({'session': session, 'area': 'work', 'path': 'workspaces/' + session + '.json',
                    'remove': sorted(remove), 'bytes': sum(len(files[name].encode('utf8')) for name in remove), **source_meta})
            # Source rollback copies can otherwise resurrect deliberately wiped
            # project files. Filter them while retaining framework/tool content.
            recovery = state / 'source-recovery' / session
            if recovery.exists():
                _root(recovery)
                for name in ('baseline.json', 'previous.json'):
                    path = recovery / name
                    if not path.exists(): continue
                    saved, metadata = _json_file(path)
                    protected_saved = _dependencies(saved, {p for p in saved if _protected(p, keep_tools, preserve_work)})
                    removed = [p for p in saved if belongs(p, owned_work) and p not in protected_saved
                               and not (keep_tools and preserve_unknown_tool_dependencies)]
                    if removed:
                        targets.append({'session': session, 'area': 'source_recovery',
                            'path': f'source-recovery/{session}/{name}', 'remove': sorted(removed),
                            'bytes': sum(len(saved[p].encode('utf8')) for p in removed), **metadata})
            session_data = data / 'sessions' / session
            entries, rejected = _inventory(session_data)
            skipped.extend(dict(row, session=session, area='data') for row in rejected)
            for row in entries:
                name = row['path']
                if (_protected(name, keep_tools, preserve_data) or keep_tools and preserve_unknown_tool_dependencies
                        or not belongs(name, owned_data)):
                    retained.append({'session': session, 'area': 'data', 'path': name,
                                     'reason': 'Protected asset/tool or unknown ownership/dependency'})
                else:
                    targets.append(dict(row, session=session, area='data'))
    # Explicit registration is required. No sweep of arbitrary volume roots,
    # other session directories, installs, models, receipts or runtime caches.
    plan = {'version': 1, 'keep_tools': keep_tools, 'project_roots': projects,
            'targets': sorted(targets, key=lambda r: (r['session'], r['area'], r['path'])),
            'retained': sorted(retained, key=lambda r: (r['session'], r['area'], r['path'])),
            'skipped': sorted(skipped, key=lambda r: (r['session'], r['area'], r['path'])), 'running_requests': running,
            'file_count': sum(len(r.get('remove', [])) or 1 for r in targets),
            'bytes': sum(r['bytes'] for r in targets)}
    identity = {key: value for key, value in plan.items() if key != 'running_requests'}
    plan['plan_id'] = hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    return plan


@contextmanager
def _parent(root, name):
    """Descriptor-relative no-follow traversal on the actual Linux VM."""
    relative(name)
    root = _root(root)
    parts = name.split('/')
    if os.name == 'posix':
        descriptors = [_open_directory(root)]
        try:
            for part in parts[:-1]:
                descriptors.append(os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                                           dir_fd=descriptors[-1]))
            yield descriptors[-1], parts[-1], root / name
        finally:
            for fd in reversed(descriptors): os.close(fd)
    else:  # Isolated Windows fixtures; production entry rejects non-Linux.
        _root(root.joinpath(*parts[:-1]))
        yield None, parts[-1], root / name


def _remove(root, target):
    with _parent(root, target['path']) as (fd, name, path):
        info = os.stat(name, dir_fd=fd, follow_symlinks=False) if fd is not None else path.lstat()
        if not _regular(info) or _stamp(info) != target['stamp']:
            raise ValueError('Cleanup target changed; remaining files were left intact.')
        if fd is not None: os.unlink(name, dir_fd=fd)
        else: path.unlink()


def _filter_bundle(state, target):
    with _parent(state, target['path']) as (fd, name, path):
        current, metadata = _json_file(path)
        if metadata['stamp'] != target['stamp'] or metadata['sha256'] != target['sha256']:
            raise ValueError('Workspace source changed; cleanup was stopped.')
        after = {key: text for key, text in current.items() if key not in target['remove']}
        raw = json.dumps(after, ensure_ascii=False, separators=(',', ':')).encode('utf8')
        temp = name + '.cleanup-' + uuid.uuid4().hex + '.tmp'
        info = path.lstat()
        if fd is not None:
            opened = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=fd)
            try:
                os.fchown(opened, info.st_uid, info.st_gid)
                with os.fdopen(opened, 'wb') as stream:
                    stream.write(raw); stream.flush(); os.fsync(stream.fileno())
                os.replace(temp, name, src_dir_fd=fd, dst_dir_fd=fd)
            finally:
                try: os.unlink(temp, dir_fd=fd)
                except FileNotFoundError: pass
        else:
            temporary = path.with_name(temp)
            try:
                temporary.write_bytes(raw); os.replace(temporary, path)
            finally:
                temporary.unlink(missing_ok=True)


def execute_cleanup(state_root, data_mount, *, confirmation, source, workers_stopped, expected_plan_id,
                    **options):
    if confirmation != 'CONFIRM WIPE' or source != 'user' or workers_stopped is not True:
        raise PermissionError('Workspace cleanup requires the operator confirmation and stopped workers.')
    if not isinstance(expected_plan_id, str) or len(expected_plan_id) != 64:
        raise ValueError('Preview the workspace cleanup before confirming it.')
    plan = plan_cleanup(state_root, data_mount, **options)
    if plan['running_requests']:
        raise RuntimeError('A VM request is still running; no workspace file was removed.')
    if plan['plan_id'] != expected_plan_id:
        raise ValueError('Workspace cleanup preview changed; review the new plan before deleting.')
    removed = []
    for target in plan['targets']:
        try:
            if options.get('require_mount'):
                _require_data_volume(data_mount)
            if target['area'] == 'data':
                _remove(Path(data_mount) / 'sessions' / target['session'], target)
            else:
                _filter_bundle(Path(state_root), target)
            removed.append({k: target[k] for k in ('session', 'area', 'path', 'bytes')})
        except (OSError, ValueError) as exc:
            return {'ok': False, 'partial': bool(removed), 'removed': removed, 'error': str(exc),
                    'retained': plan['retained'], 'skipped': plan['skipped']}
    return {'ok': True, 'removed': removed, 'file_count': plan['file_count'], 'bytes': plan['bytes'],
            'retained': plan['retained'], 'skipped': plan['skipped'], 'plan_id': plan['plan_id']}


def _verify_install_instance(expected, marker_path='/var/lib/pandora-install/instance'):
    if not isinstance(expected, str) or str(uuid.UUID(expected)) != expected:
        raise PermissionError('Workspace installation identity is invalid.')
    marker = Path(marker_path)
    _root(marker.parent)
    info = marker.lstat()
    if (not _regular(info) or info.st_uid != 0 or info.st_mode & 0o022
            or marker.read_text('utf8').strip() != expected):
        raise PermissionError('Workspace installation does not match the host receipt.')


def operator_request(request):
    """Fixed local install only. No caller-controlled mount or framework path."""
    import sys
    if sys.platform != 'linux' or os.geteuid() != 0:
        raise PermissionError('Workspace cleanup requires the local VM operator entry point.')
    allowed = {'mode', 'project_roots', 'keep_tools', 'preserve_work', 'preserve_data',
               'preserve_unknown_tool_dependencies', 'confirmation', 'source', 'workers_stopped', 'expected_plan_id',
               'install_instance_id'}
    if not isinstance(request, dict) or set(request) - allowed or request.get('mode') not in {'preview', 'execute'}:
        raise ValueError('Invalid operator cleanup request.')
    if request['mode'] == 'execute' and (request.get('confirmation') != 'CONFIRM WIPE'
            or request.get('source') != 'user' or request.get('workers_stopped') is not True):
        raise PermissionError('Workspace cleanup requires operator confirmation and stopped workers.')
    config_path = Path('/opt/mini-harley/config.json')
    _root(config_path.parent)
    config_info = config_path.lstat()
    if not _regular(config_info) or config_info.st_uid != 0 or config_info.st_mode & 0o022:
        raise PermissionError('VM config is not an operator-owned file.')
    config = json.loads(config_path.read_text('utf8'))
    if (config.get('collaboration_enabled') is not False
            or config.get('model_id') not in ('workspace-only', 'local-workspace-no-inference')
            or config.get('state_dir') != '/var/lib/mini-harley' or config.get('data_mount') != '/srv/mini-harley-data'):
        raise PermissionError('Cleanup is only available on the local PandoraWorkspace install, never Mini/Mac.')
    if config['model_id'] == 'local-workspace-no-inference' or 'install_instance_id' in request:
        _verify_install_instance(request.get('install_instance_id'))
    if not os.path.ismount('/srv/mini-harley-data'):
        # Same fixed mount as local_workspace_entry.sh, without starting an
        # agent task/model. The lock coordinates cold WSL startup with that entry.
        import fcntl
        import subprocess
        _root('/srv/mini-harley-data')
        image = Path('/var/lib/pandora-data.ext4')
        if not _regular(image.lstat()): raise PermissionError('Private data volume image cannot be linked.')
        fd = os.open('/run/pandora-workspace-mount.lock', os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            if not os.path.ismount('/srv/mini-harley-data'):
                subprocess.run(['/bin/mount', '-o', 'loop,nodev,nosuid,noexec',
                    '/var/lib/pandora-data.ext4', '/srv/mini-harley-data'], check=True,
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        finally:
            os.close(fd)
    options = {key: request[key] for key in ('project_roots', 'keep_tools', 'preserve_work', 'preserve_data',
                'preserve_unknown_tool_dependencies') if key in request}
    # A successful mount command is not sufficient: the volume may have gone
    # away before inventory. Never mistake its underlying directory for an
    # empty data volume, or then wipe the matching text/graph ownership records.
    options['require_mount'] = True
    if request['mode'] == 'preview':
        return plan_cleanup('/var/lib/mini-harley/tasks', '/srv/mini-harley-data', **options)
    return execute_cleanup('/var/lib/mini-harley/tasks', '/srv/mini-harley-data', **options,
        **{key: request.get(key) for key in ('confirmation', 'source', 'workers_stopped', 'expected_plan_id')})
