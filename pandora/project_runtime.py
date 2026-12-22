"""Guest-only persistent project sessions, outside the serialized task lifetime.

Authored programs run solely under bubblewrap. This trusted module supervises
that boundary, owns receipts/logs, and exposes a checked Unix socket to the
authenticated worker. It never imports or executes project source itself.
"""
from __future__ import annotations

from contextlib import closing
import hashlib
import base64
import difflib
import json
import os
from pathlib import Path
import selectors
import signal
import socket
import stat
import struct
import subprocess
import sys
import time
import uuid

try:
    from .project_contract import PROFILES, MAX_SOURCE_BYTES, identifier, relative_path, validate_project, ProjectSourceMissing
    from .project_preflight import check_launch, entry_for, startup_fields
except ImportError:
    # -I deliberately removes the script directory. This directory contains
    # only the deployed trusted helpers, never the authored /work checkout.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from project_contract import PROFILES, MAX_SOURCE_BYTES, identifier, relative_path, validate_project, ProjectSourceMissing
    from project_preflight import check_launch, entry_for, startup_fields

MAX_LOG_BYTES = 1024 * 1024
MAX_SESSIONS = 8
MAX_RETAINED_SESSIONS = 64
MAX_EXPORT_BYTES = MAX_SOURCE_BYTES * 7
MAX_ASSET_BYTES = 128 * 1024**2
TERMINAL = {'exited', 'failed', 'stopped', 'timeout', 'lost'}
# Linux counts *threads across this real UID*, including the worker, import
# tools, X servers and preview transports. Leave headroom for more than one run.
RUNTIME_LIMITS = {'address_space_bytes': 8 * 1024**3, 'file_bytes': 128 * 1024**2,
                  'processes': 256, 'open_files': 256, 'tmpfs_bytes': 256 * 1024**2,
                  'log_bytes': MAX_LOG_BYTES, 'concurrent_runs': MAX_SESSIONS}


class ProjectRevisionConflict(ValueError):
    """Launch refused before starting a process. Refresh the whole source tree."""


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def project_view(files, project_path=''):
    prefix = project_path + '/' if project_path else ''
    selected = {name[len(prefix):]: content for name, content in files.items() if name.startswith(prefix)}
    for name in selected:
        relative_path(name)
    rows = [{'path': name, 'sha256': _sha(content.encode('utf8')), 'bytes': len(content.encode('utf8'))}
            for name, content in sorted(selected.items())]
    revision = _sha(json.dumps(rows, sort_keys=True, separators=(',', ':')).encode())
    return selected, {'project_path': project_path, 'revision': revision, 'files': rows,
                      'bytes': sum(row['bytes'] for row in rows)}


def _copy_assets(executor, session, assets, source, files):
    """Copy explicitly hashed regular /data files; no mutable data mount."""
    if not assets:
        return []
    selected = set(files)
    for item in assets:
        target = item['target']
        if any(target == other or target.startswith(other + '/') or other.startswith(target + '/') for other in selected):
            raise ValueError('Asset target collides with another project file: ' + target)
        selected.add(target)
    data = executor._data_directory(session)
    if data is None:
        raise RuntimeError('Persistent data assets are unavailable.')
    directory_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    evidence, total = [], 0
    for item in assets:
        parts = item['path'].split('/')
        current = os.open(data, directory_flags)
        descriptor = None
        try:
            for part in parts[:-1]:
                child = os.open(part, directory_flags, dir_fd=current)
                os.close(current)
                current = child
            descriptor = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=current)
            before = os.fstat(descriptor)
            if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1 or total + before.st_size > MAX_ASSET_BYTES:
                raise ValueError('Assets must be independent regular files within the 128 MiB combined limit.')
            destination = source / item['target']
            destination.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            digest, copied = hashlib.sha256(), 0
            with destination.open('xb') as output:
                while True:
                    chunk = os.read(descriptor, 65536)
                    if not chunk:
                        break
                    copied += len(chunk)
                    if total + copied > MAX_ASSET_BYTES:
                        raise ValueError('Assets grew beyond the snapshot limit.')
                    digest.update(chunk)
                    output.write(chunk)
            after = os.fstat(descriptor)
            if ((before.st_size, before.st_mtime_ns, before.st_ctime_ns) !=
                    (after.st_size, after.st_mtime_ns, after.st_ctime_ns) or digest.hexdigest() != item['expected_sha256']):
                raise ValueError('Data asset changed after inspection: ' + item['path'])
            destination.chmod(0o400)
            total += copied
            evidence.append({'path': item['path'], 'target': item['target'], 'sha256': digest.hexdigest(), 'bytes': copied})
        finally:
            os.close(current)
            if descriptor is not None:
                os.close(descriptor)
    return evidence


def _find(*names):
    return next((name for name in names if Path(name).is_file() and os.access(name, os.X_OK)), None)


def capabilities():
    linux = sys.platform == 'linux'
    sandbox = linux and Path('/usr/bin/bwrap').is_file() and Path(__file__).with_name('project_runner.py').is_file()
    seccomp = any(Path('/usr/lib', arch, 'libseccomp.so.2').is_file()
                  for arch in ('x86_64-linux-gnu', 'aarch64-linux-gnu'))
    sandbox = sandbox and seccomp
    python = _find('/opt/pandora-projects/python/bin/python', '/usr/bin/python3')
    native_tools = {key: _find(path) for key, path in (
        ('xvfb', '/usr/bin/Xvfb'), ('x11vnc', '/usr/bin/x11vnc'), ('websockify', '/usr/bin/websockify'))}
    novnc = next((path for path in ('/usr/share/novnc', '/opt/pandora-project/novnc')
                  if Path(path, 'vnc.html').is_file()), None)
    native_ok = (sandbox and bool(novnc) and all(native_tools.values())
                 and Path(__file__).with_name('project_display.py').is_file()
                 and Path('/usr/bin/xkbcomp').is_file() and Path('/usr/share/X11/xkb').is_dir())
    pygame = Path('/usr/lib/python3/dist-packages/pygame').is_dir()
    candidates = {'web': python, 'python': python, 'pygame': python if pygame else None,
                  'node': _find('/usr/bin/node'), 'godot': _find('/opt/pandora-projects/godot/godot', '/usr/bin/godot4', '/usr/local/bin/godot4'),
                  'cpp': _find('/usr/bin/g++'), 'cmake': _find('/usr/bin/cmake'),
                  'editor': _find('/opt/pandora-projects/editor/bin/code-server')}
    profiles = {}
    for name in PROFILES:
        executable = candidates[name]
        available = bool(sandbox and executable and (native_ok if name in ('pygame', 'godot') else True))
        if name == 'cmake':
            available = available and bool(candidates['cpp'] and _find('/usr/bin/make', '/usr/bin/ninja'))
        reason = None if available else ('Linux bubblewrap/seccomp project boundary is unavailable.' if not sandbox
            else 'Private desktop dependencies are unavailable.' if name in ('pygame', 'godot') and not native_ok
            else 'Runtime dependencies are not installed in this guest.')
        profiles[name] = {'available': bool(available), 'executable': executable, 'reason': reason}
    return {'ok': True, 'profiles': profiles, 'sandbox_available': bool(sandbox),
            'image_tools': {'opencv_installed': any(Path('/usr/lib/python3/dist-packages').glob('cv2*.so')),
                            'harley_cv': Path(__file__).with_name('harley_cv.py').is_file()},
            'native': {'available': bool(native_ok), **native_tools, 'novnc': novnc,
                       'reason': None if native_ok else 'Repair the VM display tools, XKB keyboard data and noVNC in Code.'},
            'limits': RUNTIME_LIMITS, 'network': 'isolated; no internet or guest/host network',
            'graphics': 'Private Xvfb display with software rendering; no GPU passthrough.',
            'storage': 'Immutable launch snapshot; run-local changes are discarded.'}


def _private_directory(path):
    path = Path(path)
    if path.is_symlink():
        raise PermissionError('Project state directories cannot be symlinks.')
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode):
        raise PermissionError('Expected private project state directory.')
    if hasattr(os, 'getuid') and (info.st_uid != os.getuid() or info.st_mode & 0o077):
        raise PermissionError('Project state directory must be owned by this service and private.')
    return path


def _atomic_json(path, value):
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    with temporary.open('x', encoding='utf8') as stream:
        json.dump(value, stream, ensure_ascii=False, separators=(',', ':'))
    os.chmod(temporary, 0o600)
    os.replace(temporary, path)


def _read_json(path, *, limit=1024 * 1024):
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_size > limit:
        raise PermissionError('Invalid project metadata.')
    if hasattr(os, 'getuid') and info.st_uid != os.getuid():
        raise PermissionError('Project metadata owner mismatch.')
    return json.loads(path.read_text('utf8'))


def process_identity(pid):
    """PID/start-time/uid checks avoid signalling a recycled PID."""
    try:
        if type(pid) is not int or pid <= 1:
            return None
        directory = Path('/proc') / str(pid)
        if directory.stat().st_uid != os.getuid():
            return None
        fields = (directory / 'stat').read_text().rsplit(')', 1)[1].split()
        if fields[0] == 'Z':
            return None
        return fields[19]
    except (OSError, IndexError, AttributeError):
        return None


def _same_process(record, prefix='supervisor'):
    token = record.get(prefix + '_start_tick')
    return bool(token and process_identity(record.get(prefix + '_pid')) == token)


def _run_directory(executor, session, run_id=None):
    root = _private_directory(executor.root / 'project-runs')
    parent = _private_directory(root / identifier(session))
    if run_id is None:
        return parent
    target = parent / identifier(run_id)
    if not target.is_dir() or target.is_symlink():
        raise FileNotFoundError('Unknown project run.')
    _private_directory(target)
    return target


def _read_run(executor, session, run_id):
    directory = _run_directory(executor, session, run_id)
    record = _read_json(directory / 'status.json')
    if record.get('run_id') != run_id or record.get('session_id') != session:
        raise PermissionError('Project run ownership mismatch.')
    if record.get('state') not in TERMINAL and not _same_process(record):
        # Startup metadata is written before the detached supervisor handshake.
        if time.time() - record['created'] > 5:
            record = dict(record, state='lost', error='Run supervisor is no longer present.')
    return directory, record


def _public_run(record):
    return {key: value for key, value in record.items() if key not in
            {'supervisor_pid', 'supervisor_start_tick', 'child_pid', 'child_start_tick', 'session_id',
             'snapshot_files', 'request_hash', 'supersedes'}}


def _transport(record):
    return Path('/tmp') / ('pandora-project-' + str(os.getuid())) / uuid.UUID(record['run_id']).hex


def _live_run(record):
    result = _public_run(record)
    if record.get('visual_controls') and record['state'] not in TERMINAL:
        try:
            status = _control_request(_transport(record), 'status', timeout=1)
            result.update(display=status['display'], input_owner=status['input_owner'])
        except (OSError, ValueError, KeyError, RuntimeError):
            result['display'] = {'stage': 'connecting', 'ready': False, 'viewers': 0}
    return result


def _active_runs(executor, session):
    runs = []
    for child in _run_directory(executor, session).iterdir():
        try:
            _, record = _read_run(executor, session, child.name)
        except (OSError, ValueError):
            continue
        if record['state'] not in TERMINAL and record['runtime'] != 'editor':
            runs.append(_public_run(record))
    return sorted(runs, key=lambda r: r['created'], reverse=True)


def _build_id(payload, entry, executable):
    # Source alone cannot identify an executable build. Include /data placements,
    # launch options and the installed binary identity without hashing a whole engine.
    try:
        info = Path(executable).stat()
        engine = [executable, info.st_size, info.st_mtime_ns]
    except OSError:
        engine = [executable]
    identity = [payload['expected_revision'], payload['runtime'], entry, payload['args'],
                payload['native'], sorted(payload['assets'], key=lambda a: a['target']), engine]
    if payload['native']:
        # A running pre-controller helper cannot negotiate raw frame sessions.
        identity.append('native-input-epoch-v1')
    return _sha(json.dumps(identity, sort_keys=True, separators=(',', ':')).encode())


def build_sandbox_command(directory, transport, config):
    """One fixed Linux namespace; neither /data nor service state is mounted."""
    runner = Path(__file__).with_name('project_runner.py').resolve()
    command = ['/usr/bin/bwrap', '--unshare-all', '--die-with-parent', '--new-session', '--cap-drop', 'ALL',
        '--ro-bind', '/usr', '/usr', '--symlink', 'usr/bin', '/bin', '--symlink', 'usr/lib', '/lib',
        '--symlink', 'usr/lib64', '/lib64', '--proc', '/proc', '--dev', '/dev',
        '--size', str(RUNTIME_LIMITS['tmpfs_bytes']), '--tmpfs', '/tmp',
        '--size', str(RUNTIME_LIMITS['tmpfs_bytes']), '--tmpfs', '/work',
        '--size', str(RUNTIME_LIMITS['tmpfs_bytes']), '--tmpfs', '/runtime',
        '--ro-bind', str(directory / 'source'), '/input',
        '--ro-bind', str(directory / 'launch.json'), '/launch.json', '--ro-bind', str(runner), '/project_runner.py']
    novnc = config['native_tools'].get('novnc')
    if config.get('native'):
        command += ['--ro-bind', str(runner.with_name('project_display.py')), '/project_display.py']
    python_runtime = config.get('runtime') in ('python', 'pygame')
    if python_runtime:
        import sysconfig
        arch = sysconfig.get_config_var('MULTIARCH') or 'x86_64-linux-gnu'
        libraries = ':'.join('/usr/lib/' + arch + '/' + d for d in ('openblas-pthread', 'blas', 'lapack'))
        helper = runner.with_name('harley_cv.py')
        if helper.is_file():
            command += ['--ro-bind', str(helper), '/skills/harley_cv.py']
    if novnc and not novnc.startswith('/usr/'):
        command += ['--ro-bind', novnc, novnc]
    for root in ('/opt/pandora-projects/python', '/opt/pandora-projects/godot', '/opt/pandora-projects/editor'):
        if config['executable'].startswith(root + '/'):
            command += ['--ro-bind', root, root]
    for path in ('/etc/fonts', '/var/cache/fontconfig'):
        if Path(path).is_dir():
            command += ['--ro-bind', path, path]
    command += ['--remount-ro', '/proc', '--remount-ro', '/dev', '--remount-ro', '/',
        '--chdir', '/work', '--clearenv', '--setenv', 'PATH', '/usr/bin:/usr/local/bin:/bin',
        '--setenv', 'HOME', '/runtime/home', '--setenv', 'TMPDIR', '/tmp',
        *(['--setenv', 'PYTHONPATH', '/skills', '--setenv', 'LD_LIBRARY_PATH', libraries,
           '--setenv', 'OPENCV_FOR_THREADS_NUM', '1'] if python_runtime else []),
        '--setenv', 'PYTHONDONTWRITEBYTECODE', '1', '--setenv', 'PYTHONUNBUFFERED', '1',
        '--setenv', 'LIBGL_ALWAYS_SOFTWARE', '1', '--setenv', 'GALLIUM_DRIVER', 'llvmpipe',
        '--setenv', 'OMP_NUM_THREADS', '2', '--setenv', 'OPENBLAS_NUM_THREADS', '1',
        '--setenv', 'LP_NUM_THREADS', '2',
        # The pinned code-server Node24 supports this documented fallback:
        # WASM checks stay enabled without reserving an 8-10GiB virtual cage.
        *(['--setenv', 'NODE_OPTIONS', '--disable-wasm-trap-handler --max-old-space-size=512']
          if config.get('runtime') == 'editor' else []),
        '--setenv', 'PORT', '8765', '--', '/usr/bin/python3', '-I', '-B', '/project_runner.py', '/launch.json']
    return command


def _launch(executor, session, payload, files, project, request_id=None):
    run_id = str(uuid.uuid5(uuid.UUID(session), identifier(request_id))) if request_id else str(uuid.uuid4())
    request_hash = _sha(json.dumps(payload, sort_keys=True, separators=(',', ':')).encode())
    parent = _run_directory(executor, session)
    if (parent / run_id).exists():
        _, prior = _read_run(executor, session, run_id)
        if prior.get('request_hash') != request_hash:
            raise ValueError('Project launch request ID was reused with different input.')
        return dict(_public_run(prior), replayed=True)
    available = capabilities()
    runtime = payload['runtime']
    profile = available['profiles'][runtime]
    if not profile['available']:
        raise RuntimeError(profile['reason'])
    if payload['native'] and not available['native']['available']:
        raise RuntimeError(available['native']['reason'])
    if payload['expected_revision'] != project['revision']:
        if any(f['sha256'] == payload['expected_revision'] for f in project['files']):
            raise ProjectRevisionConflict(
                'expected_revision received a file hash. List this project and use project.revision.')
        raise ProjectRevisionConflict('Project revision changed. List this project and use project.revision.')
    # Check the actual launch snapshot only after replay and revision checks.
    # A refusal creates neither a run nor logs and cannot retire a live preview.
    blocked = check_launch(payload, files, project)
    if blocked:
        return blocked
    entry = entry_for(payload)
    build_id = _build_id(payload, entry, profile['executable'])
    retained, active, supersedes = [], 0, []
    for child in parent.iterdir():
        if not child.is_dir() or child.is_symlink():
            continue
        try:
            _, record = _read_run(executor, session, child.name)
        except (ValueError, OSError):
            continue
        retained.append((record['created'], child, record))
        active += record.get('state') not in TERMINAL
        if (payload['native'] and record['state'] not in TERMINAL and record.get('visual_controls')
                and record['project_path'] == payload['project_path'] and record['runtime'] == runtime):
            if record.get('build_id') == build_id:
                # Revalidate mutable /data even when attaching to a fixed snapshot.
                if payload['assets']:
                    import tempfile
                    with tempfile.TemporaryDirectory(dir=parent) as temp:
                        _copy_assets(executor, session, payload['assets'], Path(temp), files)
                return dict(_live_run(record), reused=True)
            if request_id and record.get('agent_launch') and record.get('entry') == entry:
                supersedes.append(record['run_id'])
    if active >= MAX_SESSIONS:
        raise RuntimeError('Stop an existing project run before starting another.')
    # Keep completed receipts bounded. Source trees contain only fixed text files.
    if len(retained) >= MAX_RETAINED_SESSIONS:
        import shutil
        for _, old_directory, old_record in sorted(retained):
            # A later agent build must not evict an operator's editor checkout.
            if old_record['state'] in TERMINAL and not (request_id and old_record.get('runtime') == 'editor'):
                shutil.rmtree(old_directory)
                break
        else:
            raise RuntimeError('Project run retention limit reached.')
    directory = _private_directory(parent / run_id)
    # Failed snapshot preparations are durable, count toward retention, and
    # cannot leave unlimited untracked directories after a bad asset hash.
    preparing = {'run_id': run_id, 'session_id': session, 'state': 'starting', 'created': time.time(),
                 'runtime': runtime, 'project_path': payload['project_path'], 'revision': project['revision'],
                 'request_hash': request_hash, 'preview': {'kind': 'none', 'socket_path': None, 'url_path': '/'}}
    _atomic_json(directory / 'status.json', preparing)
    try:
        source = _private_directory(directory / 'source')
        total = 0
        for name, content in files.items():
            target = source / relative_path(name)
            raw = content.encode('utf8')
            total += len(raw)
            if total > MAX_SOURCE_BYTES:
                raise ValueError('Project snapshot exceeds the workspace limit.')
            target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            target.write_bytes(raw)
            target.chmod(0o400)
        asset_evidence = _copy_assets(executor, session, payload.get('assets', []), source, files)
    except BaseException as exc:
        _atomic_json(directory / 'status.json', dict(preparing, state='failed', error=str(exc)[:1000], ended=time.time()))
        raise
    transport_root = _private_directory(Path('/tmp') / ('pandora-project-' + str(os.getuid())))
    transport = _private_directory(transport_root / uuid.UUID(run_id).hex)
    socket_path = str(transport / 'preview.sock')
    kind = 'native' if payload['native'] else 'web' if runtime in ('web', 'node', 'python', 'editor') else 'none'
    record = {'run_id': run_id, 'session_id': session, 'state': 'starting', 'runtime': runtime,
        'entry': entry, 'project_path': payload['project_path'], 'revision': project['revision'],
        'created': time.time(), 'max_seconds': 0, 'snapshot_files': project['files'],
        'request_hash': request_hash,
        'assets': asset_evidence, 'build_id': build_id, 'visual_controls': bool(payload['native']),
        'agent_launch': bool(request_id), 'supersedes': supersedes,
        'preview': {'kind': kind, 'socket_path': socket_path if kind != 'none' else None,
                    'url_path': '/vnc.html?autoconnect=1&resize=scale' if kind == 'native'
                        else '/' + entry if runtime == 'web' else '/'}}
    record.update(startup_fields(payload, files))
    config = {**payload, 'max_seconds': 0, 'entry': entry, 'executable': profile['executable'],
              'native_tools': available['native'], 'preview_kind': kind}
    _atomic_json(directory / 'launch.json', config)
    _atomic_json(directory / 'status.json', record)
    command = [sys.executable, '-I', '-B', str(Path(__file__).resolve()), '--supervise', str(directory), str(transport)]
    process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL, close_fds=True, start_new_session=True)
    # Reap the short-lived launcher reference without owning the run's lifetime.
    import threading
    threading.Thread(target=process.wait, daemon=True).start()
    deadline = time.monotonic() + 1.5
    while time.monotonic() < deadline:
        current = _read_json(directory / 'status.json')
        if current.get('supervisor_pid') or current['state'] in TERMINAL:
            return _public_run(current)
        time.sleep(.025)
    return _public_run(record)


def execute_project(executor, session, payload, *, request_id=None, test_check=None):
    """Trusted worker RPC entry. CAS saves fence ordinary executor requests."""
    session = identifier(session)
    payload = validate_project(payload)
    if not executor.enabled:
        raise PermissionError('Workspace execution is not enabled.')
    mode = payload['mode']
    if request_id and payload.get('runtime') == 'editor':
        raise PermissionError('The optional editor is operator-only.')
    if mode == 'capabilities':
        return capabilities()
    with closing(executor._db()) as db:
        if not db.execute('SELECT 1 FROM sessions WHERE id=?', (session,)).fetchone():
            raise FileNotFoundError('Unknown shared workspace.')
    if mode in ('changes', 'apply'):
        return _checkout_changes(executor, session, payload, agent=bool(request_id))
    if mode in ('test', 'replay', 'interact'):
        if __package__:
            from . import project_exercise
        else:
            import project_exercise
        if mode != 'interact':
            if not request_id or not callable(test_check):
                raise PermissionError('Visual tests need a live, authorized work request.')
            return project_exercise.execute(executor, session, payload, request_id, test_check)
        directory, _ = _native_run(executor, session, payload['run_id'])
        with project_exercise.input_lease(directory):
            return _visual_request(executor, session, payload, request_id)
    if mode == 'observe':
        return _visual_request(executor, session, payload, request_id)
    if mode in ('status', 'logs', 'stop'):
        directory, record = _read_run(executor, session, payload['run_id'])
        if request_id and record.get('runtime') == 'editor':
            raise PermissionError('The optional editor is operator-only.')
        if mode == 'stop' and record.get('visual_controls') and record['state'] not in TERMINAL and request_id:
            if _live_run(record).get('input_owner') != 'agent':
                raise PermissionError('The operator has control. Wait for release before stopping this run.')
        if mode == 'stop' and record['state'] not in TERMINAL:
            if not _same_process(record):
                raise RuntimeError('Run supervisor is not yet ready or is no longer present.')
            os.kill(record['supervisor_pid'], signal.SIGTERM)
            deadline = time.monotonic() + 2
            while time.monotonic() < deadline:
                _, record = _read_run(executor, session, payload['run_id'])
                if record['state'] in TERMINAL:
                    break
                time.sleep(.025)
        result = {'ok': True, 'run': _live_run(record)}
        if mode == 'logs':
            try:
                # One atomic object makes cursor and rolling bytes consistent.
                log = _read_json(directory / 'logs.json')
            except FileNotFoundError:
                log = {'offset': 0, 'content': ''}
            raw = base64.b64decode(log.get('data_base64', ''))
            offset = max(payload['offset'], log['offset'])
            begin = min(len(raw), offset - log['offset'])
            end = min(len(raw), begin + payload['limit'])
            result['logs'] = {'content': raw[begin:end].decode('utf8', 'replace'),
                'offset': log['offset'] + begin, 'next_offset': log['offset'] + end,
                'truncated': payload['offset'] < log['offset'], 'has_more': end < len(raw)}
        return result
    # The request admission fence prevents overwriting a source exported by an
    # already running ordinary mini_task. Both admissions use BEGIN IMMEDIATE.
    if mode == 'save':
        with closing(executor._db()) as db:
            db.execute('BEGIN IMMEDIATE')
            if db.execute("SELECT 1 FROM requests WHERE session=? AND state='running'", (session,)).fetchone():
                raise RuntimeError('Workspace is busy with a source operation; retry this save after it completes.')
            files = executor._files(session)
            full_path = '/'.join(part for part in (payload['project_path'], payload['path']) if part)
            previous = files.get(full_path)
            observed = _sha(previous.encode('utf8')) if previous is not None else 'new'
            if payload['expected_sha256'] != observed:
                try:
                    from .workspace_edits import SourceEditError
                except ImportError:
                    from workspace_edits import SourceEditError
                exists = previous is not None
                message = ('Saved source changed; read the current file before saving.' if exists
                    else 'Target source does not exist. Use expected_sha256="new" only when creating this file.')
                if exists and payload['expected_sha256'] == 'new':
                    message = 'Target source already exists. Read its observed file hash before replacing it.'
                elif exists and payload['expected_sha256'] == project_view(files, payload['project_path'])[1]['revision']:
                    message = 'expected_sha256 received a project revision. Inspect this file and use file.sha256.'
                raise SourceEditError(message, 'stale_source' if exists else 'missing_source',
                    previous or '', expected_sha256=payload['expected_sha256'],
                    observed_sha256=observed if exists else None,
                    content_sha256=observed if exists else None, exists=exists,
                    project_path=payload['project_path'], path=payload['path'])
            files[full_path] = payload['content']
            executor._save_files(session, files)
            db.execute('INSERT OR IGNORE INTO sessions(id) VALUES(?)', (session,))
            db.commit()
        _, project = project_view(files, payload['project_path'])
        return {'ok': True, 'project': project, 'file': {'path': payload['path'],
            'sha256': _sha(payload['content'].encode('utf8')), 'bytes': len(payload['content'].encode('utf8'))},
            'source_edit': {'status': 'committed', 'workspace_changed': previous != payload['content'],
                            'before_sha256': None if observed == 'new' else observed,
                            'content_sha256': _sha(payload['content'].encode('utf8'))}, 'code_executed': False}
    files, project = project_view(executor._files(session), payload['project_path'])
    result = {'ok': True, 'project': project}
    if mode == 'list':
        result['active_runs'] = _active_runs(executor, session)
    if mode == 'inspect':
        if payload['path'] not in files:
            raise ProjectSourceMissing(payload['project_path'], payload['path'], project['revision'])
        content = files[payload['path']]
        begin, end = payload['offset'], payload['offset'] + payload['limit']
        result['file'] = {'path': payload['path'], 'content': content[begin:end],
            'sha256': _sha(content.encode('utf8')), 'bytes': len(content.encode('utf8')),
            'offset': begin, 'next_offset': end if end < len(content) else None, 'offset_unit': 'characters'}
    elif mode == 'launch':
        # Serialize launch admissions/retries without holding the source task slot.
        with closing(executor._db()) as db:
            db.execute('BEGIN IMMEDIATE')
            launch = _launch(executor, session, payload, files, project, request_id)
            if launch.get('ok') is False:
                return launch
            result['run'] = launch
            db.commit()
    return result


def connect_run_socket(executor, session, run_id):
    _, record = _read_run(executor, identifier(session), identifier(run_id))
    if record['state'] not in ('starting', 'running') or not _same_process(record):
        raise RuntimeError('Project preview is not running.')
    if record['preview']['kind'] == 'none':
        raise ValueError('This run has no interactive preview.')
    expected = Path('/tmp') / ('pandora-project-' + str(os.getuid())) / uuid.UUID(run_id).hex / 'preview.sock'
    if record['preview']['socket_path'] != str(expected):
        raise PermissionError('Project preview endpoint mismatch.')
    _private_directory(expected.parent)
    info = expected.lstat()
    if not stat.S_ISSOCK(info.st_mode) or info.st_uid != os.getuid():
        raise PermissionError('Invalid project preview socket owner or type.')
    connection = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    connection.settimeout(5)
    try:
        connection.connect(str(expected))
    except BaseException:
        connection.close()
        raise
    connection.settimeout(None)
    return connection


def _control_request(transport, command='snapshot', *, timeout=15):
    target = Path(transport) / 'control.sock'
    info = target.lstat()
    if not stat.S_ISSOCK(info.st_mode) or info.st_uid != os.getuid():
        raise PermissionError('Invalid project control socket.')
    def receive(connection, count):
        data = bytearray()
        while len(data) < count:
            chunk = connection.recv(min(65536, count - len(data)))
            if not chunk:
                raise RuntimeError('Project control response ended early.')
            data.extend(chunk)
        return bytes(data)
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
        connection.settimeout(timeout)
        connection.connect(str(target))
        request = command if isinstance(command, dict) else {'command': command}
        connection.sendall(json.dumps(request).encode() + b'\n')
        length = struct.unpack('!I', receive(connection, 4))[0]
        if length > MAX_EXPORT_BYTES:
            raise ValueError('Project checkout export exceeds its limit.')
        result = json.loads(receive(connection, length))
        if request.get('command') == 'sample' and result.get('ok'):
            if result.get('pixel_bytes') != 1280 * 800 * 4:
                raise ValueError('Invalid controller frame size.')
            result['pixels'] = receive(connection, result.pop('pixel_bytes'))
    if isinstance(result, dict) and 'error' in result and 'executed' not in result:
        raise ValueError(result['error'])
    return result


def _native_run(executor, session, run_id):
    directory, record = _read_run(executor, session, run_id)
    if record.get('runtime') == 'editor':
        raise PermissionError('The optional editor has no shared visual controls.')
    if not record.get('visual_controls') or record['state'] in TERMINAL or not _same_process(record):
        raise ValueError('Select a live native run with visual controls. Check status before retrying.')
    return directory, record


def transfer_input(executor, session, run_id, owner):
    """Invoked only by the operator RPC. Never expose ownership changes as a model action."""
    if owner not in ('user', 'agent'):
        raise ValueError('Unknown input owner.')
    _, record = _native_run(executor, session, run_id)
    state = _control_request(_transport(record), {'command': 'takeover', 'owner': owner})
    return {'ok': True, 'run': dict(_public_run(record), input_owner=state['input_owner'], display=state['display'])}


def _save_frame(data, result):
    """Content-addressed VM evidence. Do not follow workspace-created links or overwrite files."""
    raw = base64.b64decode(result['png_base64'], validate=True)
    return _save_png(data, raw, result['sha256'])


def _save_png(data, raw, expected):
    digest = _sha(raw)
    if (len(raw) > 5 * 1024**2 or digest != expected or not raw.startswith(b'\x89PNG\r\n\x1a\n')
            or struct.unpack('!II', raw[16:24]) != (1280, 800)):
        raise ValueError('Invalid native frame.')
    folder = _private_directory(Path(data) / 'preview-frames')
    path = folder / (digest + '.png')
    try:
        with path.open('xb') as stream:
            stream.write(raw)
    except FileExistsError:
        with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), 'rb') as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_size != len(raw) or stream.read(len(raw)) != raw:
                raise ValueError('A different artifact already uses this frame path.')
    return {'path': 'preview-frames/' + path.name, 'sha256': digest, 'width': 1280, 'height': 800,
            'bytes': len(raw)}


def _visual_request(executor, session, payload, request_id):
    directory, record = _native_run(executor, session, payload['run_id'])
    data = executor._data_directory(session)
    if data is None:
        raise RuntimeError('The VM artifact volume is unavailable.')
    actions = payload.get('actions', [])
    receipt = {'ok': False, 'run': _live_run(record), 'executed': 0}
    if actions and request_id:
        # Reserve before delivery. A dropped transport can never replay input.
        marker = _private_directory(directory / 'input') / identifier(request_id)
        try:
            marker.touch(exist_ok=False)
        except FileExistsError:
            return dict(receipt, uncertain=True, message='Input was already requested. Observe before continuing.')
    try:
        result = _control_request(_transport(record), {'command': 'display', 'actions': actions})
        receipt['executed'] = result['executed']
        if not result.get('ok'):
            return dict(receipt, uncertain=bool(result.get('uncertain')), message=result['error'])
        receipt['frame'] = _save_frame(data, result)
    except (OSError, ValueError, RuntimeError, KeyError, struct.error) as exc:
        return dict(receipt, uncertain=bool(actions), message=str(exc)[:250] +
                    (' Observe before further input.' if actions else ''))
    return dict(receipt, ok=True)


def _validate_checkout(value):
    if not isinstance(value, dict) or not isinstance(value.get('files'), dict) or len(value['files']) > 10000:
        raise ValueError('Invalid project checkout export.')
    total = 0
    for name, content in value['files'].items():
        relative_path(name)
        if not isinstance(content, str):
            raise ValueError('Checkout source must be UTF-8 text.')
        total += len(content.encode('utf8'))
    if total > MAX_SOURCE_BYTES:
        raise ValueError('Checkout source exceeds its size limit.')
    unsupported = value.get('unsupported_files', [])
    if not isinstance(unsupported, list) or len(unsupported) > 1000:
        raise ValueError('Invalid unsupported checkout file list.')
    for name in unsupported:
        relative_path(name)
    return value


def _checkout_changes(executor, session, payload, *, agent=False):
    directory, record = _read_run(executor, session, payload['run_id'])
    if agent and record.get('runtime') == 'editor':
        raise PermissionError('Only the operator reviews and applies editor checkouts directly.')
    if record['state'] in TERMINAL:
        checkout = _read_json(directory / 'checkout.json', limit=MAX_EXPORT_BYTES)
    else:
        if not _same_process(record):
            raise RuntimeError('Project checkout is not ready.')
        transport = Path('/tmp') / ('pandora-project-' + str(os.getuid())) / uuid.UUID(record['run_id']).hex
        checkout = _control_request(transport)
    checkout = _validate_checkout(checkout)
    original = {row['path']: row['sha256'] for row in record['snapshot_files']}
    published = {}
    if (directory / 'applied.json').exists():
        published = _read_json(directory / 'applied.json', limit=MAX_EXPORT_BYTES)
        for name, content in published.items():
            relative_path(name)
            if content is None:
                original.pop(name, None)
            elif isinstance(content, str):
                original[name] = _sha(content.encode('utf8'))
            else:
                raise ValueError('Invalid applied checkout baseline.')
    observed = {name: _sha(content.encode('utf8')) for name, content in checkout['files'].items()}
    unsupported = set(checkout['unsupported_files']) | {item['target'] for item in record.get('assets', [])}
    changes, remaining_diff = [], 65536
    for name in sorted(set(original) | set(observed)):
        if name in unsupported or any(name.startswith(parent + '/') for parent in unsupported):
            continue
        if original.get(name) == observed.get(name):
            continue
        before = (published[name] or '') if name in published else (directory / 'source' / name).read_text('utf8') if name in original else ''
        after = checkout['files'].get(name, '')
        difference = ''.join(difflib.unified_diff(before.splitlines(keepends=True), after.splitlines(keepends=True),
            fromfile='before/' + name, tofile='checkout/' + name))
        allowed = max(0, min(6000, remaining_diff))
        remaining_diff -= min(len(difference), allowed)
        changes.append({'path': name, 'kind': 'add' if name not in original else 'delete' if name not in observed else 'modify',
            'before_sha256': original.get(name), 'sha256': observed.get(name), 'bytes': len(after.encode('utf8')),
            'unified_diff': difference[:allowed], 'diff_truncated': len(difference) > allowed})
    change_revision = _sha(json.dumps([{key: row[key] for key in ('path', 'before_sha256', 'sha256')}
        for row in changes], sort_keys=True, separators=(',', ':')).encode())
    result = {'ok': True, 'run': _public_run(record), 'changes_revision': change_revision,
              'changes': changes, 'unsupported_files': sorted(unsupported)}
    if payload['mode'] == 'changes':
        return result
    if payload['expected_changes_revision'] != change_revision:
        raise ValueError('Checkout changed after review; review its current changes before applying.')
    changed = {row['path']: row for row in changes}
    if not set(payload['paths']) <= set(changed):
        raise ValueError('Only reviewed changed paths can be applied.')
    with closing(executor._db()) as db:
        db.execute('BEGIN IMMEDIATE')
        if db.execute("SELECT 1 FROM requests WHERE session=? AND state='running'", (session,)).fetchone():
            raise RuntimeError('Workspace is busy; retry applying these changes after the source operation completes.')
        files = executor._files(session)
        prefix = record['project_path'] + '/' if record['project_path'] else ''
        conflicts = []
        for name in payload['paths']:
            current = files.get(prefix + name)
            current_hash = _sha(current.encode('utf8')) if current is not None else None
            if current_hash != original.get(name):
                conflicts.append(name)
        if conflicts:
            raise ValueError('Canonical source changed after this checkout was launched; no changes applied: '
                             + ', '.join(conflicts)[:700])
        for name in payload['paths']:
            if name in checkout['files']:
                files[prefix + name] = checkout['files'][name]
            else:
                files.pop(prefix + name, None)
        executor._save_files(session, files)
        for name in payload['paths']:
            published[name] = checkout['files'].get(name)
        _atomic_json(directory / 'applied.json', published)
        db.commit()
    _, project = project_view(files, record['project_path'])
    return {'ok': True, 'applied': payload['paths'], 'project': project, 'code_executed': False}


def stop_workspace_projects(executor, session):
    """Stop only supervisor identities owned by the closing workspace."""
    parent = executor.root / 'project-runs' / identifier(session)
    if not parent.exists():
        return []
    stopped = []
    for directory in parent.iterdir():
        try:
            _, record = _read_run(executor, session, identifier(directory.name))
            if record['state'] not in TERMINAL and _same_process(record):
                os.kill(record['supervisor_pid'], signal.SIGTERM)
                stopped.append(record['run_id'])
        except (OSError, ValueError):
            continue
    return stopped


def _limits():
    import resource
    for name, value in (('RLIMIT_AS', RUNTIME_LIMITS['address_space_bytes']),
        ('RLIMIT_FSIZE', RUNTIME_LIMITS['file_bytes']), ('RLIMIT_NPROC', RUNTIME_LIMITS['processes']),
        ('RLIMIT_NOFILE', RUNTIME_LIMITS['open_files']), ('RLIMIT_CORE', 0)):
        resource.setrlimit(getattr(resource, name), (value, value))
    os.nice(5)
    if hasattr(os, 'sched_getaffinity'):
        os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:2])


def _retire_replaced(directory, record):
    """Only replace unattended agent launches of this exact project and entry.

    Do this after the replacement has a real window. Never evict an IDE,
    operator run, attached viewer, active action or edited checkout.
    """
    for run_id in record.get('supersedes', []):
        try:
            prior = _read_json(directory.parent / identifier(run_id) / 'status.json')
            if (prior.get('run_id') != run_id or not prior.get('agent_launch') or not _same_process(prior)
                    or prior['state'] != 'running' or not prior.get('visual_controls')
                    or any(prior[k] != record[k] for k in ('session_id','project_path','entry','runtime'))):
                continue
            transport = _transport(prior)
            snapshot = _validate_checkout(_control_request(transport, timeout=2))
            before = {f['path']: f['sha256'] for f in prior['snapshot_files']}
            current = {p: _sha(v.encode()) for p, v in snapshot['files'].items()}
            # Godot creates sidecar UID metadata when importing a script.
            if any(current.get(k) != v for k, v in before.items()) or any(
                    not (prior['runtime'] == 'godot' and p.endswith('.gd.uid') and p[:-4] in before)
                    for p in current.keys() - before.keys()):
                continue
            if set(snapshot['unsupported_files']) - {'.godot', '__pycache__'} - {a['target'] for a in prior['assets']}:
                continue
            if _same_process(prior) and _control_request(transport, 'retire', timeout=2).get('accepted'):
                if _same_process(prior):
                    os.kill(prior['supervisor_pid'], signal.SIGTERM)
        except (ValueError, RuntimeError, OSError, KeyError):
            continue


def supervise(directory, transport):
    """Detached service; dies independently of the short worker request."""
    directory, transport = Path(directory), Path(transport)
    _private_directory(directory)
    _private_directory(transport)
    record = _read_json(directory / 'status.json')
    config = _read_json(directory / 'launch.json')
    stop = []
    signal.signal(signal.SIGTERM, lambda *_: stop.append('stopped'))
    signal.signal(signal.SIGINT, lambda *_: stop.append('stopped'))
    record.update(supervisor_pid=os.getpid(), supervisor_start_tick=process_identity(os.getpid()))
    process = None
    listeners = []
    # The detached interpreter starts with only stdin/out/err. Preserve exactly
    # these three descriptors through bwrap, without a writable bridge mount.
    for name, descriptor in (('preview.sock', 3), ('control.sock', 4)):
        listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        if listener.fileno() != descriptor:
            raise RuntimeError('Unexpected inherited descriptor in project supervisor.')
        listener.bind(str(transport / name))
        listener.listen(16)
        listeners.append(listener)
    export_read, export_write = os.pipe()
    saved_read = os.dup(export_read)
    os.close(export_read)
    os.dup2(export_write, 5)
    os.close(export_write)
    selector = selectors.DefaultSelector()
    buffer, discarded, exported = bytearray(), 0, bytearray()
    last_flush, logs_dirty = 0.0, False
    try:
        process = subprocess.Popen(build_sandbox_command(directory, transport, config), stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, close_fds=True, pass_fds=(3, 4, 5),
            start_new_session=True, preexec_fn=_limits)
        os.close(5)
        for listener in listeners:
            listener.close()
        record.update(child_pid=process.pid, child_start_tick=process_identity(process.pid), state='running')
        _atomic_json(directory / 'status.json', record)
        os.set_blocking(process.stdout.fileno(), False)
        selector.register(process.stdout, selectors.EVENT_READ, 'logs')
        os.set_blocking(saved_read, False)
        selector.register(saved_read, selectors.EVENT_READ, 'export')
        check_replacement = bool(record.get('supersedes'))
        next_probe = time.monotonic() + 1
        while True:
            # Legacy max_seconds in saved configs never expires a project run.
            if stop:
                try:
                    _atomic_json(directory / 'checkout.json', _validate_checkout(_control_request(transport)))
                except (OSError, ValueError, RuntimeError):
                    pass
                break
            for key, _ in selector.select(.1):
                chunk = os.read(key.fd, 65536)
                if chunk:
                    if key.data == 'export':
                        if len(exported) + len(chunk) <= MAX_EXPORT_BYTES:
                            exported.extend(chunk)
                        else:
                            stop.append('failed')
                            record['error'] = 'Checkout export exceeded its limit.'
                    else:
                        buffer.extend(chunk)
                        logs_dirty = True
                        if len(buffer) > MAX_LOG_BYTES // 2:
                            excess = len(buffer) - MAX_LOG_BYTES // 2
                            del buffer[:excess]
                            discarded += excess
                else:
                    selector.unregister(key.fileobj)
            now = time.monotonic()
            if check_replacement and now >= next_probe:
                next_probe = now + 2
                if _live_run(record).get('display', {}).get('ready'):
                    check_replacement = False
                    _retire_replaced(directory, record)
            if logs_dirty and now - last_flush >= 1.0:
                _atomic_json(directory / 'logs.json', {'offset': discarded, 'data_base64': base64.b64encode(buffer).decode()})
                last_flush = now
                logs_dirty = False
            if process.poll() is not None and not selector.get_map():
                break
        if process.poll() is None and _same_process(record, 'child'):
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=1)
            except subprocess.TimeoutExpired:
                if _same_process(record, 'child'):
                    os.killpg(process.pid, signal.SIGKILL)
        record.update(state=stop[0] if stop else 'exited' if process.wait(timeout=2) == 0 else 'failed',
                      exit_code=process.returncode, ended=time.time())
        if record['state'] == 'failed' and config.get('native'):
            if b'Resource temporarily unavailable' in buffer or b'process capacity reached' in buffer:
                record['error'] = 'VM process capacity reached. Close unused live previews in Code before retrying.'
            elif b'Keyboard initialization failed' in buffer or b'Failed to compile keymap' in buffer:
                record['error'] = 'VM display keyboard setup failed. Check XKB and VM resources in Code.'
            elif b'startup failed. Check the VM runtime' in buffer:
                record['error'] = 'VM preview startup failed. Check display and transport logs before editing source.'
    except BaseException as exc:
        record.update(state='failed', error=str(exc)[:1000], ended=time.time())
    finally:
        if process is not None and process.poll() is None and _same_process(record, 'child'):
            try:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=2)
            except (OSError, subprocess.TimeoutExpired):
                pass
        selector.close()
        os.close(saved_read)
        for listener in listeners:
            listener.close()
        if process is not None and process.stdout is not None:
            process.stdout.close()
        if exported:
            try:
                _atomic_json(directory / 'checkout.json', _validate_checkout(json.loads(exported)))
            except (ValueError, UnicodeError):
                record['checkout_error'] = 'Final checkout export was invalid.'
        _atomic_json(directory / 'logs.json', {'offset': discarded, 'data_base64': base64.b64encode(buffer).decode()})
        _atomic_json(directory / 'status.json', record)
        # Only fixed socket names exist outside the namespace's tmpfs.
        for name in ('preview.sock', 'control.sock'):
            try:
                (transport / name).unlink()
            except FileNotFoundError:
                pass
        try:
            transport.rmdir()
        except OSError:
            pass


if __name__ == '__main__':
    if len(sys.argv) != 4 or sys.argv[1] != '--supervise' or sys.platform != 'linux':
        raise SystemExit('Project supervisors run only inside the configured Linux guest.')
    try:
        supervise(sys.argv[2], sys.argv[3])
    except BaseException as error:
        directory = Path(sys.argv[2])
        record = _read_json(directory / 'status.json')
        record.update(state='failed', error=str(error)[:1000], ended=time.time())
        _atomic_json(directory / 'status.json', record)
        for name in ('preview.sock', 'control.sock'):
            try:
                (Path(sys.argv[3]) / name).unlink()
            except OSError:
                pass
        raise
