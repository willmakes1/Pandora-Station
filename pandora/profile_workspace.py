"""Set up and restore an inactive profile's dedicated local workspace.

This is an operator action, never an agent tool. It does not change the selected
profile or execute restored code. Software acquisition requires explicit consent.
"""
from collections import deque
import hashlib
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import uuid

from .agent_profiles import ProfileLease, _unlinked, _write, FORMAT, VERSION
from .profile_workspace_restore import inventory


def _hash(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024**2), b''): digest.update(chunk)
    return digest.hexdigest()


def restore_inventory(folder, *, required=False):
    """Recheck the imported payload against its immutable archive inventory."""
    from .agent_archive import FORMAT as ARCHIVE_FORMAT, VERSION as ARCHIVE_VERSION, MAX_MANIFEST
    folder = _unlinked(folder); path = _unlinked(folder / 'restore_manifest.json')
    if not path.is_file():
        if required:
            raise ValueError('Pending sandbox restore manifest is missing. Reimport the original backup.')
        return [], None
    if path.stat().st_size > MAX_MANIFEST: raise ValueError('Restore manifest is too large.')
    manifest = json.loads(path.read_text('utf8'))
    if manifest.get('format') != ARCHIVE_FORMAT or manifest.get('version') != ARCHIVE_VERSION:
        raise ValueError('Unsupported restore manifest.')
    if required and (not isinstance(manifest.get('files'), list) or not isinstance(manifest.get('sandbox'), dict)):
        raise ValueError('Pending sandbox inventory is missing. Reimport the original backup.')
    rows = [{**row, 'path': row['path'].removeprefix('sandbox/')} for row in manifest.get('files', [])
            if isinstance(row, dict) and str(row.get('path', '')).startswith('sandbox/')]
    validated = inventory(rows)
    stage = _unlinked(folder / 'sandbox_restore')
    if required and not stage.is_dir():
        raise ValueError('Pending sandbox files are missing. Reimport the original backup.')
    snapshot = manifest.get('sandbox', {})
    if (snapshot.get('files', len(rows)) != len(rows)
            or 'bytes' in snapshot and snapshot['bytes'] != sum(row['bytes'] for row in rows)):
        raise ValueError('Sandbox inventory does not match the snapshot.')
    for name, row in validated.items():
        target = _unlinked(stage.joinpath(*name.split('/')))
        if (not target.is_file() or target.stat().st_size != row['bytes']
                or _hash(target) != row['sha256']):
            raise ValueError('Imported sandbox file changed or is missing: ' + name)
    actual = set()
    if stage.exists():
        for base, dirs, files in os.walk(stage, followlinks=False):
            for name in dirs + files: _unlinked(Path(base) / name)
            for name in files: actual.add((Path(base) / name).relative_to(stage).as_posix())
    if actual != set(validated): raise ValueError('Imported sandbox contains undeclared files.')
    session = snapshot.get('task_session_id')
    if session is not None and (not isinstance(session, str) or str(uuid.UUID(session)) != session):
        raise ValueError('Invalid restored workspace session identity.')
    if rows and session is None:
        # Backups from the first schema revision lacked explicit session metadata.
        # Accept only an unambiguous single session, never choose among projects.
        sessions = {name.split('/')[2] for name in validated if name.startswith('data/sessions/') and len(name.split('/')) >= 4}
        sessions.update(Path(name).stem for name in validated if name.startswith('state/tasks/workspaces/') and name.endswith('.json'))
        sessions = {s for s in sessions if _is_uuid(s)}
        if len(sessions) != 1:
            raise ValueError('This older backup lacks a unique active workspace session. Re-export it with this version.')
        session = sessions.pop()
    return list(validated.values()), session


def _is_uuid(value):
    try: return isinstance(value, str) and str(uuid.UUID(value)) == value
    except (ValueError, AttributeError): return False


def setup_command(store, identifier, disk_gib=32, *, platform_name=None):
    """Build fixed installer arguments and isolated selection environment."""
    profile = store.get(identifier)
    if profile.get('legacy'): raise ValueError('Existing installations use their current workspace; this action creates new agent sandboxes.')
    if type(disk_gib) is not int or not 1 <= disk_gib <= 372: raise ValueError('Workspace size must be 1–372 GiB.')
    platform_name = platform_name or sys.platform
    root = _unlinked(store.app_root)
    installer = root / 'distribution/installer'
    if platform_name == 'win32':
        script = _unlinked(installer / 'setup_workspace.ps1')
        powershell = Path(os.environ.get('SystemRoot', r'C:\Windows')) / 'System32/WindowsPowerShell/v1.0/powershell.exe'
        argv = [str(powershell), '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', str(script),
                '-InstallRoot', str(root), '-WorkDiskGiB', str(disk_gib)]
        if (Path(profile['data_root']) / 'install/workspace.json').exists(): argv.append('-Resume')
    elif platform_name == 'darwin':
        script = _unlinked(installer / 'setup_workspace_macos.py')
        argv = [sys.executable, str(script), '--install-root', str(root), '--work-disk-gib', str(disk_gib), '--yes']
    else:
        raise RuntimeError('Automatic sandbox provisioning is currently supported on Windows/WSL2 and macOS/Lima.')
    if not script.is_file(): raise FileNotFoundError('The matching workspace installer is missing.')
    env = dict(os.environ, PANDORA_AGENT_PROFILE=identifier, PANDORA_STATION_HOME=str(store.home))
    return argv, env


_INSTALLER_IDLE_SECONDS = 15.0


def _installer_output_lines(stream):
    """Read Windows pipe bytes without BufferedReader's line iterator.

    A redirected WinPS/WSL stream can trigger a Python 3.13 buffered-reader
    error. Keep byte framing here; _installer_line handles mixed encodings.
    """
    pending = b''
    while chunk := os.read(stream.fileno(), 16384):
        rows = (pending + chunk).split(b'\n')
        pending = rows.pop()
        for row in rows:
            yield row + b'\n'
    if pending:
        yield pending


def _run_installer(argv, env, progress):
    tail = deque(maxlen=20)
    with subprocess.Popen(argv, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, bufsize=0,
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0)) as process:
        events = queue.SimpleQueue()
        def read_output():
            try:
                for raw in _installer_output_lines(process.stdout): events.put(('line', raw))
            except (OSError, ValueError) as error:
                events.put(('error', error))
            finally: events.put(('eof', None))
        reader = threading.Thread(target=read_output, name='WorkspaceInstallerOutput', daemon=True)
        reader.start()
        started = last_message = time.monotonic(); ended = False
        while not (ended and process.poll() is not None):
            try:
                kind, value = events.get(timeout=min(1.0, _INSTALLER_IDLE_SECONDS))
            except queue.Empty:
                now = time.monotonic()
                if process.poll() is None and now - last_message >= _INSTALLER_IDLE_SECONDS:
                    elapsed = int(now - started)
                    progress(f'Workspace setup is still running ({elapsed // 60}m {elapsed % 60:02d}s elapsed). '
                             'Waiting for the next installer message.')
                    last_message = now
                continue
            if kind == 'eof': ended = True
            elif kind == 'error':
                if process.poll() is None:
                    process.terminate()
                    try: process.wait(timeout=10)
                    except subprocess.TimeoutExpired: process.kill(); process.wait()
                raise RuntimeError('The installer output stream could not be read. '
                                   'Setup stopped; use Set up sandbox to resume.') from value
            else:
                line = _installer_line(value)
                if line:
                    tail.append(line); progress(line); last_message = time.monotonic()
        reader.join(timeout=1)
        if process.wait(): raise RuntimeError('Workspace setup did not finish. ' + '\n'.join(tail))


def _installer_line(raw):
    """PowerShell/native WSL can mix UTF-8, legacy codepages and UTF-16 lines."""
    import locale
    if raw.count(b'\x00') > max(1, len(raw) // 6) or raw.startswith((b'\xff\xfe', b'\xfe\xff')):
        # WinPS5 can forward a native UTF-16 body with its own byte-oriented
        # CRLF terminator. Decoding that CRLF as a UTF-16 code unit creates
        # U+0A0D instead of a newline (and can break a legacy console printer).
        if raw.endswith(b'\r\n'): raw = raw[:-2]
        # Binary readline splits on LF, leaving its UTF-16 trailing NUL for the
        # following line. Reassemble that framing before decoding the content.
        if raw.startswith(b'\x00'): raw = raw[1:]
        if len(raw) % 2: raw += b'\x00'
        encoding = 'utf-16' if raw.startswith((b'\xff\xfe', b'\xfe\xff')) else 'utf-16-le'
        value = raw.decode(encoding, 'replace')
    else:
        try: value = raw.decode('utf8')
        except UnicodeDecodeError:
            encoding = locale.getpreferredencoding(False)
            value = raw.decode('cp1252' if encoding.lower().replace('-', '') == 'utf8' else encoding, 'replace')
    return value.replace('\x00', '').strip()


def _owned_config(store, identifier):
    """A profile UUID and matching receipt bind this operation to one new VM."""
    p = store.get(identifier); data = _unlinked(p['data_root'])
    receipt = json.loads(_unlinked(data / 'install/workspace.json').read_text('utf8'))
    config = json.loads(_unlinked(data / 'local_vm/config.json').read_text('utf8'))
    if (receipt.get('profile_id') != identifier or receipt.get('state') != 'verified'
            or Path(receipt.get('install_root', '')).resolve() != store.app_root.resolve()
            or receipt.get('distro') != config.get('distro') or not _is_uuid(receipt.get('instance_id'))
            or config.get('backend') not in {'wsl2', 'lima'} or config.get('location') != 'this_pc'):
        raise PermissionError('Workspace setup did not produce a matching, verified profile receipt.')
    # Never restore into a workspace bound to another profile, even if a copied
    # configuration happens to name a valid VM on this machine.
    for other in store.list_profiles():
        if other['id'] == identifier: continue
        path = _unlinked(Path(other['data_root']) / 'local_vm/config.json')
        if not path.is_file(): continue
        value = json.loads(path.read_text('utf8'))
        if value.get('backend') == config['backend'] and value.get('distro') == config['distro']:
            raise PermissionError('This VM is already used by another agent profile.')
    return config, receipt


def _send_restore(config, receipt, folder, rows, progress):
    from .workspace_backend import local_operator_argv
    helper = _unlinked(Path(__file__).with_name('profile_workspace_restore.py'))
    digest = hashlib.sha256(json.dumps(rows, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    request = {'instance_id': receipt['instance_id'], 'inventory_sha256': digest, 'files': rows}
    argv = local_operator_argv(config, ['/usr/bin/python3', '-I', '-c', helper.read_text('utf8')])
    progress('Restoring verified files into this agent’s dedicated sandbox…')
    # Output is deliberately tiny and stderr is a file, avoiding pipe deadlocks
    # while large scenes stream into stdin without a second host archive copy.
    with tempfile.TemporaryFile() as errors, tempfile.TemporaryFile() as output:
        with subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=output, stderr=errors,
                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0)) as proc:
            try:
                proc.stdin.write(json.dumps(request, separators=(',', ':')).encode() + b'\n')
                with tarfile.open(fileobj=proc.stdin, mode='w|') as tar:
                    for i, row in enumerate(rows):
                        path = _unlinked(Path(folder) / 'sandbox_restore' / row['path'])
                        info = tarfile.TarInfo(row['path']); info.size = row['bytes']; info.mode = 0o600
                        with path.open('rb') as stream: tar.addfile(info, stream)
                        if i % 20 == 0: progress(f'Sandbox: {i + 1}/{len(rows)} files sent')
                proc.stdin.close()
                code = proc.wait()
            except BaseException:
                proc.stdin.close()
                if proc.poll() is None: proc.terminate(); proc.wait()
                errors.seek(0)
                diagnostic = errors.read(4096).decode('utf8', 'replace')
                if diagnostic: raise RuntimeError('Sandbox restore stopped: ' + diagnostic)
                raise
        errors.seek(0)
        if code: raise RuntimeError('Sandbox restore failed: ' + errors.read(4096).decode('utf8', 'replace'))
        output.seek(0); result = json.loads(output.read(65536))
    if (result.get('ok') is not True or result.get('inventory_sha256') != digest
            or result.get('instance_id') != receipt['instance_id'] or result.get('files') != len(rows)
            or result.get('bytes') != sum(r['bytes'] for r in rows)):
        raise RuntimeError('Sandbox restore returned an incomplete verification receipt.')
    return result


def prepare_profile_workspace(store, identifier, *, disk_gib=32, approve_software=False, progress=None):
    """Provision on explicit UI approval. Existing/active profiles stay untouched."""
    if not approve_software:
        raise PermissionError('Approve local VM and runtime software installation first. No AI models are downloaded.')
    progress = progress or (lambda message: None)
    profile = store.get(identifier)
    if profile.get('legacy') or profile.get('sandbox_state') not in {'not_configured', 'restore_pending', 'setup_incomplete'}:
        raise ValueError('This agent already has a sandbox; setup does not replace existing work.')
    data = _unlinked(profile['data_root']); folder = data.parent
    with ProfileLease(data):
        rows, session = restore_inventory(folder, required=profile.get('sandbox_state') == 'restore_pending')
        needed = sum(r['bytes'] for r in rows)
        if needed + 1024**3 > disk_gib * 1024**3:
            raise ValueError('Choose a larger workspace disk to fit the imported files and working space.')
        argv, env = setup_command(store, identifier, disk_gib)
        receipt_path = data / 'install/workspace.json'
        saved_receipt = json.loads(receipt_path.read_text('utf8')) if receipt_path.exists() else {}
        if saved_receipt.get('state') != 'verified':
            progress('Installing this profile’s separate VM and tools; no model weights are downloaded…')
            _run_installer(argv, env, progress)
        config, receipt = _owned_config(store, identifier)
        config_path = data / 'local_vm/config.json'
        config.update(executor_available=False, collaboration_enabled=False)
        _write(config_path, config)
        try:
            verified = _send_restore(config, receipt, folder, rows, progress) if rows else None
            # Publish the restore receipt before making the workspace available.
            # A failed receipt write must leave this import retryable.
            if verified: _write(folder / 'sandbox_restore_receipt.json', verified)
            if session: config['task_session_id'] = session
            config['executor_available'] = True
            _write(config_path, config)
            result = {**profile, 'format': FORMAT, 'version': VERSION, 'sandbox_state': 'ready',
                      'restore_review_required': True, 'sandbox_instance': receipt['instance_id']}
            result.pop('data_root', None); result.pop('legacy', None)
            _write(folder / 'profile.json', result)
        except BaseException:
            config['executor_available'] = False
            _write(config_path, config)
            raise
        progress('Sandbox ready. Saved tasks remain paused until you choose to resume them.')
        return store.get(identifier)
