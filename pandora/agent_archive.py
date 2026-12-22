"""Verified private agent archives; never public Harness packages.

Host writers must be stopped. Locks reject a running profile/graph. A configured
sandbox requires an operator snapshot, never a silently incomplete backup.
"""
from __future__ import annotations
from contextlib import ExitStack
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
import platform
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import uuid
import unicodedata
import zipfile
from .agent_profiles import ProfileLease, _unlinked, _write, FORMAT as PROFILE_FORMAT
from .ram_memory import checkpoint_maintenance, rebind_backup_identity_after_restore

FORMAT = 'pandora-agent-archive'
VERSION = 1
MAX_ENTRIES = 200_000
MAX_MANIFEST = 64 * 1024**2
MAX_ARCHIVE_BYTES = 1024**4
EXCLUDED_ROOTS = frozenset({'models', 'runtime', 'runtimes', 'runtime_sessions', 'dependency_cache',
    'maintenance', 'recovery', 'install', 'local_vm', 'workspace_vm', 'private_integrations',
    'browser_profiles', 'browser_sessions', 'cookies', '__pycache__', 'configuration_mirror', 'visual_history'})
EXCLUDED_NAMES = frozenset({'.profile.lock', 'writer.lock', '.env', '.env.local',
    'id_rsa', 'id_ed25519', 'credentials.json', 'secrets.json', 'cookies.sqlite',
    'login data', 'key4.db', 'cert9.db'})
SECRET_KEYS = frozenset({'password', 'smtp_password', 'api_key', 'access_token',
    'refresh_token', 'client_secret', 'ssh_password', 'private_key', 'authorization'})
MUTABLE_PATH_JSON = frozenset({'settings.json', 'avatar_wardrobe.json', 'avatar_desktop.json',
    'research_workspace_links.json', 'avatar_revisions/active.json', 'designed_wardrobe/manifest.json'})


def _version(package):
    try: return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError: return None


def _path(name):
    if not isinstance(name, str) or not name or any(c in name for c in '\\:<>"|?*') or any(ord(c) < 32 for c in name):
        raise ValueError('Archive paths must be relative portable POSIX paths.')
    value = PurePosixPath(name)
    if value.is_absolute() or value.as_posix() != name or any(p in {'', '.', '..'} or p.endswith((' ', '.')) for p in value.parts):
        raise ValueError('Archive path traversal or ambiguous name rejected.')
    reserved = {'CON', 'PRN', 'AUX', 'NUL', *(f'COM{i}' for i in range(1, 10)), *(f'LPT{i}' for i in range(1, 10))}
    if any(p.split('.')[0].upper() in reserved for p in value.parts):
        raise ValueError('Archive contains a reserved filename.')
    return value


def _unique_json(data):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result: raise ValueError('Duplicate archive metadata field.')
            result[key] = value
        return result
    return json.loads(data, object_pairs_hook=pairs)


def _require_space(path, size):
    parent = _unlinked(path)
    while not parent.exists(): parent = parent.parent
    if shutil.disk_usage(parent).free < size + 256 * 1024**2:
        raise OSError('Insufficient free disk space for a complete agent archive operation.')


def _pending_snapshot(profile, root):
    """An imported, not-yet-connected guest is still part of this private agent."""
    if profile.get('sandbox_state') != 'restore_pending': return None
    saved = _unlinked(root.parent / 'restore_manifest.json')
    if not saved.is_file() or saved.stat().st_size > MAX_MANIFEST:
        raise ValueError('Pending sandbox restore metadata is missing or invalid.')
    manifest = _unique_json(saved.read_bytes())
    snapshot = manifest.get('sandbox', {})
    if snapshot.get('format') != 'pandora-workspace-snapshot' or snapshot.get('version') != 1:
        raise ValueError('Pending sandbox restore has no verified complete snapshot.')
    guest = _unlinked(root.parent / 'sandbox_restore')
    if not guest.is_dir(): raise ValueError('Pending sandbox restore files are missing.')
    expected = {row['path'][8:]: row for row in manifest.get('files', []) if row['path'].startswith('sandbox/')}
    actual = dict(_walk(guest))
    if set(actual) != set(expected): raise ValueError('Pending sandbox restore inventory changed.')
    for name, path in actual.items():
        row = expected[name]
        with path.open('rb') as stream: digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        if path.stat().st_size != row['bytes'] or digest != row['sha256']:
            raise ValueError('Pending sandbox restore checksum failed.')
    return {**snapshot, 'root': guest}


def _excluded(relative):
    # Archives move between case-sensitive and case-insensitive filesystems.
    # An alternate-case name must never restore the same private connection or
    # machine configuration that its canonical spelling excludes on Windows.
    relative = relative.casefold()
    parts = PurePosixPath(relative).parts
    # Explicit project imports are opaque reviewed artifacts, not connection
    # settings. Keep their payload intact so its own manifest remains valid.
    if (len(parts) >= 4 and parts[0] == 'project_examples' and parts[2] == 'files'
            and re.fullmatch(r'[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}', parts[1])):
        _path(relative)
        return False
    if parts[0] in EXCLUDED_ROOTS or any(p in EXCLUDED_NAMES for p in parts): return True
    return relative in {'collaboration/pc_config.json', 'collaboration/mini_config.json',
        'website_publisher/service.json', 'website_publisher/service.lock'} or any(p.startswith('.env.') for p in parts)


def _walk(root, *, host=False):
    root = _unlinked(root)
    if not root.exists(): return
    def unreadable(error):
        raise error  # os.walk otherwise silently skips unreadable subtrees.
    for base, folders, files in os.walk(root, followlinks=False, onerror=unreadable):
        folder = Path(base)
        for child in list(folders):
            path = folder / child
            if host and _excluded(path.relative_to(root).as_posix()):
                folders.remove(child)
                continue
            _unlinked(path)
        for child in sorted(files):
            path = folder / child; relative = path.relative_to(root).as_posix()
            if host and _excluded(relative): continue
            _unlinked(path)
            _path(relative)
            if not stat.S_ISREG(path.stat().st_mode): raise ValueError('Only ordinary files can be backed up.')
            yield relative, path


def _scrub_settings(value):
    if isinstance(value, dict):
        return {k: _scrub_settings(v) for k, v in value.items() if k.casefold() not in SECRET_KEYS}
    if isinstance(value, list): return [_scrub_settings(v) for v in value]
    return value


def _import_memory_pool(source_pool, graph_bytes=0):
    """Destination-sized disk cache; source RAM preferences are not allocations.

    Normal graph initialization needs more than the portable restore worker's
    small batch cache. Leave room for models and the OS, and never re-enable a
    source machine's RAM-only graph simply because its archive was imported.
    """
    from .system_resources import system_resources
    try:
        resources = system_resources()
    except (OSError, ValueError):
        resources = {}
    mib = 1024**2
    total = resources.get('total_bytes')
    available = resources.get('available_bytes_at_capture')
    total = total // mib if type(total) is int and total > 0 else None
    available = available // mib if type(available) is int and available > 0 else None
    ceilings = [4096]
    if total is not None:
        ceilings.append(max(1024, total // 16))
    if available is not None:
        ceilings.append(available // 4)
    if total is None or available is None:
        ceilings.append(1024)  # Public import default when host measurements are incomplete.
    preferred = source_pool if type(source_pool) is int and 64 <= source_pool <= 65536 else 0
    graph_mib = (graph_bytes + mib - 1) // mib if type(graph_bytes) is int and graph_bytes > 0 else 0
    target = max(1024, preferred, graph_mib * 2)
    # Operator-requested default floor; explicit manual smaller settings remain
    # supported by MemoryStore. This is a cache ceiling, not preallocated RAM.
    return max(1024, min(target, *ceilings) // 64 * 64)


def _restore_settings(value, *, graph_bytes=0):
    value = _scrub_settings(value)
    # The source machine's RAM budget may exceed the destination's entire RAM.
    # Keep it as reviewable metadata, never as a first-launch allocation. The
    # graph restore materializes the latest RAM checkpoint as a disk database.
    value['imported_memory_preferences'] = {
        key: value[key] for key in ('memory_ram_enabled', 'memory_buffer_pool_mib',
                                   'memory_ram_checkpoint_seconds') if key in value
    }
    source_pool = value.get('memory_buffer_pool_mib')
    value['memory_ram_enabled'] = False
    value['memory_buffer_pool_mib'] = _import_memory_pool(source_pool, graph_bytes)
    for key in ('agent_web_access_enabled', 'agent_web_interaction_enabled',
                'agent_web_allow_all_domains',
                'autonomous_decisions', 'reflection_enabled', 'owner_email_enabled',
                'email_owner_enabled', 'collaboration_enabled', 'desktop_control_enabled'):
        if key in value: value[key] = False
    value['operator_activity_hold'] = 'Imported agent: review connections and resume work when ready.'
    for key in ('asr_path', 'tts_python', 'kokoro_python', 'cosyvoice_repo',
                'asr_cuda_library_path', 'reference_path', 'voxcpm_adapter_path'):
        if key in value: value[key] = ''
    return value


def _rebase_json(value, previous_root, new_root):
    """Remap whole owned-path values only; never rewrite prose or executable source."""
    if isinstance(value, dict): return {k: _rebase_json(v, previous_root, new_root) for k, v in value.items()}
    if isinstance(value, list): return [_rebase_json(v, previous_root, new_root) for v in value]
    if not isinstance(value, str) or any(c in value for c in '\r\n\0'): return value
    old = str(previous_root).replace('\\', '/').rstrip('/')
    current = value.replace('\\', '/')
    windows = bool(re.match(r'^[A-Za-z]:/', old))
    compared = current.casefold() if windows else current
    prefix = old.casefold() if windows else old
    if compared == prefix: return str(new_root)
    if old and compared.startswith(prefix + '/'):
        suffix = current[len(old) + 1:]
        try: parts = _path(suffix).parts
        except ValueError: return value
        return str(Path(new_root).joinpath(*parts))
    return value


def _rebase_settings(value, manifest, new_root, shared_root):
    """Resolve excluded cache locators separately from restored personal files.

    Only installed destination assets are reused. Foreign runtime binaries and
    missing cache entries are left unset for setup; weights are never copied.
    """
    if isinstance(value, dict):
        return {k: _rebase_settings(v, manifest, new_root, shared_root) for k, v in value.items()}
    if isinstance(value, list):
        return [_rebase_settings(v, manifest, new_root, shared_root) for v in value]
    if not isinstance(value, str) or any(c in value for c in '\r\n\0'):
        return value
    source_data = manifest.get('source_data_root', '')
    source_shared = manifest.get('source_shared_data_root', source_data)
    current = value.replace('\\', '/')
    for previous in (source_shared, source_data):
        old = str(previous).replace('\\', '/').rstrip('/')
        windows = bool(re.match(r'^[A-Za-z]:/', old))
        compared, prefix = (current.casefold(), old.casefold()) if windows else (current, old)
        if not old or not compared.startswith(prefix + '/'):
            continue
        try: parts = _path(current[len(old) + 1:]).parts
        except ValueError: continue
        if parts[0] not in EXCLUDED_ROOTS:
            continue
        if parts[0] not in {'models', 'runtime', 'runtimes', 'dependency_cache'}:
            return ''
        if parts[0] != 'models' and (
                manifest.get('source_platform') != platform.system() or
                manifest.get('source_architecture') != platform.machine()):
            return ''
        try:
            candidate = _unlinked(Path(shared_root).joinpath(*parts))
            return str(candidate) if candidate.exists() else ''
        except (OSError, ValueError):
            return ''
    return _rebase_json(value, source_data, new_root)


def _rebase_graph(root, previous_root, progress):
    """Adapt mutable graph locators in the *new* restored database only.

    Historical messages, evidence, skill code, revision hashes and immutable
    receipts stay byte-for-byte unchanged. No existing agent database is opened.
    """
    from .archive_graph_restore import rebase_graph
    return rebase_graph(root, previous_root, _rebase_json, progress)


def export_archive(store, profile_id, destination, *, sandbox_snapshot=None, progress=None):
    """Atomically archive owned state; callable guest providers run under host locks.

    Provider yields {'format':'pandora-workspace-snapshot','version':1,'root':path}.
    Payload remains inactive on import until sandbox restoration is verified.
    """
    progress = progress or (lambda message: None)
    profile = store.get(profile_id)
    root = _unlinked(profile['data_root']); target = _unlinked(destination)
    if target.exists(): raise FileExistsError('Choose a new backup filename; backups are never overwritten.')
    if target.is_relative_to(root): raise ValueError('Save the backup outside the agent data folder.')
    from . import __version__
    manifest = {'format': FORMAT, 'version': VERSION, 'created_at': datetime.now(timezone.utc).isoformat(),
        'name': profile['name'], 'application_version': __version__, 'kuzu_version': _version('kuzu'),
        'source_platform': platform.system(), 'source_architecture': platform.machine(),
        'private': True, 'encrypted': False, 'source_data_root': str(root),
        'source_shared_data_root': str(store.shared_data_root()),
        'excluded': sorted(EXCLUDED_ROOTS | EXCLUDED_NAMES),
        'credentials': 'OS credentials and active browser sessions excluded; reconnect after import.',
        'files': [], 'total_bytes': 0}
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + '.' + uuid.uuid4().hex + '.partial')
    try:
        with ExitStack() as stack:
            stack.enter_context(ProfileLease(root))
            # An interrupted restore may have provisioned a temporary VM with a
            # different session. The staged archive remains authoritative until
            # the profile commits the verified restore.
            profile = store.get(profile_id)
            staged = _pending_snapshot(profile, root)
            config_path = root / 'local_vm/config.json'
            needs_snapshot = staged is None and (config_path.exists() or profile.get('sandbox_state') == 'ready')
            if needs_snapshot and sandbox_snapshot is None:
                raise ValueError('This agent has a sandbox. A stopped-workspace snapshot is required for a complete backup.')
            stack.enter_context(checkpoint_maintenance(root / 'memory/pandora.kuzu'))
            from .website_publisher import website_archive_lock
            stack.enter_context(website_archive_lock(root))
            from .archive_graph_restore import portable_export_overlay
            overlay = stack.enter_context(portable_export_overlay(root, target.parent))
            snapshot = staged
            if snapshot is None:
                snapshot = stack.enter_context(sandbox_snapshot()) if callable(sandbox_snapshot) else sandbox_snapshot
            if needs_snapshot and snapshot is None:
                raise ValueError('The configured sandbox returned no snapshot. No backup was made.')
            groups = [('host', root, True)]
            if snapshot is not None:
                if snapshot.get('format') != 'pandora-workspace-snapshot' or snapshot.get('version') != 1:
                    raise ValueError('Unsupported sandbox snapshot.')
                guest_root = _unlinked(snapshot['root'])
                if not guest_root.is_dir(): raise ValueError('Sandbox snapshot files are unavailable.')
                if target.is_relative_to(guest_root):
                    raise ValueError('Save the backup outside the sandbox snapshot folder.')
                groups.append(('sandbox', guest_root, False))
            manifest['sandbox'] = {k: v for k, v in snapshot.items() if k != 'root'} if snapshot else {'state': 'not_configured'}
            if snapshot and staged is None and config_path.is_file():
                session = json.loads(config_path.read_text('utf8')).get('task_session_id')
                if not isinstance(session, str) or str(uuid.UUID(session)) != session:
                    raise ValueError('The sandbox session identity is invalid; no complete backup was made.')
                manifest['sandbox']['task_session_id'] = session
            inventory = [(prefix, host, relative, path)
                         for prefix, source_root, host in groups
                         for relative, path in _walk(source_root, host=host)
                         if not (host and overlay and relative.startswith('memory/ram_checkpoints/pandora.kuzu/'))]
            if overlay:
                inventory.extend(('host', True, relative, path) for relative, path in overlay.items())
            if len(inventory) > MAX_ENTRIES: raise ValueError('Backup inventory is too large.')
            raw_bytes = sum(path.stat().st_size for _, _, _, path in inventory)
            if raw_bytes > MAX_ARCHIVE_BYTES: raise ValueError('Backup exceeds 1 TiB.')
            _require_space(target.parent, raw_bytes + MAX_MANIFEST)
            with zipfile.ZipFile(temporary, 'x', zipfile.ZIP_DEFLATED, compresslevel=3, allowZip64=True) as archive:
                for prefix, host, relative, path in inventory:
                    before = path.stat(); name = prefix + '/' + relative
                    progress('Backing up ' + relative); digest = hashlib.sha256(); size = 0
                    with archive.open(name, 'w', force_zip64=True) as output:
                        if host and relative.casefold() == 'settings.json':
                            if before.st_size > 16 * 1024**2: raise ValueError('Settings file is unexpectedly large.')
                            body = json.dumps(_scrub_settings(json.loads(path.read_text('utf8'))), ensure_ascii=False).encode()
                            output.write(body); digest.update(body); size = len(body)
                        else:
                            with path.open('rb') as input_stream:
                                for chunk in iter(lambda: input_stream.read(1024**2), b''):
                                    output.write(chunk); digest.update(chunk); size += len(chunk)
                    after = path.stat()
                    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                        raise RuntimeError('A file changed during backup; close its writer and retry.')
                    manifest['files'].append({'path': name, 'bytes': size, 'sha256': digest.hexdigest()})
                    manifest['total_bytes'] += size
                    if manifest['total_bytes'] > MAX_ARCHIVE_BYTES: raise ValueError('Backup exceeds 1 TiB.')
                data = json.dumps(manifest, ensure_ascii=False, indent=2).encode()
                if len(data) > MAX_MANIFEST: raise ValueError('Backup manifest is too large.')
                archive.writestr('manifest.json', data)
            progress('Verifying backup…'); inspect_archive(temporary, verify=True)
            os.link(temporary, target)  # Atomic publication, never overwrite another backup.
        return manifest
    finally:
        temporary.unlink(missing_ok=True)


def inspect_archive(path, *, verify=False):
    """Inspect/hash without extracting or executing archive contents."""
    with zipfile.ZipFile(_unlinked(path)) as archive:
        entries = archive.infolist()
        if len(entries) > MAX_ENTRIES + 1: raise ValueError('Archive has too many files.')
        names = [entry.filename for entry in entries]
        name_set = set(names)
        portable_key = lambda name: unicodedata.normalize('NFC', name).casefold()
        if len(names) != len(set(portable_key(name) for name in names)):
            raise ValueError('Duplicate or case-colliding archive paths.')
        for entry in entries:
            _path(entry.filename); mode = entry.external_attr >> 16
            if entry.is_dir() or stat.S_ISLNK(mode) or stat.S_IFMT(mode) not in {0, stat.S_IFREG}:
                raise ValueError('Archive contains a link or non-file member.')
        if 'manifest.json' not in names or archive.getinfo('manifest.json').file_size > MAX_MANIFEST:
            raise ValueError('Missing or oversized private-agent manifest.')
        manifest = _unique_json(archive.read('manifest.json'))
        if not isinstance(manifest, dict) or manifest.get('format') != FORMAT or manifest.get('version') != VERSION or manifest.get('private') is not True:
            raise ValueError('This is not a supported private agent backup.')
        files = manifest.get('files')
        if not isinstance(files, list) or len(files) > MAX_ENTRIES: raise ValueError('Invalid archive inventory.')
        seen = set(); total = 0
        for row in files:
            if not isinstance(row, dict): raise ValueError('Invalid archive file record.')
            name = row.get('path'); parts = _path(name).parts
            if len(parts) < 2 or parts[0] not in {'host', 'sandbox'} or name in seen:
                raise ValueError('Invalid archive inventory path.')
            if parts[0] == 'host' and _excluded('/'.join(parts[1:])):
                raise ValueError('Archive attempts to restore machine configuration or credentials.')
            seen.add(name)
            if type(row.get('bytes')) is not int or row['bytes'] < 0 or not re.fullmatch(r'[a-f0-9]{64}', str(row.get('sha256', ''))):
                raise ValueError('Invalid archive integrity record.')
            if name not in name_set or archive.getinfo(name).file_size != row['bytes']:
                raise ValueError('Archive file size/inventory mismatch.')
            total += row['bytes']
            if total > MAX_ARCHIVE_BYTES: raise ValueError('Archive exceeds supported size.')
            if verify:
                digest = hashlib.sha256()
                with archive.open(name) as stream:
                    for chunk in iter(lambda: stream.read(1024**2), b''): digest.update(chunk)
                if digest.hexdigest() != row['sha256']: raise ValueError('Archive checksum mismatch: ' + name)
        if name_set != seen | {'manifest.json'} or total != manifest.get('total_bytes'):
            raise ValueError('Archive inventory is incomplete.')
        directories = {}; file_keys = {portable_key(name) for name in names}
        for name in names:
            parent = PurePosixPath(name).parent
            while parent != PurePosixPath('.'):
                key = portable_key(parent.as_posix())
                previous = directories.setdefault(key, parent.as_posix())
                if previous != parent.as_posix() or key in file_keys:
                    raise ValueError('Archive contains conflicting directory/file paths.')
                parent = parent.parent
        sandbox = manifest.get('sandbox')
        if not isinstance(sandbox, dict): raise ValueError('Missing sandbox inventory status.')
        configured = sandbox.get('format') == 'pandora-workspace-snapshot' and sandbox.get('version') == 1
        if not configured and (sandbox != {'state':'not_configured'} or any(n.startswith('sandbox/') for n in names)):
            raise ValueError('Invalid sandbox inventory status.')
        if configured:
            guest = [row for row in files if row['path'].startswith('sandbox/')]
            for field, actual in (('files', len(guest)), ('bytes', sum(r['bytes'] for r in guest))):
                if field in sandbox and (type(sandbox[field]) is not int or sandbox[field] != actual):
                    raise ValueError('Sandbox inventory does not match the snapshot.')
        return manifest


def import_archive(store, path, name, *, progress=None):
    """Restore to a new inactive profile, never overwriting a live agent."""
    progress = progress or (lambda message: None)
    manifest = inspect_archive(path)
    if manifest.get('kuzu_version') and manifest['kuzu_version'] != _version('kuzu'):
        raise ValueError('This backup requires Kuzu ' + str(manifest['kuzu_version']) + '; install a compatible runtime first.')
    graph_bytes = sum(row['bytes'] for row in manifest['files'] if row['path'].startswith('host/memory/'))
    _require_space(store.home, manifest['total_bytes'] + 2 * graph_bytes)
    profile = store.create(name); folder = _unlinked(Path(profile['data_root']).parent)
    root = folder / 'data'; completed = False
    try:
        with ProfileLease(root), zipfile.ZipFile(_unlinked(path)) as archive:
            for row in manifest['files']:
                parts = _path(row['path']).parts
                base = root if parts[0] == 'host' else folder / 'sandbox_restore'
                output = _unlinked(base.joinpath(*parts[1:])); output.parent.mkdir(parents=True, exist_ok=True)
                progress('Restoring ' + '/'.join(parts[1:])); digest = hashlib.sha256(); written = 0
                with archive.open(row['path']) as source, output.open('xb') as destination:
                    for chunk in iter(lambda: source.read(1024**2), b''):
                        written += len(chunk)
                        if written > row['bytes']: raise ValueError('Archive expanded beyond its declared size.')
                        digest.update(chunk); destination.write(chunk)
                if written != row['bytes'] or digest.hexdigest() != row['sha256']:
                    raise ValueError('Archive integrity verification failed.')
                if parts[0] == 'host' and '/'.join(parts[1:]) in MUTABLE_PATH_JSON - {'settings.json'} and written <= 16 * 1024**2:
                    try: document = json.loads(output.read_text('utf8'))
                    except (ValueError, UnicodeError): document = None
                    if document is not None:
                        adapted = _rebase_json(document, manifest.get('source_data_root', ''), root)
                        if adapted != document: _write(output, adapted)
            settings = root / 'settings.json'
            value = json.loads(settings.read_text('utf8')) if settings.exists() else {}
            value = _rebase_settings(value, manifest, root, store.shared_data_root())
            native_bytes = sum(row['bytes'] for row in manifest['files']
                               if row['path'] == 'host/memory/pandora.kuzu')
            _write(settings, _restore_settings(value, graph_bytes=native_bytes))
            from .connectors import reset_imported_grants
            reset_imported_grants(root / 'connectors')
            from .archive_graph_validation import validate_imported_graph
            validate_imported_graph(root)
            rebind_backup_identity_after_restore(root / 'memory/pandora.kuzu')
            rebound = _rebase_graph(root, manifest.get('source_data_root', ''), progress)
            pending = manifest['sandbox'].get('format') == 'pandora-workspace-snapshot'
            if pending: (folder / 'sandbox_restore').mkdir(exist_ok=True)
            _write(folder / 'profile.json', {'format': PROFILE_FORMAT, 'version': 1, 'id': profile['id'],
                'name': profile['name'], 'sandbox_state': 'restore_pending' if pending else 'not_configured',
                'imported_application_version': manifest.get('application_version'), 'restore_review_required': True,
                'graph_paths_rebound': rebound})
            _write(folder / 'restore_manifest.json', manifest)
            completed = True
        return store.get(profile['id'])
    finally:
        if not completed:
            safe = _unlinked(folder); parent = _unlinked(store.home / 'profiles')
            if safe.parent != parent or safe.name != profile['id']:
                raise RuntimeError('Import cleanup path is outside the new profile.')
            shutil.rmtree(safe)
