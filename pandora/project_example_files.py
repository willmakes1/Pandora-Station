"""Operator-selected project files over the owned WSL2/Lima transport.

The fixed helper copies selected content unchanged. Original source paths restore
only through the ordinary admission/CAS fence. It never scans personal content,
executes project code or uses a peer VM.
"""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tarfile
import tempfile
import uuid

from .project_example_guest import relative, selection, validate_rows, MAX_MANIFEST

_BOOTSTRAP = ("import sys,json; p=json.loads(sys.stdin.buffer.readline(67108865)); "
              "n={'__name__':'pandora_project_example_transfer'}; "
              "exec(compile(p['helper'],'pandora_project_example_transfer','exec'),n); "
              "n['main'](p['request'])")


class WorkspaceRestoreError(RuntimeError):
    """A partial/uncertain import must retain confirmed and unresolved paths."""
    def __init__(self, message, receipt):
        super().__init__(message)
        self.receipt = receipt


def _hash(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _configuration(memory, config_path=None):
    from .owner_facts import catalog_root
    from .vm_workspace_cleanup import _config
    path = config_path or catalog_root(memory)/'local_vm/config.json'
    config = _config(path)
    session = config.get('task_session_id')
    if not isinstance(session, str) or str(uuid.UUID(session)) != session:
        raise ValueError('Set up this agent workspace before transferring project files.')
    instance = config.get('_cleanup_install_instance')
    if not instance:
        raise ValueError('The local workspace needs a verified installation receipt.')
    return config, {'session_id': session, 'instance_id': instance}


@contextmanager
def _process(memory, request, config_path=None):
    from .agent_profiles import _unlinked
    from .workspace_backend import local_operator_argv
    config, scope = _configuration(memory, config_path)
    for key in ('session_id', 'instance_id'):
        if request.get('expected_' + key, scope[key]) != scope[key]:
            raise ValueError('Workspace identity changed during project transfer.')
    helper = _unlinked(Path(__file__).with_name('project_example_guest.py'))
    payload = json.dumps({'helper': helper.read_text('utf8'), 'request': {**request, **scope}},
                         ensure_ascii=True).encode('ascii') + b'\n'
    if len(payload) > MAX_MANIFEST:
        raise ValueError('Project transfer metadata exceeds the supported size.')
    argv = local_operator_argv(config, ['/usr/bin/python3', '-I', '-c', _BOOTSTRAP])
    with tempfile.TemporaryFile() as errors, subprocess.Popen(argv, stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=errors,
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0)) as process:
        try:
            process.stdin.write(payload)
            process.stdin.flush()
            yield process
            if process.stdin and not process.stdin.closed:
                process.stdin.close()
            if process.wait(timeout=120):
                errors.seek(0)
                raise RuntimeError('Project transfer failed: ' + errors.read(4096).decode('utf8', 'replace'))
        except (BrokenPipeError, EOFError) as exc:
            errors.seek(0)
            raise RuntimeError('Project transfer did not finish: ' + errors.read(4096).decode('utf8', 'replace')) from exc
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()


def _json_line(stream):
    line = stream.readline(MAX_MANIFEST + 1)
    if not line or len(line) > MAX_MANIFEST or not line.endswith(b'\n'):
        raise EOFError('Incomplete project transfer response.')
    value = json.loads(line)
    if not isinstance(value, dict) or value.get('ok') is not True:
        raise ValueError('Invalid project transfer response.')
    return value


def inventory_workspace(memory, *, paths, config_path=None):
    """No default sweep: each file or folder must be selected by the caller."""
    if not isinstance(paths, list) or not paths:
        return {'files': [], 'snapshot': hashlib.sha256(b'[]').hexdigest(), 'session_id': None}
    for path in paths:
        selection(path)
    config, scope = _configuration(memory, config_path)
    with _process(memory, {'mode': 'inventory', 'paths': list(dict.fromkeys(paths))}, config_path) as process:
        process.stdin.close()
        result = _json_line(process.stdout)
        if process.stdout.read(1):
            raise ValueError('Unexpected trailing project inventory data.')
    rows = validate_rows(result.get('files'), scope['session_id'])
    snapshot = hashlib.sha256(json.dumps(rows, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    return {'files': [{**row, 'id': 'vm:' + row['relative'], 'name': row['path'], 'area': 'vm',
                      'default_selected': True} for row in rows],
            'snapshot': snapshot, 'session_id': scope['session_id']}


def _transfer_rows(rows, *, any_paths=False):
    result = []
    for row in rows:
        result.append({key: row[key] for key in ('relative', 'path', 'bytes', 'sha256', 'mode', 'session_id') if key in row})
    return validate_rows(result, any_paths=any_paths)


def stage_workspace_files(memory, rows, destination, *, config_path=None):
    """Verified immutable host staging, never a VM mutation."""
    from .agent_profiles import _unlinked
    selected = _transfer_rows(rows)
    if not selected:
        return []
    _, scope = _configuration(memory, config_path)
    validate_rows(selected, scope['session_id'])
    destination = _unlinked(Path(destination).absolute())
    from .agent_archive import _require_space
    _require_space(destination, sum(row['bytes'] for row in selected))
    destination.mkdir(parents=True, exist_ok=False)
    expected = {row['relative']: row for row in selected}
    seen = set()
    with _process(memory, {'mode': 'export', 'files': selected}, config_path) as process:
        process.stdin.close()
        header = _json_line(process.stdout)
        if header.get('files') != selected:
            raise ValueError('Workspace export inventory changed.')
        with tarfile.open(fileobj=process.stdout, mode='r|') as archive:
            for item in archive:
                parts = relative(item.name).parts
                row = expected.get(item.name)
                if row is None or item.name in seen or not item.isfile() or item.size != row['bytes']:
                    raise ValueError('Unexpected, linked or incomplete workspace export file.')
                target = _unlinked(destination.joinpath(*parts))
                target.parent.mkdir(parents=True, exist_ok=True)
                digest, count = hashlib.sha256(), 0
                with archive.extractfile(item) as src, target.open('xb') as out:
                    while chunk := src.read(1024**2):
                        count += len(chunk)
                        if count > row['bytes']:
                            raise ValueError('Workspace file exceeds its declared size.')
                        out.write(chunk)
                        digest.update(chunk)
                if count != row['bytes'] or digest.hexdigest() != row['sha256']:
                    raise ValueError('Workspace file changed during transfer; refresh the inventory.')
                seen.add(item.name)
        while process.stdout.read(1024**2):
            pass
    if seen != set(expected):
        raise ValueError('Workspace export ended before all files arrived.')
    return [{**row, 'source_path': str(destination.joinpath(*relative(row['relative']).parts)),
             'archive_path': 'files/vm/' + row['relative']} for row in rows]


def install_workspace_files(memory, root, rows, *, config_path=None, identifier=None):
    """Copy reviewed package files to a new /data namespace; execute nothing."""
    from .agent_profiles import _unlinked
    root = _unlinked(Path(root).absolute())
    selected = _transfer_rows(rows, any_paths=True)
    if not selected:
        return {'ok': True, 'files': 0, 'executed': False, 'paths': {}}
    identifier = identifier or str(uuid.uuid4())
    if str(uuid.UUID(identifier)) != identifier:
        raise ValueError('Invalid project example import identity.')
    sources = []
    for row, record in zip(rows, selected):
        if row.get('source_path'):
            path = _unlinked(Path(row['source_path']).absolute())
        else:
            path = _unlinked(root.joinpath(*relative(row['archive_path']).parts))
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError('Imported file must stay inside the reviewed package folder.')
        if path.stat().st_size != record['bytes'] or _hash(path) != record['sha256']:
            raise ValueError('Imported project file changed since review.')
        sources.append(path)
    with _process(memory, {'mode': 'import', 'files': selected, 'identifier': identifier}, config_path) as process:
        with tarfile.open(fileobj=process.stdin, mode='w|') as archive:
            for path, record in zip(sources, selected):
                item = tarfile.TarInfo(record['relative'])
                item.size, item.mode = record['bytes'], record.get('mode', 0o600)
                with path.open('rb') as stream:
                    archive.addfile(item, stream)
                if path.stat().st_size != record['bytes'] or _hash(path) != record['sha256']:
                    raise ValueError('A staged project file changed during transfer.')
        process.stdin.close()
        result = _json_line(process.stdout)
        if process.stdout.read(1):
            raise ValueError('Unexpected trailing import receipt data.')
    if result.get('files') != len(selected) or result.get('executed') is not False:
        raise ValueError('Invalid project import receipt.')
    return result


def _control(memory, request, config_path=None):
    with _process(memory, request, config_path) as process:
        process.stdin.close()
        value = _json_line(process.stdout)
        if process.stdout.read(1):
            raise ValueError('Unexpected trailing resource control data.')
    return value


def _project_client(config, scope):
    from .peer_work import SandboxClient, WorkRemote
    from .project_client import ProjectClient
    from .workspace_backend import local_operator_argv
    # Build the owned local endpoint rather than accepting an arbitrary peer
    # argv or invoking runtime synchronization while another agent is active.
    argv = local_operator_argv(config, ['/bin/sh', '/opt/mini-harley/local_workspace_entry.sh'])
    return ProjectClient(SandboxClient(WorkRemote(argv, timeout=None), session_id=scope['session_id']))


def restore_workspace_paths(memory, root, rows, imported_root, *, config_path=None):
    """Restore exact VM resource names, inertly, with conflicts never overwritten.

    All package files remain in their isolated imported folder as well. Source
    saves use the existing admission/CAS fence, so an active source operation
    aborts this import rather than racing its workspace snapshot.
    """
    from .agent_profiles import _unlinked
    from .project_contract import validate_project
    root = _unlinked(Path(root).absolute())
    selected, sources = [], {}
    for row in rows:
        archived = row['archive_path']
        relative(archived)
        if not archived.startswith(('files/vm/work/', 'files/vm/data/')):
            continue
        name = archived.removeprefix('files/vm/')
        record = {k: row[k] for k in ('bytes', 'sha256', 'mode') if k in row}
        record.update(relative=name, path='/' + name)
        selected.append(record)
        source = _unlinked(Path(row.get('source_path') or root/archived).absolute())
        if not source.is_relative_to(root) or not source.is_file():
            raise ValueError('Restored source must remain inside the reviewed package.')
        if source.stat().st_size != record['bytes'] or _hash(source) != record['sha256']:
            raise ValueError('Restored source changed since review.')
        if name.startswith('work/'):
            from .project_contract import MAX_SOURCE_BYTES
            if record['bytes'] > MAX_SOURCE_BYTES:
                raise ValueError('Imported text source exceeds the workspace file limit.')
            content = source.read_bytes().decode('utf8')
            if hashlib.sha256(content.encode('utf8')).hexdigest() != record['sha256']:
                raise ValueError('Restored source changed while being read.')
            validate_project({'mode': 'save', 'project_path': '', 'path': name.removeprefix('work/'),
                'content': content, 'expected_sha256': 'new'})
            sources[name] = content
    validate_rows(selected)
    if not selected:
        return {'ok': True, 'files': 0, 'restored': [], 'executed': False, 'paths': {}}
    config, scope = _configuration(memory, config_path)
    expected = {'expected_' + key: value for key, value in scope.items()}
    preflight = _control(memory, {'mode': 'targets', 'files': selected, **expected}, config_path)
    statuses = {r['relative']: r['status'] for r in preflight['targets']}
    if set(statuses) != {r['relative'] for r in selected} or any(v not in {'new', 'identical', 'conflict'} for v in statuses.values()):
        raise ValueError('Incomplete resource conflict inspection.')
    conflicts = [name for name, value in statuses.items() if value == 'conflict']
    if conflicts:
        raise FileExistsError('Different workspace files already exist: ' + ', '.join('/' + name for name in conflicts))
    client = _project_client(config, scope) if sources else None
    if client is not None and client.session_id != scope['session_id']:
        raise ValueError('Workspace session changed before resource restoration.')
    restored, unverified = [], []
    try:
        for row in selected:
            name = row['relative']
            if not name.startswith('work/'): continue
            if statuses[name] == 'new':
                unverified = ['/' + name]
                receipt = client.save('', name.removeprefix('work/'), sources[name], expected_sha256='new')
                if (receipt.get('ok') is not True or receipt.get('code_executed') is not False
                        or receipt.get('file', {}).get('sha256') != row['sha256']):
                    raise RuntimeError('Source restoration did not return a verified inert save receipt.')
            restored.append({'path': '/' + name, 'status': 'created' if statuses[name] == 'new' else 'identical'})
            unverified = []
        data = [r for r in selected if r['relative'].startswith('data/')]
        if data:
            unverified = ['/' + r['relative'] for r in data]
            result = _control(memory, {'mode': 'restore_data', 'files': data, 'imported_root': imported_root, **expected}, config_path)
            if result.get('files') != len(data) or result.get('executed') is not False:
                raise RuntimeError('Data restoration did not return a verified inert receipt.')
            restored.extend(result['restored'])
            unverified = []
        # Catch concurrent changes before the caller installs any definitions.
        unverified = ['/' + r['relative'] for r in selected]
        final = _control(memory, {'mode': 'targets', 'files': selected, **expected}, config_path)
        if ({r['relative'] for r in final['targets']} != set(statuses)
                or any(r['status'] != 'identical' for r in final['targets'])):
            raise RuntimeError('Workspace resources changed during import; definitions were not activated.')
    except Exception as exc:
        confirmed = {r['path'] for r in restored}
        raise WorkspaceRestoreError(str(exc), {'ok': False, 'restored': restored,
            'unverified': unverified, 'pending': ['/' + r['relative'] for r in selected
                if '/' + r['relative'] not in confirmed | set(unverified)], 'executed': False}) from exc
    return {'ok': True, 'files': len(selected), 'restored': restored, 'executed': False,
            'paths': {'/' + r['relative']: '/' + r['relative'] for r in selected}}
