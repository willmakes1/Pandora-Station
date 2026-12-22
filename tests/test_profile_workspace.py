"""Profile workspace isolation and streamed restore checks; no real VM launched."""
import hashlib
import io
import json
from pathlib import Path
import tarfile
import uuid

import pytest

from pandora.agent_profiles import ProfileStore, ProfileLease, _write
from pandora.profile_workspace import prepare_profile_workspace, restore_inventory, setup_command, _owned_config
from pandora.profile_workspace_restore import unpack_verified, inventory


@pytest.fixture
def store(tmp_path):
    root = tmp_path / 'app'; root.mkdir()
    for name in ('setup_workspace.ps1', 'setup_workspace_macos.py'):
        path = root / 'distribution/installer' / name
        path.parent.mkdir(parents=True, exist_ok=True); path.write_text('# fixed installer')
    return ProfileStore(root, tmp_path / 'profiles-home')


def payload(store):
    p = store.create('Imported agent'); folder = Path(p['data_root']).parent
    session = str(uuid.uuid4()); body = b'untouched binary geometry'
    name = f'data/sessions/{session}/model.blend'
    file = folder / 'sandbox_restore' / name; file.parent.mkdir(parents=True); file.write_bytes(body)
    row = {'path': name, 'bytes': len(body), 'sha256': hashlib.sha256(body).hexdigest()}
    _write(folder / 'restore_manifest.json', {'format': 'pandora-agent-archive', 'version': 1,
        'sandbox': {'task_session_id': session}, 'files': [{**row, 'path': 'sandbox/' + name}]})
    meta = json.loads((folder / 'profile.json').read_text()); meta['sandbox_state'] = 'restore_pending'
    _write(folder / 'profile.json', meta)
    return store.get(p['id']), row, body, session


def installed(store, p):
    root = Path(p['data_root']); instance = str(uuid.uuid4()); distro = 'PandoraWorkspace-' + instance[:8]
    _write(root / 'install/workspace.json', {'state': 'verified', 'instance_id': instance,
        'profile_id': p['id'], 'install_root': str(store.app_root), 'distro': distro})
    _write(root / 'local_vm/config.json', {'backend': 'wsl2', 'location': 'this_pc', 'distro': distro,
        'executor_available': True, 'collaboration_enabled': False, 'task_session_id': str(uuid.uuid4())})


def archive(row, body, *, link=False):
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode='w') as tar:
        item = tarfile.TarInfo(row['path']); item.size = len(body)
        if link: item.type = tarfile.SYMTYPE; item.linkname = '/etc/passwd'
        tar.addfile(item, None if link else io.BytesIO(body))
    stream.seek(0); return stream


def test_streamed_restore_checks_inventory_and_never_executes(tmp_path, store):
    p, row, body, session = payload(store)
    stage = tmp_path / 'stage'; stage.mkdir()
    assert unpack_verified(archive(row, body), [row], stage)['files'] == 1
    assert (stage / row['path']).read_bytes() == body
    for bad, content, linked in [({**row, 'path': 'data/../../escape'}, body, False),
                                 (row, body, True), (row, b'x' * len(body), False)]:
        dest = tmp_path / uuid.uuid4().hex; dest.mkdir()
        with pytest.raises(ValueError): unpack_verified(archive(bad, content, link=linked), [row], dest)
    with pytest.raises(ValueError): inventory([row, row])


def test_restore_refuses_payload_tampering_and_undeclared_files(store):
    p, row, body, session = payload(store); folder = Path(p['data_root']).parent
    assert restore_inventory(folder) == ([row], session)
    extra = folder / 'sandbox_restore/data/extra'; extra.write_text('not archived')
    with pytest.raises(ValueError, match='undeclared'): restore_inventory(folder)
    extra.unlink()
    (folder / 'sandbox_restore' / row['path']).write_bytes(b'changed')
    with pytest.raises(ValueError, match='changed'): restore_inventory(folder)


def test_installer_routes_profile_env_without_changing_selection(store):
    p = store.create('New agent'); before = store.selected_id()
    for platform, script in [('win32', 'setup_workspace.ps1'), ('darwin', 'setup_workspace_macos.py')]:
        argv, env = setup_command(store, p['id'], 64, platform_name=platform)
        assert any(arg.endswith(script) for arg in argv)
        assert env['PANDORA_AGENT_PROFILE'] == p['id']
        assert env['PANDORA_STATION_HOME'] == str(store.home)
        assert '64' in argv
    assert store.selected_id() == before
    with pytest.raises(ValueError): setup_command(store, 'legacy')


def test_setup_and_verified_restore_stays_inactive_and_preserves_session(store, monkeypatch):
    p, row, body, session = payload(store); installed(store, p)
    selected = store.selected_id(); sent = []
    def send(config, receipt, folder, rows, progress):
        assert config['executor_available'] is False
        assert rows == [row]; sent.append(config['distro'])
        return {'ok': True, 'files': 1}
    monkeypatch.setattr('pandora.profile_workspace._send_restore', send)
    result = prepare_profile_workspace(store, p['id'], approve_software=True)
    config = json.loads((Path(p['data_root']) / 'local_vm/config.json').read_text())
    assert config['task_session_id'] == session
    assert config['executor_available'] is True
    assert config['collaboration_enabled'] is False
    assert result['sandbox_state'] == 'ready'
    assert result['restore_review_required'] is True
    assert store.selected_id() == selected and len(sent) == 1
    with pytest.raises(ValueError): prepare_profile_workspace(store, p['id'], approve_software=True)


def test_failure_disables_executor_preserves_import_and_other_agent(store, monkeypatch):
    p, row, body, session = payload(store); installed(store, p)
    other = store.create('Other'); installed(store, other)
    old = (Path(other['data_root']) / 'local_vm/config.json').read_bytes()
    def fail(*args): raise RuntimeError('checksum failed')
    monkeypatch.setattr('pandora.profile_workspace._send_restore', fail)
    with pytest.raises(RuntimeError, match='checksum'):
        prepare_profile_workspace(store, p['id'], approve_software=True)
    assert json.loads((Path(p['data_root']) / 'local_vm/config.json').read_text())['executor_available'] is False
    assert (Path(other['data_root']) / 'local_vm/config.json').read_bytes() == old
    assert (Path(p['data_root']).parent / 'sandbox_restore' / row['path']).read_bytes() == body
    assert store.get(p['id'])['sandbox_state'] == 'restore_pending'


def test_missing_pending_manifest_cannot_enable_blank_guest(store):
    p, row, body, session = payload(store)
    installed(store, p)
    root = Path(p['data_root'])
    (root.parent / 'restore_manifest.json').unlink()
    before = (root / 'local_vm/config.json').read_bytes()
    with pytest.raises(ValueError, match='manifest is missing'):
        prepare_profile_workspace(store, p['id'], approve_software=True)
    assert store.get(p['id'])['sandbox_state'] == 'restore_pending'
    assert (root / 'local_vm/config.json').read_bytes() == before
    with pytest.raises(ValueError, match='sandbox setup'):
        store.select_next(p['id'])


def test_failed_receipt_is_retryable_and_does_not_publish_ready(store, monkeypatch):
    p, row, body, session = payload(store)
    installed(store, p)
    root = Path(p['data_root'])
    def fail_receipt(path, value):
        if path.name == 'sandbox_restore_receipt.json':
            raise OSError('disk full')
        _write(path, value)
    monkeypatch.setattr('pandora.profile_workspace._send_restore', lambda *args: {'ok': True, 'files': 1})
    monkeypatch.setattr('pandora.profile_workspace._write', fail_receipt)
    with pytest.raises(OSError, match='disk full'):
        prepare_profile_workspace(store, p['id'], approve_software=True)
    assert store.get(p['id'])['sandbox_state'] == 'restore_pending'
    assert json.loads((root / 'local_vm/config.json').read_text())['executor_available'] is False
    monkeypatch.setattr('pandora.profile_workspace._write', _write)
    assert prepare_profile_workspace(store, p['id'], approve_software=True)['sandbox_state'] == 'ready'


def test_active_unapproved_and_shared_vm_refused(store):
    p, row, body, session = payload(store); installed(store, p)
    with pytest.raises(PermissionError): prepare_profile_workspace(store, p['id'])
    with ProfileLease(p['data_root']):
        with pytest.raises(RuntimeError, match='in use'):
            prepare_profile_workspace(store, p['id'], approve_software=True)
    other = store.create('Other')
    _write(Path(other['data_root']) / 'local_vm/config.json',
        json.loads((Path(p['data_root']) / 'local_vm/config.json').read_text()))
    with pytest.raises(PermissionError, match='another agent'): _owned_config(store, p['id'])


def test_installer_pipe_preserves_split_lines_and_final_fragment(monkeypatch):
    from pandora.profile_workspace import _installer_output_lines
    class Pipe:
        def fileno(self): return 123
        def __iter__(self): raise AssertionError('Buffered iteration is unsafe')
    chunks=iter([b'one\r', b'\ntw', b'o\nlast', b''])
    monkeypatch.setattr('pandora.profile_workspace.os.read', lambda fd, size: next(chunks))
    assert list(_installer_output_lines(Pipe())) == [b'one\r\n', b'two\n', b'last']


def test_installer_reader_failure_stops_instead_of_hanging(monkeypatch):
    import os
    import sys
    from pandora.profile_workspace import _run_installer
    def broken(stream):
        raise ValueError('broken pipe reader')
        yield
    monkeypatch.setattr('pandora.profile_workspace._installer_output_lines', broken)
    with pytest.raises(RuntimeError, match='output stream'):
        _run_installer([sys.executable,'-c','import time; time.sleep(30)'],dict(os.environ),lambda value:None)
