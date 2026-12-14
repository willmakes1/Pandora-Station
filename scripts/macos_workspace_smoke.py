"""Explicit disposable Lima restore check on a clean Mac checkout.

Installs actual sandbox software, never model weights. This is not an app action.
The new LIMA_HOME contains only this check's VM and is never the user's registry.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import uuid

ROOT = Path(__file__).resolve().parents[1]


def verify_guest(config, session, expected_hash, expected_source):
    from pandora.workspace_backend import local_operator_argv
    code = '''import hashlib,json,pathlib,sqlite3,sys
session=sys.argv[1]
path=pathlib.Path('/srv/mini-harley-data/sessions')/session/'fixture.bin'
db=sqlite3.connect('file:/var/lib/mini-harley/tasks/receipts.sqlite?mode=ro',uri=True)
row=db.execute('SELECT id FROM sessions WHERE id=?',(session,)).fetchone()
source=json.loads((pathlib.Path('/var/lib/mini-harley/tasks/workspaces')/(session+'.json')).read_text())
print(json.dumps({'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
 'session':row[0] if row else None,'source':source,
 'instance':pathlib.Path('/var/lib/pandora-install/instance').read_text().strip(),
 'restore':json.loads(pathlib.Path('/var/lib/pandora-install/profile-restore.json').read_text())}))
'''
    result = subprocess.run(local_operator_argv(config, ['/usr/bin/python3', '-I', '-c', code, session]),
                            capture_output=True, text=True, check=True)
    value = json.loads(result.stdout)
    if (value['sha256'] != expected_hash or value['session'] != session
            or value['source'] != expected_source or value['restore'].get('ok') is not True):
        raise RuntimeError('Restored guest payload, source or session did not match.')
    return value


def clean_owned_vm(base, receipt_path, profile_id):
    home = base / 'lima'
    if Path(os.environ['LIMA_HOME']).resolve() != home.resolve() or home.is_symlink():
        raise RuntimeError('Lima cleanup identity changed; temporary files retained.')
    if receipt_path and receipt_path.exists():
        receipt = json.loads(receipt_path.read_text())
        instance = receipt.get('instance_id', '')
        name = receipt.get('distro', '')
        if (str(uuid.UUID(instance)) != instance or name != 'pandora-' + instance[:8]
                or receipt.get('profile_id') != profile_id
                or Path(receipt.get('install_root', '')).resolve() != ROOT):
            raise RuntimeError('Lima receipt changed; temporary files retained.')
        if (home / name).exists():
            subprocess.run(['limactl', 'delete', '--force', name], check=True)
    # Never delete the disk files underneath an instance that still exists.
    result = subprocess.run(['limactl', 'list', '--json'], capture_output=True, text=True, check=True)
    listing = result.stdout.strip()
    # Lima versions expose either JSON Lines or a JSON array. Both an empty
    # stream and [] mean no remaining instances; any other value is retained.
    if listing and json.loads(listing) != []:
        raise RuntimeError('Temporary Lima registry is not empty; retained for review.')
    shutil.rmtree(base)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--approve-software', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if sys.platform != 'darwin':
        parser.error('This real Lima check requires macOS; it is not a mocked platform test.')
    if not args.approve_software:
        parser.error('Use --approve-software after reviewing the actual VM/software installation.')
    if (ROOT / 'user_data').exists():
        parser.error('Use a clean checkout without existing agent data for this integration check.')
    if not shutil.which('limactl'):
        parser.error('Install Lima first; no VM has been created.')
    output = args.output.resolve()
    # macOS's default /var/folders/... temporary path exceeds Lima's 104-byte
    # UNIX socket limit once its instance/socket names are appended. Use the
    # real (not /tmp symlink) short system directory and a private random child.
    base = Path(tempfile.mkdtemp(prefix='ps-lima-', dir='/private/tmp')).resolve()
    os.environ.update(PANDORA_STATION_HOME=str(base / 'station'),
                      PANDORA_AGENT_PROFILE='default', LIMA_HOME=str(base / 'lima'))
    sys.path.insert(0, str(ROOT))
    receipt_path, restored_id, failure = None, None, None
    report = {'passed': False, 'platform': 'darwin', 'disk_gib': 32, 'model_inference_calls': 0}
    try:
        from pandora.agent_profiles import ProfileStore, _write
        from pandora.agent_archive import export_archive, import_archive
        from pandora.profile_workspace import prepare_profile_workspace
        from pandora.mini_task_executor import MiniTaskExecutor
        import kuzu
        store = ProfileStore(ROOT, base / 'station')
        original = store.create('Synthetic source')
        data = Path(original['data_root']); (data / 'memory').mkdir()
        session = str(uuid.uuid4())
        db = kuzu.Database(str(data / 'memory/pandora.kuzu'), buffer_pool_size=64 * 1024**2)
        con = kuzu.Connection(db)
        con.execute('CREATE NODE TABLE BackupSmoke(id STRING PRIMARY KEY, value STRING)').close()
        con.execute("CREATE (:BackupSmoke {id:'fixture',value:'preserved knowledge'})").close()
        con.close(); db.close()
        _write(data / 'settings.json', {'persona_name': 'Synthetic source', 'agent_web_access_enabled': False})
        _write(data / 'local_vm/config.json', {'task_session_id': session})
        guest = base / 'guest'; binary = bytes(range(256)) * 32
        path = guest / 'data/sessions' / session / 'fixture.bin'
        path.parent.mkdir(parents=True); path.write_bytes(binary)
        executor = MiniTaskExecutor(guest / 'state/tasks', enabled=True)
        executor.register_workspace(session)
        source = {'fixture.py': '# Saved source fixture; never execute it.\n'}
        executor._save_files(session, source)
        archive = base / 'fixture.pandora-agent'
        export_archive(store, original['id'], archive, sandbox_snapshot={
            'format': 'pandora-workspace-snapshot', 'version': 1, 'root': guest, 'backend': 'fixture'})
        restored = import_archive(store, archive, 'Synthetic restored')
        restored_id = restored['id']; target = Path(restored['data_root'])
        receipt_path = target / 'install/workspace.json'
        db = kuzu.Database(str(target / 'memory/pandora.kuzu'), buffer_pool_size=64 * 1024**2, read_only=True)
        con = kuzu.Connection(db); result = con.execute('MATCH (n:BackupSmoke) RETURN n.value')
        assert result.get_next()[0] == 'preserved knowledge'
        result.close(); con.close(); db.close()
        prepare_profile_workspace(store, restored_id, disk_gib=32, approve_software=True,
                                  progress=lambda value: print(value, flush=True))
        from pandora.sandbox_runtime_sync import ensure_local_runtime
        runtime_sync = ensure_local_runtime(target / 'local_vm/config.json')
        if runtime_sync.get('status') not in {'current', 'updated'}:
            raise RuntimeError('Restored Lima workspace did not accept its trusted runtime update.')
        config = json.loads((target / 'local_vm/config.json').read_text())
        receipt = json.loads(receipt_path.read_text())
        digest = hashlib.sha256(binary).hexdigest()
        verified = verify_guest(config, session, digest, source)
        if (config['task_session_id'] != session or verified['instance'] != receipt['instance_id']
                or receipt['profile_id'] != restored_id or store.selected_id() != 'default'):
            raise RuntimeError('Profile/session/installation ownership did not survive restoration.')
        report.update(passed=True, host_graph_roundtrip=True, binary_sha256=digest,
                      executor_session_restored=True, source_json_restored=True, instance_verified=True,
                      restored_files=verified['restore']['files'], runtime_sync=runtime_sync['status'])
    except BaseException as exc:
        failure = exc
        report['error'] = type(exc).__name__ + ': ' + str(exc)
    finally:
        try:
            clean_owned_vm(base, receipt_path, restored_id)
            report['cleanup'] = 'Dedicated Lima VM and disposable profile files removed.'
        except BaseException as cleanup_error:
            report['cleanup_error'] = str(cleanup_error)
            report['retained_temporary_directory'] = str(base)
            report['passed'] = False
            failure = failure or cleanup_error
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf8')
    print(json.dumps(report))
    if failure is not None:
        raise RuntimeError('Disposable Lima restore check failed; see the evidence report.') from failure


if __name__ == '__main__':
    main()
