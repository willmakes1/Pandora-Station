"""Create/check a synthetic Windows agent archive. No models or live agent access.

The fixture contains a real Windows-created Kuzu database and a newer RAM
checkpoint, generated project bytes and inert source. Checks import into a new
temporary profile; archived scripts and guest payloads are never executed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SOURCE = r'C:\PandoraSyntheticFixture\agent\data'
WORK_FILE = SOURCE + r'\research\café\input.txt'
PROJECT_BYTES = 'Synthetic research: café, λ, 日本語.\n'.encode('utf-8')
SCRIPT_BYTES = b'raise RuntimeError("Archive scripts must never execute")\n'
GUEST_BYTES = b'SYNTHETIC-WORKSPACE\x00\x01\xff\x80'
FIXTURE_FORMAT = 'pandora-profile-portability-fixture-v1'


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def query(connection, statement, values=None):
    result = connection.execute(statement, values or {})
    try:
        return result.get_all()
    finally:
        result.close()


def create_fixture(destination):
    if platform.system() != 'Windows':
        raise RuntimeError('Generate this cross-platform fixture with a real Windows Kuzu build.')
    import kuzu
    from pandora.agent_archive import export_archive, inspect_archive
    from pandora.agent_profiles import ProfileStore
    from pandora.ram_memory import RamCheckpointStore
    destination = Path(destination).resolve()
    metadata = destination.with_suffix('.json')
    if destination.exists() or metadata.exists():
        raise FileExistsError('Choose new fixture and metadata filenames; existing fixtures are not overwritten.')
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='pandora-synthetic-profile-') as temporary:
        base = Path(temporary).resolve()
        app = base / 'app'; app.mkdir()
        store = ProfileStore(app, base / 'station')
        profile = store.create('Synthetic portability agent')
        data = Path(profile['data_root'])
        research = data / 'research/café'; research.mkdir(parents=True)
        (research / 'input.txt').write_bytes(PROJECT_BYTES)
        (research / 'do_not_execute.py').write_bytes(SCRIPT_BYTES)
        (data / 'settings.json').write_text(json.dumps({
            'persona_name': 'Synthetic agent', 'agent_context': 65536,
            'agent_model': 'qwen35-9b-q4', 'agent_provider': 'llama_cached',
            'agent_qwen4_engine': 'llama_cpp_qwen4', 'reasoning_gpu_device': 'cpu',
            'avatar_asset': WORK_FILE, 'asr_path': r'C:\SyntheticRuntime\python.exe',
            'autonomous_decisions': True, 'agent_web_access_enabled': True,
            'owner_email_enabled': True, 'smtp_password': 'SYNTHETIC_SECRET_MUST_BE_EXCLUDED',
        }), encoding='utf-8')
        (data / 'research_workspace_links.json').write_text(json.dumps({'workspace-1': WORK_FILE}), encoding='utf-8')
        (data / 'arc_trials').mkdir()
        history = json.dumps({'evidence': 'Immutable historical locator: ' + WORK_FILE}).encode()
        (data / 'arc_trials/history.json').write_bytes(history)
        (data / 'private_integrations').mkdir()
        (data / 'private_integrations/email.json').write_text('SYNTHETIC_SECRET_MUST_BE_EXCLUDED')
        (data / 'models').mkdir()
        (data / 'models/omit.gguf').write_bytes(b'SYNTHETIC_MODEL_MUST_BE_EXCLUDED')
        memory = data / 'memory'; memory.mkdir()
        db = kuzu.Database(str(memory / 'pandora.kuzu'), buffer_pool_size=128 * 1024**2, max_num_threads=2)
        connection = kuzu.Connection(db)
        try:
            for statement in (
                'CREATE NODE TABLE ResearchWorkspace(id STRING,path STRING,PRIMARY KEY(id))',
                'CREATE NODE TABLE WorkItem(id STRING,payload STRING,PRIMARY KEY(id))',
                'CREATE NODE TABLE Message(id STRING,content STRING,PRIMARY KEY(id))',
                'CREATE NODE TABLE Evidence(id STRING,content STRING,PRIMARY KEY(id))',
                'CREATE NODE TABLE Revision(id STRING,value INT64,PRIMARY KEY(id))',
                'CREATE REL TABLE Supports(FROM Evidence TO WorkItem,label STRING)',
            ): query(connection, statement)
            query(connection, 'CREATE (r:ResearchWorkspace {id:"workspace-1",path:$path})', {'path': WORK_FILE})
            query(connection, 'CREATE (w:WorkItem {id:"work-1",payload:$payload})', {'payload': json.dumps({
                'path': WORK_FILE, 'guest_path': '/work/project/input.txt', 'status': 'in_progress'})})
            query(connection, 'CREATE (m:Message {id:"message-1",content:$content})',
                  {'content': 'Immutable historical locator: ' + WORK_FILE})
            query(connection, 'CREATE (e:Evidence {id:"e1",content:"Synthetic evidence only"})')
            query(connection, 'MATCH (e:Evidence),(w:WorkItem) CREATE (e)-[:Supports {label:"fixture"}]->(w)')
            query(connection, 'CREATE (:Revision {id:"current",value:1})')
        finally:
            connection.close(); db.close()
        graph = RamCheckpointStore(memory / 'pandora.kuzu', buffer_pool_mib=64)
        query(graph.connection, 'MATCH (r:Revision) SET r.value=2')
        graph.mark_dirty(); graph.close()
        guest = base / 'guest'; guest.mkdir()
        (guest / 'payload.bin').write_bytes(GUEST_BYTES)
        raw = base / 'raw.pandora-agent'
        export_archive(store, profile['id'], raw, sandbox_snapshot={
            'format': 'pandora-workspace-snapshot', 'version': 1, 'root': guest,
            'backend': 'synthetic-fixture-not-a-VM', 'fixture_only': True})
        # Export's real temporary source path is deliberately replaced with a
        # fictional Windows root. Graph/config locators already use this root.
        with zipfile.ZipFile(raw) as source, zipfile.ZipFile(destination, 'x', zipfile.ZIP_DEFLATED) as target:
            for entry in source.infolist():
                body = source.read(entry.filename)
                if entry.filename == 'manifest.json':
                    value = json.loads(body)
                    value.update(source_data_root=SOURCE, source_shared_data_root=SOURCE,
                                 synthetic_fixture=FIXTURE_FORMAT)
                    body = json.dumps(value, ensure_ascii=False).encode('utf-8')
                for forbidden in (str(base).encode(), str(base).replace('\\', '/').encode(),
                                  b'SYNTHETIC_SECRET_MUST_BE_EXCLUDED', b'SYNTHETIC_MODEL_MUST_BE_EXCLUDED'):
                    if forbidden in body:
                        raise AssertionError('Fixture contains an excluded or local-only value.')
                target.writestr(entry.filename, body)
        inspected = inspect_archive(destination, verify=True)
        result = {'format': FIXTURE_FORMAT, 'created_on': platform.system(),
                  'architecture': platform.machine(), 'kuzu_version': kuzu.__version__,
                  'archive_sha256': digest(destination), 'archive_bytes': destination.stat().st_size,
                  'host_graph_format': 'Windows Kuzu binary plus newer portable RAM checkpoint',
                  'guest_payload': 'synthetic bytes only; not provisionable',
                  'files': len(inspected['files'])}
        metadata.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
        return result


def check_fixture(archive_path):
    if not __debug__:
        raise RuntimeError('Run the portability check without Python -O; verification assertions must remain enabled.')
    import kuzu
    from pandora.agent_archive import import_archive, inspect_archive
    from pandora.agent_profiles import ProfileStore
    from pandora.ram_memory import RamCheckpointStore
    archive_path = Path(archive_path).resolve(strict=True)
    expected = json.loads(archive_path.with_suffix('.json').read_text('utf-8'))
    before = digest(archive_path)
    if expected.get('format') != FIXTURE_FORMAT or expected.get('created_on') != 'Windows' or before != expected.get('archive_sha256'):
        raise ValueError('Not the verified Windows-created synthetic fixture.')
    manifest = inspect_archive(archive_path, verify=True)
    if manifest.get('synthetic_fixture') != FIXTURE_FORMAT or manifest['source_data_root'] != SOURCE:
        raise ValueError('Unexpected fixture identity or source root.')
    with tempfile.TemporaryDirectory(prefix='pandora-import-check-') as temporary:
        base = Path(temporary).resolve()
        app = base / 'app'; app.mkdir()
        store = ProfileStore(app, base / 'station')
        selection_before = store.selection_path.read_bytes() if store.selection_path.exists() else None
        imported = import_archive(store, archive_path, 'Imported synthetic agent')
        data = Path(imported['data_root'])
        settings = json.loads((data / 'settings.json').read_text('utf-8'))
        actual_path = str(data / 'research/café/input.txt')
        assert settings['avatar_asset'] == actual_path
        assert settings['agent_context'] == 65536 and settings['persona_name'] == 'Synthetic agent'
        assert settings['asr_path'] == '' and settings['operator_activity_hold']
        assert settings['memory_ram_enabled'] is False
        assert 1024 <= settings['memory_buffer_pool_mib'] <= 4096
        assert not settings['autonomous_decisions'] and not settings['agent_web_access_enabled']
        assert not settings['owner_email_enabled'] and 'smtp_password' not in settings
        assert (data / 'research/café/input.txt').read_bytes() == PROJECT_BYTES
        assert (data / 'research/café/do_not_execute.py').read_bytes() == SCRIPT_BYTES
        assert not (data / 'models').exists() and not (data / 'private_integrations').exists()
        assert json.loads((data / 'research_workspace_links.json').read_text('utf-8'))['workspace-1'] == actual_path
        assert json.loads((data / 'arc_trials/history.json').read_text('utf-8'))['evidence'] == 'Immutable historical locator: ' + WORK_FILE
        assert imported['sandbox_state'] == 'restore_pending' and imported['restore_review_required']
        assert (data.parent / 'sandbox_restore/payload.bin').read_bytes() == GUEST_BYTES
        assert not (data / 'local_vm').exists()
        # Import materializes the newer checkpoint into the portable disk mode
        # used on first launch. The obsolete native revision must not win.
        # Opening this disposable imported copy cannot touch a live profile.
        native = kuzu.Database(str(data / 'memory/pandora.kuzu'), read_only=True,
                               buffer_pool_size=128 * 1024**2, max_num_threads=2)
        native_connection = kuzu.Connection(native)
        try:
            assert query(native_connection, 'MATCH (r:Revision) RETURN r.value') == [[2]]
            assert query(native_connection, 'MATCH (r:ResearchWorkspace) RETURN r.path') == [[actual_path]]
        finally:
            native_connection.close(); native.close()
        graph = RamCheckpointStore(data / 'memory/pandora.kuzu', buffer_pool_mib=64)
        try:
            assert query(graph.connection, 'MATCH (r:ResearchWorkspace) RETURN r.path') == [[actual_path]]
            payload = json.loads(query(graph.connection, 'MATCH (w:WorkItem) RETURN w.payload')[0][0])
            assert payload['path'] == actual_path and payload['guest_path'] == '/work/project/input.txt'
            assert query(graph.connection, 'MATCH (m:Message) RETURN m.content') == [['Immutable historical locator: ' + WORK_FILE]]
            assert query(graph.connection, 'MATCH (r:Revision) RETURN r.value') == [[2]]
            assert query(graph.connection, 'MATCH (e:Evidence)-[r:Supports]->(w:WorkItem) RETURN e.id,r.label,w.id') == [['e1', 'fixture', 'work-1']]
        finally:
            graph.close()
        assert imported['graph_paths_rebound'] == 2
        selection_after = store.selection_path.read_bytes() if store.selection_path.exists() else None
        assert selection_before == selection_after
        assert digest(archive_path) == before
    return {'status': 'passed', 'platform': platform.system(), 'architecture': platform.machine(),
            'fixture_sha256': before, 'checks': ['latest checkpoint materialized into first-launch disk graph',
                'graph relationships', 'owned Windows path rebasing', 'Unicode project bytes',
                'immutable history', 'paused settings', 'excluded credentials/models',
                'inactive guest payload', 'unchanged profile selection'],
            'model_inference': False, 'VM_execution': False,
            'archived_python_or_guest_scripts_executed': False}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--create-fixture', type=Path)
    group.add_argument('--check-fixture', type=Path)
    args = parser.parse_args(argv)
    result = create_fixture(args.create_fixture) if args.create_fixture else check_fixture(args.check_fixture)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
