from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from pandora.agent_archive import export_archive, import_archive, inspect_archive
from pandora.agent_profiles import ProfileStore, ProfileLease


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        resources = patch('pandora.system_resources.system_resources', return_value={
            'total_bytes':128*1024**3, 'available_bytes_at_capture':96*1024**3})
        resources.start(); self.addCleanup(resources.stop)
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.app = self.root / 'app'; self.app.mkdir()
        self.store = ProfileStore(self.app, self.root / 'station')
        self.profile = self.store.create('Original'); self.data = Path(self.profile['data_root'])
        (self.data / 'settings.json').write_text(json.dumps({'persona_name':'Original',
            'agent_web_access_enabled':True, 'agent_web_allow_all_domains':True,
            'smtp_password':'secret'}))
        (self.data / 'research').mkdir(); (self.data / 'research/work.json').write_text('{"evidence":"e1"}')
        (self.data / 'models').mkdir(); (self.data / 'models/weights.gguf').write_bytes(b'large model')
        (self.data / 'workspace_vm').mkdir()
        (self.data / 'workspace_vm/ext4.vhdx').write_bytes(b'machine-specific VM disk')
        self.archive = self.root / 'private.pandora-agent'

    def test_round_trip_preserves_work_excludes_weights_secrets_and_pauses(self):
        original = (self.data / 'settings.json').read_bytes()
        result = export_archive(self.store, self.profile['id'], self.archive)
        self.assertFalse(any('weights.gguf' in r['path'] for r in result['files']))
        self.assertFalse(any(r['path'].startswith('host/workspace_vm/') for r in result['files']))
        restored = import_archive(self.store, self.archive, 'Restored')
        root = Path(restored['data_root'])
        self.assertEqual((root / 'research/work.json').read_bytes(), (self.data / 'research/work.json').read_bytes())
        settings = json.loads((root / 'settings.json').read_text())
        self.assertNotIn('smtp_password', settings)
        self.assertFalse(settings['agent_web_access_enabled'])
        self.assertFalse(settings['agent_web_allow_all_domains'])
        self.assertTrue(settings['operator_activity_hold'])
        self.assertFalse(settings['memory_ram_enabled'])
        self.assertEqual(settings['memory_buffer_pool_mib'], 1024)
        self.assertEqual((self.data / 'settings.json').read_bytes(), original)
        self.assertTrue(restored['restore_review_required'])
        self.assertFalse((root / 'workspace_vm').exists())

    def test_import_preserves_source_memory_preferences_without_allocating_them(self):
        source = {'memory_ram_enabled': True, 'memory_buffer_pool_mib': 16384,
                  'memory_ram_checkpoint_seconds': 120, 'agent_context': 65536,
                  'agent_model': 'synthetic-model'}
        (self.data / 'settings.json').write_text(json.dumps(source))
        original = (self.data / 'settings.json').read_bytes()
        export_archive(self.store, self.profile['id'], self.archive)
        restored = import_archive(self.store, self.archive, 'Disk first')
        settings = json.loads((Path(restored['data_root']) / 'settings.json').read_text())
        self.assertFalse(settings['memory_ram_enabled'])
        self.assertEqual(settings['memory_buffer_pool_mib'], 4096)
        self.assertEqual(settings['imported_memory_preferences'], {k: v for k, v in source.items() if k.startswith('memory_')})
        self.assertEqual(settings['memory_ram_checkpoint_seconds'], 120)
        self.assertEqual(settings['agent_context'], source['agent_context'])
        self.assertEqual(settings['agent_model'], source['agent_model'])
        self.assertEqual((self.data / 'settings.json').read_bytes(), original)
        from pandora.agent_archive import _restore_settings
        self.assertEqual(_restore_settings({'memory_buffer_pool_mib': 64})['memory_buffer_pool_mib'], 1024)
        self.assertEqual(_restore_settings({'memory_buffer_pool_mib': True})['memory_buffer_pool_mib'], 1024)

    def test_case_variants_of_private_connections_are_excluded(self):
        private_paths = ['Private_Integrations/email.json', 'Browser_Profiles/session.json',
                         'Local_VM/config.json', 'Collaboration/PC_Config.json',
                         'Website_Publisher/Service.json', 'research/.ENV.production']
        for name in private_paths:
            path = self.data / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b'synthetic private connection')
        (self.data / 'Website_Publisher/Service.json').write_text('{}')
        # A local VM config requires an explicit complete snapshot even if its
        # directory is spelled differently on a case-insensitive filesystem.
        guest = self.root / 'guest'; guest.mkdir()
        (self.data / 'Local_VM/config.json').write_text(json.dumps({
            'task_session_id': '5a0c5c24-222e-4f45-9293-4f55ab707104'}))
        exported = export_archive(self.store, self.profile['id'], self.archive,
            sandbox_snapshot={'format':'pandora-workspace-snapshot', 'version':1, 'root':guest})
        included = {row['path'].casefold() for row in exported['files']}
        self.assertFalse(included & {'host/' + name.casefold() for name in private_paths})

    def test_case_variants_of_machine_config_cannot_be_imported(self):
        export_archive(self.store, self.profile['id'], self.archive)
        for name in ['host/Private_Integrations/email.json', 'host/Local_VM/config.json',
                     'host/Collaboration/PC_Config.json', 'host/research/.ENV.production']:
            with self.subTest(name=name):
                other = self.root / 'private-config.zip'
                body = b'synthetic private connection'
                with zipfile.ZipFile(self.archive) as source, zipfile.ZipFile(other, 'w') as target:
                    manifest = json.loads(source.read('manifest.json'))
                    for item in source.infolist():
                        if item.filename != 'manifest.json': target.writestr(item, source.read(item.filename))
                    target.writestr(name, body)
                    manifest['files'].append({'path':name, 'bytes':len(body),
                                              'sha256':hashlib.sha256(body).hexdigest()})
                    manifest['total_bytes'] += len(body)
                    target.writestr('manifest.json', json.dumps(manifest))
                before = len(self.store.list_profiles())
                with self.assertRaisesRegex(ValueError, 'machine configuration or credentials'):
                    import_archive(self.store, other, 'Rejected')
                self.assertEqual(len(self.store.list_profiles()), before)

    def test_case_variant_settings_are_scrubbed_before_export(self):
        settings = self.data / 'settings.json'
        settings.rename(self.data / 'Settings.JSON')
        export_archive(self.store, self.profile['id'], self.archive)
        with zipfile.ZipFile(self.archive) as archive:
            saved = json.loads(archive.read('host/Settings.JSON'))
        self.assertNotIn('smtp_password', saved)
        self.assertEqual(saved['persona_name'], 'Original')

    def test_import_disk_cache_obeys_destination_headroom_and_graph_size(self):
        from pandora.agent_archive import _import_memory_pool
        gib = 1024**3
        cases = [
            (128*gib, 103*gib, 32768, 218*1024**2, 4096),
            (8*gib, 6*gib, 32768, 2*gib, 1024),
            (128*gib, 2*gib, 32768, 2*gib, 1024),
            (128*gib, 96*gib, 256, gib, 2048),
            (None, None, 32768, 2*gib, 1024),
            (128*gib, None, 32768, 2*gib, 1024),
            (8*gib, 512*1024**2, 32768, 0, 1024),
        ]
        for total, available, source, graph, expected in cases:
            with self.subTest(total=total, available=available, source=source, graph=graph), \
                    patch('pandora.system_resources.system_resources', return_value={
                        'total_bytes':total, 'available_bytes_at_capture':available}):
                self.assertEqual(_import_memory_pool(source, graph), expected)

    def test_active_profile_is_never_exported(self):
        with ProfileLease(self.data), self.assertRaises(RuntimeError):
            export_archive(self.store, self.profile['id'], self.archive)
        self.assertFalse(self.archive.exists())

    def test_legacy_settings_reuse_installed_cache_not_new_profile_cache(self):
        legacy = self.app / 'user_data'; legacy.mkdir()
        weights = legacy / 'models/model/weights.gguf'; weights.parent.mkdir(parents=True)
        weights.write_bytes(b'excluded synthetic weight')
        runtime = legacy / 'runtime/server'; runtime.parent.mkdir(parents=True)
        runtime.write_bytes(b'excluded synthetic runtime')
        (legacy / 'projects').mkdir(); (legacy / 'projects/result.txt').write_text('saved work')
        (legacy / 'settings.json').write_text(json.dumps({
            'custom_model_path': str(weights), 'custom_runtime_path': str(runtime),
            'missing_model_path': str(legacy / 'models/missing.gguf'),
            'worker_state_path': str(legacy / 'runtime_sessions/worker.json'),
            'project_path': str(legacy / 'projects/result.txt'), 'agent_model': 'synthetic-model'}))
        result = export_archive(self.store, 'legacy', self.archive)
        self.assertFalse(any(row['path'].startswith(('host/models/', 'host/runtime/')) for row in result['files']))
        restored = import_archive(self.store, self.archive, 'Restored legacy')
        root = Path(restored['data_root']); settings = json.loads((root / 'settings.json').read_text())
        self.assertEqual(settings['custom_model_path'], str(weights))
        self.assertEqual(settings['custom_runtime_path'], str(runtime))
        self.assertEqual(settings['missing_model_path'], '')
        self.assertEqual(settings['worker_state_path'], '')
        self.assertEqual(settings['project_path'], str(root / 'projects/result.txt'))
        self.assertEqual(settings['agent_model'], 'synthetic-model')
        self.assertFalse((root / 'models').exists())
        from pandora.agent_archive import _rebase_settings
        old_manifest = {k: v for k, v in result.items() if k != 'source_shared_data_root'}
        self.assertEqual(_rebase_settings(str(weights), old_manifest, root, legacy), str(weights))

    def test_separate_station_cache_and_cross_platform_runtime_are_not_old_host_paths(self):
        shared = self.store.shared_data_root()
        weights = shared / 'models/model/weights.gguf'; weights.parent.mkdir(parents=True)
        weights.write_bytes(b'fixture weight')
        runtime = shared / 'runtime/server'; runtime.parent.mkdir(parents=True)
        runtime.write_bytes(b'fixture runtime')
        (self.data / 'settings.json').write_text(json.dumps({
            'custom_model_path': str(weights), 'custom_runtime_path': str(runtime)}))
        with patch('pandora.agent_archive.platform.system', return_value='OtherOS'):
            result = export_archive(self.store, self.profile['id'], self.archive)
        self.assertEqual(result['source_shared_data_root'], str(shared))
        other_app = self.root / 'other-app'; other_app.mkdir()
        other = ProfileStore(other_app, self.root / 'other-station')
        destination = other.shared_data_root()
        installed = destination / 'models/model/weights.gguf'; installed.parent.mkdir(parents=True)
        installed.write_bytes(b'destination weight')
        server = destination / 'runtime/server'; server.parent.mkdir(parents=True)
        server.write_bytes(b'destination runtime')
        restored = import_archive(other, self.archive, 'Portable')
        settings = json.loads((Path(restored['data_root']) / 'settings.json').read_text())
        self.assertEqual(settings['custom_model_path'], str(installed))
        self.assertEqual(settings['custom_runtime_path'], '')

    def test_configured_sandbox_cannot_be_silently_omitted(self):
        (self.data / 'local_vm').mkdir(); (self.data / 'local_vm/config.json').write_text('{}')
        with self.assertRaises(ValueError): export_archive(self.store, self.profile['id'], self.archive)

    def test_snapshot_provider_runs_under_profile_lock_and_binary_roundtrips(self):
        guest = self.root / 'guest'; guest.mkdir(); (guest / 'scene.blend').write_bytes(b'BLENDER\0\xff')
        @contextmanager
        def snapshot():
            with self.assertRaises(RuntimeError): ProfileLease(self.data)
            yield {'format':'pandora-workspace-snapshot','version':1,'root':guest,'backend':'fixture'}
        export_archive(self.store, self.profile['id'], self.archive, sandbox_snapshot=snapshot)
        restored = import_archive(self.store, self.archive, 'Copy')
        self.assertEqual(restored['sandbox_state'], 'restore_pending')
        self.assertEqual((Path(restored['data_root']).parent / 'sandbox_restore/scene.blend').read_bytes(), b'BLENDER\0\xff')

    def test_tamper_rejected_and_partial_import_removed(self):
        export_archive(self.store, self.profile['id'], self.archive)
        other = self.root / 'tampered.zip'
        with zipfile.ZipFile(self.archive) as original, zipfile.ZipFile(other, 'w') as changed:
            for item in original.infolist():
                data = original.read(item.filename)
                if item.filename == 'host/research/work.json': data = b'X' * len(data)
                changed.writestr(item.filename, data)
        before = len(self.store.list_profiles())
        with self.assertRaises(ValueError): import_archive(self.store, other, 'Bad')
        self.assertEqual(len(self.store.list_profiles()), before)

    def test_traversal_rejected_before_any_import(self):
        export_archive(self.store, self.profile['id'], self.archive)
        with zipfile.ZipFile(self.archive, 'a') as archive: archive.writestr('../escape.txt', b'bad')
        with self.assertRaises(ValueError): inspect_archive(self.archive)
        self.assertFalse((self.root / 'escape.txt').exists())

    def test_existing_archive_is_not_overwritten(self):
        self.archive.write_bytes(b'existing')
        with self.assertRaises(FileExistsError): export_archive(self.store, self.profile['id'], self.archive)
        self.assertEqual(self.archive.read_bytes(), b'existing')

    def test_pending_sandbox_reexport_preserves_complete_payload(self):
        guest = self.root / 'guest'; guest.mkdir()
        (guest / 'scene.blend').write_bytes(b'BLENDER\0\xff')
        export_archive(self.store, self.profile['id'], self.archive,
                       sandbox_snapshot={'format':'pandora-workspace-snapshot','version':1,'root':guest})
        imported = import_archive(self.store, self.archive, 'Still offline')
        second = self.root / 'second.pandora-agent'
        manifest = export_archive(self.store, imported['id'], second)
        self.assertEqual(manifest['sandbox']['format'], 'pandora-workspace-snapshot')
        with zipfile.ZipFile(second) as archive:
            self.assertEqual(archive.read('sandbox/scene.blend'), b'BLENDER\0\xff')
        (Path(imported['data_root']).parent / 'sandbox_restore/scene.blend').unlink()
        with self.assertRaisesRegex(ValueError, 'inventory changed'):
            export_archive(self.store, imported['id'], self.root / 'incomplete.pandora-agent')

    def test_reexport_after_interrupted_restore_keeps_original_guest_and_session(self):
        session = '89a4311d-4f02-4643-a856-53bb44c87ff0'
        guest = self.root / 'guest'
        source = guest / 'data/sessions' / session / 'frame.png'
        source.parent.mkdir(parents=True)
        source.write_bytes(b'fixture')
        export_archive(self.store, self.profile['id'], self.archive,
            sandbox_snapshot={'format': 'pandora-workspace-snapshot', 'version': 1, 'root': guest,
                              'files': 1, 'bytes': 7, 'task_session_id': session})
        imported = import_archive(self.store, self.archive, 'Interrupted')
        config = Path(imported['data_root']) / 'local_vm/config.json'
        config.parent.mkdir()
        config.write_text(json.dumps({'task_session_id': '8f38462e-5128-47c2-ada1-dd6f123415d3',
                                      'executor_available': False}))
        second = self.root / 'reexport.pandora-agent'
        manifest = export_archive(self.store, imported['id'], second,
                                  sandbox_snapshot=lambda: self.fail('Never start a partial VM'))
        self.assertEqual(manifest['sandbox']['task_session_id'], session)
        restored = import_archive(self.store, second, 'Reimported')
        from pandora.profile_workspace import restore_inventory
        files, active = restore_inventory(Path(restored['data_root']).parent, required=True)
        self.assertEqual(active, session)
        self.assertEqual([row['path'] for row in files], [source.relative_to(guest).as_posix()])

    def test_ready_profile_without_vm_config_or_partial_inventory_cannot_look_complete(self):
        metadata = self.data.parent / 'profile.json'
        metadata.write_text(json.dumps(dict(self.profile, sandbox_state='ready')))
        with self.assertRaisesRegex(ValueError, 'snapshot is required'):
            export_archive(self.store, self.profile['id'], self.archive)
        guest = self.root / 'guest'
        guest.mkdir()
        with self.assertRaisesRegex(ValueError, 'inventory does not match'):
            export_archive(self.store, self.profile['id'], self.archive,
                sandbox_snapshot={'format': 'pandora-workspace-snapshot', 'version': 1, 'root': guest,
                                  'files': 1, 'bytes': 7})
        self.assertFalse(self.archive.exists())

    def test_space_preflight_does_not_leave_partial_archive_or_profile(self):
        with patch('pandora.agent_archive.shutil.disk_usage') as usage:
            usage.return_value.free = 0
            with self.assertRaises(OSError): export_archive(self.store, self.profile['id'], self.archive)
        self.assertFalse(self.archive.exists())
        export_archive(self.store, self.profile['id'], self.archive)
        before = len(self.store.list_profiles())
        with patch('pandora.agent_archive.shutil.disk_usage') as usage:
            usage.return_value.free = 0
            with self.assertRaises(OSError): import_archive(self.store, self.archive, 'No room')
        self.assertEqual(len(self.store.list_profiles()), before)

    def test_case_and_directory_collisions_are_rejected(self):
        export_archive(self.store, self.profile['id'], self.archive)
        for extra in ['host/Research/second.json', 'host/research/work.json/child']:
            with self.subTest(extra=extra):
                other = self.root / 'ambiguous.zip'
                with zipfile.ZipFile(self.archive) as source, zipfile.ZipFile(other, 'w') as target:
                    manifest = json.loads(source.read('manifest.json'))
                    for item in source.infolist():
                        if item.filename != 'manifest.json': target.writestr(item, source.read(item.filename))
                    target.writestr(extra, b'X')
                    manifest['files'].append({'path':extra, 'bytes':1, 'sha256':hashlib.sha256(b'X').hexdigest()})
                    manifest['total_bytes'] += 1
                    target.writestr('manifest.json', json.dumps(manifest))
                with self.assertRaisesRegex(ValueError, 'conflicting'): inspect_archive(other)

    def test_saved_graph_paths_rebound_without_rewriting_historical_evidence(self):
        from pandora.ram_memory import RamCheckpointStore
        graph_path = self.data / 'memory/pandora.kuzu'
        graph = RamCheckpointStore(graph_path, buffer_pool_mib=64)
        def run(statement, parameters=None):
            result = graph.connection.execute(statement, parameters or {})
            result.close()
        run('CREATE NODE TABLE ResearchWorkspace(id STRING,path STRING,PRIMARY KEY(id))')
        run('CREATE NODE TABLE Message(id STRING,content STRING,PRIMARY KEY(id))')
        old = str(self.data / 'research/work.json')
        run('CREATE (r:ResearchWorkspace {id:$id,path:$path})', {'id':'research1','path':old})
        run('CREATE (m:Message {id:$id,content:$text})', {'id':'message1','text':'Historical file: ' + old})
        graph.mark_dirty(); graph.close()
        export_archive(self.store, self.profile['id'], self.archive)
        restored = import_archive(self.store, self.archive, 'Rebound')
        new = Path(restored['data_root'])
        graph = RamCheckpointStore(new / 'memory/pandora.kuzu', buffer_pool_mib=64)
        try:
            result = graph.connection.execute('MATCH (r:ResearchWorkspace) RETURN r.path')
            self.assertEqual(result.get_next()[0], str(new / 'research/work.json')); result.close()
            result = graph.connection.execute('MATCH (m:Message) RETURN m.content')
            self.assertEqual(result.get_next()[0], 'Historical file: ' + old); result.close()
        finally: graph.close()
        self.assertEqual(restored['graph_paths_rebound'], 1)

    def test_project_examples_workflow_resources_and_guest_files_survive_full_archive(self):
        from pandora.ram_memory import RamCheckpointStore
        example_id = '9293a27a-b294-4c61-b5be-acac4917a74a'
        resource = '/data/project-examples/' + example_id + '/files/tool.py'
        workflow = {'id': 'research-flow', 'title': 'Research', 'revision': 3,
                    'resources': [{'path': resource, 'description': 'Reusable helper'}],
                    'nodes': [], 'edges': []}
        prompt = 'Use the imported helper to investigate the supplied subject.'
        payload = b'def score(value):\n    return value * 2\n'
        host_files = {
            'project_examples/' + example_id + '/files/tool.py': payload,
            'project_examples/' + example_id + '/files/.env': b'PROJECT_VALUE=fixture\n',
            'project_examples/' + example_id + '/files/settings.json': b'{"password":"literal project fixture"}',
            'project_examples/' + example_id + '/files/credentials.json': b'{"token":"literal project fixture"}',
            'project_examples/' + example_id + '/manifest.json': json.dumps({
                'name': 'Research example', 'start_prompt': prompt,
                'workflow': workflow}).encode(),
            'project_examples/' + example_id + '/import-receipt.json': json.dumps({
                'status': 'imported', 'workspace': {'root': resource.rsplit('/', 2)[0]},
                'start_prompt': prompt}).encode(),
        }
        for name, content in host_files.items():
            file = self.data / name; file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(content)
        from pandora.project_example_archive import write_archive, _validate_manifest
        project_rows = [{'source_path': str(self.data / name),
                         'archive_path': name.partition(example_id + '/')[2],
                         'bytes': len(content), 'sha256': hashlib.sha256(content).hexdigest()}
                        for name, content in host_files.items() if '/files/' in name]
        package = write_archive(self.root / 'project.pandora-project.zip', {
            'name': 'Research example', 'start_prompt': prompt, 'project': {},
            'definitions': {'fixture': True}}, project_rows)
        manifest_name = 'project_examples/' + example_id + '/manifest.json'
        host_files[manifest_name] = json.dumps(package['manifest'], ensure_ascii=False).encode()
        (self.data / manifest_name).write_bytes(host_files[manifest_name])
        for name in ['private_integrations/email.json', 'browser_sessions/state.json',
                     'research/credentials.json', 'project_examples/not-a-uuid/files/.env']:
            file = self.data / name; file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(b'not project payload')
        graph = RamCheckpointStore(self.data / 'memory/pandora.kuzu', buffer_pool_mib=64)
        try:
            result = graph.connection.execute(
                'CREATE NODE TABLE HarnessWorkflow(id STRING,payload STRING,PRIMARY KEY(id))')
            result.close()
            result = graph.connection.execute('CREATE (w:HarnessWorkflow {id:$id,payload:$payload})',
                {'id': workflow['id'], 'payload': json.dumps(workflow)})
            result.close(); graph.mark_dirty()
        finally:
            graph.close()
        guest = self.root / 'guest-example'; guest.mkdir()
        guest_files = {
            'data/project-examples/' + example_id + '/files/tool.py': payload,
            'data/project-examples/' + example_id + '/files/.env': b'EXAMPLE_VALUE=fixture\n',
            'work/research/assets/swatch.bin': b'\x00\x01\xff',
        }
        for name, content in guest_files.items():
            file = guest / name; file.parent.mkdir(parents=True, exist_ok=True); file.write_bytes(content)
        exported = export_archive(self.store, self.profile['id'], self.archive,
            sandbox_snapshot={'format': 'pandora-workspace-snapshot', 'version': 1, 'root': guest})
        paths = {row['path'] for row in exported['files']}
        self.assertTrue({'host/' + p for p in host_files}.issubset(paths))
        self.assertTrue({'sandbox/' + p for p in guest_files}.issubset(paths))
        self.assertNotIn('host/private_integrations/email.json', paths)
        self.assertNotIn('host/browser_sessions/state.json', paths)
        self.assertNotIn('host/research/credentials.json', paths)
        self.assertNotIn('host/project_examples/not-a-uuid/files/.env', paths)
        restored = import_archive(self.store, self.archive, 'Example copy')
        data = Path(restored['data_root'])
        for name, content in host_files.items(): self.assertEqual((data / name).read_bytes(), content)
        saved_manifest = json.loads((data / manifest_name).read_bytes())
        _validate_manifest(saved_manifest)
        for row in saved_manifest['files']:
            content = (data / 'project_examples' / example_id / row['archive_path']).read_bytes()
            self.assertEqual(len(content), row['bytes'])
            self.assertEqual(hashlib.sha256(content).hexdigest(), row['sha256'])
        self.assertNotIn('smtp_password', json.loads((data / 'settings.json').read_bytes()))
        for name, content in guest_files.items():
            self.assertEqual((data.parent / 'sandbox_restore' / name).read_bytes(), content)
        # Restore stays inactive until the user's sandbox connection review.
        self.assertEqual(restored['sandbox_state'], 'restore_pending')
        graph = RamCheckpointStore(data / 'memory/pandora.kuzu', buffer_pool_mib=64)
        try:
            result = graph.connection.execute('MATCH (w:HarnessWorkflow) RETURN w.payload')
            self.assertEqual(json.loads(result.get_next()[0]), workflow); result.close()
        finally:
            graph.close()

    def test_unicode_normalization_collisions_rejected_before_mac_extraction(self):
        export_archive(self.store, self.profile['id'], self.archive)
        for names in [('host/café.txt', 'host/cafe\u0301.txt'),
                      ('host/café/one.txt', 'host/cafe\u0301/two.txt')]:
            with self.subTest(names=names):
                other = self.root / 'unicode-ambiguous.zip'
                with zipfile.ZipFile(self.archive) as source, zipfile.ZipFile(other, 'w') as target:
                    manifest = json.loads(source.read('manifest.json'))
                    for item in source.infolist():
                        if item.filename != 'manifest.json': target.writestr(item, source.read(item.filename))
                    for name in names:
                        target.writestr(name, b'fixture')
                        manifest['files'].append({'path': name, 'bytes': 7,
                                                  'sha256': hashlib.sha256(b'fixture').hexdigest()})
                        manifest['total_bytes'] += 7
                    target.writestr('manifest.json', json.dumps(manifest))
                before = len(self.store.list_profiles())
                with self.assertRaisesRegex(ValueError, 'colliding|conflicting'):
                    import_archive(self.store, other, 'Rejected')
                self.assertEqual(len(self.store.list_profiles()), before)


if __name__ == '__main__': unittest.main()
