import base64
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import uuid

from pandora.mini_task_executor import MiniTaskExecutor
from pandora.project_contract import schema, validate_project
from pandora import project_runtime as runtime
from pandora.project_runner import runtime_commands


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


class ProjectContractTests(unittest.TestCase):
    def test_private_control_and_full_batch_checks(self):
        run = str(uuid.uuid4())
        data = {'mode':'interact', 'run_id':run, 'actions':[{'type':'key','key':'left'}]}
        self.assertEqual(validate_project(data), data)
        for bad in [dict(data, owner='agent'), {'mode':'takeover','run_id':run},
                    dict(data, actions=data['actions']+[{'type':'move','x':1280,'y':10}])]:
            with self.assertRaises(ValueError):
                validate_project(bad)

    def test_launch_fingerprint_includes_binary_inputs_and_options(self):
        launch = validate_project({'mode': 'launch','runtime':'godot','expected_revision':'a'*64})
        def key(**changes):
            return runtime._build_id(dict(launch, **changes), 'project.godot', '/absent/godot')
        self.assertNotEqual(key(), key(args=['--verbose']))
        self.assertNotEqual(key(), key(assets=[{'path':'a','target':'a','expected_sha256':'b'*64}]))

    def test_launch_finite_schema_and_offline_defaults(self):
        payload = validate_project({'mode': 'launch', 'runtime': 'godot', 'expected_revision': 'a' * 64})
        self.assertEqual(payload['project_path'], '')
        self.assertTrue(payload['native'])
        self.assertEqual(payload['max_seconds'], 0)
        launch = next(branch for branch in schema()['oneOf'] if branch['properties']['mode']['const'] == 'launch')
        self.assertIn('expected_revision', launch['required'])
        self.assertFalse(launch['additionalProperties'])

    def test_reject_traversal_hashes_types_and_host_commands(self):
        for payload in (
            {'mode': 'list', 'project_path': '..'}, {'mode': 'list', 'project_path': '/data'},
            {'mode': 'inspect', 'path': 'C:/secret'}, {'mode': 'inspect', 'path': 'foo/../bar'},
            {'mode': 'save', 'path': 'x.py', 'content': '', 'expected_sha256': 'bad'},
            {'mode': 'launch', 'runtime': 'python', 'expected_revision': 'a' * 64, 'command': 'echo hi'},
            {'mode': 'launch', 'runtime': 'python', 'expected_revision': 'a' * 64, 'max_seconds': True},
            {'mode': 'launch', 'runtime': 'web', 'expected_revision': 'a' * 64, 'native': True},
            {'mode': 'logs', 'run_id': str(uuid.uuid4()), 'limit': 0},
            {'mode': 'stop', 'run_id': 'not-a-uuid'},
        ):
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                validate_project(payload)

    def test_assets_require_distinct_hashed_relative_targets(self):
        asset = {'path': 'models/a.glb', 'target': 'assets/a.glb', 'expected_sha256': 'a' * 64}
        payload = {'mode': 'launch', 'runtime': 'godot', 'expected_revision': 'b' * 64, 'assets': [asset]}
        self.assertEqual(validate_project(payload)['assets'], [asset])
        with self.assertRaises(ValueError):
            validate_project(dict(payload, assets=[asset, asset]))
        with self.assertRaises(ValueError):
            validate_project(dict(payload, assets=[dict(asset, target='../a')]))


class ProjectRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.executor = MiniTaskExecutor(self.temp.name, enabled=True)
        self.session = str(uuid.uuid4())
        self.executor.register_workspace(self.session)
        self.executor._save_files(self.session, {'game/main.py': 'print("start")\n', 'other.py': 'untouched'})

    def execute(self, **payload):
        return runtime.execute_project(self.executor, self.session, payload)

    def record_run(self, checkout, *, original=None):
        run_id = str(uuid.uuid4())
        directory = runtime._private_directory(runtime._run_directory(self.executor, self.session) / run_id)
        source = runtime._private_directory(directory / 'source')
        original = original or {'main.py': 'print("start")\n'}
        for name, content in original.items():
            target = source / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding='utf8')
        _, project = runtime.project_view(original)
        record = {'run_id': run_id, 'session_id': self.session, 'runtime': 'editor', 'state': 'exited',
                  'project_path': 'game', 'revision': project['revision'], 'created': time.time(),
                  'snapshot_files': project['files'], 'preview': {'kind': 'web', 'socket_path': None}}
        runtime._atomic_json(directory / 'status.json', record)
        runtime._atomic_json(directory / 'checkout.json', {'files': checkout, 'unsupported_files': []})
        return run_id, directory, record

    def test_project_manifest_is_scoped_and_revision_changes(self):
        before = self.execute(mode='list', project_path='game')['project']
        self.assertEqual([row['path'] for row in before['files']], ['main.py'])
        self.execute(mode='save', project_path='game', path='main.py', content='print("new")\n',
                     expected_sha256=sha('print("start")\n'))
        after = self.execute(mode='list', project_path='game')['project']
        self.assertNotEqual(before['revision'], after['revision'])
        self.assertEqual(self.executor._files(self.session)['other.py'], 'untouched')

    def test_inspect_and_save_compare_exact_unicode_content(self):
        saved = self.execute(mode='save', path='new.txt', content='é\n', expected_sha256='new')
        self.assertEqual(saved['file']['sha256'], sha('é\n'))
        inspected = self.execute(mode='inspect', path='new.txt', limit=1)
        self.assertEqual(inspected['file']['content'], 'é')
        self.assertEqual(inspected['file']['next_offset'], 1)
        with self.assertRaisesRegex(ValueError, 'exists'):
            self.execute(mode='save', path='new.txt', content='lost', expected_sha256='new')
        self.assertEqual(self.executor._files(self.session)['new.txt'], 'é\n')

    def test_cas_save_does_not_overwrite_inflight_executor_export(self):
        with closing(self.executor._db()) as db:
            db.execute('INSERT INTO requests(id,session,state) VALUES(?,?,?)', (str(uuid.uuid4()), self.session, 'running'))
            db.commit()
        with self.assertRaisesRegex(RuntimeError, 'busy'):
            self.execute(mode='save', path='new.txt', content='hello', expected_sha256='new')
        self.assertNotIn('new.txt', self.executor._files(self.session))

    def test_unregistered_session_cannot_browse_or_save(self):
        with self.assertRaises(FileNotFoundError):
            runtime.execute_project(self.executor, str(uuid.uuid4()), {'mode': 'list'})

    def test_launch_refuses_stale_revision_without_spawning(self):
        capabilities = {'profiles': {'python': {'available': True, 'executable': '/usr/bin/python3'}},
                        'native': {'available': False}}
        with patch.object(runtime, 'capabilities', return_value=capabilities), patch.object(runtime.subprocess, 'Popen') as popen:
            with self.assertRaisesRegex(ValueError, 'revision changed'):
                self.execute(mode='launch', runtime='python', project_path='game', expected_revision='0' * 64)
            popen.assert_not_called()

    def test_launch_replay_reuses_run_even_after_source_changes(self):
        request_id = str(uuid.uuid4())
        run_id = str(uuid.uuid5(uuid.UUID(self.session), request_id))
        payload = validate_project({'mode': 'launch', 'runtime': 'python', 'project_path': 'game', 'expected_revision': '0' * 64})
        directory = runtime._private_directory(runtime._run_directory(self.executor, self.session) / run_id)
        request_hash = runtime._sha(json.dumps(payload, sort_keys=True, separators=(',', ':')).encode())
        runtime._atomic_json(directory / 'status.json', {'run_id': run_id, 'session_id': self.session,
            'state': 'exited', 'created': time.time(), 'request_hash': request_hash})
        with patch.object(runtime.subprocess, 'Popen') as popen:
            response = runtime.execute_project(self.executor, self.session, payload, request_id=request_id)
            self.assertEqual(response['run']['run_id'], run_id)
            self.assertTrue(response['run']['replayed'])
            popen.assert_not_called()

    def test_changes_are_reviewable_and_apply_all_or_none_on_conflict(self):
        run_id, directory, _ = self.record_run({'main.py': 'print("edited")\n', 'new.txt': 'new'})
        reviewed = self.execute(mode='changes', run_id=run_id)
        self.assertIn('+print("edited")', reviewed['changes'][0]['unified_diff'])
        self.executor._save_files(self.session, {'game/main.py': 'agent changed', 'other.py': 'untouched'})
        with self.assertRaisesRegex(ValueError, 'no changes applied'):
            self.execute(mode='apply', run_id=run_id, paths=['main.py', 'new.txt'],
                         expected_changes_revision=reviewed['changes_revision'])
        self.assertNotIn('game/new.txt', self.executor._files(self.session))
        self.assertEqual((directory / 'source/main.py').read_text(), 'print("start")\n')

    def test_apply_rejects_changed_checkout_and_accepts_repeat_review_cycle(self):
        run_id, directory, _ = self.record_run({'main.py': 'first\n'})
        reviewed = self.execute(mode='changes', run_id=run_id)
        self.execute(mode='apply', run_id=run_id, paths=['main.py'], expected_changes_revision=reviewed['changes_revision'])
        self.assertEqual(self.execute(mode='changes', run_id=run_id)['changes'], [])
        runtime._atomic_json(directory / 'checkout.json', {'files': {'main.py': 'second\n'}, 'unsupported_files': []})
        with self.assertRaisesRegex(ValueError, 'changed after review'):
            self.execute(mode='apply', run_id=run_id, paths=['main.py'], expected_changes_revision=reviewed['changes_revision'])
        again = self.execute(mode='changes', run_id=run_id)
        self.execute(mode='apply', run_id=run_id, paths=['main.py'], expected_changes_revision=again['changes_revision'])
        self.assertEqual(self.executor._files(self.session)['game/main.py'], 'second\n')

    def test_unsupported_or_imported_asset_never_becomes_source_delete_or_add(self):
        run_id, directory, record = self.record_run({}, original={'main.py': 'print("start")\n'})
        runtime._atomic_json(directory / 'checkout.json', {'files': {'model.gltf': '{}'}, 'unsupported_files': ['main.py']})
        record['assets'] = [{'target': 'model.gltf'}]
        runtime._atomic_json(directory / 'status.json', record)
        self.assertEqual(self.execute(mode='changes', run_id=run_id)['changes'], [])

    def test_rolling_logs_preserve_absolute_byte_cursor(self):
        run_id, directory, _ = self.record_run({})
        runtime._atomic_json(directory / 'logs.json', {'offset': 200, 'data_base64': base64.b64encode(b'hello\xff\n').decode()})
        result = self.execute(mode='logs', run_id=run_id, offset=0, limit=5)['logs']
        self.assertEqual(result, {'content': 'hello', 'offset': 200, 'next_offset': 205, 'truncated': True})
        tail = self.execute(mode='logs', run_id=run_id, offset=205)['logs']
        self.assertEqual(tail['next_offset'], 207)

    def test_run_ownership_and_pid_reuse_are_rejected(self):
        run_id, directory, record = self.record_run({})
        record.update(state='running', supervisor_pid=123, supervisor_start_tick='old', created=0)
        runtime._atomic_json(directory / 'status.json', record)
        with patch.object(runtime, 'process_identity', return_value='new'), patch.object(runtime.os, 'kill') as kill:
            status = self.execute(mode='status', run_id=run_id)
            self.assertEqual(status['run']['state'], 'lost')
            self.execute(mode='stop', run_id=run_id)
            kill.assert_not_called()
        record['session_id'] = str(uuid.uuid4())
        runtime._atomic_json(directory / 'status.json', record)
        with self.assertRaises(PermissionError):
            self.execute(mode='status', run_id=run_id)

    def test_namespace_command_has_no_host_desktop_network_or_writable_service_mount(self):
        config = {'executable': '/opt/pandora-projects/godot/godot', 'native_tools': {'novnc': '/usr/share/novnc'}}
        command = runtime.build_sandbox_command(Path('/state/run'), Path('/tmp/private'), config)
        self.assertIn('--unshare-all', command)
        self.assertIn('--die-with-parent', command)
        self.assertIn('--clearenv', command)
        self.assertNotIn('--preserve-fds', command)  # Ubuntu24.04 bwrap inherits pass_fds directly.
        self.assertNotIn('--share-net', command)
        self.assertNotIn('--bind', command)
        self.assertNotIn('/data', command)
        self.assertNotIn('/tmp/.X11-unix', command)
        self.assertIn('/opt/pandora-projects/godot', command)

    def test_runtime_commands_use_fixed_argv_and_private_build_outputs(self):
        builds, command = runtime_commands({'runtime': 'cpp', 'executable': '/usr/bin/g++',
            'entry': 'hello.cpp', 'args': ['; rm -rf /']})
        self.assertEqual(command, ['/runtime/app', '; rm -rf /'])
        self.assertEqual(builds[0][-2:], ['-o', '/runtime/app'])
        builds, command = runtime_commands({'runtime': 'cmake', 'executable': '/usr/bin/cmake', 'entry': 'bin/game', 'args': []})
        self.assertEqual(command, ['/runtime/build/bin/game'])
        self.assertIn('/runtime/build', builds[0])

    def test_godot_imports_fresh_assets_before_play_in_private_checkout(self):
        builds, play = runtime_commands({'runtime': 'godot',
            'executable': '/opt/pandora-projects/godot/godot',
            'entry': 'game/project.godot', 'args': ['--verbose']})
        self.assertEqual(len(builds), 1)
        self.assertEqual(builds[0][-3:], ['--headless', '--editor', '--import'])
        self.assertEqual(builds[0][builds[0].index('--path') + 1], '/work/game')
        self.assertEqual(play[play.index('--audio-driver') + 1], 'Dummy')
        self.assertNotIn('--editor', play)
        self.assertEqual(play[-1], '--verbose')

    def test_editor_uses_bounded_heap_and_wasm_fallback_without_relaxing_resource_limits(self):
        config = {'runtime': 'editor', 'executable': '/opt/pandora-projects/editor/bin/code-server',
                  'native_tools': {'novnc': None}}
        command = runtime.build_sandbox_command(Path('/state/run'), Path('/tmp/private'), config)
        self.assertEqual(command[command.index('NODE_OPTIONS') + 1],
                         '--disable-wasm-trap-handler --max-old-space-size=512')
        self.assertEqual(runtime.RUNTIME_LIMITS['address_space_bytes'], 8 * 1024**3)

    def test_asset_targets_cannot_shadow_sources_or_asset_directories(self):
        assets = [{'path': 'data.glb', 'target': 'main.py/child', 'expected_sha256': 'a' * 64}]
        with self.assertRaisesRegex(ValueError, 'collides'):
            runtime._copy_assets(self.executor, self.session, assets, Path(self.temp.name), {'main.py': ''})
        assets = [{'path': 'a', 'target': 'assets', 'expected_sha256': 'a' * 64},
                  {'path': 'b', 'target': 'assets/model.glb', 'expected_sha256': 'b' * 64}]
        with self.assertRaisesRegex(ValueError, 'collides'):
            runtime._copy_assets(self.executor, self.session, assets, Path(self.temp.name), {})

    def test_asset_read_is_descriptor_bounded_and_hash_checked(self):
        import stat
        source = Path(self.temp.name) / 'source'
        source.mkdir()
        payload = {'path': 'model.glb', 'target': 'model.glb', 'expected_sha256': '0' * 64}
        info = SimpleNamespace(st_mode=stat.S_IFREG | 0o600, st_nlink=1, st_size=3, st_mtime_ns=1, st_ctime_ns=1)
        with patch.object(self.executor, '_data_directory', return_value=Path('/data')), \
             patch.object(runtime.os, 'O_DIRECTORY', 0x10000, create=True), \
             patch.object(runtime.os, 'O_NOFOLLOW', 0x20000, create=True), \
             patch.object(runtime.os, 'O_NONBLOCK', 0x40000, create=True), \
             patch.object(runtime.os, 'open', side_effect=[10, 11]) as opened, \
             patch.object(runtime.os, 'close'), patch.object(runtime.os, 'fstat', return_value=info), \
             patch.object(runtime.os, 'read', side_effect=[b'abc', b'']):
            with self.assertRaisesRegex(ValueError, 'changed after inspection'):
                runtime._copy_assets(self.executor, self.session, [payload], source, {})
            self.assertEqual(opened.call_args_list[1].kwargs, {'dir_fd': 10})
            self.assertTrue(opened.call_args_list[1].args[1] & runtime.os.O_NOFOLLOW)


if __name__ == '__main__':
    unittest.main()
