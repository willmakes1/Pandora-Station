"""Mac sandbox contracts; these do not claim a live macOS/guest smoke test."""
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import tarfile
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('mac_workspace_setup',
    ROOT / 'distribution/installer/setup_workspace_macos.py')
setup = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(setup)


class MacWorkspaceTests(unittest.TestCase):
    def test_create_uses_native_unshared_vm_and_disk_overhead(self):
        command = setup.create_argv('/opt/homebrew/bin/limactl', 'pandora-01234567', 32, 2, 4)
        self.assertIn('--plain', command)
        self.assertIn('--mount-none', command)
        self.assertIn('--arch=default', command)
        self.assertIn('--vm-type=vz', command)
        self.assertIn('--disk=48', command)
        self.assertEqual(command[-1], 'template:ubuntu-24.04')

    def test_transport_preserves_stdin_and_never_runs_guest_code_on_host(self):
        command = setup.shell_argv('/opt/homebrew/bin/limactl', 'pandora-01234567',
            ['/bin/sh', setup.ENTRY], start=True)
        self.assertEqual(command[0], '/opt/homebrew/bin/limactl')
        self.assertIn('--workdir=/', command)
        self.assertIn('--start', command)
        self.assertEqual(command[-5:], ['sudo', '-n', '--', '/bin/sh', setup.ENTRY])
        self.assertNotIn('--preserve-env', command)
        self.assertNotIn('--sync', command)

    def test_arc_uses_configured_lima_instance_and_refuses_unverified_workspace(self):
        from pandora import workspace_backend
        with tempfile.TemporaryDirectory() as temporary:
            config = Path(temporary) / 'config.json'
            data = {'backend': 'lima', 'location': 'this_pc', 'distro': 'pandora-01234567',
                    'executor_available': True}
            config.write_text(json.dumps(data))
            with patch.object(workspace_backend, 'workspace_config_path', return_value=config), \
                    patch.object(workspace_backend.sys, 'platform', 'darwin'), \
                    patch('shutil.which', return_value='/opt/homebrew/bin/limactl'):
                argv = workspace_backend.configured_local_operator_argv(
                    ['/usr/bin/python3', '/opt/pandora-arc/launch_scored.py'])
                self.assertIn('pandora-01234567', argv)
                self.assertNotIn('wsl.exe', argv)
                self.assertEqual(argv[-1], '/opt/pandora-arc/launch_scored.py')
                data['executor_available'] = False
                config.write_text(json.dumps(data))
                with self.assertRaisesRegex(RuntimeError, 'not passed'):
                    workspace_backend.configured_local_operator_argv(['/usr/bin/python3'])

    def test_payload_excludes_user_files_and_normalizes_scripts(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / 'pandora').mkdir()
            (root / 'pandora/mini_task_executor.py').write_bytes(b'# public\r\n')
            (root / 'pandora/.env').write_text('SECRET=not transferred')
            (root / 'pandora/private_integrations.py').write_text('PRIVATE=not_transferred')
            (root / 'user_data').mkdir()
            (root / 'user_data/private.json').write_text('{"private":true}')
            (root / 'models').mkdir()
            (root / 'models/private.gguf').write_bytes(b'not transferred')
            with tarfile.open(fileobj=io.BytesIO(setup.public_payload(root)), mode='r:gz') as bundle:
                names = bundle.getnames()
                self.assertIn('pandora/mini_task_executor.py', names)
                self.assertTrue(all(name.startswith(('pandora/', 'workspace/')) for name in names))
                self.assertNotIn('pandora/.env', names)
                self.assertNotIn('pandora/private_integrations.py', names)
                self.assertEqual(bundle.extractfile('pandora/mini_task_executor.py').read(), b'# public\n')
                self.assertTrue(all(member.isfile() for member in bundle))

    def test_receipt_repair_preserves_identity_and_refuses_resize_or_foreign_vm(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            path = root / 'receipt.json'
            receipt = setup.load_receipt(path, root, 32)
            setup.atomic_json(path, receipt)
            self.assertEqual(setup.load_receipt(path, root, 32), receipt)
            with self.assertRaisesRegex(ValueError, 'resize'):
                setup.load_receipt(path, root, 64)
            receipt['distro'] = 'default'
            setup.atomic_json(path, receipt)
            with self.assertRaisesRegex(ValueError, 'belong'):
                setup.load_receipt(path, root, 32)

    def test_failed_real_guest_check_never_enables_executor(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            (root / 'pandora').mkdir()
            (root / 'pandora/mini_task_executor.py').write_text('# public')
            def fake_run(command, **kwargs):
                raw = json.dumps({'passed': False}).encode() if command[-1].endswith('verification.json') else b''
                return subprocess.CompletedProcess(command, 0, stdout=raw, stderr=b'')
            with patch.object(setup.sys, 'platform', 'darwin'), \
                    patch.object(setup.platform, 'mac_ver', return_value=('14.0', (), '')), \
                    patch.object(setup.platform, 'machine', return_value='arm64'), \
                    patch.object(setup, 'find_executable', return_value='/opt/homebrew/bin/limactl'), \
                    patch.object(setup.subprocess, 'check_output', side_effect=['limactl version 2.0.0', '']), \
                    patch.object(setup.subprocess, 'run', side_effect=fake_run):
                with self.assertRaisesRegex(RuntimeError, 'boundary checks failed'):
                    setup.setup(root)
            self.assertFalse((root / 'user_data/local_vm/config.json').exists())
            self.assertEqual(json.loads((root / 'user_data/install/workspace.json').read_text())['state'], 'preparing')


if __name__ == '__main__':
    unittest.main()
