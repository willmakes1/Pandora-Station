"""No downloads, subprocesses, environment writes or model startup."""
import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('macos_installer', ROOT / 'distribution/installer/macos.py')
installer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(installer)


class MacInstallerTests(unittest.TestCase):
    def test_current_macs(self):
        for arch in ('arm64', 'x86_64'):
            for version in ((3, 11), (3, 12)):
                self.assertEqual('', installer.host_error('Darwin', '13.0', arch, version))

    def test_old_macos_rejected_before_mutation(self):
        self.assertIn('macOS 13', installer.host_error('Darwin', '10.13.6', 'x86_64', (3, 12)))

    def test_rosetta_rejected(self):
        self.assertIn('Rosetta', installer.host_error('Darwin', '15.0', 'x86_64', (3, 12), True))

    def test_windows_and_unsupported_python_rejected(self):
        self.assertIn('Windows', installer.host_error('Windows', '', 'AMD64', (3, 13)))
        self.assertIn('3.12', installer.host_error('Darwin', '14.0', 'arm64', (3, 14)))

    def test_noninteractive_needs_explicit_software_consent(self):
        with patch.object(installer.sys.stdin, 'isatty', return_value=False):
            with self.assertRaisesRegex(RuntimeError, 'Cancelled'):
                installer.confirm('Install?')
            installer.confirm('Install?', accepted=True)

    def test_workspace_default_and_explicit_capacity(self):
        self.assertEqual(32, installer.parse_args(['workspace']).work_disk_gib)
        self.assertEqual(64, installer.parse_args(['workspace', '--work-disk-gib', '64']).work_disk_gib)
        with self.assertRaises(SystemExit):
            installer.parse_args(['workspace', '--work-disk-gib', '0'])

    def test_root_is_current_checkout(self):
        self.assertEqual(ROOT, installer.ROOT)

    def test_arc_acquisition_requires_software_consent(self):
        args = installer.parse_args(['arc'])
        with patch.object(installer, 'validate_environment', return_value=Path('/env/python')), \
             patch.object(installer, 'confirm', side_effect=RuntimeError('Cancelled')), \
             patch.object(installer, 'run') as run:
            with self.assertRaisesRegex(RuntimeError, 'Cancelled'):
                installer.arc(args)
            run.assert_not_called()

    def test_launcher_lf_and_shebang(self):
        value = (ROOT / 'Pandora.command').read_bytes()
        self.assertTrue(value.startswith(b'#!/bin/bash\n'))
        self.assertNotIn(b'\r', value)


if __name__ == '__main__':
    unittest.main()
