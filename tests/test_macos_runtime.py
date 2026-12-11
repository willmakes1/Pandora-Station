"""No model loads or network access; exercise native-platform routing."""
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch, MagicMock

from pandora import avatar_rendering, platform_runtime, system_resources, model_runtimes
from pandora.owned_process import OwnedProcessJob


class MacRuntimeTests(unittest.TestCase):
    def test_avatar_does_not_inject_direct3d_on_mac(self):
        env = {}
        with patch('sys.platform', 'darwin'):
            result = avatar_rendering.configure_environment(env)
        self.assertEqual(result['mode'], 'native')
        self.assertNotIn('QSG_RHI_BACKEND', env)
        self.assertNotIn('QTWEBENGINE_CHROMIUM_FLAGS', env)

    def test_native_runtime_keeps_explicit_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            expected = Path(tmp) / 'custom-server'
            with patch.dict(os.environ, {'PANDORA_LLAMA_SERVER': str(expected)}):
                self.assertEqual(platform_runtime.native_llama_server(tmp), expected)

    def test_headless_mac_configures_both_software_compositors(self):
        env = {'QT_QPA_PLATFORM': 'offscreen', 'QTWEBENGINE_CHROMIUM_FLAGS': '--enable-logging'}
        with patch('sys.platform', 'darwin'):
            result = avatar_rendering.configure_environment(env)
            avatar_rendering.configure_environment(env)
        self.assertEqual(result['mode'], 'software')
        self.assertEqual(env['QT_QUICK_BACKEND'], 'software')
        self.assertEqual(env['QTWEBENGINE_CHROMIUM_FLAGS'], '--enable-logging --disable-gpu')
        self.assertNotIn('QSG_RHI_BACKEND', env)
        self.assertNotIn('--no-sandbox', env['QTWEBENGINE_CHROMIUM_FLAGS'])

    def test_cocoa_mac_keeps_native_renderer(self):
        env = {'QT_QPA_PLATFORM': 'cocoa'}
        with patch('sys.platform', 'darwin'):
            result = avatar_rendering.configure_environment(env)
        self.assertEqual(result['mode'], 'native')
        self.assertNotIn('QT_QUICK_BACKEND', env)
        self.assertNotIn('QTWEBENGINE_CHROMIUM_FLAGS', env)

    def test_web_profile_outlives_page_when_parent_is_deleted_first(self):
        # Reproduce competing parent destruction without starting Chromium.
        from PyQt6 import sip
        from PyQt6.QtCore import QObject, QEvent, QCoreApplication
        from PyQt6.QtWidgets import QApplication
        from pandora.avatar_view import retire_webengine_view
        os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
        application = QApplication.instance() or QApplication([])
        parent = QObject()
        profile = QObject(parent)  # Created before the view, like AvatarWidget.
        view = QObject(parent)
        page = QObject(view)
        completed = retire_webengine_view(view, page, profile)
        self.assertFalse(completed.is_set())
        sip.delete(parent)  # Parent disappears before queued view retirement.
        self.assertTrue(sip.isdeleted(page))
        self.assertFalse(sip.isdeleted(profile))
        self.assertFalse(completed.is_set())
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        self.assertTrue(sip.isdeleted(profile))
        self.assertTrue(completed.is_set())

    def test_fast_shutdown_waits_for_both_deferred_delete_turns(self):
        from PyQt6 import sip
        from PyQt6.QtCore import QObject, QEvent, QCoreApplication
        from PyQt6.QtWidgets import QApplication
        from pandora.avatar_view import retire_webengine_view
        from pandora.gui import MainWindow
        from types import SimpleNamespace
        os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
        application = QApplication.instance() or QApplication([])
        parent = QObject()
        profile, view = QObject(parent), QObject(parent)
        page = QObject(view)
        complete = retire_webengine_view(view, page, profile)
        window = SimpleNamespace(_avatar_retirements=[complete])
        self.assertTrue(MainWindow.avatar_shutdown_pending(window))
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        self.assertTrue(sip.isdeleted(page))
        self.assertFalse(sip.isdeleted(profile))
        self.assertTrue(MainWindow.avatar_shutdown_pending(window))
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        self.assertTrue(sip.isdeleted(profile))
        self.assertFalse(MainWindow.avatar_shutdown_pending(window))
        self.assertEqual(complete._webengine_owners, ())
        sip.delete(parent)

    def test_platform_runtime_options(self):
        with patch('sys.platform', 'darwin'):
            self.assertEqual(model_runtimes.runtime_choices('qwen35-9b-q4')[0][0], 'auto')
            self.assertEqual(model_runtimes.runtime_choices('qwen38-27b-ai3'), ())
            self.assertEqual(len(model_runtimes.runtime_choices('qwen4-35b-a3b-q4')), 1)

    def test_macos_native_resource_query(self):
        # Patch only this module's os facade; global os.name controls Path type.
        fake_os = MagicMock(name='posix_os')
        fake_os.name = 'posix'
        replies = ['8\n', '34359738368\n', 'Mach Virtual Memory Statistics: (page size of 16384 bytes)\nPages free: 100.\nPages inactive: 200.\nPages speculative: 3.\n']
        with patch.object(system_resources, 'os', fake_os), patch('sys.platform', 'darwin'), patch.object(system_resources, '_command', side_effect=replies):
            result = system_resources.system_resources()
        self.assertEqual(result['physical_cores'], 8)
        self.assertEqual(result['total_bytes'], 34359738368)
        self.assertEqual(result['available_bytes_at_capture'], 303 * 16384)

    def test_posix_job_refuses_shared_parent_group(self):
        fake_os = MagicMock()
        fake_os.name = 'posix'
        fake_os.getpgid.return_value = 50
        fake_os.getpgrp.return_value = 50
        proc = MagicMock(pid=99)
        with patch('pandora.owned_process.os', fake_os):
            with self.assertRaisesRegex(RuntimeError, 'new session'):
                OwnedProcessJob(proc)
        fake_os.killpg.assert_not_called()

    def test_posix_job_kills_only_its_group_once(self):
        fake_os = MagicMock()
        fake_os.name = 'posix'
        fake_os.getpgid.return_value = 99
        fake_os.getpgrp.return_value = 50
        proc = MagicMock(pid=99)
        with patch('pandora.owned_process.os', fake_os), patch('pandora.owned_process.signal', MagicMock(SIGKILL=9)):
            job = OwnedProcessJob(proc)
            job.close(wait_timeout=1)
            job.close()
        fake_os.killpg.assert_called_once()
        self.assertEqual(fake_os.killpg.call_args.args[0], 99)
        proc.wait.assert_called_once_with(timeout=1)

    def test_cached_metal_launch_uses_native_device(self):
        from pandora import cached_llama
        with tempfile.TemporaryDirectory() as tmp:
            executable, model, projector = (Path(tmp) / name for name in ('llama-server', 'model.gguf', 'mmproj.gguf'))
            for path in (executable, model, projector):
                path.write_bytes(b'fixture')
            with patch('sys.platform', 'darwin'), patch.object(cached_llama, 'legacy_runtime_executable', return_value=executable), \
                 patch.object(cached_llama, 'cached_projector', return_value=projector), \
                 patch.object(cached_llama, 'launch_metadata', return_value={}), \
                 patch.object(cached_llama, 'OwnedProcessJob'), patch.object(cached_llama.threading.Thread, 'start'), \
                 patch.object(cached_llama.subprocess, 'Popen') as popen, \
                 patch.object(cached_llama, 'worker_gpu_environment') as cuda_environment:
                server = cached_llama.CachedLlamaServer()
                server._start(('qwen35-9b-q4', 16384, True, 6, 'auto'), model)
                command = popen.call_args.args[0]
                self.assertNotIn('CUDA0', command)
                self.assertNotIn('--no-mmproj-offload', command)
                self.assertIn('--fit', command)
                cuda_environment.assert_not_called()
                # Fixtures do not start a process; remove the owned temporary files.
                server.log.close()
                server.keyfile.unlink()

    @unittest.skipIf(os.name == 'nt', 'requires POSIX process groups')
    def test_real_posix_owned_process_shutdown(self):
        import subprocess, sys
        proc = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'], start_new_session=True)
        try:
            OwnedProcessJob(proc).close(wait_timeout=3)
            self.assertIsNotNone(proc.poll())
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()


if __name__ == '__main__':
    unittest.main()
