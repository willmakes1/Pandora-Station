"""Native desktop/profile check using only disposable data and no model weights.

Run on Windows, Apple Silicon and Intel macOS. Real inference, microphone
permissions and VM execution require separate platform evidence.
"""
from pathlib import Path
import json
import os
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')


def main():
    with tempfile.TemporaryDirectory(prefix='pandora-desktop-smoke-') as temp:
        root = Path(temp).resolve()
        # Freeze the profile before importing any application module. Never
        # monkeypatch DATA after consumers have bound their storage roots.
        os.environ['PANDORA_STATION_HOME'] = str(root / 'station')
        os.environ['PANDORA_AGENT_PROFILE'] = 'default'
        import kuzu
        import quickjs
        from pandora import config
        from pandora.agent_profiles import ProfileStore, ProfileLease
        from pandora.agent_archive import export_archive, import_archive
        from pandora.avatar_view import configure_avatar_renderer
        from pandora.portable_setup import build_setup_plan, detect_hardware
        from pandora.sandbox_runtime_sync import FILES, runtime_bundle
        # Construct the real operator update package from this checkout, without
        # connecting to any guest. Python import checks cannot find missing .sh
        # resources used by runtime synchronization.
        bundle, bundle_digest = runtime_bundle(Path(__file__).resolve().parents[1])
        assert set(bundle) == set(FILES) | {'local_workspace_entry.sh'}
        assert len(bundle_digest) == 64 and all(row['content'] for row in bundle.values())
        assert config.PROFILE_ID == 'default'
        assert config.DATA.is_relative_to(root)
        store = ProfileStore()
        original = store.create('Smoke source')
        data = Path(original['data_root']); (data / 'memory').mkdir()
        db = kuzu.Database(str(data / 'memory/pandora.kuzu'), buffer_pool_size=64 * 1024**2)
        conn = kuzu.Connection(db)
        result = conn.execute('RETURN 1 AS value')
        assert result.get_next()[0] == 1
        result.close(); conn.close(); db.close()
        (data / 'fixture.bin').write_bytes(bytes(range(256)))
        archive = root / 'fixture.pandora-agent'
        export_archive(store, original['id'], archive)
        imported = import_archive(store, archive, 'Smoke restored')
        restored = Path(imported['data_root'])
        assert (restored / 'fixture.bin').read_bytes() == bytes(range(256))
        assert store.selected_id() == 'default'
        assert imported['restore_review_required'] and imported['sandbox_state'] == 'not_configured'
        with ProfileLease(data):
            try:
                export_archive(store, original['id'], root / 'must-not-export.pandora-agent')
            except RuntimeError:
                pass
            else:
                raise AssertionError('A profile in use was exported')
        assert quickjs.Context().eval('6 * 7') == 42
        configure_avatar_renderer()
        from PyQt6.QtWidgets import QApplication
        from pandora.gui import MainWindow
        from pandora.agent_profiles_ui import AgentProfilesDialog
        import pandora.app  # Import controller, never activate it.
        application = QApplication.instance() or QApplication([])
        settings = config.load_settings()
        assert not any(settings.get(key) for key in (
            'owner_email_enabled', 'agent_web_access_enabled', 'agent_web_interaction_enabled',
            'agent_web_allow_all_domains', 'agent_web_allowed_sites', 'trained_voice_id'))
        window = MainWindow(); window.apply_settings(settings)
        assert window.settings_workspace.tabs.count() == 3
        assert window.memory_panel.isAncestorOf(window.user_updates_button)
        assert window.studio_splitter.widget(1) is window.generation_rain
        assert window.studio_splitter.widget(0).isAncestorOf(window.harley_toolbar)
        dialog = AgentProfilesDialog(window, store=store, current_id='default')
        assert dialog.profiles.count() >= 3
        dialog.close()
        window.shutdown_avatar(); window.close_generated_image_viewer(); window.close()
        application.processEvents()
        plan = build_setup_plan(detect_hardware())
        assert plan['download_approval_required']
        assert config.DATA.is_relative_to(root)
    print(json.dumps({'passed': True, 'platform': sys.platform,
        'checks': ['isolated_profile', 'archive_binary_roundtrip', 'writer_lock', 'kuzu', 'quickjs',
                   'private_defaults', 'studio_layout', 'settings_ui', 'profile_manager',
                   'hardware_setup_plan', 'runtime_bundle_resources'],
        'model_inference': False, 'vm_execution': False}))


if __name__ == '__main__':
    main()
