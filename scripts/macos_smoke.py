"""No-model desktop smoke for a clean checkout; never load a user's settings."""
from pathlib import Path
import os
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')


def main():
    import kuzu
    import quickjs
    from pandora.avatar_view import configure_avatar_renderer
    configure_avatar_renderer()
    from PyQt6.QtWidgets import QApplication
    from pandora.gui import MainWindow
    import pandora.app  # Import the full controller without starting autonomous work.
    from pandora.portable_setup import build_setup_plan, detect_hardware
    with tempfile.TemporaryDirectory(prefix='pandora-macos-smoke-') as temp:
        db = kuzu.Database(str(Path(temp) / 'graph'), buffer_pool_size=64 * 1024**2)
        conn = kuzu.Connection(db)
        result = conn.execute('RETURN 1 AS value')
        assert result.get_next()[0] == 1
        result.close()
        conn.close()
        db.close()
        assert quickjs.Context().eval('6 * 7') == 42
        # Redirect settings before construction; no models, VM or app controller.
        import pandora.config as config
        import pandora.gui as gui
        config.DATA = Path(temp)
        if hasattr(gui, 'DATA'):
            gui.DATA = Path(temp)
        application = QApplication.instance() or QApplication([])
        window = MainWindow()
        window.apply_settings(config.load_settings())
        assert window.pages.count() >= 6
        window.shutdown_avatar()
        window.close_generated_image_viewer()
        window.close()
        application.processEvents()
        plan = build_setup_plan(detect_hardware())
        assert plan['download_approval_required']
    print('PASS: app imports, Qt window/settings, Kuzu query, QuickJS, hardware plan; no inference or VM test.')


if __name__ == '__main__':
    main()
