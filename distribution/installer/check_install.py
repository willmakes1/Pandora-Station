"""Fast import/UI checks; no microphone, models, trials or host control."""
import argparse
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--app-root', required=True, type=Path)
    args = parser.parse_args()
    root = args.app_root.resolve()
    sys.path.insert(0, str(root))
    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
    from pandora.config import ROOT, DEFAULTS, load_settings
    if ROOT.resolve() != root:
        raise ValueError('Another Pandora installation was imported.')
    from pandora.app import Controller
    from pandora.harley_tray import HarleyTray
    from pandora.gui import MainWindow
    from pandora.visual_trials_view import VisualTrialsView
    from PyQt6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    window.apply_settings(load_settings())
    assert hasattr(window, 'installation_setup_requested')
    assert window.joint_work_button.isHidden()
    assert not hasattr(window, 'commercial_facts_button')
    assert DEFAULTS['user_title'] == 'User'
    assert DEFAULTS['speech_models_enabled'] is False
    assert DEFAULTS['reflection_enabled'] is False
    assert DEFAULTS['autonomous_decisions'] is False
    assert DEFAULTS['tts_model'] == 'kokoro'
    assert not DEFAULTS['reference_path'] and not DEFAULTS['reference_text']
    assert 'bitcoin_address' not in DEFAULTS['creator_mission']
    trials = VisualTrialsView(window)
    assert [trials.tabs.tabText(i) for i in range(trials.tabs.count())] == ['Set up', 'Watch', 'Results']
    assert not trials._running and not trials.results
    trials.close()
    trials.deleteLater()
    window.close()
    app.processEvents()
    print('Pandora GUI, ARC tabs, neutral defaults, controller and local tray imports passed. Models/sandbox were not executed.')


if __name__ == '__main__':
    main()
