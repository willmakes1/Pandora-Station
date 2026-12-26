"""Offscreen preference checks; no app session or model worker is started."""
import os

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import pytest
from PyQt6.QtWidgets import QApplication

from pandora import config
from pandora.cache import DORY2_MODEL_ID as DORY
from pandora.gui import MainWindow


def test_lookup_controls_work_at_one_loop_and_preserve_model_preferences(monkeypatch, tmp_path):
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(config, 'DATA', tmp_path)
    monkeypatch.setattr('pandora.gpu_devices.gpu_inventory', lambda **kwargs: [])
    monkeypatch.setattr('pandora.vision_defaults.local_vision_catalog', lambda *args, **kwargs: [])
    monkeypatch.setattr('pandora.dory_runtime.native_available', lambda: True)
    window = MainWindow()
    try:
        window.set_cached_agent_models([DORY])
        settings = dict(config.DEFAULTS, agent_provider='llama_cached', agent_model=DORY,
                        agent_model_engines={DORY: 'strata_dory'}, agent_context=98304,
                        agent_temperature=.78, agent_top_p=.91, agent_top_k=21, agent_min_p=.04,
                        dory_loops=4, agent_dory_self_draft=True, agent_dory_parallel_draft=True,
                        agent_dory_draft_tokens=3, reasoning_gpu_device='auto')
        window.apply_settings(settings)
        before = window.settings()
        window.agent_dory_lookup_draft.setChecked(True)
        assert not window.agent_dory_self_draft.isChecked()
        assert not window.agent_dory_parallel_draft.isChecked()
        assert not window.agent_dory_adaptive_draft.isChecked()
        assert window.agent_dory_draft_tokens_label.text() == 'Lookup batch (Experimental)'
        for depth in (1, 2, 3, 4):
            window.dory_loops.setCurrentIndex(window.dory_loops.findData(depth))
            assert window.agent_dory_lookup_draft.isEnabled()
            assert window.agent_dory_draft_tokens.isEnabled()
        window.dory_loops.setCurrentIndex(window.dory_loops.findData(1))
        assert not window.agent_dory_self_draft.isEnabled()
        after = window.settings()
        preserved = ('agent_context', 'agent_temperature', 'agent_top_p', 'agent_top_k', 'agent_min_p',
                     'agent_dory_draft_tokens', 'agent_model_engines', 'agent_max_tokens')
        assert {key: before[key] for key in preserved} == {key: after[key] for key in preserved}
        assert after['agent_context'] == 98304 and after['agent_dory_draft_tokens'] == 3
        config.save_settings(after)
        window.apply_settings(config.load_settings())
        assert window.agent_dory_lookup_draft.isChecked() and window.dory_loops.currentData() == 1
        with pytest.raises(ValueError, match='Lookup Drafting cannot'):
            window.apply_settings({'agent_dory_self_draft': True})
        assert window.agent_dory_lookup_draft.isChecked()
        window.dory_loops.setCurrentIndex(window.dory_loops.findData(4))
        window.agent_dory_self_draft.setChecked(True)
        assert not window.agent_dory_lookup_draft.isChecked()
        assert window.agent_dory_draft_tokens_label.text() == 'Lookup batch (Experimental)'
        assert not window.agent_dory_draft_tokens.isEnabled()
        assert window.agent_dory_draft_tokens.currentData() == 3
        assert not window.agent_dory_parallel_draft.isChecked()
    finally:
        window.close()
        window.deleteLater()
        app.processEvents()
