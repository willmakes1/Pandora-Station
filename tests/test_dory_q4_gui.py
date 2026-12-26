"""Offscreen Q4 settings exercise, without a model or live profile."""
import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
import pytest
from PyQt6.QtWidgets import QApplication
from pandora import config
from pandora.cache import DORY2_MODEL_ID as DORY
from pandora.gui import MainWindow

@pytest.mark.parametrize('context',(98304,128000))
def test_q4_controls_preserve_context_sampling_and_fixed_three(tmp_path,monkeypatch,context):
    app=QApplication.instance() or QApplication([])
    monkeypatch.setattr(config,'DATA',tmp_path)
    monkeypatch.setattr('pandora.gpu_devices.gpu_inventory',lambda **kwargs:[])
    monkeypatch.setattr('pandora.vision_defaults.local_vision_catalog',lambda *args,**kwargs:[])
    monkeypatch.setattr('pandora.dory_runtime.native_available',lambda:True)
    window=MainWindow()
    try:
        window.set_cached_agent_models([DORY])
        saved=dict(config.DEFAULTS,agent_provider='llama_cached',agent_model=DORY,
                   agent_model_engines={DORY:'strata_dory'},agent_context=context,
                   agent_temperature=.78,agent_top_p=.91,agent_top_k=21,agent_min_p=.04,
                   dory_loops=4,agent_dory_self_draft=True,agent_dory_draft_tokens=3,
                   reasoning_gpu_device='auto')
        window.apply_settings(saved)
        before=window.settings()
        window.agent_dory_q4_lanes.setChecked(True)
        for key in ('agent_dory_self_draft','agent_dory_lookup_draft','agent_dory_adaptive_draft','agent_dory_parallel_draft'):
            assert not getattr(window,key).isChecked()
        for depth in (1,2,3,4):
            window.dory_loops.setCurrentIndex(window.dory_loops.findData(depth))
            assert window.agent_dory_q4_lanes.isEnabled()
            assert window.agent_dory_lane_count.isEnabled()
        window.agent_dory_lane_count.setCurrentIndex(window.agent_dory_lane_count.findData(4))
        window.agent_dory_lookahead.setCurrentIndex(window.agent_dory_lookahead.findData(16))
        after=window.settings()
        preserved=('agent_context','agent_temperature','agent_top_p','agent_top_k','agent_min_p',
                   'agent_dory_draft_tokens','agent_model_engines','agent_max_tokens')
        assert {k:after[k] for k in preserved}=={k:before[k] for k in preserved}
        config.save_settings(after)
        window.apply_settings(config.load_settings())
        assert window.agent_dory_q4_lanes.isChecked()
        assert window.agent_dory_lane_count.currentData()==4
        assert window.agent_dory_lookahead.currentData()==16
        assert window.agent_dory_lookahead.count()==22
        assert 'fits the ceiling' in window.agent_dory_lookahead.toolTip()
        for limit in (24,32,48,64,96,128,40,17):
            window.apply_settings({'agent_dory_lookahead':limit})
            current=window.settings()
            assert current['agent_dory_lookahead']==limit
            assert {k:current[k] for k in preserved}=={k:before[k] for k in preserved}
        config.save_settings(window.settings())
        window.apply_settings(config.load_settings())
        assert window.agent_dory_lookahead.currentData()==17
        with pytest.raises(ValueError,match='Shared Q4 lanes cannot'):
            window.apply_settings({'agent_dory_self_draft':True})
        with pytest.raises(ValueError,match='lookahead'):
            window.apply_settings({'agent_dory_lookahead':129})
        window.agent_dory_lookup_draft.setChecked(True)
        assert window.agent_dory_q4_lanes.isChecked()
        window.agent_dory_self_draft.setChecked(True)
        assert not window.agent_dory_q4_lanes.isChecked()
        assert not window.agent_dory_lookup_draft.isChecked()
        assert window.agent_dory_draft_tokens.currentData()==3
        assert window.agent_dory_lane_count.isHidden()
    finally:
        window.close();window.deleteLater();app.processEvents()
