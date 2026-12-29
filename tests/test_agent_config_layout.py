"""Agent settings stay editable and value-preserving behind Basic/Advanced."""
import os

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import pytest
from PyQt6.QtWidgets import QApplication, QLabel, QPushButton

from pandora.gui import MainWindow


@pytest.fixture
def window(monkeypatch):
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr('pandora.gpu_devices.gpu_inventory', lambda **kwargs: [])
    monkeypatch.setattr('pandora.cached_llama.cached_models', lambda: [])
    widget = MainWindow()
    yield widget
    widget.close()
    widget.deleteLater()
    app.processEvents()


def test_basic_controls_and_all_detailed_controls_have_reachable_pages(window):
    sections = window.agent_sections
    assert [sections.tabs.tabText(index) for index in range(sections.tabs.count())] == ['Basic', 'Advanced']
    assert sections.tabs.currentIndex() == 0
    basic = sections.basic_scroll.widget()
    advanced = sections.advanced_scroll.widget()
    for field in (window.agent_provider, window.agent_tab_model, window.agent_reasoning_level,
                  window.agent_context):
        assert basic.isAncestorOf(field)
    for field in (window.agent_qwen4_engine, window.agent_qwen4_mtp, window.agent_strata_qwen4_mtp,
                  window.agent_strata_qwen4_dflash2, window.agent_strata_qwen4_coordinated, window.agent_strata_prompt_cache,
                  window.agent_strata_vision_gpu_device, window.coding_specialist_enabled,
                  window.coding_specialist_model, window.fast_spoken_replies, window.reasoning_gpu_device,
                  window.speech_gpu_device, window.studio_gpu_device, window.image_gpu_device,
                  window.agent_observer_auto, window.agent_observer_model, window.agent_observer_device,
                  window.agent_observer_context, window.share_reasoning_voice_gpu, window.agent_cpu,
                  window.ollama_endpoint, window.llama_endpoint, window.agent_native_options,
                  window.agent_reasoning_budget, window.agent_max_tokens, window.agent_steering_profile,
                  *window.agent_samplers.values()):
        assert advanced.isAncestorOf(field), field.objectName() or type(field).__name__
    assert window.settings_workspace.categories['connections'].basic_scroll.isAncestorOf(window.agent_web_controls)
    assert all(window.persona_sections.advanced_scroll.isAncestorOf(field) for field in window.persona_sliders.values())
    assert sections.reveal(window.agent_observer_auto)
    assert sections.tabs.currentIndex() == 1
    assert sections.reveal(window.agent_context)
    assert sections.tabs.currentIndex() == 0


def test_switching_detail_level_preserves_saved_tuning_and_missing_devices(window):
    settings = {'agent_context': 65536, 'agent_reasoning_budget': 8192, 'agent_max_tokens': 4096,
                'agent_temperature': 0.42, 'agent_top_p': 0.85, 'agent_top_k': 31, 'agent_min_p': 0.07,
                'agent_native_threads': 10, 'agent_native_batch_threads': 14,
                'reasoning_gpu_device': 'GPU-example-unavailable', 'image_gpu_device': 'cpu',
                'speech_gpu_device': 'cpu', 'studio_gpu_device': 'auto',
                'fast_spoken_replies': False, 'coding_specialist_enabled': False,
                'agent_strata_prompt_cache': True, 'share_reasoning_voice_gpu': False}
    window.apply_settings(settings)
    before = window.settings()
    window.agent_sections.tabs.setCurrentIndex(1)
    window.agent_sections.tabs.setCurrentIndex(0)
    after = window.settings()
    assert {key: after[key] for key in settings} == settings
    assert {key: before[key] for key in settings} == settings
    assert 'Unavailable' in window.reasoning_gpu_device.currentText()


@pytest.mark.parametrize('model', ['qwen4-35b-a3b-q4', 'qwen4-35b-a3b-iq4-xs'])
def test_qwen4_runtime_controls_retain_values_and_apply_only_to_active_engine(window, model):
    from pandora.cached_llama import cached_runtime_options
    window.set_agent_models([model])
    window.apply_settings(dict(agent_provider='llama_cached', agent_model=model, agent_qwen4_engine='strata'))
    prefill, depth = window.agent_strata_prefill, window.agent_qwen4_mtp_depth
    assert window.agent_sections.advanced_scroll.isAncestorOf(window.agent_native_batch_threads)
    assert not window.agent_native_options.isAncestorOf(window.agent_native_batch_threads)
    assert not window.agent_native_batch_threads.isHidden()
    assert (prefill.currentData(), depth.currentData()) == (4096, 1)
    assert window.agent_sections.advanced_scroll.isAncestorOf(prefill)
    assert window.agent_sections.advanced_scroll.isAncestorOf(depth)
    assert prefill.toolTip() and depth.toolTip()
    engine = window.agent_qwen4_engine
    strata = window.agent_strata_qwen4_mtp
    if engine.findData('strata') >= 0 and window._platform_name != 'darwin':
        assert prefill.isEnabled() and not depth.isHidden() and not depth.isEnabled()
        assert not strata.isHidden() and strata.isEnabled() and not strata.isChecked()
        assert 'prepare_strata_mtp.py' in strata.toolTip()
        assert window.agent_qwen4_mtp.isHidden()
        prefill.setCurrentIndex(prefill.findData(1024))
        assert cached_runtime_options(window.settings())['strata_prefill'] == 1024
        strata.setChecked(True)
        assert depth.isEnabled() and [depth.itemData(i) for i in range(depth.count())] == [1, 2, 3]
        depth.setCurrentIndex(depth.findData(3))
        assert cached_runtime_options(window.settings())['mtp_depth'] == 3
    engine.setCurrentIndex(engine.findData('llama_cpp_qwen4'))
    assert strata.isHidden() and not cached_runtime_options(window.settings())['mtp_enabled']
    assert not depth.isHidden() and not depth.isEnabled() and prefill.isHidden()
    window.agent_qwen4_mtp.setChecked(True)
    assert depth.isEnabled()
    depth.setCurrentIndex(depth.findData(2))
    saved = window.settings()
    assert cached_runtime_options(saved)['mtp_depth'] == 2
    assert 'strata_prefill' not in cached_runtime_options(saved)
    window.apply_settings(dict(agent_qwen4_mtp_depth=3, agent_strata_prefill=256))
    window.apply_settings(saved)
    assert depth.currentData() == 2 and prefill.currentData() == saved['agent_strata_prefill']
    if engine.findData('strata') >= 0 and window._platform_name != 'darwin':
        engine.setCurrentIndex(engine.findData('strata'))
        assert strata.isChecked() and cached_runtime_options(window.settings())['mtp_depth'] == 2
        strata.setChecked(False)
        assert not cached_runtime_options(window.settings())['mtp_enabled']
        assert window.settings()['agent_qwen4_mtp'] and not window.settings()['agent_strata_qwen4_mtp']


def test_parallel_engine_preserves_strata_preferences_and_only_applies_to_iq4_xs(window, tmp_path, monkeypatch):
    from pandora import config
    from pandora.cache import QWEN4_IQ4_XS_ID, QWEN4_MODEL_ID
    monkeypatch.setattr(config, 'DATA', tmp_path)
    window.set_cached_agent_models([QWEN4_IQ4_XS_ID, QWEN4_MODEL_ID])
    preferences = dict(agent_context=98304, agent_strata_qwen4_mtp=True, agent_qwen4_mtp_depth=2,
                       agent_strata_helper_gpu_device='auto', reasoning_gpu_device='gpu-0',
                       agent_strata_vision_gpu_device='gpu-1')
    window.apply_settings(dict(agent_provider='llama_cached', agent_model=QWEN4_IQ4_XS_ID,
                               agent_qwen4_engine='strata', **preferences))
    parallel = window.agent_strata_qwen4_dflash2
    coordinated = window.agent_strata_qwen4_coordinated
    assert config.DEFAULTS['agent_strata_qwen4_dflash2'] is False
    assert config.DEFAULTS['agent_strata_qwen4_coordinated'] is False
    assert not coordinated.isChecked() and coordinated.property('nextTurnPreference')
    assert coordinated.isHidden() and not coordinated.isEnabled()
    assert not parallel.isChecked() and parallel.property('nextTurnPreference')
    if window._platform_name != 'win32':
        assert parallel.isHidden() and not parallel.isEnabled()
        return
    assert not parallel.isHidden() and parallel.isEnabled()
    mtp, depth = window.agent_strata_qwen4_mtp, window.agent_qwen4_mtp_depth
    helper, cache = window.agent_strata_helper_gpu_device, window.agent_strata_helper_cache_mib
    parallel.click()
    assert not coordinated.isHidden() and coordinated.isEnabled()
    coordinated.setChecked(True)
    assert mtp.isHidden() and depth.isHidden() and window.agent_qwen4_mtp_depth_label.isHidden()
    assert not helper.isEnabled() and not cache.isEnabled()
    assert window.agent_strata_vision_gpu_device.isEnabled()
    submitted = []
    window.save_agent_requested.connect(submitted.append)
    window.save_agent_button.click()
    config.save_settings(submitted[0])
    saved = config.load_settings()
    assert saved['agent_strata_qwen4_dflash2'] is True
    assert saved['agent_strata_qwen4_coordinated'] is True
    assert {key: saved[key] for key in preferences} == preferences
    parallel.click()
    assert coordinated.isHidden() and not coordinated.isEnabled() and coordinated.isChecked()
    assert mtp.isEnabled() and mtp.isChecked() and depth.isEnabled() and depth.currentData() == 2
    assert helper.isEnabled() and cache.isEnabled()
    window.apply_settings(saved)
    assert parallel.isChecked() and mtp.isHidden() and not helper.isEnabled()
    assert coordinated.isChecked() and coordinated.isEnabled()
    model = window.agent_tab_model
    model.setCurrentIndex(model.findData(QWEN4_MODEL_ID))
    assert parallel.isHidden() and not parallel.isEnabled()
    assert coordinated.isHidden() and not coordinated.isEnabled()
    assert mtp.isEnabled() and depth.isEnabled() and helper.isEnabled()
    model.setCurrentIndex(model.findData(QWEN4_IQ4_XS_ID))
    assert parallel.isEnabled() and parallel.isChecked() and not helper.isEnabled()
    engine = window.agent_qwen4_engine
    engine.setCurrentIndex(engine.findData('llama_cpp_qwen4'))
    assert parallel.isHidden() and window.agent_qwen4_mtp.isEnabled()
    assert window.settings()['agent_context'] == 98304


@pytest.mark.parametrize('selected_version', [1, 2, 3])
def test_qwen_acceleration_retires_legacy_controls_on_load_and_save(window, tmp_path, monkeypatch, selected_version):
    from pandora import config
    from pandora.cache import QWEN4_IQ4_XS_ID
    from pandora.cached_llama import cached_runtime_options
    monkeypatch.setattr(config, 'DATA', tmp_path)
    window.set_cached_agent_models([QWEN4_IQ4_XS_ID])
    legacy = dict(agent_provider='llama_cached', agent_model=QWEN4_IQ4_XS_ID,
                  agent_context=98304, agent_qwen4_engine='strata', reasoning_gpu_device='auto',
                  agent_strata_qwen4_dflash2=True, strata_shared_lanes=True,
                  strata_lane_version=selected_version, strata_lane_budget=64)
    window.apply_settings(legacy)
    control = window.agent_strata_qwen4_dflash2
    assert control.text() == 'Qwen acceleration (experimental)'
    assert control.isChecked() and control.toolTip() and control.property('nextTurnPreference')
    assert window.agent_sections.advanced_scroll.isAncestorOf(control)
    assert not any(hasattr(window, k) for k in ('strata_shared_lanes', 'strata_lane_version', 'strata_lane_budget'))
    submitted = []
    window.save_agent_requested.connect(submitted.append)
    window.save_agent_button.click()
    config.save_settings(submitted[0])
    saved = config.load_settings()
    assert saved['agent_strata_qwen4_dflash2'] and not saved['strata_shared_lanes']
    assert saved['agent_context'] == 98304
    if window._platform_name == 'win32':
        options = cached_runtime_options(saved)
        assert options['strata_dflash2']
        assert not any(k in options for k in ('strata_shared_lanes', 'strata_lane_version', 'strata_lane_budget'))
        control.click()
        assert not cached_runtime_options(window.settings()).get('strata_dflash2')
        control.click()
        assert cached_runtime_options(window.settings())['strata_dflash2']


@pytest.mark.parametrize('model', ['qwen4-35b-a3b-q4', 'qwen4-35b-a3b-iq4-xs'])
def test_native_qwen4_batch_and_moe_preferences_survive_engine_and_device_changes(window, model, monkeypatch):
    monkeypatch.setattr(window, '_platform_name', 'win32')
    window.set_agent_models([model])
    tuning = dict(agent_llama_batch=512, agent_llama_ubatch=256, agent_llama_reserve_mib=1536,
                  agent_llama_moe_cache_mib=1024, agent_llama_moe_cpu_share=0.25, agent_llama_n_cpu_moe=0)
    window.apply_settings(dict(agent_provider='llama_cached', agent_model=model,
                               agent_qwen4_engine='llama_cpp_qwen4', reasoning_gpu_device='gpu-0', **tuning))
    panel = window.agent_llama_tuning
    assert not panel.isHidden() and window.agent_sections.advanced_scroll.isAncestorOf(panel)
    for key in tuning:
        field = getattr(window, key)
        assert field.isEnabled() and field.toolTip() and field.property('nextTurnPreference')
    window.agent_llama_n_cpu_moe.setValue(8)
    assert not window.agent_llama_reserve_mib.isEnabled() and not window.agent_llama_fit_notice.isHidden()
    window.agent_llama_n_cpu_moe.setValue(0)
    assert window.agent_llama_reserve_mib.isEnabled() and window.agent_llama_fit_notice.isHidden()
    window.agent_llama_moe_cache_mib.setValue(0)
    assert not window.agent_llama_moe_cpu_share.isEnabled()
    window.agent_llama_moe_cache_mib.setValue(1024)
    assert window.agent_llama_moe_cpu_share.isEnabled()
    engine = window.agent_qwen4_engine
    if engine.findData('strata') >= 0:
        engine.setCurrentIndex(engine.findData('strata'))
        assert panel.isHidden() and not panel.isEnabled()
        engine.setCurrentIndex(engine.findData('llama_cpp_qwen4'))
        assert not panel.isHidden() and panel.isEnabled()
    device = window.reasoning_gpu_device
    device.setCurrentIndex(device.findData('cpu'))
    assert not window.agent_llama_moe_cache_mib.isEnabled()
    assert not window.agent_llama_reserve_mib.isEnabled()
    assert window.agent_llama_batch.isEnabled()
    monkeypatch.setattr(window, '_platform_name', 'darwin')
    device.setCurrentIndex(device.findData('gpu-0'))
    assert not window.agent_llama_moe_cpu_share.isEnabled() and not window.agent_llama_n_cpu_moe.isEnabled()
    assert window.agent_llama_reserve_mib.isEnabled()
    saved = window.settings()
    assert {key: saved[key] for key in tuning} == tuning


def test_native_batches_always_cover_the_microbatch(window):
    batch, micro = window.agent_llama_batch, window.agent_llama_ubatch
    batch.setCurrentIndex(batch.findData(128))
    assert batch.currentData() == micro.currentData() == 128
    micro.setCurrentIndex(micro.findData(512))
    assert batch.currentData() == micro.currentData() == 512
    window.agent_llama_reserve_mib.setValue(512)
    assert window.agent_llama_reserve_mib.value() == 1024
    window.agent_llama_reserve_mib.stepDown()
    assert window.agent_llama_reserve_mib.text() == 'Auto'


def test_advanced_edits_still_use_original_save_signal(window):
    submitted = []
    window.save_agent_requested.connect(submitted.append)
    window.agent_sections.reveal(window.agent_max_tokens)
    window.agent_max_tokens.setValue(777)
    window.agent_sections.tabs.setCurrentIndex(0)
    window.save_agent_button.click()
    assert len(submitted) == 1 and submitted[0]['agent_max_tokens'] == 777


def test_qwen4_variant_switch_preserves_device_overrides(window):
    from pandora.cache import QWEN4_IQ4_XS_ID, QWEN4_MODEL_ID
    window.set_agent_models([QWEN4_MODEL_ID, QWEN4_IQ4_XS_ID])
    window.apply_settings(dict(agent_provider='llama_cached', agent_model=QWEN4_MODEL_ID,
        agent_qwen4_engine='strata', agent_strata_vision_devices={QWEN4_MODEL_ID: 'cpu', QWEN4_IQ4_XS_ID: 'gpu-1'}))
    for model, device in ((QWEN4_IQ4_XS_ID, 'gpu-1'), (QWEN4_MODEL_ID, 'cpu')):
        window.agent_tab_model.setCurrentIndex(window.agent_tab_model.findData(model))
        assert window.agent_model.currentData() == model
        if model == QWEN4_IQ4_XS_ID:
            assert 'IQ4_XS' in window.agent_model.currentText()
        assert window.agent_strata_vision_gpu_device.currentData() == device
        assert window.settings()['agent_qwen4_engine'] == 'strata'
        assert window.settings()['agent_strata_vision_devices'][model] == device


@pytest.mark.parametrize('model', ['qwen4-35b-a3b-q4', 'qwen4-35b-a3b-iq4-xs'])
def test_qwen4_windows_model_keeps_vision_choice_across_engines(window, model, monkeypatch):
    monkeypatch.setattr(window, '_platform_name', 'win32')
    window.set_agent_models([model])
    vision = window.agent_strata_vision_gpu_device
    vision.addItem('Second GPU', 'gpu-1')
    window.apply_settings(dict(agent_provider='llama_cached', agent_model=model,
        agent_qwen4_engine='llama_cpp_qwen4', reasoning_gpu_device='gpu-0',
        agent_strata_helper_gpu_device='gpu-1', agent_strata_vision_devices={model: 'gpu-1'}))
    assert vision.isEnabled() and vision.currentData() == 'gpu-1'
    assert 'llama.cpp' in vision.toolTip()
    engine = window.agent_qwen4_engine
    if engine.findData('strata') >= 0:
        engine.setCurrentIndex(engine.findData('strata'))
        assert vision.isEnabled() and vision.currentData() == 'gpu-1'
        engine.setCurrentIndex(engine.findData('llama_cpp_qwen4'))
        assert vision.isEnabled() and vision.currentData() == 'gpu-1'
    device = window.reasoning_gpu_device
    device.setCurrentIndex(device.findData('cpu'))
    assert not vision.isEnabled()
    device.setCurrentIndex(device.findData('gpu-0'))
    assert vision.isEnabled()
    monkeypatch.setattr(window, '_platform_name', 'darwin')
    window._sync_agent_controls()
    assert not vision.isEnabled()
    assert window.settings()['agent_strata_vision_devices'][model] == 'gpu-1'


def test_working_memory_controls_roundtrip_independently(window):
    panel = window.limits_panel
    assert window.agent_sections.advanced_scroll.isAncestorOf(panel.memory_page)
    assert panel.tabs.tabText(panel.tabs.indexOf(panel.memory_page)) == 'Working memory'
    panel.tabs.setCurrentWidget(panel.memory_page)
    details = panel.memory_fields['working_memory_details']
    compact = panel.memory_fields['working_memory_conclusions']
    assert details.toolTip() and compact.toolTip()
    assert (details.value(), compact.value()) == (16, 12)
    assert (details.minimum(), compact.minimum()) == (1, 0)
    assert details.maximum() == compact.maximum() == 1024
    window.apply_settings({'working_memory_details': 24})
    compact.setValue(0)
    assert compact.text() == 'Off'
    panel.reset_defaults()
    submitted = []
    window.save_agent_requested.connect(submitted.append)
    window.save_agent_button.click()
    assert submitted[0]['working_memory_details'] == 24
    assert submitted[0]['working_memory_conclusions'] == 0
    window.apply_settings({'character_limits': {'tool_result_chars': 2222}})
    assert (details.value(), compact.value()) == (24, 0)
    panel.memory_page.findChild(QPushButton).click()
    assert (details.value(), compact.value()) == (16, 12)
    assert panel.values()['tool_result_chars'] == 2222


def test_strata_image_settings_roundtrip_and_remain_separate_from_text_limits(window):
    panel = window.limits_panel
    low, high = window.agent_strata_vision_min_tokens, window.agent_strata_vision_max_tokens
    assert window.agent_sections.advanced_scroll.isAncestorOf(low)
    assert window.agent_sections.advanced_scroll.isAncestorOf(high)
    assert panel.tabs.tabText(panel.tabs.indexOf(panel.vision_page)) == 'Vision'
    assert low.value() == high.value() == 1024 and low.toolTip() and high.toolTip()
    panel.tabs.setCurrentWidget(panel.vision_page)
    high.setValue(300)
    assert low.value() == high.value() == 300
    low.setValue(2048)
    assert low.value() == high.value() == 2048
    window.apply_settings({'agent_strata_vision_min_tokens': 256, 'agent_strata_vision_max_tokens': 300})
    panel.reset_defaults()
    submitted = []
    window.save_agent_requested.connect(submitted.append)
    window.save_agent_button.click()
    assert submitted[0]['agent_strata_vision_min_tokens'] == 256
    assert submitted[0]['agent_strata_vision_max_tokens'] == 300
    assert submitted[0]['character_limits'] == {}


def test_header_and_tuning_are_compact_without_changing_routes(window, monkeypatch):
    assert window.activate_harley_button.isHidden()
    assert window.deactivate_harley_button.isHidden()
    assert window.harley_controls.indexOf(window.activate_harley_button) == -1
    assert window.harley_controls.indexOf(window.deactivate_harley_button) == -1
    assert window.status_page_button.text() == 'Status Page'
    opened = []
    monkeypatch.setattr(window, 'open_project_site', opened.append)
    window.status_page_button.click()
    assert opened == ['status']
    advanced = window.agent_sections.advanced
    last = advanced.itemAt(advanced.count() - 1).widget()
    assert last.isAncestorOf(window.agent_samplers['agent_temperature'])
    assert any(label.text() == 'Generation tuning' for label in last.findChildren(QLabel))
