"""Shared native perception keeps one main worker and independent saved settings."""
from contextlib import ExitStack
from copy import deepcopy
from types import SimpleNamespace

import pytest
from PyQt6.QtWidgets import QApplication

from pandora.cache import QWEN4_IQ4_XS_ID
from pandora.config import FCM_DEFAULTS
from pandora.vision_defaults import GOOGLE_GEMMA_ID, resolve_vision_defaults
from pandora.visual_trials import TrialConfig
from pandora.visual_trials_view import VisualTrialsView
from pandora import trial_models


QWEN = QWEN4_IQ4_XS_ID
OLD_GPU = 'GPU-11111111-1111-1111-1111-111111111111'
ROWS = [dict(id=QWEN, name='Qwen native', native_vision=True, engines=[('strata', 'Strata')]),
        dict(id=GOOGLE_GEMMA_ID, name='Gemma', native_vision=True, engines=[('auto', 'Local')])]


def settings():
    return dict(FCM_DEFAULTS, agent_model=QWEN, agent_fcm_enabled=True,
        agent_context=98304, agent_temperature=.67, agent_top_p=.93,
        visual_observer_overrides={QWEN: dict(mode='manual', visual_observer_model=QWEN,
            visual_observer_device=OLD_GPU, visual_observer_context=65536,
            visual_observer_temperature=.99, visual_observer_image_tokens=0,
            visual_observer_max_tokens=2048, visual_observer_threads=8)})


@pytest.fixture(scope='module')
def app():
    yield QApplication.instance() or QApplication([])


def test_shared_observer_disables_ignored_controls_without_rewriting_preferences(app):
    saved = settings()
    before = deepcopy(saved)
    view = VisualTrialsView(current_model=QWEN)
    changes = []
    view.vision_defaults_changed.connect(changes.append)
    try:
        view.set_vision_settings(saved)
        view.set_model_catalog(deepcopy(ROWS))
        view.set_observer_devices([])
        assert view.observer_enabled.isChecked() and view.observer_model.currentData() == QWEN
        assert view.observer_model.isEnabled()
        for control in (view.observer_device, view.observer_context, view.observer_temperature,
                        view.observer_image_tokens, view.observer_max_tokens, view.observer_threads):
            assert not control.isEnabled()
        assert 'Uses main model settings' in view.vision_description.text()
        assert 'shared model' in view.setup_summary.text()
        # A stale independent observer-device preference does not block the
        # shared worker, whose actual placement is validated by the main engine.
        assert view.run_button.isEnabled()
        assert view.configuration()['visual_observer_device'] == OLD_GPU
        assert view.configuration()['visual_observer_context'] == 65536
        assert saved == before and not changes
        view.observer_model.setCurrentIndex(view.observer_model.findData(GOOGLE_GEMMA_ID))
        assert view.observer_context.isEnabled() and view.observer_device.isEnabled()
        assert not view.run_button.isEnabled()  # Now the unavailable device matters.
        assert 'Uses main model settings' not in view.vision_description.text()
    finally:
        view.close()


def test_shared_observer_preference_survives_controller_toggle():
    saved = settings()
    before = deepcopy(saved)
    enabled = resolve_vision_defaults(saved, (QWEN,), ROWS, [])
    disabled = resolve_vision_defaults(saved | {'agent_fcm_enabled': False}, (QWEN,), ROWS, [])
    assert enabled['visual_observer_model'] == QWEN
    assert disabled['visual_observer_model'] == ''
    assert resolve_vision_defaults(saved, (QWEN,), ROWS, []) == enabled
    assert saved == before


def test_factory_reuses_native_client_without_changing_main_tuning(monkeypatch):
    saved = settings()
    before = deepcopy(saved)
    builds = []
    main = SimpleNamespace(model_id=QWEN, supports_images=True,
        sampling={'context_size': 98304, 'temperature': .67, 'top_p': .93},
        enable_thinking=True, reasoning_effort='high', last_metrics={})
    controller = SimpleNamespace(model_id=FCM_DEFAULTS['agent_fcm_model'])
    def build(profile, model_id, **kwargs):
        builds.append((deepcopy(profile), model_id, kwargs.get('observer', False)))
        return main
    monkeypatch.setattr(trial_models, 'build_client', build)
    monkeypatch.setattr('pandora.fast_controller_runtime.build_controller', lambda *args, **kwargs: controller)
    config = TrialConfig(model_ids=(QWEN,), environment_ids=('generic',), visual_observer_model=QWEN)
    with ExitStack() as resources:
        factory = trial_models.TrialPlannerFactory(saved, config, resources, catalog=ROWS)
        planner = factory(QWEN)
        composed = planner.fast_controller_bridge.main
        assert composed.reasoner is composed.observer is composed.perception.observer is main
        assert len(builds) == 1 and not builds[0][2]
        assert builds[0][0]['agent_context'] == 98304
        assert builds[0][0]['agent_temperature'] == .67
        assert main.enable_thinking and main.reasoning_effort == 'high'
    assert saved == before
