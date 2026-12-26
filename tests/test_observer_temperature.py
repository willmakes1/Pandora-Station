"""Observer sampling/persistence checks without inference, GPUs or owner writes."""
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import asdict
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from pandora.trial_models import OwnedImageObserver, TrialPlannerFactory, build_client
from pandora.vision_defaults import GEMMA_ID, copy_overrides, observer_temperature, resolve_vision_defaults
from pandora.visual_trials import TrialConfig
from test_trial_models import Client, observation_messages


def test_observer_defaults_and_explicit_zero_validate_without_reasoner_sampling():
    assert observer_temperature(GEMMA_ID) == 0.99
    assert observer_temperature('other-vision') == 0.0
    for value in (0, 0.99, 1, 2):
        assert observer_temperature(GEMMA_ID, value) == value
    for value in (True, '0.99', -0.1, 2.1, float('nan'), float('inf')):
        with pytest.raises(ValueError, match='Observer temperature'):
            observer_temperature(GEMMA_ID, value)
        with pytest.raises(ValueError, match='Observer temperature'):
            TrialConfig(('text',), ('generic',), visual_observer_model=GEMMA_ID,
                        visual_observer_temperature=value)


def test_legacy_overrides_gain_default_and_explicit_temperature_survives_round_trip():
    entry = dict(mode='manual', visual_observer_model=GEMMA_ID,
                 visual_observer_device='cpu', visual_observer_context=65536)
    legacy = {'text': entry}
    saved = copy_overrides(legacy)
    assert saved['text']['visual_observer_temperature'] == 0.99
    assert 'visual_observer_temperature' not in legacy['text']
    for value in (0, 0.99, 1.25):
        saved['text']['visual_observer_temperature'] = value
        restored = copy_overrides(saved)
        resolved = resolve_vision_defaults({'agent_temperature': 1.7,
            'visual_observer_overrides': restored}, ['text'], [], [])
        assert resolved['visual_observer_temperature'] == value
        assert resolved['visual_observer_context'] == 65536


def test_gemma_observer_sampling_reaches_runtime_without_changing_main_settings(monkeypatch):
    monkeypatch.setattr('pandora.gemma_runtime.GemmaAgentClient',
                        lambda **options: SimpleNamespace(options=options, close=Mock()))
    settings = dict(agent_model=GEMMA_ID, agent_temperature=1.25, agent_context=98304,
                    visual_observer_context=65536, visual_observer_device='cpu')
    original = deepcopy(settings)
    with ExitStack() as resources:
        default = build_client(settings, GEMMA_ID, resources=resources, observer=True)
        assert default.client.options['temperature'] == 0.99
        assert default.sampling['context_size'] == 65536
        for value in (0, 0.99, 1.25):
            observer = build_client(settings | {'visual_observer_temperature': value}, GEMMA_ID,
                                    resources=resources, observer=True)
            assert observer.client.options['temperature'] == value
            assert observer.sampling['temperature'] == value
            assert observer.sampling['context_size'] == 65536
            assert not observer.enable_thinking
        primary = build_client(settings, GEMMA_ID, resources=resources)
        assert primary.sampling['temperature'] == 1.25
        assert primary.sampling['context_size'] == 98304
    assert settings == original


def test_arc_pins_observer_temperature_in_factory_and_records(monkeypatch):
    built = []
    def build(settings, model_id, **kwargs):
        built.append((model_id, deepcopy(settings)))
        return Client(model_id, {}, model_id == GEMMA_ID)
    monkeypatch.setattr('pandora.trial_models.build_client', build)
    config = TrialConfig(('text',), ('generic',), visual_observer_model=GEMMA_ID,
                         visual_observer_temperature=0.37, visual_observer_image_tokens=140,
                         visual_observer_max_tokens=1024, visual_observer_threads=3)
    assert asdict(config)['visual_observer_temperature'] == 0.37
    assert TrialConfig(**asdict(config)) == config
    rows = [dict(id='text', name='Text', native_vision=False, engines=[('auto', 'llama.cpp')]),
            dict(id=GEMMA_ID, name='Vision', native_vision=True, engines=[('auto', 'llama.cpp')])]
    settings = dict(agent_temperature=1.25, agent_context=98304, visual_observer_temperature=0.99)
    original = deepcopy(settings)
    with ExitStack() as resources:
        factory = TrialPlannerFactory(settings, config, resources, catalog=rows)
        factory('text')
        profile = factory.profile('text')
    assert built[1][1]['visual_observer_temperature'] == 0.37
    assert built[1][1]['visual_observer_context'] == 65536
    assert profile['visual_observer_temperature'] == 0.37
    assert profile['model_system']['observer_temperature'] == 0.37
    for field, value in (('image_tokens', 140), ('max_tokens', 1024), ('threads', 3)):
        assert built[1][1]['visual_observer_' + field] == value
        assert profile['visual_observer_' + field] == value
        assert profile['model_system']['observer_' + field] == value
    assert settings == original


def test_general_observer_refreshes_sampling_and_evidence_cache_when_temperature_changes(monkeypatch):
    created = []
    def build(settings, model_id, *, resources, **kwargs):
        client = Client(model_id, dict(description='Blue.', elements=[], visible_text=[], uncertainties=[]), True)
        client.close = Mock()
        resources.callback(client.close)
        created.append((client, deepcopy(settings)))
        return client
    monkeypatch.setattr('pandora.trial_models.build_client', build)
    owner = OwnedImageObserver()
    settings = dict(agent_model='text', agent_context=98304, agent_temperature=1.25)
    original = deepcopy(settings)
    defaults = dict(visual_observer_model=GEMMA_ID, visual_observer_device='cpu',
                    visual_observer_context=65536, visual_observer_temperature=0.99)
    try:
        for _ in range(2):
            owner.prepare(settings, defaults, observation_messages(), threading.Event())
        assert len(created) == 1 and len(created[0][0].calls) == 1
        assert created[0][1]['visual_observer_temperature'] == 0.99
        owner.prepare(settings, defaults | {'visual_observer_temperature': 0},
                      observation_messages(), threading.Event())
        assert len(created) == 2 and len(created[1][0].calls) == 1
        created[0][0].close.assert_called_once()
        assert created[1][1]['visual_observer_temperature'] == 0
        assert settings == original
    finally:
        owner.close()
