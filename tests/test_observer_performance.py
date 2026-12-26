"""Observer controls without devices, inference or owner settings writes."""
from contextlib import ExitStack
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock
import threading
import pytest
from pandora.trial_models import OwnedImageObserver, build_client
from pandora.vision_defaults import GEMMA_ID, copy_overrides, observer_performance
from pandora.visual_trials import TrialConfig
from test_trial_models import Client, observation_messages


def test_legacy_defaults_explicit_off_and_override_validation():
    values = observer_performance(GEMMA_ID, settings={'agent_native_threads': 3, 'agent_max_tokens': 2048})
    assert values == dict(visual_observer_image_tokens=280, visual_observer_max_tokens=2048, visual_observer_threads=3)
    assert observer_performance(GEMMA_ID, {'visual_observer_max_tokens': 0}, {'agent_max_tokens': 2048})['visual_observer_max_tokens'] == 0
    legacy = {'text': dict(mode='manual', visual_observer_model=GEMMA_ID)}
    assert 'visual_observer_threads' not in copy_overrides(legacy)['text']
    saved = copy_overrides({'text': legacy['text'] | values})['text']
    assert all(saved[key] == value for key, value in values.items())
    for field, value in (('visual_observer_image_tokens', 512), ('visual_observer_image_tokens', True),
                         ('visual_observer_threads', 0), ('visual_observer_threads', 33),
                         ('visual_observer_threads', 1.5), ('visual_observer_max_tokens', -1),
                         ('visual_observer_max_tokens', 65537), ('visual_observer_max_tokens', True)):
        with pytest.raises(ValueError):
            TrialConfig(('text',), ('generic',), visual_observer_model=GEMMA_ID, **{field: value})
        with pytest.raises(ValueError):
            copy_overrides({'text': legacy['text'] | {field: value}})
    with pytest.raises(ValueError, match='image detail'):
        observer_performance('ollama:vision', {'visual_observer_image_tokens': 140})
    assert observer_performance('ollama:vision')['visual_observer_image_tokens'] == 0


def test_performance_reaches_gemma_and_cached_runtime_without_changing_reasoner(monkeypatch):
    monkeypatch.setattr('pandora.gemma_runtime.GemmaAgentClient', lambda **opts: SimpleNamespace(options=opts, close=Mock()))
    settings = dict(agent_model='nemotron-dory2-4b-q8-0', agent_context=98304,
                    agent_temperature=1., agent_native_threads=8, agent_native_batch_threads=12,
                    agent_max_tokens=0, visual_observer_image_tokens=140,
                    visual_observer_max_tokens=384, visual_observer_threads=3)
    original = deepcopy(settings)
    with ExitStack() as resources:
        observer = build_client(settings, GEMMA_ID, resources=resources, observer=True)
        assert observer.client.options['vision_max_tokens'] == 140
        assert observer.client.options['num_threads'] == 3
        assert observer.sampling['max_tokens'] == 384
        assert observer.sampling['context_size'] == 65536
        assert observer.sampling['temperature'] == .99
        client = Mock()
        monkeypatch.setattr('pandora.cached_llama.CachedLlamaServer', Mock())
        monkeypatch.setattr('pandora.cached_llama.CachedLlamaClient', client)
        build_client(settings | {'visual_observer_image_tokens': 0}, 'other-vision', resources=resources, observer=True)
        assert client.call_args.kwargs['threads'] == client.call_args.kwargs['threads_batch'] == 3
        assert client.call_args.kwargs['max_tokens'] == 384
    assert settings == original


def test_general_observer_refreshes_evidence_after_each_performance_change(monkeypatch):
    created = []
    def build(settings, model_id, *, resources, **kwargs):
        client = Client(model_id, dict(description='Blue.', elements=[], visible_text=[], uncertainties=[]), True)
        client.close = Mock()
        resources.callback(client.close)
        created.append((client, deepcopy(settings)))
        return client
    monkeypatch.setattr('pandora.trial_models.build_client', build)
    owner = OwnedImageObserver()
    settings = dict(agent_model='text', agent_context=98304)
    defaults = dict(visual_observer_model=GEMMA_ID, visual_observer_device='cpu',
                    visual_observer_context=65536, **observer_performance(GEMMA_ID))
    try:
        owner.prepare(settings, defaults, observation_messages(), threading.Event())
        for key, value in (('visual_observer_image_tokens', 140), ('visual_observer_max_tokens', 1024), ('visual_observer_threads', 3)):
            previous = created[-1][0]
            defaults[key] = value
            owner.prepare(settings, defaults, observation_messages(), threading.Event())
            previous.close.assert_called_once()
            assert created[-1][1][key] == value and len(created[-1][0].calls) == 1
        owner.prepare(settings, defaults, observation_messages(), threading.Event())
        assert len(created) == 4 and len(created[-1][0].calls) == 1
    finally:
        owner.close()
