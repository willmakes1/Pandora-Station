import base64
from contextlib import ExitStack
from copy import deepcopy
import io
import json
from pathlib import Path
import struct
import threading

from PIL import Image
import pytest

from pandora.local_model_registry import custom_model_catalog
from pandora.trial_models import (ObserverReasonerClient, OBSERVER_SCHEMA, TrialPlannerFactory,
    selected_profile, validate_selection, AliasedClient)


def write_gguf(path, architecture='llama'):
    def string(value):
        raw = value.encode()
        return struct.pack('<Q', len(raw)) + raw
    path.write_bytes(b'GGUF' + struct.pack('<IQQ', 3, 0, 2)
        + string('general.architecture') + struct.pack('<I', 8) + string(architecture)
        + string(architecture + '.context_length') + struct.pack('<II', 4, 32768))


def test_custom_discovery_reads_headers_only_and_requires_explicit_projector(tmp_path):
    folder = tmp_path / 'custom'
    folder.mkdir()
    write_gguf(folder / 'model.gguf')
    write_gguf(folder / 'mmproj.gguf', 'clip')
    first = custom_model_catalog(folder)
    assert len(first) == 1 and first[0]['available']
    assert first[0]['native_context'] == 32768 and first[0]['projector'] is None
    (folder / 'model.json').write_text(json.dumps({'model': 'model.gguf', 'projector': 'mmproj.gguf', 'name': 'Local model'}))
    paired = custom_model_catalog(folder)[0]
    assert paired['id'] == first[0]['id'] and paired['projector'] == str(folder / 'mmproj.gguf')
    assert paired['compatibility'] == 'metadata_only_unverified'


def test_custom_unknown_architecture_and_traversal_never_become_loadable(tmp_path):
    write_gguf(tmp_path / 'unknown.gguf', 'future_unsupported')
    rows = custom_model_catalog(tmp_path)
    assert not rows[0]['available'] and 'no installed adapter' in rows[0]['reason']
    (tmp_path / 'model.json').write_text('{"model":"../escape.gguf"}')
    rows = custom_model_catalog(tmp_path)
    assert not rows[0]['available'] and 'inside' in rows[0]['reason']


def test_iq4_xs_native_trial_reuses_the_qwen4_projector(monkeypatch, tmp_path):
    from pandora.cache import QWEN4_IQ4_XS_ID
    from pandora.cached_llama import VISION_PROJECTORS
    from pandora.trial_models import trial_model_catalog
    assert VISION_PROJECTORS[QWEN4_IQ4_XS_ID] == 'qwen4-projector-f16'
    monkeypatch.setattr('pandora.cached_llama.cached_models', lambda: {QWEN4_IQ4_XS_ID: tmp_path / 'iq4.gguf'})
    monkeypatch.setattr('pandora.cached_llama.cached_projector', lambda model: tmp_path / 'mmproj.gguf')
    monkeypatch.setattr('pandora.local_model_registry.custom_model_catalog', lambda: [])
    monkeypatch.setattr('pandora.gemma_runtime.GemmaAgentClient.status', lambda self: {})
    rows = trial_model_catalog(include_ollama=False)
    row = validate_selection(rows, [QWEN4_IQ4_XS_ID])[QWEN4_IQ4_XS_ID]
    assert row['native_vision'] and 'IQ4_XS' in row['name']
    assert 'llama_cpp_qwen4' in dict(row['engines'])
    assert 'rustingstrata' not in dict(row['engines'])


def test_sidecar_is_explicit_and_runtime_combination_is_validated():
    rows = [{'id': 'text', 'name': 'Text', 'native_vision': False, 'engines': [('auto', 'llama.cpp')]},
            {'id': 'vision', 'name': 'Vision', 'native_vision': True, 'engines': [('auto', 'llama.cpp')]}]
    with pytest.raises(ValueError, match='observer enabled'):
        validate_selection(rows, ['text'])
    assert validate_selection(rows, ['text'], 'vision')['text']['native_vision'] is False
    with pytest.raises(ValueError, match='not supported'):
        validate_selection(rows, ['text'], 'vision', {'text': 'strata'})


class Client:
    def __init__(self, model, value, vision=False):
        self.model_id = model
        self.value = value
        self.supports_images = vision
        self.sampling = {'context_size': 32768, 'max_tokens': 0}
        self.enable_thinking = True
        self.calls = []
        self.last_metrics = {}

    def stream_structured_chat(self, model, messages, cancel, *, response_schema):
        self.calls.append((model, deepcopy(messages), deepcopy(response_schema)))
        self.last_metrics = {'agent_total_seconds': 1, 'agent_output_tokens': 20}
        yield json.dumps(self.value)


def observation_messages():
    stream = io.BytesIO()
    Image.new('RGB', (8, 8), 'blue').save(stream, format='PNG')
    return [{'role': 'system', 'content': 'Decide from evidence.'}, {'role': 'user', 'content': [
        {'type': 'text', 'text': 'Current observation'},
        {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + base64.b64encode(stream.getvalue()).decode()}}]}]


def test_observer_supplies_only_pixels_and_reasoner_receives_structured_evidence_cached():
    visible = {'description': 'Blue square.', 'elements': [], 'visible_text': [], 'uncertainties': []}
    observer = Client('vision', visible, True)
    reasoner = Client('text', {'actions': [], 'notes': '', 'reason': ''})
    system = ObserverReasonerClient(reasoner, observer, model_id='text', observer_id='vision')
    messages = observation_messages()
    before = deepcopy(messages)
    for _ in range(2):
        result = ''.join(system.stream_structured_chat('text', messages, threading.Event(), response_schema={'type': 'object'}))
        assert json.loads(result)['actions'] == []
    assert messages == before and len(observer.calls) == 1 and len(reasoner.calls) == 2
    assert observer.calls[0][2] == OBSERVER_SCHEMA
    assert 'Decide from evidence' not in str(observer.calls[0][1])
    assert all(isinstance(row['content'], str) for row in reasoner.calls[0][1])
    assert 'Blue square.' in reasoner.calls[0][1][-1]['content']
    assert system.last_metrics['agent_vision_observer_cache_hits'] == 1
    assert system.last_metrics['agent_visual_system'] == 'observer_plus_reasoner'


def test_invalid_observer_evidence_never_reaches_reasoner():
    from pandora.conversation import LocalServiceError
    observer = Client('vision', {'invented': 'bad'}, True)
    reasoner = Client('text', {})
    system = ObserverReasonerClient(reasoner, observer, model_id='text', observer_id='vision')
    with pytest.raises(LocalServiceError, match="required structured visual evidence"):
        list(system.stream_structured_chat('text', observation_messages(), threading.Event(), response_schema={}))
    assert not reasoner.calls


def test_owned_chat_observer_reuses_evidence_and_closes_on_profile_change(monkeypatch):
    from unittest.mock import Mock
    from pandora.trial_models import OwnedImageObserver
    created = []
    def build(settings, model_id, *, resources, observer):
        client = Client(model_id, {'description': 'Blue.', 'elements': [], 'visible_text': [], 'uncertainties': []}, True)
        client.close = Mock()
        resources.callback(client.close)
        created.append((client, deepcopy(settings)))
        return client
    monkeypatch.setattr('pandora.trial_models.build_client', build)
    owner = OwnedImageObserver()
    defaults = dict(visual_observer_model='vision', visual_observer_device='cpu', visual_observer_context=8192)
    settings = dict(agent_model='nano', agent_provider='llama_cached', agent_context=32768)
    before = deepcopy(settings)
    messages = observation_messages()
    try:
        for _ in range(2):
            converted, metrics = owner.prepare(settings, defaults, messages, threading.Event())
            assert all(isinstance(row['content'], str) for row in converted)
        assert len(created) == 1 and len(created[0][0].calls) == 1
        assert metrics['agent_vision_observer_cache_hits'] == 1
        assert owner.reasoner_id == 'nano' and not owner.active
        assert settings == before and messages == observation_messages()
        owner.prepare(settings, defaults | {'visual_observer_context': 16384}, messages, threading.Event())
        created[0][0].close.assert_called_once()
        assert len(created) == 2
    finally:
        owner.close()
    created[1][0].close.assert_called_once()
    assert owner.identity is None


def test_observer_cancellation_does_not_forward_partial_evidence():
    from pandora.trial_models import ImageObserver
    cancel = threading.Event()
    observer = Client('vision', {'description': 'Blue.', 'elements': [], 'visible_text': [], 'uncertainties': []}, True)
    original = observer.stream_structured_chat
    def cancelled(*args, **kwargs):
        yield from original(*args, **kwargs)
        cancel.set()
    observer.stream_structured_chat = cancelled
    converted, metrics = ImageObserver(observer, observer_id='vision').observe_messages(
        observation_messages(), cancel, sampling={'context_size': 32768})
    assert converted is None
    assert metrics['agent_finish_reason'] == 'cancelled'
    assert metrics['agent_failure_stage'] == 'vision_observer'
    assert metrics['agent_vision_observer_receipts'] == []


def test_model_profiles_do_not_mutate_owner_settings_and_gemma_thinking_is_explicit():
    settings = {'agent_model': 'qwen4-35b-a3b-q4', 'enable_thinking': True,
                'agent_model_engines': {'qwen36-35b-a3b-q4': 'strata'}, 'agent_context': 98304}
    before = deepcopy(settings)
    gemma = selected_profile(settings, 'gemma4-e2b-huihui-qat')
    assert gemma['agent_provider'] == 'gemma_local' and gemma['enable_thinking'] is False
    trial = selected_profile(settings, 'qwen36-35b-a3b-q4', engine='auto')
    assert trial['agent_model_engines']['qwen36-35b-a3b-q4'] == 'auto'
    assert settings == before and trial['agent_context'] == 98304


def test_ollama_alias_is_not_sent_as_provider_model_name():
    original = Client('local-tag:latest', {'ok': True}, True)
    alias = AliasedClient(original, 'ollama:local-tag:latest')
    list(alias.stream_structured_chat(alias.model_id, [], threading.Event(), response_schema={}))
    assert original.calls[0][0] == 'local-tag:latest'


@pytest.mark.parametrize('observer,expected_cpu', [(False, True), (True, False)])
def test_ollama_cpu_preference_applies_to_reasoner_without_overriding_observer(observer, expected_cpu, monkeypatch):
    from pandora.trial_models import build_client
    monkeypatch.setattr('pandora.trial_models.OllamaTrialClient.close', lambda self: None)
    with ExitStack() as resources:
        wrapper = build_client({'agent_cpu': True, 'reasoning_gpu_device': 'auto',
            'agent_native_threads': 3, 'visual_observer_device': 'auto', 'image_gpu_device': 'auto'},
            'ollama:local-model', resources=resources, observer=observer)
        assert wrapper.client.cpu_only is expected_cpu
        assert wrapper.client._options()['num_thread'] == 3
        assert wrapper.client._options().get('num_gpu') == (0 if expected_cpu else None)


def test_composed_manifest_records_both_models_without_changing_context():
    from pandora.visual_trials import TrialConfig
    config = TrialConfig(model_ids=('nemotron-3-nano-4b',), environment_ids=('generic',),
                         visual_observer_model='gemma4-e2b-huihui-qat', visual_observer_device='cpu')
    rows = [{'id': config.model_ids[0], 'name': 'Text', 'native_vision': False, 'engines': [('auto', 'llama.cpp')]},
            {'id': config.visual_observer_model, 'name': 'Vision', 'native_vision': True, 'engines': [('auto', 'llama.cpp')]}]
    with ExitStack() as resources:
        factory = TrialPlannerFactory({'agent_context': 98304, 'agent_fcm_enabled': True,
            'agent_fcm_model': 'lfm2-350m-q8', 'agent_fcm_max_workers': 3}, config, resources, catalog=rows)
        profile = factory.profile(config.model_ids[0])
    assert profile['agent_context'] == 98304
    assert profile['model_system']['mode'] == 'observer_plus_reasoner'
    assert profile['model_system']['observer'] == config.visual_observer_model
    assert profile['model_system']['external_memory_input'] is False
    assert profile['model_system']['fast_controller']['max_workers'] == 3


def test_ollama_native_vision_converts_images_and_requires_completed_local_response(monkeypatch):
    from pandora.trial_models import OllamaTrialClient
    client = OllamaTrialClient('http://127.0.0.1:11434', model_id='local:vision',
                              native_vision=True, context_size=32768, enable_thinking=False)
    captured = {}
    monkeypatch.setattr(client, '_validate_model', lambda model: None)
    def opened(path, payload, cancel):
        captured.update(payload)
        return io.BytesIO((json.dumps({'message': {'content': '{}'}, 'done': False}) + '\n' +
                           json.dumps({'done': True, 'done_reason': 'stop', 'eval_count': 2}) + '\n').encode())
    monkeypatch.setattr(client, '_open', opened)
    result = ''.join(client.stream_structured_chat('local:vision', observation_messages(), threading.Event(),
                                                  response_schema={'type': 'object'}))
    assert result == '{}'
    assert captured['format'] == {'type': 'object'} and captured['think'] is False
    assert captured['messages'][1]['images'] and 'image_url' not in str(captured['messages'])
    assert captured['messages'][1]['content'] == 'Current observation'
    assert client.last_metrics['agent_finish_reason'] == 'stop'


def test_gemma_trial_adapter_uses_existing_owner_and_explicit_non_thinking_profile():
    from types import SimpleNamespace
    from pandora.trial_models import GemmaTrialClient, GEMMA_ID
    underlying = Client(GEMMA_ID, {'ok': True}, True)
    owner = SimpleNamespace(options=underlying.sampling, _operation=threading.Lock(),
                            _ensure=lambda cancel: True, _client=underlying)
    wrapper = GemmaTrialClient(owner)
    output = ''.join(wrapper.stream_structured_chat(GEMMA_ID, observation_messages(), threading.Event(),
                                                   response_schema={'type': 'object'}))
    assert json.loads(output) == {'ok': True} and wrapper.enable_thinking is False
    assert len(underlying.calls) == 1 and owner.last_metrics == wrapper.last_metrics


@pytest.mark.parametrize('reasoning,observer,observer_device,expected', [
    ('reasoning-gpu', False, 'observer-gpu', 'reasoning-gpu'),
    ('cpu', False, 'observer-gpu', 'cpu'),
    ('auto', False, 'observer-gpu', 'auto'),
    ('reasoning-gpu', True, 'observer-gpu', 'observer-gpu'),
    ('reasoning-gpu', True, 'cpu', 'cpu'),
    ('reasoning-gpu', True, 'auto', 'image-gpu'),
])
def test_gemma_trial_placement_distinguishes_primary_reasoner_and_observer(
        monkeypatch, reasoning, observer, observer_device, expected):
    from types import SimpleNamespace
    from unittest.mock import Mock
    from pandora.trial_models import build_client, GEMMA_ID
    created = []
    def factory(**options):
        owner = SimpleNamespace(options=options, close=Mock())
        created.append(owner)
        return owner
    monkeypatch.setattr('pandora.gemma_runtime.GemmaAgentClient', factory)
    settings = dict(reasoning_gpu_device=reasoning, image_gpu_device='image-gpu',
                    visual_observer_device=observer_device)
    before = deepcopy(settings)
    with ExitStack() as resources:
        client = build_client(settings, GEMMA_ID, resources=resources, observer=observer)
        assert client.client.options['gpu_device'] == expected
        assert client.client.options['gpu'] is (expected != 'cpu')
        client.client.close.assert_not_called()
    created[0].close.assert_called_once()
    assert settings == before
