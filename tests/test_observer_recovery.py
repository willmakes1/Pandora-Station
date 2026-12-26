"""Synthetic perception regressions: no model servers, games or GPU allocation."""
from contextlib import ExitStack
from copy import deepcopy
import base64
import io
import json
import threading
from PIL import Image

import pytest

from pandora.agent_runtime import current_planning_reasoning, planning_reasoning
from pandora.conversation import LocalServiceError
from pandora.observer_repetition import RepetitionDetector
from pandora.trial_models import ObserverReasonerClient, TrialPlannerFactory, OwnedImageObserver
from test_trial_models import Client, observation_messages


VISIBLE = {'description': 'Blue square.', 'elements': [], 'visible_text': [], 'uncertainties': []}


def test_observer_is_non_thinking_and_restores_parent_for_reasoner():
    seen = []
    class ScopedClient(Client):
        def stream_structured_chat(self, *args, **kwargs):
            seen.append((self.model_id, current_planning_reasoning()))
            yield from super().stream_structured_chat(*args, **kwargs)
    observer = ScopedClient('vision', VISIBLE, True)
    reasoner = ScopedClient('text', {'ok': True})
    composed = ObserverReasonerClient(reasoner, observer, model_id='text', observer_id='vision')
    with planning_reasoning(True):
        assert json.loads(''.join(composed.stream_structured_chat('text', observation_messages(),
            threading.Event(), response_schema={}))) == {'ok': True}
        assert current_planning_reasoning() is True
    assert seen == [('vision', False), ('text', True)]
    assert current_planning_reasoning() is None


def test_failed_observer_refreshes_metrics_preserves_receipts_and_never_reuses_reasoner_metrics():
    class FailingClient(Client):
        def stream_structured_chat(self, *args, **kwargs):
            if self.value is not None:
                yield from super().stream_structured_chat(*args, **kwargs)
                return
            assert current_planning_reasoning() is False
            self.last_metrics = {'agent_output_tokens': 7}
            yield '{"description":'
            raise LocalServiceError('Synthetic failure', failure_kind='output_budget')
    observer = FailingClient('vision', VISIBLE, True)
    reasoner = Client('text', {'ok': True})
    composed = ObserverReasonerClient(reasoner, observer, model_id='text', observer_id='vision')
    messages = observation_messages()
    list(composed.stream_structured_chat('text', messages, threading.Event(), response_schema={}))
    reasoner.last_metrics = {'stale_reasoner': True, 'agent_output_tokens': 9999}
    observer.value = None
    extended = deepcopy(messages)
    other = deepcopy(extended[-1]['content'][-1])
    encoded = io.BytesIO()
    Image.new('RGB', (8, 8), 'red').save(encoded, format='PNG')
    other['image_url']['url'] = 'data:image/png;base64,' + base64.b64encode(encoded.getvalue()).decode()
    # Independent historical turns retain earlier valid receipts. Two images in
    # one turn now deliberately form one atomic joint observation.
    extended.append({'role': 'user', 'content': [{'type': 'text', 'text': 'Next image'}, other]})
    with planning_reasoning(True):
        with pytest.raises(LocalServiceError) as raised:
            list(composed.stream_structured_chat('text', extended, threading.Event(), response_schema={}))
        assert current_planning_reasoning() is True
    assert len(reasoner.calls) == 1
    metrics = composed.last_metrics
    assert 'stale_reasoner' not in metrics and metrics['agent_output_tokens'] == 7
    assert metrics['agent_failure_stage'] == 'vision_observer'
    assert metrics['agent_failure_model'] == 'vision'
    assert metrics['agent_vision_observer_cache_hits'] == 1
    assert len(metrics['agent_vision_observer_receipts']) == 1
    assert metrics['agent_vision_observer_seconds'] > 0
    assert raised.value.metrics['agent_failure_model'] == 'vision'
    assert len(composed.perception._observations) == 1


def test_invalid_observer_schema_has_path_and_cannot_trigger_reasoner_repair():
    observer = Client('vision', dict(VISIBLE, elements=[{'label': 'a', 'appearance': 'blue', 'position': 2}]), True)
    composed = ObserverReasonerClient(Client('text', {}), observer, model_id='text', observer_id='vision')
    with pytest.raises(LocalServiceError) as raised:
        list(composed.stream_structured_chat('text', observation_messages(), threading.Event(), response_schema={}))
    assert raised.value.failure_kind == 'observer_response_format'
    assert composed.last_metrics['agent_schema_diagnostic']['path'] == ['elements', 0, 'position']
    assert composed.last_metrics['agent_schema_diagnostic']['validator'] == 'type'


def test_reasoner_failure_is_distinguished_from_successful_observation():
    class FailedReasoner(Client):
        def stream_structured_chat(self, *args, **kwargs):
            self.last_metrics = {'agent_output_tokens': 3}
            yield '{}'
            raise LocalServiceError('Synthetic reasoner failure', failure_kind='response_format')
    composed = ObserverReasonerClient(FailedReasoner('text', {}), Client('vision', VISIBLE, True),
                                      model_id='text', observer_id='vision')
    with pytest.raises(LocalServiceError) as raised:
        list(composed.stream_structured_chat('text', observation_messages(), threading.Event(), response_schema={}))
    assert raised.value.failure_stage == 'reasoner' and raised.value.model_id == 'text'
    assert raised.value.failure_kind == 'response_format'
    assert composed.last_metrics['agent_failure_stage'] == 'reasoner'
    assert composed.last_metrics['agent_output_tokens'] == 3
    assert len(composed.last_metrics['agent_vision_observer_receipts']) == 1


def test_cancelled_observer_restores_thinking_and_refreshes_previous_metrics():
    cancelled = threading.Event()
    class CancelledObserver(Client):
        def stream_structured_chat(self, *args, **kwargs):
            assert current_planning_reasoning() is False
            self.last_metrics = {'agent_output_tokens': 2}
            yield '{'
            cancelled.set()
    reasoner = Client('text', {})
    reasoner.last_metrics = {'stale': True}
    composed = ObserverReasonerClient(reasoner, CancelledObserver('vision', {}, True),
                                      model_id='text', observer_id='vision')
    composed.last_metrics = {'stale': True}
    with planning_reasoning(True):
        assert list(composed.stream_structured_chat('text', observation_messages(), cancelled, response_schema={})) == []
        assert current_planning_reasoning() is True
    assert not reasoner.calls
    assert 'stale' not in composed.last_metrics
    assert composed.last_metrics['agent_finish_reason'] == 'cancelled'
    assert composed.last_metrics['agent_output_tokens'] == 2


def test_observer_repetition_closes_stream_rejects_partial_evidence_and_restores_scope():
    closed = []
    class RepeatingClient(Client):
        def stream_structured_chat(self, *args, **kwargs):
            try:
                yield '{"description":"Repeated records","elements":['
                record = json.dumps({'label': 'blue rectangle', 'appearance': 'solid blue rectangle', 'position': 'upper left'})
                for index in range(100):
                    assert current_planning_reasoning() is False
                    yield (',' if index else '') + record
                pytest.fail('Degenerate stream was allowed to exhaust its context')
            finally:
                closed.append(True)
    observer = RepeatingClient('vision', None, True)
    reasoner = Client('text', {})
    composed = ObserverReasonerClient(reasoner, observer, model_id='text', observer_id='vision')
    with planning_reasoning(True):
        with pytest.raises(LocalServiceError) as raised:
            list(composed.stream_structured_chat('text', observation_messages(), threading.Event(), response_schema={}))
        assert current_planning_reasoning() is True
    assert raised.value.failure_kind == 'repetition'
    assert closed == [True] and not reasoner.calls and not composed.perception._observations
    assert composed.last_metrics['agent_finish_reason'] == 'repetition'
    assert composed.last_metrics['agent_repetition_diagnostic']['repetitions'] == 8


@pytest.mark.parametrize('payload', [
    {'points': [[0, 1, 2]] * 2000},
    {'points': [{'x': 1, 'y': 2, 'z': 3}] * 2000},
    {'labels': ['blue rectangle'] * 2000},
    {'elements': [{'label': 'blue rectangle', 'appearance': 'solid blue rectangle',
                   'position': f'x={index}, y=3'} for index in range(2000)]},
])
def test_repetition_guard_allows_geometry_repeated_labels_and_distinct_records(payload):
    detector = RepetitionDetector()
    encoded = json.dumps(payload)
    for offset in range(0, len(encoded), 173):
        assert detector.feed(encoded[offset:offset + 173]) is None


def test_exact_descriptive_prose_cycle_is_rejected_without_length_ceiling():
    detector = RepetitionDetector()
    sentence = 'The visible upper region contains a broad blue rectangle beside a narrow red line. '
    assert detector.feed(sentence * 10)['kind'] == 'repeated_prose_cycle'


def test_native_self_observer_bypass_preserves_pixels_and_loads_no_second_model(monkeypatch):
    from pandora.visual_trials import TrialConfig
    created = []
    def build(settings, model_id, **kwargs):
        created.append((model_id, kwargs.get('observer', False)))
        return Client(model_id, {}, True)
    monkeypatch.setattr('pandora.trial_models.build_client', build)
    config = TrialConfig(model_ids=('qwen35-9b-q4',), environment_ids=('generic',),
                         visual_observer_model='qwen35-9b-q4')
    rows = [{'id': 'qwen35-9b-q4', 'name': 'Vision', 'native_vision': True, 'engines': [('auto', 'llama.cpp')]}]
    with ExitStack() as resources:
        factory = TrialPlannerFactory({'agent_context': 65536}, config, resources, catalog=rows)
        factory('qwen35-9b-q4')
        system = factory.profile('qwen35-9b-q4')['model_system']
    assert created == [('qwen35-9b-q4', False)]
    assert system['mode'] == 'native_vision' and system['observer'] is None
    reasoner = Client('same', {}, True)
    observer = Client('same', {}, True)
    composed = ObserverReasonerClient(reasoner, observer, model_id='same', observer_id='same')
    messages = observation_messages()
    list(composed.stream_structured_chat('same', messages, threading.Event(), response_schema={}))
    assert not observer.calls and reasoner.calls[0][1] == messages
    assert composed.last_metrics['agent_visual_system'] == 'native_vision'


def test_owned_chat_observer_bypasses_identical_native_model(monkeypatch):
    from unittest.mock import Mock
    build = Mock(side_effect=AssertionError('No observer should be loaded'))
    monkeypatch.setattr('pandora.trial_models.build_client', build)
    owner = OwnedImageObserver()
    settings = dict(agent_model='gemma4-e2b-huihui-qat', agent_provider='gemma_local')
    messages = observation_messages()
    transformed, metrics = owner.prepare(settings, {'visual_observer_model': settings['agent_model']}, messages, threading.Event())
    assert transformed is messages and metrics == {} and owner.identity is None


def test_observer_default_context_is_independent_and_64k(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock
    from pandora.trial_models import build_client, GEMMA_ID
    from pandora.vision_defaults import OBSERVER_CONTEXT
    monkeypatch.setattr('pandora.gemma_runtime.GemmaAgentClient', lambda **options: SimpleNamespace(options=options, close=Mock()))
    with ExitStack() as resources:
        client = build_client({'agent_context': 98304}, GEMMA_ID, resources=resources, observer=True)
        assert client.sampling['context_size'] == OBSERVER_CONTEXT == 65536
