"""Offline observer accounting using synthetic images and provider receipts."""
import json
import threading
from types import SimpleNamespace

import pytest

from pandora import trial_models
from pandora.conversation import LocalServiceError
from pandora.trial_models import ImageObserver, ObserverReasonerClient
from test_joint_observer import Client, evidence, image, messages, observe, pair


class TimedClient(Client):
    def __init__(self, *responses):
        super().__init__('vision', None, True)
        self.responses = iter(responses)
        self.elapsed = 0.

    def stream_structured_chat(self, *args, **kwargs):
        self.value, seconds, metrics = next(self.responses)
        try:
            yield from super().stream_structured_chat(*args, **kwargs)
        finally:
            # The observer wrapper receives its provider's metrics on close.
            self.elapsed += seconds
            self.last_metrics = metrics


@pytest.mark.parametrize('invalid', [False, True])
def test_timing_includes_correction_but_never_changes_prompt_or_reasoner_metrics(monkeypatch, invalid):
    bad = pair()
    bad['comparison']['correspondences'][0]['image_1_label'] = 'unknown'
    observer = TimedClient(
        (bad, 2., dict(agent_output_tokens=97, agent_prompt_eval_seconds=.25, agent_first_token_seconds=.5,
                       agent_generation_seconds=1.5, agent_reused_prefix_tokens=0,
                       agent_processed_prompt_tokens=70, agent_prompt_tokens=70)),
        ({} if invalid else pair()['comparison'], 1.,
         dict(agent_output_tokens=23, agent_prompt_eval_seconds=.125, agent_first_token_seconds=.3,
              agent_generation_seconds=.75, agent_reused_prefix_tokens=35,
              agent_processed_prompt_tokens=50, agent_prompt_tokens=85)))
    monkeypatch.setattr(trial_models, 'time', SimpleNamespace(perf_counter=lambda: observer.elapsed))
    reasoner = Client('text', {'actions': []})
    system = ObserverReasonerClient(reasoner, observer, model_id='text', observer_id='vision')

    def invoke():
        list(system.stream_structured_chat('text', messages(), threading.Event(), response_schema={}))

    if invalid:
        with pytest.raises(LocalServiceError) as failure:
            invoke()
        assert not reasoner.calls
        assert failure.value.metrics['agent_vision_observer_output_tokens'] == 120
    else:
        invoke()
        assert system.last_metrics['agent_output_tokens'] == 20
    totals = system.last_metrics
    assert totals['agent_vision_observer_seconds'] == 3.
    assert totals['agent_vision_observer_calls'] == 2
    assert totals['agent_vision_observer_first_token_seconds'] == .5
    assert totals['agent_vision_observer_correction_attempts'] == 1
    assert totals['agent_vision_observer_correction_seconds'] == 1.
    assert totals['agent_vision_observer_prompt_eval_seconds'] == .375
    assert totals['agent_vision_observer_generation_seconds'] == 2.25
    assert totals['agent_vision_observer_output_tokens'] == 120
    assert totals['agent_vision_observer_prompt_tokens'] == 155
    assert totals['agent_vision_observer_processed_prompt_tokens'] == 120
    assert totals['agent_vision_observer_reused_prefix_tokens'] == 35
    assert 'agent_vision_observer_' not in json.dumps(reasoner.calls + observer.calls)
    if not invalid:
        invoke()
        cached = system.last_metrics
        assert cached['agent_vision_observer_calls'] == cached['agent_vision_observer_seconds'] == 0
        assert cached['agent_vision_observer_cache_hits'] == 1
        assert 'agent_vision_observer_output_tokens' not in cached
        assert 'agent_vision_observer_correction_seconds' not in cached


def test_multiple_single_images_skip_hits_and_omit_partial_or_invalid_provider_totals():
    observer = TimedClient(
        (evidence(), 1., dict(agent_output_tokens=16, agent_reused_prefix_tokens=0,
                              agent_prompt_eval_seconds=0., agent_generation_seconds=1.)),
        (evidence(), 1., dict(agent_output_tokens=12, agent_reused_prefix_tokens=0,
                              agent_prompt_eval_seconds=0., agent_processed_prompt_tokens=3,
                              agent_prompt_tokens=True, agent_generation_seconds=float('nan'))))
    perception = ImageObserver(observer, observer_id='vision')
    rows = [{'role': 'user', 'content': [image('red'), image('blue'), image('red')]}]
    _, metrics = observe(perception, rows)
    assert metrics['agent_vision_observer_calls'] == 2
    assert metrics['agent_vision_observer_cache_hits'] == 1
    assert metrics['agent_vision_observer_output_tokens'] == 28
    assert metrics['agent_vision_observer_prompt_eval_seconds'] == 0
    assert metrics['agent_vision_observer_reused_prefix_tokens'] == 0
    assert 'agent_vision_observer_generation_seconds' not in metrics
    assert 'agent_vision_observer_processed_prompt_tokens' not in metrics
    assert 'agent_vision_observer_prompt_tokens' not in metrics
