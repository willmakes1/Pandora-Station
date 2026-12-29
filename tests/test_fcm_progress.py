"""Stage labels preserve privacy, nested worker identity and callback lifetime."""
import threading
from types import SimpleNamespace

from pandora.generation_diagnostics import bind_progress, private_generation_scope
from pandora.generation_stream import live_stream
from pandora.trial_models import GemmaTrialClient


def test_loading_source_and_nested_worker_completion_stay_attributed():
    viewer = object()
    main = SimpleNamespace(model_id='main', last_metrics={})
    vision = SimpleNamespace(model_id='vision', last_metrics={})
    live_stream.watch(viewer, True)
    try:
        with bind_progress(main, None, 'visual_decision'):
            with bind_progress(vision, None, 'vision_observer'):
                chunks, status = live_stream.take()
                assert not chunks and status['model'] == 'vision'
                assert status['phase'] == 'vision_observer'
            _, status = live_stream.take()
            assert status['state'] == 'complete'
        _, status = live_stream.take()
        assert status['model'] == 'vision'
    finally:
        live_stream.watch(viewer, False)


def test_private_loading_stage_does_not_enter_shared_display():
    viewer = object()
    live_stream.watch(viewer, True)
    try:
        with private_generation_scope(), bind_progress(SimpleNamespace(model_id='private', last_metrics={}), None, 'visual_decision'):
            assert live_stream.take() == ([], {})
        assert live_stream.take() == ([], {})
    finally:
        live_stream.watch(viewer, False)


def test_gemma_underlying_progress_keeps_observer_phase_and_restores_callback():
    events = []
    previous = lambda event: None
    class Underlying:
        model_id = 'gemma'
        generation_progress_callback = staticmethod(previous)
        generation_progress_context = {'phase': 'old'}
        last_metrics = {}
        def stream_structured_chat(self, *args, **kwargs):
            assert self.generation_progress_context['phase'] == 'vision_observer'
            self.generation_progress_callback({'phase': self.generation_progress_context['phase'], 'model': self.model_id})
            yield '{}'
    underlying = Underlying()
    owned = SimpleNamespace(model_id='gemma', options={}, _operation=threading.RLock(),
                            _process=None, _ensure=lambda cancel: True, _client=underlying)
    client = GemmaTrialClient(owned)
    client.generation_progress_callback = events.append
    client.generation_progress_context = {'phase': 'vision_observer'}
    assert list(client.stream_structured_chat('gemma', [], threading.Event(), response_schema={})) == ['{}']
    assert events and all(e['phase'] == 'vision_observer' for e in events)
    assert underlying.generation_progress_callback is previous
    assert underlying.generation_progress_context == {'phase': 'old'}
