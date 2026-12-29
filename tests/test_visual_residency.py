"""Startup coordination uses actual local allocations without changing inference settings."""
from contextlib import contextmanager
import threading
from types import SimpleNamespace

import pytest

from pandora.cached_llama import CachedLlamaClient
from pandora.visual_residency import ControllerResidency, text_only_reasoner


def native_client():
    # No device enumeration, models, network or process launch in these checks.
    client = CachedLlamaClient.__new__(CachedLlamaClient)
    client.supports_images = client.native_vision_enabled = client.gpu = True
    client.vision_gpu_device = 'reader'
    client.vision_max_tokens = 1024
    client.model_id = 'native-main'
    client.sampling = {'context_size': 98304, 'temperature': .98}
    client.server = object()
    return client


def test_external_observer_disables_only_request_owned_reader():
    main = native_client()
    text = text_only_reasoner(main)
    assert text is not main and text.server is main.server
    assert not text.native_vision_enabled and not text.supports_images
    assert main.native_vision_enabled and main.supports_images
    assert text.sampling == main.sampling == {'context_size': 98304, 'temperature': .98}


def test_shared_reader_headroom_then_load_controller_only_once(monkeypatch):
    loaded = []
    client = SimpleNamespace(gpu=True, gpu_device='controller', gpu_reserve_mib=768,
        ensure_loaded=lambda cancel: loaded.append('loaded') or True)
    monkeypatch.setattr('pandora.gpu_devices.resolve_gpu', lambda *a, **k: {'uuid': 'same-card'})
    plan = ControllerResidency(SimpleNamespace(client=client), native_client())
    assert plan(threading.Event()) and plan(threading.Event())
    assert client.gpu_reserve_mib == 2048 and loaded == ['loaded']


def test_separate_cards_do_not_change_controller_fit(monkeypatch):
    client = SimpleNamespace(gpu=True, gpu_device='controller', gpu_reserve_mib=768,
        ensure_loaded=lambda cancel: True)
    monkeypatch.setattr('pandora.gpu_devices.resolve_gpu', lambda value, **k: {'uuid': value})
    assert ControllerResidency(SimpleNamespace(client=client), native_client())(threading.Event())
    assert client.gpu_reserve_mib == 768


def test_cancelled_or_failed_load_never_marks_plan_ready():
    calls = []
    def load(cancel):
        calls.append(True)
        raise RuntimeError('insufficient memory')
    client = SimpleNamespace(gpu=False, ensure_loaded=load)
    plan = ControllerResidency(SimpleNamespace(client=client), object())
    cancel = threading.Event()
    cancel.set()
    assert not plan(cancel) and not calls
    with pytest.raises(RuntimeError, match='insufficient memory'):
        plan(threading.Event())
    assert not plan._ready and len(calls) == 1


def test_ensure_loaded_does_not_generate_or_prefill():
    client = native_client()
    @contextmanager
    def connect(model, cancel):
        assert model == 'native-main'
        yield object()  # No warm/stream methods: startup must not invoke either.
    client._connect = connect
    assert client.ensure_loaded(threading.Event())
