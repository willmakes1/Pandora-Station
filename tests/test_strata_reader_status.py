"""Strata reader placement receipts without loading a model or querying a GPU."""
import threading
from contextlib import nullcontext
from unittest.mock import Mock

import pytest

from pandora import cached_llama as runtime
from pandora.cache import QWEN4_IQ4_XS_ID as MODEL
from pandora.conversation import LocalServiceError
from pandora.strata_tools import StrataToolClient
from tests.test_gpu_devices import LARGE, SMALL


@pytest.fixture
def reader(monkeypatch, tmp_path):
    monkeypatch.setattr(runtime.sys, 'platform', 'win32')
    monkeypatch.setattr('pandora.gpu_devices.gpu_inventory', lambda: [SMALL, LARGE])
    monkeypatch.setattr('pandora.gpu_resource_leases.register', lambda *args: None)
    monkeypatch.setattr('pandora.gpu_resource_leases.vision_loading_lease', lambda *args: nullcontext())
    monkeypatch.setattr(runtime, 'cached_models', lambda: {MODEL: tmp_path / 'model.gguf'})
    monkeypatch.setattr(runtime, 'diagnostic_tail', lambda *args, **kw: {'stderr_tail': []})
    server = runtime.CachedLlamaServer()
    server.secret, server.endpoint = 'x' * 32, 'http://127.0.0.1:9876'
    status = Mock()

    def start(identity, path):
        server.identity, server.process = identity, Mock()
        server.process.poll.return_value = None
        server._worker_diagnostic = {'metadata': {}, 'process': server.process}

    def response(self, path):
        if path == '/health':
            return dict(status='ok', max_context=65536, model=MODEL, family='qwen4',
                        images=True, api_key=True, loaded=True, service='strata')
        return status(path)

    monkeypatch.setattr(server, '_start', start)
    monkeypatch.setattr(server, 'close', Mock())
    monkeypatch.setattr(server, '_record_failure', Mock())
    monkeypatch.setattr(StrataToolClient, '_json', response)
    monkeypatch.setattr(StrataToolClient, 'models', lambda self: [MODEL])
    wrapper = runtime.CachedLlamaClient(server, gpu=True, threads=8, model_id=MODEL, context_size=65536,
        gpu_device=LARGE['uuid'], vision_gpu_device=SMALL['uuid'], runtime_engine='strata')
    return wrapper, status


@pytest.mark.parametrize('actual', [SMALL['uuid'], 'cpu', None])
def test_separate_reader_receipt_survives_reuse(reader, actual):
    wrapper, status = reader
    if actual is None:
        status.side_effect = LocalServiceError('404')
    else:
        status.return_value = {'actual_device': actual}
    for reused in (False, True):
        with wrapper._connect(MODEL, threading.Event()) as client:
            metrics = client.generation_runtime_metrics
            assert metrics['agent_worker_reused'] is reused
            assert metrics['agent_vision_device_requested'] == SMALL['uuid']
            assert metrics['agent_vision_device_actual'] == actual
    status.assert_called_once_with('/v1/pandora/vision/status')


def test_cpu_reader_skips_status(reader):
    wrapper, status = reader
    wrapper.vision_gpu_device = 'cpu'
    with wrapper._connect(MODEL, threading.Event()) as client:
        assert client.generation_runtime_metrics['agent_vision_device_requested'] == 'cpu'
    status.assert_not_called()


@pytest.mark.parametrize('missing', [False, True])
def test_shared_reader_still_requires_requested_gpu(reader, missing):
    wrapper, status = reader
    wrapper.vision_gpu_device = LARGE['uuid']
    status.return_value = {'actual_device': 'cpu'}
    if missing:
        status.side_effect = LocalServiceError('404')
    with pytest.raises(LocalServiceError, match='404' if missing else 'selected reasoning GPU'):
        with wrapper._connect(MODEL, threading.Event()):
            pytest.fail('Shared reader silently fell back to CPU')
