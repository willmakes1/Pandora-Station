"""Shared cached worker admission and launch contracts; no model or GPU loads."""
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from unittest.mock import Mock

import pytest

from pandora import cached_llama as runtime
from pandora.cache import DORY2_MODEL_ID, LFM25_MODEL_ID, QWEN4_MODEL_ID
from pandora.conversation import LocalServiceError


@pytest.mark.parametrize('slots', [True, False, 0, 9, 1.0, '2', None])
def test_slot_count_is_strict(slots):
    with pytest.raises(ValueError, match='integer from 1 to 8'):
        runtime.CachedLlamaServer(parallel_slots=slots)


@pytest.mark.parametrize('model,engine,mtp', [
    (DORY2_MODEL_ID, 'auto', False), (DORY2_MODEL_ID, 'strata_dory', False),
    (runtime.AMPERE_MODEL_ID, 'auto', False), (QWEN4_MODEL_ID, 'strata', False),
    (QWEN4_MODEL_ID, 'rustingstrata', False), (QWEN4_MODEL_ID, 'llama_cpp_qwen4', True),
    (LFM25_MODEL_ID, 'unknown', False),
])
def test_specialized_parallel_requests_fail_before_discovery(monkeypatch, model, engine, mtp):
    discover = Mock(side_effect=AssertionError('No discovery/load for invalid configuration'))
    monkeypatch.setattr(runtime, 'cached_models', discover)
    server = runtime.CachedLlamaServer(parallel_slots=2)
    with pytest.raises(LocalServiceError, match='Parallel controller requests'):
        with server.connect(model, {'context_size': 4096}, False, 4, threading.Event(),
                            runtime_engine=engine, mtp_enabled=mtp):
            pytest.fail('Unsupported configuration was admitted')
    discover.assert_not_called()


@pytest.fixture
def fake_backend(monkeypatch, tmp_path):
    models = [LFM25_MODEL_ID, 'fixture-other']
    paths = {model: tmp_path / (model + '.gguf') for model in models}
    for path in paths.values():
        path.write_bytes(b'fixture')
    monkeypatch.setattr(runtime, 'cached_models', lambda: paths)
    monkeypatch.setattr(runtime, 'capped_context', lambda size, _: (min(size, 8192), 8192))
    monkeypatch.setattr(runtime, 'cached_projector', lambda _: None)

    slots = [2]

    class Client:
        def __init__(self, endpoint, *, api_key, **options):
            self.sampling = options
            self.last_metrics = {}
            self.endpoint = endpoint

        def _json(self, path):
            if path == '/props':
                return {'total_slots': slots[0],
                        'default_generation_settings': {'n_ctx': self.sampling['context_size']}}
            assert path == '/health'
            return {'status': 'ok'}

        def models(self):
            return models

    monkeypatch.setattr(runtime, 'LlamaCppClient', Client)

    class Process:
        pid = 1234
        returncode = None

        def poll(self):
            return self.returncode

        def kill(self):
            self.returncode = -9

        def wait(self, **kwargs):
            return self.returncode

    @contextmanager
    def backend(count=2):
        slots[0] = count
        server = runtime.CachedLlamaServer(parallel_slots=count)
        launches = []

        def start(identity, path):
            launches.append(identity)
            server.identity = identity
            server.process = Process()
            server.endpoint = 'http://127.0.0.1:9876'
            server.secret = 'x' * 32

        monkeypatch.setattr(server, '_start', start)
        try:
            yield server, launches
        finally:
            server.close()

    return backend


def connect(server, *, model=LFM25_MODEL_ID, cancel=None, context=4096):
    return server.connect(model, {'context_size': context}, False, 4,
                          cancel if cancel is not None else threading.Event())


def test_two_requests_share_one_ready_worker_and_keep_metrics_separate(fake_backend):
    with fake_backend() as (server, launches):
        together = threading.Barrier(2, timeout=3)

        def request(marker):
            with connect(server, context=10000) as client:
                client.last_metrics = {'marker': marker, 'agent_output_tokens': 1}
                together.wait()
                assert server._active_requests == 2
                assert client.sampling['context_size'] == 8192
                assert client.generation_runtime_metrics['agent_context_per_request'] == 8192
                together.wait()
                return client, dict(client.last_metrics)

        with ThreadPoolExecutor(2) as pool:
            jobs = [pool.submit(request, marker) for marker in ('first', 'second')]
            results = [job.result(timeout=4) for job in jobs]
        assert len(launches) == 1
        assert results[0][0] is not results[1][0]
        assert [item[1]['marker'] for item in results] == ['first', 'second']
        assert server._active_requests == 0 and not server.lease.locked()
        assert server.text_ticket(LFM25_MODEL_ID) is None
        assert server._resident_text is None


def test_cancelled_waiter_does_not_disturb_an_active_request(fake_backend):
    with fake_backend() as (server, launches), ThreadPoolExecutor(2) as pool:
        cancel = threading.Event()
        with connect(server) as first, connect(server) as second:
            process = server.process

            def wait_for_slot():
                with connect(server, cancel=cancel) as client:
                    return client

            job = pool.submit(wait_for_slot)
            cancel.set()
            assert job.result(timeout=3) is None
            assert server.process is process and process.poll() is None
            assert server._active_requests == 2
            assert first is not second
        assert len(launches) == 1


def test_cancelling_one_active_request_keeps_its_sibling_resident(fake_backend):
    with fake_backend() as (server, launches):
        cancel = threading.Event()
        with connect(server) as sibling:
            process = server.process
            with connect(server, cancel=cancel):
                cancel.set()
            assert server._active_requests == 1
            assert process.poll() is None and server.process is process
            sibling.last_metrics = {'agent_output_tokens': 3}
        with connect(server) as next_client:
            assert next_client.generation_runtime_metrics['agent_worker_reused']
        assert len(launches) == 1


def test_saturated_worker_admits_next_request_only_after_a_slot_returns(fake_backend):
    with fake_backend() as (server, launches), ThreadPoolExecutor(1) as pool:
        entered = threading.Event()
        release = threading.Event()

        def next_request():
            with connect(server):
                entered.set()
                assert release.wait(3)

        with connect(server):
            with connect(server):
                job = pool.submit(next_request)
                assert not entered.wait(.1)
                assert server._active_requests == 2
            try:
                assert entered.wait(2)
                assert server._active_requests == 2
            finally:
                release.set()
            job.result(timeout=3)
        assert len(launches) == 1


def test_identity_switch_waits_for_active_worker(fake_backend):
    with fake_backend() as (server, launches), ThreadPoolExecutor(1) as pool:
        started = threading.Event()

        def other_model():
            started.set()
            with connect(server, model='fixture-other') as client:
                return client

        with connect(server):
            previous = server.process
            job = pool.submit(other_model)
            assert started.wait(2)
            assert not job.done()
            assert previous.poll() is None
        assert job.result(timeout=3) is not None
        assert previous.poll() == -9
        assert [identity[0] for identity in launches] == [LFM25_MODEL_ID, 'fixture-other']


def test_explicit_close_is_deferred_until_all_active_requests_return(fake_backend):
    with fake_backend() as (server, launches):
        with connect(server):
            process = server.process
            with connect(server):
                server.close()
                assert process.poll() is None
                assert server._close_when_idle
            assert process.poll() is None and server._active_requests == 1
        assert process.poll() == -9 and server.process is None
        assert not server._close_when_idle
        with connect(server) as client:
            assert client is not None
        assert len(launches) == 2


@pytest.mark.parametrize('props', [None, {}, {'total_slots': 1, 'default_generation_settings': {'n_ctx': 4096}},
    {'total_slots': 2, 'default_generation_settings': {'n_ctx': 2048}},
    {'total_slots': True, 'default_generation_settings': {'n_ctx': 4096}}])
def test_backend_slot_or_context_shrink_is_rejected(props):
    server = runtime.CachedLlamaServer(parallel_slots=2)
    client = Mock()
    client._json.return_value = props
    with pytest.raises(LocalServiceError, match='did not confirm 2 slots'):
        server._validate_parallel_ready(client, 4096)


def test_default_single_slot_keeps_exclusive_request_lease(fake_backend):
    with fake_backend(1) as (server, launches):
        with connect(server):
            assert server.lease.locked()
            assert server._active_requests == 0
        assert not server.lease.locked() and len(launches) == 1


def test_close_during_startup_does_not_publish_a_dead_client(fake_backend, monkeypatch):
    with fake_backend() as (server, launches):
        original = runtime.LlamaCppClient._json

        def close_on_health(client, path):
            if path == '/health':
                server.close()
            return original(client, path)

        monkeypatch.setattr(runtime.LlamaCppClient, '_json', close_on_health)
        with connect(server) as client:
            assert client is None
        assert server.process is None
        assert not server.lease.locked() and server._active_requests == 0


def test_cancel_during_startup_releases_slot_for_later_requests(fake_backend, monkeypatch):
    with fake_backend() as (server, launches):
        original = runtime.LlamaCppClient._json
        cancel = threading.Event()

        def cancel_on_health(client, path):
            if path == '/health':
                cancel.set()
            return original(client, path)

        monkeypatch.setattr(runtime.LlamaCppClient, '_json', cancel_on_health)
        with connect(server, cancel=cancel) as client:
            assert client is None
        assert server.process is None
        assert not server.lease.locked() and server._active_requests == 0
        monkeypatch.setattr(runtime.LlamaCppClient, '_json', original)
        with connect(server) as client:
            assert client is not None
        assert len(launches) == 2


def test_gpu_handoff_waits_for_requests_and_reloads_lazily(fake_backend):
    with fake_backend() as (server, launches), ThreadPoolExecutor(1) as pool:
        started = threading.Event()

        def handoff(process):
            started.set()
            with server._park_worker(process, threading.Event()):
                assert server.process is None

        with connect(server):
            process = server.process
            job = pool.submit(handoff, process)
            assert started.wait(2)
            assert not job.done() and process.poll() is None
        job.result(timeout=3)
        with connect(server) as client:
            assert client is not None
        assert len(launches) == 2


@pytest.mark.parametrize('slots', [1, 2, 8])
@pytest.mark.parametrize('name', [LFM25_MODEL_ID, QWEN4_MODEL_ID])
def test_launch_allocates_full_context_per_slot_and_one_model(monkeypatch, tmp_path, slots, name):
    model = tmp_path / 'fixture.gguf'
    model.write_bytes(b'fixture')
    executable = tmp_path / 'llama-server.exe'
    executable.write_bytes(b'fixture')
    monkeypatch.setattr(runtime, 'legacy_runtime_executable', lambda: executable)
    monkeypatch.setattr('pandora.alternative_runtime.runtime_files', lambda _: executable)
    monkeypatch.setattr(runtime, 'cached_projector', lambda _: None)
    monkeypatch.setattr(runtime, 'available_memory', lambda: 64 * 1024**3)
    monkeypatch.setattr(runtime, 'worker_gpu_environment', lambda *a, env, **k: env)
    monkeypatch.setattr(runtime, 'OwnedProcessJob', Mock())
    process = Mock()
    process.poll.return_value = None
    launch = Mock(return_value=process)
    monkeypatch.setattr(runtime.subprocess, 'Popen', launch)
    server = runtime.CachedLlamaServer(parallel_slots=slots)
    monkeypatch.setattr(server, '_watch_worker', lambda _: None)
    try:
        identity = (name, 8192, False, 4)
        if name == QWEN4_MODEL_ID:
            identity += ('cpu', 4, 2048, 'llama_cpp_qwen4', False)
        server._start(identity, model)
        command = launch.call_args.args[0]
        assert command[command.index('-c') + 1] == str(8192 * slots)
        assert command[command.index('-np') + 1] == str(slots)
        assert command.count('-m') == 1
        assert ('--cont-batching' in command) is (slots > 1)
        assert '--offline' in command
        assert server.identity[1] == 8192
    finally:
        server.close()
