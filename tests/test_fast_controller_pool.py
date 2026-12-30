"""Bounded admission and independent state; no native worker or model loads."""
from concurrent.futures import CancelledError
from copy import copy
import json
import threading

import pytest

from pandora.fast_controller import ControllerRequest, FastController
from pandora.fast_controller_pool import BoundedTaskPool, FastControllerPool, FCMPoolBusy


def test_two_tasks_overlap_and_admission_is_atomic_without_backlog():
    pool = BoundedTaskPool(2)
    barrier = threading.Barrier(3)
    release = threading.Event()
    def work(cancel):
        barrier.wait(2)
        release.wait(2)
        return 'done'
    handles = pool.submit_batch([work, work], scope='task')
    try:
        barrier.wait(2)
        assert pool.capacity == {'maximum': 2, 'active': 2, 'available': 0}
        called = []
        with pytest.raises(FCMPoolBusy):
            pool.submit_batch([lambda _: called.append(1)], scope='other')
        assert called == []
        release.set()
        assert [h.future.result(2) for h in handles] == ['done', 'done']
        assert pool.capacity['available'] == 2
        assert not pool._jobs
    finally:
        release.set()
        pool.close()


def test_cancelling_one_scope_does_not_cancel_other_or_parent():
    pool = BoundedTaskPool(2)
    parent = threading.Event()
    entered = threading.Barrier(3)
    other_release = threading.Event()
    def one(cancel):
        entered.wait(2)
        return cancel.wait(2)
    def two(cancel):
        entered.wait(2)
        other_release.wait(2)
        return cancel.is_set()
    a, = pool.submit_batch([one], scope='one', cancel=parent)
    b, = pool.submit_batch([two], scope='two', cancel=parent)
    try:
        entered.wait(2)
        assert pool.cancel_scope('one') == 1
        assert a.future.result(2) is True
        assert not parent.is_set() and not b.future.done()
        other_release.set()
        assert b.future.result(2) is False
    finally:
        other_release.set()
        pool.close()


def test_close_cancels_active_tasks_releases_capacity_and_denies_new_work():
    pool = BoundedTaskPool(2)
    ready = threading.Event()
    def work(cancel):
        ready.set()
        return cancel.wait(2)
    h, = pool.submit_batch([work], scope='scope')
    assert ready.wait(2)
    pool.close()
    assert h.future.result(2) is True and pool.capacity['active'] == 0
    with pytest.raises(FCMPoolBusy):
        pool.submit_batch([work], scope='new')


def test_start_failure_runs_no_adapter_and_does_not_leak_capacity(monkeypatch):
    pool = BoundedTaskPool(2)
    original = threading.Thread.start
    started = []
    def start(thread):
        if started:
            raise RuntimeError('synthetic thread creation failure')
        started.append(thread)
        original(thread)
    monkeypatch.setattr(threading.Thread, 'start', start)
    calls = []
    with pytest.raises(RuntimeError, match='creation failure'):
        pool.submit_batch([lambda _: calls.append(1), lambda _: calls.append(2)], scope='scope')
    pool.close()
    assert calls == [] and pool.capacity['active'] == 0


@pytest.mark.parametrize('maximum', [0, 9, True, '2', 2.0])
def test_invalid_capacity_is_rejected(maximum):
    with pytest.raises(ValueError):
        BoundedTaskPool(maximum)


class Client:
    model_id = 'arbitrary-local-model'
    def __init__(self):
        self.server = object()
        self.last_metrics = {}
        self.sampling = {'temperature': .1}
        self._active_cancel = None
        self.barrier = threading.Barrier(2)
    def stream_structured_text(self, model, messages, cancel, *, response_schema):
        self.barrier.wait(2)
        packet = json.loads(messages[-1]['content'])
        self.last_metrics = {'agent_provider_finish_reason': 'stop'}
        yield json.dumps({'value': packet['observation']['value']})


def test_independent_controller_sessions_share_server_and_validate_results():
    client = Client()
    client.generation_progress_callback = lambda _: None
    client.generation_progress_context = {'generation_id': 'foreground'}
    source = FastController(client, client.model_id)
    pool = FastControllerPool(source, 2)
    a, b = pool.new_controller(), pool.new_controller()
    assert a.client.server is b.client.server is client.server
    assert a.client is not b.client and a._lock is not b._lock
    assert a.client.generation_progress_callback is None
    assert b.client.generation_progress_context is None
    assert client.generation_progress_context == {'generation_id': 'foreground'}
    a.client.last_metrics['x'] = 1
    a.client.sampling['temperature'] = .7
    assert b.client.last_metrics == {} and client.last_metrics == {}
    assert b.client.sampling == client.sampling == {'temperature': .1}
    schema = {'type': 'object', 'properties': {'value': {'type': 'integer'}},
              'required': ['value'], 'additionalProperties': False}
    def request(value):
        return ControllerRequest(scope='scope', revision='frame', objective='Extract value',
            observation={'value': value}, response_schema=schema)
    try:
        first = pool.submit(request(1))
        second = pool.submit(request('invalid type'))
        accepted, rejected = first.future.result(3), second.future.result(3)
        assert accepted.route == 'act' and accepted.response == {'value': 1}
        assert rejected.route == 'escalate' and rejected.response is None
        assert source.last_metrics == {} and source._generation == 0
    finally:
        pool.close()


def test_task_exception_releases_slot_for_followup():
    pool = BoundedTaskPool(1)
    def fail(cancel):
        raise ValueError('invalid adapter result')
    h, = pool.submit_batch([fail], scope='scope')
    with pytest.raises(ValueError, match='adapter result'):
        h.future.result(2)
    next_handle, = pool.submit_batch([lambda _: 'next'], scope='scope')
    assert next_handle.future.result(2) == 'next'
    pool.close()


def test_background_tasks_do_not_take_over_foreground_generation_stream():
    from pandora.generation_diagnostics import _PRIVATE_GENERATION
    pool = BoundedTaskPool(1)
    assert not _PRIVATE_GENERATION.get()
    job, = pool.submit_batch([lambda _: _PRIVATE_GENERATION.get()], scope='background')
    assert job.future.result(2) is True
    assert not _PRIVATE_GENERATION.get()
    pool.close()


class AdmissionClient:
    """Only explicit test events release fake inference; no model is loaded."""
    model_id = 'admission-fixture'

    def __init__(self):
        self.last_metrics = {}
        self.server = object()
        self.entered, self.release, self.calls = {}, {}, []

    def request(self, name):
        self.entered[name], self.release[name] = threading.Event(), threading.Event()
        return ControllerRequest(scope=name, revision='1', objective='Return the value',
            observation={'value': name}, response_schema={
                'type': 'object', 'properties': {'value': {'type': 'string'}},
                'required': ['value'], 'additionalProperties': False})

    def stream_structured_text(self, model, messages, cancel, *, response_schema):
        name = json.loads(messages[-1]['content'])['observation']['value']
        self.calls.append(name)
        self.entered[name].set()
        assert self.release[name].wait(3), 'Test did not release fake inference.'
        yield json.dumps({'value': name})


def _admission_wait_events(monkeypatch, pool):
    waiting = {}
    original = pool._admission._condition.wait
    def wait(timeout=None):
        assert timeout is None  # Admission has no polling timer.
        waiting.setdefault(threading.current_thread().name, threading.Event()).set()
        return original(timeout)
    monkeypatch.setattr(pool._admission._condition, 'wait', wait)
    return waiting


def _proposal_thread(controller, request, waiting, results, *, cancel=None):
    waiting[request.scope] = threading.Event()
    worker = threading.Thread(name=request.scope, daemon=True,
        target=lambda: results.setdefault(request.scope, controller.propose(request, cancel)))
    worker.start()
    return worker


def test_foreground_precedes_waiting_background_but_one_slot_background_gets_a_turn(monkeypatch):
    client = AdmissionClient()
    source = FastController(client, client.model_id)
    pool = FastControllerPool(source, 1)
    waiting = _admission_wait_events(monkeypatch, pool)
    results, workers = {}, []
    def start(name, priority):
        controller = source if name == 'foreground-1' else pool.new_controller(priority=priority)
        workers.append(_proposal_thread(controller, client.request(name), waiting, results))
    try:
        start('occupied', 'background')
        assert client.entered['occupied'].wait(2)
        start('background', 'background')
        assert waiting['background'].wait(2)
        start('foreground-1', 'foreground')
        assert waiting['foreground-1'].wait(2)
        assert client.calls == ['occupied']  # The running request is not preempted.
        client.release['occupied'].set()
        assert client.entered['foreground-1'].wait(2)
        assert not client.entered['background'].is_set()
        start('foreground-2', 'foreground')
        assert waiting['foreground-2'].wait(2)
        client.release['foreground-1'].set()
        assert client.entered['foreground-2'].wait(2)
        start('foreground-3', 'foreground')
        assert waiting['foreground-3'].wait(2)
        client.release['foreground-2'].set()
        assert client.entered['background'].wait(2)
        assert not client.entered['foreground-3'].is_set()
        client.release['background'].set()
        assert client.entered['foreground-3'].wait(2)
    finally:
        for release in client.release.values():
            release.set()
        for worker in workers:
            worker.join(3)
        pool.close()
    assert all(not worker.is_alive() for worker in workers)
    assert client.calls == ['occupied', 'foreground-1', 'foreground-2', 'background', 'foreground-3']
    assert all(result.route == 'act' for result in results.values())
    assert len(results) == 5 and not pool._admission._waiting and pool._admission._active == 0


def test_cancel_waiting_task_wakes_without_polling_and_never_calls_provider(monkeypatch):
    client = AdmissionClient()
    source = FastController(client, client.model_id)
    pool = FastControllerPool(source, 1)
    waiting = _admission_wait_events(monkeypatch, pool)
    results = {}
    foreground = _proposal_thread(source, client.request('foreground'), waiting, results)
    try:
        assert client.entered['foreground'].wait(2)
        waiting['Pandora controller task'] = threading.Event()
        handle = pool.submit(client.request('cancelled'))
        assert waiting['Pandora controller task'].wait(2)
        assert handle.cancel()
        assert handle.future.result(2).route == 'cancelled'
        assert client.calls == ['foreground'] and not client.entered['cancelled'].is_set()
        assert pool.capacity['available'] == 1 and not pool._admission._waiting
    finally:
        client.release['foreground'].set()
        foreground.join(3)
        pool.close()


def test_external_cancellation_is_checked_at_boundary_and_reset_wakes_waiters(monkeypatch):
    client = AdmissionClient()
    source = FastController(client, client.model_id)
    pool = FastControllerPool(source, 1)
    waiting = _admission_wait_events(monkeypatch, pool)
    results, cancel = {}, threading.Event()
    active = _proposal_thread(source, client.request('active'), waiting, results)
    background = pool.new_controller()
    workers = [active]
    try:
        assert client.entered['active'].wait(2)
        workers.append(_proposal_thread(background, client.request('reset'), waiting, results))
        assert waiting['reset'].wait(2)
        background.reset()
        workers[-1].join(2)
        assert results['reset'].route == 'cancelled' and not client.entered['reset'].is_set()
        workers.append(_proposal_thread(background, client.request('external'), waiting, results, cancel=cancel))
        assert waiting['external'].wait(2)
        cancel.set()
        client.release['active'].set()
        workers[-1].join(2)
        assert results['external'].route == 'cancelled' and not client.entered['external'].is_set()
    finally:
        for release in client.release.values():
            release.set()
        for worker in workers:
            worker.join(3)
        pool.close()


def test_copy_keeps_shared_admission_and_nested_proposal_fails_without_deadlock():
    client = AdmissionClient()
    source = FastController(client, client.model_id)
    pool = FastControllerPool(source, 1)
    background = copy(pool.new_controller())
    assert copy(source).pool is background.pool is pool
    assert background._inference_priority == 'background'
    with pool.inference(threading.Event()) as acquired:
        assert acquired
        result = background.propose(client.request('nested'))
        assert result.route == 'escalate' and result.reason == 'controller_pool_busy'
    assert client.calls == [] and pool._admission._active == 0
    pool.close()


def test_inference_waiters_are_bounded_and_close_drains_active_and_waiting_calls(monkeypatch):
    client = AdmissionClient()
    source = FastController(client, client.model_id)
    pool = FastControllerPool(source, 1)
    waiting = _admission_wait_events(monkeypatch, pool)
    results, workers = {}, []
    closed = threading.Event()
    def close():
        pool.close()
        closed.set()
    try:
        workers.append(_proposal_thread(source, client.request('active'), waiting, results))
        assert client.entered['active'].wait(2)
        for name in ('one', 'two'):
            workers.append(_proposal_thread(pool.new_controller(), client.request(name), waiting, results))
            assert waiting[name].wait(2)
        denied = pool.new_controller().propose(client.request('overflow'))
        assert denied.route == 'escalate' and denied.reason == 'controller_pool_busy'
        assert client.calls == ['active'] and len(pool._admission._waiting) == 2
        closer = threading.Thread(name='close', target=close, daemon=True)
        waiting['close'] = threading.Event()
        workers.append(closer)
        closer.start()
        assert waiting['close'].wait(2)
        assert not closed.is_set()  # Resources cannot close under active inference.
        for worker in workers[1:3]:
            worker.join(2)
        assert results['one'].route == results['two'].route == 'cancelled'
        client.release['active'].set()
        assert closed.wait(2)
    finally:
        for release in client.release.values():
            release.set()
        for worker in workers:
            worker.join(3)
        pool.close()
    assert results['active'].route == 'cancelled'
    assert client.calls == ['active'] and not pool._admission._waiting and pool._admission._active == 0


def test_provider_close_error_still_releases_inference_lease():
    class ClosingClient:
        model_id = 'closing-fixture'
        last_metrics = {}
        def stream_structured_text(self, model, messages, cancel, *, response_schema):
            try:
                yield 'not text' * 100
            finally:
                raise RuntimeError('synthetic stream close failure')
    source = FastController(ClosingClient(), 'closing-fixture', max_output_chars=1)
    pool = FastControllerPool(source, 1)
    with pytest.raises(RuntimeError, match='stream close failure'):
        source.propose(AdmissionClient().request('close'))
    assert pool._admission._active == 0 and not pool._admission._waiting
    pool.close()


@pytest.mark.parametrize('priority', ['urgent', None, True])
def test_invalid_inference_priority_has_no_task_or_provider_effect(priority):
    client = AdmissionClient()
    pool = FastControllerPool(FastController(client, client.model_id))
    with pytest.raises(ValueError, match='priority'):
        pool.submit(client.request('invalid'), priority=priority)
    assert pool.capacity['active'] == 0 and not client.calls
    pool.close()
