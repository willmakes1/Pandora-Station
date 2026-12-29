"""Bounded admission and independent state; no native worker or model loads."""
from concurrent.futures import CancelledError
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
