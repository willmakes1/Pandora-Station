"""Bounded local tasks sharing resident controller weights, not mutable state.

Adapters own permissions, evidence validation and execution. This pool only
admits explicit work, provides independent controller sessions, and cancels it.
There is no backlog, autonomous spawning, polling, disk journal or model call
unless an admitted adapter requests one.
"""
from concurrent.futures import Future
from contextlib import contextmanager
from copy import copy, deepcopy
from dataclasses import dataclass, field
import threading
import uuid

from .action_sequences import LinkedCancellation


class FCMPoolBusy(RuntimeError):
    pass


def _priority(value):
    if value not in ('foreground', 'background'):
        raise ValueError('Controller inference priority must be foreground or background.')
    return value


class _InferenceAdmission:
    """Bounded, in-memory leases at inference boundaries; no scheduler thread.

    Foreground gets the next free slot. After two foreground admissions while
    background is waiting, one background request gets a turn, including on a
    one-slot server. Active inference is never preempted or reserved away.
    """
    def __init__(self, slots):
        self.slots = slots
        self._condition = threading.Condition()
        self._active = 0
        self._holders = {}
        self._waiting = []
        self._foreground_burst = 0
        self._closed = False

    def wake(self):
        with self._condition:
            self._condition.notify_all()

    def close(self):
        with self._condition:
            self._closed = True
            self._condition.notify_all()

    def wait_idle(self):
        with self._condition:
            own = self._holders.get(threading.get_ident(), 0)
            while self._active > own:
                self._condition.wait()

    def _next(self):
        foreground = next((row for row in self._waiting if row[1] == 'foreground'), None)
        background = next((row for row in self._waiting if row[1] == 'background'), None)
        if foreground is not None and (background is None or self._foreground_burst < 2):
            return foreground
        return background

    @contextmanager
    def acquire(self, cancel, *, priority, is_current):
        _priority(priority)
        ticket = (object(), priority)
        acquired = False
        owner = threading.get_ident()
        with self._condition:
            if not self._closed and not cancel.is_set() and is_current():
                if self._holders.get(owner):
                    raise FCMPoolBusy('Nested controller inference requires a separate completed call.')
                # Admitted task workers plus a bounded foreground allowance.
                # These tickets exist only while their caller is on this stack.
                if len(self._waiting) >= self.slots + 1:
                    raise FCMPoolBusy('Controller inference admission is full.')
                self._waiting.append(ticket)
                try:
                    while not self._closed and not cancel.is_set() and is_current():
                        if self._active < self.slots and self._next() is ticket:
                            self._waiting.remove(ticket)
                            self._active += 1
                            self._holders[owner] = self._holders.get(owner, 0) + 1
                            background_waiting = any(row[1] == 'background' for row in self._waiting)
                            self._foreground_burst = (self._foreground_burst + 1
                                if priority == 'foreground' and background_waiting else 0)
                            acquired = True
                            self._condition.notify_all()
                            break
                        # Handle cancellation, reset and close notify directly.
                        # Plain external Events are rechecked at the next boundary.
                        self._condition.wait()
                finally:
                    if not acquired:
                        self._waiting.remove(ticket)
                        self._condition.notify_all()
        try:
            yield acquired
        finally:
            if acquired:
                with self._condition:
                    self._active -= 1
                    self._holders[owner] -= 1
                    if not self._holders[owner]:
                        del self._holders[owner]
                    self._condition.notify_all()


def copy_task_client(source):
    """Share transport/model ownership without inheriting a foreground stream."""
    client = copy(source)
    client.last_metrics = {}
    for key in ('_active_cancel', 'generation_progress_callback', 'generation_progress_context',
                'runtime_status_callback', '_reasoning_budget_scope', 'last_generation_id'):
        if hasattr(client, key):
            setattr(client, key, None)
    if hasattr(client, 'last_generation_text'):
        client.last_generation_text = ''
    if hasattr(client, 'sampling'):
        client.sampling = deepcopy(client.sampling)
    return client


@dataclass
class TaskHandle:
    id: str
    scope: str
    future: Future
    _cancel: object = field(repr=False)
    _thread: object = field(default=None, repr=False)
    _on_cancel: object = field(default=None, repr=False)

    def cancel(self):
        if self.future.done():
            return False
        self._cancel.set()
        self.future.cancel()
        if self._on_cancel is not None:
            self._on_cancel()
        return True


class BoundedTaskPool:
    """All-or-none admission for independent host-authorized tasks."""
    def __init__(self, max_workers=2):
        if type(max_workers) is not int or not 1 <= max_workers <= 8:
            raise ValueError('Maximum concurrent controller tasks must be an integer from 1 to 8.')
        self.max_workers = max_workers
        self._lock = threading.RLock()
        self._jobs = {}
        self._closed = False
        self._stop = threading.Event()

    def _wake_waiters(self):
        pass

    @property
    def capacity(self):
        with self._lock:
            active = len(self._jobs)
            return {'maximum': self.max_workers, 'active': active,
                    'available': 0 if self._closed else self.max_workers - active}

    def submit_batch(self, workers, *, scope, cancel=None):
        if not isinstance(scope, str) or not scope.strip():
            raise ValueError('Controller tasks require an explicit scope.')
        if (not isinstance(workers, (list, tuple)) or not workers
                or any(not callable(work) for work in workers)):
            raise ValueError('Submit a nonempty list of explicit task functions.')
        parent = cancel if cancel is not None else threading.Event()
        if not callable(getattr(parent, 'is_set', None)):
            raise TypeError('Task cancellation must provide is_set().')
        gate = threading.Event()
        handles = []
        with self._lock:
            if self._closed or self._stop.is_set() or parent.is_set():
                raise FCMPoolBusy('Controller task scope is closed or cancelled.')
            if len(workers) > self.max_workers - len(self._jobs):
                raise FCMPoolBusy('No capacity for the complete controller task batch.')
            for work in workers:
                local = threading.Event()
                linked = LinkedCancellation(LinkedCancellation(parent, self._stop), local)
                handle = TaskHandle(uuid.uuid4().hex, scope, Future(), linked)
                handle._on_cancel = self._wake_waiters
                handle._thread = threading.Thread(target=self._run,
                    args=(handle, work, gate), name='Pandora controller task', daemon=True)
                handles.append(handle)
                self._jobs[handle.id] = handle
            started = []
            try:
                for handle in handles:
                    handle._thread.start()
                    started.append(handle)
            except BaseException:
                # No adapter may start until every thread was successfully
                # created. A startup failure therefore executes none of them.
                for handle in handles:
                    handle.cancel()
                    if handle not in started:
                        self._jobs.pop(handle.id, None)
                gate.set()
                raise
            gate.set()
        return tuple(handles)

    def _run(self, handle, work, gate):
        gate.wait()
        result, error, running = None, None, False
        try:
            if handle._cancel.is_set():
                handle.future.cancel()
            running = handle.future.set_running_or_notify_cancel()
            if running:
                # A background stream must not replace the foreground display
                # or generate another transcript. Adapters publish their own
                # compact task status, results and existing visual previews.
                from .generation_diagnostics import private_generation_scope
                with private_generation_scope():
                    result = work(handle._cancel)
        except BaseException as exc:
            error = exc
        finally:
            # Release capacity before result callbacks can request follow-up
            # work. Results are owned by callers, never retained by this pool.
            with self._lock:
                self._jobs.pop(handle.id, None)
            if running:
                if error is not None:
                    handle.future.set_exception(error)
                else:
                    handle.future.set_result(result)

    def cancel_scope(self, scope):
        with self._lock:
            jobs = [job for job in self._jobs.values() if job.scope == scope]
        for job in jobs:
            job.cancel()
        return len(jobs)

    def close(self):
        with self._lock:
            self._closed = True
            self._stop.set()
            jobs = tuple(self._jobs.values())
        for job in jobs:
            job.cancel()
        for job in jobs:
            if job._thread is not threading.current_thread():
                job._thread.join()


class FastControllerPool(BoundedTaskPool):
    def __init__(self, source, max_workers=2):
        super().__init__(max_workers)
        self.source = source
        self._admission = _InferenceAdmission(max_workers)
        source.pool = self

    def _wake_waiters(self):
        self._admission.wake()

    def inference(self, cancel, *, priority='foreground', is_current=lambda: True):
        return self._admission.acquire(cancel, priority=priority, is_current=is_current)

    def close(self):
        self._admission.close()
        super().close()
        self._admission.wait_idle()

    def new_controller(self, *, priority='background'):
        """Private guidance, cancellation and metrics; one shared local server."""
        _priority(priority)
        from .fast_controller import FastController
        with self._lock:
            if self._closed:
                raise FCMPoolBusy('Controller task pool is closed.')
        source = self.source
        client = copy_task_client(source.client)
        controller = FastController(client, source.model_id,
            max_input_chars=source.max_input_chars, max_output_chars=source.max_output_chars,
            effort_mode=source.effort_mode, effort_level=source.effort_level)
        controller.pool = self
        controller._inference_priority = priority
        return controller

    def submit(self, request, *, cancel=None, is_current=None, on_result=None, priority='background'):
        """Reusable text/structured-data adapter; proposals have no tool authority."""
        from .fast_controller import ControllerRequest
        if not isinstance(request, ControllerRequest):
            raise TypeError('Use a scoped ControllerRequest.')
        _priority(priority)
        frozen = deepcopy(request)
        def work(linked):
            prepare = getattr(self.source, 'prepare_residency', None)
            if callable(prepare) and not prepare(linked):
                from .fast_controller import ControllerDecision
                return ControllerDecision('cancelled' if linked.is_set() else 'escalate',
                                          reason='controller_residency_unavailable')
            controller = self.new_controller(priority=priority)
            return controller.propose(frozen, linked, is_current=is_current,
                                      result_only=frozen.action_affordances is None)
        handle, = self.submit_batch([work], scope=frozen.scope, cancel=cancel)
        if on_result is not None:
            handle.future.add_done_callback(on_result)
        return handle
