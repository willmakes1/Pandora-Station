"""In-process handoff of a shared GPU between owned vision and image workers.

Registry callbacks are never invoked while the registry lock is held. A per-GPU
gate serializes image generation and new vision-worker startup; ordinary text
inference does not acquire it. Registered park contexts must block new image
preparation in their own worker until the context exits.
"""
from __future__ import annotations

from contextlib import contextmanager, ExitStack
from dataclasses import dataclass
import threading

from .gpu_devices import validate_selector


class ResourceLeaseCancelled(RuntimeError):
    pass


@dataclass(frozen=True)
class ImageGenerationLease:
    exclusive: bool = False
    owners: int = 0


_registry_lock = threading.RLock()
_entries = {}
_image_workers = {}
_gates = {}


def _key(gpu_uuid):
    validate_selector(gpu_uuid)
    if gpu_uuid in {'auto', 'cpu'}:
        raise ValueError('GPU resource leases require a resolved GPU UUID.')
    return gpu_uuid.lower()


def _gate(key):
    with _registry_lock:
        return _gates.setdefault(key, threading.RLock())


def _check_cancel(cancel):
    if cancel is not None and cancel.is_set():
        raise ResourceLeaseCancelled('GPU resource handoff cancelled.')


@contextmanager
def _hold(gate, cancel):
    _check_cancel(cancel)
    while not gate.acquire(timeout=.1):
        _check_cancel(cancel)
    try:
        _check_cancel(cancel)
        yield
    finally:
        gate.release()


def register(owner, gpu_uuid, park_context):
    """Register a ready vision reader or whole model worker on each owned GPU.

    Startup should hold vision_loading_lease before allocating GPU resources.
    The gate is reentrant so registration can finish within that startup scope.
    A whole-worker callback takes its inference lease after this gate, waits for
    the current turn, and releases all of that worker's GPU allocations.
    """
    key = _key(gpu_uuid)
    if not callable(park_context):
        raise TypeError('Vision parking requires a context-manager factory.')
    with _gate(key):
        with _registry_lock:
            _entries[(id(owner), key)] = (owner, key, park_context)


def unregister(owner):
    """Remove admission metadata only; the runtime owns process cleanup."""
    with _registry_lock:
        for key in [key for key, entry in _entries.items() if entry[0] is owner]:
            _entries.pop(key, None)


def register_image_worker(owner, gpu_uuid, release_idle):
    """Register a ready owned image worker, with a nonblocking idle-release hook.

    The hook must not acquire ImageRuntime's generation lock: a new generation
    can hold that lock while waiting for this module's per-GPU gate.
    """
    key = _key(gpu_uuid)
    if not callable(release_idle):
        raise TypeError('Image worker release requires a callable.')
    with _gate(key):
        with _registry_lock:
            _image_workers[id(owner)] = (owner, key, release_idle)


def unregister_image_worker(owner):
    with _registry_lock:
        _image_workers.pop(id(owner), None)


@contextmanager
def vision_loading_lease(gpu_uuid, cancel=None):
    """Wait for generation; release idle image weights only below 2 GiB free."""
    key = _key(gpu_uuid)
    with _hold(_gate(key), cancel):
        with _registry_lock:
            callbacks = [entry[2] for entry in _image_workers.values() if entry[1] == key]
        if callbacks:
            from .gpu_devices import memory_snapshot
            for release in callbacks:
                _check_cancel(cancel)
                memory = memory_snapshot(gpu_uuid)
                if not memory or type(memory.get('free')) is not int:
                    raise RuntimeError('Vision startup requires a current GPU memory reading.')
                if memory['free'] >= 2 * 1024**3:
                    break
                release()
        _check_cancel(cancel)
        yield


@contextmanager
def image_generation_lease(gpu_uuid, cancel=None, *, should_park):
    """Keep co-resident vision unless a fresh caller preflight needs its VRAM.

    The caller must stop its image worker before leaving an exclusive lease.
    A cancelled or failed context entry resumes any workers already parked.
    """
    key = _key(gpu_uuid)
    with _hold(_gate(key), cancel):
        with _registry_lock:
            callbacks = [entry[2] for entry in _entries.values() if entry[1] == key]
        exclusive = bool(callbacks) and bool(should_park())
        with ExitStack() as stack:
            if exclusive:
                for callback in callbacks:
                    _check_cancel(cancel)
                    stack.enter_context(callback(cancel))
            _check_cancel(cancel)
            yield ImageGenerationLease(exclusive, len(callbacks) if exclusive else 0)
