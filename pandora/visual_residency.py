"""Load the small controller before peers fit against available GPU memory.

This is a per-session startup plan, not a per-token scheduler. The native loaders
remain responsible for fitting actual weights, KV and scratch on the chosen
device. No context reduction, device substitution or automatic restart is added.
"""
from copy import copy
import sys
import threading


def text_only_reasoner(client):
    """An external observer makes the main worker's native reader unnecessary."""
    from .cached_llama import CachedLlamaClient
    if not isinstance(client, CachedLlamaClient) or not client.supports_images:
        return client
    result = copy(client)
    result.native_vision_enabled = False
    result.supports_images = False
    return result


class ControllerResidency:
    def __init__(self, controller, observer):
        self.controller, self.observer = controller, observer
        self._lock = threading.Lock()
        self._ready = False

    def __call__(self, cancel):
        if self._ready:
            return not cancel.is_set()
        with self._lock:
            if cancel.is_set():
                return False
            if self._ready:
                return True
            from .cached_llama import CachedLlamaClient
            from .gpu_devices import resolve_gpu
            from .strata_vision import vision_reserve_mib
            client, observer = self.controller.client, self.observer
            # Reserve the selected native projector's startup/scratch budget
            # before fitting the controller. Other observers (including Gemma)
            # then fit their GPU/CPU layers against its actual resident memory.
            if (sys.platform != 'darwin' and getattr(client, 'gpu', False)
                    and isinstance(observer, CachedLlamaClient) and observer.gpu
                    and observer.supports_images and observer.native_vision_enabled):
                primary = resolve_gpu(client.gpu_device, role='reasoning')
                reader_selector = observer.vision_gpu_device
                if reader_selector != 'cpu':
                    reader = resolve_gpu(reader_selector, role='speech')
                    if primary and reader and primary['uuid'].lower() == reader['uuid'].lower():
                        client.gpu_reserve_mib = max(client.gpu_reserve_mib,
                            vision_reserve_mib(observer.vision_max_tokens))
            if not client.ensure_loaded(cancel):
                return False
            self._ready = True
            return True


def coordinate_controller(controller, observer):
    """Attach only to owned local workers; fakes/external services remain unchanged."""
    client = getattr(controller, 'client', None)
    if callable(getattr(client, 'ensure_loaded', None)):
        controller.prepare_residency = ControllerResidency(controller, observer)
