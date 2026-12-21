"""Pandora-owned, authenticated vision leases around an unchanged Strata server.

Only the separate picture reader is parked. Text inference and its engine/cache
are untouched. A visual request waits before Strata's inference FIFO and obeys
its existing disconnect/cancellation event. The renderer releases its lease only
after freeing its own GPU allocations; resume restores the resident reader.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import importlib
import json
from pathlib import Path
import re
import sys
import threading
import time


PREFIX = '/v1/pandora/vision'
_LEASE_ID = re.compile(r'[0-9a-f]{32}')


class VisionBusy(RuntimeError):
    pass


class VisionLease:
    def __init__(self, vision, gpu_uuid):
        self.vision, self.gpu_uuid = vision, gpu_uuid
        self.condition = threading.Condition()
        self.readers = 0
        self.lease_id = self.pending_id = None
        self.parking = False
        self.last_error = None

    def status(self):
        with self.condition:
            alive = bool(self.vision.alive())
            cpu = bool(getattr(self.vision, 'on_cpu', False) or getattr(self.vision, 'cpu_only', False))
            return {'alive': alive, 'parked': not alive, 'lease_held': self.lease_id is not None,
                    'parking': self.parking, 'requested_gpu_uuid': self.gpu_uuid,
                    'actual_device': ('cpu' if cpu else self.gpu_uuid) if alive else None,
                    'fallback_note': getattr(self.vision, 'cpu_note', None),
                    'last_error': self.last_error}

    @staticmethod
    def _check_id(lease_id):
        if not isinstance(lease_id, str) or not _LEASE_ID.fullmatch(lease_id):
            raise ValueError('lease_id must be 32 lowercase hexadecimal characters.')

    def park(self, lease_id, wait_seconds=5):
        self._check_id(lease_id)
        if type(wait_seconds) not in (int, float) or not 0 <= wait_seconds <= 30:
            raise ValueError('wait_seconds must be between zero and 30.')
        deadline = time.monotonic() + wait_seconds
        with self.condition:
            if self.lease_id == lease_id:
                while self.parking:
                    left = deadline - time.monotonic()
                    if left <= 0:
                        raise VisionBusy('The picture reader is still parking.')
                    self.condition.wait(min(.1, left))
                return self.status() | {'lease_id': lease_id}
            if self.lease_id is not None or self.pending_id is not None:
                raise VisionBusy('The picture reader has another render lease.')
            self.pending_id = lease_id
            try:
                while self.readers:
                    if self.pending_id != lease_id:
                        raise VisionBusy('The picture-reader lease was cancelled.')
                    left = deadline - time.monotonic()
                    if left <= 0:
                        raise VisionBusy('An image is still being encoded; retry this lease.')
                    self.condition.wait(min(.1, left))
                if self.pending_id != lease_id:
                    raise VisionBusy('The picture-reader lease was cancelled.')
                self.lease_id, self.parking = lease_id, True
            finally:
                if self.pending_id == lease_id:
                    self.pending_id = None
                self.condition.notify_all()
        try:
            self.vision.unload()
            if self.vision.alive():
                raise RuntimeError('The picture reader did not release its process.')
        except BaseException:
            with self.condition:
                self.lease_id = None
            raise
        finally:
            with self.condition:
                self.parking = False
                self.condition.notify_all()
        return self.status() | {'lease_id': lease_id}

    def resume(self, lease_id, reload=True):
        self._check_id(lease_id)
        if type(reload) is not bool:
            raise ValueError('reload must be a boolean.')
        with self.condition:
            # Cancellation can arrive after park began but before its HTTP
            # acknowledgement. Wait for our own unload rather than returning a
            # misleading ownership failure that could evict the whole engine.
            deadline = time.monotonic() + 30
            while self.parking and self.lease_id == lease_id:
                left = deadline - time.monotonic()
                if left <= 0:
                    raise VisionBusy('The picture reader is still parking; retry release.')
                self.condition.wait(min(.1, left))
            if self.parking:
                raise VisionBusy('Another picture-reader lifecycle operation is running.')
            if self.lease_id not in (None, lease_id):
                raise VisionBusy('This lease does not own the parked reader.')
            if self.pending_id not in (None, lease_id):
                raise VisionBusy('Another picture-reader lease is pending.')
            if self.pending_id == lease_id:
                self.pending_id = None
                self.condition.notify_all()
                return self.status()
            self.parking = True
            self.lease_id = lease_id
        try:
            if reload and not self.vision.alive():
                self._restart()
            self.last_error = None
        except Exception as exc:
            self.last_error = 'The vision reader could not reload: ' + str(exc)
            raise RuntimeError(self.last_error) from exc
        finally:
            with self.condition:
                self.lease_id, self.parking = None, False
                self.condition.notify_all()
        return self.status()

    @contextmanager
    def reading(self, cancel, cancelled):
        with self.condition:
            while self.lease_id is not None or self.pending_id is not None:
                if cancel is not None and cancel.is_set():
                    raise cancelled()
                self.condition.wait(.1)
            if cancel is not None and cancel.is_set():
                raise cancelled()
            self.readers += 1
        try:
            yield
        finally:
            with self.condition:
                self.readers -= 1
                self.condition.notify_all()

    def ensure_started(self):
        # Called inside the original image preparation FIFO. A lease cannot
        # start while that preparation holds a reading() ticket.
        with self.condition:
            if self.lease_id is not None:
                raise VisionBusy('The picture GPU is reserved for image generation.')
        if not self.vision.alive():
            self._restart()

    def _restart(self):
        # Retry the originally selected GPU after an earlier CPU fallback.
        if getattr(self.vision, 'on_cpu', False) and getattr(self.vision, 'gpu_spawn', None):
            self.vision.spawn = self.vision.gpu_spawn
            self.vision.fallback = self.vision.cpu_spawn
            self.vision.on_cpu, self.vision.cpu_note = False, None
        self.vision.restart()


def install(upstream, *, vision_gpu_uuid, reasoning_gpu_uuid, allow_shared=False):
    """The shared-card path requires a verified fixed VRAM reservation."""
    if not vision_gpu_uuid or (vision_gpu_uuid == reasoning_gpu_uuid and not allow_shared):
        raise ValueError('A vision lease requires an explicitly separate GPU.')
    original_prepare = upstream.Service.prepare
    original_down = upstream.Service._vision_down
    original_up = upstream.Service._vision_up
    original_handler = upstream.make_handler
    creation_lock = threading.Lock()

    def manager(service):
        if service.vision is None:
            raise ValueError('No separate picture reader is configured.')
        with creation_lock:
            if not hasattr(service, '_pandora_vision_lease'):
                service._pandora_vision_lease = VisionLease(service.vision, vision_gpu_uuid)
            return service._pandora_vision_lease

    def prepare(service, messages, tools, kwargs, max_new=None, force=None, req=None, cancel=None):
        if not upstream.images_of(messages) or service.vision is None:
            return original_prepare(service, messages, tools, kwargs, max_new, force, req, cancel)
        with manager(service).reading(cancel, upstream.ClientGone):
            return original_prepare(service, messages, tools, kwargs, max_new, force, req, cancel)

    def down(service):
        # A parked separate reader never means that the reasoning engine needs
        # a reload. New pictures explicitly start it inside their own turn.
        return False if service.vision is not None else original_down(service)

    def up(service):
        if service.vision is None:
            return original_up(service)
        manager(service).ensure_started()

    def make_handler(service):
        base = original_handler(service)

        class Handler(base):
            def _vision_authorized(self):
                return self._authorized() and not self._foreign_page() and self._own_page('the picture reader can be parked')

            def do_GET(self):
                if self.path.split('?')[0].rstrip('/') != PREFIX + '/status':
                    return super().do_GET()
                if self._vision_authorized():
                    self._json(200, manager(service).status())

            def _post(self):
                path = self.path.split('?')[0].rstrip('/')
                if path not in (PREFIX + '/park', PREFIX + '/resume'):
                    return super()._post()
                if not self._vision_authorized():
                    return
                try:
                    if self._chunked() or not 0 <= int(self.headers.get('Content-Length', '0')) <= 4096:
                        raise ValueError('Vision control requires a bounded non-chunked JSON body.')
                    if self.headers.get('Content-Type', '').split(';')[0].strip().lower() != 'application/json':
                        raise ValueError('Vision control requires application/json.')
                    body = json.loads(self._body() or b'{}')
                    keys = {'lease_id', 'wait_seconds'} if path.endswith('/park') else {'lease_id', 'reload'}
                    if not isinstance(body, dict) or set(body) - keys or 'lease_id' not in body:
                        raise ValueError('Invalid picture-reader lease fields.')
                    lease = manager(service)
                    result = (lease.park(body['lease_id'], body.get('wait_seconds', 5))
                              if path.endswith('/park') else lease.resume(body['lease_id'], body.get('reload', True)))
                    self._json(200, result)
                except VisionBusy as exc:
                    self._json(409, {'error': {'message': str(exc), 'code': 'vision_busy'}})
                except (TypeError, ValueError) as exc:
                    self._json(400, {'error': {'message': str(exc), 'code': 'invalid_vision_lease'}})
                except RuntimeError as exc:
                    self._json(503, {'error': {'message': str(exc), 'code': 'vision_lifecycle'}})

        return Handler

    upstream.Service.prepare, upstream.Service._vision_down = prepare, down
    upstream.Service._vision_up, upstream.make_handler = up, make_handler


def main(argv=None):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--source-server', required=True)
    own, args = parser.parse_known_args(argv)
    if args[:1] == ['--']:
        args = args[1:]
    # Verify the complete pinned runtime/source before importing executable
    # upstream code. No arbitrary --source-server import is permitted.
    project = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(project))
    from pandora.strata_runtime import runtime_files, VERSION
    executable = runtime_files()
    expected = executable.parent.parent / ('source-' + VERSION) / 'terminal/serve/server.py'
    source = Path(own.source_server).resolve(strict=True)
    if source != expected.resolve(strict=True):
        raise ValueError('The vision wrapper requires the verified pinned Strata source.')
    if '--config' not in args or args.count('--config') != 1:
        raise ValueError('One explicit local Strata config is required.')
    config = json.loads(Path(args[args.index('--config') + 1]).read_text(encoding='utf-8'))
    reader = config.get('vision') or {}
    vision_uuid = (reader.get('env') or {}).get('CUDA_VISIBLE_DEVICES')
    reasoning_devices = ((config.get('env') or {}).get('CUDA_VISIBLE_DEVICES') or '').split(',')
    reasoning_uuid = reasoning_devices[0]
    from pandora.gpu_devices import validate_selector
    if reader.get('gpu'):
        validate_selector(vision_uuid)
        validate_selector(reasoning_uuid)
        for device in reasoning_devices[1:]:
            validate_selector(device)
        if vision_uuid in {'auto', 'cpu'} or reasoning_uuid in {'auto', 'cpu'}:
            raise ValueError('The vision wrapper requires explicit GPU UUIDs.')
    sys.path.insert(0, str(source.parent.parent))
    upstream = importlib.import_module('serve.server')
    if Path(upstream.__file__).resolve() != source:
        raise ValueError('An unexpected Strata server module was imported.')
    if reader.get('gpu'):
        plan = config.get('pandora_gpu_plan') or {}
        shared = vision_uuid == reasoning_uuid
        if shared:
            engine_args = config.get('args') or []
            reserve = int(engine_args[engine_args.index('--vram-reserve-mib') + 1])
            from pandora.strata_vision import vision_reserve_mib
            required = 1024 + vision_reserve_mib(reader['max_tokens'])
            if not plan.get('shared_vision') or reserve < required or reader.get('elastic') is not False:
                raise ValueError(f'Shared Strata vision requires a fixed GPU reservation of at least {required} MiB.')
        install(upstream, vision_gpu_uuid=vision_uuid, reasoning_gpu_uuid=reasoning_uuid, allow_shared=shared)
    return upstream.main(args)


if __name__ == '__main__':
    raise SystemExit(main())
