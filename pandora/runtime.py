"""Subprocess protocol keeps downloads out of inference and UI responsive."""
from __future__ import annotations

import base64
import json
import os
import subprocess
import sys
import threading
import uuid
from pathlib import Path

from .config import ROOT, DATA
from .offline import offline_environment


class SpeechRuntime:
    def __init__(self):
        self.enabled = True
        self.process = None
        self.python = ""
        self._worker_device = None
        self._requested_environment = None
        self.log = None
        self.lock = threading.Lock()
        self._write_lock = threading.Lock()
        self.cancel_grace_seconds = 3.0
        # Operator Sleep retains loaded workers while an opaque native step
        # drains. Ordinary cancellation keeps its bounded hard fallback.
        self.preserve_on_cancel = False

    def _send(self, proc, value):
        with self._write_lock:
            proc.stdin.write(json.dumps(value) + "\n")
            proc.stdin.flush()

    @staticmethod
    def _terminate(proc):
        if proc.poll() is None:
            try:
                if os.name == "nt":
                    # Windows venv python.exe may be a launcher with a live
                    # child. Kill only this owned tree, not just its launcher.
                    try:
                        taskkill = str(Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32/taskkill.exe")
                        subprocess.run([taskkill, "/PID", str(proc.pid), "/T", "/F"],
                                       stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                       stderr=subprocess.DEVNULL, timeout=3, check=False,
                                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                    except (OSError, subprocess.TimeoutExpired):
                        pass
                    if proc.poll() is not None:
                        return
                proc.terminate()
                proc.wait(timeout=.5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=1)
            except OSError:
                pass

    def _discard(self, proc):
        if self.process is proc:
            self.process = None
            if self.log:
                self.log.close()
                self.log = None
        for pipe in (proc.stdin, proc.stdout):
            if pipe and not pipe.closed:
                pipe.close()

    def _start(self, python: str):
        if not self.enabled:
            raise RuntimeError("ASR and TTS are disabled. Enable Speech models to use them.")
        executable = python or sys.executable
        environment = self._requested_environment or offline_environment()
        device_identity = (environment.get('CUDA_VISIBLE_DEVICES'), environment.get('CUDA_DEVICE_ORDER'))
        if (self.process and self.process.poll() is None and self.python == executable
                and self._worker_device == device_identity):
            return
        self.stop()
        if not Path(executable).is_file():
            raise RuntimeError("The configured speech Python executable does not exist.")
        DATA.mkdir(parents=True, exist_ok=True)
        self.log = (DATA / "speech.log").open("a", encoding="utf-8")
        self.process = subprocess.Popen([executable, "-u", "-m", "pandora.worker"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log,
            text=True, encoding="utf-8", cwd=ROOT, env=environment,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        self.python = executable
        self._worker_device = device_identity
        if not self.enabled:
            self.stop()
            raise RuntimeError("ASR and TTS were disabled while the worker was starting.")

    def _configure_request_device(self, request):
        """Resolve a physical GPU before importing CUDA in this owned child.

        CUDA ordinal zero inside a masked worker is its selected physical GPU,
        independent of Windows adapter enumeration. The parent environment and
        caller settings remain unchanged. A new assignment restarts only this
        worker on its next request; same-device requests retain loaded models.
        """
        from .gpu_devices import worker_gpu_environment, gpu_inventory, GPUSelectionError
        settings = request.get('settings') or {}
        asr = request.get('action') in {'asr', 'prepare_asr'}
        device = str(request.get('device', 'cpu') if asr else settings.get('device', 'cpu'))
        selector = request.get('speech_gpu_device', settings.get('speech_gpu_device', 'auto'))
        auto_cpu_fallback = asr and device == 'auto' and selector == 'auto'
        if device == 'cpu':
            selector = 'cpu'
        elif device == 'auto':
            # ASR auto is resolved explicitly rather than allowing a native
            # library to choose the reasoning GPU implicitly.
            device = 'cuda' if selector != 'cpu' else 'cpu'
        elif not (device == 'cuda' or device.startswith('cuda:') and device[5:].isdigit()):
            raise ValueError('Speech device must be cpu, cuda, cuda:N, or ASR auto.')
        if selector == 'auto' and device.startswith('cuda:'):
            index = int(device[5:])
            row = next((row for row in gpu_inventory() if row['index'] == index), None)
            if row is None:
                raise GPUSelectionError('The requested speech GPU index is unavailable.')
            selector = row['uuid']
        try:
            self._requested_environment = worker_gpu_environment(selector, role='speech', env=offline_environment())
        except GPUSelectionError:
            if not auto_cpu_fallback:
                raise
            self._requested_environment = worker_gpu_environment('cpu', role='speech', env=offline_environment())
        visible = self._requested_environment.get('CUDA_VISIBLE_DEVICES', '')
        gpu = visible not in {'', '-1'}
        normalized = dict(request)
        if asr:
            normalized['device'] = 'cuda' if gpu else 'cpu'
        else:
            normalized['settings'] = dict(settings, device='cuda:0' if gpu else 'cpu')
        return normalized

    def request(self, request: dict, python: str = "", cancel=None):
        with self.lock:
            if not self.enabled:
                raise RuntimeError("ASR and TTS are disabled. Enable Speech models to use them.")
            if cancel is not None and cancel.is_set():
                return
            request = self._configure_request_device(request)
            self._start(python)
            proc = self.process
            request_id = uuid.uuid4().hex
            complete = threading.Event()
            abandoned = threading.Event()
            cancel_sent = threading.Event()
            terminal = False
            pending_error = None
            def cancelled():
                return abandoned.is_set() or cancel_sent.is_set() or (cancel is not None and cancel.is_set())
            def watch_cancel():
                while not complete.wait(0.05):
                    if cancelled():
                        preserve = bool(self.preserve_on_cancel)
                        cancel_sent.set()
                        try:
                            self._send(proc, {"action": "cancel", "request_id": request_id})
                        except (OSError, ValueError):
                            if not preserve:
                                self._terminate(proc)
                            return
                        if preserve:
                            # Capture once: waking cannot turn this already
                            # draining request into a destructive cancellation.
                            # Explicit stop() can still terminate without lock.
                            return
                        if not complete.wait(self.cancel_grace_seconds) and not complete.is_set():
                            # Loading/opaque ASR may not observe a soft cancel.
                            self._terminate(proc)
                        return
            def read_event():
                line = proc.stdout.readline(32 * 1024 * 1024 + 1)
                if not line:
                    return None
                if len(line) > 32 * 1024 * 1024:
                    raise RuntimeError("Speech worker sent an oversized protocol record.")
                event = json.loads(line)
                if not isinstance(event, dict) or not event.get("request_id"):
                    raise RuntimeError("Speech worker protocol is outdated or invalid; restart the worker.")
                return event
            # Enqueue the request before a watcher can send its cancellation.
            try:
                self._send(proc, request | {"request_id": request_id})
            except (OSError, ValueError) as exc:
                self._terminate(proc)
                self._discard(proc)
                raise RuntimeError("Cannot send a request to the local speech worker.") from exc
            watcher = threading.Thread(target=watch_cancel, daemon=True)
            watcher.start()
            try:
                while True:
                    event = read_event()
                    if event is None:
                        if cancelled():
                            return
                        raise RuntimeError("Speech worker stopped. See user_data/speech.log for dependency or memory errors.")
                    if event["request_id"] != request_id:
                        continue  # Never surface stale audio or a stale done marker.
                    if event["type"] == "done":
                        terminal = True
                        break
                    if event["type"] == "error":
                        pending_error = event.get("message", "Speech worker failed")
                    elif not cancelled():
                        yield event
                if pending_error and not cancelled():
                    raise RuntimeError(pending_error)
            finally:
                if not terminal and proc.poll() is None:
                    # Generator.close() and consumer errors must also cancel and
                    # drain the old request before the next caller gets this lock.
                    abandoned.set()
                    try:
                        while True:
                            event = read_event()
                            if event is None:
                                break
                            if event["request_id"] == request_id and event.get("type") == "done":
                                terminal = True
                                break
                    except (OSError, ValueError, RuntimeError):
                        self._terminate(proc)
                complete.set()
                # An old cancellation watcher must finish before a new UUID can
                # enter this worker; it never observes self.process from a new job.
                watcher.join()
                if proc.poll() is not None:
                    self._discard(proc)

    def stream(self, model_id, path, text, settings, cancel):
        import numpy as np
        events = self.request({"model_id": model_id, "model_path": str(path),
                               "text": text, "settings": settings},
                              settings.get("tts_python", ""), cancel)
        try:
            for event in events:
                if event["type"] == "audio":
                    yield np.frombuffer(base64.b64decode(event["pcm"]), dtype="<f4"), int(event["sample_rate"])
        finally:
            close = getattr(events, "close", None)
            if close:
                close()

    def prepare(self, model_id, path, settings, cancel=None):
        """Load/warm the persistent voice worker without returning playable audio."""
        ready = None
        events = self.request({"action": "prepare", "model_id": model_id,
                               "model_path": str(path), "settings": settings},
                              settings.get("tts_python", ""), cancel)
        try:
            for event in events:
                if event["type"] == "ready":
                    ready = event
                elif event["type"] == "audio":
                    raise RuntimeError("Speech preparation unexpectedly emitted playable audio.")
        finally:
            close = getattr(events, "close", None)
            if close:
                close()
        if cancel is not None and cancel.is_set():
            return None
        if ready is None:
            raise RuntimeError("Speech preparation finished without a matching ready event.")
        return ready

    def stop(self):
        proc, self.process = self.process, None
        if proc is not None:
            self._terminate(proc)
            self._discard(proc)
        if self.log:
            self.log.close()
            self.log = None
