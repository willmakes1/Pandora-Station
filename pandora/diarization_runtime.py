"""Persistent, fixed-interpreter speaker worker using the speech UUID protocol."""
from __future__ import annotations
import os
import subprocess
import threading
from pathlib import Path
from .config import ROOT, DATA
from .diarization import backend_status, runtime_python, validate_options, DiarizationUnavailable
from .offline import offline_environment
from .runtime import SpeechRuntime


class DiarizationRuntime(SpeechRuntime):
    def __init__(self):
        super().__init__()
        self.cancel_grace_seconds = 3

    def _start(self, python):
        allowed = {runtime_python(name) for name in ("sherpa", "diart", "whisperx")}
        if python not in allowed:
            raise ValueError("Speaker interpreter must be a dedicated installed runtime.")
        if self.process and self.process.poll() is None and self.python == python:
            return
        self.stop()
        if not Path(python).is_file():
            raise DiarizationUnavailable("The selected isolated speaker runtime is missing.")
        env = offline_environment()
        env.update(PYANNOTE_METRICS_ENABLED="0", CUDA_VISIBLE_DEVICES="", PYTHONNOUSERSITE="1")
        DATA.mkdir(parents=True, exist_ok=True)
        self.log = (DATA / "diarization.log").open("a", encoding="utf-8")
        self.process = subprocess.Popen([python, "-u", "-m", "pandora.diarization_worker"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, text=True, encoding="utf-8",
            cwd=ROOT, env=env, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        self.python = python

    def call(self, backend, threads, *, pcm=None, cancel=None, timeout_seconds=45):
        validate_options(backend, threads)
        status = backend_status(backend)
        if backend == "off" or not status["available"]:
            raise DiarizationUnavailable(status["reason"])
        request = {"action": "prepare" if pcm is None else "diarize", "backend": backend, "threads": threads}
        if pcm is not None:
            request.update(pcm=pcm, sample_rate=16000)
        if not 0 < timeout_seconds <= 120:
            raise ValueError("Speaker timeout must be between 0 and 120 seconds.")
        expired = threading.Event()
        class Cancellation:
            def is_set(self):
                return expired.is_set() or (cancel is not None and cancel.is_set())
        timer = threading.Timer(timeout_seconds, expired.set)
        timer.daemon = True
        timer.start()
        result = None
        try:
            for event in self.request(request, runtime_python(backend), Cancellation()):
                if event["type"] in {"ready", "speakers"}:
                    result = event
        finally:
            timer.cancel()
        if expired.is_set() and not (cancel is not None and cancel.is_set()):
            raise TimeoutError("Speaker detection timed out; transcription remains available.")
        return result
