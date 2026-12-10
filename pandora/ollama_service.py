"""Explicitly start a private-to-loopback Ollama service when none is running."""
import os
from pathlib import Path
import subprocess
import time

from .conversation import OllamaClient, LocalServiceError
from .owned_process import OwnedProcessJob
from .platform_runtime import ollama_executable


class OllamaService:
    def __init__(self):
        self.job = None
        self.process = None

    def start(self, endpoint, cancel):
        probe = OllamaClient(endpoint, timeout=1)
        if probe.base_url != "http://127.0.0.1:11434":
            raise LocalServiceError("Start Ollama manages the default loopback endpoint on port 11434.")
        try:
            probe._json("/api/version")
            return
        except LocalServiceError:
            pass
        self.close()
        exe = ollama_executable()
        if exe is None:
            raise LocalServiceError("Ollama was not found. Install Ollama, or configure an already-running local server.")
        env = dict(os.environ, OLLAMA_HOST="127.0.0.1:11434", OLLAMA_NO_CLOUD="1", OLLAMA_LOAD_TIMEOUT="48h")
        self.process = subprocess.Popen([str(exe), "serve"], env=env, stdin=subprocess.DEVNULL,
                                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                                        start_new_session=os.name != 'nt')
        try:
            self.job = OwnedProcessJob(self.process)
            deadline = time.monotonic() + 30
            while not cancel.is_set() and time.monotonic() < deadline:
                try:
                    probe._json("/api/version")
                    return
                except LocalServiceError:
                    if self.process.poll() is not None:
                        break
                    cancel.wait(.2)
            if not cancel.is_set():
                raise LocalServiceError("Ollama did not open its local port. Check the Ollama server log.")
        except BaseException:
            self.close()
            raise
        self.close()

    def close(self):
        if self.job:
            self.job.close()
        if self.process and self.process.poll() is None:
            self.process.kill()
            self.process.wait(timeout=8)
        self.process = self.job = None
