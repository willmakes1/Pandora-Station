"""Cancellable process runner for offline local LoRA training."""
from __future__ import annotations
import json
import os
from pathlib import Path
import subprocess
import threading
import time

from .config import ROOT, atomic_json
from .offline import offline_environment


class TrainingRuntime:
    def __init__(self):
        self.process = None
        self.job_path = None
        self._lock = threading.Lock()

    def _status(self, event):
        if self.job_path:
            atomic_json(self.job_path / "status.json", event)

    @staticmethod
    def _terminate(proc):
        if proc.poll() is not None:
            return
        try:
            if os.name == "nt":
                # A Windows venv executable can be a launcher above the actual
                # Python ML process. Stop only this Popen-owned process tree.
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
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
        except ProcessLookupError:
            pass

    def probe(self, model_path, device, python, cancel, *, speech_gpu_device='auto'):
        if cancel.is_set():
            return {"ok": False, "cancelled": True}
        if device not in {"cpu", "cuda"}:
            raise ValueError("Choose CPU or CUDA explicitly for training.")
        executable = Path(python).resolve(strict=True)
        base = Path(model_path).resolve(strict=True)
        self.job_path = None
        from .gpu_devices import worker_gpu_environment
        environment = worker_gpu_environment(speech_gpu_device if device == 'cuda' else 'cpu',
                                             role='speech', env=offline_environment())
        proc = subprocess.Popen([str(executable), "-u", "-m", "pandora.training_worker",
                                 "--probe", "--model", str(base), "--device", device],
                                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                text=True, encoding="utf-8", cwd=ROOT, env=environment,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        self.process = proc
        deadline = time.monotonic() + 90
        try:
            while True:
                if cancel.is_set():
                    return {"ok": False, "cancelled": True}
                try:
                    output, errors = proc.communicate(timeout=.2)
                    break
                except subprocess.TimeoutExpired:
                    if time.monotonic() > deadline:
                        raise RuntimeError("Local training preflight timed out; no training was started.")
            for line in reversed(output.splitlines()):
                try:
                    result = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(result, dict):
                    continue
                if result.get("event", result.get("type")) == "probe" and proc.returncode == 0:
                    return result
                if result.get("event", result.get("type")) == "error":
                    raise RuntimeError(result.get("message", "Training preflight failed"))
            raise RuntimeError("Local training runtime is unavailable: " + errors[-1500:])
        finally:
            self._terminate(proc)
            proc.stdout.close()
            proc.stderr.close()
            self.process = None

    def run(self, job_file: Path, python: str, cancel):
        if cancel.is_set():
            return
        job_file = Path(job_file).resolve(strict=True)
        executable = Path(python).resolve(strict=True)
        if not executable.is_file():
            raise ValueError("Choose an existing local training Python executable.")
        from .gpu_devices import worker_gpu_environment
        job = json.loads(job_file.read_text(encoding='utf-8'))
        environment = worker_gpu_environment(job.get('speech_gpu_device', 'auto') if job.get('device') == 'cuda' else 'cpu',
                                             role='speech', env=offline_environment())
        with self._lock:
            if self.process is not None and self.process.poll() is None:
                raise RuntimeError("A local training process is already active.")
            self.job_path = job_file.parent
            with (self.job_path / "training.log").open("a", encoding="utf-8") as log:
                proc = subprocess.Popen(
                    [str(executable), "-u", "-m", "pandora.training_worker", "--job", str(job_file)],
                    stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=log,
                    text=True, encoding="utf-8", cwd=ROOT, env=environment,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                self.process = proc
                finished = threading.Event()
                def watch():
                    while not finished.wait(.05):
                        if cancel.is_set():
                            self._terminate(proc)
                            return
                threading.Thread(target=watch, daemon=True).start()
                completed = None
                try:
                    self._status({"status": "running", "message": "Starting local trainer"})
                    for line in proc.stdout:
                        if cancel.is_set():
                            break
                        try:
                            event = json.loads(line)
                        except json.JSONDecodeError:
                            log.write(line)
                            log.flush()
                            continue
                        if not isinstance(event, dict):
                            continue
                        event["type"] = event.get("event", event.get("type", "phase"))
                        event.setdefault("status", "completed" if event["type"] == "completed" else
                                         "failed" if event["type"] == "error" else "running")
                        if event["type"] == "completed":
                            completed = event
                            continue
                        self._status(event)
                        yield event
                        if event.get("type") == "error":
                            raise RuntimeError(event.get("message", "Local training failed"))
                    if cancel.is_set():
                        self._status({"status": "cancelled", "message": "Stopped by user; no completed voice published"})
                        return
                    code = proc.wait()
                    if cancel.is_set():
                        self._status({"status": "cancelled", "message": "Stopped by user"})
                        return
                    if code != 0 or not completed:
                        raise RuntimeError(f"Training exited without a completed adapter (exit {code}). See {self.job_path / 'training.log'}")
                    self._status(completed)
                    yield completed
                except Exception as exc:
                    self._status({"status": "failed", "message": str(exc)})
                    raise
                finally:
                    finished.set()
                    self._terminate(proc)
                    proc.stdout.close()
                    self.process = None

    def stop(self):
        proc = self.process
        if proc is not None and proc.poll() is None:
            self._terminate(proc)
            self._status({"status": "cancelled", "message": "Training process stopped"})
