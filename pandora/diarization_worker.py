"""Offline, CPU-only speaker process. No file paths or executable actions accepted."""
from __future__ import annotations
from .offline import enforce_offline
enforce_offline()
import base64
import contextlib
import json
import queue
import sys
import threading
import time
import traceback
from .worker import protocol_lines
from .diarization import validate_options


def main():
    protocol = sys.stdout
    with contextlib.redirect_stdout(sys.stderr):
        import numpy as np
    jobs, cancellations = queue.Queue(), {}
    lock = threading.Lock()

    def emit(event, request_id):
        protocol.write(json.dumps(event | {"request_id": request_id}) + "\n")
        protocol.flush()

    def read():
        try:
            for line in protocol_lines(sys.stdin):
                request = json.loads(line)
                identifier = request.get("request_id")
                if not isinstance(identifier, str) or not 1 <= len(identifier) <= 128:
                    raise ValueError("Invalid speaker request ID.")
                with lock:
                    if request.get("action") == "cancel":
                        if identifier in cancellations:
                            cancellations[identifier].set()
                        continue
                    if identifier in cancellations:
                        raise ValueError("Duplicate speaker request ID.")
                    cancel = cancellations[identifier] = threading.Event()
                jobs.put((request, identifier, cancel))
        except Exception:
            traceback.print_exc(file=sys.stderr)
        finally:
            jobs.put(None)

    threading.Thread(target=read, name="Speaker input", daemon=True).start()
    model, identity, details = None, None, None
    while True:
        job = jobs.get()
        if job is None:
            break
        request, identifier, cancel = job
        failed = False
        try:
            if cancel.is_set():
                continue
            if request.get("action") not in {"prepare", "diarize"}:
                raise ValueError("Unsupported speaker action.")
            backend, threads = validate_options(request.get("backend"), request.get("threads"))
            started = time.perf_counter()
            with contextlib.redirect_stdout(sys.stderr):
                from .diarization_models import load_backend
                key = (backend, threads)
                reused = model is not None and identity == key
                if not reused:
                    model, identity = None, None
                    model, details = load_backend(backend, threads)
                    identity = key
                if request["action"] == "prepare":
                    event = {"type": "ready", "diarization": details, "reused": reused}
                else:
                    raw = request.get("pcm", "")
                    if not isinstance(raw, str) or len(raw) > 2_560_000:
                        raise ValueError("Speaker PCM exceeds 30 seconds.")
                    audio = np.frombuffer(base64.b64decode(raw, validate=True), dtype="<f4")
                    if (request.get("sample_rate") != 16000 or not 0 < len(audio) <= 480000
                            or not np.isfinite(audio).all()):
                        raise ValueError("Speaker audio must be finite mono 16 kHz PCM, at most 30 seconds.")
                    event = {"type": "speakers", "turns": model.process(audio, cancel), "diarization": details, "reused": reused}
                    embeddings = getattr(model, "cluster_embeddings", [])
                    if embeddings:
                        event["speaker_embeddings"] = embeddings
            if not cancel.is_set():
                event["seconds"] = time.perf_counter() - started
                emit(event, identifier)
        except Exception as exc:
            failed = True
            traceback.print_exc(file=sys.stderr)
            if not cancel.is_set():
                emit({"type": "error", "message": str(exc)}, identifier)
        finally:
            emit({"type": "done", "cancelled": cancel.is_set(), "failed": failed}, identifier)
            with lock:
                cancellations.pop(identifier, None)


if __name__ == "__main__":
    main()
