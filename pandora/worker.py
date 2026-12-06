"""Persistent isolated offline inference process (one loaded voice at a time)."""
from __future__ import annotations

from .offline import enforce_offline
enforce_offline()

import base64
import contextlib
import json
import os
from pathlib import Path
import queue
import sys
import threading
import time
import traceback
import uuid


def protocol_lines(stream):
    """Poll a Windows pipe without a pending blocking read during DLL loads.

    A blocked stdin read can deadlock native Fortran/BLAS initialization in
    another thread. PeekNamedPipe lets us read only bytes already available.
    Decode complete UTF-8 lines so a multibyte character split across reads works.
    """
    if os.name != "nt":
        yield from stream
        return
    import ctypes
    import msvcrt
    try:
        handle = msvcrt.get_osfhandle(stream.fileno())
    except (OSError, ValueError, AttributeError):
        # In-memory protocol fixtures and embedded hosts have no native pipe.
        yield from stream
        return
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    read = kernel.ReadFile
    read.argtypes = (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong,
                     ctypes.POINTER(ctypes.c_ulong), ctypes.c_void_p)
    read.restype = ctypes.c_int
    peek = kernel.PeekNamedPipe
    peek.argtypes = (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong,
                     ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulong), ctypes.c_void_p)
    peek.restype = ctypes.c_int
    buffer = ctypes.create_string_buffer(65536)
    pending = b""
    while True:
        available = ctypes.c_ulong()
        if not peek(handle, None, 0, None, ctypes.byref(available), None):
            error = ctypes.get_last_error()
            if error == 109:
                break
            raise ctypes.WinError(error)
        if not available.value:
            time.sleep(.01)
            continue
        received = ctypes.c_ulong()
        ok = read(handle, buffer, min(len(buffer), available.value), ctypes.byref(received), None)
        if not ok:
            error = ctypes.get_last_error()
            if error == 109:  # ERROR_BROKEN_PIPE: parent closed its end.
                break
            raise ctypes.WinError(error)
        if not received.value:
            break
        pending += buffer.raw[:received.value]
        while b"\n" in pending:
            line, pending = pending.split(b"\n", 1)
            if len(line) > 32 * 1024 * 1024:
                raise ValueError("Speech request exceeds the protocol size bound.")
            yield line.decode("utf-8") + "\n"
        if len(pending) > 32 * 1024 * 1024:
            raise ValueError("Speech request exceeds the protocol size bound.")
    if pending:
        yield pending.decode("utf-8")


def configure_threads(settings: dict) -> dict:
    """Cap tiny inference operations before model imports, within this worker only."""
    count = settings.get("tts_threads")
    if count is not None and (isinstance(count, bool) or not isinstance(count, int) or not 1 <= count <= 64):
        raise ValueError("tts_threads must be an integer from 1 to 64.")
    if count is None:
        if str(settings.get("device", "cpu")).startswith("cuda"):
            count = 4
        else:
            # On this machine CPU synthesis measured faster with its native24
            # threads than4. Preserve the CPU default instead of guessing lower.
            import torch
            count = min(64, torch.get_num_threads())
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = str(count)
    import torch
    if torch.get_num_threads() != count:
        torch.set_num_threads(count)
    # Inter-op settings become immutable after parallel work starts. A persistent
    # worker requests this only once, before constructing its first Torch model.
    if not getattr(configure_threads, "_interop_configured", False):
        torch.set_num_interop_threads(1)
        configure_threads._interop_configured = True
    return {"torch_threads": torch.get_num_threads(),
            "torch_interop_threads": torch.get_num_interop_threads()}


def main():
    # Opt-in diagnostics for a native import/load stall; inactive in normal runs.
    debug_seconds = os.environ.get("PANDORA_DEBUG_STACK_SECONDS")
    if debug_seconds:
        seconds = float(debug_seconds)
        if not 1 <= seconds <= 3600:
            raise ValueError("PANDORA_DEBUG_STACK_SECONDS must be between 1 and 3600.")
        import faulthandler
        faulthandler.dump_traceback_later(seconds, repeat=True, file=sys.stderr)
    protocol = sys.stdout
    input_stream = sys.stdin
    # On Windows, importing Torch's NumPy dependency while another thread is
    # blocked in stdin can deadlock native DLL initialization. Initialize NumPy
    # first, before creating that reader; no model weights or devices are loaded.
    with contextlib.redirect_stdout(sys.stderr):
        import numpy as np
    requests = queue.Queue()
    cancellations = {}
    cancellation_lock = threading.Lock()

    def emit(event, request_id=None):
        if request_id is not None:
            event = event | {"request_id": request_id}
        protocol.write(json.dumps(event) + "\n")
        protocol.flush()

    def read_input():
        """Read cancel controls while the main thread owns all model operations."""
        try:
            for line in protocol_lines(input_stream):
                try:
                    request = json.loads(line)
                    if not isinstance(request, dict):
                        raise ValueError("Speech request must be a JSON object.")
                    public_id = request.get("request_id")
                    if public_id is not None and (not isinstance(public_id, str) or not 1 <= len(public_id) <= 128):
                        raise ValueError("Invalid speech request ID.")
                    if request.get("action") == "cancel":
                        with cancellation_lock:
                            event = cancellations.get(public_id)
                            if event is not None:
                                event.set()
                        continue
                    identifier = public_id or ("legacy-" + uuid.uuid4().hex)
                    cancel = threading.Event()
                    with cancellation_lock:
                        if identifier in cancellations:
                            raise ValueError("Duplicate active speech request ID.")
                        cancellations[identifier] = cancel
                    requests.put((request, identifier, public_id, cancel, None))
                except Exception as exc:
                    requests.put((None, None, None, None, str(exc)))
        finally:
            requests.put(None)

    threading.Thread(target=read_input, daemon=True, name="Pandora worker input").start()

    engine = None
    identity = None
    transcriber = None
    asr_identity = None
    # A CPU speaker subprocess owns its own dependencies and resident models.
    # atexit covers normal shutdown; SpeechRuntime kills the owned process tree
    # on forced cancellation, including this child.
    from .diarization_runtime import DiarizationRuntime
    import atexit
    speaker_runtime = DiarizationRuntime()
    atexit.register(speaker_runtime.stop)
    while True:
        item = requests.get()
        if item is None:
            break
        request, identifier, public_id, cancel, input_error = item
        if input_error:
            emit({"type": "error", "message": input_error})
            continue
        failed = False
        try:
            if cancel.is_set():
                continue
            with contextlib.redirect_stdout(sys.stderr):
                if request.get("action") in {"asr", "prepare_asr"}:
                    from .audio import Transcriber
                    from .diarization import validate_options, align_words
                    import numpy as np
                    import soundfile as sf
                    speaker_backend, speaker_threads = validate_options(
                        request.get("diarization_backend", "off"), request.get("diarization_threads", 4))
                    if speaker_backend == "off":
                        speaker_runtime.stop()
                    asr_key = (str(Path(request["model_path"]).expanduser().resolve()), request.get("cpu_threads", 12),
                               request.get("device", "cpu"), request.get("cuda_library_path", ""))
                    asr_reused = asr_identity == asr_key
                    if asr_identity != asr_key:
                        transcriber = None
                        asr_identity = None
                        transcriber = Transcriber(asr_key[0], asr_key[2], cpu_threads=asr_key[1], cuda_library_path=asr_key[3])
                        asr_identity = asr_key
                    if request.get("action") == "prepare_asr":
                        ready = {"type": "ready", "model_id": "asr", "device": asr_key[2],
                                 "gpu_uuid": os.environ.get('CUDA_VISIBLE_DEVICES', ''),
                                 "resident_model_reused": asr_reused}
                        if speaker_backend != "off":
                            prepared = speaker_runtime.call(speaker_backend, speaker_threads, cancel=cancel)
                            if prepared:
                                ready["diarization"] = prepared["diarization"]
                        if not cancel.is_set():
                            emit(ready, public_id)
                    elif not cancel.is_set():
                        if "pcm" in request:
                            audio = np.frombuffer(base64.b64decode(request["pcm"], validate=True), dtype="<f4")
                            sample_rate = request.get("sample_rate")
                        else:
                            audio, sample_rate = sf.read(request["audio_path"], dtype="float32")
                        if (sample_rate != 16000 or audio.ndim != 1 or not np.isfinite(audio).all()
                                or not 0 < len(audio) <= 16000 * 30):
                            raise ValueError("ASR input must be finite mono 16 kHz audio, at most 30 seconds.")
                        if speaker_backend == "off":
                            text = transcriber.transcribe(audio, language=request.get("language") or None)
                            event = {"type": "transcript", "text": text}
                        else:
                            # ASR and CPU diarization overlap; neither reloads per
                            # utterance. No voice GPU allocation is requested.
                            from concurrent.futures import ThreadPoolExecutor
                            started = time.perf_counter()
                            pcm = base64.b64encode(np.asarray(audio, dtype="<f4").tobytes()).decode("ascii")
                            with ThreadPoolExecutor(max_workers=1, thread_name_prefix="Speaker inference") as pool:
                                speaker_job = pool.submit(speaker_runtime.call, speaker_backend, speaker_threads,
                                                          pcm=pcm, cancel=cancel)
                                timed = transcriber.transcribe_timed(audio, language=request.get("language") or None)
                                asr_seconds = time.perf_counter() - started
                                speaker_error = None
                                try:
                                    speakers = speaker_job.result()
                                except Exception as exc:
                                    speakers = None
                                    speaker_error = str(exc)
                            if cancel.is_set():
                                continue
                            if speakers is None:
                                # A speaker outage must not discard valid ASR or
                                # invent a speaker identity. Surface the reason.
                                emit({"type": "transcript", "text": timed["text"],
                                      "diarization": {"backend": speaker_backend, "available": False,
                                          "reason": speaker_error or "Speaker inference ended without a result.",
                                          "asr_seconds": asr_seconds}}, public_id)
                                continue
                            event = {"type": "transcript", "text": timed["text"],
                                     "recording_id": "asr-" + uuid.uuid4().hex,
                                     "diarization": speakers["diarization"] | {"seconds": speakers["seconds"],
                                         "asr_seconds": asr_seconds, "combined_seconds": time.perf_counter() - started,
                                         "resident_model_reused": speakers["reused"]}}
                            aligned = align_words(timed["words"], speakers["turns"], duration=len(audio) / 16000)
                            if aligned:
                                event["segments"] = aligned
                            if speakers.get("speaker_embeddings"):
                                event["speaker_embeddings"] = speakers["speaker_embeddings"]
                        if not cancel.is_set():
                            emit(event, public_id)
                else:
                    settings = request["settings"]
                    thread_info = {}
                    if request["model_id"] in ("voxcpm2", "cosyvoice3", "qwen3_tts", "kokoro"):
                        thread_info = configure_threads(settings)
                    import numpy as np
                    from .tts import create_engine
                    started = time.perf_counter()
                    key = (request["model_id"], request["model_path"], settings.get("device"),
                           settings.get("cosyvoice_repo"), settings.get("zonos_endpoint"),
                           settings.get("voxcpm_context_tokens"), settings.get("voxcpm_adapter_path"),
                           settings.get("voxcpm_adapter_sha256"), settings.get("voxcpm_fold_vae", False),
                           settings.get("voxcpm_merge_lora", False), settings.get("voxcpm_trim_kv", False),
                           settings.get("voxcpm_efficient_attention", False),
                           settings.get("voxcpm_compact_memory", False), settings.get("voxcpm_cuda_graph", False))
                    if identity != key:
                        engine = None
                        identity = None
                        import gc
                        gc.collect()
                        engine = create_engine(request["model_id"], request["model_path"], settings)
                        identity = key
                    if cancel.is_set():
                        continue
                    if request.get("action") == "prepare":
                        prepare = getattr(engine, "prepare", None)
                        details = prepare(settings, cancel) if callable(prepare) else {"warmup_performed": False}
                        if not cancel.is_set():
                            emit({"type": "ready", "model_id": request["model_id"],
                                  "elapsed_seconds": time.perf_counter() - started,
                                  "device": settings.get('device', 'cpu'),
                                  "gpu_uuid": os.environ.get('CUDA_VISIBLE_DEVICES', ''),
                                  **thread_info, **details}, public_id)
                    else:
                        iterator = engine.stream(request["text"], settings, cancel)
                        try:
                            while not cancel.is_set():
                                try:
                                    chunk = next(iterator)
                                except StopIteration:
                                    break
                                if cancel.is_set():
                                    break
                                pcm = np.asarray(chunk.samples, dtype="<f4").reshape(-1)
                                if not np.isfinite(pcm).all():
                                    raise ValueError("Voice backend returned non-finite audio.")
                                emit({"type": "audio", "sample_rate": chunk.sample_rate,
                                      "pcm": base64.b64encode(pcm.tobytes()).decode("ascii")}, public_id)
                        finally:
                            close = getattr(iterator, "close", None)
                            if close:
                                close()
        except Exception as exc:
            failed = True
            traceback.print_exc(file=sys.stderr)
            if not cancel.is_set():
                emit({"type": "error", "message": str(exc)}, public_id)
        finally:
            # UUID protocol always terminates a request, including failures, so
            # the parent can drain it before sending the next one. Legacy callers
            # retain their original success-only done behavior.
            if public_id is not None:
                emit({"type": "done", "cancelled": cancel.is_set(), "failed": failed}, public_id)
            elif not failed:
                emit({"type": "done"})
            with cancellation_lock:
                cancellations.pop(identifier, None)


if __name__ == "__main__":
    main()
