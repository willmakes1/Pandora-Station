"""Explicit-start local microphone segmentation for hands-free conversation.

The bundled faster-whisper Silero ONNX session runs on CPU, one thread. Callbacks
run on the capture worker and must return promptly (queue work onto the controller).
No microphone, model or network resource is opened by construction. Playback
correlation is a conservative exact-waveform rejection aid, not acoustic echo
cancellation; headphones remain the dependable way to avoid speaker pickup.
"""
from __future__ import annotations

from collections import deque
import math
import queue
import threading
import time

import numpy as np

SAMPLE_RATE = 16000
FRAME_SAMPLES = 512


class _StreamingVad:
    """Streaming form of the installed faster-whisper Silero v6 interface."""
    def __init__(self):
        from faster_whisper.vad import get_vad_model
        # The package supplies a local ONNX asset; this API has no download path.
        self.session = get_vad_model().session
        self.reset()

    def reset(self):
        self.h = np.zeros((1, 1, 128), dtype=np.float32)
        self.c = np.zeros((1, 1, 128), dtype=np.float32)
        self.context = np.zeros((1, 64), dtype=np.float32)

    def __call__(self, frame):
        frame = np.asarray(frame, dtype=np.float32)
        if frame.shape != (FRAME_SAMPLES,):
            raise ValueError("Streaming VAD requires exactly 512 mono samples.")
        model_input = np.concatenate((self.context, frame.reshape(1, -1)), axis=1)
        probability, self.h, self.c = self.session.run(None, {"input": model_input, "h": self.h, "c": self.c})
        self.context = frame[-64:].reshape(1, 64).copy()
        result = float(np.asarray(probability).reshape(-1)[-1])
        if not math.isfinite(result):
            raise RuntimeError("Local speech detection returned an invalid probability.")
        return result


class _Segmenter:
    """Deterministic frame segmentation; no device or model dependencies."""
    def __init__(self, silence_ms=600, on_speech_start=None, on_utterance=None, on_limit=None):
        if type(silence_ms) is not int or not 300 <= silence_ms <= 2000:
            raise ValueError("Hands-free silence must be an integer from 300 to 2000 ms.")
        self.silence_frames = math.ceil(silence_ms * SAMPLE_RATE / 1000 / FRAME_SAMPLES)
        self.min_voice_frames = 5  # 160 ms before one onset/interrupt notification.
        self.max_samples = 20 * SAMPLE_RATE
        self.on_speech_start = on_speech_start or (lambda _identifier: None)
        self.on_utterance = on_utterance or (lambda _identifier, _audio: None)
        self.on_limit = on_limit or (lambda _message: None)
        self.counter = 0
        self.reset()

    def reset(self):
        # Keep IDs monotonic across overruns and explicit stop/start cycles.
        self.pre = deque(maxlen=6)  # 192 ms preceding the first speech frame.
        self.frames = []
        self.voice_frames = 0
        self.silent_frames = 0
        self.identifier = None
        self.waiting_for_pause = False

    def feed(self, frame, probability):
        frame = np.asarray(frame, dtype=np.float32).copy()
        if frame.shape != (FRAME_SAMPLES,) or not np.isfinite(frame).all():
            raise ValueError("Microphone frames must contain 512 finite mono samples.")
        if self.waiting_for_pause:
            # Do not split one long utterance into replies that cancel one
            # another. Discard it explicitly and rearm only after a full pause.
            self.pre.append(frame)
            self.silent_frames = self.silent_frames + 1 if probability < .35 else 0
            if self.silent_frames >= self.silence_frames:
                recent = list(self.pre)
                self.reset()
                self.pre.extend(recent)
            return
        if not self.frames:
            if probability < .55:
                self.pre.append(frame)
                return
            self.frames = list(self.pre) + [frame]
            self.voice_frames = 1
            self.silent_frames = 0
        else:
            self.frames.append(frame)
            if probability >= .35:
                self.voice_frames += 1
                self.silent_frames = 0
            else:
                self.silent_frames += 1
                if self.identifier is None:
                    # Brief noise must not interrupt the agent or become a turn.
                    recent = self.frames[-6:]
                    self.reset()
                    self.pre.extend(recent)
                    return
        if self.identifier is None and self.voice_frames >= self.min_voice_frames:
            self.counter += 1
            self.identifier = self.counter
            self.on_speech_start(self.identifier)
        if self.identifier is None:
            return
        reached_limit = len(self.frames) * FRAME_SAMPLES >= self.max_samples
        reached_pause = self.silent_frames >= self.silence_frames
        if reached_pause:
            # Keep a short tail, not the full endpoint wait, in the ASR utterance.
            end = len(self.frames) - max(0, self.silent_frames - 3)
            audio = np.concatenate(self.frames[:end])[:self.max_samples].astype(np.float32, copy=False)
            identifier = self.identifier
            recent = self.frames[-6:]
            self.reset()
            self.pre.extend(recent)
            self.on_utterance(identifier, audio)
        elif reached_limit:
            self.frames.clear()
            self.pre.clear()
            self.identifier = None
            self.voice_frames = 0
            self.waiting_for_pause = True
            self.on_limit("Turn exceeded 20 seconds and was discarded. Pause, then repeat a shorter turn.")


class _PlaybackRejection:
    """Reject almost-identical recent playback; never claim general echo removal."""
    def __init__(self):
        self.lock = threading.Lock()
        self.audio = np.empty(0, dtype=np.float32)
        self.updated = 0.0

    def clear(self):
        with self.lock:
            self.audio = np.empty(0, dtype=np.float32)
            self.updated = 0.0

    def feed(self, samples, rate):
        if type(rate) not in (int, float) or not math.isfinite(rate) or rate <= 0:
            return
        audio = np.asarray(samples, dtype=np.float32)
        if audio.ndim == 2:
            audio = audio.mean(axis=1)
        if audio.ndim != 1 or not len(audio) or not np.isfinite(audio).all():
            return
        # Keep at most two seconds even if the caller supplies a complete phrase.
        audio = audio[-int(rate * 2):]
        if rate != SAMPLE_RATE:
            count = max(1, round(len(audio) * SAMPLE_RATE / rate))
            audio = np.interp(np.arange(count) * rate / SAMPLE_RATE, np.arange(len(audio)), audio).astype(np.float32)
        with self.lock:
            now = time.monotonic()
            if now - self.updated > 1.0:
                self.audio = np.empty(0, dtype=np.float32)
            self.audio = np.concatenate((self.audio, audio))[-2 * SAMPLE_RATE:]
            self.updated = now

    def matches(self, frame):
        with self.lock:
            if time.monotonic() - self.updated > 1.0:
                return False
            reference = self.audio[-SAMPLE_RATE:].copy()
        # 4 kHz comparison keeps callback-worker cost bounded. Check all four
        # phases so an input/output block boundary need not align exactly.
        sample = np.asarray(frame, dtype=np.float64)[::4].copy()
        sample -= sample.mean()
        energy = float(np.dot(sample, sample))
        if energy < 1e-7:
            return False
        size = len(sample)
        for phase in range(4):
            ref = reference[phase::4].astype(np.float64)
            if len(ref) < size:
                continue
            sums = np.concatenate(([0.0], np.cumsum(ref)))
            squares = np.concatenate(([0.0], np.cumsum(ref * ref)))
            window_sum = sums[size:] - sums[:-size]
            window_energy = squares[size:] - squares[:-size] - window_sum * window_sum / size
            denominator = np.sqrt(np.maximum(window_energy * energy, 1e-20))
            correlation = np.abs(np.correlate(ref, sample, mode="valid")) / denominator
            if np.any((window_energy > 1e-7) & (correlation >= .985)):
                return True
        return False


class LiveCapture:
    """Explicitly start/stop a microphone and emit finite 16 kHz speech turns."""
    def __init__(self, silence_ms=600, on_speech_start=None, on_utterance=None,
                 on_status=None, on_error=None):
        self.on_status = on_status or (lambda _text: None)
        self.on_error = on_error or (lambda _text: None)
        self.segmenter = _Segmenter(silence_ms, on_speech_start, on_utterance, self._status)
        self._echo = _PlaybackRejection()
        self._lock = threading.Lock()
        self._stream_lock = threading.Lock()
        self._thread = None
        self._stream = None
        self._closing = None
        self._stop = threading.Event()
        self._stop.set()

    @property
    def active(self):
        return bool(self._thread and self._thread.is_alive() and not self._stop.is_set())

    @property
    def running(self):
        return self.active

    def _status(self, text):
        try:
            self.on_status(text)
        except Exception:
            pass

    def _error(self, text):
        try:
            self.on_error(text)
        except Exception:
            pass

    def start(self):
        with self._lock:
            if self._thread and self._thread.is_alive():
                if not self._stop.is_set():
                    return
                raise RuntimeError("The previous microphone session is still closing.")
            if self._closing and self._closing.is_alive():
                raise RuntimeError("The microphone device is still closing.")
            stop = threading.Event()
            self._stop = stop
            self.segmenter.reset()
            self._echo.clear()
            frames = queue.Queue(maxsize=64)
            overflow = threading.Event()
            self._thread = threading.Thread(target=self._run, args=(stop, frames, overflow),
                                            daemon=True, name="Pandora microphone")
            self._thread.start()

    def _close_stream(self, stream):
        def close():
            try:
                with self._stream_lock:
                    try:
                        stream.abort()
                    finally:
                        stream.close()
            except Exception as exc:
                self._error("Microphone shutdown: " + str(exc))
        worker = threading.Thread(target=close, daemon=True, name="Pandora microphone close")
        with self._lock:
            self._closing = worker
            worker.start()
        return worker

    def _run(self, stop, frames, overflow):
        stream = None
        try:
            self._status("Preparing local speech detection · microphone not yet open")
            vad = _StreamingVad()
            if stop.is_set():
                return
            import sounddevice as sd
            sequence = 0

            def capture(data, _count, _timing, status):
                nonlocal sequence
                if stop.is_set():
                    return
                sequence += 1
                try:
                    frames.put_nowait((sequence, np.asarray(data[:, 0], dtype=np.float32).copy(), bool(status)))
                except queue.Full:
                    overflow.set()

            stream = sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32",
                                    blocksize=FRAME_SAMPLES, callback=capture, latency="low")
            # PortAudio start and close must not overlap. Keep device calls
            # separate from the state lock so stop retains its bounded wait.
            with self._stream_lock:
                with self._lock:
                    self._stream = stream
                if stop.is_set():
                    return
                stream.start()
            self._status("Listening · pause to send; speak to interrupt. Headphones recommended.")
            pending = np.empty(0, dtype=np.float32)
            previous = None
            while not stop.is_set():
                if overflow.is_set():
                    while True:
                        try:
                            frames.get_nowait()
                        except queue.Empty:
                            break
                    overflow.clear()
                    self.segmenter.reset()
                    vad.reset()
                    pending = np.empty(0, dtype=np.float32)
                    previous = None
                    self._status("Audio overrun · incomplete turn discarded; listening again")
                try:
                    number, audio, gap = frames.get(timeout=.05)
                except queue.Empty:
                    continue
                if stop.is_set():
                    break
                if gap or (previous is not None and number != previous + 1):
                    self.segmenter.reset()
                    vad.reset()
                    pending = np.empty(0, dtype=np.float32)
                    self._status("Microphone input gap · incomplete turn discarded; listening again")
                previous = number
                if audio.ndim != 1 or not np.isfinite(audio).all():
                    raise ValueError("Microphone returned invalid audio.")
                pending = np.concatenate((pending, audio))
                while len(pending) >= FRAME_SAMPLES and not stop.is_set() and not overflow.is_set():
                    frame, pending = pending[:FRAME_SAMPLES], pending[FRAME_SAMPLES:]
                    is_playback = self._echo.matches(frame)
                    # Do not condition recurrent state or ASR on rejected playback.
                    clean = np.zeros(FRAME_SAMPLES, dtype=np.float32) if is_playback else frame
                    probability = vad(clean)
                    if stop.is_set() or overflow.is_set():
                        break
                    self.segmenter.feed(clean, 0.0 if is_playback else probability)
        except Exception as exc:
            if not stop.is_set():
                self._error("Hands-free microphone stopped: " + str(exc))
        finally:
            stop.set()
            self.segmenter.reset()
            with self._lock:
                owned = self._stream is stream and stream is not None
                if owned:
                    self._stream = None
            if owned:
                self._close_stream(stream).join(timeout=1)
            self._status("Microphone off")

    def feed_output(self, samples, rate):
        """Supply actually submitted output blocks, not future whole utterances."""
        if self.active:
            self._echo.feed(samples, rate)

    def stop(self):
        self._stop.set()
        with self._lock:
            stream, self._stream = self._stream, None
            thread = self._thread
        deadline = time.monotonic() + 2.0
        closing = self._close_stream(stream) if stream is not None else self._closing
        if closing and closing is not threading.current_thread():
            closing.join(timeout=max(0.0, deadline - time.monotonic()))
        if thread and thread is not threading.current_thread():
            thread.join(timeout=max(0.0, deadline - time.monotonic()))
        self._echo.clear()
        if (thread and thread.is_alive()) or (closing and closing.is_alive()):
            self._error("Microphone shutdown is still finishing; a new session will wait for it.")
        else:
            self._status("Microphone off")
