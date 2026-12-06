"""Lazy local audio I/O. Constructing these objects does not open a microphone."""
from __future__ import annotations

import os
import math
from pathlib import Path
import threading
import queue
import time
from collections import deque


class Recorder:
    def __init__(self, sample_rate: int = 16000, max_seconds: float = 30):
        self.sample_rate = sample_rate
        self.max_frames = int(sample_rate * max_seconds)
        self._stream = None
        self._chunks = []
        self._frames = 0
        self._lock = threading.Lock()

    @property
    def recording(self):
        return bool(self._stream is not None and self._stream.active)

    def start(self):
        import sounddevice as sd
        if self._stream is not None:
            raise RuntimeError("A recording is already open; stop it first.")
        with self._lock:
            self._chunks = []
            self._frames = 0

        def capture(data, frames, time_info, status):
            with self._lock:
                remaining = self.max_frames - self._frames
                if remaining > 0:
                    copied = data[:remaining, 0].copy()
                    self._chunks.append(copied)
                    self._frames += len(copied)
                done = self._frames >= self.max_frames
            if done:
                raise sd.CallbackStop

        stream = sd.InputStream(samplerate=self.sample_rate, channels=1,
                                dtype="float32", callback=capture)
        self._stream = stream
        try:
            stream.start()
        except Exception:
            self._stream = None
            stream.close()
            raise

    def stop(self):
        import numpy as np
        stream, self._stream = self._stream, None
        if stream is not None:
            stream.stop()
            stream.close()
        with self._lock:
            result = np.concatenate(self._chunks) if self._chunks else np.empty(0, dtype=np.float32)
            self._chunks = []
        return result


class Player:
    """Call write on a worker thread; stop may be called from the GUI thread."""
    def __init__(self):
        self._stream = None
        self._rate = None
        self._lock = threading.Lock()
        self._stopped = threading.Event()
        self.underflows = 0
        self.on_output = None

    def reset(self):
        """Enable playback for a new turn after stop. Call before starting its worker."""
        with self._lock:
            self._stopped.clear()
            self.underflows = 0

    def write(self, samples, sample_rate: int, *, on_started=None):
        import numpy as np
        import sounddevice as sd
        if self._stopped.is_set():
            return
        data = np.asarray(samples, dtype=np.float32).reshape(-1, 1)
        if not len(data):
            return
        if not np.isfinite(data).all() or sample_rate <= 0:
            raise ValueError("Audio must be finite mono samples with a positive sample rate.")
        with self._lock:
            if self._stopped.is_set():
                return
            if self._stream is None or self._rate != sample_rate:
                if self._stream is not None:
                    self._stream.stop()
                    self._stream.close()
                self._stream = sd.OutputStream(samplerate=sample_rate, channels=1,
                                               dtype="float32", latency=.1)
                self._rate = sample_rate
                try:
                    self._stream.start()
                except Exception:
                    self._stream.close()
                    self._stream = None
                    self._rate = None
                    raise
            stream = self._stream
        # Write bounded blocks so cancellation is checked frequently.
        block = max(1, sample_rate // 20)
        try:
            for start in range(0, len(data), block):
                # Pa_CloseStream must never free a native handle while
                # Pa_WriteStream is using it. Lock only one 50 ms block, not
                # the entire utterance; stop sets its flag before waiting.
                with self._lock:
                    if self._stopped.is_set() or stream is not self._stream:
                        break
                    if stream.write(data[start:start + block]):
                        self.underflows += 1
                if self.on_output is not None:
                    self.on_output(data[start:start + block, 0], sample_rate)
                if on_started is not None:
                    on_started()
                    on_started = None
        except Exception:
            if not self._stopped.is_set():
                try:
                    self.stop()
                except Exception:
                    pass
                raise

    def stop(self):
        self._stopped.set()
        with self._lock:
            stream, self._stream = self._stream, None
            self._rate = None
            if stream is not None:
                try:
                    stream.abort()
                finally:
                    stream.close()

    def close(self):
        self.stop()


class AdaptiveChunkBuffer:
    """Release early only after a stable, faster-than-playback production sample.

    The first chunk includes prompt/kernel startup, so throughput is measured
    between subsequent arrivals. A slow or unproven producer keeps its complete
    phrase buffered. This admission check cannot guarantee future GPU timing.
    """
    def __init__(self, minimum_seconds=.64, rtf_limit=.85, clock=time.perf_counter,
                 *, playback_backlog=None, expected_audio_seconds=None):
        if isinstance(minimum_seconds, bool) or not isinstance(minimum_seconds, (int, float)) or \
                not math.isfinite(minimum_seconds) or not .16 <= minimum_seconds <= 5:
            raise ValueError("Streaming prebuffer must be between 0.16 and 5 seconds.")
        if isinstance(rtf_limit, bool) or not isinstance(rtf_limit, (int, float)) or \
                not math.isfinite(rtf_limit) or not .1 <= rtf_limit < 1:
            raise ValueError("Streaming RTF threshold must be at least 0.1 and below 1.")
        self.minimum_seconds, self.rtf_limit, self.clock = minimum_seconds, rtf_limit, clock
        self.pending = []
        self.audio_seconds = 0.0
        self.rate = None
        self.previous_arrival = None
        self.intervals = deque(maxlen=3)
        self.rtf_estimate = None
        self.admission_rtf = None
        self.streaming = False
        self.released_prebuffer_seconds = None
        self.playback_backlog = playback_backlog
        self.expected_audio_seconds = expected_audio_seconds
        self.admission_reason = None
        self.observed_previous_lead = 0.
        self.admission_details = None

    def push(self, samples, rate):
        import numpy as np
        data = np.asarray(samples, dtype="float32").copy()
        if not len(data):
            return []
        if data.ndim != 1 or not np.isfinite(data).all() or rate <= 0:
            raise ValueError("Streaming audio must be finite mono PCM with a positive rate.")
        if self.rate is not None and self.rate != rate:
            raise RuntimeError("Streaming audio changed sample rate during generation.")
        self.rate = rate
        arrival = self.clock()
        duration = len(data) / rate
        if self.previous_arrival is not None:
            elapsed = max(0.0, arrival - self.previous_arrival)
            self.intervals.append((elapsed, duration))
            self.rtf_estimate = sum(x[0] for x in self.intervals) / sum(x[1] for x in self.intervals)
        self.previous_arrival = arrival
        self.audio_seconds += duration
        if self.streaming:
            return [(data, rate)]
        self.pending.append(data)
        stable = (len(self.intervals) == 3 and self.rtf_estimate <= self.rtf_limit
                  and all(elapsed <= length for elapsed, length in self.intervals))
        # A later phrase can use real PCM still queued from its predecessor.
        # This is a finite-horizon estimate, not a claim that an RTF>1 producer
        # can sustain indefinite streaming. Require a substantial existing lead
        # and cover the estimated remaining production deficit plus jitter.
        lead = max(0., float(self.playback_backlog())) if self.playback_backlog else 0.
        self.observed_previous_lead = max(self.observed_previous_lead, lead)
        expected = self.expected_audio_seconds
        conservative_rtf = (max(self.rtf_estimate*1.15, max(elapsed/length for elapsed, length in self.intervals))
                            if self.intervals else float("inf"))
        supported = (len(self.intervals) == 3 and conservative_rtf <= 2.5
                     and self.observed_previous_lead >= 1.6 and isinstance(expected, (int, float))
                     and math.isfinite(expected) and expected > 0
                     and lead + self.audio_seconds >= .25 + max(0., conservative_rtf-1.)
                     * max(0., expected-self.audio_seconds))
        if self.audio_seconds >= self.minimum_seconds and (stable or supported):
            self.streaming = True
            self.admission_reason = "throughput" if stable else "queued_audio_lead"
            self.admission_details = dict(queued_seconds=lead, held_seconds=self.audio_seconds,
                expected_seconds=expected, conservative_rtf=conservative_rtf)
            self.admission_rtf = self.rtf_estimate
            self.released_prebuffer_seconds = self.audio_seconds
            return self.finish()
        return []

    def finish(self):
        import numpy as np
        if not self.pending:
            return []
        data = np.concatenate(self.pending)
        self.pending.clear()
        return [(data, self.rate)]


class QueuedPlayback:
    """Play prepared phrases independently, so synthesis can run ahead.

    The queue is bounded by eight short utterances. A blocking device write
    never holds the model's streaming generator or its subprocess pipe open.
    """
    _PHRASE_END = object()

    def __init__(self, player, cancel, on_first_play=None, *, prebuffer_seconds=0):
        if isinstance(prebuffer_seconds, bool) or not isinstance(prebuffer_seconds, (int, float)) or \
                not math.isfinite(prebuffer_seconds) or not 0 <= prebuffer_seconds <= 5:
            raise ValueError("Playback prebuffer must be between zero and five seconds.")
        self.player, self.cancel = player, cancel
        self.on_first_play = on_first_play
        self.prebuffer_seconds = prebuffer_seconds
        self.queue = queue.Queue(maxsize=8)
        self.failed = threading.Event()
        self.closed = threading.Event()
        self.error = None
        self.played_seconds = 0.0
        self.queue_starvation_events = 0
        self.queue_wait_seconds = 0.0
        self.rebuffer_events = 0
        self.rebuffer_seconds = 0.0
        # Unlike phrase-local queue starvation, these include waits between
        # complete phrases. They measure gaps between software write calls;
        # the device may still have queued audio, so they are not underruns.
        self.submission_gap_events = 0
        self.submission_gap_seconds = 0.0
        self.maximum_submission_gap_seconds = 0.0
        self.first = True
        self._submitted_seconds = 0.
        self._write_started = None
        self._write_duration = 0.
        self._progress_lock = threading.Lock()
        self.rebuffer_target_seconds = self.prebuffer_seconds
        self.thread = threading.Thread(target=self._play, daemon=True, name="Pandora playback")
        self.thread.start()

    def _play(self):
        pending = deque()
        buffered_seconds = 0.0
        needs_buffer = bool(self.prebuffer_seconds)
        phrase_open = boundary = ending = False
        rebuffer_started = None
        previous_write_finished = None
        try:
            while not self.cancel.is_set() and not self.closed.is_set():
                if not pending or needs_buffer:
                    waiting = time.perf_counter()
                    while not self.cancel.is_set() and not self.closed.is_set():
                        try:
                            item = self.queue.get(timeout=.05)
                            break
                        except queue.Empty:
                            pass
                    else:
                        return
                    waited = time.perf_counter() - waiting
                    # This measures an empty software queue, not a physical
                    # device underrun (the device may retain its own buffer).
                    if phrase_open and not needs_buffer and waited >= .05:
                        self.queue_starvation_events += 1
                        self.queue_wait_seconds += waited
                        if self.prebuffer_seconds:
                            needs_buffer = True
                            self.rebuffer_events += 1
                            rebuffer_started = waiting
                    if item is None:
                        ending, needs_buffer = True, False
                    elif item is self._PHRASE_END:
                        boundary, needs_buffer = True, False
                    else:
                        samples, rate = item
                        pending.append(item)
                        buffered_seconds += len(samples) / rate
                    target = self.rebuffer_target_seconds if rebuffer_started is not None else self.prebuffer_seconds
                    if needs_buffer and buffered_seconds + 1e-9 < target:
                        continue
                    needs_buffer = False
                    if rebuffer_started is not None:
                        self.rebuffer_seconds += time.perf_counter() - rebuffer_started
                        rebuffer_started = None
                if not pending:
                    if ending:
                        return
                    if boundary:
                        phrase_open, boundary = False, False
                        needs_buffer = bool(self.prebuffer_seconds)
                    continue
                samples, rate = pending.popleft()
                buffered_seconds -= len(samples) / rate
                if self.cancel.is_set() or self.closed.is_set():
                    return
                now = time.perf_counter()
                if previous_write_finished is not None:
                    gap = max(0., now-previous_write_finished)
                    if gap >= .05:
                        self.submission_gap_events += 1
                        self.submission_gap_seconds += gap
                        self.maximum_submission_gap_seconds = max(self.maximum_submission_gap_seconds, gap)
                def started():
                    if self.first:
                        self.first = False
                        if self.on_first_play:
                            self.on_first_play()
                with self._progress_lock:
                    self._write_started = time.perf_counter()
                    self._write_duration = len(samples) / rate
                self.player.write(samples, rate, on_started=started if self.first else None)
                previous_write_finished = time.perf_counter()
                with self._progress_lock:
                    self.played_seconds += len(samples) / rate
                    self._write_started = None
                    self._write_duration = 0.
                phrase_open = True
                if not pending:
                    if ending:
                        return
                    if boundary:
                        phrase_open, boundary = False, False
                        needs_buffer = bool(self.prebuffer_seconds)
        except Exception as exc:
            self.error = exc
            self.failed.set()
            try:
                self.player.stop()
            except Exception:
                pass

    def write(self, samples, rate):
        import numpy as np
        if not len(samples):
            return
        data = np.asarray(samples, dtype="float32").copy()
        self._put((data, rate))
        with self._progress_lock:
            self._submitted_seconds += len(data) / rate

    def remaining_seconds(self):
        """Conservative software PCM lead, including progress within a write."""
        with self._progress_lock:
            progress = (min(self._write_duration, max(0., time.perf_counter()-self._write_started))
                        if self._write_started is not None else 0.)
            return max(0., self._submitted_seconds-self.played_seconds-progress)

    def allow_slow_stream(self):
        # If a finite-horizon estimate is wrong, collect meaningful audio before
        # resuming; a phrase-end marker still releases a shorter final tail.
        self.rebuffer_target_seconds = max(self.prebuffer_seconds, 2.)

    def _put(self, item):
        while not self.cancel.is_set() and not self.closed.is_set():
            if self.failed.is_set():
                raise RuntimeError("Audio playback failed: " + str(self.error)) from self.error
            try:
                self.queue.put(item, timeout=.05)
                return
            except queue.Full:
                pass

    def end_phrase(self):
        """Permit a short final tail to drain instead of waiting for more PCM."""
        self._put(self._PHRASE_END)

    def finish(self):
        """Drain a successful turn; cancellation discards any queued phrases."""
        if self.cancel.is_set() or self.failed.is_set():
            self.abort()
        while self.thread.is_alive() and not self.cancel.is_set() and not self.failed.is_set():
            try:
                self.queue.put(None, timeout=.05)
                break
            except queue.Full:
                pass
        while self.thread.is_alive():
            if self.cancel.is_set() or self.failed.is_set():
                self.abort()
                break
            self.thread.join(timeout=.05)
        if self.error and not self.cancel.is_set():
            raise RuntimeError("Audio playback failed: " + str(self.error)) from self.error

    def abort(self):
        self.closed.set()
        self.player.stop()
        self.thread.join(timeout=2)
        while True:
            try:
                self.queue.get_nowait()
            except queue.Empty:
                break


class Transcriber:
    def __init__(self, model_path, device: str = "cpu", cpu_threads: int = 12, cuda_library_path=""):
        path = Path(model_path).expanduser().resolve()
        if not path.is_dir() or not (path / "model.bin").is_file() or not (path / "config.json").is_file():
            raise ValueError("ASR requires a complete local faster-whisper model directory.")
        if device not in {"cpu", "cuda", "auto"}:
            raise ValueError("ASR device must be cpu, cuda, or auto.")
        if type(cpu_threads) is not int or not 1 <= cpu_threads <= 64:
            raise ValueError("ASR CPU threads must be an integer from 1 to 64.")
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        self.cuda_libraries = ()
        if device == "cuda" and os.name == "nt":
            if not cuda_library_path:
                raise ValueError("Select an installed CUDA 12 library directory for GPU ASR, or choose CPU.")
            from .cuda_runtime import load_cuda12
            self.cuda_libraries = load_cuda12(cuda_library_path)
        from faster_whisper import WhisperModel
        self.model = WhisperModel(str(path), device=device,
                                  compute_type="int8" if device == "cpu" else "int8_float16",
                                  local_files_only=True, cpu_threads=cpu_threads)

    def transcribe(self, audio, language=None) -> str:
        return self._transcribe(audio, language, timed=False)["text"]

    def transcribe_timed(self, audio, language=None):
        """Word timestamps for speaker alignment; ordinary ASR keeps its fast path."""
        return self._transcribe(audio, language, timed=True)

    def _transcribe(self, audio, language, *, timed):
        import numpy as np
        samples = np.asarray(audio, dtype=np.float32)
        if samples.ndim != 1 or not np.isfinite(samples).all():
            raise ValueError("ASR input must be finite mono 16 kHz samples.")
        if not len(samples):
            return {"text": "", "words": []}
        if language is not None and (not isinstance(language, str) or not language.isalpha()
                                     or not 2 <= len(language) <= 3):
            raise ValueError("ASR language must be a two/three-letter code or automatic detection.")
        options = {"word_timestamps": True} if timed else {}
        segments, _ = self.model.transcribe(samples, beam_size=1, vad_filter=False,
                                             condition_on_previous_text=False, language=language, **options)
        text, words = [], []
        duration = len(samples) / 16000
        for segment in segments:
            text.append(segment.text.strip())
            if not timed:
                continue
            segment_words = getattr(segment, "words", None) or []
            for word in segment_words:
                start, end = max(0., float(word.start)), min(duration, float(word.end))
                if end > start and str(word.word).strip():
                    words.append({"start": start, "end": end, "text": str(word.word)})
            # A segment without usable word alignment must retain its text.
            # It is assigned as one interval, without fabricated word timings.
            if not segment_words and segment.text.strip():
                start, end = max(0., float(segment.start)), min(duration, float(segment.end))
                if end > start:
                    words.append({"start": start, "end": end, "text": segment.text})
        return {"text": " ".join(text).strip(), "words": words}
