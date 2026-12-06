"""Auditable local voice references; ASR alone cannot certify speaker identity."""
from __future__ import annotations

import hashlib
from fractions import Fraction
from functools import wraps
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
import uuid
from urllib.parse import urlparse, urlencode, parse_qs

from .config import DATA, atomic_json, read_json

MIN_SECONDS = 8.0
MAX_TOTAL_SECONDS = 200.0
TARGET_CLIPS = 20


def _serialized(method):
    @wraps(method)
    def call(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)
    return call


def youtube_search_url(portrayal: str) -> str:
    return "https://www.youtube.com/results?" + urlencode({
        "search_query": f"{portrayal.strip() or 'voice'} dialogue samples"})


def validate_youtube_url(url: str) -> str:
    parsed = urlparse(url.strip())
    if (parsed.scheme != "https" or parsed.hostname not in
            {"youtube.com", "www.youtube.com", "m.youtube.com", "youtu.be"}
            or parsed.username or parsed.password or parsed.port):
        raise ValueError("Use a public https://www.youtube.com/watch?v=… or https://youtu.be/… link.")
    if parsed.hostname != "youtu.be" and parsed.path != "/watch":
        raise ValueError("Use an individual YouTube video link, not a channel or playlist.")
    video_id = parsed.path.strip("/") if parsed.hostname == "youtu.be" else parse_qs(parsed.query).get("v", [""])[0]
    if not video_id or any(char not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for char in video_id):
        raise ValueError("The YouTube link must identify one video.")
    return url.strip()


def _ffmpeg_executable() -> str:
    executable = shutil.which("ffmpeg")
    if not executable:
        try:
            import imageio_ffmpeg
            executable = imageio_ffmpeg.get_ffmpeg_exe()
        except (ImportError, RuntimeError) as exc:
            raise RuntimeError("Install imageio-ffmpeg or FFmpeg to import YouTube excerpts.") from exc
    if not Path(executable).is_file():
        raise RuntimeError("The configured local FFmpeg executable does not exist.")
    return str(Path(executable).resolve())


def _node_executable() -> str | None:
    executable = shutil.which("node")
    if executable:
        return executable
    # Codex's locally bundled runtime is useful when the desktop launcher's PATH
    # differs from this shell. This never installs or fetches a JS runtime.
    candidate = Path.home() / ".cache/codex-runtimes/codex-primary-runtime/dependencies/node/bin" / ("node.exe" if os.name == "nt" else "node")
    return str(candidate) if candidate.is_file() else None


def _run_local_process(args: list[str], log: Path, cancel=None, timeout: float = 300):
    """Bound acquisition/conversion and stop child FFmpeg processes on Windows."""
    if cancel is not None and cancel.is_set():
        raise RuntimeError("Excerpt import cancelled.")
    with log.open("a", encoding="utf-8") as output:
        process = subprocess.Popen(args, stdout=output, stderr=subprocess.STDOUT,
                                   stdin=subprocess.DEVNULL,
                                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        deadline = time.monotonic() + timeout
        while process.poll() is None:
            if (cancel is not None and cancel.is_set()) or time.monotonic() > deadline:
                if os.name == "nt":
                    # yt-dlp launches FFmpeg as a child. Killing only its Python
                    # parent leaves that network transfer running in the background.
                    try:
                        subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                       timeout=10, check=False,
                                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                    except (OSError, subprocess.TimeoutExpired):
                        pass
                if process.poll() is None:
                    process.kill()
                process.wait()
                raise RuntimeError("Excerpt import cancelled or timed out.")
            time.sleep(0.1)
    if process.returncode:
        raise RuntimeError("YouTube excerpt could not be acquired or converted: " + log.read_text(encoding="utf-8", errors="replace")[-1800:])


class SampleLibrary:
    def __init__(self, root: Path = DATA / "voice_samples"):
        self.root = Path(root)
        self.manifest = self.root / "library.json"
        self._lock = threading.RLock()

    def rows(self) -> list[dict]:
        return read_json(self.manifest, [])

    def _check_budget(self, seconds: float, frames: int | None = None, rate: int | None = None):
        rows = self.rows()
        if not math.isfinite(seconds):
            raise ValueError("Clip duration must be a finite number of seconds.")
        duration = Fraction(frames, rate) if frames is not None and rate is not None else Fraction(str(seconds))
        if duration < MIN_SECONDS:
            raise ValueError("A reference clip must contain at least 8 seconds of audio.")
        if len(rows) >= TARGET_CLIPS:
            raise ValueError("The library already contains 20 clips.")
        used = sum((Fraction(row["frames"], row["sample_rate"]) if "frames" in row else Fraction(str(row["duration"])) for row in rows), Fraction(0))
        if duration + used > MAX_TOTAL_SECONDS:
            raise ValueError("This clip would exceed the 200-second total audio budget.")

    @_serialized
    def add(self, path: Path, portrayal: str, source_url: str = "", transcript: str = "",
            *, source_metadata: dict | None = None) -> dict:
        import soundfile as sf
        path = Path(path).resolve()
        if not path.is_file():
            raise ValueError("Select an existing local audio file.")
        if source_url:
            source_url = validate_youtube_url(source_url)
        info = sf.info(str(path))
        if info.frames <= 0 or info.samplerate <= 0:
            raise ValueError("Audio is empty.")
        seconds = info.frames / info.samplerate
        self._check_budget(seconds, info.frames, info.samplerate)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if any(row["sha256"] == digest for row in self.rows()):
            raise ValueError("This exact sample is already in the library.")
        metadata = source_metadata or {}
        source_start = None
        requested = None
        if source_url and "source_start_seconds" in metadata:
            source_start = float(metadata["source_start_seconds"])
            requested = float(metadata.get("requested_seconds", seconds))
            if not math.isfinite(source_start) or source_start < 0:
                raise ValueError("Source start must be a finite nonnegative number.")
            if not math.isfinite(requested) or not MIN_SECONDS <= requested <= MAX_TOTAL_SECONDS:
                raise ValueError("Requested source duration must be between 8 and 200 seconds.")
        identifier = uuid.uuid4().hex[:12]
        self.root.mkdir(parents=True, exist_ok=True)
        target = self.root / (identifier + path.suffix.lower())
        shutil.copy2(path, target)
        row = {"id": identifier, "name": path.stem, "path": str(target.resolve()),
               "duration": seconds, "frames": info.frames, "sample_rate": info.samplerate,
               "portrayal": portrayal, "source_url": source_url, "transcript": transcript,
               "sha256": digest, "reviewed": False, "status": "Ready to select"}
        # Only bounded descriptive provenance may be added. It cannot replace the
        # hash, duration, path, portrayal or unreviewed status established above.
        for key in ("video_id", "title", "channel", "channel_id", "uploader"):
            if metadata.get(key) is not None:
                row[key] = str(metadata[key])[:1000]
        if source_start is not None:
            row["source_start_seconds"] = source_start
            row["source_end_seconds"] = source_start + seconds
            row["requested_seconds"] = requested
        atomic_json(self.manifest, self.rows() + [row])
        return row

    @_serialized
    def mark_reviewed(self, identifier: str, transcript: str = "") -> None:
        rows = self.rows()
        row = next(row for row in rows if row["id"] == identifier or row["path"] == identifier)
        if hashlib.sha256(Path(row["path"]).read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError("Sample bytes changed after import. Re-import and review the changed file.")
        row.update(reviewed=True, status="Harley-only · reviewed", transcript=transcript or row["transcript"])
        atomic_json(self.manifest, rows)

    @_serialized
    def reference(self, identifier: str, portrayal: str = "") -> dict:
        """Validate a selected local reference without asserting listening approval."""
        matches = [row for row in self.rows() if row["id"] == identifier or row["path"] == identifier]
        if len(matches) != 1:
            raise ValueError("The selected clip is missing or its library ID is duplicated.")
        row = matches[0]
        if portrayal and row["portrayal"] != portrayal:
            raise ValueError("This sample belongs to a different portrayal. Select a matching sample.")
        raw = str(row.get("path", ""))
        if not raw or "://" in raw or raw.startswith(("\\\\", "//")):
            raise ValueError("Select an existing local audio file; remote paths are not allowed.")
        path = Path(raw).expanduser().resolve()
        if str(path).startswith(("\\\\", "//")) or not path.is_file():
            raise ValueError("The selected local audio file is missing.")
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError("Sample bytes changed after import. Re-import the changed file.")
        return row

    @_serialized
    def training_reference(self, identifier: str) -> dict:
        """Choose typed text, otherwise a local ASR draft bound to these audio bytes.

        Selection is sufficient. These fields describe provenance, not human
        approval or a claim that a transcript/speaker is correct.
        """
        row = self.reference(identifier)
        typed = row.get("transcript", "")
        text = typed.strip() if isinstance(typed, str) else ""
        source = "user" if text else "missing"
        if not text:
            draft = row.get("draft_transcript", "")
            draft = draft.strip() if isinstance(draft, str) else ""
            draft_digest = hashlib.sha256(draft.encode("utf-8")).hexdigest()
            if (draft and row.get("draft_audio_sha256") == row["sha256"]
                    and row.get("draft_text_sha256", draft_digest) == draft_digest):
                text, source = draft, "local_asr"
        return row | {"training_text": text, "training_text_source": source,
                      "training_text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest() if text else "",
                      "training_audio_sha256": row["sha256"] if text else ""}

    @_serialized
    def store_transcript_draft(self, identifier: str, transcript: str, audio_sha256: str) -> None:
        """Store local ASR text with audio provenance; never assert human approval."""
        rows = self.rows()
        row = next(item for item in rows if item["id"] == identifier)
        actual = hashlib.sha256(Path(row["path"]).read_bytes()).hexdigest()
        if actual != row["sha256"] or actual != audio_sha256:
            raise ValueError("Sample bytes changed during transcription. Re-import the changed audio.")
        row["draft_transcript"] = str(transcript).strip()
        row["draft_transcript_source"] = "Local cached Whisper"
        row["draft_audio_sha256"] = actual
        row["draft_text_sha256"] = hashlib.sha256(row["draft_transcript"].encode("utf-8")).hexdigest()
        atomic_json(self.manifest, rows)

    @_serialized
    def store_transcript(self, identifier: str, transcript: str) -> None:
        """Save user-entered words with provenance, without an approval step."""
        row = self.reference(identifier)
        text = str(transcript).strip()
        if not text or len(text) > 10000:
            raise ValueError("Training needs the exact spoken words, between 1 and 10000 characters.")
        rows = self.rows()
        current = next(item for item in rows if item["id"] == row["id"])
        current.update(transcript=text, training_text_reviewed=False,
                       training_text_source="user",
                       training_text_sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
                       training_audio_sha256=row["sha256"])
        atomic_json(self.manifest, rows)

    def mark_training_transcript(self, identifier: str, transcript: str) -> None:
        """Compatibility alias for saving typed text; no approval is recorded."""
        self.store_transcript(identifier, transcript)

    @_serialized
    def remove(self, identifier: str) -> None:
        # Keep source audio on disk; removing from the active set is reversible.
        atomic_json(self.manifest, [row for row in self.rows() if row["id"] != identifier])

    def import_youtube_excerpt(self, url: str, start: float, seconds: float,
                               portrayal: str, cancel=None) -> dict:
        """Explicit user-selected excerpt. Never claim automatic voice isolation."""
        url = validate_youtube_url(url)
        self._check_budget(seconds)
        if not math.isfinite(start) or start < 0 or seconds > MAX_TOTAL_SECONDS:
            raise ValueError("Choose a nonnegative start and an 8–200 second excerpt.")
        if cancel is not None and cancel.is_set():
            raise RuntimeError("Excerpt import cancelled.")
        ffmpeg = _ffmpeg_executable()
        download_dir = self.root / "incoming" / uuid.uuid4().hex
        download_dir.mkdir(parents=True, exist_ok=True)
        args = [sys.executable, "-m", "yt_dlp", "--no-playlist", "--no-config",
                "--no-progress", "--restrict-filenames", "--no-remote-components",
                "--no-js-runtimes", "--fixup", "never", "-f", "bestaudio",
                "--download-sections", f"*{start:.9f}-{start + seconds:.9f}",
                "--force-keyframes-at-cuts",
                "--ffmpeg-location", ffmpeg,
                "--print-to-file", "after_move:%(.{id,title,channel,channel_id,uploader})j",
                str(download_dir / "source.json"),
                "-o", str(download_dir / "source.%(ext)s")]
        node = _node_executable()
        if node:
            args.extend(["--js-runtimes", "node:" + node])
        args.append(url)
        log = download_dir / "download.log"
        _run_local_process(args, log, cancel)
        media = [path for path in download_dir.glob("source.*")
                 if path.suffix.lower() not in {".json", ".part", ".ytdl", ".temp"}]
        if len(media) != 1:
            raise RuntimeError("Expected one downloaded audio excerpt; inspect " + str(log))
        downloaded = download_dir / "sample.wav"
        # Use an explicit codec instead of yt-dlp's audio postprocessor: bundled
        # imageio FFmpeg has no sibling ffprobe, and this conversion needs none.
        _run_local_process([ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
                            "-i", str(media[0]), "-map", "0:a:0", "-vn", "-t", f"{seconds:.9f}",
                            "-c:a", "pcm_s16le", str(downloaded)], log, cancel, timeout=120)
        # Enforce exact duration locally despite container/keyframe rounding.
        import soundfile as sf
        audio, rate = sf.read(str(downloaded), dtype="float32", always_2d=True)
        requested_frames = round(seconds * rate)
        if len(audio) < requested_frames - 1:
            raise ValueError(
                f"The acquired excerpt is shorter than requested: {len(audio) / rate:.6f}s "
                f"received, {seconds:.6f}s requested. Choose an available source interval."
            )
        audio = audio[:requested_frames]
        sf.write(str(downloaded), audio, rate)
        if cancel is not None and cancel.is_set():
            raise RuntimeError("Excerpt import cancelled.")
        metadata = read_json(download_dir / "source.json", {})
        if not isinstance(metadata, dict):
            metadata = {}
        metadata["video_id"] = metadata.pop("id", "")
        metadata.update(source_start_seconds=start, requested_seconds=seconds)
        return self.add(downloaded, portrayal, url, source_metadata=metadata)
