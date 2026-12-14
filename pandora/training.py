"""Selected local training datasets. Preparing a job never starts training.

Audio/text hashes preserve provenance without claiming human verification.
Sampling proportions describe training draws, not a voice blend.
"""
from __future__ import annotations

from fractions import Fraction
import hashlib
import importlib.util
import io
import json
import math
from pathlib import Path
import re
import sys
import unicodedata
import uuid

from .cache import ModelCache
from .config import DATA, atomic_json, load_settings
from .samples import SampleLibrary


class TrainingError(ValueError):
    """A local dataset is not ready or changed since it was planned."""


DEFAULT_TRAINING_OPTIONS = {
    "steps": 200, "learning_rate": 0.0001, "lora_rank": 8,
    "lora_alpha": 8, "seed": 42, "max_length": 512, "grad_accum_steps": 1,
}
PROVENANCE_KEYS = (
    "source_url", "video_id", "title", "channel", "channel_id", "uploader",
    "source_start_seconds", "source_end_seconds", "requested_seconds",
)


def training_text_digest(text: str) -> str:
    """Digest the exact stripped transcript used in a dataset snapshot."""
    if not isinstance(text, str):
        raise TrainingError("Training transcripts must be text.")
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()


def _local(value, *, directory: bool) -> Path:
    raw = str(value).strip()
    if not raw or "://" in raw or raw.startswith(("\\\\", "//")):
        raise TrainingError("Use an existing local filesystem path; remote paths are not allowed.")
    path = Path(raw).expanduser().resolve()
    if str(path).startswith(("\\\\", "//")) or not (path.is_dir() if directory else path.is_file()):
        raise TrainingError(f"Local {'directory' if directory else 'file'} is missing: {path}")
    return path


def portrayal_group(portrayal: str) -> str:
    """Neutral dataset groups; generic legacy category labels remain readable.

    Labels containing both categories are intentionally unassigned. No person's
    name or agent identity determines a training group.
    """
    words = set(re.findall(r"[a-z]+", str(portrayal).casefold()))
    primary = bool(words & {"primary", "animated"})
    secondary = bool(words & {"secondary", "classic"})
    if primary == secondary:
        return "other"
    return "primary" if primary else "secondary"


_group = portrayal_group


def _signature(value: dict) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def _options(options: dict | None) -> dict:
    options = options or {}
    if set(options) - set(DEFAULT_TRAINING_OPTIONS):
        raise TrainingError("Unknown training option; model and output paths cannot be overridden.")
    values = DEFAULT_TRAINING_OPTIONS | options
    ranges = {"steps": (1, 2000), "lora_rank": (1, 64), "lora_alpha": (1, 128),
              "seed": (0, 2**32 - 1), "max_length": (128, 8192), "grad_accum_steps": (1, 64)}
    for key, (low, high) in ranges.items():
        if isinstance(values[key], bool) or not isinstance(values[key], int) or not low <= values[key] <= high:
            raise TrainingError(f"{key} must be an integer from {low} to {high}.")
    rate = values["learning_rate"]
    if isinstance(rate, bool) or not isinstance(rate, (float, int)) or not math.isfinite(rate) or not 1e-7 <= rate <= .01:
        raise TrainingError("learning_rate must be a finite number from 0.0000001 to 0.01.")
    return values


class TrainingPlanner:
    def __init__(self, library: SampleLibrary | None = None, cache: ModelCache | None = None,
                 root: Path = DATA / "training"):
        self.library = library if library is not None else SampleLibrary()
        self.cache = cache if cache is not None else ModelCache()
        raw = str(root)
        if "://" in raw or raw.startswith(("\\\\", "//")):
            raise TrainingError("Training jobs must use a local directory.")
        self.root = Path(root).expanduser().resolve()
        if str(self.root).startswith(("\\\\", "//")):
            raise TrainingError("Training jobs must use a local directory.")

    def plan(self, selected_ids, classic_percent: float = 20, job_id: str | None = None, *,
             tts_python: str | Path | None = None, device: str = "cuda", speech_gpu_device: str = 'auto',
             profile_name: str = "Harley custom voice", steps: int = 200,
             training_options: dict | None = None) -> dict:
        """Read-only preflight with exact picks; ``ready`` means dataset-ready.

        Hardware capacity and trainer availability must be checked separately.
        No network access, directory creation, or training occurs here.
        """
        import numpy as np
        import soundfile as sf
        if isinstance(classic_percent, bool) or not isinstance(classic_percent, (int, float)) or not math.isfinite(classic_percent) or not 0 <= classic_percent <= 100:
            raise TrainingError("Classic sampling percentage must be between 0 and 100.")
        if device not in ("cpu", "cuda"):
            raise TrainingError("Select cpu or cuda explicitly; there is no automatic CPU fallback.")
        from .gpu_devices import validate_selector
        validate_selector(speech_gpu_device)
        job_id = job_id or uuid.uuid4().hex
        if not isinstance(job_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", job_id):
            raise TrainingError("Job ID must be 1–64 letters, numbers, underscores or hyphens.")
        if (not isinstance(profile_name, str) or not 1 <= len(profile_name.strip()) <= 80
                or any(unicodedata.category(char).startswith("C") or char in "<>" for char in profile_name)):
            raise TrainingError("Profile name must be 1–80 plain characters without markup or control characters.")
        profile_name = profile_name.strip()
        if training_options and "steps" in training_options and training_options["steps"] != steps:
            raise TrainingError("Pass the step count using steps; conflicting training_options are not allowed.")
        options = _options((training_options or {}) | {"steps": steps})
        if isinstance(selected_ids, str):
            raise TrainingError("Select a list of library clip IDs.")
        selected = list(selected_ids)
        if not all(isinstance(identifier, str) and identifier for identifier in selected):
            raise TrainingError("Select valid library clip IDs.")
        job = self.root / job_id
        errors, clips = [], []
        if not 1 <= len(selected) <= 20:
            errors.append("Select at least 1 and at most 20 clips.")
        if len(set(selected)) != len(selected):
            errors.append("A clip ID cannot be selected twice.")
        training_draws = steps * options["grad_accum_steps"]
        if training_draws < len(selected):
            errors.append("steps × grad_accum_steps must cover every selected clip at least once.")
        if job.exists():
            errors.append("This job directory already exists; choose a new job ID. Existing jobs are never overwritten.")
        model_path, python_path = "", ""
        try:
            model_path = str(_local(self.cache.resolve("voxcpm2"), directory=True))
        except (OSError, ValueError, RuntimeError) as exc:
            errors.append("Cached VoxCPM2 model: " + str(exc))
        try:
            python_path = str(_local(tts_python or load_settings().get("tts_python") or sys.executable, directory=False))
        except (OSError, ValueError) as exc:
            errors.append("Speech Python: " + str(exc))

        total = Fraction(0)
        missing_transcript_ids = []
        seen_hashes = set()
        with self.library._lock:
            rows = self.library.rows()
            for identifier in selected:
                matches = [row for row in rows if row.get("id") == identifier]
                if len(matches) != 1:
                    errors.append(f"{identifier}: clip is missing or its library ID is duplicated.")
                    continue
                row = matches[0]
                issues = []
                try:
                    row = self.library.training_reference(identifier)
                except (OSError, ValueError) as exc:
                    issues.append(str(exc))
                transcript = row.get("training_text", "")
                clip = {"id": identifier, "name": row.get("name", identifier),
                        "source_path": row.get("path", ""), "source_sha256": row.get("sha256", ""),
                        "transcript": transcript, "portrayal": str(row.get("portrayal", "")),
                        "provenance": {key: row[key] for key in PROVENANCE_KEYS if key in row},
                        "reviewed": row.get("reviewed") is True,
                        "training_text_reviewed": row.get("training_text_reviewed") is True,
                        "training_text_source": row.get("training_text_source", "missing"),
                        "training_text_sha256": training_text_digest(transcript) if transcript else "",
                        "training_audio_sha256": row.get("sha256", "") if transcript else "",
                        "group": "", "sampling_weight": 0.0}
                try:
                    clip["group"] = _group(clip["portrayal"])
                except TrainingError as exc:
                    issues.append(str(exc))
                if not transcript:
                    missing_transcript_ids.append(identifier)
                    issues.append("Local transcription is needed for this selected clip.")
                elif len(transcript) > 10000:
                    issues.append("Training text must contain at most 10000 characters.")
                try:
                    path = _local(clip["source_path"], directory=False)
                    content = path.read_bytes()
                    digest = hashlib.sha256(content).hexdigest()
                    if digest != clip["source_sha256"]:
                        raise TrainingError("Audio bytes changed since import; re-import the changed file.")
                    if digest in seen_hashes:
                        issues.append("Identical audio bytes are selected more than once.")
                    seen_hashes.add(digest)
                    with sf.SoundFile(io.BytesIO(content)) as audio:
                        frames, rate, channels = audio.frames, audio.samplerate, audio.channels
                        duration = Fraction(frames, rate) if rate > 0 else Fraction(0)
                        if frames <= 0 or channels <= 0 or not 8 <= duration <= 200:
                            raise TrainingError("Each clip must contain at least 8 seconds and no more than the 200-second total limit.")
                        if row.get("frames", frames) != frames or row.get("sample_rate", rate) != rate:
                            raise TrainingError("Library frame/rate metadata does not match the audio.")
                        data = audio.read(dtype="float32", always_2d=True)
                    if data.shape != (frames, channels) or not np.isfinite(data).all():
                        raise TrainingError("Audio is incomplete or contains nonfinite samples.")
                    mono = data.mean(axis=1, dtype=np.float64)
                    if not np.any(mono) or float(np.max(np.abs(data))) > 1.0:
                        raise TrainingError("Audio must be non-silent with samples within full scale before preparation.")
                    if rate != 48000 and importlib.util.find_spec("scipy") is None:
                        raise TrainingError("Local SciPy is required to resample this clip; no automatic installation is attempted.")
                    total += duration
                    clip.update(source_path=str(path), frames=frames, sample_rate=rate,
                                channels=channels, duration_seconds=float(duration),
                                prepared_frames=int(duration * 48000), prepared_sample_rate=48000)
                except (OSError, ValueError, RuntimeError) as exc:
                    issues.append(str(exc))
                clip.update(ready=not issues, errors=issues)
                clips.append(clip)
                errors.extend(f"{identifier}: {issue}" for issue in issues)
        if total > 200:
            errors.append("The selected clips exceed 200 seconds of unique source audio.")
        present = {clip["group"] for clip in clips}
        proportions = {"primary": 1 - float(classic_percent) / 100, "secondary": float(classic_percent) / 100}
        mix_note = "The requested Primary/Secondary sampling preference applies after every selected clip contributes once."
        if "other" in present:
            proportions = {group: sum(clip["group"] == group for clip in clips) / len(clips)
                           for group in ("primary", "secondary", "other")}
            mix_note = "Other portrayal labels are selected, so subsequent draws are uniform across all selected clips; the Primary/Secondary preference is not applied."
        elif len(present) == 1:
            only = next(iter(present))
            proportions = {group: float(group == only) for group in proportions}
            mix_note = f"Only {only} clips are selected; effective sampling is 100% {only}."
        effective_classic_percent = 100 * proportions.get("secondary", 0.0)
        groups = {}
        expected_seconds = 0.0
        for group, share in proportions.items():
            members = [clip for clip in clips if clip["group"] == group]
            seconds = sum(clip.get("duration_seconds", 0.0) for clip in members)
            for clip in members:
                clip["sampling_weight"] = share / len(members)
            expected = share * seconds / len(members) if members else 0.0
            expected_seconds += expected
            groups[group] = {"clip_count": len(members), "dataset_seconds": seconds,
                             "portrayals": sorted({clip["portrayal"] for clip in members}),
                             "dataset_seconds_share": seconds / float(total) if total else 0.0,
                             "target_draw_share": share, "expected_seconds_per_draw": expected}
        for group in groups.values():
            group["expected_sampled_seconds_share"] = group["expected_seconds_per_draw"] / expected_seconds if expected_seconds else 0.0
            group["expected_total_example_draws"] = (group["clip_count"]
                + max(0, training_draws - len(clips)) * group["target_draw_share"])
        plan = {"schema_version": 1, "job_id": job_id, "job_path": str(job),
                "adapter_path": str(job / "adapter"), "manifest_path": str(job / "manifest.json"),
                "train_manifest": str(job / "train.jsonl"), "job_config_path": str(job / "job.json"),
                "selected_ids": selected, "classic_percent": float(classic_percent),
                "requested_classic_percent": float(classic_percent),
                "effective_classic_percent": effective_classic_percent, "mix_note": mix_note,
                "profile_name": profile_name, "steps": steps,
                "model_id": "voxcpm2", "model_path": model_path, "tts_python": python_path,
                "device": device, "speech_gpu_device": speech_gpu_device,
                "training_options": options, "clips": clips, "groups": groups,
                "training_draws": training_draws, "mandatory_first_pass_count": len(clips),
                "total_seconds": float(total), "total_duration_fraction": [total.numerator, total.denominator],
                "ready": not errors, "dataset_ready": not errors, "errors": errors,
                "missing_transcript_ids": missing_transcript_ids,
                "training_started": False, "hardware_and_trainer_preflight": "Not performed by dataset preflight.",
                "sampling_note": "Every selected clip contributes in a shuffled first pass; remaining draws use these per-example probabilities with replacement, uniform within each portrayal group. Target shares and expected_sampled_seconds_share describe only those weighted draws, not dataset-duration percentages, exact realized counts, or a guaranteed perceptual voice blend. The trainer records actual counts.",
                "conversion_note": "New float32 WAV copies: arithmetic channel mean, 48 kHz polyphase resampling only if needed, no normalization/denoising. Fractional output frames are rounded down (<1 sample) to preserve the duration budget."}
        plan["plan_signature"] = _signature(plan)
        return plan

    def prepare(self, plan: dict) -> dict:
        """Revalidate then create one new dataset/job snapshot; never launch it.

        Existing job directories cannot be reused. A failed preparation retains
        a failure.json marker and cannot be mistaken for a prepared manifest.
        """
        import numpy as np
        import soundfile as sf
        with self.library._lock:
            fresh = self.plan(plan["selected_ids"], plan["classic_percent"], plan["job_id"],
                              tts_python=plan["tts_python"], device=plan["device"],
                              speech_gpu_device=plan.get('speech_gpu_device', 'auto'),
                              profile_name=plan["profile_name"], steps=plan["steps"],
                              training_options=plan["training_options"])
            if not fresh["ready"]:
                raise TrainingError("Dataset is not ready: " + "; ".join(fresh["errors"]))
            if fresh["plan_signature"] != plan.get("plan_signature") or _signature({k: v for k, v in plan.items() if k != "plan_signature"}) != plan.get("plan_signature"):
                raise TrainingError("The training plan changed. Create a fresh plan before preparing the dataset.")
            job = Path(fresh["job_path"])
            job.mkdir(parents=True, exist_ok=False)
            entries = []
            try:
                (job / "audio").mkdir()
                atomic_json(job / "plan.json", fresh)
                for index, clip in enumerate(fresh["clips"]):
                    content = Path(clip["source_path"]).read_bytes()
                    if hashlib.sha256(content).hexdigest() != clip["source_sha256"]:
                        raise TrainingError("A source changed during preparation; no training can start.")
                    audio, rate = sf.read(io.BytesIO(content), dtype="float32", always_2d=True)
                    mono = audio.mean(axis=1, dtype=np.float64)
                    if rate != 48000:
                        from scipy.signal import resample_poly
                        ratio = Fraction(48000, rate)
                        mono = resample_poly(mono, ratio.numerator, ratio.denominator)
                    mono = np.asarray(mono[:clip["prepared_frames"]], dtype=np.float32)
                    if len(mono) != clip["prepared_frames"] or not np.isfinite(mono).all():
                        raise TrainingError("Audio conversion returned invalid samples.")
                    target = job / "audio" / f"{index:02d}-{clip['source_sha256'][:12]}.wav"
                    sf.write(target, mono, 48000, format="WAV", subtype="FLOAT")
                    entries.append(clip | {"audio": str(target), "text": clip["transcript"],
                                           "prepared_sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
                                           "prepared_duration_seconds": len(mono) / 48000})
                manifest = fresh | {"status": "prepared", "clips": entries,
                                    "prepared_total_seconds": sum(row["prepared_frames"] for row in entries) / 48000}
                with (job / "train.jsonl").open("x", encoding="utf-8") as output:
                    for entry in entries:
                        output.write(json.dumps(entry, ensure_ascii=False, allow_nan=False) + "\n")
                config = fresh["training_options"] | {
                    "model_id": "voxcpm2", "model_path": fresh["model_path"], "train_manifest": fresh["train_manifest"],
                    "output_dir": fresh["adapter_path"], "device": fresh["device"],
                    "speech_gpu_device": fresh['speech_gpu_device'],
                    "tts_python": fresh["tts_python"], "dataset_manifest": fresh["manifest_path"],
                    "profile_name": fresh["profile_name"],
                    "manifest_sha256": hashlib.sha256((job / "train.jsonl").read_bytes()).hexdigest(),
                }
                atomic_json(job / "job.json", config)
                # Commit marker is written last; incomplete jobs have none.
                atomic_json(job / "manifest.json", manifest)
                return manifest
            except Exception as exc:
                atomic_json(job / "failure.json", {"status": "preparation_failed", "error": str(exc), "training_started": False})
                raise
