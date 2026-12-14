"""Local speaker backend contracts; no model imports or downloads at startup."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from .config import ROOT, DATA, SHARED_DATA

BACKENDS = ("off", "sherpa", "diart", "whisperx")
MODEL_CACHE = SHARED_DATA / "models" / "approved-20261107"
_MODELS = {
    "sherpa": {
        "segmentation": ("sherpa/segmentation/model.int8.onnx", 1540506,
                         "d582f4b4c6b48205de7e0643c57df0df5615a3c176189be3fc461e9d18827b5d"),
        "embedding": ("sherpa/wespeaker_en_voxceleb_resnet34_LM.onnx", 26530550,
                      "e9848563da86f263117134dfd7ad63c92355b37de492b55e325400c9d9c39012"),
    },
    "diart": {
        "segmentation": ("diart/segmentation_uint8.onnx", 1606442,
                         "b09476b580a5ed3c2b53d1abc44c3ec29f4e87fdf0eb6e8ec1274cb610ece612"),
        "embedding": ("diart/embedding_uint8.onnx", 4522416,
                      "a18f844ac553c6bebc1108e0f9d042d12acbc0f45513be46e12612ee235adafc"),
    },
}
_LABELS = {"off": "Off", "sherpa": "sherpa-onnx · CPU", "diart": "diart ONNX · CPU", "whisperx": "WhisperX / Community-1 · CPU"}
_MODES = {"off": "off", "sherpa": "finished_utterance", "diart": "windowed_utterance", "whisperx": "finished_utterance"}
_COMMUNITY_REVISION = "3533c8cf8e369892e6b79ff1bf80f7b0286a54ee"
_COMMUNITY_FILES = {"config.yaml": 444, "embedding/pytorch_model.bin": 26646242,
                    "segmentation/pytorch_model.bin": 5906507, "plda/plda.npz": 133852,
                    "plda/xvec_transform.npz": 134376}


class DiarizationUnavailable(RuntimeError):
    pass


def validate_options(backend="off", threads=4):
    if backend not in BACKENDS:
        raise ValueError("Unknown speaker backend.")
    if type(threads) is not int or not 1 <= threads <= 16:
        raise ValueError("Speaker CPU threads must be an integer from 1 to 16.")
    return backend, threads


def runtime_python(backend):
    validate_options(backend)
    if backend == "off":
        return ""
    from .platform_runtime import venv_python
    return str(venv_python(ROOT, f'.venv-diarization-{backend}'))


def model_fingerprint(backend):
    if backend == "whisperx":
        return "pyannote-community-1:" + _COMMUNITY_REVISION
    if backend not in _MODELS:
        return ""
    payload = json.dumps(_MODELS[backend], sort_keys=True, separators=(",", ":"))
    return backend + ":" + hashlib.sha256(payload.encode()).hexdigest()


def model_assets(backend, *, verify=True):
    """Resolve approved local files; verification is done once when loading."""
    validate_options(backend)
    if backend == "whisperx":
        return _community_assets(verify=verify)
    if backend not in _MODELS:
        raise DiarizationUnavailable("WhisperX requires the gated Community-1 cache and an isolated runtime." if backend == "whisperx" else "Speaker detection is off.")
    result = {}
    for name, (relative, size, digest) in _MODELS[backend].items():
        path = (MODEL_CACHE / relative).resolve()
        if not path.is_relative_to(MODEL_CACHE.resolve()) or not path.is_file() or path.stat().st_size != size:
            raise DiarizationUnavailable(f"The approved {backend} {name} file is missing or incomplete. No automatic download was attempted.")
        if verify:
            sha = hashlib.sha256()
            with path.open("rb") as stream:
                while chunk := stream.read(1024 * 1024):
                    sha.update(chunk)
            if sha.hexdigest() != digest:
                raise DiarizationUnavailable(f"The cached {backend} {name} file does not match its approved fingerprint.")
        result[name] = path
    return result


def _community_assets(*, verify=True):
    """Only the reviewed gated snapshot, completed by the acquisition workflow."""
    try:
        records = json.loads((MODEL_CACHE / "manifest.json").read_text(encoding="utf-8"))["files"]
        folder = (MODEL_CACHE / "whisperx-community1").resolve()
        for name, size in _COMMUNITY_FILES.items():
            row = records["whisperx/" + name]
            path = (folder / name).resolve()
            if (not path.is_relative_to(MODEL_CACHE.resolve()) or row.get("status") != "complete"
                    or row.get("revision") != _COMMUNITY_REVISION
                    or row.get("repo") != "pyannote/speaker-diarization-community-1"
                    or not path.is_file() or path.stat().st_size != size
                    or Path(row["path"]).resolve() != path):
                raise ValueError("Incomplete approved snapshot")
            digest = row.get("sha256", "")
            if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
                raise ValueError("Missing acquisition fingerprint")
            if verify and hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise ValueError("Cached fingerprint mismatch")
        return {"directory": folder, "config": folder / "config.yaml"}
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise DiarizationUnavailable("The approved gated Community-1 snapshot is not complete. Authorize access and cache it through model setup; inference never downloads it.") from exc


def backend_status(backend):
    """Cheap UI status; actual inference performs full cache verification."""
    validate_options(backend)
    status = {"backend": backend, "label": _LABELS[backend], "available": False,
              "cache_ready": False, "runtime_ready": False, "reason": "",
              "python": runtime_python(backend), "mode": _MODES[backend],
              "model_fingerprint": model_fingerprint(backend)}
    if backend == "off":
        return status | {"available": True, "reason": "Speaker detection is off; existing ASR remains active."}
    environment = ROOT / f".venv-diarization-{backend}"
    package = {"sherpa": "sherpa_onnx", "diart": "diart", "whisperx": "pyannote/audio"}[backend]
    status["runtime_ready"] = (Path(status["python"]).is_file()
                               and (environment / "Lib" / "site-packages" / package).is_dir())
    try:
        model_assets(backend, verify=False)
        status["cache_ready"] = True
    except DiarizationUnavailable as exc:
        status["reason"] = str(exc)
        return status
    status["available"] = status["runtime_ready"]
    status["reason"] = ("Cached CPU backend; loads locally on first use." if status["available"]
                        else "Models are cached; the isolated speaker runtime is not installed.")
    return status


def align_words(words, turns, *, duration):
    """Join timestamped ASR words to local clusters without guessing identity.

    Ties and words outside detected speech remain UNKNOWN. Overlap duration is
    evidence for alignment, not a calibrated probability of speaker identity.
    """
    if not math.isfinite(duration) or not 0 < duration <= 30:
        raise ValueError("Invalid recording duration.")
    checked = []
    for row in turns:
        start, end = float(row["start"]), float(row["end"])
        label = row["speaker_label"]
        if (not math.isfinite(start + end) or start < 0 or end <= start or end > duration + .001
                or not isinstance(label, str) or not label.startswith("SPEAKER_")
                or not label[8:].isdigit()):
            raise ValueError("Invalid local speaker interval.")
        checked.append((start, end, label))
    result = []
    previous = -1.0
    for row in words:
        start, end = float(row["start"]), float(row["end"])
        text = row["text"]
        if (not math.isfinite(start + end) or start < previous or start < 0 or end > duration + .001
                or end <= start or not isinstance(text, str) or not text.strip()):
            raise ValueError("Invalid timestamped ASR word.")
        previous = start
        scores = {}
        for a, b, label in checked:
            scores[label] = scores.get(label, 0.0) + max(0.0, min(end, b) - max(start, a))
        ranking = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
        label = (ranking[0][0] if ranking and ranking[0][1] > 0
                 and (len(ranking) == 1 or ranking[0][1] - ranking[1][1] > 1e-6) else "UNKNOWN")
        if (result and result[-1]["speaker_label"] == label and start - result[-1]["end"] < 1
                and len(result[-1]["text"]) + len(text) < 3900):
            result[-1]["text"] += text if text[:1].isspace() else " " + text
            result[-1]["end"] = max(result[-1]["end"], end)
        else:
            result.append({"start": start, "end": end, "text": text.strip(), "speaker_label": label})
    if len(result) > 100:
        raise ValueError("Speaker alignment exceeds the 100-segment memory bound.")
    return result
