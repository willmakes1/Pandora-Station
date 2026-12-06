"""Completed local LoRA artifacts; incomplete jobs never become selectable voices."""
from __future__ import annotations
import hashlib
import math
from pathlib import Path

from .config import DATA, read_json


def local_path(value, *, label="Artifact") -> Path:
    raw = str(value).strip()
    if not raw or "://" in raw or raw.startswith(("\\\\", "//")):
        raise ValueError(f"{label} must be an existing local path.")
    path = Path(raw).expanduser().resolve(strict=True)
    if str(path).startswith(("\\\\", "//")):
        raise ValueError(f"{label} must remain on a local filesystem.")
    return path


def validate_adapter(value, model_path=None) -> dict:
    path = local_path(value)
    if path.name != "artifact.json" or not path.is_file():
        raise ValueError("Choose a completed training artifact.json.")
    artifact = read_json(path, {})
    if not isinstance(artifact, dict) or artifact.get("schema_version") != 1 or artifact.get("model_id") != "voxcpm2":
        raise ValueError("Unsupported trained voice artifact.")
    if artifact.get("status") != "complete":
        raise ValueError("This voice is not a completed training artifact.")
    if type(artifact.get("steps_completed")) is not int or artifact["steps_completed"] < 1:
        raise ValueError("This voice has no completed training steps.")
    base = local_path(artifact.get("model_path", ""), label="Base model")
    if not base.is_dir() or (model_path is not None and base != local_path(model_path, label="Base model")):
        raise ValueError("This adapter requires a different locally cached base model.")
    name = artifact.get("weights_path", "")
    if name != "lora_weights.safetensors":
        raise ValueError("The adapter must contain local lora_weights.safetensors.")
    weights = local_path(path.parent / name, label="Adapter weights")
    if weights.parent != path.parent or not weights.is_file() or weights.stat().st_size == 0:
        raise ValueError("Adapter weights must remain inside their completed artifact directory.")
    with weights.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    if digest != artifact.get("weights_sha256"):
        raise ValueError("Trained voice weights changed or are incomplete. Restore the completed artifact.")
    config = artifact.get("lora_config")
    if not isinstance(config, dict):
        raise ValueError("Trained voice is missing its LoRA configuration.")
    allowed = {"enable_lm", "enable_dit", "enable_proj", "r", "alpha", "dropout",
               "target_modules_lm", "target_modules_dit", "target_proj_modules"}
    if set(config) - allowed:
        raise ValueError("Unsupported LoRA configuration fields.")
    for key in ("enable_lm", "enable_dit", "enable_proj"):
        if type(config.get(key)) is not bool:
            raise ValueError("LoRA scope flags must be booleans.")
    if not any(config[k] for k in ("enable_lm", "enable_dit", "enable_proj")):
        raise ValueError("Trained voice has no enabled LoRA scope.")
    for key in ("r", "alpha"):
        if type(config.get(key)) is not int or not 1 <= config[key] <= 128:
            raise ValueError("Invalid LoRA rank or alpha.")
    dropout = config.get("dropout", 0.0)
    if type(dropout) not in (int, float) or not math.isfinite(dropout) or not 0 <= dropout <= .5:
        raise ValueError("Invalid LoRA dropout.")
    for key in ("target_modules_lm", "target_modules_dit"):
        targets = config.get(key, ["q_proj", "k_proj", "v_proj", "o_proj"])
        if not isinstance(targets, list) or not targets or any(x not in {"q_proj", "k_proj", "v_proj", "o_proj"} for x in targets):
            raise ValueError("Unsupported LoRA attention targets.")
    if "target_proj_modules" in config:
        targets = config["target_proj_modules"]
        if (not isinstance(targets, list) or not targets or any(
                x not in {"enc_to_lm_proj", "lm_to_dit_proj", "res_to_dit_proj", "fusion_concat_proj"} for x in targets)):
            raise ValueError("Unsupported LoRA projection targets.")
    return artifact | {"artifact_path": str(path), "weights_file": str(weights),
                       "artifact_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def list_trained_voices(root: Path = DATA / "training") -> list[dict]:
    rows = []
    for path in sorted(Path(root).glob("*/adapter/artifact.json"), reverse=True):
        try:
            status_path = path.parent.parent / "status.json"
            if status_path.exists():
                status = read_json(status_path, {})
                if not isinstance(status, dict) or status.get("status") != "completed":
                    continue
            value = validate_adapter(path)
        except (ValueError, OSError, KeyError, TypeError):
            continue
        if value.get("technical_smoke"):
            continue
        rows.append({"name": str(value.get("profile_name", path.parent.parent.name)), "path": str(path)})
    return rows
