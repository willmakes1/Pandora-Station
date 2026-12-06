"""Offline VoxCPM2 LoRA training in a dedicated, disposable subprocess.

Uses the installed official model forward and audio/text packer, not cloning.
The base model is frozen. Only LoRA parameters receive optimizer updates.
Run with the voice environment: ``python -m pandora.training_worker --job job.json``.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import redirect_stdout
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import random
import struct
import sys
import time
import traceback
from typing import Callable


class TrainingError(RuntimeError):
    """A local data, dependency, or training error that the GUI can display."""


FORWARD_KEYS = ("text_tokens", "text_mask", "audio_feats", "audio_mask",
                "loss_mask", "position_ids", "labels")
CUDA_MIN_GIB = 16
_PROTOCOL_STREAM = sys.stdout


def emit(event: str, **values) -> None:
    print(json.dumps({"event": event, **values}, ensure_ascii=False, allow_nan=False),
          file=_PROTOCOL_STREAM, flush=True)


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _local_path(value, *, directory: bool, label: str) -> Path:
    text = str(value or "").strip()
    if not text or "://" in text or text.startswith(("\\\\", "//")):
        raise TrainingError(f"{label} must be a local {'directory' if directory else 'file'}.")
    path = Path(text).expanduser().resolve()
    if not (path.is_dir() if directory else path.is_file()):
        raise TrainingError(f"{label} is missing: {path}. Training never downloads assets.")
    return path


def _integer(value, name: str, minimum: int, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not minimum <= value <= maximum:
        raise TrainingError(f"{name} must be an integer from {minimum} to {maximum}.")
    return value


def _number(value, name: str, minimum: float, maximum: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (float, int)):
        raise TrainingError(f"{name} must be a finite number from {minimum} to {maximum}.")
    value = float(value)
    if not math.isfinite(value) or not minimum <= value <= maximum:
        raise TrainingError(f"{name} must be a finite number from {minimum} to {maximum}.")
    return value


def model_metadata(model_path: Path) -> dict:
    """Inspect local files/header without allocating model tensors or loading pickle."""
    from .cache import ModelCache, SPECS
    path = ModelCache.validate(SPECS["voxcpm2"], model_path)
    config = json.loads((path / "config.json").read_text(encoding="utf-8"))
    if str(config.get("architecture", "")).lower() != "voxcpm2":
        raise TrainingError("Train Voice currently requires a cached VoxCPM2 base model.")
    weights = path / "model.safetensors"
    if not weights.is_file():
        raise TrainingError("Training requires local model.safetensors; pickle model weights are not accepted.")
    with weights.open("rb") as stream:
        length_bytes = stream.read(8)
        if len(length_bytes) != 8:
            raise TrainingError("The cached model has an incomplete safetensors header.")
        header_length = struct.unpack("<Q", length_bytes)[0]
        if not 2 <= header_length <= min(64 * 1024 * 1024, weights.stat().st_size - 8):
            raise TrainingError("The cached model has an invalid safetensors header.")
        header_bytes = stream.read(header_length)
    header = json.loads(header_bytes)
    parameter_count = 0
    payload_size = weights.stat().st_size - 8 - header_length
    dtype_bytes = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2,
                   "I64": 8, "I32": 4, "I16": 2, "I8": 1, "U8": 1, "BOOL": 1}
    for name, value in header.items():
        if name == "__metadata__":
            continue
        shape, offsets = value.get("shape"), value.get("data_offsets")
        if (not isinstance(shape, list) or not all(type(n) is int and n >= 0 for n in shape)
                or not isinstance(offsets, list) or len(offsets) != 2
                or not all(type(n) is int for n in offsets)
                or not 0 <= offsets[0] <= offsets[1] <= payload_size):
            raise TrainingError(f"The cached model has invalid tensor metadata: {name}.")
        count = math.prod(shape)
        byte_size = dtype_bytes.get(value.get("dtype"))
        if byte_size is None or offsets[1] - offsets[0] != count * byte_size:
            raise TrainingError(f"The cached model has incomplete or unsupported tensor data: {name}.")
        parameter_count += count
    if parameter_count <= 0:
        raise TrainingError("The cached model has no tensors.")
    return {"model_path": str(path), "model_id": "voxcpm2",
            "base_parameters": parameter_count,
            "base_fp32_bytes": parameter_count * 4,
            "weights_bytes": weights.stat().st_size,
            "weights_header_sha256": hashlib.sha256(header_bytes).hexdigest(),
            "config_sha256": _sha256(path / "config.json"),
            "revision": path.name if path.parent.name == "snapshots" else "local"}


def probe(model_path: Path, device: str = "cpu") -> dict:
    """No weights are loaded; CUDA is only queried when explicitly selected."""
    from .offline import enforce_offline
    enforce_offline()
    if device not in ("cpu", "cuda"):
        raise TrainingError("Training device must be explicitly cpu or cuda; no automatic fallback is used.")
    metadata = model_metadata(_local_path(model_path, directory=True, label="Base model"))
    required = ("torch", "voxcpm", "safetensors", "soundfile", "numpy", "einops", "scipy")
    missing = [name for name in required if importlib.util.find_spec(name) is None]
    if missing:
        raise TrainingError("The selected Python lacks training dependencies: " + ", ".join(missing)
                            + ". Select the existing VoxCPM voice environment.")
    metadata.update(device=device, dtype="float32", backend="official_voxcpm2_lora",
                    voxcpm_version=importlib.metadata.version("voxcpm"),
                    cuda_validation_floor_gib=CUDA_MIN_GIB)
    if device == "cuda":
        import torch
        if not torch.cuda.is_available():
            raise TrainingError("CUDA was selected but is unavailable. Choose CPU explicitly.")
        properties = torch.cuda.get_device_properties(0)
        total = int(properties.total_memory)
        metadata.update(gpu_name=properties.name, gpu_total_bytes=total)
        if total < CUDA_MIN_GIB * 1024 ** 3:
            raise TrainingError(
                f"{properties.name} has {total / 1024 ** 3:.1f} GiB VRAM. This FP32 LoRA trainer "
                f"requires at least {CUDA_MIN_GIB} GiB as a conservative validation limit; "
                f"the base parameters alone use {metadata['base_fp32_bytes'] / 1024 ** 3:.2f} GiB, "
                "before AudioVAE and activations. Choose CPU explicitly. No fallback was performed.")
        metadata["note"] = "CUDA FP32 training is experimental; passing this memory check does not guarantee a fit."
    else:
        metadata["note"] = "CPU FP32 training uses substantial RAM and may be slow; its step time is measured during training."
    return metadata


def read_job(job_path: Path) -> tuple[dict, list[dict]]:
    job_path = _local_path(job_path, directory=False, label="Training job")
    job = json.loads(job_path.read_text(encoding="utf-8"))
    if not isinstance(job, dict):
        raise TrainingError("The training job must be a JSON object.")
    job = dict(job)
    job["model_path"] = str(_local_path(job.get("model_path"), directory=True, label="Base model"))
    manifest = _local_path(job.get("train_manifest"), directory=False, label="Training manifest")
    output_raw = str(job.get("output_dir", job_path.parent / "adapter"))
    if "://" in output_raw or output_raw.startswith(("\\\\", "//")):
        raise TrainingError("The adapter output must be a local directory inside this job.")
    output = Path(output_raw).expanduser().resolve()
    if not output.is_relative_to(job_path.parent) or output == job_path.parent:
        raise TrainingError("The adapter output must be a new directory inside this job.")
    if output.exists():
        raise TrainingError(f"Adapter output already exists and will not be overwritten: {output}")
    job.update(train_manifest=str(manifest), output_dir=str(output), job_path=str(job_path))
    defaults = {"steps": (20, 1, 10000), "grad_accum_steps": (1, 1, 32),
                "lora_rank": (8, 1, 64), "lora_alpha": (8, 1, 128),
                "max_length": (512, 64, 8192), "cpu_threads": (8, 1, 64),
                "seed": (42, 0, 2 ** 32 - 1)}
    for name, (default, minimum, maximum) in defaults.items():
        job[name] = _integer(job.get(name, default), name, minimum, maximum)
    job["learning_rate"] = _number(job.get("learning_rate", 0.0001), "learning_rate", 1e-7, 0.001)
    job["device"] = str(job.get("device", "cpu"))
    if job["device"] not in ("cpu", "cuda"):
        raise TrainingError("Training device must be cpu or cuda; choose it explicitly.")
    rows = []
    for line_number, line in enumerate(manifest.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict) or not isinstance(row.get("text"), str) or not row["text"].strip():
            raise TrainingError(f"Manifest line {line_number} needs an exact, nonempty text transcript.")
        audio = _local_path(row.get("audio"), directory=False, label=f"Manifest audio {line_number}")
        row = dict(row, audio=str(audio), text=row["text"].strip())
        row["sampling_weight"] = _number(row.get("sampling_weight", 1.0), "sampling_weight", 0.0, 1e6)
        digest = _sha256(audio)
        # Source hashes may describe the original before the immutable 48k copy.
        # Verify the prepared file against the separate prepared hash when given.
        expected = row.get("audio_sha256") or row.get("prepared_sha256")
        if expected and digest != expected:
            raise TrainingError(f"Prepared audio changed after dataset preparation: {audio.name}.")
        row["audio_sha256"] = digest
        rows.append(row)
    if not rows or not any(row["sampling_weight"] > 0 for row in rows):
        raise TrainingError("The manifest must contain audio/transcript pairs with positive sampling weights.")
    if job["steps"] * job["grad_accum_steps"] < len(rows) and job.get("technical_smoke") is not True:
        raise TrainingError("The training budget must include at least one draw for every selected clip: "
                            "steps × grad_accum_steps must be at least the number of clips.")
    job["dataset_sha256"] = _sha256(manifest)
    expected_dataset = job.get("manifest_sha256")
    if expected_dataset and expected_dataset != job["dataset_sha256"]:
        raise TrainingError("The training manifest changed after dataset preparation.")
    return job, rows


def _official_packer_class(model_module):
    """Load the installed, unchanged packer without the optional HF datasets stack.

    voxcpm.training.__init__ eagerly imports datasets and argbind. This file has
    only torch/einops dependencies and no relative imports in VoxCPM 2.0.3.
    """
    path = Path(model_module.__file__).resolve().parents[1] / "training" / "packers.py"
    spec = importlib.util.spec_from_file_location("_pandora_voxcpm_official_packer", path)
    if spec is None or spec.loader is None:
        raise TrainingError("The installed VoxCPM package is missing its official training packer.")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.AudioFeatureProcessingPacker


def sample_indices(weights: list[float], draws: int, seed: int):
    """Cover every selected example once, then sample with replacement."""
    sampler = random.Random(seed)
    first_pass = list(range(len(weights)))
    sampler.shuffle(first_pass)
    for draw in range(draws):
        yield (first_pass[draw] if draw < len(first_pass)
               else sampler.choices(range(len(weights)), weights=weights, k=1)[0])


def _prepare_samples(core, packer, rows: list[dict], job: dict,
                     report: Callable[..., None]) -> list[dict]:
    import numpy as np
    from scipy.signal import resample_poly
    import soundfile as sf
    import torch

    samples = []
    sample_rate = int(core.audio_vae.sample_rate)
    if sample_rate != 16000:
        raise TrainingError(f"This VoxCPM2 encoder unexpectedly requests {sample_rate} Hz.")
    core.audio_vae.eval()
    for index, row in enumerate(rows):
        content = Path(row["audio"]).read_bytes()
        if hashlib.sha256(content).hexdigest() != row["audio_sha256"]:
            raise TrainingError(f"Prepared audio changed before feature encoding: {row['audio']}")
        wave, rate = sf.read(io.BytesIO(content), dtype="float32", always_2d=True)
        if wave.shape[1] != 1:
            raise TrainingError(f"Prepared training audio must be mono: {row['audio']}")
        wave = wave[:, 0]
        if not wave.size or not np.isfinite(wave).all() or np.max(np.abs(wave)) <= 1e-6:
            raise TrainingError(f"Prepared training audio is empty, silent, or non-finite: {row['audio']}")
        if not 0.25 <= len(wave) / rate <= 30:
            raise TrainingError("Training worker accepts clips of 0.25–30 seconds; the library enforces its stricter 8-second minimum.")
        if rate != sample_rate:
            divisor = math.gcd(int(rate), sample_rate)
            wave = resample_poly(wave, sample_rate // divisor, int(rate) // divisor).astype(np.float32)
        text_ids = core.text_tokenizer(row["text"])
        if not isinstance(text_ids, (list, tuple)) or not text_ids:
            raise TrainingError("The installed VoxCPM tokenizer returned no token IDs.")
        # Predict the exact padded patch count before calling the official packer;
        # its normal batch method silently truncates overlong samples.
        patches = math.ceil(len(wave) / packer.patch_len)
        length = len(text_ids) + patches + 2
        if length > job["max_length"]:
            raise TrainingError(f"Sample {index + 1} needs {length} tokens, above max_length={job['max_length']}. "
                                "Shorten its transcript/audio or choose a larger context; it was not truncated.")
        with torch.no_grad():
            packed = packer(
                audio_tokens=torch.from_numpy(np.ascontiguousarray(wave))[None, :],
                text_tokens=torch.tensor([text_ids], dtype=torch.int32),
                task_ids=torch.ones(1, dtype=torch.int32),
                dataset_ids=torch.zeros(1, dtype=torch.int32), is_prompts=[False],
            )
        packed = {key: packed[key].detach().cpu() for key in FORWARD_KEYS}
        if packed["text_tokens"].shape[1] != length or packed["labels"][0, -2].item() != 1:
            raise TrainingError("The official packer output does not match the expected untruncated sequence.")
        if packed["loss_mask"].sum().item() <= 0 or not torch.isfinite(packed["audio_feats"]).all():
            raise TrainingError("AudioVAE produced invalid training features.")
        samples.append(packed)
        report("phase", phase="encoding", message=f"Encoded {index + 1} of {len(rows)} local clips.",
               current=index + 1, total=len(rows), sequence_tokens=length)
    return samples


def train(job_path: Path, report: Callable[..., None] = emit) -> dict:
    from .offline import enforce_offline
    enforce_offline()
    started = time.perf_counter()
    job, rows = read_job(job_path)
    metadata = probe(Path(job["model_path"]), job["device"])
    report("phase", phase="loading", message="Loading the cached VoxCPM2 base for genuine LoRA training.", **metadata)
    import numpy as np
    import torch
    from safetensors.torch import save_file
    import voxcpm.model.voxcpm2 as implementation

    torch.set_num_threads(job["cpu_threads"])
    random.seed(job["seed"])
    np.random.seed(job["seed"])
    torch.manual_seed(job["seed"])
    lora_config = implementation.LoRAConfig(enable_lm=True, enable_dit=True, enable_proj=False,
                                           r=job["lora_rank"], alpha=job["lora_alpha"], dropout=0.0)
    # Public training loader retains FP32 base parameters but normally keeps a
    # BF16 config; make input/weight dtype consistent without editing cached files.
    picker = implementation.pick_runtime_dtype
    implementation.pick_runtime_dtype = lambda _device, _configured: "float32"
    try:
        core = implementation.VoxCPM2Model.from_local(job["model_path"], optimize=False,
                                                     training=True, device="cpu", lora_config=lora_config)
    finally:
        implementation.pick_runtime_dtype = picker
    core.config.max_length = job["max_length"]
    core.config.dtype = "float32"
    # Full-sequence training never reads the autoregressive inference KV cache.
    core.base_lm.kv_cache = None
    core.residual_lm.kv_cache = None
    trainable = [(name, param) for name, param in core.named_parameters() if param.requires_grad]
    if not trainable or any("lora_" not in name for name, _param in trainable):
        raise TrainingError("Base freeze check failed: only explicit LoRA parameters may be trainable.")
    initial = {name: param.detach().cpu().clone() for name, param in trainable}
    trainable_count = sum(param.numel() for _name, param in trainable)
    report("phase", phase="encoding", message="Encoding local recordings once with the frozen AudioVAE.",
           trainable_parameters=trainable_count, total_clips=len(rows))
    packer_class = _official_packer_class(implementation)
    packer = packer_class(1, job["max_length"], core.patch_size, core.feat_dim, core.audio_vae)
    samples = _prepare_samples(core, packer, rows, job, report)
    # Retain no VAE or inference cache allocation during the optimization loop.
    del packer
    del core.audio_vae
    core.device = job["device"]
    core.config.device = job["device"]
    core.to(device=job["device"], dtype=torch.float32).train()
    parameters = [param for _name, param in trainable]
    optimizer = torch.optim.AdamW(parameters, lr=job["learning_rate"], weight_decay=0.01)
    weights = [row["sampling_weight"] for row in rows]
    schedule = sample_indices(weights, job["steps"] * job["grad_accum_steps"], job["seed"])
    sampled_counts = Counter()
    sampled_clip_counts = Counter()
    loss_history = []
    report("phase", phase="training", message="Optimizing LoRA attention weights using diffusion and stop losses.",
           total_steps=job["steps"], device=job["device"], dtype="float32")
    optimization_started = time.perf_counter()
    for step in range(1, job["steps"] + 1):
        step_started = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        sums = {"loss_diff": 0.0, "loss_stop": 0.0}
        for _micro in range(job["grad_accum_steps"]):
            index = next(schedule)
            sampled_counts[str(rows[index].get("group", rows[index].get("portrayal", "unspecified")))] += 1
            sampled_clip_counts[str(index)] += 1
            batch = {name: tensor.to(job["device"]) for name, tensor in samples[index].items()}
            outputs = core(**batch, progress=(step - 1) / job["steps"], sample_generate=False)
            diff, stop = outputs["loss/diff"], outputs["loss/stop"]
            total_loss = (diff + stop) / job["grad_accum_steps"]
            if not torch.isfinite(total_loss).item():
                raise TrainingError(f"Non-finite training loss at step {step}; no adapter was published.")
            total_loss.backward()
            sums["loss_diff"] += diff.detach().item() / job["grad_accum_steps"]
            sums["loss_stop"] += stop.detach().item() / job["grad_accum_steps"]
            del outputs, total_loss, diff, stop, batch
        grad_norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
        if not math.isfinite(float(grad_norm)):
            raise TrainingError("Training produced a non-finite gradient; no adapter was published.")
        if float(grad_norm) <= 0:
            raise TrainingError("Training produced no gradient. No adapter was published.")
        optimizer.step()
        metrics = {"step": step, "total_steps": job["steps"], **sums,
                   "grad_norm": float(grad_norm), "step_seconds": time.perf_counter() - step_started,
                   "elapsed_seconds": time.perf_counter() - started,
                   "optimization_seconds": time.perf_counter() - optimization_started}
        loss_history.append(metrics)
        report("progress", **metrics)
    final_state = {name: param.detach().cpu().contiguous() for name, param in trainable}
    if not all(torch.isfinite(value).all().item() for value in final_state.values()):
        raise TrainingError("Training produced non-finite adapter weights; no adapter was published.")
    changed = sum(not torch.equal(initial[name], value) for name, value in final_state.items())
    changed_b = sum("lora_B" in name and not torch.equal(initial[name], value)
                    for name, value in final_state.items())
    # B starts at zero. Its update proves gradient flow; weight decay alone can
    # change random-initialized A and would not establish genuine learning.
    if not changed or not changed_b:
        raise TrainingError("No zero-initialized LoRA B tensor changed. This is not a successful training result.")
    delta_squared = sum(float((value - initial[name]).square().sum()) for name, value in final_state.items())
    output = Path(job["output_dir"])
    staging = output.with_name(f".{output.name}.partial-{os.getpid()}")
    staging.mkdir(parents=True, exist_ok=False)
    report("phase", phase="saving", message="Saving the trained adapter without modifying the base model.")
    weights_path = staging / "lora_weights.safetensors"
    save_file(final_state, str(weights_path), metadata={"format": "pt", "base_model": job["model_path"]})
    lora_json = {"base_model": job["model_path"], "lora_config": lora_config.model_dump()}
    (staging / "lora_config.json").write_text(json.dumps(lora_json, indent=2), encoding="utf-8")
    artifact = {
        "schema_version": 1, "status": "complete", "model_id": "voxcpm2",
        "technical_smoke": job.get("technical_smoke") is True,
        "model_path": job["model_path"], "lora_config": lora_config.model_dump(),
        "weights_path": "lora_weights.safetensors", "weights_sha256": _sha256(weights_path),
        "profile_name": str(job.get("profile_name", "Local trained voice")),
        "steps_completed": job["steps"], "completed_at": datetime.now(timezone.utc).isoformat(),
        "dataset_sha256": job["dataset_sha256"], "dataset_count": len(rows),
        "dataset": rows, "sampled_counts": dict(sampled_counts), "sampled_clip_counts": dict(sampled_clip_counts),
        "expected_sampling_probabilities": [weight / sum(weights) for weight in weights],
        "sampling_policy": "Every selected clip once in a seeded shuffled first pass; weighted draws afterward.",
        "trainable_parameters": trainable_count, "changed_lora_tensors": changed,
        "changed_lora_b_tensors": changed_b,
        "lora_delta_l2": math.sqrt(delta_squared), "loss_history": loss_history,
        "base_model": metadata, "training_settings": {key: job[key] for key in
            ("device", "steps", "learning_rate", "lora_rank", "lora_alpha", "seed", "max_length", "grad_accum_steps", "cpu_threads")},
        "elapsed_seconds": time.perf_counter() - started,
        "sample_blend_note": "Sampling weights govern draws after the mandatory first pass, not a guaranteed acoustic identity blend.",
        "quality_status": "Requires listening on held-out text; finite loss and changed weights are technical checks only.",
    }
    (staging / "artifact.json").write_text(json.dumps(artifact, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    if output.exists():
        raise TrainingError("Adapter output appeared during training; existing artifacts were not overwritten.")
    # Same-volume directory rename makes a complete adapter visible all at once.
    staging.rename(output)
    report("completed", artifact_path=str(output / "artifact.json"), adapter_path=str(output),
           steps=job["steps"], changed_lora_tensors=changed, elapsed_seconds=artifact["elapsed_seconds"])
    return artifact


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", type=Path)
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args(argv)
    try:
        # Libraries sometimes print model details to stdout; reserve it for JSONL.
        with redirect_stdout(sys.stderr):
            if args.probe:
                if not args.model or args.job:
                    raise TrainingError("Use --probe --model LOCAL_PATH --device cpu|cuda.")
                result = probe(args.model, args.device)
                emit("probe", ok=True, **result)
            elif args.job:
                train(args.job)
            else:
                raise TrainingError("Provide --job job.json, or --probe --model LOCAL_PATH.")
        return 0
    except Exception as exc:
        traceback.print_exc(file=sys.stderr)
        emit("error", message=str(exc), error_type=type(exc).__name__)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
