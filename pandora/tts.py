"""Local TTS adapters. Heavy model packages are imported only on engine creation.

The worker must install its network guard before calling ``create_engine``.
No adapter downloads models, examples, tokenizers, or reference recordings.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import ipaddress
import json
import os
from pathlib import Path
import re
import random
import sys
import time
from threading import Event
from typing import Iterator, Protocol
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

import numpy as np


class TTSSetupError(RuntimeError):
    """An actionable model, dependency, or local service setup failure."""


def _speech_setup_hint():
    return ('Run bash Pandora.command speech; select .venv-kokoro/bin/python and CPU speech.'
            if sys.platform == 'darwin' else
            'Run Pandora.cmd and choose Speech; select .venv-kokoro/Scripts/python.exe for live speech.')


@dataclass(frozen=True)
class AudioChunk:
    samples: np.ndarray
    sample_rate: int


class TTSEngine(Protocol):
    mode_note: str

    def stream(self, text: str, settings: dict, cancel: Event) -> Iterator[AudioChunk]: ...


MODE_NOTES = {
    "voxcpm2": "Native audio streaming; voice design, controllable cloning, and continuation cloning.",
    "cosyvoice3": "Native audio streaming; reference voice required; natural-language style instructions supported.",
    "qwen3_tts": "Sentence-buffered audio: the official Python Base API returns a whole waveform. Reference voice required; Base does not support voice-design or style instructions.",
    "zonos2": "Native PCM streaming from a separately started local ZONOS2 server. Select/upload a voice in that server; free-form voice descriptions are not supported by this adapter.",
    "kokoro": "Fast local English stock voice; sentence audio at 24kHz. This voice does not clone recordings or use VoxCPM training adapters.",
}


def _offline() -> None:
    # Set before any of the optional packages imports huggingface_hub.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"


def _local_path(value: str | Path, *, directory: bool, label: str) -> Path:
    raw = str(value).strip()
    if not raw or "://" in raw or raw.startswith(("\\\\", "//")):
        raise TTSSetupError(f"{label} must be an existing local {'directory' if directory else 'file'}.")
    path = Path(raw).expanduser().resolve()
    if not (path.is_dir() if directory else path.is_file()):
        raise TTSSetupError(f"{label} is missing: {path}. Install or select the local assets first; inference never downloads them.")
    return path


def _reference(settings: dict, *, required: bool = False) -> str | None:
    value = settings.get("reference_path", "")
    if not value:
        if required:
            raise TTSSetupError("This model needs a local reference recording. Select one in the voice library first.")
        return None
    return str(_local_path(value, directory=False, label="Reference audio"))


def _device(settings: dict) -> str:
    value = str(settings.get("device", "cpu"))
    if value == "cpu" or value == "cuda" or (value.startswith("cuda:") and value[5:].isdigit()):
        return value
    raise TTSSetupError("TTS device must be cpu, cuda, or cuda:N.")


def _synthesis_seed(settings: dict) -> int:
    """Fixed synthesis noise unless an explicit, bounded seed is supplied."""
    seed = settings.get("seed", 0)
    if seed is None:  # Legacy callers omitted the optional seed with None.
        seed = 0
    if type(seed) is not int or not 0 <= seed < 2 ** 31:
        raise TTSSetupError("Voice seed must be a nonnegative 31-bit integer.")
    return seed


def _seed_synthesis(settings: dict, torch_module=None) -> None:
    """Seed local backend generators in the sequential, isolated TTS worker.

    Fixed noise does not promise identical GPU floating-point results across
    devices or backend versions. No deterministic-kernel/performance flags change.
    """
    seed = _synthesis_seed(settings)
    if torch_module is None:
        import torch as torch_module
    random.seed(seed)
    np.random.seed(seed)
    torch_module.manual_seed(seed)


def _chunk(samples, rate: int) -> AudioChunk:
    if hasattr(samples, "detach"):
        samples = samples.detach().float().cpu().numpy()
    array = np.asarray(samples, dtype=np.float32).squeeze()
    if array.ndim == 0:
        array = array.reshape(1)
    if array.ndim != 1 or not np.isfinite(array).all():
        raise RuntimeError("TTS backend returned invalid mono audio.")
    if int(rate) <= 0:
        raise RuntimeError("TTS backend returned an invalid sample rate.")
    return AudioChunk(np.ascontiguousarray(array), int(rate))


def _fold_vae_weight_norm(vae) -> int:
    """Materialize fixed eval weights in memory, preserving checkpoint files.

    The installed VoxCPM AudioVAE uses legacy weight_norm pre-hooks. Its frozen
    weights need not be normalized again for every 160ms synthesis patch.
    """
    if vae.training:
        raise TTSSetupError("AudioVAE weight-norm folding is allowed only in evaluation mode.")
    import torch
    count = 0
    with torch.no_grad():
        for module in vae.modules():
            if any(type(hook).__name__ == "WeightNorm" for hook in module._forward_pre_hooks.values()):
                torch.nn.utils.remove_weight_norm(module)
                count += 1
    return count


def _merge_lora_for_inference(model, *, row_chunk_size: int = 256) -> int:
    """Fuse an already validated LoRA into an evaluation-only, resident model.

    Stage merged tensors on CPU before touching the live weights. FP32 row
    chunks bound temporary arithmetic storage; the staged result uses the
    original dtype. Fusion changes floating-point operation order, so it is
    mathematically equivalent but not promised to produce bitwise-equal PCM.
    Cached base/adapter files are never opened or written by this function.
    """
    if model.training:
        raise TTSSetupError("LoRA fusion is allowed only in evaluation mode.")
    if type(row_chunk_size) is not int or row_chunk_size < 1:
        raise TTSSetupError("LoRA fusion row chunk size must be a positive integer.")
    import torch
    from voxcpm.modules.layers.lora import LoRALinear

    candidates = [(name, module) for name, module in model.named_modules()
                  if isinstance(module, LoRALinear)]
    if not candidates:
        return 0
    # Reusing the existing parameter avoids a second set of GPU weights, but
    # must not mutate an unrelated layer that aliases an adapted weight.
    references = {}
    for _name, parameter in model.named_parameters(remove_duplicate=False):
        references[parameter.data_ptr()] = references.get(parameter.data_ptr(), 0) + 1
    prepared = []
    for name, module in candidates:
        if not name or module.training or module.dropout.training:
            raise TTSSetupError("Every LoRA layer must be a child in evaluation mode before fusion.")
        weight, a, b = module.weight, module.lora_A, module.lora_B
        if module.r <= 0 or a is None or b is None:
            raise TTSSetupError(f"LoRA fusion requires loaded positive-rank matrices: {name}")
        if (tuple(weight.shape), tuple(a.shape), tuple(b.shape)) != (
                (module.out_features, module.in_features),
                (module.r, module.in_features), (module.out_features, module.r)):
            raise TTSSetupError(f"LoRA fusion parameter shapes do not match: {name}")
        if (not weight.is_floating_point() or weight.dtype != a.dtype or weight.dtype != b.dtype
                or weight.device != a.device or weight.device != b.device):
            raise TTSSetupError(f"LoRA fusion parameter device/precision mismatch: {name}")
        if references.get(weight.data_ptr()) != 1:
            raise TTSSetupError(f"LoRA fusion does not support shared adapted weights: {name}")
        a_cpu = a.detach().to(device="cpu", dtype=torch.float32)
        b_cpu = b.detach().to(device="cpu", dtype=torch.float32)
        scale = module.scaling.detach().to(device="cpu", dtype=torch.float32)
        if scale.numel() != 1 or not torch.isfinite(scale).all() or not torch.isfinite(a_cpu).all() or not torch.isfinite(b_cpu).all():
            raise TTSSetupError(f"LoRA fusion parameters must be finite: {name}")
        prepared.append((name, module, a_cpu, b_cpu, float(scale.item())))

    staged = []
    with torch.no_grad():
        for name, module, a_cpu, b_cpu, scale in prepared:
            source = module.weight.detach().to(device="cpu", copy=True)
            merged = torch.empty_like(source)
            for start in range(0, module.out_features, row_chunk_size):
                end = min(start + row_chunk_size, module.out_features)
                value = source[start:end].float() + (b_cpu[start:end] @ a_cpu) * scale
                value = value.to(dtype=source.dtype)
                if not torch.isfinite(value).all():
                    raise TTSSetupError(f"LoRA fusion produced nonfinite inference weights: {name}")
                merged[start:end].copy_(value)
            staged.append((name, module, merged))
        # All mathematical validation succeeds before any live module changes.
        for name, module, merged in staged:
            replacement = torch.nn.Linear(module.in_features, module.out_features,
                                          bias=module.bias is not None,
                                          device="meta", dtype=module.weight.dtype)
            replacement.weight = module.weight
            replacement.bias = module.bias
            replacement.weight.copy_(merged)
            replacement.eval().requires_grad_(False)
            parent_name, _, child_name = name.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            setattr(parent, child_name, replacement)
    return len(staged)


class _KVTrimHandle:
    """Reversible, instance-local cache views for a single inference engine."""
    def __init__(self):
        self._patched = []
        self.stats = {"calls": 0, "trimmed_calls": 0, "unused_slots_omitted": 0}

    @property
    def count(self):
        return len(self._patched)

    def restore(self):
        for cache, wrapper, previous in reversed(self._patched):
            if cache.get_layer_cache is wrapper:
                if previous is None:
                    del cache.get_layer_cache
                else:
                    cache.get_layer_cache = previous
                del cache._pandora_trimmed_get_layer_cache
        self._patched.clear()


def _trim_voxcpm_kv_cache(core) -> _KVTrimHandle:
    """Avoid attention over unused static-cache slots; no upstream-file edits.

    VoxCPM calls StaticKVCache.step() before each forward_step, so its CPU
    current_length already includes the position being written. Returning only
    that prefix preserves the existing write, mask and attention logic. Cache
    fill/reset remains upstream-owned and the views follow its length on every
    call. Zero-length caches retain their original view until prefill/step.
    """
    from types import MethodType
    if core.training:
        raise TTSSetupError("KV cache trimming is allowed only in evaluation mode.")
    caches = []
    for name in ("base_lm", "residual_lm"):
        model = getattr(core, name, None)
        cache = getattr(model, "kv_cache", None)
        if model is None or model.training or cache is None:
            raise TTSSetupError("KV cache trimming requires both prepared evaluation-only language-model caches.")
        tensor = getattr(cache, "kv_cache", None)
        capacity, length = getattr(cache, "max_length", None), getattr(cache, "current_length", None)
        if (not callable(getattr(cache, "get_layer_cache", None)) or tensor is None
                or len(tensor.shape) != 6 or tensor.shape[0] != 2
                or type(capacity) is not int or capacity < 1 or tensor.shape[-2] != capacity
                or type(length) is not int or not 0 <= length <= capacity):
            raise TTSSetupError(f"Unsupported or invalid {name} static KV cache.")
        caches.append(cache)
    handle = _KVTrimHandle()
    for cache in caches:
        if hasattr(cache, "_pandora_trimmed_get_layer_cache"):
            continue
        original = cache.get_layer_cache
        previous = cache.__dict__.get("get_layer_cache")
        def active_cache(self, layer_index, _original=original):
            key, value = _original(layer_index)
            length = self.current_length
            capacity = key.shape[-2]
            if type(length) is not int or not 0 <= length <= capacity or value.shape != key.shape:
                raise TTSSetupError("Static KV cache length/shape changed outside the supported inference contract.")
            handle.stats["calls"] += 1
            if 0 < length < capacity:
                handle.stats["trimmed_calls"] += 1
                handle.stats["unused_slots_omitted"] += capacity - length
                return key[..., :length, :], value[..., :length, :]
            return key, value
        wrapper = MethodType(active_cache, cache)
        cache.get_layer_cache = wrapper
        cache._pandora_trimmed_get_layer_cache = wrapper
        handle._patched.append((cache, wrapper, previous))
    return handle


class _AttributeOverlay:
    """A local module view; never modifies Torch's global module objects."""
    def __init__(self, original, **overrides):
        self._original, self._overrides = original, overrides

    def __getattr__(self, name):
        if name in self._overrides:
            return self._overrides[name]
        return getattr(self._original, name)


class _VoxCPMEfficientAttention:
    """Scope expanded CUDA GQA to this engine's original attention methods.

    Unchanged Python method bytecode receives a private Torch module view whose
    SDPA call expands K/V heads and requires the efficient CUDA backend. The
    global Torch function and all other model instances remain untouched.
    Instance methods are restored when the inference generator exits/closes.
    """
    def __init__(self, core):
        from types import FunctionType, MethodType
        import torch
        from torch.nn.attention import SDPBackend, sdpa_kernel
        from voxcpm.modules.minicpm4.model import MiniCPMAttention
        if core.training:
            raise TTSSetupError("Efficient attention is allowed only in evaluation mode.")
        original_sdpa = torch.nn.functional.scaled_dot_product_attention
        self.statistics = {"expanded_calls": 0, "passthrough_calls": 0,
                           "forced_efficient_calls": 0, "failed_calls": 0}
        self._active = False
        self._entries = []

        def attention(query, key, value, attn_mask=None, dropout_p=0.0,
                      is_causal=False, *, scale=None, enable_gqa=False):
            eligible = (enable_gqa and query.is_cuda and key.is_cuda and value.is_cuda
                        and query.ndim >= 3 and key.ndim >= 3 and value.ndim >= 3)
            if eligible:
                q_heads, k_heads, v_heads = query.shape[-3], key.shape[-3], value.shape[-3]
                eligible = k_heads > 0 and k_heads == v_heads and q_heads > 0 and q_heads % k_heads == 0
            arguments = dict(attn_mask=attn_mask, dropout_p=dropout_p,
                             is_causal=is_causal, scale=scale, enable_gqa=enable_gqa)
            if not eligible:
                self.statistics["passthrough_calls"] += 1
                return original_sdpa(query, key, value, **arguments)
            self.statistics["expanded_calls"] += 1
            try:
                repeats = q_heads // k_heads
                expanded_key = key.repeat_interleave(repeats, dim=-3) if repeats > 1 else key
                expanded_value = value.repeat_interleave(repeats, dim=-3) if repeats > 1 else value
                arguments["enable_gqa"] = False
                self.statistics["forced_efficient_calls"] += 1
                with sdpa_kernel(backends=[SDPBackend.EFFICIENT_ATTENTION]):
                    return original_sdpa(query, expanded_key, expanded_value, **arguments)
            except Exception as exc:
                self.statistics["failed_calls"] += 1
                raise TTSSetupError(
                    "Efficient VoxCPM attention is unavailable for this CUDA call. "
                    "Disable the efficient-attention option to use the original backend."
                ) from exc

        functional = _AttributeOverlay(torch.nn.functional, scaled_dot_product_attention=attention)
        local_torch = _AttributeOverlay(torch, nn=_AttributeOverlay(torch.nn, functional=functional))
        for module in core.modules():
            if not isinstance(module, MiniCPMAttention):
                continue
            if module.training:
                raise TTSSetupError("Every VoxCPM attention layer must be in evaluation mode.")
            for name in ("forward", "forward_step"):
                method = getattr(module, name)
                function = getattr(method, "__func__", None)
                if not isinstance(function, FunctionType) or function.__globals__.get("torch") is not torch:
                    raise TTSSetupError("Efficient attention requires the original uncompiled VoxCPM attention methods.")
                scoped = FunctionType(function.__code__, function.__globals__ | {"torch": local_torch},
                                      name=function.__name__, argdefs=function.__defaults__,
                                      closure=function.__closure__)
                scoped.__kwdefaults__ = function.__kwdefaults__
                scoped.__annotations__ = function.__annotations__
                scoped.__qualname__, scoped.__module__ = function.__qualname__, function.__module__
                self._entries.append((module, name, module.__dict__.get(name), function,
                                      MethodType(scoped, module)))
        if not self._entries:
            raise TTSSetupError("The installed VoxCPM model has no supported MiniCPM attention layers.")
        self.count = len(self._entries) // 2

    def __enter__(self):
        if self._active:
            raise TTSSetupError("Concurrent inference on the same VoxCPM engine is not supported.")
        for module, name, _previous, function, _scoped in self._entries:
            if getattr(getattr(module, name), "__func__", None) is not function:
                raise TTSSetupError("VoxCPM attention methods changed outside the supported inference context.")
        for module, name, _previous, _function, scoped in self._entries:
            setattr(module, name, scoped)
        self._active = True
        return self

    def __exit__(self, *_exc):
        changed = False
        for module, name, previous, _function, scoped in reversed(self._entries):
            if module.__dict__.get(name) is not scoped:
                changed = True
                continue
            if previous is None:
                delattr(module, name)
            else:
                setattr(module, name, previous)
        self._active = False
        if changed:
            raise TTSSetupError("Another caller changed scoped VoxCPM attention methods; its replacement was preserved.")
        return False


def _offload_voxcpm_embedding(core):
    """Keep the prompt-only lookup table resident in RAM, with exact lookups."""
    import torch
    embedding = core.base_lm.embed_tokens
    if core.training or embedding.training or type(embedding) is not torch.nn.Embedding or embedding.max_norm is not None:
        raise TTSSetupError("CPU prompt embeddings require an unmodified evaluation-only embedding table.")
    if sum(parameter is embedding.weight for _, parameter in core.named_parameters(remove_duplicate=False)) != 1:
        raise TTSSetupError("CPU prompt embedding cannot move a shared weight.")
    released = embedding.weight.numel() * embedding.weight.element_size() if embedding.weight.is_cuda else 0
    class CPUEmbedding(torch.nn.Module):
        def __init__(self, source):
            super().__init__()
            self.embedding = source.to("cpu")
            self.eval()

        def forward(self, indices):
            if self.training or self.embedding.training:
                raise TTSSetupError("CPU prompt embeddings are inference-only.")
            return self.embedding(indices.to("cpu")).to(indices.device)
    core.base_lm.embed_tokens = CPUEmbedding(embedding)
    return released


def _compact_voxcpm_rope(core, capacity):
    """Trim exact lookup values; rehydrate before any longer full-sequence call.

    Autoregressive positions are bounded by each model's existing KV cache.
    Full-sequence calls can be longer (including reference prefill), so their
    hook restores the original values rather than silently limiting context.
    """
    import torch
    if core.training or type(capacity) is not int or capacity < 512:
        raise TTSSetupError("RoPE compaction requires evaluation mode and a valid context capacity.")
    released = 0
    for model in core.modules():
        rope = getattr(model, "rope_emb", None)
        if rope is None or hasattr(model, "_pandora_rope_backup"):
            continue
        cosine, sine = getattr(rope, "cos_cached", None), getattr(rope, "sin_cached", None)
        if not isinstance(cosine, torch.Tensor) or not isinstance(sine, torch.Tensor) or cosine.shape != sine.shape or cosine.ndim != 2:
            raise TTSSetupError("Unsupported RoPE cache layout.")
        cache = getattr(model, "kv_cache", None)
        if cache is not None and cache.max_length > capacity:
            raise TTSSetupError("RoPE capacity cannot be smaller than the live KV cache.")
        if len(cosine) <= capacity:
            continue
        original_length = getattr(rope, "max_seq_len_cached", len(cosine))
        backup = (cosine.detach().to("cpu", copy=True), sine.detach().to("cpu", copy=True), original_length)
        released += (len(cosine)-capacity) * cosine.shape[1] * cosine.element_size() * 2 if cosine.is_cuda else 0
        rope.cos_cached, rope.sin_cached = cosine[:capacity].clone(), sine[:capacity].clone()
        rope.max_seq_len_cached = capacity
        model._pandora_rope_backup = backup
        def ensure_length(module, args, kwargs, _rope=rope, _capacity=capacity):
            inputs = args[0] if args else kwargs.get("inputs_embeds")
            if inputs is None or inputs.ndim < 2:
                return
            saved = getattr(module, "_pandora_rope_backup", None)
            if saved is not None and inputs.shape[1] > _capacity:
                device = _rope.cos_cached.device
                _rope.cos_cached, _rope.sin_cached = saved[0].to(device), saved[1].to(device)
                _rope.max_seq_len_cached = saved[2]
                del module._pandora_rope_backup
        model.register_forward_pre_hook(ensure_length, with_kwargs=True)
    return released


class _VoxCPMEstimatorGraph:
    """One bounded CUDA graph for an evaluation-only diffusion estimator.

    The random diffusion noise is created upstream on every step. All five
    conditioning/input tensors are copied before each replay; outputs are
    cloned before returning so a later replay cannot overwrite a caller's data.
    Unsupported signatures or capture failures continue through eager inference.
    """
    def __init__(self, estimator, *, reserve_bytes=384 * 1024**2, budget_bytes=64 * 1024**2):
        if estimator.training or any(module.training for module in estimator.modules()):
            raise TTSSetupError("Diffusion CUDA graphs require evaluation-only modules.")
        self.estimator = estimator
        self.original = estimator.forward
        self.previous = estimator.__dict__.get("forward")
        self.wrapper = self.forward
        self.reserve_bytes, self.budget_bytes = reserve_bytes, budget_bytes
        self.signature = self.graph = self.inputs = self.output = None
        self.disabled = False
        self.statistics = {"captures": 0, "replays": 0, "eager_calls": 0,
                           "fallback_calls": 0, "disabled_reason": None}
        estimator.forward = self.wrapper

    def restore(self):
        if self.estimator.__dict__.get("forward") is self.wrapper:
            if self.previous is None:
                del self.estimator.forward
            else:
                self.estimator.forward = self.previous
        self.graph = self.inputs = self.output = self.signature = None

    @staticmethod
    def _signature(values):
        import torch
        if len(values) != 5 or any(not isinstance(value, torch.Tensor) or not value.is_cuda
                                    or not value.is_floating_point() for value in values):
            return None
        devices = {value.device for value in values}
        if len(devices) != 1:
            return None
        return tuple((tuple(value.shape), value.dtype, value.device) for value in values)

    def _disable(self, reason):
        self.disabled = True
        self.statistics["disabled_reason"] = str(reason)[:300]
        self.graph = self.inputs = self.output = self.signature = None

    def forward(self, *values, **kwargs):
        import torch
        if kwargs or self.disabled or self.estimator.training:
            self.statistics["eager_calls"] += 1
            return self.original(*values, **kwargs)
        signature = self._signature(values)
        if signature is None or (self.signature is not None and signature != self.signature):
            self.statistics["fallback_calls"] += 1
            return self.original(*values)
        if self.graph is None:
            # Eager output is also the safe fallback for this first invocation.
            expected = self.original(*values)
            device = values[0].device
            # Release only unused allocator blocks left by model loading/eager
            # warmup. Resident weights, KV caches and current inputs stay live.
            torch.cuda.empty_cache()
            free_before, _ = torch.cuda.mem_get_info(device)
            self.statistics["free_before_capture_bytes"] = free_before
            if free_before < self.reserve_bytes + self.budget_bytes:
                self._disable("Insufficient free VRAM for bounded graph capture plus ASR reserve")
                return expected
            allocated_before = torch.cuda.memory_allocated(device)
            reserved_before = torch.cuda.memory_reserved(device)
            begin = time.perf_counter()
            graph = inputs = output = None
            try:
                inputs = tuple(value.detach().clone() for value in values)
                stream = torch.cuda.Stream(device=device)
                stream.wait_stream(torch.cuda.current_stream(device))
                # Warm/capture must not advance the RNG that creates fresh
                # diffusion noise in the caller, even if an upstream op changes.
                with torch.random.fork_rng(devices=[device.index]):
                    with torch.cuda.stream(stream):
                        for _ in range(3):
                            self.original(*inputs)
                    torch.cuda.current_stream(device).wait_stream(stream)
                    torch.cuda.synchronize(device)
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=stream):
                        output = self.original(*inputs)
                torch.cuda.current_stream(device).wait_stream(stream)
                graph.replay()
                torch.cuda.synchronize(device)
                extra = max(0, torch.cuda.memory_reserved(device)-reserved_before)
                free_after, _ = torch.cuda.mem_get_info(device)
                self.statistics.update(capture_seconds=time.perf_counter()-begin,
                    extra_allocated_bytes=max(0, torch.cuda.memory_allocated(device)-allocated_before),
                    extra_reserved_bytes=extra, free_after_capture_bytes=free_after)
                if extra > self.budget_bytes or free_after < self.reserve_bytes:
                    raise RuntimeError("CUDA graph exceeds its VRAM budget or ASR reserve")
                if (not isinstance(output, torch.Tensor) or output.shape != expected.shape
                        or not torch.isfinite(output).all()
                        or not torch.allclose(output, expected, atol=2e-4, rtol=2e-3)):
                    raise RuntimeError("CUDA graph output does not match eager estimator")
                self.graph, self.inputs, self.output, self.signature = graph, inputs, output, signature
                self.statistics["captures"] += 1
                # Return the actual eager result on capture, preserving the
                # caller's initial numerical path even with harmless tolerance.
                return expected
            except Exception as exc:
                self._disable(exc)
                graph = inputs = output = None
                import gc
                gc.collect()
                try:
                    torch.cuda.empty_cache()
                except RuntimeError:
                    pass
                self.statistics["fallback_calls"] += 1
                return expected
        try:
            for destination, value in zip(self.inputs, values):
                destination.copy_(value)
            self.graph.replay()
            result = self.output.clone()
            self.statistics["replays"] += 1
            return result
        except RuntimeError as exc:
            # An external CUDA client can consume VRAM after warmup. Release
            # only this instance's graph and retry the current fresh inputs.
            self._disable(exc)
            import gc
            gc.collect()
            try:
                torch.cuda.empty_cache()
            except RuntimeError:
                pass
            self.statistics["fallback_calls"] += 1
            return self.original(*values)


class VoxCPMEngine:
    mode_note = MODE_NOTES["voxcpm2"]

    def __init__(self, model_path: Path, settings: dict):
        context_tokens = settings.get("voxcpm_context_tokens")
        fold_vae = settings.get("voxcpm_fold_vae", False)
        merge_lora = settings.get("voxcpm_merge_lora", False)
        trim_kv = settings.get("voxcpm_trim_kv", False)
        efficient_attention = settings.get("voxcpm_efficient_attention", False)
        compact_memory = settings.get("voxcpm_compact_memory", False)
        cuda_graph = settings.get("voxcpm_cuda_graph", False)
        if type(compact_memory) is not bool or type(cuda_graph) is not bool:
            raise TTSSetupError("VoxCPM memory compaction and CUDA graph options must be booleans.")
        if type(fold_vae) is not bool:
            raise TTSSetupError("voxcpm_fold_vae must be a boolean.")
        if type(merge_lora) is not bool:
            raise TTSSetupError("voxcpm_merge_lora must be a boolean.")
        if type(trim_kv) is not bool:
            raise TTSSetupError("voxcpm_trim_kv must be a boolean.")
        if type(efficient_attention) is not bool:
            raise TTSSetupError("voxcpm_efficient_attention must be a boolean.")
        if context_tokens is not None and (
            isinstance(context_tokens, bool) or not isinstance(context_tokens, int)
            or not 512 <= context_tokens <= 8192
        ):
            raise TTSSetupError("voxcpm_context_tokens must be an integer from 512 to 8192, or omitted to preserve the model default.")
        try:
            from voxcpm import VoxCPM
        except ImportError as exc:
            raise TTSSetupError("Configure a compatible isolated VoxCPM runtime in Models. For the recommended stock voice, use Pandora.cmd and choose Speech; see README.md.") from exc
        device = _device(settings)
        # Upstream has no public dtype argument and otherwise retains checkpoint
        # bf16 even on GTX 1660. Override only the construction-time helper in
        # this single-model worker; never edit the immutable downloaded config.
        implementation = sys.modules.get("voxcpm.model.voxcpm2")
        picker = getattr(implementation, "pick_runtime_dtype", None)
        if picker is None:
            raise TTSSetupError("Install a current VoxCPM2 release with explicit device support (pick_runtime_dtype). This version cannot safely select CPU/GTX precision.")
        def runtime_dtype(runtime_device, configured):
            if runtime_device == "cpu":
                return "float32"
            if str(runtime_device).startswith("cuda"):
                return "float16"
            return picker(runtime_device, configured)
        implementation.pick_runtime_dtype = runtime_dtype
        merged_lora = 0
        try:
            adapter = None
            lora_kwargs = {}
            if settings.get("voxcpm_adapter_path"):
                from .voice_profiles import validate_adapter
                from voxcpm.model.voxcpm2 import LoRAConfig
                adapter = validate_adapter(settings["voxcpm_adapter_path"], model_path)
                if settings.get("voxcpm_adapter_sha256") and settings["voxcpm_adapter_sha256"] != adapter["artifact_sha256"]:
                    raise TTSSetupError("The selected trained voice changed. Select the completed profile again.")
                lora_kwargs["lora_config"] = LoRAConfig(**adapter["lora_config"])
            self.model = VoxCPM.from_pretrained(
                str(model_path), local_files_only=True, load_denoiser=False,
                optimize=False, device=device, **lora_kwargs,
            )
            if adapter:
                from safetensors import safe_open
                expected = {name: tuple(param.shape) for name, param in self.model.tts_model.named_parameters()
                            if "lora_A" in name or "lora_B" in name}
                with safe_open(adapter["weights_file"], framework="pt", device="cpu") as tensors:
                    if set(tensors.keys()) != set(expected):
                        raise TTSSetupError("Trained voice parameter keys do not match this model/configuration.")
                    for name, shape in expected.items():
                        if tuple(tensors.get_slice(name).get_shape()) != shape:
                            raise TTSSetupError("Trained voice parameter shapes do not match this base model.")
                loaded, skipped = self.model.tts_model.load_lora_weights(adapter["weights_file"])
                if skipped or set(loaded) != set(expected):
                    raise TTSSetupError("The trained voice could not be loaded completely.")
                if merge_lora:
                    merged_lora = _merge_lora_for_inference(self.model.tts_model)
        finally:
            implementation.pick_runtime_dtype = picker
        if not hasattr(self.model, "generate_streaming"):
            raise TTSSetupError("The installed VoxCPM is too old: install a VoxCPM2-compatible release with generate_streaming.")
        self._prompt_cache_key = None
        self._prompt_cache = None
        self._prepared_signature = None
        self.optimizations = {"vae_weight_norm_folded": 0, "lora_merged": merged_lora,
                              "kv_cache_trimmed": 0, "efficient_attention_modules": 0}
        self._kv_trim_handle = None
        self._efficient_attention = None
        self._estimator_graph = None
        if context_tokens is not None:
            import torch
            core = self.model.tts_model
            # Experimental opt-in for short voice turns on constrained GPUs.
            # Resize live KV buffers only; the cached model config stays intact.
            # Long text/reference prompts must still fit this smaller window.
            dtype = getattr(torch, core.config.dtype)
            core.base_lm.setup_cache(1, context_tokens, core.device, dtype)
            core.residual_lm.setup_cache(1, context_tokens, core.device, dtype)
            core.config.max_length = context_tokens
            if str(core.device).startswith("cuda"):
                torch.cuda.empty_cache()
        if fold_vae and device.startswith("cuda"):
            import torch
            self.optimizations["vae_weight_norm_folded"] = _fold_vae_weight_norm(self.model.tts_model.audio_vae)
            torch.cuda.empty_cache()
        if trim_kv:
            self._kv_trim_handle = _trim_voxcpm_kv_cache(self.model.tts_model)
            self.optimizations["kv_cache_trimmed"] = self._kv_trim_handle.count
        if efficient_attention:
            self._efficient_attention = _VoxCPMEfficientAttention(self.model.tts_model)
            self.optimizations["efficient_attention_modules"] = self._efficient_attention.count
            self.optimizations["efficient_attention"] = self._efficient_attention.statistics
        if compact_memory and device.startswith("cuda"):
            import torch
            core = self.model.tts_model
            self.optimizations["embedding_cpu_bytes"] = _offload_voxcpm_embedding(core)
            self.optimizations["rope_gpu_bytes_released"] = _compact_voxcpm_rope(core, core.base_lm.kv_cache.max_length)
            torch.cuda.empty_cache()
        if cuda_graph and device.startswith("cuda"):
            self._estimator_graph = _VoxCPMEstimatorGraph(self.model.tts_model.feat_decoder.estimator)
            self.optimizations["estimator_graph"] = self._estimator_graph.statistics

    def prepare(self, settings: dict, cancel: Event) -> dict:
        """Warm the selected local voice and discard audio; never play it.

        One patch initializes inference kernels and the selected reference cache.
        Closing the generator also exits the upstream inference-mode/VAE context.
        """
        reference = _reference(settings)
        digest = None
        if reference:
            with open(reference, "rb") as source:
                digest = hashlib.file_digest(source, "sha256").hexdigest()
        signature = (digest, settings.get("voice_mode"), settings.get("reference_text"),
                     settings.get("voice_description"), settings.get("cfg_value"),
                     settings.get("inference_steps"), settings.get("seed"))
        if signature == getattr(self, "_prepared_signature", None):
            return {"warmup_performed": False, "reused": True,
                    "optimizations": getattr(self, "optimizations", {})}
        if cancel.is_set():
            return {"warmup_performed": False, "cancelled": True}
        started = time.perf_counter()
        stream = self.stream("Ready.", settings, cancel)
        try:
            chunk = next(stream, None)
        finally:
            stream.close()
        if chunk is None:
            if cancel.is_set():
                return {"warmup_performed": False, "cancelled": True}
            raise TTSSetupError("The voice warmup returned no audio.")
        self._prepared_signature = signature
        return {"warmup_performed": True, "reused": False,
                "warmup_seconds": time.perf_counter() - started,
                "discarded_audio_seconds": len(chunk.samples) / chunk.sample_rate,
                "optimizations": getattr(self, "optimizations", {})}

    def stream(self, text: str, settings: dict, cancel: Event) -> Iterator[AudioChunk]:
        attention = getattr(self, "_efficient_attention", None)
        if attention is None:
            yield from self._stream_original(text, settings, cancel)
        else:
            with attention:
                yield from self._stream_original(text, settings, cancel)

    def _stream_original(self, text: str, settings: dict, cancel: Event) -> Iterator[AudioChunk]:
        if cancel.is_set() or not text.strip():
            return
        reference = _reference(settings)
        mode = settings.get("voice_mode", "clone" if reference else "design")
        description = str(settings.get("voice_description", ""))
        if not settings.get("voice_prompt_override_enabled"):
            description = description.strip()
        kwargs = {
            "text": f"({description}){text}" if description else text,
            "normalize": False, "denoise": False, "retry_badcase": False,
            "cfg_value": float(settings.get("cfg_value", 2.0)),
            "inference_timesteps": int(settings.get("inference_steps", 10)),
        }
        if mode in ("clone", "controllable", "ultimate"):
            if reference is None:
                raise TTSSetupError("Select a reference recording for voice cloning.")
            kwargs["reference_wav_path"] = reference
        elif mode != "design":
            raise TTSSetupError("VoxCPM voice_mode must be design, clone, or ultimate.")
        if mode == "ultimate":
            transcript = str(settings.get("reference_text", "")).strip()
            if not transcript:
                raise TTSSetupError("Ultimate cloning needs the exact reference transcript.")
            kwargs.update(prompt_wav_path=reference, prompt_text=transcript)
        core = self.model.tts_model
        cached_generation = (
            "reference_wav_path" in kwargs
            and callable(getattr(core, "build_prompt_cache", None))
            and callable(getattr(core, "generate_with_prompt_cache_streaming", None))
        )
        if cached_generation:
            # Hash the actual bytes on every turn: a replaced file can retain
            # its path, size, and timestamp. Keep only one encoded reference
            # in GPU memory, independent of the sentence/style being spoken.
            with open(reference, "rb") as source:
                digest = hashlib.file_digest(source, "sha256").digest()
            key = (digest, mode, str(settings.get("reference_text", "")).strip(), _synthesis_seed(settings))
            if cancel.is_set():
                return
            if key != getattr(self, "_prompt_cache_key", None):
                self._prompt_cache_key = None
                self._prompt_cache = None
                _seed_synthesis(settings)
                prompt_cache = core.build_prompt_cache(
                    reference_wav_path=reference,
                    prompt_wav_path=kwargs.get("prompt_wav_path"),
                    prompt_text=kwargs.get("prompt_text"),
                    trim_silence_vad=False,
                )
                self._prompt_cache = prompt_cache
                self._prompt_cache_key = key
            if cancel.is_set():
                return
            # This public core path bypasses normalization and denoising.
            # Match the outer API's whitespace handling and length defaults.
            # Reseed after encoding so a cold cache cannot shift diffusion noise.
            _seed_synthesis(settings)
            iterator = core.generate_with_prompt_cache_streaming(
                target_text=re.sub(r"\s+", " ", kwargs["text"]),
                prompt_cache=self._prompt_cache,
                min_len=2, max_len=4096,
                cfg_value=kwargs["cfg_value"],
                inference_timesteps=kwargs["inference_timesteps"],
                retry_badcase=False,
            )
        else:
            # Older compatible packages/test doubles expose only this API.
            _seed_synthesis(settings)
            iterator = self.model.generate_streaming(**kwargs)
        try:
            while not cancel.is_set():
                try:
                    result = next(iterator)
                except StopIteration:
                    break
                if cancel.is_set():
                    break
                audio = result[0] if cached_generation else result
                chunk = _chunk(audio, core.sample_rate)
                if chunk.samples.size:
                    yield chunk
        finally:
            close = getattr(iterator, "close", None)
            if close:
                close()


class CosyVoiceEngine:
    mode_note = MODE_NOTES["cosyvoice3"]

    def __init__(self, model_path: Path, settings: dict):
        repo_value = settings.get("cosyvoice_repo", "")
        if repo_value:
            repo = _local_path(repo_value, directory=True, label="CosyVoice source repository")
            matcha = repo / "third_party" / "Matcha-TTS"
            if not (repo / "cosyvoice").is_dir() or not matcha.is_dir():
                raise TTSSetupError("CosyVoice repository must include cosyvoice/ and third_party/Matcha-TTS. Install the repository with its submodules first.")
            sys.path[:0] = [str(repo), str(matcha)]
        if not (model_path / "cosyvoice3.yaml").is_file():
            raise TTSSetupError("The selected CosyVoice3 cache is incomplete: cosyvoice3.yaml is missing.")
        device = _device(settings)
        if device == "cpu":
            # CosyVoice has no device parameter; the isolated worker starts clean.
            os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
        try:
            import torch
            from cosyvoice.cli.cosyvoice import AutoModel
        except ImportError as exc:
            raise TTSSetupError("Install the official CosyVoice dependencies in a separate environment and set cosyvoice_repo and tts_python. See docs/MODELS.md.") from exc
        # Upstream selects CUDA automatically and exposes no device argument.
        if device == "cpu" and torch.cuda.is_available():
            raise TTSSetupError("CosyVoice automatically uses CUDA when visible. To force CPU, start its TTS worker with CUDA_VISIBLE_DEVICES=-1 before importing torch.")
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise TTSSetupError("CosyVoice CUDA was requested but is not available in the selected TTS environment.")
        if ":" in device:
            torch.cuda.set_device(int(device.split(":", 1)[1]))
        self.model = AutoModel(model_dir=str(model_path), load_trt=False, load_vllm=False, fp16=device.startswith("cuda"))

    def stream(self, text: str, settings: dict, cancel: Event) -> Iterator[AudioChunk]:
        if cancel.is_set() or not text.strip():
            return
        reference = _reference(settings, required=True)
        description = str(settings.get("voice_description", ""))
        if not settings.get("voice_prompt_override_enabled"):
            description = description.strip()
        transcript = str(settings.get("reference_text", "")).strip()
        prefix = settings.get("cosyvoice_prompt_prefix", "You are a helpful assistant.")
        if not isinstance(prefix, str):
            raise TTSSetupError("CosyVoice prompt prefix must be text; an empty prefix is allowed.")
        common = {"stream": True, "text_frontend": False}
        _seed_synthesis(settings)
        if description:
            separator = " " if prefix and not prefix[-1].isspace() else ""
            instruction = prefix + separator + description + "<|endofprompt|>"
            iterator = self.model.inference_instruct2(text, instruction, reference, **common)
        elif transcript:
            prompt = prefix + "<|endofprompt|>" + transcript
            iterator = self.model.inference_zero_shot(text, prompt, reference, **common)
        else:
            iterator = self.model.inference_cross_lingual(prefix + "<|endofprompt|>" + text, reference, **common)
        try:
            for output in iterator:
                if cancel.is_set():
                    break
                chunk = _chunk(output["tts_speech"], self.model.sample_rate)
                if chunk.samples.size:
                    yield chunk
        finally:
            close = getattr(iterator, "close", None)
            if close:
                close()


class QwenTTSEngine:
    mode_note = MODE_NOTES["qwen3_tts"]

    def __init__(self, model_path: Path, settings: dict):
        try:
            import torch
            from qwen_tts import Qwen3TTSModel
        except ImportError as exc:
            raise TTSSetupError("Install qwen-tts in the selected TTS Python environment. See docs/MODELS.md.") from exc
        device = _device(settings)
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise TTSSetupError("Qwen TTS CUDA was requested but is not available in this environment.")
        dtype = torch.float32 if device == "cpu" else torch.float16
        self.model = Qwen3TTSModel.from_pretrained(
            str(model_path), local_files_only=True, device_map=device,
            dtype=dtype, attn_implementation="sdpa",
        )
        self._prompt_key = None
        self._prompt = None

    def stream(self, text: str, settings: dict, cancel: Event) -> Iterator[AudioChunk]:
        if cancel.is_set() or not text.strip():
            return
        reference = _reference(settings, required=True)
        transcript = str(settings.get("reference_text", "")).strip()
        stat = Path(reference).stat()
        key = (reference, stat.st_mtime_ns, stat.st_size, transcript, _synthesis_seed(settings))
        if self._prompt_key != key:
            _seed_synthesis(settings)
            self._prompt = self.model.create_voice_clone_prompt(
                ref_audio=reference, ref_text=transcript or None,
                x_vector_only_mode=not bool(transcript),
            )
            self._prompt_key = key
        if cancel.is_set():
            return
        # non_streaming_mode=False is a model input mode, NOT a chunk iterator.
        _seed_synthesis(settings)
        waveforms, rate = self.model.generate_voice_clone(
            text=text, language=settings.get("language", "Auto") or "Auto",
            voice_clone_prompt=self._prompt, non_streaming_mode=False,
        )
        if not cancel.is_set():
            for audio in waveforms:
                chunk = _chunk(audio, rate)
                if chunk.samples.size:
                    yield chunk


class KokoroEngine:
    """Cached stock voice synthesis with every upstream acquisition path closed."""

    mode_note = MODE_NOTES["kokoro"]

    def __init__(self, model_path: Path, settings: dict):
        self.model_path = model_path
        config = _local_path(model_path / "config.json", directory=False, label="Kokoro config")
        weights = _local_path(model_path / "kokoro-v1_0.pth", directory=False, label="Kokoro weights")
        for path in (config, weights):
            with path.open("rb") as stream:
                if path.stat().st_size == 0 or stream.read(128).startswith(b"version https://git-lfs.github.com/spec/v1"):
                    raise TTSSetupError(f"Kokoro cache contains an incomplete file: {path.name}.")
        try:
            import torch
            import spacy
            from kokoro import KModel, KPipeline
            from misaki import en
        except ImportError as exc:
            raise TTSSetupError("Kokoro's local runtime is missing. " + _speech_setup_hint()) from exc
        if not spacy.util.is_package("en_core_web_sm"):
            raise TTSSetupError("The local en_core_web_sm English package is missing; inference never installs packages. " + _speech_setup_hint())
        self.torch, self.spacy, self.en, self.pipeline_class = torch, spacy, en, KPipeline
        self.device = _device(settings)
        self.model = KModel(repo_id="hexgrad/Kokoro-82M", config=str(config), model=str(weights)).to(self.device).eval()
        self.pipelines = {}
        self.voices = {}
        self._prepared = set()
        self._voice(settings)

    def _pipeline(self, language: str):
        if language not in self.pipelines:
            # Misaki otherwise invokes pip for spaCy, or loads an extra Bart
            # model when eSpeak is unavailable. Neither is an inference action.
            def no_download(*args, **kwargs):
                raise TTSSetupError("Kokoro's local English/eSpeak resources are incomplete; automatic downloads are disabled. " + _speech_setup_hint())
            original_download = self.spacy.cli.download
            original_fallback = self.en.FallbackNetwork
            self.spacy.cli.download = no_download
            self.en.FallbackNetwork = no_download
            try:
                self.pipelines[language] = self.pipeline_class(
                    lang_code=language, repo_id="hexgrad/Kokoro-82M",
                    model=self.model, trf=False, device=self.device,
                )
            finally:
                self.spacy.cli.download = original_download
                self.en.FallbackNetwork = original_fallback
        return self.pipelines[language]

    def _voice(self, settings: dict):
        name = settings.get("kokoro_voice", "af_heart")
        if not isinstance(name, str) or not re.fullmatch(r"[ab][fm]_[a-z0-9]+", name):
            raise TTSSetupError("Select a cached American or British English Kokoro stock voice, such as af_heart.")
        if name not in self.voices:
            path = _local_path(self.model_path / "voices" / (name + ".pt"), directory=False, label="Kokoro stock voice")
            voice = self.torch.load(str(path), map_location="cpu", weights_only=True)
            if not isinstance(voice, self.torch.Tensor) or voice.ndim != 3 or voice.shape[0] < 510 or tuple(voice.shape[1:]) != (1, 256) or not self.torch.isfinite(voice).all():
                raise TTSSetupError(f"Invalid Kokoro stock voice tensor: {name}.")
            self.voices[name] = voice.float()
        return name, self.voices[name], self._pipeline(name[0])

    def stream(self, text: str, settings: dict, cancel: Event) -> Iterator[AudioChunk]:
        if cancel.is_set() or not text.strip():
            return
        if settings.get("reference_path") or settings.get("voxcpm_adapter_path"):
            raise TTSSetupError("Kokoro uses a stock voice. Clear reference cloning and the VoxCPM adapter for live speech; use Studio for those voices.")
        speed = settings.get("kokoro_speed", 1.0)
        if isinstance(speed, bool) or not isinstance(speed, (int, float)) or not 0.5 <= speed <= 2.0:
            raise TTSSetupError("Kokoro speed must be a number from 0.5 to 2.0.")
        _, voice, pipeline = self._voice(settings)
        _seed_synthesis(settings, self.torch)
        iterator = pipeline(text, voice=voice, speed=float(speed))
        try:
            with self.torch.inference_mode():
                for result in iterator:
                    if cancel.is_set():
                        break
                    audio = result.audio if hasattr(result, "audio") else result[2]
                    if audio is None:
                        raise RuntimeError("Kokoro returned phonemes without speech audio.")
                    chunk = _chunk(audio, 24000)
                    if chunk.samples.size:
                        yield chunk
        finally:
            close = getattr(iterator, "close", None)
            if close:
                close()

    def prepare(self, settings: dict, cancel: Event) -> dict:
        name, _, _ = self._voice(settings)
        key = (name, settings.get("kokoro_speed", 1.0))
        if key not in self._prepared and not cancel.is_set():
            for _ in self.stream("Ready.", settings, cancel):
                pass
            if not cancel.is_set():
                self._prepared.add(key)
        return {"prepared": key in self._prepared, "voice": name, "stock_voice": True}


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise TTSSetupError("The local ZONOS2 server attempted an HTTP redirect; redirects are disabled.")


def _local_endpoint(value: str) -> str:
    url = urlsplit(value)
    try:
        host_ok = url.hostname == "localhost" or ipaddress.ip_address(url.hostname or "").is_loopback
    except ValueError:
        host_ok = False
    if url.scheme != "http" or not host_ok or url.username or url.password or url.query or url.fragment or url.path not in ("", "/"):
        raise TTSSetupError("ZONOS2 endpoint must be a loopback HTTP origin, for example http://127.0.0.1:1919.")
    try:
        url.port
    except ValueError as exc:
        raise TTSSetupError("Invalid ZONOS2 endpoint port.") from exc
    return value.rstrip("/")


class ZonosEngine:
    mode_note = MODE_NOTES["zonos2"]

    def __init__(self, model_path: Path, settings: dict):
        self.endpoint = _local_endpoint(str(settings.get("zonos_endpoint", "http://127.0.0.1:1919")))
        self.model_path = model_path
        self.opener = build_opener(ProxyHandler({}), _NoRedirect())

    def stream(self, text: str, settings: dict, cancel: Event) -> Iterator[AudioChunk]:
        if cancel.is_set() or not text.strip():
            return
        if settings.get("reference_path") and not settings.get("zonos_speaker_id"):
            raise TTSSetupError("For ZONOS2, upload/select this voice in the local server UI first and set zonos_speaker_id. This adapter does not upload reference recordings automatically.")
        payload = {"text": text, "stream": True, "text_normalization": False}
        if settings.get("zonos_speaker_id"):
            payload["speaker_embedding_id"] = str(settings["zonos_speaker_id"])
        payload["seed"] = _synthesis_seed(settings)
        request = Request(self.endpoint + "/tts/generate", data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json", "Accept": "audio/pcm"}, method="POST")
        try:
            response = self.opener.open(request, timeout=30)
        except OSError as exc:
            raise TTSSetupError("Cannot reach the local ZONOS2 server. Start zonos2-server with cached backbone, DAC and speaker GGUF paths; see docs/MODELS.md.") from exc
        with response:
            content_type = response.headers.get("Content-Type", "").split(";", 1)[0].lower()
            if content_type not in ("audio/pcm", "application/octet-stream"):
                raise TTSSetupError(f"ZONOS2 returned {content_type!r}, expected streaming float32 PCM.")
            rate = int(response.headers.get("X-Audio-Sample-Rate", 44100))
            channels = int(response.headers.get("X-Audio-Channels", 1))
            if channels != 1 or rate != 44100:
                raise TTSSetupError("Unsupported ZONOS2 stream: expected 44.1kHz mono PCM.")
            pending = b""
            read = getattr(response, "read1", response.read)
            while not cancel.is_set():
                block = read(4096)
                if cancel.is_set() or not block:
                    break
                pending += block
                usable = len(pending) // 4 * 4
                if usable:
                    yield _chunk(np.frombuffer(pending[:usable], dtype="<f4").copy(), rate)
                    pending = pending[usable:]
            if pending and not cancel.is_set():
                raise RuntimeError("ZONOS2 stream ended with an incomplete float32 sample.")


def create_engine(model_id: str, model_path: Path, settings: dict) -> TTSEngine:
    path = _local_path(model_path, directory=True, label="Model cache")
    _offline()
    engines = {"voxcpm2": VoxCPMEngine, "cosyvoice3": CosyVoiceEngine, "qwen3_tts": QwenTTSEngine, "zonos2": ZonosEngine, "kokoro": KokoroEngine}
    if model_id not in engines:
        raise TTSSetupError(f"Unknown TTS backend: {model_id}")
    return engines[model_id](path, settings)
