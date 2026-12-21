"""Local cached image models behind a private, persistent CPU/GPU sd-server.

Acquisition is a separate explicit setup action. This module only reads pinned
local files and talks to the loopback process it launched. Request cancellation
uses the server's job API and preserves its resident model context.
"""
from __future__ import annotations

import base64
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import socket
import subprocess
import threading
import time
import sys
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener
import uuid

from .config import DATA, SHARED_DATA, atomic_json
from .cache import CacheMissing, ModelCache, SPECS
from .conversation import _NoRedirect, LocalServiceError
from .gpu_devices import GPUSelectionError, validate_selector


class ImageCancelled(RuntimeError):
    pass


PROFILE_PATH = SHARED_DATA / "models" / "image" / "flux2-klein-4b-q4" / "profile.json"
MODEL_PROFILES = {"flux2-klein-4b-q4": PROFILE_PATH,
                  "flux2-klein-4b-huihui-q4": SHARED_DATA / "models/image/flux2-klein-4b-huihui-q4/profile.json"}
CHECKPOINTS = {"sdxl-turbo-fp16", "dreamshaper-8"}
MODEL_PROFILES.update({name: SHARED_DATA / "models/image" / name / "profile.json" for name in CHECKPOINTS})
OUTPUT_DIR = DATA / "generated_images"
GPU_RUNTIME_PATH = SHARED_DATA / "runtime/image-vulkan/profile.json"
COMPUTE_MODES = {"cpu", "gpu_shared", "gpu_image_priority", "auto", "metal"}
_MIB = 1024 * 1024


def _gpu_memory(selector='auto'):
    from .gpu_devices import memory_snapshot
    try:
        return memory_snapshot(selector, role='image')
    except GPUSelectionError as exc:
        raise LocalServiceError(str(exc)) from exc


def _gpu_binding(server, selector):
    """Bind UUID selection to Vulkan's independently ordered device list.

    CUDA visibility does not constrain Vulkan. Probe the verified runtime,
    match an unambiguous physical device, then verify its filtered local name.
    """
    from .gpu_devices import gpu_inventory, resolve_gpu, worker_gpu_environment
    device = resolve_gpu(selector, role='image')
    if device is None:
        raise LocalServiceError('GPU image mode needs an installed GPU selection.')
    name = device['name'].casefold()
    if sum(row['name'].casefold() == name for row in gpu_inventory()) != 1:
        raise LocalServiceError('Vulkan image selection is ambiguous for identical GPU models; use CPU images.')
    env = worker_gpu_environment(device['uuid'], role='image')
    env.pop('GGML_VK_VISIBLE_DEVICES', None)
    env.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', GGML_VK_REUSE_BUFFERS='0')

    def devices(environment):
        try:
            result = subprocess.run([str(server), '--list-devices'], cwd=server.parent,
                capture_output=True, text=True, encoding='utf-8', errors='replace',
                timeout=20, check=True, env=environment,
                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        except (OSError, subprocess.SubprocessError) as exc:
            raise LocalServiceError('Could not identify the cached image runtime GPU: ' + str(exc)) from exc
        return [(match[1], match[2].strip()) for line in result.stdout.splitlines()
                if (match := re.fullmatch(r'Vulkan(\d+)\t(.+)', line, re.I))]

    matches = [index for index, description in devices(env) if description.casefold() == name]
    if len(matches) != 1:
        raise LocalServiceError('Selected image GPU was not uniquely identified by the Vulkan runtime.')
    env['GGML_VK_VISIBLE_DEVICES'] = matches[0]
    visible = devices(env)
    if len(visible) != 1 or visible[0][0] != '0' or visible[0][1].casefold() != name:
        raise LocalServiceError('Image GPU isolation failed; no image model was loaded.')
    return device, env


def _gpu_plan(mode, snapshot, *, reserve_speech=True):
    """Budget managed image memory, leaving headroom for the driver and voice.

    This is a preflight plus the backend's allocation budget, not OS isolation.
    Shared mode reserves the measured trained-voice/ASR footprint even before
    those workers start. Larger cards can retain more diffusion weights.
    """
    free = snapshot["free"] // _MIB
    total = snapshot["total"] // _MIB
    budget = min(max(4096, total - 2048), free - 768)
    if mode == "gpu_shared" and reserve_speech:
        budget = min(budget, total - 5984)
    if budget < 1024:
        reserve_note = ('Shared GPU reserves memory for speech on this device. '
                        if mode == 'gpu_shared' and reserve_speech else '')
        raise LocalServiceError(
            f"Insufficient GPU headroom ({free} MiB free). " + reserve_note +
            "Choose CPU images, or Image priority to release models sharing the image GPU.")
    return int(budget)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


# stable-diffusion.cpp sampler/scheduler names offered for DreamShaper 8 (SD 1.5). "default"
# leaves the scheduler to the runtime; clip_skip 0 leaves it to the model.
SD_SAMPLERS = ("euler", "euler_a", "heun", "dpm2", "dpm++2s_a", "dpm++2m", "dpm++2mv2", "ipndm", "ipndm_v",
               "lms", "ddim_trailing")
SD_SCHEDULERS = ("default", "discrete", "karras", "exponential", "ays", "gits", "sgm_uniform", "simple", "smoothstep")
# Harley's clothing part images: stronger prompt and negative-prompt adherence keeps the
# garment alone (owner-approved 2026-12-01; switchable in the Images tab).
CLOTHING_PART_PROFILE = {"steps": 28, "guidance": 8.0, "sampler": "dpm++2m", "scheduler": "karras"}


def _image_options(settings: dict, model_id=None) -> dict:
    options = {name: settings.get("image_" + name, default) for name, default in
               (("width", 512), ("height", 512), ("steps", 4), ("guidance", 1.0), ("seed", 0))}
    for name in ("width", "height"):
        if type(options[name]) is not int or options[name] not in (256, 512, 768, 1024):
            raise ValueError(f"Image {name} must be 256, 512, 768, or 1024.")
    max_steps = 50 if model_id == "dreamshaper-8" else 8
    max_guidance = 12 if model_id == "dreamshaper-8" else 5
    if type(options["steps"]) is not int or not 1 <= options["steps"] <= max_steps:
        raise ValueError(f"Image steps must be an integer from 1 to {max_steps}.")
    if (type(options["guidance"]) not in (float, int) or not math.isfinite(options["guidance"])
            or not 1 <= options["guidance"] <= max_guidance):
        raise ValueError(f"Image guidance must be a finite number from 1 to {max_guidance}.")
    if type(options["seed"]) is not int or not -1 <= options["seed"] < 2 ** 31:
        raise ValueError("Image seed must be a nonnegative 31-bit integer (-1 is a legacy alias for 0).")
    if options["seed"] == -1:
        # Older saved settings used -1 for random. Preserve loading compatibility
        # without injecting fresh randomness into the user's creative output.
        options["seed"] = 0
    if model_id == "dreamshaper-8":
        sampler = settings.get("image_sampler", "euler")
        scheduler = settings.get("image_scheduler", "default")
        clip_skip = settings.get("image_clip_skip", 0)
        if sampler not in SD_SAMPLERS:
            raise ValueError("Image sampler must be one of: " + ", ".join(SD_SAMPLERS) + ".")
        if scheduler not in SD_SCHEDULERS:
            raise ValueError("Image scheduler must be one of: " + ", ".join(SD_SCHEDULERS) + ".")
        if type(clip_skip) is not int or clip_skip not in (0, 1, 2):
            raise ValueError("CLIP skip must be 0 (model default), 1 or 2.")
        options.update(sampler=sampler, scheduler=scheduler, clip_skip=clip_skip)
    return options


def _reference_inputs(paths):
    """Read only explicitly selected local PNG/JPEG files; never fetch URLs."""
    from PIL import Image
    if not isinstance(paths, (list, tuple)) or len(paths) > 8:
        raise ValueError("Choose at most eight local reference images per generation.")
    payloads, records, seen = [], [], set()
    total_bytes = 0
    for item in paths:
        if not isinstance(item, (str, Path)) or not str(item).strip():
            raise ValueError("Reference images must be local file paths.")
        path = Path(item).expanduser()
        if not path.is_absolute() or str(path).startswith(("\\\\", "//")):
            raise ValueError("Reference images must be absolute local file paths, not URLs or network shares.")
        path = path.resolve(strict=True)
        if str(path).startswith(("\\\\", "//")):
            raise ValueError("Reference images must resolve to local files, not network shares.")
        if not path.is_file() or path.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
            raise ValueError("Choose PNG or JPEG reference files.")
        if path.stat().st_size > 10 * 1024 * 1024:
            raise ValueError("Each reference image must be at most 10 MiB.")
        data = path.read_bytes()
        total_bytes += len(data)
        if len(data) > 10 * 1024 * 1024 or total_bytes > 32 * 1024 * 1024:
            raise ValueError("Reference images exceed the request size limit.")
        digest = hashlib.sha256(data).hexdigest()
        if digest in seen:
            continue
        with Image.open(io.BytesIO(data)) as check:
            if check.format not in {"PNG", "JPEG"} or getattr(check, "n_frames", 1) != 1:
                raise ValueError("Reference images must be single-frame PNG or JPEG files.")
            width, height = check.size
            if min(width, height) < 32 or max(width, height) > 4096 or width * height > 8_000_000:
                raise ValueError("Reference image dimensions are outside the supported bounds.")
            mime = "image/png" if check.format == "PNG" else "image/jpeg"
            check.verify()
        with Image.open(io.BytesIO(data)) as check:
            check.load()
        seen.add(digest)
        payloads.append(f"data:{mime};base64," + base64.b64encode(data).decode("ascii"))
        records.append({"path": str(path), "sha256": digest, "width": width,
                        "height": height, "size_bytes": len(data)})
    return payloads, records


class ImageRuntime:
    def __init__(self, profile_path=None, output_dir=None, *, model_id="flux2-klein-4b-q4", compute_mode="cpu", gpu_vae=None, gpu_device='auto', speech_gpu_device='auto', studio_gpu_device='auto', startup_timeout=600, job_timeout=7200, storage_budget=None):
        if model_id not in MODEL_PROFILES:
            raise ValueError("Unknown local image profile.")
        self.model_id = model_id
        if compute_mode not in COMPUTE_MODES:
            raise ValueError("Unknown image compute mode.")
        self._native_mac = sys.platform == 'darwin'
        if self._native_mac:
            from .native_image_runtime import runtime_mode
            if gpu_device not in {'auto', 'cpu'}:
                raise ValueError('Choose Auto or CPU for the image device on Mac; NVIDIA device IDs are not portable.')
            compute_mode = runtime_mode(SHARED_DATA, 'cpu' if gpu_device == 'cpu' else compute_mode)
        elif compute_mode == 'metal':
            raise ValueError('Metal image generation requires an Apple silicon Mac.')
        self.compute_mode = compute_mode
        self.gpu_device = validate_selector(gpu_device)
        self.speech_gpu_device = validate_selector(speech_gpu_device)
        self.studio_gpu_device = validate_selector(studio_gpu_device)
        self._gpu_identity = None
        self.gpu_vae = compute_mode in {"auto", "gpu_image_priority", "metal"} if gpu_vae is None else bool(gpu_vae)
        self._gpu_budget_mib = None
        self._threads = 12
        self._gpu_peak_mib = 0
        self._runtime_manifest = None
        self._explicit_profile = profile_path is not None
        self.profile_path = Path(profile_path or MODEL_PROFILES[model_id]).resolve()
        self.output_dir = Path(output_dir or OUTPUT_DIR).resolve()
        self.storage_budget = storage_budget
        if storage_budget is not None and not self.output_dir.is_relative_to(Path(storage_budget.root).resolve()):
            raise ValueError("Generated images must stay inside the configured storage-budget root.")
        self.startup_timeout, self.job_timeout = startup_timeout, job_timeout
        self._process = None
        self._base_url = None
        self._profile = None
        self._ready = False
        self._log = None
        self._log_path = None
        self._active_job = None
        self._pending_cancel_job = None
        self._lock = threading.Lock()
        self._process_lock = threading.Lock()
        self._closing = threading.Event()
        self._opener = build_opener(ProxyHandler({}), _NoRedirect())

    def _gpu_runtime(self, *, verify=False):
        try:
            manifest = json.loads(GPU_RUNTIME_PATH.read_text(encoding="utf-8"))
            if (manifest.get("schema_version"), manifest.get("backend"), manifest.get("device"),
                    manifest.get("commit")) != (1, "vulkan", "vulkan0", "5a1ba5d895bec4e07deab80d6d791721cd59d9c2"):
                raise ValueError("Unsupported GPU runtime manifest.")
            artifacts = manifest["artifacts"]
            if "ggml-vulkan.dll" not in artifacts or "sd-server.exe" not in artifacts:
                raise ValueError("Incomplete Vulkan runtime.")
            if manifest["files"]["server"] != artifacts["sd-server.exe"]:
                raise ValueError("GPU server identity differs from the verified artifact.")
            root = (GPU_RUNTIME_PATH.parent / "bin").resolve()
            for item in artifacts.values():
                path = Path(item["path"])
                if not path.is_absolute() or not path.resolve().is_relative_to(root):
                    raise ValueError("GPU runtime artifact is outside its cache.")
                stat = path.stat()
                if stat.st_size != item["size_bytes"] or ((verify or stat.st_mtime_ns != item["mtime_ns"])
                        and _sha256(path) != item["sha256"]):
                    raise ValueError("GPU runtime artifact changed.")
            return manifest
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise LocalServiceError(f"Cached GPU runtime is unavailable. Run scripts/acquire_image_gpu_runtime.py explicitly; no download was attempted. {exc}") from exc

    def _check_gpu_headroom(self):
        if self.compute_mode == "cpu" or self._native_mac:
            return
        memory = self._gpu_memory()
        self._gpu_peak_mib = max(self._gpu_peak_mib, memory["used"] // _MIB)
        if memory["free"] < 256 * _MIB:
            self._stop_server()
            raise LocalServiceError("GPU headroom fell below 256 MiB; Pandora stopped only its image worker. Choose CPU images or free GPU memory before retrying.")

    def _gpu_memory(self):
        selector = (self._gpu_identity or {}).get('uuid', self.gpu_device)
        return _gpu_memory() if selector == 'auto' else _gpu_memory(selector)

    def _reserve_speech(self):
        from .gpu_devices import resolve_gpu
        image = self._gpu_identity or resolve_gpu(self.gpu_device, role='image')
        speech = resolve_gpu(self.speech_gpu_device, role='speech')
        studio = resolve_gpu(self.speech_gpu_device if self.studio_gpu_device == 'auto' else self.studio_gpu_device, role='speech')
        return bool(image and any(voice and image['uuid'] == voice['uuid'] for voice in (speech, studio)))

    def _register_gpu_worker(self):
        if self.compute_mode == 'cpu' or self._native_mac:
            return
        from .gpu_devices import resolve_gpu
        from .gpu_resource_leases import register_image_worker
        device = self._gpu_identity
        if not device or device.get('uuid') in {None, 'auto'}:
            device = resolve_gpu(self.gpu_device, role='image')
        register_image_worker(self, device['uuid'], self._release_idle_for_vision)

    def _release_idle_for_vision(self):
        # Called with the GPU gate held, never acquire self._lock here: another
        # generation can hold it while waiting for that same GPU gate.
        if self._active_job is not None or self._pending_cancel_job is not None:
            return False
        self._stop_server()
        return True

    @contextmanager
    def _shared_gpu_resources(self, cancel, on_progress=None):
        """Borrow vision VRAM only when the existing generation preflight fails."""
        if self.compute_mode == 'cpu' or self._native_mac:
            yield
            return
        from .gpu_devices import resolve_gpu
        from .gpu_resource_leases import image_generation_lease, ResourceLeaseCancelled
        from types import SimpleNamespace
        device = self._gpu_identity
        if not device or device.get('uuid') in {None, 'auto'}:
            device = resolve_gpu(self.gpu_device, role='image')
        if device is None:
            raise LocalServiceError('GPU image generation requires an installed GPU.')
        cancelled = SimpleNamespace(is_set=lambda: cancel.is_set() or self._closing.is_set())

        def needs_vision_memory():
            # A telemetry or binding error is not proof of memory pressure.
            snapshot = self._gpu_memory()
            reserve = self._reserve_speech()
            try:
                _gpu_plan(self.compute_mode, snapshot, reserve_speech=reserve)
            except LocalServiceError:
                return True
            return False

        try:
            with image_generation_lease(device['uuid'], cancelled, should_park=needs_vision_memory) as lease:
                try:
                    if lease.exclusive and on_progress:
                        on_progress('Temporarily parking image understanding on the shared GPU; reasoning stays loaded…')
                    yield
                finally:
                    if lease.exclusive:
                        # Free this owned worker before the encoder can reload.
                        # Co-resident requests retain the persistent image model.
                        self._stop_server()
        except ResourceLeaseCancelled as exc:
            raise ImageCancelled(str(exc)) from exc

    def _read_profile(self, *, verify=False) -> dict:
        try:
            native = None
            if self._native_mac:
                from .native_image_runtime import native_manifest
                native = native_manifest(SHARED_DATA, mode=self.compute_mode, verify=verify)
                self._runtime_manifest = native
            if self.model_id in CHECKPOINTS and not self._explicit_profile:
                spec = SPECS[self.model_id]
                path = ModelCache().resolve(self.model_id) / spec.required[0]
                server = Path(native['files']['server']['path']) if native else SHARED_DATA / "runtime/image-cpu/sd-server.exe"
                profile = {"id": self.model_id, "files": {"diffusion": {"path": str(path),
                    "size_bytes": spec.file_bytes, "mtime_ns": path.stat().st_mtime_ns, "sha256": spec.sha256},
                    "server": {"path": str(server), "size_bytes": 1583616, "mtime_ns": server.stat().st_mtime_ns,
                               "sha256": "78dcf736c233ac7d6ca5e785dd988a1efbb5d9cde06baa41e0224c25def5d205"}}}
            else:
                profile = json.loads(self.profile_path.read_text(encoding="utf-8"))
            if native:
                profile['files']['server'] = native['files']['server']
            if not self._explicit_profile and profile.get("id") != self.model_id:
                raise ValueError("Cached image profile does not match the selected model.")
            files = profile["files"]
            for name in (("diffusion", "server") if self.model_id in CHECKPOINTS else ("diffusion", "vae", "encoder", "server")):
                item = files[name]
                path = Path(item["path"])
                if not path.is_absolute() or not path.is_file():
                    raise ValueError(f"Missing cached image component: {name}")
                stat = path.stat()
                if stat.st_size != item["size_bytes"]:
                    raise ValueError(f"Cached image component size changed: {name}")
                if (verify or stat.st_mtime_ns != item["mtime_ns"]) and _sha256(path) != item["sha256"]:
                    raise ValueError(f"Cached image component checksum changed: {name}")
            return profile
        except (CacheMissing, KeyError, OSError, TypeError, ValueError) as exc:
            raise LocalServiceError(f"Local image assets are not ready. Run explicit image setup; no download was attempted. {exc}") from exc

    def status(self) -> dict:
        try:
            self._read_profile()
            if self.compute_mode != "cpu" and not self._native_mac:
                self._gpu_runtime()
                if self.compute_mode == "gpu_shared" and not self._ready:
                    _gpu_plan(self.compute_mode, self._gpu_memory(), reserve_speech=self._reserve_speech())
            process = self._process
            running = bool(process and process.poll() is None)
            resident = running and self._ready
            message = ("Image models are loaded." if resident else
                       "Loading cached image models…" if running else "Cached image models are ready.")
            return {"ready": True, "message": message, "compute_mode": self.compute_mode,
                    "resident": resident, "pid": process.pid if running else None,
                    "gpu_device": self.gpu_device, "gpu_identity": self._gpu_identity}
        except (LocalServiceError, GPUSelectionError) as exc:
            return {"ready": False, "resident": False, "message": str(exc), "compute_mode": self.compute_mode}

    def _json(self, path: str, payload=None, timeout=10) -> dict:
        if not path.startswith("/sdcpp/v1/") or ".." in path or "?" in path or "#" in path:
            raise LocalServiceError("Invalid private image API path.")
        if not self._process or self._process.poll() is not None or not self._base_url:
            raise LocalServiceError("The owned local image server is not running.")
        request = Request(self._base_url + path,
                          data=None if payload is None else json.dumps(payload).encode("utf-8"),
                          headers={"Content-Type": "application/json", "Accept": "application/json"})
        try:
            with self._opener.open(request, timeout=timeout) as response:
                body = response.read(64 * 1024 * 1024 + 1)
            if len(body) > 64 * 1024 * 1024:
                raise LocalServiceError("Local image server returned an oversized record.")
            value = json.loads(body)
            if not isinstance(value, dict):
                raise LocalServiceError("Local image server returned an invalid record.")
            return value
        except HTTPError as exc:
            detail = exc.read(8192).decode("utf-8", "replace")
            raise LocalServiceError(f"Local image API returned HTTP {exc.code}: {detail}") from exc
        except (URLError, TimeoutError, OSError, ValueError) as exc:
            raise LocalServiceError(f"Local image request failed: {exc}") from exc

    def _ensure_server(self, cancel: threading.Event, on_progress=None) -> dict:
        if cancel.is_set() or self._closing.is_set():
            raise ImageCancelled("Image generation cancelled.")
        if self.compute_mode != 'cpu' and not self._native_mac and self._process is not None and self._process.poll() is None:
            # Another resident model can claim VRAM between requests. A prior
            # budget is not a reservation; never submit with that stale budget.
            available = _gpu_plan(self.compute_mode, self._gpu_memory(), reserve_speech=self._reserve_speech())
            if self._gpu_budget_mib is not None and available < self._gpu_budget_mib:
                self._stop_server()
        if not self._process or self._process.poll() is not None:
            profile = self._read_profile(verify=True)
            self._ready = False
            files = profile["files"]
            with socket.socket() as reservation:
                reservation.bind(("127.0.0.1", 0))
                port = reservation.getsockname()[1]
            self._base_url = f"http://127.0.0.1:{port}"
            server = Path(files["server"]["path"])
            backend_args = ["--backend", "cpu", "--params-backend", "cpu"]
            environment = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", GGML_VK_REUSE_BUFFERS="0")
            if self._native_mac and self.compute_mode == 'metal':
                vae_backend = 'metal' if self.gpu_vae else 'cpu'
                backend_args = ['--backend', f'diffusion=metal,te=cpu,vae={vae_backend}',
                                '--params-backend', 'cpu']
                self._gpu_identity = {'name': 'Apple Metal', 'uuid': None}
            elif self.compute_mode != "cpu":
                self._runtime_manifest = self._gpu_runtime(verify=True)
                server = Path(self._runtime_manifest["files"]["server"]["path"])
                self._gpu_identity, environment = _gpu_binding(server, self.gpu_device)
                self._gpu_budget_mib = _gpu_plan(self.compute_mode, self._gpu_memory(), reserve_speech=self._reserve_speech())
                vae_backend = "vulkan0" if self.gpu_vae else "cpu"
                backend_args = ["--backend", f"diffusion=vulkan0,te=cpu,vae={vae_backend}", "--params-backend", "cpu",
                                "--max-vram", f"vulkan0={self._gpu_budget_mib / 1024:.4f}",
                                "--flash-attn", "auto", "--conv-direct", "auto"]
            weights = (["--model", files["diffusion"]["path"]] if self.model_id in CHECKPOINTS else
                       ["--diffusion-model", files["diffusion"]["path"], "--vae", files["vae"]["path"], "--llm", files["encoder"]["path"]])
            command = [str(server), "--listen-ip", "127.0.0.1", "--listen-port", str(port),
                       *weights,
                       "--cfg-scale", "1", "--log-level", "warn", "--threads", str(self._threads),
                       *backend_args, "--eager-load"]
            with self._process_lock:
                if cancel.is_set() or self._closing.is_set():
                    raise ImageCancelled("Image runtime closed before startup.")
                if self._log:
                    self._log.close()
                log_name = ('server-metal.log' if self.compute_mode == 'metal' else
                            "server.log" if self.compute_mode == "cpu" else "server-vulkan.log")
                self._log_path = DATA / 'runtime_sessions' / 'image' / self.model_id / log_name
                self._log_path.parent.mkdir(parents=True, exist_ok=True)
                self._log = self._log_path.open("ab")
                self._process = subprocess.Popen(command, cwd=server.parent,
                    stdin=subprocess.DEVNULL, stdout=self._log, stderr=subprocess.STDOUT,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                    env=environment)
                self._profile = profile
            if on_progress:
                on_progress("Loading cached images on Apple Metal…" if self.compute_mode == 'metal' else
                            "Loading cached images on CPU…" if self.compute_mode == "cpu" else
                            f"Loading cached images · GPU diffusion{'/VAE' if self.gpu_vae else ''} · {self._gpu_budget_mib} MiB budget…")
        deadline = time.monotonic() + self.startup_timeout
        while time.monotonic() < deadline:
            if cancel.is_set() or self._closing.is_set():
                # Loading is allowed to finish in this owned process; no reload.
                raise ImageCancelled("Image request cancelled; model loading may finish in the background.")
            process = self._process
            if process is None:
                raise ImageCancelled("Image runtime closed during startup.")
            if process.poll() is not None:
                raise LocalServiceError(f"The local image server exited. See {self._log_path}")
            try:
                state = self._json("/sdcpp/v1/models/status", timeout=2)
            except LocalServiceError:
                # Connection refusal is normal while command-line preloading runs.
                state = {}
            if state.get("state") == "ready":
                self._check_gpu_headroom()
                self._ready = True
                self._register_gpu_worker()
                return self._profile
            if state.get("state") == "error":
                raise LocalServiceError(str(state.get("error", "Local image model loading failed.")))
            cancel.wait(0.25)
        raise LocalServiceError("Image model loading timed out. The owned server is still loading; see its local log.")

    def generate(self, prompt: str, settings: dict, cancel: threading.Event, on_progress=None, *, reference_paths=None) -> dict:
        if not isinstance(prompt, str) or not prompt.strip() or '\x00' in prompt:
            raise ValueError("Enter a nonempty image prompt without null characters.")
        options = _image_options(settings, self.model_id)
        from .design_subject import (isolated_product_settings, master_view_settings, design_negative_prompt,
                                     clothing_part_settings)
        if (self.model_id == "dreamshaper-8" and settings.get("image_clothing_profile", True) is not False
                and clothing_part_settings(settings)):
            options.update(CLOTHING_PART_PROFILE, design_profile="clothing_part")
        isolated_product = isolated_product_settings(settings)
        negative_prompt = design_negative_prompt(settings)
        references, reference_records = _reference_inputs(reference_paths or [])
        if self.model_id in CHECKPOINTS and len(references) > 1:
            raise ValueError("Choose one starting image for this checkpoint or clear references for text-to-image.")
        with self._lock, self._shared_gpu_resources(cancel, on_progress):
            threads = settings.get('image_threads', 12)
            if type(threads) is not int or not 1 <= threads <= 32:
                raise ValueError('Image threads must be an integer from 1 to 32.')
            self._threads = threads
            started = time.perf_counter()
            self._gpu_peak_mib = 0
            if self._closing.is_set():
                raise ImageCancelled("This image runtime has been closed.")
            profile = self._ensure_server(cancel, on_progress)
            self._check_gpu_headroom()
            if cancel.is_set():
                raise ImageCancelled("Image generation cancelled.")
            if self._pending_cancel_job:
                pending_path = f"/sdcpp/v1/jobs/{self._pending_cancel_job}"
                pending = self._json(pending_path)
                if pending.get("status") not in {"completed", "failed", "cancelled"}:
                    self._json(pending_path + "/cancel", {})
                    raise LocalServiceError("The previous image request is still stopping. Retry after its current sampling operation finishes.")
                self._pending_cancel_job = None
            payload = {"prompt": prompt, "width": options["width"], "height": options["height"],
                       "seed": options["seed"], "batch_count": 1, "preview": "none", "output_format": "png",
                       "sample_params": {"sample_method": options.get("sampler", "euler"), "sample_steps": options["steps"],
                                         "guidance": {"txt_cfg": options["guidance"]}}}
            if options.get("scheduler", "default") != "default":
                payload["sample_params"]["scheduler"] = options["scheduler"]
            if options.get("clip_skip"):
                payload["clip_skip"] = options["clip_skip"]
            if isolated_product:
                options['design_framing'] = 'isolated_product'
            if negative_prompt and self.model_id in CHECKPOINTS:
                payload['negative_prompt'] = negative_prompt
                options['negative_prompt'] = negative_prompt
            elif negative_prompt:
                options['negative_prompt_note'] = 'This image backend does not use the scoped checkpoint negative-prompt path.'
            if references:
                if self.model_id in CHECKPOINTS:
                    # A stronger redraw can remove a reference wearer/context,
                    # at the cost of some reference detail. Other images retain .65.
                    strength = .85 if isolated_product and not master_view_settings(settings) else .65
                    payload.update(init_image=references[0], strength=strength)
                    options['reference_strength'] = strength
                else:
                    payload["ref_images"] = references
            # The measured 512px portrait fits full-frame VAE. Larger inputs
            # need bounded tiles because VAE encoding has no OOM retry.
            vae_tiled = self.gpu_vae and (options["width"] * options["height"] > 512 * 512
                or any(max(row["width"], row["height"]) > 1024 or row["width"] * row["height"] > 512 * 1024
                       for row in reference_records))
            if vae_tiled:
                payload["vae_tiling_params"] = {"enabled": True, "tile_size_w": 256, "tile_size_h": 256}
            job = self._json("/sdcpp/v1/img_gen", payload, timeout=30)
            job_id = job.get("id")
            if not isinstance(job_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", job_id):
                raise LocalServiceError("Local image server returned an invalid job identifier.")
            self._active_job = job_id
            job_process = self._process
            path = f"/sdcpp/v1/jobs/{job_id}"
            deadline = time.monotonic() + self.job_timeout
            cancellation_sent = False
            cancellation_deadline = None
            terminal = False
            last_status = None
            job_started = time.monotonic()
            last_progress = job_started
            try:
                while True:
                    self._check_gpu_headroom()
                    if self._closing.is_set():
                        raise ImageCancelled("Image runtime closed.")
                    if (cancel.is_set() or time.monotonic() > deadline) and not cancellation_sent:
                        self._json(path + "/cancel", {})
                        cancellation_sent = True
                        cancellation_deadline = time.monotonic() + 300
                        if on_progress:
                            on_progress("Stopping image generation at the next sampling checkpoint…")
                    job = self._json(path, timeout=30)
                    status = job.get("status")
                    terminal = status in {"completed", "failed", "cancelled"}
                    if status != last_status and on_progress and not cancellation_sent:
                        on_progress({"queued": "Image request queued…", "generating": "Generating locally on " + ("CPU…" if self.compute_mode == "cpu" else "GPU…"),
                                     "completed": "Saving the generated image…"}.get(status, str(status)))
                        last_progress = time.monotonic()
                    elif on_progress and time.monotonic() - last_progress >= 5:
                        elapsed = int(time.monotonic() - job_started)
                        label = ("Stopping image generation" if cancellation_sent else
                                 "Generating locally on " + ("CPU" if self.compute_mode == "cpu" else "GPU") if status == "generating" else "Image request queued")
                        on_progress(f"{label} · {elapsed}s elapsed")
                        last_progress = time.monotonic()
                    last_status = status
                    if status == "cancelled" or (status in {"completed", "failed"} and cancellation_sent):
                        raise ImageCancelled("Image generation cancelled; models remain loaded.")
                    if status == "failed":
                        error = job.get("error") or {}
                        raise LocalServiceError(str(error.get("message", error) if isinstance(error, dict) else error))
                    if status == "completed":
                        return self._save_result(job, prompt, options, profile, time.perf_counter() - started,
                                                 reference_records, vae_tiled=vae_tiled,
                                                 queue_receipt=settings.get('_image_queue_receipt'))
                    if status not in {"queued", "generating"}:
                        raise LocalServiceError(f"Unexpected local image job status: {status}")
                    if cancellation_deadline is not None and time.monotonic() > cancellation_deadline:
                        raise LocalServiceError("Image cancellation is still waiting for a sampling checkpoint. Models remain loaded; retry after the operation finishes.")
                    # Use a separate event so an already-set cancel does not busy-spin.
                    self._closing.wait(0.5)
            finally:
                if (not terminal and not self._closing.is_set() and job_process is not None
                        and self._process is job_process and job_process.poll() is None):
                    self._pending_cancel_job = job_id
                    try:
                        self._json(path + "/cancel", {})
                    except LocalServiceError:
                        pass
                self._active_job = None

    def _save_result(self, job, prompt, options, profile, elapsed, references=None, *, vae_tiled=False, queue_receipt=None) -> dict:
        from PIL import Image
        try:
            result = job["result"]
            if result.get("output_format") != "png" or len(result["images"]) != 1:
                raise ValueError("Expected exactly one PNG image.")
            data = base64.b64decode(result["images"][0]["b64_json"], validate=True)
            if not data.startswith(b"\x89PNG\r\n\x1a\n") or len(data) > 48 * 1024 * 1024:
                raise ValueError("Invalid PNG payload.")
            with Image.open(io.BytesIO(data)) as check:
                if check.size != (options["width"], options["height"]):
                    raise ValueError("Generated image dimensions do not match the request.")
                check.verify()
        except (KeyError, TypeError, ValueError, OSError) as exc:
            raise LocalServiceError(f"Local image server returned invalid image data: {exc}") from exc
        name = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:10]
        image_path = self.output_dir / (name + ".png")
        sidecar = image_path.with_suffix(".json")
        temporary = sidecar.with_suffix(".json.tmp")
        if any(path.exists() for path in (image_path, sidecar, temporary)):
            raise LocalServiceError("Generated image filename already exists; retry to create a new result.")
        metadata = {"prompt": prompt, "elapsed_seconds": elapsed, **options,
                    "model": profile.get("id", "flux2-klein-4b-q4"),
                    "runtime": "stable-diffusion.cpp " + ('Metal / CPU encoder' if self.compute_mode == 'metal' else "CPU" if self.compute_mode == "cpu" else
                        "Vulkan GPU diffusion" + ("+VAE / CPU encoder" if self.gpu_vae else " / CPU encoder+VAE")),
                    "gpu_vae": self.gpu_vae if self.compute_mode != "cpu" else False,
                    "vae_tiled": bool(vae_tiled),
                    "runtime_sha256": (self._runtime_manifest["files"]["server"]["sha256"] if self._runtime_manifest
                                       else profile["files"].get("server", {}).get("sha256")),
                    "compute_mode": self.compute_mode, "gpu_budget_mib": self._gpu_budget_mib,
                    "gpu_device_uuid": (self._gpu_identity or {}).get('uuid'),
                    "gpu_device_name": (self._gpu_identity or {}).get('name'),
                    "gpu_peak_total_used_mib": self._gpu_peak_mib or None,
                    "created_utc": datetime.now(timezone.utc).isoformat(),
                    "model_sha256": profile["files"]["diffusion"]["sha256"],
                    "encoder_sha256": profile["files"].get("encoder", {}).get("sha256"),
                    "references": references or [], "reference_count": len(references or [])}
        # Recovery links only a host-admitted queue ID to these exact saved bytes.
        # Persist at first save, before the GUI completion callback can be lost.
        if isinstance(queue_receipt, dict) and re.fullmatch('image-[0-9a-f]{12}', str(queue_receipt.get('id', ''))):
            metadata['image_queue_receipt'] = {key: value for key, value in queue_receipt.items()
                if key in {'id', 'request_sha256', 'design_project', 'design_key'} and isinstance(value, str) and len(value) <= 1024}
        # Direct and queued renders both identify the exact saved image.
        metadata['image_sha256'] = hashlib.sha256(data).hexdigest()
        # Match atomic_json's UTF-8 bytes exactly. Include
        # all runtime fields before reserving; no later sidecar rewrite escapes
        # accounting. The temporary sidecar is renamed, not duplicated.
        serialized = json.dumps(metadata, indent=2, ensure_ascii=False, allow_nan=False)
        metadata_size = len(serialized.encode("utf-8"))
        if metadata_size > _MIB:
            raise LocalServiceError("Generated image metadata exceeds the 1 MiB sidecar limit.")
        reservation = self.storage_budget.reserve(len(data) + metadata_size) if self.storage_budget is not None else None
        try:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            # Write the receipt/hash first. A crash after saving valid PNG bytes
            # must never leave a finished image that recovery cannot identify.
            atomic_json(sidecar, metadata)
            image_path.write_bytes(data)
        finally:
            if reservation is not None:
                actual = 0
                for path, maximum in ((image_path, len(data)), (sidecar, metadata_size), (temporary, metadata_size)):
                    try:
                        actual += path.stat().st_size
                    except FileNotFoundError:
                        pass
                    except OSError:
                        # If a sharing/permission failure hides a partial file,
                        # conservatively charge its bound until the next scan.
                        actual += maximum
                self.storage_budget.commit(reservation, actual)
        return {"path": str(image_path), "metadata": metadata}

    def close(self) -> None:
        self._closing.set()
        self._stop_server()

    def _stop_server(self):
        from .gpu_resource_leases import unregister_image_worker
        unregister_image_worker(self)
        with self._process_lock:
            process, self._process = self._process, None
            # Only this object's private process is terminated, never a shared server.
            if process and process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)
            self._base_url = None
            self._profile = None
            self._ready = False
            self._pending_cancel_job = None
            if self._log:
                self._log.close()
                self._log = None
