"""Owned, resident CPU/GPU Gemma server. Cached local files only; no tool execution.

This is a private process boundary, not an operating-system security sandbox.
The approved profile is deliberately separate from Qwen steering controls.
"""
from __future__ import annotations

from collections import deque
import hashlib
import json
import os
from pathlib import Path
import secrets
import shutil
import socket
import subprocess
import threading
import time

from .config import ROOT, DATA, SHARED_DATA
from .conversation import LlamaCppClient, LocalServiceError, bounded_messages, validated_sampling, conversation_budget
from .storage_budget import StorageBudget, _network_path
from .gpu_devices import resolve_gpu, validate_selector, worker_gpu_environment

PROFILE_ID = 'gemma4-e2b-huihui-qat'
GOOGLE_PROFILE_ID = 'gemma4-e2b-google-qat'
PROFILE_IDS = (GOOGLE_PROFILE_ID, PROFILE_ID)
RUNTIME_REVISION = 'be4a6a63e'
# Native gemma4.context_length in this exact hash-pinned E2B GGUF.
MODEL_CONTEXT = 131072
MODEL_DIR = SHARED_DATA/'models'/'approved-20261107'/'gemma4-e2b-qat'
MODEL_FILES = {
    'Huihui-gemma-4-E2B-it-qat-q4_0-unquantized-abliterated-Q4_K.gguf':
        (3416118240, '6bc1f421ba870b01a2efbb6904a28bda0ae3ccde57b18eb5e9203c3db05effe9'),
    'mmproj-model-bf16.gguf':
        (986833408, 'd77ea8edb2f703d0bfd2a805d8471b1c99b11340c9ae7749fed4b5f2c9de0c48'),
}
GOOGLE_MODEL_DIR = SHARED_DATA/'models'/GOOGLE_PROFILE_ID
GOOGLE_REVISION = '675cff42a74c774d6cb76f76d8eacb49b48c9b93'
GOOGLE_MODEL_FILES = {
    'gemma-4-E2B_q4_0-it.gguf':
        (3349516256, 'fa401b55b07ee70a54c6dae3903c783a6e65064312529ea57175cb5f8dec6634'),
    'gemma-4-E2B-it-mmproj.gguf':
        (986833664, '021059cce659fe7f9170d5599761d7bbaf644b798dab9503aca30dc43e6beb14'),
}
RUNTIME_DIR = SHARED_DATA/'runtimes'/('llama-gemma-'+RUNTIME_REVISION)
SESSION_DIR = DATA/'runtime_sessions'/'gemma'
from .optional_integrations import external_cache_path
CACHED_RUNTIME_SOURCE = external_cache_path('tools/llama.cpp', SHARED_DATA/'runtime/llama.cpp')
# Gemma vision evaluates each image chunk with non-causal attention. llama.cpp
# requires the entire chunk to fit one physical microbatch; the old 128-token
# microbatch crashed on desktop screenshots despite small image fixtures passing.
# Keep both batch sizes above the image-token cap (with room for image framing).
VISION_MAX_TOKENS = 280
VISION_TOKEN_CHOICES = (70, 140, VISION_MAX_TOKENS)
MULTIMODAL_BATCH_SIZE = 512
# CPU x64 fallback plus the AVX2 backend used by the local Threadripper. No CUDA,
# RPC, Vulkan, web UI, downloader or executable plugin is copied.
RUNTIME_FILES = ('llama-server.exe', 'llama-server-impl.dll', 'llama-common.dll',
                 'llama.dll', 'mtmd.dll', 'ggml.dll', 'ggml-base.dll',
                 'ggml-cpu-x64.dll', 'ggml-cpu-haswell.dll', 'libomp140.x86_64.dll')
CUDA_RUNTIME_FILES = ('ggml-cuda.dll', 'cublas64_12.dll', 'cublasLt64_12.dll', 'cudart64_12.dll')


def profile_spec(model_id):
    """Pinned local manifests; discovery never loads weights or downloads.

    Keep the old ID bound to its exact Huihui weights. Selecting Google's model
    requires its separate ID and cache, never a silent replacement underneath
    a saved profile. File order is model followed by its matching projector.
    """
    if model_id == PROFILE_ID:
        return {'id': model_id, 'name': 'Gemma 4 E2B · Huihui QAT · vision',
                'directory': MODEL_DIR, 'files': dict(MODEL_FILES),
                'revision': '', 'context': MODEL_CONTEXT}
    if model_id == GOOGLE_PROFILE_ID:
        return {'id': model_id, 'name': 'Gemma 4 E2B · Google QAT · vision',
                'directory': GOOGLE_MODEL_DIR, 'files': dict(GOOGLE_MODEL_FILES),
                'revision': GOOGLE_REVISION, 'context': MODEL_CONTEXT}
    raise ValueError('Unknown cached Gemma profile.')


def _runtime_directory(gpu):
    # The shared binaries are read-only during inference; keys are profile-private.
    # Reuse its matching CUDA build instead of duplicating >1 GB of libraries.
    return CACHED_RUNTIME_SOURCE if gpu else RUNTIME_DIR


def _hash(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _local_file(path):
    path = Path(path)
    if not path.is_absolute() or _network_path(path) or _network_path(path.resolve()):
        raise LocalServiceError('Gemma requires an absolute local cache path.')
    if not path.is_file() or path.is_symlink():
        raise LocalServiceError('Required cached Gemma file is missing: '+path.name)
    return path


def prepare_cached_runtime(source=CACHED_RUNTIME_SOURCE, *, budget=None):
    """Explicit installation from the already cached runtime; never downloads."""
    source = Path(source).resolve()
    if _network_path(source):
        raise LocalServiceError('The runtime source must be local.')
    paths = [_local_file(source/name) for name in RUNTIME_FILES]
    version = subprocess.run([str(paths[0]), '--version'], capture_output=True, text=True,
                             timeout=15, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    if version.returncode or RUNTIME_REVISION not in version.stdout+version.stderr:
        raise LocalServiceError('The cached llama.cpp build does not match the approved runtime.')
    rows = {p.name: {'bytes': p.stat().st_size, 'sha256': _hash(p)} for p in paths}
    missing = []
    for name, row in rows.items():
        target = RUNTIME_DIR/name
        if target.exists():
            if target.stat().st_size != row['bytes'] or _hash(target) != row['sha256']:
                raise LocalServiceError('Owned runtime differs from its cached source; explicit repair required.')
        else:
            missing.append(name)
    if budget is None:
        budget = StorageBudget(ROOT if SHARED_DATA.is_relative_to(ROOT) else SHARED_DATA, metadata_path=DATA/'gemma-runtime-budget.json')
        budget.scan_now()
    reservation = budget.reserve(sum(rows[n]['bytes'] for n in missing)+16384)
    added = 0
    manifest = RUNTIME_DIR/'manifest.json'
    previous = manifest.stat().st_size if manifest.exists() else 0
    try:
        RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
        for name in missing:
            target = RUNTIME_DIR/name
            with (source/name).open('rb') as src, target.open('xb') as dst:
                shutil.copyfileobj(src, dst, 1024*1024)
            added += target.stat().st_size
            if _hash(target) != rows[name]['sha256']:
                raise LocalServiceError('Runtime copy failed its local integrity check.')
        manifest.write_text(json.dumps({'revision': RUNTIME_REVISION, 'source': str(source),
                                       'files': rows}, indent=2), encoding='utf-8')
    finally:
        # Account partial writes too; a failed local copy is still disk usage.
        added = sum((RUNTIME_DIR/n).stat().st_size for n in missing if (RUNTIME_DIR/n).exists())
        added += max(0, manifest.stat().st_size-previous) if manifest.exists() else 0
        budget.commit(reservation, added)
    return {'path': str(RUNTIME_DIR), 'bytes': sum(r['bytes'] for r in rows.values()),
            'revision': RUNTIME_REVISION}


def _options(*, num_threads=8, context_size=4096, temperature=0., top_p=.9,
             top_k=20, max_tokens=512, enable_thinking=False, gpu=False, gpu_device='auto',
             vision_max_tokens=VISION_MAX_TOKENS):
    if type(num_threads) is not int or not 1 <= num_threads <= 32:
        raise ValueError('num_threads must be an integer from 1 to 32.')
    if type(vision_max_tokens) is not int or vision_max_tokens not in VISION_TOKEN_CHOICES:
        raise ValueError('Gemma vision_max_tokens must be 70, 140 or 280.')
    if type(enable_thinking) is not bool:
        raise ValueError('enable_thinking must be a boolean.')
    if enable_thinking:
        raise ValueError('The tested Gemma profile uses thinking off; enable_thinking must be False.')
    if type(gpu) is not bool:
        raise ValueError('gpu must be a boolean.')
    validate_selector(gpu_device)
    if gpu and gpu_device == 'cpu':
        raise ValueError('GPU vision requires a GPU selection, not CPU.')
    sampling = validated_sampling(temperature, top_p, top_k, max_tokens, context_size,
                                  enable_thinking=enable_thinking)
    sampling['context_size'] = min(sampling['context_size'], MODEL_CONTEXT)
    return dict(num_threads=num_threads, enable_thinking=enable_thinking, gpu=gpu, gpu_device=gpu_device,
                vision_max_tokens=vision_max_tokens, **sampling)


class GemmaAgentClient:
    service_name = 'Pandora Gemma'
    supports_images = True

    def __init__(self, *, model_id=PROFILE_ID, timeout=600, **options):
        if type(timeout) not in (int, float) or not 1 <= timeout <= 1800:
            raise ValueError('timeout must be from 1 to 1800 seconds.')
        profile_spec(model_id)
        self._model_id = model_id
        self.timeout = timeout
        self.options = _options(**options)
        self.last_metrics = {}
        self._process = None
        self._client = None
        self._launch_key = None
        self._verified = None
        self._key_path = None
        self._operation = threading.RLock()
        self._options_lock = threading.Lock()
        self._process_lock = threading.RLock()
        self._log = deque(maxlen=60)
        self._active_cancel = None

    @property
    def model_id(self):
        """An owned worker never changes model identity underneath a request."""
        return self._model_id

    def configure(self, **changes):
        """Validated keys are exactly _options' signature; no paths or neurons.

        Sampling changes apply on the next request. Thread/context/image-detail changes restart
        the owned process at the next warm/request. Normal turns keep it loaded.
        """
        unknown = set(changes)-set(self.options)
        if unknown:
            raise ValueError('Unknown Gemma settings: '+', '.join(sorted(unknown)))
        with self._options_lock:
            self.options = _options(**{**self.options, **changes})

    def _fingerprint(self, options=None):
        options = self.options if options is None else options
        profile = profile_spec(self.model_id)
        files = [_local_file(profile['directory']/name) for name in profile['files']]
        for p, (expected, _) in zip(files, profile['files'].values()):
            if p.stat().st_size != expected:
                raise LocalServiceError('Cached Gemma file size changed: '+p.name)
        files += [_local_file(RUNTIME_DIR/n) for n in (*RUNTIME_FILES, 'manifest.json')]
        if options['gpu']:
            files += [_local_file(CACHED_RUNTIME_SOURCE/n) for n in (*RUNTIME_FILES, *CUDA_RUNTIME_FILES)]
        return tuple((str(p), p.stat().st_size, p.stat().st_mtime_ns) for p in files)

    def _verify(self, options=None):
        options = self.options if options is None else options
        fingerprint = self._fingerprint(options)
        if fingerprint == self._verified:
            return
        profile = profile_spec(self.model_id)
        for name, (_, digest) in profile['files'].items():
            if _hash(profile['directory']/name) != digest:
                raise LocalServiceError('Cached Gemma hash mismatch; automatic repair/download is prohibited.')
        manifest = RUNTIME_DIR/'manifest.json'
        if manifest.stat().st_size > 16384:
            raise LocalServiceError('Invalid owned runtime manifest.')
        document = json.loads(manifest.read_text(encoding='utf-8'))
        if document.get('revision') != RUNTIME_REVISION or set(document.get('files', {})) != set(RUNTIME_FILES):
            raise LocalServiceError('Owned runtime manifest mismatch.')
        for name, row in document['files'].items():
            path = RUNTIME_DIR/name
            if path.stat().st_size != row['bytes'] or _hash(path) != row['sha256']:
                raise LocalServiceError('Owned runtime integrity check failed.')
            if options['gpu']:
                shared = CACHED_RUNTIME_SOURCE/name
                if shared.stat().st_size != row['bytes'] or _hash(shared) != row['sha256']:
                    raise LocalServiceError('Cached GPU runtime differs from the approved Gemma build; no download or substitution was made.')
        self._verified = fingerprint

    def status(self):
        try:
            self._fingerprint()  # Local stat only, no HTTP or model loading.
            error = None
        except (LocalServiceError, OSError) as exc:
            error = str(exc)
        process = self._process
        resident = bool(process and process.poll() is None)
        actual_gpu = self.resident_gpu_device
        return {'model': self.model_id, 'ready': error is None, 'resident': resident,
                'pid': process.pid if resident else None, 'error': error,
                'supports_images': True, 'image_status': 'local projector cached' if not error else 'unavailable',
                'device': (actual_gpu or 'cpu') if resident else (self.options['gpu_device'] if self.options['gpu'] else 'cpu'),
                'gpu_layers': 'auto' if (bool(actual_gpu) if resident else self.options['gpu']) else 0,
                'projector_gpu': bool(actual_gpu) if resident else self.options['gpu'],
                'resident_gpu_device': actual_gpu,
                'runtime_revision': RUNTIME_REVISION}

    @property
    def resident_gpu_device(self):
        """Actual loaded worker placement, including a pending settings change."""
        if (self._process is not None and self._process.poll() is None and self._launch_key
                and len(self._launch_key) >= 4 and self._launch_key[2]):
            return self._launch_key[3]
        return None

    def models(self):
        return [self.model_id] if self.status()['ready'] else []

    def _command(self, port, key_path, options=None):
        options = options or self.options
        profile = profile_spec(self.model_id)
        model, projector = (profile['directory']/name for name in profile['files'])
        command = [str(_runtime_directory(options['gpu'])/'llama-server.exe'), '--model', str(model), '--mmproj', str(projector),
                '--alias', self.model_id, '--host', '127.0.0.1', '--port', str(port),
                '--api-key-file', str(key_path), '--offline', '--threads', str(options['num_threads']),
                '--threads-batch', str(options['num_threads']), '--ctx-size', str(options['context_size']),
                '--parallel', '1', '--batch-size', str(MULTIMODAL_BATCH_SIZE),
                '--ubatch-size', str(MULTIMODAL_BATCH_SIZE),
                '--image-min-tokens', '70', '--image-max-tokens', str(options['vision_max_tokens']),
                '--cache-ram', '0', '--no-webui', '--no-webui-mcp-proxy',
                '--reasoning', 'off', '--reasoning-budget', '0']
        if options['gpu']:
            # Let the loader fit GPU layers and retain the rest on CPU. The
            # explicit context stays fixed; keep headroom for vision scratch.
            command += ['--device', 'CUDA0', '--split-mode', 'none', '--main-gpu', '0',
                        '--fit', 'on', '--fit-target', '1536']
        else:
            command += ['--device', 'none', '-ngl', '0', '--no-mmproj-offload']
        return command

    def _drain(self, process):
        try:
            for line in iter(process.stdout.readline, ''):
                self._log.append(line.rstrip()[-1200:])
        except (OSError, ValueError):
            pass  # Owned shutdown can close the pipe while the drain is waiting.

    def _ensure(self, cancel):
        with self._options_lock:
            options = dict(self.options)
        selected = resolve_gpu(options['gpu_device'], role='image') if options['gpu'] else None
        if selected:
            options['gpu_device'] = selected['uuid']
        self._verify(options)
        key = (options['num_threads'], options['context_size'], options['gpu'], options['gpu_device'],
               options['vision_max_tokens'])
        with self._process_lock:
            if self._process and (self._process.poll() is not None or key != self._launch_key):
                self._stop()
            if not self._process:
                # File sizes are not a GPU admission test: --fit accounts for
                # context/KV memory and can place only part of the model on GPU.
                with socket.socket() as sock:
                    sock.bind(('127.0.0.1', 0)); port = sock.getsockname()[1]
                secret = secrets.token_urlsafe(32)
                SESSION_DIR.mkdir(parents=True, exist_ok=True)
                key_path = SESSION_DIR/('private-'+secrets.token_hex(8)+'.key')
                with key_path.open('x', encoding='ascii') as stream:
                    stream.write(secret)
                key_path.chmod(0o600)
                self._key_path = key_path
                environment = {k: v for k, v in os.environ.items() if not k.startswith('LLAMA_ARG_')}
                environment.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                                   HF_DATASETS_OFFLINE='1')
                environment = worker_gpu_environment(options['gpu_device'] if selected else 'cpu',
                                                     role='image', env=environment)
                self._log.clear()
                try:
                    self._process = subprocess.Popen(self._command(port, key_path, options), cwd=_runtime_directory(options['gpu']),
                        env=environment, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace',
                        creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
                except BaseException:
                    key_path.unlink(missing_ok=True); self._key_path = None
                    raise
                self._client = LlamaCppClient(f'http://127.0.0.1:{port}', timeout=self.timeout,
                    supports_images=True, api_key=secret, num_threads=options['num_threads'],
                    enable_thinking=False, cpu_only=not options['gpu'],
                    **{name: options[name] for name in ('temperature', 'top_p', 'top_k', 'max_tokens', 'context_size')})
                self._launch_key = key
                threading.Thread(target=self._drain, args=(self._process,), daemon=True).start()
        started = time.monotonic()
        while not cancel.is_set():
            if not self._process or self._process.poll() is not None:
                detail = '\n'.join(list(self._log)[-12:])
                raise LocalServiceError('Private Gemma server exited during initialization. '+detail)
            try:
                if self.model_id in self._client.models():
                    if self._key_path:
                        self._key_path.unlink(missing_ok=True); self._key_path = None
                    sampling = {k: options[k] for k in ('temperature', 'top_p', 'top_k', 'max_tokens', 'context_size', 'enable_thinking')}
                    self._client.sampling = validated_sampling(**sampling)
                    self._client.enable_thinking = options['enable_thinking']
                    return True
            except LocalServiceError:
                pass
            if time.monotonic()-started > self.timeout:
                raise LocalServiceError('Private Gemma initialization timed out; model remains owned until stopped.')
            cancel.wait(.1)
        return False

    def _validate_model(self, model):
        if model != self.model_id:
            raise LocalServiceError('This client accepts only the approved cached Gemma profile.')

    def warm(self, model, cancel, system_prompt=None):
        self._validate_model(model)
        if system_prompt is not None:
            if not isinstance(system_prompt,str):
                raise ValueError('The system prompt must be text.')
            bounded_messages([{'role':'system','content':system_prompt}], **conversation_budget(self.options | {'max_tokens': 1}))
        with self._operation:
            started = time.perf_counter(); self.last_metrics = {}
            if cancel.is_set() or not self._ensure(cancel):
                return {}
            try:
                self._active_cancel = cancel
                self._client.warm(model, cancel, system_prompt)
                self.last_metrics = {**self._client.last_metrics,
                                     'agent_warmup_seconds': time.perf_counter()-started}
                return dict(self.last_metrics)
            finally:
                self._active_cancel = None

    def _stream(self, model, messages, cancel, *, plan=False):
        self._validate_model(model)
        started = time.perf_counter()
        # Reject malformed/remote images before even starting the process.
        messages = bounded_messages(messages, **conversation_budget(self.options), allow_images=not plan)
        with self._operation:
            self.last_metrics = {}
            if cancel.is_set() or not self._ensure(cancel):
                return
            setup_seconds = time.perf_counter()-started
            client = self._client
            try:
                self._active_cancel = cancel
                method = client.stream_plan if plan else client.stream_chat
                yield from method(model, messages, cancel)
            finally:
                self.last_metrics = dict(client.last_metrics)
                self.last_metrics['agent_setup_seconds'] = setup_seconds
                self.last_metrics['agent_total_seconds'] = time.perf_counter()-started
                if 'agent_first_token_seconds' in self.last_metrics:
                    self.last_metrics['agent_first_token_seconds'] += setup_seconds
                self._active_cancel = None

    def stream_chat(self, model, messages, cancel):
        yield from self._stream(model, messages, cancel)

    def stream_plan(self, model, messages, cancel):
        yield from self._stream(model, messages, cancel, plan=True)

    def _stop(self):
        process = self._process
        self._process = None; self._client = None; self._launch_key = None
        if process and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=8)
            except subprocess.TimeoutExpired:
                process.kill(); process.wait(timeout=5)
        if process and process.stdout:
            process.stdout.close()
        if self._key_path:
            self._key_path.unlink(missing_ok=True); self._key_path = None

    def unload(self, model=None):
        self._validate_model(self.model_id if model is None else model)
        self.close()

    def close(self):
        if self._active_cancel:
            self._active_cancel.set()
        with self._process_lock:
            self._stop()
