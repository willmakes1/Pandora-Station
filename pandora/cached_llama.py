"""Launch an owned, offline llama.cpp server for a selected local GGUF."""
from contextlib import contextmanager, ExitStack
import hashlib
import json
import os
import secrets
import socket
import subprocess
import tempfile
import threading
import time
import sys
from pathlib import Path

from .background_coder import CACHE, MODEL, MODEL_BYTES, SERVER, available_memory
from .cache import CacheMissing, ModelCache, SPECS, QWEN4_MODEL_ID, QWEN4_MODEL_IDS, QWEN4_IQ4_XS_ID, DORY2_MODEL_ID, DORY2_MODEL_IDS, DORY2_Q4_MODEL_ID, LFM25_MODEL_ID, is_dory_q4_model
from .config import (DORY_LOOPS_DEFAULT, DORY_DRAFT_TOKENS_DEFAULT, validate_dory_draft_tokens,
                     validate_dory_loops, validate_dory_self_draft, validate_dory_lookup_draft,
                     DORY_LANES_DEFAULT, DORY_LOOKAHEAD_DEFAULT, validate_dory_q4_lanes,
                     validate_dory_lane_count, validate_dory_lookahead, validate_dory_plain_q4,
                     DORY_DRAFT_WINDOW_MAX_DEFAULT, validate_dory_adaptive_draft, validate_dory_draft_window_max,
                     DORY_PARALLEL_WINDOW_DEFAULT, validate_dory_parallel_draft, validate_dory_parallel_window,
                     validate_dory_draft_modes)
from .config import (DATA, SHARED_DATA, profile_environment, STRATA_VISION_TOKEN_DEFAULT,
                     STRATA_PREFILL_DEFAULT, QWEN4_MTP_DEPTH_DEFAULT, validate_strata_vision_tokens,
                     validate_strata_prefill, validate_qwen4_mtp_depth, validate_strata_qwen4_dflash2, LLAMA_QWEN4_DEFAULTS,
                     validate_strata_shared_lanes, validate_strata_lane_budget, STRATA_LANE_BUDGET_DEFAULT, validate_strata_lane_version,
                     effective_llama_tuning, validate_strata_coordinated)
from .conversation import LlamaCppClient, LocalServiceError, MODEL_TIMEOUT, bounded_messages, conversation_budget
from .owned_process import OwnedProcessJob
from .model_context import capped_context
from .gpu_devices import resolve_gpu, validate_selector, worker_gpu_environment
from .llamampere_runtime import (MODEL_ID as AMPERE_MODEL_ID, runtime_files as ampere_runtime_files,
                                CUDA_STACK_LIMIT_BYTES as AMPERE_CUDA_STACK_LIMIT_BYTES)
from .native_runtime_diagnostics import launch_metadata, persist_failure, diagnostic_tail
from .platform_runtime import native_llama_server


SHARED_MODELS = {
    "nemotron-3-nano-4b": (CACHE / "models/llama-cpp/NVIDIA-Nemotron-3-Nano-4B-GGUF/NVIDIA-Nemotron3-Nano-4B-Q4_K_M.gguf", 2837072864),
    "gemma-4-12b-qat": (CACHE / "models/llama-cpp/gemma-4-12B-it-qat-q4_0-gguf/gemma-4-12b-it-qat-q4_0.gguf", 6975877728),
    "nemotron-3-super-120b": (MODEL, MODEL_BYTES),
}
QWEN36_MODEL_ID = 'qwen36-35b-a3b-q4'
STRATA_MODELS = {*QWEN4_MODEL_IDS, QWEN36_MODEL_ID, *DORY2_MODEL_IDS}
PANDORA_MODELS = (QWEN4_MODEL_ID, QWEN4_IQ4_XS_ID, "qwen35-9b-q4", "qwen36-35b-a3b-q4", "qwen38-27b-q4", AMPERE_MODEL_ID, DORY2_MODEL_ID, DORY2_Q4_MODEL_ID, "gpt-oss-20b-mxfp4", "devstral-small-2-q4",
                  "kimi-linear-48b-q4", "kimi-vl-thinking-q4", LFM25_MODEL_ID)
VISION_PROJECTORS = {**dict.fromkeys(QWEN4_MODEL_IDS, 'qwen4-projector-f16'), "kimi-vl-thinking-q4": "kimi-vl-projector-f16",
                     QWEN36_MODEL_ID: 'qwen36-35b-projector-f16',
                     "qwen35-9b-q4": "qwen35-9b-projector-f16",
                     "qwen38-27b-q4": "qwen38-27b-projector-f16",
                     AMPERE_MODEL_ID: "qwen38-27b-projector-f16"}

LOCAL_SERVER = native_llama_server(SHARED_DATA)


def _dory_mode(*, q4=False, lanes=False, self_draft=False, lookup=False):
    """Record weight precision and active proposal path without prompt content."""
    if lanes:
        return 'shared_q4_lookup' if lookup else 'shared_q4'
    precision = 'q4' if q4 else 'q8'
    if lookup:
        return 'lookup_' + precision
    if self_draft:
        return 'loopdraft_' + precision
    return 'plain_q4' if q4 else 'q8'


def legacy_runtime_executable():
    """Prefer the local Pandora install, retaining the owner's legacy runtime.

    The installer must provision the complete compatible llama.cpp runtime
    (including DLLs) here. No PATH lookup, acquisition, or execution happens in
    discovery; a present but broken local install is not silently substituted.
    """
    if sys.platform == 'darwin':
        return native_llama_server(SHARED_DATA)
    return LOCAL_SERVER if LOCAL_SERVER.is_file() else SERVER


def cached_runtime_options(settings):
    """Keep extra fit headroom when a voice worker can share the reasoner GPU."""
    from .compute_policy import devices_share_gpu
    voice_shares_gpu = any(devices_share_gpu(settings, 'reasoning', role)
                           for role in ('speech', 'studio'))
    ampere_headless = settings.get('agent_model') == AMPERE_MODEL_ID and not settings.get('speech_models_enabled', True)
    result = {
        'threads_batch': settings.get('agent_native_batch_threads', settings.get('agent_native_threads', 8)),
        'route_reasoning_budget_tokens': settings.get('agent_route_reasoning_budget', 65536),
        'lookup_reasoning_budget_tokens': settings.get('agent_lookup_reasoning_budget', 16384),
        'routine_reasoning_effort': settings.get('agent_routine_reasoning_effort', 'low'),
        # Auto-fit still measures free VRAM. A separate voice card leaves a
        # smaller, but bounded, allowance for display and allocation changes.
        'gpu_reserve_mib': 512 if ampere_headless else 2048 if voice_shares_gpu else 1024,
    }
    native = False
    if settings.get('agent_model') in QWEN4_MODEL_IDS:
        from .model_runtimes import runtime_engine_for
        effort = settings.get('agent_reasoning_effort', 'xhigh')
        engine = runtime_engine_for(settings)
        native = engine == 'llama_cpp_qwen4'
        result.update(runtime_engine=engine,
                      mtp_enabled=(settings.get('agent_strata_qwen4_mtp') is True if engine == 'strata'
                                   else native and bool(settings.get('agent_qwen4_mtp', False))),
                      # Qwen4's level while reasoning is on (Strata and llama.cpp); OFF is enable_thinking=False.
                      reasoning_effort=effort if effort in ('low', 'high', 'xhigh') else 'xhigh')
        if (sys.platform == 'win32' and engine == 'strata' and settings['agent_model'] == QWEN4_IQ4_XS_ID
                and validate_strata_qwen4_dflash2(settings.get('agent_strata_qwen4_dflash2', False))):
            # The saved MTP and helper preferences resume when DFlash2 is off.
            result.update(strata_dflash2=True, mtp_enabled=False)
            result['strata_coordinated'] = validate_strata_coordinated(settings.get('agent_strata_qwen4_coordinated', False))
            # Retired Shared Lanes settings remain readable in historical
            # records. New settings-driven launches use ordinary acceleration;
            # the explicit low-level lane APIs retain their existing contract.
        if result['mtp_enabled']:
            result['mtp_depth'] = validate_qwen4_mtp_depth(settings.get('agent_qwen4_mtp_depth', QWEN4_MTP_DEPTH_DEFAULT))
        if native:
            tuning = effective_llama_tuning(settings, gpu=settings.get('reasoning_gpu_device') != 'cpu')
            result.update(llama_tuning=tuning,
                          gpu_reserve_mib=max(result['gpu_reserve_mib'], tuning['agent_llama_reserve_mib']))
    elif settings.get('agent_model') in DORY2_MODEL_IDS:
        from .model_runtimes import runtime_engine_for
        result.update(runtime_engine=runtime_engine_for(settings), mtp_enabled=False,
                      reasoning_effort=settings.get('agent_reasoning_effort', 'high'),
                      dory_loops=validate_dory_loops(settings.get('dory_loops', DORY_LOOPS_DEFAULT)))
        if result['runtime_engine'] == 'strata_dory':
            draft = validate_dory_self_draft(settings.get('agent_dory_self_draft', False))
            lookup = validate_dory_lookup_draft(settings.get('agent_dory_lookup_draft', False))
            q4 = validate_dory_q4_lanes(settings.get('agent_dory_q4_lanes', False))
            plain_q4 = validate_dory_plain_q4(settings.get('agent_dory_plain_q4', False))
            if is_dory_q4_model(settings.get('agent_model')):
                plain_q4 = not q4  # Source precision is intrinsic, not a conversion toggle.
            adaptive = validate_dory_adaptive_draft(settings.get('agent_dory_adaptive_draft', False))
            parallel = validate_dory_parallel_draft(settings.get('agent_dory_parallel_draft', False))
            validate_dory_draft_modes(adaptive, parallel, lookup=lookup, self_draft=draft,
                                     q4_lanes=q4, plain_q4=plain_q4)
            result['dory_self_draft'] = draft and result['dory_loops'] != 1
            result['dory_lookup_draft'] = lookup
            result['dory_q4_lanes'] = q4
            result['dory_plain_q4'] = plain_q4
            if q4:
                result['dory_lane_count'] = validate_dory_lane_count(settings.get('agent_dory_lane_count', DORY_LANES_DEFAULT))
                result['dory_lookahead'] = validate_dory_lookahead(settings.get('agent_dory_lookahead', DORY_LOOKAHEAD_DEFAULT))
            if result['dory_self_draft'] or lookup:
                result['dory_draft_tokens'] = validate_dory_draft_tokens(
                    settings.get('agent_dory_draft_tokens', DORY_DRAFT_TOKENS_DEFAULT))
                result['dory_adaptive_draft'] = adaptive
                result['dory_parallel_draft'] = parallel
                if result['dory_parallel_draft']:
                    result['dory_parallel_window'] = validate_dory_parallel_window(
                        settings.get('agent_dory_parallel_window', DORY_PARALLEL_WINDOW_DEFAULT))
                if result['dory_adaptive_draft']:
                    result['dory_draft_window_max'] = validate_dory_draft_window_max(
                        settings.get('agent_dory_draft_window_max', DORY_DRAFT_WINDOW_MAX_DEFAULT))
        if result['runtime_engine'] in ('strata', 'strata_dory'):
            result['prompt_cache'] = settings.get('agent_strata_prompt_cache') is True
        return result
    elif settings.get('agent_model') == QWEN36_MODEL_ID:
        from .model_runtimes import runtime_engine_for
        engine = runtime_engine_for(settings)
        if engine != 'auto':
            result.update(runtime_engine=engine, mtp_enabled=False)
    if result.get('runtime_engine') == 'strata' or (native and sys.platform == 'win32'
            and settings.get('reasoning_gpu_device') != 'cpu'):
        result['vision_gpu_device'] = settings.get('agent_strata_vision_gpu_device', 'cpu')
        placements = settings.get('agent_strata_vision_devices') or {}
        if isinstance(placements, dict):
            result['vision_gpu_device'] = placements.get(settings.get('agent_model'), result['vision_gpu_device'])
    if result.get('runtime_engine') == 'strata':
        # Exact-prefix prompt reuse is an owner opt-in; the default reads each prompt in full.
        result['prompt_cache'] = bool(settings.get('agent_strata_prompt_cache', False))
        if settings.get('agent_model') in QWEN4_MODEL_IDS:
            from .strata_vision import qwen4_vision_tokens
            result['strata_prefill'] = validate_strata_prefill(settings.get('agent_strata_prefill', STRATA_PREFILL_DEFAULT))
            result['vision_min_tokens'], result['vision_max_tokens'] = qwen4_vision_tokens(settings)
            result['helper_gpu_device'] = ('cpu' if result.get('strata_dflash2') else
                                           settings.get('agent_strata_helper_gpu_device', 'cpu'))
            result['helper_cache_mib'] = settings.get('agent_strata_helper_cache_mib', 3072)
    return result


def _runtime_controls(threads, threads_batch, gpu_reserve_mib):
    threads_batch = threads if threads_batch is None else threads_batch
    if type(threads_batch) is not int or not 1 <= threads_batch <= 256:
        raise ValueError('Prompt CPU threads must be an integer between 1 and 256.')
    if type(gpu_reserve_mib) is not int or gpu_reserve_mib < 512:
        raise ValueError('GPU reserve must be an integer of at least 512 MiB.')
    return threads_batch, gpu_reserve_mib


def cached_projector(model, cache=None):
    """Resolve the explicitly registered local projector; never auto-download."""
    identifier = VISION_PROJECTORS.get(model)
    if identifier is None:
        if isinstance(model, str) and model.startswith('local-gguf-'):
            from .local_model_registry import custom_model
            row = custom_model(model)
            return Path(row['projector']) if row and row.get('projector') else None
        return None
    cache = cache or ModelCache()
    return cache.resolve(identifier) / SPECS[identifier].required[0]


class _HarmonyClient(LlamaCppClient):
    """Begin host-constrained generation in the Harmony final-answer channel."""

    def _completion_request(self, payload, cancel):
        if 'grammar' not in payload:
            return super()._completion_request(payload, cancel)
        with self._open('/apply-template', {'messages': payload['messages']}, cancel=cancel) as response:
            if response is None:
                return '/completion', {}
            prompt = json.load(response).get('prompt')
        if not isinstance(prompt, str) or not prompt.endswith('<|start|>assistant'):
            raise LocalServiceError("The installed GPT-OSS template did not return an assistant turn.")
        return '/completion', {
            'prompt': prompt + '<|channel|>final<|message|>', 'grammar': payload['grammar'],
            'n_predict': payload.get('max_tokens', -1), 'temperature': 0, 'seed': 0,
            'stream': True, 'cache_prompt': True,
        }

    def _completion_event(self, event, path):
        if path != '/completion':
            return event
        finish = None
        if event.get('stop'):
            reason = event.get('stop_type')
            finish = 'stop' if reason in {'eos', 'word'} else 'length' if reason == 'limit' else 'unknown'
            if event.get('truncated'):
                # Keep the terminal counts and outward partial output available
                # to the same length-recovery path as chat-completion providers.
                self.last_metrics['agent_context_truncated'] = True
                finish = 'length'
        return {'choices': [{'delta': {'content': event.get('content', '')}, 'finish_reason': finish}],
                'usage': {'prompt_tokens': event.get('tokens_evaluated'), 'completion_tokens': event.get('tokens_predicted')},
                'timings': event.get('timings', {})}


def cached_models():
    executable = legacy_runtime_executable()
    legacy_runtime = executable.is_file()
    result = {}
    cache = ModelCache()
    for name in PANDORA_MODELS:
        if sys.platform == 'darwin' and not legacy_runtime and name not in DORY2_MODEL_IDS:
            continue
        if sys.platform == 'darwin' and name == AMPERE_MODEL_ID:
            continue  # This artifact requires a CUDA-only patched runtime.
        if not legacy_runtime and name not in QWEN4_MODEL_IDS and name not in (AMPERE_MODEL_ID, *DORY2_MODEL_IDS):
            continue
        try:
            path = cache.resolve(name) / SPECS[name].required[0]
            cached_projector(name, cache)
            if name == AMPERE_MODEL_ID:
                ampere_runtime_files(cache)
            if name in DORY2_MODEL_IDS:
                from . import dory_runtime
                if not dory_runtime.native_available():
                    dory_runtime.runtime_files(verify=False)
            result[name] = path
        except CacheMissing:
            continue
    for name, (path, size) in SHARED_MODELS.items():
        if legacy_runtime and path.is_file() and path.stat().st_size == size:
            result[name] = path
    if legacy_runtime:
        from .local_model_registry import custom_model_catalog
        result.update({row['id']: Path(row['path']) for row in custom_model_catalog() if row['available']})
    if not result and not legacy_runtime:
        raise LocalServiceError(f'No usable cached runtime/model pair; llama.cpp is missing: {executable}')
    return result


class _CachedRequestLease:
    """Serialize admission/startup, then retain a bounded shared request lease."""
    def __init__(self, server, cancel):
        self.server, self.cancel = server, cancel
        self.startup_owned = self.reserved = False

    def acquire(self):
        while not self.cancel.is_set():
            if self.server.lease.acquire(timeout=.1):
                self.startup_owned = True
                return True
        return False

    def admit(self, identity, prompt_cache):
        server = self.server
        if server.parallel_slots == 1:
            return not self.cancel.is_set()
        while not self.cancel.is_set():
            with server._requests_changed:
                matching = (server.identity == identity and server.prompt_cache == prompt_cache
                            and server.process is not None and server.process.poll() is None)
                if (not server._close_when_idle and server._active_requests < server.parallel_slots
                        and (server._active_requests == 0 or matching)):
                    server._active_requests += 1
                    self.reserved = True
                    return True
                # Let the owning request finish or another admitted initializer
                # run. No identity change may replace a worker in active use.
                self.release_startup()
                server._requests_changed.wait(.1)
            if not self.acquire():
                return False
        return False

    def release_startup(self):
        if self.startup_owned:
            self.startup_owned = False
            self.server.lease.release()

    def finish(self):
        server = self.server
        try:
            if self.reserved:
                with server._requests_changed:
                    self.reserved = False
                    server._active_requests -= 1
                    try:
                        if not server._active_requests and server._close_when_idle:
                            server._close_worker(cancelled=server._close_cancelled)
                    finally:
                        server._requests_changed.notify_all()
        finally:
            self.release_startup()


class CachedLlamaServer:
    def __init__(self, *, parallel_slots=1):
        if type(parallel_slots) is not int or not 1 <= parallel_slots <= 8:
            raise ValueError('Parallel inference slots must be an integer from 1 to 8.')
        self.parallel_slots = parallel_slots
        self.lease = threading.Lock()
        self.lock = threading.RLock()
        self._requests_changed = threading.Condition(self.lock)
        self._active_requests = 0
        self._close_when_idle = self._close_cancelled = False
        self._resident_text = None
        self._previous_miss = False
        self.process = self.job = self.log = self.identity = self.keyfile = None
        self.runtime_directory = None
        # Strata prompt reuse of the resident worker. Kept beside the identity,
        # whose positions are read elsewhere; a change also retires the worker.
        self.prompt_cache = False
        self._worker_diagnostic = None
        self.last_native_runtime_diagnostic = None

    def _record_failure(self, event, process, *, error=None, client=None):
        """Called under lock; never substitute diagnostics for the original error."""
        state = self._worker_diagnostic
        if state is None or state['process'] is not process or state['intentional_stop']:
            return None
        cancel = state.get('cancel')
        if cancel is not None and cancel.is_set():
            return None
        code = process.poll()
        if state.get('exit_reference') is not None:
            reference = state['exit_reference']
        else:
            if self.runtime_directory is not None and self.log is not None:
                # The Python front end and native engine have separate logs.
                # Preserve the native failure before deleting the owned files.
                try:
                    with (Path(self.runtime_directory.name) / 'engine.log').open('rb') as stream:
                        stream.seek(max(0, stream.seek(0, 2) - 65536))
                        self.log.write(b'\nStrata native engine tail:\n' + stream.read())
                        self.log.flush()
                except OSError:
                    pass
            reference = persist_failure(state['metadata'], self.log if self.process is process else None,
                event=event, exit_code=code, pid=getattr(process, 'pid', None), error=error,
                generation_id=getattr(client, 'last_generation_id', None))
            if reference is not None and code is not None:
                state['exit_reference'] = reference
        if reference is not None:
            self.last_native_runtime_diagnostic = reference
            if isinstance(error, LocalServiceError):
                error.native_runtime_diagnostic = dict(reference)
        return reference

    def _watch_worker(self, process):
        try:
            code = process.wait()
            if type(code) is not int:
                return
            with self.lock:
                if self.process is process:
                    self._record_failure('unexpected_exit', process)
        except (OSError, ValueError):
            pass

    def close(self, *, cancelled=False):
        with self.lock:
            if self.parallel_slots > 1 and self._active_requests:
                # Cancellation closes only its own HTTP request. Explicit
                # unload/shutdown waits for every in-flight request to return.
                self._close_when_idle = True
                self._close_cancelled = self._close_cancelled or cancelled
                return
            self._close_worker(cancelled=cancelled)

    def _reset_worker(self, *, cancelled=False):
        """Initializer owns the startup lease and no other request is active."""
        if self.parallel_slots == 1:
            self.close(cancelled=cancelled)
        else:
            self._close_worker(cancelled=cancelled)

    def _close_worker(self, *, cancelled=False):
        with self.lock:
            self._close_when_idle = self._close_cancelled = False
            self._resident_text = None
            self._previous_miss = False
            from .gpu_resource_leases import unregister
            unregister(self)
            if self.process is not None:
                # Capture an already-dead worker before closing its anonymous log.
                # An exit caused by the close below is always intentional.
                if not cancelled and self.process.poll() is not None:
                    self._record_failure('unexpected_exit', self.process)
                if self._worker_diagnostic is not None:
                    self._worker_diagnostic['intentional_stop'] = True
            if self.job:
                if self.runtime_directory is not None:
                    self.job.close(wait_timeout=10)
                else:
                    self.job.close()
            if self.process:
                if self.process.poll() is None:
                    self.process.kill()
                self.process.wait(timeout=8)
            if self.log:
                self.log.close()
            if self.keyfile:
                self.keyfile.unlink(missing_ok=True)
            if self.runtime_directory is not None:
                from .strata_runtime import cleanup_directory
                cleanup_directory(self.runtime_directory)
                self.runtime_directory = None
            self.process = self.job = self.log = self.identity = self.keyfile = None
            self.prompt_cache = False

    def _can_spare_prefix(self, metrics):
        """Give a new prefix one foreground opportunity before borrowing."""
        reused = metrics.get('agent_reused_prefix_tokens')
        if not self.prompt_cache:
            self._previous_miss = False
            return not reused
        # A cold fill has no hits yet. Unknown cache state, a hit or a
        # previous borrow restarts the two-consecutive-misses requirement.
        previous = self._previous_miss
        self._previous_miss = type(reused) is int and reused == 0
        return previous and self._previous_miss

    def _validate_parallel_engine(self, model, engine, *, mtp_enabled=False):
        if self.parallel_slots == 1:
            return
        from .alternative_runtime import DEFAULT_QWEN4_ENGINE
        effective = DEFAULT_QWEN4_ENGINE if model in QWEN4_MODEL_IDS and engine == 'auto' else engine
        supported = (effective == 'llama_cpp_qwen4' if model in QWEN4_MODEL_IDS
                     else effective == 'auto')
        if (not supported or model == AMPERE_MODEL_ID or model in DORY2_MODEL_IDS or mtp_enabled):
            raise LocalServiceError(
                'Parallel controller requests require standard llama.cpp without speculative MTP. '
                'Select one worker for this specialized engine/model; its settings will not be changed.',
                failure_kind='configuration')

    def _validate_parallel_ready(self, client, context):
        """Confirm the backend retained every slot's requested context."""
        props = client._json('/props')
        slots = props.get('total_slots') if isinstance(props, dict) else None
        defaults = props.get('default_generation_settings') if isinstance(props, dict) else None
        actual = defaults.get('n_ctx') if isinstance(defaults, dict) else None
        if (type(slots) is not int or slots != self.parallel_slots
                or type(actual) is not int or actual < context):
            raise LocalServiceError(
                f'The local parallel worker did not confirm {self.parallel_slots} slots with '
                f'{context:,} context each (reported slots={slots!r}, context={actual!r}). '
                'No controller request was submitted.', failure_kind='configuration')
        return actual

    @contextmanager
    def borrow_text(self, ticket, cancel):
        """One opportunistic request on this exact, already loaded worker.

        No worker admission, GPU handoff, unload, model switch, or queue.
        The regular exclusive inference lease still owns the entire request.
        """
        if self.parallel_slots > 1 or ticket is None or cancel.is_set() or not self.lease.acquire(blocking=False):
            yield None
            return
        try:
            client = None
            with self.lock:
                saved = self._resident_text
                if (saved and saved[0] is ticket and saved[1] is self.process
                        and self.process.poll() is None and not cancel.is_set()):
                    _, _, make_client, options, controls = saved
                    self._resident_text = None
                    self._previous_miss = False
                    client = make_client(self.endpoint, api_key=self.secret, **options)
                    for name, value in controls.items():
                        setattr(client, name, value)
            yield client
        finally:
            self.lease.release()

    def text_ticket(self, model):
        if self.parallel_slots > 1:
            return None
        saved = self._resident_text
        if saved and self.identity and self.identity[0] == model and not self.lease.locked():
            return saved[0]
        return None

    @contextmanager
    def _park_vision(self, expected_process, cancel):
        """Lease only the secondary image encoder; text inference stays resident."""
        with self.lock:
            current = self.process is expected_process and self.process.poll() is None
            endpoint, secret = getattr(self, 'endpoint', None), getattr(self, 'secret', None)
        if not current:
            yield
            return
        client = LlamaCppClient(endpoint, api_key=secret, timeout=40)
        lease_id = secrets.token_hex(16)
        attempted = False
        try:
            while not cancel.is_set():
                attempted = True
                try:
                    with client._open('/v1/pandora/vision/park',
                            {'lease_id': lease_id, 'wait_seconds': 1}, cancel=cancel) as response:
                        result = json.load(response) if response is not None else {}
                    if result.get('lease_id') == lease_id and result.get('parked'):
                        break
                    if not cancel.is_set():
                        raise LocalServiceError('The vision worker did not acknowledge the GPU handoff.')
                except LocalServiceError as exc:
                    if (exc.status_code or getattr(exc.__cause__, 'code', None)) != 409:
                        raise
                    cancel.wait(.1)
            if cancel.is_set():
                from .gpu_resource_leases import ResourceLeaseCancelled
                raise ResourceLeaseCancelled('Vision handoff cancelled.')
            yield
        finally:
            # An interrupted HTTP response may still have parked the encoder.
            # Resume by our id even without an acknowledgement, independently of cancellation.
            with self.lock:
                current = self.process is expected_process and self.process.poll() is None
            if attempted and current:
                try:
                    deadline = time.monotonic() + 8
                    while True:
                        try:
                            # _json uses a fixed 15-second timeout. Reader
                            # shutdown/reload can take longer; cleanup must not
                            # inherit the cancelled render's event either.
                            with client._open('/v1/pandora/vision/resume',
                                    {'lease_id': lease_id, 'reload': True}, timeout=40) as response:
                                if response is None:
                                    raise LocalServiceError('The vision worker did not acknowledge resume.')
                                json.load(response)
                            break
                        except LocalServiceError as exc:
                            code = exc.status_code or getattr(exc.__cause__, 'code', None)
                            if code != 409:
                                raise
                            if time.monotonic() >= deadline:
                                if not cancel.is_set():
                                    raise
                                # Preserve the original cancellation exception.
                                # A healthy busy/other-owner response is not a
                                # reason to unload the independent reasoner.
                                break
                            time.sleep(.1)
                except LocalServiceError as exc:
                    # A broken owned frontend must not strand future image requests behind its lease.
                    code = exc.status_code or getattr(exc.__cause__, 'code', None)
                    if code != 409:
                        with self.lock:
                            if self.process is expected_process:
                                self.close()
                    raise

    @contextmanager
    def _park_worker(self, expected_process, cancel):
        """A helper cache shares the engine process: release it between turns.

        Callers hold the GPU gate before acquiring this inference lease. The
        next model request reloads lazily after the image generation releases it.
        """
        from .gpu_resource_leases import ResourceLeaseCancelled
        while not self.lease.acquire(timeout=.1):
            if cancel.is_set():
                raise ResourceLeaseCancelled('GPU worker handoff cancelled.')
        try:
            if cancel.is_set():
                raise ResourceLeaseCancelled('GPU worker handoff cancelled.')
            with self._requests_changed:
                while self._active_requests:
                    if cancel.is_set():
                        raise ResourceLeaseCancelled('GPU worker handoff cancelled.')
                    self._requests_changed.wait(.1)
                if self.process is expected_process:
                    self.close()
            yield
        finally:
            self.lease.release()

    def _start(self, identity, model_path):
        worker_identity = identity
        native_vision_enabled = identity[-1:] != ('text_only',)
        if not native_vision_enabled:
            identity = identity[:-1]
        name, context, gpu, threads = identity[:4]
        ampere = name == AMPERE_MODEL_ID
        executable, sidecar = ampere_runtime_files() if ampere else (legacy_runtime_executable(), None)
        qwen4 = name in QWEN4_MODEL_IDS
        strata36 = name == QWEN36_MODEL_ID and len(identity) > 7 and identity[7] == 'strata'
        dory = name in DORY2_MODEL_IDS
        engine = identity[7] if qwen4 or strata36 or dory else None
        self._validate_parallel_engine(name, engine or 'auto',
                                       mtp_enabled=bool(identity[8]) if qwen4 else False)
        dory_cuda = dory and engine == 'strata_dory'
        dory_strata = dory and engine in ('strata', 'strata_dory')
        vision_gpu_device = identity[9] if engine == 'strata' and len(identity) > 9 else 'cpu'
        llama_tuning = None
        if engine == 'llama_cpp_qwen4' and len(identity) > 10:
            vision_gpu_device = identity[10]  # native slot 9 is the optional draft depth
            if len(identity) > 11:
                llama_tuning = dict(identity[11])
        helper_gpu_device, helper_cache_mib = identity[10:12] if len(identity) > 11 and engine == 'strata' else ('cpu', 3072)
        vision_min, vision_max = (identity[12:14] if qwen4 and engine == 'strata' and len(identity) >= 14
                                  else (STRATA_VISION_TOKEN_DEFAULT, STRATA_VISION_TOKEN_DEFAULT))
        if dory:
            from . import dory_runtime
            executable = dory_runtime.runtime_files(engine if dory_strata else 'auto')
        elif qwen4:
            from .alternative_runtime import runtime_files, require_capabilities
            require_capabilities(engine, vision=native_vision_enabled, grammar=engine != 'strata', schema=True)
            executable = runtime_files(engine)
        elif strata36:
            from .strata_qwen36 import runtime_files
            executable = runtime_files()
        if ampere and not gpu:
            raise LocalServiceError('llamAmpere AI3 requires its CUDA GPU runtime. Select the RTX 3060 or switch to a standard cached model for CPU use.')
        gpu_device = identity[4] if len(identity) > 4 else 'auto'
        threads_batch, gpu_reserve_mib = _runtime_controls(
            threads, identity[5] if len(identity) > 5 else None,
            identity[6] if len(identity) > 6 else 2048)
        projector = cached_projector(name) if native_vision_enabled else None
        model_bytes = (sum(x[1] for x in SPECS[name].files) if qwen4 else model_path.stat().st_size)
        if model_bytes > 12 * 1024**3 and available_memory() < model_bytes + 8 * 1024**3:
            raise LocalServiceError("Insufficient free system RAM for this hybrid model. Choose a smaller cached model.")
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        self.endpoint = f"http://127.0.0.1:{port}"
        self.secret = secrets.token_urlsafe(32)
        with tempfile.NamedTemporaryFile(mode="w", delete=False) as key:
            self.keyfile = Path(key.name)
            key.write(self.secret)
        # Bound reusable prefixes in RAM; q8 KV reduces long-context GPU pressure.
        qwen_long_context = sys.platform != 'darwin' and gpu and name in {"qwen35-9b-q4", "qwen36-35b-a3b-q4", "qwen38-27b-q4"} and context >= 65536
        prefix_cache_mib = 8192 if (qwen_long_context or ampere) and available_memory() >= 32 * 1024**3 else 128
        command = [str(executable), "-m", str(model_path), "--alias", name, "--offline",
                   "--host", "127.0.0.1", "--port", str(port), "--api-key-file", str(self.keyfile),
                   "--no-webui", "--no-webui-mcp-proxy", "--timeout", str(MODEL_TIMEOUT),
                   "--metrics",
                   "-c", str(context), "-np", "1", "-t", str(threads), "-tb", str(threads_batch),
                   "--cache-ram", str(prefix_cache_mib)]
        from .qwen_reasoned_tools import QWEN_MODELS
        if name in QWEN_MODELS or dory:
            # Historical assistant observations (including reconsiderations)
            # are complete messages. Every Pandora request starts a fresh
            # assistant turn, never continuation of the last observation.
            command += ['--no-prefill-assistant']
        if name == LFM25_MODEL_ID:
            # Liquid's published generation default; prompt text and the
            # embedded GGUF chat template remain unchanged.
            command += ['--repeat-penalty', '1.05']
        if ampere:
            # The preset owns the low-memory KV/LSA/MTP settings. In particular,
            # baseline q8 K/V and microbatch flags must not override this profile.
            command += ['--preset', '12dense', 'headless', '--attn-sparse-map', str(sidecar),
                        '--image-min-tokens', '1024', '--checkpoint-min-step', '1024',
                        '--cache-ram-checkpoints', '8']
        elif dory and not dory_strata:
            command += dory_runtime.native_args(identity[10], context)
        else:
            command += ['-b', '256', '-ub', '256']
        command += ["--mmproj", str(projector)] if projector is not None else ["--no-mmproj"]
        if projector is not None and (not gpu or ampere):
            # Keep AI3's 12 GB weight/cache budget intact. Only image encoding
            # runs on CPU; multimodal reasoning still uses the selected GPU.
            command += ["--no-mmproj-offload"]
        if gpu and sys.platform == 'darwin':
            # Let the native Metal backend discover its device and fit available
            # unified memory; CUDA device names are invalid on Apple GPUs.
            command += ['--fit', 'on', '--fit-target', str(gpu_reserve_mib)]
        elif gpu:
            if qwen_long_context:
                command += ["--flash-attn", "on", "--cache-type-k", "q8_0", "--cache-type-v", "q8_0"]
            command += ["--device", "CUDA0", "--split-mode", "none", "--main-gpu", "0",
                        "--fit", "on", "--fit-target", str(gpu_reserve_mib)]
        else:
            command += ["--device", "none", "-ngl", "0", "--fit", "off"]
        if name == "nemotron-3-super-120b":
            command += ["--cpu-moe", "--no-repack"]
        env = {k: v for k, v in profile_environment().items() if not k.startswith("LLAMA_ARG_")}
        env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        if sys.platform != 'darwin':
            env = worker_gpu_environment(gpu_device if gpu else 'cpu', role='reasoning', env=env)
        if ampere:
            # The pinned runtime otherwise sets the CUDA thread stack to zero.
            # Restore the driver default for the observed local-memory failure.
            env['GGML_CUDA_STACK_LIMIT'] = str(AMPERE_CUDA_STACK_LIMIT_BYTES)
        if qwen4:
            from .alternative_runtime import build_launch
            mtp_enabled = bool(identity[8])
            parallel = engine == 'strata' and identity[15:16] == ('dflash2',)
            lanes = parallel and identity[16:17] == ('shared_lanes',)
            coordinated = parallel and identity[16:17] == ('coordinated_prefetch',)
            strata_prefill = identity[14] if engine == 'strata' and len(identity) > 14 else STRATA_PREFILL_DEFAULT
            depth_slot = 15 if engine == 'strata' else 9
            mtp_depth = identity[depth_slot] if mtp_enabled and len(identity) > depth_slot else QWEN4_MTP_DEPTH_DEFAULT
            mtp = (ModelCache().resolve('qwen4-mtp-q8') / SPECS['qwen4-mtp-q8'].required[0]
                   if mtp_enabled else None)
            if engine == 'strata':
                self.runtime_directory = tempfile.TemporaryDirectory(prefix='pandora-strata-')
            launch = build_launch(engine, executable, model_path, port=port, context=context,
                                  gpu=gpu, threads=threads, threads_batch=threads_batch,
                                  projector=projector, alias=name, keyfile=self.keyfile,
                                  secret=self.secret, gpu_reserve_mib=gpu_reserve_mib, env=env,
                                  mtp=mtp, mtp_enabled=mtp_enabled, mtp_depth=mtp_depth,
                                  strata_prefill=strata_prefill, ple_mode='ram',
                                  vision_gpu_device=vision_gpu_device, prompt_cache=self.prompt_cache,
                                  vision_min_tokens=vision_min, vision_max_tokens=vision_max,
                                  helper_gpu_device=helper_gpu_device, helper_cache_mib=helper_cache_mib,
                                  **({'native_vision_enabled': False} if not native_vision_enabled else {}),
                                  **({'strata_dflash2': True} if parallel else {}),
                                  **({'strata_coordinated': True} if coordinated else {}),
                                  **({'strata_shared_lanes': True, 'strata_lane_budget': identity[17],
                                      'strata_lane_version': identity[19] if len(identity) > 19 else 1} if lanes else {}),
                                  **({'llama_tuning': llama_tuning} if llama_tuning else {}),
                                  run_directory=self.runtime_directory.name if self.runtime_directory else None)
            command, env = list(launch.command), launch.env
        elif strata36:
            from .strata_qwen36 import build_launch
            self.runtime_directory = tempfile.TemporaryDirectory(prefix='pandora-strata-q36-')
            launch = build_launch(executable, model_path, port=port, context=context,
                gpu=gpu, threads=threads, threads_batch=threads_batch, projector=projector,
                alias=name, secret=self.secret, gpu_reserve_mib=gpu_reserve_mib, env=env,
                vision_gpu_device=vision_gpu_device, prompt_cache=self.prompt_cache,
                native_vision_enabled=native_vision_enabled,
                run_directory=self.runtime_directory.name)
            command, env = list(launch.command), launch.env
        elif dory_strata:
            launch = dory_runtime.hybrid_launch(executable, model_path, port=port, context=context,
                gpu=gpu, threads=threads, threads_batch=threads_batch, loops=identity[10],
                native=dory_cuda, self_draft=identity[11] if dory_cuda else False,
                lookup_draft=dory_cuda and len(identity) > 17 and identity[17] is True,
                q4_lanes=dory_cuda and len(identity) > 20 and identity[18] is True,
                plain_q4=dory_cuda and len(identity) > 21 and identity[21] is True,
                lanes=identity[19] if dory_cuda and len(identity) > 20 and identity[18] is True else DORY_LANES_DEFAULT,
                lookahead=identity[20] if dory_cuda and len(identity) > 20 and identity[18] is True else DORY_LOOKAHEAD_DEFAULT,
                draft_tokens=identity[12] if dory_cuda else DORY_DRAFT_TOKENS_DEFAULT,
                adaptive_draft=dory_cuda and len(identity) > 14 and identity[13] is True,
                draft_window_max=identity[14] if dory_cuda and len(identity) > 14 and identity[13] is True else DORY_DRAFT_WINDOW_MAX_DEFAULT,
                parallel_draft=dory_cuda and len(identity) > 16 and identity[15] is True,
                parallel_window=identity[16] if dory_cuda and len(identity) > 16 and identity[15] is True else DORY_PARALLEL_WINDOW_DEFAULT,
                alias=name, secret=self.secret, env=env, prompt_cache=self.prompt_cache)
            command, env = list(launch.command), launch.env
        if self.parallel_slots > 1:
            # llama.cpp divides its total KV context among slots. Keep the
            # caller's (already trained-context-capped) budget in every slot.
            command[command.index('-c') + 1] = str(context * self.parallel_slots)
            command[command.index('-np') + 1] = str(self.parallel_slots)
            command += ['--cont-batching']
        metadata = launch_metadata(identity, executable, model_path, command, env,
                                   projector=projector, sidecar=sidecar)
        if self.parallel_slots > 1:
            metadata.update(parallel_slots=self.parallel_slots, context_per_request=context,
                            context_total=context * self.parallel_slots)
        if qwen4:
            from .native_runtime_diagnostics import file_identity
            metadata.update(runtime_engine=engine, mtp=file_identity(mtp),
                            ple_device='cpu', ple_mode='ram', ple_placement='upstream_CPU_input_tensor',
                            mtp_enabled=mtp_enabled, mtp_depth=mtp_depth if mtp_enabled else None)
            if engine == 'strata':
                from .strata_runtime import (VERSION, ENGINE_VERSION, SOURCE_COMMIT, derived_directory, CONVERSATION_CACHE_MIB,
                                            prompt_cache_every, PROMPT_CACHE_EVERY_ENV)
                metadata.update(runtime_version=VERSION, engine_version=ENGINE_VERSION,
                    source_commit=SOURCE_COMMIT, derived_receipt=str(derived_directory(name) / 'derived-receipt.json'),
                    schema_method='prompt_and_host_validation', vision_device=vision_gpu_device,
                    vision_min_tokens=vision_min, vision_max_tokens=vision_max,
                    conversation_cache_mib=CONVERSATION_CACHE_MIB if self.prompt_cache else 0,
                    kv_cache='int8', lookup_spec=mtp_depth + 1 if mtp_enabled else 2,
                    strata_prefill=strata_prefill, prompt_cache_enabled=self.prompt_cache,
                    prompt_cache_every_tokens=prompt_cache_every(env) if self.prompt_cache else 0,
                    prompt_cache_every_source=('prompt_cache_off' if not self.prompt_cache
                                               else 'startup_environment' if PROMPT_CACHE_EVERY_ENV in env
                                               else 'pandora_default'),
                    ple_placement='Strata_explicit_RAM_PLE', mtp_enabled=mtp_enabled)
                config = json.loads((Path(self.runtime_directory.name) / 'strata-config.json').read_text(encoding='utf8'))
                metadata['strata_gpu_plan'] = config.get('pandora_gpu_plan', {})
                metadata['strata_coordinated_eligible'] = config.get('coordinated_prefetch', {}).get('eligible', False)
                if parallel:
                    from .strata_runtime import PARALLEL_VERSION, PARALLEL_ENGINE_VERSION, PARALLEL_SPEC
                    metadata.update(runtime=file_identity(Path(config['exe'])), server_version=VERSION,
                                    runtime_version=PARALLEL_VERSION, engine_version=PARALLEL_ENGINE_VERSION,
                                    strata_dflash2=True, lookup_spec=PARALLEL_SPEC,
                                    draft_pack=file_identity(Path(config['dflash2']['pack'])))
                    if lanes:
                        from .strata_runtime import SHARED_LANES_SPEC, SHARED_LANES_COMMIT
                        metadata.update(strata_shared_lanes=True, strata_lane_budget=identity[17],
                                        strata_lane_version=identity[19] if len(identity) > 19 else 1,
                                        lane_source_commit=SHARED_LANES_COMMIT, lookup_spec=SHARED_LANES_SPEC)
            elif engine == 'llama_cpp_qwen4':
                metadata.update(vision_device=vision_gpu_device, kv_cache='q8_0')
        elif strata36:
            from .strata_runtime import VERSION, ENGINE_VERSION, SOURCE_COMMIT
            from .strata_qwen36 import VISION_MIN_TOKENS, VISION_MAX_TOKENS
            metadata.update(runtime_engine='strata', model_family='qwen35moe', runtime_version=VERSION,
                engine_version=ENGINE_VERSION, source_commit=SOURCE_COMMIT, kv_cache='fp16',
                mtp_enabled=False, vision_device=vision_gpu_device,
                vision_min_tokens=VISION_MIN_TOKENS, vision_max_tokens=VISION_MAX_TOKENS,
                schema_method='prompt_and_host_validation', prompt_cache_enabled=self.prompt_cache)
            if not self.prompt_cache:
                metadata.update(conversation_cache_mib=0, prompt_cache_every_tokens=0,
                                prompt_cache_every_source='prompt_cache_off')
        elif dory:
            metadata.update(runtime_engine=dory_runtime.NATIVE_BACKEND if dory_cuda else
                            dory_runtime.BACKEND if dory_strata else engine, model_family='dory2',
                            dory_loops=identity[10], kv_cache=dory_runtime.kv_type(context, native=dory_cuda),
                            mtp_enabled=False, schema_method='prompt_and_host_validation' if dory_strata else 'grammar')
            if dory_cuda:
                adaptive_draft = len(identity) > 14 and identity[13] is True
                plain_q4 = len(identity) > 21 and identity[21] is True
                q4_lanes = len(identity) > 20 and identity[18] is True
                metadata.update(dory_self_draft=identity[11], dory_draft_tokens=identity[12],
                                dory_lookup_draft=len(identity) > 17 and identity[17] is True,
                                dory_q4_lanes=q4_lanes, dory_plain_q4=plain_q4,
                                dory_lane_count=identity[19] if len(identity) > 20 else 0,
                                dory_lookahead=identity[20] if len(identity) > 20 else 0,
                                weight_format='q4_k_m' if is_dory_q4_model(name) else
                                              'q4_0-derived' if q4_lanes or plain_q4 else 'q8_0',
                                dory_mode=_dory_mode(q4=plain_q4, lanes=q4_lanes, self_draft=identity[11],
                                    lookup=len(identity) > 17 and identity[17] is True),
                                dory_adaptive_draft=adaptive_draft,
                                dory_draft_window_max=identity[14] if adaptive_draft else 0,
                                dory_parallel_draft=len(identity) > 16 and identity[15] is True,
                                dory_parallel_window=identity[16] if len(identity) > 16 else 0)
            else:
                metadata.update(source_commit=dory_runtime.COMMIT)
            if dory_strata:
                metadata.update(prompt_cache_enabled=self.prompt_cache,
                                conversation_cache_mib=256 if self.prompt_cache else 0)
        self.log = tempfile.TemporaryFile()
        self.process = subprocess.Popen(command, cwd=launch.cwd if qwen4 or strata36 or dory_strata else executable.parent, env=env, stdin=subprocess.DEVNULL,
                                        stdout=self.log, stderr=subprocess.STDOUT,
                                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                                        start_new_session=os.name != 'nt')
        self._worker_diagnostic = {'process': self.process, 'metadata': metadata,
                                   'intentional_stop': False, 'cancel': None}
        self.job = OwnedProcessJob(self.process)
        self.identity = worker_identity
        threading.Thread(target=self._watch_worker, args=(self.process,),
                         name='PandoraNativeWorkerExit', daemon=True).start()

    @contextmanager
    def connect(self, model, options, gpu, threads, cancel, *, gpu_device='auto',
                threads_batch=None, gpu_reserve_mib=2048, runtime_engine='auto', mtp_enabled=False,
                mtp_depth=QWEN4_MTP_DEPTH_DEFAULT, strata_prefill=STRATA_PREFILL_DEFAULT, strata_dflash2=False,
                strata_shared_lanes=False, strata_lane_budget=STRATA_LANE_BUDGET_DEFAULT, strata_lane_version=1, strata_coordinated=False,
                vision_gpu_device='cpu', prompt_cache=False, status_callback=None,
                vision_min_tokens=STRATA_VISION_TOKEN_DEFAULT, vision_max_tokens=STRATA_VISION_TOKEN_DEFAULT,
                helper_gpu_device='cpu', helper_cache_mib=3072, llama_tuning=None, dory_loops=DORY_LOOPS_DEFAULT,
                dory_self_draft=False, dory_draft_tokens=DORY_DRAFT_TOKENS_DEFAULT,
                dory_adaptive_draft=False, dory_draft_window_max=DORY_DRAFT_WINDOW_MAX_DEFAULT,
                dory_parallel_draft=False, dory_parallel_window=DORY_PARALLEL_WINDOW_DEFAULT,
                dory_lookup_draft=False, dory_q4_lanes=False, dory_plain_q4=False,
                dory_lane_count=DORY_LANES_DEFAULT, dory_lookahead=DORY_LOOKAHEAD_DEFAULT,
                native_vision_enabled=True):
        if type(native_vision_enabled) is not bool:
            raise ValueError('Native vision enablement must be boolean.')
        self._validate_parallel_engine(model, runtime_engine, mtp_enabled=mtp_enabled)
        if not native_vision_enabled:
            vision_gpu_device = 'cpu'  # No reader/device lease is needed for a text-only worker.
        def notice(text):
            if callable(status_callback):
                try:
                    status_callback(text)
                except Exception:
                    pass  # Presentation must never change model lifecycle.
        if sys.platform == 'darwin':
            if runtime_engine in {'strata', 'strata_dory', 'rustingstrata'} or model == AMPERE_MODEL_ID:
                raise LocalServiceError('This engine is available only in the Windows/CUDA build. Select native llama.cpp on macOS.',
                                        failure_kind='configuration')
            if gpu and gpu_device != 'auto':
                raise LocalServiceError('For Metal acceleration choose the automatic reasoning device; use CPU to disable offload.',
                                        failure_kind='configuration')
        if runtime_engine == 'strata' and model not in STRATA_MODELS:
            raise LocalServiceError('Strata does not support this registered model architecture. Select its native runtime.',
                                    failure_kind='configuration')
        if model == QWEN4_IQ4_XS_ID and runtime_engine not in ('auto', 'strata', 'llama_cpp_qwen4'):
            raise LocalServiceError('IQ4_XS needs Strata or native llama.cpp.', failure_kind='configuration')
        dory = model in DORY2_MODEL_IDS
        dory_cuda = runtime_engine == 'strata_dory'
        if dory_cuda and (not dory or not gpu or gpu_device == 'cpu'):
            raise LocalServiceError('Dory CUDA requires Dory 2.0 and a reasoning GPU.', failure_kind='configuration')
        if validate_dory_self_draft(dory_self_draft) and not dory_cuda:
            raise LocalServiceError('Self-draft requires Dory CUDA.', failure_kind='configuration')
        dory_q4_lanes = validate_dory_q4_lanes(dory_q4_lanes)
        dory_plain_q4 = validate_dory_plain_q4(dory_plain_q4)
        if dory_cuda and is_dory_q4_model(model):
            dory_plain_q4 = not dory_q4_lanes
        dory_lane_count = validate_dory_lane_count(dory_lane_count)
        dory_lookahead = validate_dory_lookahead(dory_lookahead)
        if dory_q4_lanes and not dory_cuda:
            raise LocalServiceError('Shared Q4 lanes require Dory CUDA.', failure_kind='configuration')
        if dory_plain_q4 and not dory_cuda:
            raise LocalServiceError('Plain Q4 requires Dory CUDA.', failure_kind='configuration')
        dory_lookup_draft = validate_dory_lookup_draft(dory_lookup_draft)
        if dory_lookup_draft and not dory_cuda:
            raise LocalServiceError('Lookup Drafting requires Dory CUDA.', failure_kind='configuration')
        dory_adaptive_draft = validate_dory_adaptive_draft(dory_adaptive_draft)
        window_max = validate_dory_draft_window_max(dory_draft_window_max)
        dory_parallel_draft = validate_dory_parallel_draft(dory_parallel_draft)
        parallel_window = validate_dory_parallel_window(dory_parallel_window)
        validate_dory_draft_modes(dory_adaptive_draft, dory_parallel_draft,
                                 lookup=dory_lookup_draft, self_draft=dory_self_draft,
                                 q4_lanes=dory_q4_lanes, plain_q4=dory_plain_q4)
        if dory_parallel_draft and not dory_cuda:
            raise LocalServiceError("Parallel drafting requires Dory CUDA.", failure_kind="configuration")
        if dory_adaptive_draft and not dory_cuda:
            raise LocalServiceError('Adaptive Draft Window requires Dory CUDA.', failure_kind='configuration')
        dory_self_draft = dory_self_draft and dory_loops != 1
        dory_adaptive_draft = dory_adaptive_draft and dory_self_draft
        dory_parallel_draft = dory_parallel_draft and dory_self_draft
        draft_tokens = validate_dory_draft_tokens(dory_draft_tokens) if dory_self_draft or dory_lookup_draft else 0
        if dory:
            if (runtime_engine not in ('auto', 'strata', 'strata_dory') or mtp_enabled
                    or (validate_dory_loops(dory_loops) == 'auto' and runtime_engine == 'auto')):
                raise LocalServiceError('Dory needs a resolved loop count and a supported engine without MTP.',
                                        failure_kind='configuration')
            vision_gpu_device = 'cpu'
        if model == QWEN36_MODEL_ID and (runtime_engine not in ('auto', 'strata') or mtp_enabled):
            raise LocalServiceError('Qwen3.6 uses its native runtime or Strata without an MTP sidecar.',
                                    failure_kind='configuration')
        threads_batch, gpu_reserve_mib = _runtime_controls(threads, threads_batch, gpu_reserve_mib)
        loading_resources = ExitStack()
        helper = None
        shared_vision = False
        # Acquire resource gates BEFORE the inference lease: a renderer holding
        # a gate may be waiting for the preceding generation to finish.
        from .alternative_runtime import DEFAULT_QWEN4_ENGINE
        effective_engine = DEFAULT_QWEN4_ENGINE if runtime_engine == 'auto' else runtime_engine
        qwen4_strata = model in QWEN4_MODEL_IDS and effective_engine == 'strata'
        coordinated_requested = validate_strata_coordinated(strata_coordinated)
        coordinated_effective = False
        coordinated_ordinary = not strata_shared_lanes
        if validate_strata_shared_lanes(strata_shared_lanes):
            validate_strata_lane_budget(strata_lane_budget)
            validate_strata_lane_version(strata_lane_version)
            if not strata_dflash2:
                raise LocalServiceError('Shared Lanes requires DFlash2.', failure_kind='configuration')
        if validate_strata_qwen4_dflash2(strata_dflash2) and (
                not qwen4_strata or model != QWEN4_IQ4_XS_ID or not gpu or mtp_enabled or helper_gpu_device != 'cpu'):
            raise LocalServiceError('Qwen acceleration requires Strata, Qwen4 IQ4_XS and one reasoning GPU without MTP.',
                                    failure_kind='configuration')
        qwen4_native = model in QWEN4_MODEL_IDS and effective_engine == 'llama_cpp_qwen4'
        native_vision = None
        if qwen4_native:
            tuning = effective_llama_tuning({} if llama_tuning is None else llama_tuning, gpu=gpu)
            gpu_reserve_mib = max(gpu_reserve_mib, tuning['agent_llama_reserve_mib'])
        if qwen4_strata:
            validate_strata_vision_tokens(vision_min_tokens, vision_max_tokens)
            validate_strata_prefill(strata_prefill)
        if model in QWEN4_MODEL_IDS and mtp_enabled:
            validate_qwen4_mtp_depth(mtp_depth)
        if qwen4_native and gpu and sys.platform == 'win32' and vision_gpu_device != 'cpu':
            from .gpu_resource_leases import vision_loading_lease
            native_vision = resolve_gpu(vision_gpu_device, role='speech')['uuid']
            loading_resources.enter_context(vision_loading_lease(native_vision, cancel))
        if gpu and qwen4_strata:
            from .strata_gpu_plan import resolve_helper
            primary = resolve_gpu(gpu_device, role='reasoning')['uuid']
            helper = resolve_helper(helper_gpu_device, primary)
            vision = resolve_gpu(vision_gpu_device, role='speech') if vision_gpu_device != 'cpu' else None
            shared_vision = bool(vision and vision['uuid'] == primary)
            if helper or shared_vision:
                from .gpu_resource_leases import vision_loading_lease
                try:
                    for device in sorted({d for d in (primary, helper, vision['uuid'] if vision else None) if d}):
                        loading_resources.enter_context(vision_loading_lease(device, cancel))
                except BaseException:
                    loading_resources.close()
                    raise
        lease_started = time.perf_counter()
        notice('Waiting for the local inference slot')
        request_lease = _CachedRequestLease(self, cancel)
        if not request_lease.acquire():
            loading_resources.close()
            yield None
            return
        try:
            lease_seconds = time.perf_counter() - lease_started
            if cancel.is_set():
                yield None
                return
            path = cached_models().get(model)
            if path is None:
                raise LocalServiceError("Select a downloaded model in llama.cpp · cached models.")
            context, native = capped_context(options['context_size'], path)
            options = dict(options, context_size=context)
            identity = (model, context, gpu, threads)
            if gpu and sys.platform == 'darwin':
                identity += ('auto',)
            elif gpu:
                selected = resolve_gpu(gpu_device, role='reasoning')
                if selected is None:
                    raise LocalServiceError('GPU reasoning requires a GPU selection, not CPU.')
                identity += (selected['uuid'],)
            # Keep legacy identities for callers using the original controls.
            # Any actual launch-control change must retire the resident worker.
            if threads_batch != threads or (gpu and gpu_reserve_mib != 2048):
                if not gpu:
                    identity += ('cpu',)
                identity += (threads_batch, gpu_reserve_mib if gpu else 2048)
            if model in QWEN4_MODEL_IDS:
                from .alternative_runtime import DEFAULT_QWEN4_ENGINE
                identity = (model, context, gpu, threads,
                            identity[4] if gpu else 'cpu', threads_batch, gpu_reserve_mib,
                            DEFAULT_QWEN4_ENGINE if runtime_engine == 'auto' else runtime_engine, bool(mtp_enabled))
            elif model == QWEN36_MODEL_ID and runtime_engine == 'strata':
                identity = (model, context, gpu, threads, identity[4] if gpu else 'cpu',
                            threads_batch, gpu_reserve_mib, 'strata', False)
            elif dory:
                identity = (model, context, gpu, threads, identity[4] if gpu else 'cpu', threads_batch,
                            gpu_reserve_mib, runtime_engine if runtime_engine != 'auto' else 'llama_cpp_dory2',
                            False, 'cpu', dory_loops)
                if dory_cuda:
                    identity += (dory_self_draft, draft_tokens)
                    if dory_parallel_draft:
                        identity += (False, 0, True, parallel_window)
                    elif dory_adaptive_draft:
                        identity += (True, window_max)
                    else:
                        if dory_lookup_draft or dory_q4_lanes:
                            identity += (False, 0, False, 0, dory_lookup_draft)
                        if dory_q4_lanes:
                            identity += (True, dory_lane_count, dory_lookahead)
                    if dory_plain_q4:
                        # Q4 precision is independent of lookup drafting.
                        # Keep all existing fields at their original positions;
                        # inactive lane controls never invalidate its prompt cache.
                        inactive = (False, 0, False, 0, False, False, 0, 0)
                        identity += inactive[len(identity)-13:] + (True,)
            is_strata = model in STRATA_MODELS and len(identity) > 7 and identity[7] in ('strata', 'strata_dory')
            # Only Strata launches read this; other runtimes keep their own cache policy.
            prompt_cache = bool(prompt_cache) and is_strata
            if qwen4_strata:
                # The encoder owns a cache keyed by image. Changing its scale
                # must retire that worker even if GPU placement is unchanged.
                vision = resolve_gpu(vision_gpu_device, role='speech') if vision_gpu_device != 'cpu' else None
                identity += (vision['uuid'] if vision else 'cpu', helper or 'cpu',
                             helper_cache_mib if helper else 3072, vision_min_tokens, vision_max_tokens, strata_prefill)
                if strata_dflash2:
                    identity += ('dflash2',)
                    if strata_shared_lanes:
                        from .strata_runtime import shared_lanes_files, shared_lanes_supported
                        try:
                            if not shared_lanes_supported(selected):
                                raise CacheMissing('Shared Lanes requires Windows CUDA sm86.')
                            _, digest = shared_lanes_files(version=strata_lane_version) if strata_lane_version != 1 else shared_lanes_files()
                        except CacheMissing as exc:
                            notice(f'{exc} Using standard DFlash2.')
                            strata_shared_lanes = False
                        except ValueError as exc:
                            raise LocalServiceError(str(exc), failure_kind='configuration') from exc
                        else:
                            identity += ('shared_lanes', strata_lane_budget, digest, strata_lane_version)
                    if coordinated_requested and coordinated_ordinary:
                        from .strata_runtime import coordinated_files
                        try:
                            _, digest = coordinated_files(selected)
                        except CacheMissing as exc:
                            notice(f'{exc} Coordinated prefetch inactive; using ordinary DFlash2.')
                        except (ValueError, OSError) as exc:
                            raise LocalServiceError(str(exc), failure_kind='configuration') from exc
                        else:
                            coordinated_effective = True
                            identity += ('coordinated_prefetch', digest)
                elif mtp_enabled:
                    identity += (mtp_depth,)
            elif qwen4_native:
                # Reserve is already in identity[6]. Include only effective
                # overrides so editing a disabled field never reloads the model.
                overrides = tuple((key, value) for key, value in tuning.items()
                                  if key != 'agent_llama_reserve_mib' and value != LLAMA_QWEN4_DEFAULTS[key])
                if native_vision or overrides:
                    identity += (mtp_depth if mtp_enabled else None, native_vision or 'cpu')
                    if overrides:
                        identity += (overrides,)
                elif mtp_enabled:
                    identity += (mtp_depth,)
            elif is_strata and vision_gpu_device != 'cpu':
                vision = resolve_gpu(vision_gpu_device, role='speech') if vision_gpu_device != 'cpu' else None
                identity += (vision['uuid'] if vision else 'cpu',)
            if not native_vision_enabled:
                identity += ('text_only',)
            if not request_lease.admit(identity, prompt_cache):
                yield None
                return
            if self.parallel_slots > 1:
                lease_seconds = time.perf_counter() - lease_started
            if is_strata and vision_gpu_device != 'cpu':
                vision = resolve_gpu(vision_gpu_device, role='speech')
                if (self.identity != identity or self.prompt_cache != prompt_cache
                        or self.process is None or self.process.poll() is not None):
                    notice('Reserving the selected GPU for image understanding')
                    from .gpu_resource_leases import vision_loading_lease
                    # This gate must precede self.lock: image handoff callbacks snapshot that lock.
                    loading_resources.enter_context(vision_loading_lease(vision['uuid'], cancel))
            with self.lock:
                fresh = (self.identity != identity or self.prompt_cache != prompt_cache
                         or self.process is None or self.process.poll() is not None)
                load_started = time.perf_counter()
                if fresh:
                    notice(f'Loading Dory 2.0 · {dory_loops} loops' if dory else
                           ('Loading cached model and vision encoder · ' if native_vision_enabled
                            else 'Loading cached text model · ') + model)
                    self._reset_worker()
                    try:
                        self.prompt_cache = prompt_cache
                        self._start(identity, path)
                    except BaseException:
                        self._reset_worker()
                        raise
                process = self.process
                if not fresh:
                    notice('Using the resident model · ' + model)
                if self._worker_diagnostic is not None and self.parallel_slots == 1:
                    self._worker_diagnostic['cancel'] = cancel
                from .qwen_reasoned_tools import QwenReasonedToolClient, QWEN_MODELS
                from .qwen4_tools import Qwen4ToolClient
                from .strata_tools import StrataToolClient
                client_type = (_HarmonyClient if model == 'gpt-oss-20b-mxfp4' else
                               StrataToolClient if is_strata else
                               Qwen4ToolClient if model in QWEN4_MODEL_IDS else
                               QwenReasonedToolClient if model in QWEN_MODELS or dory else LlamaCppClient)
                if model not in QWEN_MODELS and not dory:
                    options.pop('reasoning_budget_tokens', None)
                    for key in ('route_reasoning_budget_tokens', 'lookup_reasoning_budget_tokens', 'routine_reasoning_effort'):
                        options.pop(key, None)
                if client_type not in (StrataToolClient, Qwen4ToolClient):
                    # Only the Qwen4-native clients read reasoning levels.
                    options.pop('reasoning_effort', None)
                client_options = dict(options, supports_images=native_vision_enabled and (model in VISION_PROJECTORS or
                                      bool(model.startswith('local-gguf-') and cached_projector(model))))
                client = client_type(self.endpoint, api_key=self.secret, **client_options)
            if fresh:
                notice(('Loading Qwen acceleration · ' if strata_dflash2 else
                        'Waiting for model initialization · ' if dory else
                        'Waiting for model and vision initialization · ') + model)
                deadline = time.monotonic() + MODEL_TIMEOUT
                try:
                    while not cancel.is_set() and not self._close_when_idle:
                        with self.lock:
                            if process.poll() is not None or self.process is not process:
                                engine_name = 'Strata' if is_strata else 'Cached llama.cpp'
                                facts = diagnostic_tail(self.log).get('stderr_tail', [])
                                detail = ' ' + '; '.join(facts[-3:]) if facts else ''
                                error = LocalServiceError(f"{engine_name} exited during load ({process.returncode})." + detail)
                                self._record_failure('startup_failure', process, error=error)
                                raise error
                        try:
                            health = client._json('/health')
                            loaded = health.get('loaded') is True if is_strata else True
                            if is_strata and loaded:
                                if dory:
                                    from .dory_runtime import validate_health
                                elif model == QWEN36_MODEL_ID:
                                    from .strata_qwen36 import validate_health
                                else:
                                    from .strata_runtime import validate_health
                                validate_health(health, context=context, alias=model,
                                                **({'loops': dory_loops, 'prompt_cache': prompt_cache,
                                                    'native': dory_cuda, 'self_draft': dory_self_draft,
                                                    'lookup_draft': dory_lookup_draft,
                                                    'q4_lanes': dory_q4_lanes, 'lanes': dory_lane_count,
                                                    'plain_q4': dory_plain_q4,
                                                    'lookahead': dory_lookahead,
                                                    'draft_tokens': draft_tokens,
                                                    'adaptive_draft': dory_adaptive_draft,
                                                    'draft_window_max': window_max,
                                                    'parallel_draft': dory_parallel_draft,
                                                    'parallel_window': parallel_window} if dory else
                                                   {'native_vision_enabled': native_vision_enabled}))
                            if health.get('status') in {'ok', 'ready'} and loaded and model in client.models():
                                if dory_q4_lanes:
                                    effective = health.get('effective_lookahead', dory_lookahead)
                                    fitted = f' (GPU fit from {dory_lookahead})' if effective != dory_lookahead else ''
                                    drafting = f' · LookupDraft {draft_tokens}' if dory_lookup_draft else ''
                                    notice(f'Shared Q4 · {dory_lane_count} lanes · up to {effective} tokens{fitted}{drafting}')
                                elif dory_plain_q4:
                                    notice(f'Q4 · LookupDraft · {draft_tokens} draft tokens' if dory_lookup_draft else
                                           'Plain Q4 · no drafting')
                                break
                        except LocalServiceError:
                            pass
                        if time.monotonic() >= deadline:
                            raise LocalServiceError("Cached llama.cpp did not finish loading within 48 hours.")
                        cancel.wait(.2)
                    if self.parallel_slots > 1 and not cancel.is_set() and not self._close_when_idle:
                        self._validate_parallel_ready(client, context)
                    if strata_dflash2 and not cancel.is_set():
                        from .strata_runtime import validate_parallel_start
                        try:
                            validate_parallel_start(client._json('/metrics'),
                                                    Path(self.runtime_directory.name) / 'engine.log',
                                                    budget=strata_lane_budget if strata_shared_lanes else None,
                                                    version=strata_lane_version)
                        except (ValueError, OSError) as exc:
                            raise LocalServiceError(str(exc), failure_kind='configuration') from exc
                        notice(f'Qwen4 · Shared Lanes active · V{strata_lane_version} · {strata_lane_budget} candidates'
                               if strata_shared_lanes else 'Qwen acceleration · coordinated prefetch eligible'
                               if coordinated_effective else 'Qwen acceleration · active')
                    with self.lock:
                        if not cancel.is_set() and self.process is process and self._worker_diagnostic is not None:
                            metadata = self._worker_diagnostic['metadata']
                            metadata['ready_at'] = time.time()
                            allocation = diagnostic_tail(self.log, include_allocations=True).get('allocation')
                            if allocation:
                                metadata['allocation'] = allocation
                            # Startup facts must survive later request logging
                            # pushing the applied setting out of the stderr tail.
                            observed = diagnostic_tail(self.log, from_start=True)
                            if 'actual_cuda_stack_limit_bytes' not in observed:
                                observed = diagnostic_tail(self.log)
                            if 'actual_cuda_stack_limit_bytes' in observed:
                                metadata['actual_cuda_stack_limit_bytes'] = observed['actual_cuda_stack_limit_bytes']
                                metadata['actual_cuda_stack_limit_source'] = 'native_startup_log'
                        if self.keyfile:
                            self.keyfile.unlink(missing_ok=True)
                            self.keyfile = None
                        if cancel.is_set() or self._close_when_idle:
                            self._reset_worker(cancelled=cancel.is_set())
                    if is_strata and not dory and vision_gpu_device != 'cpu' and not cancel.is_set():
                        # Shared placement is mandatory. A separate reader can
                        # fall back to CPU, or lack this endpoint on older builds.
                        try:
                            reader = client._json('/v1/pandora/vision/status')
                        except (LocalServiceError, OSError, ValueError):
                            if shared_vision:
                                raise
                            reader = None
                        actual = reader.get('actual_device') if isinstance(reader, dict) else None
                        if shared_vision and actual != identity[4]:
                            raise LocalServiceError('Strata vision did not load on the selected reasoning GPU. '
                                'Free VRAM or choose a separate vision device in Agent Config.', failure_kind='configuration')
                        with self.lock:
                            state = self._worker_diagnostic
                            if state is not None and state['process'] is process and actual in ('cpu', identity[9]):
                                state['metadata']['vision_device_actual'] = actual
                except BaseException as error:
                    with self.lock:
                        if isinstance(error, Exception) and not cancel.is_set():
                            self._record_failure('startup_failure', process, error=error)
                        # Existing validation tools may save this field; keep it
                        # safe for persistence too, never raw server request data.
                        self.last_startup_log = '\n'.join(diagnostic_tail(self.log)['stderr_tail']).encode('utf8')
                        self._reset_worker(cancelled=cancel.is_set())
                    raise
            if fresh and native_vision and not cancel.is_set():
                # Native vision lives inside llama-server, unlike Strata's separate reader.
                from .gpu_resource_leases import register
                register(self, native_vision, lambda event: self._park_worker(process, event))
            if fresh and is_strata and not dory and len(identity) > 9 and not cancel.is_set():
                from .gpu_resource_leases import register
                if helper or shared_vision:
                    for device in {d for d in (identity[4], helper, identity[9]) if d and d != 'cpu'}:
                        register(self, device, lambda event: self._park_worker(process, event))
                elif identity[9] != 'cpu':
                    register(self, identity[9], lambda event: self._park_vision(process, event))
            loading_resources.close()
            client.generation_metrics_enabled = True
            client.generation_runtime_metrics = {
                'runtime': identity[7] if model in QWEN4_MODEL_IDS or is_strata else 'llamampere' if model == AMPERE_MODEL_ID else 'llama.cpp',
                'agent_worker_pid': getattr(process, 'pid', None),
                'agent_worker_reused': not fresh,
                'agent_worker_load_seconds': time.perf_counter() - load_started if fresh else 0.,
                'agent_server_lease_wait_seconds': lease_seconds,
                'agent_decode_threads': threads, 'agent_batch_threads': threads_batch,
            }
            if self.parallel_slots > 1:
                client.generation_runtime_metrics.update(agent_parallel_slots=self.parallel_slots,
                                                        agent_context_per_request=context)
            if qwen4_strata:
                client.generation_runtime_metrics['agent_strata_prefill'] = strata_prefill
                client.generation_runtime_metrics['agent_strata_coordinated_requested'] = coordinated_requested
                client.generation_runtime_metrics['agent_strata_coordinated_effective'] = False
                if coordinated_effective and self.runtime_directory is not None:
                    client._coordinated_log_path = Path(self.runtime_directory.name) / 'engine.log'
                if strata_dflash2:
                    client.generation_runtime_metrics['agent_strata_qwen4_dflash2'] = True
                    client.generation_runtime_metrics['agent_strata_shared_lanes'] = strata_shared_lanes
                    if strata_shared_lanes:
                        client.generation_runtime_metrics['agent_strata_lane_budget'] = strata_lane_budget
                        client.generation_runtime_metrics['agent_strata_lane_version'] = strata_lane_version
            if model in QWEN4_MODEL_IDS and mtp_enabled:
                client.generation_runtime_metrics['agent_qwen4_mtp_depth'] = mtp_depth
            if qwen4_native:
                client.generation_runtime_metrics['agent_vision_device_requested'] = native_vision or 'cpu'
                if tuning['agent_llama_moe_cache_mib']:
                    state = self._worker_diagnostic
                    if state is not None and state['process'] is process:
                        actual = state['metadata'].get('allocation', {}).get('moe_cache_mib')
                        if actual is not None:
                            client.generation_runtime_metrics['agent_llama_moe_cache_allocated_mib'] = actual
                            if fresh:
                                notice(f'llama.cpp · MoE expert cache {actual:,.0f} MiB' if actual else
                                       'llama.cpp · No eligible expert layers for GPU caching')
            if dory:
                from .dory_runtime import BACKEND, NATIVE_BACKEND
                client.dory_loops = dory_loops
                client.dory_prompt_cache = prompt_cache
                client.dory_self_draft = dory_self_draft
                client.dory_lookup_draft = dory_lookup_draft
                client.dory_q4_lanes = dory_q4_lanes
                client.dory_plain_q4 = dory_plain_q4
                client.dory_lane_count = dory_lane_count
                client.dory_lookahead = dory_lookahead
                client.generation_runtime_metrics.update(runtime=NATIVE_BACKEND if dory_cuda else
                                                         BACKEND if is_strata else identity[7])
                if dory_cuda:
                    client.generation_runtime_metrics.update(
                        agent_weight_format='q4_k_m' if is_dory_q4_model(model) else
                                            'q4_0-derived' if dory_q4_lanes or dory_plain_q4 else 'q8_0',
                        agent_dory_mode=_dory_mode(q4=dory_plain_q4, lanes=dory_q4_lanes,
                                                  self_draft=dory_self_draft, lookup=dory_lookup_draft))
                if dory_loops != 'auto':
                    client.generation_runtime_metrics['agent_dory_loops'] = dory_loops
            elif is_strata:
                client.generation_runtime_metrics['agent_vision_device_requested'] = identity[9] if len(identity) > 9 else 'cpu'
                client.generation_runtime_metrics['agent_expert_helper_device'] = helper
                # Use this worker's launch receipt: environment/defaults may
                # have changed since it started. Do not mistake policy for hits.
                state = self._worker_diagnostic
                if state is not None and state['process'] is process:
                    client.generation_runtime_metrics['agent_vision_device_actual'] = state['metadata'].get('vision_device_actual')
                    for key in ('vision_min_tokens', 'vision_max_tokens'):
                        if key in state['metadata']:
                            client.generation_runtime_metrics['agent_' + key] = state['metadata'][key]
                    client.generation_runtime_metrics['agent_strata_gpu_plan'] = state['metadata'].get('strata_gpu_plan')
                    from .generation_metrics import cache_runtime_metrics
                    client.generation_runtime_metrics.update(cache_runtime_metrics(state['metadata']))
            if self.parallel_slots == 1:
                self._resident_text = None
            else:
                request_lease.release_startup()
            try:
                yield None if cancel.is_set() or self.process is not process else client
                # A different prompt can evict a useful KV prefix. Yield to an
                # established cache and skip cancelled, failed or cold workers.
                # Retain constructor arguments only, never messages or callbacks.
                metrics = getattr(client, 'last_metrics', None) or {}
                if (self.parallel_slots == 1 and not cancel.is_set() and isinstance(metrics, dict)
                        and metrics.get('agent_output_tokens') and self.process is process
                        and self._can_spare_prefix(metrics)):
                    controls = {name: getattr(client, name) for name in (
                        'dory_loops', 'dory_prompt_cache', 'dory_self_draft', 'dory_lookup_draft',
                        'dory_q4_lanes', 'dory_plain_q4', 'dory_lane_count', 'dory_lookahead'
                    )} if dory else {}
                    self._resident_text = (object(), process, client_type, client_options, controls)
            except LocalServiceError as error:
                if not cancel.is_set():
                    with self.lock:
                        self._record_failure('generation_failure', process, error=error, client=client)
                raise
            finally:
                with self.lock:
                    state = self._worker_diagnostic
                    if state is not None and state['process'] is process:
                        if self.process is process and process.poll() is not None:
                            self._record_failure('unexpected_exit', process, client=client)
                        # Cancellation belongs to this connection. An unrelated
                        # later idle exit must still be captured; close() marks
                        # intentional shutdowns before terminating the worker.
                        if self.parallel_slots == 1:
                            state['cancel'] = None
        finally:
            loading_resources.close()
            request_lease.finish()


class CachedLlamaClient(LlamaCppClient):
    """Inherit the same tool and reply grammar paths as an external server."""
    def __init__(self, server, *, gpu, threads, model_id=None, gpu_device='auto',
                 threads_batch=None, gpu_reserve_mib=2048, reasoning_budget_tokens=1024,
                 runtime_engine='auto', mtp_enabled=False, vision_gpu_device='cpu', prompt_cache=False,
                 mtp_depth=QWEN4_MTP_DEPTH_DEFAULT, strata_prefill=STRATA_PREFILL_DEFAULT, strata_dflash2=False,
                 strata_shared_lanes=False, strata_lane_budget=STRATA_LANE_BUDGET_DEFAULT, strata_lane_version=1, strata_coordinated=False,
                 vision_min_tokens=STRATA_VISION_TOKEN_DEFAULT, vision_max_tokens=STRATA_VISION_TOKEN_DEFAULT,
                 reasoning_effort='xhigh', helper_gpu_device='cpu', helper_cache_mib=3072, llama_tuning=None,
                 route_reasoning_budget_tokens=65536, lookup_reasoning_budget_tokens=16384,
                 routine_reasoning_effort='low', dory_loops=DORY_LOOPS_DEFAULT, dory_self_draft=False,
                 dory_draft_tokens=DORY_DRAFT_TOKENS_DEFAULT, dory_adaptive_draft=False,
                 dory_draft_window_max=DORY_DRAFT_WINDOW_MAX_DEFAULT,
                 dory_parallel_draft=False, dory_parallel_window=DORY_PARALLEL_WINDOW_DEFAULT,
                 dory_lookup_draft=False, dory_q4_lanes=False, dory_plain_q4=False,
                 dory_lane_count=DORY_LANES_DEFAULT, dory_lookahead=DORY_LOOKAHEAD_DEFAULT, **options):
        from .qwen_reasoned_tools import validate_reasoning_budget
        self.reasoning_budget_tokens = validate_reasoning_budget(reasoning_budget_tokens)
        self.route_reasoning_budget_tokens = validate_reasoning_budget(route_reasoning_budget_tokens)
        self.lookup_reasoning_budget_tokens = validate_reasoning_budget(lookup_reasoning_budget_tokens)
        if routine_reasoning_effort not in ('off', 'inherit', 'low', 'high', 'xhigh'):
            raise ValueError('Routine reasoning must be off, inherit, low, high or xhigh.')
        self.routine_reasoning_effort = routine_reasoning_effort
        self.threads_batch, self.gpu_reserve_mib = _runtime_controls(threads, threads_batch, gpu_reserve_mib)
        super().__init__(**dict(options, supports_images=(model_id in VISION_PROJECTORS or
            bool(model_id and model_id.startswith('local-gguf-') and cached_projector(model_id)))))
        self.requested_context_size = self.sampling['context_size']
        try:
            path = cached_models().get(model_id) if model_id else None
        except LocalServiceError:
            path = None  # Availability is reported by models/connect, as before.
        self.sampling['context_size'], self.native_context_size = capped_context(self.requested_context_size, path)
        self.server = server
        self.native_vision_enabled = True
        self.gpu = gpu
        self.gpu_device = validate_selector(gpu_device)
        self.threads = threads
        self.model_id = model_id
        self.runtime_engine = runtime_engine
        self.dory_loops = validate_dory_loops(dory_loops)
        self.dory_q4_lanes = validate_dory_q4_lanes(dory_q4_lanes)
        self.dory_plain_q4 = validate_dory_plain_q4(dory_plain_q4)
        if runtime_engine == 'strata_dory' and is_dory_q4_model(model_id):
            self.dory_plain_q4 = not self.dory_q4_lanes
        self.dory_lane_count = validate_dory_lane_count(dory_lane_count)
        self.dory_lookahead = validate_dory_lookahead(dory_lookahead)
        if self.dory_q4_lanes and (runtime_engine != 'strata_dory' or model_id not in DORY2_MODEL_IDS
                                   or not gpu or self.gpu_device == 'cpu'):
            raise ValueError('Shared Q4 lanes require Dory CUDA and a reasoning GPU.')
        if self.dory_plain_q4 and (runtime_engine != 'strata_dory' or model_id not in DORY2_MODEL_IDS
                                  or not gpu or self.gpu_device == 'cpu'):
            raise ValueError('Plain Q4 requires Dory CUDA and a reasoning GPU.')
        self.dory_lookup_draft = validate_dory_lookup_draft(dory_lookup_draft)
        if self.dory_lookup_draft and (runtime_engine != 'strata_dory' or model_id not in DORY2_MODEL_IDS
                                      or not gpu or self.gpu_device == 'cpu'):
            raise ValueError('Lookup Drafting requires Dory CUDA and a reasoning GPU.')
        validate_dory_draft_modes(dory_adaptive_draft, dory_parallel_draft,
                                 lookup=self.dory_lookup_draft, self_draft=dory_self_draft,
                                 q4_lanes=self.dory_q4_lanes, plain_q4=self.dory_plain_q4)
        self.dory_self_draft = validate_dory_self_draft(dory_self_draft) and self.dory_loops != 1
        if self.dory_self_draft and runtime_engine != 'strata_dory':
            raise ValueError('Self-draft requires Dory CUDA.')
        self.dory_draft_tokens = validate_dory_draft_tokens(dory_draft_tokens)
        self.dory_adaptive_draft = validate_dory_adaptive_draft(dory_adaptive_draft)
        self.dory_draft_window_max = validate_dory_draft_window_max(dory_draft_window_max)
        if self.dory_adaptive_draft and runtime_engine != 'strata_dory':
            raise ValueError('Adaptive Draft Window requires Dory CUDA.')
        self.dory_parallel_draft = validate_dory_parallel_draft(dory_parallel_draft)
        self.dory_parallel_window = validate_dory_parallel_window(dory_parallel_window)
        validate_dory_draft_modes(self.dory_adaptive_draft, self.dory_parallel_draft)
        if self.dory_parallel_draft and runtime_engine != 'strata_dory':
            raise ValueError('Parallel drafting requires Dory CUDA.')
        self.mtp_enabled = bool(mtp_enabled)
        self.strata_dflash2 = validate_strata_qwen4_dflash2(strata_dflash2)
        self.strata_coordinated = validate_strata_coordinated(strata_coordinated)
        self.strata_shared_lanes = validate_strata_shared_lanes(strata_shared_lanes)
        self.strata_lane_budget = validate_strata_lane_budget(strata_lane_budget)
        self.strata_lane_version = validate_strata_lane_version(strata_lane_version)
        if self.strata_shared_lanes and not self.strata_dflash2:
            raise ValueError('Shared Lanes requires DFlash2.')
        if self.strata_dflash2 and (runtime_engine != 'strata' or model_id != QWEN4_IQ4_XS_ID or
                                     not gpu or gpu_device == 'cpu' or self.mtp_enabled or helper_gpu_device != 'cpu'):
            raise ValueError('DFlash2 requires Strata Qwen4 IQ4_XS with MTP and the expert helper disabled.')
        self.mtp_depth = validate_qwen4_mtp_depth(mtp_depth)
        self.llama_tuning = effective_llama_tuning({} if llama_tuning is None else llama_tuning, gpu=gpu)
        self.strata_prefill = validate_strata_prefill(strata_prefill)
        self.vision_gpu_device = validate_selector(vision_gpu_device)
        self.vision_min_tokens, self.vision_max_tokens = validate_strata_vision_tokens(vision_min_tokens, vision_max_tokens)
        self.helper_gpu_device = validate_selector(helper_gpu_device)
        if type(helper_cache_mib) is not int or not 256 <= helper_cache_mib <= 131072:
            raise ValueError('Helper cache must be between 256 and 131072 MiB.')
        self.helper_cache_mib = helper_cache_mib
        self.prompt_cache = bool(prompt_cache)
        if reasoning_effort not in ('low', 'high', 'xhigh'):
            raise ValueError('Reasoning level must be low, high or xhigh; OFF disables reasoning separately.')
        self.reasoning_effort = reasoning_effort
        # Some backends accept a thinking toggle only. Advertise graded
        # effort only for the native clients which actually consume it.
        self.supports_reasoning_effort = (model_id in QWEN4_MODEL_IDS or
            (model_id in DORY2_MODEL_IDS and self.dory_loops == 'auto') or
            (runtime_engine == 'strata' and model_id == QWEN36_MODEL_ID))
        self._active_cancel = None

    def models(self):
        return list(cached_models())

    @property
    def options(self):
        return dict(self.sampling, gpu=self.gpu, gpu_device=self.gpu_device,
                    **self._model_launch_options(),
                    threads=self.threads, threads_batch=self.threads_batch,
                    gpu_reserve_mib=self.gpu_reserve_mib, enable_thinking=self.enable_thinking,
                    runtime_engine=self.runtime_engine, mtp_enabled=self.mtp_enabled,
                    vision_gpu_device=self.vision_gpu_device, prompt_cache=self.prompt_cache,
                    helper_gpu_device=self.helper_gpu_device, helper_cache_mib=self.helper_cache_mib,
                    reasoning_effort=self.reasoning_effort,
                    route_reasoning_budget_tokens=self.route_reasoning_budget_tokens,
                    lookup_reasoning_budget_tokens=self.lookup_reasoning_budget_tokens,
                    routine_reasoning_effort=self.routine_reasoning_effort,
                    reasoning_budget_tokens=self.reasoning_budget_tokens)

    def _model_launch_options(self, model=None):
        if (model or self.model_id) in DORY2_MODEL_IDS:
            if self.runtime_engine == 'strata_dory':
                controls = {'dory_loops': self.dory_loops, 'dory_self_draft': self.dory_self_draft,
                            'dory_lookup_draft': self.dory_lookup_draft, 'dory_q4_lanes': self.dory_q4_lanes,
                            'dory_plain_q4': self.dory_plain_q4}
                if self.dory_q4_lanes:
                    controls.update(dory_lane_count=self.dory_lane_count, dory_lookahead=self.dory_lookahead)
                if self.dory_self_draft or self.dory_lookup_draft:
                    controls['dory_draft_tokens'] = self.dory_draft_tokens
                    controls['dory_parallel_draft'] = self.dory_parallel_draft
                    if self.dory_parallel_draft:
                        controls['dory_parallel_window'] = self.dory_parallel_window
                    controls['dory_adaptive_draft'] = self.dory_adaptive_draft
                    if self.dory_adaptive_draft:
                        controls['dory_draft_window_max'] = self.dory_draft_window_max
                return controls
            return {'dory_loops': self.dory_loops}
        if (model or self.model_id) not in QWEN4_MODEL_IDS:
            return {}
        if self._uses_strata(model or self.model_id):
            draft = {'mtp_depth': self.mtp_depth} if self.mtp_enabled and (model or self.model_id) in QWEN4_MODEL_IDS else {}
            if self.strata_dflash2 and (model or self.model_id) == QWEN4_IQ4_XS_ID:
                draft['strata_dflash2'] = True
                if self.strata_coordinated:
                    draft['strata_coordinated'] = True
                if self.strata_shared_lanes:
                    draft.update(strata_shared_lanes=True, strata_lane_budget=self.strata_lane_budget,
                                 strata_lane_version=self.strata_lane_version)
            return dict(vision_min_tokens=self.vision_min_tokens, vision_max_tokens=self.vision_max_tokens,
                        strata_prefill=self.strata_prefill, **draft)
        controls = dict(mtp_depth=self.mtp_depth) if self.mtp_enabled else {}
        if self.runtime_engine in ('llama_cpp_qwen4', 'auto') and self.llama_tuning != LLAMA_QWEN4_DEFAULTS:
            controls['llama_tuning'] = dict(self.llama_tuning)
        return controls

    def status(self):
        # The headless session transcript asks for the exact local file identity.
        path = cached_models().get(self.model_id)
        if path is None:
            return {'ready': False}
        from .model_file_identity import model_file_identity
        return {'ready': True, 'profile': {'model': model_file_identity(path)}}

    def close(self):
        self.unload(self.model_id)

    def unload(self, model):
        with self.server.lock:
            if self.server.identity and self.server.identity[0] == model:
                self.server.close()

    def _connect(self, model, cancel, *, thinking=None):
        launch = self._model_launch_options(model)
        if launch.get('dory_loops') == 'auto' and not self._uses_strata(model):
            from .dory_runtime import pass_loops
            from .agent_runtime import current_planning_reasoning
            from .qwen_reasoned_tools import QwenReasonedToolClient
            routine = thinking is None and QwenReasonedToolClient._routine_structure(self)
            if thinking is None:
                thinking = current_planning_reasoning()
            launch['dory_loops'] = pass_loops('auto', thinking=self.enable_thinking if thinking is None else thinking,
                effort=self.reasoning_effort, routine=routine, routine_effort=self.routine_reasoning_effort)
        options = dict(self.sampling, enable_thinking=self.enable_thinking, timeout=self.timeout,
                       reasoning_budget_tokens=self.reasoning_budget_tokens, reasoning_effort=self.reasoning_effort,
                       route_reasoning_budget_tokens=self.route_reasoning_budget_tokens,
                       lookup_reasoning_budget_tokens=self.lookup_reasoning_budget_tokens,
                       routine_reasoning_effort=self.routine_reasoning_effort)
        return self.server.connect(model, options, self.gpu, self.threads, cancel, gpu_device=self.gpu_device,
                                   **({'native_vision_enabled': False} if not self.native_vision_enabled else {}),
                                   **launch,
                                   threads_batch=self.threads_batch, gpu_reserve_mib=self.gpu_reserve_mib,
                                   **({'status_callback': self.runtime_status_callback}
                                      if callable(getattr(self, 'runtime_status_callback', None)) else {}),
                                   **({'runtime_engine': self.runtime_engine, 'mtp_enabled': self.mtp_enabled,
                                       'vision_gpu_device': self.vision_gpu_device, 'prompt_cache': self.prompt_cache,
                                       'helper_gpu_device': self.helper_gpu_device, 'helper_cache_mib': self.helper_cache_mib}
                                      if model in STRATA_MODELS or self.runtime_engine in ('strata', 'strata_dory') else {}))

    def cancel(self):
        event = self._active_cancel
        if event is not None:
            event.set()

    def warm(self, model, cancel, system_prompt=None):
        with self._connect(model, cancel) as client:
            self.last_metrics = client.warm(model, cancel, system_prompt) if client else {}
            return dict(self.last_metrics)

    def ensure_loaded(self, cancel):
        """Load the owned worker without inference so later peers fit its actual occupancy."""
        with self._connect(self.model_id, cancel) as client:
            return client is not None and not cancel.is_set()

    def _uses_strata(self, model):
        from .alternative_runtime import DEFAULT_QWEN4_ENGINE
        engine = (DEFAULT_QWEN4_ENGINE if model in QWEN4_MODEL_IDS and self.runtime_engine == 'auto'
                  else self.runtime_engine)
        return ((model in STRATA_MODELS and engine == 'strata')
                or (model in DORY2_MODEL_IDS and engine == 'strata_dory'))

    @property
    def supports_route_pages(self):
        return self._uses_strata(getattr(self, 'model_id', None))

    @property
    def response_schema_in_prompt(self):
        # Presentation is assembled before leasing the worker. Use the same
        # selected-runtime route; native llama.cpp keeps its field guidance.
        return self._uses_strata(getattr(self, 'model_id', None))

    @property
    def tool_argument_format(self):
        # Strata adds stream tags after JSON validation. Never ask the model
        # for a tag that its own response contract explicitly rejects.
        return 'json' if self.supports_route_pages else 'tagged'

    def _semantic_stream(self, method, model, messages, cancel, *args, **kwargs):
        """Keep typed intent until the selected runtime chooses its wire format.

        Building a native grammar in this proxy would discard the tool/schema
        identity before Strata sees it. Native clients retain their existing path.
        """
        if not self._uses_strata(model):
            yield from getattr(super(), method)(model, messages, cancel, *args, **kwargs)
            return
        self.last_metrics = {}
        with self._connect(model, cancel) as client:
            if client is None or cancel.is_set():
                return
            if kwargs.get('payload_mode') is not None and getattr(client, 'supports_payload_mode_routes', False) is not True:
                raise LocalServiceError('The cached runtime does not support selected payload modes.')
            self._active_cancel = cancel
            client.generation_progress_callback = getattr(self, 'generation_progress_callback', None)
            client.generation_progress_context = getattr(self, 'generation_progress_context', None)
            client._reasoning_budget_scope = getattr(self, '_reasoning_budget_scope', None)
            try:
                yield from getattr(client, method)(model, messages, cancel, *args, **kwargs)
            finally:
                self.last_metrics = dict(client.last_metrics)
                self.last_generation_text = getattr(client, 'last_generation_text', '')
                self.last_generation_id = getattr(client, 'last_generation_id', None)
                self._active_cancel = None

    def stream_route(self, model, messages, cancel, actions=None):
        yield from self._semantic_stream('stream_route', model, messages, cancel, actions)

    def stream_tool(self, model, messages, cancel, action, *, catalog=None, operation=None, payload_mode=None, allow_reconsider=False):
        yield from self._semantic_stream('stream_tool', model, messages, cancel, action,
            catalog=catalog, operation=operation, allow_reconsider=allow_reconsider,
            **({'payload_mode': payload_mode} if payload_mode is not None else {}))

    def stream_route_summary(self, model, messages, cancel, actions=None, *, allow_unavailable=False):
        yield from self._semantic_stream('stream_route_summary', model, messages, cancel, actions,
            allow_unavailable=allow_unavailable)

    def stream_requirements(self, model, messages, cancel, actions, *, quotes_only=False):
        yield from self._semantic_stream('stream_requirements', model, messages, cancel, actions, quotes_only=quotes_only)

    def stream_reply(self, model, messages, cancel):
        yield from self._semantic_stream('stream_reply', model, messages, cancel)

    def stream_reply_fast(self, model, messages, cancel):
        yield from self._semantic_stream('stream_reply_fast', model, messages, cancel)

    def stream_plan(self, model, messages, cancel):
        yield from self._semantic_stream('stream_plan', model, messages, cancel)

    def stream_grounded_plan(self, model, messages, cancel, *, catalog, actions=None):
        yield from self._semantic_stream('stream_grounded_plan', model, messages, cancel, catalog=catalog, actions=actions)

    def stream_peer_work(self, model, messages, cancel):
        yield from self._semantic_stream('stream_peer_work', model, messages, cancel)

    def stream_draft_review(self, model, messages, cancel, criteria_count, passage_count):
        yield from self._semantic_stream('stream_draft_review', model, messages, cancel, criteria_count, passage_count)

    def stream_draft_operation(self, model, messages, cancel, group_count):
        yield from self._semantic_stream('stream_draft_operation', model, messages, cancel, group_count)

    def stream_draft_removals(self, model, messages, cancel, group_count):
        yield from self._semantic_stream('stream_draft_removals', model, messages, cancel, group_count)

    def stream_draft_edits(self, model, messages, cancel):
        yield from self._semantic_stream('stream_draft_edits', model, messages, cancel)

    def stream_goal_assessment(self, model, messages, cancel, choices, evidence_ids):
        yield from self._semantic_stream('stream_goal_assessment', model, messages, cancel, choices, evidence_ids)

    def stream_agenda_decision(self, model, messages, cancel, schema):
        yield from self._semantic_stream('stream_agenda_decision', model, messages, cancel, schema)

    def _structured_json(self, model, messages, cancel, schema, *, visual=False, thinking=None):
        """Keep correction requests on the selected, leased runtime too.

        The proxy's inherited HTTP endpoint is not the managed server endpoint.
        Calling a base implementation here bypasses runtime selection and auth.
        """
        self.last_metrics = {}
        if cancel.is_set():
            return None
        with self._connect(model, cancel, **({'thinking': thinking} if model in DORY2_MODEL_IDS else {})) as client:
            if client is None or cancel.is_set():
                return None
            self._active_cancel = cancel
            client.generation_progress_callback = getattr(self, 'generation_progress_callback', None)
            client.generation_progress_context = getattr(self, 'generation_progress_context', None)
            client._reasoning_budget_scope = getattr(self, '_reasoning_budget_scope', None)
            try:
                generate = getattr(client, '_structured_json', None)
                if not callable(generate):
                    raise LocalServiceError('The selected cached runtime does not support structured responses.',
                                            failure_kind='configuration')
                return generate(model, messages, cancel, schema, visual=visual, thinking=thinking)
            finally:
                self.last_metrics = dict(client.last_metrics)
                self.last_generation_text = getattr(client, 'last_generation_text', '')
                self.last_generation_id = getattr(client, 'last_generation_id', None)
                self._active_cancel = None

    def _stream_chat(self, model, messages, cancel, **kwargs):
        self.last_metrics = {}
        override = {'thinking': kwargs.get('thinking')} if model in DORY2_MODEL_IDS else {}
        with self._connect(model, cancel, **override) as client:
            if client:
                self._active_cancel = cancel
                client.generation_progress_callback = getattr(self, 'generation_progress_callback', None)
                client.generation_progress_context = getattr(self, 'generation_progress_context', None)
                client._reasoning_budget_scope = getattr(self, '_reasoning_budget_scope', None)
                try:
                    if cancel.is_set():
                        return
                    yield from client._stream_chat(model, messages, cancel, **kwargs)
                finally:
                    self.last_metrics = dict(client.last_metrics)
                    self.last_generation_text = getattr(client, 'last_generation_text', '')
                    self.last_generation_id = getattr(client, 'last_generation_id', None)
                    self._active_cancel = None

    def stream_controller_response(self, model, messages, cancel, *, response_schema,
                                   reasoning_effort='off'):
        """Apply the controller policy to one request without mutating other roles."""
        from copy import copy
        from .fcm_effort import supported_efforts
        if reasoning_effort not in supported_efforts(model):
            raise LocalServiceError('Unsupported controller reasoning level.',
                                    failure_kind='configuration')
        request = copy(self)
        request.sampling = dict(self.sampling)
        request.enable_thinking = reasoning_effort != 'off'
        request.routine_reasoning_effort = 'inherit'
        if reasoning_effort in ('low', 'high', 'xhigh'):
            request.reasoning_effort = reasoning_effort
        previous_cancel = getattr(self, '_active_cancel', None)
        self._active_cancel = cancel
        try:
            value = request._structured_json(model, messages, cancel, response_schema,
                                             visual=False, thinking=request.enable_thinking)
            if value is not None and not cancel.is_set():
                yield json.dumps(value, ensure_ascii=False, allow_nan=False)
        finally:
            if self._active_cancel is cancel:
                self._active_cancel = previous_cancel
            self.last_metrics = dict(request.last_metrics)
            self.last_generation_text = getattr(request, 'last_generation_text', '')
            self.last_generation_id = getattr(request, 'last_generation_id', None)

    def stream_structured_text(self, model, messages, cancel, *, response_schema):
        """Text-only structured protocol for controllers and other local roles."""
        value = self._structured_json(model, messages, cancel, response_schema,
                                      visual=False, thinking=False)
        if value is not None and not cancel.is_set():
            yield json.dumps(value, ensure_ascii=False, allow_nan=False)

    def stream_structured_chat(self, model, messages, cancel, *, response_schema):
        self.last_metrics = {}
        with self._connect(model, cancel) as client:
            if client:
                self._active_cancel = cancel
                client.generation_progress_callback = getattr(self, 'generation_progress_callback', None)
                client.generation_progress_context = getattr(self, 'generation_progress_context', None)
                client._reasoning_budget_scope = getattr(self, '_reasoning_budget_scope', None)
                try:
                    if cancel.is_set():
                        return
                    generate = getattr(client, 'stream_structured_chat', None)
                    if not callable(generate):
                        raise LocalServiceError('The selected cached runtime does not support structured visual decisions.')
                    yield from generate(model, messages, cancel, response_schema=response_schema)
                finally:
                    self.last_metrics = dict(client.last_metrics)
                    self.last_generation_text = getattr(client, 'last_generation_text', '')
                    self.last_generation_id = getattr(client, 'last_generation_id', None)
                    self._active_cancel = None

    def stream_reasoned_tool(self, model, messages, cancel, action, *, catalog=None, operation=None, payload_mode=None, allow_reconsider=False):
        self.last_metrics = {}
        with self._connect(model, cancel) as client:
            if client:
                self._active_cancel = cancel
                client.generation_progress_callback = getattr(self, 'generation_progress_callback', None)
                client.generation_progress_context = getattr(self, 'generation_progress_context', None)
                try:
                    if cancel.is_set():
                        return
                    generate = getattr(client, 'stream_reasoned_tool', None)
                    if not callable(generate):
                        raise LocalServiceError('The selected cached runtime does not support constrained full reasoning.')
                    if allow_reconsider and getattr(client, 'supports_tool_reconsideration', False) is not True:
                        raise LocalServiceError('The cached runtime does not support tool reconsideration.')
                    if payload_mode is not None and getattr(client, 'supports_payload_mode_routes', False) is not True:
                        raise LocalServiceError('The cached runtime does not support selected payload modes.')
                    yield from generate(model, messages, cancel, action, catalog=catalog, operation=operation,
                                        **({'allow_reconsider': True} if allow_reconsider else {}),
                                        **({'payload_mode': payload_mode} if payload_mode is not None else {}))
                finally:
                    self.last_metrics = dict(client.last_metrics)
                    self.last_generation_text = getattr(client, 'last_generation_text', '')
                    self.last_generation_id = getattr(client, 'last_generation_id', None)
                    self._active_cancel = None
