"""Resident, private native reasoning worker with actual activation controls.

The GUI process never loads native model code. A private child loads the cached
GGUF once, streams text, and changes additive vectors through llama.cpp's C API.
No request path imports a model downloader or makes a network call. Cancellation
aborts decoding and preserves the worker/model. Setting both doses to zero uses
the unsteered graph. Coefficient changes clear context state, not model weights.
"""
from __future__ import annotations

import codecs
from contextlib import contextmanager, ExitStack
from contextvars import ContextVar
import ctypes
import json
import math
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time
from typing import Iterator

from .config import DATA, SHARED_DATA, profile_environment
from .conversation import LocalServiceError, bounded_messages, conversation_budget, MAX_CONTEXT
from .generation_diagnostics import tracked_generation
from .gpu_devices import memory_snapshot, validate_selector, worker_gpu_environment

PROFILE_ID = "qwen35-4b-neurons-v1"
HUIHUI_PROFILE_ID = "qwen35-4b-huihui-v1"
DEFAULT_BASE = SHARED_DATA / "models" / "agent-steering" / "qwen35-4b-851bf6e"
QUANTIZED_BASE = SHARED_DATA / "models" / "agent-steering" / "qwen35-4b-851bf6e-q4_k_m"
HUIHUI_BASE = SHARED_DATA / "models" / "agent-steering" / "qwen35-4b-huihui-q4_k_m"
MODEL_VARIANTS = {"bf16": DEFAULT_BASE, "q4_k_m": QUANTIZED_BASE, "huihui_q4_k_m": HUIHUI_BASE}
MODEL_PROFILE_IDS = {"bf16": PROFILE_ID, "q4_k_m": PROFILE_ID, "huihui_q4_k_m": HUIHUI_PROFILE_ID}
DEFAULT_RUNTIME = SHARED_DATA / "runtime" / "agent-native"
MAX_GPU_LAYERS = 34  # 32 main blocks + optional retained MTP block + output placement.
_MIB = 1024 * 1024

_planning_reasoning = ContextVar('pandora_planning_reasoning', default=None)


def current_planning_reasoning():
    return _planning_reasoning.get()


@contextmanager
def planning_reasoning(enabled):
    """Pin one PC decision's preference across any routing and argument calls."""
    if type(enabled) is not bool:
        raise ValueError('Planning reasoning must be on or off.')
    token = _planning_reasoning.set(enabled)
    try:
        yield
    finally:
        _planning_reasoning.reset(token)



class NativeOutputLimitError(LocalServiceError):
    """A bounded answer stopped normally; the resident model remains usable."""


class NativeContextBudgetError(LocalServiceError):
    """A valid resident model lacks room for this request's complete output."""


def _check_output_capacity(prompt_tokens, options):
    context_size = options['context_size']
    output_tokens = options['max_tokens'] or 1
    if prompt_tokens + output_tokens + 1 > context_size:
        raise NativeContextBudgetError(
            f'Local prompt uses {prompt_tokens} of {context_size} context tokens and needs '
            f'{output_tokens} output tokens plus one end token. Shorten the request/context, '
            'reduce the output limit, or increase the configured context. '
            'No reply was generated; the current request and tool results were not truncated.')


def _prediction_limit(prompt_tokens, options, request):
    _check_output_capacity(prompt_tokens, options)
    configured = options['max_tokens']
    if configured == 0:
        return options['context_size'] - prompt_tokens - 1
    if request.get('output_format') == 'draft_target_edits':
        available = options['context_size'] - prompt_tokens - 1
        return max(configured, min(1200, available))
    if request.get('output_format') == 'idle_plan':
        if request.get('enabled_actions') == ['test_skill']:
            # Exact input/output cases can be larger than a conversational
            # answer. Use only remaining capacity; never trim the test oracle.
            available = options['context_size'] - prompt_tokens - 1
            return max(configured, min(1536, available))
        from .reflection_grammar import is_pinned_draft_correction
        if is_pinned_draft_correction(request.get('argument_catalog'), request.get('enabled_actions')):
            # The correction returns the full document. Increase only the local
            # generation loop, keeping the configured context and resident model.
            available = options['context_size'] - prompt_tokens - 1
            return max(configured, min(4096, available))
    return configured


def _planning_prefix(native, args, options, request, cancel, metrics, check_gpu=None):
    """Sample privately, then condition the existing action grammar on that same turn."""
    started = time.perf_counter()
    count = native.check(native.dll.pa_begin(*args))
    if count == -2 or cancel.is_set():
        return None
    final_tokens = _prediction_limit(count, options, request)
    if options['max_tokens'] == 0:
        final_tokens = max(32, final_tokens // 2)
    # Keep the whole decision/output budget. Bound private bytes as well as
    # tokens because the bridge tokenizes the continued prompt again.
    room = max(0, options['context_size'] - count - final_tokens - 16)
    private = bytearray()
    buffer = ctypes.create_string_buffer(32768)
    generated = 0
    reason = 'context_reserve' if not room else 'budget'
    for _ in range(room if options['max_tokens'] == 0 else min(512, room)):
        if cancel.is_set():
            return None
        size = native.check(native.dll.pa_next(buffer, len(buffer)))
        if size == -2 or cancel.is_set():
            return None
        if size <= 0:
            reason = 'end_of_generation'
            break
        generated += 1
        if check_gpu and (generated == 1 or generated % 32 == 0):
            check_gpu()
        private.extend(buffer.raw[:size])
        # Terminate at the first boundary, even across token pieces. Never
        # replay a premature answer or a generated chat-role delimiter.
        boundaries = [i for marker in (b'</think>', b'<|im_', b'<|endoftext|>')
                      if (i := private.find(marker)) >= 0]
        if boundaries:
            del private[min(boundaries):]
            reason = 'closed'
            break
        if len(private) >= room:
            reason = 'context_reserve'
            break
    metrics.update(agent_reasoning_tokens=generated, agent_reasoning_stop=reason,
                   agent_reasoning_seconds=round(time.perf_counter() - started, 3))
    if cancel.is_set():
        return None
    body = bytes(private[:room]).decode('utf8', errors='ignore').encode('utf8')
    return args[0] + body + b'\n</think>\n\n'


def _checked_options(values: dict) -> dict:
    result = dict(values)
    result['gpu_device'] = validate_selector(result.get('gpu_device', 'auto'))
    if result.get("num_threads_batch") is None:
        result["num_threads_batch"] = result["num_threads"]
    for name, low, high in (("temperature", 0, 2), ("top_p", 0.01, 1),
                            ("steering_l14", -1, 1), ("steering_l13", -1, 1)):
        value = result[name]
        if type(value) not in (int, float) or not math.isfinite(value) or not low <= value <= high:
            raise ValueError(f"{name} must be a finite number from {low} to {high}.")
    for name, low, high in (("num_threads", 1, 256), ("num_threads_batch", 1, 256), ("context_size", 512, MAX_CONTEXT),
                            ("top_k", 0, 100), ("max_tokens", 0, 65536), ("gpu_layers", 0, MAX_GPU_LAYERS),
                            ("gpu_reserve_mib", 512, 131072), ("gpu_min_free_mib", 128, 131072)):
        if type(result[name]) is not int or not low <= result[name] <= high:
            raise ValueError(f"{name} must be an integer from {low} to {high}.")
    if type(result["cpu_only"]) is not bool or type(result["enable_thinking"]) is not bool:
        raise ValueError("CPU and thinking settings must be boolean.")
    if result["model_variant"] not in MODEL_VARIANTS:
        raise ValueError("Choose a cached bf16, q4_k_m or huihui_q4_k_m model variant.")
    if result["model_variant"] == "huihui_q4_k_m" and (result["steering_l14"] or result["steering_l13"]):
        raise ValueError("Published neuron controls are not verified for Huihui; both strengths must be zero.")
    if result["cpu_only"] != (result["gpu_layers"] == 0):
        raise ValueError("CPU-only must be enabled exactly when GPU layers is zero.")
    if result['gpu_layers'] and result['gpu_device'] == 'cpu':
        raise ValueError('Select a GPU for nonzero GPU layers, or choose zero GPU layers for CPU.')
    return result


def _check_profile_variant(profile: dict, options: dict) -> None:
    variant = options["model_variant"]
    expected = {"bf16": "BF16", "q4_k_m": "Q4_K_M+BF16-controls", "huihui_q4_k_m": "Q4_K_M"}[variant]
    if profile.get("id") != MODEL_PROFILE_IDS[variant] or profile["model"].get("quantization") != expected:
        raise LocalServiceError("The cached model profile differs from the selected model/precision; choose its matching variant.")


def _gpu_memory_snapshot() -> dict:
    """Monitor the worker's pinned physical UUID, not NVML's unrelated GPU0."""
    try:
        return memory_snapshot(os.environ.get('PANDORA_GPU_UUID', 'auto'), role='reasoning')
    except (RuntimeError, ValueError) as exc:
        raise LocalServiceError('Selected GPU memory could not be verified: ' + str(exc)) from exc


def _estimate_gpu_allocation(profile: dict, options: dict) -> int:
    """Conservative preflight, not an allocator limit or a fit guarantee.

    This pinned runtime counts the output placement and any retained MTP block
    in the offload count. The output is selected first; main blocks follow in
    reverse order. Tied token embeddings also need an output copy on the GPU.
    Count every non-block tensor conservatively and include alignment padding.
    Add 512 MiB for CUDA/context/compute overhead and a context-scaled cache
    allowance. Actual dedicated memory is checked again after allocation.
    """
    from .gguf_metadata import inspect_gguf
    if not options['gpu_layers']:
        return 0
    info = inspect_gguf(Path(profile["model"]["path"]), tensors=True)
    ordered = sorted(info["tensors"], key=lambda tensor: tensor["data_offset"])
    blocks = info.get('metadata', {}).get('qwen35.block_count')
    if type(blocks) is not int or blocks not in (32, 33) or blocks != profile['model'].get('block_count'):
        raise LocalServiceError('Cannot bound GPU placement from the pinned block count; choose zero GPU layers.')
    first = max(blocks + 1 - options["gpu_layers"], 0)
    weight_bytes = 0
    found = set()
    output_names = set()
    for index, tensor in enumerate(ordered):
        parts = tensor["name"].split(".")
        block = int(parts[1]) if len(parts) >= 3 and parts[0] == 'blk' and parts[1].isdigit() else None
        if block is None or first <= block < blocks:
            next_offset = ordered[index + 1]["data_offset"] if index + 1 < len(ordered) else info["size_bytes"]
            weight_bytes += next_offset - tensor["data_offset"]
            if block is None:
                output_names.add(tensor['name'])
            else:
                found.add(block)
    if (found != set(range(first, blocks)) or weight_bytes <= 0 or 'output_norm.weight' not in output_names
            or not {'output.weight', 'token_embd.weight'} & output_names):
        raise LocalServiceError("Cannot bound the selected GPU layers from the cached tensor table; choose zero GPU layers.")
    cache_allowance = math.ceil(options["context_size"] / 4096) * 64 * _MIB
    return weight_bytes + 512 * _MIB + cache_allowance


def _check_gpu_reserve(before: dict, current: dict, options: dict, *, before_load=False,
                       allocation_estimate=128 * _MIB) -> dict:
    """Keep both a total voice reservation and live allocation headroom.

    Total reservation protects voice even if reasoning starts first. Concurrent
    allocations count against the reasoning allowance conservatively. Values
    are measured dedicated VRAM; shared system-memory spill is not a budget.
    """
    budget = max(0, before["total"] - options["gpu_reserve_mib"] * _MIB)
    used = max(0, before["free"] - current["free"])
    headroom = options["gpu_min_free_mib"] * _MIB
    if current["total"] != before["total"]:
        raise LocalServiceError("The monitored GPU changed during model loading; choose zero GPU layers.")
    if (before_load and (budget < allocation_estimate or current["free"] < headroom + allocation_estimate)) or \
            (not before_load and (used > budget or current["free"] < headroom)):
        raise LocalServiceError(
            f"GPU offload would consume the voice memory reserve: {current['free'] / _MIB:.0f} MiB free, "
            f"{headroom / _MIB:.0f} MiB live headroom required, at most {budget / _MIB:.0f} MiB for reasoning. "
            + (f"The conservative load estimate is {allocation_estimate / _MIB:.0f} MiB. " if before_load else "") +
            "Choose zero GPU layers; the quantized CPU model keeps the neuron controls.")
    return {"agent_gpu_allocation_mib": used / _MIB,
            "agent_gpu_free_mib": current["free"] / _MIB,
            "agent_gpu_budget_mib": budget / _MIB}


class NativeAgentClient:
    """API-compatible with conversation clients; keep one instance per controller.

    configure() is cheap and never loads anything. Coefficients and sampling apply
    on the next warm/chat request. Context/thread changes deliberately replace the
    private worker at the next request; normal requests and slider changes do not.
    """
    supports_operation_routes = True
    supports_tool_reconsideration = True
    service_name = "Pandora native"

    def __init__(self, base_path=None, runtime_path=None, *, enable_thinking=False,
                 cpu_only=True, num_threads=None, context_size=4096, temperature=0.0,
                 top_p=0.9, top_k=20, max_tokens=512, steering_l14=0.0,
                 steering_l13=0.0, timeout=600, model_variant="bf16", gpu_layers=0,
                 gpu_reserve_mib=5984, gpu_min_free_mib=512, num_threads_batch=None, gpu_device='auto'):
        self._base_override = Path(base_path).resolve() if base_path is not None else None
        self.runtime_path = Path(runtime_path or DEFAULT_RUNTIME).resolve()
        self.log_path = DATA / 'runtime_sessions' / 'agent-native' / 'worker.log'
        self.timeout = timeout
        self.options = _checked_options(dict(
            enable_thinking=enable_thinking, cpu_only=cpu_only,
            num_threads=num_threads or max(1, min(12, (os.cpu_count() or 4) // 2)),
            num_threads_batch=num_threads_batch,
            context_size=context_size, temperature=temperature, top_p=top_p, top_k=top_k,
            max_tokens=max_tokens, steering_l14=steering_l14, steering_l13=steering_l13,
            model_variant=model_variant, gpu_layers=gpu_layers, gpu_reserve_mib=gpu_reserve_mib,
            gpu_min_free_mib=gpu_min_free_mib, gpu_device=gpu_device))
        self.last_metrics = {}
        self._process = None
        self._queue = queue.Queue()
        self._lock = threading.RLock()
        self._write_lock = threading.Lock()
        self._options_lock = threading.Lock()
        self._loaded_shape = None
        self._worker_shape = None
        self._request_id = 0
        self._active_id = None
        self._log = None

    @property
    def base_path(self) -> Path:
        return self._base_override or MODEL_VARIANTS[self.options["model_variant"]].resolve()

    @property
    def model_id(self) -> str:
        return MODEL_PROFILE_IDS[self.options["model_variant"]]

    @property
    def supports_steering(self) -> bool:
        return self.options["model_variant"] != "huihui_q4_k_m"

    @property
    def resident_gpu_layers(self) -> int:
        """Actual owned worker allocation, including a load already in flight.

        Desired options can change before the next request replaces a worker;
        GPU handoff must inspect its loaded/runtime shape instead of options.
        """
        if self._process is None or self._process.poll() is not None:
            return 0
        shape = self._loaded_shape or self._worker_shape
        return int(shape[2]) if shape is not None else 0

    def _runtime_shape(self, options: dict) -> tuple:
        base = self._base_override or MODEL_VARIANTS[options["model_variant"]].resolve()
        return (str(base), options["model_variant"], options["gpu_layers"], options["num_threads"],
                options["context_size"], options["gpu_reserve_mib"], options["gpu_min_free_mib"], options['gpu_device'])

    def configure(self, **changes) -> None:
        unknown = set(changes) - set(self.options)
        if unknown:
            raise ValueError(f"Unknown native agent settings: {', '.join(sorted(unknown))}")
        if changes.get("num_threads", 1) is None:
            changes["num_threads"] = max(1, min(12, (os.cpu_count() or 4) // 2))
        with self._options_lock:
            self.options = _checked_options({**self.options, **changes})

    def status(self) -> dict:
        from .agent_steering_assets import resolve_profile
        with self._options_lock:
            options = dict(self.options)
        shape = self._runtime_shape(options)
        model_id = MODEL_PROFILE_IDS[options["model_variant"]]
        common = {"model": model_id, "model_variant": options["model_variant"],
                  "gpu_layers": options["gpu_layers"], "supports_steering": model_id == PROFILE_ID}
        try:
            profile = resolve_profile(Path(shape[0]) / "profile.json")
            _check_profile_variant(profile, options)
            if not (self.runtime_path / "pandora-agent.dll").is_file():
                raise LocalServiceError("Native runtime is not built. Run tools/setup_agent_native.py once.")
            resident = bool(self._process and self._process.poll() is None and self._loaded_shape == shape)
            return {**common, "ready": True, "profile": profile,
                    "resident": resident, "pid": self._process.pid if resident else None}
        except (RuntimeError, OSError, ValueError) as exc:
            return {**common, "ready": False, "resident": False, "error": str(exc)}

    def models(self) -> list[str]:
        status = self.status()
        return [status["model"]] if status["ready"] else []

    def _send(self, payload: dict) -> None:
        with self._write_lock:
            process = self._process
            if not process or process.poll() is not None or not process.stdin:
                raise LocalServiceError("The private native worker is not running.")
            try:
                process.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
                process.stdin.flush()
            except (BrokenPipeError, OSError) as exc:
                raise LocalServiceError(f"The private native worker exited; inspect {self.log_path}.") from exc

    def _start(self, base_path: Path | None = None, *, options=None) -> None:
        if self._process and self._process.poll() is None:
            return
        if not (self.runtime_path / "pandora-agent.dll").is_file():
            raise LocalServiceError("Native runtime is missing. Run tools/setup_agent_native.py once.")
        self._queue = queue.Queue()
        self._loaded_shape = None
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log = self.log_path.open("ab")
        env = dict(profile_environment(), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1",
                   PYTHONIOENCODING="utf-8")
        selected_options = self.options if options is None else options
        env = worker_gpu_environment(selected_options['gpu_device'] if selected_options['gpu_layers'] else 'cpu',
                                     role='reasoning', env=env)
        self._process = subprocess.Popen(
            [sys.executable, "-u", "-m", "pandora.agent_runtime", "--worker",
             str(base_path or self.base_path), str(self.runtime_path)], cwd=Path(__file__).resolve().parents[1],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._log,
            text=True, encoding="utf-8", bufsize=1, env=env,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        process, events = self._process, self._queue
        def read_events():
            try:
                for line in process.stdout:
                    if len(line) > 4_000_000:
                        raise ValueError("Oversized native response")
                    events.put(json.loads(line))
            except (OSError, ValueError) as exc:
                events.put({"event": "broken", "error": str(exc)})
            finally:
                events.put({"event": "exit"})
        threading.Thread(target=read_events, daemon=True, name="Pandora native events").start()

    def cancel(self) -> None:
        if self._active_id is not None and self._process and self._process.poll() is None:
            try:
                self._send({"command": "cancel", "id": self._active_id})
            except LocalServiceError:
                pass

    def _request(self, command: str, cancel: threading.Event, **payload):
        # Serialize telemetry with the existing resident-worker request lock.
        with self._lock:
            if command == 'chat':
                messages = payload.pop('messages', [])
                yield from self._tracked_native_request(self.model_id, messages, cancel, **payload)
            else:
                yield from self._worker_request(command, cancel, **payload)

    @tracked_generation
    def _tracked_native_request(self, model, messages, cancel, **payload):
        yield from self._worker_request('chat', cancel, messages=messages, **payload)

    def _worker_request(self, command: str, cancel: threading.Event, **payload):
        if cancel.is_set():
            return
        with self._lock:
            # A queued request may have been cancelled while another turn held
            # this lock. Do not start/reconfigure a resident worker for it.
            if cancel.is_set():
                return
            with self._options_lock:
                options = dict(self.options)
            planning = _planning_reasoning.get()
            if planning is not None and command == 'chat':
                options['enable_thinking'] = planning
                payload['planning_turn'] = True
            shape = self._runtime_shape(options)
            previous_shape = self._worker_shape or self._loaded_shape
            if previous_shape is not None and shape != previous_shape:
                self.close()
            self._start(Path(shape[0]), options=options)
            self._worker_shape = shape
            self._request_id += 1
            request_id = self._request_id
            self._active_id = request_id
            from .limits_policy import policy_settings
            self._send({"command": command, "id": request_id, "options": options, **payload,
                        'character_limit_policy': policy_settings()})
            cancelled = False
            completed = False
            deadline = time.monotonic() + self.timeout
            try:
                while True:
                    if cancel.is_set() and not cancelled:
                        self.cancel()
                        cancelled = True
                    try:
                        item = self._queue.get(timeout=0.05)
                    except queue.Empty:
                        if time.monotonic() > deadline:
                            self.cancel()
                            raise LocalServiceError("Native inference timed out; the resident worker was asked to stop.")
                        continue
                    if item.get("event") in {"exit", "broken"}:
                        raise LocalServiceError("The native worker exited. See user_data/runtime/agent-native/worker.log.")
                    if item.get("id") != request_id:
                        continue
                    deadline = time.monotonic() + self.timeout
                    if item["event"] == "error":
                        completed = True
                        if isinstance(item.get('metrics'), dict):
                            self.last_metrics.update(item['metrics'])
                        if not cancel.is_set():
                            tracker = getattr(self, '_generation_tracker', None)
                            if tracker is not None and item.get('finish_reason'):
                                raise tracker.failure(item['error'], item['finish_reason'],
                                                      recoverable=item['finish_reason'] == 'length')
                            raise LocalServiceError(item["error"])
                        return
                    if item["event"] == "loaded":
                        self._loaded_shape = shape
                    if item["event"] == "unloaded":
                        self._loaded_shape = None
                    if item["event"] == "metrics":
                        self.last_metrics.update(item["metrics"])
                    if item["event"] == "done":
                        completed = True
                        return
                    if item["event"] == "delta" and not cancel.is_set():
                        yield item["text"]
            finally:
                if not completed:
                    self.cancel()
                self._active_id = None

    def warm(self, model: str, cancel: threading.Event, system_prompt: str | None = None) -> dict:
        if model != self.model_id:
            raise LocalServiceError("Choose the locally prepared profile matching the selected model variant.")
        self.last_metrics = {}
        if system_prompt is not None and not isinstance(system_prompt, str):
            raise ValueError("The system prompt must be text.")
        for _ in self._request("warm", cancel, system_prompt=system_prompt):
            pass
        return dict(self.last_metrics)

    def stream_chat(self, model: str, messages: list[dict], cancel: threading.Event) -> Iterator[str]:
        if model != self.model_id:
            raise LocalServiceError("Choose the locally prepared profile matching the selected model variant.")
        self.last_metrics = {}
        # Token capacity is checked again by the native tokenizer before decode.
        history = bounded_messages(messages, **conversation_budget(self.options), preserve_cache_boundary=True)
        yield from self._request("chat", cancel, messages=history)

    def stream_peer_work(self, model, messages, cancel):
        """Produce one fixed work-action envelope; this client never executes it."""
        if model != self.model_id:
            raise LocalServiceError('The selected model is unavailable.')
        from .peer_work_protocol import work_grammar
        work_grammar()  # Grammar is host-owned, never supplied by model text.
        self.last_metrics = {}
        history = bounded_messages(messages, **conversation_budget(self.options), preserve_cache_boundary=True)
        if history != messages:
            raise NativeContextBudgetError('The complete peer work evidence exceeds the configured context.')
        yield from self._request('chat', cancel, messages=history, output_format='peer_work')

    def warm_context(self, model: str, messages: list[dict], cancel: threading.Event) -> dict:
        """Warm only the explicit stable boundary; never generate or evaluate its volatile tail."""
        if model != self.model_id:
            raise LocalServiceError("Choose the locally prepared profile matching the selected model variant.")
        self.last_metrics = {}
        # A startup context has no current user query yet. Reserve its message
        # slot before selecting history, exactly as the controller's next chat
        # will. Odd histories/adjacent speaker turns otherwise warm an older
        # leading pair that the next real query immediately drops.
        history = bounded_messages([*messages, {'role': 'user', 'content': ''}],
                                   **conversation_budget(self.options),
                                   preserve_cache_boundary=True)
        history.pop()  # the empty reservation is never sent to the worker
        for _ in self._request('warm_context', cancel, messages=history):
            pass
        return dict(self.last_metrics)

    def stream_plan(self, model: str, messages: list[dict], cancel: threading.Event) -> Iterator[str]:
        """Constrain only idle planning to the application's fixed JSON grammar."""
        if model != self.model_id:
            raise LocalServiceError("Choose the locally prepared profile matching the selected model variant.")
        self.last_metrics = {}
        history = bounded_messages(messages, **conversation_budget(self.options), preserve_cache_boundary=True)
        yield from self._request("chat", cancel, messages=history, output_format="idle_plan")

    def stream_draft_review(self, model, messages, cancel, criteria_count, passage_count):
        if model != self.model_id:
            raise LocalServiceError("The selected model is unavailable.")
        from .draft_goal_review import review_grammar
        review_grammar(criteria_count, passage_count)
        self.last_metrics = {}
        history = bounded_messages(messages, **conversation_budget(self.options), preserve_cache_boundary=True)
        if history != messages:
            raise LocalServiceError("The complete draft must fit in the review context.")
        yield from self._request("chat", cancel, messages=history, output_format="draft_goal_review",
                                 criteria_count=criteria_count, passage_count=passage_count)

    def stream_grounded_plan(self, model, messages, cancel, *, catalog, actions=None):
        from .tool_grounding import validate_catalog
        from .reflection_grammar import grounded_idle_grammar
        from .operation_routes import pinned_operation
        if model != self.model_id:
            raise LocalServiceError("Choose the locally prepared profile matching the selected model variant.")
        catalog = validate_catalog(catalog)
        grounded_idle_grammar(catalog, actions)  # Reject invalid snapshots before starting a worker.
        self.last_metrics = {}
        history = bounded_messages(messages, **conversation_budget(self.options), preserve_cache_boundary=True)
        yield from self._request('chat', cancel, messages=history, output_format='idle_plan',
                                 argument_catalog=catalog, enabled_actions=actions,
                                 **({'selected_operation': pinned_operation(actions)}
                                    if pinned_operation(actions) is not None else {}))

    def _stream_draft_editor(self, model, messages, cancel, output_format, **arguments):
        if model != self.model_id:
            raise LocalServiceError('The selected model is unavailable.')
        self.last_metrics = {}
        history = bounded_messages(messages, **conversation_budget(self.options), preserve_cache_boundary=True)
        if history != messages:
            raise LocalServiceError('The complete numbered draft and evidence must fit in the editing context.')
        yield from self._request('chat', cancel, messages=history, output_format=output_format, **arguments)

    def stream_draft_operation(self, model, messages, cancel, group_count):
        from .draft_target_edits import operation_grammar
        operation_grammar(group_count)
        yield from self._stream_draft_editor(model, messages, cancel, 'draft_edit_operation', group_count=group_count)

    def stream_draft_removals(self, model, messages, cancel, group_count):
        from .draft_target_edits import removal_grammar
        removal_grammar(group_count)
        yield from self._stream_draft_editor(model, messages, cancel, 'draft_remove_groups', group_count=group_count)

    def stream_draft_edits(self, model, messages, cancel):
        yield from self._stream_draft_editor(model, messages, cancel, 'draft_target_edits')

    def stream_goal_assessment(self, model, messages, cancel, choices, evidence_ids):
        from .goal_review import grammar
        grammar(choices, evidence_ids)
        yield from self._stream_draft_editor(model, messages, cancel, 'goal_assessment',
                                            goal_choices=choices, goal_evidence_ids=evidence_ids)

    def stream_conversation(self, model: str, messages: list[dict], cancel: threading.Event) -> Iterator[str]:
        """Decode a reply or one tool envelope through a fixed local grammar."""
        if model != self.model_id:
            raise LocalServiceError("Choose the locally prepared profile matching the selected model variant.")
        self.last_metrics = {}
        history = bounded_messages(messages, **conversation_budget(self.options), preserve_cache_boundary=True)
        yield from self._request("chat", cancel, messages=history, output_format="conversation_tool")

    def stream_route(self, model: str, messages: list[dict], cancel: threading.Event, actions=None) -> Iterator[str]:
        """Select a fixed action name without persona prose or executable output."""
        if model != self.model_id:
            raise LocalServiceError("Choose the locally prepared profile matching the selected model variant.")
        self.last_metrics = {}
        from .operation_routes import enabled_route_choices
        names = sorted(enabled_route_choices(actions)) if actions is not None else None
        history = bounded_messages(messages, **conversation_budget(self.options))
        yield from self._request("chat", cancel, messages=history, output_format="conversation_route", enabled_actions=names)

    def stream_requirements(self, model, messages, cancel, actions, *, quotes_only=False):
        """Experimental advisory requirement extraction; never dispatches actions."""
        if type(quotes_only) is not bool:
            raise ValueError('quotes_only must be a boolean.')
        if model != self.model_id:
            raise LocalServiceError('The selected model is unavailable.')
        from .conversation_tools import _enabled
        self.last_metrics={}
        history=bounded_messages(messages,**conversation_budget(self.options))
        yield from self._request('chat',cancel,messages=history,
            output_format='conversation_goal_quotes' if quotes_only else 'conversation_requirements',enabled_actions=sorted(_enabled(actions)))

    def stream_route_label(self, model, messages, cancel, actions=None, *, style='symbol'):
        """Diagnostic fixed-label selection; the caller validates the mapping."""
        if model != self.model_id:
            raise LocalServiceError('The selected model is unavailable.')
        from .conversation_tools import _enabled
        names = sorted(_enabled(actions)) if actions is not None else None
        from .route_labels import label_catalog
        label_catalog(names,style=style)
        self.last_metrics = {}
        history = bounded_messages(messages, **conversation_budget(self.options))
        yield from self._request('chat', cancel, messages=history,
                                 output_format='conversation_route_label', enabled_actions=names,route_label_style=style)

    def stream_route_function(self, model, messages, cancel, actions=None):
        """Diagnostic native-template function choice, never a dispatched call."""
        if model != self.model_id:
            raise LocalServiceError('The selected model is unavailable.')
        from .conversation_tools import _enabled
        names = sorted(_enabled(actions)) if actions is not None else None
        self.last_metrics = {}
        history = bounded_messages(messages, **conversation_budget(self.options))
        yield from self._request('chat', cancel, messages=history,
                                 output_format='conversation_route_function', enabled_actions=names)

    def stream_native_conversation(self, model, messages, cancel, actions, *, catalog=None, completed_calls=None):
        """Experimental one-pass native function envelope or ordinary prose."""
        if model != self.model_id:
            raise LocalServiceError('The selected model is unavailable.')
        from .conversation_tools import _enabled
        names = sorted(_enabled(actions))
        if catalog is not None:
            from .tool_grounding import validate_catalog, available_route_actions
            catalog = validate_catalog(catalog)
            names = available_route_actions(names, catalog)
        self.last_metrics = {}
        history = bounded_messages(messages, **conversation_budget(self.options), preserve_tool_metadata=True)
        if completed_calls is not None:
            from .native_conversation import native_observation_history
            history = native_observation_history(history, completed_calls,
                max_chars=conversation_budget(self.options)['max_chars'])
        yield from self._request('chat', cancel, messages=history,
                                 output_format='native_conversation', enabled_actions=names, argument_catalog=catalog)

    def stream_tool(self, model: str, messages: list[dict], cancel: threading.Event, action: str, *, catalog=None, operation=None, allow_reconsider=False) -> Iterator[str]:
        from .conversation_tools import CONVERSATION_ACTIONS
        from .operation_routes import validate_selected_operation
        if model != self.model_id or action not in CONVERSATION_ACTIONS:
            raise LocalServiceError('The selected model or tool is unavailable.')
        validate_selected_operation(action, operation)
        if type(allow_reconsider) is not bool:
            raise ValueError('allow_reconsider must be a boolean.')
        self.last_metrics = {}
        if catalog is not None:
            from .tool_grounding import validate_catalog
            catalog=validate_catalog(catalog)
        history = bounded_messages(messages, **conversation_budget(self.options))
        yield from self._request('chat', cancel, messages=history,
                                 output_format='conversation_selected_tool', selected_action=action, argument_catalog=catalog,
                                 **({'selected_operation': operation} if operation is not None else {}),
                                 **({'allow_reconsider': True} if allow_reconsider else {}))

    def stream_route_summary(self, model: str, messages: list[dict], cancel: threading.Event, actions=None, *, allow_unavailable=False) -> Iterator[str]:
        """Select an intent and action label without dispatching a tool."""
        if model != self.model_id:
            raise LocalServiceError('The selected model is unavailable.')
        from .conversation_tools import _enabled
        names = sorted(_enabled(actions)) if actions is not None else None
        self.last_metrics = {}
        history = bounded_messages(messages, **conversation_budget(self.options))
        yield from self._request('chat', cancel, messages=history,
                                 output_format='conversation_route_summary', enabled_actions=names,
                                 allow_unavailable=bool(allow_unavailable))

    def stream_reply(self, model: str, messages: list[dict], cancel: threading.Event) -> Iterator[str]:
        if model != self.model_id:
            raise LocalServiceError('The selected model is unavailable.')
        self.last_metrics = {}
        history = bounded_messages(messages, **conversation_budget(self.options), preserve_cache_boundary=True)
        yield from self._request('chat', cancel, messages=history, output_format='conversation_reply')

    def unload(self, model: str = PROFILE_ID) -> None:
        self.close()

    def close(self) -> None:
        self.cancel()
        with self._lock:
            process, self._process = self._process, None
            if process and process.poll() is None:
                try:
                    process.stdin.write('{"command":"close"}\n')
                    process.stdin.flush()
                    process.wait(timeout=8)
                except (OSError, subprocess.TimeoutExpired):
                    process.terminate()
                    process.wait(timeout=5)
            if process:
                for stream in (process.stdin, process.stdout):
                    if stream:
                        try:
                            stream.close()
                        except OSError:
                            # Windows can report EINVAL while flushing a pipe
                            # whose worker has already exited. Cleanup is final.
                            pass
            if self._log:
                self._log.close()
                self._log = None
            self._loaded_shape = None
            self._worker_shape = None


class _NativeBridge:
    def __init__(self, runtime: Path):
        self.dll = ctypes.CDLL(str(runtime / "pandora-agent.dll"))
        signatures = {
            "pa_error": ([], ctypes.c_char_p),
            "pa_open": ([ctypes.c_wchar_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_int], ctypes.c_int),
            "pa_layers": ([], ctypes.c_int), "pa_hidden": ([], ctypes.c_int),
            "pa_reused_tokens": ([], ctypes.c_int), "pa_save_prefix": ([], ctypes.c_int),
            "pa_close": ([], None), "pa_cancel": ([], None), "pa_reset_cancel": ([], None),
            "pa_vector": ([ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int, ctypes.c_int], ctypes.c_int),
            "pa_begin": ([ctypes.c_char_p, ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_uint], ctypes.c_int),
            "pa_next": ([ctypes.c_void_p, ctypes.c_int], ctypes.c_int),
            "pa_metadata": ([ctypes.c_char_p, ctypes.c_void_p, ctypes.c_int], ctypes.c_int),
        }
        for name, (args, result) in signatures.items():
            function = getattr(self.dll, name)
            function.argtypes, function.restype = args, result
        # Older installed bridges remain usable for ordinary chat. Planning
        # fails explicitly until the staged grammar bridge has been installed.
        if hasattr(self.dll, 'pa_begin_grammar'):
            self.dll.pa_begin_grammar.argtypes = signatures['pa_begin'][0] + [ctypes.c_char_p]
            self.dll.pa_begin_grammar.restype = ctypes.c_int
        for name, args, result in (
                ('pa_save_prefix_slot', [ctypes.c_int], ctypes.c_int),
                ('pa_prefix_slot_tokens', [ctypes.c_int], ctypes.c_int),
                ('pa_set_threads', [ctypes.c_int, ctypes.c_int], ctypes.c_int),
                ('pa_prefix_cache_bytes', [], ctypes.c_size_t)):
            if hasattr(self.dll, name):
                function = getattr(self.dll, name)
                function.argtypes, function.restype = args, result
        if hasattr(self.dll, 'pa_prefix_cache_slots'):
            self.dll.pa_prefix_cache_slots.argtypes = []
            self.dll.pa_prefix_cache_slots.restype = ctypes.c_int

    def check(self, code):
        if code == -1:
            raise LocalServiceError(self.dll.pa_error().decode("utf-8", "replace"))
        return code


def _render_template(template_path: Path, messages: list[dict], thinking: bool, *, tools=None) -> str:
    from jinja2.sandbox import ImmutableSandboxedEnvironment
    from jinja2 import TemplateError
    def fail(message):
        raise TemplateError(message)
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                       extensions=["jinja2.ext.loopcontrols"])
    env.globals["raise_exception"] = fail
    template = env.from_string(template_path.read_text(encoding="utf-8"))
    return template.render(messages=messages, tools=tools, add_generation_prompt=True,
                           enable_thinking=thinking, bos_token="", eos_token="<|im_end|>")


def _render_prefix(template: Path, messages: list[dict], thinking: bool, full_prompt: str | None = None, *, tools=None) -> bytes | None:
    """Render a message boundary, then require byte-exact prefix compatibility.

    No heuristic token/KV truncation: the official template may condition earlier
    messages on the last user turn, so a mismatch simply skips the optimization.
    """
    sentinel = "__PANDORA_SYSTEM_PREFILL_SENTINEL__"
    rendered = _render_template(template, [*messages, {"role": "user", "content": sentinel}], thinking,
                                **({'tools': tools} if tools is not None else {}))
    separator = "<|im_start|>user\n" + sentinel
    if separator not in rendered:
        return None
    prefix = rendered.split(separator, 1)[0]
    if not prefix or (full_prompt is not None and not full_prompt.startswith(prefix)):
        return None
    return prefix.encode("utf-8")


def _system_prefix_slot(dll, warmed, key, output_format, idle_planning):
    """Select an exact system snapshot; insertion order tracks recent requests.

    Native byte-budget eviction is authoritative. Older installed bridges keep
    their original fixed slots until explicitly rebuilt.
    """
    multi = hasattr(dll, 'pa_save_prefix_slot')
    slots = int(dll.pa_prefix_cache_slots()) if hasattr(dll, 'pa_prefix_cache_slots') else 3
    if hasattr(dll, 'pa_prefix_slot_tokens'):
        for slot in list(warmed):
            if not dll.pa_prefix_slot_tokens(slot):
                warmed.pop(slot)
    route = output_format in {'conversation_route', 'conversation_route_summary', 'conversation_requirements', 'conversation_goal_quotes',
                             'conversation_route_label', 'conversation_route_function'}
    arguments = output_format == 'conversation_selected_tool'
    slot = int(idle_planning) if multi else 0
    if multi and slots > 5 and (route or arguments):
        candidates = range(3, slots)
        slot = next((s for s in candidates if warmed.get(s) == key), None)
        if slot is None:
            slot = next((s for s in candidates if s not in warmed), None)
        if slot is None:
            slot = next(s for s in warmed if s in candidates)
    elif multi and slots >= 5:
        if route: slot = 3
        elif arguments: slot = 4
    hit = warmed.get(slot) == key
    if hit:
        warmed[slot] = warmed.pop(slot)
    return slot, hit


class _ThinkingFilter:
    """Withhold reasoning and delimiters even when split across token chunks."""
    def __init__(self, thinking: bool):
        self.hidden = thinking
        self.buffer = ""

    def feed(self, value: str, final=False) -> str:
        self.buffer += value
        output = []
        while self.buffer:
            markers = ('<think>', '</think>')
            found = [(self.buffer.find(marker), marker) for marker in markers if marker in self.buffer]
            if found:
                index, marker = min(found)
                if not self.hidden:
                    output.append(self.buffer[:index])
                self.buffer = self.buffer[index + len(marker):]
                self.hidden = marker == '<think>'
                continue
            keep = 0
            if not final:
                for marker in markers:
                    for size in range(1, min(len(marker), len(self.buffer) + 1)):
                        if self.buffer.endswith(marker[:size]):
                            keep = max(keep, size)
            text, self.buffer = (self.buffer[:-keep], self.buffer[-keep:]) if keep else (self.buffer, "")
            if not self.hidden:
                output.append(text)
            break
        return "".join(output)


def _worker(base_path: Path, runtime_path: Path) -> None:
    from .offline import enforce_offline
    enforce_offline()
    import numpy as np
    from .agent_steering_assets import load_directions, resolve_profile
    native = _NativeBridge(runtime_path)
    pending = queue.Queue()
    active = {"id": None}
    cancelled_ids = set()
    cancellation = threading.Event()
    def emit(event, request_id, **data):
        print(json.dumps({"event": event, "id": request_id, **data}, ensure_ascii=False), flush=True)
    def read_commands():
        try:
            for line in sys.stdin:
                request = json.loads(line)
                if request.get("command") == "cancel":
                    cancelled_ids.add(request.get("id"))
                    if request.get("id") == active["id"]:
                        cancellation.set()
                        native.dll.pa_cancel()
                else:
                    pending.put(request)
        finally:
            cancellation.set()
            native.dll.pa_cancel()
            pending.put({"command": "close"})
    threading.Thread(target=read_commands, daemon=True).start()
    profile = directions = None
    coefficients = None
    warmed_systems = {}
    gpu_before = None
    try:
        while True:
            request = pending.get()
            if request.get("command") == "close":
                return
            request_id = request["id"]
            cancellation.clear()
            native.dll.pa_reset_cancel()
            active["id"] = request_id
            if request_id in cancelled_ids:
                cancelled_ids.discard(request_id)
                emit("done", request_id)
                active["id"] = None
                continue
            started = time.perf_counter()
            metrics = {}
            options = None
            request_scope = ExitStack()
            try:
                # ContextVars do not cross process boundaries. Reconstruct this
                # request's allowlisted snapshot before building any grammar;
                # a later settings edit must not change an in-flight contract.
                from .limits_policy import limit_scope
                request_scope.enter_context(limit_scope(request.get('character_limit_policy', {})))
                options = _checked_options(request["options"])
                output_format = request.get('output_format')
                if output_format not in (None, 'idle_plan', 'draft_goal_review', 'draft_target_edits', 'draft_edit_operation', 'draft_remove_groups', 'goal_assessment', 'conversation_tool', 'conversation_route',
                                          'conversation_selected_tool', 'conversation_reply', 'conversation_route_summary', 'conversation_route_label', 'conversation_route_function', 'native_conversation', 'conversation_requirements', 'conversation_goal_quotes', 'peer_work'):
                    raise LocalServiceError('Unknown native output format.')
                constrained = output_format is not None
                idle_planning = output_format == 'idle_plan'
                think_before_action = constrained and options['enable_thinking'] and (
                    output_format in {'idle_plan', 'peer_work', 'conversation_reply'}
                    or request.get('planning_turn') is True)
                if constrained:
                    if not hasattr(native.dll, 'pa_begin_grammar'):
                        raise LocalServiceError('The native grammar bridge is not installed; rebuild the local bridge before using constrained planning or conversation tools.')
                    unlimited_output = options['max_tokens'] == 0
                    options = dict(options, enable_thinking=think_before_action)
                    if output_format in {'conversation_route', 'conversation_route_label', 'draft_edit_operation'}:
                        options = dict(options, max_tokens=160, temperature=0.)
                    elif output_format == 'draft_remove_groups':
                        options = dict(options, max_tokens=960, temperature=0.)
                    elif output_format == 'goal_assessment':
                        # Respect the configured generation/context budget. A
                        # goal-only output cap could cut otherwise valid text.
                        options = dict(options, temperature=0.)
                    elif output_format == 'conversation_route_summary':
                        # The shared handoff contract sets its text allowance.
                        # Respect configured output/context budgets rather than
                        # silently truncating a valid longer description.
                        options = dict(options, temperature=0.)
                    elif output_format == 'conversation_route_function':
                        options = dict(options, max_tokens=320, temperature=0.)
                    elif output_format == 'conversation_requirements':
                        options = dict(options, max_tokens=3840, temperature=0.)
                    elif output_format == 'conversation_goal_quotes':
                        options = dict(options, max_tokens=2560, temperature=0.)
                    elif output_format in {'draft_goal_review', 'draft_target_edits'}:
                        options = dict(options, temperature=0.)
                    if unlimited_output:
                        options['max_tokens'] = 0
                metrics.update(agent_model_variant=options["model_variant"],
                               agent_gpu_layers=options["gpu_layers"],
                               agent_cpu_threads=options["num_threads"],
                               agent_batch_threads=options["num_threads_batch"])
                if profile is None:
                    candidate = resolve_profile(base_path / "profile.json", full_verify=True)
                    _check_profile_variant(candidate, options)
                    directions = load_directions(candidate)
                    if options["gpu_layers"]:
                        gpu_before = _gpu_memory_snapshot()
                        _check_gpu_reserve(gpu_before, gpu_before, options, before_load=True,
                                           allocation_estimate=_estimate_gpu_allocation(candidate, options))
                    try:
                        native.check(native.dll.pa_open(str(runtime_path), os.fsencode(candidate["model"]["path"]),
                                                       options["gpu_layers"], options["num_threads"], options["context_size"]))
                        if options["gpu_layers"]:
                            metrics.update(_check_gpu_reserve(gpu_before, _gpu_memory_snapshot(), options))
                    except Exception:
                        native.dll.pa_close()
                        raise
                    # llama_model_n_layer reports effective decoder layers,
                    # excluding the additional next-token/MTP head in GGUF.
                    model_meta = candidate["model"]
                    effective_layers = model_meta.get("main_block_count", model_meta["block_count"]
                                                       - model_meta.get("nextn_predict_layers", 0))
                    if (native.dll.pa_layers(), native.dll.pa_hidden()) != (effective_layers, model_meta["embedding_length"]):
                        native.dll.pa_close()
                        raise LocalServiceError("Loaded model dimensions differ from the pinned local profile.")
                    profile = candidate
                    metrics["agent_load_seconds"] = time.perf_counter() - started
                doses = (options["steering_l14"], options["steering_l13"])
                if doses != coefficients:
                    if doses == (0, 0):
                        native.check(native.dll.pa_vector(None, 0, 0, 0))
                    else:
                        vector = np.zeros((native.dll.pa_layers() - 1, native.dll.pa_hidden()), dtype=np.float32)
                        vector[13] = directions["l14_n8949"] * doses[0]
                        vector[12] = directions["l13_n7956"] * doses[1]
                        native.check(native.dll.pa_vector(vector.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                                                         vector.size, 13, 14))
                    coefficients = doses
                    warmed_systems.clear()
                if hasattr(native.dll, 'pa_set_threads'):
                    native.check(native.dll.pa_set_threads(options['num_threads'], options['num_threads_batch']))
                elif options['num_threads_batch'] != options['num_threads']:
                    raise LocalServiceError('The installed native bridge does not support separate batch threads.')
                if options["gpu_layers"]:
                    metrics.update(_check_gpu_reserve(gpu_before, _gpu_memory_snapshot(), options))
                emit("loaded", request_id)
                template = profile.get("chat_template", {}).get("path")
                if not template:
                    raise LocalServiceError("The cached profile is missing its pinned chat template. Re-run explicit asset setup.")
                warming_context = request['command'] == 'warm_context'
                template_options = {}
                if output_format == 'conversation_route_function':
                    from .native_tool_route import route_functions
                    template_options['tools'] = route_functions(request.get('enabled_actions'))
                elif output_format == 'native_conversation':
                    from .native_conversation import native_functions
                    template_options['tools'] = native_functions(request.get('enabled_actions'))
                prompt = None if request['command'] in {'warm', 'warm_context'} else _render_template(
                    Path(template), request['messages'], options['enable_thinking'], **template_options)
                system_prompt = request.get("system_prompt") if request["command"] == "warm" else next(
                    (message["content"] for message in request["messages"] if message["role"] == "system"), None)
                multi_cache = hasattr(native.dll, 'pa_save_prefix_slot')
                system_key = (system_prompt, options['enable_thinking'])
                if template_options:
                    system_key += (json.dumps(template_options, sort_keys=True, ensure_ascii=False),)
                system_slot, system_hit = _system_prefix_slot(native.dll, warmed_systems, system_key,
                                                              output_format, idle_planning)
                metrics['agent_system_cache_hit'] = bool(system_prompt and system_hit)
                metrics['agent_system_cache_slot'] = system_slot
                if system_prompt and not system_hit and not cancellation.is_set():
                    prefix = _render_prefix(Path(template), [{'role': 'system', 'content': system_prompt}],
                                            options['enable_thinking'], prompt, **template_options)
                    prefill_started = time.perf_counter()
                    if prefix:
                        count = native.check(native.dll.pa_begin(prefix, len(prefix), options["temperature"],
                                                                 options["top_p"], options["top_k"], 42))
                        if count != -2 and not cancellation.is_set():
                            if options["gpu_layers"]:
                                metrics.update(_check_gpu_reserve(gpu_before, _gpu_memory_snapshot(), options))
                            saved = native.check(native.dll.pa_save_prefix_slot(system_slot) if multi_cache else native.dll.pa_save_prefix())
                            warmed_systems.pop(system_slot, None)
                            if saved == 1:
                                warmed_systems[system_slot] = system_key
                    metrics["agent_prefill_seconds"] = time.perf_counter() - prefill_started
                if request["command"] == "warm" or cancellation.is_set():
                    metrics["agent_warmup_seconds"] = time.perf_counter() - started
                    emit("metrics", request_id, metrics=metrics)
                    emit("done", request_id)
                    continue
                # Preserve an exact state immediately before volatile state and
                # the current query. The GUI marks this boundary explicitly.
                # Chat and reflection retain separate systems; only chat uses
                # the third slot. The global byte budget may evict any snapshot.
                if multi_cache and not idle_planning:
                    boundary = next((index for index, message in enumerate(request['messages'])
                                     if message.get('cache_boundary') is True), None)
                    if boundary is None and warming_context:
                        boundary = len(request['messages'])
                    if boundary is not None and boundary > 1:
                        prefix = _render_prefix(Path(template), request['messages'][:boundary],
                                                options['enable_thinking'], prompt, **template_options)
                        if prefix and not cancellation.is_set():
                            prefill_started = time.perf_counter()
                            count = native.check(native.dll.pa_begin(prefix, len(prefix), options['temperature'],
                                                                     options['top_p'], options['top_k'], 42))
                            metrics['agent_history_reused_tokens'] = native.dll.pa_reused_tokens()
                            if count != -2 and not cancellation.is_set():
                                native.check(native.dll.pa_save_prefix_slot(2))
                                metrics['agent_history_prefix_tokens'] = count
                            metrics['agent_history_prefill_seconds'] = time.perf_counter() - prefill_started
                            if count == -2 or cancellation.is_set():
                                emit('metrics', request_id, metrics=metrics)
                                emit('done', request_id)
                                continue
                if multi_cache:
                    metrics['agent_prefix_cache_bytes'] = native.dll.pa_prefix_cache_bytes()
                if warming_context:
                    metrics['agent_warmup_seconds'] = time.perf_counter() - started
                    emit('metrics', request_id, metrics=metrics)
                    emit('done', request_id)
                    continue
                encoded = prompt.encode("utf-8")
                prompt_started = time.perf_counter()
                args = (encoded, len(encoded), options["temperature"], options["top_p"], options["top_k"], 42)
                if constrained:
                    if output_format == 'peer_work':
                        from .peer_work_protocol import work_grammar
                        grammar = work_grammar()
                    elif output_format == 'conversation_route':
                        from .conversation_router import route_grammar
                        grammar = route_grammar(request.get('enabled_actions'))
                    elif output_format == 'conversation_route_label':
                        from .route_labels import route_label_grammar
                        grammar = route_label_grammar(request.get('enabled_actions'),style=request.get('route_label_style','symbol'))
                    elif output_format == 'conversation_route_function':
                        from .native_tool_route import native_route_grammar
                        grammar = native_route_grammar(request.get('enabled_actions'))
                    elif output_format == 'native_conversation':
                        from .native_conversation import native_conversation_grammar
                        grammar = native_conversation_grammar(request.get('enabled_actions'), request.get('argument_catalog'))
                    elif output_format == 'conversation_route_summary':
                        from .conversation_router import route_summary_grammar
                        grammar = route_summary_grammar(request.get('enabled_actions'),
                            allow_unavailable=request.get('allow_unavailable') is True)
                    elif output_format == 'conversation_requirements':
                        from .task_requirements import requirements_grammar
                        grammar = requirements_grammar(request.get('enabled_actions'))
                    elif output_format == 'draft_goal_review':
                        from .draft_goal_review import review_grammar
                        grammar = review_grammar(request.get('criteria_count'), request.get('passage_count'))
                    elif output_format == 'draft_target_edits':
                        from .draft_target_edits import edit_grammar
                        grammar = edit_grammar()
                    elif output_format == 'draft_edit_operation':
                        from .draft_target_edits import operation_grammar
                        grammar = operation_grammar(request.get('group_count'))
                    elif output_format == 'draft_remove_groups':
                        from .draft_target_edits import removal_grammar
                        grammar = removal_grammar(request.get('group_count'))
                    elif output_format == 'goal_assessment':
                        from .goal_review import grammar as goal_grammar
                        grammar = goal_grammar(request.get('goal_choices'), request.get('goal_evidence_ids'))
                    elif output_format == 'conversation_goal_quotes':
                        from .task_requirements import goal_quotes_grammar
                        grammar = goal_quotes_grammar()
                    elif output_format == 'conversation_selected_tool':
                        from .conversation_grammar import selected_tool_grammar
                        grammar = selected_tool_grammar(request.get('selected_action'),request.get('argument_catalog'),
                                                        operation=request.get('selected_operation'),
                                                        allow_reconsider=request.get('allow_reconsider', False))
                    elif output_format == 'conversation_reply':
                        from .conversation_grammar import REPLY_GRAMMAR as grammar
                    elif idle_planning:
                        from .reflection_grammar import IDLE_PLAN_GRAMMAR as grammar
                        if request.get('argument_catalog') is not None:
                            from .reflection_grammar import grounded_idle_grammar
                            grammar = grounded_idle_grammar(request['argument_catalog'], request.get('enabled_actions'),
                                                            operation=request.get('selected_operation'))
                    else:
                        from .conversation_grammar import CONVERSATION_TOOL_GRAMMAR as grammar
                    if think_before_action:
                        def check_reasoning_gpu():
                            metrics.update(_check_gpu_reserve(gpu_before, _gpu_memory_snapshot(), options))
                        continued = _planning_prefix(native, args, options, request, cancellation, metrics,
                                                     check_reasoning_gpu if options['gpu_layers'] else None)
                        if continued is None or cancellation.is_set():
                            emit('done', request_id)
                            continue
                        args = (continued, len(continued), *args[2:])
                    count = native.check(native.dll.pa_begin_grammar(*args, grammar.encode('utf-8')))
                    metrics['agent_output_format'] = output_format
                else:
                    count = native.check(native.dll.pa_begin(*args))
                metrics["agent_prompt_eval_seconds"] = time.perf_counter() - prompt_started
                if count == -2 or cancellation.is_set():
                    emit("done", request_id)
                    continue
                # Character limits are only a first bound. The native tokenizer
                # provides the actual prompt count, including chat framing.
                # Reserve the full configured output before emitting any delta;
                # a partial tool envelope or spoken answer is not a success.
                metrics["agent_prompt_tokens"] = count
                prediction_limit = _prediction_limit(count, options, request)
                metrics["agent_prediction_limit_tokens"] = prediction_limit
                if options["gpu_layers"]:
                    metrics.update(_check_gpu_reserve(gpu_before, _gpu_memory_snapshot(), options))
                metrics["agent_reused_prefix_tokens"] = native.dll.pa_reused_tokens()
                # Tool consumers close their stream as soon as a complete,
                # validated object arrives. Publish preparation evidence before
                # the first delta so those callers retain cache/prefill metrics.
                emit("metrics", request_id, metrics=metrics)
                buffer = ctypes.create_string_buffer(32768)
                decoder = codecs.getincrementaldecoder("utf-8")("replace")
                filtering = _ThinkingFilter(options["enable_thinking"] and not think_before_action)
                generated = 0
                finished = False
                generation_started = time.perf_counter()
                for _ in range(prediction_limit):
                    if cancellation.is_set():
                        finished = True
                        break
                    size = native.check(native.dll.pa_next(buffer, len(buffer)))
                    if size in (0, -2):
                        finished = True
                        break
                    if size == -3:
                        break
                    generated += 1
                    if options["gpu_layers"] and (generated == 1 or generated % 32 == 0):
                        metrics.update(_check_gpu_reserve(gpu_before, _gpu_memory_snapshot(), options))
                    decoded = decoder.decode(buffer.raw[:size])
                    text = decoded if constrained and output_format != 'conversation_reply' else filtering.feed(decoded)
                    if text:
                        metrics.setdefault("agent_first_token_seconds", time.perf_counter() - started)
                        emit("delta", request_id, text=text)
                if not cancellation.is_set():
                    if options["gpu_layers"]:
                        metrics.update(_check_gpu_reserve(gpu_before, _gpu_memory_snapshot(), options))
                    decoded = decoder.decode(b"", final=True)
                    tail = decoded if constrained and output_format != 'conversation_reply' else filtering.feed(decoded, final=True)
                    if tail:
                        emit("delta", request_id, text=tail)
                metrics.update(agent_output_tokens=generated,
                               agent_generation_seconds=time.perf_counter() - generation_started,
                               agent_total_seconds=time.perf_counter() - started)
                if generated > 1:
                    metrics["agent_tokens_per_second"] = generated / max(metrics["agent_generation_seconds"], 0.001)
                emit("metrics", request_id, metrics=metrics)
                if not finished and not cancellation.is_set():
                    raise NativeOutputLimitError("Local answer reached its token/context limit and is incomplete.")
                emit("done", request_id)
            except Exception as exc:
                if options and options["gpu_layers"] and not isinstance(exc, (NativeContextBudgetError, NativeOutputLimitError)):
                    # Destroy the process after a GPU failure, not only its
                    # tensors: CUDA context/pool allocations must be released
                    # before the voice worker needs that dedicated memory.
                    native.dll.pa_close()
                    emit("unloaded", request_id)
                    emit("error", request_id, error=str(exc), metrics=metrics, finish_reason='worker_error')
                    return
                emit("error", request_id, error=str(exc), metrics=metrics,
                     finish_reason=('length' if isinstance(exc, NativeOutputLimitError) else
                                    'context_capacity' if isinstance(exc, NativeContextBudgetError) else 'worker_error'))
            finally:
                request_scope.close()
                cancelled_ids.discard(request_id)
                active["id"] = None
    finally:
        native.dll.pa_close()


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[1] != "--worker":
        raise SystemExit("This module is the private native agent worker.")
    _worker(Path(sys.argv[2]), Path(sys.argv[3]))
