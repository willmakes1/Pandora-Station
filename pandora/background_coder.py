"""Resident CPU-only code proposer/reviewer using a fixed local model cache.

No model output reaches a shell or host API. This service returns unverified
source text; installation belongs to the existing skill update/test guard.
"""
import ctypes
import json
import os
from pathlib import Path
import secrets
import socket
import subprocess
import threading
import time

from .config import ROOT, DATA, SHARED_DATA
from .optional_integrations import external_cache_path
from .conversation import LlamaCppClient, bounded_messages, conversation_budget
from .coding_proposals import proposal_prompt
from .owned_process import OwnedProcessJob
from .platform_runtime import native_llama_server

CACHE = external_cache_path('', SHARED_DATA)
SERVER = (external_cache_path('tools/llama.cpp/llama-server.exe', SHARED_DATA / 'runtime/llama.cpp/llama-server.exe')
          if os.name == 'nt' else native_llama_server(SHARED_DATA))
MODEL = CACHE / 'models/llama-cpp/Nemotron-3-Super-120B-GGUF/Nemotron-3-Super-120B-Q4_K.gguf'
MODEL_BYTES = 69_910_021_216
MODEL_ID = 'pandora-background-code-super'
GIB = 1024**3
MIN_FREE_BYTES = 12 * GIB
CONTEXT = 65536
MAX_TOKENS = 0
REQUEST_SECONDS = 48 * 60 * 60


def available_memory():
    if os.name != 'nt':
        from .system_resources import system_resources
        available = system_resources().get('available_bytes_at_capture')
        if available is None:
            raise OSError('Available host memory could not be measured.')
        return available
    class MemoryStatus(ctypes.Structure):
        _fields_ = [('length', ctypes.c_ulong), ('load', ctypes.c_ulong)] + [
            (name, ctypes.c_ulonglong) for name in ('total','available','page_total','page_available',
                                                 'virtual_total','virtual_available','extended')]
    status = MemoryStatus(); status.length = ctypes.sizeof(status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        raise ctypes.WinError()
    return status.available


def cached_coder_status():
    try:
        cached = SERVER.is_file() and MODEL.is_file() and MODEL.stat().st_size == MODEL_BYTES
    except OSError:
        cached = False
    return {'model': MODEL_ID, 'cached': cached,
            'model_bytes': MODEL_BYTES, 'cpu_only': True, 'downloads_supported': False,
            'description': 'Slow background code, review and consultation; never a live-conversation model or host code executor.'}


def _messages(source, goal, *, review=False, consultation=False):
    from .expert_consultation import consultation_prompt
    prompt = consultation_prompt(source, goal) if consultation else proposal_prompt(source, goal, review=review)
    header, body = prompt.split('\n', 1)
    data = json.loads(body)
    requested_goal = data.pop('goal')
    # This hybrid model restores recurrent state at user-message boundaries.
    # A separate final goal permits a checkpoint after the unchanged source;
    # JSON field ordering within a single message alone did not improve reuse.
    messages = [{'role':'system','content':'Be accurate and concise.'},
                {'role':'user','content':header + '\n' + json.dumps(data, ensure_ascii=False, separators=(',', ':'))},
                {'role':'user','content':json.dumps({'goal': requested_goal}, ensure_ascii=False)}]
    # Do not truncate the current task or source to fit the model context.
    bounded = bounded_messages(messages, **conversation_budget({'context_size':CONTEXT,'max_tokens':MAX_TOKENS}))
    if bounded != messages:
        raise ValueError('The complete coding source/task does not fit; nothing was truncated.')
    return bounded


def server_command(server, model, port, key):
    return [str(server), '-m', str(model), '--offline', '--host', '127.0.0.1', '--port', str(port),
            '--alias', MODEL_ID, '--api-key', key, '--device', 'none', '-ngl', '0', '--no-kv-offload',
            '--no-repack', '-c', str(CONTEXT), '-t', '12', '-tb', '12', '-np', '1', '--cache-ram', '128',
            '--ctx-checkpoints', '1', '--threads-http', '2', '--fit', 'off', '--prio', '-1', '--reasoning', 'off', '-lv', '1']


def check_prompt_capacity(client, messages):
    """Use the owned server's actual template/tokenizer before any generation."""
    def read(path, payload, maximum):
        with client._open(path, payload) as response:
            body = response.read(maximum+1)
        if len(body) > maximum:
            raise ValueError('Background prompt preflight exceeded its response bound.')
        return json.loads(body)
    applied = read('/apply-template', {'model':MODEL_ID,'messages':messages,
        'chat_template_kwargs':{'enable_thinking':False}}, 4_000_000)
    prompt = applied.get('prompt') if isinstance(applied, dict) else None
    if not isinstance(prompt, str) or not prompt or len(prompt) > 1_000_000:
        raise ValueError('Background server returned an invalid rendered prompt.')
    result = read('/tokenize', {'content':prompt,'add_special':True,'parse_special':True}, 4_000_000)
    tokens = result.get('tokens') if isinstance(result, dict) else None
    if not isinstance(tokens, list) or not tokens or any(type(token) is not int or token < 0 for token in tokens):
        raise ValueError('Background server returned invalid prompt tokens.')
    if len(tokens) + (MAX_TOKENS or 512) + 32 > CONTEXT:
        raise ValueError('The complete coding source/task does not fit with its reserved output; nothing was truncated.')
    return len(tokens)


class BackgroundCoder:
    def __init__(self):
        self._lock = threading.RLock()
        self._request_lock = threading.Lock()
        self._stop = threading.Event()
        self._process = self._job = self._monitor = self._client = None
        self._request_cancel = None
        self._resource_error = None
        self._minimum_free = None

    def _check(self, cancel):
        if self._resource_error:
            raise RuntimeError(self._resource_error)
        if self._stop.is_set() or cancel.is_set():
            raise RuntimeError('Background coding was cancelled.')

    def _monitor_memory(self, process):
        while not self._stop.wait(2):
            with self._lock:
                if self._process is not process:
                    return
            if process.poll() is not None:
                return
            try:
                free = available_memory()
                self._minimum_free = free if self._minimum_free is None else min(free, self._minimum_free)
                if free < MIN_FREE_BYTES:
                    raise RuntimeError('Background coder stopped: less than12GiB physical RAM remains.')
            except Exception as exc:
                with self._lock:
                    if self._process is not process:
                        return
                    self._resource_error = str(exc)
                    self.stop()
                return

    def prepare(self, cancel):
        self._check(cancel)
        with self._lock:
            if self._process is not None and self._process.poll() is None and self._client is not None:
                return {'resident_reused': True, 'load_seconds': 0.}
            if self._process is not None and self._process.poll() is not None:
                if self._job is not None: self._job.close()
                self._process = self._job = self._client = None
        if not cached_coder_status()['cached']:
            raise RuntimeError('The fixed background model/runtime is not cached. No download attempted.')
        free = available_memory()
        if free < MODEL_BYTES + 28 * GIB:
            raise RuntimeError('Background coder needs its cached weight size plus28GiB free physical RAM to load.')
        self._minimum_free = free
        with socket.socket() as probe:
            probe.bind(('127.0.0.1', 0)); port = probe.getsockname()[1]
        key = secrets.token_hex(24)
        endpoint = f'http://127.0.0.1:{port}'
        command = server_command(SERVER, MODEL, port, key)
        started = time.perf_counter()
        with self._lock:
            self._check(cancel)
            process = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0) | getattr(subprocess, 'BELOW_NORMAL_PRIORITY_CLASS', 0),
                start_new_session=os.name != 'nt',
                env=dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', CUDA_VISIBLE_DEVICES=''))
            self._process = process
            try:
                self._job = OwnedProcessJob(process)
            except Exception:
                process.terminate(); process.wait(timeout=8)
                self._process = None
                raise
            self._monitor = threading.Thread(target=self._monitor_memory, args=(process,), name='Pandora coding RAM monitor', daemon=True)
            self._monitor.start()
        probe_client = LlamaCppClient(endpoint, api_key=key, timeout=1.)
        try:
            deadline = started + REQUEST_SECONDS
            while time.perf_counter() < deadline:
                self._check(cancel)
                if process.poll() is not None:
                    raise RuntimeError(f'Background model process exited ({process.returncode}).')
                try:
                    models = probe_client.models()
                    if MODEL_ID in models:
                        break
                except Exception:
                    pass
                if cancel.wait(.2): self._check(cancel)
            else:
                raise TimeoutError('Cached background coder did not load within 48 hours.')
            self._check(cancel)
            client = LlamaCppClient(endpoint, api_key=key, timeout=REQUEST_SECONDS,
                context_size=CONTEXT, temperature=0., enable_thinking=False, max_tokens=MAX_TOKENS)
            with self._lock:
                self._check(cancel)
                self._client = client
            return {'resident_reused': False, 'load_seconds': time.perf_counter()-started}
        except Exception:
            self.close()
            raise

    def propose(self, source, goal, cancel):
        return self._generate(source, goal, cancel, review=False)

    def review(self, source, goal, cancel):
        return self._generate(source, goal, cancel, review=True)

    def consult(self, source, goal, cancel):
        return self._generate(source, goal, cancel, review=True, consultation=True)

    def plan(self, source, goal, cancel):
        return self._generate(source, goal, cancel, review=True, planning=True)

    def _generate(self, source, goal, cancel, *, review, consultation=False, planning=False):
        if planning:
            from .expert_planning import planning_messages
            messages = planning_messages(source)
        else:
            messages = _messages(source, goal, review=review, consultation=consultation)
        with self._request_lock:
            self._request_cancel = cancel
            started = time.perf_counter()
            try:
                metrics = self.prepare(cancel)
                self._check(cancel)
                metrics['preflight_prompt_tokens'] = check_prompt_capacity(self._client, messages)
                self._check(cancel)
                if planning:
                    from .task_requirements import requirements_grammar
                    stream = self._client._stream_chat(MODEL_ID, messages, cancel, grammar=requirements_grammar(source['actions']))
                elif consultation:
                    from .expert_consultation import consultation_grammar
                    stream = self._client._stream_chat(MODEL_ID, messages, cancel, grammar=consultation_grammar(source))
                else:
                    stream = self._client.stream_chat(MODEL_ID, messages, cancel)
                output = ''.join(stream).strip()
                self._check(cancel)
                if not review and output.startswith('```') and output.endswith('```'):
                    output = output.split('\n', 1)[1].rsplit('```', 1)[0].strip()
                if not output or len(output) > 262144:
                    raise ValueError('Background coder returned an empty or oversized proposal.')
                advice = None
                plan_json = None
                if planning:
                    from .expert_planning import validate_plan, render_plan
                    plan_json = output
                    output = render_plan(validate_plan(plan_json, source))
                if consultation:
                    from .expert_consultation import parse_advice, render_advice
                    advice = parse_advice(output, source)
                    output = render_advice(advice)
                metrics.update(self._client.last_metrics)
                metrics.update(total_seconds=time.perf_counter()-started, minimum_free_ram_bytes=self._minimum_free,
                               model=MODEL_ID, cpu_only=True, installed=False)
                return {'review' if review else 'code': output, 'metrics': metrics,
                        **({'plan_json': plan_json} if plan_json is not None else {}),
                        **({'advice': advice} if advice is not None else {})}
            finally:
                self._request_cancel = None

    def stop(self):
        """Non-blocking shutdown signal, safe while another thread is loading."""
        self._stop.set()
        with self._lock:
            if self._request_cancel is not None:
                self._request_cancel.set()
            if self._job is not None:
                self._job.close(); self._job = None
            elif self._process is not None and self._process.poll() is None:
                self._process.terminate()

    def close(self):
        self.stop()
        with self._lock:
            process, monitor = self._process, self._monitor
        if process is not None:
            try: process.wait(timeout=8)
            except subprocess.TimeoutExpired:
                process.kill(); process.wait(timeout=3)
        if monitor is not None and monitor is not threading.current_thread():
            monitor.join(timeout=3)
        with self._lock:
            self._process = self._monitor = self._client = None

    def status(self):
        with self._lock:
            return cached_coder_status() | {'resident': self._process is not None and self._process.poll() is None,
                'ready': self._client is not None,
                'closed': self._stop.is_set(), 'minimum_free_ram_bytes': self._minimum_free,
                'resource_error': self._resource_error}
