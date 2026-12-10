"""Resident, offline full-Omni process with Pandora's existing host tool validators.

The worker performs inference only. Model JSON has no execution authority;
the common conversation/idle/skill harness owns validation and dispatch.
"""
from __future__ import annotations

from collections import deque
import json
import os
from pathlib import Path
import queue
import subprocess
import threading
import time
import uuid

from .config import ROOT, DATA
from .conversation import (OllamaClient, LocalServiceError, MODEL_TIMEOUT,
                           validated_sampling, bounded_messages, conversation_budget, _object_schema)
from .generation_diagnostics import tracked_generation
from .harness_templates import compile_provider_request
from .omni_cache import MODEL_ID

PYTHON = ROOT / '.venv-omni' / 'Scripts' / 'python.exe'


def omni_runtime_options(settings):
    return dict(reasoning_gpu_device=settings.get('reasoning_gpu_device', 'auto'),
                speech_gpu_device=settings.get('speech_gpu_device', 'auto'),
                num_threads=settings.get('agent_native_threads', 8),
                context_size=settings.get('agent_context', 65536),
                temperature=settings.get('agent_temperature', 0.),
                top_p=settings.get('agent_top_p', .9), top_k=settings.get('agent_top_k', 20),
                max_tokens=settings.get('agent_max_tokens', 0),
                enable_thinking=settings.get('enable_thinking', False))


class OmniClient(OllamaClient):
    service_name = 'Pandora Omni'
    supports_images = True
    supports_operation_routes = True

    def __init__(self, *, reasoning_gpu_device='auto', speech_gpu_device='auto',
                 num_threads=8, context_size=65536, max_tokens=0, timeout=MODEL_TIMEOUT, **sampling):
        super().__init__(num_threads=num_threads, context_size=context_size, max_tokens=max_tokens,
                         timeout=timeout, model_id=MODEL_ID, **sampling)
        self._operation = threading.RLock()
        self._settings_lock = threading.RLock()
        self._process_lock = threading.RLock()
        self._process = None
        self._job = None
        self._launch_key = None
        self._events = None
        self._stderr = deque(maxlen=30)
        self.last_worker_failure = None
        self.reasoning_gpu_device = reasoning_gpu_device
        self.speech_gpu_device = speech_gpu_device
        self._metadata = {}
        self.configure(reasoning_gpu_device=reasoning_gpu_device, speech_gpu_device=speech_gpu_device)

    @property
    def options(self):
        return dict(self.sampling, num_threads=self.num_threads, enable_thinking=self.enable_thinking,
                    reasoning_gpu_device=self.reasoning_gpu_device, speech_gpu_device=self.speech_gpu_device)

    def configure(self, **changes):
        from .gpu_devices import validate_selector
        with self._settings_lock:
            unknown = set(changes) - set(self.options)
            if unknown:
                raise ValueError('Unknown Omni options: ' + ', '.join(sorted(unknown)))
            options = dict(self.options, **changes)
            for key in ('reasoning_gpu_device', 'speech_gpu_device'):
                validate_selector(options[key])
                if options[key] == 'cpu':
                    raise ValueError('The full Omni profile needs both configured GPUs.')
            if type(options['num_threads']) is not int or not 1 <= options['num_threads'] <= 64:
                raise ValueError('Invalid Omni CPU thread count.')
            if type(options['enable_thinking']) is not bool:
                raise ValueError('Enable reasoning must be a boolean.')
            self.sampling = validated_sampling(**{k: options[k] for k in self.sampling})
            self.sampling['context_size'] = min(self.sampling['context_size'], 65536)
            for key in ('num_threads', 'enable_thinking', 'reasoning_gpu_device', 'speech_gpu_device'):
                setattr(self, key, options[key])

    def _cache(self):
        from .cache import ModelCache
        return ModelCache().resolve(MODEL_ID)

    def _validate_model(self, model):
        if model != MODEL_ID:
            raise LocalServiceError('Choose the complete approved local Omni Instruct profile.')
        self._cache()
        if not PYTHON.is_file():
            raise LocalServiceError('The isolated Omni runtime is missing. Run scripts/setup_omni_runtime.py first.')
        try:
            manifest = json.loads((PYTHON.parent.parent / 'pandora-runtime.json').read_text(encoding='utf-8'))
            versions = manifest.get('versions', {})
            required = {'torch':'2.7.1+cu118', 'transformers':'4.57.3', 'bitsandbytes':'0.50.2',
                        'accelerate':'1.12.0', 'qwen-omni-utils':'0.0.9'}
            if any(versions.get(name) != version for name, version in required.items()):
                raise ValueError('Version mismatch')
        except (OSError, ValueError, AttributeError) as exc:
            raise LocalServiceError('Complete the pinned Omni runtime setup before selecting this suite.') from exc

    def models(self):
        return [MODEL_ID] if self.status()['ready'] else []

    def status(self):
        error = None
        try:
            self._validate_model(MODEL_ID)
        except (OSError, ValueError, RuntimeError) as exc:
            error = str(exc)
        resident = bool(self._process and self._process.poll() is None)
        return {'model': MODEL_ID, 'ready': error is None, 'resident': resident, 'error': error,
                'pid': self._process.pid if resident else None, 'supports_images': True,
                'resident_gpu_device': self.resident_gpu_device,
                'resident_gpu_devices': self.resident_gpu_devices,
                'profile': {'model': {'sha256': ''}}, 'metadata': dict(self._metadata)}

    @property
    def resident_gpu_devices(self):
        if self._process and self._process.poll() is None and self._launch_key:
            return self._launch_key[1:3]
        return ()

    @property
    def resident_gpu_device(self):
        return next(iter(self.resident_gpu_devices), None)

    def prepare_context(self, model):
        self._validate_model(model)
        config = json.loads((self._cache() / 'config.json').read_text(encoding='utf-8'))
        native = config.get('thinker_config', {}).get('text_config', {}).get('max_position_embeddings')
        if type(native) is int and native > 0:
            self.native_context_size = native
            self.sampling['context_size'] = min(self.sampling['context_size'], native)

    def _ensure_process(self, options):
        from .gpu_devices import resolve_gpu
        from .owned_process import OwnedProcessJob
        folder = self._cache()
        self._validate_model(MODEL_ID)
        reasoning = resolve_gpu(options['reasoning_gpu_device'], role='reasoning')
        speech = resolve_gpu(options['speech_gpu_device'], role='speech')
        if not reasoning or not speech or reasoning['uuid'] == speech['uuid']:
            raise LocalServiceError('Full Omni requires two distinct local GPUs; no speech fallback was used.')
        key = (str(folder), reasoning['uuid'], speech['uuid'], options['num_threads'])
        with self._process_lock:
            if self._process and self._process.poll() is None and self._launch_key == key:
                return
            self._stop_process()
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=','.join(key[1:3]),
                       CUDA_DEVICE_ORDER='PCI_BUS_ID', PYTHONUTF8='1', PYTHONUNBUFFERED='1',
                       HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_DATASETS_OFFLINE='1',
                       HF_HUB_DISABLE_TELEMETRY='1', TOKENIZERS_PARALLELISM='false',
                       OMP_NUM_THREADS=str(options['num_threads']))
            command = [str(PYTHON), '-u', '-m', 'pandora.omni_worker', '--model-dir', str(folder),
                       '--context-size', str(options['context_size']), '--threads', str(options['num_threads'])]
            proc = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.PIPE,
                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                    encoding='utf-8', errors='replace', bufsize=1,
                                    creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
                                    start_new_session=os.name != 'nt')
            self._process = proc
            try:
                self._job = OwnedProcessJob(proc)
            except Exception:
                proc.kill()
                proc.wait(timeout=5)
                self._process = None
                raise
            self._launch_key = key
            self._events = events = queue.Queue()
            self._stderr.clear()
            self.last_worker_failure = None

            def read_events():
                try:
                    while line := proc.stdout.readline(8 * 1024 * 1024 + 1):
                        if len(line) > 8 * 1024 * 1024:
                            raise ValueError('Omni worker response record is oversized.')
                        event = json.loads(line)
                        if not isinstance(event, dict):
                            raise ValueError('Invalid Omni worker record.')
                        events.put(event)
                except (OSError, ValueError) as exc:
                    events.put({'event': 'transport_error', 'error': str(exc)})
                finally:
                    events.put({'event': 'worker_exit'})

            def read_errors():
                for line in proc.stderr:
                    self._stderr.append(line[-2000:].strip())

            threading.Thread(target=read_events, name='omni-events', daemon=True).start()
            threading.Thread(target=read_errors, name='omni-stderr', daemon=True).start()

    def _stop_process(self):
        with self._process_lock:
            proc, job = self._process, self._job
            self._process = self._job = self._launch_key = None
            if job:
                job.close()
            if proc:
                if proc.poll() is None:
                    proc.kill()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass
                for stream in (proc.stdin, proc.stdout, proc.stderr):
                    if stream:
                        try:
                            stream.close()
                        except OSError:
                            pass

    def _request(self, action, cancel=None, **payload):
        cancel = cancel or threading.Event()
        completed = False
        request_id = None
        events = None
        while not self._operation.acquire(timeout=.1):
            if cancel.is_set():
                return
        try:
            if cancel.is_set():
                return
            with self._settings_lock:
                options = self.options
            self._ensure_process(options)
            self._active_cancel = cancel
            request_id = uuid.uuid4().hex
            request = dict(request_id=request_id, action=action, context_size=options['context_size'],
                           threads=options['num_threads'], **payload)
            events = self._events
            try:
                self._process.stdin.write(json.dumps(request, ensure_ascii=False, allow_nan=False) + '\n')
                self._process.stdin.flush()
            except (OSError, ValueError) as exc:
                self._stop_process()
                raise LocalServiceError('Could not send a request to the local Omni worker.') from exc
            started = time.monotonic()
            while not cancel.is_set():
                if time.monotonic() - started > self.timeout:
                    self._stop_process()
                    raise LocalServiceError('Omni exceeded the configured 48-hour operation timeout.')
                try:
                    event = events.get(timeout=.1)
                except queue.Empty:
                    continue
                kind = event.get('event')
                if kind in {'worker_exit', 'transport_error'}:
                    exit_code = self._process.poll() if self._process else None
                    if exit_code is None and self._process:
                        try:
                            exit_code = self._process.wait(timeout=.5)
                        except subprocess.TimeoutExpired:
                            pass
                    self.last_worker_failure = {'exit_code': exit_code, 'event': kind,
                                                'stderr': list(self._stderr)}
                    self._stop_process()
                    raise LocalServiceError('Omni worker stopped: exit=' + str(exit_code) + '; ' +
                                            (event.get('error') or '\n'.join(self._stderr)[-2000:]))
                if event.get('request_id') != request_id:
                    self._stop_process()
                    raise LocalServiceError('Omni response does not belong to the active request.')
                if kind == 'error':
                    completed = True
                    self.last_worker_failure = {
                        'event': 'error', 'error': event.get('error'),
                        'error_code': event.get('error_code'),
                        'diagnostics': event.get('diagnostics', {}),
                    }
                    if event.get('model_loaded') is False or event.get('error_code') == 'out_of_memory':
                        # A failed loader can leave CUDA allocator pools behind
                        # even though no usable resident model exists. Release
                        # only this owned worker before allowing another load.
                        self._stop_process()
                        self._metadata.clear()
                    if event.get('error_code') == 'out_of_memory':
                        self.last_metrics.update(agent_generation_state='failed',
                                                 agent_finish_reason='out_of_memory')
                        raise LocalServiceError(
                            'Omni ran out of GPU memory while generating this response. '
                            'The failed worker was released; your saved work is retained. '
                            'This generation did not produce a completed tool call. '
                            'Retry to reload Omni, or select Qwen3.6-35B in AI Agents.')
                    raise LocalServiceError(str(event.get('error', 'Omni inference failed.')))
                if kind == 'complete':
                    completed = True
                    self._metadata.update(event.get('metadata') or {})
                yield event
                if kind == 'complete':
                    return
        finally:
            if not completed and request_id is not None:
                self._cancel_request(request_id, events)
            self._active_cancel = None
            self._operation.release()

    def _cancel_request(self, request_id, events):
        """Keep a cooperatively stopped model resident; bound an unresponsive load."""
        proc = self._process
        if proc is None or proc.poll() is not None:
            return
        try:
            proc.stdin.write(json.dumps({'action': 'cancel', 'target_request_id': request_id}) + '\n')
            proc.stdin.flush()
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline:
                try:
                    event = events.get(timeout=min(.1, max(.001, deadline - time.monotonic())))
                except queue.Empty:
                    continue
                if event.get('request_id') == request_id and event.get('event') in {'complete', 'error'}:
                    return
                if event.get('event') in {'worker_exit', 'transport_error'}:
                    break
        except (OSError, ValueError, AttributeError):
            pass
        # Loading/failed CUDA kernels cannot always cooperate. Only this owned
        # model tree is stopped; the next request reports/reloads as necessary.
        self._stop_process()

    def cancel(self):
        if self._active_cancel is not None:
            self._active_cancel.set()

    def unload(self, model=None):
        if model not in (None, MODEL_ID):
            raise ValueError('This process owns only the Omni suite.')
        self.cancel()
        self._stop_process()

    def close(self):
        self.unload()

    def prepare(self, cancel=None):
        result = {}
        for event in self._request('prepare', cancel):
            if event.get('event') == 'complete':
                result = event
        return result

    def warm(self, model, cancel, system_prompt=None):
        self._validate_model(model)
        started = time.perf_counter()
        self.prepare(cancel)
        self.last_metrics = {'agent_warmup_seconds': time.perf_counter() - started}
        return dict(self.last_metrics)

    @compile_provider_request("schema")
    @tracked_generation
    def _ollama_chat(self, model, messages, cancel, *, schema=None, thinking=None):
        from .agent_runtime import _ThinkingFilter, current_planning_reasoning
        self._validate_model(model)
        self.last_metrics = {}
        visible = [{'role': row.get('role'), 'content': row.get('content', '')} for row in messages]
        bounded = bounded_messages(visible, allow_images=True, **conversation_budget(self.sampling))
        if bounded != visible:
            raise LocalServiceError('Complete Omni evidence must fit the configured context; compact it before retrying.')
        if schema is not None:
            contract = ('CURRENT OUTPUT FORMAT: Return one JSON object matching the following JSON Schema. '
                        'No prose, Markdown fences, [tool] or [reply] prefix. The host validates this data before any action. '
                        'This output format overrides earlier textual envelope instructions.\n' + json.dumps(schema))
            bounded = [dict(row) for row in bounded]
            index = next((i for i, row in enumerate(bounded) if row['role'] == 'system'), None)
            if index is None:
                bounded.insert(0, {'role': 'system', 'content': contract})
            else:
                bounded[index]['content'] = str(bounded[index]['content']) + '\n\n' + contract
        started = time.perf_counter()
        parser = _ThinkingFilter(False)
        planning = current_planning_reasoning()
        if thinking is None:
            thinking = self.enable_thinking if planning is None else planning
        for event in self._request('generate', cancel, messages=bounded, return_audio=False,
                                   enable_thinking=thinking,
                                   max_new_tokens=self.sampling['max_tokens'],
                                   temperature=0. if schema else self.sampling['temperature'],
                                   top_p=self.sampling['top_p'], top_k=self.sampling['top_k']):
            kind = event.get('event')
            if kind == 'token':
                raw = event.get('text', '')
                text = parser.feed(raw)
                if parser.hidden:
                    self._generation_tracker.observe_reasoning(len(raw), text=raw)
                if text:
                    self.last_metrics.setdefault('agent_first_token_seconds', time.perf_counter() - started)
                    yield text
            elif kind == 'complete':
                self.last_metrics.update(event.get('metrics') or {})
                reason = event.get('finish_reason', 'stop')
                self.last_metrics['agent_finish_reason'] = reason
                if reason not in {'stop', 'eos', 'eos_token'}:
                    raise self._generation_tracker.failure('Omni output is incomplete (' + str(reason) + ').',
                                                           reason, recoverable=reason in {'length', 'max_tokens'})
                tail = parser.feed('', final=True)
                if tail:
                    yield tail
        self.last_metrics['agent_total_seconds'] = time.perf_counter() - started

    def _structured_json(self, model, messages, cancel, schema):
        value = super()._structured_json(model, messages, cancel, schema)
        if value is not None:
            import jsonschema
            try:
                jsonschema.validate(value, schema)
            except jsonschema.ValidationError as exc:
                raise LocalServiceError('Omni returned invalid structured data; no tool was executed: ' + exc.message) from exc
        return value

    def _structured_evidence(self, model, messages, cancel, schema):
        value = self._structured_json(model, messages, cancel, schema)
        if value is not None:
            yield json.dumps(value, ensure_ascii=False)

    def stream_requirements(self, model, messages, cancel, actions, *, quotes_only=False):
        from .conversation_tools import _enabled
        if quotes_only:
            schema = _object_schema(goals={'type': 'array', 'maxItems': 8, 'items': {'type': 'string'}})
        else:
            step = _object_schema(action={'type': 'string', 'enum': sorted(_enabled(actions))},
                                  quote={'type': 'string'}, match={'type': 'object'},
                                  source_step={'type': 'integer', 'minimum': -1, 'maximum': 5})
            schema = _object_schema(steps={'type': 'array', 'maxItems': 6, 'items': step},
                                    unhandled={'type': 'array', 'maxItems': 4, 'items': {'type': 'string'}})
        yield from self._structured_evidence(model, messages, cancel, schema)

    def transcribe(self, audio_path, cancel=None, language=None):
        result = ''
        self.last_metrics = {}
        for event in self._request('transcribe', cancel, audio_path=str(Path(audio_path).resolve()), language=language):
            if event.get('event') == 'complete':
                self.last_metrics.update(event.get('metrics') or {})
                if event.get('finish_reason') not in {'stop', 'eos', 'eos_token'}:
                    raise LocalServiceError('Omni transcription did not finish; incomplete microphone text was discarded.')
                result = event.get('text', '')
        return result

    def synthesize(self, text, output_path, cancel=None, **options):
        self.last_metrics = {}
        output_path = Path(output_path).absolute()
        if not output_path.is_relative_to(DATA.resolve()):
            raise LocalServiceError('Omni speech output must stay in Pandora user_data.')
        completed = None
        from .omni_delivery import SPEAKERS, STYLES
        speaker = options.get('speaker', 'Chelsie')
        style = options.get('speech_style', 'neutral')
        if speaker not in SPEAKERS or style not in STYLES[1:]:
            raise ValueError('Unsupported native Omni voice or delivery hint.')
        for event in self._request('speak', cancel, text=text, output_path=str(output_path),
                                   speaker=speaker, speech_style=style):
            if event.get('event') == 'complete':
                self.last_metrics.update(event.get('metrics') or {})
                completed = event
        if cancel is not None and cancel.is_set():
            return None
        if (not completed or completed.get('exact_text') is not True
                or Path(completed.get('audio_path', '')).resolve() != output_path.resolve()
                or not output_path.is_file()):
            raise LocalServiceError('Omni did not finish creating the requested speech file.')
        self._metadata.update(audio_validated=True, supports_audio_output=True)
        return output_path
