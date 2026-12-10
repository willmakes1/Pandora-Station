"""Capability-based local trial models and explicit observer/reasoner composition.

Discovery never loads weights, pulls models, or starts a service. Observers receive
only submitted pixels and a fixed perception contract, never evaluator state,
prior projects, game code, action advice, or the reasoner's private deliberation.
"""
from __future__ import annotations

from collections import OrderedDict
from contextlib import ExitStack
from copy import copy, deepcopy
import hashlib
import base64
import json
import time
from pathlib import Path

from .conversation import LocalServiceError, OllamaClient, bounded_messages, conversation_budget
from .generation_diagnostics import tracked_generation
from .harness_templates import compile_provider_request
from .model_runtimes import runtime_choices

GEMMA_ID = 'gemma4-e2b-huihui-qat'
OBSERVER_SCHEMA = {'type': 'object', 'properties': {
    'description': {'type': 'string'},
    'elements': {'type': 'array', 'items': {'type': 'object', 'properties': {
        'label': {'type': 'string'}, 'appearance': {'type': 'string'},
        'position': {'type': 'string'}}, 'required': ['label', 'appearance', 'position'],
        'additionalProperties': False}},
    'visible_text': {'type': 'array', 'items': {'type': 'string'}},
    'uncertainties': {'type': 'array', 'items': {'type': 'string'}}},
    'required': ['description', 'elements', 'visible_text', 'uncertainties'], 'additionalProperties': False}
OBSERVER_PROMPT = (
    'Describe only the supplied image as structured visual evidence. Be concise and spatially precise. '
    'Preserve visible positions, colors, shapes, repeated patterns, labels and text. '
    'For a numbered contact sheet, identify the panel for each description. '
    'Separate uncertain interpretations from visible facts. Do not infer hidden state, rules, goals, '
    'solutions, or recommend actions. Return the requested JSON object only.')


def trial_model_catalog(settings=None, *, include_ollama=True):
    """Inventory with honest capabilities; unavailable engines are not invented."""
    from .cache import SPECS, CacheMissing
    from .cached_llama import cached_models, cached_projector
    from .local_model_registry import custom_model_catalog
    settings = settings or {}
    rows = []
    try:
        models = cached_models()
    except LocalServiceError:
        models = {}
    custom = {row['id']: row for row in custom_model_catalog()}
    names = {'nemotron-3-nano-4b': 'Nemotron Nano 4B', 'nemotron-3-super-120b': 'Nemotron Super 120B',
             'gemma-4-12b-qat': 'Gemma 4 12B · QAT', 'gpt-oss-20b-mxfp4': 'GPT-OSS 20B'}
    for identifier in models:
        projector = None
        try:
            projector = cached_projector(identifier)
            vision = projector is not None
        except (CacheMissing, OSError):
            vision = False
        spec = SPECS.get(identifier)
        engines = list(runtime_choices(identifier))
        if identifier == 'qwen4-35b-a3b-q4':
            from .alternative_runtime import runtime_spec
            engines = [item for item in engines if runtime_spec(item[0]).qwen4_vision]
        row = {'id': identifier, 'name': custom.get(identifier, {}).get('name') or names.get(identifier)
               or (spec.name if spec else identifier), 'native_vision': vision,
               'provider': 'llama_cached', 'available': True,
               'engines': engines,
               'compatibility': custom.get(identifier, {}).get('compatibility', 'registered_local_profile')}
        path = Path(models[identifier])
        row['model_file'] = {'name': path.name, 'bytes': path.stat().st_size if path.is_file() else None,
                             'manifest_revision': spec.revision if spec else '',
                             'manifest_sha256': spec.sha256 if spec else ''}
        if projector is not None:
            row['projector_file'] = {'name': Path(projector).name,
                                    'bytes': Path(projector).stat().st_size if Path(projector).is_file() else None}
        rows.append(row)
    from .gemma_runtime import GemmaAgentClient, MODEL_FILES, RUNTIME_REVISION
    if GemmaAgentClient().status().get('ready'):
        rows.append({'id': GEMMA_ID, 'name': 'Gemma 4 E2B · native vision', 'native_vision': True,
                     'provider': 'gemma_local', 'available': True, 'thinking': False,
                     'engines': [('auto', 'llama.cpp · Gemma profile')], 'compatibility': 'registered_local_profile',
                     'runtime_revision': RUNTIME_REVISION,
                     'manifest_files': {name: {'bytes': size, 'sha256': digest} for name, (size, digest) in MODEL_FILES.items()}})
    rows.extend(row for row in custom.values() if not row['available'])
    if include_ollama:
        # Read-only loopback inventory. A stopped/unreachable service stays stopped.
        client = OllamaClient(settings.get('ollama_endpoint', 'http://127.0.0.1:11434'), timeout=2)
        try:
            for name in client.models():
                info = client._json('/api/show', {'model': name})
                capabilities = info.get('capabilities', [])
                if info.get('remote_host') or info.get('remote_model'):
                    continue
                rows.append({'id': 'ollama:' + name, 'wire_model': name, 'name': name + ' · Ollama',
                    'native_vision': 'vision' in capabilities, 'thinking': 'thinking' in capabilities,
                    'provider': 'ollama', 'available': True, 'engines': [('ollama', 'Ollama')],
                    'compatibility': 'installed_ollama_metadata',
                    'model_info': {key: value for key, value in info.get('model_info', {}).items()
                                   if key in ('general.architecture', 'general.parameter_count', 'general.file_type') or key.endswith('.context_length')}})
        except (LocalServiceError, OSError, ValueError):
            pass
    return rows


def selected_profile(settings, model_id, *, engine=None):
    profile = dict(settings, agent_provider='llama_cached', agent_model=model_id)
    if model_id == GEMMA_ID:
        profile.update(agent_provider='gemma_local', enable_thinking=False)
    elif model_id.startswith('ollama:'):
        profile.update(agent_provider='ollama', agent_model=model_id.removeprefix('ollama:'))
    if engine is not None:
        allowed = ('ollama',) if model_id.startswith('ollama:') else tuple(x[0] for x in runtime_choices(model_id))
        if engine not in allowed:
            raise ValueError(f'{engine!r} is not supported for {model_id}.')
        if model_id == 'qwen4-35b-a3b-q4':
            profile['agent_qwen4_engine'] = engine
        else:
            profile['agent_model_engines'] = dict(profile.get('agent_model_engines', {}), **{model_id: engine})
    return profile


def validate_selection(catalog, model_ids, observer_model='', engines=None):
    available = {row['id']: row for row in catalog if row.get('available', True)}
    observer = available.get(observer_model) if observer_model else None
    if observer_model and (not observer or not observer.get('native_vision')):
        raise ValueError('Choose a locally available native-vision observer. No download was started.')
    for identifier in model_ids:
        row = available.get(identifier)
        if row is None:
            raise ValueError(f'{identifier}: local model/runtime unavailable. No download was started.')
        if not row.get('native_vision') and observer is None:
            raise ValueError(f'{row["name"]} needs the separate vision observer enabled.')
        engine = (engines or {}).get(identifier)
        if engine is not None and engine not in {choice[0] for choice in row['engines']}:
            raise ValueError(f'{engine} is not supported for {row["name"]}.')
    return available


class GemmaTrialClient:
    """Expose the existing owned Gemma runtime to the general decision protocol."""
    supports_images = True
    model_id = GEMMA_ID

    def __init__(self, client):
        self.client = client
        self.sampling = {key: value for key, value in client.options.items()
                         if key in ('temperature', 'top_p', 'top_k', 'max_tokens', 'context_size')}
        self.enable_thinking = False  # Explicit tested profile, not a silently ignored checkbox.
        self.last_metrics = {}

    def stream_structured_chat(self, model, messages, cancel, *, response_schema):
        if model != self.model_id:
            raise ValueError('Gemma trial profile differs from the selected model.')
        with self.client._operation:
            if cancel.is_set() or not self.client._ensure(cancel):
                return
            underlying = self.client._client
            underlying.generation_progress_callback = getattr(self, 'generation_progress_callback', None)
            try:
                yield from underlying.stream_structured_chat(model, messages, cancel, response_schema=response_schema)
            finally:
                self.last_metrics = dict(underlying.last_metrics)
                self.client.last_metrics = dict(self.last_metrics)


class OllamaTrialClient(OllamaClient):
    """Installed local Ollama models, with explicit multimodal conversion."""
    def __init__(self, *args, native_vision=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.supports_images = native_vision

    def stream_structured_chat(self, model, messages, cancel, *, response_schema):
        # The common text path retains its generation tracking and JSON format.
        if not any(isinstance(row.get('content'), list) for row in messages):
            yield from self._ollama_chat(model, messages, cancel, schema=response_schema)
            return
        yield from self._vision_request(model, messages, cancel, response_schema=response_schema)

    @compile_provider_request("response_schema")
    @tracked_generation
    def _vision_request(self, model, messages, cancel, *, response_schema):
        from .agent_runtime import current_planning_reasoning
        from .vision_messages import validate_content
        if not self.supports_images:
            raise LocalServiceError('This installed Ollama model does not advertise vision.')
        if bounded_messages(messages, **conversation_budget(self.sampling), allow_images=True) != messages:
            raise LocalServiceError('The complete visual request exceeds context.', failure_kind='context')
        wire = []
        for row in messages:
            content = row.get('content', '')
            if not isinstance(content, list):
                wire.append(dict(row)); continue
            validated, _, _, _ = validate_content(content, max_text_chars=conversation_budget(self.sampling)['max_chars'])
            converted = {'role': row['role'], 'content': '\n'.join(x['text'] for x in validated if x['type'] == 'text'),
                         'images': [x['image_url']['url'].split(',', 1)[1] for x in validated if x['type'] == 'image_url']}
            wire.append(converted)
        self._validate_model(model)
        planning = current_planning_reasoning()
        payload = {'model': model, 'messages': wire, 'stream': True, 'format': response_schema,
                   'think': self.enable_thinking if planning is None else planning,
                   'keep_alive': self.keep_alive, 'options': self._options()}
        self.last_metrics = {}
        started = time.perf_counter()
        with self._open('/api/chat', payload, cancel=cancel) as response:
            if response is None:
                return
            completed = False
            while not cancel.is_set():
                line = response.readline(4 * 1024 * 1024 + 1)
                if not line:
                    break
                if len(line) > 4 * 1024 * 1024:
                    raise LocalServiceError('Oversized local Ollama stream record.')
                event = json.loads(line)
                if event.get('remote_host') or event.get('remote_model') or event.get('error'):
                    raise LocalServiceError(str(event.get('error') or 'Unexpected remote inference metadata.'))
                message = event.get('message', {})
                thinking_text = message.get('thinking')
                if isinstance(thinking_text, str) and thinking_text:
                    self._generation_tracker.observe_reasoning(len(thinking_text), text=thinking_text)
                if message.get('tool_calls'):
                    raise LocalServiceError('Unexpected native tool call in structured visual response.')
                if message.get('content'):
                    self.last_metrics.setdefault('agent_first_token_seconds', time.perf_counter() - started)
                    yield message['content']
                if event.get('done'):
                    self._record_server_metrics(event)
                    finish = event.get('done_reason') or 'stop'
                    self.last_metrics['agent_finish_reason'] = finish
                    if finish not in ('stop', 'eos', 'eos_token'):
                        raise LocalServiceError(f'Ollama visual response incomplete: {finish}.', failure_kind='output_budget')
                    completed = True
                    break
            self.last_metrics['agent_total_seconds'] = time.perf_counter() - started
            if not completed and not cancel.is_set():
                raise LocalServiceError('Ollama visual stream ended before completion.', failure_kind='incomplete_stream')


def _structured_text(client, model, messages, cancel, schema, *, thinking):
    """Text reasoners use their schema endpoint without pretending to see pixels."""
    from .cached_llama import CachedLlamaClient
    if any(isinstance(row.get('content'), list) for row in messages):
        raise ValueError('Observer composition must remove all raw images from the text reasoner input.')
    if isinstance(client, CachedLlamaClient) and not client.supports_images:
        with client._connect(model, cancel) as underlying:
            if underlying is None or cancel.is_set():
                return
            underlying.generation_progress_callback = getattr(client, 'generation_progress_callback', None)
            underlying.generation_progress_context = getattr(client, 'generation_progress_context', None)
            try:
                yield from underlying._llama_request(model, messages, cancel, thinking=thinking, response_schema=schema)
            finally:
                client.last_metrics = dict(underlying.last_metrics)
    else:
        request = copy(client)
        request.enable_thinking = thinking
        try:
            yield from request.stream_structured_chat(model, messages, cancel, response_schema=schema)
        finally:
            client.last_metrics = dict(request.last_metrics)


class ObserverReasonerClient:
    """Explicit two-model visual system; cached observations remain unverified."""
    supports_images = True

    def __init__(self, reasoner, observer, *, model_id, observer_id):
        self.reasoner, self.observer = reasoner, observer
        self.model_id, self.observer_id = model_id, observer_id
        self.sampling = dict(reasoner.sampling)
        self.enable_thinking = reasoner.enable_thinking
        self.last_metrics = {}
        self._observations = OrderedDict()

    def stream_structured_chat(self, model, messages, cancel, *, response_schema):
        from jsonschema import Draft202012Validator
        from .structured_json import parse_structured_json, StructuredJSONError
        from jsonschema import ValidationError
        if model != self.model_id:
            raise ValueError('The selected reasoner differs from this composed system.')
        transformed, observations, elapsed, cache_hits = [], [], 0., 0
        for row in messages:
            if not isinstance(row.get('content'), list):
                transformed.append(deepcopy(row)); continue
            parts = []
            for part in row['content']:
                if part.get('type') == 'text':
                    parts.append(part['text']); continue
                if part.get('type') != 'image_url':
                    raise ValueError('Unsupported visual content block.')
                url = part['image_url']['url']
                if not url.startswith('data:image/'):
                    raise ValueError('The observer accepts local inline images only.')
                digest = hashlib.sha256(base64.b64decode(url.split(',', 1)[1], validate=True)).hexdigest()
                if digest in self._observations:
                    evidence = self._observations[digest]
                    self._observations.move_to_end(digest)
                    cache_hits += 1
                else:
                    started = time.perf_counter()
                    request = [{'role': 'system', 'content': OBSERVER_PROMPT}, {'role': 'user', 'content': [
                        {'type': 'text', 'text': 'Describe this image. Return structured visible evidence.'}, deepcopy(part)]}]
                    raw = ''.join(self.observer.stream_structured_chat(self.observer_id, request, cancel,
                                                                       response_schema=OBSERVER_SCHEMA))
                    if cancel.is_set():
                        return
                    try:
                        evidence = parse_structured_json(raw).value
                        Draft202012Validator(OBSERVER_SCHEMA).validate(evidence)
                    except (StructuredJSONError, ValidationError) as exc:
                        raise LocalServiceError('The vision observer returned invalid structured evidence: ' + str(exc),
                                                failure_kind='response_format') from exc
                    elapsed += time.perf_counter() - started
                    self._observations[digest] = deepcopy(evidence)
                    while len(self._observations) > 128:
                        self._observations.popitem(last=False)  # Re-creatable perception cache, not agent memory.
                record = {'image_sha256': digest, 'observer': self.observer_id,
                          'status': 'unverified_model_observation', 'evidence': evidence}
                observations.append(record)
                parts.append('IMAGE OBSERVATION (model interpretation, not direct pixels): ' + json.dumps(record, separators=(',', ':')))
            transformed.append({'role': row['role'], 'content': '\n'.join(parts)})
        if bounded_messages(transformed, **conversation_budget(self.sampling)) != transformed:
            raise LocalServiceError('Observer evidence does not fit the reasoner context.', failure_kind='context')
        wire_model = getattr(self.reasoner, 'model_id', model)
        try:
            yield from _structured_text(self.reasoner, wire_model, transformed, cancel, response_schema,
                                        thinking=self.enable_thinking)
        finally:
            self.last_metrics = dict(self.reasoner.last_metrics)
            self.last_metrics.update(agent_vision_observer_model=self.observer_id,
                agent_vision_observer_seconds=elapsed, agent_vision_observer_cache_hits=cache_hits,
                agent_vision_observer_receipts=observations, agent_visual_system='observer_plus_reasoner')
            self.last_metrics['agent_total_seconds'] = self.last_metrics.get('agent_total_seconds', 0.) + elapsed


def build_client(settings, model_id, *, resources, reasoning_client=None, server=None, observer=False, capabilities=None):
    """Return an owned local client. Ownership is explicit, with no eager loading."""
    profile = selected_profile(settings, model_id)
    if observer:
        device = settings.get('visual_observer_device', settings.get('image_gpu_device', 'cpu'))
        if device == 'auto':
            device = settings.get('image_gpu_device', 'cpu')
        profile.update(reasoning_gpu_device=device, image_gpu_device=device, enable_thinking=False,
                       agent_strata_vision_gpu_device=device, agent_qwen4_mtp=False,
                       agent_context=settings.get('visual_observer_context', 8192), agent_temperature=0.)
    sampler = {'temperature': profile.get('agent_temperature', 0), 'top_p': profile.get('agent_top_p', .9),
               'top_k': profile.get('agent_top_k', 20), 'max_tokens': profile.get('agent_max_tokens', 0),
               'context_size': profile.get('agent_context', 65536)}
    if model_id.startswith('ollama:'):
        model = model_id.removeprefix('ollama:')
        capable = capabilities or {}
        if reasoning_client and not observer:
            # Retire the controller's previous primary worker at the same safe
            # model-switch boundary, and retain its normal shutdown ownership.
            reasoning_client(profile)
        client = OllamaTrialClient(profile.get('ollama_endpoint', 'http://127.0.0.1:11434'), model_id=model,
            native_vision=bool(capable.get('native_vision')), enable_thinking=bool(profile.get('enable_thinking')) and capable.get('thinking', False),
            cpu_only=profile.get('reasoning_gpu_device') == 'cpu', num_threads=profile.get('agent_native_threads', 8), **sampler)
        if not reasoning_client or observer:
            resources.callback(client.close)
        return AliasedClient(client, model_id)
    if model_id == GEMMA_ID:
        from .gemma_runtime import GemmaAgentClient
        if reasoning_client and not observer:
            client = reasoning_client(profile)
        else:
            client = GemmaAgentClient(**sampler, num_threads=min(32, profile.get('agent_native_threads', 8)),
                gpu=profile.get('image_gpu_device', 'cpu') != 'cpu', gpu_device=profile.get('image_gpu_device', 'cpu'))
            resources.callback(client.close)
        return GemmaTrialClient(client)
    if reasoning_client and not observer:
        return reasoning_client(profile)
    from .cached_llama import CachedLlamaClient, CachedLlamaServer, cached_runtime_options
    owned = server is None
    server = server or CachedLlamaServer()
    if owned:
        resources.callback(server.close)
    return CachedLlamaClient(server, model_id=model_id, gpu=profile.get('reasoning_gpu_device') != 'cpu',
        gpu_device=profile.get('reasoning_gpu_device', 'auto'), threads=profile.get('agent_native_threads', 8),
        **cached_runtime_options(profile), reasoning_budget_tokens=profile.get('agent_reasoning_budget', 1024),
        enable_thinking=profile.get('enable_thinking', False), min_p=profile.get('agent_min_p', 0), **sampler)


class TrialPlannerFactory:
    """Pin the exact catalog, observer and per-model engines for one batch."""
    def __init__(self, settings, config, resources, *, reasoning_client=None, server=None, catalog=None):
        from .harness_templates import load_snapshot
        self.template_snapshot = load_snapshot()
        self.settings, self.config, self.resources = dict(settings), config, resources
        self.reasoning_client, self.server = reasoning_client, server
        self.catalog = validate_selection(catalog or trial_model_catalog(settings,
            include_ollama=any(x.startswith('ollama:') for x in (*config.model_ids, config.visual_observer_model))), config.model_ids,
            config.visual_observer_model, config.model_engines)
        if config.visual_observer_model.startswith('ollama:') and config.visual_observer_device not in ('auto', 'cpu'):
            raise ValueError('Ollama owns its GPU placement. Choose App image GPU (service default) or CPU, '
                             'or use a cached GGUF/Gemma observer for an explicit device.')
        from .model_runtimes import runtime_engine_for
        for identifier in config.model_ids:
            if identifier in ('qwen4-35b-a3b-q4', 'qwen36-35b-a3b-q4'):
                profile = selected_profile(settings, identifier, engine=config.model_engines.get(identifier))
                active_engine = runtime_engine_for(profile, identifier)
                if active_engine not in {choice[0] for choice in self.catalog[identifier]['engines']}:
                    raise ValueError(f'{active_engine}: this installed runtime has no registered visual trial capability for {identifier}.')
        self.observer = None

    def profile(self, model_id):
        from .benchmark_manifest import PROFILE_KEYS
        profile = selected_profile(self.settings, model_id, engine=self.config.model_engines.get(model_id))
        observer = self.config.visual_observer_model
        from .cached_llama import cached_runtime_options
        return {**{key: profile.get(key) for key in PROFILE_KEYS},
            'harness_templates': deepcopy(self.template_snapshot),
            'custom_harness_configuration': bool(self.template_snapshot['entries']),
            'cached_runtime_options': cached_runtime_options(profile) if profile['agent_provider'] == 'llama_cached' else None,
            'model_system': {
            'mode': 'observer_plus_reasoner' if observer else 'native_vision',
            'reasoner': model_id, 'reasoner_capabilities': self.catalog[model_id],
            'observer': observer or None, 'observer_device': self.config.visual_observer_device if observer else None,
            'observer_capabilities': self.catalog.get(observer), 'observer_prompt': OBSERVER_PROMPT if observer else None,
            'observer_context': self.config.visual_observer_context if observer else None,
            'observer_placement_policy': 'ollama_service_or_cpu' if observer.startswith('ollama:') else 'explicit_local_device',
            'observer_cache_policy': 'exact-image-per-observer-session' if observer else None,
            'external_memory_input': False, 'observer_status': 'unverified_model_interpretation' if observer else None}}

    def __call__(self, model_id, *, limits=None):
        from .visual_decision import CachedVisualDecisionAdapter
        settings = selected_profile(self.settings, model_id, engine=self.config.model_engines.get(model_id))
        client = build_client(settings, model_id, resources=self.resources,
            reasoning_client=self.reasoning_client, server=self.server, capabilities=self.catalog[model_id])
        observer_id = self.config.visual_observer_model
        if observer_id:
            if self.observer is None:
                observer_settings = dict(self.settings, visual_observer_device=self.config.visual_observer_device,
                                         visual_observer_context=self.config.visual_observer_context)
                self.observer = build_client(observer_settings, observer_id, resources=self.resources,
                    observer=True, capabilities=self.catalog[observer_id])
            client = ObserverReasonerClient(client, self.observer, model_id=model_id, observer_id=observer_id)
        planner = CachedVisualDecisionAdapter(client, model_id, limits=limits)
        original_decide = planner.decide
        snapshot = deepcopy(self.template_snapshot)
        def decide(*args, **kwargs):
            from .harness_templates import snapshot_scope
            with snapshot_scope(snapshot):
                return original_decide(*args, **kwargs)
        planner.decide = decide
        planner.template_snapshot = snapshot
        return planner


class AliasedClient:
    """Keep public registry IDs distinct from local provider model names."""
    def __init__(self, client, model_id):
        self.client, self.model_id = client, model_id
        self.sampling, self.enable_thinking = dict(client.sampling), client.enable_thinking
        self.supports_images = client.supports_images
        self.last_metrics = {}

    def stream_structured_chat(self, model, messages, cancel, *, response_schema):
        if model != self.model_id:
            raise ValueError('The selected model differs from the registered provider alias.')
        request = copy(self.client)
        request.enable_thinking = self.enable_thinking
        try:
            yield from request.stream_structured_chat(request.model_id, messages, cancel, response_schema=response_schema)
        finally:
            self.last_metrics = dict(request.last_metrics)


def build_visual_planner(settings, model_id=None, *, server=None, limits=None, reasoning_client=None):
    from .visual_trials import TrialConfig
    selected_default = model_id is None
    model_id = model_id or settings.get('agent_model')
    if selected_default and settings.get('agent_provider') == 'ollama' and not model_id.startswith('ollama:'):
        model_id = 'ollama:' + model_id
    resources = ExitStack()
    try:
        config = TrialConfig(model_ids=(model_id,), environment_ids=('generic',),
            visual_observer_model=settings.get('visual_observer_model', ''),
            visual_observer_device=settings.get('visual_observer_device', 'auto'),
            visual_observer_context=settings.get('visual_observer_context', 8192))
        factory = TrialPlannerFactory(settings, config, resources, server=server, reasoning_client=reasoning_client)
        planner = factory(model_id, limits=limits)
        planner.close = resources.close
        return planner
    except Exception:
        resources.close()
        raise
