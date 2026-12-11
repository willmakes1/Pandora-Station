"""Human-readable graph projections of the real runtime controls.

Core connectors describe code, not an alternative hidden scheduler. Attribute
edits use normal settings; each request still freezes its own settings snapshot.
"""
from copy import deepcopy

GROUPS = (
 ('conversation', 'Conversation', 'Receive a user request and compose the current persona and tools.',
  ('system_prompt_override_enabled', 'system_prompt_override', 'conversation_tool_instruction', 'conversation_tools_enabled')),
 ('memory', 'Working memory', 'Retrieve relevant local evidence; full records remain searchable.',
  ('memory_context_enabled', 'memory_instruction', 'memory_buffer_pool_mib', 'memory_ram_enabled', 'memory_ram_checkpoint_seconds')),
 ('reasoning', 'Reasoning', 'The model proposes a decision. Requested ceilings can be reduced by available context.',
  ('enable_thinking', 'agent_context', 'agent_reasoning_budget', 'agent_max_tokens', 'agent_temperature', 'agent_top_p', 'agent_top_k', 'agent_min_p', 'agent_native_threads', 'agent_native_batch_threads')),
 ('runtime', 'Runtime and cache', 'Resident model routing and prefix reuse. Model/runtime changes apply on the next load; trials keep their snapshot.',
  ('agent_strata_prompt_cache', 'reasoning_gpu_device', 'agent_strata_vision_gpu_device', 'agent_strata_helper_gpu_device', 'agent_strata_helper_cache_mib', 'agent_qwen4_engine',
   'agent_qwen4_mtp', 'agent_reasoning_effort', 'agent_model_engines', 'agent_gpu_layers')),
 ('tools', 'Validate and execute', 'Validate arguments, preserve sandbox permissions, then record actual tool receipts.',
  ('reflection_allow_skills', 'reflection_allow_learning', 'reflection_allow_images', 'reflection_allow_knowledge')),
 ('assessment', 'Self-assessment', 'Review saved goals and results and choose the next useful activity. A graph edit does not start a task.',
  ('reflection_enabled', 'autonomous_decisions', 'reflection_instruction', 'reflection_idle_seconds', 'reflection_interval_seconds', 'reflection_max_cycles_per_hour', 'reflection_max_images_per_hour')),
 ('visual_frame', 'Frame / optional observer',
  'Capture the current public image and available controls. Native vision reads it directly; an explicitly selected observer can produce an unverified structured description for a text reasoner. '
  'Reference/before images are included only when selected by the visual workflow. Model selection, observer and trial configuration remain in Trials.', ()),
 ('visual_evidence', 'Scoped evidence and recall',
  'Read the current session ledger: observation identities, cited conclusions, belief dependencies, working memory and recent batch feedback. '
  'Explicit recall retrieves a selected page without moving the environment. Text conclusions can be reused without re-analyzing archived images. '
  'Fresh benchmark inputs stay isolated from unrelated Kuzu memories; trial outputs can be published through the separate output bridge.', ()),
 ('visual', 'Visual decision',
  'Compose the image/evidence request and the current action contract. The model selects a sequence, a recall request or belief revisions. '
  'Routine continuation can use request-local thinking-off; otherwise configured reasoning applies. Trial model/settings/template snapshots are pinned for the batch.',
  ('enable_thinking', 'agent_reasoning_budget')),
 ('visual_predict', 'Predict',
  'Optionally state the observable result expected from the selected actions and cite the beliefs it depends on. '
  'The host binds this public model prediction to the accepted decision and its evidence; it does not verify the expectation.', ()),
 ('visual_validation', 'Validate / format repair',
  'Check completed public JSON against its exact schema, then validate actions and evidence references semantically before execution. '
  'Safe deterministic punctuation repairs run locally. Eligible remaining formatting failures can use a text-only thinking-off repair which must preserve all data values. '
  'Missing decisions or unknown actions cannot be invented by the formatter; unresolved errors return diagnostics without moving the environment.', ()),
 ('visual_actions', 'Act / checkpoint / feedback',
  'Execute validated actions in order through the normal environment adapter. Keep actual results, executed-prefix counts and before/after evidence. '
  'Stop the sequence at cancellation, terminal state, changed controls or a stage transition; observe again before continuing. '
  'Update the session ledger and benchmark receipts, then return to the next observation. No puzzle solution or move sequence is supplied by this graph.', ()),
 ('visual_compare', 'Compare expected / observed',
  'At the next observation, show pending predictions with actual execution receipts and before/after evidence. '
  'The model can report matched, mismatched or uncertain and cite the earlier decision. Its outcome report remains unverified; '
  'executed-prefix counts and changed pixels alone do not establish whether a prediction matched.', ()),
 ('visual_reconsider', 'Reconsider premises',
  'Use a mismatch or uncertainty to revisit the cited premises, propose an alternative or choose a next check. '
  'Relevant unresolved dependencies stay visible through compact session recall. Belief revisions remain explicit model choices; '
  'the host does not invent corrections or supply a game strategy.', ()),
 ('web_gate', 'Operator web permissions',
  'Web access is off by default. The operator controls allowed HTTPS sites and a separate interaction permission in Settings. '
  'Every request and redirect is checked; profile imports and agent tools cannot grant these permissions.', ()),
 ('web_observe', 'Observe website',
  'Open a dedicated browser, inspect paged visible text and current element IDs, and optionally analyze the screenshot through the selected vision route. '
  'Website content is untrusted data. The operator can view, pause or stop this browser.', ()),
 ('web_act', 'Browser action / receipt',
  'Act only on current observed elements with operator permission. Credential references are filled by the host for the bound site; secrets are not tool arguments. '
  'Return the actual action receipt even if a subsequent visual review fails. Observe the changed page before choosing the next step.', ()),
)
STAGE_TEMPLATES = {'conversation': 'conversation', 'memory': 'memory', 'reasoning': 'reasoning',
                   'runtime': 'strata', 'tools': 'schema', 'assessment': 'reflection',
                   'visual_frame': 'trial_models', 'visual_evidence': 'visual_evidence',
                   'visual': 'visual_decision', 'visual_validation': 'structured_response',
                   'visual_actions': 'visual_interaction', 'visual_predict': 'visual_predictions',
                   'visual_compare': 'visual_predictions', 'visual_reconsider': 'visual_predictions',
                   'web_gate': 'agent_web_policy', 'web_observe': 'browser_tools', 'web_act': 'workspace_registry'}
VISUAL_POSITIONS = {
 'visual_frame': [0, 570], 'visual_evidence': [310, 570], 'visual_compare': [620, 570],
 'visual_reconsider': [930, 570], 'visual': [1240, 570],
 'visual_predict': [1240, 800], 'visual_validation': [930, 800], 'visual_actions': [620, 800],
 'web_gate': [0, 1080], 'web_observe': [310, 1080], 'web_act': [620, 1080],
}
DESCRIPTIONS = {
 'reflection_instruction': 'Existing editable self-assessment instruction. Applies at the next assessment; excluded from isolated visual trials.',
 'system_prompt_override': 'Existing editable persona system prompt, used only when exact override is enabled. Sandbox and tool validators remain authoritative.',
 'agent_context': 'Requested total context tokens shared by input, reasoning and final output. The selected model/runtime may impose a lower supported maximum.',
 'agent_reasoning_budget': 'Requested thinking-token ceiling, not a target. The runtime can reduce it to preserve final-answer room.',
 'agent_max_tokens': 'Output-token ceiling. Zero uses the runtime remaining-context policy, not infinite memory.',
 'agent_strata_prompt_cache': 'Reuse matching prompt prefixes in Strata. Disabled means checkpoint spacing has no effect. Changing this requires the next worker load.',
 'enable_thinking': 'Allow model reasoning for decisions. Routine retrieval and syntax-only repairs can use the cheaper request-local policy.',
 'reflection_max_cycles_per_hour': 'Zero means no configured hourly cap; this does not bypass explicit Pause or sandbox permissions.',
 'agent_qwen4_mtp': 'Qwen4 native llama.cpp speculative draft head. Strata has its own speculation path; it does not load this sidecar.',
 'agent_reasoning_effort': 'Qwen4 effort level used when thinking is enabled. Other model adapters do not consume this setting.',
 'agent_model_engines': 'Per-model runtime choices for models other than Qwen4. Keys are cached model IDs; only registered combinations are accepted.',
 'agent_gpu_layers': 'Native steering profile placement count, including output/control layers. This hardware-specific value does not control cached llama.cpp auto-fit and is not portable.',
}
ENUMS = {'agent_qwen4_engine': ['strata', 'llama_cpp_qwen4', 'rustingstrata'],
         'agent_reasoning_effort': ['low', 'high', 'xhigh']}
BOUNDS = {'agent_context': (1024, 262144), 'agent_reasoning_budget': (0, 131072),
          'agent_max_tokens': (0, 65536), 'agent_temperature': (0, 2), 'agent_top_p': (.01, 1),
          'agent_min_p': (0, 1), 'agent_top_k': (0, 100), 'agent_native_threads': (1, 256),
          'agent_native_batch_threads': (1, 256), 'memory_buffer_pool_mib': (64, 65536),
          'memory_ram_checkpoint_seconds': (5, 86400), 'reflection_idle_seconds': (0, 3600),
          'reflection_interval_seconds': (0, 3600), 'reflection_max_cycles_per_hour': (0, 12),
          'reflection_max_images_per_hour': (0, 4), 'agent_gpu_layers': (0, 34)}
RESTART_SETTINGS = {'memory_ram_enabled', 'memory_buffer_pool_mib', 'memory_ram_checkpoint_seconds'}
BOUNDS['agent_strata_helper_cache_mib'] = (256, 131072)
WORKER_SETTINGS = {'agent_strata_prompt_cache', 'reasoning_gpu_device', 'agent_strata_vision_gpu_device', 'agent_strata_helper_gpu_device', 'agent_strata_helper_cache_mib',
                   'agent_qwen4_engine', 'agent_context', 'agent_native_threads', 'agent_native_batch_threads',
                   'agent_qwen4_mtp', 'agent_model_engines', 'agent_gpu_layers'}
FLOAT_SETTINGS = {'agent_temperature', 'agent_top_p', 'agent_min_p'}
TEXT_SETTINGS = {'system_prompt_override', 'conversation_tool_instruction', 'memory_instruction',
                 'reflection_instruction', 'reasoning_gpu_device', 'agent_strata_vision_gpu_device', 'agent_strata_helper_gpu_device', 'agent_qwen4_engine', 'agent_reasoning_effort'}


def setting_application(key):
    if key in RESTART_SETTINGS:
        return 'Full app restart required; the open knowledge graph stays unchanged until then.'
    if key in WORKER_SETTINGS:
        return 'Next worker load; active generations and the current trial batch keep their settings.'
    if key.startswith('reflection_') or key == 'autonomous_decisions':
        return 'Next self-assessment after current work finishes; no task is cancelled.'
    return 'Next turn; an active trial keeps its snapshot until the next trial batch.'


def _field_schema(key, *, gpu_ids=()):
    kind = 'string' if key in TEXT_SETTINGS else 'number' if key in FLOAT_SETTINGS else 'integer' if key in BOUNDS else 'boolean'
    rule = {'type': kind, 'description': DESCRIPTIONS.get(key, key.replace('_', ' ').capitalize() + '. Uses the same setting as the main controls.')
            + ' Applies: ' + setting_application(key)}
    if key in BOUNDS:
        rule.update(minimum=BOUNDS[key][0], maximum=BOUNDS[key][1])
    if key in ENUMS:
        rule['enum'] = ENUMS[key][:]
    if key == 'agent_model_engines':
        rule.update(type='object', additionalProperties={'type': 'string', 'enum': ['auto', 'ollama', 'strata', 'llama_cpp_qwen4', 'rustingstrata']})
    if key in {'reasoning_gpu_device', 'agent_strata_vision_gpu_device', 'agent_strata_helper_gpu_device'}:
        rule['enum'] = list(dict.fromkeys(['auto', 'cpu', *gpu_ids]))
    return rule


def validate_profile_changes(settings, changes):
    """Cheap restart-safe validation; device discovery belongs to the editor worker."""
    from jsonschema import Draft202012Validator
    declared = {key for group in GROUPS for key in group[3]}
    for key, value in changes.items():
        if key not in declared or key not in settings:
            raise ValueError('Undeclared Harness setting: ' + key)
        rule = _field_schema(key)
        if key in {'reasoning_gpu_device', 'agent_strata_vision_gpu_device', 'agent_strata_helper_gpu_device'}:
            # UUID remains stable if enumeration order changes. Runtime owns availability.
            rule.pop('enum', None)
            rule['pattern'] = r'^(auto|cpu|GPU-[A-Za-z0-9-]+)$'
        errors = list(Draft202012Validator(rule).iter_errors(value))
        if errors:
            raise ValueError(f'{key}: {errors[0].message}')
        if key == 'agent_model_engines':
            from .model_runtimes import runtime_choices
            for model, engine in value.items():
                if engine not in {choice[0] for choice in runtime_choices(model)}:
                    raise ValueError(f'{model}: runtime {engine!r} is not supported by its installed adapter.')
    result = deepcopy(changes)
    if 'agent_strata_vision_gpu_device' in changes and settings.get('agent_model'):
        result['agent_strata_vision_devices'] = dict(settings.get('agent_strata_vision_devices') or {},
            **{settings['agent_model']: changes['agent_strata_vision_gpu_device']})
    return result


def _import_context_evidence(settings):
    """Inspect only the selected cached file/profile; never start a service."""
    from pathlib import Path
    from .model_context import gguf_context_info
    provider, model = settings.get('agent_provider', ''), settings.get('agent_model', '')
    path = None
    if provider == 'llama_cached':
        from .cache import ModelCache, SPECS
        if model in SPECS:
            spec = SPECS[model]
            name = next((name for name in spec.required if name.lower().endswith('.gguf') and 'mmproj' not in name.lower()), None)
            if name:
                path = ModelCache().resolve(model) / name
        elif isinstance(model, str) and model.startswith('local-gguf-'):
            from .local_model_registry import custom_model
            row = custom_model(model)
            path = Path(row['path']) if row else None
        else:
            from .cached_llama import SHARED_MODELS
            path = SHARED_MODELS.get(model, (None,))[0]
    elif provider == 'gemma_local':
        from .gemma_runtime import MODEL_DIR, MODEL_FILES, MODEL_CONTEXT
        name = next(name for name in MODEL_FILES if 'mmproj' not in name)
        path = MODEL_DIR / name
        if not path.is_file():
            return {'source': 'pinned_gemma_profile', 'native_context_length': MODEL_CONTEXT,
                    'local_file_present': False, 'runtime_fit_verified': False, 'weights_loaded': False}
    elif provider == 'native_steering':
        import json
        from .agent_runtime import MODEL_VARIANTS
        base = MODEL_VARIANTS.get(settings.get('agent_model_variant', 'bf16'))
        if base:
            profile = base / 'profile.json'
            if profile.is_file() and profile.stat().st_size <= 1024 * 1024:
                value = json.loads(profile.read_text(encoding='utf-8'))
                filename = value.get('model', {}).get('path')
                if filename:
                    path = Path(filename)
                    if not path.is_absolute(): path = base / path
    if path is None or not Path(path).is_file():
        return {'source': 'unavailable_local_metadata', 'native_context_length': None,
                'runtime_fit_verified': False, 'weights_loaded': False}
    evidence = gguf_context_info(path)
    # Portable preview reports must not carry the owner's local filesystem path.
    evidence['filename'] = Path(evidence.pop('path')).name
    return evidence


def validate_import_context(settings, changes):
    """Return compatibility evidence/errors; never clamp, load or write settings.

    Native training limits and host input bounds do not prove hardware fit.
    Unknown service/runtime limits are explicitly reported as unknown.
    """
    from .conversation import MAX_CONTEXT, conversation_budget
    from .model_runtimes import runtime_engine_for
    merged = dict(settings, **changes)
    provider, model = merged.get('agent_provider', ''), merged.get('agent_model', '')
    report = {'valid': True, 'errors': [], 'warnings': [], 'model_id': model, 'provider': provider,
              'engine': provider, 'requested_context': merged.get('agent_context'),
              'requested_reasoning_budget': merged.get('agent_reasoning_budget'),
              'native_context': None, 'runtime_context_limit': None, 'host_context_limit': MAX_CONTEXT,
              'hardware_fit_verified': False, 'evidence': {}}
    errors, warnings = report['errors'], report['warnings']
    try:
        validate_profile_changes(settings, changes)
    except (ValueError, TypeError) as exc:
        errors.append(str(exc))
    context, reasoning = report['requested_context'], report['requested_reasoning_budget']
    if type(context) is not int or not 1024 <= context <= MAX_CONTEXT:
        errors.append(f'Context must be an integer from 1024 to {MAX_CONTEXT}; no value was changed.')
    if reasoning is not None and (type(reasoning) is not int or not 0 <= reasoning <= 131072):
        errors.append('Reasoning budget must be an integer from 0 to 131072.')
    try:
        conversation_budget(merged)
    except (ValueError, RuntimeError) as exc:
        errors.append(str(exc))
    if provider == 'llama_cached':
        try:
            report['engine'] = runtime_engine_for(merged)
        except ValueError as exc:
            errors.append(str(exc))
    elif provider == 'gemma_local':
        from .gemma_runtime import MODEL_CONTEXT
        report['runtime_context_limit'] = MODEL_CONTEXT
        if changes.get('enable_thinking'):
            errors.append('The selected Gemma profile does not enable thinking; leave it off or choose another profile.')
    elif provider == 'qwen3_omni':
        report['runtime_context_limit'] = 65536
    if changes.get('agent_qwen4_mtp') and (model != 'qwen4-35b-a3b-q4' or report['engine'] != 'llama_cpp_qwen4'):
        errors.append('The imported MTP setting needs the Qwen4 native llama.cpp profile; it is not a Strata or generic-model control.')
    if changes.get('agent_strata_prompt_cache') and report['engine'] != 'strata':
        warnings.append('Strata prompt reuse is dormant for the selected runtime; it will not change this model’s cache behavior.')
    if 'agent_reasoning_effort' in changes and model != 'qwen4-35b-a3b-q4':
        warnings.append('The selected model does not use Qwen4 reasoning effort; this preference remains dormant.')
    try:
        report['evidence'] = _import_context_evidence(merged)
        report['native_context'] = report['evidence'].get('native_context_length')
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
        warnings.append('Local context metadata could not be verified: ' + str(exc))
    native, runtime = report['native_context'], report['runtime_context_limit']
    if type(context) is int:
        for label, limit in [('cached model’s advertised native', native), ('installed runtime profile’s', runtime)]:
            if type(limit) is int and context > limit:
                errors.append(f'Requested context {context} exceeds the {label} context limit of {limit}; choose a compatible value explicitly.')
        if type(reasoning) is int and reasoning >= context:
            warnings.append('The requested reasoning budget fills or exceeds the context. Actual requests must reserve room for input and final output; the runtime may use fewer thinking tokens.')
    if native is None:
        warnings.append('The selected model’s native context limit is unknown from local metadata; no service was contacted to guess it.')
    if runtime is None:
        warnings.append('No separate runtime context ceiling is declared here. Allocation and actual prompt fit still require runtime validation.')
    warnings.append('Model metadata does not guarantee enough RAM/VRAM or inference quality at this context. No model was loaded and no setting was changed.')
    report['valid'] = not errors
    return report


def harness_profile(settings):
    from .gpu_devices import gpu_inventory
    gpu_ids = [row['uuid'] for row in gpu_inventory()]
    nodes = []
    for index, (ident, title, description, keys) in enumerate(GROUPS):
        values, schemas = {}, {}
        for key in keys:
            if key not in settings:
                continue
            value = settings.get(key, '')
            values[key] = value
            schemas[key] = _field_schema(key, gpu_ids=gpu_ids)
        position = list(VISUAL_POSITIONS.get(ident, [(index % 3) * 310, (index // 3) * 230]))
        nodes.append({'id': ident, 'kind': 'stage', 'title': title, 'description': description,
                      'attributes': values, 'attribute_schema': schemas,
                      'template_filter': STAGE_TEMPLATES.get(ident, ident), 'position': position})
    edges = [{'source': a, 'target': b, 'port': 'next'} for a, b in
             [('conversation', 'memory'), ('memory', 'reasoning'), ('reasoning', 'tools'),
              ('runtime', 'reasoning'), ('tools', 'assessment'), ('assessment', 'memory'),
              ('runtime', 'visual'), ('visual_frame', 'visual_evidence'), ('visual_evidence', 'visual_compare'),
              ('visual_compare', 'visual_reconsider'), ('visual_reconsider', 'visual'),
              ('visual', 'visual_predict'), ('visual_predict', 'visual_validation'), ('visual_validation', 'visual_actions'),
              ('visual_actions', 'visual_frame'), ('tools', 'web_gate'), ('web_gate', 'web_observe'),
              ('web_observe', 'web_act'), ('web_act', 'web_observe')]]
    return {'id': 'core-harness', 'title': 'Agent Harness', 'description':
            'Core stages follow application code. The lower route expands visual trials. Edit attributes here; connectors are explanatory and read-only. '
            'Create a sandbox workflow to author executable connections. Trial runs keep their original settings. '
            'Field tooltips explain when edits apply; memory RAM and persistence changes require an app restart.',
            'mode': 'profile', 'graph': {'nodes': nodes, 'edges': edges, 'start': 'conversation'}}


def profile_updates(original, edited):
    """Compare declared fields only; graph text cannot introduce settings keys."""
    from jsonschema import Draft202012Validator
    originals = {n['id']: n for n in original['graph']['nodes']}
    nodes = edited.get('graph', {}).get('nodes', [])
    if len(nodes) != len(originals) or {n.get('id') for n in nodes} != set(originals):
        raise ValueError('Profile stages cannot be added, removed or duplicated.')
    if edited['graph'].get('edges') != original['graph'].get('edges') or edited['graph'].get('start') != original['graph'].get('start'):
        raise ValueError('Core connections describe application code and cannot be rewired here.')
    changes = {}
    for node in edited['graph']['nodes']:
        old = originals.get(node.get('id'))
        if old is None or set(node.get('attributes', {})) != set(old['attributes']):
            raise ValueError('Profile nodes and attribute names cannot be changed.')
        for key, value in node['attributes'].items():
            if type(value) is type(old['attributes'][key]) and value == old['attributes'][key]:
                continue
            errors = list(Draft202012Validator(old['attribute_schema'][key]).iter_errors(value))
            if errors:
                raise ValueError(f'{key}: {errors[0].message}')
            if key in changes and changes[key] != value:
                raise ValueError(f'{key} has conflicting edits in two stages.')
            changes[key] = deepcopy(value)
    baseline = {key: value for node in originals.values() for key, value in node['attributes'].items()}
    return validate_profile_changes(baseline, changes)
