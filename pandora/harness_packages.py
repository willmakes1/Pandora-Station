"""Portable, reviewed harness definitions; never a memory/project backup.

Packages contain data and sandbox JavaScript source, not host implementations.
Compatibility checks do not prove arbitrary code or prose is private or correct.
New imported skills are disabled; settings/templates are returned as proposals
for the existing operator-controlled, next-boundary application path.
"""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re
from .cache import is_dory_model, is_dory_q4_model
from .config import LLAMA_QWEN4_DEFAULTS, FCM_DEFAULTS
from .limits_policy import WORKING_MEMORY_DEFAULTS
from .harness_profiles import LEGACY_QWEN_LANE_SETTINGS

FORMAT = 'pandora-harness'
VERSION = 1
MAX_PACKAGE_BYTES = 32 * 1024**2
_QWEN_RUNTIME_SETTINGS = frozenset({'agent_qwen4_engine', 'agent_qwen4_mtp', 'agent_strata_qwen4_mtp', 'agent_strata_qwen4_dflash2', 'agent_strata_qwen4_coordinated', 'agent_qwen4_mtp_depth',
    'agent_strata_prompt_cache', 'agent_strata_helper_cache_mib', 'agent_strata_vision_min_tokens',
    'agent_strata_vision_max_tokens', 'agent_strata_prefill', *LLAMA_QWEN4_DEFAULTS})
PORTABLE_SETTINGS = frozenset({'conversation_tools_enabled', 'memory_context_enabled',
    *WORKING_MEMORY_DEFAULTS,
    'agent_reusable_lessons_enabled', 'agent_improvement_mode',
    'autonomous_decisions', 'reflection_allow_skills', 'reflection_allow_learning',
    'reflection_allow_images', 'reflection_allow_knowledge', 'reflection_allow_research', 'enable_thinking',
    'agent_context', 'agent_reasoning_budget', 'agent_route_reasoning_budget', 'agent_lookup_reasoning_budget',
    'agent_routine_reasoning_effort', 'agent_max_tokens', 'agent_temperature',
    'agent_top_p', 'agent_top_k', 'agent_min_p', 'dory_loops', 'agent_dory_self_draft', 'agent_dory_lookup_draft', 'agent_dory_plain_q4', 'agent_dory_q4_lanes', 'agent_dory_lane_count', 'agent_dory_lookahead', 'agent_dory_draft_tokens', 'agent_dory_adaptive_draft', 'agent_dory_draft_window_max', 'agent_dory_parallel_draft', 'agent_dory_parallel_window',
    *_QWEN_RUNTIME_SETTINGS, *FCM_DEFAULTS,
    'agent_reasoning_effort', 'visual_trial_workflow', 'character_limits', 'workspace_read_chars'}) - {'agent_fcm_device'}
TEMPLATE_MODULES = frozenset({'visual_decision', 'visual_workflow', 'visual_evidence', 'structured_response', 'schema_correction',
    'blender_scene_contract', 'design_contract', 'document_contract', 'fabrication_contract',
    'action_sequences', 'workspace_sequences', 'planning_reasoning', 'idle_evidence', 'prompt_layout',
    'working_record', 'observer_comparison', 'trial_models'})
_HASH = re.compile(r'[a-f0-9]{64}')
_PRE_PATCH_HARNESS_SHA256 = '994c9b1effe02c9f2c4dc55d3fba67a0cfff6792594a375f75fc4074a90a2435'
_BLOCKED_KEYS = frozenset({'agenda_id', 'project_id', 'session_id', 'speaker_id', 'activity_id',
    'activity_ids', 'evidence_ids', 'reference_id', 'reference_ids', 'image_id', 'image_ids',
    'input_ref', 'from_test', 'from_tests', 'proposal_id', 'api_key', 'password', 'token',
    'access_token', 'private_key', 'wallet', 'wallet_address', 'ssh', 'credentials'})
_BLOCKED_KEYS |= frozenset({'task_id', 'from_run_id', 'active_run_id', 'credential_id',
                          'candidate_id', 'assessment_id', 'phase_state', 'run_inputs'})
WORKFLOW_FEATURES = {'phase_guidance': 1, 'parameter_bindings': 1, 'workflow_lifecycle': 1,
                     'workspace_resources': 1, 'controller_tasks': 1}
_PATH_KEYS = frozenset({'path', 'before_path', 'source_path', 'output_path', 'scene_input', 'reference_path',
    'scene_path', 'file', 'filename', 'required_files'})
_PERSONAL_ACTIONS = frozenset({'update_agenda', 'update_knowledge', 'remove_knowledge', 'remove_artifact',
    'email_owner', 'adjust_self', 'recolor_outfit', 'change_outfit', 'export_draft'})
_PATTERNS = {
    'absolute_path': re.compile(r'(?i)(?:\b[A-Z]:[\\/]|\\\\[A-Za-z0-9]|(?:^|[\s\"\x27=])/(?:Users|home|root|mnt|media|tmp|var|etc|work|data)/)'),
    'email_address': re.compile(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b'),
    'credential': re.compile(r'(?i)(?:\bsk-[A-Za-z0-9_-]{16,}|\b(?:ghp_|github_pat_|hf_)[A-Za-z0-9_]{16,}|-----BEGIN [A-Z ]*PRIVATE KEY-----|\bAKIA[A-Z0-9]{16}\b|(?:api[_-]?key|access[_-]?token|password|secret)\s*[:=]\s*[\"\x27][^\"\x27]{6,})'),
    'signed_token': re.compile(r'\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}'),
    'wallet_address': re.compile(r'\b(?:bc1[a-z0-9]{25,90}|0x[a-fA-F0-9]{40})\b'),
    'personal_reference': re.compile(r'(?i)\b(?:(?:Mr|Mrs|Ms|Mx|Dr)\.?\s+[A-Z][A-Za-z\x27-]*|boyfriend|girlfriend)\b'),
    'embedded_image_or_binary': re.compile(r'data:(?:image|audio|video|application)/[^;]+;base64,', re.I),
    'url_credentials': re.compile(r'https?://[^\s/:]+:[^\s/@]+@', re.I),
}


def _json(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(',', ':'))


def _hash(value):
    return hashlib.sha256(_json(value).encode('utf8')).hexdigest()


def legacy_harness_modes(contract, fingerprint):
    """Recognize the exact earlier contract only while its full schema is unchanged."""
    if fingerprint != _PRE_PATCH_HARNESS_SHA256:
        return frozenset()
    previous = deepcopy(contract)
    content = previous['properties']['payload']['contentSchema']
    content['oneOf'] = [variant for variant in content['oneOf']
                        if variant['properties']['mode']['const'] not in ('patch_task', 'update_check')]
    if _hash(previous) != fingerprint:
        return frozenset()
    return frozenset(variant['properties']['mode']['const'] for variant in content['oneOf'])


def _scan(value, path=''):
    issues = []
    dynamic_paths = set()
    dynamic_identities = set()
    binding_metadata = set()
    placeholders = {'__input__', '__input__.py', '__input__.json', '__input__.pdf',
                    '__input__.docx', '__input__.xlsx', '__input__.pptx'}
    def visit(item, pointer, key=''):
        if key.casefold() in _BLOCKED_KEYS and item not in (None, '', [], {}) and pointer not in dynamic_identities:
            issues.append({'code': 'bound_identity_or_secret_field', 'path': pointer})
        if key in _PATH_KEYS and item not in (None, '', '.', [], {}) and pointer not in dynamic_paths | binding_metadata:
            issues.append({'code': 'fixed_project_file_reference', 'path': pointer})
        if isinstance(item, str):
            for name, pattern in _PATTERNS.items():
                if pattern.search(item):
                    issues.append({'code': name, 'path': pointer})
            if item.lstrip().startswith(('{', '[')):
                try:
                    embedded = json.loads(item)
                except (ValueError, RecursionError):
                    pass
                else:
                    if isinstance(embedded, (dict, list)):
                        visit(embedded, pointer + '/encoded_json')
        elif isinstance(item, dict):
            # A portable graph can require a path as a run input, without
            # exporting any actual project filename. Only these neutral
            # placeholders are exempt; all content still receives the normal
            # secret/absolute-path scans and graph validation remains separate.
            if item.get('kind') == 'operation' and isinstance(item.get('parameters'), dict) and isinstance(item.get('bindings'), dict):
                from .harness_bindings import binding_schema
                from jsonschema import Draft202012Validator
                validator = Draft202012Validator(binding_schema())
                binding = item['bindings'].get('payload.sources')
                if (item['parameters'].get('operation') == 'controller_task' and isinstance(binding, dict)
                        and binding.get('source') == 'inputs' and not list(validator.iter_errors(binding))):
                    try:
                        payload = json.loads(item['parameters'].get('payload', ''))
                    except (ValueError, TypeError):
                        payload = {}
                    sources = payload.get('sources', []) if isinstance(payload, dict) else []
                    for number, source in enumerate(sources if isinstance(sources, list) else []):
                        if not isinstance(source, dict):
                            continue
                        prefix = pointer + f'/parameters/payload/encoded_json/sources/{number}'
                        # Only exact neutral examples are portable. Binding a
                        # real filename or activity ID never makes it public.
                        if source.get('activity_id') == '__input__':
                            dynamic_identities.add(prefix + '/activity_id')
                        read = source.get('read')
                        if isinstance(read, dict) and isinstance(read.get('path'), str) and read['path'] in placeholders:
                            dynamic_paths.add(prefix + '/read/path')
                for field, binding in item['bindings'].items():
                    if (field in _PATH_KEYS and isinstance(binding, dict) and not list(validator.iter_errors(binding))
                            and binding.get('source') in ('inputs', 'receipt')):
                        escaped = field.replace('~', '~0').replace('/', '~1')
                        binding_metadata.add(pointer + '/bindings/' + escaped)
                        value = item['parameters'].get(field)
                        frame_placeholder = (field in ('path', 'before_path') and binding['source'] == 'receipt'
                                             and item['parameters'].get('operation') == 'review_artifact'
                                             and value == 'preview-frames/' + '0' * 64 + '.png')
                        if isinstance(value, str) and (value in placeholders or frame_placeholder):
                            dynamic_paths.add(pointer + '/parameters/' + escaped)
            if item.get('mode') in {'upsert', 'assess'} and item.get('records'):
                issues.append({'code': 'embedded_research_records', 'path': pointer})
            if item.get('action') in _PERSONAL_ACTIONS:
                issues.append({'code': 'personal_or_project_action', 'path': pointer + '/action'})
            for name, child in item.items():
                visit(child, pointer + '/' + name.replace('~', '~0').replace('/', '~1'), name)
        elif isinstance(item, list):
            for index, child in enumerate(item):
                visit(child, pointer + '/' + str(index))
    visit(value, path)
    return issues


def _templates():
    from .harness_templates import inventory as templates
    return {row['id']: row for row in templates() if row['editable'] and row['kind'] in {'prompt', 'schema'}
            and row['id'].split(':', 1)[0] in TEMPLATE_MODULES and not row['id'].startswith('runtime:')}


def _skill_def(row):
    return {key: deepcopy(row[key]) for key in ('id', 'name', 'description', 'steps', 'code') if key in row}


def _workflow_def(row):
    # Ownership, editor identities, local lineage and import receipts stay local.
    value = {key: deepcopy(row[key]) for key in ('id', 'title', 'description', 'graph') if key in row}
    value['lifecycle'] = row.get('lifecycle', 'active')
    return value


def _same_definition(prior, entry):
    if prior['content_sha256'] == entry['content_sha256']:
        return True
    # Older packages omit lifecycle. Their meaning is active, not a conflict
    # with an otherwise identical active local definition.
    return (entry['kind'] == prior['kind'] == 'workflow'
            and _workflow_def(prior['value']) == _workflow_def(entry['value']))


def _all_skills(memory):
    # The public UI list has a page cap; package inventory must not silently lose
    # definitions beyond that cap. Source still uses the ordinary skill reader.
    from .memory import _rows
    if memory._graph is None and not memory.path.exists() and not memory._closed:
        return []
    with memory._operation() as conn:
        identifiers = [row['id'] for row in _rows(conn, 'MATCH(s:LocalSkill) RETURN s.id AS id ORDER BY s.id')]
    return [row for identifier in identifiers if (row := memory.get_skill(identifier)) is not None]


def inventory(memory, settings, *, scan_content=True):
    """Read-only inventory. Ineligible content is visible for review, not export."""
    rows = []
    def add(kind, ident, value, revision, name=None):
        issues = _scan(value) if scan_content else []
        rows.append({'id': kind + ':' + ident, 'kind': kind, 'name': name or ident,
            'source_revision': revision, 'content_sha256': _hash(value), 'value': value,
            'eligible': not issues, 'default_selected': not issues, 'issues': issues})
    for row in _all_skills(memory):
        add('skill', row['id'], _skill_def(row), row['revision'], row['name'])
    if memory._graph is not None or memory.path.exists():
        for row in memory.harness_all_records('workflows'):
            add('workflow', row['id'], _workflow_def(row), row['revision'], row['title'])
    for key, row in _templates().items():
        if row.get('override_revision', 0) > 0:
            add('template', key, {'id': key, 'value': deepcopy(row['value']), 'source_hash': row['source_hash']}, row['override_revision'], row['title'])
            if not row.get('override_active'):
                rows[-1].update(eligible=False, default_selected=False,
                    issues=rows[-1]['issues'] + [{'code': 'template_source_changed', 'path': '/source_hash'}])
    # Only export the active controls. Never copy private model maps, inactive
    # sampling profiles or another runtime's launch preferences with Dory.
    dory = settings.get('agent_provider') == 'llama_cached' and is_dory_model(settings.get('agent_model'))
    dormant = _QWEN_RUNTIME_SETTINGS if dory else {'dory_loops'}
    from .harness_profiles import inactive_qwen4_drafting_settings
    dormant = dormant | inactive_qwen4_drafting_settings(settings)
    engines = settings.get('agent_model_engines', {})
    active_engine = engines.get(settings.get('agent_model')) if dory and isinstance(engines, dict) else None
    if active_engine in ('strata', 'strata_dory'):
        dormant = dormant - {'agent_strata_prompt_cache'}
    if active_engine != 'strata_dory':
        dormant = dormant | {'agent_dory_self_draft', 'agent_dory_lookup_draft', 'agent_dory_plain_q4', 'agent_dory_q4_lanes', 'agent_dory_lane_count', 'agent_dory_lookahead', 'agent_dory_draft_tokens', 'agent_dory_adaptive_draft', 'agent_dory_draft_window_max', 'agent_dory_parallel_draft', 'agent_dory_parallel_window'}
    for key in sorted((PORTABLE_SETTINGS & settings.keys()) - dormant):
        add('setting', key, settings[key], 0)
    rows.sort(key=lambda row: row['id'])
    return {'snapshot': _hash({'definitions': [{key: row[key] for key in ('id', 'source_revision', 'content_sha256')} for row in rows],
                              'local_settings_sha256': _hash(settings)}),
        'items': rows, 'default_selection': [row['id'] for row in rows if row['default_selected']],
        'warnings': ['Review all selected code and prompt text. Pattern scanning cannot guarantee anonymization or detect every secret.',
                     'Packages exclude agent persona, projects, memory, trial data, models and machine-specific device settings.',
                     'Imported workflows start user-managed; grant agent editing per workflow in Settings if wanted. Imported skills start disabled. Settings and template recommendations require the normal explicit application step.']}


def _requirements(items):
    from .workspace_registry import operation_schema
    from .capability_registry import parameter_schema
    operations, actions, javascript = set(), set(), False
    workflow_features = {}
    for item in items:
        value = item['value']
        if item['kind'] == 'workflow':
            if 'lifecycle' in value:
                workflow_features['workflow_lifecycle'] = 1
            if value['graph'].get('phase'):
                workflow_features['phase_guidance'] = 1
            if value['graph'].get('resources'):
                workflow_features['workspace_resources'] = 1
            if any(n.get('bindings') for n in value['graph']['nodes']):
                workflow_features['parameter_bindings'] = 1
            if any(n.get('kind') == 'operation' and n.get('parameters', {}).get('operation') == 'controller_task'
                   for n in value['graph']['nodes']):
                workflow_features['controller_tasks'] = 1
            operations.update(n['parameters']['operation'] for n in value['graph']['nodes'] if n['kind'] == 'operation')
        elif item['kind'] == 'skill':
            javascript |= 'code' in value
            for step in value.get('steps', []):
                if step['action'] == 'mini_task':
                    operations.add(step['parameters']['operation'])
                else:
                    actions.add(step['action'])
            # Literal operations are discoverable; dynamic JS is deliberately
            # declared unknown, never advertised as statically proven compatible.
            if 'code' in value:
                operations.update(re.findall(r'[\"\x27]?operation[\"\x27]?\s*:\s*[\"\x27]([a-z_]+)[\"\x27]', value['code']))
    return {**({'workflow_features': workflow_features} if workflow_features else {}),
            'workspace_operations': {name: _hash(operation_schema(name)) for name in sorted(operations)},
            'primitive_actions': {name: _hash(parameter_schema(name)) for name in sorted(actions)},
            'sandbox_javascript': javascript, 'dynamic_javascript_actions_need_runtime_validation': javascript}


def _selected(items, selection):
    if not isinstance(selection, (list, tuple)) or any(not isinstance(v, str) for v in selection) or len(set(selection)) != len(selection):
        raise ValueError('Select unique inventory item IDs.')
    by_id = {row['id']: row for row in items}
    if set(selection) - by_id.keys():
        raise ValueError('The selected inventory changed; refresh before exporting/importing.')
    return [by_id[key] for key in selection]


def export_package(memory, settings, selection, destination, *, expected_snapshot, reviewed=False, minimum_context=None):
    from . import __version__
    current = inventory(memory, settings)
    if current['snapshot'] != expected_snapshot:
        raise ValueError('The harness changed since preview; refresh and review the selected definitions.')
    if reviewed is not True:
        raise ValueError('Review the selected source and privacy warnings before exporting.')
    chosen = _selected(current['items'], selection)
    if not chosen or any(not row['eligible'] for row in chosen):
        raise ValueError('Select eligible reusable definitions/settings; remove fixed project references and sensitive text first.')
    if minimum_context is not None and (type(minimum_context) is not int or not 1024 <= minimum_context <= 262144):
        raise ValueError('An explicit minimum context requirement must be 1024–262144 tokens.')
    entries = [{key: row[key] for key in ('id', 'kind', 'name', 'source_revision', 'content_sha256', 'value')} for row in chosen]
    required = _requirements(entries)
    if minimum_context is not None:
        required['minimum_context'] = minimum_context
    from .harness_runtime_manifest import runtime_tuning_manifest
    package = {'format': FORMAT, 'format_version': VERSION, 'host_version': __version__,
        'requirements': required, 'items': entries,
        'runtime_tuning': runtime_tuning_manifest(settings),
        'notice': 'Untrusted reusable definitions. No host implementations are installed. Review before use; imported skills are disabled.'}
    package['content_sha256'] = _hash(package)
    data = (json.dumps(package, ensure_ascii=False, allow_nan=False, indent=2) + '\n').encode('utf8')
    if len(data) > MAX_PACKAGE_BYTES:
        raise ValueError('Portable package exceeds 32 MiB; export smaller reusable groups.')
    from .workspace_sequences import _safe
    path = _safe(Path(destination).absolute())
    if not path.name.endswith('.pandora-harness.json'):
        raise ValueError('Use the .pandora-harness.json extension.')
    # Exclusive create: a review operation never silently overwrites a package.
    with path.open('xb') as stream:
        stream.write(data)
    return {'path': str(path), 'bytes': len(data), 'package_sha256': hashlib.sha256(data).hexdigest(),
            'item_count': len(entries), 'status': 'exported', 'executed': False}


def _load_package(path):
    from .workspace_sequences import _safe
    path = _safe(Path(path).absolute())
    if path.stat().st_size > MAX_PACKAGE_BYTES:
        raise ValueError('Package exceeds the 32 MiB portable definition limit.')
    data = path.read_bytes()
    value = json.loads(data.decode('utf8'))
    expected = {'format', 'format_version', 'host_version', 'requirements', 'items', 'notice', 'runtime_tuning', 'content_sha256'}
    if not isinstance(value, dict) or set(value) != expected or value['format'] != FORMAT or type(value['format_version']) is not int or value['format_version'] != VERSION:
        raise ValueError('Unsupported or malformed Pandora harness package.')
    if not isinstance(value['items'], list) or not isinstance(value['requirements'], dict):
        raise ValueError('Package needs definition items and host requirements.')
    if not isinstance(value['host_version'], str) or not isinstance(value['runtime_tuning'], dict) or not isinstance(value['notice'], str):
        raise ValueError('Package metadata types are invalid.')
    if value['content_sha256'] != _hash({k: v for k, v in value.items() if k != 'content_sha256'}):
        raise ValueError('Package content hash does not match; obtain or review a new export.')
    return value, hashlib.sha256(data).hexdigest()


def _validate_entry(item, settings, templates, *, scan_content=True):
    if not isinstance(item, dict) or set(item) != {'id', 'kind', 'name', 'source_revision', 'content_sha256', 'value'}:
        raise ValueError('Unexpected fields in a portable definition.')
    if (not isinstance(item['id'], str) or not isinstance(item['name'], str) or type(item['source_revision']) is not int
            or item['source_revision'] < 0 or item['content_sha256'] != _hash(item['value'])):
        raise ValueError('Invalid definition identity/revision/content hash.')
    kind, _, ident = item['id'].partition(':')
    if kind != item['kind'] or not ident:
        raise ValueError('Definition identity does not match its kind.')
    value = item['value']
    issues = _scan(value) if scan_content else []
    if issues:
        raise ValueError('Nonportable content: ' + ', '.join(sorted({r['code'] for r in issues})))
    if kind == 'skill':
        from .local_skills import validate_skill_definition
        if not isinstance(value, dict) or value.get('id') != ident:
            raise ValueError('Skill identity mismatch.')
        validate_skill_definition(value | {'expected_revision': 0})
    elif kind == 'workflow':
        from .harness_store import validate_workflow, identifier
        identifier(ident)
        if not isinstance(value, dict) or set(value) - {'id', 'title', 'description', 'graph', 'lifecycle'} or value.get('id') != ident:
            raise ValueError('Workflow identity or fields are invalid.')
        if value.get('lifecycle', 'active') not in ('draft', 'active', 'archived'):
            raise ValueError('Workflow lifecycle must be draft, active or archived.')
        if not isinstance(value.get('title'), str) or not value['title'].strip() or not isinstance(value.get('description', ''), str):
            raise ValueError('Workflow title/description must be text.')
        validate_workflow(value.get('graph'))
    elif kind == 'setting':
        from .harness_profiles import validate_profile_fields
        if ident not in PORTABLE_SETTINGS | LEGACY_QWEN_LANE_SETTINGS:
            raise ValueError('This setting is personal, machine-specific, or unsupported.')
        # The combined minimum and maximum are checked by _context_check
        # after the package (and later the selected subset) is assembled.
        validate_profile_fields(settings, {ident: value}, allow_legacy=True)
    elif kind == 'template':
        from .harness_templates import _validate
        if not isinstance(value, dict) or set(value) != {'id', 'value', 'source_hash'} or value['id'] != ident:
            raise ValueError('Malformed portable template.')
        current = templates.get(ident)
        if current is None or current['source_hash'] != value['source_hash']:
            raise ValueError('The required generic source template is missing or has changed.')
        _validate(current, value['value'])
    else:
        raise ValueError('Only reusable skills, workflows, generic templates and curated settings are portable.')


def _context_check(settings, policy, minimum):
    from .harness_profiles import validate_import_context
    result = validate_import_context(settings, policy)
    result.update(explicit_minimum=minimum, recommended=policy.get('agent_context'))
    context = result.get('requested_context')
    if minimum and (type(context) is not int or context < minimum):
        result['errors'].append('Selected context does not meet the author-declared minimum context requirement.')
    if minimum and result.get('native_context') and minimum > result['native_context']:
        result['errors'].append('Selected model native context does not meet the author-declared minimum context requirement.')
    result['valid'] = not result['errors']
    return result


def preview_import(memory, settings, path):
    package, digest = _load_package(path)
    return _preview_package(memory, settings, package, digest)


def _preview_package(memory, settings, package, digest, *, scan_content=True):
    """Shared contract checks; project examples use explicit content review."""
    local = inventory(memory, settings, scan_content=scan_content); by_id = {r['id']: r for r in local['items']}
    templates = _templates()
    items, seen, incompatible, conflicts, policy, overrides = [], set(), [], [], {}, []
    required = package['requirements']
    allowed_requirements = {'workspace_operations', 'primitive_actions', 'sandbox_javascript', 'dynamic_javascript_actions_need_runtime_validation', 'minimum_context', 'workflow_features'}
    if set(required) - allowed_requirements:
        raise ValueError('Unsupported package requirement fields.')
    features = required.get('workflow_features', {})
    if not isinstance(features, dict):
        raise ValueError('Workflow features must map capability names to versions.')
    for name, version in features.items():
        if type(version) is not int or WORKFLOW_FEATURES.get(name) != version:
            incompatible.append({'id': 'workflow_feature:' + name,
                'reason': 'Required workflow capability/version is unavailable; update Pandora before importing.'})
    for key in ('sandbox_javascript', 'dynamic_javascript_actions_need_runtime_validation'):
        if type(required.get(key)) is not bool:
            raise ValueError('JavaScript requirements must be explicit booleans.')
    minimum = required.get('minimum_context')
    if minimum is not None and (type(minimum) is not int or not 1024 <= minimum <= 262144):
        raise ValueError('Invalid explicit minimum context requirement.')
    from .workspace_registry import operation_schema
    from .capability_registry import parameter_schema
    legacy_modes = frozenset()
    for section, schema in [('workspace_operations', operation_schema), ('primitive_actions', parameter_schema)]:
        expected = required.get(section, {})
        if not isinstance(expected, dict):
            raise ValueError('Tool requirements must map names to contract hashes.')
        for name, fingerprint in expected.items():
            if not isinstance(fingerprint, str) or not _HASH.fullmatch(fingerprint):
                raise ValueError('Tool requirements need SHA-256 contract fingerprints.')
            try:
                contract = schema(name)
                if _hash(contract) != fingerprint:
                    if section == 'workspace_operations' and name == 'harness':
                        legacy_modes = legacy_harness_modes(contract, fingerprint)
                        if legacy_modes:
                            continue
                    incompatible.append({'id': section + ':' + name, 'reason': 'Host tool contract changed; review against this app version.'})
            except (KeyError, ValueError):
                incompatible.append({'id': section + ':' + name, 'reason': 'Required tool implementation is unavailable; nothing will be installed.'})
    for entry in package['items']:
        try:
            _validate_entry(entry, settings, templates, scan_content=scan_content)
            if legacy_modes and entry['kind'] == 'skill':
                # Fixed calls must also fit the declared contract. Dynamic JS
                # still requires the ordinary runtime action and permission checks.
                for step in entry['value'].get('steps', []):
                    params = step['parameters']
                    if (step['action'] == 'mini_task' and params['operation'] == 'harness'
                            and json.loads(params['payload'])['mode'] not in legacy_modes):
                        raise ValueError('This skill needs a newer harness contract than the package declares.')
            if entry['id'] in seen:
                raise ValueError('Duplicate portable item identifier.')
            seen.add(entry['id'])
            prior = by_id.get(entry['id'])
            status = 'new' if prior is None else 'identical' if _same_definition(prior, entry) else 'conflict'
            retired = entry['kind'] == 'setting' and entry['id'].partition(':')[2] in LEGACY_QWEN_LANE_SETTINGS
            if retired:
                status = 'excluded'
            elif entry['kind'] == 'setting' and status != 'identical':
                status = 'recommended'
                policy[entry['id'].partition(':')[2]] = entry['value']
            if entry['kind'] == 'template' and prior is None:
                local_template = templates[entry['value']['id']]
                overrides.append(dict(entry['value'], expected_revision=local_template.get('override_revision', 0)))
            result = dict(entry, status=status, current_value=prior['value'] if prior else None,
                          current_revision=prior['source_revision'] if prior else None,
                          reason='Retired Qwen lane control. Preserved in this package for reference; not applied. Use Qwen acceleration.'
                          if retired else 'Existing definitions are never replaced.' if status == 'conflict' else '')
            if status == 'conflict': conflicts.append(entry['id'])
        except (ValueError, KeyError, TypeError) as exc:
            result = {'id': entry.get('id', 'invalid') if isinstance(entry, dict) else 'invalid',
                      'kind': entry.get('kind', 'unknown') if isinstance(entry, dict) else 'unknown',
                      'status': 'incompatible', 'reason': str(exc)}
            incompatible.append({'id': result['id'], 'reason': str(exc)})
        items.append(result)
    try:
        actual_requirements = _requirements([r for r in package['items'] if isinstance(r, dict)])
        if legacy_modes and 'harness' in actual_requirements['workspace_operations']:
            actual_requirements['workspace_operations']['harness'] = _PRE_PATCH_HARNESS_SHA256
        if (any(actual_requirements.get(key) != required.get(key) for key in actual_requirements)
                or actual_requirements.get('workflow_features', {}) != features):
            incompatible.append({'id': 'manifest', 'reason': 'Declared requirements do not match the included definitions.'})
    except (KeyError, ValueError, TypeError):
        incompatible.append({'id': 'manifest', 'reason': 'Unable to validate required host contracts.'})
    context = _context_check(settings, policy, minimum)
    for error in context['errors']:
        incompatible.append({'id': 'runtime', 'reason': str(error)})
    from .harness_runtime_manifest import runtime_tuning_manifest
    tuning = runtime_tuning_manifest(settings)
    tuning_difference = {'imported': package['runtime_tuning'], 'current': tuning} if package['runtime_tuning'] != tuning else None
    from .harness_import_conflicts import add_conflict_options
    add_conflict_options(items, local['items'])
    return {'snapshot': local['snapshot'], 'package_sha256': digest, 'items': items,
        'local_definitions': {row['id']: {'revision': row['source_revision'], 'content_sha256': row['content_sha256']} for row in local['items']},
        'conflicts': conflicts, 'incompatible': incompatible, 'policy_changes': policy, 'template_changes': overrides,
        'requirements': deepcopy(required), 'host_version': package['host_version'],
        'context': context, 'runtime_tuning_difference': tuning_difference,
        'warnings': local['warnings'] + context['warnings'] + (['Runtime metadata differs; fixed/derived engine options are documentation only and are never imported as controls.'] if tuning_difference else []),
        'can_import': not incompatible, 'executed': False, 'default_selection': [r['id'] for r in items if r['status'] in {'new', 'recommended', 'conflict'}]}


def import_package(memory, settings, path, *, expected_snapshot, expected_package_sha256, reviewed=False, selected_ids=None, conflict_choices=None):
    if reviewed is not True:
        raise ValueError('Review the package definitions, compatibility and recommendations before importing.')
    # Shared graph lock covers the preview-to-save interval. Existing write
    # methods own their transactions and conflict checks; no effects are run.
    with memory._operation():
        preview = preview_import(memory, settings, path)
        if preview['snapshot'] != expected_snapshot or preview['package_sha256'] != expected_package_sha256:
            raise ValueError('The package or local harness changed since preview; review it again.')
        if not preview['can_import']:
            raise ValueError('Package compatibility checks failed; no definitions were imported.')
        return _apply_import_selection(memory, settings, preview, selected_ids, conflict_choices)


def _apply_import_selection(memory, settings, preview, selected_ids, conflict_choices, *, scan_content=True):
    """Caller holds the graph lock and has rechecked its review snapshot/hash."""
    from .harness_import_conflicts import resolve_selection
    plan = resolve_selection(preview, selected_ids, conflict_choices)
    selected = plan['items']
    templates = _templates()
    for item in selected:
        _validate_entry({key: item[key] for key in ('id', 'kind', 'name', 'source_revision', 'content_sha256', 'value')},
                        settings, templates, scan_content=scan_content)
    policy = {item['id'].partition(':')[2]: item['value'] for item in selected
              if item['kind'] == 'setting' and item['status'] == 'recommended'}
    context = _context_check(settings, policy, preview['requirements'].get('minimum_context'))
    if not context['valid']:
        raise ValueError('Selected recommendations are incompatible: ' + '; '.join(context['errors']))
    imported, skipped, errors, overrides = [], list(plan['skipped']), [], []
    for item in selected:
        if item['status'] == 'identical':
            skipped.append({'id': item['id'], 'reason': 'identical'}); continue
        try:
            source_id = item.get('source_item_id', item['id'])
            source_hash = item.get('source_content_sha256', item['content_sha256'])
            if item['kind'] == 'skill':
                from .local_skills import validate_skill_definition
                value = validate_skill_definition(item['value'] | {'expected_revision': 0})
                saved = memory._skill_write(value, source='user', activity_id=None, operation='update', initial_enabled=False)
                imported.append({'id': item['id'], 'source_id': source_id, 'enabled': False, 'local_revision': saved['revision'],
                                 'source_revision': item['source_revision'], 'content_sha256': item['content_sha256'], 'source_content_sha256': source_hash})
            elif item['kind'] == 'workflow':
                saved = memory.save_harness_workflow(item['value'] | {'managed_by': 'user'}, expected_revision=0, source='user',
                    provenance={'origin': 'imported', 'package': {'id': preview['package_sha256'], 'item_id': source_id,
                        'source_revision': item['source_revision'], 'content_sha256': source_hash}})
                imported.append({'id': item['id'], 'source_id': source_id, 'executed': False, 'local_revision': saved['revision'],
                                 'source_revision': item['source_revision'], 'content_sha256': item['content_sha256'], 'source_content_sha256': source_hash})
            elif item['kind'] == 'template':
                overrides.extend(r for r in preview['template_changes'] if r['id'] == item['value']['id'])
        except Exception as exc:
            errors.append({'id': item['id'], 'reason': str(exc)})
            break
    return {'status': 'partial' if errors else 'imported', 'imported': imported, 'skipped': skipped,
            'errors': errors, 'policy_changes': policy, 'template_changes': overrides, 'settings_applied': False,
            'templates_applied': False, 'executed': False, 'package_sha256': preview['package_sha256'],
            'context': context, 'warnings': context['warnings'], 'id_mapping': plan['id_mapping'],
            'conflict_choices': plan['conflict_choices'], 'omitted_definition_ids': plan['omitted_definition_ids']}
