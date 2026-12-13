"""Host-only documentation for exact registered actions; never action dispatch."""
import json
from collections import OrderedDict
from copy import deepcopy
import threading

_LOCK = threading.RLock()
DEFAULT_PAGE_CHARS = 12000
MAX_PAGE_CHARS = 24000


def uses_host_documentation(ident, mode=None):
    from .workspace_registry import WORKSPACE_REGISTRY
    return (mode is not None or ident not in WORKSPACE_REGISTRY
            or WORKSPACE_REGISTRY[ident]['host_only'])


def _mode_variants(schema):
    """Only project alternatives with an explicit, required mode discriminator."""
    if not isinstance(schema, dict):
        return None, []
    for keyword in ('oneOf', 'anyOf'):
        alternatives = schema.get(keyword)
        if not isinstance(alternatives, list) or not alternatives:
            continue
        variants = []
        for branch in alternatives:
            if not isinstance(branch, dict) or 'mode' not in branch.get('required', ()):
                break
            discriminator = branch.get('properties', {}).get('mode', {})
            names = ([discriminator['const']] if 'const' in discriminator else discriminator.get('enum', []))
            if not names or any(not isinstance(name, str) for name in names):
                break
            variants.append((names, branch))
        else:
            # Positional references into alternatives cannot survive pruning.
            encoded = json.dumps(schema, separators=(',', ':'))
            if f'"$ref":"#/{keyword}/' not in encoded:
                return keyword, variants
    return None, []


def prepare_guide(guide, mode=None):
    """Order documentation and optionally select one declared payload mode.

    This does not validate or rewrite an executable request. Wrapper constraints
    and nested conditionals remain intact in the projected schema.
    """
    result = deepcopy(guide)
    schema = result.get('payload_schema')
    parameters = result.get('parameters')
    payload = parameters.get('properties', {}).get('payload', {}) if isinstance(parameters, dict) else {}
    if isinstance(schema, dict) and isinstance(payload, dict) and payload.get('contentSchema') == schema:
        # contentSchema is a documentation annotation for a serialized string.
        # Display its identical schema once; the execution contract is untouched.
        del payload['contentSchema']
        result['payload_contract'] = 'parameters.payload is a JSON string; its schema is shown once in payload_schema. Only the duplicate contentSchema documentation annotation is omitted.'
    keyword, variants = _mode_variants(schema)
    modes = list(dict.fromkeys(name for names, _ in variants for name in names))
    if modes:
        result['modes'] = modes
        result['mode_help'] = 'Request tool_help with this id and mode set to one exact name above; omit mode for the complete guide.'
    if mode is not None:
        if not modes or mode not in modes:
            raise ValueError('Unsupported documentation mode ' + repr(mode) + ' for ' + repr(result['id'])
                             + '. Available payload modes: ' + (', '.join(modes) or 'none')
                             + '. Omit mode for the complete guide.')
        result['payload_schema'][keyword] = [branch for names, branch in variants if mode in names]
        result['selected_mode'] = mode
        result['schema_selection'] = 'One declared payload mode; outer and nested schema constraints are preserved.'
        auxiliary = [key for key in result if key.endswith('_schema') and key != 'payload_schema']
        if auxiliary:
            result['additional_schema_help'] = {
                'fields': auxiliary, 'request': {'operation': 'tool_help', 'id': result['id']},
                'note': 'Supplementary schemas remain in the complete guide; selected payload validation is unchanged.'}
            for key in auxiliary:
                del result[key]
    first = ('id', 'action', 'operation', 'documentation_only', 'namespace', 'permission_notice',
             'use_when', 'invocation', 'selected_mode', 'modes', 'mode_help', 'schema_selection',
             'additional_schema_help', 'enabled', 'research_permissions', 'scope', 'verification', 'contract', 'payload_contract', 'parameters')
    ordered = {key: result[key] for key in first if key in result}
    ordered.update({key: value for key, value in result.items() if key not in ordered})
    return ordered


def registered_action_id(ident):
    from .conversation_tools import TOOL_SCHEMAS
    return isinstance(ident, str) and ident in TOOL_SCHEMAS


def documentation_page(params, *, controller=None, foreground=False):
    from .tool_manual import tool_manual, workspace_operation_manual
    from .mini_task_executor import text_page
    from .workspace_registry import WORKSPACE_REGISTRY

    ident = params['id']
    workspace = ident in WORKSPACE_REGISTRY
    if not workspace and not registered_action_id(ident):
        raise ValueError('Unregistered action documentation ID: ' + repr(ident))
    namespace = 'workspace_operation' if workspace else 'action'
    mode = params.get('mode')
    key = (ident, mode, foreground)
    with _LOCK:
        cached = getattr(controller, '_tool_documentation_sources', None)
        if cached is None:
            cached = OrderedDict()
            if controller is not None:
                controller._tool_documentation_sources = cached
        if params.get('offset', 0):
            if key not in cached:
                raise ValueError(f'Documentation snapshot unavailable; read tool_help id={ident!r}, mode={mode!r} with offset=0 again.')
            content = cached[key]
        else:
            guide = (workspace_operation_manual(ident, ()) if workspace else
                     next(row for row in tool_manual((), foreground=foreground) if row['id'] == ident))
            # Permission is live metadata; cached source offsets stay stable.
            guide.pop('enabled', None)
            guide.update(documentation_only=True, namespace=namespace,
                         permission_notice='Documentation grants no permission. Current policy and execution checks still apply.')
            guide = prepare_guide(guide, mode)
            content = json.dumps(guide, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
            if len(content) <= 1024 * 1024:
                cached[key] = content
                cached.move_to_end(key)
                while len(cached) > 16:
                    cached.popitem(last=False)
    enabled = None
    policy = None
    action = 'mini_task' if workspace else ident
    if foreground and callable(getattr(controller, 'current', None)):
        from .conversation_tools import conversation_action_names, conversation_policy
        settings = controller.current()
        enabled = action in conversation_action_names(settings)
        if ident in {'research', 'market_research'}:
            policy = conversation_policy(settings)
    elif not foreground:
        policy = getattr(getattr(getattr(controller, 'idle', None), 'engine', None), 'policy', None)
        if policy is not None:
            from .reflection import allowed_actions
            enabled = action in allowed_actions(policy)
    permissions = {}
    if ident in {'research', 'market_research'}:
        from .research_tools import research_permissions, research_updates
        permissions['research_permissions'] = research_permissions(policy,
            invocation_source='conversation' if foreground else 'autonomous')
        if (research_updates(ident, mode)
                and permissions['research_permissions']['updates_enabled'] is False):
            enabled = False
    from .limits_policy import limit_mode
    page_params = (dict(params, limit=params.get('limit', DEFAULT_PAGE_CHARS))
                   if limit_mode('guide_read_chars') == 'default' else dict(params))
    page = text_page(content, page_params)
    if page['next_offset'] is not None:
        page['next_call'] = {'action': 'mini_task', 'parameters': dict(page_params, offset=page['next_offset'],
            limit=page.get('page_limit', page_params.get('limit', DEFAULT_PAGE_CHARS)))}
    return dict(page, documentation_only=True, documentation_id=ident, documentation_mode=mode,
                documentation_namespace=namespace, enabled=enabled, permission_known=enabled is not None,
                code_executed=False, artifact_created=False, **permissions,
                read_self={'action': 'read_self', 'parameters': {'section': 'tools', 'id': ident}})
