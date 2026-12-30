"""Deterministic parameter copies from explicit inputs and observed receipts."""
from copy import deepcopy
import json
import re
import uuid


# Only typed receipt fields. Neither runner treats a dotted destination as
# permission to modify arbitrary JSON, change an operation, or inject code.
PAYLOAD_FIELDS = ('payload.run_id', 'payload.expected_revision', 'payload.task_id',
                  'payload.id', 'payload.candidate_id', 'payload.revision',
                  'payload.content_offset', 'payload.offset')
_POLICY_INPUT = 'payload.policy'
_VISUAL_INPUT = 'visual_request'
_VISUAL_MODES = ('observe', 'interact', 'test', 'replay')
_CONTROLLER_INPUTS = ('payload.sources', 'payload.tasks', 'payload.steps', 'payload.checks', 'payload.objective')
_PAYLOAD_TARGETS = (*PAYLOAD_FIELDS, _POLICY_INPUT, _VISUAL_INPUT, *_CONTROLLER_INPUTS)


def payload_input_schema(field):
    if field in _CONTROLLER_INPUTS:
        return {'type': 'string', 'minLength': 1} if field == 'payload.objective' else {'type': 'array', 'minItems': 1}
    if field == _VISUAL_INPUT:
        return {'type': 'object',
                'description': 'Use a ready native run_id. Choose observe, interact with actions, test with path and '
                               'expected_sha256, or replay with from_run_id and test_id. See code.interactive_testing.'}
    if field == _POLICY_INPUT:
        return {'type': 'object', 'description': 'Ranking policy. Supply the complete policy for this run.'}
    if field == 'payload.expected_revision':
        return {'type': 'integer', 'minimum': 1}
    if field in ('payload.id', 'payload.task_id', 'payload.candidate_id'):
        return {'type': 'string', 'pattern': r'^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$'}
    return {}


def payload_binding_names(parameters):
    """Offer only fields already present in this node's literal template."""
    operation = parameters.get('operation')
    if operation not in ('research', 'market_research', 'project', 'controller_task'):
        return []
    try:
        payload = _payload(parameters)
    except (ValueError, TypeError, RecursionError):
        return []
    mode = payload['mode']
    if operation == 'controller_task':
        keys = {'run': ('sources', 'tasks'), 'prepare': ('sources', 'tasks'),
                'collect': ('id',), 'cancel': ('id',), 'test': ('objective', 'steps', 'checks')}.get(mode, ())
        return ['payload.' + key for key in keys if key in payload]
    if operation == 'project':
        keys = {'launch': ('expected_revision',), 'status': ('run_id',), 'logs': ('run_id',),
                'observe': ('run_id',)}.get(mode, ())
    elif operation == 'market_research':
        keys = ('task_id', 'expected_revision') if mode == 'capture' else ()
    elif mode == 'create':
        return []
    else:
        keys = ['task_id', 'expected_revision', 'id', 'candidate_id']
        if mode in ('read', 'context'):
            keys.extend(('offset', 'content_offset', 'revision'))
        if mode == 'rank':
            keys.append('policy')
    fields = ['payload.' + key for key in keys if key in payload]
    if operation == 'project' and mode in _VISUAL_MODES:
        fields.append(_VISUAL_INPUT)
    return fields


def binding_schema():
    """One parameter binding, shared by saved graphs and authoring tools."""
    pointer = {'type': 'string', 'pattern': r'^(?:/(?:[^~]|~[01])*)?$'}
    encoding = {'enum': ['value', 'json'], 'default': 'value'}
    return {'oneOf': [
        {'type': 'object', 'required': ['source', 'pointer'], 'additionalProperties': False,
         'properties': {'source': {'const': 'inputs'}, 'pointer': pointer, 'encoding': encoding}},
        {'type': 'object', 'required': ['source', 'node', 'pointer'], 'additionalProperties': False,
         'properties': {'source': {'const': 'receipt'}, 'pointer': pointer, 'encoding': encoding,
                        'node': {'type': 'string', 'pattern': '^[A-Za-z0-9_-]{1,96}$'}}}]}


def json_pointer(value, path):
    if not path:
        return True, value
    try:
        for part in path[1:].split('/'):
            part = part.replace('~1', '/').replace('~0', '~')
            if isinstance(value, list):
                if not re.fullmatch(r'0|[1-9][0-9]*', part):
                    return False, None
                value = value[int(part)]
            else:
                value = value[part]
        return True, value
    except (KeyError, TypeError, IndexError, ValueError):
        return False, None


def _payload(parameters):
    def pairs(items):
        value = dict(items)
        if len(value) != len(items):
            raise ValueError('Duplicate keys in a bound payload.')
        return value

    raw = parameters.get('payload')
    value = json.loads(raw, object_pairs_hook=pairs) if isinstance(raw, str) else None
    if not isinstance(value, dict) or not isinstance(value.get('mode'), str):
        raise ValueError('Payload bindings require a JSON object with a literal mode.')
    return value


def _set_input(parameters, field, value):
    key = field.removeprefix('payload.')
    payload = _payload(parameters)
    if parameters['operation'] == 'controller_task':
        from .controller_job_contract import request_schema
        from jsonschema import Draft202012Validator
        branch = next((item for item in request_schema()['oneOf']
                       if item['properties']['mode']['const'] == payload['mode']), None)
        if branch is None or field not in payload_binding_names(parameters):
            raise ValueError('Controller binding must preserve its literal mode and declared fields.')
        error = next(Draft202012Validator(branch['properties'][key]).iter_errors(value), None)
        if error:
            raise ValueError(f'Invalid controller input {field}: {error.message}')
        payload[key] = deepcopy(value)
        parameters['payload'] = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
        return
    if field == _VISUAL_INPUT:
        # Only explicit run inputs may choose how to exercise the current
        # preview. The ordinary project validator still checks the full call.
        if (parameters['operation'] != 'project' or payload['mode'] not in _VISUAL_MODES
                or not isinstance(value, dict) or value.get('mode') not in _VISUAL_MODES):
            raise ValueError('A visual request needs project observe, interact, test or replay.')
        parameters['payload'] = json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
        return
    schema = payload_input_schema(field)
    if (parameters['operation'] != 'research' or payload['mode'] == 'create' or key not in payload
            or (field == _POLICY_INPUT and (payload['mode'] != 'rank' or not isinstance(value, dict)))
            or not schema or (schema['type'] == 'integer' and (type(value) is not int or value < 1))
            or (schema['type'] == 'string' and (not isinstance(value, str) or not re.fullmatch(schema['pattern'], value)))):
        raise ValueError(f'Use a valid research ID or positive workspace revision for {field}.')
    payload[key] = value
    parameters['payload'] = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(',', ':'))


def _record_kind(origin, pointer):
    """Identify the collection from the producing contract, never just a string ID."""
    from .research_analytics import BUILDERS
    mode = origin['mode']
    if pointer == '/result/ranking_id' and mode in ('rank', 'verify'):
        return 'rankings'
    if pointer == '/result/record_id':
        if mode in BUILDERS:
            return BUILDERS[mode][2]
        if mode in ('read', 'verify'):
            return origin.get('kind')
    if mode == 'capture' and re.fullmatch(r'/result/source_evidence_ids/(?:0|[1-9][0-9]*)', pointer):
        return 'evidence'
    if mode == 'read' and 'id' not in origin:
        if re.fullmatch(r'/result/rows/(?:0|[1-9][0-9]*)/id', pointer):
            return origin.get('kind')
        match = re.fullmatch(r'/result/recent_result_ids/(rankings|analyses)/(?:0|[1-9][0-9]*)', pointer)
        if match and 'kind' not in origin:
            return match[1]
    return None


def _payload_witness(key, operation, dest, source, origin, pointer):
    """Match producer and consumer contracts before any operation dispatch."""
    mode = dest['mode']
    if operation == source == 'controller_task':
        if (key == 'id' and mode in ('collect', 'cancel') and origin['mode'] in ('run', 'prepare')
                and pointer == '/result/id'):
            return '0' * 32
        raise ValueError('Use the exact controller job id from a run/prepare receipt.')
    if operation == source == 'project':
        from .project_contract import project_path
        if (key == 'run_id' and mode in ('status', 'logs', 'observe')
                and pointer == '/result/run/run_id' and origin['mode'] in ('launch', 'status', 'logs', *_VISUAL_MODES)):
            return str(uuid.UUID(int=0))
        if (key == 'expected_revision' and mode == 'launch' and pointer == '/result/project/revision'
                and origin['mode'] in ('save', 'inspect', 'list')
                and project_path(origin.get('project_path', '')) == project_path(dest.get('project_path', ''))):
            return '0' * 64
        raise ValueError('Use a matching project revision for launch or a run ID for status, logs or observe.')
    if ((operation == 'research' or operation == 'market_research' and mode == 'capture')
            and (source == 'research' or source == 'market_research' and origin['mode'] == 'capture')
            and mode != 'create'):
        if key == 'task_id' and pointer == '/result/task_id':
            return 'workspace'
        if key == 'expected_revision' and pointer in ('/result/revision', '/result/workspace_revision'):
            return 1
        if key == 'id' and mode in ('verify', 'read'):
            kind = dest.get('kind', 'rankings' if mode == 'verify' else None)
            if kind and _record_kind(origin, pointer) == kind:
                return 'record'
        if key == 'candidate_id' and mode == 'cost' and _record_kind(origin, pointer) == 'candidates':
            return 'candidate'
        if mode == origin['mode'] and dest.get('kind') == origin.get('kind'):
            if (key == 'offset' and mode in ('read', 'context') and pointer == '/result/next_offset'
                    and all(dest.get(name) == origin.get(name) for name in ('query', 'focus', 'known', 'columns', 'view'))):
                return 1
            if mode == 'read' and 'id' in dest:
                if key == 'revision' and pointer == '/result/record_revision':
                    return 1
                if key == 'content_offset' and pointer == '/result/next_content_offset':
                    return 1
    raise ValueError(f'Unsupported binding destination or source for {operation}/{mode} payload.{key} at {pointer}.')


def resolve_payload_bindings(parameters, references, *, preflight, template=False):
    """Fill only allowlisted fields, preserving exact scalar types and scope.

    references maps destination to (producer parameters, pointer, host receipt).
    Saved workflows retain valid placeholders. Ad hoc sequences omit literals.
    """
    if not references:
        return
    dest = _payload(parameters)
    # Scope first, then identity, then cursor and revision pins.
    for target in sorted(references, key=lambda field: (field != 'payload.task_id', field != 'payload.id',
                                                        field in ('payload.offset', 'payload.content_offset'))):
        source, pointer, receipt = references[target]
        key = target.removeprefix('payload.')
        if (key in dest) != template:
            if template:
                raise ValueError(f'Provide a valid placeholder for {target} in the saved node.')
            raise ValueError(f'Omit the literal {target} when supplying a binding.')
        origin = _payload(source)
        witness = _payload_witness(key, parameters['operation'], dest, source['operation'], origin, pointer)
        if preflight:
            if ('payload.task_id' not in references and 'payload.task_id' not in parameters.get('bindings', {})
                    and origin.get('task_id') and dest.get('task_id')
                    and origin['mode'] != 'create' and 'payload.task_id' not in source.get('bindings', {})
                    and origin['task_id'] != dest['task_id']):
                raise ValueError('Bound receipts must belong to the same research workspace.')
            dest[key] = witness
            continue
        from .workspace_sequences import _failure
        if (_failure(receipt) or receipt.get('ok') is not True or receipt.get('operation') != source['operation']):
            raise ValueError(f'{target} requires a matching successful receipt.')
        exists, value = json_pointer(receipt, pointer)
        if (not exists or type(value) is not type(witness) or
                (value < 1 if type(witness) is int else not value)):
            raise ValueError(f'Missing or invalid {target} from {pointer}.')
        dest[key] = value
        if parameters['operation'] not in ('project', 'controller_task'):
            result = receipt.get('result', {})
            if not result.get('task_id') or result['task_id'] != dest.get('task_id'):
                raise ValueError('Bound receipts must belong to the same research workspace.')
            if key in ('content_offset', 'revision', 'offset'):
                if result.get('record_id') != dest.get('id'):
                    raise ValueError('A page binding must continue the same record or collection.')
                # Cursor positions are valid only against the version that
                # produced them. The ordinary tool rechecks these pins.
                if key != 'revision':
                    pin = 'revision' if key == 'content_offset' else 'expected_revision'
                    version = (result.get('record_revision') if key == 'content_offset'
                               else result.get('workspace_revision', result.get('revision')))
                    if type(version) is not int or version < 1 or dest.get(pin, version) != version:
                        raise ValueError(f'Paging requires the same {pin} as the observed result.')
                    dest[pin] = version
    parameters['payload'] = json.dumps(dest, ensure_ascii=False, allow_nan=False, separators=(',', ':'))


def validate_bindings(node, index):
    """Allow parameter copies and scoped, typed payload references."""
    bindings = node.get('bindings', {})
    if not isinstance(bindings, dict):
        raise ValueError(f"{node['id']}: bindings must be an object keyed by parameter name.")
    references = {}
    for field, binding in bindings.items():
        if field == 'operation' or field not in node['parameters'] and field not in _PAYLOAD_TARGETS:
            raise ValueError(f"{node['id']}: bind an existing parameter other than operation.")
        if not isinstance(binding, dict) or binding.get('source') not in ('inputs', 'receipt'):
            raise ValueError(f"{node['id']}: binding source must be inputs or receipt.")
        required = {'source', 'pointer'} | ({'node'} if binding['source'] == 'receipt' else set())
        if not required <= set(binding) <= required | {'encoding'}:
            raise ValueError(f"{node['id']}: binding fields must be {sorted(required)}.")
        if binding.get('encoding', 'value') not in ('value', 'json'):
            raise ValueError(f"{node['id']}: binding encoding must be value or json.")
        pointer = binding['pointer']
        if not isinstance(pointer, str) or (pointer and not pointer.startswith('/')) or re.search(r'~(?![01])', pointer):
            raise ValueError(f"{node['id']}: binding pointer must be a JSON pointer.")
        if binding['source'] == 'receipt':
            source = binding['node']
            if not isinstance(source, str) or source not in index or index[source]['kind'] != 'operation' or source == node['id']:
                raise ValueError(f"{node['id']}: bind a receipt from another operation node.")
            if field == 'payload':
                raise ValueError(f"{node['id']}: a receipt cannot replace a whole payload. Keep the mode literal and bind typed fields.")
        if field in _PAYLOAD_TARGETS:
            if binding.get('encoding', 'value') != 'value' or 'payload' in bindings:
                raise ValueError(f"{node['id']}: payload fields require typed receipt values and a fixed payload.")
            if field == _VISUAL_INPUT:
                if binding['source'] != 'inputs' or len(bindings) != 1:
                    raise ValueError(f"{node['id']}: visual_request must be the only link and come from run inputs.")
                _set_input(dict(node['parameters']), field, _payload(node['parameters']))
                continue
            if field in _CONTROLLER_INPUTS and binding['source'] != 'inputs':
                raise ValueError('Controller source/task/scenario definitions must come from explicit run inputs.')
            if binding['source'] == 'inputs':
                parameters = dict(node['parameters'])
                _set_input(parameters, field, _payload(parameters).get(field.removeprefix('payload.')))
                continue
            producer = index[binding['node']]
            if 'payload' in producer.get('bindings', {}) or _VISUAL_INPUT in producer.get('bindings', {}):
                raise ValueError(f"{node['id']}: payload fields require a fixed producer mode.")
            references[field] = (dict(producer['parameters'], bindings=producer.get('bindings', {})), pointer, None)
    resolve_payload_bindings(dict(node['parameters'], bindings=bindings), references, preflight=True, template=True)


def bound_parameters(node, inputs, receipts, *, index=None):
    """Resolve copies, then apply the full ordinary contract before any effect."""
    from .mini_task_contract import validate_mini_task
    parameters = deepcopy(node['parameters'])
    references = {}
    for field, binding in node.get('bindings', {}).items():
        if binding['source'] == 'inputs':
            source = inputs
        else:
            if field in ('payload', _VISUAL_INPUT):
                raise ValueError('A receipt cannot replace a whole payload.')
            if binding['node'] not in receipts:
                raise ValueError(f"{node['id']}: binding receipt {binding['node']} has not executed on this path.")
            source = receipts[binding['node']]
        if field in PAYLOAD_FIELDS and binding['source'] == 'receipt':
            references[field] = (index[binding['node']]['parameters'], binding['pointer'], source)
            continue
        exists, value = json_pointer(source, binding['pointer'])
        if not exists:
            raise ValueError(f"{node['id']}: missing binding for {field} at {binding['pointer']}.")
        if field in _PAYLOAD_TARGETS:
            _set_input(parameters, field, value)
            continue
        parameters[field] = (json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
                             if binding.get('encoding') == 'json' else deepcopy(value))
    resolve_payload_bindings(parameters, references, preflight=False, template=True)
    return validate_mini_task(parameters)


def validate_run_inputs(graph, inputs):
    """Resolve every known input now; defer cross-field checks needing receipts."""
    for node in graph['nodes']:
        if node['kind'] != 'operation':
            continue
        bindings = node.get('bindings', {})
        for field, binding in bindings.items():
            if binding['source'] == 'inputs':
                exists, value = json_pointer(inputs, binding['pointer'])
                if not exists:
                    raise ValueError(f"{node['id']}: missing binding for {field} at {binding['pointer']}.")
                if field in _PAYLOAD_TARGETS:
                    params = dict(node['parameters'])
                    _set_input(params, field, value)
                    if field == _POLICY_INPUT:
                        from .mini_task_contract import validate_mini_task
                        validate_mini_task(params)
        if all(binding['source'] == 'inputs' for binding in bindings.values()):
            bound_parameters(node, inputs, {})
        elif node['parameters']['operation'] == 'review_artifact' and bindings.get('goal', {}).get('source') == 'inputs':
            # Check the visible goal before any input can reach a preview.
            # The reviewed image paths still come exclusively from receipts.
            bound_parameters(dict(node, bindings={'goal': bindings['goal']}), inputs, {})
