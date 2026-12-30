"""Host-owned controller jobs over existing, permission-checked operations."""
from copy import deepcopy
import json


READ_OPERATIONS = frozenset({
    'read', 'read_lines', 'list', 'list_artifacts', 'inspect_artifact',
    'tool_help', 'blender_help', 'blender_api', 'cad_help', 'cad_api',
    'browser_observe', 'review_artifact', 'document_inspect', 'document_help',
})
READ_MODES = {
    'research': {'read', 'context', 'status'},
    'library': {'search', 'read', 'list'},
    'project': {'capabilities', 'list', 'inspect', 'status', 'logs', 'changes', 'observe'},
}
TEST_OPERATIONS = frozenset({'browser_test', 'geometry_check', 'validate_gcode'})


def _decode(value):
    def pairs(items):
        result = dict(items)
        if len(result) != len(items):
            raise ValueError('Duplicate controller request keys.')
        return result
    return json.loads(value, object_pairs_hook=pairs,
                      parse_constant=lambda value: (_ for _ in ()).throw(ValueError('Non-finite JSON.')))


def request_schema():
    from .controller_tasks import request_schema as task_schema
    name = {'type': 'string', 'pattern': '^[A-Za-z][A-Za-z0-9_-]{0,63}$'}
    pointer = {'type': 'string', 'pattern': r'^(?:/(?:[^~]|~[01])*)?$'}
    source = {'oneOf': [
        {'type': 'object', 'required': ['id', 'read'], 'additionalProperties': False,
         'properties': {'id': name, 'read': {'type': 'object'}, 'pointer': pointer}},
        {'type': 'object', 'required': ['id', 'activity_id'], 'additionalProperties': False,
         'properties': {'id': name, 'activity_id': {'type': 'string', 'minLength': 1}, 'pointer': pointer}},
    ]}
    task = deepcopy(task_schema())
    task['properties']['id'] = name
    task['required'] = ['id', *task['required']]
    variants = []
    for mode in ('run', 'prepare'):
        variants.append({'type': 'object', 'required': ['mode', 'sources', 'tasks'],
            'additionalProperties': False, 'properties': {'mode': {'const': mode},
                'sources': {'type': 'array', 'minItems': 1, 'maxItems': 128, 'items': source},
                'tasks': {'type': 'array', 'minItems': 1, 'maxItems': 8, 'items': task}}})
    for mode in ('collect', 'cancel'):
        variants.append({'type': 'object', 'required': ['mode', 'id'], 'additionalProperties': False,
            'properties': {'mode': {'const': mode}, 'id': {'type': 'string', 'pattern': '^[a-f0-9]{32}$'}}})
    variants.append({'type': 'object', 'required': ['mode', 'objective', 'steps', 'checks'],
        'additionalProperties': False, 'properties': {
            'mode': {'const': 'test'}, 'objective': {'type': 'string', 'minLength': 1},
            'steps': {'type': 'array', 'minItems': 1, 'maxItems': 4, 'items': {'type': 'object'}},
            'checks': {'type': 'array', 'minItems': 1, 'items': {'type': 'object',
                'required': ['step', 'pointer', 'equals'], 'additionalProperties': False,
                'properties': {'step': {'type': 'integer', 'minimum': 0, 'maximum': 3},
                               'pointer': pointer, 'equals': {}}}},
        }})
    return {'oneOf': variants}


def read_request(value):
    from .mini_task_contract import validate_mini_task
    if not isinstance(value, dict) or value.get('operation') not in READ_OPERATIONS | set(READ_MODES):
        raise ValueError('Controller evidence requires a registered read-only operation.')
    request = validate_mini_task(deepcopy(value))
    operation = request['operation']
    if operation in READ_OPERATIONS:
        return request
    if operation in READ_MODES and _decode(request['payload']).get('mode') in READ_MODES[operation]:
        return request
    raise ValueError('Controller evidence needs a supported read-only operation or a saved activity receipt.')


def test_request(value):
    from .mini_task_contract import validate_mini_task
    if not isinstance(value, dict) or value.get('operation') not in READ_OPERATIONS | set(READ_MODES) | TEST_OPERATIONS | {'browser_action'}:
        raise ValueError('Controller tests accept only explicit supported inspection or interaction steps.')
    request = validate_mini_task(deepcopy(value))
    operation = request['operation']
    if operation in TEST_OPERATIONS:
        return request
    if operation == 'browser_action' and request['kind'] in {'click', 'fill', 'press', 'scroll', 'select', 'back'}:
        return request
    if operation == 'project' and _decode(request['payload']).get('mode') in {'observe', 'interact', 'test', 'replay'}:
        return request
    return read_request(request)


def validate_request(payload):
    from jsonschema import Draft202012Validator
    from .controller_tasks import validate_task_request
    value = _decode(payload) if isinstance(payload, str) else deepcopy(payload)
    if not isinstance(value, dict):
        raise ValueError('Controller payload must be an object.')
    selected = next((v for v in request_schema()['oneOf'] if v['properties']['mode']['const'] == value.get('mode')), None)
    if selected is None:
        raise ValueError('Controller mode: run, prepare, collect, cancel or test.')
    error = next(Draft202012Validator(selected).iter_errors(value), None)
    if error:
        raise ValueError('Controller /' + '/'.join(map(str, error.absolute_path)) + ': ' + error.message)
    if value['mode'] in ('run', 'prepare'):
        source_ids = [source['id'] for source in value['sources']]
        task_ids = [task['id'] for task in value['tasks']]
        if len(set(source_ids)) != len(source_ids) or len(set(task_ids)) != len(task_ids):
            raise ValueError('Source and task aliases must be unique within their lists.')
        for source in value['sources']:
            if 'read' in source:
                source['read'] = read_request(source['read'])
        for task in value['tasks']:
            validate_task_request({key: item for key, item in task.items() if key != 'id'})
            if not set(task['source_ids']) <= set(source_ids):
                raise ValueError('Each task must reference declared evidence sources.')
        used_sources = {source for task in value['tasks'] for source in task['source_ids']}
        if used_sources != set(source_ids):
            raise ValueError('Declare only the evidence sources used by these tasks.')
    elif value['mode'] == 'test':
        value['steps'] = [test_request(step) for step in value['steps']]
        if any(check['step'] >= len(value['steps']) for check in value['checks']):
            raise ValueError('A test check must reference an existing step.')
    return value
