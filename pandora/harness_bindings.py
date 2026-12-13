"""Deterministic parameter copies from explicit inputs and observed receipts."""
from copy import deepcopy
import json
import re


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


def validate_bindings(node, index):
    """Bindings replace existing top-level parameters; the operation is fixed."""
    bindings = node.get('bindings', {})
    if not isinstance(bindings, dict):
        raise ValueError(f"{node['id']}: bindings must be an object keyed by parameter name.")
    for field, binding in bindings.items():
        if field == 'operation' or field not in node['parameters']:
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


def bound_parameters(node, inputs, receipts):
    """Resolve copies, then apply the full ordinary contract before any effect."""
    from .mini_task_contract import validate_mini_task
    parameters = deepcopy(node['parameters'])
    for field, binding in node.get('bindings', {}).items():
        if binding['source'] == 'inputs':
            source = inputs
        else:
            if binding['node'] not in receipts:
                raise ValueError(f"{node['id']}: binding receipt {binding['node']} has not executed on this path.")
            source = receipts[binding['node']]
        exists, value = json_pointer(source, binding['pointer'])
        if not exists:
            raise ValueError(f"{node['id']}: missing binding for {field} at {binding['pointer']}.")
        parameters[field] = (json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
                             if binding.get('encoding') == 'json' else deepcopy(value))
    return validate_mini_task(parameters)


def validate_run_inputs(graph, inputs):
    """Resolve every known input now; defer cross-field checks needing receipts."""
    for node in graph['nodes']:
        if node['kind'] != 'operation':
            continue
        bindings = node.get('bindings', {})
        for field, binding in bindings.items():
            if binding['source'] == 'inputs' and not json_pointer(inputs, binding['pointer'])[0]:
                raise ValueError(f"{node['id']}: missing binding for {field} at {binding['pointer']}.")
        if all(binding['source'] == 'inputs' for binding in bindings.values()):
            bound_parameters(node, inputs, {})
