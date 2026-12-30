"""Lossless run-input form hints from saved bindings; no new execution schema.

Bindings remain authoritative. Nested inputs are edited as complete JSON values
so the form never guesses whether a numeric JSON-pointer segment is an array.
"""
from copy import deepcopy
import json


_MISSING = object()


def parse_inputs(text):
    """Read a finite JSON object without silently dropping duplicate fields."""
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError(f'Inputs: duplicate field {key!r}.')
            result[key] = value
        return result
    try:
        value = json.loads(text, object_pairs_hook=pairs)
    except json.JSONDecodeError as exc:
        raise ValueError(f'Inputs, line {exc.lineno}, column {exc.colno}: {exc.msg}.') from None
    if not isinstance(value, dict):
        raise ValueError('Inputs: enter a JSON object.')
    try:
        json.dumps(value, allow_nan=False)
    except ValueError:
        raise ValueError('Inputs: numbers must be finite JSON values.') from None
    return value


def _same(left, right):
    # bool/int and int/float must not become interchangeable form defaults.
    return json.dumps(left, sort_keys=True, allow_nan=False) == json.dumps(right, sort_keys=True, allow_nan=False)


def _default(rule, parameters, field, encoding):
    if field == 'visual_request' and parameters.get('operation') == 'project':
        # A typed visual request replaces the preview node's full payload.
        field, encoding = 'payload', 'json'
    value = parameters.get(field, rule.get('default', _MISSING))
    if parameters.get('operation') == 'controller_task' and field.startswith('payload.'):
        # Typed controller bindings retain their public example in the literal
        # payload. Show that saved value; never inspect receipts or prior runs.
        try:
            payload = json.loads(parameters.get('payload', ''))
            value = payload.get(field.removeprefix('payload.'), value) if isinstance(payload, dict) else value
        except (ValueError, TypeError):
            pass
    if value is _MISSING:
        return value
    if encoding == 'json':
        try:
            value = json.loads(value)
        except (ValueError, TypeError):
            return _MISSING
    try:
        json.dumps(value, allow_nan=False)
    except (ValueError, TypeError):
        return _MISSING
    return deepcopy(value)


def _put_default(value, parts, candidate):
    """Combine only unambiguous object paths; refuse conflicting suggestions."""
    if not parts:
        if value is _MISSING:
            return deepcopy(candidate)
        if not _same(value, candidate):
            raise ValueError('Conflicting saved input suggestions.')
        return value
    if any(part.isdecimal() or part == '-' for part in parts):
        raise ValueError('Container type needs explicit run input.')
    if value is _MISSING:
        value = {}
    if not isinstance(value, dict):
        raise ValueError('Conflicting saved input containers.')
    head, *tail = parts
    value[head] = _put_default(value.get(head, _MISSING), tail, candidate)
    return value


def input_fields(graph):
    """Return top-level form rows, exact pointers and conservative defaults.

Only declared input bindings appear. A top-level binding can use its tool's
scalar/array/object schema; nested or conflicting bindings stay JSON. No field
is inferred from the task prompt, previous runs or project data.
"""
    from .workspace_registry import operation_schema
    from .harness_bindings import payload_input_schema
    grouped, whole_object, schemas = {}, False, {}
    for node in (graph or {}).get('nodes', []):
        if node.get('kind') != 'operation':
            continue
        parameters = node.get('parameters', {})
        operation = parameters.get('operation', '')
        if operation not in schemas:
            try:
                schemas[operation] = operation_schema(operation).get('properties', {})
            except (KeyError, ValueError):
                schemas[operation] = {}
        properties = schemas[operation]
        for field, binding in node.get('bindings', {}).items():
            if binding.get('source') != 'inputs':
                continue
            pointer = binding.get('pointer', '')
            if not pointer:
                whole_object = True
                continue
            parts = [part.replace('~1', '/').replace('~0', '~') for part in pointer[1:].split('/')]
            rule = deepcopy(properties.get(field, payload_input_schema(field)))
            encoding = binding.get('encoding', 'value')
            default = _default(rule, parameters, field, encoding)
            if encoding == 'json':
                # The source is the value being encoded, not a string payload.
                rule = deepcopy(rule.get('contentSchema', {}))
            grouped.setdefault(parts[0], []).append({
                'parts': parts[1:], 'pointer': pointer, 'schema': rule, 'default': default,
                'target': f"{node.get('id', '?')}.{field}",
            })
    rows = []
    for key, links in grouped.items():
        nested = any(link['parts'] for link in links)
        rules = [link['schema'] for link in links]
        rule = rules[0] if not nested and all(item == rules[0] for item in rules) else {}
        if not rule and not nested:
            kinds = {item.get('type') for item in rules if isinstance(item.get('type'), str)}
            if len(kinds) == 1 and all(item.get('type') == next(iter(kinds)) for item in rules):
                rule = {'type': next(iter(kinds))}
        default = _MISSING
        try:
            # Whole-object suggestions first, so nested fields can be checked
            # against them without overwriting sibling values.
            for link in sorted(links, key=lambda item: len(item['parts'])):
                if link['default'] is not _MISSING:
                    default = _put_default(default, link['parts'], link['default'])
        except ValueError:
            default = _MISSING
        detail = rule.get('description', '')
        if detail:
            detail += '\n'
        detail += 'Input ' + ', '.join(dict.fromkeys(link['pointer'] for link in links))
        detail += ' → ' + ', '.join(link['target'] for link in links) + '.'
        if nested:
            detail += '\nNested input: edit the complete JSON value; other fields are retained.'
        if default is not _MISSING:
            detail += '\nInitial value comes from the saved node parameters; review it before running.'
        rows.append({'key': key, 'schema': deepcopy(rule), 'description': detail,
                     'has_default': default is not _MISSING,
                     **({'default': default} if default is not _MISSING else {})})
    return rows, whole_object


def initial_inputs(fields, *, whole_object=False):
    # An empty pointer binds the whole object. Its structure is deliberately
    # left to Advanced rather than combining unrelated default fragments.
    return {} if whole_object else {
        row['key']: deepcopy(row['default']) for row in fields if row['has_default']}


def validate_inputs(graph, inputs):
    """Use the existing preflight checks and annotate the consuming step."""
    from .harness_bindings import validate_run_inputs
    if not isinstance(inputs, dict):
        raise ValueError('Inputs: enter a JSON object.')
    json.dumps(inputs, allow_nan=False)
    for node in (graph or {}).get('nodes', []):
        if node.get('kind') != 'operation':
            continue
        try:
            validate_run_inputs({'nodes': [node]}, inputs)
        except ValueError as exc:
            pointers = list(dict.fromkeys(binding['pointer'] or '(whole input object)'
                for binding in node.get('bindings', {}).values() if binding.get('source') == 'inputs'))
            location = ', '.join(pointers) if pointers else 'Saved parameters'
            raise ValueError(f"{location} · {node.get('id', '?')}: {exc}") from None
