"""Bounded planner-to-controller authority, independent of model and task.

Only explicit operation discriminators can be delegated. Restrictions preserve
the original action schema; this module never executes or repairs an action.
"""
from copy import deepcopy

from jsonschema import Draft202012Validator


MAX_CONTROLLER_STEPS = 4
_DISCRIMINATORS = ('id', 'operation', 'kind', 'type', 'name')
CONTROLLER_GUIDANCE = (
    'Optional top-level controller delegates live continuation after this decision: '
    '{goal, allowed_operations:[exact action IDs], expected_outcome, return_when:[conditions], max_steps:1..4}. '
    'max_steps counts controller decision batches. Give observable completion/return conditions. '
    'Delegate a repeatable subtask when its premises and next checks are clear. '
    'Keep discovery, replanning and durable findings with the main reasoner. '
    'rehearsal.controller delegates only inside its isolated branch. '
    'No delegation means the main reasoner keeps control.')


def _leaves(schema):
    if not isinstance(schema, dict) or any(key in schema for key in
            ('$ref', '$dynamicRef', 'allOf', 'if', 'then', 'else')):
        return None
    unions = [key for key in ('oneOf', 'anyOf') if key in schema]
    if unions:
        if len(unions) != 1 or 'properties' in schema:
            return None
        leaves = []
        for part in schema[unions[0]]:
            children = _leaves(part)
            if not children:
                return None
            leaves.extend(children)
        return leaves or None
    return [schema]


def _values(schema, field):
    if field not in schema.get('required', ()):
        return None
    value = schema.get('properties', {}).get(field, {})
    values = [value['const']] if 'const' in value else value.get('enum')
    if not isinstance(values, list) or not values or any(
            not isinstance(item, str) or not item.strip() for item in values):
        return None
    return values


def _catalog(action_schema):
    leaves = _leaves(action_schema)
    if not leaves:
        return None
    candidates = []
    for field in _DISCRIMINATORS:
        groups = [_values(leaf, field) for leaf in leaves]
        if all(group is not None for group in groups):
            candidates.append((field, list(dict.fromkeys(
                item for group in groups for item in group))))
    # Guessing which of two enums identifies the operation would silently
    # broaden or misdirect authority. Keep unsupported schemas with the planner.
    return candidates[0] if len(candidates) == 1 else None


def delegation_schema(action_schema):
    """Return a closed delegation contract, or None for ambiguous operations."""
    catalog = _catalog(action_schema)
    if catalog is None:
        return None
    text = {'type': 'string', 'minLength': 1, 'pattern': r'\S'}
    return {'type': 'object', 'properties': {
        'goal': deepcopy(text),
        'allowed_operations': {'type': 'array', 'items': {'type': 'string', 'enum': catalog[1]},
                               'minItems': 1, 'uniqueItems': True},
        'expected_outcome': deepcopy(text),
        'return_when': {'type': 'array', 'items': deepcopy(text), 'minItems': 1},
        'max_steps': {'type': 'integer', 'minimum': 1, 'maximum': MAX_CONTROLLER_STEPS}},
        'required': ['goal', 'allowed_operations', 'expected_outcome', 'return_when', 'max_steps'],
        'additionalProperties': False}


def validate_delegation(plan, action_schema):
    """Validate explicit authority against currently registered operations."""
    schema = delegation_schema(action_schema)
    if schema is None:
        raise ValueError('Controller delegation requires one unambiguous, enumerated operation identifier.')
    error = next(Draft202012Validator(schema).iter_errors(plan), None)
    if error is not None:
        path = '/'.join(str(item) for item in error.absolute_path) or 'controller'
        raise ValueError(f'Invalid controller delegation at {path}: {error.message}')
    return deepcopy(plan)


def restricted_action_schema(action_schema, plan):
    """Narrow complete action branches without intersecting decoder grammars."""
    plan = validate_delegation(plan, action_schema)
    field, _ = _catalog(action_schema)
    allowed = set(plan['allowed_operations'])

    def narrow(schema):
        result = deepcopy(schema)
        union = next((key for key in ('oneOf', 'anyOf') if key in result), None)
        if union is not None:
            result[union] = [child for part in result[union] if (child := narrow(part)) is not None]
            return result if result[union] else None
        choices = [item for item in _values(result, field) if item in allowed]
        if not choices:
            return None
        identity = result['properties'][field]
        if 'enum' in identity:
            identity['enum'] = [item for item in identity['enum'] if item in allowed]
        return result

    result = narrow(action_schema)
    if result is None:
        raise ValueError('Controller delegation has no currently available operations.')
    return result


def action_in_delegation(action, plan, action_schema):
    """Check full original argument constraints as well as delegated scope."""
    try:
        restricted = restricted_action_schema(action_schema, plan)
    except (ValueError, TypeError):
        return False
    return Draft202012Validator(restricted).is_valid(action)
