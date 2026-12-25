"""Equivalent compact schema text for prompt-based structured generation.

The original schema remains authoritative for validation and constrained decoders.
Only prompt text may share object rules and move changing ID lists to the end.
"""
from copy import deepcopy
import json
import re

from .local_schema_refs import validate_local_schema_refs


_NUMBERED_ID = re.compile(r'(?=[A-Za-z0-9_.:-]*[0-9])[A-Za-z0-9_][A-Za-z0-9_.:-]*')
_DRAFT = 'https://json-schema.org/draft/2020-12/schema'


def _text(value):
    # JSON equality must distinguish true from 1, unlike Python dict equality.
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True,
                      separators=(',', ':'))


def _resolve(rule, definitions):
    while isinstance(rule, dict) and set(rule) == {'$ref'}:
        rule = definitions[rule['$ref'].split('/')[-1]]
    return rule


def _restricts(narrow, broad, definitions):
    """Prove only simple equal/union/enum/minItems restrictions, never guess."""
    if _text(narrow) == _text(broad):
        return True
    narrow, broad = _resolve(narrow, definitions), _resolve(broad, definitions)
    if _text(narrow) == _text(broad):
        return True
    if not isinstance(narrow, dict) or not isinstance(broad, dict):
        return False
    if set(broad) == {'anyOf'}:
        return any(_restricts(narrow, part, definitions) for part in broad['anyOf'])
    if set(narrow) == {'anyOf'}:
        return all(_restricts(part, broad, definitions) for part in narrow['anyOf'])
    if set(narrow) == {'const'} and set(broad) <= {'type', 'enum'} and 'enum' in broad:
        from jsonschema import Draft202012Validator
        return Draft202012Validator(broad).is_valid(narrow['const'])
    if (narrow.get('type') == broad.get('type') == 'array'
            and set(narrow) <= {'type', 'items', 'minItems', 'maxItems'}
            and set(broad) <= {'type', 'items', 'minItems', 'maxItems'}):
        a = {key: value for key, value in narrow.items() if key != 'minItems'}
        b = {key: value for key, value in broad.items() if key != 'minItems'}
        return _text(a) == _text(b) and narrow.get('minItems', 0) >= broad.get('minItems', 0)
    return False


def _compact_union(schema):
    """Factor only closed object branches with the same fields, keeping stricter rules."""
    union = next((key for key in ('anyOf', 'oneOf') if key in schema), None)
    # Grounded idle plans also declare the object type at the root. It is
    # redundant only when each branch is itself a closed object (checked below).
    if (union is None or schema.get('type', 'object') != 'object'
            or set(schema) - {'$defs', '$schema', 'title', 'description', 'type', union}):
        return schema
    branches = schema[union]
    if not isinstance(branches, list) or len(branches) < 2:
        return schema
    allowed = {'type', 'properties', 'required', 'additionalProperties'}
    if any(not isinstance(branch, dict) or set(branch) - allowed
           or branch.get('type') != 'object' or branch.get('additionalProperties') is not False
           or not isinstance(branch.get('properties'), dict)
           or not isinstance(branch.get('required', []), list)
           or any(not isinstance(key, str) or key not in branch['properties']
                  for key in branch.get('required', [])) for branch in branches):
        return schema
    names = list(branches[0]['properties'])
    if any(set(branch['properties']) != set(names) for branch in branches):
        return schema
    definitions = schema.get('$defs', {})
    common = {}
    for name in names:
        rules = [branch['properties'][name] for branch in branches]
        common[name] = next((rule for rule in rules
                            if all(_restricts(other, rule, definitions) for other in rules)), {})
    required = [key for key in branches[0].get('required', [])
                if all(key in branch.get('required', []) for branch in branches)]
    compact_branches = []
    for branch in branches:
        properties = {key: value for key, value in branch['properties'].items()
                      if _text(value) != _text(common[key])}
        extra_required = [key for key in branch.get('required', []) if key not in required]
        compact_branches.append({**({'properties': properties} if properties else {}),
                                 **({'required': extra_required} if extra_required else {})})
    result = {key: value for key, value in schema.items() if key != union}
    result.update(type='object', properties=common, additionalProperties=False)
    if required:
        result['required'] = required
    result[union] = compact_branches
    return result if len(_text(result)) < len(_text(schema)) else schema


def _catalogs_last(schema):
    """Keep rules first and present repeated, ordered ID choices once per request.

    Visit only schema positions. A default, example or const can look exactly
    like a rule, even sharing its Python object before serialization.
    """
    groups = {}
    varying = set()

    def visit(rule, owner=None, field=''):
        if not isinstance(rule, dict):
            return rule
        if rule is not schema and ('$schema' in rule or '$defs' in rule):
            raise ValueError('Nested schema scope')
        choices = rule.get('enum')
        result = rule.copy()
        id_field = isinstance(field, str) and (field in ('id', 'ids') or field.endswith(('_id', '_ids')))
        if isinstance(choices, list) and choices and all(
                isinstance(item, str) and (id_field or _NUMBERED_ID.fullmatch(item)) for item in choices):
            varying.add(owner)
            if set(rule) <= {'type', 'enum'} and rule.get('type', 'string') == 'string':
                # Keep typed/untyped rules distinct and never sort enum values.
                groups.setdefault(('type' in rule, tuple(choices)), []).append(result)
                return result
        for key, value in rule.items():
            if key == '$defs':
                result[key] = {name: visit(child, name, name) for name, child in value.items()}
            elif key in ('properties', 'patternProperties', 'dependentSchemas') and isinstance(value, dict):
                result[key] = {name: visit(child, owner, name) for name, child in value.items()}
            elif key in ('anyOf', 'oneOf', 'allOf', 'prefixItems') and isinstance(value, list):
                result[key] = [visit(child, owner, field) for child in value]
            elif key in ('items', 'additionalProperties', 'contains', 'not', 'if', 'then', 'else',
                         'propertyNames', 'unevaluatedItems', 'unevaluatedProperties'):
                result[key] = visit(value, owner, field)
        return result

    result = visit(schema)
    if not varying:
        return schema
    definitions = result.pop('$defs', {})
    named = {id(rule): name for name, rule in definitions.items()}
    singles, shared = {}, {}
    index = saved = 0
    # Deduplicate first. We can then move remaining inline lists out of the
    # fixed rules if the whole prompt still shrinks. Preserve traversal order
    # within each group so a catalog's name doesn't depend on its current IDs.
    for occurrences in sorted(groups.values(), key=lambda rows: len(rows) == 1):
        repeated = len(occurrences) > 1
        if not repeated and not saved:
            break
        existing = next((named[id(rule)] for rule in occurrences if id(rule) in named), None)
        targets = [rule for rule in occurrences if id(rule) not in named]
        if not targets:
            continue
        name = existing
        if name is None:
            index += 1
            while f'catalog_{index}' in definitions:
                index += 1
            name = f'catalog_{index}'
        ref = {'$ref': '#/$defs/' + name}
        size = len(_text(targets[0]))
        # Count the name, separator and any new root $defs wrapper as well.
        cost = 0 if existing else size + len(name) + 4 + (0 if definitions or shared else 10)
        gain = (size - len(_text(ref))) * len(targets) - cost
        if (repeated and gain <= 0) or saved + gain <= 0:
            continue
        saved += gain
        if not existing:
            catalogs = shared if repeated else singles
            catalogs[name] = targets[0].copy()
        for rule in targets:
            rule.clear()
            rule.update(ref)

    if '$defs' in schema or shared:
        fixed = {k: v for k, v in definitions.items() if k not in varying}
        late = {k: v for k, v in definitions.items() if k in varying}
        result['$defs'] = {**fixed, **late, **singles, **shared}
    return result


def compact_schema_for_prompt(schema):
    """Return detached prompt data. Never use this for validation or a native grammar."""
    original = deepcopy(schema)
    if not isinstance(schema, dict) or schema.get('$schema', _DRAFT) != _DRAFT:
        return original
    try:
        # Moving rules requires unambiguous root-local references and no URI scopes.
        validate_local_schema_refs(schema)
        return _catalogs_last(_compact_union(original))
    except (ValueError, TypeError, KeyError, RecursionError):
        return original
