"""Equivalent compact schema text for prompt-based structured generation.

The original schema remains authoritative for validation and constrained decoders.
Only a small, provable object-union rewrite is supported here. Unsupported shapes
are returned unchanged; this is not a schema normalizer or an output repair.
"""
from copy import deepcopy
import json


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


def compact_schema_for_prompt(schema):
    """Factor shared object-union rules without changing accepted instances.

All branches must have the same closed field set. The root carries common or
proven weaker field rules; each branch retains every stricter rule and required
field. Union type and branch multiplicity are preserved, including oneOf.
References into moved branches, URI scopes and unfamiliar keywords opt out.
Never pass this presentation to a native grammar converter.
    """
    original = deepcopy(schema)
    if not isinstance(schema, dict):
        return original
    union = next((key for key in ('anyOf', 'oneOf') if key in schema), None)
    if union is None or set(schema) - {'$defs', '$schema', 'title', 'description', union}:
        return original
    if schema.get('$schema', 'https://json-schema.org/draft/2020-12/schema') != 'https://json-schema.org/draft/2020-12/schema':
        return original
    branches = schema[union]
    if not isinstance(branches, list) or len(branches) < 2:
        return original
    from .local_schema_refs import validate_local_schema_refs
    try:
        # Root $defs survive the rewrite. No reference may address moved nodes.
        validate_local_schema_refs(schema)
    except (ValueError, TypeError, KeyError, RecursionError):
        return original
    allowed = {'type', 'properties', 'required', 'additionalProperties'}
    if any(not isinstance(branch, dict) or set(branch) - allowed
           or branch.get('type') != 'object' or branch.get('additionalProperties') is not False
           or not isinstance(branch.get('properties'), dict)
           or not isinstance(branch.get('required', []), list)
           or any(not isinstance(key, str) or key not in branch['properties']
                  for key in branch.get('required', [])) for branch in branches):
        return original
    names = list(branches[0]['properties'])
    if any(set(branch['properties']) != set(names) for branch in branches):
        return original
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
    result = {key: deepcopy(value) for key, value in schema.items() if key != union}
    result.update(type='object', properties=deepcopy(common), additionalProperties=False)
    if required:
        result['required'] = required
    result[union] = deepcopy(compact_branches)
    return result if len(_text(result)) < len(_text(original)) else original
