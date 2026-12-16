# Shared lesson tool contract; no storage or execution imports.
def request_schema():
    text = {'type': 'string', 'minLength': 1}
    ident = {'type': 'string', 'pattern': '^[a-z][a-z0-9_-]{0,47}$'}
    revision = {'type': 'integer', 'minimum': 0}
    variants = []
    def mode(name, required=(), **fields):
        variants.append({'type': 'object', 'properties': {'mode': {'enum': [name]}, **fields},
                         'required': ['mode', *required], 'additionalProperties': False})
    mode('search', query={'type': 'string'}, offset={'type': 'integer', 'minimum': 0},
         limit={'type': 'integer', 'minimum': 1, 'maximum': 20}, include_retired={'type': 'boolean'})
    mode('read', ('id',), id=ident, revision={'type': 'integer', 'minimum': 1},
         offset={'type': 'integer', 'minimum': 0}, limit={'type': 'integer', 'minimum': 100})
    mode('save', ('id', 'expected_revision', 'title', 'summary', 'method', 'scope', 'evidence_ids'),
         id=ident, expected_revision=revision, title=text, summary=text, method=text, scope=text,
         exceptions={'type': 'array', 'items': text}, domains={'type': 'array', 'items': text},
         evidence_ids={'type': 'array', 'minItems': 1, 'maxItems': 12, 'uniqueItems': True,
                       'items': {'type': 'string', 'pattern': '^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$'}},
         dependencies={'type': 'array', 'maxItems': 12, 'uniqueItems': True, 'items': {'type': 'object',
            'properties': {'kind': {'enum': ['skill', 'workflow']}, 'id': text,
                           'revision': {'type': 'integer', 'minimum': 1}},
            'required': ['kind', 'id', 'revision'], 'additionalProperties': False}})
    mode('retire', ('id', 'expected_revision', 'reason'), id=ident, expected_revision=revision, reason=text)
    return {'anyOf': variants}


def validate_request(value):
    try:
        from .contract_validation import validate_contract
    except ImportError:
        from contract_validation import validate_contract
    validate_contract(value, request_schema())
    for key in ('evidence_ids', 'dependencies'):
        entries = value.get(key, [])
        if any(entry in entries[:i] for i, entry in enumerate(entries)):
            raise ValueError('Lesson ' + key + ' must not contain duplicate entries.')
    return value


def parse_request(payload):
    import json
    if not isinstance(payload, str):
        raise ValueError('Lesson payload must be JSON text.')
    def pairs(entries):
        result = {}
        for key, value in entries:
            if key in result:
                raise ValueError('Duplicate lesson field: ' + key)
            result[key] = value
        return result
    def constant(value):
        raise ValueError('Invalid JSON value: ' + value)
    return validate_request(json.loads(payload, object_pairs_hook=pairs, parse_constant=constant))

