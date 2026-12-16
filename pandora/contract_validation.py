"""Small dependency-free validator for the host-owned registry schema subset."""
import math
import re


class ArgumentValidationError(ValueError):
    """A pure request-contract failure, never a runtime or permission outcome."""

    def __init__(self, message, *, validator='registry_schema', path=None):
        super().__init__(message)
        self.validator = validator
        self.path = path

    def diagnostic(self):
        # Values and source/code stay in the rejected-call evidence, not in
        # trusted routing metadata. This record identifies only the validator.
        detail = {'source': 'host_argument_validator', 'category': 'invalid_arguments',
                  'phase': 'preflight', 'validator': self.validator}
        if isinstance(self.path, str) and self.path:
            detail['path'] = self.path
        return detail


def validate_contract(value, schema, path='parameters'):
    if 'anyOf' in schema:
        for branch in schema['anyOf']:
            try: validate_contract(value, branch, path); return value
            except ValueError: pass
        raise ArgumentValidationError(path + ' does not match a supported argument variant.', path=path)
    if 'enum' in schema and not any(type(value) is type(x) and value == x for x in schema['enum']):
        raise ArgumentValidationError(path + ' is not an allowed value.', path=path)
    kind = schema.get('type')
    valid = {'object':isinstance(value,dict), 'array':isinstance(value,list), 'string':isinstance(value,str),
             'integer':type(value) is int, 'number':type(value) in (int,float), 'boolean':type(value) is bool}
    if kind and not valid.get(kind,False): raise ArgumentValidationError(path + ' must be ' + kind, path=path)
    if kind == 'object':
        props = schema.get('properties', {})
        if not set(schema.get('required',[])) <= set(value): raise ArgumentValidationError(path + ' is missing required fields.', path=path)
        if schema.get('additionalProperties') is False and set(value)-set(props): raise ArgumentValidationError(path + ' has unsupported fields.', path=path)
        if len(value)<schema.get('minProperties',0): raise ArgumentValidationError(path + ' is empty.', path=path)
        for key, child in value.items():
            if key in props: validate_contract(child,props[key],path+'.'+key)
    elif kind == 'array':
        if not schema.get('minItems',0)<=len(value)<=schema.get('maxItems',2**63): raise ArgumentValidationError(path+' has the wrong item count.', path=path)
        for child in value: validate_contract(child,schema.get('items',{}),path+'[]')
    elif kind == 'string':
        if not schema.get('minLength',0)<=len(value)<=schema.get('maxLength',2**63): raise ArgumentValidationError(path+' has invalid length.', path=path)
        if 'pattern' in schema and re.search(schema['pattern'],value) is None: raise ArgumentValidationError(path+' has invalid format.', path=path)
    elif kind in ('integer','number'):
        if not math.isfinite(value) or not schema.get('minimum',-math.inf)<=value<=schema.get('maximum',math.inf): raise ArgumentValidationError(path+' is out of range.', path=path)
        if 'exclusiveMinimum' in schema and value<=schema['exclusiveMinimum']: raise ArgumentValidationError(path+' is out of range.', path=path)
    return value
