"""Small dependency-free validator for the host-owned registry schema subset."""
import math
import re


def validate_contract(value, schema, path='parameters'):
    if 'anyOf' in schema:
        for branch in schema['anyOf']:
            try: validate_contract(value, branch, path); return value
            except ValueError: pass
        raise ValueError(path + ' does not match a supported argument variant.')
    if 'enum' in schema and not any(type(value) is type(x) and value == x for x in schema['enum']):
        raise ValueError(path + ' is not an allowed value.')
    kind = schema.get('type')
    valid = {'object':isinstance(value,dict), 'array':isinstance(value,list), 'string':isinstance(value,str),
             'integer':type(value) is int, 'number':type(value) in (int,float), 'boolean':type(value) is bool}
    if kind and not valid.get(kind,False): raise ValueError(path + ' must be ' + kind)
    if kind == 'object':
        props = schema.get('properties', {})
        if not set(schema.get('required',[])) <= set(value): raise ValueError(path + ' is missing required fields.')
        if schema.get('additionalProperties') is False and set(value)-set(props): raise ValueError(path + ' has unsupported fields.')
        if len(value)<schema.get('minProperties',0): raise ValueError(path + ' is empty.')
        for key, child in value.items():
            if key in props: validate_contract(child,props[key],path+'.'+key)
    elif kind == 'array':
        if not schema.get('minItems',0)<=len(value)<=schema.get('maxItems',2**63): raise ValueError(path+' has the wrong item count.')
        for child in value: validate_contract(child,schema.get('items',{}),path+'[]')
    elif kind == 'string':
        if not schema.get('minLength',0)<=len(value)<=schema.get('maxLength',2**63): raise ValueError(path+' has invalid length.')
        if 'pattern' in schema and re.search(schema['pattern'],value) is None: raise ValueError(path+' has invalid format.')
    elif kind in ('integer','number'):
        if not math.isfinite(value) or not schema.get('minimum',-math.inf)<=value<=schema.get('maximum',math.inf): raise ValueError(path+' is out of range.')
        if 'exclusiveMinimum' in schema and value<=schema['exclusiveMinimum']: raise ValueError(path+' is out of range.')
    return value
