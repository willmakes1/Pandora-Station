"""Compile host-owned JSON contracts into canonical-order argument grammars.

Numeric/string bounds and cross-field semantics remain host-validated. Canonical
hex object IDs and content hashes are also constrained during generation. No
model supplies schemas or grammar fragments.
"""
import json


def literal(value):
    return json.dumps(json.dumps(value, ensure_ascii=False)) + ' ws'


def schema_rule(schema):
    if 'anyOf' in schema:
        return '(' + ' | '.join(schema_rule(s) for s in schema['anyOf']) + ')'
    if 'enum' in schema:
        return '(' + ' | '.join(literal(v) for v in schema['enum']) + ')'
    kind = schema.get('type')
    if kind == 'string':
        # Exact host-owned patterns only; arbitrary regex still stays with the
        # validator. A display name must not be generated in an object-ID slot.
        hex_length = {'^[0-9a-f]{32}$': 32, '^[0-9a-f]{64}$': 64}.get(schema.get('pattern'))
        if hex_length:
            return r'"\"" [0-9a-f]{' + str(hex_length) + r'} "\"" ws'
        if schema.get('pattern') == r'^(?:[0-9a-f]{32}|o(?:0|[1-9][0-9]*))$':
            # Scene-local handles are a host-owned alternative to canonical IDs.
            # Keep them constrained here as well as in validation: falling back
            # to generic string allowed a field name such as "limit" as an ID.
            return r'"\"" ([0-9a-f]{32} | "o" ("0" | [1-9] [0-9]{0,30})) "\"" ws'
    if kind == 'array':
        item_schema = schema.get('items', {})
        item = schema_rule(item_schema)
        minimum, maximum = schema.get('minItems', 0), schema.get('maxItems')
        if maximum == 0: return '"[" ws "]" ws'
        # Native GBNF expands bounded repetitions, including the rules inside
        # each repeated group. Nested object/array variants can exceed its 2000
        # rule expansion limit even when maxItems itself is small (e.g. 256
        # curve points within 16 edits). Only bound simple scalar collections
        # here; exact limits for every collection remain host-validated.
        scalar_item = item_schema.get('type') in {'string', 'integer', 'number', 'boolean'}
        if maximum is not None and (maximum > 256 or not scalar_item or 'anyOf' in item_schema):
            maximum = None
        tail_min = max(0, minimum-1)
        tail = ('{' + str(tail_min) + ',' + str(maximum-1) + '}') if maximum else ('{' + str(tail_min) + ',}')
        body = item + ' ("," ws ' + item + ')' + tail
        if minimum == 0: body = '(' + body + ')?'
        return '"[" ws ' + body + ' "]" ws'
    if kind == 'object' and schema.get('additionalProperties') is False:
        props = schema.get('properties', {})
        required = schema.get('required', [])
        optional = [n for n in props if n not in required]
        def field(name):
            return literal(name) + '":" ws ' + schema_rule(props[name])
        def tail(names):
            if schema.get('x-pandora-unordered-optional') and names:
                # Small host-owned contracts can offer every ordering without
                # duplicate keys or weakening required-field validation. A
                # fixed order can trap a desired later key inside string data.
                if len(names) > 4:
                    raise ValueError('Unordered optional grammar needs a small host contract.')
                return ' (' + ' | '.join('"," ws ' + field(n) + tail([k for k in names if k != n])
                                         for n in names) + ')?'
            return ''.join(' ("," ws ' + field(n) + ')?' for n in names)
        if schema.get('x-pandora-any-order') and optional:
            # Optional fields in any order, at most one choice per field: with a fixed order the model
            # silently dropped a field it reached too late (owner 2026-12-01). The host rejects a repeat.
            choice = '(' + ' | '.join(field(n) for n in optional) + ')'
            more = ' ("," ws ' + choice + '){0,' + str(len(optional) - (0 if required else 1)) + '}'
            if required:
                return '"{" ws ' + ' "," ws '.join(field(n) for n in required) + more + ' "}" ws'
            return ('"{" ws (' + choice + more + ')' + ('' if schema.get('minProperties', 0) else '?')
                    + ' "}" ws')
        if required:
            return '"{" ws ' + ' "," ws '.join(field(n) for n in required) + tail(optional) + ' "}" ws'
        branches = [field(n) + tail(optional[i+1:]) for i, n in enumerate(optional)]
        if not branches: return '"{" ws "}" ws'
        return '"{" ws (' + ' | '.join(branches) + ')' + ('' if schema.get('minProperties', 0) else '?') + ' "}" ws'
    return {'string':'string','integer':'integer','number':'number','boolean':'boolean',
            'object':'object','array':'array'}.get(kind, 'value')
