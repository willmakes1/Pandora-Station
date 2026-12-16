"""Dependency-free registry contracts for operator-approved connectors."""

CONNECTOR_OPERATIONS = {
    'connector_list': {'required': (), 'optional': ('connector_id',), 'host_only': True,
        'purpose': 'list native capability groups and operator-configured connectors; optional connector_id returns approved tool schemas. No network or permission changes'},
    'connector_call': {'required': ('connector_id', 'tool', 'arguments'), 'optional': (), 'host_only': True,
        'purpose': 'call one operator-approved remote MCP tool using its pinned schema and current web permissions; unknown outcomes must not be blindly retried'},
}


def connector_schema(operation):
    row = CONNECTOR_OPERATIONS[operation]
    fields = {'operation': {'type': 'string', 'enum': [operation]},
              'connector_id': {'type': 'string', 'minLength': 1},
              'tool': {'type': 'string', 'minLength': 1}, 'arguments': {'type': 'object'}}
    return {'type': 'object', 'properties': {key: fields[key] for key in ('operation', *row['required'], *row['optional'])},
            'required': ['operation', *row['required']], 'additionalProperties': False}

