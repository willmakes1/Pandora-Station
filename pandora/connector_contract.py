"""Dependency-free registry contracts for operator-approved connectors."""

CONNECTOR_OPERATIONS = {
    'connector_list': {'required': (), 'optional': ('connector_id',), 'host_only': True,
        'purpose': 'list native and approved connectors including local.editor when the user shares an editor checkout. Optional connector_id returns tool schemas. No network access'},
    'connector_call': {'required': ('connector_id', 'tool', 'arguments'), 'optional': (), 'host_only': True,
        'purpose': 'call an approved MCP tool. Shared local.editor offers read-only list_changes and read_diff. Remote tools require web permissions and pinned schemas. Do not blindly retry unknown outcomes'},
}


def connector_schema(operation):
    row = CONNECTOR_OPERATIONS[operation]
    fields = {'operation': {'type': 'string', 'enum': [operation]},
              'connector_id': {'type': 'string', 'minLength': 1},
              'tool': {'type': 'string', 'minLength': 1}, 'arguments': {'type': 'object'}}
    return {'type': 'object', 'properties': {key: fields[key] for key in ('operation', *row['required'], *row['optional'])},
            'required': ['operation', *row['required']], 'additionalProperties': False}

