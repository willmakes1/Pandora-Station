"""Diagnostic action selection using the cached Qwen function-call template.

These parameterless functions describe choices only. They never dispatch tools.
"""
import json
import re

from .conversation_router import ROUTE_ACTIONS, PURPOSES
from .conversation_tools import _enabled


def route_functions(actions=None):
    names = ROUTE_ACTIONS if actions is None else _enabled(actions) | {'reply'}
    return [{'type': 'function', 'function': {'name': name, 'description': PURPOSES[name],
             'parameters': {'type': 'object', 'properties': {}, 'additionalProperties': False}}}
            for name in sorted(names)]


def native_route_grammar(actions=None):
    names = [row['function']['name'] for row in route_functions(actions)]
    return '\n'.join([
        'root ::= "<tool_call>" ws "<function=" action ">" ws "</function>" ws "</tool_call>"',
        'action ::= ' + ' | '.join(json.dumps(name) for name in names),
        r'ws ::= [ \t\r\n]*',
    ])


def validate_native_route(raw, actions=None):
    if not isinstance(raw, str) or len(raw) > 512:
        raise ValueError('Native action selection exceeds its protocol bound.')
    match = re.fullmatch(r'<tool_call>[ \t\r\n]*<function=([a-z_]+)>[ \t\r\n]*</function>[ \t\r\n]*</tool_call>', raw)
    names = {row['function']['name'] for row in route_functions(actions)}
    if not match or match[1] not in names:
        raise ValueError('Expected exactly one enabled parameterless function choice.')
    return match[1]


def native_route_instruction(original):
    """Preserve decision rules while moving tool descriptions into native tools."""
    original = original.replace('Output only its exact name.',
        'Call exactly one offered function in its native tool-call format, with no parameters or prose.')
    lines = [line for line in original.splitlines()
             if not any(line == name + ': ' + purpose for name, purpose in PURPOSES.items())]
    return '\n'.join(lines) + ('\nThese parameterless functions select the NEXT action only; '
        'real arguments and execution occur separately. Use reply when no action or inspection is needed.')
