"""Experimental fixed-label selector; labels grant no execution permission."""
import json
import re
import string

from .conversation_router import ROUTE_ACTIONS
from .conversation_tools import _enabled

_SYMBOLS = string.ascii_uppercase + string.digits
if len(ROUTE_ACTIONS) > len(_SYMBOLS):
    raise RuntimeError('The fixed action labels exceed their alphabet.')
ACTION_LABELS = dict(zip(sorted(ROUTE_ACTIONS), _SYMBOLS, strict=False))


def label_catalog(actions=None, *, style='symbol'):
    if style not in {'symbol','install'}:raise ValueError('Unknown fixed route label style.')
    names = ROUTE_ACTIONS if actions is None else _enabled(actions) | {'reply'}
    if style=='install':return {name:('install_proposal' if name=='adopt_skill' else name) for name in sorted(names)}
    return {name: ACTION_LABELS[name] for name in sorted(names)}


def route_label_grammar(actions=None, *, style='symbol'):
    return 'root ::= ' + ' | '.join(json.dumps(label) for label in label_catalog(actions,style=style).values())


def validate_route_label(raw, actions=None, *, style='symbol'):
    choices = {label: name for name, label in label_catalog(actions,style=style).items()}
    if not isinstance(raw,str) or raw not in choices:
        raise ValueError('The selected action label is unavailable.')
    return choices[raw]


def label_instruction(instruction, actions, *, style='symbol'):
    """Diagnostic transformation of the same production rules and tool list."""
    from .conversation_router import PURPOSES
    label_catalog(actions,style=style)
    if style=='install':return re.sub(r'\badopt_skill\b','install_proposal',instruction)
    for directive in ('Output only its exact name.', 'Return exactly one enabled action name.',
                      'Return only its exact name.'):
        instruction = instruction.replace(directive, 'Output only its single-character label.')
    for name, label in label_catalog(actions).items():
        instruction = instruction.replace(name + ': ' + PURPOSES[name], label + ' = ' + name + ': ' + PURPOSES[name])
    return instruction + '\nReturn only the one label from this table for your chosen action. No action name or explanation.'
