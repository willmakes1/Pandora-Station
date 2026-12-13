"""Trusted, fixed GBNF envelope for native idle planning only.

This constrains syntax, action names and fixed parameter fields. The strict
Python plan validator still checks parameters, bounds, provenance and policy.
No user/model grammar text is accepted, and ordinary conversation is unchanged.
"""
import json
from .tool_grammar import PARAMETER_RULES, SELF_CONTROL_RULES, TEST_CASES_REF, TEST_CASES_RULE, TEST_OUTPUT_RULES, PRIMITIVE_ACTIONS, _literal, _field, _object

IDLE_PLAN_ACTIONS = (
    'email_owner',
    'mini_task',
    'adopt_skill',
    'code_assist', 'compare_plan',
    'repair_skill',
    'adjust_self', 'ask_user', 'change_outfit', 'recolor_outfit', 'generate_image', 'gesture',
    'image_draft', 'journal', 'read_knowledge', 'read_self', 'read_skill', 'remove_artifact',
    'remove_knowledge', 'remove_skill', 'run_skill', 'test_skill', 'speak', 'update_agenda',
    'update_knowledge', 'update_skill', 'wait', 'walk', 'write_draft', 'export_draft',
)
IDLE_APPRAISAL_FIELDS = ('valence', 'arousal', 'energy', 'engagement', 'curiosity',
                         'confidence', 'frustration', 'affinity', 'patience')

# json.dumps twice produces a quoted GBNF literal whose matched text includes
# the JSON quotes around the action. All inputs are the checked-in names above.
_APPRAISAL_RULES = []
for _index, _name in enumerate(IDLE_APPRAISAL_FIELDS):
    _item = _field(_name, 'state-delta')
    if _index == len(IDLE_APPRAISAL_FIELDS) - 1:
        _start = '(' + _item + ')?'
        _tail = '("," ws ' + _item + ')?'
    else:
        _next = str(_index + 1)
        _start = '(' + _item + ' appraisal-tail-' + _next + ' | appraisal-start-' + _next + ')'
        _tail = '("," ws ' + _item + ' appraisal-tail-' + _next + ' | appraisal-tail-' + _next + ')'
    _APPRAISAL_RULES += ['appraisal-start-' + str(_index) + ' ::= ' + _start,
                         'appraisal-tail-' + str(_index) + ' ::= ' + _tail]

IDLE_PLAN_GRAMMAR = r'''
root ::= "{" ws "\"intent\"" ws ":" ws string "," ws "\"action\"" ws ":" ws action "," ws "\"appraisal\"" ws ":" ws appraisal "," ws "\"summary\"" ws ":" ws string "}"
appraisal ::= "{" ws appraisal-start-0 "}" ws
state-delta ::= "-"? "0" ("." ("0" | "0" [0-7] [0-9]{0,5} | "08" "0"{0,5}))? ws
value ::= object | array | string | number | ("true" | "false" | "null") ws
object ::= "{" ws (string ":" ws value ("," ws string ":" ws value)*)? "}" ws
array ::= "[" ws (value ("," ws value)*)? "]" ws
string ::= "\"" ([^"\\\x00-\x1F] | "\\" (["\\/bfnrt] | "u" [0-9a-fA-F]{4}))* "\"" ws
number ::= "-"? ("0" | [1-9] [0-9]*) ("." [0-9]+)? ([eE] [+-]? [0-9]+)? ws
integer ::= ("0" | [1-9] [0-9]*) ws
boolean ::= ("true" | "false") ws
ws ::= [ \t\n\r]{0,4}
'''.strip()

_rules = [IDLE_PLAN_GRAMMAR, TEST_CASES_REF + ' ::= ' + TEST_CASES_RULE, *_APPRAISAL_RULES,
          *(name + ' ::= ' + rule for name, rule in TEST_OUTPUT_RULES.items()),
          *(name + ' ::= ' + rule for name, rule in SELF_CONTROL_RULES.items()),
          'action ::= ' + ' | '.join('call-' + name.replace('_', '-') for name in IDLE_PLAN_ACTIONS)]
for _name in IDLE_PLAN_ACTIONS:
    _rule = _name.replace('_', '-')
    _rules.append('call-' + _rule + ' ::= ' + _literal(json.dumps(_name)) +
                  ' ws "," ws ' + _field('parameters', 'params-' + _rule))
    _parameters = _object(('prompt', 'string')) if _name == 'generate_image' else PARAMETER_RULES[_name]
    _rules.append('params-' + _rule + ' ::= ' + _parameters)
IDLE_PLAN_GRAMMAR = '\n'.join(_rules)

# Alias for callers using the format name; both are immutable checked-in text.
IDLE_PLAN_GBNF = IDLE_PLAN_GRAMMAR


def is_pinned_draft_correction(catalog, actions):
    return (isinstance(catalog, dict) and bool(catalog.get('required_draft_parent'))
            and actions in (['write_draft'], ('write_draft',)))


def grounded_idle_grammar(catalog, actions=None, *, operation=None):
    """Constrain saved-object references to a checked host snapshot.

    The model still chooses an action. Identifiers are escaped literals, never
    grammar fragments, and dispatch rechecks live revisions and permissions.
    """
    from .tool_grounding import validate_catalog, available_route_actions
    from .conversation_grammar import selected_tool_grammar
    from .operation_routes import pinned_operation, validate_selected_operation
    operation = operation if operation is not None else pinned_operation(actions)
    if operation is not None:
        if list(actions or ()) != ['mini_task']:
            raise ValueError('A pinned operation requires only the mini_task action.')
        validate_selected_operation('mini_task', operation)
    catalog = validate_catalog(catalog)
    # Unlike the two-stage conversation selector, idle emits final arguments in
    # one pass. Missing suite evidence cannot leave repair request selectable.
    catalog.setdefault('test_suites', [])
    names = IDLE_PLAN_ACTIONS if actions is None else actions
    if (not isinstance(names, (list, tuple)) or not names or
            any(not isinstance(name, str) or name not in IDLE_PLAN_ACTIONS for name in names)):
        raise ValueError('Idle grammar requires known idle actions.')
    names = available_route_actions(sorted(set(names)), catalog)
    if not names: raise ValueError('No available idle action.')
    testing = bool(set(names) & {'test_skill', 'code_assist'})
    rules = dict(line.split(' ::= ', 1) for line in IDLE_PLAN_GRAMMAR.splitlines())
    rules['action'] = ' | '.join('call-' + name.replace('_', '-') for name in names)
    if operation is not None:
        selected = dict(line.split(' ::= ', 1) for line in selected_tool_grammar(
            'mini_task', catalog, operation=operation).splitlines())
        rules['params-mini-task'] = selected['params-mini-task']
    for action in ('gesture', 'remove_artifact', 'remove_knowledge', 'read_self', 'adopt_skill', 'code_assist', 'compare_plan', 'repair_skill', 'read_skill', 'run_skill', 'test_skill', 'update_skill', 'export_draft', 'write_draft'):
        if action not in names: continue
        key = 'params-' + action.replace('_', '-')
        selected = dict(line.split(' ::= ', 1) for line in selected_tool_grammar(action, catalog,
                        ground_read_lookups=False).splitlines())
        call = 'call-' + action.replace('_', '-')
        if testing and action in PRIMITIVE_ACTIONS and call in rules['ta']:
            # Ground execution references without changing the independent
            # expected-output contract to today's installed IDs or draft list.
            rules['expected-' + key] = rules[key]
            rules['expected-' + call] = rules[call].replace(key, 'expected-' + key)
            rules['ta'] = rules['ta'].replace(call, 'expected-' + call)
        rules[key] = selected[key]
    if is_pinned_draft_correction(catalog, actions):
        # The editor has already chosen this task and parent. Keep its own short
        # intent and summary; reserve most of the output for the actual revision.
        rules['root'] = _object(('intent', 'editor-intent'), ('action', 'action'),
                                ('appraisal', 'empty-appraisal'), ('summary', 'editor-summary'))
        rules['empty-appraisal'] = '"{" ws "}" ws'
        rules['editor-char'] = r'[^"\\\x00-\x1F] | "\\" (["\\/bfnrt] | "u" [0-9a-fA-F]{4})'
        rules['editor-intent'] = r'"\"" editor-char{1,96} "\"" ws'
        rules['editor-summary'] = r'"\"" editor-char{1,160} "\"" ws'
    # Remove inaccessible action rules as well as their entries in the root.
    for action in set(IDLE_PLAN_ACTIONS) - set(names):
        if testing and action in PRIMITIVE_ACTIONS:
            continue
        rules.pop('call-' + action.replace('_', '-'))
        rules.pop('params-' + action.replace('_', '-'))
    if not testing:
        for rule in (TEST_CASES_REF, *TEST_OUTPUT_RULES):
            rules.pop(rule)
    if not testing and 'adjust_self' not in names:
        for rule in SELF_CONTROL_RULES:
            rules.pop(rule)
    return '\n'.join(name + ' ::= ' + rule for name, rule in rules.items())
