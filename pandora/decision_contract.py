"""Short presentation of built-in decisions for prompt-schema providers.

Nothing here parses a reply or authorizes a call. The host always checks the
complete effective JSON Schema, including user overrides, before dispatch.
"""
from functools import lru_cache
import json


def _json(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(',', ':'))


def _bounds(rule, low, high):
    if low not in rule and high not in rule:
        return ''
    start, end = rule.get(low, ''), rule.get(high, '')
    return '(' + (str(start) if start == end else f'{start}..{end}') + ')'


def _shape(rule, names):
    """Render the small vocabulary used by the built-ins. Decline new rules."""
    if id(rule) in names:
        return names[id(rule)]
    keys = rule.keys() - {'description'}
    if keys == {'anyOf'}:
        return '|'.join(_shape(item, names) for item in rule['anyOf'])
    kind = rule.get('type')
    if 'const' in rule and keys <= {'type', 'const'}:
        return _json(rule['const'])
    if 'enum' in rule and keys <= {'type', 'enum'}:
        return '|'.join(map(_json, rule['enum']))
    if (kind == 'object' and rule.get('additionalProperties') is False
            and keys <= {'type', 'properties', 'required', 'additionalProperties'}):
        required = rule.get('required', ())
        return '{' + ', '.join(k + (':' if k in required else '?:') + _shape(v, names)
                                for k, v in rule['properties'].items()) + '}'
    if kind == 'array' and keys <= {'type', 'items', 'minItems', 'maxItems', 'uniqueItems'}:
        unique = 'distinct ' if rule.get('uniqueItems') else ''
        return unique + '[' + _shape(rule['items'], names) + ']' + _bounds(rule, 'minItems', 'maxItems')
    if kind == 'string' and keys <= {'type', 'minLength', 'maxLength', 'pattern'}:
        pattern = '/' + rule['pattern'] + '/' if 'pattern' in rule else ''
        return 'str' + _bounds(rule, 'minLength', 'maxLength') + pattern
    if kind in ('integer', 'number') and keys <= {'type', 'minimum', 'maximum'}:
        return ('int' if kind == 'integer' else 'number') + _bounds(rule, 'minimum', 'maximum')
    if keys == {'type'} and kind in ('boolean', 'null', ['string', 'null']):
        return 'str|null' if isinstance(kind, list) else kind
    raise ValueError('Unsupported contract field')


def _ids(defs, key, field, prefix):
    from .visual_response_schema import ENUM_REFERENCE_LIMIT
    if key not in defs:
        return ()
    rule = defs[key]['properties'][field]
    if 'enum' in rule:
        return tuple(rule['enum'])
    # The builder switches to syntax-only constraints above this threshold.
    # Reproduce that branch for comparison only. No made-up IDs are displayed.
    return tuple(f'{prefix}{i}' for i in range(1, ENUM_REFERENCE_LIMIT + 2))


@lru_cache(maxsize=8)
def _visual_contract(beliefs, reviews, fixed):
    """Cache only host contract text and ID menus, never images, notes or goals."""
    from .visual_response_schema import evidence_response_schema
    from .visual_workflow import _built_in_prompt, INSPECTION_GUIDE, NEW_BELIEF_ROW, REVISED_BELIEF_ROW
    followup = ('user-setting', 'deep') if fixed else ('auto', 'deep', 'routine')
    schema = evidence_response_schema({}, {'belief_ids': beliefs, 'reviewable_decision_ids': reviews}, followup)
    defs = schema['$defs']
    names, menus = {}, []
    create = defs['belief_create']
    if beliefs:
        revise = defs['belief_revise']
        key = revise['properties']['id']
        menus.append('BeliefID = ' + _shape(key, names))
        # Present the common fields once, without merging the two mutually
        # exclusive identifiers into independent optional fields.
        if (set(revise['required']) != {*create['required'], 'id'}
                or {k: v for k, v in revise['properties'].items() if k != 'id'}
                != {k: v for k, v in create['properties'].items() if k != 'alias'}):
            raise ValueError('Unexpected revision fields')
        for row in (create, defs['prediction_value']):
            dep = row['properties']['depends_on']['items']['anyOf'][0]
            if dep != key:
                raise ValueError('Unexpected dependency')
    if reviews:
        key = defs['outcome_review_value']['properties']['decision_id']
        menus.append('DecisionID = ' + _shape(key, names))
        names[id(key)] = 'DecisionID'
    def render(rule):
        return _shape(rule, names)

    # This is a menu of available operations, not a second set of instructions
    # to fill out. Show the common paging syntax once. Keep the actual schema
    # (including accepted defaults, bounds and patterns) for the validation gate.
    records, search, bundles, inspect, replay = defs['recall_value']['anyOf']
    def fields(row, *skip):
        if set(skip).intersection(row['required']):
            raise ValueError('Cannot elide a required field')
        return render(dict(row, properties={k: v for k, v in row['properties'].items() if k not in skip}))

    paging = ('offset', 'limit')
    defaults = ('image_offset', 'image_limit')
    for row in (records, search):
        if [row['properties'][k]['const'] for k in defaults] != [0, 2]:
            raise ValueError('Unexpected image paging defaults')
    for row in (search, bundles):
        if any(row['properties'][k] != records['properties'][k] for k in paging):
            raise ValueError('Unexpected record paging')
    # References in the menu carry names, not a separate regex per occurrence.
    for row in (create, defs['prediction_value']):
        dep = row['properties']['depends_on']['items']
        names[id(dep)] = 'BeliefID|@name' if beliefs else '@name'
    for key in ('support', 'counter'):
        names[id(create['properties'][key]['items'])] = 'f/o/t/d ID'
    from .visual_inspection import INSPECTION_SCHEMA
    from .visual_measurements import REPLAY_SCHEMA
    if inspect != INSPECTION_SCHEMA or replay != REPLAY_SCHEMA:
        raise ValueError('Unexpected inspection fields')
    lines = [
        'Optional fields (? optional, | alternatives):',
        'prediction: ' + render(defs['prediction_value']) + ' with actions',
        *(['outcome_review: ' + render(defs['outcome_review_value']) + ' only for an executed prediction'] if reviews else []),
        'belief_updates: [' + fields(create, 'alias') + ']',
        'New: host assigns id. ' + NEW_BELIEF_ROW + ' Optional unique "alias":"name" for "depends_on":["@name"] in this reply.'
        + ('\nRevise: add id:BeliefID, no alias. ' + REVISED_BELIEF_ROW +
           ' Replace bN with the existing ID. Omit revision.' if beliefs else '')
        + ' "plan" belongs in kind only.',
        'recall: choose one. Records accept offset and limit (1..100). Bundle images come from that page.',
        fields(records, *paging, *defaults), fields(search, *paging, *defaults), fields(bundles, *paging),
        INSPECTION_GUIDE,
        "expr: count|box|any|all(mask). Compare a,b or quoted '#rrggbb'/'#rrggbbaa' with == !=. ~ & | ( ) shift(mask,dx,dy). "
        'prediction.measure: expr, expected, each? only. each:true pauses on mismatch or uncertainty.',
        'memory_commit: ' + render(defs['memory_commit']) + ' (default atomic)',
        'next_reasoning: ' + render(defs['next_reasoning']),
        'actions:[] needs recall, nonempty belief_updates, '
        + ('outcome_review, ' if reviews else '') + 'or next_reasoning:"deep". '
        'Preview alone uses actions:[], preview (nonempty action array), notes and reason.']
    # Keep the ordinary reply together, after the reference. Only live ID
    # menus vary as the archive grows. Never append a second output directive.
    prompt = _built_in_prompt(fixed, True, True, reference='\n'.join(lines) + '\n\n')
    return _json(schema), prompt + '\n'.join(menus)


def decision_contract(content, messages, schema):
    """Return the full prompt only for the original template, schema and action menu."""
    defs = schema.get('$defs')
    if not isinstance(defs, dict) or 'belief_create' not in defs or 'action_item' not in defs:
        return None
    from .visual_workflow import _built_in_prompt
    fixed = content == _built_in_prompt(True, True, True)
    if not fixed and content != _built_in_prompt(False, True, True):
        return None
    if len(messages) != 2 or messages[1].get('role') != 'user':
        return None
    try:
        body = messages[1]['content']
        text = body[0]['text'] if isinstance(body, list) else body
        packet, _ = json.JSONDecoder().raw_decode(text)
        if _json(packet['action_schema']) != _json(defs['action_item']):
            return None
        expected, guide = _visual_contract(_ids(defs, 'belief_revise', 'id', 'b'),
            _ids(defs, 'outcome_review_value', 'decision_id', 'd'), fixed)
        actual = {**schema, '$defs': dict(defs, action_item={})}
        return guide if _json(actual) == expected else None
    except (ValueError, KeyError, TypeError, IndexError, RecursionError):
        return None


def share_sequence_bindings(content, schema):
    """Name the repeated receipt binding once in built-in workspace prompts."""
    if ('action_sequence' not in content or '$defs' in schema
            or not content.endswith('Supply parameters.payload directly as an object. The host encodes it.')):
        return schema
    from .harness_templates import _snapshot
    from .operation_routes import operation_argument_guide
    from .workspace_sequences import sequence_payload_schema
    from copy import deepcopy
    try:
        params = schema.get('anyOf', [schema])[0]['properties']['parameters']['properties']
        if (params['operation'] != {'const': 'action_sequence'}
                or _json(params['payload']) != _json(sequence_payload_schema())
                or not all(part in content for part in operation_argument_guide('action_sequence').values())
                or _snapshot(None)['entries']):
            return schema
        view = deepcopy(schema)
        payload = view.get('anyOf', [view])[0]['properties']['parameters']['properties']['payload']
        step = payload['oneOf'][0]['properties']['steps']['items']
        targets = step['properties']['bindings']['properties']
        if len(targets) > 1 and all(rule == targets['path'] for rule in targets.values()):
            view['$defs'] = {'receipt_binding': targets['path']}
            for name in targets:
                targets[name] = {'$ref': '#/$defs/receipt_binding'}
            return view
    except (ValueError, KeyError, TypeError, IndexError, RecursionError):
        pass
    return schema
