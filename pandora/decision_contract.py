"""Short presentation of built-in decisions for prompt-schema providers.

Nothing here parses a reply or authorizes a call. The host always checks the
complete effective JSON Schema, including user overrides, before dispatch.
"""
from functools import lru_cache
import json


OBJECT_RESPONSE_FRAMING = (
    'Keep all top-level fields inside this single object. Finish after its closing brace. '
    'No repeated object, text outside it, or tool-call markup.')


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
def _visual_contract(beliefs, reviews, fixed, delegated=False, rehearsed=False,
                     rehearsal_effort=False, rehearsal_required=False, max_assignments=None,
                     rehearsal_reviews=()):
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
    from .visual_expression import MEASURE_EXPRESSION_GUIDANCE
    from .visual_measurements import REPLAY_SCHEMA
    if inspect != INSPECTION_SCHEMA or replay != REPLAY_SCHEMA:
        raise ValueError('Unexpected inspection fields')
    lines = [
        'Optional fields ({} one object; [] array; ? optional; | alternatives; omit unused fields):',
        'prediction: ' + render(defs['prediction_value']) + ' with actions',
        *(['outcome_review: ' + render(defs['outcome_review_value']) + ' only for an executed prediction; '
           'copy an exact eligible DecisionID, never invent one or use the current/unreviewable decision.'] if reviews else []),
        'belief_updates: [' + fields(create, 'alias') + ']',
        'New: host assigns id; omit id. ' + NEW_BELIEF_ROW + ' Optional unique bare "alias":"name" for "depends_on":["@name"] in this reply.'
        + ('\nRevise: add id:BeliefID, no alias. ' + REVISED_BELIEF_ROW +
           ' Copy the exact existing ID from BeliefID; never allocate or increment bN. Omit revision.' if beliefs else '')
        + ' "plan" belongs in kind only.',
        'recall: choose one. Records accept offset and limit (1..100). Bundle images come from that page.',
        fields(records, *paging, *defaults), fields(search, *paging, *defaults), fields(bundles, *paging),
        INSPECTION_GUIDE,
        'expr: ' + MEASURE_EXPRESSION_GUIDANCE + ' '
        'measure: expected follows expr type; omit rather than null. each:true pauses on mismatch or uncertainty.',
        'memory_commit: ' + render(defs['memory_commit']) + ' (default atomic)',
        'next_reasoning: ' + render(defs['next_reasoning']),
        'actions:[] needs recall, nonempty belief_updates, '
        + ('outcome_review, ' if reviews else '')
        + ('rehearsal_review, ' if rehearsal_reviews else '') + 'or next_reasoning:"deep". '
        'Preview alone uses actions:[], preview (nonempty action array), notes and reason.']
    if rehearsal_required:
        lines[0] = 'Response fields ({} one object; [] array; ? optional; | alternatives; omit unused optional fields):'
    if delegated:
        from .controller_delegation import delegation_schema
        # Render the canonical extension, naming its dynamic operation enum
        # once through the existing action menu. No task data enters this cache.
        contract = delegation_schema({'type': 'object', 'properties': {'id': {'const': 'operation'}},
                                      'required': ['id']})
        operation = contract['properties']['allowed_operations']['items']
        lines.insert(1, 'controller: ' + _shape(contract, {id(operation): 'ActionID'})
            + '. ActionID is an exact operation identifier from action_schema. '
              'Delegates live follow-up after these actions when its goal, premises and return conditions are clear. '
              'rehearsal.controller applies only to its isolated branch. Omit with preview.')
    if rehearsed:
        from .rehearsal_contract import REHEARSAL_GUIDANCE, REHEARSAL_EFFORT_GUIDANCE, REHEARSAL_REQUIRED_GUIDANCE
        guidance = REHEARSAL_REQUIRED_GUIDANCE if rehearsal_required else REHEARSAL_GUIDANCE
        if max_assignments is not None:
            guidance += (f' rehearsal accepts one assignment object or an array of 1..{max_assignments} independent assignments. '
                         'Capacity is a ceiling, not a target; do not manufacture tests to fill it.')
        lines.insert(1, guidance + (' ' + REHEARSAL_EFFORT_GUIDANCE if rehearsal_effort else ''))
    if rehearsal_reviews:
        from .rehearsal_findings import review_schema
        contract = review_schema(rehearsal_reviews)
        key = contract['items']['properties']['request_id']
        menus.append('RehearsalID = ' + _shape(key, {}))
        lines.insert(1, 'rehearsal_review: ' + _shape(contract, {id(key): 'RehearsalID'})
            + '. Use a shown request ID once; state the finding and conditions. '
              'Findings remain unverified branch evidence. Omit unchanged reviews.')
    # Keep the ordinary reply together, after the reference. Only live ID
    # menus vary as the archive grows. Never append a second output directive.
    prompt = _built_in_prompt(fixed, True, True, reference='\n'.join(lines) + '\n\n')
    return _json(schema), prompt + '\n'.join(menus)


def decision_contract(content, messages, schema):
    """Return the full prompt only for the original template, schema and action menu."""
    defs = schema.get('$defs')
    if not isinstance(defs, dict) or 'belief_create' not in defs or 'action_item' not in defs:
        return None
    from .visual_workflow import _built_in_prompt, _REPLY, required_action_fields, required_action_guidance
    fixed = content == _built_in_prompt(True, True, True)
    if not fixed and content != _built_in_prompt(False, True, True):
        return None
    # Observer reports and handoff context are retained verbatim, outside the
    # cacheable system contract. Additional authoritative instructions retain
    # full-schema presentation, just like an edited initial system prompt.
    if (len(messages) < 2 or messages[1].get('role') != 'user'
            or any(row.get('role') not in ('user', 'assistant') for row in messages[2:])):
        return None
    try:
        body = messages[1]['content']
        text = body[0]['text'] if isinstance(body, list) else body
        packet, _ = json.JSONDecoder().raw_decode(text)
        if _json(packet['action_schema']) != _json(defs['action_item']):
            return None
        delegated = 'controller' in defs
        rehearsed = 'rehearsal' in defs
        effort_policy = None
        max_assignments = None
        rehearsal_required = 'rehearsal' in required_action_fields(schema)
        rehearsal_reviews = ()
        if 'rehearsal_review' in defs:
            from .rehearsal_findings import known_requests
            rehearsal_context = packet.get('rehearsal') or {}
            if not isinstance(rehearsal_context, dict):
                return None
            rehearsal_reviews = tuple(known_requests(rehearsal_context))
            if not rehearsal_reviews:
                return None
        if rehearsed:
            from .rehearsal_contract import _checked_effort_policy, assignment_capacity
            rehearsal_context = packet.get('rehearsal') or {}
            if not isinstance(rehearsal_context, dict):
                return None
            effort_policy = _checked_effort_policy(rehearsal_context.get('controller_effort_policy'))
            max_assignments = assignment_capacity(rehearsal_context)
            reported_required = rehearsal_context.get('assignment_required', False)
            if type(reported_required) is not bool or reported_required != rehearsal_required:
                return None
        expected, guide = _visual_contract(_ids(defs, 'belief_revise', 'id', 'b'),
            _ids(defs, 'outcome_review_value', 'decision_id', 'd'), fixed, delegated, rehearsed,
            bool(effort_policy and effort_policy['allowed_requests']), rehearsal_required, max_assignments,
            rehearsal_reviews)
        expected = json.loads(expected)
        if delegated:
            from .visual_response_schema import with_controller_delegation
            # Compare the entire effective schema against the exact supported
            # extension. Never strip unknown/custom fields to force a match.
            expected = with_controller_delegation(expected, defs['action_item'])
        if rehearsed:
            from .rehearsal_contract import with_rehearsal_schema
            expected = with_rehearsal_schema(expected, defs['action_item'],
                controller_effort_policy=effort_policy, require_assignment=rehearsal_required,
                max_assignments=max_assignments)
        if rehearsal_reviews:
            from .rehearsal_findings import with_rehearsal_review_schema
            expected = with_rehearsal_review_schema(expected, rehearsal_reviews)
        # Normalize only the shared live action menu. Embedded rehearsal action
        # rules remain exact, so a narrower/custom nested schema cannot disappear.
        actual = {**schema, '$defs': dict(defs, action_item={})}
        if _json(actual) != _json(expected):
            return None
        if rehearsal_required:
            required_guide = required_action_guidance(schema)
            shape = packet.get('response_shape', {})
            # The ordinary adapter also serves native grammar and custom
            # prompts. Retain its example there; show the identical example
            # here only when it is not already present in the current packet.
            if not isinstance(shape, dict) or required_guide not in str(shape.get('rehearsal', '')):
                guide = guide.replace(_REPLY, required_guide + '\n' + _REPLY)
        return guide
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
