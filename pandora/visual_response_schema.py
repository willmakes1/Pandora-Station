"""Compact, decodeable public decision contracts without task-specific rules.

The native converter does not intersect root properties with sibling unions.
Each branch therefore declares a complete object, while local definitions share
its field grammars. Ledger checks still own reference existence and semantics.
"""
from copy import deepcopy
from collections import Counter
import re

ENUM_REFERENCE_LIMIT = 128
ALIAS_PATTERN = r'^@[A-Za-z][A-Za-z0-9_-]{0,63}$'


def canonicalize_declared_aliases(value, schema):
    """Match the ledger's exact alias shorthand before provider validation.

    Only a unique declaration in this public response authorizes adding '@'.
    No IDs, declarations, claims or actions are invented. Unknown references,
    reserved bN IDs, duplicate aliases and cycles still fail validation.
    """
    definitions = schema.get('$defs', {}) if isinstance(schema, dict) else {}
    # Current contracts separate creation/revision; old saved contracts used
    # one flat object. Both require the same exact alias-declaration grammar.
    properties = definitions.get('belief_create', definitions.get('belief_update', {})).get('properties', {})
    if (properties.get('alias', {}).get('pattern') != r'^[A-Za-z][A-Za-z0-9_-]{0,63}$'
            or not isinstance(value, dict) or not isinstance(value.get('belief_updates'), list)):
        return value, []
    updates = value['belief_updates']
    names = Counter(row['alias'] for row in updates if isinstance(row, dict)
                    and isinstance(row.get('alias'), str))
    declared = {row['alias'] for row in updates if isinstance(row, dict) and 'id' not in row
                and isinstance(row.get('alias'), str) and names[row['alias']] == 1
                and re.fullmatch(r'[A-Za-z][A-Za-z0-9_-]{0,63}', row['alias'])
                and not re.fullmatch(r'b[0-9]+', row['alias'])}
    paths = [(['belief_updates', i, 'depends_on'], row.get('depends_on'))
             for i, row in enumerate(updates) if isinstance(row, dict)]
    if isinstance(value.get('prediction'), dict):
        paths.append((['prediction', 'depends_on'], value['prediction'].get('depends_on')))
    changes = []
    for path, references in paths:
        if not isinstance(references, list):
            continue
        for i, ref in enumerate(references):
            if isinstance(ref, str) and ref in declared:
                changes.append({'kind': 'declared_alias_marker', 'path': path + [i],
                                'original': ref, 'canonical': '@' + ref})
    if not changes:
        return value, []
    result = deepcopy(value)
    for change in changes:
        target = result
        for key in change['path'][:-1]:
            target = target[key]
        target[change['path'][-1]] = change['canonical']
    return result, changes


def _ref(name):
    return {'$ref': '#/$defs/' + name}


def _known_ids(values, prefix):
    pattern = re.compile(prefix + r'[1-9][0-9]*')
    return list(dict.fromkeys(value for value in values or ()
                             if isinstance(value, str) and pattern.fullmatch(value)))


def _id_schema(ids, prefix):
    if len(ids) <= ENUM_REFERENCE_LIMIT:
        return {'type': 'string', 'enum': ids}
    return {'type': 'string', 'pattern': '^' + prefix + r'[1-9][0-9]*$',
            'description': 'Use an existing archive ID. Retrieve records if needed; the host verifies existence.'}


def _dependencies(ids):
    alias = {'type': 'string', 'pattern': ALIAS_PATTERN,
             'description': 'Reference @name declared as alias: name in this same decision.'}
    choices = [_id_schema(ids, 'b'), alias] if ids else [alias]
    return choices[0] if len(choices) == 1 else {'anyOf': choices}


def _nonnull(schema):
    """Remove only the outer nullable alternative, preserving nested unions."""
    alternatives = schema.get('anyOf')
    if alternatives is None:
        return deepcopy(schema)
    kept = [deepcopy(part) for part in alternatives if part != {'type': 'null'}]
    return kept[0] if len(kept) == 1 else {'anyOf': kept}


def evidence_response_schema(action_schema, reference_catalog, followup):
    """One source for the public archive contract and its prompt-only view."""
    from .visual_decision import BELIEF_UPDATES_SCHEMA, RECALL_SCHEMA
    from .visual_predictions import prediction_properties
    base = {'type': 'object', 'properties': {
        'actions': {'type': 'array', 'items': action_schema, 'minItems': 0},
        'notes': {'type': 'string'}, 'reason': {'type': 'string'},
        'recall': {'anyOf': [RECALL_SCHEMA, {'type': 'null'}]},
        'belief_updates': BELIEF_UPDATES_SCHEMA,
        'next_reasoning': {'type': 'string', 'enum': list(followup)},
        'memory_commit': {'type': 'string', 'enum': ['atomic', 'independent'],
            'description': 'Default atomic. Independent permits deferring invalid belief updates/review and proposed notes only when actions need none of those changes.'},
        **prediction_properties()},
        'required': ['actions', 'notes', 'reason'], 'additionalProperties': False}
    return build_response_schema(base, reference_catalog, allow_preview=True)


def with_controller_delegation(response_schema, action_schema):
    """Add optional bounded delegation without changing any existing branch."""
    from .controller_delegation import delegation_schema
    contract = delegation_schema(action_schema)
    if contract is None:
        return response_schema
    result = deepcopy(response_schema)
    if 'anyOf' in result:
        result.setdefault('$defs', {})['controller'] = contract
        for branch in result['anyOf']:
            # A hypothetical preview cannot grant execution authority.
            if 'preview' not in branch.get('required', ()):
                branch['properties']['controller'] = _ref('controller')
    else:
        result['properties']['controller'] = contract
    return result


def build_response_schema(base_schema, reference_catalog, *, allow_preview=False):
    """Constrain structure and known public references without choosing an action.

    Empty action sequences remain available for recall, belief updates, outcome
    review and a requested deep continuation. Notes or a prediction alone do not
    constitute an operation. Large archives use ID syntax instead of unbounded
    enums; this changes schema size, never the set of retrievable records.
    """
    base = deepcopy(base_schema)
    fields = base['properties']
    required = list(base.get('required', ()))
    beliefs = _known_ids(reference_catalog.get('belief_ids'), 'b')
    reviews = _known_ids(reference_catalog.get('reviewable_decision_ids'), 'd')
    definitions = {}

    # Store large item schemas only once, including their stricter variants.
    actions = deepcopy(fields['actions'])
    definitions['action_item'] = actions['items']
    actions['items'] = _ref('action_item')
    actions['minItems'] = max(1, actions.get('minItems', 0))
    definitions['actions'] = actions
    definitions['no_actions'] = {'type': 'array', 'items': _ref('action_item'), 'maxItems': 0}

    if 'belief_updates' in fields:
        updates = deepcopy(fields['belief_updates'])
        item = updates['items']
        props = item['properties']
        if 'id' in props:
            if beliefs:
                props['id'] = _id_schema(beliefs, 'b')
            else:
                del props['id']
        if 'alias' in props:
            props['alias'] = {'type': 'string', 'pattern': r'^[A-Za-z][A-Za-z0-9_-]{0,63}$',
                'description': 'New belief name, unique in this decision, without @. Use @name in depends_on.'}
        if 'depends_on' in props:
            props['depends_on']['items'] = _dependencies(beliefs)
        # Give constrained decoders distinct namespaces without enumerating an
        # ever-growing archive. The ledger still checks every exact record.
        for field in ('support', 'counter'):
            if field in props and props[field].get('items') == {'type': 'string'}:
                props[field]['items'] = {'type': 'string', 'pattern': r'^[fotd][1-9][0-9]*$'}
        if item.get('not') == {'required': ['id', 'alias']}:
            # Native decoders do not consistently enforce `not` beside an
            # object. Express this exact rule as complete closed alternatives,
            # preserving every other constraint and the host's ledger checks.
            create = deepcopy(item)
            del create['not']
            create['properties'].pop('id', None)
            definitions['belief_create'] = create
            forms = [_ref('belief_create')]
            if 'id' in props:
                revise = deepcopy(item)
                del revise['not']
                revise['properties'].pop('alias', None)
                revise['required'] = list(dict.fromkeys([*revise.get('required', ()), 'id']))
                definitions['belief_revise'] = revise
                forms.append(_ref('belief_revise'))
            definitions['belief_update'] = {'anyOf': forms}
        else:
            definitions['belief_update'] = item
        updates['items'] = _ref('belief_update')
        definitions['belief_updates'] = updates
        definitions['nonempty_updates'] = dict(updates, minItems=max(1, updates.get('minItems', 0)))

    for name in ('recall', 'prediction', 'outcome_review'):
        if name not in fields:
            continue
        if name == 'outcome_review' and not reviews:
            definitions[name] = {'type': 'null'}
            continue
        value = _nonnull(fields[name])
        if name == 'prediction' and 'depends_on' in value.get('properties', {}):
            value['properties']['depends_on']['items'] = _dependencies(beliefs)
        if name == 'outcome_review':
            value['properties']['decision_id'] = _id_schema(reviews, 'd')
        definitions[name + '_value'] = value
        definitions[name] = {'anyOf': [_ref(name + '_value'), {'type': 'null'}]}

    for name, value in fields.items():
        if name not in definitions:
            definitions[name] = deepcopy(value)

    properties = {name: _ref(name) for name in fields}
    def branch(changes=None, additionally_required=()):
        return {'type': 'object', 'properties': dict(properties, **(changes or {})),
                'required': list(dict.fromkeys(required + list(additionally_required))),
                'additionalProperties': False}

    branches = [branch()]
    memory_fields = {'actions': _ref('no_actions')}
    if 'prediction' in fields:
        memory_fields['prediction'] = {'type': 'null'}
    if 'recall' in fields:
        branches.append(branch(dict(memory_fields, recall=_ref('recall_value')), ('recall',)))
    if 'belief_updates' in fields:
        branches.append(branch(dict(memory_fields, belief_updates=_ref('nonempty_updates')), ('belief_updates',)))
    if 'outcome_review' in fields and reviews:
        branches.append(branch(dict(memory_fields, outcome_review=_ref('outcome_review_value')), ('outcome_review',)))
    if 'next_reasoning' in fields:
        branches.append(branch(dict(memory_fields, next_reasoning={'const': 'deep'}), ('next_reasoning',)))
    if allow_preview:
        hypothetical = {'actions': _ref('no_actions'), 'preview': _ref('actions'),
                        'notes': _ref('notes'), 'reason': _ref('reason')}
        branches.append({'type': 'object', 'properties': hypothetical,
                         'required': list(hypothetical), 'additionalProperties': False})
    return {'$defs': definitions, 'anyOf': branches}
