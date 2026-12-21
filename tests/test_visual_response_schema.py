from copy import deepcopy
import json

import pytest
from jsonschema import Draft202012Validator

from pandora.visual_decision import BELIEF_UPDATES_SCHEMA, RECALL_SCHEMA
from pandora.visual_predictions import prediction_properties
from pandora.visual_response_schema import build_response_schema


def base_schema():
    return {'type': 'object', 'properties': {
        'actions': {'type': 'array', 'minItems': 0, 'items': {
            'type': 'object', 'properties': {'id': {'enum': ['MOVE', 'WAIT']}},
            'required': ['id'], 'additionalProperties': False}},
        'notes': {'type': 'string'}, 'reason': {'type': 'string'},
        'recall': {'anyOf': [deepcopy(RECALL_SCHEMA), {'type': 'null'}]},
        'belief_updates': deepcopy(BELIEF_UPDATES_SCHEMA),
        'next_reasoning': {'type': 'string', 'enum': ['auto', 'deep', 'routine']},
        **prediction_properties()}, 'required': ['actions', 'notes', 'reason'],
        'additionalProperties': False}


def validator(beliefs=('b1',), reviews=('d1',)):
    schema = build_response_schema(base_schema(), {'belief_ids': list(beliefs),
        'reviewable_decision_ids': list(reviews)})
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema)


def response(actions=(), **extra):
    return {'actions': list(actions), 'notes': '', 'reason': '', **extra}


def belief(**extra):
    return {'claim': 'A visible feature may matter.', 'status': 'hypothesis', **extra}


def review(**extra):
    return {'decision_id': 'd1', 'outcome': 'uncertain', 'observed': 'The observation differs.', **extra}


@pytest.mark.parametrize('identity,accepted', [
    ({}, True), ({'alias': 'new_claim'}, True), ({'id': 'b1'}, True),
    ({'id': 'b1', 'alias': 'new_claim'}, False),
])
def test_create_and_revise_identities_match_in_base_and_effective_contracts(identity, accepted):
    updates = [belief(**identity)]
    assert Draft202012Validator(BELIEF_UPDATES_SCHEMA).is_valid(updates) is accepted
    assert validator().is_valid(response([{'id': 'MOVE'}], belief_updates=updates)) is accepted


def test_effective_identity_forms_are_complete_closed_objects_for_native_decoders():
    definitions = validator().schema['$defs']
    create, revise = definitions['belief_create'], definitions['belief_revise']
    assert create['type'] == revise['type'] == 'object'
    assert create['additionalProperties'] is revise['additionalProperties'] is False
    assert 'id' not in create['properties'] and 'alias' not in revise['properties']
    assert 'id' in revise['required'] and 'alias' not in create['required']
    assert 'not' not in create and 'not' not in revise
    assert 'belief_revise' not in validator(beliefs=()).schema['$defs']


def test_alias_shorthand_still_supports_flat_saved_contracts():
    from pandora.visual_response_schema import canonicalize_declared_aliases
    legacy = {'$defs': {'belief_update': {'properties': {
        'alias': {'type': 'string', 'pattern': r'^[A-Za-z][A-Za-z0-9_-]{0,63}$'}}}}}
    original = response([{'id': 'MOVE'}], belief_updates=[belief(alias='premise')],
                        prediction={'expected': 'A change.', 'depends_on': ['premise']})
    normalized, audit = canonicalize_declared_aliases(original, legacy)
    assert normalized['prediction']['depends_on'] == ['@premise']
    assert original['prediction']['depends_on'] == ['premise'] and len(audit) == 1


def test_harness_edits_cannot_remove_identity_exclusion():
    from pandora.harness_templates import _narrow
    widened = deepcopy(BELIEF_UPDATES_SCHEMA)
    del widened['items']['not']
    with pytest.raises(ValueError):
        _narrow(BELIEF_UPDATES_SCHEMA, widened)
    effective = validator().schema
    widened = deepcopy(effective)
    widened['$defs']['belief_revise']['properties']['alias'] = {'type': 'string'}
    with pytest.raises(ValueError):
        _narrow(effective, widened)


def test_exact_declared_alias_shorthand_is_normalized_without_touching_actions():
    from pandora.visual_response_schema import canonicalize_declared_aliases
    original = response([{'id': 'MOVE'}], belief_updates=[belief(alias='premise'),
        belief(alias='plan', depends_on=['premise'])], prediction={'expected': 'A change', 'depends_on': ['plan']})
    saved = deepcopy(original)
    check = validator(beliefs=(), reviews=())
    normalized, audit = canonicalize_declared_aliases(original, check.schema)
    assert original == saved and normalized['actions'] == original['actions']
    assert normalized['belief_updates'][1]['depends_on'] == ['@premise']
    assert normalized['prediction']['depends_on'] == ['@plan']
    assert len(audit) == 2
    check.validate(normalized)


@pytest.mark.parametrize('reference', ['unknown', 'Premise', ' premise', 'b99'])
def test_alias_repair_does_not_guess_ids(reference):
    from pandora.visual_response_schema import canonicalize_declared_aliases
    check = validator(beliefs=(), reviews=())
    original = response([{'id': 'MOVE'}], belief_updates=[belief(alias='premise'),
        belief(alias='b99'), belief(alias='plan', depends_on=[reference])])
    normalized, audit = canonicalize_declared_aliases(original, check.schema)
    assert normalized is original and audit == []
    assert list(check.iter_errors(normalized))


def test_duplicate_alias_declarations_are_not_repaired():
    from pandora.visual_response_schema import canonicalize_declared_aliases
    original = response([{'id': 'MOVE'}], belief_updates=[belief(alias='duplicate'),
        belief(alias='duplicate'), belief(alias='plan', depends_on=['duplicate'])])
    normalized, audit = canonicalize_declared_aliases(original, validator(beliefs=()).schema)
    assert normalized is original and audit == []


@pytest.mark.parametrize('value', [
    response([{'id': 'MOVE'}]),
    response(recall={'kind': 'beliefs'}),
    response(belief_updates=[belief(alias='premise')]),
    response(outcome_review=review(alternative=None, next_check='')),
    response(next_reasoning='deep'),
    response(recall={'kind': 'beliefs'}, prediction=None, outcome_review=None),
    response([{'id': 'WAIT'}], recall=None, belief_updates=[], prediction=None, outcome_review=None),
    response([{'id': 'MOVE'}], prediction={'expected': 'A change.', 'depends_on': ['b1', '@new']},
             belief_updates=[belief(alias='new', depends_on=['b1'])]),
])
def test_legitimate_action_and_memory_operations_remain_valid(value):
    validator().validate(value)


@pytest.mark.parametrize('value', [
    response(), response(recall=None), response(belief_updates=[]),
    response(outcome_review=None), response(next_reasoning='auto'), response(next_reasoning='routine'),
    response(notes='A plan without an operation.'),
    response(prediction={'expected': 'A change.'}),
    response(next_reasoning='deep', prediction={'expected': 'No executed sequence.'}),
    response([{'id': 'INVENTED'}]),
    response([{'id': 'MOVE'}], extra='not allowed'),
    response(outcome_review=review(decision_id='d999')),
    response(belief_updates=[belief(depends_on=['b999'])]),
    response([{'id': 'MOVE'}], prediction={'expected': 'A change.', 'depends_on': ['bare_alias']}),
    response([{'id': 'MOVE'}], prediction={'expected': '', 'depends_on': []}),
])
def test_empty_or_structurally_invalid_operations_are_rejected(value):
    assert not validator().is_valid(value)


def test_no_prior_references_never_emit_empty_enums_or_review_branch():
    checked = validator(beliefs=(), reviews=())
    checked.validate(response(belief_updates=[belief(alias='new', depends_on=['@other']), belief(alias='other')]))
    checked.validate(response([{'id': 'WAIT'}], outcome_review=None,
                              prediction={'expected': 'No change.', 'depends_on': []}))
    assert not checked.is_valid(response(outcome_review=review()))
    assert not checked.is_valid(response(belief_updates=[belief(id='b1')]))
    assert len(checked.schema['anyOf']) == 4
    assert '"enum": []' not in json.dumps(checked.schema)


def test_large_reference_catalog_uses_syntax_without_limiting_retrievable_ids():
    checked = validator(beliefs=[f'b{i}' for i in range(1, 130)], reviews=[f'd{i}' for i in range(1, 130)])
    checked.validate(response(outcome_review=review(decision_id='d129')))
    checked.validate(response(belief_updates=[belief(id='b129', depends_on=['b128', '@new'])]))
    assert not checked.is_valid(response(outcome_review=review(decision_id='d0')))
    assert not checked.is_valid(response(belief_updates=[belief(depends_on=['b0'])]))
    # Syntax is only a decoding aid; actual existence/cycles/alias declarations
    # remain checked against the public ledger before any commit.
    checked.validate(response(outcome_review=review(decision_id='d999999')))
    assert 'd129' not in json.dumps(checked.schema)


def test_schema_is_factored_and_input_is_not_mutated():
    original = base_schema()
    before = deepcopy(original)
    # A large tool/action contract must not be copied once per root branch.
    original['properties']['actions']['items']['description'] = 'marker-for-large-contract ' * 500
    baseline = deepcopy(original)
    schema = build_response_schema(original, {'belief_ids': ['b1'], 'reviewable_decision_ids': ['d1']})
    assert original == baseline and before != baseline
    assert 'properties' not in schema and len(schema['anyOf']) == 5
    assert json.dumps(schema).count('marker-for-large-contract') == 500
    refs = []
    def visit(value):
        if isinstance(value, dict):
            if '$ref' in value:
                assert set(value) == {'$ref'}
                refs.append(value['$ref'])
            for child in value.values(): visit(child)
        elif isinstance(value, list):
            for child in value: visit(child)
    visit(schema)
    assert refs and all(ref.startswith('#/$defs/') and ref.split('/')[-1] in schema['$defs'] for ref in refs)
