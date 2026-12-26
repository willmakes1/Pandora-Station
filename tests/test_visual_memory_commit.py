"""Independent metadata transactions retain original action/reference checks."""
from copy import deepcopy

import pytest

from pandora.visual_evidence import VisualEvidenceLedger
from pandora.visual_memory_commit import candidate_for_independent_commit
from pandora.visual_response_schema import build_response_schema
from tests.test_visual_decision import frame
from tests.test_visual_response_schema import base_schema, belief, response


def setup():
    ledger = VisualEvidenceLedger()
    ledger.start(frame())
    ledger.begin_decision('Known state.', belief_updates=[belief()])
    base = base_schema()
    base['properties']['memory_commit'] = {'enum': ['atomic', 'independent']}
    schema = build_response_schema(base, ledger.reference_catalog())
    action = base['properties']['actions']['items']
    value = response([{'id': 'MOVE'}], notes='Proposed new memory.', reason='Inspect current evidence.',
                     memory_commit='independent', belief_updates=[belief(id='b99', alias='new_claim')])
    return ledger, schema, action, value


def apply(value, schema, ledger, action, **kwargs):
    return candidate_for_independent_commit(value, schema, ledger, action,
                                           notes_before=kwargs.get('notes_before', 'Committed notes.'))


def test_independent_bad_memory_defers_exact_draft_and_preserves_actions_and_prior_notes():
    ledger, schema, action, value = setup()
    before = deepcopy((value, schema, ledger.summary(latest_decisions=10)))
    core, receipt = apply(value, schema, ledger, action)
    assert core['actions'] == value['actions'] and core['reason'] == value['reason']
    assert core['notes'] == 'Committed notes.' and 'belief_updates' not in core
    assert receipt['status'] == 'uncommitted'
    assert set(receipt['fields']) == {'belief_updates', 'notes'}
    assert receipt['proposed'] == {'belief_updates': value['belief_updates'], 'notes': value['notes']}
    assert 'actions' not in receipt['proposed'] and len(receipt['source_sha256']) == 64
    assert receipt['diagnostic'] and ledger.lookup('beliefs')['total'] == 1
    assert (value, schema, ledger.summary(latest_decisions=10)) == before


def test_existing_id_with_alias_defers_only_when_explicitly_independent():
    ledger, schema, action, value = setup()
    value['belief_updates'] = [belief(id='b1', alias='revision_name')]
    before = deepcopy(ledger.summary(latest_decisions=10))
    core, receipt = apply(value, schema, ledger, action)
    assert core['actions'] == value['actions'] and core['notes'] == 'Committed notes.'
    assert receipt['proposed']['belief_updates'] == value['belief_updates']
    assert receipt['diagnostic']['category'] == 'schema_violation'
    value.pop('memory_commit')
    assert apply(value, schema, ledger, action) is None
    assert ledger.summary(latest_decisions=10) == before


@pytest.mark.parametrize('change', [
    {'memory_commit': 'atomic'}, {'memory_commit': None}, {'actions': []},
    {'actions': [{'id': 'INVENTED'}]}, {'extra': True}, {'reason': None},
    {'recall': {'kind': 'frames', 'ids': ['f999']}},
    {'prediction': {'expected': 'A change.', 'depends_on': ['b99']}},
    {'prediction': {'expected': 'A change.', 'depends_on': ['@new_claim']}},
    {'reason': 'Act using @new_claim.'},
    {'belief_updates': 'malformed'}, {'belief_updates': [42]},
    {'belief_updates': [belief(id=12)]},
])
def test_unsafe_or_undeclared_split_stays_atomic(change):
    ledger, schema, action, value = setup()
    value.update(change)
    before = deepcopy(ledger.summary())
    assert apply(value, schema, ledger, action) is None
    assert ledger.summary() == before


def test_omitted_policy_preserves_legacy_atomic_behavior():
    ledger, schema, action, value = setup()
    value.pop('memory_commit')
    assert apply(value, schema, ledger, action) is None


def test_valid_optional_memory_still_commits_normally():
    ledger, schema, action, value = setup()
    value['belief_updates'] = [belief(alias='new_claim')]
    assert apply(value, schema, ledger, action) is None


def test_semantic_cycle_can_be_deferred_only_when_core_has_no_dependency():
    ledger, schema, action, value = setup()
    value['belief_updates'] = [belief(id='b1', depends_on=['b1'])]
    core, receipt = apply(value, schema, ledger, action)
    assert core['actions'] == value['actions']
    assert receipt['proposed']['belief_updates'] == value['belief_updates']
    value['prediction'] = {'expected': 'A change.', 'depends_on': ['b1']}
    assert apply(value, schema, ledger, action) is None


def test_transitive_prediction_dependency_blocks_group_deferral():
    ledger, schema, action, value = setup()
    ledger.begin_decision('', belief_updates=[belief(depends_on=['b1'])])
    base = base_schema()
    base['properties']['memory_commit'] = {'enum': ['atomic', 'independent']}
    schema = build_response_schema(base, ledger.reference_catalog())
    value['belief_updates'] += [belief(id='b1')]
    value['prediction'] = {'expected': 'A change.', 'depends_on': ['b2']}
    assert apply(value, schema, ledger, action) is None


def test_existing_independent_prediction_and_recall_remain_unchanged():
    ledger, schema, action, value = setup()
    value.update(prediction={'expected': 'A change.', 'depends_on': ['b1']},
                 recall={'kind': 'observations', 'ids': ['o1']})
    core, receipt = apply(value, schema, ledger, action)
    assert core['prediction'] == value['prediction'] and core['recall'] == value['recall']
    assert receipt['status'] == 'uncommitted'


def test_custom_required_memory_and_prior_note_constraints_are_not_bypassed():
    ledger, schema, action, value = setup()
    required = deepcopy(schema)
    for branch in required['anyOf']:
        branch['required'].append('belief_updates')
    assert apply(value, required, ledger, action) is None
    schema['$defs']['notes'] = {'type': 'string', 'maxLength': 3}
    assert apply(value, schema, ledger, action) is None


def test_unknown_outcome_reference_is_retained_as_uncommitted_not_certified():
    ledger, schema, action, value = setup()
    value.pop('belief_updates')
    value['outcome_review'] = {'decision_id': 'd999', 'outcome': 'matched', 'observed': 'Unverified proposal.'}
    core, receipt = apply(value, schema, ledger, action)
    assert 'outcome_review' not in core
    assert receipt['proposed']['outcome_review'] == value['outcome_review']
    assert ledger.lookup('decisions', ids=['d1'])['items'][0].get('outcome_review') is None
