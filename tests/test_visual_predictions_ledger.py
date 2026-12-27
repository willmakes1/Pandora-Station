"""Prediction receipts bind model assessments to public evidence, not truth."""
from copy import deepcopy
import json

import pytest

from pandora.visual_evidence import EvidenceReferenceError, VisualEvidenceLedger
from test_visual_evidence import frame


def claim(text='The boundary may move.', **fields):
    return {'claim': text, 'status': 'hypothesis', **fields}


def setup():
    ledger = VisualEvidenceLedger()
    observation = frame()
    ledger.start(observation)
    return ledger, observation


def test_repeated_mismatches_keep_all_records_but_compact_prompt_reasons():
    ledger, observation = setup()
    ledger.begin_decision('', belief_updates=[claim()])
    for _ in range(7):
        decision = execute(ledger, observation,
            prediction={'expected': 'The boundary changes.', 'depends_on': ['b1']})
        ledger.begin_decision('', outcome_review={'decision_id': decision,
            'outcome': 'mismatched', 'observed': 'The boundary looks unchanged.'})
    packet = ledger.working_memory('Inspect the boundary.')
    compact = packet['items'][0]['dependency_review']
    assert len(compact['reasons']) == 4 and compact['reasons_omitted'] == 3
    full = ledger.lookup(**compact['read_full'])['items'][0]['dependency_review']
    assert len(full['reasons']) == 7
    assert len(ledger.prediction_context()['items']) == 2


def execute(ledger, observation, *, prediction=None, updates=(), planned=1, completed=1,
            status='completed'):
    decision = ledger.begin_decision('Try an observable change.', belief_updates=updates,
        prediction=prediction or {'expected': 'The boundary will move.'}, planned_actions=planned)
    for _ in range(completed):
        ledger.record_transition(observation, {'id': 'TAP'}, observation, decision_id=decision)
    ledger.finish_prediction(decision, {'status': status, 'planned': planned, 'completed': completed,
        'next_index': completed, 'remaining_actions': [{'id': 'TAP'}] * (planned - completed)})
    return decision


def test_validation_is_pure_and_prediction_aliases_bind_same_decision_revisions():
    ledger, observation = setup()
    updates = [claim(alias='premise', support=['o1']),
               claim('Try the boundary.', alias='plan', kind='plan', depends_on=['premise'])]
    prediction = {'expected': 'The boundary will move.', 'depends_on': ['plan', '@premise', 'plan']}
    original, memory = deepcopy((updates, prediction)), deepcopy(ledger.__dict__)
    normalized = ledger.validate_prediction_review(belief_updates=updates, prediction=prediction,
                                                   planned_actions=1)
    assert ledger.__dict__ == memory and (updates, prediction) == original
    assert normalized['prediction']['depends_on'] == ['b2', 'b1']
    decision = execute(ledger, observation, prediction=prediction, updates=updates)
    saved = ledger.lookup('decisions', ids=[decision])['items'][0]['prediction']
    assert saved['dependency_revisions'] == {'b2': 1, 'b1': 1}
    assert saved['dependency_revision_ids'] == {'b2': 'b2:r1', 'b1': 'b1:r1'}
    assert saved['dependency_evidence']['b1'] == {'revision_id': 'b1:r1', 'support': ['o1'], 'counter': []}
    assert saved['source'] == 'model' and saved['verified'] is False
    assert saved['observation_id'] == 'o1' and saved['before_id'] == 'f1'
    assert saved['reference_normalizations'][0] == {'source': 'host', 'kind': 'declared_alias_marker',
        'path': ['prediction', 'depends_on', 0], 'original': 'plan', 'canonical': '@plan', 'resolved_id': 'b2'}
    prediction['expected'] = 'Caller mutation.'
    assert ledger.lookup('decisions', ids=[decision])['items'][0]['prediction']['expected'] != prediction['expected']


def test_optional_review_null_normalization_is_pure_and_persists_only_supplied_text():
    ledger, observation = setup()
    target = execute(ledger, observation)
    authored = {'decision_id': target, 'outcome': 'uncertain', 'observed': 'The evidence is ambiguous.',
                'alternative': None, 'next_check': 'Inspect another observation.'}
    original, before = deepcopy(authored), deepcopy(ledger.__dict__)
    clean = ledger.validate_prediction_review(outcome_review=authored)['outcome_review']
    assert ledger.__dict__ == before and authored == original
    assert clean == {key: value for key, value in authored.items() if key != 'alternative'}
    decision = ledger.begin_decision('', outcome_review=authored)
    stored = ledger.lookup('decisions', ids=[decision])['items'][0]['outcome_review']
    assert 'alternative' not in stored and stored['next_check'] == authored['next_check']
    assert authored == original
    assert ledger.lookup('decisions', ids=[decision])['items'][0]['accepted_actions'] == 0


@pytest.mark.parametrize('field,value', [
    ('alternative', {}), ('alternative', []), ('next_check', {}), ('next_check', []),
    ('decision_id', None), ('outcome', None), ('observed', None),
])
def test_invalid_review_types_still_fail_before_any_ledger_commit(field, value):
    ledger, observation = setup()
    target = execute(ledger, observation)
    authored = {'decision_id': target, 'outcome': 'matched', 'observed': 'A visible change.', field: value}
    before = deepcopy(ledger.__dict__)
    with pytest.raises(ValueError):
        ledger.validate_prediction_review(outcome_review=authored)
    with pytest.raises(ValueError):
        ledger.begin_decision('', belief_updates=[claim(alias='not_committed')], outcome_review=authored)
    assert ledger.__dict__ == before


@pytest.mark.parametrize('reference', ['b1', 'b100', 'Premise', ' premise', 'premise ', '@missing'])
def test_alias_validation_never_guesses_future_ids_spelling_or_whitespace(reference):
    ledger, _ = setup()
    before = deepcopy(ledger.__dict__)
    with pytest.raises(EvidenceReferenceError):
        ledger.begin_decision('', belief_updates=[claim(alias='premise')], planned_actions=1,
                              prediction={'expected': 'A visible change.', 'depends_on': [reference]})
    assert ledger.__dict__ == before


def test_existing_id_wins_over_alias_and_bare_permanent_id_alias_is_not_repaired():
    ledger, _ = setup()
    ledger.begin_decision('', belief_updates=[claim('Original premise.')])
    decision = ledger.begin_decision('', planned_actions=1, belief_updates=[claim(alias='b1')],
                                    prediction={'expected': 'A visible change.', 'depends_on': ['b1', '@b1']})
    prediction = ledger.lookup('decisions', ids=[decision])['items'][0]['prediction']
    assert prediction['depends_on'] == ['b1', 'b2']
    assert 'reference_normalizations' not in prediction
    with pytest.raises(EvidenceReferenceError):
        ledger.begin_decision('', planned_actions=1, belief_updates=[claim(alias='b3')],
                             prediction={'expected': 'A visible change.', 'depends_on': ['b3']})


@pytest.mark.parametrize('fields', [
    {'prediction': {'expected': ' '}, 'planned_actions': 1},
    {'prediction': {'expected': 'Change.', 'hidden_state': 1}, 'planned_actions': 1},
    {'prediction': {'expected': 'Change.'}},
    {'prediction': {'expected': 'Change.'}, 'planned_actions': True},
    {'outcome_review': {'decision_id': 'd1', 'outcome': 'matched', 'observed': 'Changed.'}},
    {'outcome_review': {'decision_id': 'd99', 'outcome': 'matched', 'observed': 'Changed.'}},
    {'outcome_review': {'decision_id': 'd1', 'outcome': 'success', 'observed': 'Changed.'}},
    {'outcome_review': {'decision_id': 'd1', 'outcome': 'uncertain', 'observed': ''}},
])
def test_complete_validation_precedes_any_belief_or_decision_commit(fields):
    ledger, _ = setup()
    ledger.begin_decision('', prediction={'expected': 'Unexecuted.'}, planned_actions=1)
    before = deepcopy(ledger.__dict__)
    with pytest.raises(ValueError):
        ledger.validate_prediction_review(belief_updates=[claim(alias='new_claim')], **fields)
    with pytest.raises(ValueError):
        ledger.begin_decision('', belief_updates=[claim(alias='new_claim')], **fields)
    assert ledger.__dict__ == before


def test_partial_execution_receipts_are_exact_and_cannot_be_rewritten_or_extended():
    ledger, observation = setup()
    decision = ledger.begin_decision('', prediction={'expected': 'Several changes.'}, planned_actions=3)
    ledger.record_transition(observation, {'id': 'TAP'}, observation, decision_id=decision)
    before = deepcopy(ledger.__dict__)
    for bad in (
        {'status': 'completed', 'planned': 3, 'completed': 1, 'next_index': 1},
        {'status': 'interrupted', 'planned': 3, 'completed': 2, 'next_index': 2},
        {'status': 'interrupted', 'planned': 2, 'completed': 1, 'next_index': 1},
        {'status': 'interrupted', 'planned': 3, 'completed': 1, 'next_index': 0},
        {'status': 'interrupted', 'planned': 3, 'completed': 1, 'next_index': 1, 'score': 99},
    ):
        with pytest.raises(ValueError):
            ledger.finish_prediction(decision, bad)
        assert ledger.__dict__ == before
    receipt = {'status': 'interrupted', 'planned': 3, 'completed': 1, 'next_index': 1,
               'reason': 'PRIVATE HOST DIAGNOSTIC', 'remaining_actions': [{'id': 'TAP'}] * 2}
    ledger.finish_prediction(decision, receipt)
    ledger.finish_prediction(decision, receipt)  # Repeated persistence is idempotent.
    context = ledger.prediction_context()
    item = context['items'][0]
    assert context['needs_review'] and item['review_state'] == 'pending'
    assert (item['accepted_actions'], item['planned_actions'], item['execution_status'],
            item['execution_complete']) == (1, 3, 'interrupted', False)
    assert item['before_id'] == item['after_id'] == 'f1'
    assert (item['before_observation_id'], item['after_observation_id']) == ('o1', 'o2')
    assert 'PRIVATE HOST DIAGNOSTIC' not in json.dumps(ledger.lookup('decisions'))
    with pytest.raises(ValueError, match='rewritten'):
        ledger.finish_prediction(decision, dict(receipt, status='checkpoint'))
    with pytest.raises(ValueError, match='finalized'):
        ledger.record_transition(observation, {'id': 'TAP'}, observation, decision_id=decision)


@pytest.mark.parametrize('outcome', ['mismatched', 'uncertain'])
def test_reviews_flag_original_premises_and_dependent_plans_until_explicit_revision(outcome):
    ledger, observation = setup()
    decision = execute(ledger, observation, updates=[claim(alias='premise', support=['o1']),
        claim('Try the boundary.', alias='plan', kind='plan', depends_on=['@premise'])],
        prediction={'expected': 'The boundary will move.', 'depends_on': ['@plan']})
    original = deepcopy(ledger.lookup('decisions', ids=[decision])['items'][0]['prediction'])
    ledger.begin_decision('', outcome_review={'decision_id': decision, 'outcome': outcome,
        'observed': 'The boundary appears unchanged.', 'alternative': 'The premise may be wrong.',
        'next_check': 'Inspect the boundary again.'})
    assert ledger.dependency_review('b1')['needed'] and ledger.dependency_review('b2')['needed']
    assert all(row['status'] == 'hypothesis' for row in ledger.lookup('beliefs')['items'])
    review = ledger.lookup('decisions', ids=['d2'])['items'][0]['outcome_review']
    assert review['prediction_id'] == 'd1:prediction' and review['observation_id'] == 'o2'
    assert review['source'] == 'model' and review['verified'] is False
    # Another assessment cannot silently repair an unchanged recorded premise.
    ledger.begin_decision('', outcome_review={'decision_id': decision, 'outcome': 'matched',
                                              'observed': 'Reconsidered the comparison.'})
    assert ledger.dependency_review('b1')['needed']
    ledger.begin_decision('', belief_updates=[claim('Revised premise.', id='b1', support=['o2'])])
    assert not ledger.dependency_review('b1')['needed'] and ledger.dependency_review('b2')['needed']
    ledger.begin_decision('', belief_updates=[claim('Rechecked plan.', id='b2', depends_on=['b1'])])
    assert not ledger.dependency_review('b2')['needed'] and not ledger.prediction_context()['needs_review']
    assert ledger.lookup('decisions', ids=[decision])['items'][0]['prediction'] == original
    assert ledger.lookup('belief_revisions', ids=['b1:r1'])['items'][0]['support'] == ['o1']


def test_review_and_new_prediction_bind_to_current_occurrence_atomically():
    ledger, observation = setup()
    first = execute(ledger, observation, updates=[claim(alias='premise')],
                    prediction={'expected': 'Change.', 'depends_on': ['@premise']})
    second = ledger.begin_decision('', belief_updates=[claim('Updated.', id='b1')], planned_actions=1,
        outcome_review={'decision_id': first, 'outcome': 'uncertain', 'observed': 'Ambiguous.'},
        prediction={'expected': 'A distinguishable change.', 'depends_on': ['b1']})
    saved = ledger.lookup('decisions', ids=[second])['items'][0]
    assert saved['outcome_review']['observation_id'] == saved['prediction']['observation_id'] == 'o2'
    assert saved['prediction']['dependency_revision_ids'] == {'b1': 'b1:r2'}
    assert not ledger.dependency_review('b1')['needed']
    assert ledger.prediction_context()['items'] == []  # Second prediction has not executed.


def test_automatic_context_is_bounded_occurrence_aware_and_keeps_full_history():
    ledger, observation = setup()
    first = execute(ledger, observation, prediction={'expected': 'visible ' * 1000})
    item = ledger.prediction_context()['items'][0]
    assert len(item['expected']) == 600 and item['expected_characters'] == 8000
    assert 'frame_png' not in json.dumps(item) and item['recall']['ids'] == [first]
    assert ledger.prediction_context(limit=0)['needs_review']
    assert ledger.prediction_context(limit=0)['omitted'] == 1
    assert len(ledger.lookup('decisions', ids=[first])['items'][0]['prediction']['expected']) == 8000
    ledger.begin_decision('Read only.')
    assert ledger.prediction_context()['items'][0]['decision_id'] == first
    other = ledger.begin_decision('Unpredicted action.')
    ledger.record_transition(observation, {'id': 'TAP'}, observation, decision_id=other)
    assert not ledger.prediction_context()['needs_review']  # Identical pixels are a new occurrence.
    assert ledger.finish_prediction(other, None) is None
    latest = execute(ledger, observation)
    ledger.start(observation)
    assert ledger.prediction_context()['items'] == []
    assert ledger.lookup('decisions', ids=[first, latest])['total'] == 2


def test_recent_unlinked_mismatch_can_be_reassessed_without_losing_reviews():
    ledger, observation = setup()
    first = execute(ledger, observation)
    ledger.begin_decision('', outcome_review={'decision_id': first, 'outcome': 'mismatched',
                                             'observed': 'Unexpected pixels.'})
    assert ledger.prediction_context()['items'][0]['review_state'] == 'unresolved'
    ledger.begin_decision('', outcome_review={'decision_id': first, 'outcome': 'matched',
                                             'observed': 'Recalled evidence clarifies the comparison.'})
    assert not ledger.prediction_context()['needs_review']
    assert [row['outcome_review']['outcome'] for row in ledger.lookup('decisions', ids=['d2', 'd3'])['items']] == [
        'mismatched', 'matched']


def test_same_decision_cycle_or_bad_review_rolls_back_prediction_and_alias_indexes():
    ledger, _ = setup()
    before = deepcopy(ledger.__dict__)
    with pytest.raises(ValueError, match='cycle'):
        ledger.begin_decision('', planned_actions=1,
            belief_updates=[claim(alias='a', depends_on=['@b']), claim(alias='b', depends_on=['@a'])],
            prediction={'expected': 'Change.', 'depends_on': ['@a']})
    assert ledger.__dict__ == before
    with pytest.raises(EvidenceReferenceError):
        ledger.begin_decision('', planned_actions=1, belief_updates=[claim(alias='a')],
            prediction={'expected': 'Change.', 'depends_on': ['@a']},
            outcome_review={'decision_id': 'd1', 'outcome': 'matched', 'observed': 'Change.'})
    assert ledger.__dict__ == before


def test_linked_compact_decisions_keep_recall_instead_of_repeating_full_predictions():
    ledger, observation = setup()
    decision = execute(ledger, observation, prediction={'expected': 'visible ' * 1000})
    linked = ledger.linked_text([{'support': [decision]}], compact=True)['records'][0]
    assert linked['omitted_fields'] == ['notes', 'prediction']
    assert 'prediction' not in linked['record'] and linked['read_full']['ids'] == [decision]
    assert len(ledger.lookup('decisions', ids=[decision])['items'][0]['prediction']['expected']) == 8000
