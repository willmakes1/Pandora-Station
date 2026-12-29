"""Bounded public measurement tests. Local synthetic images and a stub planner."""
from copy import deepcopy
import json
import threading

import pytest
from jsonschema import Draft202012Validator

from pandora.visual_decision import CachedVisualDecisionAdapter, RECALL_SCHEMA
from pandora.visual_evidence import VisualEvidenceLedger
from pandora.visual_experience import capture_experience
from pandora.visual_interaction import VisualSession
from pandora.visual_predictions import validate_prediction_fields
from pandora.visual_measurements import validate_measure
from tests.test_visual_decision import Client, frame
from tests.test_visual_evidence import frame as small
from tests.test_visual_interaction import Environment


def _ledger():
    ledger = VisualEvidenceLedger()
    ledger.start(frame())
    return ledger


def _turn(count=0, **fields):
    return json.dumps(dict(actions=[{'id': 'ACTION1'}] * count, notes='inspect', reason='test', **fields))


@pytest.mark.parametrize('measure', [
    {'expr': 'count(a!=b)', 'expected': True},
    {'expr': 'count(a!=b)', 'expected': 1.0},
    {'expr': 'count(a!=b)', 'expected': -1},
    {'expr': 'any(a!=b)', 'expected': 1},
    {'expr': 'box(a!=b)', 'expected': [0, 0, 0, 2]},
    {'expr': 'box(a!=b)', 'expected': [0, 0, 1, False]},
    {'expr': 'all(a!=b)', 'expected': False, 'each': 1},
    {'expr': 'count(a!=b)', 'expected': 0, 'ids': ['f1']},
    {'expr': 'count(a!=b)', 'expected': 0, 'save_as': 'change'},
    {'expr': 'count(secret)', 'expected': 0},
    {'expr': 'count(a!=b)' * 40, 'expected': 0},
])
def test_ill_typed_or_unbound_tests_rejected_before_mutation(measure):
    ledger = _ledger()
    prediction = {'expected': 'a change', 'measure': measure}
    before = deepcopy(ledger.__dict__)
    with pytest.raises(ValueError):
        validate_prediction_fields({'prediction': prediction}, ledger, planned_actions=1)
    with pytest.raises(ValueError):
        ledger.begin_decision('', planned_actions=1, prediction=prediction)
    assert ledger.__dict__ == before


@pytest.mark.parametrize('path', [
    ('prediction', 'measure', 'expr'), ('recall', 'expr'), ('rehearsal', 'measure', 'expr')])
def test_expected_type_error_identifies_field_without_coercion_or_input_echo(path):
    test = {'expr': 'count(a!=b)', 'expected': True}
    before = deepcopy(test)
    with pytest.raises(ValueError) as failure:
        validate_measure(test, expr_path=path)
    detail = failure.value.diagnostic
    assert detail['path'] == [*path[:-1], 'expected']
    assert detail['pointer'] == '/' + '/'.join([*path[:-1], 'expected'])
    assert detail['validator'] == 'measure_expected'
    assert detail['operation'] == 'count'
    assert detail['expected_type'] == 'integer' and detail['received_type'] == 'boolean'
    assert 'coerce' in detail['row_guidance'] and test == before
    assert 'count(a!=b)' not in str(failure.value)


@pytest.mark.parametrize('test,expected_type,received_type', [
    ({'expr': 'count(a!=b)', 'expected': -1}, 'integer', 'integer'),
    ({'expr': 'count(a!=b)', 'expected': 1.0}, 'integer', 'number'),
    ({'expr': 'any(a!=b)', 'expected': 1}, 'boolean', 'integer'),
    ({'expr': 'box(a!=b)', 'expected': [0, 0, 0, 4]}, ['array', 'null'], 'array'),
])
def test_measure_feedback_keeps_range_shape_and_exact_type_validation(test, expected_type, received_type):
    with pytest.raises(ValueError) as failure:
        validate_measure(test)
    detail = failure.value.diagnostic
    assert detail['expected_type'] == expected_type and detail['received_type'] == received_type
    assert detail['constraint']


@pytest.mark.parametrize(('expr', 'expected', 'observed', 'result'), [
    ("count(a=='#040506')", 4096, 4096, 'matched'),
    ("count(b=='#040506')", 0, 4096, 'mismatch'),
    ('box(a!=b)', [0, 0, 64, 64], [0, 0, 64, 64], 'matched'),
    ('box(a==b)', None, None, 'matched'),
    ('all(a==b)', True, False, 'mismatch'),
    ('any(a!=b)', True, True, 'matched'),
])
def test_effects_are_pixel_only_and_linked_to_actual_prefix(expr, expected, observed, result):
    ledger = _ledger()
    test = {'expr': expr, 'expected': expected}
    d = ledger.begin_decision('', planned_actions=2, prediction={
        'expected': 'an interpretation', 'measure': test, 'depends_on': ['@x']},
        belief_updates=[dict(claim='premise', alias='x', status='hypothesis')])
    test.clear()
    middle, final = frame((1, 2, 3, 255)), frame((4, 5, 6, 255))
    ledger.record_transition(frame(), {'id': 'op'}, middle, decision_id=d)
    ledger.record_transition(middle, {'id': 'op'}, final, decision_id=d)
    receipt = ledger.finish_prediction(d, dict(planned=2, completed=2, next_index=2, status='completed'))
    outcome = receipt['measurement_comparison']
    assert outcome['result'] == result and outcome['observed'] == observed
    assert (outcome['before_id'], outcome['after_id']) == ('f1', 'f3')
    assert (outcome['first_transition_id'], outcome['last_transition_id']) == ('t1', 't2')
    assert 'pixel_comparison' not in receipt
    item, = ledger.prediction_context()['items']
    assert item['measurement_comparison'] == outcome
    assert item['verified'] is False and 'outcome_review' not in item
    assert ledger.dependency_review('b1')['needed'] is (result == 'mismatch')
    assert ledger.lookup('beliefs')['items'][0]['status'] == 'hypothesis'
    outcome.clear()
    assert ledger.prediction_context()['items'][0]['measurement_comparison']['result'] == result


@pytest.mark.parametrize(('status', 'reason'), [
    ('checkpoint', 'incomplete_sequence'), ('completed', 'different_frame_sizes')])
def test_missing_or_incompatible_endpoint_never_becomes_a_verdict(status, reason):
    ledger = _ledger()
    planned = 2 if status == 'checkpoint' else 1
    d = ledger.begin_decision('', planned_actions=planned, prediction={
        'expected': 'unchanged', 'measure': dict(expr='count(a!=b)', expected=0)})
    ledger.record_transition(frame(), {'id': 'op'}, small(), decision_id=d)
    receipt = ledger.finish_prediction(d, dict(planned=planned, completed=1, next_index=1, status=status))
    check = receipt['measurement_comparison']
    assert check['result'] == 'inconclusive' and check['reason'] == reason
    assert 'observed' not in check


@pytest.mark.parametrize('workflow', ['compact', 'standard'])
def test_session_checkpoints_before_next_action_and_replays_without_evaluation(workflow):
    test = dict(expr='count(a!=b)', expected=4096)
    client = Client(_turn(3, prediction=dict(expected='change', measure=dict(test, each=True))))
    env = Environment()
    session = VisualSession(env, CachedVisualDecisionAdapter(client, 'test-model', workflow=workflow))
    session.start()
    cancel = threading.Event()
    row = session.step(cancel)
    assert len(env.actions) == 2 and len(client.calls) == 1
    assert row['sequence']['status'] == 'checkpoint'
    assert row['sequence']['remaining_actions'] == [{'id': 'ACTION1'}]
    result = row['prediction_execution']['measurement_comparison']
    assert result['transition_id'] == 't2' and result['step'] == 2
    assert result['result'] == 'mismatch' and result['observed'] == 0
    request = dict(test, kind='inspect', operation='replay', ids=['t2', 't1'])
    Draft202012Validator(RECALL_SCHEMA).validate(request)
    client.output = _turn(recall=request)
    assert session.step(cancel)['environment_unchanged']
    client.output = _turn(1)
    session.step(cancel)
    assert len(env.actions) == 3 and len(client.calls) == 3
    messages = str(client.calls[-1][1])
    assert 'recorded_pixels_only' in messages and 'levels_completed' not in messages
    assert 'not model input' not in messages
    items = session.evidence.lookup(**request)['items']
    assert session.evidence.lookup(**request)['summary'] == dict(matched=1, mismatch=1, unknown=0, counterexample='t2')
    assert [(r['transition_id'], r['result']) for r in items] == [('t2', 'mismatch'), ('t1', 'matched')]
    for bad in ({'save_as': 'bad'}, {'ids': ['t0']}, {'ids': ['t1'] * 2}, {'ids': ['d1']},
                {'expected': True}, {'ids': []}, {'each': True}, {'expr': 'count(secret)'}):
        with pytest.raises(ValueError):
            session.evidence.validate_recall(dict(request, **bad))
        with pytest.raises(ValueError):
            session.evidence.lookup(**dict(request, **bad))
    assert session.evidence.inspection_names == []


def test_observation_citations_export_exact_occurrences_without_pixels_or_scores():
    ledger = _ledger()
    d = ledger.begin_decision('')
    ledger.record_transition(frame(), {'id': 'op'}, frame(), decision_id=d)
    ledger.begin_decision('', belief_updates=[dict(claim='unverified', status='hypothesis',
                                                 support=['o1'], counter=['o2'])])
    packet = capture_experience(ledger, provenance=dict(run_id='run', episode_id='episode', score='secret'),
                                journal_path='fixture')
    rows = packet['conclusions'][0]['evidence']
    assert [r['kind'] for r in rows] == ['observations', 'observations', 'frames']
    assert [r['record']['transition_id'] for r in rows[:2]] == [None, 't1']
    assert all(r['record']['frame_id'] == 'f1' for r in rows[:2])
    assert 'secret' not in str(packet) and 'frame_png' not in str(packet)
    assert packet['policy']['benchmark_input'] is False
