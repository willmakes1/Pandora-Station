"""Rehearsal conclusions stay source-labelled and cannot authorize live facts."""
from copy import deepcopy
import threading
from jsonschema import Draft202012Validator
import pytest
from pandora.rehearsal_findings import retain_findings, validate_reviews
from pandora.visual_decision import VisualDecisionError
from test_rehearsal_session import start, finish
from test_rehearsal_visual_decision import setup, decide, RESPONSE

REPORT = {'scope': 'rehearsal', 'request_id': 'test-report', 'branch_id': 'test-branch',
    'origin': {'session_id': 'origin-session', 'frame_id': 'f1', 'action_count': 0,
               'premise_revision': '0'}, 'question': 'Does the panel change?',
    'expected': 'A visible change.', 'result': 'observed', 'status': 'completed',
    'completed': True, 'measurement': {'result': 'inconclusive', 'reason': 'no_measure'},
    'accepted_runs': [{'action': {'operation': 'inspect'}, 'count': 1}]}
REVIEW = {'request_id': 'test-report', 'disposition': 'needs_confirmation',
          'finding': 'The branch collected an observation. Check applicability before use.'}

def test_review_only_extension_keeps_custom_requirements_and_root_definitions():
    from pandora.rehearsal_findings import with_rehearsal_review_schema
    schema = {'type': 'object', '$defs': {'text': {'type': 'string'}},
        'properties': {'actions': {'type': 'array', 'minItems': 1},
            'notes': {'$ref': '#/$defs/text'}, 'reason': {'type': 'string'},
            'custom_gate': {'const': 'required'}},
        'required': ['actions', 'notes', 'reason', 'custom_gate'],
        'additionalProperties': False}
    validator = Draft202012Validator(with_rehearsal_review_schema(schema, ['test-report']))
    response = {'actions': [], 'notes': 'Retain observation.', 'reason': 'Review.',
        'rehearsal_review': [REVIEW], 'custom_gate': 'required'}
    assert validator.is_valid(response)
    assert not validator.is_valid({k: v for k, v in response.items() if k != 'custom_gate'})
    assert not validator.is_valid(dict(response, notes=42))

def test_retention_preserves_conditions_without_promoting_branch_evidence():
    reports = [deepcopy(REPORT)]
    rows = retain_findings([], reports, [], limit=8)
    assert rows[0]['disposition'] == 'unreviewed'
    reviewed = retain_findings(rows, [], [REVIEW], limit=8)
    assert reviewed[0]['verified'] is False and reviewed[0]['scope'] == 'rehearsal'
    assert reviewed[0]['origin'] == REPORT['origin']
    assert reviewed[0]['measurement']['reason'] == 'no_measure'
    assert reviewed[0]['finding'] == REVIEW['finding']
    assert rows[0]['disposition'] == 'unreviewed' and reports == [REPORT]
    newer = dict(REPORT, request_id='new-report')
    assert len(retain_findings(reviewed, [newer], [], limit=1)) == 1

@pytest.mark.parametrize('reviews', [[dict(REVIEW, request_id='invented')], [REVIEW, REVIEW],
    [dict(REVIEW, disposition='confirmed')], [dict(REVIEW, finding='   ')],
    [dict(REVIEW, verified=True)], [], None])
def test_review_rejects_unknown_references_or_unsupported_claims(reviews):
    with pytest.raises(ValueError):
        validate_reviews(reviews, {'reports': [REPORT]})

def test_adapter_review_only_turn_preserves_required_main_rehearsal():
    response = {'actions': [], 'notes': 'Review branch observation.',
                'reason': 'Retain conditions.', 'rehearsal_review': [REVIEW]}
    planner, client, frame, ledger = setup(response)
    planner.rehearsal_required = True
    planner.rehearsal_context = {'capacity': {'maximum': 2, 'active': 0, 'available': 2},
        'active_tasks': [], 'reports': [REPORT]}
    assert decide(planner, frame, ledger) == response
    effective = client.calls[-1][2]
    assert Draft202012Validator(effective).is_valid(response)
    assert not Draft202012Validator(effective).is_valid(dict(response, actions=RESPONSE['actions']))
    bad = deepcopy(response)
    bad['rehearsal_review'][0]['request_id'] = 'invented'
    client.response = bad
    with pytest.raises(VisualDecisionError):
        decide(planner, frame, ledger)
    assert not ledger.reference_catalog()['belief_ids']

def test_session_review_without_actions_is_retained_and_journalled():
    session, environment, planner, _ = start()
    try:
        session.step(threading.Event())
        finish(session)
        session._refresh_rehearsal()
        report, = planner.rehearsal_context['reports']
        review = dict(REVIEW, request_id=report['request_id'])
        planner.response = {'actions': [], 'notes': 'Keep this for confirmation.',
            'reason': 'Historical branch.', 'rehearsal_review': [review]}
        result = session.step(threading.Event())
        assert result['environment_unchanged'] is True and session.total_actions == 1
        assert result['decision_receipt']['rehearsal_review'] == [review]
        session._refresh_rehearsal()
        finding, = planner.rehearsal_context['findings']
        assert finding['disposition'] == 'needs_confirmation' and finding['verified'] is False
        assert finding['origin'] == report['origin']
        assert not session.evidence.lookup('beliefs')['items']
    finally:
        session.close()

@pytest.mark.parametrize('controller', [False, True])
def test_rejected_or_controller_review_cannot_mutate_or_execute(controller):
    from types import SimpleNamespace
    session, environment, planner, _ = start()
    try:
        session.step(threading.Event())
        finish(session)
        session._refresh_rehearsal()
        request_id = planner.rehearsal_context['reports'][0]['request_id']
        planner.response.pop('rehearsal')
        planner.response['rehearsal_review'] = [dict(REVIEW,
            request_id=request_id if controller else 'unseen')]
        if controller:
            planner.fast_controller_bridge = SimpleNamespace(last_route='controller')
        before = session.evidence.lookup('decisions')['total']
        with pytest.raises(VisualDecisionError):
            session.step(threading.Event())
        assert session.total_actions == 1 and not session._rehearsal_findings
        assert session.evidence.lookup('decisions')['total'] == before
    finally:
        session.close()
