"""Rejected independent bookkeeping is archived inertly before valid actions."""
from copy import deepcopy
from types import SimpleNamespace
import threading

import pytest

from pandora.visual_decision import VisualDecisionError
from pandora.visual_evidence import VisualEvidenceLedger
from pandora.visual_interaction import VisualSession
from tests.test_visual_evidence import frame
from tests.test_visual_interaction import Environment


def draft():
    return {
        'status': 'uncommitted', 'fields': ['belief_updates', 'outcome_review', 'notes'],
        'proposed': {
            'notes': 'Proposed, unaccepted notes.',
            'belief_updates': [{'claim': 'An unaccepted claim.', 'depends_on': ['b999']}],
            'outcome_review': {'alternative': ['invalid text type']},
        },
        'diagnostic': {'category': 'evidence_reference', 'path': ['belief_updates', 0, 'depends_on']},
        'source_sha256': 'a' * 64,
    }


def ledger():
    value = VisualEvidenceLedger()
    value.start(frame())
    return value


def test_deferred_draft_stored_exactly_without_accepting_notes_claims_or_review():
    value, receipt = ledger(), draft()
    expected = deepcopy(receipt)
    decision_id = value.begin_decision('Previous accepted notes.', planned_actions=1, deferred_memory=receipt)
    saved = value.lookup('decisions', ids=[decision_id])['items'][0]
    assert saved['deferred_memory'] == expected
    assert saved['notes'] == 'Previous accepted notes.'
    assert 'belief_updates' not in saved and 'outcome_review' not in saved
    assert value._rows['beliefs'] == value._rows['belief_revisions'] == {}
    assert value._search_terms['decisions'][decision_id] == value._terms('Previous accepted notes.')
    receipt['proposed']['notes'] = 'Changed outside the ledger.'
    assert value.lookup('decisions', ids=[decision_id])['items'][0]['deferred_memory'] == expected


@pytest.mark.parametrize('change', [
    lambda d: d.update(status='committed'),
    lambda d: d.update(actions=[{'id': 'ACTION1'}]),
    lambda d: d['proposed'].update(actions=[{'id': 'ACTION1'}]),
    lambda d: d['proposed'].update(extra='not a bookkeeping field'),
    lambda d: d.update(source_sha256='not a digest'),
    lambda d: d.update(fields=['notes']),
    lambda d: d.update(fields=d['fields'] + ['notes']),
    lambda d: d['proposed'].update(notes=None),
    lambda d: d['diagnostic'].update(value=float('nan')),
    lambda d: d['diagnostic'].update(value=float('inf')),
    lambda d: d['diagnostic'].update(value=('not', 'json')),
    lambda d: d['diagnostic'].update(value={1: 'not a string key'}),
    lambda d: d['diagnostic'].update(value=d),
])
def test_invalid_draft_rejects_before_any_ledger_mutation(change):
    value, receipt = ledger(), draft()
    before = deepcopy(value.__dict__)
    change(receipt)
    with pytest.raises(ValueError):
        value.begin_decision('New notes.', planned_actions=1, deferred_memory=receipt)
    assert value.__dict__ == before


@pytest.mark.parametrize('extra', [
    {'planned_actions': 0}, {'planned_actions': True},
    {'belief_updates': [{'claim': 'A valid claim.', 'status': 'hypothesis'}]},
    {'outcome_review': {}},
])
def test_no_memory_only_or_mixed_commit_with_deferred_draft(extra):
    value = ledger()
    before = deepcopy(value.__dict__)
    with pytest.raises(ValueError):
        value.begin_decision('New notes.', deferred_memory=draft(), **{'planned_actions': 1, **extra})
    assert value.__dict__ == before


class DeferredPlanner:
    model_id = 'fixture'
    supports_evidence_recall = True
    limits = SimpleNamespace(recent_actions=8)

    def __init__(self):
        self.last_receipt = {'deferred_memory': draft()}
        self.decision = {'actions': [{'id': 'ACTION1'}], 'notes': 'Previous accepted notes.',
                         'reason': 'Use the selected action.', 'memory_commit': 'independent'}

    def decide(self, observation, **kwargs):
        return deepcopy(self.decision)


def session():
    environment, planner = Environment(), DeferredPlanner()
    value = VisualSession(environment, planner)
    value.start()
    value.notes = 'Previous accepted notes.'
    return value, environment, planner


def test_session_commits_draft_before_action_and_exposes_journal_receipt():
    value, environment, planner = session()
    expected = deepcopy(planner.last_receipt['deferred_memory'])
    original_step = environment.step

    def checked_step(action, request_id):
        saved = value.evidence.lookup('decisions', ids=['d1'])['items'][0]
        assert saved['deferred_memory'] == expected
        assert value.last_evidence_commit['deferred_memory'] == expected
        return original_step(action, request_id)

    environment.step = checked_step
    result = value.step(threading.Event())
    assert len(environment.actions) == 1 and value.notes == 'Previous accepted notes.'
    assert result['deferred_memory'] == result['decision_receipt']['deferred_memory'] == expected
    assert not value.evidence._rows['beliefs'] and not value.evidence._rows['belief_revisions']


@pytest.mark.parametrize('change', [
    lambda p: p.decision.pop('memory_commit'),
    lambda p: p.decision.update(memory_commit='atomic'),
    lambda p: p.decision.update(memory_commit='unknown'),
    lambda p: p.decision.update(actions=[], next_reasoning='deep'),
    lambda p: p.decision.update(belief_updates=[]),
    lambda p: p.decision.update(outcome_review=None),
    lambda p: p.last_receipt['deferred_memory'].update(actions=[]),
])
def test_invalid_session_draft_cannot_change_notes_memory_or_world(change):
    value, environment, planner = session()
    before = deepcopy(value.evidence.__dict__)
    change(planner)
    with pytest.raises(VisualDecisionError):
        value.step(threading.Event())
    assert environment.actions == [] and value.notes == 'Previous accepted notes.'
    assert value.evidence.__dict__ == before and value.last_evidence_commit is None


def test_cancellation_retains_no_deferred_commit_or_actions():
    value, environment, planner = session()
    before = deepcopy(value.evidence.__dict__)
    cancel = threading.Event()
    def decide(*args, **kwargs):
        cancel.set()
        return deepcopy(planner.decision)
    planner.decide = decide
    assert value.step(cancel) is None
    assert value.evidence.__dict__ == before and environment.actions == []


def test_normal_session_without_draft_keeps_existing_atomic_behavior():
    value, environment, planner = session()
    planner.last_receipt = {}
    planner.decision.pop('memory_commit')
    planner.decision['notes'] = 'New accepted notes.'
    result = value.step(threading.Event())
    assert value.notes == 'New accepted notes.' and len(environment.actions) == 1
    assert 'deferred_memory' not in result and 'deferred_memory' not in value.last_evidence_commit
