"""Continuity is source-linked model prose, never host-written task knowledge."""
from copy import deepcopy
import json

from pandora.working_record import model_note_continuity
from pandora.visual_evidence import VisualEvidenceLedger
from pandora.visual_decision import CachedVisualDecisionAdapter
from tests.test_visual_decision import Client, ACTION_SCHEMA, frame, _evidence_data


def record(key, notes, scope='s1', **extra):
    return dict(id=key, notes=notes, scope_id=scope, source='model', notes_timing='pre_execution',
                observation_id='o1', read_full={'kind': 'decisions', 'ids': [key], 'limit': 1}, **extra)


def test_history_is_scoped_verbatim_deduplicated_and_detached():
    rows = [record('d7', 'Current intention.'), record('d6', 'An unresolved question?'),
            record('d5', 'An unresolved question?'), record('d4', 'A tentative finding, not yet checked.'),
            record('d3', 'Unrelated task.', 'old'), record('d2', 'Do not promote a draft.', deferred_memory=True)]
    original = deepcopy(rows)
    result = model_note_continuity(rows, current_notes='Current intention.', scope_id='s1', max_chars=4000)
    assert [row['id'] for row in result['items']] == ['d6', 'd4']
    assert result['verified'] is False and result['status'] == 'historical_notes'
    assert result['items'][1]['notes'] == rows[3]['notes']
    result['items'][0]['read_full']['ids'].clear()
    assert rows == original


def test_budget_keeps_whole_notes_and_clear_does_not_resurrect_history():
    rows = [record('d3', 'Long qualification: ' * 100), record('d2', 'Short uncertainty.')]
    result = model_note_continuity(rows, current_notes='Now.', scope_id='s1', max_chars=20)
    assert [row['id'] for row in result['items']] == ['d2']
    assert model_note_continuity(rows, current_notes='', scope_id='s1', max_chars=1000) is None
    assert model_note_continuity(rows, current_notes='Now.', scope_id='s1', max_chars=0) is None
    assert model_note_continuity(rows, current_notes='Now.', scope_id='s1', max_chars=20,
                                 visible_notes=['Short uncertainty.']) is None


def setup():
    ledger = VisualEvidenceLedger()
    ledger.start(frame())
    ledger.begin_decision('Earlier tentative finding.')
    ledger.begin_decision('An unresolved question?')
    ledger.begin_decision('Current intention.')
    return ledger


def test_visual_decision_reuses_committed_notes_without_inference_or_mutation():
    ledger = setup()
    before = deepcopy(ledger._rows)
    client = Client()
    adapter = CachedVisualDecisionAdapter(client, 'test-model', workflow='compact')
    adapter.decide(frame(), action_schema=ACTION_SCHEMA, goal='Inspect the surface.',
                   notes='Current intention.', evidence_ledger=ledger)
    data, _ = _evidence_data(client)
    assert data['notes'] == 'Current intention.'
    assert [row['id'] for row in data['note_continuity']['items']] == ['d2', 'd1']
    assert ledger._rows == before and len(client.calls) == 1
    for row in data['note_continuity']['items']:
        assert ledger.lookup(**row['read_full'])['items'][0]['notes'] == row['notes']
    assert data['working_memory']['items'] == []  # Host did not create beliefs.


def test_new_start_and_recalled_notes_do_not_reintroduce_or_duplicate_prose():
    ledger = setup()
    client = Client()
    CachedVisualDecisionAdapter(client, 'test-model').decide(frame(), action_schema=ACTION_SCHEMA,
        goal='Inspect.', notes='Current intention.', evidence_ledger=ledger,
        recalled_evidence={'kind': 'decisions', 'ids': ['d2'], 'limit': 1})
    data, _ = _evidence_data(client)
    assert [row['id'] for row in data['note_continuity']['items']] == ['d1']
    ledger.start(frame())
    assert ledger.recent_note_records() == []
    client = Client()
    CachedVisualDecisionAdapter(client, 'test-model').decide(frame(), action_schema=ACTION_SCHEMA,
        goal='Inspect.', notes='New task.', evidence_ledger=ledger)
    assert 'note_continuity' not in _evidence_data(client)[0]


def test_history_yields_to_context_before_current_notes_or_beliefs(monkeypatch):
    from pandora import conversation
    ledger = setup()
    ledger.begin_decision('Current intention.', belief_updates=[
        {'claim': 'Tentative supported observation.', 'status': 'hypothesis'}])
    seen = []
    def bounded(messages, **kwargs):
        packet = json.JSONDecoder().raw_decode(messages[1]['content'][0]['text'])[0]
        seen.append(deepcopy(packet))
        if packet.get('note_continuity'):
            raise conversation.LocalServiceError('Context full.', failure_kind='context')
        return messages
    monkeypatch.setattr(conversation, 'bounded_messages', bounded)
    client = Client()
    CachedVisualDecisionAdapter(client, 'test-model').decide(frame(), action_schema=ACTION_SCHEMA,
        goal='Inspect.', notes='Current intention.', evidence_ledger=ledger)
    assert len(seen) == 2 and len(client.calls) == 1
    assert seen[-1]['notes'] == 'Current intention.'
    assert seen[-1]['working_memory']['items'] == seen[0]['working_memory']['items']
    assert 'note_continuity' not in seen[-1]
