"""Detached request fixtures only. No inference, profile, or live environment."""
from copy import deepcopy

import pytest

from pandora.prompt_layout import visual_json
from pandora.visual_evidence import VisualEvidenceLedger
from pandora.visual_memory_projection import compact_visual_memory
from tests.test_visual_evidence import frame


def _compact(packet):
    before = len(visual_json(packet))
    saved = compact_visual_memory(packet)
    assert saved == before - len(visual_json(packet)) > 0
    projected = deepcopy(packet)
    assert compact_visual_memory(packet) == 0
    assert packet == projected


def _resolve(packet, row):
    local = dict(row)
    target = packet
    for key in local.pop('full_record_at').split('/')[1:]:
        target = target[int(key)] if isinstance(target, list) else target[key]
    assert 'full_record_at' not in target
    return target | local


def _ledger():
    ledger = VisualEvidenceLedger()
    ledger.start(frame())
    ledger.begin_decision('Look at the edge.', belief_updates=[
        {'claim': 'There is an edge.', 'status': 'hypothesis', 'alias': 'edge', 'support': ['o1']},
        {'claim': 'Check the "upper" edge.\n角' * 16, 'scope': 'current view', 'status': 'hypothesis',
         'depends_on': ['@edge'], 'counter': ['f1']}])
    return ledger


def test_same_request_reuse_keeps_recall_notes_and_dependency_state():
    ledger = _ledger()
    before = deepcopy(ledger._rows)
    memory = ledger.working_memory('Inspect.', referenced_ids=['b1', 'b2'], review_ids=['b1'])
    page = ledger.lookup('beliefs', ids=['b2', 'b1', 'b2'])
    packet = {'working_memory': memory, 'recalled_evidence': page, 'notes': page['items'][0]['claim'],
              'prediction_review': {'needs_review': True, 'items': [{'decision_id': 'd1'}]}}
    original = deepcopy(packet)
    _compact(packet)
    for row, source in zip(packet['working_memory']['items'], memory['items'], strict=True):
        assert 'claim' not in row and _resolve(packet, row) == source
        for key in ('id', 'revision', 'revision_id', 'scope', 'applicability', 'selected_because', 'status',
                    'depends_on', 'dependency_revisions', 'dependency_review'):
            assert row[key] == source[key]
    assert dict(packet, working_memory=memory) == original
    assert ledger._rows == before


def test_repeated_applicability_uses_one_intact_revision_preserving_scope_and_anchors():
    ledger = _ledger()
    ledger.begin_decision('', belief_updates=[{'claim': 'Inspect again.', 'status': 'hypothesis'}])
    decision = ledger.begin_decision('')
    ledger.record_transition(frame(), {'id': 'inspect'}, frame(), decision_id=decision)
    ledger.begin_decision('', belief_updates=[{'claim': 'Result unclear.', 'status': 'hypothesis'}])
    memory = ledger.working_memory('Inspect.')
    packet = {'working_memory': memory}
    _compact(packet)
    rows = packet['working_memory']['items']
    full = {row['revision_id']: row['applicability'] for row in rows
            if 'same_as_revision' not in row['applicability']}
    assert len(full) == 2  # same pixels, two distinct authored observations
    for row, source in zip(rows, memory['items'], strict=True):
        scope = row['applicability']
        target = full[scope.get('same_as_revision', row['revision_id'])]
        assert all(scope[key] == target[key] for key in ('lifetime', 'current'))
        assert dict(row, applicability=target) == source


def test_old_recall_and_conflicted_dependencies_cannot_replace_current_evidence():
    ledger = _ledger()
    ledger.begin_decision('', belief_updates=[
        {'id': 'b1', 'claim': 'No such edge.', 'status': 'contradicted', 'counter': ['f1']}])
    memory = ledger.working_memory('Inspect.', referenced_ids=['b1', 'b2'])
    assert memory['review_needed_ids'] == ['b2']
    for page in (ledger.lookup('belief_revisions', ids=['b1:r1']), ledger.lookup('beliefs', ids=['b2'])):
        packet = {'working_memory': memory, 'recalled_evidence': page}
        before = deepcopy(packet)
        assert compact_visual_memory(packet) == 0
        assert packet == before


def test_unresolved_prediction_keeps_its_premise_inline_even_when_recalled():
    ledger = _ledger()
    memory = ledger.working_memory('Inspect.')
    review = {'items': [{'review_state': 'unresolved', 'unresolved_belief_ids': ['b1']}]}
    packet = {'working_memory': memory, 'prediction_review': deepcopy(review),
              'recalled_evidence': ledger.lookup('beliefs')}
    _compact(packet)
    rows = {row['id']: row for row in packet['working_memory']['items']}
    assert rows['b1'] == next(row for row in memory['items'] if row['id'] == 'b1')
    assert 'full_record_at' in rows['b2']
    assert packet['prediction_review'] == review


@pytest.mark.parametrize('change', [
    {'claim': 'Edited.'}, {'verified': 0}, {'revision': 2}, {'scope': 'another view'},
    {'dependency_review': {'needed': True, 'reasons': []}}, {'counter': ['o1']}])
def test_id_alone_never_matches_a_different_record(change):
    ledger = _ledger()
    memory = ledger.working_memory('Inspect.', referenced_ids=['b1'], limit=1)
    page = ledger.lookup('beliefs', ids=['b1'])
    page['items'][0].update(change)
    packet = {'working_memory': memory, 'recalled_evidence': page}
    before = deepcopy(packet)
    assert compact_visual_memory(packet) == 0
    assert packet == before


@pytest.mark.parametrize('kind', ['frames', 'actions'])
def test_only_profitable_matching_summary_records_reference_visible_recall(kind):
    ledger = _ledger()
    decision = ledger.begin_decision('')
    for action in ({'id': 'tap'}, {'id': 'trace', 'points': list(range(60))}):
        ledger.record_transition(frame(), action, frame(), decision_id=decision)
    page, summary = ledger.lookup(kind), ledger.summary()
    packet = {'recalled_evidence': page, 'evidence_summary': summary}
    original = deepcopy(packet)
    _compact(packet)
    projected = packet['evidence_summary']
    if kind == 'frames':
        assert _resolve(packet, projected['current_frame']) == summary['current_frame']
    else:
        assert projected['action_usage'][0] == summary['action_usage'][0]
        assert _resolve(packet, projected['action_usage'][1]) == summary['action_usage'][1]
    assert dict(packet, evidence_summary=summary) == original
