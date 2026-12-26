"""Model-authored focus survives noisy notes without adding game knowledge."""
from copy import deepcopy

from pandora.visual_evidence import VisualEvidenceLedger
from tests.test_visual_evidence import frame


def claim(text, **fields):
    return {'claim': text, 'status': 'hypothesis', **fields}


def ledger_with_noise():
    ledger = VisualEvidenceLedger()
    ledger.start(frame())
    for index in range(12):
        ledger.begin_decision('', belief_updates=[claim(f'Prior brass surface polish detail {index}')])
    return ledger


def test_current_focus_and_premises_survive_old_notes_with_different_words():
    ledger = ledger_with_noise()
    ledger.begin_decision('', belief_updates=[
        claim('Finish the enclosure.', kind='objective'),
        claim('The inner tab is detached.', kind='observation', support=['o1'], alias='tab'),
        claim('Inspect the inner tab.', kind='plan', depends_on=['@tab']),
        claim('Does the tab contact its neighbor?', kind='question', depends_on=['@tab'])])
    before = deepcopy(ledger._rows)
    memory = ledger.working_memory('Complete the task.', 'Prior brass surface polish detail ' * 30)
    assert {'b13', 'b14', 'b15', 'b16'} <= set(memory['focus_ids'])
    assert len(memory['items']) == 16
    narrow = ledger.working_memory('Complete the task.', 'Prior brass surface polish detail ' * 30,
                                   limit=8, conclusion_limit=3)
    assert len(narrow['items']) == 8 and narrow['focus_ids'] == memory['focus_ids']
    assert all(row['verified'] is False for row in memory['items'])
    assert ledger._rows == before
    assert ledger.lookup('beliefs', limit=100)['total'] == 16


def test_revising_an_older_plan_makes_it_the_current_focus_with_its_premise():
    ledger = ledger_with_noise()
    ledger.begin_decision('', belief_updates=[claim('Use the first approach.', kind='plan')])
    ledger.begin_decision('', belief_updates=[claim('Use a different approach.', kind='plan')])
    ledger.begin_decision('', belief_updates=[claim('A measurement is uncertain.')])
    ledger.begin_decision('', belief_updates=[claim('Recheck the measurement.', id='b13', depends_on=['b15'])])
    memory = ledger.working_memory('Continue.', 'Prior brass surface polish detail')
    ids = {row['id'] for row in memory['items']}
    assert 'b13' in memory['focus_ids'] and 'b14' not in memory['focus_ids']
    assert 'b15' in ids
    assert next(row for row in memory['items'] if row['id'] == 'b13')['revision'] == 2
    assert ledger.lookup('belief_revisions', ids=['b13:r1'])['items'][0]['claim'] == 'Use the first approach.'


def test_focus_does_not_revive_expired_scopes_or_hide_changed_premises():
    ledger = VisualEvidenceLedger()
    ledger.start(frame())
    ledger.begin_decision('', belief_updates=[
        claim('Present shape is convex.', kind='observation', alias='shape'),
        claim('Inspect the contour.', kind='plan', depends_on=['@shape'])])
    decision = ledger.begin_decision('')
    ledger.record_transition(frame(), {'id': 'TAP'}, frame(), decision_id=decision)
    memory = ledger.working_memory('Continue.')
    assert memory['focus_ids'] == ['b2']
    premise = next(row for row in memory['items'] if row['id'] == 'b1')
    assert not premise['applicability']['current']
    assert 'b2' in memory['review_needed_ids']
    ledger.start(frame())
    assert ledger.working_memory('Continue.')['focus_ids'] == []
    assert ledger.working_memory('Continue.')['items'] == []


def test_explicit_inactive_reference_retains_priority_and_status():
    ledger = VisualEvidenceLedger()
    ledger.start(frame())
    ledger.begin_decision('', belief_updates=[claim('Discarded assumption.', status='contradicted'),
                                             claim('Inspect the surface.', kind='plan')])
    memory = ledger.working_memory('Inspect.', referenced_ids=['b1'], limit=1)
    assert [row['id'] for row in memory['items']] == ['b1']
    assert memory['items'][0]['status'] == 'contradicted'
    assert memory['focus_ids'] == []


def test_goal_match_is_not_outvoted_by_many_old_note_keywords():
    ledger = VisualEvidenceLedger()
    ledger.start(frame())
    ledger.begin_decision('', belief_updates=[claim('Seal appears uneven.')])
    for index in range(12):
        ledger.begin_decision('', belief_updates=[claim(f'Brass polish shine surface gloss reflection texture {index}')])
    memory = ledger.working_memory('Inspect seal.', 'Brass polish shine surface gloss reflection texture', limit=1)
    assert [row['id'] for row in memory['items']] == ['b1']


def test_zero_working_set_keeps_archive_intact():
    ledger = VisualEvidenceLedger()
    ledger.start(frame())
    ledger.begin_decision('', belief_updates=[claim('Inspect the surface.', kind='plan')])
    memory = ledger.working_memory('Inspect.', limit=0)
    assert memory['items'] == [] and memory['focus_ids'] == []
    assert memory['total'] == memory['omitted'] == 1


def test_just_expired_finding_keeps_reference_without_reviving_the_claim():
    ledger = VisualEvidenceLedger()
    pixels = frame()
    ledger.start(pixels)
    decision = ledger.begin_decision('', belief_updates=[claim(
        'The edge may be detached.', kind='observation', scope='session', support=['o1'])])
    assert ledger.recent_expired_findings(decision) is None
    ledger.record_transition(pixels, {'id': 'INSPECT'}, pixels, decision_id=decision)
    before = deepcopy(ledger._rows)
    reminder = ledger.recent_expired_findings(decision, max_chars=4000)
    card = reminder['items'][0]
    assert reminder['verified'] is False
    assert card['claim'] == 'The edge may be detached.'
    assert card['status'] == 'hypothesis'
    assert card['scope'] == 'session'
    assert card['applicability'] == {'lifetime': 'observation', 'current': False}
    assert ledger.lookup(**card['read_full'])['items'][0]['revision_id'] == 'b1:r1'
    assert ledger.working_memory('Inspect the edge.')['items'] == []
    card['claim'] = 'Changed detached view.'
    assert ledger._rows == before


def test_expiry_reminder_only_follows_latest_committed_decision_in_same_start():
    ledger = VisualEvidenceLedger()
    pixels = frame()
    ledger.start(pixels)
    first = ledger.begin_decision('', belief_updates=[claim('Visible mark.', kind='observation')])
    ledger.record_transition(pixels, {'id': 'INSPECT'}, pixels, decision_id=first)
    assert ledger.recent_expired_findings(first)
    second = ledger.begin_decision('Continue.')
    assert ledger.recent_expired_findings(first) is None
    assert ledger.recent_expired_findings(second) is None
    ledger.start(pixels)
    assert ledger.recent_expired_findings(first) is None


def test_expiry_reminder_does_not_duplicate_selected_or_retain_rejected_findings():
    ledger = VisualEvidenceLedger()
    pixels = frame()
    ledger.start(pixels)
    decision = ledger.begin_decision('', belief_updates=[
        claim('Current visible claim.', kind='observation'),
        claim('Discarded claim.', kind='observation', status='retired'),
        claim('Disproved claim.', kind='observation', status='contradicted'),
        claim('Explicit session finding.', kind='observation', lifetime='session')])
    ledger.record_transition(pixels, {'id': 'INSPECT'}, pixels, decision_id=decision)
    assert [x['id'] for x in ledger.recent_expired_findings(decision)['items']] == ['b1']
    assert ledger.recent_expired_findings(decision, selected_ids=['b1']) is None
    revised = ledger.begin_decision('', belief_updates=[claim(
        'The earlier claim was mistaken.', id='b1', status='retired')])
    ledger.record_transition(pixels, {'id': 'INSPECT'}, pixels, decision_id=revised)
    assert ledger.recent_expired_findings(decision) is None
    assert ledger.recent_expired_findings(revised) is None


def test_expiry_reminder_uses_caller_budget_without_partial_claims():
    ledger = VisualEvidenceLedger()
    pixels = frame()
    ledger.start(pixels)
    decision = ledger.begin_decision('', belief_updates=[
        claim('Long qualified finding. ' * 100, kind='observation'),
        claim('A small mark might be present.', kind='observation'),
        claim('Another uncertain mark.', kind='observation')])
    ledger.record_transition(pixels, {'id': 'INSPECT'}, pixels, decision_id=decision)
    assert ledger.recent_expired_findings(decision, max_chars=0) is None
    assert ledger.recent_expired_findings(decision, limit=0) is None
    reminder = ledger.recent_expired_findings(decision, max_chars=1000)
    assert [x['id'] for x in reminder['items']] == ['b2', 'b3']
    assert reminder['items'][0]['claim'] == 'A small mark might be present.'
    assert [x['id'] for x in ledger.recent_expired_findings(decision, max_chars=None)['items']] == ['b1', 'b2']
