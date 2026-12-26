"""Decision relevance over synthetic public records from one visual session."""
from copy import deepcopy

from pandora.visual_memory_projection import _encoded, compact_visual_memory
from test_visual_predictions_ledger import claim, execute, setup


def advance(ledger, observation):
    decision = ledger.begin_decision('')
    ledger.record_transition(observation, {'id': 'TAP'}, observation, decision_id=decision)


def test_citation_enrichment_does_not_trigger_false_dependency_conflicts():
    ledger, observation = setup()
    base = claim('Panel attached.', status='supported', support=['f1'])
    ledger.begin_decision('', belief_updates=[dict(base, alias='base'),
        claim('Inspect the panel.', kind='plan', depends_on=['@base'])])
    ledger.begin_decision('', belief_updates=[dict(base, id='b1', support=['f1', 'o1'])])
    working, _, scope = ledger.decision_memory('Inspect.')
    assert not scope['conflict'] and not working['review_needed_ids']
    assert ledger._rows['beliefs']['b2']['dependency_revisions'] == {'b1': 1}
    # Removing evidence and re-adding it cannot erase the intervening change.
    ledger.begin_decision('', belief_updates=[dict(base, id='b1', support=[])])
    ledger.begin_decision('', belief_updates=[dict(base, id='b1', support=['f1', 'o1'])])
    _, _, scope = ledger.decision_memory('Inspect.')
    assert 'revised_dependency' in scope['review_causes'] and scope['origin_ids'] == ['b2']
    assert not scope.get('inherited_only')


def test_note_overlap_surfaces_review_without_creating_a_live_dependency():
    ledger, observation = setup()
    ledger.begin_decision('', belief_updates=[
        claim('Color now.', kind='observation', alias='old'),
        claim('Amber seam.', depends_on=['@old'])])
    advance(ledger, observation)
    memory, _, scope = ledger.decision_memory('Inspect labels.', 'Previously saw amber.')
    assert 'b2' in memory['review_needed_ids'] and not scope['conflict']
    _, _, scope = ledger.decision_memory('Inspect labels.', 'Check b2.')
    assert scope['conflict'] and 'expired_dependency' in scope['review_causes']


def test_generic_instruction_overlap_keeps_advisory_until_actually_referenced():
    ledger, observation = setup()
    key = execute(ledger, observation, updates=[claim('The goal is an amber seam.', alias='join')],
                  prediction={'expected': 'Visible join.', 'depends_on': ['@join']})
    ledger.begin_decision('', outcome_review={'decision_id': key, 'outcome': 'mismatched',
                                               'observed': 'No visible join.'})
    goal = 'Your goal is to inspect the label.'
    # An immediate mismatch always blocks, even without a topical match.
    assert ledger.decision_memory(goal)[2]['conflict']
    advance(ledger, observation)
    memory, review, scope = ledger.decision_memory(goal)
    assert memory['review_needed_ids'] == ['b1']
    assert memory['items'][0]['dependency_review']['needed']
    assert not scope['conflict'] and scope['background'] == 1
    assert review['items'][0]['background'] and review['items'][0]['decision_id'] == key
    assert ledger.decision_memory('Inspect the seam.')[2]['conflict']
    assert ledger.decision_memory(goal, 'Check b1.')[2]['conflict']
    assert ledger.decision_memory(goal, referenced_ids=['b1'])[2]['conflict']
    execute(ledger, observation, prediction={'expected': 'Read label.', 'depends_on': ['b1']})
    assert ledger.decision_memory(goal)[2]['conflict']
    advance(ledger, observation)
    ledger.begin_decision('', belief_updates=[claim('Read label.', kind='plan', depends_on=['b1'])])
    assert ledger.decision_memory(goal)[2]['conflict']


def test_superseded_prediction_does_not_poison_newly_bound_citation_enrichment():
    ledger, observation = setup()
    first = execute(ledger, observation, updates=[claim('First idea.', alias='idea')],
                    prediction={'expected': 'Visible.', 'depends_on': ['@idea']})
    premise = claim('Revised idea.', id='b1', status='supported', support=['o2'])
    ledger.begin_decision('', outcome_review={'decision_id': first, 'outcome': 'mismatched',
        'observed': 'No change.'}, belief_updates=[premise,
            claim('Inspect label.', kind='plan', depends_on=['b1'])])
    ledger.begin_decision('', belief_updates=[dict(premise, support=['o2', 'f1'])])
    assert not ledger.decision_memory('Inspect label.')[2]['conflict']
    assert ledger.lookup('decisions', ids=[first])['items'][0]['prediction']['dependency_revisions'] == {'b1': 1}
    # A later conflict on an intervening revision stays active across a citation update.
    later = execute(ledger, observation, prediction={'expected': 'Visible.', 'depends_on': ['b1']})
    ledger.begin_decision('', outcome_review={'decision_id': later, 'outcome': 'uncertain',
        'observed': 'Unclear.'}, belief_updates=[dict(premise, support=['o2', 'f1', 'o3'])])
    ledger.begin_decision('', outcome_review={'decision_id': first, 'outcome': 'uncertain',
                                              'observed': 'Earlier result still unclear.'})
    assert ledger.dependency_review('b2')['needed']
    assert 'revised_dependency' in ledger.decision_memory('Inspect label.')[2]['review_causes']


def test_compact_supported_index_is_relevant_cited_current_and_recallable():
    ledger, observation = setup()
    for index in range(32):
        ledger.begin_decision('', belief_updates=[claim(f'Seam measurement {index}.',
            status='supported', support=['o1'], lifetime='session')])
    ledger.begin_decision('', belief_updates=[claim('Seam measurement 0.', id='b1',
        status='supported', counter=['o1'])])
    working = ledger.working_memory('Check seam.')
    index = working['supported_context']
    assert not index['verified'] and len(index['items']) == 12
    assert len(working['items']) == 16
    assert 'supported_context' not in ledger.working_memory('Check seam.', conclusion_limit=0)
    detailed = {r['id'] for r in working['items']}
    assert not {r['id'] for r in index['items']} & (detailed | {'b1'})
    exact = ledger.lookup(**index['read_full'])['items']
    assert [r['claim'] for r in exact] == [r['claim'] for r in index['items']]
    ledger.start(observation)
    assert 'supported_context' not in ledger.working_memory('Check seam.')


def backlog():
    ledger, observation = setup()
    ledger.begin_decision('', belief_updates=[claim(text) for text in
        ('Amber seam is aligned.', 'Separate caption.', 'Separate cursor.', 'Separate icon.')])
    ids = []
    for i in range(1, 5):
        target = execute(ledger, observation,
                         prediction={'expected': 'A change.', 'depends_on': [f'b{i}']})
        ledger.begin_decision('', outcome_review={'decision_id': target, 'outcome': 'mismatched',
                                                   'observed': 'No visible change.'})
        ids.append(target)
    advance(ledger, observation)
    return ledger, ids


def test_backlog_and_omission_do_not_gate_unrelated_work_or_erase_archive():
    ledger, ids = backlog()
    before = deepcopy(ledger._rows)
    assert ledger.prediction_context()['omitted'] == 2
    memory, review, scope = ledger.decision_memory('Inspect labels.')
    assert memory['review_needed_ids']  # alerts on filler rows are still marked
    assert not scope['conflict'] and not scope['pending'] and scope['background'] == 4
    assert not review['needs_review'] and review['items'][0]['background']
    assert ledger.lookup(**review['items'][0]['recall'])['items'][0]['id'] == ids[-1]
    assert ledger._rows == before


def test_goal_notes_and_explicit_recall_find_older_conflict_before_page_limit():
    ledger, ids = backlog()
    for goal, notes, refs in [('Inspect amber seam.', '', ()), ('Inspect labels.', 'Check b1.', ()),
                              ('Inspect labels.', '', ('b1',))]:
        _, review, scope = ledger.decision_memory(goal, notes, referenced_ids=refs)
        assert scope['conflict'] and scope['background'] == 3
        assert review['needs_review'] and review['items'][0]['decision_id'] == ids[0]
    ledger.begin_decision('', belief_updates=[claim('Revised seam.', id='b1')])
    _, review, scope = ledger.decision_memory('Inspect seam.', 'Check b1.')
    assert not scope['conflict'] and not review['needs_review']


def test_active_dependency_and_failed_prediction_remain_visible_through_revisions():
    ledger, ids = backlog()
    ledger.begin_decision('', belief_updates=[claim('Two parts.', depends_on=['b1'], alias='parts'),
        claim('Review labels.', kind='plan', depends_on=['@parts'])])
    memory, review, scope = ledger.decision_memory('Inspect labels.')
    assert scope['conflict'] and review['items'][0]['decision_id'] == ids[0]
    assert set(memory['review_needed_ids']) >= {'b1', 'b5', 'b6'}
    ledger.begin_decision('', belief_updates=[claim('Revised seam.', id='b1')])
    memory, review, scope = ledger.decision_memory('Inspect labels.')
    assert scope['conflict'] and not review['needs_review']
    assert 'b5' in memory['review_needed_ids']


def test_pending_prediction_is_distinct_from_directly_observed_mismatch():
    for expected_change in (False, True):
        ledger, observation = setup()
        execute(ledger, observation, prediction={'expected': 'Check.', 'pixels_changed': expected_change})
        _, review, scope = ledger.decision_memory('Inspect labels.')
        assert review['needs_review'] and scope['pending']
        assert scope['conflict'] is expected_change


def test_repeated_conflict_cards_keep_exact_recall_and_reshow_changes():
    from pandora.visual_memory_projection import compact_repeated_reviews
    ledger, ids = backlog()
    memory, review, scope = ledger.decision_memory('Inspect amber seam.')
    packet = {'prediction_review': deepcopy(review)}
    before = deepcopy(ledger._rows)
    assert scope['conflict']
    assert compact_repeated_reviews(packet, {}, 'o12') == (0, 0)
    n, saved = compact_repeated_reviews(packet, review, 'o12')
    assert n == 1 and saved == len(_encoded(review)) - len(_encoded(packet['prediction_review'])) > 0
    reminder = packet['prediction_review']['items'][0]
    assert reminder['repeat'] and reminder['unresolved_belief_ids'] == ['b1']
    assert reminder['dependency_revision_ids'] == {'b1':'b1:r1'}
    assert ledger.lookup(**reminder['recall'])['items'][0]['id'] == ids[0]
    assert ledger._rows == before and ledger.dependency_review('b1')['needed']
    assert 'expected' in review['items'][0] and 'expected' not in reminder
    full = {'prediction_review': deepcopy(review)}
    assert compact_repeated_reviews(full, review, reminder['after_observation_id']) == (0, 0)
    full['prediction_review']['items'][0]['outcome_review']['authored_in_decision'] = 'd80'
    assert compact_repeated_reviews(full, review, 'o12') == (0, 0)
    assert 'expected' in full['prediction_review']['items'][0]


def test_only_repeated_historical_conflicts_are_shortened_in_compact_sessions():
    from threading import Event
    from test_visual_evidence_integration import setup_session, output, request_data
    session, client, _ = setup_session()
    session.planner.workflow = 'compact'
    client.output = output(belief_updates=[claim('Panel changes.', kind='plan', alias='mark')],
                           prediction={'expected':'Panel changes.', 'depends_on':['@mark']})
    session.step(Event())
    client.output = output(outcome_review={'decision_id':'d1', 'outcome':'uncertain',
                                           'observed':'No definitive result.'})
    session.step(Event())
    client.output = output()
    session.step(Event())
    assert 'expected' in request_data(client)['prediction_review']['items'][0]
    result = session.step(Event())['decision_receipt']
    assert request_data(client)['prediction_review']['items'][0]['repeat']
    assert result['memory_retrieval']['repeat_review_cards'] == 1
    assert result['decision_support']['active_conflict']
    assert 'expected' in result['prediction_review']['items'][0]
    client.output = output([], recall={'kind':'decisions', 'ids':['d1']})
    session.step(Event())
    client.output = output()
    session.step(Event())
    assert 'expected' in request_data(client)['prediction_review']['items'][0]


def test_layered_cards_reduce_packet_keep_receipts_and_recall_pinned_revisions():
    ledger, observation = setup()
    ledger.begin_decision('', belief_updates=[claim('Aligned.', alias='seam', support=['o1']),
        claim('Inspect seam.', kind='plan', depends_on=['@seam']),
        claim('Other idea.'), claim('Explicit idea.')])
    memory, review, _ = ledger.decision_memory('Inspect seam.', 'Check b4.')
    packet = {'working_memory': memory, 'prediction_review': review}
    before = deepcopy(packet)
    saved = compact_visual_memory(packet, hierarchical=True)
    assert saved == len(_encoded(before)) - len(_encoded(packet)) > 0
    assert memory == before['working_memory']
    result = packet['working_memory']
    assert result['layers']['premises'] == ['b1'] and result['layers']['background'] == ['b3']
    cards = {r['id']: r for r in result['items']}
    assert cards['b1']['support'] == ['o1'] and cards['b1']['claim'] == 'Aligned.'
    assert cards['b2']['depends_on'] == ['b1'] and cards['b4']['selected_because'] == 'explicit_reference'
    ledger.begin_decision('', belief_updates=[claim('New idea.', id='b3')])
    pinned = ledger.lookup(**result['layers']['read_full'])['items']
    assert {r['revision_id'] for r in pinned} == {'b1:r1', 'b3:r1'}
    assert next(r['claim'] for r in pinned if r['id'] == 'b3') == 'Other idea.'
