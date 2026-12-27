"""General memory/continuation checks using fake clients, never game solutions."""
import base64
from copy import deepcopy
import io
import json
import threading

from PIL import Image
import pytest

from pandora.visual_decision import CachedVisualDecisionAdapter, VisualDecisionError
from pandora.visual_evidence import VisualEvidenceLedger
from pandora.visual_interaction import VisualSession
from test_visual_decision import Client, frame
from test_visual_evidence_integration import output, request_data, setup_session
from test_visual_interaction import Environment


def claim(text, **fields):
    return {'claim': text, 'status': 'hypothesis', **fields}


def test_old_relevant_objective_and_premise_survive_recent_noise():
    ledger = VisualEvidenceLedger()
    ledger.start(frame())
    ledger.begin_decision('', belief_updates=[claim('Inspect the mesh seam.', kind='objective')])
    ledger.begin_decision('', belief_updates=[claim('The seam appears separated.', kind='observation', support=['o1'])])
    ledger.begin_decision('', belief_updates=[claim('Inspect the seam boundary.', kind='plan', depends_on=['b2'])])
    for i in range(20):
        ledger.begin_decision('', belief_updates=[claim(f'Unrelated material note {i}')])
    working = ledger.working_memory('Inspect mesh seam', '')
    assert {'b1', 'b2', 'b3'} <= {r['id'] for r in working['items']}
    assert len(working['items']) == 16 and working['omitted'] == 7
    assert all(r['verified'] is False for r in working['items'])
    assert len(ledger.lookup('beliefs', limit=100)['items']) == 23


def test_changed_premise_marks_transitive_plans_without_rewriting_claims():
    ledger = VisualEvidenceLedger()
    ledger.start(frame())
    ledger.begin_decision('', belief_updates=[claim('Boundary is closed.', status='supported')])
    ledger.begin_decision('', belief_updates=[claim('Proceed with extrusion.', kind='plan', depends_on=['b1'])])
    ledger.begin_decision('', belief_updates=[claim('Export after extrusion.', kind='plan', depends_on=['b2'])])
    old = deepcopy(ledger._rows['belief_revisions']['b2:r1'])
    ledger.begin_decision('', belief_updates=[claim('Boundary has a gap.', id='b1', status='contradicted')])
    assert ledger.dependency_review('b2')['needed']
    assert ledger.dependency_review('b3')['needed']
    assert ledger._rows['belief_revisions']['b2:r1'] == old
    assert ledger._rows['beliefs']['b2']['status'] == 'hypothesis'
    before = ledger.summary()
    with pytest.raises(ValueError, match='cycle'):
        ledger.begin_decision('', belief_updates=[claim('Invalid cyclic dependency.', id='b1', depends_on=['b3'])])
    assert ledger.summary() == before
    ledger.begin_decision('', belief_updates=[claim('Revised premise.', id='b1', status='supported')])
    assert ledger.dependency_review('b2')['needed']  # review is not silently cleared
    ledger.begin_decision('', belief_updates=[claim('Rechecked plan.', id='b2', depends_on=['b1'])])
    assert not ledger.dependency_review('b2')['needed']
    assert ledger.dependency_review('b3')['needed']


def test_repeated_pixels_have_distinct_observation_occurrences():
    ledger = VisualEvidenceLedger()
    ledger.start(frame())
    decision = ledger.begin_decision('')
    ledger.record_transition(frame(), {'id': 'TAP'}, frame(), decision_id=decision)
    feedback = ledger.last_batch_feedback()
    assert feedback['before_id'] == feedback['after_id'] == 'f1'
    assert feedback['before_observation_id'] == 'o1' and feedback['after_observation_id'] == 'o2'
    assert ledger.lookup('observations')['total'] == 2


def test_historical_recall_keeps_actual_before_pixels_and_action_receipt():
    session, client, env = setup_session()
    before = deepcopy(session.state['observation'])
    session.step(threading.Event())
    client.output = output([], recall={'kind': 'frames', 'ids': ['f2']})
    session.step(threading.Event())
    client.output = output()
    session.step(threading.Event())
    data = request_data(client)
    layout = data['displayed_evidence']
    assert layout['before_cell'] == 1 and layout['history_cells'] == [2]
    assert layout['current_cell'] == 3
    assert data['immediate_comparison']['before_observation_id'] == 'o1'
    assert data['immediate_comparison']['accepted_action_runs'] == [{'action': {'id': 'ACTION1'}, 'count': 1}]
    images = [p for p in client.calls[-1][1][1]['content'] if p['type'] == 'image_url']
    sheet = Image.open(io.BytesIO(base64.b64decode(images[0]['image_url']['url'].split(',')[1])))
    original = Image.open(io.BytesIO(before['frame_png'])).convert('RGBA')
    cell = session.planner.last_receipt['recalled_frames']['cells'][0]
    crop = sheet.crop((cell['x'], cell['y'], cell['x'] + cell['width'], cell['y'] + cell['height'])).convert('RGBA')
    assert crop.tobytes() == original.tobytes()


class ModeClient(Client):
    def __init__(self):
        super().__init__(output())
        self.modes = []

    def stream_chat(self, *args, **kwargs):
        from pandora.agent_runtime import current_planning_reasoning
        self.modes.append((self.enable_thinking, current_planning_reasoning()))
        yield from super().stream_chat(*args, **kwargs)


def mode_session():
    client = ModeClient()
    session = VisualSession(Environment(), CachedVisualDecisionAdapter(client, 'test-model'))
    session.start()
    # Use metadata-only retrieval; frame recall itself requires visual reasoning.
    client.output = output([], recall={'kind': 'observations', 'ids': ['o1']})
    session.step(threading.Event())
    return session, client


def test_routine_memory_continuation_and_explicit_deep_escalation_restore_settings():
    session, client = mode_session()
    sampling = deepcopy(client.sampling)
    client.output = output([], next_reasoning='deep')
    session.step(threading.Event())
    assert client.modes == [(True, True), (False, False)]
    assert session.total_actions == 0
    client.output = output()
    session.step(threading.Event())
    assert client.modes[-1] == (True, True)
    assert client.enable_thinking and client.sampling == sampling
    assert session.total_actions == 1
    session.step(threading.Event())
    assert client.modes[-1] == (True, True)  # world-changing action never uses cheap continuation


@pytest.mark.parametrize('blocker', ['correction', 'controls', 'image', 'dependency'])
def test_routine_continuation_returns_to_deep_on_new_uncertainty(blocker):
    session, client = mode_session()
    if blocker == 'correction':
        session.correction = 'Schema validation failed.'
    elif blocker == 'controls':
        session.state['action_schema'] = dict(session.state['action_schema'], title='Changed available controls')
    elif blocker == 'image':
        session.state['observation'] = frame((99, 1, 2, 255))
        session.state['observation_frames'] = [session.state['observation']]
    else:
        session.evidence.begin_decision('', belief_updates=[claim('Original premise.')])
        session.evidence.begin_decision('', belief_updates=[claim('Dependent plan.', kind='plan', depends_on=['b1'])])
        session.evidence.begin_decision('', belief_updates=[claim('Changed premise.', id='b1', status='contradicted')])
    client.output = output([], next_reasoning='deep')
    session.step(threading.Event())
    assert client.modes[-1] == (True, True)


def test_routine_failure_does_not_change_profile_or_execute_an_action():
    session, client = mode_session()
    client.output = '{broken'
    with pytest.raises(VisualDecisionError):
        session.step(threading.Event())
    assert client.enable_thinking and session.total_actions == 0
    client.output = output()
    session.step(threading.Event())
    assert client.modes[-1] == (True, True)


def failed_routine_session():
    session, client = mode_session()
    client.routine_reasoning_effort = 'off'
    client.dory_loops = 1
    client.output = '{broken'
    with pytest.raises(VisualDecisionError):
        session.step(threading.Event())
    assert client.modes[-1] == (False, False) and session.total_actions == 0
    client.output = output([], recall={'kind': 'observations', 'ids': ['o1']})
    session.step(threading.Event())
    assert client.modes[-1] == (True, True) and not session.correction
    return session, client


def test_failed_routine_stays_at_configured_effort_through_memory_only_recovery():
    session, client = failed_routine_session()
    sampling = deepcopy(client.sampling)
    session.step(threading.Event())
    session.step(threading.Event())
    assert client.modes == [(True, True), (False, False), (True, True), (True, True), (True, True)]
    assert session.total_actions == 0
    assert client.enable_thinking and client.routine_reasoning_effort == 'off' and client.dory_loops == 1
    assert client.sampling == sampling


@pytest.mark.parametrize('boundary', ['action', 'archive', 'goal', 'controls', 'image'])
def test_failed_routine_recovery_clears_at_actual_scope_boundaries(boundary):
    session, client = failed_routine_session()
    if boundary == 'action':
        # An accepted input advances the occurrence even when every pixel stays
        # identical; the next memory continuation may use the routine policy.
        def unchanged(action, request_id):
            session.environment.actions.append((action, request_id))
            return deepcopy(session.environment.current)
        session.environment.step = unchanged
        before = session.evidence.summary()['current_observation_id']
        client.output = output()
        session.step(threading.Event())
        assert client.modes[-1] == (True, True) and session.total_actions == 1
        assert session.evidence.summary()['current_observation_id'] != before
        assert session.state['observation'] == frame()
    elif boundary == 'archive':
        session = VisualSession(Environment(), session.planner)
        session.start()
        assert session.evidence.summary()['current_observation_id'] == 'o1'
    elif boundary == 'goal':
        session.goal = 'Inspect the same fixture for a different task.'
    elif boundary == 'controls':
        session.state['action_schema']['title'] = 'Updated controls'
    else:
        session.state['observation'] = frame((99, 1, 2, 255))
        session.state['observation_frames'] = [session.state['observation']]
    client.output = output([], recall={'kind': 'observations', 'ids': ['o1']})
    session.step(threading.Event())
    assert client.modes[-1] == (True, True)
    session.step(threading.Event())
    assert client.modes[-1] == (False, False)


def test_routine_memory_without_failure_keeps_the_selected_off_policy():
    session, client = mode_session()
    client.routine_reasoning_effort = 'off'
    session.step(threading.Event())
    session.step(threading.Event())
    assert client.modes == [(True, True), (False, False), (False, False)]


def test_recovery_never_enables_a_disabled_main_thinking_setting():
    session, client = failed_routine_session()
    client.enable_thinking = False
    session.step(threading.Event())
    session.step(threading.Event())
    assert client.modes[-2:] == [(False, False), (False, False)]
    assert not client.enable_thinking and client.dory_loops == 1


@pytest.mark.parametrize('main_thinking', [True, False])
def test_failure_at_main_user_effort_does_not_latch_future_routine_calls(main_thinking):
    client = ModeClient()
    client.enable_thinking = main_thinking
    session = VisualSession(Environment(), CachedVisualDecisionAdapter(client, 'test-model'))
    session.start()
    client.output = '{broken'
    with pytest.raises(VisualDecisionError):
        session.step(threading.Event())
    client.output = output([], recall={'kind': 'observations', 'ids': ['o1']})
    session.step(threading.Event())
    assert client.modes[-1] == (main_thinking, main_thinking)
    session.step(threading.Event())
    assert client.modes[-1] == (False, False)


def test_unrelated_dependency_backlog_does_not_block_current_retrieval():
    session, client = mode_session()
    ledger = session.evidence
    ledger.begin_decision('', belief_updates=[claim('Obsolete material assumption.')])
    ledger.begin_decision('', belief_updates=[claim('Past material plan.', depends_on=['b1'])])
    ledger.begin_decision('', belief_updates=[claim('Revised material assumption.', id='b1')])
    for index in range(10):
        ledger.begin_decision('', belief_updates=[claim(f'Play game observation {index}.')])
    working = ledger.working_memory(session.goal)
    assert not working['review_needed_ids']
    assert working['background_review_count'] == 1
    assert ledger.lookup('beliefs', ids=['b2'])['items'][0]['dependency_review']['needed']
    client.output = output()
    session.step(threading.Event())
    assert client.modes[-1] == (False, False)


def test_belief_lifetimes_preserve_archive_without_reusing_stale_plans():
    ledger = VisualEvidenceLedger()
    ledger.start(frame())
    ledger.begin_decision('', belief_updates=[
        claim('Durable material rule.', lifetime='archive'),
        claim('Current displayed shape.', kind='observation'),
        claim('Inspect this session.', kind='plan')])
    decision = ledger.begin_decision('')
    ledger.record_transition(frame(), {'id': 'TAP'}, frame(), decision_id=decision)
    assert not ledger.applicability(ledger._rows['beliefs']['b2'])['current']
    assert ledger.applicability(ledger._rows['beliefs']['b3'])['current']
    ledger.start(frame())
    working = ledger.working_memory('Inspect material shape')
    assert [row['id'] for row in working['items']] == ['b1']
    assert working['scope_expired_count'] == 2
    assert ledger.lookup('beliefs')['total'] == 3


def test_atomic_aliases_are_resolved_and_cyclic_update_changes_nothing():
    ledger = VisualEvidenceLedger()
    ledger.start(frame())
    ledger.begin_decision('', belief_updates=[
        claim('Plan based on premise.', alias='plan', depends_on=['@premise']),
        claim('Premise is an unverified claim.', alias='premise')])
    assert ledger._rows['beliefs']['b1']['depends_on'] == ['b2']
    assert ledger._rows['beliefs']['b1']['dependency_revisions'] == {'b2': 1}
    before = deepcopy(ledger._rows)
    with pytest.raises(ValueError, match='cycle'):
        ledger.begin_decision('', belief_updates=[claim('a', alias='a', depends_on=['@b']),
                                                 claim('b', alias='b', depends_on=['@a'])])
    assert ledger._rows == before


@pytest.mark.parametrize('reference', ['@first', 'first'])
def test_aliases_survive_session_validation_and_commit(reference):
    session, client, _ = setup_session()
    client.output = output([], belief_updates=[claim('First premise.', alias='first'),
                                               claim('Dependent plan.', depends_on=[reference])])
    result = session.step(threading.Event())
    assert session.evidence.lookup('beliefs', ids=['b2'])['items'][0]['depends_on'] == ['b1']
    assert session.total_actions == 0
    assert result['decision']['belief_updates'][1]['depends_on'] == [reference]
    if reference == 'first':
        assert result['belief_revisions'][1]['reference_normalizations'][0]['canonical'] == '@first'
    else:
        assert 'reference_normalizations' not in result['belief_revisions'][1]


def test_bare_forward_alias_is_exact_nonmutating_and_audited_only_on_commit():
    ledger = VisualEvidenceLedger()
    ledger.start(frame())
    updates = [claim('Dependent plan.', depends_on=['premise', '@premise']),
               claim('Public premise.', alias='premise')]
    original, before = deepcopy(updates), deepcopy(ledger._rows)
    clean = ledger.validate_belief_updates(updates)
    assert clean == ledger.validate_belief_updates(updates)
    assert clean[0]['depends_on'] == ['b2']
    assert ledger._rows == before and updates == original
    ledger.begin_decision('', belief_updates=updates)
    row = ledger._rows['beliefs']['b1']
    assert row['depends_on'] == ['b2'] and row['dependency_revisions'] == {'b2': 1}
    assert row['reference_normalizations'] == [{
        'source': 'host', 'kind': 'declared_alias_marker',
        'path': ['belief_updates', 0, 'depends_on', 0],
        'original': 'premise', 'canonical': '@premise', 'resolved_id': 'b2'}]
    assert row['status'] == 'hypothesis' and row['verified'] is False


def test_existing_id_wins_over_alias_with_same_spelling():
    ledger = VisualEvidenceLedger()
    ledger.start(frame())
    ledger.begin_decision('', belief_updates=[claim('Existing premise.')])
    ledger.begin_decision('', belief_updates=[claim('New premise.', alias='b1'),
        claim('Dependent plan.', depends_on=['b1', '@b1'])])
    assert ledger._rows['beliefs']['b3']['depends_on'] == ['b1', 'b2']
    assert 'reference_normalizations' not in ledger._rows['beliefs']['b3']


@pytest.mark.parametrize('reference', ['unknown', 'Premise', ' premise', 'b999', 'b01'])
def test_alias_normalization_never_guesses_references(reference):
    ledger = VisualEvidenceLedger()
    ledger.start(frame())
    before = deepcopy(ledger._rows)
    updates = [claim('Premise.', alias='premise'), claim('Numeric alias.', alias='b999'),
               claim('Other numeric alias.', alias='b01'), claim('Dependent.', depends_on=[reference])]
    with pytest.raises(ValueError, match='depends_on'):
        ledger.begin_decision('', belief_updates=updates)
    assert ledger._rows == before
    ledger.begin_decision('', belief_updates=[claim('Numeric alias.', alias='b999'),
        claim('Explicit dependent.', depends_on=['@b999'])])
    assert ledger._rows['beliefs']['b2']['depends_on'] == ['b1']


@pytest.mark.parametrize('updates', [
    [claim('Self.', alias='self', depends_on=['self'])],
    [claim('a', alias='a', depends_on=['b']), claim('b', alias='b', depends_on=['a'])],
    [claim('a', alias='same'), claim('b', alias='same')],
])
def test_bare_aliases_preserve_atomic_self_cycle_duplicate_rejection(updates):
    ledger = VisualEvidenceLedger()
    ledger.start(frame())
    before = deepcopy(ledger._rows)
    with pytest.raises(ValueError):
        ledger.begin_decision('Must not commit.', belief_updates=updates)
    assert ledger._rows == before


def test_previous_alias_is_not_a_global_dependency_name():
    ledger = VisualEvidenceLedger()
    ledger.start(frame())
    ledger.begin_decision('', belief_updates=[claim('Old premise.', alias='premise')])
    before = deepcopy(ledger._rows)
    with pytest.raises(ValueError, match='depends_on'):
        ledger.begin_decision('', belief_updates=[claim('New plan.', depends_on=['premise'])])
    assert ledger._rows == before


def test_unknown_reference_diagnostics_have_exact_path_and_discovery():
    from pandora.visual_evidence import EvidenceReferenceError
    ledger = VisualEvidenceLedger()
    ledger.start(frame())
    ledger.begin_decision('', belief_updates=[claim('Known claim.')])
    with pytest.raises(EvidenceReferenceError) as caught:
        ledger.validate_belief_updates([claim('Invalid revision.', id='b999')])
    assert caught.value.diagnostic['path'] == ['belief_updates', 0, 'id']
    assert caught.value.diagnostic['available_ids'] == ['b1']
    assert ledger.lookup('beliefs')['total'] == 1


def test_compact_citations_keep_exact_complete_note_lookup():
    ledger = VisualEvidenceLedger()
    ledger.start(frame())
    full = 'Retained source notes. ' * 200
    ledger.begin_decision(full)
    packet = ledger.linked_text([claim('Conclusion.', support=['d1'])], compact=True)
    item = packet['records'][0]
    assert 'notes' not in item['record'] and item['omitted_fields'] == ['notes']
    assert ledger.lookup(**item['read_full'])['items'][0]['notes'] == full
    assert packet['text_characters'] < len(full)


def test_large_public_notes_do_not_discard_valid_action_or_archive():
    session, client, _ = setup_session()
    full = 'A useful note. ' * 500
    client.output = output([], notes=full, next_reasoning='deep')
    session.step(threading.Event())
    assert session.notes == full
    assert session.evidence.lookup('decisions', ids=['d1'])['items'][0]['notes'] == full
    client.output = output()
    session.step(threading.Event())
    data = request_data(client)
    assert data['notes_omitted_characters'] == len(full) - 4000
    assert data['notes_read_full']['ids'] == ['d1']
    assert session.total_actions == 1


class RepairClient(Client):
    def __init__(self, *, change_value=False, incomplete=False):
        super().__init__()
        self.change_value, self.incomplete = change_value, incomplete
        self.modes = []

    def stream_structured_chat(self, model, messages, cancel, *, response_schema):
        from pandora.conversation import LocalServiceError
        from pandora.structured_response import public_response_diagnostic
        self.calls.append(deepcopy(messages))
        self.modes.append(self.enable_thinking)
        if self.enable_thinking:
            raw = '{"actions":[{"id":"ACTION1"}] "notes":"saved","reason":"r"}'
            self.last_metrics = {'agent_provider_finish_reason': 'length' if self.incomplete else 'stop',
                                 'agent_output_tokens': 80, 'agent_total_seconds': 2.0}
            failure = LocalServiceError('Malformed public JSON.', failure_kind='response_format')
            failure.public_response = raw
            failure.response_validation = public_response_diagnostic(raw, response_schema)
            raise failure
        assert all(isinstance(message['content'], str) for message in messages)
        self.last_metrics = {'agent_provider_finish_reason': 'stop', 'agent_output_tokens': 25, 'agent_total_seconds': .1}
        yield json.dumps({'actions': [{'id': 'ACTION1'}], 'notes': 'changed' if self.change_value else 'saved', 'reason': 'r'})


def test_completed_public_syntax_is_repaired_without_a_second_visual_thinking_pass():
    from test_visual_decision import ACTION_SCHEMA
    client = RepairClient()
    adapter = CachedVisualDecisionAdapter(client, 'test-model')
    decision = adapter.decide(frame(), action_schema=ACTION_SCHEMA, goal='Inspect.')
    assert decision['actions'] == [{'id': 'ACTION1'}]
    assert client.modes == [True, False]
    assert adapter.last_receipt['format_repair']['accepted']
    assert adapter.last_receipt['metrics']['agent_output_tokens'] == 105
    assert client.enable_thinking


def test_failed_format_repair_never_changes_meaning_or_repeats_identical_repair():
    from test_visual_decision import ACTION_SCHEMA
    client = RepairClient(change_value=True)
    adapter = CachedVisualDecisionAdapter(client, 'test-model')
    for _ in range(2):
        with pytest.raises(VisualDecisionError):
            adapter.decide(frame(), action_schema=ACTION_SCHEMA, goal='Inspect.')
    assert client.modes == [True, False, True]
    assert adapter.last_receipt['format_repair_skipped'] == 'identical_failed_format'


def test_incomplete_provider_response_cannot_be_repaired_into_an_action():
    from test_visual_decision import ACTION_SCHEMA
    client = RepairClient(incomplete=True)
    adapter = CachedVisualDecisionAdapter(client, 'test-model')
    with pytest.raises(VisualDecisionError):
        adapter.decide(frame(), action_schema=ACTION_SCHEMA, goal='Inspect.')
    assert client.modes == [True]
