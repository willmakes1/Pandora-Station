"""Local retrieval and syntax recovery; no model, game or network required."""
from copy import deepcopy
import json

import pytest

from pandora.visual_decision import CachedVisualDecisionAdapter, VisualDecisionError
from pandora.visual_evidence import VisualEvidenceLedger
from tests.test_visual_decision import Client, VALID, ACTION_SCHEMA, frame, _evidence_data


def test_citation_pages_keep_counterevidence_and_allow_full_read():
    from pandora.visual_decision import VisualDecisionLimits
    assert VisualDecisionLimits.from_settings({}).citation_chars == 12000
    for budget in (1520, 0):
        settings = {'character_limits': {'automatic_result_chars': budget}}
        assert VisualDecisionLimits.from_settings(settings).citation_chars == budget
    ledger, source = ledger_with_claim()
    claims = [{'support': [source], 'counter': ['f1']}]
    first = ledger.linked_text([{'support': ['f1']}], compact=True)
    page = ledger.linked_text(claims, compact=True, max_chars=first['text_characters'])
    assert page['records'] == first['records'] and page['omitted_ids'] == [source]
    full = ledger.linked_text(claims, compact=True, max_chars=None)
    assert [item['kind'] for item in full['records']] == ['frames', 'decisions']


def ledger_with_claim():
    ledger = VisualEvidenceLedger()
    ledger.start(frame())
    source = ledger.begin_decision('An uncertain observation, recorded before execution.')
    ledger.record_transition(frame(), {'id': 'ACTION1'}, frame(), decision_id=source)
    for index in range(5):
        ledger.begin_decision(f'Intervening record {index}.')
    ledger.begin_decision('Claim retained.', belief_updates=[{
        'claim': 'A tentative relationship.', 'status': 'hypothesis',
        'support': [source, 't1', 'f1'], 'counter': []}])
    return ledger, source


def test_bundle_page_error_reaches_next_request_without_choosing_actions_or_images():
    ledger = VisualEvidenceLedger()
    observations = [frame((n, 2, 3, 255)) for n in (1, 10, 20)]
    ledger.start(observations[0])
    source = ledger.begin_decision('Saved public observations.')
    for before, after in zip(observations, observations[1:]):
        ledger.record_transition(before, {'id': 'ACTION1'}, after, decision_id=source)
    before = ledger.summary()
    bad = {'actions': [], 'notes': 'Retrieve saved evidence.', 'reason': 'Review an earlier observation.',
           'recall': {'kind': 'bundles', 'ids': [source], 'limit': 1, 'image_ids': ['f3']}}
    client = Client(json.dumps(bad))
    adapter = CachedVisualDecisionAdapter(client, 'test-model')
    with pytest.raises(VisualDecisionError) as failure:
        adapter.decide(observations[-1], action_schema=ACTION_SCHEMA, goal='Observe.', evidence_ledger=ledger)
    correction = str(failure.value)
    assert '"available_frame_ids":["f1","f2"]' in correction
    assert '"invalid_image_ids":["f3"]' in correction
    assert '"next_offset":1' in correction
    assert ledger.summary() == before
    # Only the model's next output selects the repair; the host changes none
    # of the originally rejected actions, IDs or page offsets on its behalf.
    good = dict(bad, recall={'kind': 'frames', 'ids': ['f3'], 'limit': 1})
    client.output = json.dumps(good)
    result = adapter.decide(observations[-1], action_schema=ACTION_SCHEMA, goal='Observe.',
        evidence_ledger=ledger, correction=correction)
    data, _ = _evidence_data(client)
    assert data['previous_output_error'] == correction
    assert result == good and len(client.calls) == 2
    assert ledger.summary() == before


def test_linked_text_keeps_whole_public_records_and_explicit_overflow():
    ledger, source = ledger_with_claim()
    before = ledger.summary(latest_decisions=20)
    beliefs = before['latest_beliefs']
    full = ledger.linked_text(beliefs, visible_ids=['t1', 'f1'])
    assert [item['record']['id'] for item in full['records']] == [source]
    assert full['records'][0]['record']['verified'] is False
    assert full['records'][0]['record']['notes_timing'] == 'pre_execution'
    limited = ledger.linked_text(beliefs, visible_ids=['t1', 'f1'], max_chars=0)
    assert limited['records'] == [] and limited['omitted_ids'] == [source]
    assert ledger.lookup('decisions', ids=[source])['items'][0] == full['records'][0]['record']
    assert ledger.summary(latest_decisions=20) == before


def test_belief_citations_arrive_without_lookup_turn_or_historical_images(monkeypatch):
    ledger, source = ledger_with_claim()
    monkeypatch.setattr(ledger, 'get_frame', lambda *_: pytest.fail('Implicit pixels were fetched'))
    client = Client()
    adapter = CachedVisualDecisionAdapter(client, 'test-model')
    adapter.decide(frame(), action_schema=ACTION_SCHEMA, goal='Observe.', evidence_ledger=ledger)
    data, content = _evidence_data(client)
    assert len(client.calls) == 1 and client.enable_thinking is True
    assert data['belief_evidence']['records'][0]['record']['id'] == source
    assert set(data['belief_evidence']['already_visible_ids']) == {'t1', 'f1'}
    assert len([part for part in content if part['type'] == 'image_url']) == 1
    assert adapter.last_receipt['metrics']['agent_memory_retrieval']['linked_records'] == 1


def test_recalled_old_revision_cannot_replace_newer_visible_belief():
    ledger, _ = ledger_with_claim()
    ledger.begin_decision('New evidence.', belief_updates=[{
        'id': 'b1', 'claim': 'The original claim is contradicted.', 'status': 'contradicted', 'counter': ['t1']}])
    client = Client()
    CachedVisualDecisionAdapter(client, 'test-model').decide(frame(), action_schema=ACTION_SCHEMA,
        goal='Observe.', evidence_ledger=ledger,
        recalled_evidence={'kind': 'belief_revisions', 'ids': ['b1:r1']})
    data, _ = _evidence_data(client)
    assert data['working_memory']['items'][0]['revision'] == 2
    assert data['recalled_evidence']['items'][0]['revision'] == 1


def test_explicit_image_recall_is_preserved_and_duplicate_text_is_not_repeated():
    ledger, _ = ledger_with_claim()
    client = Client()
    adapter = CachedVisualDecisionAdapter(client, 'test-model')
    adapter.decide(frame(), action_schema=ACTION_SCHEMA, goal='Observe.', evidence_ledger=ledger,
        recalled_evidence={'kind': 'bundles', 'ids': ['t1'], 'image_limit': 1})
    data, _ = _evidence_data(client)
    assert adapter.last_receipt['recalled_frame_ids'] == ['f1']
    assert not data['evidence_summary']['latest_transitions']
    assert data['evidence_summary']['latest_transitions_in_recalled_evidence'] == ['t1']
    assert data['recalled_evidence']['items'][0]['id'] == 't1'


def test_optional_expansion_yields_to_required_context(monkeypatch):
    from pandora import conversation
    ledger, _ = ledger_with_claim()
    seen = []
    def fit(messages, **kwargs):
        data = json.JSONDecoder().raw_decode(messages[1]['content'][0]['text'])[0]
        seen.append(deepcopy(data))
        if data['belief_evidence']['records']:
            raise conversation.LocalServiceError('Full.', failure_kind='context')
        return messages
    monkeypatch.setattr(conversation, 'bounded_messages', fit)
    client = Client()
    adapter = CachedVisualDecisionAdapter(client, 'test-model')
    adapter.decide(frame(), action_schema=ACTION_SCHEMA, goal='Observe.', evidence_ledger=ledger)
    assert len(seen) == 2 and len(client.calls) == 1
    assert seen[-1]['belief_evidence']['omitted_ids'] == ['d1']
    assert adapter.last_receipt['metrics']['agent_memory_retrieval']['context_fallback'] is True


def test_optional_supported_claims_yield_before_full_receipts_or_pixel_inputs(monkeypatch):
    from pandora import conversation
    ledger = VisualEvidenceLedger()
    ledger.start(frame())
    for index in range(28):
        ledger.begin_decision('', belief_updates=[dict(claim=f'Sample {index}', status='supported',
                                                       support=['o1'])])
    attempts = []
    def fit(messages, **kwargs):
        packet = json.JSONDecoder().raw_decode(messages[1]['content'][0]['text'])[0]
        attempts.append(packet)
        if 'supported_context' in packet['working_memory']:
            raise conversation.LocalServiceError('Full.', failure_kind='context')
        return messages
    monkeypatch.setattr(conversation, 'bounded_messages', fit)
    client = Client()
    adapter = CachedVisualDecisionAdapter(client, 'test-model', workflow='compact')
    adapter.decide(frame(), action_schema=ACTION_SCHEMA, goal='Inspect sample.', evidence_ledger=ledger)
    assert len(attempts) == 2 and len(client.calls) == 1
    assert attempts[0]['belief_evidence'] == attempts[1]['belief_evidence']
    assert attempts[0]['working_memory']['items'] == attempts[1]['working_memory']['items']
    assert adapter.last_receipt['memory_retrieval']['supported_context_paged']
    assert ledger.lookup('beliefs')['total'] == 28


@pytest.mark.parametrize('workflow', ['standard', 'compact'])
def test_working_memory_follows_snapshot_and_available_input(workflow):
    from pandora.visual_decision import VisualDecisionLimits
    ledger = VisualEvidenceLedger()
    ledger.start(frame())
    for index in range(34):
        ledger.begin_decision('', belief_updates=[dict(claim=f'Inspection result {index}',
                                                       status='supported', support=['o1'])])
    before = deepcopy(ledger._rows)

    def project(context, settings):
        client = Client()
        client.sampling = dict(client.sampling, context_size=context)
        limits = VisualDecisionLimits.from_settings(settings)
        adapter = CachedVisualDecisionAdapter(client, 'test-model', limits=limits, workflow=workflow)
        adapter.decide(frame(), action_schema=ACTION_SCHEMA, goal='Check inspection.', evidence_ledger=ledger)
        packet, _ = _evidence_data(client)
        memory = packet['working_memory']
        detailed = [row['id'] for row in memory['items']]
        extras = [row['id'] for row in memory.get('supported_context', {}).get('items', ())]
        metrics = adapter.last_receipt['memory_retrieval']
        assert metrics['working_beliefs'] == detailed
        assert metrics['supported_context_ids'] == extras
        assert list(adapter.last_receipt['working_belief_revisions']) == detailed
        assert not set(detailed) & set(extras)
        return len(detailed), len(extras)

    assert project(65536, {}) == (16, 12)
    assert project(65536, {'working_memory_details': 5, 'working_memory_conclusions': 2}) == (5, 2)
    assert project(65536, {'working_memory_details': 3, 'working_memory_conclusions': 0}) == (3, 0)
    detailed, extras = project(16384, {})
    assert 0 < detailed < 16 and 0 <= extras < 12
    assert ledger._rows == before


def test_long_background_records_can_yield_without_losing_focus_or_citations(monkeypatch):
    from pandora import conversation
    ledger = VisualEvidenceLedger()
    ledger.start(frame())
    ledger.begin_decision('', belief_updates=[
        dict(claim='Test the connection.', status='hypothesis', kind='plan', depends_on=['@base']),
        dict(claim='Connection available.', status='hypothesis', alias='base')])
    for index in range(10):
        ledger.begin_decision('', belief_updates=[dict(claim=f'Other note {index}', status='hypothesis')])
    def fit(messages, **kwargs):
        record = json.JSONDecoder().raw_decode(messages[1]['content'][0]['text'])[0]['working_memory']
        if len(record['items']) > 3:
            raise conversation.LocalServiceError('Full.', failure_kind='context')
        return messages
    monkeypatch.setattr(conversation, 'bounded_messages', fit)
    client = Client()
    adapter = CachedVisualDecisionAdapter(client, 'test-model', workflow='compact')
    adapter.decide(frame(), action_schema=ACTION_SCHEMA, goal='Test.', evidence_ledger=ledger)
    receipt = adapter.last_receipt
    memory = _evidence_data(client)[0]['working_memory']
    assert set(receipt['working_belief_revisions']) >= {'b1', 'b2'}
    assert len(receipt['working_belief_revisions']) == len(memory['items']) <= 3
    assert receipt['memory_retrieval']['detailed_context_paged']
    assert ledger.lookup('beliefs')['total'] == len(memory['items']) + memory['omitted'] == 12
    assert len(client.calls) == 1


@pytest.mark.parametrize('wrap', [lambda raw: '{'+raw+'}', lambda raw: '```json\n'+raw+'\n```',
                                 lambda raw: raw[:-1]+',}'])
def test_visual_repair_uses_one_call_and_keeps_selected_action(wrap):
    client = Client(wrap(json.dumps(VALID)))
    adapter = CachedVisualDecisionAdapter(client, 'test-model')
    result = adapter.decide(frame(), action_schema=ACTION_SCHEMA, goal='Observe.')
    assert result == VALID and len(client.calls) == 1
    audit = adapter.last_receipt['metrics']['agent_structured_json']
    assert audit['syntax_status'] == 'repaired' and audit['repair_kinds']


def test_syntax_repair_cannot_admit_unknown_action():
    client = Client('{'+json.dumps(dict(VALID, action={'id': 'UNLISTED'}))+'}')
    adapter = CachedVisualDecisionAdapter(client, 'test-model')
    with pytest.raises(VisualDecisionError, match='action schema'):
        adapter.decide(frame(), action_schema=ACTION_SCHEMA, goal='Observe.')
    assert len(client.calls) == 1 and not adapter.last_receipt['action_selected']


def test_provider_original_repair_audit_survives_visual_adapter():
    original = {'syntax_status': 'repaired', 'repair_kinds': ['redundant_outer_braces'],
                'original_sha256': 'original-provider-hash'}
    class Repaired(Client):
        def stream_chat(self, *args, **kwargs):
            yield from super().stream_chat(*args, **kwargs)
            self.last_metrics['agent_structured_json'] = original
    client = Repaired()
    adapter = CachedVisualDecisionAdapter(client, 'test-model')
    adapter.decide(frame(), action_schema=ACTION_SCHEMA, goal='Observe.')
    assert adapter.last_receipt['structured_json'] == original
