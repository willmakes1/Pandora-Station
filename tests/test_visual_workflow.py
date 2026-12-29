"""Presentation changes preserve the visual contract; no inference or live data."""
from copy import deepcopy
import json

import pytest

from pandora import harness_templates as templates
from pandora.visual_decision import CachedVisualDecisionAdapter, VisualDecisionError, visual_system_prompt
from pandora.visual_workflow import compact_packet
from test_visual_decision import Client, ACTION_SCHEMA, frame
from test_visual_memory_fast_path import ledger_with_claim


class StructuredClient(Client):
    def stream_structured_chat(self, model, messages, cancel, *, response_schema):
        self.schema = deepcopy(response_schema)
        yield from self.stream_chat(model, messages, cancel)


@pytest.fixture(autouse=True)
def isolated_templates(tmp_path, monkeypatch):
    monkeypatch.setattr(templates, 'STORE', tmp_path / 'templates')


def packet(client):
    text = client.calls[-1][1][1]['content'][0]['text']
    data, end = json.JSONDecoder().raw_decode(text)
    return data, text[end:]


@pytest.mark.parametrize('archive', [False, True])
def test_compact_preserves_evidence_images_contract_and_settings(archive):
    ledger, _ = ledger_with_claim() if archive else (None, None)
    before = deepcopy(ledger.summary()) if archive else None
    output = {'actions': [{'id': 'ACTION1'}], 'notes': 'Saved observation.', 'reason': 'Inspect the result.'}
    clients, adapters = [], []
    for mode in ('standard', 'compact'):
        client = StructuredClient(json.dumps(output))
        adapter = CachedVisualDecisionAdapter(client, 'test-model', workflow=mode)
        result = adapter.decide(frame(), action_schema=ACTION_SCHEMA, goal='Explore.',
            notes='Exact saved notes.', evidence_ledger=ledger,
            recent=[{'action': {'id': 'ACTION1'}, 'observation': frame((3, 4, 5, 255))}])
        assert result == output
        clients.append(client)
        adapters.append(adapter)
    standard, compact = clients
    old, old_label = packet(standard)
    new, new_label = packet(compact)
    assert new == compact_packet(old, system_prompt=compact.calls[0][1][0]['content'])
    assert list(new).index('action_schema') < list(new).index('notes')
    if archive:
        assert list(new).index('notes') < list(new).index('working_memory')
    assert 'protocol_guidance' not in old and 'protocol_guidance' not in new
    assert new_label == old_label
    assert compact.calls[-1][1][1]['content'][1:] == standard.calls[-1][1][1]['content'][1:]
    assert compact.schema == standard.schema
    assert compact.sampling == standard.sampling
    assert compact.enable_thinking == standard.enable_thinking
    assert compact.reasoning_budget_tokens == standard.reasoning_budget_tokens
    assert adapters[0].last_receipt['reasoning_mode'] == adapters[1].last_receipt['reasoning_mode']
    metrics = adapters[1].last_receipt['metrics']
    assert metrics['agent_visual_packet_characters_saved'] > 0
    assert len(compact.calls[0][1][0]['content']) < len(standard.calls[0][1][0]['content'])
    if archive:
        assert ledger.summary() == before  # constructing/validating a request never commits memory
        for key in ('working_memory', 'belief_evidence', 'batch_feedback'):
            assert new[key] == old[key]
        assert old['evidence_summary']['action_usage_omitted'] == 0
        assert dict(new['evidence_summary'], action_usage_omitted=0) == old['evidence_summary']


def test_standard_default_keeps_existing_request_exactly():
    clients = [Client(), Client()]
    for client, options in zip(clients, ({}, {'workflow': 'standard'})):
        CachedVisualDecisionAdapter(client, 'test-model', **options).decide(
            frame(), action_schema=ACTION_SCHEMA, goal='Observe.')
    assert clients[0].calls == clients[1].calls


def test_schema_in_prompt_omits_duplicate_shapes_but_keeps_semantic_notes():
    from pandora.visual_workflow import _FIELD_GUIDANCE, compact_system_prompt
    data = {'goal': 'Observe.', 'notes': 'Preserve this exact note.',
            'response_shape': dict(_FIELD_GUIDANCE, preview='Review a proposed sequence without executing it.'),
            'response_guidance': 'Keep notes focused on what matters next. Give brief grounds for the decision.'}
    original = deepcopy(data)
    prompt = compact_system_prompt(evidence_enabled=True)
    ordinary = compact_packet(data)
    compact = compact_packet(data, schema_in_prompt=True, system_prompt=prompt)
    assert compact['response_shape'] == {'preview': data['response_shape']['preview']}
    assert 'response_guidance' not in compact
    assert compact['notes'] == data['notes'] and data == original
    assert len(json.dumps(ordinary)) - len(json.dumps(compact)) > 900
    assert compact_packet(compact, schema_in_prompt=True, system_prompt=prompt) == compact
    # A constrained decoder can receive a schema without exposing it in text.
    assert compact_packet(data, system_prompt=prompt) == ordinary
    # Custom prompt instructions and unknown response notes remain untouched.
    assert compact_packet(data, schema_in_prompt=True, system_prompt='Custom. ' + prompt) == ordinary
    fixed = deepcopy(data)
    fixed['response_shape']['next_reasoning'] = 'Deep requests another pass at the same effort.'
    compact = compact_packet(fixed, fixed_effort=True, schema_in_prompt=True,
                             system_prompt=compact_system_prompt(evidence_enabled=True, fixed_effort=True))
    assert compact['response_shape']['next_reasoning'] == fixed['response_shape']['next_reasoning']


@pytest.mark.parametrize('fixed_effort', [False, True])
def test_schema_prompt_shortens_optional_syntax_without_dropping_semantics(fixed_effort):
    from pandora.visual_workflow import compact_system_prompt, _FIELD_GUIDANCE
    options = dict(evidence_enabled=True, fixed_effort=fixed_effort)
    ordinary = compact_system_prompt(**options)
    compact = compact_system_prompt(**options, schema_in_prompt=True)
    # Grammar-only callers keep the field guide; exposed schemas already carry it.
    assert 'status: hypothesis|supported|contradicted|retired.' in ordinary
    assert 'status: hypothesis|supported|contradicted|retired.' not in compact
    assert len(ordinary) - len(compact) >= 150
    for semantic in ('paths are observations, not progress or world effects', 'lifetime:session retains across observations',
                     'Create: omit id; host assigns', 'Omit to retain, [] to clear',
                     'Count only executed steps', 'Recall with actions comes afterward',
                     'Dependencies on new aliases or revisions stay atomic',
                     'recall kind:frames with ids for full images'):
        assert semantic in compact
    # These reminders now accompany their records only.
    assert 'unresolved_belief_ids' not in compact and 'note_continuity' not in compact
    assert ('another pass at the same effort' in compact) == fixed_effort
    assert ('Request routine' in compact) != fixed_effort
    data = {'response_shape': dict(_FIELD_GUIDANCE), 'notes': 'An exact model note.',
            'working_memory': [{'id': 'b1', 'claim': 'Keep unchanged.', 'support': ['f1']}],
            'recalled_evidence': {'items': [{'id': 'f1', 'width': 64, 'height': 64}]}}
    result = compact_packet(data, fixed_effort=fixed_effort, schema_in_prompt=True, system_prompt=compact)
    assert 'response_shape' not in result
    assert result == {key: value for key, value in data.items() if key != 'response_shape'}


@pytest.mark.parametrize('workflow', ['compact', 'standard'])
@pytest.mark.parametrize('evidence_enabled', [False, True])
def test_visual_default_contract_does_not_insert_shared_task_state(workflow, evidence_enabled, monkeypatch):
    shared_override = 'Custom shared task guidance remains available to other workflows.'
    def resolve(identifier, original):
        return shared_override if identifier == 'working_record:TASK_STATE_PROMPT' else original
    monkeypatch.setattr(templates, 'resolve_prompt', resolve)
    prompt = visual_system_prompt(workflow=workflow, evidence_enabled=evidence_enabled,
                                  fixed_effort=True, schema_in_prompt=True)
    assert shared_override not in prompt
    assert 'Recall retrieves evidence; with actions it runs afterward.' not in prompt
    if evidence_enabled:
        assert ('lifetime:session retains across observations' if workflow == 'compact'
                else 'use session to retain across observations') in prompt
        assert 'Reuse unchanged claims' in prompt
    # Isolating visual defaults must not disable shared template resolution.
    from pandora.working_record import task_state_prompt
    assert task_state_prompt() == shared_override


@pytest.mark.parametrize('custom_block', ['COMPACT_SYSTEM_PROMPT', 'COMPACT_EVIDENCE_PROMPT'])
def test_schema_prompt_preserves_custom_template_guidance(custom_block, monkeypatch):
    import pandora.visual_workflow as workflow
    custom = 'Custom operator instructions; retain all of this verbatim.\n'
    def resolve(identifier, original):
        return custom + original if identifier == 'visual_workflow:' + custom_block else original
    monkeypatch.setattr(templates, 'resolve_prompt', resolve)
    ordinary = workflow.compact_system_prompt(evidence_enabled=True, fixed_effort=True)
    exposed = workflow.compact_system_prompt(evidence_enabled=True, fixed_effort=True, schema_in_prompt=True)
    assert exposed == ordinary and custom in exposed
    data = {'response_shape': {'actions': 'Ordered action_schema objects.', 'notes': 'string'}}
    assert compact_packet(data, fixed_effort=True, schema_in_prompt=True, system_prompt=exposed) == compact_packet(data, fixed_effort=True)


def test_visual_provider_capability_reduces_guidance_without_changing_schema_or_evidence():
    ledger, _ = ledger_with_claim()
    output = {'actions': [{'id': 'ACTION1'}], 'notes': '', 'reason': 'Observe.'}
    seen = []
    for exposed in (False, True):
        client = StructuredClient(json.dumps(output))
        client.response_schema_in_prompt = exposed
        adapter = CachedVisualDecisionAdapter(client, 'fixture', workflow='compact')
        assert adapter.decide(frame(), action_schema=ACTION_SCHEMA, goal='Observe.', evidence_ledger=ledger) == output
        seen.append((client.schema, packet(client)[0]))
    original_schema, ordinary = seen[0]
    compact_schema, compact = seen[1]
    assert compact_schema == original_schema
    assert {k: v for k, v in ordinary.items() if k not in ('response_shape', 'response_guidance')} == {
        k: v for k, v in compact.items() if k not in ('response_shape', 'response_guidance')}
    assert 'preview' in ordinary['response_shape'] and 'response_shape' not in compact
    assert 'Preview checks observed paths without execution' in client.calls[0][1][0]['content']


def test_compaction_only_removes_named_duplicated_host_guidance():
    data = {'notes': 'Ordered runs; each action executed count consecutive times.',
            'previous_execution': {'action_encoding': 'Custom encoding: preserve this.', 'executed': [1, 2]},
            'previous_session': {'notes_timing': 'Notes were written before the final execution, not after its outcome.',
                                 'notes': 'Keep this exact user/model text.'},
            'unknown_field': {'nested': ['keep', 'everything']}}
    before = deepcopy(data)
    result = compact_packet(data)
    assert data == before
    assert result['notes'] == data['notes']
    assert result['previous_execution'] == data['previous_execution']
    assert result['previous_session'] == {'notes': 'Keep this exact user/model text.'}
    assert result['unknown_field'] == data['unknown_field']


def test_compact_citation_digests_remain_retrievable_without_reloading_pixels():
    from pandora.visual_evidence import VisualEvidenceLedger
    from pandora.prompt_layout import visual_json
    frames = [frame((n, 0, 3, 255)) for n in range(12)]
    ledger = VisualEvidenceLedger()
    ledger.start(frames[0])
    decision = ledger.begin_decision('Record a sequence.')
    for a, b in zip(frames, frames[1:]):
        ledger.record_transition(a, {'id': 'ACTION1'}, b, decision_id=decision)
    ledger.begin_decision('Check both sides.', belief_updates=[{
        'claim': 'Colors vary.', 'status': 'hypothesis', 'support': ['f1', 'f3', 'f12', 't1'],
        'counter': ['f2', 'f4']}])
    raw = ledger.summary()
    client = Client()
    adapter = CachedVisualDecisionAdapter(client, 'fixture', workflow='compact')
    adapter.decide(frames[-1], action_schema=ACTION_SCHEMA, goal='Observe.', evidence_ledger=ledger,
                   recalled_evidence={'kind': 'frames', 'ids': ['f2']})
    data, _ = packet(client)
    assert data['evidence_summary']['current_frame'] == raw['current_frame']
    assert data['recalled_evidence'] == ledger.lookup('frames', ids=['f2'])
    linked = data['belief_evidence']
    assert linked['text_characters'] == sum(len(visual_json(item)) for item in linked['records'])
    assert [item['record']['id'] for item in linked['records']] == ['f1', 'f4', 'f3', 't1']
    for item in linked['records']:
        record = item['record']
        if item['kind'] == 'frames':
            full = ledger.lookup(**item['read_full'])['items'][0]
            assert set(item['omitted_fields']) == {'rgba_sha256', 'encoded_sha256'}
            assert record == {k: v for k, v in full.items() if k not in item['omitted_fields']}
        else:
            assert record == ledger.lookup('transitions', ids=['t1'])['items'][0]
    assert ledger.summary() == raw
    assert compact_packet(data) == data


def test_exact_duplicate_routes_and_executed_prefix_have_one_copy():
    lookup = {'kind': 'decisions', 'ids': ['d2'], 'limit': 1}
    other = dict(lookup, ids=['d1'])
    row = {'id': 'd2', 'notes_read_full': lookup, 'prediction_read_full': lookup,
           'review_read_full': other, 'notes_characters': 322, 'outcome_review': {'outcome': 'uncertain'}}
    accepted = [{'action': {'id': 'operate', 'flag': True}, 'count': 1},
                {'action': {'id': 'wait'}, 'count': 4}]
    data = {'evidence_summary': {'latest_decisions': [row]},
            'immediate_comparison': {'accepted_action_runs': accepted},
            'previous_execution': {'executed_action_runs': deepcopy(accepted),
                                   'status': 'checkpoint', 'remaining_actions': [{'id': 'deferred'}]}}
    before = deepcopy(data)
    result = compact_packet(data)
    projected = result['evidence_summary']['latest_decisions'][0]
    assert projected['read_full'] == lookup and projected['read_full_for'] == ['notes', 'prediction']
    assert projected['review_read_full'] == other
    assert projected['outcome_review'] == row['outcome_review']
    assert result['previous_execution']['executed_action_runs_at'] == '/immediate_comparison/accepted_action_runs'
    assert result['immediate_comparison']['accepted_action_runs'] == accepted
    assert result['previous_execution']['remaining_actions'] == [{'id': 'deferred'}]
    assert data == before and compact_packet(result) == result
    data['previous_execution']['executed_action_runs'][0]['action']['flag'] = 1
    assert compact_packet(data)['previous_execution'] == data['previous_execution']


def test_context_fallback_keeps_compact_presentation_and_lookup_receipts(monkeypatch):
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
    adapter = CachedVisualDecisionAdapter(client, 'test-model', workflow='compact')
    adapter.decide(frame(), action_schema=ACTION_SCHEMA, goal='Observe.', evidence_ledger=ledger)
    assert len(seen) == 2 and len(client.calls) == 1
    assert seen[0]['response_shape'] == seen[1]['response_shape']
    assert seen[1] == compact_packet(seen[1])
    assert seen[-1]['belief_evidence']['omitted_ids'] == ['d1']
    assert adapter.last_receipt['metrics']['agent_memory_retrieval']['context_fallback'] is True


@pytest.mark.parametrize('extra', [{'reasoning': None}, {'actions': [{'id': 'UNAVAILABLE'}]},
                                  {'notes': None}])
def test_compact_still_rejects_invalid_fields_without_hidden_retry(extra):
    output = {'actions': [{'id': 'ACTION1'}], 'notes': '', 'reason': 'Inspect.'} | extra
    client = StructuredClient(json.dumps(output))
    adapter = CachedVisualDecisionAdapter(client, 'test-model', workflow='compact')
    with pytest.raises(VisualDecisionError):
        adapter.decide(frame(), action_schema=ACTION_SCHEMA, goal='Observe.')
    assert len(client.calls) == 1
    assert adapter.last_receipt['action_selected'] is False


def test_compact_prompt_inventory_is_editable_portable_and_snapshot_bound(tmp_path, monkeypatch):
    import pandora.visual_workflow as workflow
    from pandora.harness_packages import TEMPLATE_MODULES, PORTABLE_SETTINGS
    monkeypatch.setattr(templates, 'ROOT', tmp_path)
    source = tmp_path / 'pandora'
    source.mkdir()
    (source / 'visual_workflow.py').write_text(
        'COMPACT_SYSTEM_PROMPT = ' + repr(workflow.COMPACT_SYSTEM_PROMPT) + '\n'
        'COMPACT_EVIDENCE_PROMPT = ' + repr(workflow.COMPACT_EVIDENCE_PROMPT) + '\n'
        'messages = [{"role": "system", "content": COMPACT_EVIDENCE_PROMPT}]', encoding='utf-8')
    row = next(item for item in templates.inventory() if item['id'] == 'visual_workflow:COMPACT_SYSTEM_PROMPT')
    assert row['editable']
    assert 'visual_workflow' in TEMPLATE_MODULES and 'visual_trial_workflow' in PORTABLE_SETTINGS
    baseline = visual_system_prompt(evidence_enabled=True)
    templates.save_override(row['id'], 'Custom heading. ' + row['original'], row['source_hash'])
    snapshot = templates.load_snapshot()
    templates.save_override(row['id'], 'Later revision. ' + row['original'], row['source_hash'], expected_revision=1)
    with templates.snapshot_scope(snapshot):
        prompt = visual_system_prompt(workflow='compact', evidence_enabled=True)
        assert prompt.startswith('Custom heading. ') and 'Later revision.' not in prompt
        assert templates.compile_messages([{'role': 'system', 'content': prompt}])[0]['content'] == prompt
        assert visual_system_prompt(evidence_enabled=True) == baseline
    assert visual_system_prompt(workflow='compact').startswith('Later revision. ')
    evidence = next(item for item in templates.inventory() if item['id'] == 'visual_workflow:COMPACT_EVIDENCE_PROMPT')
    assert visual_system_prompt(workflow='compact', evidence_enabled=True).endswith(workflow.PREMISE_GUIDANCE)
    templates.save_override(evidence['id'], 'My evidence guidance.', evidence['source_hash'])
    assert visual_system_prompt(workflow='compact', evidence_enabled=True) == (
        visual_system_prompt(workflow='compact') + 'My evidence guidance.')
