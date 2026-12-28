"""Isolated enum correction still passes every visual execution gate."""
from copy import deepcopy
import json

import pytest

from pandora.conversation import LocalServiceError
from pandora.structured_response import public_response_diagnostic
from pandora.visual_decision import CachedVisualDecisionAdapter, VisualDecisionError
from pandora.visual_evidence import VisualEvidenceLedger
from test_visual_decision import Client, ACTION_SCHEMA, frame


class SchemaClient(Client):
    def __init__(self, *, patch=None, source=None, finish='stop'):
        super().__init__()
        self.source = source or {'actions': [{'id': 'ACTION1'}], 'notes': 'Existing notes.',
            'reason': 'Inspect the result.', 'belief_updates': [
                {'claim': 'The seam may be separated.', 'status': 'hypothesis', 'kind': 'hypothesis'}]}
        self.patch = patch if patch is not None else {
            'corrections': [{'pointer': '/belief_updates/0/kind', 'value': 'interpretation'}]}
        self.finish = finish
        self.modes = []

    def stream_structured_chat(self, model, messages, cancel, *, response_schema):
        correction = 'corrections' in response_schema.get('properties', {})
        self.calls.append(deepcopy(messages))
        self.modes.append((correction, self.enable_thinking))
        self.last_metrics = {'agent_provider_finish_reason': 'stop' if correction else self.finish,
            'agent_output_tokens': 10 if correction else 100, 'agent_total_seconds': .1 if correction else 2.}
        if not correction:
            raw = json.dumps(self.source)
            failure = LocalServiceError('Schema violation.', failure_kind='response_format')
            failure.public_response = raw
            failure.response_validation = public_response_diagnostic(raw, response_schema)
            raise failure
        yield json.dumps(self.patch)


@pytest.fixture(autouse=True)
def isolated_templates(tmp_path, monkeypatch):
    monkeypatch.setattr('pandora.harness_templates.STORE', tmp_path / 'templates')


def run(client, ledger=None):
    ledger = ledger or VisualEvidenceLedger()
    if ledger.summary().get('current_observation_id') is None:
        ledger.start(frame())
    adapter = CachedVisualDecisionAdapter(client, 'fixture', workflow='compact')
    result = adapter.decide(frame(), action_schema=ACTION_SCHEMA, goal='Inspect.', evidence_ledger=ledger)
    return adapter, result, ledger


def test_schema_enum_correction_uses_only_public_data_and_keeps_actions_exact():
    client = SchemaClient()
    original = deepcopy(client.source)
    adapter, decision, ledger = run(client)
    expected = deepcopy(original)
    expected['belief_updates'][0]['kind'] = 'interpretation'
    assert decision == expected and client.source == original
    assert client.modes == [(False, True), (True, False)]
    assert client.enable_thinking is True
    messages = client.calls[1]
    assert all(isinstance(row['content'], str) for row in messages)
    packet = json.loads(messages[1]['content'])
    assert set(packet) == {'fields', 'public_response'}
    assert json.loads(packet['public_response']) == original
    assert packet['fields'][0]['pointer'] == '/belief_updates/0/kind'
    assert packet['fields'][0]['enum_field_mismatch'] == {
        'value': 'hypothesis', 'valid_for_sibling_fields': ['status']}
    assert adapter.last_receipt['response_validation']['category'] == 'accepted_after_schema_correction'
    assert adapter.last_receipt['schema_correction']['accepted']
    assert adapter.last_receipt['metrics']['agent_output_tokens'] == 110
    assert adapter.last_receipt['metrics']['agent_total_seconds'] == pytest.approx(2.1)
    assert ledger.lookup('beliefs')['total'] == 0  # execution/commit is still the session's job


@pytest.mark.parametrize('patch', [
    {'corrections': []},
    {'corrections': [{'pointer': '/actions/0/id', 'value': 'ACTION6'}]},
    {'corrections': [{'pointer': '/belief_updates/0/kind', 'value': 'unlisted'}]},
])
def test_failed_or_abstained_correction_leaves_output_rejected_and_does_not_repeat(patch):
    client = SchemaClient(patch=patch)
    ledger = VisualEvidenceLedger(); ledger.start(frame())
    before = deepcopy(ledger.summary())
    adapter = CachedVisualDecisionAdapter(client, 'fixture', workflow='compact')
    for _ in range(2):
        with pytest.raises(VisualDecisionError):
            adapter.decide(frame(), action_schema=ACTION_SCHEMA, goal='Inspect.', evidence_ledger=ledger)
        assert not adapter.last_receipt['action_selected']
    assert client.modes == [(False, True), (True, False), (False, True)]
    assert adapter.last_receipt['schema_correction_skipped'] == 'identical_failed_response_and_schema'
    assert ledger.summary() == before


def test_corrected_enum_still_fails_unknown_evidence_reference():
    client = SchemaClient()
    client.source['belief_updates'][0]['support'] = ['f999']
    ledger = VisualEvidenceLedger(); ledger.start(frame())
    before = deepcopy(ledger.summary())
    adapter = CachedVisualDecisionAdapter(client, 'fixture', workflow='compact')
    with pytest.raises(VisualDecisionError):
        adapter.decide(frame(), action_schema=ACTION_SCHEMA, goal='Inspect.', evidence_ledger=ledger)
    assert adapter.last_receipt['schema_correction']['accepted']  # enum/schema only
    assert not adapter.last_receipt['action_selected']  # reference checks still reject
    assert ledger.summary() == before


def test_unknown_belief_id_enum_is_not_replaced_by_isolated_correction():
    client = SchemaClient()
    client.source['belief_updates'][0]['id'] = 'b999'
    ledger = VisualEvidenceLedger(); ledger.start(frame())
    ledger.begin_decision('', belief_updates=[{'claim': 'Existing claim.', 'status': 'hypothesis'}])
    adapter = CachedVisualDecisionAdapter(client, 'fixture', workflow='compact')
    with pytest.raises(VisualDecisionError):
        adapter.decide(frame(), action_schema=ACTION_SCHEMA, goal='Inspect.', evidence_ledger=ledger)
    assert client.modes == [(False, True)]
    assert not adapter.last_receipt['action_selected']


def test_correction_respects_effective_narrowed_schema(monkeypatch):
    def narrow(schema):
        result = deepcopy(schema)
        result['$defs']['belief_create']['properties']['kind']['enum'] = ['observation']
        return result
    monkeypatch.setattr('pandora.harness_templates.compile_schema', narrow)
    client = SchemaClient()  # proposes interpretation, disallowed by the override
    with pytest.raises(VisualDecisionError):
        run(client)
    assert client.modes == [(False, True), (True, False)]
    packet = json.loads(client.calls[1][1]['content'])
    assert packet['fields'][0]['allowed_values'] == ['observation']


@pytest.mark.parametrize('finish', ['length', None])
def test_incomplete_original_response_never_gets_schema_correction(finish):
    client = SchemaClient(finish=finish)
    with pytest.raises(VisualDecisionError):
        run(client)
    assert client.modes == [(False, True)]


class CycleClient(SchemaClient):
    def stream_structured_chat(self, model, messages, cancel, *, response_schema):
        if 'corrections' in response_schema.get('properties', {}):
            yield from super().stream_structured_chat(model, messages, cancel, response_schema=response_schema)
            return
        self.calls.append(deepcopy(messages))
        self.modes.append((False, self.enable_thinking))
        self.last_metrics = {'agent_provider_finish_reason': self.finish, 'agent_output_tokens': 100}
        yield json.dumps(self.source)


def placement_case(**fields):
    ledger = VisualEvidenceLedger()
    ledger.start(frame())
    ledger.begin_decision('', belief_updates=[
        {'claim': 'First premise.', 'status': 'supported', 'support': ['o1']},
        {'claim': 'Second premise.', 'status': 'hypothesis'}])
    ledger.begin_decision('', belief_updates=[
        {'claim': 'Earlier finding.', 'status': 'supported', 'support': ['f1'], 'depends_on': ['b1']}])
    source = {'actions': [{'id': 'ACTION1'}], 'notes': 'Keep these exact notes.', 'reason': 'Inspect.',
              'belief_updates': [dict(claim='A finding.', status='hypothesis', **fields)]}
    return ledger, source


CONFIRM = {'corrections': [{'pointer': '/belief_updates', 'value': 'confirm'}]}


@pytest.mark.parametrize('row', [
    {'id': 'b2', 'status': 'retired'},
    {'id': 'b2', 'status': 'supported', 'confidence': .7, 'support': ['o1'], 'counter': []},
    {'id': 'b2', 'claim': 'Second premise.', 'status': 'hypothesis', 'revision': 1},
])
def test_revision_requires_model_confirmation_of_exact_public_record(row):
    ledger, source = placement_case()
    source['belief_updates'] = [row]
    original = deepcopy(source)
    before = deepcopy(ledger._rows)
    client = SchemaClient(source=source, patch=CONFIRM)
    _, decision, _ = run(client, ledger)
    expected = dict(row, claim='Second premise.')
    expected.pop('revision', None)
    assert decision == dict(original, belief_updates=[expected])
    assert ledger._rows == before and client.source == original
    assert client.modes == [(False, True), (True, False)]
    packet = json.loads(client.calls[-1][1]['content'])
    assert packet['moves'][0]['current_claim'] == 'Second premise.'
    assert packet['moves'][0]['current_revision'] == 1
    assert packet['moves'][0]['submitted'] == row
    assert 'Keep these exact notes.' not in str(packet) and 'actions' not in packet


@pytest.mark.parametrize('row', [
    {'id': 'b2'}, {'id': 'b2', 'claim': '', 'status': 'supported', 'revision': 1},
    {'id': 'b2', 'status': 'hypothesis', 'revision': True},
    {'id': 'b2', 'status': 'hypothesis', 'revision': 2},
    {'id': 'b2', 'status': 'supported', 'support': ['o999']},
    {'id': 'b2', 'status': 'supported', 'kind': 'plan'},
    {'id': 'b2', 'status': 'supported', 'alias': 'new'},
    {'id': 'b2', 'status': 'supported', 'revision': 1, 'claim': 'Changed.'},
    {'id': 'b999', 'status': 'hypothesis'}, {'status': 'retired'},
])
def test_revision_cannot_guess_an_id_claim_status_or_clear_unknown_fields(row):
    ledger, source = placement_case()
    source['belief_updates'] = [row]
    before = deepcopy(ledger._rows)
    client = SchemaClient(source=source, patch=CONFIRM)
    with pytest.raises(VisualDecisionError):
        run(client, ledger)
    assert client.modes == [(False, True)] and ledger._rows == before


def test_revision_changed_while_confirming_invalidates_proposal():
    ledger, source = placement_case()
    source['belief_updates'] = [{'id': 'b2', 'status': 'retired'}]
    class ConcurrentClient(SchemaClient):
        def stream_structured_chat(self, *args, **kwargs):
            yield from super().stream_structured_chat(*args, **kwargs)
            ledger.begin_decision('', belief_updates=[{
                'id': 'b2', 'claim': 'Second premise.', 'status': 'supported'}])
    client = ConcurrentClient(source=source, patch=CONFIRM)
    with pytest.raises(VisualDecisionError):
        run(client, ledger)
    assert ledger.lookup('beliefs', ids=['b2'])['items'][0]['status'] == 'supported'
    assert client.modes == [(False, True), (True, False)]
    assert not client.last_metrics['agent_schema_correction']['accepted']


@pytest.mark.parametrize('client_cls', [SchemaClient, CycleClient])
def test_alias_marker_gets_one_small_confirmation_with_unchanged_references(client_cls):
    ledger, source = placement_case(alias='@new_claim', support=['o1'])
    source['belief_updates'].append({'alias': 'next_claim', 'claim': 'A consequence.',
        'status': 'hypothesis', 'depends_on': ['@new_claim']})
    source['prediction'] = {'expected': 'An observable change.', 'depends_on': ['@new_claim']}
    before = deepcopy(ledger._rows)
    client = client_cls(source=source, patch=CONFIRM)
    adapter, result, _ = run(client, ledger)
    expected = deepcopy(source)
    expected['belief_updates'][0]['alias'] = 'new_claim'
    assert result == expected and ledger._rows == before
    assert client.source == source and client.modes == [(False, True), (True, False)]
    assert 'bare alias' in client.calls[-1][0]['content']
    packet = json.loads(client.calls[-1][1]['content'])
    assert set(packet) == {'fields', 'moves'}
    assert packet['moves'] == [{'row': 0, 'from_alias': '@new_claim', 'to_alias': 'new_claim',
                               'effect': 'declaration only; references stay unchanged'}]
    assert all(isinstance(row['content'], str) for row in client.calls[-1])
    assert 'Keep these exact notes.' not in str(client.calls[-1])
    assert adapter.last_receipt['schema_correction']['accepted']


@pytest.mark.parametrize('fields', [
    {'alias': '@@name'}, {'alias': '@bad name'}, {'alias': '@b1'},
    {'alias': '@new_claim', 'id': 'b1'}, {'alias': '@new_claim', 'support': ['f999']},
    {'alias': '@new_claim', 'depends_on': ['@missing']},
    {'alias': '@new_claim', 'depends_on': ['@new_claim']},
])
def test_alias_confirmation_does_not_guess_or_bypass_references(fields):
    ledger, source = placement_case(**fields)
    before = deepcopy(ledger._rows)
    client = SchemaClient(source=source, patch=CONFIRM)
    with pytest.raises(VisualDecisionError):
        run(client, ledger)
    assert client.modes == [(False, True)] and ledger._rows == before


@pytest.mark.parametrize('second_alias', ['new_claim', '@new_claim'])
def test_colliding_alias_declarations_are_never_offered_for_confirmation(second_alias):
    ledger, source = placement_case(alias='@new_claim')
    source['belief_updates'].append({'alias': second_alias, 'claim': 'Other claim.', 'status': 'hypothesis'})
    client = SchemaClient(source=source, patch=CONFIRM)
    with pytest.raises(VisualDecisionError):
        run(client, ledger)
    assert client.modes == [(False, True)]


@pytest.mark.parametrize('patch', [
    {'corrections': []},
    {'corrections': [{'pointer': '/belief_updates/0/alias', 'value': 'different'}]},
])
def test_alias_confirmation_cannot_rename_or_repeat_failed_correction(patch):
    ledger, source = placement_case(alias='@new_claim')
    client = SchemaClient(source=source, patch=patch)
    adapter = CachedVisualDecisionAdapter(client, 'fixture', workflow='compact')
    before = deepcopy(ledger._rows)
    for _ in range(2):
        with pytest.raises(VisualDecisionError):
            adapter.decide(frame(), action_schema=ACTION_SCHEMA, goal='Inspect.', evidence_ledger=ledger)
    assert ledger._rows == before
    assert client.modes == [(False, True), (True, False), (False, True)]


def test_incomplete_original_alias_response_never_gets_confirmation():
    ledger, source = placement_case(alias='@new_claim')
    for finish in ('length', None):
        client = SchemaClient(source=source, finish=finish, patch=CONFIRM)
        with pytest.raises(VisualDecisionError):
            run(client, ledger)
        assert client.modes == [(False, True)]


@pytest.mark.parametrize('client_cls', [SchemaClient, CycleClient])
def test_confirm_misplaced_premise_once_before_any_action_or_commit(client_cls):
    ledger, source = placement_case(support=['o1', 'b1', 'f1'])
    before = deepcopy(ledger._rows)
    client = client_cls(source=source, patch=CONFIRM)
    adapter, decision, _ = run(client, ledger)
    expected = deepcopy(source)
    expected['belief_updates'][0].update(support=['o1', 'f1'], depends_on=['b1'])
    assert decision == expected and before == ledger._rows
    assert client.modes == [(False, True), (True, False)]
    assert adapter.last_receipt['schema_correction']['mode'] == 'confirm_placement'
    assert adapter.last_receipt['metrics']['agent_output_tokens'] == 110
    packet = json.loads(client.calls[-1][1]['content'])
    assert set(packet) == {'fields', 'moves'} and packet['moves'][0]['to_depends_on'] == ['b1']
    assert 'Keep these exact notes.' not in str(client.calls[-1])


def test_confirmed_move_retains_omitted_dependencies_and_inherited_evidence():
    ledger, source = placement_case(id='b3', support=['b2'])
    _, decision, _ = run(SchemaClient(source=source, patch=CONFIRM), ledger)
    [row] = ledger.validate_belief_updates(decision['belief_updates'])
    assert row['depends_on'] == ['b1', 'b2'] and row['support'] == ['f1']
    assert 'support' not in decision['belief_updates'][0]


def test_confirm_only_new_name_as_alias_and_leave_other_fields_intact():
    ledger, source = placement_case(id='fresh_label', support=['o1'])
    _, decision, _ = run(SchemaClient(source=source, patch=CONFIRM), ledger)
    expected = deepcopy(source)
    del expected['belief_updates'][0]['id']
    expected['belief_updates'][0]['alias'] = 'fresh_label'
    assert decision == expected


@pytest.mark.parametrize('fields', [
    {'id': 'b999'}, {'id': 'b_1'}, {'id': 't23'}, {'id': '@new'}, {'id': 'other', 'alias': 'second'},
    {'support': ['b1:r1']}, {'support': ['b999']}, {'support': ['b1', 'o999']},
    {'counter': ['b1']}, {'support': ['b1'], 'depends_on': []},
    {'id': 'b1', 'support': ['b1']}, {'id': 'b1', 'support': ['b3']},
])
def test_unknown_counter_cycle_and_ambiguous_placement_never_offered(fields):
    ledger, source = placement_case(**fields)
    client = SchemaClient(source=source, patch=CONFIRM)
    before = deepcopy(ledger._rows)
    with pytest.raises(VisualDecisionError):
        run(client, ledger)
    assert before == ledger._rows and len(client.calls) == 1


@pytest.mark.parametrize('patch', [
    {'corrections': []},
    {'corrections': [{'pointer': '/actions', 'value': 'confirm'}]},
    {'corrections': [{'pointer': '/belief_updates', 'value': 'b2'}]},
    {'corrections': CONFIRM['corrections'] * 2},
])
def test_only_exact_confirmation_authorizes_prevalidated_group(patch):
    ledger, source = placement_case(support=['b1'])
    client = SchemaClient(source=source, patch=patch)
    before = deepcopy(ledger._rows)
    with pytest.raises(VisualDecisionError):
        run(client, ledger)
    assert before == ledger._rows and client.modes == [(False, True), (True, False)]


def test_citation_diagnostic_reports_only_offending_indices_and_relevant_lookup():
    from pandora.visual_evidence import EvidenceReferenceError
    ledger, source = placement_case(support=['o1', 'f99', 'd1', 'b1', 'f1'])
    with pytest.raises(EvidenceReferenceError) as caught:
        ledger.validate_belief_updates(source['belief_updates'])
    detail = caught.value.diagnostic
    assert detail['invalid_ids'] == ['f99', 'b1'] and detail['invalid_indices'] == [1, 3]
    assert detail['available_ids'] == ['f1'] and detail['lookup']['kind'] == 'frames'


def cyclic_update():
    return {'actions': [{'id': 'ACTION1'}], 'notes': 'Two tentative claims.', 'reason': 'Inspect.',
            'prediction': {'expected': 'A change.', 'depends_on': ['@first']},
            'belief_updates': [
                {'alias': 'first', 'claim': 'First.', 'status': 'hypothesis', 'depends_on': ['@second']},
                {'alias': 'second', 'claim': 'Second.', 'status': 'hypothesis', 'depends_on': ['@first']}]}


def test_model_can_withdraw_only_a_new_cycle_edge_before_regular_validation():
    source = cyclic_update()
    pointer = '/belief_updates/1/depends_on/0'
    client = CycleClient(source=source, patch={'corrections': [{'pointer': pointer, 'value': 'withdraw'}]})
    adapter, result, ledger = run(client)
    expected = deepcopy(source)
    expected['belief_updates'][1]['depends_on'] = []
    assert result == expected and source == cyclic_update()
    assert ledger.lookup('beliefs')['total'] == 0
    assert client.modes == [(False, True), (True, False)]
    assert all(isinstance(message['content'], str) for message in client.calls[1])
    packet = json.loads(client.calls[1][1]['content'])
    assert packet['cycle'] == ['@first', '@second', '@first']
    assert adapter.last_receipt['schema_correction']['withdrawn_pointer'] == pointer
    assert adapter.last_receipt['metrics']['agent_output_tokens'] == 110


@pytest.mark.parametrize('changes', [
    [], [{'pointer': '/actions/0/id', 'value': 'withdraw'}],
    [{'pointer': '/prediction/depends_on/0', 'value': 'withdraw'}],
    [{'pointer': '/belief_updates/1/depends_on/0', 'value': '@new'}],
    [{'pointer': f'/belief_updates/{i}/depends_on/0', 'value': 'withdraw'} for i in (0, 1)]])
def test_unsafe_or_abstained_dependency_correction_is_atomic_and_never_retried(changes):
    client = CycleClient(source=cyclic_update(), patch={'corrections': changes})
    ledger = VisualEvidenceLedger(); ledger.start(frame())
    before = deepcopy(ledger._rows)
    adapter = CachedVisualDecisionAdapter(client, 'fixture')
    for _ in range(2):
        with pytest.raises(VisualDecisionError, match='cycle'):
            adapter.decide(frame(), action_schema=ACTION_SCHEMA, goal='Inspect.', evidence_ledger=ledger)
        assert not adapter.last_receipt['action_selected'] and ledger._rows == before
    assert client.modes == [(False, True), (True, False), (False, True)]


def test_dependency_diagnostic_preserves_existing_links_and_excludes_unrelated_new_edges():
    ledger = VisualEvidenceLedger(); ledger.start(frame())
    row = {'claim': 'Proposed premise.', 'status': 'hypothesis'}
    ledger.begin_decision('', belief_updates=[row, row, row])
    ledger.begin_decision('', belief_updates=[dict(row, id='b1', depends_on=['b2'])])
    before = deepcopy(ledger._rows)
    with pytest.raises(ValueError, match='cycle') as caught:
        ledger.validate_belief_updates([dict(row, id='b1', depends_on=['b2']),
            dict(row, id='b2', depends_on=['b3', 'b1'])])
    diagnostic = caught.value.diagnostic
    assert diagnostic['category'] == 'dependency_cycle'
    assert diagnostic['cycle'] in (['b1', 'b2', 'b1'], ['b2', 'b1', 'b2'])
    assert diagnostic['proposed_edges'] == [['belief_updates', 1, 'depends_on', 1]]
    assert ledger._rows == before


def test_dependency_correction_cannot_chain_after_enum_repair():
    source = cyclic_update()
    source['belief_updates'][0]['kind'] = 'hypothesis'
    client = SchemaClient(source=source)
    with pytest.raises(VisualDecisionError, match='cycle'):
        run(client)
    assert client.modes == [(False, True), (True, False)]


def test_ambiguous_ledger_row_fails_closed_with_field_guidance():
    source = cyclic_update()
    source['belief_updates'] = [{'id': '@new', 'claim': 'Proposed.', 'status': 'hypothesis'}]
    client = SchemaClient(source=source)
    with pytest.raises(VisualDecisionError, match='@alias is for depends_on'):
        run(client)
    assert client.modes == [(False, True)]


@pytest.mark.parametrize('failure', ['second_cycle', 'unknown_prediction', 'invalid_action', 'incomplete'])
def test_dependency_correction_never_bypasses_other_checks(failure):
    source = cyclic_update()
    if failure == 'second_cycle':
        source['belief_updates'].extend([
            {'alias': 'c', 'claim': 'Third.', 'status': 'hypothesis', 'depends_on': ['@d']},
            {'alias': 'd', 'claim': 'Fourth.', 'status': 'hypothesis', 'depends_on': ['@c']}])
    elif failure == 'unknown_prediction':
        source['prediction']['depends_on'] = ['@unknown']
    elif failure == 'invalid_action':
        source['actions'][0]['id'] = 'UNAVAILABLE'
    client = CycleClient(source=source, finish='length' if failure == 'incomplete' else 'stop',
        patch={'corrections': [{'pointer': '/belief_updates/0/depends_on/0', 'value': 'withdraw'}]})
    ledger = VisualEvidenceLedger(); ledger.start(frame())
    before = deepcopy(ledger._rows)
    with pytest.raises(VisualDecisionError):
        run(client, ledger)
    assert ledger._rows == before
    assert len(client.calls) == (1 if failure in ('invalid_action', 'incomplete') else 2)
