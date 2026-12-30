"""One expression-only repair on synthetic observations; no models or games."""
from copy import deepcopy
import json
import threading

import pytest

from pandora.visual_decision import CachedVisualDecisionAdapter, VisualDecisionError
from pandora.visual_evidence import VisualEvidenceLedger
from test_visual_decision import ACTION_SCHEMA, frame
from test_visual_schema_correction import CycleClient


@pytest.fixture(autouse=True)
def templates(tmp_path, monkeypatch):
    monkeypatch.setattr('pandora.harness_templates.STORE', tmp_path / 'templates')


def case(kind='rehearsal', *, patch=None, finish='stop', expr='count'):
    source = {'actions': [{'id': 'ACTION1'}], 'notes': 'Keep these notes.',
              'reason': 'Count changed pixels between the public observations.'}
    assignment = {'question': 'How many pixels change?', 'actions': [{'id': 'ACTION1'}],
                  'expected': 'No pixels change.', 'max_actions': 1,
                  'measure': {'expr': expr, 'expected': 0}}
    if kind == 'prediction':
        source['prediction'] = {'expected': assignment['expected'], 'measure': assignment['measure']}
        path, replacement = '/prediction/measure/expr', 'count(a!=b)'
    elif kind == 'recall':
        source.update(actions=[], reason='Count pixels equal to themselves in the recorded frame.',
                      recall={'kind': 'inspect', 'operation': 'measure', 'ids': ['f1'], 'expr': expr})
        path, replacement = '/recall/expr', 'count(a==a)'
    else:
        source['rehearsal'] = [assignment] if kind == 'pool' else assignment
        path = '/rehearsal/0/measure/expr' if kind == 'pool' else '/rehearsal/measure/expr'
        replacement = 'count(a!=b)'
    client = CycleClient(source=source, finish=finish, patch=patch if patch is not None else {
        'corrections': [{'pointer': path, 'value': replacement}]})
    planner = CachedVisualDecisionAdapter(client, 'fixture', workflow='compact')
    if kind in ('rehearsal', 'pool'):
        planner.rehearsal_enabled = True
        planner.rehearsal_context = ({'capacity': {'maximum': 2, 'active': 0, 'available': 2}}
                                    if kind == 'pool' else {'status': {'status': 'idle'}})
    ledger = VisualEvidenceLedger()
    observation = frame()
    ledger.start(observation)
    return planner, client, ledger, observation, path


def decide(parts, cancel=None):
    planner, client, ledger, observation, _ = parts
    return planner.decide(observation, action_schema=ACTION_SCHEMA, goal='Inspect the panel.',
                          evidence_ledger=ledger, cancel=cancel)


def evidence_state(ledger):
    # Validation lazily creates an empty inspection helper; it commits no recipe.
    inspection = ledger.__dict__.get('_inspection')
    if inspection is not None:
        assert not inspection._recipes
    return deepcopy({key: value for key, value in ledger.__dict__.items() if key != '_inspection'})


@pytest.mark.parametrize('kind', ['rehearsal', 'pool', 'prediction', 'recall'])
def test_expression_repair_is_isolated_and_preserves_every_other_field(kind):
    parts = case(kind)
    planner, client, ledger, _, path = parts
    original, before = deepcopy(client.source), evidence_state(ledger)
    settings = deepcopy(client.sampling)
    result = decide(parts)
    expected = deepcopy(original)
    parent = expected
    pieces = path.strip('/').split('/')
    for part in pieces[:-1]:
        parent = parent[int(part)] if isinstance(parent, list) else parent[part]
    parent[pieces[-1]] = client.patch['corrections'][0]['value']
    assert result == expected and client.source == original
    assert evidence_state(ledger) == before
    assert client.modes == [(False, True), (True, False)]
    assert client.sampling == settings and client.enable_thinking is True
    packet = json.loads(client.calls[-1][1]['content'])
    assert [field['pointer'] for field in packet['fields']] == [path]
    assert all(isinstance(row['content'], str) for row in client.calls[-1])
    assert 'data:image' not in json.dumps(client.calls[-1])
    assert planner.last_receipt['schema_correction']['accepted'] is True
    assert planner.last_receipt['response_validation_before_correction']['validator'] == 'measure_expression'


@pytest.mark.parametrize('patch', [
    {'corrections': []},
    {'corrections': [{'pointer': '/rehearsal/measure/expr', 'value': 'count()'}]},
    {'corrections': [{'pointer': '/rehearsal/measure/expr', 'value': 'count'}]},
    {'corrections': [{'pointer': '/actions/0/id', 'value': 'ACTION6'}]},
    {'corrections': [{'pointer': '/rehearsal/measure/expected', 'value': 1}]},
])
def test_failed_or_unauthorized_patch_is_not_applied_or_repeated(patch):
    parts = case(patch=patch)
    planner, client, ledger, *_ = parts
    original, before = deepcopy(client.source), deepcopy(ledger.__dict__)
    for _ in range(2):
        with pytest.raises(VisualDecisionError):
            decide(parts)
        assert planner.last_receipt['action_selected'] is False
    assert client.modes == [(False, True), (True, False), (False, True)]
    assert client.source == original and ledger.__dict__ == before
    assert planner.last_receipt['schema_correction_skipped'] == 'identical_failed_response_and_schema'


@pytest.mark.parametrize('patch', [
    {'corrections': []},
    {'corrections': [{'pointer': '/rehearsal/measure/expr', 'value': "count(a=='#rrrrbbrr')"}]},
])
def test_failed_expression_recovery_changes_retry_context_without_seed_or_prefix_changes(patch):
    parts = case(expr="count(mask=='#rrrrbbrr')", patch=patch)
    planner, client, ledger, observation, path = parts
    before, settings = evidence_state(ledger), deepcopy(client.sampling)
    args = dict(action_schema=ACTION_SCHEMA, goal='Inspect the panel.', evidence_ledger=ledger)
    correction = ''
    for _ in range(2):
        with pytest.raises(VisualDecisionError) as failure:
            planner.decide(observation, correction=correction, **args)
        correction = str(failure.value)
        assert planner.last_receipt['action_selected'] is False
    # A fresh decision comes from the fake reasoner, never an automatic host rewrite.
    client.source['rehearsal']['measure']['expr'] = 'count(a!=b)'
    result = planner.decide(observation, correction=correction, **args)
    assert result['rehearsal']['measure']['expr'] == 'count(a!=b)'
    main_requests = [messages for messages, mode in zip(client.calls, client.modes) if not mode[0]]
    def packet(messages):
        content = messages[1]['content']
        text = content if isinstance(content, str) else content[0]['text']
        return json.JSONDecoder().raw_decode(text)[0]
    initial, second, third = map(packet, main_requests)
    assert 'correction_focus' not in initial
    assert second['correction_focus']['recovery'] == 'short_correction_failed'
    assert third['correction_focus']['recovery'] == 'repeated_rejected_response'
    for retry in (second, third):
        assert 'rejected_response' not in retry and retry['rejected_response_applied'] is False
        field = retry['correction_focus']['fields'][0]
        assert field['pointer'] == path and field['received_token'] == 'mask'
        assert field['syntax_issue'] == 'invalid_operand'
    if patch['corrections']:
        diagnostic = second['correction_focus']['correction_failure']
        assert diagnostic['category'] == 'semantic_violation' and diagnostic['pointer'] == path
        assert diagnostic['syntax_issue'] == 'invalid_color'
    assert main_requests[1] != main_requests[2]
    assert all(messages[0] == main_requests[0][0] for messages in main_requests)
    assert client.modes == [(False, True), (True, False), (False, True), (False, True)]
    assert client.sampling == settings and client.enable_thinking is True
    assert evidence_state(ledger) == before


@pytest.mark.parametrize('finish', ['length', None])
def test_incomplete_public_response_is_not_repaired(finish):
    parts = case(finish=finish)
    with pytest.raises(VisualDecisionError):
        decide(parts)
    assert parts[1].modes == [(False, True)]


def test_valid_measurement_does_not_add_a_model_call():
    parts = case(expr='count(a!=b)')
    assert decide(parts) == parts[1].source
    assert parts[1].modes == [(False, True)]


def test_syntax_patch_cannot_bypass_expected_type_validation():
    parts = case()
    parts[1].source['rehearsal']['measure']['expected'] = True
    with pytest.raises(VisualDecisionError):
        decide(parts)
    assert not parts[0].last_receipt['schema_correction']['accepted']
    assert parts[1].source['rehearsal']['measure']['expected'] is True


def test_repaired_inspection_still_rejects_unknown_frame_references():
    parts = case('recall')
    parts[1].source['recall']['ids'] = ['f999']
    before = evidence_state(parts[2])
    with pytest.raises(VisualDecisionError):
        decide(parts)
    assert not parts[0].last_receipt['action_selected'] and evidence_state(parts[2]) == before


def test_expression_repair_preserves_custom_schema_limits(monkeypatch):
    from pandora import harness_templates
    parts = case()
    def narrow(schema):
        result = deepcopy(schema)
        result['$defs']['rehearsal']['properties']['measure']['properties']['expr']['maxLength'] = 5
        return result
    monkeypatch.setattr(harness_templates, 'compile_schema', narrow)
    with pytest.raises(VisualDecisionError):
        decide(parts)
    assert not parts[0].last_receipt['schema_correction']['accepted']


def test_cancellation_during_correction_cannot_select_actions():
    parts = case()
    cancel = threading.Event()
    client = parts[1]
    stream = client.stream_structured_chat
    def cancelling(*args, **kwargs):
        yield from stream(*args, **kwargs)
        if 'corrections' in kwargs['response_schema'].get('properties', {}):
            cancel.set()
    client.stream_structured_chat = cancelling
    with pytest.raises(VisualDecisionError):
        decide(parts, cancel)
    assert cancel.is_set() and not parts[0].last_receipt['action_selected']
