"""Focused schema diagnostics/repair checks with fake transports only."""
import hashlib
import json
from threading import Event

import pytest

from pandora.conversation import LocalServiceError
from pandora.structured_json import StructuredJSONError, parse_structured_json
from pandora.structured_response import (can_repair_format, public_response_diagnostic,
                                         repair_structured_response, schema_diagnostics)
from tests.test_strata_tools import FakeClient, MODEL, MESSAGES


SCHEMA = {'type': 'object', 'properties': {
    'action': {'type': 'string', 'enum': ['read_self']},
    'parameters': {'type': 'object', 'properties': {'section': {'type': 'string'}},
                   'required': ['section'], 'additionalProperties': False}},
    'required': ['action', 'parameters'], 'additionalProperties': False}
MISSING_COMMA = '{"action":"read_self" "parameters":{"section":"skills"}}'
GOOD = '{"action":"read_self","parameters":{"section":"skills"}}'


def test_invalid_revision_id_does_not_suggest_creating_a_duplicate():
    create = {'type': 'object', 'properties': {'label': {'type': 'string'}},
              'required': ['label'], 'additionalProperties': False}
    revise = dict(create, required=['label', 'id'],
                  properties=dict(create['properties'], id={'enum': ['b1', 'b2']}))
    schema = {'anyOf': [create, revise]}
    invalid = {'label': 'Existing record', 'id': '@alias'}
    error = schema_diagnostics(invalid, schema)
    assert error['pointer'] == '/id' and error['allowed_values'] == ['b1', 'b2']
    assert 'extra_fields' not in error and invalid['id'] == '@alias'
    assert schema_diagnostics(dict(invalid, id='b1'), schema) is None


@pytest.mark.parametrize('selector', [{'type': 'string', 'enum': ['b1', 'b2']}, {'const': 'b1'}])
def test_known_required_selector_focuses_missing_fields_in_incomplete_record(selector):
    create = {'type': 'object', 'additionalProperties': False, 'required': ['label'],
              'properties': {'label': {'type': 'string'}, 'alias': {'type': 'string'}}}
    update = dict(create, required=['label', 'id'],
                  properties={'label': {'type': 'string'}, 'id': {'$ref': '#/$defs/id'}})
    schema = {'$defs': {'update': update, 'id': selector}, 'type': 'array',
              'items': {'anyOf': [create, {'$ref': '#/$defs/update'}]}}
    rejected = [{'id': 'b1'}]
    error = schema_diagnostics(rejected, schema)
    assert [(e['pointer'], e['validator'], e['missing_fields']) for e in error['errors']] == [
        ('/0', 'required', ['label'])]
    assert rejected == [{'id': 'b1'}]
    assert schema_diagnostics([{'id': 'b1', 'label': 'Existing'}], schema) is None
    for row in ({}, {'id': 'unknown'}, {'id': 'b1', 'alias': 'new'}, {'id': 'b1', 'extra': True}):
        assert schema_diagnostics([row], schema)['validator'] == 'anyOf'


def test_partial_union_does_not_guess_from_optional_shared_or_syntax_only_selectors():
    base = {'type': 'object', 'additionalProperties': False, 'required': ['label'],
            'properties': {'label': {'type': 'string'}}}
    tagged = dict(base, properties=dict(base['properties'], id={'enum': ['b1']}))
    required = dict(tagged, required=['label', 'id'])
    syntax = dict(required, properties=dict(base['properties'], id={'type': 'string', 'pattern': '^b[0-9]+$'}))
    for branches in ([base, tagged], [tagged, required], [base, syntax]):
        assert schema_diagnostics({'id': 'b1'}, {'anyOf': branches})['validator'] == 'anyOf'
    assert schema_diagnostics({'id': 'b1'}, {'oneOf': [base, required]})['validator'] == 'oneOf'


def test_closed_union_feedback_uses_only_unambiguous_declared_tags():
    base = {'type': 'object', 'additionalProperties': False, 'required': ['items'],
            'properties': {'mode': {'$ref': '#/$defs/mode'}, 'items': {'type': 'array', 'minItems': 1}}}
    other = dict(base, required=['items', 'mode'], properties={
        'mode': {'const': 'review'}, 'items': {'type': 'array', 'maxItems': 0}})
    schema = {'$defs': {'mode': {'enum': ['auto', 'review']}}, 'anyOf': [other, base]}
    error = schema_diagnostics({'mode': 'auto', 'items': []}, schema)
    assert [(e['pointer'], e['validator']) for e in error['errors']] == [('/items', 'minItems')]
    assert schema_diagnostics({'mode': 'review', 'items': []}, schema) is None
    for mode in ('unsupported', 'review'):
        # Invalid selectors and overlapping selectors both stay ambiguous.
        assert schema_diagnostics({'mode': mode, 'items': False}, schema)['validator'] == 'anyOf'


def test_exclusive_operation_focuses_on_bad_arguments_only_for_an_identified_operation():
    variants = [{'type': 'object', 'properties': {'kind': {'const': str(i)}},
                 'required': ['kind'], 'additionalProperties': False} for i in range(10)]
    schema = {'type': 'array', 'items': {'oneOf': variants}}
    rejected = [{'kind': '9', 'count': 3}]
    error = schema_diagnostics(rejected, schema)
    assert error['validator'] == 'additionalProperties' and error['extra_fields'] == ['count']
    assert error['pointer'] == '/0' and error['schema_path'] == ['items', 'oneOf', 9, 'additionalProperties']
    assert len(error['errors']) == 1 and not error['more_errors']
    assert schema_diagnostics([{'kind': 'missing'}], schema)['validator'] == 'oneOf'
    assert schema_diagnostics([{'kind': '9'}], schema) is None
    # Multiple matching branches are still a oneOf error, even for a known tag.
    variants.append(variants[-1])
    assert schema_diagnostics([{'kind': '9'}], schema)['validator'] == 'oneOf'
    assert schema_diagnostics(rejected, schema)['validator'] == 'oneOf'
    assert rejected == [{'kind': '9', 'count': 3}]


def test_field_length_measured_only_on_failure():
    schema = {'type': 'object', 'properties': {'body': {'type': 'string', 'maxLength': 4}}}
    assert schema_diagnostics({'body': 'okay'}, schema) is None
    detail = schema_diagnostics({'body': 'whole sentence'}, schema)
    assert detail['pointer'] == '/body' and detail['constraint'] == 4
    assert detail['received_characters'] == len('whole sentence')
    assert 'whole sentence' not in json.dumps(detail)


def test_syntax_diagnostics_point_to_original_text_without_response_excerpt():
    raw = '{\n  "secret":"public but not included in error"\n  "other":1\n}'
    with pytest.raises(StructuredJSONError) as caught:
        parse_structured_json(raw)
    d = caught.value.diagnostic
    assert (d['line'], d['column']) == (3, 3)
    assert d['offset'] == raw.index('"other"')
    assert 'public but' not in json.dumps(d)


def test_diagnostics_distinguish_optional_fields_from_missing_required_and_extra():
    value = {'action': 'read_self', 'parameters': {'extra': 'untrusted content'}}
    detail = schema_diagnostics(value, SCHEMA)
    assert detail['phase'] == 'schema'
    errors = detail['errors']
    assert any(row.get('missing_fields') == ['section'] and row['pointer'] == '/parameters' for row in errors)
    assert any(row.get('extra_fields') == ['extra'] for row in errors)
    assert 'untrusted content' not in json.dumps(detail)
    assert schema_diagnostics(json.loads(GOOD), SCHEMA) is None
    optional = {'type': 'object', 'properties': {'optional': {'type': 'string'}}}
    assert schema_diagnostics({}, optional) is None


def test_wrong_sibling_enum_is_explained_without_choosing_a_replacement():
    from copy import deepcopy
    from pandora.visual_decision import BELIEF_UPDATES_SCHEMA
    schema = {'type': 'object', 'properties': {'belief_updates': BELIEF_UPDATES_SCHEMA}}
    value = {'belief_updates': [{'claim': 'A proposed next step.', 'kind': 'plan', 'status': 'plan'}]}
    before = deepcopy(value)
    detail = schema_diagnostics(value, schema)
    assert detail['pointer'] == '/belief_updates/0/status'
    assert detail['enum_field_mismatch'] == {'value': 'plan', 'valid_for_sibling_fields': ['kind']}
    assert detail['allowed_values'] == ['hypothesis', 'supported', 'contradicted', 'retired']
    assert detail['recovery'] == 'model_correction_required'
    assert detail['repair_scope'] == 'punctuation_only' and detail['repairable'] is False
    assert value == before  # Host never invents an evidence assessment.
    value['belief_updates'][0]['status'] = 'PRIVATE unmatched generated text'
    unknown = schema_diagnostics(value, schema)
    assert 'enum_field_mismatch' not in unknown
    assert 'PRIVATE' not in json.dumps(unknown)


def test_nullable_object_error_focuses_on_bad_property_without_null_branch_noise():
    from copy import deepcopy
    schema = {'type': 'object', 'properties': {'review': {'anyOf': [
        {'type': 'object', 'properties': {'explanation': {'type': 'string'}}},
        {'type': 'null'}]}}}
    value = {'review': {'explanation': ['PRIVATE rejected content']}}
    before = deepcopy(value)
    detail = schema_diagnostics(value, schema)
    assert detail['pointer'] == '/review/explanation'
    assert detail['expected_type'] == 'string' and detail['received_type'] == 'array'
    assert len(detail['errors']) == 1 and 'PRIVATE' not in json.dumps(detail)
    assert detail['repairable'] is False and value == before


def test_nullable_union_keeps_alternatives_when_value_matches_neither_type():
    schema = {'anyOf': [{'type': 'object'}, {'type': 'null'}]}
    detail = schema_diagnostics('PRIVATE rejected content', schema)
    assert detail['validator'] == 'anyOf'
    errors = [row for row in detail['errors'] if row['validator'] == 'type']
    assert {row['expected_type'] for row in errors} == {'object', 'null'}
    assert all(row['received_type'] == 'string' for row in errors)
    assert 'PRIVATE' not in json.dumps(detail)


@pytest.mark.parametrize('value,received', [(None, 'null'), (False, 'boolean'), (5, 'integer'), ({}, 'object')])
def test_type_diagnostic_reports_structure_without_coercing(value, received):
    detail = schema_diagnostics(value, {'type': 'string'})
    assert detail['received_type'] == received and detail['expected_type'] == 'string'
    assert detail['recovery'] == 'model_correction_required'


def test_provider_enum_retry_focus_retains_exact_failed_field_and_game_state():
    from copy import deepcopy
    from pandora.visual_decision import CachedVisualDecisionAdapter, VisualDecisionError
    from pandora.visual_evidence import VisualEvidenceLedger
    from tests.test_visual_decision import frame, ACTION_SCHEMA
    from tests.test_strata_tools import delta
    raw = {'actions': [{'id': 'ACTION1'}], 'notes': '', 'reason': 'Inspect.', 'belief_updates': [
        {'claim': 'First proposed observation.', 'status': 'hypothesis'},
        {'claim': 'Second proposed observation.', 'status': 'hypothesis'},
        {'claim': 'A proposed next step.', 'kind': 'plan', 'status': 'plan'}]}
    client = FakeClient(events=[delta(json.dumps(raw), finish='stop'), '[DONE]'])
    planner = CachedVisualDecisionAdapter(client, MODEL)
    observation = frame(); ledger = VisualEvidenceLedger(); ledger.start(observation)
    before = deepcopy(ledger._rows)
    with pytest.raises(VisualDecisionError) as caught:
        planner.decide(observation, action_schema=ACTION_SCHEMA, goal='Inspect.', evidence_ledger=ledger)
    assert ledger._rows == before and planner.last_receipt['action_selected'] is False
    fixed = deepcopy(raw); fixed['belief_updates'][2]['status'] = 'hypothesis'
    client.events = [delta(json.dumps(fixed), finish='stop'), '[DONE]']
    result = planner.decide(observation, action_schema=ACTION_SCHEMA, goal='Inspect.', evidence_ledger=ledger, correction=str(caught.value))
    assert result['actions'] == raw['actions']
    packet = json.loads(client.requests[-1][1]['messages'][1]['content'][0]['text'].split('\n', 1)[0])
    focus = packet['correction_focus']['fields'][0]
    assert focus['pointer'] == '/belief_updates/2/status'
    assert focus['enum_field_mismatch']['valid_for_sibling_fields'] == ['kind']
    assert 'schema_path' not in packet['previous_output_error']
    assert 'schema_path' in str(caught.value)
    assert packet['rejected_response_applied'] is False
    assert ledger._rows == before  # The decision adapter never commits/executed actions.


def test_unbuffered_provider_gets_the_same_enum_field_diagnostic():
    from pandora.visual_decision import CachedVisualDecisionAdapter, VisualDecisionError
    from pandora.visual_evidence import VisualEvidenceLedger
    from tests.test_visual_decision import Client, frame, ACTION_SCHEMA
    raw = {'actions': [], 'notes': '', 'reason': 'Review.', 'belief_updates': [
        {'claim': 'A proposed next step.', 'status': 'plan'}]}
    observation = frame(); ledger = VisualEvidenceLedger(); ledger.start(observation)
    planner = CachedVisualDecisionAdapter(Client(json.dumps(raw)), 'test-model')
    with pytest.raises(VisualDecisionError):
        planner.decide(observation, action_schema=ACTION_SCHEMA, goal='Inspect.', evidence_ledger=ledger)
    assert planner.last_receipt['response_validation']['enum_field_mismatch']['valid_for_sibling_fields'] == ['kind']
    assert planner.last_receipt['action_selected'] is False


@pytest.mark.parametrize('raw', [MISSING_COMMA, '{"action" "read_self","parameters":{"section":"skills"}}'])
def test_separator_repair_is_text_only_no_thinking_and_preserves_values(raw):
    from pandora.agent_runtime import planning_reasoning
    client = FakeClient(GOOD, supports_images=False)
    client.last_metrics = {'agent_output_tokens': 100, 'agent_total_seconds': 20.}
    with planning_reasoning(True):
        value = repair_structured_response(client, MODEL, raw, SCHEMA, Event())
    assert value == json.loads(GOOD)
    assert len(client.requests) == 1
    body = client.requests[0][1]
    assert body['chat_template_kwargs']['enable_thinking'] is False
    assert body['reasoning_effort'] == 'none'
    assert all(isinstance(row['content'], str) for row in body['messages'])
    assert client.enable_thinking is True
    receipt = client.last_metrics['agent_format_repair']
    assert receipt['accepted'] and receipt['image_count'] == 0
    assert receipt['source_sha256'] == hashlib.sha256(raw.encode()).hexdigest()


def test_repair_cannot_change_action_data_even_when_new_value_is_schema_valid():
    client = FakeClient(GOOD.replace('skills', 'state'))
    with pytest.raises(LocalServiceError) as caught:
        repair_structured_response(client, MODEL, MISSING_COMMA, SCHEMA, Event())
    assert caught.value.public_response == MISSING_COMMA
    assert caught.value.response_validation['category'] == 'repair_changed_data'
    assert not client.last_metrics['agent_format_repair']['accepted']


@pytest.mark.parametrize('raw', [
    '{"action":"read_self"}', '{"action":', '<tool_call><tool_call>',
    "{'action':'read_self'}", '{"action":"read_self","action":"other"}',
    '{"x":NaN}', '{"x":"unterminated}',
])
def test_semantic_incomplete_ambiguous_and_protocol_errors_do_not_start_format_inference(raw):
    client = FakeClient(GOOD)
    assert can_repair_format(raw) is False
    with pytest.raises(LocalServiceError):
        repair_structured_response(client, MODEL, raw, SCHEMA, Event())
    assert not client.requests


def test_identical_failed_repair_fingerprint_skips_unchanged_inference():
    client = FakeClient(GOOD)
    digest = hashlib.sha256(MISSING_COMMA.encode()).hexdigest()
    with pytest.raises(LocalServiceError) as caught:
        repair_structured_response(client, MODEL, MISSING_COMMA, SCHEMA, Event(), failed_fingerprints={digest})
    assert not client.requests
    assert caught.value.response_validation['repair_skipped'] == 'unchanged_failure'


def test_protocol_mismatch_diagnostic_does_not_treat_tool_tags_as_executable_json():
    detail = public_response_diagnostic('<tool_call><tool_call>>', SCHEMA)
    assert detail['protocol_mismatch'] == 'tool_markup_in_json_response'
    assert detail['repairable'] is False


@pytest.mark.parametrize('raw', [
    '{"parameters":{"a/b~c":"private first","a/b~c":"private second"}}',
    '{"parameters":{"a/b~c":"private first","a/b~c":"private second"},}',
    '```json\n{"parameters":{"a/b~c":"private first","a/b~c":"private second"}}\n```',
])
def test_duplicate_key_diagnostic_requires_model_correction_without_format_inference(raw):
    detail = public_response_diagnostic(raw, SCHEMA)
    assert detail['syntax_issue'] == 'duplicate_key'
    assert detail['pointer'] == '/parameters/a~1b~0c'
    assert detail['path'] == ['parameters', 'a/b~c']
    assert detail['duplicate_key'] == 'a/b~c' and detail['duplicate_count'] == 2
    assert detail['recovery'] == 'model_correction_required' and detail['repairable'] is False
    assert 'private first' not in json.dumps(detail) and 'private second' not in json.dumps(detail)
    assert can_repair_format(raw) is False
    client = FakeClient(GOOD)
    with pytest.raises(LocalServiceError) as caught:
        repair_structured_response(client, MODEL, raw, SCHEMA, Event())
    assert not client.requests
    assert caught.value.response_validation['duplicate_count'] == 2
    assert caught.value.response_validation['repairable'] is False


@pytest.mark.parametrize('raw', [
    '{"parameters":{"key":1,"key":2},"later" "value"}',
    '{"parameters":{"key":1,"key":2}} {}',
    '[{"parameters":{"key":1,"key":2}}] {}',
])
def test_outer_syntax_errors_do_not_hide_duplicate_semantic_ambiguity(raw):
    detail = public_response_diagnostic(raw, SCHEMA)
    assert detail['syntax_issue'] == 'duplicate_key' and detail['duplicate_count'] == 2
    assert detail['duplicate_key'] == 'key' and detail['diagnostic_truncated'] is True
    assert detail['pointer'] == '' and detail['path'] == []
    assert can_repair_format(raw) is False
    client = FakeClient(GOOD)
    with pytest.raises(LocalServiceError):
        repair_structured_response(client, MODEL, raw, SCHEMA, Event())
    assert not client.requests


@pytest.mark.parametrize('raw,issue,token', [
    ("{'private_name': 'private_value'}", 'object_key_expected', 'single_quote'),
    ('{private_name: "private_value"}', 'object_key_expected', 'letter'),
    ('{\\"private_name\\": \\"private_value\\"}', 'object_key_expected', 'backslash'),
    ('{\u201cprivate_name\u201d: 1}', 'object_key_expected', 'unicode_quote'),
    ('{"action":', 'value_expected', 'end_of_input'),
    ('{"action" "read_self"}', 'colon_expected', 'double_quote'),
    ('{"action":"read_self" "parameters":{}}', 'comma_expected', 'double_quote'),
    ('<tool_call>private_value', 'value_expected', 'markup'),
])
def test_parse_failure_shape_is_fixed_metadata_not_repair_or_rejected_text(raw, issue, token):
    detail = public_response_diagnostic(raw, SCHEMA)
    assert detail['syntax_issue'] == issue and detail['token_kind'] == token
    assert 'private_name' not in json.dumps(detail) and 'private_value' not in json.dumps(detail)
    with pytest.raises(StructuredJSONError):
        parse_structured_json(raw)
    if token in {'single_quote', 'letter', 'backslash', 'unicode_quote', 'end_of_input', 'markup'}:
        assert detail['repairable'] is False


def test_full_schema_is_counted_before_generation_and_in_submitted_metrics():
    oversized = {'type': 'object', 'description': 'x' * 4000, 'properties': {}}
    client = FakeClient('{}', context_size=1024)
    with pytest.raises(LocalServiceError) as caught:
        client._structured_json(MODEL, MESSAGES, Event(), oversized)
    assert caught.value.failure_kind == 'context' and not client.requests
    client = FakeClient(GOOD)
    client._structured_json(MODEL, MESSAGES, Event(), SCHEMA)
    submitted = sum(len(row['content']) for row in client.requests[0][1]['messages'])
    assert client.last_metrics['agent_submitted_text_characters'] == submitted
    assert client.last_metrics['agent_schema_text_characters'] > len(json.dumps(SCHEMA))
    assert client.last_metrics['agent_context_preflight_method'] == 'complete_text_estimate_server_tokenizes'
