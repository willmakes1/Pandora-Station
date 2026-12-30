"""One trusted semantic field correction, using only fake text transports."""
from copy import deepcopy
import json
import re
from threading import Event

import pytest

from pandora.conversation import LocalServiceError
from pandora.schema_correction import repair_schema_response, schema_correction_fingerprint
from tests.test_schema_correction import DirectClient, MODEL, StreamClient


SCHEMA = {'type': 'object', 'properties': {
    'records': {'type': 'array', 'items': {'type': 'object', 'properties': {
        'measure': {'type': 'object', 'properties': {
            'expr': {'type': 'string', 'maxLength': 256}, 'expected': {'type': 'number'}},
            'required': ['expr', 'expected'], 'additionalProperties': False},
        'ref': {'type': 'string'}}, 'required': ['measure', 'ref'], 'additionalProperties': False}},
    'actions': {'type': 'array', 'items': {'type': 'object'}}},
    'required': ['records', 'actions'], 'additionalProperties': False}
VALUE = {'records': [{'measure': {'expr': 'count red', 'expected': 2}, 'ref': 'r1'}],
         'actions': [{'id': 'public-action'}]}
RAW = json.dumps(VALUE)
PATH = ('records', 0, 'measure', 'expr')
POINTER = '/records/0/measure/expr'
STRING_SCHEMA = {'type': 'string', 'maxLength': 256}
GUIDANCE = 'The expression must use count(name), with balanced parentheses.'
PATCH = {'corrections': [{'pointer': POINTER, 'value': 'count(red)'}]}


def validate(value):
    if not re.fullmatch(r'count\([a-z]+\)', value['records'][0]['measure']['expr']):
        raise ValueError('Invalid count expression syntax.')


def correct(client, *, schema=SCHEMA, raw=RAW, cancel=None, **kwargs):
    kwargs.setdefault('semantic_correction', (PATH, STRING_SCHEMA, validate, GUIDANCE))
    return repair_schema_response(client, MODEL, raw, schema, cancel or Event(),
                                  protected_roots=('actions', ('records', '*', 'measure'),
                                                   ('records', '*', 'ref')), **kwargs)


def test_semantic_patch_changes_only_authorized_leaf_and_uses_public_text():
    client = DirectClient(PATCH)
    checked = []

    def check(value):
        checked.append(deepcopy(value))
        validate(value)

    result = correct(client, semantic_correction=(PATH, STRING_SCHEMA, check, GUIDANCE))
    expected = deepcopy(VALUE)
    expected['records'][0]['measure']['expr'] = 'count(red)'
    assert result == expected and VALUE == json.loads(RAW)
    assert checked == [VALUE, expected]
    assert len(client.requests) == 1
    request = client.requests[0]
    assert request['thinking'] is False and request['visual'] is False
    assert request['enabled'] is False and client.enable_thinking is True
    packet = json.loads(request['messages'][1]['content'])
    assert packet == {'public_response': RAW, 'guidance': GUIDANCE, 'fields': [
        {'path': list(PATH), 'pointer': POINTER, 'value_schema': STRING_SCHEMA}]}
    prompt = request['messages'][0]['content']
    assert 'existing intended meaning' in prompt and 'Do not invent measurements' in prompt
    assert '"corrections":[]' in prompt and 'PRIVATE' not in json.dumps(request)
    receipt = client.last_metrics['agent_schema_correction']
    assert receipt['mode'] == 'semantic_field' and receipt['accepted'] is True
    assert receipt['thinking_enabled'] is False and receipt['image_count'] == 0
    assert client.last_metrics['agent_prompt_tokens'] == 110


def test_semantic_correction_receives_exact_failure_and_retains_failed_replacement_diagnostic():
    def check(value):
        token = value['records'][0]['measure']['expr']
        error = ValueError('Rejected expression.')
        error.diagnostic = dict(category='schema_violation', phase='semantic', validator='measure_expression',
            path=list(PATH), pointer=POINTER, syntax_issue='invalid_operand', received_token=token,
            token_index=2, character_offset=6, parser_message='Unknown operand.', private_detail='PRIVATE')
        raise error

    client = DirectClient(PATCH)
    with pytest.raises(LocalServiceError) as caught:
        correct(client, semantic_correction=(PATH, STRING_SCHEMA, check, GUIDANCE))
    packet = json.loads(client.requests[0]['messages'][1]['content'])
    assert packet['validation']['received_token'] == 'count red'
    assert packet['validation']['pointer'] == POINTER
    detail = caught.value.response_validation
    assert detail['category'] == 'semantic_violation' and detail['phase'] == 'schema_correction'
    assert detail['received_token'] == 'count(red)' and detail['pointer'] == POINTER
    assert detail['parser_message'] == 'Unknown operand.'
    assert 'PRIVATE' not in json.dumps(packet) + json.dumps(detail)
    assert caught.value.public_response == RAW and client.last_metrics['agent_schema_correction']['accepted'] is False


@pytest.mark.parametrize('patch', [
    {'corrections': [{'pointer': '/actions/0/id', 'value': 'new-action'}]},
    {'corrections': [{'pointer': '/records/0/ref', 'value': 'r2'}]},
    {'corrections': [{'pointer': '/records/0/measure/expected', 'value': 3}]},
    {'corrections': [{'pointer': '/records/0/measure', 'value': None}]},
    {'corrections': [{'pointer': POINTER, 'value': None}]},
    dict(PATCH, actions=[{'id': 'new-action'}]),
    {'corrections': PATCH['corrections'] * 2},
    {'corrections': [{'pointer': POINTER, 'value': 'count red'}]},
    {'corrections': [{'pointer': POINTER, 'value': 'still invalid'}]},
])
def test_semantic_patch_rejects_other_fields_extra_actions_noop_and_invalid_syntax(patch):
    client = DirectClient(patch)
    with pytest.raises(LocalServiceError) as caught:
        correct(client)
    assert caught.value.public_response == RAW and VALUE == json.loads(RAW)
    assert len(client.requests) == 1
    assert client.last_metrics['agent_schema_correction']['accepted'] is False


def test_semantic_correction_respects_narrower_patch_schema():
    client = DirectClient(PATCH)
    narrow = dict(STRING_SCHEMA, pattern=r'^count\(blue\)$')
    with pytest.raises(LocalServiceError) as caught:
        correct(client, semantic_correction=(PATH, narrow, validate, GUIDANCE))
    assert caught.value.response_validation['category'] == 'invalid_correction'
    assert caught.value.public_response == RAW


def test_semantic_correction_revalidates_entire_effective_schema():
    schema = deepcopy(SCHEMA)
    schema['properties']['records']['items']['properties']['measure']['properties']['expr']['maxLength'] = 9
    client = DirectClient(PATCH)
    with pytest.raises(LocalServiceError) as caught:
        correct(client, schema=schema)
    assert caught.value.response_validation['validator'] == 'maxLength'
    assert caught.value.public_response == RAW
    assert client.last_metrics['agent_schema_correction']['accepted'] is False


@pytest.mark.parametrize('descriptor', [
    (),
    [PATH, STRING_SCHEMA, validate, GUIDANCE],
    ((), STRING_SCHEMA, validate, GUIDANCE),
    ('/records/0/measure/expr', STRING_SCHEMA, validate, GUIDANCE),
    (('records', True, 'measure', 'expr'), STRING_SCHEMA, validate, GUIDANCE),
    (('records', -1, 'measure', 'expr'), STRING_SCHEMA, validate, GUIDANCE),
    (('records', 0, 'measure', 'missing'), STRING_SCHEMA, validate, GUIDANCE),
    (('records', 0, 'measure', 'expected'), STRING_SCHEMA, validate, GUIDANCE),
    (PATH, {'type': 'string'}, validate, GUIDANCE),
    (PATH, {'type': ['string', 'null'], 'maxLength': 256}, validate, GUIDANCE),
    (PATH, {'type': 'string', 'maxLength': True}, validate, GUIDANCE),
    (PATH, {'type': 'string', 'maxLength': -1}, validate, GUIDANCE),
    (PATH, dict(STRING_SCHEMA, minLength='invalid'), validate, GUIDANCE),
    (PATH, STRING_SCHEMA, None, GUIDANCE),
    (PATH, STRING_SCHEMA, validate, ''),
])
def test_unsafe_semantic_declarations_skip_without_request(descriptor):
    client = DirectClient(PATCH)
    assert correct(client, semantic_correction=descriptor) is None
    assert not client.requests


@pytest.mark.parametrize('kwargs', [
    {'dependency_cycle': {'category': 'dependency_cycle'}},
    {'group_confirmation': ('records', lambda value: None)},
    {'raw': json.dumps(dict(VALUE, unexpected=True))},
    {'semantic_correction': (PATH, STRING_SCHEMA, lambda value: None, GUIDANCE)},
])
def test_semantic_mode_requires_schema_valid_but_semantically_invalid_original_and_is_exclusive(kwargs):
    client = DirectClient(PATCH)
    assert correct(client, **kwargs) is None
    assert not client.requests


def test_semantic_abstention_and_failed_fingerprint_preserve_existing_single_pass():
    client = DirectClient({'corrections': []})
    assert correct(client) is None
    assert len(client.requests) == 1 and VALUE == json.loads(RAW)
    receipt = client.last_metrics['agent_schema_correction']
    assert receipt['abstained'] and not receipt['accepted']
    assert correct(client, failed_fingerprints={schema_correction_fingerprint(RAW, SCHEMA)}) is None
    assert len(client.requests) == 1


@pytest.mark.parametrize('finish', [None, 'length', 'disconnect'])
def test_incomplete_semantic_correction_never_accepts_complete_patch(finish):
    client = DirectClient(PATCH, finish=finish)
    with pytest.raises(LocalServiceError) as caught:
        correct(client)
    assert caught.value.response_validation['category'] == 'incomplete'
    assert caught.value.public_response == RAW and len(client.requests) == 1


def test_semantic_cancellation_before_and_during_stream_never_accepts_patch():
    cancel = Event()
    cancel.set()
    client = DirectClient(PATCH)
    assert correct(client, cancel=cancel) is None and not client.requests
    client = StreamClient(json.dumps(PATCH), cancel_during=True)
    assert correct(client) is None
    assert len(client.calls) == len(client.closed) == 1
    assert client.last_metrics['agent_schema_correction']['accepted'] is False
