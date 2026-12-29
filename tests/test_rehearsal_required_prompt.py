"""Required rehearsal presentation follows the schema without choosing actions."""
from copy import deepcopy
import json

from jsonschema import Draft202012Validator
import pytest

from pandora.strata_tools import _schema_prompt_messages
from pandora.visual_decision import VisualDecisionError
from pandora.visual_workflow import required_action_fields, required_action_guidance
from test_rehearsal_contract import effort_policy
from test_rehearsal_decision_contract import request
from test_rehearsal_visual_decision import setup, decide, RESPONSE


@pytest.mark.parametrize('policy', [None, effort_policy()])
def test_required_example_uses_schema_requirements_and_only_typed_placeholders(policy):
    rows, schema = request(required=True, policy=policy)
    before = deepcopy((rows, schema))
    guidance = required_action_guidance(schema)
    example = json.loads(guidance.splitlines()[-1])
    assert list(example) == list(required_action_fields(schema)) == schema['anyOf'][0]['required']
    contract = schema['$defs']['rehearsal']
    if 'anyOf' in contract:
        contract = contract['anyOf'][0]
    assert list(example['rehearsal']) == contract['required']
    assert example['actions'] == ['<live action object from action_schema>']
    assert example['rehearsal']['actions'] == ['<test action object from action_schema>']
    assert example['rehearsal']['max_actions'] == '<rehearsal.max_actions:integer 1..64>'
    assert 'inspect' not in guidance and 'select' not in guidance
    assert 'JSON structure only' in guidance and 'replace every <...> placeholder' in guidance
    assert not Draft202012Validator(schema).is_valid(example)
    guide = _schema_prompt_messages(rows, schema)[0]['content']
    assert guidance in guide and guide.count('JSON structure only') == 1
    assert 'A normal reply needs only' not in guide
    assert 'Optional rehearsal tests' not in guide and 'it is not required' not in guide
    assert guide.count('Return one JSON object') == 1
    assert (rows, schema) == before


def test_required_fields_and_nested_example_follow_effective_schema_changes():
    _, schema = request(required=True)
    schema['anyOf'][0]['properties']['tag'] = {'type': 'string'}
    schema['anyOf'][0]['required'].append('tag')
    contract = schema['$defs']['rehearsal']
    contract['properties']['max_actions']['maximum'] = 7
    contract['properties']['label'] = {'type': 'string'}
    contract['required'].append('label')
    guidance = required_action_guidance(schema)
    example = json.loads(guidance.splitlines()[-1])
    assert required_action_fields(schema)[-1] == 'tag' and example['tag'] == '<tag:string>'
    assert example['rehearsal']['label'] == '<rehearsal.label:string>'
    assert example['rehearsal']['max_actions'] == '<rehearsal.max_actions:integer 1..7>'


@pytest.mark.parametrize('required', [False, True, False, True])
def test_cached_compact_contract_tracks_current_effective_requirement(required):
    rows, schema = request(required=required)
    guide = _schema_prompt_messages(rows, schema)[0]['content']
    assert ('required top-level fields: actions, notes, reason, rehearsal' in guide) is required
    assert ('JSON structure only' in guide) is required
    assert ('Optional rehearsal tests' in guide) is not required
    assert 'A normal reply needs only' not in guide
    assert 'JSON Schema:\n' not in guide


@pytest.mark.parametrize('change', ['required_field', 'custom_prompt', 'metadata_disagreement'])
def test_custom_contracts_keep_exact_full_schema_fallback(change):
    rows, schema = request(required=True)
    if change == 'required_field':
        schema['anyOf'][0]['required'].append('custom')
        schema['anyOf'][0]['properties']['custom'] = {'type': 'string'}
    elif change == 'custom_prompt':
        rows[0]['content'] += '\nCustom user instructions remain verbatim.'
    else:
        packet = json.loads(rows[1]['content'])
        packet['rehearsal']['assignment_required'] = False
        rows[1]['content'] = json.dumps(packet)
    before = deepcopy((rows, schema))
    result = _schema_prompt_messages(rows, schema)
    assert result[0]['content'].startswith(rows[0]['content'])
    assert 'JSON Schema:\n' in result[0]['content']
    assert 'JSON structure only' not in result[0]['content']
    assert (rows, schema) == before


@pytest.mark.parametrize('exposed', [False, True])
@pytest.mark.parametrize('status', ['idle', 'replaying', 'running'])
def test_adapter_uses_required_example_only_for_eligible_decisions(exposed, status):
    planner, client, frame, ledger = setup()
    client.response_schema_in_prompt = exposed
    planner.rehearsal_required = True
    planner.rehearsal_context['status'] = {'status': status}
    assert decide(planner, frame, ledger) == RESPONSE
    _, messages, schema = client.calls[0]
    required = status == 'idle'
    packet, _ = json.JSONDecoder().raw_decode(messages[1]['content'][0]['text'])
    assert packet['rehearsal']['assignment_required'] is required
    assert ('rehearsal' in required_action_fields(schema)) is required
    assert ('JSON structure only' in packet['response_shape']['rehearsal']) is required
    if exposed:
        messages = _schema_prompt_messages(messages, schema)
    visible = json.dumps(messages)
    assert visible.count('JSON structure only') == int(required)
    assert 'A normal reply needs only' not in visible
    assert ('Required rehearsal tests' in visible) is required


@pytest.mark.parametrize('workflow,custom', [('compact', False), ('standard', False), ('compact', True)])
@pytest.mark.parametrize('capacity', [None, 2])
def test_actual_adapter_to_strata_transport_contains_exactly_one_example(workflow, custom, monkeypatch, capacity):
    from pandora import harness_templates
    from pandora.visual_decision import CachedVisualDecisionAdapter
    from test_strata_tools import FakeClient, MODEL
    from test_rehearsal_visual_decision import SCHEMA
    if custom:
        original = harness_templates.resolve_prompt
        def resolve(identifier, source):
            if identifier == 'visual_workflow:COMPACT_SYSTEM_PROMPT':
                return source + '\nCustom user instructions remain unchanged.\n'
            return original(identifier, source)
        monkeypatch.setattr(harness_templates, 'resolve_prompt', resolve)
    client = FakeClient(json.dumps(RESPONSE))
    planner = CachedVisualDecisionAdapter(client, MODEL, workflow=workflow)
    planner.rehearsal_enabled = planner.rehearsal_required = True
    planner.rehearsal_context = {'status': {'status': 'idle'}}
    if capacity is not None:
        planner.rehearsal_context['capacity'] = {'maximum': capacity, 'active': 0, 'available': capacity}
    _, _, frame, ledger = setup()
    assert planner.decide(frame, action_schema=SCHEMA, goal='Inspect.', evidence_ledger=ledger) == RESPONSE
    assert len(client.requests) == 1
    messages = client.requests[0][1]['messages']
    visible = json.dumps(messages)
    assert visible.count('JSON structure only') == 1
    assert ('JSON Schema:\n' in messages[0]['content']) is (workflow == 'standard' or custom)
    assert 'A normal reply needs only' not in visible
    if custom:
        assert 'Custom user instructions remain unchanged.' in messages[0]['content']


@pytest.mark.parametrize('required', [False, True])
def test_actual_provider_schema_narrowing_omits_precompiled_example(tmp_path, monkeypatch, required):
    from pandora import harness_templates as templates
    from pandora.visual_decision import CachedVisualDecisionAdapter
    from test_strata_tools import FakeClient, MODEL, request_schema, delta
    from test_rehearsal_visual_decision import SCHEMA
    monkeypatch.setattr(templates, 'STORE', tmp_path / 'templates')
    monkeypatch.setattr(templates, '_runtime_schemas', {})
    original = {'type': 'integer', 'minimum': 1, 'maximum': 64}
    entry = {'id': 'fixture:REHEARSAL_ALLOWANCE', 'kind': 'schema',
             'source_hash': templates._hash(original), 'value': dict(original, maximum=4)}
    snapshot = {'entries': [entry], 'revision': 1, 'sha256': templates._hash([entry])}
    client = FakeClient(json.dumps(RESPONSE))
    planner = CachedVisualDecisionAdapter(client, MODEL, workflow='compact')
    planner.rehearsal_enabled = True
    planner.rehearsal_required = required
    planner.rehearsal_context = {'status': {'status': 'idle'}}
    _, _, frame, ledger = setup()
    # The basic adapter exposes the nested contract inline, which the existing
    # customization gate permits narrowing without changing definition tables.
    args = dict(action_schema=SCHEMA, goal='Inspect.')
    with templates.snapshot_scope(snapshot):
        assert planner.decide(frame, **args) == RESPONSE
        body = client.requests[0][1]
        schema = request_schema(body)
        assert schema['properties']['rehearsal']['properties']['max_actions']['maximum'] == 4
        visible = json.dumps(body['messages'])
        assert 'JSON structure only' not in visible
        assert '<rehearsal.max_actions:integer 1..64>' not in visible
        assert 'max_actions:1..64' not in visible
        assert 'Use the rehearsal fields and bounds in the current response schema.' in visible
        assert ('Required with main actions.' in visible) is required
        assert ('Optional with main actions.' in visible) is not required
        assert client.last_metrics['agent_template_customized'] is True
        rejected = deepcopy(RESPONSE)
        rejected['rehearsal']['max_actions'] = 5
        client.events = [delta(json.dumps(rejected), finish='stop'), '[DONE]']
        with pytest.raises(VisualDecisionError):
            planner.decide(frame, **args)
        assert planner.last_receipt['action_selected'] is False
    assert ledger.lookup('decisions')['total'] == 0


def test_disabled_rehearsal_adds_no_example_or_extra_requirement():
    rows, schema = request(rehearsed=False)
    assert required_action_fields(schema) == ('actions', 'notes', 'reason')
    assert required_action_guidance(schema) == ''
    guide = _schema_prompt_messages(rows, schema)[0]['content']
    assert 'rehearsal' not in guide and 'JSON structure only' not in guide


def test_envelope_feedback_does_not_call_required_rehearsal_optional():
    planner, client, frame, ledger = setup({})
    planner.rehearsal_required = True
    planner.rehearsal_context['status'] = {'status': 'idle'}
    with pytest.raises(VisualDecisionError) as error:
        decide(planner, frame, ledger)
    assert 'required top-level fields: actions, notes, reason, rehearsal' in str(error.value)
    assert 'requires exactly actions, notes and reason' not in str(error.value)
    assert ledger.lookup('decisions')['total'] == 0
