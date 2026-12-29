"""Model-independent rehearsal assignment gates on fabricated visual inputs."""
from copy import deepcopy
import io
import json

from jsonschema import Draft202012Validator
from PIL import Image
import pytest

from pandora.fast_controller import ControllerDecision
from pandora.rehearsal_contract import REHEARSAL_GUIDANCE
from pandora.visual_decision import CachedVisualDecisionAdapter, VisualDecisionError
from pandora.visual_evidence import VisualEvidenceLedger
from test_fast_controller_runtime import make, GOOD, SCHEMA as CONTROLLER_SCHEMA


SCHEMA = {'type': 'object', 'properties': {
    'operation': {'enum': ['inspect', 'select']}, 'index': {'type': 'integer', 'minimum': 0, 'maximum': 2}},
    'required': ['operation', 'index'], 'additionalProperties': False}
ASSIGNMENT = {'question': 'Does the panel change?', 'actions': [{'operation': 'select', 'index': 1}],
              'expected': 'The panel pixels change.', 'max_actions': 2,
              'measure': {'expr': 'any(a!=b)', 'expected': True}}
RESPONSE = {'actions': [{'operation': 'inspect', 'index': 0}], 'notes': '', 'reason': 'Inspect.',
            'rehearsal': ASSIGNMENT}


class Client:
    supports_images = True
    sampling = {'context_size': 98304, 'max_tokens': 0}
    enable_thinking = True

    def __init__(self, response):
        self.response = response
        self.calls = []
        self.last_metrics = {}

    def stream_structured_chat(self, model, messages, cancel, *, response_schema):
        self.calls.append((model, deepcopy(messages), deepcopy(response_schema)))
        # Deliberately bypass provider validation to exercise the host gates.
        yield json.dumps(self.response)


def setup(response=RESPONSE, *, enabled=True, workflow='compact'):
    client = Client(deepcopy(response))
    planner = CachedVisualDecisionAdapter(client, 'any-local-reasoner', workflow=workflow)
    planner.rehearsal_enabled = enabled
    planner.rehearsal_context = {'status': {'status': 'completed'}, 'reports': [{
        'scope': 'rehearsal', 'branch_id': 'branch-fixture', 'currentness': 'stale',
        'result': 'inconclusive', 'model_assessment': {'verified': False, 'notes': 'Possible change.'}}]}
    raw = io.BytesIO()
    Image.new('RGB', (8, 8), 'gray').save(raw, format='PNG')
    frame = {'frame_png': raw.getvalue(), 'width': 8, 'height': 8}
    ledger = VisualEvidenceLedger()
    ledger.start(frame)
    return planner, client, frame, ledger


def decide(planner, frame, ledger):
    return planner.decide(frame, action_schema=SCHEMA, goal='Inspect the panel.', evidence_ledger=ledger)


@pytest.mark.parametrize('workflow', ['compact', 'standard'])
def test_enabled_main_assignment_and_branch_context_preserve_original_contract(workflow):
    planner, client, frame, ledger = setup(workflow=workflow)
    before = deepcopy(planner.rehearsal_context)
    assert decide(planner, frame, ledger) == RESPONSE
    _, messages, schema = client.calls[0]
    assert Draft202012Validator(schema).is_valid(RESPONSE)
    assert REHEARSAL_GUIDANCE in json.dumps(messages)
    assert 'branch-fixture' in json.dumps(messages) and 'stale' in json.dumps(messages)
    assert planner.rehearsal_context == before
    assert ledger.reference_catalog()['belief_ids'] == []


def test_disabled_rehearsal_has_no_assignment_schema_or_branch_context():
    response = {key: value for key, value in RESPONSE.items() if key != 'rehearsal'}
    planner, client, frame, ledger = setup(response, enabled=False)
    assert decide(planner, frame, ledger) == response
    _, messages, schema = client.calls[0]
    assert 'rehearsal' not in schema['$defs']
    assert 'branch-fixture' not in json.dumps(messages)
    client.response = RESPONSE
    with pytest.raises(VisualDecisionError):
        decide(planner, frame, ledger)


def test_branch_images_are_separately_labeled_without_live_evidence_ids():
    planner, client, frame, ledger = setup()
    planner.rehearsal_images = [('branch-fixture', [deepcopy(frame), deepcopy(frame)])]
    assert decide(planner, frame, ledger) == RESPONSE
    _, messages, _ = client.calls[0]
    branch = messages[-1]['content']
    labels = [part['text'] for part in branch if part['type'] == 'text']
    assert len(labels) == 1
    assert 'origin checkpoint' in labels[0] and 'final branch observation' in labels[0]
    assert 'NOT the current live image' in labels[0] and 'no live evidence ID' in labels[0]
    assert sum(part['type'] == 'image_url' for part in branch) == 1
    packet, _ = json.JSONDecoder().raw_decode(messages[1]['content'][0]['text'])
    assert packet['rehearsal']['image_delivery']['status'] == 'branch_contact_sheet'
    assert len(packet['rehearsal']['image_delivery']['cells']) == 2
    assert ledger.lookup('frames')['total'] == 1


@pytest.mark.parametrize('workflow', ['compact', 'standard'])
def test_occupied_live_image_slots_preserve_current_and_reference_with_explicit_branch_report(workflow):
    previous = io.BytesIO()
    Image.new('RGB', (8, 8), 'blue').save(previous, format='PNG')
    prior = {'frame_png': previous.getvalue(), 'width': 8, 'height': 8}
    recent = [{'action': {'operation': 'inspect', 'index': 0}, 'observation': prior}]
    planner, client, frame, ledger = setup(workflow=workflow)
    baseline, baseline_client, baseline_frame, baseline_ledger = setup(workflow=workflow)
    baseline.decide(baseline_frame, action_schema=SCHEMA, goal='Inspect the panel.',
                    evidence_ledger=baseline_ledger, recent=deepcopy(recent))
    planner.rehearsal_images = [('branch-fixture', [deepcopy(prior), deepcopy(frame)])]
    retained = deepcopy(planner.rehearsal_images)
    assert planner.decide(frame, action_schema=SCHEMA, goal='Inspect the panel.',
                          evidence_ledger=ledger, recent=recent) == RESPONSE
    _, messages, _ = client.calls[0]
    image_parts = lambda rows: [part for row in rows if isinstance(row['content'], list)
                               for part in row['content'] if part['type'] == 'image_url']
    assert len(image_parts(messages)) == 2
    assert image_parts(messages) == image_parts(baseline_client.calls[0][1])
    assert len(messages) == len(baseline_client.calls[0][1])
    packet, _ = json.JSONDecoder().raw_decode(messages[1]['content'][0]['text'])
    assert packet['rehearsal']['image_delivery'] == {
        'status': 'watch_only', 'reason': 'live_image_slots_in_use'}
    assert packet['rehearsal']['reports'][0]['branch_id'] == 'branch-fixture'
    assert packet['rehearsal']['reports'][0]['model_assessment']['verified'] is False
    assert planner.rehearsal_images == retained
    assert ledger.lookup('frames')['total'] == 1


@pytest.mark.parametrize('change', [
    {'max_actions': 1, 'actions': ASSIGNMENT['actions'] * 2},
    {'actions': [{'operation': 'select', 'index': 3}]},
    {'actions': [{'operation': 'invented', 'index': 1}]},
    {'measure': {'expr': 'count(a!=b)', 'expected': True}},
])
def test_host_rejects_invalid_rehearsal_even_when_provider_skips_schema(change):
    planner, _, frame, ledger = setup(dict(RESPONSE, rehearsal=dict(ASSIGNMENT, **change)))
    with pytest.raises(VisualDecisionError):
        decide(planner, frame, ledger)
    detail = planner.last_receipt['response_validation']
    if 'measure' in change:
        assert detail['validator'] == 'measure_expected'
        assert detail['pointer'] == '/rehearsal/measure/expected'
    else:
        assert detail['category'] == 'rehearsal'


@pytest.mark.parametrize('extra', [
    {'next_reasoning': 'deep'},
    {'belief_updates': [{'claim': 'The display may change.', 'status': 'hypothesis'}]},
    {'preview': RESPONSE['actions']},
])
def test_rehearsal_cannot_turn_preview_or_memory_only_reply_into_execution(extra):
    planner, _, frame, ledger = setup(dict(RESPONSE, actions=[], **extra))
    with pytest.raises(VisualDecisionError):
        decide(planner, frame, ledger)
    assert ledger.reference_catalog()['belief_ids'] == []


def test_branch_assessment_does_not_authorize_live_evidence_references():
    response = dict(RESPONSE, belief_updates=[{
        'claim': 'The rehearsal established this claim.', 'status': 'supported', 'support': ['f999']}])
    planner, _, frame, ledger = setup(response)
    with pytest.raises(VisualDecisionError):
        decide(planner, frame, ledger)
    assert ledger.reference_catalog()['belief_ids'] == []


def test_controller_cannot_create_rehearsal_authority_and_returns_to_main():
    assignment = dict(ASSIGNMENT, actions=[{'id': 'inspect'}])
    planner, bridge, main, _, controller, frame = make(
        ControllerDecision('act', dict(GOOD, rehearsal=assignment)))
    planner.rehearsal_enabled = True
    planner.decide(frame, action_schema=CONTROLLER_SCHEMA, goal='Inspect the panel.')
    main.calls.clear()
    result = planner.decide(frame, action_schema=CONTROLLER_SCHEMA, goal='Inspect the panel.')
    assert len(controller.requests) == len(main.calls) == 1
    assert 'rehearsal' not in controller.requests[0].response_schema['properties']
    assert 'rehearsal' not in result
    assert bridge.last_route == 'main'
    assert planner.last_receipt['metrics']['agent_fcm_escalation'] == 'assignment_operations_rejected'


def test_context_free_enum_correction_cannot_choose_a_rehearsal_action():
    from test_visual_schema_correction import SchemaClient

    source = dict(RESPONSE, rehearsal=dict(ASSIGNMENT, actions=[{'operation': 'unknown', 'index': 1}]))
    client = SchemaClient(source=source, patch={'corrections': [{
        'pointer': '/rehearsal/actions/0/operation', 'value': 'select'}]})
    planner, _, frame, ledger = setup()
    planner.client = client
    before = deepcopy(planner.rehearsal_context)
    with pytest.raises(VisualDecisionError):
        decide(planner, frame, ledger)
    assert client.modes == [(False, True)]
    assert planner.rehearsal_context == before


@pytest.mark.parametrize('status', ['idle', 'completed', 'replaying', 'running'])
def test_required_rehearsal_applies_only_when_no_branch_is_active(status):
    reply = {key: value for key, value in RESPONSE.items() if key != 'rehearsal'}
    planner, client, frame, ledger = setup(reply)
    planner.rehearsal_required = True
    planner.rehearsal_context['status'] = {'status': status}
    required = status not in ('replaying', 'running')
    if required:
        with pytest.raises(VisualDecisionError, match='useful rehearsal'):
            decide(planner, frame, ledger)
    else:
        assert decide(planner, frame, ledger) == reply
    _, messages, schema = client.calls[0]
    packet, _ = json.JSONDecoder().raw_decode(messages[1]['content'][0]['text'])
    assert packet['rehearsal']['assignment_required'] is required
    assert Draft202012Validator(schema).is_valid(reply) is not required
    assert ledger.lookup('decisions')['total'] == 0


def test_adapter_exposes_effort_capability_and_rejects_above_ceiling_before_acceptance():
    from test_rehearsal_contract import effort_policy, PLAN
    plan = dict(PLAN, allowed_operations=['inspect'])
    response = dict(RESPONSE, rehearsal=dict(ASSIGNMENT, controller=plan, controller_effort='low'))
    planner, client, frame, ledger = setup(response)
    planner.rehearsal_controller_effort_policy = effort_policy()
    assert decide(planner, frame, ledger) == response
    _, messages, schema = client.calls[0]
    packet, _ = json.JSONDecoder().raw_decode(messages[1]['content'][0]['text'])
    assert packet['rehearsal']['controller_effort_policy'] == planner.rehearsal_controller_effort_policy
    assert Draft202012Validator(schema).is_valid(response)
    client.response['rehearsal']['controller_effort'] = 'xhigh'
    with pytest.raises(VisualDecisionError):
        decide(planner, frame, ledger)
    assert ledger.lookup('decisions')['total'] == 0


@pytest.mark.parametrize('level', ['off', 'high'])
def test_user_effort_policy_stays_host_only_when_no_override_is_allowed(level):
    from test_rehearsal_contract import effort_policy, PLAN
    planner, client, frame, ledger = setup()
    policy = effort_policy(mode='user', level=level)
    planner.rehearsal_controller_effort_policy = deepcopy(policy)
    assert decide(planner, frame, ledger) == RESPONSE
    _, messages, schema = client.calls[0]
    packet, _ = json.JSONDecoder().raw_decode(messages[1]['content'][0]['text'])
    assert 'controller_effort_policy' not in packet['rehearsal']
    assert 'controller_effort' not in schema['$defs']['rehearsal']['properties']
    assert planner.rehearsal_controller_effort_policy == policy
    client.response['rehearsal'] = dict(ASSIGNMENT,
        controller=dict(PLAN, allowed_operations=['inspect']), controller_effort='off')
    with pytest.raises(VisualDecisionError):
        decide(planner, frame, ledger)
