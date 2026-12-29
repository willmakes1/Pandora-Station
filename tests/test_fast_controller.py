from copy import deepcopy
import json
import threading

import pytest

from pandora.fast_controller import (ControllerRequest, FastController, PROTOCOL,
                                     compatible_controller_models)


ACTION_SCHEMA = {'type': 'object', 'properties': {'operation': {'enum': ['inspect', 'select']}},
                 'required': ['operation'], 'additionalProperties': False}
RESPONSE_SCHEMA = {'type': 'object', 'properties': {
    'actions': {'type': 'array', 'items': ACTION_SCHEMA, 'minItems': 1},
    'notes': {'type': 'string'}, 'reason': {'type': 'string'}},
    'required': ['actions', 'notes', 'reason'], 'additionalProperties': False}
RESPONSE = {'actions': [{'operation': 'inspect'}, {'operation': 'select'}],
            'notes': 'Observe the result.', 'reason': 'Both controls are visible.'}


class Client:
    model_id = 'arbitrary-local-model'

    def __init__(self, response=None, during=None, finish='stop'):
        self.response = response if response is not None else RESPONSE
        self.during, self.finish = during, finish
        self.calls, self.last_metrics = [], {}

    def stream_structured_chat(self, model, messages, cancel, *, response_schema):
        self.calls.append((model, deepcopy(messages), deepcopy(response_schema)))
        if self.during:
            self.during()
        self.last_metrics = {'agent_provider_finish_reason': self.finish, 'agent_output_tokens': 20}
        if isinstance(self.response, Exception):
            raise self.response
        yield self.response if isinstance(self.response, str) else json.dumps(self.response)


def request(**changes):
    fields = dict(scope='task-session', revision='observation-8', objective='Inspect the selected item.',
        observation={'description': 'The item and its controls are visible.', 'uncertainties': []},
        response_schema=RESPONSE_SCHEMA, action_affordances=ACTION_SCHEMA,
        beliefs=[{'id': 'b1', 'revision': 2, 'claim': 'The item is selected.', 'status': 'supported'}])
    fields.update(changes)
    return ControllerRequest(**fields)


def test_controller_is_model_agnostic_preserves_sequence_and_never_changes_inputs():
    client = Client()
    controller = FastController(client, client.model_id)
    original = request()
    before = deepcopy(original)
    result = controller.propose(original)
    assert result.route == 'act' and result.response == RESPONSE
    assert original == before and len(client.calls) == 1
    assert client.calls[0][0] == client.model_id
    messages = client.calls[0][1]
    assert all(isinstance(row['content'], str) for row in messages)
    packet = json.loads(messages[-1]['content'])
    assert 'scope' not in packet and 'revision' not in packet
    assert 'Output schema:' in messages[0]['content']
    assert packet['observation'] == original.observation
    assert packet['beliefs'] == original.beliefs
    assert packet['action_affordances'] == ACTION_SCHEMA
    assert result.response is not RESPONSE


def test_controller_prefers_explicit_text_capability_over_visual_chat():
    class TextClient(Client):
        def stream_structured_text(self, model, messages, cancel, *, response_schema):
            yield from super().stream_structured_chat(model, messages, cancel, response_schema=response_schema)

        def stream_structured_chat(self, *args, **kwargs):
            raise AssertionError('Text models must not use the vision request path.')

    client = TextClient()
    assert FastController(client, client.model_id).propose(request()).route == 'act'
    assert len(client.calls) == 1


def test_controller_preserves_typed_failure_without_exception_text():
    from pandora.conversation import LocalServiceError

    client = Client(LocalServiceError('Internal diagnostic text.', failure_kind='configuration'))
    controller = FastController(client, client.model_id)
    assert controller.propose(request()).route == 'escalate'
    assert controller.last_metrics['agent_fcm_failure_kind'] == 'configuration'
    assert controller.last_metrics['agent_output_tokens'] == 20
    assert 'Internal diagnostic text.' not in json.dumps(controller.last_metrics)


def test_provider_grammar_exposes_original_response_or_strict_handoff():
    from jsonschema import Draft202012Validator

    client = Client()
    FastController(client, client.model_id).propose(request())
    schema = client.calls[0][2]
    assert set(schema) == {'anyOf'}
    assert schema['anyOf'][0] == RESPONSE_SCHEMA
    assert all(branch['additionalProperties'] is False for branch in schema['anyOf'])
    validator = Draft202012Validator(schema)
    assert validator.is_valid(RESPONSE)
    assert validator.is_valid({'handoff': 'More evidence needed.'})
    assert not validator.is_valid({'handoff': 'More evidence needed.', 'actions': RESPONSE['actions']})
    assert not validator.is_valid({'route': 'act', 'response': RESPONSE})
    assert not validator.is_valid({'handoff': ''})


@pytest.mark.parametrize('observation', [None, {}, [], '', {'frame_png': b'pixels'},
    {'type': 'image_url', 'image_url': {'url': 'https://local.test/frame'}},
    {'description': 'data:image/png;base64,abc'}])
def test_missing_or_raw_image_observation_escalates_without_calling_text_model(observation):
    client = Client()
    result = FastController(client, client.model_id).propose(request(observation=observation))
    assert result.route == 'escalate' and result.response is None
    assert not client.calls


def test_explicit_escalation_has_no_action_payload():
    client = Client({'handoff': 'The current control is unclear.'})
    result = FastController(client, client.model_id).propose(request())
    assert result.route == 'escalate' and result.response is None
    assert result.reason == 'The current control is unclear.'


@pytest.mark.parametrize('response', [
    {'actions': [{'operation': 'invented'}], 'notes': '', 'reason': ''},
    dict(RESPONSE, extra='not in the contract'),
    'null',
    {'handoff': 'Needs planning.', 'actions': RESPONSE['actions']},
    {'route': 'act', 'response': RESPONSE},
    '{"handoff":"First reason.","handoff":"Second reason."}',
    RuntimeError('Provider disconnected.'),
])
def test_bad_envelope_action_schema_and_provider_errors_only_escalate(response):
    client = Client(response)
    result = FastController(client, client.model_id).propose(request())
    assert result.route == 'escalate' and result.response is None
    assert len(client.calls) == 1


def test_complete_json_with_incomplete_generation_is_not_a_proposal():
    client = Client(finish='length')
    controller = FastController(client, client.model_id)
    result = controller.propose(request())
    assert result.route == 'escalate' and result.reason == 'controller_incomplete_response'
    assert controller.last_metrics['agent_fcm_failure_kind'] == 'output_budget'


@pytest.mark.parametrize('invalidate', ['cancel', 'reset', 'guard'])
def test_inflight_response_cannot_survive_cancellation_reset_or_state_change(invalidate):
    cancel = threading.Event()
    current = [True]
    client = Client()
    controller = FastController(client, client.model_id)
    client.during = (cancel.set if invalidate == 'cancel' else controller.reset if invalidate == 'reset'
                     else lambda: current.__setitem__(0, False))
    result = controller.propose(request(), cancel, is_current=lambda: current[0])
    assert result.route == 'cancelled' and result.response is None


def test_context_budget_escalates_without_truncating_current_observation():
    client = Client()
    result = FastController(client, client.model_id, max_input_chars=300).propose(
        request(observation={'description': 'x' * 500}))
    assert result.route == 'escalate' and result.reason == 'controller_context_budget'
    assert not client.calls


def test_output_budget_does_not_repair_partial_action_response():
    client = Client()
    result = FastController(client, client.model_id, max_output_chars=10).propose(request())
    assert result.route == 'escalate' and result.reason == 'controller_output_budget'


def test_guidance_is_scoped_versioned_and_invalidated_by_premise_revision():
    client = Client()
    controller = FastController(client, client.model_id)
    controller.set_guidance(scope='task-session', version=1, text='Inspect the selected item.',
                            premise_revisions={'b1': 2})
    controller.propose(request())
    packet = json.loads(client.calls[-1][1][-1]['content'])
    assert packet['planner_guidance']['version'] == 1
    for changed in (request(scope='another-session'), request(beliefs=[]), request(beliefs=[
            {'id': 'b1', 'revision': 3, 'status': 'supported'}]), request(beliefs=[
            {'id': 'b1', 'revision': 2, 'status': 'contradicted'}]), request(beliefs=[
            {'id': 'b1', 'revision': 2, 'applicability': {'current': False}}]), request(beliefs=[
            {'id': 'b1', 'revision': 2, 'dependency_review': {'needed': True}}])):
        controller.propose(changed)
        assert 'planner_guidance' not in json.loads(client.calls[-1][1][-1]['content'])
    with pytest.raises(ValueError, match='versions'):
        controller.set_guidance(scope='task-session', version=1, text='Old handoff.')
    controller.reset()
    controller.propose(request())
    assert 'planner_guidance' not in json.loads(client.calls[-1][1][-1]['content'])


def test_observation_scoped_guidance_expires_on_new_occurrence_even_with_same_pixels():
    client = Client()
    controller = FastController(client, client.model_id)
    controller.set_guidance(scope='task-session', version=1, text='Inspect the current item.',
                            observation_revision='observation-8')
    controller.propose(request(revision='observation-9'))
    assert 'planner_guidance' not in json.loads(client.calls[-1][1][-1]['content'])


def test_required_assignment_expiry_escalates_without_generating():
    client = Client()
    controller = FastController(client, client.model_id)
    controller.set_guidance(scope='task-session', version=1, text='Inspect the current item.',
                            observation_revision='observation-8')
    result = controller.propose(request(revision='observation-9', require_guidance=True))
    assert result.reason == 'planner_guidance_expired' and result.route == 'escalate'
    assert not client.calls


def test_local_schema_references_still_validate_inside_exchange_envelope():
    schema = deepcopy(RESPONSE_SCHEMA)
    schema['$defs'] = {'action': schema['properties']['actions']['items']}
    schema['properties']['actions']['items'] = {'$ref': '#/$defs/action'}
    client = Client()
    assert FastController(client, client.model_id).propose(request(response_schema=schema)).route == 'act'


def test_original_response_schema_wins_handoff_field_name_collision():
    schema = {'type': 'object', 'properties': {'handoff': {'type': 'string'}},
              'required': ['handoff'], 'additionalProperties': False}
    response = {'handoff': 'This field belongs to the host contract.'}
    client = Client(response)
    result = FastController(client, client.model_id).propose(request(response_schema=schema))
    assert result.route == 'act' and result.response == response


def test_controller_schema_cannot_request_remote_reference_resolution():
    schema = {'type': 'object', '$ref': 'https://example.test/schema'}
    client = Client()
    assert FastController(client, client.model_id).propose(request(response_schema=schema)).route == 'escalate'
    assert not client.calls


def test_compatible_models_use_registered_cpu_runtime_capabilities(monkeypatch):
    monkeypatch.setattr('pandora.cached_llama.PANDORA_MODELS', ('a', 'b', 'cuda'))
    monkeypatch.setattr('pandora.cached_llama.SHARED_MODELS', {})
    monkeypatch.setattr('pandora.model_runtimes.runtime_choices', lambda model: {
        'a': [('auto', 'llama.cpp · model default')],
        'b': [('llama_cpp_qwen4', 'llama.cpp · Qwen4 native')],
        'cuda': [('auto', 'llamAmpere · AI3')]}[model])
    assert compatible_controller_models(['a', 'unknown', 'cuda', 'b', 'a']) == ['a', 'b']


class VisualBridge:
    supports_images = True
    supports_reasoning_effort = False
    sampling = {'context_size': 65536, 'max_tokens': 0}
    enable_thinking = False

    def __init__(self, controller_response, main_response=RESPONSE, cancel_controller=False):
        self.controller_response, self.main_response = controller_response, main_response
        self.cancel_controller = cancel_controller
        self.force_main, self.last_route, self.last_metrics = False, '', {}
        self.calls, self.prepared, self.scopes, self.accepted, self.rejected = [], [], [], [], []

    def begin_turn(self, scope):
        self.scopes.append(scope)
        self.force_main, self.last_route = False, ''

    def prepare(self, data, *, decision_support=None):
        self.prepared.append(deepcopy(data))

    def reject(self, detail):
        self.rejected.append(deepcopy(detail))
        self.force_main = True

    def accept(self, decision, receipt):
        self.accepted.append(deepcopy(decision))

    def stream_structured_chat(self, model, messages, cancel, *, response_schema):
        self.last_route = 'main' if self.force_main else 'controller'
        self.calls.append((self.last_route, deepcopy(messages)))
        self.last_metrics = {'agent_provider_finish_reason': 'stop'}
        if self.cancel_controller and self.last_route == 'controller':
            cancel.set()
        response = self.main_response if self.force_main else self.controller_response
        yield response if isinstance(response, str) else json.dumps(response)


def visual_adapter(bridge):
    import io
    from PIL import Image
    from pandora.visual_decision import CachedVisualDecisionAdapter

    png = io.BytesIO()
    Image.new('RGB', (8, 8), 'blue').save(png, format='PNG')
    frame = {'frame_png': png.getvalue(), 'width': 8, 'height': 8}
    adapter = CachedVisualDecisionAdapter(bridge, 'main-model')
    adapter.fast_controller_bridge = bridge
    return adapter, frame


@pytest.mark.parametrize('bad_proposal', [
    dict(RESPONSE, actions=[{'operation': 'invented'}]),
    '{"actions":',
    dict(RESPONSE, belief_updates=[{'claim': 'The item is selected.', 'status': 'supported',
                                   'support': ['f999']}]),
])
def test_visual_adapter_rejects_controller_once_and_reuses_exact_observation_without_commit(bad_proposal):
    from pandora.visual_evidence import VisualEvidenceLedger

    bridge = VisualBridge(bad_proposal)
    adapter, frame = visual_adapter(bridge)
    ledger = VisualEvidenceLedger()
    ledger.start(frame)
    before = ledger.summary()
    result = adapter.decide(frame, action_schema=ACTION_SCHEMA, goal='Inspect the selected item.',
                            evidence_ledger=ledger, notes='Previously accepted notes.')
    assert result == RESPONSE
    assert [route for route, _ in bridge.calls] == ['controller', 'main']
    assert bridge.calls[0][1] == bridge.calls[1][1]
    assert bridge.prepared[0] == bridge.prepared[1]
    assert len(bridge.rejected) == 1 and bridge.accepted == [RESPONSE]
    assert ledger.summary() == before  # Validation never executes or commits.


def test_visual_adapter_never_retries_a_rejected_main_response():
    from pandora.visual_decision import VisualDecisionError

    invalid = dict(RESPONSE, actions=[{'operation': 'invented'}])
    bridge = VisualBridge(invalid, invalid)
    adapter, frame = visual_adapter(bridge)
    with pytest.raises(VisualDecisionError):
        adapter.decide(frame, action_schema=ACTION_SCHEMA, goal='Inspect the item.')
    assert [route for route, _ in bridge.calls] == ['controller', 'main']
    assert not bridge.accepted


def test_visual_controller_still_passes_semantic_ledger_validation(monkeypatch):
    from pandora.visual_evidence import VisualEvidenceLedger

    proposal = dict(RESPONSE, belief_updates=[{'claim': 'The item is selected.',
                    'status': 'supported', 'support': ['f1']}])
    bridge = VisualBridge(proposal)
    adapter, frame = visual_adapter(bridge)
    ledger = VisualEvidenceLedger()
    ledger.start(frame)
    validations = []

    def reject_semantic_reference(updates):
        validations.append(deepcopy(updates))
        raise ValueError('Current evidence does not permit this reference.')

    monkeypatch.setattr(ledger, 'validate_belief_updates', reject_semantic_reference)
    result = adapter.decide(frame, action_schema=ACTION_SCHEMA, goal='Inspect the item.', evidence_ledger=ledger)
    assert result == RESPONSE and validations == [proposal['belief_updates']]
    assert [route for route, _ in bridge.calls] == ['controller', 'main']
    assert not ledger.summary()['counts']['decisions']


def test_visual_controller_honors_full_effective_response_schema(monkeypatch):
    def narrower_contract(schema, snapshot=None):
        schema = deepcopy(schema)
        if 'actions' in schema.get('properties', {}):
            schema['properties']['actions']['minItems'] = 2
        return schema

    monkeypatch.setattr('pandora.harness_templates.compile_schema', narrower_contract)
    bridge = VisualBridge(dict(RESPONSE, actions=[{'operation': 'inspect'}]))
    adapter, frame = visual_adapter(bridge)
    assert adapter.decide(frame, action_schema=ACTION_SCHEMA, goal='Inspect the item.') == RESPONSE
    assert [route for route, _ in bridge.calls] == ['controller', 'main']
    assert bridge.rejected[0]['category'] == 'schema_violation'


def test_visual_adapter_cancellation_cannot_trigger_main_fallback():
    from pandora.visual_decision import VisualDecisionError

    bridge = VisualBridge(RESPONSE, cancel_controller=True)
    adapter, frame = visual_adapter(bridge)
    with pytest.raises(VisualDecisionError, match='cancelled'):
        adapter.decide(frame, action_schema=ACTION_SCHEMA, goal='Inspect the item.')
    assert [route for route, _ in bridge.calls] == ['controller']
    assert not bridge.rejected and not bridge.accepted


def test_visual_adapter_guidance_scope_changes_when_same_ledger_starts_new_session():
    from pandora.visual_evidence import VisualEvidenceLedger

    bridge = VisualBridge(RESPONSE)
    adapter, frame = visual_adapter(bridge)
    ledger = VisualEvidenceLedger()
    for _ in range(2):
        ledger.start(frame)
        adapter.decide(frame, action_schema=ACTION_SCHEMA, goal='Inspect the item.', evidence_ledger=ledger)
    assert bridge.scopes[0] != bridge.scopes[1]
    assert [route for route, _ in bridge.calls] == ['controller', 'controller']
