"""Optional conversation control preserves the main harness and stale-work guards."""
from copy import deepcopy
import json
import threading

import pytest

from pandora.config import FCM_DEFAULTS, DEFAULTS
from pandora.conversation_controller import ConversationControllerMixin
from pandora.fast_controller import FastController
from pandora import fast_controller_conversation as fcm


class Structured:
    model_id = FCM_DEFAULTS['agent_fcm_model']

    def __init__(self, responses, interrupt=None):
        self.responses = list(responses)
        self.requests = []
        self.last_metrics = {}
        self.interrupt = interrupt

    def stream_structured_chat(self, model, messages, cancel, *, response_schema):
        self.requests.append((deepcopy(messages), deepcopy(response_schema)))
        if self.interrupt is not None:
            self.interrupt(len(self.requests))
        response = self.responses.pop(0)
        yield json.dumps(response)


class Host(ConversationControllerMixin):
    chat_epoch = 1
    _closed = False
    memory = None

    def __init__(self):
        self.initialize_conversation_tools()


class Main:
    supports_operation_routes = True
    supports_payload_mode_routes = True

    def __init__(self):
        self.last_metrics = {}
        self.routes, self.arguments = [], []
        self.route = 'read_self'
        self.call = {'action': 'read_self', 'parameters': {
            'section': 'state', 'query': '', 'id': '', 'offset': 0, 'limit': 5}}

    def stream_route(self, model, messages, cancel, actions):
        self.routes.append((model, deepcopy(messages), tuple(actions)))
        yield self.route

    def stream_tool(self, model, messages, cancel, action, **kwargs):
        self.arguments.append((model, deepcopy(messages), action, kwargs))
        self.last_metrics = {'main_generated': True}
        yield '[tool]' + json.dumps(self.call)

    def stream_reply(self, model, messages, cancel):
        yield '[reply]main reply'


def act(response):
    return response


def consume(stream):
    text = ''
    while True:
        try:
            text += next(stream)
        except StopIteration as done:
            return text, done.value


def setup(monkeypatch, responses, *, interrupt=None):
    structured = Structured(responses, interrupt=interrupt)
    builds, closes = [], []

    def build(settings, resources):
        builds.append(dict(settings))
        resources.callback(lambda: closes.append(True))
        return FastController(structured, structured.model_id, max_input_chars=20736)

    monkeypatch.setattr('pandora.fast_controller_runtime.build_controller', build)
    settings = dict(FCM_DEFAULTS, agent_fcm_enabled=True, agent_model='arbitrary-main')
    host = Host()
    client = Main()
    messages = [{'role': 'system', 'content': 'Respect the active user request.'},
                {'role': 'user', 'content': 'Inspect the queued tasks.'}]
    cancel = threading.Event()
    return host, client, settings, messages, cancel, structured, builds, closes


def run(env, actions=('read_self',), **kwargs):
    host, client, settings, messages, cancel = env[:5]
    return consume(host._stream_conversation_choice(client, settings, messages, cancel,
                                                   host.chat_epoch, actions, **kwargs))


def test_main_selects_then_one_bounded_argument_proposal_keeps_main_identity(monkeypatch):
    env = setup(monkeypatch, [act({'action': 'read_self', 'parameters': {'section': 'tasks'}})])
    host, client, settings, messages, cancel, structured, builds, closes = env
    text, call = run(env)
    assert text == '' and call['action'] == 'read_self' and call['parameters']['section'] == 'tasks'
    assert len(client.routes) == 1 and not client.arguments and len(structured.requests) == 1
    packet = json.loads(structured.requests[0][0][1]['content'])
    assert packet['feedback']['main_selected_operation'] == {
        'action': 'read_self', 'operation': None, 'payload_mode': None, 'max_calls': 1}
    assert settings['agent_model'] == 'arbitrary-main'
    assert client.last_metrics['agent_fcm_calls'] == 1
    assert client.last_metrics['agent_fcm_route'] == 'controller'
    host._conversation_fcm.close()
    assert len(closes) == 1


def test_every_argument_delegation_requires_a_fresh_main_selection(monkeypatch):
    env = setup(monkeypatch, [act({'action': 'read_self', 'parameters': {'section': 'tasks'}})] * 2)
    assert run(env)[1]['parameters']['section'] == 'tasks'
    assert run(env)[1]['parameters']['section'] == 'tasks'
    assert len(env[1].routes) == 2 and len(env[5].requests) == 2 and not env[1].arguments


def test_delegated_arguments_keep_fast_controller_progress_label(monkeypatch):
    env = setup(monkeypatch, [act({'action': 'read_self', 'parameters': {'section': 'tasks'}})])
    phases = []
    env[5].interrupt = lambda count: phases.append(env[5].generation_progress_context['phase'])
    assert run(env)[1]['parameters']['section'] == 'tasks'
    assert phases == ['fast_controller']


def test_no_main_selection_and_main_reply_do_not_load_controller(monkeypatch):
    env = setup(monkeypatch, [])
    call, metrics = fcm.propose_conversation_call(*env[:5], env[0].chat_epoch, ['read_self'])
    assert call is None and metrics['agent_fcm_reason'] == 'main_selection_required'
    env[1].route = 'reply'
    assert run(env) == ('main reply', None)
    assert not env[5].requests and not env[6]


def test_compatibility_client_reports_main_only_selection_without_loading_controller(monkeypatch):
    env = setup(monkeypatch, [])
    class Legacy:
        last_metrics = {}

        def stream_chat(self, model, messages, cancel):
            yield '[reply]main reply'
    client = Legacy()
    assert consume(env[0]._stream_conversation_choice(client, env[2], env[3], env[4], 1, ['read_self'])) == ('main reply', None)
    assert client.last_metrics['agent_fcm_reason'] == 'main_route_selection_unavailable'
    assert not env[5].requests and not env[6]


def test_payload_mode_is_bound_to_the_main_selection(monkeypatch):
    env = setup(monkeypatch, [act({'action': 'mini_task', 'parameters': {
        'operation': 'project', 'payload': json.dumps({'mode': 'list'})}})])
    env[1].route = 'vm_project_capabilities'
    env[1].call = {'action': 'mini_task', 'parameters': {
        'operation': 'project', 'payload': json.dumps({'mode': 'capabilities'})}}
    assert run(env, ('mini_task',)) == ('', env[1].call)
    assert len(env[1].routes) == 1 and len(env[1].arguments) == 1 and len(env[5].requests) == 1
    assert env[1].arguments[0][3]['payload_mode'] == 'capabilities'
    schema = env[5].requests[0][1]['anyOf'][0]
    assert schema['properties']['parameters']['properties']['payload']['contentSchema']['properties']['mode']['const'] == 'capabilities'


@pytest.mark.parametrize('selected,operation', [
    ('update_agenda', None), ('update_knowledge', None), ('adjust_self', None), ('journal', None),
    ('test_skill', None), ('code_assist', None), ('mini_task', 'harness'), ('mini_task', 'lesson'),
    ('mini_task', 'action_sequence'), ('mini_task', 'controller_task'),
])
def test_durable_authority_and_plans_stay_with_main(monkeypatch, selected, operation):
    env = setup(monkeypatch, [])
    call, metrics = fcm.propose_conversation_call(*env[:5], env[0].chat_epoch, [selected],
                                                selected=selected, operation=operation)
    assert call is None and metrics['agent_fcm_reason'] == 'main_authority_required'
    assert not env[5].requests and not env[6]


def test_custom_schema_uses_main_without_loading_controller(monkeypatch):
    env = setup(monkeypatch, [])
    monkeypatch.setattr('pandora.harness_templates.has_schema_overrides', lambda: True)
    text, call = run(env)
    assert text == '' and call == env[1].call
    assert env[1].arguments and not env[5].requests and not env[6]


def test_default_enabled_registry_fits_without_full_workspace_contract(monkeypatch):
    from pandora.conversation_tools import conversation_action_names, tool_instruction
    from pandora.runtime_charter import RUNTIME_CHARTER
    env = setup(monkeypatch, [act({'action': 'mini_task', 'parameters': {'operation': 'list'}})])
    env[1].route = 'vm_list'
    env[2].update(DEFAULTS)
    env[2].update(agent_fcm_enabled=True, agent_model='arbitrary-main')
    # The disposable pytest installation has no workspace runtime. Represent
    # the full installed menu without starting or installing that runtime.
    actions = sorted(set(conversation_action_names(env[2])) | {'mini_task'})
    monkeypatch.setattr('pandora.conversation_tools.conversation_action_names', lambda settings: actions)
    env[3][0]['content'] = RUNTIME_CHARTER + '\nCUSTOM POLICY SENTINEL\n' + tool_instruction(actions)
    text, call = run(env, actions)
    assert text == '' and call['parameters']['operation'] == 'list', env[1].last_metrics.get('agent_fcm_reason')
    assert len(env[5].requests) == 1 and len(env[1].routes) == 1 and not env[1].arguments
    first = env[5].requests[0][0][0]['content']
    assert 'CUSTOM POLICY SENTINEL' in first
    assert 'manual and examples are omitted' in first
    second_schema = env[5].requests[0][1]['anyOf'][0]
    assert second_schema['properties']['parameters']['properties']['operation']['enum'] == ['list']


def test_custom_system_and_developer_instructions_remain_authoritative(monkeypatch):
    env = setup(monkeypatch, [act({'action': 'read_self', 'parameters': {'section': 'tasks'}})])
    system_instruction = 'Custom policy: inspect tasks without publishing artifacts.'
    developer_instruction = 'Custom workflow: preserve the existing task order exactly.'
    env[3][0]['content'] = system_instruction
    env[3].insert(1, {'role': 'developer', 'content': developer_instruction})
    assert run(env)[1]['action'] == 'read_self'
    for messages, _schema in env[5].requests:
        system, packet = messages[0]['content'], json.loads(messages[1]['content'])
        assert system_instruction in system and developer_instruction in system
        assert system.index(system_instruction) < system.index('Output schema:')
        assert system.index(developer_instruction) < system.index('Output schema:')
        assert packet['notes'] == ''
        assert all(row['role'] != 'developer' for row in packet['observation']['recent_conversation'])


@pytest.mark.parametrize('kwargs', [
    {'terminal_report': 'An unresolved observed failure.'},
    {'completion': object()}, {'turn_review': {'signals': ['check_failed']}},
    {'project_image_binding': {'projects': []}},
])
def test_main_review_guards_are_not_bypassed(monkeypatch, kwargs):
    env = setup(monkeypatch, [])
    call, metrics = fcm.propose_conversation_call(*env[:5], env[0].chat_epoch, ['read_self'],
                                                selected='read_self', **kwargs)
    assert call is None and metrics['agent_fcm_reason'] == 'main_review_required'
    assert not env[6]


@pytest.mark.parametrize('field,value', [('agent_fcm_enabled', False),
    ('agent_model', FCM_DEFAULTS['agent_fcm_model'])])
def test_disabled_and_standalone_model_skip_hybrid(monkeypatch, field, value):
    env = setup(monkeypatch, [])
    env[2][field] = value
    assert run(env) == ('', env[1].call)
    assert not env[6]


def test_standalone_default_controller_model_needs_no_duplicate_worker(monkeypatch):
    env = setup(monkeypatch, [])
    env[2]['agent_model'] = env[2].pop('agent_fcm_model')
    assert run(env) == ('', env[1].call)
    assert not env[6]


def test_unobserved_reference_falls_back_with_original_context(monkeypatch):
    env = setup(monkeypatch, [act({'action': 'read_self', 'parameters': {'section': 'skills', 'id': 'invented'}})])
    monkeypatch.setattr(fcm, '_catalog', lambda *args, **kwargs: {'skills': [], 'tasks': []})
    original = deepcopy(env[3])
    assert run(env) == ('', env[1].call)
    assert env[3] == original
    assert len(env[1].routes) == 1 and len(env[1].arguments) == 1
    assert env[1].last_metrics['agent_fcm_route'] == 'main'


def test_operation_binding_and_controller_user_question_defer_to_main(monkeypatch):
    env = setup(monkeypatch, [act({'action': 'mini_task', 'parameters': {'operation': 'read', 'path': 'x.txt'}})])
    env[1].route = 'vm_list'
    env[1].call = {'action': 'mini_task', 'parameters': {'operation': 'list'}}
    assert run(env, ('mini_task',)) == ('', env[1].call)
    assert env[1].arguments[0][3]['operation'] == 'list'
    env = setup(monkeypatch, [act({'action': 'ask_user', 'parameters': {'text': 'Choose a task.'}})])
    assert run(env) == ('', env[1].call)
    assert len(env[5].requests) == 1


def test_mid_generation_epoch_change_discards_proposal_without_main(monkeypatch):
    env = setup(monkeypatch, [act({'action': 'read_self', 'parameters': {'section': 'tasks'}})])
    env[5].interrupt = lambda count: setattr(env[0], 'chat_epoch', 2)
    assert run(env) == ('', None)
    assert len(env[5].requests) == 1 and not env[1].arguments


def test_queued_user_steering_reaches_existing_boundary(monkeypatch):
    from pandora.user_updates_controller import UserUpdatePending
    env = setup(monkeypatch, [act({'action': 'read_self', 'parameters': {'section': 'tasks'}})])
    pending = []
    env[0].pending_user_updates = lambda target: bool(pending)
    def boundary(epoch):
        if pending:
            raise UserUpdatePending()
    env[0].conversation_user_update_boundary = boundary
    env[5].interrupt = lambda count: pending.append(True)
    with pytest.raises(UserUpdatePending):
        run(env)
    assert len(env[5].requests) == 1 and not env[1].arguments


def test_task_reset_and_settings_change_retire_only_owned_resources(monkeypatch):
    responses = [act({'action': 'read_self', 'parameters': {'section': 'tasks'}})]
    env = setup(monkeypatch, responses * 3)
    run(env)
    owned = env[0]._conversation_fcm
    generation = owned.generation
    env[0].chat_epoch += 1
    run(env)
    assert owned.generation > generation and len(env[6]) == 1
    env[2]['agent_fcm_threads'] += 1
    run(env)
    assert len(env[6]) == 2 and len(env[7]) == 1


def test_context_preserves_objective_steering_receipt_refs_and_labels_omissions(monkeypatch):
    settings = dict(FCM_DEFAULTS)
    receipt = {'activity_id': 'known-id', 'call': {'action': 'read_self'}, 'revision': 4}
    messages = [{'role': 'user', 'content': 'older context'},
                {'role': 'assistant', 'content': 'older response'},
                {'role': 'user', 'content': 'original request'},
                {'role': 'user', 'content': 'earlier entire tool body', '_tool_receipt': receipt},
                {'role': 'user', 'content': 'latest entire tool body', '_tool_receipt': {'activity_id': 'last-id'}}]
    objective, observation, notes = fcm.compact_context(messages, settings,
        {'original_request': 'original request', 'current_request': 'original request\nNew user steering exactly.'})
    assert objective == 'original request'
    assert observation['current_request'].endswith('New user steering exactly.')
    assert observation['latest_tool_observation']['content'] == 'latest entire tool body'
    assert observation['older_tool_receipts'] == [receipt]
    assert observation['older_conversation_omitted'] == 1 and observation['older_tool_bodies_omitted'] == 1
    env = setup(monkeypatch, [])
    env[3][-1]['content'] = 'Large request kept whole. ' * 1000
    assert run(env) == ('', env[1].call)
    assert not env[5].requests
    assert env[1].last_metrics['agent_fcm_reason'] == 'controller_context_budget'
