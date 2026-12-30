"""Bounded arguments for a main-selected operation; the ordinary harness executes.

Selected names and argument schemas come from the same registries as the main
reasoner. The controller cannot emit a reply, grant permission, or commit an action.
"""
from contextlib import ExitStack
from copy import deepcopy
import hashlib
import json
import threading

from .fast_controller import ControllerRequest


def _encoded(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(',', ':'))


def _digest(value):
    return hashlib.sha256(_encoded(value).encode('utf-8')).hexdigest()


def compact_context(messages, settings, task=None):
    """Keep complete current evidence and older receipt identities, never slices.

Only the exact generated tool manual is adapted: its global policy remains,
and the selected action gets its complete registry contract in the next pass.
Editable instructions and user/observation strings are never cut to fit.
"""
    from .conversation_tools import conversation_action_names, tool_instruction
    from .skill_input_sources import current_request

    task = task or {}
    current = task.get('current_request') or current_request(messages)
    original = task.get('original_request') or current
    if not isinstance(current, str) or not current.strip() or not isinstance(original, str):
        raise ValueError('The current objective is unavailable.')
    protocol = tool_instruction(conversation_action_names(settings))
    policy = protocol.partition('\nEnabled actions (only these are callable):\n')[0]
    replacement = (policy + '\nThe complete tool manual and examples are omitted from this controller pass; '
                   'the main-selected operation and complete argument contract replace them. '
                   'The controller JSON envelope replaces conversation markup. Any reply, completion '
                   'report or question to the user requires escalation to the main reasoner.')
    instructions, receipts, ordinary = [], [], []
    for index, row in enumerate(messages):
        if not isinstance(row, dict) or not isinstance(row.get('content', ''), str):
            raise ValueError('Text-only context is required.')
        content = row.get('content', '')
        if row.get('role') in ('system', 'developer'):
            instructions.append(content.replace(protocol, replacement, 1))
        elif isinstance(row.get('_tool_receipt'), dict):
            receipts.append((index, row))
        else:
            ordinary.append((index, row))
    # The full task text is separately anchored, including appended user updates.
    # Keep the last two ordinary messages as conversational context, and label
    # all older omissions. Older tool metadata retains observed IDs/revisions.
    recent = ordinary[-2:]
    observation = {
        'current_request': current,
        'recent_conversation': [deepcopy(row) for _, row in recent],
        'older_conversation_omitted': max(0, len(ordinary) - len(recent)),
        'older_tool_bodies_omitted': max(0, len(receipts) - 1),
        'older_tool_receipts': [deepcopy(row['_tool_receipt']) for _, row in receipts[:-1]],
        'latest_tool_observation': deepcopy(receipts[-1][1]) if receipts else None,
        'omission_policy': 'Omitted bodies are unavailable evidence. Retrieve missing values or escalate; never infer them.',
    }
    return original, observation, '\n\n'.join(instructions)


def _catalog(host, messages, actions, selected=None):
    from .tool_grounding import argument_catalog
    if getattr(host, 'memory', None) is None:
        return None
    if selected is None:
        return argument_catalog(host.memory, getattr(host, 'image_queue', None), messages,
            include_descriptions=True, include_knowledge='remove_knowledge' in actions,
            include_images=bool({'show_image', 'remove_artifact'}.intersection(actions)))
    if selected not in {'show_image', 'remove_artifact', 'remove_knowledge', 'read_self', 'read_skill',
                        'run_skill', 'test_skill', 'update_skill', 'code_assist', 'compare_plan',
                        'adopt_skill', 'repair_skill', 'export_draft', 'write_draft'}:
        return None
    if selected in {'read_self', 'run_skill', 'test_skill', 'update_skill', 'code_assist',
                    'compare_plan', 'adopt_skill', 'repair_skill'}:
        return argument_catalog(host.memory, getattr(host, 'image_queue', None), messages,
            include_descriptions=selected != 'read_self',
            include_test_suites=selected in {'test_skill', 'update_skill', 'adopt_skill', 'repair_skill'},
            include_configurations=selected == 'read_self')
    return _catalog(host, messages, actions)


class ConversationFastController:
    """Own a separate local worker; reset state on task/settings replacement."""
    def __init__(self):
        self._lock = threading.RLock()
        self.resources = ExitStack()
        self.controller = None
        self.signature = self.scope = None
        self.generation = 0

    def reset(self):
        with self._lock:
            self.generation += 1
            self.scope = None
            if self.controller is not None:
                self.controller.reset()

    def close(self):
        with self._lock:
            self.reset()
            self.resources.close()
            self.resources = ExitStack()
            self.controller = None
            self.signature = None

    def _ensure(self, settings, scope):
        from .config import validate_fcm_settings
        from .fast_controller_runtime import build_controller
        values = validate_fcm_settings(settings)
        signature = tuple(sorted(values.items()))
        with self._lock:
            if signature != self.signature:
                self.close()
                owned = ExitStack()
                try:
                    controller = build_controller(values, owned)
                except Exception:
                    owned.close()
                    raise
                self.resources, self.controller, self.signature = owned, controller, signature
            if self.scope != scope:
                self.reset()
                self.scope = scope
            return self.controller, self.generation, signature

    def propose(self, host, client, settings, messages, cancel, epoch, actions, *,
                selected, operation=None, payload_mode=None, task=None):
        from .config import validate_fcm_settings
        from .conversation_tools import TOOL_SCHEMAS, validate_tool_call
        from .operation_routes import (validate_selected_operation, validate_operation_binding,
                                       operation_argument_guide, operation_schema)
        from .capability_registry import parameter_schema
        from .tool_grounding import available_route_actions, validate_grounded_call

        metrics = {'agent_fcm_route': 'main', 'agent_fcm_calls': 0}
        def fallback(reason):
            metrics['agent_fcm_reason'] = reason
            return None, metrics
        try:
            objective, observation, instructions = compact_context(messages, settings, task)
            target = getattr(host, '_chat_user_update_target', None)
            scope = _digest([epoch, target, settings.get('agent_model'), (task or {}).get('task_id'), objective])
            controller, generation, signature = self._ensure(settings, scope)
            metrics['agent_fcm_model'] = controller.model_id

            def current():
                if (cancel.is_set() or epoch != host.chat_epoch or getattr(host, '_closed', False)
                        or generation != self.generation or controller is not self.controller):
                    return False
                pending = getattr(host, 'pending_user_updates', None)
                if callable(pending) and pending(target):
                    return False
                live = getattr(host, 'current', None)
                if callable(live):
                    now = live()
                    if isinstance(now, dict) and (tuple(sorted(validate_fcm_settings(now).items())) != signature
                            or now.get('agent_model') != settings.get('agent_model')):
                        return False
                return True

            catalog = _catalog(host, messages, actions)
            allowed = available_route_actions(actions, catalog)
            if selected not in allowed:
                return fallback('main_selection_unavailable')
            validate_selected_operation(selected, operation)
            if selected == 'mini_task' and operation is None:
                return fallback('main_operation_required')
            instructions = (instructions + '\nThe main reasoner selected the exact operation below. Fill its arguments '
                     'for this single call only; do not select another operation or extend the task. '
                     'Escalate for a reply, completion '
                     'report, user question, ambiguous evidence, or broader planning. '
                     'Do not change user permissions or use omitted history as evidence.')
            revision = _digest([observation, selected, operation, payload_mode, catalog])

            def decide(request, phase):
                from .generation_diagnostics import bind_progress
                emit = getattr(host, 'emit', None)
                def progress(snapshot):
                    if callable(emit) and current():
                        emit('generation_progress', epoch=epoch, progress=snapshot)
                with bind_progress(controller.client, progress, phase='fast_controller'):
                    decision = controller.propose(request, cancel, is_current=current)
                metrics['agent_fcm_calls'] += 1
                metrics['agent_fcm_' + phase + '_seconds'] = controller.last_metrics.get('agent_fcm_seconds', 0.)
                return decision

            if selected in {'reply', 'speak', 'ask_user'}:
                return fallback('main_reply_required')
            selected_catalog = _catalog(host, messages, allowed, selected)
            schema = (operation_schema(operation, payload_mode=payload_mode) if payload_mode is not None
                      else parameter_schema(selected, operation=operation, catalog=selected_catalog))
            argument_contract = {'type': 'object', 'properties': {
                'action': {'type': 'string', 'const': selected}, 'parameters': schema},
                'required': ['action', 'parameters'], 'additionalProperties': False}
            guide = (operation_argument_guide(operation, payload_mode=payload_mode)
                     if operation is not None else TOOL_SCHEMAS[selected])
            feedback = {'observed_catalog': selected_catalog,
                        'main_selected_operation': {'action': selected, 'operation': operation,
                                                    'payload_mode': payload_mode, 'max_calls': 1}}
            if selected == 'write_draft':
                from .creator_mission import creator_mission
                feedback['creator_context'] = creator_mission(settings)
            proposal = decide(ControllerRequest(scope=scope, revision=revision + ':arguments', objective=objective,
                observation=observation, response_schema=argument_contract,
                action_affordances={'action': selected, 'operation': operation,
                                    'payload_mode': payload_mode, 'guide': guide},
                instructions=instructions, feedback=feedback), 'arguments')
            if proposal.route != 'act' or not current():
                return fallback(proposal.reason or 'controller_requested_main')
            call = validate_tool_call(_encoded(proposal.response), [selected])
            call = validate_grounded_call(validate_operation_binding(call, operation, payload_mode=payload_mode), selected_catalog)
            if not current():
                return fallback('request_no_longer_current')
            metrics.update(agent_fcm_route='controller', agent_fcm_reason='', agent_selected_action=selected,
                           agent_routing_mode='main_action_then_fast_controller_arguments')
            if operation is not None:
                metrics['agent_selected_operation'] = operation
            return call, metrics
        except Exception:
            # Optional proposal failures never weaken the normal main harness.
            return fallback('controller_unavailable_or_invalid')


def propose_conversation_call(host, client, settings, messages, cancel, epoch, actions, *,
                              terminal_report=None, completion=None, project_image_binding=None,
                              turn_review=None, task=None, selected=None, operation=None, payload_mode=None):
    from .config import FCM_DEFAULTS
    owned = getattr(host, '_conversation_fcm', None)
    controller_model = settings.get('agent_fcm_model', FCM_DEFAULTS['agent_fcm_model'])
    if settings.get('agent_fcm_enabled') is not True or settings.get('agent_model') == controller_model:
        if owned is not None:
            owned.close()
        return None, {}
    from .harness_templates import has_schema_overrides
    if has_schema_overrides():
        return None, {'agent_fcm_route': 'main', 'agent_fcm_reason': 'custom_schema_review', 'agent_fcm_calls': 0}
    # These paths contain additional project/review guards in the main router.
    # A small controller cannot bypass them by selecting a tool directly.
    if (not actions or terminal_report is not None or completion is not None
            or project_image_binding is not None or turn_review):
        return None, {'agent_fcm_route': 'main', 'agent_fcm_reason': 'main_review_required', 'agent_fcm_calls': 0}
    if selected is None:
        return None, {'agent_fcm_route': 'main', 'agent_fcm_reason': 'main_selection_required', 'agent_fcm_calls': 0}
    if selected in {'reply', 'speak', 'ask_user'}:
        return None, {'agent_fcm_route': 'main', 'agent_fcm_reason': 'main_reply_required', 'agent_fcm_calls': 0}
    if selected == 'mini_task' and operation is None:
        return None, {'agent_fcm_route': 'main', 'agent_fcm_reason': 'main_operation_required', 'agent_fcm_calls': 0}
    from .reflection import LEARNING_ACTIONS
    # Durable learning, task plans, reusable methods and changed expectations
    # require main-authored content. The workspace family is refined by its
    # exact selected operation; an action sequence would delegate a new plan.
    if (selected in (LEARNING_ACTIONS - {'mini_task', 'remove_artifact', 'compare_plan'}) | {'journal', 'test_skill'}
            or selected == 'mini_task' and operation in {'harness', 'lesson', 'action_sequence', 'controller_task'}):
        return None, {'agent_fcm_route': 'main', 'agent_fcm_reason': 'main_authority_required', 'agent_fcm_calls': 0}
    boundary = getattr(host, 'conversation_user_update_boundary', None)
    if callable(boundary):
        boundary(epoch)
    if cancel.is_set() or epoch != host.chat_epoch or getattr(host, '_closed', False):
        return None, {}
    if owned is None:
        owned = host._conversation_fcm = ConversationFastController()
    result = owned.propose(host, client, settings, messages, cancel, epoch, actions,
                           selected=selected, operation=operation, payload_mode=payload_mode, task=task)
    if callable(boundary):
        boundary(epoch)
    return result
