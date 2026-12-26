"""One task, one graph/workspace; pin a cached coding model at a tool boundary."""
import hashlib
import json
import re

from .cache import is_dory_model, QWEN4_MODEL_IDS
from .cached_llama import CachedLlamaClient, cached_models, cached_runtime_options
from .coding_specialist import choose_specialist
from .qwen_reasoned_tools import QWEN_MODELS


def complete_context_fits(client, messages):
    """Require every model-visible message; never trim evidence for a handoff."""
    from .conversation import LocalServiceError, bounded_messages, conversation_budget
    visible = [{'role': row.get('role'), 'content': row.get('content', '')} for row in messages]
    try:
        return bounded_messages(visible, **conversation_budget(client.sampling),
                                allow_images=bool(getattr(client, 'supports_images', False))) == visible
    except (LocalServiceError, TypeError, ValueError):
        return False


def coding_request(messages):
    from .skill_input_sources import current_request
    request = current_request(messages)
    return coding_goal(request)


def coding_goal(text):
    """Model-selection hint only; never authorizes tools, execution or publication."""
    return isinstance(text, str) and bool(re.search(r'\b(?:blender|cadquery|cad|bpy|programming|code|coding|script|website|printable)\b', text, re.I))


def planning_coding_task(context, history=()):
    """Use saved goals and host-validated peer tool records, never new instructions."""
    agenda = context.get('agenda') or {}
    if isinstance(agenda, dict) and coding_goal(agenda.get('text', '')):
        return True
    goals = context.get('own_goals') or []
    if isinstance(goals, list) and goals and isinstance(goals[0], dict) and coding_goal(goals[0].get('text', '')):
        return True
    for row in reversed(history):
        if not isinstance(row, dict) or not isinstance(row.get('action'), dict) or not isinstance(row.get('result'), dict):
            continue
        action = row['action']
        # These records are appended only after parse_action validates the peer
        # protocol. Discussion/quoted text cannot introduce executable choices.
        call = {'action': 'mini_task', 'parameters': dict(action.get('parameters') or {}, operation=action.get('action'))}
        if choose_specialist({}, '', call) is not None:
            return True
    return False


def failed_repair_count(messages):
    """Count completed host execution/test failures, not mentions in chat or reads."""
    count = 0
    start = next((index + 1 for index in range(len(messages) - 1, -1, -1)
                  if messages[index].get('role') == 'user' and not isinstance(messages[index].get('_tool_receipt'), dict)), 0)
    for message in messages[start:]:
        receipt = message.get('_tool_receipt') if isinstance(message, dict) else None
        if not isinstance(receipt, dict):
            continue
        outcome = receipt.get('outcome') or {}
        status = outcome.get('status')
        if status in {'execution_failed', 'tests_failed', 'candidate_tests_failed'}:
            count += 1
        elif status in {'tests_passed', 'skill_saved_tested'}:
            count = 0
    return count


def prepare_conversation_client(client, settings, messages):
    if isinstance(client, SpecialistSessionClient):
        return client
    if not isinstance(client, CachedLlamaClient) or not settings.get('coding_specialist_enabled', True):
        return client
    wrapped = SpecialistSessionClient(client, settings, coding_task=coding_request(messages))
    if wrapped.coding_task:
        wrapped._consider(None, None, messages)
    return wrapped


def prepare_planning_client(client, settings, messages, *, coding_task=False, scope='idle cycle'):
    if not isinstance(client, (CachedLlamaClient, SpecialistSessionClient)) or not settings.get('coding_specialist_enabled', True):
        return client
    if not isinstance(client, SpecialistSessionClient):
        client = SpecialistSessionClient(client, settings, coding_task=coding_task)
    else:
        client.coding_task = client.coding_task or coding_task
    client.scope = scope
    if client.coding_task:
        client._consider(None, None, messages)
    return client


class SpecialistSessionClient:
    """Delegate only inference. Tool validation/dispatch and task evidence stay intact."""
    def __init__(self, primary, settings, *, coding_task=False, registry=None, factory=None):
        self.primary = self.active = primary
        self.settings = dict(settings)
        self.coding_task = coding_task
        self.model_id = primary.model_id
        self.registry = registry or cached_models
        self.factory = factory or self._create
        self.handoff = None
        self.unavailable = None
        self.unavailable_reason = None
        self.generation_progress_callback = None
        self.generation_progress_context = None
        self.scope = 'conversation turn'
        self.failed_repairs = 0

    def __getattr__(self, name):
        return getattr(self.active, name)

    @property
    def supports_tool_reconsideration(self):
        return getattr(self.active, 'supports_tool_reconsideration', False) is True

    @property
    def supports_payload_mode_routes(self):
        return getattr(self.active, 'supports_payload_mode_routes', False) is True

    @property
    def options(self):
        return self.active.options

    @property
    def last_metrics(self):
        return self.primary.last_metrics

    def _create(self, model):
        sampling = dict(self.primary.sampling)
        sampling['context_size'] = self.settings.get('agent_context',
            getattr(self.primary, 'requested_context_size', sampling['context_size']))
        runtime = dict(threads_batch=self.primary.threads_batch, gpu_reserve_mib=self.primary.gpu_reserve_mib,
            route_reasoning_budget_tokens=getattr(self.primary, 'route_reasoning_budget_tokens', 65536),
            lookup_reasoning_budget_tokens=getattr(self.primary, 'lookup_reasoning_budget_tokens', 16384),
            routine_reasoning_effort=getattr(self.primary, 'routine_reasoning_effort', 'low'))
        profile = dict(self.settings, agent_model=model)
        thinking = self.primary.enable_thinking
        if any(is_dory_model(value) for value in (model, self.settings.get('agent_model'))):
            from .config import model_tuning_for
            profile.update(model_tuning_for(self.settings, model))
            thinking = profile.get('enable_thinking', thinking)
            for field in ('temperature', 'top_p', 'top_k', 'min_p', 'max_tokens', 'context_size'):
                key = 'agent_context' if field == 'context_size' else 'agent_' + field
                if key in profile:
                    sampling[field] = profile[key]
        if model in QWEN4_MODEL_IDS or is_dory_model(model):
            # Recompute placement and engine controls for the target worker.
            runtime = cached_runtime_options(dict(profile,
                agent_native_threads=self.primary.threads, agent_native_batch_threads=self.primary.threads_batch))
        return CachedLlamaClient(self.primary.server, model_id=model,
            gpu=self.primary.gpu, gpu_device=self.primary.gpu_device, threads=self.primary.threads,
            **runtime,
            reasoning_budget_tokens=self.primary.reasoning_budget_tokens,
            **sampling, enable_thinking=thinking,
            timeout=self.primary.timeout)

    def _consider(self, action, operation, messages):
        if self.handoff is not None or self.unavailable is not None:
            return
        chosen = choose_specialist(self.settings, self.model_id, action,
                                   operation=operation, coding_task=self.coding_task,
                                   failed_repairs=max(self.failed_repairs, failed_repair_count(messages)))
        if chosen is None:
            return
        if chosen == 'qwen38-27b-ai3' and (not self.primary.gpu or self.primary.gpu_device == 'cpu'):
            # Image priority can put a CPU-capable primary on CPU temporarily.
            # AI3 has no CPU backend: keep this turn on the working primary
            # instead of pinning an impossible specialist for every retry.
            self.unavailable = chosen
            self.unavailable_reason = 'specialist_requires_gpu_unavailable_in_current_compute_mode'
            return
        if chosen not in self.registry():
            self.unavailable = chosen
            self.unavailable_reason = 'not_cached'
            return  # Never download or silently substitute an unapproved model.
        previous = self.model_id
        candidate = self.factory(chosen)
        if not complete_context_fits(candidate, messages):
            self.unavailable, self.unavailable_reason = chosen, 'complete_context_would_not_fit'
            return  # Retain the primary and all its evidence; no target inference.
        self.active = candidate
        self.model_id = chosen
        encoded = json.dumps(messages, ensure_ascii=False, separators=(',', ':'))
        self.handoff = {'source': 'pandora.coding_specialist', 'from_model': previous,
            'to_model': chosen, 'action': action, 'operation': operation,
            'context_sha256': hashlib.sha256(encoded.encode('utf8')).hexdigest(),
            'same_messages': True, 'same_tools': True, 'same_workspace': True,
            'effective_context': candidate.sampling['context_size'],
            'native_context': getattr(candidate, 'native_context_size', None),
            'scope': f'Pinned for this {self.scope}; no KV-cache transfer or new permission.'}

    def _forward(self, method, messages, cancel, *args, **kwargs):
        if cancel.is_set():
            return
        target = self.active
        if self.handoff and not complete_context_fits(target, messages):
            from .conversation import LocalServiceError
            raise LocalServiceError('The complete task and evidence no longer fit the active coding specialist context; nothing was truncated or sent. Save a task checkpoint before continuing.')
        previous_callback = getattr(target, 'generation_progress_callback', None)
        previous_context = getattr(target, 'generation_progress_context', None)
        target.generation_progress_callback = self.generation_progress_callback
        target.generation_progress_context = self.generation_progress_context
        try:
            yield from getattr(target, method)(self.model_id, messages, cancel, *args, **kwargs)
        finally:
            self.primary.last_metrics = dict(target.last_metrics)
            self.primary.last_generation_id = getattr(target, 'last_generation_id', None)
            self.primary.last_generation_text = getattr(target, 'last_generation_text', '')
            self.primary.last_metrics['agent_actual_model'] = self.model_id
            self.primary.last_metrics['agent_context_capacity'] = target.sampling['context_size']
            self.primary.last_metrics['agent_requested_context'] = getattr(target, 'requested_context_size', target.sampling['context_size'])
            self.primary.last_metrics['agent_native_context'] = getattr(target, 'native_context_size', None)
            if self.handoff:
                self.primary.last_metrics['agent_coding_handoff'] = dict(self.handoff)
            if self.unavailable:
                self.primary.last_metrics['agent_specialist_unavailable'] = self.unavailable
                self.primary.last_metrics['agent_specialist_unavailable_reason'] = self.unavailable_reason
            target.generation_progress_callback = previous_callback
            target.generation_progress_context = previous_context

    def stream_route(self, model, messages, cancel, actions=None):
        yield from self._forward('stream_route', messages, cancel, actions)

    def observe_receipts(self, messages):
        """Called by the controller before routing strips host-only metadata."""
        self.failed_repairs = failed_repair_count(messages)

    def stream_tool(self, model, messages, cancel, action, *, catalog=None, operation=None, payload_mode=None, allow_reconsider=False):
        if cancel.is_set():
            return
        self._consider(action, operation, messages)
        if allow_reconsider and not self.supports_tool_reconsideration:
            from .conversation import LocalServiceError
            raise LocalServiceError('The selected specialist does not support tool reconsideration.')
        reconsider = {'allow_reconsider': True} if allow_reconsider else {}
        if payload_mode is not None:
            if not self.supports_payload_mode_routes:
                from .conversation import LocalServiceError
                raise LocalServiceError('The selected specialist does not support selected payload modes.')
            reconsider['payload_mode'] = payload_mode
        # Keep full private Qwen reasoning, then constrain its exact selected
        # tool envelope. Public JSON still passes ordinary host validation.
        source_operation = operation in {'write', 'append', 'edit', 'replace_lines', 'execute_code', 'replace_lines_and_run'}
        if (self.handoff and (self.model_id in QWEN_MODELS or is_dory_model(self.model_id))
                and self.active.enable_thinking and action == 'mini_task' and source_operation):
            yield from self._forward('stream_reasoned_tool', messages, cancel, action, catalog=catalog, operation=operation, **reconsider)
        else:
            yield from self._forward('stream_tool', messages, cancel, action, catalog=catalog, operation=operation, **reconsider)

    def stream_reply(self, model, messages, cancel):
        yield from self._forward('stream_reply', messages, cancel)

    def stream_reply_fast(self, model, messages, cancel):
        yield from self._forward('stream_reply_fast', messages, cancel)

    def stream_chat(self, model, messages, cancel):
        yield from self._forward('stream_chat', messages, cancel)

    def stream_chat_fast(self, model, messages, cancel):
        yield from self._forward('stream_chat_fast', messages, cancel)

    def stream_route_summary(self, model, messages, cancel, actions=None, *, allow_unavailable=False):
        yield from self._forward('stream_route_summary', messages, cancel, actions, allow_unavailable=allow_unavailable)

    def stream_requirements(self, model, messages, cancel, actions, *, quotes_only=False):
        yield from self._forward('stream_requirements', messages, cancel, actions, quotes_only=quotes_only)

    def stream_grounded_plan(self, model, messages, cancel, *, catalog, actions=None):
        # Keep the provider's original finite grammar and the planner's complete
        # validate_plan/validate_grounded_call gates. Never use raw chat here.
        yield from self._forward('stream_grounded_plan', messages, cancel, catalog=catalog, actions=actions)

    def stream_plan(self, model, messages, cancel):
        yield from self._forward('stream_plan', messages, cancel)

    def stream_peer_work(self, model, messages, cancel):
        yield from self._forward('stream_peer_work', messages, cancel)

    def stream_goal_assessment(self, model, messages, cancel, choices, evidence_ids):
        yield from self._forward('stream_goal_assessment', messages, cancel, choices, evidence_ids)

    def stream_agenda_decision(self, model, messages, cancel, schema):
        yield from self._forward('stream_agenda_decision', messages, cancel, schema)

    def stream_draft_review(self, model, messages, cancel, criteria_count, passage_count):
        yield from self._forward('stream_draft_review', messages, cancel, criteria_count, passage_count)

    def stream_draft_operation(self, model, messages, cancel, group_count):
        yield from self._forward('stream_draft_operation', messages, cancel, group_count)

    def stream_draft_removals(self, model, messages, cancel, group_count):
        yield from self._forward('stream_draft_removals', messages, cancel, group_count)

    def stream_draft_edits(self, model, messages, cancel):
        yield from self._forward('stream_draft_edits', messages, cancel)

    def cancel(self):
        self.active.cancel()

