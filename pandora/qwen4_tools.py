"""Qwen4's native chat protocol on the pinned upstream llama.cpp server.

The b12977 chat parser owns control-token prefill and reasoning separation.
Its JSON-schema grammar includes the reasoning section; an explicit host GBNF
grammar instead needs our reasoning wrapper and is not advanced by prefill.
No raw completion/template round trip or additional model pass is needed.
"""
from .cache import QWEN4_MODEL_IDS as QWEN4_MODELS
from .conversation import LlamaCppClient, LocalServiceError, bounded_messages, conversation_budget
from .qwen_reasoned_tools import QwenReasonedToolClient, reasoning_grammar


class Qwen4ToolClient(QwenReasonedToolClient):
    """Keep host schemas and phase budgets, using Qwen4-native thinking controls."""

    def __init__(self, *args, reasoning_effort='xhigh', **kwargs):
        if not isinstance(reasoning_effort, str) or reasoning_effort not in {'xhigh', 'high', 'low'}:
            raise ValueError('Qwen4 thinking effort must be xhigh, high or low; disable thinking separately.')
        for key, value in {'temperature': 1.0, 'top_p': .95, 'top_k': 20, 'min_p': 0.}.items():
            kwargs.setdefault(key, value)
        super().__init__(*args, **kwargs)
        self.reasoning_effort = reasoning_effort

    def _llama_request(self, model, messages, cancel, **options):
        # Keep the turn-local planner switch effective for ordinary chat too;
        # the shared builder otherwise resolves None from the client checkbox.
        if options.get('thinking') is None:
            from .agent_runtime import current_planning_reasoning
            planning = current_planning_reasoning()
            options['thinking'] = self.enable_thinking if planning is None else planning
        yield from super()._llama_request(model, messages, cancel, **options)

    def _stream_reasoned_structure(self, model, messages, cancel, grammar, *, idle_plan=False):
        if cancel.is_set():
            return
        if model not in QWEN4_MODELS:
            raise LocalServiceError('The Qwen4 protocol requires a registered Qwen4 model.',
                                    failure_kind='configuration')
        visible = [{'role': row.get('role'), 'content': row.get('content', '')} for row in messages]
        if bounded_messages(messages, **conversation_budget(self.sampling)) != visible:
            raise LocalServiceError('The complete task and evidence must fit before structured reasoning.',
                                    failure_kind='context')
        wrapped = reasoning_grammar(grammar)
        prior = getattr(self, '_qwen4_structure', None)
        prior_progress = getattr(self, 'generation_progress_context', None)
        self._qwen4_structure = (grammar, wrapped)
        self._active_cancel = cancel
        self.generation_progress_context = dict(prior_progress or {}, generation_pass='reasoned_structure')
        try:
            yield from self._llama_request(model, messages, cancel, grammar=grammar, idle_plan=idle_plan)
        finally:
            self._qwen4_structure = prior
            self._active_cancel = None
            self.generation_progress_context = prior_progress
            self.last_metrics['agent_structured_reasoning_protocol'] = 'qwen4_native_chat_grammar'

    def _completion_request(self, payload, cancel):
        payload = dict(payload)
        controls = dict(payload.get('chat_template_kwargs') or {})
        structure = getattr(self, '_qwen4_structure', None)
        if structure is not None:
            grammar, wrapped = structure
            if payload.get('grammar') != grammar or 'response_format' in payload:
                raise LocalServiceError('Structured output did not match the host-selected grammar.',
                                        failure_kind='configuration')
            payload['grammar'] = wrapped
            controls['enable_thinking'] = True
            # The shared request builder uses greedy sampling for a public
            # grammar. Here the grammar also encloses unconstrained reasoning.
            payload['temperature'] = self.sampling['temperature']
        thinking = controls.get('enable_thinking') is True
        controls.update(reasoning_effort=self._effective_reasoning_effort() if thinking else 'off',
                        preserve_thinking=True)
        payload['chat_template_kwargs'] = controls
        payload['reasoning_format'] = 'deepseek'
        payload['cache_prompt'] = True
        # b12977 accepts reasoning_budget_tokens and initializes its sampler from
        # the template prefill. Never rely on the old /completion start-tag hack.
        inherited_budget = payload.pop('thinking_budget_tokens', None)
        if thinking:
            budget = self._reasoning_budget(payload.get('max_tokens'))
            if type(inherited_budget) is int and inherited_budget >= 0:
                budget = min(budget, inherited_budget)
            payload['reasoning_budget_tokens'] = budget
            payload['reasoning_budget_message'] = ''
        else:
            payload.pop('reasoning_budget_tokens', None)
            payload.pop('reasoning_budget_message', None)
            self.last_metrics['agent_reasoning_budget_tokens'] = 0
            self.last_metrics['agent_reasoning_budget_scope'] = (
                getattr(self, '_routine_reasoning_scope', None) or 'disabled')
        self.last_metrics['agent_reasoning_effort'] = controls['reasoning_effort']
        self.last_metrics['agent_preserve_thinking'] = True
        return LlamaCppClient._completion_request(self, payload, cancel)
