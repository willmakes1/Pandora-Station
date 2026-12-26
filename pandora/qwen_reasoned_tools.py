"""Single-generation Qwen reasoning and structured output for cached llama.cpp.

Uses the installed template, native thinking budget and complete grammar. Only public tool bytes
reach the shared provider tracker/parser; tools remain host-validated.
"""
import json
import re

from .cache import DORY2_MODEL_IDS, is_dory_model, QWEN4_MODEL_IDS
from .conversation import LlamaCppClient, LocalServiceError, bounded_messages, conversation_budget
from .conversation_grammar import selected_tool_grammar
from .routing_effort import bounded_routine_effort

QWEN_MODELS = frozenset({'qwen35-9b-q4', 'qwen36-35b-a3b-q4', 'qwen38-27b-q4', 'qwen38-27b-ai3', *QWEN4_MODEL_IDS})
_GENERATE_OPENING = {'qwen38-27b-ai3', *DORY2_MODEL_IDS}
LOOKUP_OPERATIONS = frozenset({'list', 'list_artifacts', 'read', 'read_lines', 'inspect_artifact',
    'design_list', 'tool_help', 'blender_help', 'blender_api', 'cad_help', 'cad_api', 'improvement_list'})
LOOKUP_MODES = {'research': {'read', 'context', 'verify'}, 'project': {'list', 'inspect', 'status', 'logs', 'capabilities'},
                'harness': {'list', 'brief', 'history', 'discover'}}


def validate_reasoning_budget(value):
    if type(value) is not int or not 64 <= value <= 131072:
        raise ValueError('Internal reasoning budget must be an integer from 64 to 131072 tokens.')
    return value


def reasoning_grammar(grammar, *, generated_opening=False):
    """Accept private text until its delimiter, then exactly the host grammar.

    generated_opening requires the start tag to be generated, for runtimes
    whose raw completion endpoint cannot initialize native budget prefill.
    A small prefix automaton excludes the complete closing tag from private
    text while accepting partial/overlapping prefixes. Unlike lazy activation,
    this constrains the very first public token after a forced budget boundary.
    """
    if (not isinstance(grammar, str)
            or len(re.findall(r'(?m)^[ \t]*root[ \t]*::=', grammar)) != 1
            or 'pandora-public-root' in grammar or 'pandora-thinking' in grammar):
        raise LocalServiceError('Structured reasoning requires one host grammar root.')
    # GBNF strings/classes/comments can contain the word root as literal data.
    # Rename only identifiers, including self-references in a recursive grammar.
    tokens = r'"(?:\\.|[^"\\])*"|\[(?:\\.|[^\]\\])*\]|\#[^\n]*|[A-Za-z_][A-Za-z0-9_-]*'
    public = re.sub(tokens, lambda m: 'pandora-public-root' if m.group() == 'root' else m.group(), grammar)
    private = [
        'root ::= "<think>" pandora-thinking' if generated_opening else 'root ::= pandora-thinking',
        'pandora-thinking ::= [^<]* "<" pandora-thinking-1',
    ]
    closing = '</think>'
    for index, character in enumerate(closing[1:], 1):
        # Unbounded whitespace here let Qwen spend the whole route allowance
        # on tabs after thinking, never reaching the constrained action name.
        next_rule = (f'pandora-thinking-{index + 1}' if index < len(closing) - 1
                     else '[ \\t\\n\\r]{0,8} pandora-public-root')
        private.append(f'pandora-thinking-{index} ::= "<" pandora-thinking-1 | '
                       f'{json.dumps(character)} {next_rule} | [^<{character}] pandora-thinking')
    return '\n'.join(private) + '\n' + public


class _PublicToolFilter:
    def __init__(self, *, generated_opening=False):
        self.public = False
        self.pending = ''
        self.reasoning_characters = 0
        self._opening_remaining = '<think>' if generated_opening else ''
        self.opening_characters_consumed = 0

    def feed(self, text):
        if not isinstance(text, str):
            raise LocalServiceError('Native completion returned a non-text delta.')
        self.opening_characters_consumed = 0
        if self._opening_remaining:
            count = min(len(text), len(self._opening_remaining))
            if text[:count] != self._opening_remaining[:count]:
                raise LocalServiceError('Native completion did not generate its required thinking start delimiter.')
            self._opening_remaining = self._opening_remaining[count:]
            self.opening_characters_consumed = count
            text = text[count:]
            if self._opening_remaining:
                return ''
        if self.public:
            return text
        combined = self.pending + text
        position = combined.find('</think>')
        if position >= 0:
            self.reasoning_characters += position
            self.public = True
            self.pending = ''
            return combined[position + len('</think>'):]
        self.pending = combined[-7:]
        self.reasoning_characters += len(combined) - len(self.pending)
        return ''

    def finish(self):
        self.pending = ''
        if not self.public:
            raise LocalServiceError('The model ended before its public tool output; no tool ran.')

    def clear(self):
        self.pending = ''
        self._opening_remaining = ''


class QwenReasonedToolClient(LlamaCppClient):
    """Reason directly toward the requested route/tool/plan, then constrain it."""

    def __init__(self, *args, reasoning_budget_tokens=1024, route_reasoning_budget_tokens=65536,
                 lookup_reasoning_budget_tokens=16384, routine_reasoning_effort='low', **kwargs):
        super().__init__(*args, **kwargs)
        self.reasoning_budget_tokens = validate_reasoning_budget(reasoning_budget_tokens)
        self.route_reasoning_budget_tokens = validate_reasoning_budget(route_reasoning_budget_tokens)
        self.lookup_reasoning_budget_tokens = validate_reasoning_budget(lookup_reasoning_budget_tokens)
        if routine_reasoning_effort not in ('off', 'inherit', 'low', 'high', 'xhigh'):
            raise ValueError('Routine reasoning must be off, inherit, low, high or xhigh.')
        self.routine_reasoning_effort = routine_reasoning_effort

    def _routine_structure(self):
        """Host phase metadata only; never infer a fast path from prompt text.

        Classify grounded follow-ups, selected lookups, continuation checks and
        tool-effect reviews for the configured routine effort.
        """
        context = getattr(self, 'generation_progress_context', None) or {}
        if (context.get('phase') in {'arguments', 'idle_agenda_arguments'}
                and context.get('argument_recovery') is True):
            return 'argument_correction'
        if context.get('decision_review'):
            return None
        if (context.get('phase') in {'route', 'idle_agenda_resume', 'idle_agenda_decision'}
                and context.get('routine_route') is True):
            return 'routine_route'
        if context.get('phase') == 'idle_agenda_effect_review':
            return 'tool_confirmation'
        if context.get('phase') == 'idle_read_continuation':
            return 'read_continuation'
        if context.get('phase') not in {'arguments', 'idle_agenda_arguments'}:
            return None
        if context.get('action') in {'read_self', 'read_skill'}:
            return 'lookup_arguments'
        if context.get('action') == 'mini_task' and context.get('operation') in LOOKUP_OPERATIONS:
            return 'lookup_arguments'
        if (context.get('action') == 'mini_task'
                and context.get('payload_mode') in LOOKUP_MODES.get(context.get('operation'), ())):
            return 'lookup_arguments'
        return None

    def _effective_reasoning_effort(self):
        effort = getattr(self, 'reasoning_effort', 'high')
        if getattr(self, '_routine_reasoning_scope', None) and self.routine_reasoning_effort != 'inherit':
            return bounded_routine_effort(effort, self.routine_reasoning_effort)
        return effort

    def _reasoning_budget(self, max_tokens=None):
        context = getattr(self, 'generation_progress_context', None) or {}
        scope = getattr(self, '_reasoning_budget_scope', None)
        if scope is None:
            scope = context.get('phase')
        route = scope in {'route', 'route_summary'}
        # Per-stage ceilings are owner controls, never generation targets.
        # Keep the global ceiling and finite answer-space reserve intact.
        inspection = scope in {'arguments', 'idle_agenda_arguments'} and (
            context.get('action') in {'read_self', 'read_skill'} or
            (context.get('action') == 'mini_task' and context.get('operation') in LOOKUP_OPERATIONS))
        routine = self._routine_structure()
        if routine == 'routine_route':
            route = True
        elif routine is not None:
            inspection = True
        ceiling = (self.lookup_reasoning_budget_tokens if inspection else
                   self.route_reasoning_budget_tokens if route else self.reasoning_budget_tokens)
        budget = min(self.reasoning_budget_tokens, ceiling)
        if isinstance(max_tokens, int) and max_tokens > 0:
            budget = min(budget, max_tokens * 3 // 4)
        self.last_metrics['agent_reasoning_budget_tokens'] = budget
        self.last_metrics['agent_reasoning_budget_scope'] = ('argument_correction' if routine == 'argument_correction'
            else 'metadata_arguments' if inspection else 'route' if route else 'turn')
        if routine:
            self.last_metrics['agent_routine_reasoning_scope'] = routine
        return budget

    def _stream_chat(self, model, messages, cancel, *, idle_plan=False, grammar=None,
                     allow_reply_images=False, thinking=None):
        from .agent_runtime import current_planning_reasoning
        planning = current_planning_reasoning()
        effective_thinking = ((self.enable_thinking if planning is None else planning)
                              if thinking is None else thinking)
        if idle_plan and grammar is None:
            from .reflection_grammar import IDLE_PLAN_GRAMMAR
            grammar = IDLE_PLAN_GRAMMAR
        routine = self._routine_structure() if thinking is None and grammar is not None and not allow_reply_images else None
        if effective_thinking and routine:
            # An explicit thinking=True still wins. Effort is request-local;
            # model weights, shared controls and later turns stay unchanged.
            visible = [{'role': row.get('role'), 'content': row.get('content', '')} for row in messages]
            if bounded_messages(messages, **conversation_budget(self.sampling)) != visible:
                raise LocalServiceError('The complete task and evidence must fit before structured generation.')
            previous = getattr(self, '_routine_reasoning_scope', None)
            self._routine_reasoning_scope = routine
            try:
                if self.routine_reasoning_effort == 'off':
                    yield from super()._stream_chat(model, messages, cancel, idle_plan=idle_plan,
                        grammar=grammar, allow_reply_images=allow_reply_images, thinking=False)
                else:
                    yield from self._stream_reasoned_structure(model, messages, cancel, grammar, idle_plan=idle_plan)
            finally:
                self._routine_reasoning_scope = previous
            return
        if effective_thinking and grammar is not None and not allow_reply_images:
            yield from self._stream_reasoned_structure(model, messages, cancel, grammar, idle_plan=idle_plan)
            return
        yield from super()._stream_chat(model, messages, cancel, idle_plan=idle_plan,
            grammar=grammar, allow_reply_images=allow_reply_images, thinking=thinking)

    def stream_reasoned_tool(self, model, messages, cancel, action, *, catalog=None, operation=None, payload_mode=None, allow_reconsider=False):
        # Compatibility for turn-pinned coding sessions; ordinary stream_tool
        # now follows the same single-generation protocol.
        yield from self.stream_tool(model, messages, cancel, action, catalog=catalog,
            operation=operation, payload_mode=payload_mode, allow_reconsider=allow_reconsider)

    def _stream_reasoned_structure(self, model, messages, cancel, grammar, *, idle_plan=False):
        if cancel.is_set():
            return
        if model not in QWEN_MODELS and not is_dory_model(model):
            raise LocalServiceError('This reasoning protocol requires a registered thinking template.')
        # Host-only receipt/request metadata is intentionally absent on the
        # wire. Its removal is not loss of model-visible task evidence.
        visible = [{'role': row.get('role'), 'content': row.get('content', '')} for row in messages]
        if bounded_messages(messages, **conversation_budget(self.sampling)) != visible:
            raise LocalServiceError('The complete task and evidence must fit before structured reasoning.')
        reasoning_grammar(grammar)  # Validate before any transport/template call.
        self._reasoned_tool_grammar = grammar
        self._reasoned_tool_filter = _PublicToolFilter(generated_opening=model in _GENERATE_OPENING)
        self._active_cancel = cancel
        prior_progress = getattr(self, 'generation_progress_context', None)
        self.generation_progress_context = dict(prior_progress or {}, generation_pass='reasoned_structure')
        try:
            # No new recommendation prompt, second pass or 640-character note.
            # The model reasons toward the actual requested output/evidence.
            yield from self._llama_request(model, messages, cancel, grammar=grammar, idle_plan=idle_plan)
            if not cancel.is_set():
                self._reasoned_tool_filter.finish()
        finally:
            self._reasoned_tool_filter.clear()
            self._reasoned_tool_filter = None
            self._reasoned_tool_grammar = None
            self._active_cancel = None
            self.generation_progress_context = prior_progress
            self.last_metrics['agent_structured_reasoning_protocol'] = (
                'dory_budgeted_grammar' if is_dory_model(model) else 'qwen_budgeted_grammar')

    def _completion_request(self, payload, cancel):
        grammar = getattr(self, '_reasoned_tool_grammar', None)
        if grammar is None:
            routine = getattr(self, '_routine_reasoning_scope', None)
            if routine:
                self.last_metrics['agent_reasoning_budget_tokens'] = 0
                self.last_metrics['agent_reasoning_budget_scope'] = routine
            if (payload.get('chat_template_kwargs') or {}).get('enable_thinking'):
                budget = self._reasoning_budget(payload.get('max_tokens'))
                # A finite public generation setting may already reserve a
                # smaller thinking allowance. Unlimited public output is still
                # bounded internally, independently of task lifetime.
                payload = dict(payload, thinking_budget_tokens=min(
                    budget, payload.get('thinking_budget_tokens', budget)))
            return super()._completion_request(payload, cancel)
        if payload.get('grammar') != grammar:
            raise LocalServiceError('Reasoned output grammar did not match the host-selected schema.')
        template = {'model': payload['model'], 'messages': payload['messages'], 'add_generation_prompt': True,
                    'chat_template_kwargs': {'enable_thinking': True}}
        try:
            with self._open('/apply-template', template, cancel=cancel) as response:
                if response is None or cancel.is_set():
                    return '/completion', {}
                result = json.load(response)
        except (LocalServiceError, ValueError):
            self.last_metrics['agent_failure_stage'] = 'template_transport'
            raise
        prompt = result.get('prompt') if isinstance(result, dict) else None
        if not isinstance(prompt, str) or not prompt.rstrip().endswith('<|im_start|>assistant\n<think>'):
            self.last_metrics['agent_failure_stage'] = 'thinking_prefix_mismatch'
            raise LocalServiceError('The installed model template did not provide the expected thinking prefix.')
        generated_opening = payload['model'] in _GENERATE_OPENING
        if generated_opening:
            # AI3 and Dory parse the budget/tag fields on /completion,
            # but its request schema does not read generation_prompt. Its
            # budget sampler would remain IDLE when <think> is only prefilled.
            # Preserve the template's assistant role prefix and make the eager
            # grammar generate the opening tag so native counting activates.
            prompt = prompt.rsplit('<think>', 1)[0]
        return '/completion', {
            'prompt': prompt,
            # The baseline patched runtime accepts the template's prefill.
            # AI3 instead generates the opener through the grammar above.
            **({} if generated_opening else {'generation_prompt': '<think>\n'}),
            'reasoning_budget_tokens': self._reasoning_budget(payload.get('max_tokens')),
            'reasoning_budget_start_tag': '<think>',
            'reasoning_budget_end_tag': '</think>',
            'reasoning_budget_message': '',
            'grammar': reasoning_grammar(grammar, generated_opening=generated_opening),
            # Lazy grammars cannot constrain their first triggering token.
            # A native budget can end mid-thought, so that token may be prose.
            # The eager prefix automaton constrains the boundary itself while
            # permitting arbitrary private text before the closing marker.
            'grammar_lazy': False,
            'preserved_tokens': ['<think>', '</think>'] if generated_opening else ['</think>'],
            'n_predict': payload.get('max_tokens', -1),
            # _llama_request forces zero for eager grammars. Private reasoning
            # must use the user's actual sampling choice, not that override.
            'temperature': self.sampling['temperature'], 'top_p': payload['top_p'], 'top_k': payload['top_k'],
            'min_p': self.sampling.get('min_p', 0.),
            'seed': 0, 'stream': True, 'cache_prompt': True,
            'timings_per_token': True,
        }

    def _completion_event(self, event, path):
        filtering = getattr(self, '_reasoned_tool_filter', None)
        if path != '/completion' or filtering is None:
            return super()._completion_event(event, path)
        was_public, prior_count = filtering.public, filtering.reasoning_characters
        pending_preview = filtering.pending
        text = filtering.feed(event.get('content', ''))
        tracker = getattr(self, '_generation_tracker', None)
        if not was_public and event.get('content') and tracker is not None:
            counted = filtering.reasoning_characters - prior_count
            preview = pending_preview + event.get('content', '')[filtering.opening_characters_consumed:]
            tracker.observe_reasoning(counted, text=preview[:counted])
        finish = None
        if event.get('stop'):
            kind = event.get('stop_type')
            finish = 'stop' if kind in {'eos', 'word'} else 'length' if kind == 'limit' else 'unknown'
            if event.get('truncated'):
                finish = 'length'
                self.last_metrics['agent_context_truncated'] = True
            if finish == 'stop':
                filtering.finish()
        timings = event.get('timings') or {}
        predicted = event.get('tokens_predicted')
        if predicted is None:
            predicted = timings.get('predicted_n')
        return {'choices': [{'index': 0, 'delta': {'content': text}, 'finish_reason': finish}],
                'usage': {'prompt_tokens': event.get('tokens_evaluated'),
                          'completion_tokens': predicted},
                'timings': timings}
