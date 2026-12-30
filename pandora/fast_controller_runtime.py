"""Owned local controller and model-independent visual decision bridge.

This module proposes responses only. The ordinary host validators and executor
remain the sole authority for references, permissions and committed actions.
"""
from contextlib import ExitStack, contextmanager
from copy import copy, deepcopy
import hashlib
import json


def build_controller(settings, resources):
    from .config import validate_fcm_settings
    from .fast_controller import FastController, compatible_controller_models
    from .cached_llama import CachedLlamaClient, CachedLlamaServer, cached_models
    values = validate_fcm_settings(settings)
    model = values['agent_fcm_model']
    from .fcm_effort import resolve_effort
    effort = resolve_effort(model, values['agent_fcm_effort_mode'],
                            values['agent_fcm_reasoning_effort'])
    if model not in compatible_controller_models(cached_models()):
        raise ValueError('Fast controller model is not cached or has no compatible local CPU runtime. '
                         'Download it in Models before enabling Fast controller.')
    server = CachedLlamaServer(parallel_slots=values['agent_fcm_max_workers'])
    resources.callback(server.close)
    from .model_runtimes import runtime_choices
    engine = next(key for key, label in runtime_choices(model)
                  if key in ('auto', 'llama_cpp_qwen4') and label.startswith('llama.cpp'))
    device = values.get('agent_fcm_device', 'cpu')
    client = CachedLlamaClient(server, model_id=model, gpu=device != 'cpu', gpu_device=device,
        threads=values['agent_fcm_threads'], context_size=values['agent_fcm_context'],
        max_tokens=values['agent_fcm_max_tokens'], enable_thinking=effort != 'off',
        reasoning_effort=effort if effort in ('low', 'high', 'xhigh') else 'low',
        routine_reasoning_effort='inherit',
        temperature=.1, top_p=1., top_k=50, min_p=0., runtime_engine=engine,
        gpu_reserve_mib=768, prompt_cache=True)
    # Fit the full protocol, schema and state; never silently cut the observation.
    room = max(1024, (values['agent_fcm_context'] - values['agent_fcm_max_tokens'] - 512) * 3)
    controller = FastController(client, model, max_input_chars=room,
                                max_output_chars=values['agent_fcm_max_tokens'] * 12,
                                effort_mode=values['agent_fcm_effort_mode'],
                                effort_level=values['agent_fcm_reasoning_effort'])
    from .fast_controller_pool import FastControllerPool
    controller.pool = FastControllerPool(controller, values['agent_fcm_max_workers'])
    resources.callback(controller.pool.close)
    return controller


def visual_observation(messages):
    """Separate host JSON context from the observer's complete image evidence."""
    parts = []
    decoder = json.JSONDecoder()
    for row in messages:
        if row.get('role') != 'user':
            continue
        text = row.get('content')
        if not isinstance(text, str):
            return None
        value = text.lstrip()
        if value.startswith('{'):
            try:
                packet, end = decoder.raw_decode(value)
            except ValueError:
                pass
            else:
                if isinstance(packet, dict) and ('goal' in packet or 'action_schema' in packet):
                    value = value[end:].lstrip()
        if value:
            parts.append(value)
    return '\n'.join(parts) or None


def controller_action_schema(action_schema):
    """Small action-only proposal; the full main contract is validated afterward.

    Memory edits, recall and substantial planning stay with the main model. This
    avoids sending the full archive's reference grammar on every controller step.
    """
    return {'type': 'object', 'properties': {
        'actions': {'type': 'array', 'items': deepcopy(action_schema), 'minItems': 1},
        'notes': {'type': 'string'}, 'reason': {'type': 'string'}},
        'required': ['actions', 'notes', 'reason'], 'additionalProperties': False}


class VisualControllerBridge:
    """Optional front-end to any main client using the same observer evidence."""
    def __init__(self, main, controller):
        self._state = {}
        self.main, self.controller = main, controller
        self.model_id = main.model_id
        self.supports_images = main.supports_images
        self.sampling = dict(main.sampling)
        self.enable_thinking = getattr(main, 'enable_thinking', False)
        self.reasoning_effort = getattr(main, 'reasoning_effort', None)
        self.routine_reasoning_effort = getattr(main, 'routine_reasoning_effort', None)
        self.supports_reasoning_effort = getattr(main, 'supports_reasoning_effort', False)
        self.response_schema_in_prompt = getattr(main, 'response_schema_in_prompt', False)
        self.last_metrics = {}
        self.scope = None
        self.data = None
        self.force_main = False
        self.last_route = None
        self.rejection = None
        self.turn = 0
        self.initialized = False

    def __copy__(self):
        # Effort is request-local; lifecycle/routing must be seen by the adapter
        # that owns the original bridge after a copied request is validated.
        result = object.__new__(type(self))
        result.__dict__ = dict(self.__dict__)
        return result

    def _shared(name):
        return property(lambda self: self._state.get(name),
                        lambda self, value: self._state.__setitem__(name, value))

    scope = _shared('scope')
    data = _shared('data')
    force_main = _shared('force_main')
    last_route = _shared('last_route')
    rejection = _shared('rejection')
    turn = _shared('turn')
    initialized = _shared('initialized')
    observed_input = _shared('observed_input')
    observed_messages = _shared('observed_messages')
    observation_metrics = _shared('observation_metrics')
    delegation = _shared('delegation')
    decision_support = _shared('decision_support')
    controller_notes = _shared('controller_notes')
    main_notes = _shared('main_notes')

    def begin_turn(self, scope):
        if self.scope != scope:
            self.controller.reset()
            self.initialized = False
            self.delegation = None
            self.main_notes = None
            self.controller_notes = None
        self.scope = scope
        self.turn += 1
        self.force_main = False
        self.last_route = None
        self.rejection = None
        self.data = None
        self.observed_input = None
        self.observed_messages = None
        self.observation_metrics = None
        self.decision_support = {}

    def prepare(self, data, *, decision_support=None):
        self.data = data
        self.decision_support = decision_support or {}

    def _end_delegation(self):
        self.delegation = None
        self.controller_notes = None
        self.controller.reset()

    @staticmethod
    def _rehearsal_needs_review(rehearsal):
        """Defer ordinary findings until the finite assignment returns control.

        This only reads existing receipts. A failed or unresolved execution,
        mismatched test or controller handoff still requires the main reasoner.
        Completed observations remain pending with the caller for later review.
        """
        for report in rehearsal.get('reports') or ():
            if (not isinstance(report, dict) or report.get('status') != 'completed'
                    or report.get('completed') is not True
                    or report.get('result') not in ('matched', 'observed', 'inconclusive')
                    or (report.get('measurement') or {}).get('result') == 'mismatched'
                    or (report.get('model_assessment') or {}).get('handoff')):
                return True
        return False

    def _main_required(self):
        """Use existing execution/review signals; no extra model or pixel scan."""
        if self.force_main:
            return 'controller_validation_rejected'
        if not self.initialized:
            return 'initial_main_decision'
        if self.data is None or self.delegation is None:
            return 'main_assignment_required'
        if self.delegation['remaining'] <= 0:
            return 'assignment_review_due'
        if self.data.get('action_schema') != self.delegation['action_schema']:
            return 'available_operations_changed'
        support = self.decision_support or {}
        # A newly pending comparison is the delegated job, not an observed
        # discrepancy. Failed/uncertain outcomes and changed premises still
        # return to the planner; the finite lease guarantees its later review.
        review_causes = set(support.get('review_causes') or ()) - {'pending_prediction'}
        if (support.get('active_conflict') or support.get('changed_premise')
                or support.get('local_repeat') or support.get('correction')
                or review_causes):
            return 'evidence_review_required'
        if self.data.get('previous_output_error') or self.data.get('correction'):
            return 'previous_output_rejected'
        execution = self.data.get('previous_execution') or {}
        if execution and execution.get('status') != 'completed':
            return 'execution_review_required'
        review = self.data.get('prediction_review') or {}
        if review.get('needs_review'):
            items = review.get('items') or ()
            if (not items or review.get('omitted') or any(
                    row.get('review_state') != 'pending' or not row.get('execution_complete')
                    or row.get('unresolved_belief_ids') or row.get('unresolved_belief_ids_omitted')
                    for row in items)):
                return 'prediction_review_required'
        repeat = self.data.get('repetition_feedback') or {}
        if repeat.get('recurring_transitions') or repeat.get('unchanged_operation_tail'):
            return 'repeated_transition_review'
        if self._rehearsal_needs_review(self.data.get('rehearsal') or {}):
            return 'rehearsal_report_ready'
        # Rehearse-each-decision applies when the main reasoner plans. It must
        # not revoke an already validated, bounded controller assignment merely
        # because a background slot became free. The adapter keeps the full
        # required-rehearsal schema for every main fallback.
        return None

    def reject(self, detail=None):
        self.force_main = True
        self.rejection = deepcopy(detail) if isinstance(detail, dict) else {'category': 'validation'}
        self._end_delegation()

    def accept(self, decision, receipt):
        # Only validated main decisions may replace the plan or durable notes.
        from .fast_controller import PROTOCOL
        receipt['fast_controller'] = {'model': self.controller.model_id,
            'route': self.last_route, 'protocol': PROTOCOL}
        if self.last_route == 'main':
            self.initialized = True
            self.main_notes = decision.get('notes', '')
            self._end_delegation()
            plan = decision.get('controller')
            if plan is not None and decision.get('actions') and not receipt.get('deferred_memory'):
                from .controller_delegation import validate_delegation
                plan = validate_delegation(plan, self.data['action_schema'])
                version = self._state.get('guidance_version', 0) + 1
                self._state['guidance_version'] = version
                self.controller.set_guidance(scope=self.scope, version=version,
                    text=json.dumps(plan, ensure_ascii=False, separators=(',', ':')))
                self.delegation = {'plan': plan, 'remaining': plan['max_steps'],
                                   'action_schema': deepcopy(self.data['action_schema'])}
        elif self.last_route == 'controller' and self.delegation is not None:
            self.delegation['remaining'] -= 1
        if self.rejection:
            receipt['fast_controller']['rejected'] = self.rejection

    @contextmanager
    def _progress(self, client, phase):
        """Forward existing worker events with their actual source, then restore it."""
        callback = getattr(self, 'generation_progress_callback', None)
        previous = getattr(client, 'runtime_status_callback', None)
        def runtime_status(text):
            try:
                if callable(callback):
                    callback({'stage': text, 'phase': phase, 'model': getattr(client, 'model_id', None)})
                else:
                    fallback = getattr(self, 'runtime_status_callback', None)
                    if callable(fallback):
                        fallback(text)
            except Exception:
                pass  # A display callback must not interrupt inference.
        client.runtime_status_callback = runtime_status
        try:
            with ExitStack() as scope:
                if callable(callback):
                    from .generation_diagnostics import bind_progress
                    scope.enter_context(bind_progress(client, callback, phase))
                yield
        finally:
            client.runtime_status_callback = previous

    def stream_structured_chat(self, model, messages, cancel, *, response_schema):
        from .fast_controller import ControllerRequest
        from .trial_models import _structured_text
        if model != self.model_id:
            raise ValueError('The requested model differs from the main reasoner.')
        self.last_metrics = {}
        turn = self.turn
        main = copy(self.main)
        main.enable_thinking = self.enable_thinking
        if self.reasoning_effort is not None:
            main.reasoning_effort = self.reasoning_effort
        # Both models use the same current evidence. Native main decisions keep
        # the pixels; only controller decisions need the textual perception pass.
        perception = getattr(main, 'perception', None)
        if perception is None:
            raise ValueError('Fast controller visual work needs a separate vision observer.')
        prepare = getattr(self.controller, 'prepare_residency', None)
        if callable(prepare) and not self._state.get('residency_prepared'):
            try:
                with self._progress(self.controller.client, 'fast_controller'):
                    if not prepare(cancel) or cancel.is_set():
                        return
                self._state['residency_prepared'] = True
            except Exception as exc:
                self.last_metrics = dict(agent_failure_stage='fast_controller',
                                         agent_failure_model=self.controller.model_id)
                exc.failure_stage = 'fast_controller'
                exc.model_id = self.controller.model_id
                raise
        main_reason = self._main_required()
        native_main = (getattr(main, 'observer_id', None) == self.model_id
                       and bool(getattr(main.reasoner, 'supports_images', False)))
        if main_reason and native_main:
            transformed, vision_metrics = None, {}
        elif self.observed_input == messages and self.observed_messages is not None:
            transformed, vision_metrics = self.observed_messages, self.observation_metrics
        else:
            try:
                observer = getattr(perception, 'observer', None)
                with ExitStack() as scope:
                    if observer is not None:
                        scope.enter_context(self._progress(observer, 'vision_observer'))
                    transformed, vision_metrics = perception.observe_messages(messages, cancel, sampling=self.sampling)
            except Exception:
                self.last_metrics = dict(getattr(perception, 'last_metrics', {}))
                raise
            self.observed_input = messages
            self.observed_messages = transformed
            self.observation_metrics = dict(vision_metrics)
        if cancel.is_set() or (transformed is None and not (main_reason and native_main)):
            return
        data = self.data
        verdict = None
        if main_reason is None:
            from .controller_delegation import restricted_action_schema
            plan = self.delegation['plan']
            summary = data.get('evidence_summary') or {}
            observation = visual_observation(transformed)
            revision = str(summary.get('current_observation_id') or
                           hashlib.sha256((observation or '').encode()).hexdigest()[:16])
            feedback = {k: data[k] for k in ('previous_execution', 'batch_feedback',
                'previous_output_error', 'prediction_review', 'repetition_feedback',
                'recalled_evidence', 'displayed_evidence', 'belief_evidence',
                'recently_expired_findings', 'recent_actions', 'unreviewed_predictions') if data.get(k)}
            if self.controller_notes:
                feedback['previous_controller_note_unverified'] = self.controller_notes
            memory = data.get('working_memory') or {}
            beliefs = list(memory.get('items', ()))
            detailed_ids = {row.get('id') for row in beliefs if isinstance(row, dict)}
            beliefs.extend(row for row in (memory.get('supported_context') or {}).get('items', ())
                           if row.get('id') not in detailed_ids)
            action_schema = restricted_action_schema(data['action_schema'], plan)
            request = ControllerRequest(scope=self.scope, revision=revision,
                objective=plan['goal'], observation=observation,
                response_schema=controller_action_schema(action_schema),
                instructions='\n\n'.join(row['content'] for row in transformed
                    if row.get('role') in ('system', 'developer') and isinstance(row.get('content'), str)),
                action_affordances=action_schema, beliefs=beliefs,
                notes=self.main_notes if self.main_notes is not None else data.get('notes', ''),
                feedback=feedback, require_guidance=True)
            with self._progress(self.controller.client, 'fast_controller'):
                verdict = self.controller.propose(request, cancel,
                    is_current=lambda: self.turn == turn and not cancel.is_set())
            fcm_metrics = dict(getattr(self.controller, 'last_metrics', {}))
            self.last_metrics.update(fcm_metrics)
            if verdict.route == 'cancelled' or cancel.is_set():
                return
            if verdict.route == 'act':
                # Narrow assignment authority before the ordinary full contract
                # and reference validators run. A proposal cannot renew its lease.
                proposed = verdict.response
                from .visual_decision import _validator
                permitted = _validator(request.response_schema)[1].is_valid(proposed)
                if not permitted:
                    from .fast_controller import ControllerDecision
                    verdict = ControllerDecision('escalate', reason='assignment_operations_rejected')
            if verdict.route == 'act':
                self.last_route = 'controller'
                self.controller_notes = verdict.response['notes']
                response = deepcopy(verdict.response)
                response['notes'] = self.main_notes if self.main_notes is not None else data.get('notes', '')
                self.last_metrics.update(vision_metrics, agent_fcm_route='controller',
                    agent_fcm_model=self.controller.model_id,
                    agent_visual_thinking_enabled=fcm_metrics.get('agent_fcm_reasoning_effort', 'off') != 'off')
                yield json.dumps(response, ensure_ascii=False, allow_nan=False)
                return
        if cancel.is_set() or self.turn != turn:
            return
        self.last_route = 'main'
        controller_note = self.controller_notes
        self._end_delegation()
        reasoner = copy(main.reasoner)
        reasoner.enable_thinking = self.enable_thinking
        if self.reasoning_effort is not None:
            reasoner.reasoning_effort = self.reasoning_effort
        main_messages = deepcopy(messages if native_main else transformed)
        if native_main and transformed is not None:
            observed = visual_observation(transformed)
            if observed:
                main_messages.append({'role': 'user', 'content':
                    'Observer report (model observations; check against the attached original images):\n' + observed})
        handoff = verdict.reason if verdict is not None else main_reason
        if self.initialized and handoff:
            main_messages.append({'role': 'user', 'content':
                'Controller returned control: ' + handoff +
                ('\nLast controller note (unverified): ' + controller_note if controller_note else '')})
        main_failed = False
        try:
            with ExitStack() as inference:
                priority = getattr(main, 'rehearsal_reasoner_priority', None)
                if priority is not None:
                    acquired = inference.enter_context(priority.acquire(cancel, foreground=True))
                    if not acquired:
                        return
                inference.enter_context(self._progress(reasoner, 'visual_decision'))
                if native_main:
                    yield from reasoner.stream_structured_chat(getattr(reasoner, 'model_id', model),
                        main_messages, cancel, response_schema=response_schema)
                else:
                    yield from _structured_text(reasoner, getattr(reasoner, 'model_id', model),
                        main_messages, cancel, response_schema, thinking=self.enable_thinking)
        except Exception as exc:
            main_failed = True
            exc.failure_stage = 'reasoner'
            exc.model_id = self.model_id
            raise
        finally:
            self.last_metrics = dict(getattr(reasoner, 'last_metrics', {}))
            self.last_metrics.update(vision_metrics, agent_fcm_route='main',
                agent_fcm_model=self.controller.model_id)
            if main_failed:
                self.last_metrics.update(agent_failure_stage='reasoner', agent_failure_model=self.model_id)
            if verdict is not None:
                self.last_metrics['agent_fcm_escalation'] = verdict.reason
                for key in ('agent_fcm_seconds', 'agent_fcm_route'):
                    if key == 'agent_fcm_seconds' and key in self.controller.last_metrics:
                        self.last_metrics[key] = self.controller.last_metrics[key]
            elif main_reason:
                self.last_metrics['agent_fcm_escalation'] = main_reason
