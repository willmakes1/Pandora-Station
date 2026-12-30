"""Reusable observe/decide/act sessions and fixed offline interaction service."""
from __future__ import annotations

from copy import deepcopy
from collections import deque
import json
import threading
import time
import uuid

from .action_sequences import LinkedCancellation as _Cancellation
from .conversation import LocalServiceError
from .inference_failures import CANCELLATION_ERRORS
from .visual_decision import (CachedVisualDecisionAdapter, VisualDecisionError, VisualInferenceError,
                              followup_choices, validate_followup)


def _pixels(state):
    image = state['observation']
    return {key: image[key] for key in ('frame_png', 'width', 'height')}


def _accepted_runs(receipts):
    """Lossless run-length encoding; order and every accepted action survive."""
    runs = []
    for receipt in receipts:
        action = receipt['action']
        if runs and runs[-1]['action'] == action:
            runs[-1]['count'] += 1
        else:
            runs.append({'action': deepcopy(action), 'count': 1})
    return runs


class VisualSession:
    """The environment alone judges actions; the model sees no evaluator state.

    An environment may supply a host-only ``observation_epoch`` that changes on
    a stage/scene transition requiring a fresh decision. It stays stable during
    ordinary actions; absent tokens preserve normal model-chosen batch lengths.
    The token is compared only, never included in the model's observations.
    """
    def __init__(self, environment, planner, goal='Play the game. Your goal is to win.'):
        self.environment, self.planner, self.goal = environment, planner, goal
        self.state, self.notes, self.recent = None, '', []
        self.moves = self.resets = self.total_actions = self.invalid_decisions = 0
        self.transport_failures = self.inference_failures = 0
        self.inference_seconds = self.environment_seconds = 0.
        self.format_repair_attempts = self.format_repair_successes = self.routine_continuations = 0
        self.format_repair_seconds = 0.
        self.correction = ''
        self.last_execution = None
        self.last_sequence_receipts = []
        self.last_evidence_commit = None
        self.last_checkpoint = None
        self.previous_session = None
        from .visual_evidence import VisualEvidenceLedger
        self.evidence = VisualEvidenceLedger()
        self.recalled_evidence = None
        self.action_callback = None
        self.checkpoint_callback = None
        self._closed = self._uncertain = False
        self._operation = threading.Lock()
        self.rehearsal = None
        self._rehearsal_required = False
        self.rehearsal_callback = None
        self._rehearsal_events = deque(maxlen=8)
        self._rehearsal_pending = []
        self._rehearsal_findings = []
        self._rehearsal_premise = 0
        self._rehearsal_session = uuid.uuid4().hex

    def start(self):
        if self._closed or self.state is not None:
            raise ValueError('A visual session can only start once.')
        started = time.perf_counter()
        try:
            self.state = self.environment.reset()
            self.evidence.start(_pixels(self.state))
        finally:
            self.environment_seconds += time.perf_counter() - started
        return self.state

    def enable_rehearsal(self, *, callback=None, competition=False, required=False, preview_callback=None):
        """Enable only on an initialized adapter declaring isolated replay support."""
        from .rehearsal_environment import get_rehearsal_capabilities
        from .rehearsal_runtime import RehearsalService
        if type(required) is not bool:
            raise ValueError('Rehearse each decision must be an explicit boolean.')
        if self._closed or self.state is None or self.total_actions or self.rehearsal is not None:
            raise ValueError('Enable research rehearsal before the first live action.')
        capability = get_rehearsal_capabilities(self.environment, competition=competition)
        if not capability['available']:
            raise ValueError(capability['reason'])
        self.rehearsal_callback = callback
        self.rehearsal = RehearsalService(self.environment, self.state,
            proposer=getattr(self.planner, 'rehearsal_proposer', None),
            callback=self._rehearsal_events.append, preview_callback=preview_callback)
        self.planner.rehearsal_enabled = True
        self._rehearsal_required = self.planner.rehearsal_required = required
        self.planner.rehearsal_controller_effort_policy = deepcopy(self.rehearsal.controller_effort_policy)

    def _refresh_rehearsal(self):
        if self.rehearsal is None:
            return
        self._rehearsal_pending.extend(self.rehearsal.drain())
        self._rehearsal_pending = self._rehearsal_pending[-self.rehearsal.report_limit:]
        reports, images = [], []
        for value in self._rehearsal_pending:
            row = {key: deepcopy(value[key]) for key in (
                'scope', 'request_id', 'branch_id', 'origin', 'question', 'expected', 'status',
                'result', 'reason', 'measurement', 'completed', 'accepted_runs', 'failure_category',
                'model_assessment') if key in value}
            origin = row.get('origin', {})
            row['context_at_delivery'] = ('same_checkpoint' if
                origin.get('action_count') == self.total_actions
                and origin.get('premise_revision') == str(self._rehearsal_premise)
                else 'historical_branch_recheck_before_live_use')
            reports.append(row)
            if value.get('keyframes'):
                images.append((value['request_id'], deepcopy(value['keyframes'])))
        findings = deepcopy(self._rehearsal_findings)
        for row in findings:
            origin = row.get('origin', {})
            row['context_at_delivery'] = ('same_checkpoint' if
                origin.get('action_count') == self.total_actions
                and origin.get('premise_revision') == str(self._rehearsal_premise)
                else 'historical_branch_recheck_before_live_use')
        self.planner.rehearsal_context = {'status': self.rehearsal.status, 'reports': reports,
            'capacity': self.rehearsal.capacity, 'active_tasks': self.rehearsal.active_tasks,
            'adaptive_controller_available': callable(self.rehearsal.proposer)}
        if findings:
            self.planner.rehearsal_context['findings'] = findings
        self.planner.rehearsal_images = images
        self.flush_rehearsal_events()

    def flush_rehearsal_events(self):
        while self._rehearsal_events:
            event = self._rehearsal_events.popleft()
            if self.rehearsal_callback is not None:
                try:
                    self.rehearsal_callback(event)
                except Exception as exc:
                    self.rehearsal_display_error = type(exc).__name__

    def export_learning_checkpoint(self):
        """Carry actual session-end feedback, never an uncertain world state."""
        if self.state is None or self._uncertain:
            return None
        return deepcopy({'version': 1, 'notes': self.notes,
            'final_observation': _pixels(self.state), 'last_execution': self.last_execution,
            'executed_action_runs': (self.last_checkpoint or {}).get('executed_action_runs', []),
            'accepted_action_count': self.total_actions, 'session_ended': True,
            'terminal_observed': bool(self.state.get('terminal'))})

    def import_learning_checkpoint(self, checkpoint):
        """Import experience only into a fresh, already initialized session."""
        from .visual_decision import validate_learning_checkpoint
        if (self._closed or self.state is None or self.total_actions or self.recent
                or self.last_execution is not None or self.previous_session is not None):
            raise ValueError('Learning experience can only enter a fresh initialized session.')
        checked = validate_learning_checkpoint(checkpoint,
            notes_chars=getattr(getattr(self.planner, 'limits', None), 'notes_chars', 4000))
        self.notes = checked['notes']
        self.previous_session = checked

    def step(self, cancel):
        from .action_sequences import run_action_sequence
        from .visual_decision import _validator
        if not self._operation.acquire(blocking=False):
            raise RuntimeError('A visual decision is already running.')
        try:
            self.last_evidence_commit = None
            if self._closed or self.state is None or self._uncertain:
                raise RuntimeError('The visual session is unavailable; start a new session.')
            if self.state.get('terminal'):
                raise ValueError('This attempt has ended; close it before starting another.')
            if cancel.is_set():
                return None
            self._refresh_rehearsal()
            # The decision must satisfy the authority advertised at its start.
            # A branch finishing during inference must not add a new obligation.
            rehearsal_context = getattr(self.planner, 'rehearsal_context', None) or {}
            from .rehearsal_contract import assignment_capacity
            rehearsal_capacity = assignment_capacity(rehearsal_context)
            rehearsal_required = (self.rehearsal is not None and self._rehearsal_required
                and (rehearsal_capacity > 0 if rehearsal_capacity is not None else
                     (rehearsal_context.get('status') or {}).get('status') not in ('replaying', 'running')))
            self.last_sequence_receipts = []
            inference_started = time.perf_counter()
            deferred_memory = None
            try:
                try:
                    evidence = {}
                    if getattr(self.planner, 'supports_evidence_recall', False):
                        evidence.update(evidence_ledger=self.evidence, recalled_evidence=self.recalled_evidence)
                    if self.previous_session is not None:
                        evidence['previous_session'] = deepcopy(self.previous_session)
                    elif self.last_checkpoint is not None:
                        evidence['sequence_checkpoint'] = deepcopy(self.last_checkpoint)
                    omitted = self.total_actions - len(self.recent)
                    if omitted:
                        evidence['history_actions_omitted'] = omitted
                    decision = self.planner.decide(_pixels(self.state), action_schema=self.state['action_schema'],
                        goal=self.goal, recent=self.recent, notes=self.notes, correction=self.correction, cancel=cancel,
                        **evidence,
                        **({'execution':deepcopy(self.last_execution)} if self.last_execution else {}),
                        **({'observation_frames':[{key: frame[key] for key in ('frame_png','width','height')}
                            for frame in self.state['observation_frames']]} if self.state.get('observation_frames') else {}))
                except CANCELLATION_ERRORS:
                    cancel.set()
                    return None
                except LocalServiceError as exc:
                    if cancel.is_set():
                        return None
                    failure = VisualInferenceError(exc)
                    if failure.failure.kind == 'cancelled':
                        cancel.set()
                        return None
                    # Retry only inference. The environment has not received an
                    # action; its live state, notes and execution evidence stand.
                    self.inference_failures += 1
                    self.transport_failures += int(failure.failure.retry_same_request)
                    raise failure from exc
                if not isinstance(decision, dict):
                    raise VisualDecisionError('A decision must be a JSON object.')
                for name, default in (('notes', 4000), ('reason', 800)):
                    maximum = getattr(getattr(self.planner, 'limits', None), name + '_chars', default)
                    if not isinstance(decision.get(name), str):
                        raise VisualDecisionError('Decision notes and reason must be text.')
                actions = decision.get('actions') if 'actions' in decision else [decision.get('action')]
                recall = decision.get('recall')
                belief_updates = decision.get('belief_updates', [])
                if 'belief_updates' in decision:
                    from .visual_decision import BELIEF_UPDATES_SCHEMA
                    if (not getattr(self.planner, 'supports_evidence_recall', False)
                            or next(_validator(BELIEF_UPDATES_SCHEMA)[1].iter_errors(belief_updates), None) is not None):
                        raise VisualDecisionError('Belief updates require the public evidence archive and valid claim fields.')
                    try:
                        self.evidence.validate_belief_updates(belief_updates)
                    except (ValueError, KeyError, TypeError) as exc:
                        raise VisualDecisionError(str(exc)) from exc
                if recall is not None:
                    from .visual_decision import RECALL_SCHEMA
                    if (not getattr(self.planner, 'supports_evidence_recall', False)
                            or next(_validator(RECALL_SCHEMA)[1].iter_errors(recall), None) is not None):
                        raise VisualDecisionError('Recall requires a valid evidence request using existing archive IDs.')
                    try:
                        self.evidence.validate_recall(recall)
                    except (ValueError, KeyError, TypeError) as exc:
                        receipt = getattr(self.planner, 'last_receipt', None)
                        if isinstance(receipt, dict) and isinstance(getattr(exc, 'diagnostic', None), dict):
                            receipt['response_validation'] = deepcopy(exc.diagnostic)
                        raise VisualDecisionError(str(exc)) from exc
                validate_followup(decision, followup_choices(getattr(self.planner, 'client', None)))
                if decision.get('memory_commit', 'atomic') not in ('atomic', 'independent'):
                    raise VisualDecisionError('memory_commit must be atomic or independent.')
                if (not isinstance(actions, list) or not actions and recall is None and not belief_updates and 'preview' not in decision
                        and not decision.get('outcome_review') and not decision.get('rehearsal_review')
                        and decision.get('next_reasoning') != 'deep'):
                    raise VisualDecisionError('Select a nonempty action sequence.')
                initial_schema, validator = _validator(self.state['action_schema'])
                from .visual_experience_adapter import validate_preview
                try:
                    validate_preview(decision, validator, available=getattr(self.planner, 'supports_evidence_recall', False))
                except ValueError as exc:
                    raise VisualDecisionError(str(exc)) from exc
                controller_turn = getattr(getattr(self.planner, 'fast_controller_bridge', None), 'last_route', None) == 'controller'
                rehearsal_reviews = []
                if 'rehearsal_review' in decision:
                    from .rehearsal_findings import validate_reviews
                    try:
                        if self.rehearsal is None or controller_turn or 'preview' in decision:
                            raise ValueError('Only the main reasoner may review enabled rehearsal findings.')
                        rehearsal_reviews = validate_reviews(decision['rehearsal_review'], rehearsal_context)
                    except ValueError as exc:
                        raise VisualDecisionError(str(exc)) from exc
                if rehearsal_required and actions and not controller_turn and 'rehearsal' not in decision:
                    raise VisualDecisionError('Rehearse each decision is enabled: include a rehearsal assignment with main actions when capacity is available; choose a useful test.')
                if 'rehearsal' in decision:
                    from .rehearsal_contract import validate_rehearsal_request
                    if (self.rehearsal is None or not actions or 'preview' in decision
                            or controller_turn):
                        raise VisualDecisionError('Only an enabled main action decision may request rehearsal.')
                    try:
                        validate_rehearsal_request(decision['rehearsal'], initial_schema,
                            controller_effort_policy=self.rehearsal.controller_effort_policy,
                            max_assignments=rehearsal_capacity)
                    except ValueError as exc:
                        receipt = getattr(self.planner, 'last_receipt', None)
                        if isinstance(receipt, dict) and isinstance(getattr(exc, 'diagnostic', None), dict):
                            receipt['response_validation'] = deepcopy(exc.diagnostic)
                        raise VisualDecisionError(str(exc)) from exc
                initial_epoch = deepcopy(self.state.get('observation_epoch'))
                for action in actions:
                    if cancel.is_set():
                        return None
                    if not isinstance(action, dict) or next(validator.iter_errors(action), None) is not None:
                        raise VisualDecisionError('Each selected action must match the current action schema.')
                if any(key in decision for key in ('prediction', 'outcome_review')):
                    from .visual_predictions import validate_prediction_fields
                    if not getattr(self.planner, 'supports_evidence_recall', False):
                        raise VisualDecisionError('Prediction/review requires the public evidence archive.')
                    try:
                        validate_prediction_fields(decision, self.evidence, planned_actions=len(actions))
                    except (ValueError, KeyError, TypeError) as exc:
                        if isinstance(getattr(exc, 'diagnostic', None), dict):
                            self.planner.last_receipt['response_validation'] = deepcopy(exc.diagnostic)
                        raise VisualDecisionError(str(exc)) from exc
                draft = (getattr(self.planner, 'last_receipt', {}) or {}).get('deferred_memory')
                if draft is not None:
                    if (decision.get('memory_commit') != 'independent' or not actions
                            or any(key in decision for key in ('belief_updates', 'outcome_review'))
                            or not getattr(self.planner, 'supports_evidence_recall', False)):
                        raise VisualDecisionError('Deferred memory requires independent actions without committed bookkeeping.')
                    try:
                        deferred_memory = self.evidence.validate_deferred_memory(draft, planned_actions=len(actions))
                    except (ValueError, TypeError) as exc:
                        raise VisualDecisionError(str(exc)) from exc
            except VisualDecisionError as exc:
                if cancel.is_set():
                    return None
                from .visual_decision import VisualEvidenceError
                if isinstance(exc, VisualEvidenceError):
                    # Preparation failed before inference. Drop only the page
                    # request so the next turn can choose a smaller one.
                    self.recalled_evidence = None
                self.invalid_decisions += 1
                self.correction = str(exc)
                raise
            finally:
                inference_elapsed = time.perf_counter() - inference_started
                self.inference_seconds += inference_elapsed
                receipt = getattr(self.planner, 'last_receipt', {}) or {}
                metrics = receipt.get('metrics', {})
                repair = metrics.get('agent_format_repair', {})
                if repair.get('attempted'):
                    self.format_repair_attempts += 1
                    self.format_repair_successes += int(repair.get('accepted') is True)
                    self.format_repair_seconds += float(repair.get('elapsed_seconds', 0.))
                self.routine_continuations += int(receipt.get('reasoning_mode') == 'routine_continuation')
            if cancel.is_set():
                return None
            evidence_decision = self.evidence.begin_decision(decision['notes'], belief_updates=belief_updates,
                prediction=decision.get('prediction'), outcome_review=decision.get('outcome_review'),
                planned_actions=len(actions), deferred_memory=deferred_memory)
            self.evidence.commit_inspection(recall)
            if belief_updates or decision.get('outcome_review'):
                self._rehearsal_premise += 1
            rehearsal_submission = None
            if self.rehearsal is not None:
                if getattr(getattr(self.planner, 'fast_controller_bridge', None), 'last_route', None) != 'controller':
                    from .rehearsal_findings import retain_findings
                    self._rehearsal_findings = retain_findings(self._rehearsal_findings,
                        self._rehearsal_pending, rehearsal_reviews, limit=self.rehearsal.report_limit)
                    self._rehearsal_pending.clear()
                    if rehearsal_reviews:
                        self.planner.last_receipt['rehearsal_review'] = deepcopy(rehearsal_reviews)
                if 'rehearsal' in decision:
                    bridge_data = getattr(getattr(self.planner, 'fast_controller_bridge', None), 'data', None) or {}
                    branch_context = {'notes': decision['notes'],
                        'beliefs': deepcopy((bridge_data.get('working_memory') or {}).get('items', []))}
                    scheduled = self.rehearsal.submit(decision['rehearsal'], self.state,
                        origin={'session_id': self._rehearsal_session, 'decision_id': evidence_decision,
                                'frame_id': self.evidence.current_frame_id, 'action_count': self.total_actions,
                                'premise_revision': str(self._rehearsal_premise)}, cancel=cancel,
                        context=branch_context)
                    rehearsal_submission = scheduled
                    self.planner.last_receipt['rehearsal_submission'] = scheduled
                    if scheduled['status'] != 'scheduled':
                        rows = decision['rehearsal'] if isinstance(decision['rehearsal'], list) else [decision['rehearsal']]
                        self._rehearsal_events.append(dict(scheduled, question='; '.join(row['question'] for row in rows)))
                    self.flush_rehearsal_events()
            saved_decision = self.evidence.lookup('decisions', ids=[evidence_decision])['items'][0]
            revision_ids = [row['revision_id'] for row in saved_decision.get('belief_updates', [])]
            belief_revisions = (self.evidence.lookup('belief_revisions', ids=revision_ids,
                                limit=len(revision_ids))['items'] if revision_ids else [])
            self.planner.last_receipt.update(evidence_decision_id=evidence_decision,
                                            belief_revisions=deepcopy(belief_revisions))
            committed = {'evidence_decision_id': evidence_decision, 'belief_revisions': deepcopy(belief_revisions)}
            if 'preview' in decision:
                committed['preview'] = self.evidence.record_preview(evidence_decision, decision['preview'])
                self.planner.last_receipt['preview'] = deepcopy(committed['preview'])
            for key in ('prediction', 'outcome_review', 'deferred_memory'):
                if key in saved_decision:
                    committed[key] = deepcopy(saved_decision[key])
                    self.planner.last_receipt[key] = deepcopy(saved_decision[key])
            self.last_evidence_commit = deepcopy(committed)
            if (rehearsal_required and rehearsal_submission is not None
                    and rehearsal_submission['status'] not in ('scheduled', 'busy')):
                if cancel.is_set():
                    return None
                # Keep validated memory, but required scheduling cannot silently
                # degrade to optional. Results themselves remain asynchronous.
                self.correction = ('Required rehearsal could not be scheduled ('
                    + rehearsal_submission['status'] + '). No live actions ran. '
                    'Review rehearsal availability before retrying.')
                self.inference_failures += 1
                raise VisualInferenceError(RuntimeError(self.correction))
            if not actions:
                self.recalled_evidence = deepcopy(recall)
                self.notes, self.correction = decision['notes'], ''
                feedback = self.evidence.last_batch_feedback()
                self.planner.last_receipt['batch_feedback'] = deepcopy(feedback)
                # A read-only memory turn is not a new world checkpoint. Keep
                # the previous accepted prefix and images for later reasoning.
                return {'state': self.state, 'decision': decision, **committed,
                    'decision_receipt': deepcopy(self.planner.last_receipt),
                    'inference_seconds': inference_elapsed, 'environment_seconds': 0.,
                    'environment_unchanged': True, 'batch_feedback': deepcopy(feedback),
                    **({'recall': deepcopy(recall)} if recall is not None else {}), 'sequence_receipts': [],
                    'sequence': {'status': 'checkpoint', 'planned': 0, 'completed': 0,
                        'next_index': 0, 'remaining_actions': [],
                        'reason': ('Checked a hypothetical path. No actions executed.' if 'preview' in decision
                                   else 'Updated or retrieved public memory; no environment action executed.')}}
            environment_before = self.environment_seconds
            projection = self.evidence.experience.project(actions, self.evidence.current_frame_id)
            before_observation = deepcopy(_pixels(self.state))
            failure = []
            check_each = committed.get('prediction', {}).get('measure', {}).get('each', False)
            measurement_stop = None

            def execute(action, index):
                # The whole batch was checked against this schema before any
                # action. Reuse its validator, but inspect the live controls
                # before each execution as well as at the post-action boundary.
                if self.state.get('observation_epoch') != initial_epoch:
                    exc = VisualDecisionError('The environment changed; inspect the new observation before continuing.')
                    failure.append(exc)
                    raise exc
                if (self.state['action_schema'] != initial_schema
                        or next(validator.iter_errors(action), None) is not None):
                    exc = VisualDecisionError('The next action is no longer available; inspect the new observation.')
                    self.invalid_decisions += 1
                    failure.append(exc)
                    raise exc
                previous = _pixels(self.state)
                environment_started = time.perf_counter()
                try:
                    state = self.environment.step(action, request_id=uuid.uuid4().hex)
                except ValueError as exc:
                    self.invalid_decisions += 1
                    failure.append(VisualDecisionError('The environment rejected this action; the remaining sequence did not run.'))
                    raise failure[-1] from exc
                except BaseException as exc:
                    # An uncertain effect cannot be replayed from a stale frame.
                    self._uncertain = True
                    failure.append(exc)
                    raise
                finally:
                    elapsed = time.perf_counter() - environment_started
                    self.environment_seconds += elapsed
                self.state = state
                if self.rehearsal is not None:
                    self.rehearsal.record(action, state)
                self.notes = decision['notes']
                self.correction = ''
                self.recent.append({'action':deepcopy(action), 'observation':previous})
                limit = getattr(getattr(self.planner, 'limits', None), 'recent_actions', 8)
                self.recent = self.recent[-limit:]
                self.total_actions += 1
                if action.get('id') == 'RESET':
                    self.resets += 1
                else:
                    self.moves += 1
                return {'state':deepcopy(state), 'moves':self.moves, 'resets':self.resets,
                        'total_actions':self.total_actions, 'environment_seconds':elapsed}

            def record(index, action, result):
                nonlocal measurement_stop
                receipt = {'index':index, 'action':deepcopy(action), **result}
                self.last_sequence_receipts.append(receipt)
                before = (before_observation if index == 0 else
                          _pixels(self.last_sequence_receipts[-2]['state']))
                transition = self.evidence.record_transition(before, action, _pixels(result['state']),
                                                             decision_id=evidence_decision)
                if check_each and index + 1 < len(actions):
                    row = self.evidence.lookup('transitions', ids=[transition])['items'][0]
                    status = row['measurement']['result']
                    if status != 'matched':
                        measurement_stop = f'Predicted pixel measure {status} at {transition}. Observe before continuing.'
                self.planner.last_receipt['batch_feedback'] = self.evidence.last_batch_feedback(evidence_decision)
                # Caller-owned audit persistence completes before another action.
                # A failure here leaves this action committed and blocks replay.
                if self.action_callback is not None:
                    self.action_callback(deepcopy(receipt))

            def checkpoint():
                if self.state.get('terminal'):
                    return 'The environment reached a terminal state.'
                if self.state['action_schema'] != initial_schema:
                    return 'Available controls changed; observe before selecting more actions.'
                if self.state.get('observation_epoch') != initial_epoch:
                    return 'The environment changed; observe before selecting more actions.'
                if self.checkpoint_callback is not None:
                    return self.checkpoint_callback() or measurement_stop
                return measurement_stop

            execution = run_action_sequence(actions, execute=execute, cancel=cancel,
                                            should_stop=checkpoint, on_result=record)
            completed = len(self.last_sequence_receipts)
            self.last_execution = {'status':execution['status'], 'planned':len(actions),
                'completed':completed, 'next_index':completed,
                'remaining_actions':deepcopy(actions[completed:])}
            reason = execution.get('reason') or execution.get('error')
            if reason:
                self.last_execution['reason'] = str(reason)
            if execution['status'] == 'uncertain':
                self._uncertain = True
            # A failed evidence write can leave accepted effects without a
            # reliable recorded prefix. Never let review bookkeeping certify
            # those effects or mask the original execution failure.
            if not self._uncertain:
                self.evidence.finish_prediction(evidence_decision, self.last_execution)
                if (self.state.get('observation_epoch') != initial_epoch
                        or self.state.get('action_schema') != initial_schema):
                    from .visual_experience_adapter import VisualExperience
                    self.evidence.experience = VisualExperience()
                else:
                    self.evidence.experience.finish(evidence_decision, projection, self.last_execution,
                                                    self.evidence.current_frame_id)
                    if self.evidence.experience.preflight:
                        self.planner.last_receipt['preflight'] = deepcopy(self.evidence.experience.preflight)
                    if self.evidence.experience.comparison:
                        self.planner.last_receipt['path_check'] = deepcopy(self.evidence.experience.comparison)
            if 'prediction' in committed and not self._uncertain:
                saved = self.evidence.lookup('decisions', ids=[evidence_decision])['items'][0]
                if 'prediction_execution' in saved:
                    committed['prediction_execution'] = deepcopy(saved['prediction_execution'])
                    self.last_evidence_commit['prediction_execution'] = deepcopy(saved['prediction_execution'])
                    self.planner.last_receipt['prediction_execution'] = deepcopy(saved['prediction_execution'])
            if not self._uncertain:
                self.last_checkpoint = {'before_observation': before_observation,
                    'after_observation': deepcopy(_pixels(self.state)),
                    'executed_action_runs': _accepted_runs(self.last_sequence_receipts)}
                if completed:
                    self.previous_session = None
                    self.recalled_evidence = deepcopy(recall)
            if self._uncertain:
                if failure:
                    raise failure[-1]
                raise RuntimeError('An executed action could not be recorded; do not replay the sequence.')
            if failure and not completed:
                self.correction = str(failure[-1])
                raise failure[-1]
            if not completed and cancel.is_set():
                return None
            return {'state':self.state, 'decision':decision, **committed,
                    'decision_receipt':deepcopy(self.planner.last_receipt),
                    'batch_feedback': self.evidence.last_batch_feedback(evidence_decision),
                    'inference_seconds':inference_elapsed,
                    'environment_seconds':self.environment_seconds-environment_before,
                    'sequence':deepcopy(self.last_execution),
                    **({'recall_after_execution': deepcopy(recall)} if recall is not None and completed else {}),
                    'sequence_receipts':self.last_sequence_receipts}
        finally:
            try:
                self.flush_rehearsal_events()
            finally:
                self._operation.release()

    def close(self):
        if not self._closed:
            self._closed = True
            if self.rehearsal is not None:
                try:
                    self.rehearsal.close()
                    self.flush_rehearsal_events()
                except Exception as exc:
                    self.close_error = str(exc)
                finally:
                    self.planner.rehearsal_enabled = False
                    self._rehearsal_required = self.planner.rehearsal_required = False
                    self.planner.rehearsal_controller_effort_policy = None
                    self.planner.rehearsal_context = None
                    self.planner.rehearsal_images = []
                    self._rehearsal_pending.clear()
                    self._rehearsal_findings.clear()
            try:
                self.environment.close()
            except Exception as exc:
                self.close_error = str(exc)
            try:
                close = getattr(self.planner, 'close', None)
                if callable(close):
                    close()
            except Exception as exc:
                self.close_error = '; '.join(filter(None, (getattr(self, 'close_error', ''), str(exc))))


class VisualInteractionService:
    """One app-lifetime session; cannot coexist with operator benchmark runs."""
    def __init__(self, controller, *, environment_factory=None, catalog_provider=None, planner_factory=None):
        from .arc_environment import ArcEnvironment, catalog
        self.controller = controller
        self.environment_factory = environment_factory or ArcEnvironment
        self.catalog_provider = catalog_provider or catalog
        from .trial_models import build_visual_planner
        self.planner_factory = planner_factory or (lambda settings: build_visual_planner(
            settings, reasoning_client=controller.reasoning_client))
        self._lock = threading.RLock()
        self._cancel = threading.Event()
        self._closing = threading.Event()
        self._shutdown_lock = threading.Lock()
        self.cleanup_thread = None
        self.cleanup_complete = threading.Event()
        self._benchmark = False
        self._session = None
        self._identifier = self._environment = None
        self._receipts = {}

    @property
    def active(self):
        return self._session is not None

    def has_session(self):
        return self.active

    def reserve_benchmark(self):
        if self._closing.is_set():
            raise RuntimeError('Visual interaction service is closing.')
        if not self._lock.acquire(blocking=False):
            raise RuntimeError('A visual interaction is still running; close it before starting a benchmark.')
        try:
            if self._closing.is_set():
                raise RuntimeError('Visual interaction service is closing.')
            if self.active or self._benchmark:
                raise RuntimeError('Close the current visual interaction before starting a benchmark.')
            self._benchmark = True
        finally:
            self._lock.release()

    def release_benchmark(self):
        with self._lock:
            self._benchmark = False

    def _summary(self):
        session = self._session
        if session is None:
            return {'active':False}
        state = session.state or {}
        return {'active':True, 'interaction_id':self._identifier, 'environment':self._environment,
                'terminal':bool(state.get('terminal')), 'outcome':state.get('outcome', 'unknown'),
                'moves':session.moves, 'resets':session.resets, 'total_actions':session.total_actions,
                'invalid_decisions':session.invalid_decisions, 'inference_seconds':session.inference_seconds,
                'environment_seconds':session.environment_seconds,
                'model':getattr(session.planner, 'model_id', None), 'notes':session.notes,
                'execution':deepcopy(session.last_execution),
                'scope':'Only fixed offline environment actions; no desktop/browser/system control.'}

    def interact(self, params, cancel, request_id=None):
        # The normal mini_task validator is shared with direct service calls.
        if self._closing.is_set():
            raise RuntimeError('Visual interaction service is closing.')
        from .mini_task_contract import validate_mini_task
        params = validate_mini_task(params)
        if params['operation'] != 'visual_interact':
            raise ValueError('Expected a visual_interact operation.')
        digest = json.dumps(params, sort_keys=True, separators=(',', ':'))
        with self._lock:
            if self._closing.is_set() or cancel.is_set() or getattr(self.controller, '_closed', False):
                raise RuntimeError('Visual interaction interrupted.')
            if self._benchmark or getattr(self.controller, '_visual_trial_token', None):
                raise RuntimeError('The benchmark owns visual interactions until it finishes.')
            if request_id and request_id in self._receipts:
                previous, result = self._receipts[request_id]
                if previous != digest:
                    raise ValueError('This request identity already belongs to a different visual operation.')
                return deepcopy(result)
            command = params['command']
            if command == 'catalog':
                result = {'environments':self.catalog_provider(), 'offline_only':True}
            elif command == 'start':
                if self.active:
                    raise RuntimeError('Close the current visual interaction before starting another.')
                catalog = self.catalog_provider()
                if params['environment'] not in {row['game_id'] for row in catalog}:
                    raise ValueError('Choose an exact environment ID from the fixed offline catalog.')
                # Clear only before starting work. Shutdown during environment
                # creation must never be undone by a late startup completion.
                self._cancel.clear()
                settings = dict(self.controller.settings)
                planner = self.planner_factory(settings)
                environment = self.environment_factory(params['environment'], seed=0)
                session = VisualSession(environment, planner, params.get('goal', 'Play the game. Your goal is to win.'))
                try:
                    session.start()
                except BaseException:
                    session.close()
                    raise
                self._session, self._identifier, self._environment = session, uuid.uuid4().hex, params['environment']
                result = self._summary()
            else:
                if not self.active or params['interaction_id'] != self._identifier:
                    raise ValueError('Use the current interaction_id returned by start.')
                if command == 'step':
                    detail = self._session.step(_Cancellation(cancel, self._cancel))
                    if detail is None:
                        raise RuntimeError('Visual interaction cancelled before applying an action.')
                    result = dict(self._summary(), decision=detail['decision'],
                                  decision_receipt=detail['decision_receipt'])
                elif command == 'status':
                    result = self._summary()
                else:  # close
                    result = self._summary()
                    self._session.close()
                    self._session = None
                    result.update(active=False, closed=True)
            if self._closing.is_set():
                raise RuntimeError('Visual interaction service is closing.')
            if request_id:
                self._receipts[request_id] = (digest, deepcopy(result))
            return result

    def close(self):
        """Latch cancellation immediately; one owned cleanup thread drains work.

        Never wait on the operation lock or a guest transport from the GUI.
        The tracked thread acquires ownership only after the active action
        worker exits, and cannot race environment.close against environment.step.
        """
        self._closing.set()
        self._cancel.set()
        with self._shutdown_lock:
            if self.cleanup_thread is not None:
                return
            def cleanup():
                try:
                    with self._lock:
                        session, self._session = self._session, None
                        if session is not None:
                            session.close()
                finally:
                    self.cleanup_complete.set()
            self.cleanup_thread = threading.Thread(target=cleanup, daemon=True,
                                                   name='Pandora visual interaction cleanup')
            self.cleanup_thread.start()
