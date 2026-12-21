"""Validated foreground access to Pandora's existing local action families.

Called synchronously by the conversation worker. Only trusted closures cross
``ui_call``; the model provides a validated reflection plan, never code for Qt,
SQL, shell commands, paths, native desktop input, or new host capabilities.
"""
from __future__ import annotations

from copy import deepcopy
from contextvars import copy_context
from dataclasses import replace
import json
import time

from .capture_controller import capture_context
from .modification_log import COMMIT_LOCK
from .reflection import ReflectionEngine, ReflectionError, ReflectionPolicy, allowed_actions, validate_plan


class ConversationActionCancelled(RuntimeError):
    pass


class ConversationActions:
    """Execute one bounded plan; image generation returns a terminal handoff.

    ``settings`` and ``controls`` are snapshots captured on the GUI thread.
    ``ui_call(callback, cancel)`` must check turn identity and cancellation on
    the GUI thread before invoking our callback, then return its result. It
    must stop waiting if cancelled/shutting down, without executing late work.
    The foreground caller has already paused and drained idle work.
    """
    def __init__(self, controller, *, settings, controls, ui_call, emit=None, policy_provider=None,
                 turn_context=None, input_sources=None, request_context=None):
        self.controller = controller
        self.settings = deepcopy(settings)
        self.controls = deepcopy(controls)
        self.ui_call = ui_call
        self.emit = emit or controller.emit
        self.policy_provider = policy_provider
        self.memory = controller.memory
        self.input_sources = deepcopy(input_sources or {})
        self.request_context = request_context
        self.storage = controller.idle.storage
        self.reader = controller.idle.reader
        self.engine = ReflectionEngine(self.memory, controller.character_state)
        context = {'session_id': getattr(controller, 'memory_session_id', None),
                   'speaker_id': getattr(controller, 'active_speaker_id', None),
                   'prompt_id': str(getattr(controller, 'chat_epoch', 0))}
        if turn_context is not None:
            if not isinstance(turn_context, dict) or set(turn_context) - set(context):
                raise ValueError('Turn context accepts only trusted session, speaker and prompt identifiers.')
            if any(value is not None and (not isinstance(value, str) or len(value) > 140)
                   for value in turn_context.values()):
                raise ValueError('Turn identifiers must be bounded strings or None.')
            context.update(turn_context)
        self.session_id, self.speaker_id, self.prompt_id = (context[key]
            for key in ('session_id', 'speaker_id', 'prompt_id'))
        self.activity = None
        self.deadline = None
        from .workspace_effects import WorkspaceEffects
        self.workspace_effects = WorkspaceEffects()

    def _check(self, cancel):
        if cancel.is_set() or getattr(self.controller, '_closed', False):
            raise ConversationActionCancelled('Conversation action interrupted.')
        if self.deadline is not None and time.monotonic() > self.deadline:
            raise ConversationActionCancelled('Conversation action deadline exceeded.')

    def _read_policy_on_ui(self):
        if self.policy_provider is not None:
            policy = self.policy_provider()
        else:
            defaults = ReflectionPolicy()
            current = self.controller.current()
            policy = replace(defaults, **{key: current.get('reflection_' + key, getattr(defaults, key))
                for key in ('allow_knowledge', 'allow_learning', 'allow_research', 'allow_skills', 'max_activity_seconds')},
                autonomous_decisions=current.get('autonomous_decisions', True),
                allow_owner_email=current.get('owner_email_enabled', False))
        if not isinstance(policy, ReflectionPolicy):
            raise ReflectionError('Conversation capability policy is unavailable.')
        # User-directed conversation is independent of autonomous idle timing and
        # automatic-image permission/rates. The chat loop bounds tool count and
        # allows one terminal image request; the renderer still enforces storage.
        return replace(policy, enabled=True, allow_images=True)

    def _policy(self, cancel):
        self._check(cancel)
        self.engine.policy = self.ui_call(self._read_policy_on_ui, cancel)
        return self.engine.policy

    def _authorize(self, action, cancel):
        policy = self._policy(cancel)
        # A stale saved question is handled by a no-op decision receipt, never
        # by the question-creation branch. It remains absent from tool menus.
        if action == 'ask_user' and policy.autonomous_decisions:
            return
        if action not in allowed_actions(policy):
            raise ReflectionError(f'{action} is disabled by the current capability settings.')

    def _ui(self, callback, cancel):
        self._check(cancel)
        def guarded():
            self._check(cancel)
            return callback()
        return self.ui_call(guarded, cancel)

    def record_protocol_failure(self, reason, cancel, *, rejected_selection=None):
        """Persist bounded failure evidence; never a tool or executable plan."""
        if not isinstance(reason, str): raise ValueError('Protocol failure must be text.')
        self.deadline = None
        self._policy(cancel)  # The GUI gate verifies the current turn/lifetime.
        reason = reason[:480]
        before_size = self.controller.idle._memory_size()
        allocation = self.storage.reserve(128 * 1024**2)
        try:
            with self.engine._lock:
                self._check(cancel)
                activity = self.memory.create_activity({'origin': 'conversation_protocol',
                    'session_id': self.session_id, 'prompt_id': self.prompt_id}, now=time.time(), manual=True)
                return self.memory.transition_activity(activity['id'], now=time.time(),
                    run_token=activity['run_token'], status='failed', reason=reason,
                    result={'conversation_rejection': {'reason': reason, 'output_excerpt': '',
                        'truncated': False, 'provenance': 'assistant_generated_untrusted_diagnostic',
                        'executed': False, **({'rejected_selection': dict(rejected_selection)}
                                             if rejected_selection else {})}})
        finally:
            try: growth = max(0, self.controller.idle._memory_size() - before_size)
            except (ValueError, RuntimeError, OSError):
                # Retain a conservative charge until the next normal inventory.
                growth = 128 * 1024**2
            self.storage.commit(allocation, max(growth, 128 * 1024))

    def save_context_checkpoint(self, request, entries, previous, cancel):
        """Persist a host-authored index of exact tool receipts for later retrieval."""
        import hashlib
        self._check(cancel)
        source = json.dumps(request.get('content'), ensure_ascii=False, allow_nan=False)
        original = ({'content': request.get('content')} if len(source) <= 8000 else
                    {'content_omitted': True, 'sha256': hashlib.sha256(source.encode('utf8')).hexdigest(),
                     'session_id': self.session_id, 'prompt_id': self.prompt_id})
        payload = {'type': 'conversation_context_checkpoint', 'original_request': original,
                   'previous_checkpoint_id': previous, 'observations': entries,
                   'provenance': 'host_receipt_index', 'source_payloads_omitted': True}
        before_size = self.controller.idle._memory_size()
        allocation = self.storage.reserve(128 * 1024**2)
        try:
            with self.engine._lock:
                self._check(cancel)
                activity = self.memory.create_activity({'origin': 'conversation_tool',
                    'phase': 'context_checkpoint', 'session_id': self.session_id,
                    'prompt_id': self.prompt_id}, now=time.time(), manual=True)
                saved = self.memory.transition_activity(activity['id'], now=time.time(),
                    run_token=activity['run_token'], status='completed', result=payload)
                return saved['id']
        finally:
            try: growth = max(0, self.controller.idle._memory_size() - before_size)
            except (ValueError, RuntimeError, OSError): growth = 128 * 1024**2
            self.storage.commit(allocation, max(growth, 128 * 1024))

    def save_task_handoff(self, payload, cancel):
        """Save a host evidence checkpoint; this does not complete its task."""
        from .task_handoff import validate_task_handoff
        self._check(cancel)
        payload = validate_task_handoff(payload)
        before_size = self.controller.idle._memory_size()
        allocation = self.storage.reserve(128 * 1024**2)
        try:
            with self.engine._lock:
                self._check(cancel)
                activity = self.memory.create_activity({'origin': 'conversation_tool',
                    'phase': 'task_handoff', 'session_id': self.session_id,
                    'prompt_id': self.prompt_id}, now=time.time(), manual=True)
                saved = self.memory.transition_activity(activity['id'], now=time.time(),
                    run_token=activity['run_token'], status='completed', result=payload)
                return saved['id']
        finally:
            try: growth = max(0, self.controller.idle._memory_size() - before_size)
            except (ValueError, RuntimeError, OSError): growth = 128 * 1024**2
            self.storage.commit(allocation, max(growth, 128 * 1024))

    def record_build_request(self, request, cancel):
        """Save the user's exact build request before model selection can fail."""
        from .project_intake import record_build_request
        self.deadline = None
        self._authorize('mini_task', cancel)
        before_size = self.controller.idle._memory_size()
        allocation = self.storage.reserve(128 * 1024**2)
        try:
            with self.engine._lock:
                self._check(cancel)
                return record_build_request(self.memory, request,
                    session_id=self.session_id, prompt_id=self.prompt_id)
        finally:
            try: growth = max(0, self.controller.idle._memory_size() - before_size)
            except (ValueError, RuntimeError, OSError): growth = 128 * 1024**2
            self.storage.commit(allocation, max(growth, 128 * 1024))

    def resume_build_request(self, checkpoint, cancel):
        """Resolve existing work read-only; a new prompt never clones old work."""
        from .project_intake import find_build_request
        from .work_eligibility import assert_work_eligible
        self.deadline = None
        self._authorize('mini_task', cancel)
        original = checkpoint['payload']['original_request']
        found = find_build_request(self.memory, checkpoint['original_request'],
            session_id=original.get('session_id'), prompt_id=original.get('prompt_id'))
        activity = self.memory.get_activity(checkpoint['activity_id'])
        if not activity:
            raise ValueError('The saved continuation receipt is unavailable.')
        task_id = found.get('work_item_id') or activity.get('harness_work_item_id', '')
        assert_work_eligible(self.memory, activity=activity, work_item_id=task_id)
        if task_id and not found.get('work_item_id'):
            rows = self.memory.harness_records('tasks', ident=task_id, include_phase=False)
            if rows:
                found = {'status': 'existing', 'work_item_id': task_id, 'task_status': rows[0]['status'],
                         'focused': rows[0].get('agenda_id') == self.memory.current_agenda().get('id')}
        return found

    def execute(self, raw, cancel):
        plan = validate_plan(raw)
        input_source = None
        if plan['action'] == 'run_skill':
            from .skill_input_sources import resolve_input
            parameters, input_source = resolve_input(plan['parameters'], self.input_sources)
            plan = dict(plan, parameters=parameters)
        self.deadline = None
        self._authorize(plan['action'], cancel)
        if self.engine.policy.max_activity_seconds is not None:
            self.deadline = time.monotonic() + self.engine.policy.max_activity_seconds
        before_size = self.controller.idle._memory_size()
        # Larger workspace source must fit the durable plan, its transition
        # records and transaction overhead, without penalizing ordinary calls.
        plan_bytes = len(json.dumps(plan, ensure_ascii=False, separators=(',', ':')).encode('utf8'))
        allocation = self.storage.reserve(128 * 1024**2 + 4 * plan_bytes)
        self.activity = None
        try:
            self._check(cancel)
            with self.engine._lock:
                self.activity = self.memory.create_activity({'origin': 'conversation_tool',
                    'session_id': self.session_id, 'prompt_id': self.prompt_id}, now=time.time(), manual=True)
                activity = self.activity
                # Same exact plan validator and run-token transaction as idle;
                # foreground images do not consume automatic image allowances.
                self.activity = self.memory.transition_activity(activity['id'], now=time.time(),
                    run_token=activity['run_token'], step=1, plan=plan)
            frozen = {'actor': 'reflection', 'source': 'conversation_tool', 'session_id': self.session_id or '',
                      'prompt_id': self.prompt_id, 'activity_id': self.activity['id']}
            with capture_context(self.controller, 'reflection', 'conversation_tool', frozen=frozen):
                result = (self._skill(plan['parameters'], cancel) if plan['action'] == 'run_skill'
                          else self._primitive(plan['action'], plan['parameters'], cancel, operation='remove'))
                if input_source is not None:
                    result['input_source'] = input_source
                self._check(cancel)
                handoff = result.pop('_image_handoff', None)
                if handoff is not None:
                    result['image_handoff'] = {'prompt': handoff, 'status': 'pending_render'}
                finished = self.engine.complete(self.activity['id'], self.activity['run_token'], result)
                # These are presentation updates after a durable completion.
                # A broken widget must not turn the committed action into a
                # reported failure (and invite a duplicate mutation).
                presentation_errors = []
                for stage, callback in (
                    ('draft_preview', lambda: self._present_draft(plan['action'], result, cancel)),
                    ('character_state', lambda: self._ui(lambda: self.controller.window.set_character_state(
                        self.controller.character_state.snapshot()), cancel)),
                ):
                    try:
                        callback()
                    except ConversationActionCancelled:
                        raise
                    except Exception:
                        self._check(cancel)
                        presentation_errors.append(stage)
            response = {'action': plan['action'], 'status': 'handoff' if handoff is not None else 'completed',
                        'activity_id': finished['id'], 'result': result}
            if presentation_errors:
                response['presentation_errors'] = presentation_errors
            if handoff is not None:
                response['result'] = dict(result, prompt=handoff)
            return response
        except Exception as exc:
            if self.activity is not None:
                try:
                    if isinstance(exc, ConversationActionCancelled) or cancel.is_set():
                        self.memory.transition_activity(self.activity['id'], now=time.time(), status='cancelled',
                                                        reason='Conversation interrupted; committed changes are retained.')
                    else:
                        self.engine.fail(self.activity['id'], self.activity['run_token'], str(exc)[:480], error=exc)
                except (ValueError, RuntimeError, OSError):
                    pass  # Completion or another cancellation may already be durable.
            raise
        finally:
            growth = max(0, self.controller.idle._memory_size() - before_size)
            self.storage.commit(allocation, max(growth, 128 * 1024))
            self.activity = None

    def _active(self, cancel):
        self._check(cancel)
        return self.engine._active(self.activity['id'], self.activity['run_token'], time.time())

    def _read_self(self, params):
        from .self_inspection import inspect_self
        c = self.controller
        result = inspect_self(self.memory, params, settings=self.settings,
            state=c.character_state.snapshot(), controls=self.controls, policy=self.engine.policy,
            session_id=self.session_id, speaker_id=self.speaker_id,
            tasks=c.image_queue.snapshot() if hasattr(c, 'image_queue') else None, foreground=True,
            code_runtime=c.code_assist_service.status() if hasattr(c, 'code_assist_service') and params['section'] == 'code_jobs' else None)
        if params['section'] == 'capabilities':
            result['actions'].append('show_image')
            result.update(execution_context='foreground_conversation',
                          idle_enabled=bool(self.settings.get('reflection_enabled', False)))
        return result

    def _primitive(self, action, params, cancel, *, operation, workflow_step=None):
        self._authorize(action, cancel)
        self._active(cancel)
        if workflow_step is None:
            steps = [{'action': action, 'parameters': params}]
            no_progress = self.workspace_effects.preflight(self.request_context, steps)
            if no_progress is not None:
                return {'resolved_steps': steps, 'skill_prepared': True, 'next_step': 0,
                        'results': [], 'workflow_effects': no_progress}
        result = self._primitive_unchecked(action, params, cancel, operation=operation,
                                           workflow_step=workflow_step)
        self.workspace_effects.observe(action, params, result)
        return result

    def _primitive_unchecked(self, action, params, cancel, *, operation, workflow_step=None):
        c = self.controller
        if action == 'email_owner':
            from .owner_email import execute_email
            from .skill_workspace import step_activity_id
            return execute_email(params, memory=self.memory,
                activity_id=step_activity_id(self.activity['id'], workflow_step), cancel=cancel, storage=self.storage)
        if action == 'generate_image':
            return {'_image_handoff': params['prompt'], 'status': 'pending_render'}
        if action == 'mini_task':
            from .mini_task import execute_mini_task
            from .skill_workspace import step_activity_id
            def authorize_workspace_step():
                self._authorize('mini_task', cancel)
                self._active(cancel)
            return execute_mini_task(params, activity_id=step_activity_id(self.activity['id'], workflow_step),
                                     parent_activity_id=self.activity['id'],
                                     cancel=cancel, controller=c, authorize=authorize_workspace_step,
                                     invocation_source='conversation',
                                     on_sequence_step=lambda step, receipt:
                                         self.workspace_effects.observe('mini_task', step, receipt))
        if action == 'export_draft':
            from .drafts import export_draft
            with self.engine._lock:
                self._active(cancel)
                if 'from_step' in params:
                    from .workflow_drafts import export_workflow_draft
                    return export_workflow_draft(self.memory, self.activity['id'], self.activity['run_token'],
                        workflow_step, {'action': action, 'parameters': params}, storage_budget=self.storage, cancel=cancel)
                return export_draft(self.memory, params['id'], storage_budget=self.storage, cancel=cancel)
        if action in {'code_assist','compare_plan'}:
            self._ui(c.update_code_assist_policy, cancel)
            if action=='compare_plan':params=dict(params,operation='compare')
            return c.code_assist_service.submit(params, cancel=cancel,
                **({'request_context': self.request_context} if params['operation'] == 'plan' else {}))
        if action == 'repair_skill':
            self._ui(c.update_code_assist_policy, cancel)
            return c.code_assist_service.submit_repair(params, request_activity_id=self.activity['id'], cancel=cancel)
        if action == 'read_self':
            return self._read_self(params)
        if action == 'test_skill':
            from .skill_testing import test_saved_skill
            return test_saved_skill(self.memory, params, cancel=cancel,
                                    authorize=lambda: self._authorize('test_skill', cancel))
        if action == 'read_knowledge':
            result = {}
            configuration = self.memory.config_artifact_context(params['query'], max_chars=2000)
            if configuration is not None:
                result['configuration_evidence'] = configuration
            try:
                result['references'] = self.reader.search(params['query'], limit=params['limit'], cancel=cancel)
            except (OSError, RuntimeError, ValueError) as exc:
                if configuration is None:
                    raise
                result.update(references=[], external_read_error=str(exc)[:300])
            return result
        if action == 'read_skill':
            from .skill_inspection import inspect_skill
            return inspect_skill(self.memory, params)
        if action in {'update_skill', 'adopt_skill'}:
            action = 'update_skill'  # Shared capture and guarded commit implementation.
            from .guarded_skill_update import apply_skill_update
            def authorize_update(tests):
                self._authorize('update_skill', cancel)
                if tests: self._authorize('test_skill', cancel)
                self._active(cancel)
            def save(definition, verify):
                with self.engine._lock:
                    with COMMIT_LOCK:
                        self._active(cancel)
                        if verify is not None: verify()
                        before = c.capture_graph_snapshot(action, definition) if hasattr(c, 'capture_graph_snapshot') else None
                        saved = self.memory.update_skill(definition, source='reflection', activity_id=self.activity['id'])
                        self._capture_change(action, definition, saved, before)
                        return saved
            def commit_skill(definition, *, verify=None):
                if verify is None:
                    return save(definition, None)
                # Serialize the short final permission check and graph commit
                # with GUI permission edits. All inference and VM tests have
                # already finished on the worker. Preserve capture provenance.
                def finish_on_ui():
                    self.engine.policy = self._read_policy_on_ui()
                    if not self.engine.policy.allow_learning or not self.engine.policy.allow_skills:
                        raise ReflectionError('Local skill editing/testing disabled.')
                    return save(definition, verify)
                provenance = copy_context()
                return self._ui(lambda: provenance.run(finish_on_ui), cancel)
            return apply_skill_update(self.memory, params, commit=commit_skill, cancel=cancel, authorize=authorize_update)
        if action == 'update_agenda' and not params['text'].strip() and params.get('disposition') not in {'abandon','park'}:
            from .project_verification import completion_guard
            completion_guard(self.memory)
        if action in {'update_knowledge', 'update_agenda', 'remove_knowledge',
                      'remove_skill', 'remove_artifact'}:
            with self.engine._lock:
                with COMMIT_LOCK:
                    self._active(cancel)
                    before = c.capture_graph_snapshot(action, params) if hasattr(c, 'capture_graph_snapshot') else None
                    trust = {'source': 'reflection', 'activity_id': self.activity['id']}
                    if action == 'update_knowledge':
                        result = self.memory.apply_knowledge_patch(params['patch'])
                    elif action == 'update_agenda':
                        previous_agenda_id=self.memory.current_agenda().get('id')
                        extra={key:params[key] for key in ('disposition','reason','evidence_ids','expected_agenda_id') if key in params}
                        result = self.memory.update_agenda(params['text'], **trust, **extra)
                        from .project_verification import carry_agenda_revision
                        carry_agenda_revision(self.memory,previous_agenda_id,params.get('disposition'))
                    elif action == 'remove_knowledge':
                        result = self.memory.remove_knowledge(params['kind'], params['id'], operation_key=operation, **trust)
                    elif action == 'remove_skill':
                        result = self.memory.remove_skill(params['id'], params['expected_revision'], operation_key=operation, **trust)
                    else:
                        result = self.memory.remove_artifact(params['id'], operation_key=operation, **trust)
                    self._capture_change(action, params, result, before)
                    return result
        if action == 'adjust_self':
            def adjust():
                from .self_controls import apply_self_controls, current_self_controls
                result = apply_self_controls(c, params, activity_id=self.activity['id'])
                c.window._sync_prompt_editors()
                self.settings = deepcopy(c.current())
                self.controls = current_self_controls(c)
                return result
            return self._ui(adjust, cancel)
        if action in {'gesture', 'walk', 'change_outfit', 'recolor_outfit'}:
            def present():
                if not c.current().get('avatar_enabled', True):
                    raise ReflectionError('Character animation is disabled.')
                if action == 'gesture':
                    c.window.apply_avatar_command({'clip': params['clip'], 'duration': params['duration'], 'blend': .5, 'speed': 1})
                elif action == 'walk':
                    c.window.apply_avatar_command({'clip': 'walk', **params, 'blend': .5, 'speed': 1})
                else:
                    c.window._ensure_avatar()
                    avatar = c.window.avatar_widget
                    if avatar is None:
                        raise ReflectionError('Character animation is disabled.')
                    applied = (avatar.switch_outfit(params.get('outfit', params), source='reflection')
                               if action == 'change_outfit' else avatar.apply_palette(params, source='reflection'))
                    if not applied:
                        raise ReflectionError('The requested built-in clothing or color slot is unavailable.')
                return {'presentation_request': action, **params}
            return self._ui(present, cancel)
        if action == 'speak':
            seconds = 0
            if self.settings.get('live_speak', True) and not getattr(c, 'speech_muted', False):
                def prepare():
                    c._prepare_compute_for_task('voice_preview', self.settings)
                    c.player.reset()
                self._ui(prepare, cancel)
                try:
                    seconds = c.speak(params['text'], c.response_voice_settings(self.settings), cancel,
                                      time.perf_counter(), {}, buffered=True)
                finally:
                    self.emit('avatar_speaking', speaking=False)
            self._ui(lambda: c.window.append_message('Harley', params['text']), cancel)
            return {'text': params['text'], 'audio_seconds': seconds, 'provenance': 'assistant_generated_unverified'}
        if action == 'ask_user':
            if self.engine.policy.autonomous_decisions:
                from .pending_questions import autonomous_decision_receipt
                return autonomous_decision_receipt(params['text'], params.get('options', ()))
            with self.engine._lock:
                self._active(cancel)
                return self.memory.ask_question(self.session_id, params['text'], options=params.get('options', ()),
                    agenda={'text': (self.request_context or '')[:2000]}, activity_id=self.activity['id'],
                    speaker_id=self.speaker_id or '')
        if action in {'journal', 'write_draft', 'image_draft'}:
            result = dict(params, provenance='assistant_generated_unverified')
            if action == 'write_draft':
                from .skill_output_drafts import prepare_draft
                result.update(prepare_draft(self.memory, params, cancel=cancel))
            # The activity result is the durable graph artifact, not a claimed
            # host file. The parent completes it before reporting success.
            result.update(stored_as='activity_result', activity_id=self.activity['id'])
            return result
        if action == 'wait':
            queue = getattr(c, 'image_queue', None)
            waiting = sum(1 for row in queue.snapshot(limit=32)['jobs'] if row.get('source') == 'design_project'
                          and row.get('status') == 'queued') if queue is not None else 0
            if waiting:
                # The image worker starts queued images only between replies: resting inside this
                # reply would hold them back for the whole rest.
                return {'rest_seconds': 0, 'requested_rest_seconds': params['seconds'], 'queued_design_images': waiting,
                        'note': 'Queued design images start only after this reply ends, so no rest was taken. '
                                'End the reply now; the images render next and the design work continues from them.'}
            if cancel.wait(params['seconds']):
                self._check(cancel)
            return {'rest_seconds': params['seconds']}
        raise ReflectionError('Unsupported conversation action.')

    def _present_draft(self, action, result, cancel):
        if result.get('workflow_effects') or result.get('status') == 'decision_needed':
            return
        if action == 'ask_user' and not result.get('already_asked') and self.activity['plan']['action'] == 'run_skill':
            self._ui(lambda: self.controller.window.append_message('Harley Â· skill', result['text']), cancel)
        if action in {'journal', 'write_draft', 'image_draft'}:
            self._ui(lambda: self.controller.window.append_message(
                'Harley Â· draft',
                result.get('text', result.get('prompt', ''))), cancel)

    def _capture_change(self, action, params, result, before):
        c = self.controller
        capture = getattr(c, 'configuration_capture', None)
        if capture is None or not capture.enabled:
            return
        try:
            after = c.capture_graph_snapshot(action, params) if hasattr(c, 'capture_graph_snapshot') else None
            capture.record_change('graph_action', action, before,
                {'parameters': params, 'committed_result': result, 'state': after}, actor='reflection',
                source='conversation_tool', activity_id=self.activity['id'])
        except Exception as exc:
            try:
                capture._fail(exc)
            except Exception:
                pass  # Optional logging cannot invalidate a committed mutation.

    def _skill(self, params, cancel):
        from .local_skills import validate_skill_steps, skill_context
        definition = self.memory.resolve_skill(params['id'], params['revision'])
        context = skill_context(definition, params, {
            'self_state': self.controller.character_state.snapshot(),
            'working_agenda': self.memory.current_agenda().get('text', '')[:6000],
            'session_id': self.session_id, 'speaker_id': self.speaker_id})
        progress = {'skill_id': definition['id'], 'revision': definition['revision'],
                    'next_step': 0, 'results': [], 'code_text': ''}
        if definition['kind'] == 'javascript':
            from .skill_sandbox import run_skill
            output = run_skill(definition['code'], context, cancel=cancel)
            progress['code_text'] = output.get('text', '')
            steps = output.get('actions', [])
        else:
            steps = definition['steps']
        steps = validate_skill_steps(steps) if steps else []
        progress['resolved_steps'] = steps
        progress['skill_prepared'] = True
        from .skill_workspace import draft_source_preflight
        mismatch = draft_source_preflight(self.request_context, steps)
        if mismatch is None:
            mismatch = self.workspace_effects.preflight(self.request_context, steps)
        if mismatch is not None:
            # Preparing JS may return actions, but source inside a draft is
            # still data. Do not dispatch those mismatched saves/exports, or
            # silently reinterpret their text as an authorized VM program.
            progress['workflow_effects'] = mismatch
        self.engine.checkpoint(self.activity['id'], self.activity['run_token'], 2, progress)
        if mismatch is not None:
            return progress
        for index, step in enumerate(steps):
            # A user can disable a skill/capability after an earlier step.
            self._authorize('run_skill', cancel)
            self.memory.resolve_skill(params['id'], params['revision'])
            from .workflow_drafts import PUBLIC_DRAFT_ACTIONS, load_workflow_draft, persist_workflow_draft, draft_reference, workflow_export_receipt
            result = None
            if step['action'] in PUBLIC_DRAFT_ACTIONS:
                self._authorize(step['action'], cancel)
                with self.engine._lock:
                    self._check(cancel)
                    result = load_workflow_draft(self.memory, self.activity['id'], self.activity['run_token'], index, step, cancel=cancel)
            if result is None:
                result = self._primitive(step['action'], step['parameters'], cancel, operation='step:' + str(index), workflow_step=index)
            if step['action'] in PUBLIC_DRAFT_ACTIONS:
                with self.engine._lock:
                    self._check(cancel)
                    result = persist_workflow_draft(self.memory, self.activity['id'], self.activity['run_token'], index, step, result, cancel=cancel)
                progress.setdefault('workflow_drafts', {})[str(index)] = draft_reference(result)
            handoff = result.pop('_image_handoff', None)
            if step['action'] in {'journal', 'write_draft', 'image_draft', 'ask_user'}:
                # Preserve complete draft contents in their own durable checkpoint
                # before the compact workflow progress replaces the current view.
                if step['action'] not in PUBLIC_DRAFT_ACTIONS:
                    self.engine.checkpoint(self.activity['id'], self.activity['run_token'], 3 + index,
                        {'skill_id': definition['id'], 'revision': definition['revision'],
                         'action': step['action'], 'step_result': result})
                self._present_draft(step['action'], result, cancel)
            from .skill_workspace import step_evidence, failed_step
            workspace = step_evidence(step, result)
            progress['results'].append({'action': step['action'],
                'excerpt': json.dumps(result, ensure_ascii=False, default=str)[:900],
                **workspace,
                **workflow_export_receipt(step, result),
                **({'draft_id': result['activity_id']} if step['action'] in PUBLIC_DRAFT_ACTIONS else {})})
            progress['next_step'] = index + 1
            if result.get('status') == 'decision_needed':
                progress.update(status='decision_needed', waiting_for_user=False,
                                decision=result, remaining_steps=len(steps) - index - 1)
            if failed_step(workspace):
                progress.update(stopped_after_vm_failure=True, failed_step=index,
                                remaining_steps=len(steps) - index - 1)
            self.engine.checkpoint(self.activity['id'], self.activity['run_token'], 3 + index, progress)
            if result.get('_design_queue_handoff'):
                progress.update(_design_queue_handoff=result['_design_queue_handoff'],
                    remaining_steps=len(steps)-index-1,continuation='Project concept queued; later workflow steps have not executed.')
                return progress
            if failed_step(workspace) or result.get('status') == 'decision_needed':
                return progress
            if handoff is not None:
                # Chat images are terminal. Later workflow steps are explicitly
                # not claimed complete; execution never races the renderer.
                progress.update(_image_handoff=handoff, remaining_steps=len(steps) - index - 1,
                                continuation='Not executed after terminal image handoff.')
                return progress
        return progress
