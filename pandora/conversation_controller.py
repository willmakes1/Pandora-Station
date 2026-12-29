"""Model-selected conversational actions with bounded, acknowledged local tools."""
from __future__ import annotations

import json

import threading
import time
import re
import uuid
from contextlib import nullcontext
from itertools import count

from .cache import QWEN4_MODEL_IDS
from .conversation_actions import ConversationActions, ConversationActionCancelled
from .conversation_tools import (ConversationToolStream, ConversationToolError, ConversationContextError, DuplicateToolCallError, ToolCallBudget,
                                 tool_instruction, tool_result_message, chat_result_limit, conversation_policy, conversation_action_names)
from .generation_recovery import (IncompleteToolGeneration, GenerationRecovery, SOURCE_OPERATIONS,
                                  persist_generation_draft, recovery_message, partial_fields)
from .user_updates_controller import UserUpdatePending, append_user_updates


def with_verified_prefix(stream, prefix):
    """Keep verified operations visible without replacing a later read's answer.

    Tool choices return without text, so nothing is emitted before another tool
    executes. Reply text stays streaming; cancellation/closure closes its owner.
    """
    pending = prefix
    try:
        while True:
            try:
                text = next(stream)
            except StopIteration as done:
                return done.value
            if text and pending:
                yield pending + ' '
                pending = None
            yield text
    finally:
        close = getattr(stream, 'close', None)
        if close:
            close()


class ConversationControllerMixin:
    @staticmethod
    def _conversation_reply_method(client, settings, *, direct=False):
        """Change only the final spoken request, never tool or idle reasoning."""
        name = 'stream_chat' if direct else 'stream_reply'
        fast = (settings.get('live_speak', False) and not settings.get('speech_muted', False)
                and settings.get('fast_spoken_replies', True)
                and callable(getattr(client, name + '_fast', None)))
        return getattr(client, name + '_fast' if fast else name), bool(fast)

    def _conversation_generation_stream(self, client, stream, epoch, phase, *, action=None, operation=None,
                                        decision_review=False, routine_route=False, payload_mode=None,
                                        argument_recovery=False):
        from .conversation import LocalServiceError, route_repair_notice
        from .generation_diagnostics import bind_progress
        def publish(kind, **values):
            emit = getattr(self, 'emit', None)
            if callable(emit) and epoch == self.chat_epoch and not getattr(self, '_closed', False):
                emit(kind, epoch=epoch, **values)
        def progress(snapshot):
            publish('generation_progress', progress=snapshot)
        correcting = False
        def correction_notice():
            nonlocal correcting
            correcting = True
            publish('work_status', status={'state': 'retrying', 'summary': 'Model selection rejected. Retrying once.',
                                            'next_step': 'Waiting for a valid action before running this step.'})
        notice = route_repair_notice(correction_notice) if phase == 'route' else nullcontext()
        try:
            with notice, bind_progress(client, progress, phase=phase, action=action, operation=operation):
                if decision_review:
                    client.generation_progress_context['decision_review'] = True
                if phase == 'arguments' and argument_recovery:
                    client.generation_progress_context['argument_recovery'] = True
                if phase == 'route' and routine_route and not decision_review:
                    client.generation_progress_context['routine_route'] = True
                if payload_mode:
                    client.generation_progress_context['payload_mode'] = payload_mode
                if phase == 'route':
                    for chunk in stream:
                        if correcting and chunk:
                            publish('work_status', status={'state': 'working', 'summary': 'Action selected. Continuing.'})
                        yield chunk
                else:
                    yield from stream
        except LocalServiceError as exc:
            if phase == 'route' and exc.failure_kind == 'response_format':
                exc.route_selection_failed = True
                exc.route_correction_attempted = correcting
            raise
        if phase in {'route', 'arguments'}:
            boundary = getattr(self, 'conversation_user_update_boundary', None)
            if boundary is not None:
                boundary(epoch)

    def initialize_conversation_tools(self):
        self._conversation_image_receipts = {}
        self._conversation_fcm = None

    def reset_conversation_tools(self):
        # Accepted image jobs have their own cancellation and lifetime. A chat
        # interruption only prevents tool calls that have not yet been accepted.
        controller = getattr(self, '_conversation_fcm', None)
        if controller is not None:
            controller.reset()

    def conversation_instruction(self, settings):
        if not settings.get('conversation_tools_enabled', True):
            return ''
        from .config import DEFAULTS
        guidance = settings.get('conversation_tool_instruction', DEFAULTS['conversation_tool_instruction'])
        return guidance + '\n' + tool_instruction(conversation_action_names(settings))

    def _current_conversation_policy(self):
        settings = self.current()
        if not settings.get('conversation_tools_enabled', True):
            raise RuntimeError('Conversation tools have been disabled.')
        return conversation_policy(settings)

    def _conversation_ui_call(self, callback, cancel, epoch):
        done, holder = threading.Event(), {}
        from .limits_policy import policy_settings
        self.emit('conversation_ui_call', callback=callback, done=done, holder=holder,
                  cancel=cancel, epoch=epoch, character_limit_policy=policy_settings())
        deadline = time.monotonic() + 30
        while not done.wait(.025):
            if cancel.is_set() or self._closed or epoch != self.chat_epoch:
                holder['abandoned'] = True
                raise ConversationActionCancelled('Conversation action interrupted.')
            if time.monotonic() > deadline:
                holder['abandoned'] = True
                raise RuntimeError('The conversation action could not reach the interface.')
        if 'error' in holder:
            raise holder['error']
        return holder.get('result')

    def handle_conversation_ui_call(self, event):
        holder = event['holder']
        try:
            if (holder.get('abandoned') or self._closed or self._deactivation is not None
                    or self._recovery is not None or event['cancel'].is_set()
                    or event['epoch'] != self.chat_epoch
                    or not self.current().get('conversation_tools_enabled', True)
                    or event.get('_generation', self._event_generation) != self._event_generation):
                raise ConversationActionCancelled('Conversation action interrupted.')
            from .limits_policy import limit_scope
            with limit_scope(event.get('character_limit_policy', self.current())):
                holder['result'] = event['callback']()
        except Exception as exc:
            holder['error'] = exc
        finally:
            event['done'].set()

    def stream_conversation(self, client, settings, messages, cancel, epoch, controls, *, turn_context=None):
        from .limits_policy import limit_scope
        from .conversation_status import ConversationWorkStatus
        def report(payload):
            emit = getattr(self, 'emit', None)
            if callable(emit) and epoch == self.chat_epoch and not getattr(self, '_closed', False):
                emit('work_status', epoch=epoch, status=payload)
        status = ConversationWorkStatus(report, automatic=settings.get('reflection_enabled', False))
        status.start()
        ended = False
        try:
            with limit_scope(settings):
                yield from self._stream_conversation_with_limits(client, settings, messages, cancel, epoch, controls,
                    turn_context=turn_context, work_status=status)
            ended = True
        except GeneratorExit:
            raise
        except Exception:
            if not status.terminal:
                status.stop('The request stopped because of an error. See Activity and the chat error for details.')
            raise
        finally:
            status.finish(cancelled=not ended or cancel.is_set())

    def _stream_conversation_with_limits(self, client, settings, messages, cancel, epoch, controls, *, turn_context=None, work_status=None):
        from .conversation import LocalServiceError
        if work_status is None:
            from .conversation_status import ConversationWorkStatus
            work_status = ConversationWorkStatus(lambda payload: None)
        from .runtime_charter import with_runtime_charter
        messages = with_runtime_charter(messages)
        prepare_context = getattr(type(client), 'prepare_context', None)
        if callable(prepare_context) and not cancel.is_set():
            prepare_context(client, settings['agent_model'])
        from .specialist_runtime import prepare_conversation_client
        client = prepare_conversation_client(client, settings, messages)
        if not settings.get('conversation_tools_enabled', True):
            reply, fast = self._conversation_reply_method(client, settings, direct=True)
            while not cancel.is_set() and epoch == self.chat_epoch:
                target = getattr(self, '_chat_user_update_target', None)
                updates = self.take_user_updates(target) if target else []
                messages = append_user_updates(messages, updates)
                yield from self._conversation_generation_stream(client,
                    reply(settings['agent_model'], messages, cancel), epoch, 'reply')
                client.last_metrics['agent_fast_spoken_reply'] = fast
                if cancel.is_set() or epoch != self.chat_epoch:
                    return
                finish = getattr(self, 'complete_user_update_turn', None)
                if finish is None or finish(epoch):
                    return
                yield '\n\n'
            return
        actions = conversation_action_names(settings)
        from .skill_input_sources import input_sources, current_request
        from .tool_manual import requested_tool_guide
        from .proposal_requests import explicit_proposal_request, resolve_proposal_request
        request = current_request(messages)
        from .conversation_router import scope_image_actions
        actions = scope_image_actions(actions, request)
        from .project_image_request import explicit_project_images, scoped_actions, created_project_binding
        project_image_binding = explicit_project_images(request, getattr(self, 'memory', None))
        actions = scoped_actions(actions, project_image_binding)
        proposal = explicit_proposal_request(request)
        proposal_call = None
        if proposal:
            if cancel.is_set() or epoch != self.chat_epoch or getattr(self, '_closed', False):
                return
            if 'adopt_skill' not in actions and not proposal.discussion:
                yield 'Skill installation is disabled in the current settings.'
                return
            try:
                proposal_call, answer = resolve_proposal_request(proposal, self.memory)
            except (ValueError, RuntimeError, OSError) as exc:
                answer = 'I could not resolve that proposal: ' + str(exc)[:240]
            if cancel.is_set() or epoch != self.chat_epoch or self._closed:
                return
            if answer:
                yield answer
                return
        guide = requested_tool_guide(request, actions)
        guide_call = {'action': 'read_self', 'parameters': {'section': 'tools', 'id': guide}} if guide else None
        dispatcher = ConversationActions(self, settings=settings, controls=controls,
            ui_call=lambda callback, token: self._conversation_ui_call(callback, token, epoch),
            policy_provider=self._current_conversation_policy, turn_context=turn_context,
            input_sources=input_sources(messages), request_context=request)
        design = 'mini_task' in actions and re.search(r'\b(?:blender|bpy)\b|\b3d (?:model|design|sculpture|scene)\b', request, re.I)
        budget = ToolCallBudget(settings.get('conversation_max_tool_calls', 0), input_sources=dispatcher.input_sources, vm_design=bool(design))
        working = list(messages)
        from .plan_comparison import PlanProgressTracker, attach_plan_progress
        plan_progress = PlanProgressTracker(dispatcher.memory)
        plan_progress.seed_messages(messages, cancel=cancel)
        from .project_decision import TurnExperience
        turn_experience = TurnExperience()
        observations = []
        duplicate_recoveries = set()
        from .tool_recovery import RecoveryChoiceTracker
        recovery_choices = RecoveryChoiceTracker()
        from .workspace_effects import NoProgressRecovery
        effect_recovery = NoProgressRecovery()
        force_reply = False
        terminal_report = None
        reply_prefix = None
        from .tool_outcomes import VerifiedReportLedger
        verified_reports = VerifiedReportLedger()
        from .workspace_progress import (WorkspaceProgress, attach_workspace_progress,
                                         BuildFollowThrough, WorkspaceReassessment)
        workspace_progress = WorkspaceProgress()
        from .task_handoff import TaskHandoff, resumed_build_handoff
        def turn_identifier(name):
            value = getattr(dispatcher, name, None)
            return value if isinstance(value, str) else None
        resumed = resumed_build_handoff(dispatcher.memory, request, speaker_id=turn_identifier('speaker_id') or '')
        original_request = resumed['original_request'] if resumed else request
        origin = resumed['payload']['original_request'] if resumed else {}
        handoff = TaskHandoff(original_request, current_request=request,
                              session_id=origin.get('session_id') or turn_identifier('session_id'),
                              prompt_id=origin.get('prompt_id') or turn_identifier('prompt_id'),
                              speaker_id=turn_identifier('speaker_id') or '')
        if resumed:
            handoff.checkpoint_id = resumed['activity_id']
        generation_recovery = GenerationRecovery()
        from .tool_reconsideration import SelectionReconsideration, ReconsiderationTracker, observation as reconsideration_observation
        reconsiderations = ReconsiderationTracker()
        completion = BuildFollowThrough(original_request, workspace_progress, suggestion=True, current_request=request) if 'mini_task' in actions else None
        if completion is not None and resumed:
            completion.resume_pending(resumed)
        if completion is not None and not completion.enabled:
            completion = None
        if completion is not None:
            work_status.pending = True
            # Host bookkeeping of an explicit request, not an invented plan or
            # permission to resume held work. Existing agendas are not replaced.
            save_request = getattr(dispatcher, 'resume_build_request' if resumed else 'record_build_request', None)
            if callable(save_request):
                try:
                    intake = save_request(resumed if resumed else original_request, cancel)
                    if isinstance(intake, dict) and intake.get('task_status') in {'paused', 'archived', 'completed'}:
                        work_status.stop('The saved request is paused, archived or complete; it was not restarted.',
                            state='paused', next_step='Review that task in Kanban before resuming it.', action='kanban')
                        yield 'This saved task is not active. Review its status in Kanban before resuming it.'
                        return
                    if isinstance(intake, dict) and intake.get('work_item_id'):
                        completion.task_id = intake['work_item_id']
                        if intake.get('focused'):
                            completion.adopted = True
                        work_status.checkpoint(intake['work_item_id'], focused=bool(intake.get('focused')))
                    elif isinstance(intake, dict) and intake.get('error') not in {None, 'agenda_occupied'}:
                        work_status.stop('The project request could not be saved; work has not started.',
                            next_step='Check memory and the current task in Kanban, then try again.', action='kanban')
                        yield 'I could not preserve this project request for reliable continuation (' + intake['error'] + '). No build action ran.'
                        return
                except (ValueError, RuntimeError, OSError) as exc:
                    work_status.stop('The project could not be opened for reliable continuation; no build action ran.',
                        next_step='Check memory and the saved task status in Kanban before continuing.', action='kanban')
                    yield 'I could not open this project for reliable continuation: ' + str(exc)[:300]
                    return
        # Capture only the identity of saved, focused work before the selector
        # starts. A failed turn can never adopt a task focused during inference.
        recovery_focus = None
        if not resumed and settings.get('reflection_enabled') and not settings.get('operator_activity_hold'):
            from .conversation_status import SelectionRecovery
            recovery_focus = SelectionRecovery.capture(dispatcher.memory, epoch, request, work_status.task_id)
        inspection_failure = None
        context_checkpoint = None
        def absorb_updates():
            nonlocal turn_experience
            nonlocal messages, working, request, actions, project_image_binding, force_reply, terminal_report
            nonlocal guide, guide_call, proposal_call, design
            target = getattr(self, '_chat_user_update_target', None)
            updates = self.take_user_updates(target) if target else []
            if not updates:
                return False
            turn_experience = TurnExperience()
            messages = append_user_updates(messages, updates)
            working = append_user_updates(working, updates)
            request = current_request(messages)
            dispatcher.request_context = request
            dispatcher.input_sources = input_sources(messages)
            budget.update_input_sources(dispatcher.input_sources)
            handoff.current_request = request
            if completion is not None:
                completion.current_request = request
            actions = scope_image_actions(conversation_action_names(settings), request)
            project_image_binding = explicit_project_images(request, getattr(self, 'memory', None))
            actions = scoped_actions(actions, project_image_binding)
            design = 'mini_task' in actions and bool(re.search(r'\b(?:blender|bpy)\b|\b3d (?:model|design|sculpture|scene)\b', request, re.I))
            # Preserve completed receipts, duplicate protection and used budget.
            # Prior automatic guide/proposal choices have not executed yet.
            guide = guide_call = proposal_call = None
            force_reply, terminal_report = False, None
            return True
        # Retain bounded observations; only verified complete source assemblies
        # can replace earlier page copies. Older conversation may be omitted.
        for turn in count():
            if cancel.is_set() or epoch != self.chat_epoch or getattr(self, '_closed', False):
                return
            absorb_updates()
            try:
                if proposal_call is not None:
                    call, proposal_call = proposal_call, None
                elif guide_call is not None:
                    call, guide_call = guide_call, None
                else:
                    available = ['mini_task'] if design and budget.max_calls is not None and turn >= 3 else actions
                    turn_review = turn_experience.packet()
                    choice = self._stream_conversation_choice(client, settings, working, cancel,
                        epoch, available if budget.remaining and not force_reply else [],
                        terminal_report=workspace_progress.unresolved_report() or terminal_report or inspection_failure,
                        project_image_binding=project_image_binding,
                        **({'controller_task': {'original_request': original_request, 'current_request': request}}
                           if settings.get('agent_fcm_enabled') is True else {}),
                        **({'turn_review': turn_review} if turn_review else {}),
                        **({'completion': completion} if completion is not None else {}))
                    call = yield from with_verified_prefix(choice, reply_prefix)
            except UserUpdatePending:
                continue
            except LocalServiceError as exc:
                if getattr(exc, 'route_selection_failed', False) and not cancel.is_set():
                    # Retry eligibility is established by the dispatcher, never
                    # inferred from the model's prose or from an empty log.
                    exc.retry_before_dispatch = turn == 0 and not resumed
                    exc.retry_task_id = work_status.task_id
                    if exc.retry_before_dispatch:
                        exc.recovery_focus = recovery_focus
                    diagnostic = getattr(exc, 'response_validation', None)
                    work_status.route_failed(first=turn == 0,
                                             validator=diagnostic.get('validator') if isinstance(diagnostic, dict) else '',
                                             corrected=getattr(exc, 'route_correction_attempted', False))
                raise
            except SelectionReconsideration as exc:
                if cancel.is_set() or epoch != self.chat_epoch or getattr(self, '_closed', False): return
                metrics = getattr(client, 'last_metrics', None)
                if isinstance(metrics, dict):
                    metrics['agent_selection_reconsidered'] = {'action':exc.action,'operation':exc.operation,'reason':exc.reason,
                        **({'payload_mode': exc.payload_mode} if exc.payload_mode is not None else {})}
                if not reconsiderations.accept(exc, handoff.evidence_revision):
                    work_status.stop('Tool selection repeated without new progress; the task is unfinished.')
                    yield ('I reconsidered the same step without new evidence. No tool ran for those selections; '
                           'the task remains unfinished.')
                    return
                evidence = reconsideration_observation(exc)
                observations.append(evidence)
                working = list(working) + [evidence]
                continue
            except WorkspaceReassessment:
                if cancel.is_set() or epoch != self.chat_epoch or getattr(self, '_closed', False):
                    return
                metrics = getattr(client, 'last_metrics', None)
                if isinstance(metrics, dict):
                    metrics['agent_completion_reassessments'] = len(completion.reassessed_states)
                # The original request and observations remain unchanged. The
                # next route sees host progress, not a new user task or tool hint.
                continue
            except IncompleteToolGeneration as exc:
                if cancel.is_set() or epoch != self.chat_epoch or getattr(self, '_closed', False): return
                metrics = getattr(client, 'last_metrics', None)
                if not isinstance(metrics, dict): metrics = {}
                fields = partial_fields(exc.raw_text, exc.operation)
                try:
                    saved = persist_generation_draft(dispatcher, exc, request, cancel)
                except (ValueError, RuntimeError, OSError) as save_error:
                    work_status.stop('A tool call ended incomplete and its recovery draft could not be saved.')
                    metrics['agent_generation_recovery_error'] = str(save_error)[:500]
                    yield ("The code tool call did not finish, and I couldn't preserve its partial draft: "
                           + str(save_error)[:240] + '. No tool ran for that call.')
                    return
                metrics.update(agent_generation_draft_id=saved['id'],
                               agent_generation_recovery='saved_unexecuted_draft')
                evidence = recovery_message(saved, exc)
                observations.append(evidence)
                working = list(working) + [evidence]
                if not exc.recoverable:
                    work_status.stop('The provider stopped an incomplete tool call. Its recovery draft is saved in Activity.')
                    metrics['agent_generation_recovery'] = 'saved_draft_provider_failure_stop'
                    yield ("The code tool call stopped before completion. Its partial draft is saved in Activities "
                           "for resuming, but this provider failure cannot be retried automatically. "
                           "No tool ran for that incomplete call.")
                    return
                if generation_recovery.repeated(exc, fields, handoff.evidence_revision):
                    work_status.stop('Repeated incomplete tool calls; recovery drafts are saved in Activity.')
                    metrics['agent_generation_recovery'] = 'repeated_failure_without_workspace_progress'
                    yield ("I couldn't complete the code tool call after another incomplete generation without "
                           "new workspace progress. The partial drafts are saved in Activities for resuming; "
                           "no tool ran for either incomplete call. The requested work remains unfinished.")
                    return
                # A fresh model choice may read the saved draft, select smaller
                # source/patch operations, or stop. Never replay partial JSON.
                continue
            except ConversationToolError as exc:
                # The bounded correction attempt already failed. Keep earlier
                # verified work visible, but never dispatch or claim this step.
                if cancel.is_set() or epoch != self.chat_epoch: return
                if absorb_updates():
                    continue
                metrics = getattr(client, 'last_metrics', None)
                if not isinstance(metrics, dict): metrics = {}
                metrics['agent_tool_error'] = str(exc)[:500]
                target = getattr(exc, 'rejected_selection', None)
                try:
                    dispatcher.record_protocol_failure(str(exc), cancel,
                        **({'rejected_selection': target} if target else {}))
                except (ValueError, RuntimeError, OSError) as record_error:
                    # Reporting the original rejection must survive unavailable
                    # storage; a failed recording is never claimed as durable.
                    metrics['agent_tool_error_recording'] = str(record_error)[:300]
                if cancel.is_set() or epoch != self.chat_epoch: return
                known_results = workspace_progress.unresolved_report() or terminal_report or reply_prefix
                prefix = known_results + ' ' if known_results else ''
                if isinstance(exc, ConversationContextError):
                    work_status.stop('The next step could not fit the active context. No further action ran.')
                    metrics['agent_context_error'] = str(exc)[:500]
                    yield prefix + "The tool results exceeded this step's routing context limit. I stopped before another action."
                    return
                action = metrics.get('agent_selected_action')
                label = f"the {action.replace('_', ' ')} tool" if action else 'the next tool'
                work_status.stop(f'The model produced an invalid call for {label}. No further action ran.')
                yield prefix + f"I couldn't use {label}. {str(exc)[:300]} No further tool ran."
                return
            if cancel.is_set() or epoch != self.chat_epoch:
                return
            if absorb_updates():
                # The proposed call has not executed. Reconsider with the update.
                if call is None:
                    yield '\n\n'
                continue
            if call is None:
                finish = getattr(self, 'complete_user_update_turn', None)
                if finish is not None and not finish(epoch):
                    yield '\n\n'
                    continue
                unresolved = workspace_progress.unresolved_report()
                if unresolved:
                    work_status.stop(unresolved)
                elif work_status.task_id:
                    try:
                        saved_tasks = dispatcher.memory.harness_records('tasks', ident=work_status.task_id, include_phase=False)
                        if saved_tasks and saved_tasks[0]['status'] == 'completed':
                            work_status.pending = False
                    except (ValueError, RuntimeError, OSError):
                        # An unavailable status read cannot invent completion.
                        pass
                return
            try:
                budget.consume(call)
            except ConversationToolError as exc:
                # Reject the duplicate without replaying it. Give the model one
                # fresh selection for this same call/evidence generation; a
                # hard budget limit or repeated rejected key still ends tools.
                duplicate = isinstance(exc, DuplicateToolCallError)
                recover = duplicate and exc.fingerprint not in duplicate_recoveries and budget.remaining > 0
                if duplicate and not recover and budget.remaining > 0:
                    # An untried correction from a newer failure stays selectable
                    # once. Never replay the duplicate or reset retries endlessly.
                    recover = recovery_choices.reconsider(
                        [row['_tool_receipt'] for row in observations if '_tool_receipt' in row], actions)
                force_reply = not recover
                if recover:
                    duplicate_recoveries.add(exc.fingerprint)
                    metrics = getattr(client, 'last_metrics', None)
                    if isinstance(metrics, dict):
                        metrics['agent_duplicate_reselections'] = len(duplicate_recoveries)
                observations.append(tool_result_message(call, error=str(exc),
                    failure_kind='duplicate_rejected' if duplicate else 'budget_rejected', max_chars=1000))
                # The error receipt already says this call did not execute.
                # A synthetic user instruction here would replace the real
                # question when constructing the final reply context.
                working = list(working) + [observations[-1]]
                from .conversation_tools import documentation_loop_report
                stopped=documentation_loop_report(observations)
                if stopped is not None:
                    work_status.stop('Repeated documentation reads did not advance the requested work.')
                    if cancel.is_set() or epoch!=self.chat_epoch:return
                    metrics=getattr(client,'last_metrics',None)
                    if isinstance(metrics,dict):
                        metrics.update(agent_reply_source='verified_documentation_stop',agent_tool_budget_error=str(exc)[:500])
                    yield stopped
                    return
                continue
            if call['action'] == 'show_image':
                try:
                    path = self.memory.resolve_owned_image(call['parameters']['id'])
                    opened = self._conversation_ui_call(
                        lambda: self.window.show_generated_image_fullscreen(str(path)), cancel, epoch)
                except (OSError, ValueError, RuntimeError):
                    opened = False
                if not cancel.is_set() and epoch == self.chat_epoch:
                    yield 'Here it is.' if opened else "I couldn't open that saved image."
                return
            # Foreground calls carry no model-authored intent. Label the selected
            # operation without copying private arguments or inventing a plan.
            label = call['action']
            if label == 'mini_task' and call['parameters'].get('operation'):
                from .operation_routes import PAYLOAD_MODE_ROUTES
                from .route_pages import workspace_label
                label = workspace_label(call['parameters'], PAYLOAD_MODE_ROUTES)
            plan = dict(call, intent='Selected action: ' + label, appraisal={},
                        summary='User-requested local action; outcome pending execution.')
            use_references = False
            if call['action'] == 'generate_image':
                plan['parameters'] = dict(call['parameters'])
                use_references = plan['parameters'].pop('use_references', False)
            from .self_inspection import inspection_call
            reading = inspection_call(call)
            execution_started = time.monotonic()
            execution_progress = {'generation_id': uuid.uuid4().hex, 'phase': 'execution',
                'action': call['action'], 'operation': call['parameters'].get('operation'),
                'state': 'running', 'elapsed_seconds': 0}
            def report_execution(state, reason=None):
                emit = getattr(self, 'emit', None)
                if callable(emit) and epoch == self.chat_epoch and not getattr(self, '_closed', False):
                    emit('generation_progress', epoch=epoch,
                         progress=dict(execution_progress, state=state,
                             elapsed_seconds=time.monotonic() - execution_started, finish_reason=reason))
            report_execution('running')
            try:
                result = dispatcher.execute(plan, cancel)
                inner = result.get('result') if isinstance(result, dict) else None
                failed = isinstance(inner, dict) and (inner.get('ok') is False
                    or type(inner.get('exit_code')) is int and inner['exit_code'] != 0)
                report_execution('failed' if failed else 'complete',
                                 'tool returned failure' if failed else 'tool returned; verification is separate')
                evidence = tool_result_message(call, result, max_chars=chat_result_limit(call),
                                               previous_messages=working)
                if (failed and call['action'] == 'mini_task' and inner.get('execution_started') is True
                        and dispatcher.engine.policy.allow_learning):
                    try:
                        from .repair_lessons import relevant_repair_lessons
                        problem = self.memory.get_activity(result['activity_id'])
                        lessons = relevant_repair_lessons(self.memory, problem=problem,
                            history=self.memory.list_activities(limit=64), limit=2, max_chars=2200)
                        if lessons:
                            payload = json.loads(evidence['content'])
                            payload['historical_repair_examples'] = lessons
                            # Examples are retrieved, untrusted historical data;
                            # the current tool receipt and its failure stay exact.
                            evidence['content'] = json.dumps(payload, ensure_ascii=False, separators=(',', ':'))
                    except Exception:
                        import logging
                        logging.getLogger(__name__).exception('Could not retrieve matched repair evidence')
            except Exception as exc:
                report_execution('failed', type(exc).__name__)
                if cancel.is_set() or epoch != self.chat_epoch or self._closed:
                    return
                result = None
                from .skill_sandbox import SkillCompileError
                failure_kind = ('skill_compile_failed' if isinstance(exc, SkillCompileError)
                                and call['action'] in {'update_skill', 'adopt_skill'} else None)
                evidence = tool_result_message(call, error=str(exc), failure_kind=failure_kind,
                                               max_chars=chat_result_limit(call, error=True))
                if call['action'] == 'export_draft':
                    # Match idle/workflow fail-fast behavior. A filesystem error
                    # does not authorize creating a substitute draft or file.
                    prefix = terminal_report + ' ' if terminal_report else ''
                    yield prefix + 'The draft export failed: ' + str(exc)[:480]
                    return
            project_image_binding = created_project_binding(call, result, project_image_binding)
            actions = scoped_actions(actions, project_image_binding)
            if result and result['status'] == 'handoff':
                prompt = result['result']['prompt']
                receipt = self._conversation_ui_call(lambda: self._queue_conversation_image(
                    prompt, cancel, epoch, result['activity_id'], session_id=dispatcher.session_id,
                    use_references=use_references), cancel, epoch)
                work_status.stop('Image generation is queued.' if receipt else 'Image generation could not be queued.',
                    state='waiting' if receipt else 'error', next_step='Check the Images panel for its result.', action='prompt')
                yield ('That image is queued. You can keep talking.' if receipt else
                       'I couldn’t add that image to the queue; check the image panel.')
                return
            if (result and call['action'] == 'ask_user'
                    and result.get('result', {}).get('status') != 'decision_needed'):
                question = result['result']
                work_status.stop('Work is waiting for your answer.', state='waiting',
                                 next_step='Answer the pending question in Questions.', action='activity')
                yield ('I’m waiting for your answer in Questions.' if question.get('already_asked')
                       else question['text'])
                return
            reconsiderations.observe(evidence.get('_tool_receipt'), result)
            turn_experience.observe(call, result)
            work_status.observed(call, result)
            evidence = attach_plan_progress(evidence, plan_progress.observe(call, result, cancel=cancel))
            evidence = attach_workspace_progress(evidence, workspace_progress)
            if completion is not None:
                completion.observe(evidence['_tool_receipt'], result)
                if evidence['_tool_receipt'].get('ok') is False:
                    completion.last_error = str(json.loads(evidence['content']).get('error') or '')[-500:]
            try:
                payload = handoff.capture(evidence['_tool_receipt'], result, workspace_progress, completion)
                save_handoff = getattr(dispatcher, 'save_task_handoff', None)
                if payload and callable(save_handoff):
                    identifier = save_handoff(payload, cancel)
                    handoff.acknowledge(identifier, payload['evidence_revision'])
            except (ValueError, RuntimeError, OSError) as handoff_error:
                metrics = getattr(client, 'last_metrics', None)
                if isinstance(metrics, dict): metrics['agent_handoff_save_error'] = str(handoff_error)[:500]
            evidence = handoff.attach(evidence)
            observations.append(evidence)
            if result and result.get('result',{}).get('_design_queue_handoff'):
                work_status.stop('The project concept image is queued; design work is still open.', state='waiting',
                                 next_step='Check Images and the saved task in Kanban.', action='kanban')
                # The queue is already populated. Release the foreground worker
                # after saving its evidence so the normal renderer can start.
                yield 'The project concept is queued. Its image history will update when it finishes; the design work is still in progress.'
                return
            effects = evidence['_tool_receipt'].get('workflow_effects')
            if effect_recovery.repeated(effects):
                work_status.stop('Repeated saves did not produce new build progress. The task is unfinished.')
                # The model selected the same non-building effect again after
                # its rejection. Finish honestly instead of producing an
                # unbounded sequence of differently titled text exports.
                metrics = getattr(client, 'last_metrics', None)
                if isinstance(metrics, dict):
                    metrics['agent_reply_source'] = 'verified_no_progress_stop'
                prefix = workspace_progress.unresolved_report()
                yield ((prefix + ' ') if prefix else '') + (
                    "I couldn't complete the artifact build. I selected another text-only save/export "
                    "without new source, execution or output progress after that effect was rejected. "
                    "The repeated draft did not run, and the requested build remains incomplete.")
                return
            if guide:
                receipt = evidence['_tool_receipt']
                inspection = receipt.get('inspection', {})
                if cancel.is_set() or epoch != self.chat_epoch:
                    return
                if inspection.get('source_complete') is True and inspection.get('status') == 'complete':
                    force_reply = True
                elif budget.remaining and inspection.get('next_read'):
                    guide_call = inspection['next_read']
                else:
                    yield f'I couldn’t read the complete {guide} tool guide.'
                    return
            from .tool_outcomes import verified_skill_report, verified_configuration_report, inspection_reply_notice, partial_state_report
            inspection_failure = (verified_configuration_report(evidence['_tool_receipt'])
                                  or partial_state_report(evidence['_tool_receipt'], result))
            report = verified_skill_report(evidence['_tool_receipt'])
            if proposal:
                if not cancel.is_set() and epoch == self.chat_epoch and not self._closed:
                    yield report or 'I could not verify the outcome of that skill installation.'
                return
            if report is not None:
                terminal_report = verified_reports.record(evidence['_tool_receipt'], report)
                reply_prefix = None
            elif reading is None and call['action'] not in {'read_skill', 'read_knowledge'}:
                terminal_report = None
                reply_prefix = None
                verified_reports.clear()
            else:
                # A later inspection needs its own answer. The earlier fixed
                # result must not suppress the freshly retrieved information.
                terminal_report = None
                reply_prefix = ' '.join(verified_reports.reports.values()) or None
            notice = inspection_reply_notice(evidence['_tool_receipt']) if inspection_failure is None else None
            if notice:
                reply_prefix = ' '.join(part for part in (reply_prefix, notice) if part)
            from .source_assembly import prune_assembled_observations
            retained = prune_assembled_observations([*messages, *observations])
            observation_ids = {id(row) for row in observations}
            base = [row for row in retained if id(row) not in observation_ids]
            observations = [row for row in retained if id(row) in observation_ids]
            from .context_pages import page_tool_context
            try:
                sampler = getattr(client, 'options', None)
                if not isinstance(sampler, dict): sampler = getattr(client, 'sampling', None)
                # Page against the running model's validated window, just as
                # routing does; GUI settings may change during an active turn.
                context_settings = (dict(sampler, agent_provider=settings.get('agent_provider'))
                                    if isinstance(sampler, dict) else settings)
                working, observations, context_checkpoint, paged = page_tool_context(base, observations, context_settings,
                    lambda request, rows, previous: dispatcher.save_context_checkpoint(request, rows, previous, cancel),
                    context_checkpoint)
                if paged:
                    budget.context_paged()
                    metrics = getattr(client, 'last_metrics', None)
                    if isinstance(metrics, dict):
                        metrics.update(agent_context_checkpoint=context_checkpoint, agent_context_paged_observations=paged)
            except (ConversationContextError, ValueError, RuntimeError, OSError) as exc:
                work_status.stop('Context checkpointing failed; work stopped before the next action.')
                if cancel.is_set() or epoch != self.chat_epoch:
                    return
                known_results = terminal_report or reply_prefix
                yield (known_results + ' ' if known_results else '') + 'I cannot reliably continue with this active context. ' + str(exc)
                return
            if not budget.remaining:
                working.append({'role': 'user', 'content': 'The tool budget for this turn is exhausted. '
                                'Give a concise [reply] using the results; do not call another tool.'})

    def _stream_conversation_choice(self, client, settings, messages, cancel, epoch, actions, *, terminal_report=None, completion=None,
                                    project_image_binding=None, turn_review=None, controller_task=None):
        observe = getattr(type(client), 'observe_receipts', None)
        if callable(observe):
            observe(client, messages)
        from .config import FCM_DEFAULTS
        owned = getattr(self, '_conversation_fcm', None)
        if owned is not None and (settings.get('agent_fcm_enabled') is not True
                or settings.get('agent_model') == settings.get('agent_fcm_model', FCM_DEFAULTS['agent_fcm_model'])):
            owned.close()
        if cancel.is_set() or epoch != self.chat_epoch or getattr(self, '_closed', False):
            return None
        # The main model always chooses the next operation. A controller may
        # receive one argument pass only after that validated selection.
        try:
            return (yield from self._stream_main_conversation_choice(client, settings, messages, cancel, epoch, actions,
                terminal_report=terminal_report, completion=completion,
                project_image_binding=project_image_binding, turn_review=turn_review,
                **({'controller_task': controller_task} if controller_task is not None else {})))
        finally:
            if (settings.get('agent_fcm_enabled') is True
                    and settings.get('agent_model') != settings.get('agent_fcm_model', FCM_DEFAULTS['agent_fcm_model'])
                    and not all(callable(getattr(type(client), name, None))
                                for name in ('stream_route', 'stream_tool', 'stream_reply'))):
                if not isinstance(getattr(client, 'last_metrics', None), dict):
                    client.last_metrics = {}
                client.last_metrics.update(agent_fcm_route='main', agent_fcm_calls=0,
                                           agent_fcm_reason='main_route_selection_unavailable')

    def _stream_main_conversation_choice(self, client, settings, messages, cancel, epoch, actions, *, terminal_report=None, completion=None,
                                         project_image_binding=None, turn_review=None, controller_task=None):
        """Model-selected routing when supported; compatible one-pass fallback.

        Stop as soon as one complete, validated tool object arrives. Waiting for
        the model to invent a post-tool reply wastes latency and risks false
        completion claims. Closing the stream releases its model request lock.
        """
        if all(callable(getattr(type(client), name, None)) for name in ('stream_route', 'stream_tool', 'stream_reply')):
            return (yield from self._stream_routed_choice(client, settings, messages, cancel, epoch, actions,
                                                        terminal_report=terminal_report, completion=completion,
                                                        **({'turn_review': turn_review} if turn_review else {}),
                                                        project_image_binding=project_image_binding,
                                                        controller_task=controller_task))
        from .conversation_tools import reply_context
        working = reply_context(messages) if not actions else messages
        # The compatibility client retains one system message when bounding
        # history. Keep its charter and output contract ahead of per-turn notes.
        note = completion.note() if completion is not None else ''
        if project_image_binding is not None:
            from .project_image_request import routing_note
            note += routing_note(project_image_binding)
        if turn_review:
            note += '\nObserved tool feedback ' + json.dumps(turn_review)
        if note:
            working = list(working)
            if working and working[0].get('role') == 'system':
                working[0] = dict(working[0], content=working[0]['content'] + '\n' + note)
            else:
                working.insert(0, {'role': 'system', 'content': note})
        for attempt in range(2):
            parser, emitted = ConversationToolStream(actions), False
            method = client.stream_chat
            if attempt and callable(getattr(type(client), 'stream_conversation', None)):
                method = client.stream_conversation
            stream = self._conversation_generation_stream(client,
                method(settings['agent_model'], working, cancel), epoch, 'conversation')
            try:
                try:
                    for token in stream:
                        if cancel.is_set() or epoch != self.chat_epoch:
                            return None
                        visible = parser.feed(token)
                        if visible:
                            if completion is not None and completion.missing():
                                if actions and completion.reconsider_reply():
                                    from .workspace_progress import WorkspaceReassessment
                                    raise WorkspaceReassessment()
                                yield completion.incomplete_report()
                                return None
                            if terminal_report is not None:
                                yield terminal_report
                                return None
                            emitted = True
                            yield visible
                        completed = parser.completed_tool()
                        if completed is not None:
                            return completed
                finally:
                    close = getattr(stream, 'close', None)
                    if close:
                        close()
                if cancel.is_set():
                    return None
                call = parser.finish()
                if call is None:
                    if completion is not None and completion.missing():
                        if actions and completion.reconsider_reply():
                            from .workspace_progress import WorkspaceReassessment
                            raise WorkspaceReassessment()
                        yield completion.incomplete_report()
                        return None
                    yield terminal_report if terminal_report is not None else parser.drain_reply_tail()
                return call
            except ConversationToolError:
                boundary = getattr(self, 'conversation_user_update_boundary', None)
                if boundary is not None:
                    boundary(epoch)
                if emitted or attempt or cancel.is_set():
                    raise
                working = list(messages) + [{'role': 'user', 'content':
                    'The host rejected your output format; no action was executed. '
                    'Return one [tool] JSON object with exactly action and parameters, or a [reply]. '
                    'Do not append a reply to a tool call or claim an unexecuted action succeeded.'}]

    def _stream_routed_choice(self, client, settings, messages, cancel, epoch, actions, *, terminal_report=None, completion=None,
                              project_image_binding=None, turn_review=None, controller_task=None):
        from .conversation_router import routing_messages, validate_route, scoped_routing_for_model
        from .operation_routes import route_choices, resolve_route, validate_operation_binding, PAYLOAD_MODE_ROUTES, MORE_TOOLS
        from .routing_effort import routine_selection
        from .route_pages import conversation_page
        from .conversation import bounded_messages, conversation_budget, LocalServiceError
        from .project_image_request import scoped_actions, routing_note
        actions = scoped_actions(actions, project_image_binding)
        sampler = getattr(client, 'options', None)
        if not isinstance(sampler, dict): sampler = getattr(client, 'sampling', None)
        routing_budget = conversation_budget(sampler if isinstance(sampler, dict) else settings)
        scope_policy = scoped_routing_for_model(client, settings)
        operation_choices = getattr(client, 'supports_operation_routes', False) is True
        payload_modes = operation_choices and getattr(client, 'supports_payload_mode_routes', False) is True
        paged = payload_modes and getattr(client, 'supports_route_pages', False) is True
        operation = None
        payload_mode = None
        stage_metrics = {'agent_route_seconds': 0., 'agent_argument_seconds': 0.,
                         'agent_selected_action': None,
                         'agent_routing_mode': 'model_action_then_arguments',
                         'agent_route_scope_policy': 'original_q4_per_operation' if scope_policy else 'default'}
        # One small canonical checkpoint per selection, reused for its argument
        # pass. The model authors its milestone; the host supplies no task plan.
        project_note = ''
        checkpoint = None
        decision_review = False
        if completion is not None:
            from .project_brief import conversation_context, PROJECT_ITERATION_GUIDE
            checkpoint = conversation_context(getattr(self, 'memory', None), completion.request,
                                               task_id=getattr(completion, 'task_id', ''))
            if checkpoint:
                from .project_decision import needs_review
                from .working_record import brief_for_model
                decision_review = needs_review({'project_brief': checkpoint})
                shown = brief_for_model(checkpoint)
                project_note = '\n' + PROJECT_ITERATION_GUIDE + '\nSaved task checkpoint: ' + json.dumps(shown, ensure_ascii=False)
        if turn_review and not decision_review:
            project_note += '\nObserved tool feedback ' + json.dumps(turn_review)
            decision_review = True
        def build_routing_messages(rows, available, **kwargs):
            task_note = project_note
            if kwargs.get('route_page') is not None and checkpoint:
                # Only replace the host's update hint. Keep the stored task and
                # all user-authored fields byte-for-byte intact.
                hint = ('Save the milestone and next step by current revision before substantial work. '
                        'Update after a check or change of direction.')
                if checkpoint.get('brief_scope_changed') or (checkpoint.get('checklist') or {}).get('scope_changed'):
                    hint = checkpoint.get('update') or 'Check the current goal before reusing earlier notes.'
                elif 'vm_harness_patch_task' in kwargs['route_page'].choices:
                    hint = 'vm_harness_patch_task: send only changed brief fields. Update after a meaningful change.'
                elif 'vm_harness_save_task' in kwargs['route_page'].choices:
                    hint = 'vm_harness_save_task: ' + hint
                task_note = ('\nPrefer direct methods. For missing inputs, discover by output and plan backward. '
                             'Verify results and revise. Saved task checkpoint: ' +
                             json.dumps(dict(shown, update=hint), ensure_ascii=False))
            note = ((completion.note() if completion is not None else '')
                    + routing_note(project_image_binding, selection=kwargs.get('route_page') is not None) + task_note)
            try:
                built = routing_messages(rows, available, max_chars=routing_budget['max_chars']-len(note),
                                         max_turns=routing_budget['max_turns'],
                                         tool_argument_format=getattr(client, 'tool_argument_format', 'tagged'),
                                         structured_history=(settings.get('agent_provider') == 'llama_cached'
                                             and (settings.get('agent_model') in QWEN4_MODEL_IDS
                                                  or settings.get('agent_model') in {'qwen38-27b-q4', 'qwen38-27b-ai3'})), **kwargs)
            except (ValueError, LocalServiceError) as exc:
                raise ConversationContextError('The original request, tool evidence and build progress cannot fit the active routing context.') from exc
            if note:
                built[0] = dict(built[0], content=built[0]['content'] + note)
            return built
        try:
            if actions:
                from .tool_grounding import argument_catalog, available_route_actions
                catalog = (argument_catalog(self.memory, getattr(self, 'image_queue', None), messages,
                                             include_descriptions=True,
                                             include_knowledge='remove_knowledge' in actions,
                                             include_images=bool({'show_image', 'remove_artifact'}.intersection(actions)))
                           if getattr(self, 'memory', None) is not None else None)
                route_actions = available_route_actions(actions, catalog)
                all_choices = route_choices(route_actions, payload_modes=payload_modes) if operation_choices else route_actions
                started = time.perf_counter()
                routine = routine_selection(messages, decision_review=decision_review or bool(terminal_report)
                                            or bool(project_image_binding))
                for expanded in (False, True):
                    if cancel.is_set() or epoch != self.chat_epoch: return None
                    page = (conversation_page(all_choices, route_actions, messages, checkpoint, expanded=expanded,
                                              image_binding=project_image_binding) if paged else None)
                    visible_choices = page.choices if page else all_choices
                    prompt = build_routing_messages(messages, route_actions, catalog=catalog,
                        scoped_prohibitions=scope_policy, operation_choices=operation_choices,
                        payload_modes=payload_modes, route_page=page)
                    stream = self._conversation_generation_stream(client, client.stream_route(
                        settings['agent_model'], prompt, cancel, visible_choices), epoch, 'route',
                        routine_route=routine and not expanded, decision_review=decision_review)
                    chunks = []
                    try:
                        for chunk in stream:
                            if cancel.is_set() or epoch != self.chat_epoch: return None
                            chunks.append(chunk)
                    finally:
                        close = getattr(stream, 'close', None)
                        if close: close()
                    if cancel.is_set() or epoch != self.chat_epoch: return None
                    try:
                        selected = validate_route(''.join(chunks), visible_choices)
                    except ValueError as exc: raise ConversationToolError(str(exc)) from exc
                    if selected != MORE_TOOLS:
                        break
                    stage_metrics['agent_route_expanded'] = True
                stage_metrics['agent_route_seconds'] = time.perf_counter() - started
                try:
                    stage_metrics['agent_selected_route'] = selected
                    if operation_choices:
                        payload_mode = PAYLOAD_MODE_ROUTES.get(selected, (None, None))[1]
                        selected, operation = resolve_route(selected, route_actions, payload_modes=payload_modes)
                    stage_metrics['agent_selected_operation'] = operation
                    stage_metrics['agent_selected_payload_mode'] = payload_mode
                except ValueError as exc: raise ConversationToolError(str(exc)) from exc
            else:
                selected = 'reply'
            if cancel.is_set() or epoch != self.chat_epoch: return None
            if selected == 'reply':
                if completion is not None and completion.missing():
                    if actions and completion.reconsider_reply():
                        from .workspace_progress import WorkspaceReassessment
                        raise WorkspaceReassessment()
                    stage_metrics['agent_reply_source'] = 'observed_incomplete_workspace_build'
                    yield completion.incomplete_report()
                    return None
                if terminal_report is not None:
                    stage_metrics['agent_reply_source'] = 'verified_skill_result'
                    yield terminal_report
                    return None
                parser = ConversationToolStream([], allow_plain_reply=bool(
                    getattr(client, 'options', {}).get('enable_thinking', False)))
                from .conversation_tools import reply_context
                reply, fast = self._conversation_reply_method(client, settings)
                stage_metrics['agent_fast_spoken_reply'] = fast
                stream = self._conversation_generation_stream(client,
                    reply(settings['agent_model'], reply_context(messages), cancel), epoch, 'reply')
                try:
                    for chunk in stream:
                        if cancel.is_set() or epoch != self.chat_epoch: return None
                        visible = parser.feed(chunk)
                        if visible: yield visible
                    parser.finish()
                    tail = parser.drain_reply_tail()
                    if tail: yield tail
                finally:
                    close = getattr(stream, 'close', None)
                    if close: close()
                return None
            from .tool_grounding import validate_grounded_call
            stage_metrics['agent_selected_action'] = selected
            catalog = catalog if selected in {'show_image', 'remove_artifact', 'remove_knowledge', 'read_self', 'read_skill', 'run_skill', 'test_skill', 'update_skill', 'code_assist', 'compare_plan', 'adopt_skill', 'repair_skill', 'export_draft', 'write_draft'} else None
            if catalog is not None and selected in {'read_self', 'run_skill', 'test_skill', 'update_skill', 'code_assist', 'compare_plan', 'adopt_skill', 'repair_skill'}:
                catalog = argument_catalog(self.memory, getattr(self, 'image_queue', None), messages,
                                           include_descriptions=selected != 'read_self',
                                           include_test_suites=selected in {'test_skill', 'update_skill', 'adopt_skill', 'repair_skill'},
                                           include_configurations=selected == 'read_self')
            from .creator_mission import creator_mission
            creator = creator_mission(settings) if selected == 'write_draft' else None
            argument_error = None
            correcting_arguments = False
            allow_reconsider = getattr(client, 'supports_tool_reconsideration', False) is True
            task_edit = None
            if selected == 'mini_task' and payload_mode is not None:
                from .task_edits import BatchEdit, selected_edit
                task_edit = selected_edit(client, operation, payload_mode, checkpoint,
                                          bound_id=getattr(completion, 'task_id', '') or None)
            def before_next_batch(_submitted):
                if epoch != self.chat_epoch or cancel.is_set():
                    return False
                boundary = getattr(self, 'conversation_user_update_boundary', None)
                if boundary is not None:
                    boundary(epoch)
            from .tool_reconsideration import SelectionReconsideration
            started = time.perf_counter()
            try:
                if not task_edit:
                    from .fast_controller_conversation import propose_conversation_call
                    call, controller_metrics = propose_conversation_call(self, client, settings, messages,
                        cancel, epoch, actions, selected=selected, operation=operation, payload_mode=payload_mode,
                        terminal_report=terminal_report, completion=completion,
                        project_image_binding=project_image_binding, turn_review=turn_review, task=controller_task)
                    stage_metrics.update(controller_metrics)
                    if cancel.is_set() or epoch != self.chat_epoch or getattr(self, '_closed', False):
                        return None
                    if call is not None:
                        return call
                for attempt in range(2):
                    working = build_routing_messages(messages, actions, selected=selected, catalog=catalog,
                                                     creator_context=creator, scoped_prohibitions=scope_policy,
                                                     argument_error=argument_error, operation=operation,
                                                     payload_mode=payload_mode, allow_reconsider=allow_reconsider,
                                                     **({'task_edit': task_edit} if task_edit else {}))
                    # Both attempts keep the original user request anchored.
                    try: normalized = bounded_messages(working, **routing_budget)
                    except LocalServiceError as exc: raise ConversationContextError(str(exc)) from exc
                    if normalized != working:
                        raise ConversationContextError('Tool argument context would be truncated before inference; the request and evidence were not sent.')
                    parser = ConversationToolStream([selected], allow_plain_reply=False, allow_reconsider=allow_reconsider)
                    if task_edit:
                        generated = task_edit.stream(client, settings['agent_model'], working, cancel,
                            idle=False, reconsider=allow_reconsider, before_next=before_next_batch)
                    else:
                        generated = client.stream_tool(settings['agent_model'], working, cancel, selected,
                                                       **({'catalog':catalog} if catalog is not None else {}),
                                                       **({'operation':operation} if operation is not None else {}),
                                                       **({'payload_mode':payload_mode} if payload_mode is not None else {}),
                                                       **({'allow_reconsider':True} if allow_reconsider else {}))
                    stream = self._conversation_generation_stream(client, generated,
                        epoch, 'arguments', action=selected, operation=operation, payload_mode=payload_mode,
                        decision_review=decision_review or bool(argument_error),
                        argument_recovery=correcting_arguments)
                    argument_chunks = []
                    try:
                        try:
                            for chunk in stream:
                                if cancel.is_set() or epoch != self.chat_epoch: return None
                                argument_chunks.append(chunk)
                                if parser.feed(chunk):
                                    raise ConversationToolError('Selected tool phase cannot produce a spoken reply.')
                                call = parser.completed_tool()
                                if call is not None:
                                    try:return validate_grounded_call(validate_operation_binding(call, operation, payload_mode=payload_mode),catalog)
                                    except ValueError as exc:raise ConversationToolError(str(exc)) from exc
                            call = parser.finish()
                            if call is None:
                                raise ConversationToolError('The selected action needs a complete tool object.')
                            try:return validate_grounded_call(validate_operation_binding(call, operation, payload_mode=payload_mode),catalog)
                            except ValueError as exc:raise ConversationToolError(str(exc)) from exc
                        except LocalServiceError as exc:
                            from .conversation import LocalGenerationError
                            raw = ''.join(argument_chunks)
                            if isinstance(exc, LocalGenerationError) and exc.partial_text.startswith(raw):
                                raw = exc.partial_text
                            if (isinstance(exc, LocalGenerationError) and raw and selected == 'mini_task'
                                    and (operation in SOURCE_OPERATIONS or operation is None
                                         and partial_fields(raw).get('operation') in SOURCE_OPERATIONS)):
                                failed_operation = operation or partial_fields(raw).get('operation')
                                raise IncompleteToolGeneration(selected, failed_operation, raw, exc) from exc
                            if getattr(exc, 'failure_kind', None) == 'response_format':
                                # A provider may reject the complete public object before
                                # yielding tool bytes. Use the same bounded correction as
                                # parser rejection; never replay rejected content or relax
                                # the selected action, operation, schema or reference checks.
                                from .generation_diagnostics import argument_rejection
                                failure = ConversationToolError(argument_rejection(exc))
                                failure.rejected_selection = getattr(exc, 'rejected_selection', None)
                                raise failure from exc
                            raise
                        finally:
                            close = getattr(stream, 'close', None)
                            if close: close()
                    except SelectionReconsideration as exc:
                        raise exc.bind(selected, operation, payload_mode=payload_mode)
                    except IncompleteToolGeneration:
                        raise
                    except ConversationToolError as exc:
                        # A batch already corrected its failed part in place.
                        # Starting over would discard all accepted entries.
                        if attempt or cancel.is_set() or (task_edit and isinstance(task_edit, BatchEdit)): raise
                        correcting_arguments = bool(getattr(exc, 'rejected_selection', None))
                        argument_error = str(exc)
            finally:
                stage_metrics['agent_argument_seconds'] = time.perf_counter() - started
        finally:
            client.last_metrics.update(stage_metrics)

    def _queue_conversation_image(self, prompt, cancel, epoch, activity_id, *, session_id=None, use_references=False):
        if cancel.is_set() or epoch != self.chat_epoch:
            return None
        if self.generate_image(prompt, fullscreen=True, compose_prompt=False, session_id=session_id,
                               source='conversation_tool', use_references=use_references):
            return self._last_queued_image
        return None

    def record_conversation_image_result(self, event):
        receipt = self._conversation_image_receipts.pop(event.get('image_request_id'), None)
        if not receipt:
            return
        text = ('Image rendering completed and was saved locally.' if event['type'] == 'image_complete'
                else 'Image rendering failed: ' + str(event.get('text', 'Unknown error'))[:500])
        self._store_conversation_image_receipt(receipt, text)

    def _store_conversation_image_receipt(self, receipt, text):
        # Evidence for subsequent turns; no completion TTS or second model call.
        if self.current().get('memory_history_enabled', True):
            self._memory_call(self.memory.add_message, receipt['session_id'], 'assistant', text)
        if receipt['session_id'] == self.memory_session_id:
            self.history.append({'role': 'assistant', 'content': text})
            from .conversation import conversation_budget
            self.history = self.history[-conversation_budget(self.current())['max_turns']:]
