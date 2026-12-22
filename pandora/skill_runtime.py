"""Checkpointed execution of pinned, editable skills through existing capabilities."""
from __future__ import annotations

import json
import threading
import time

from .reflection import ReflectionError, LEARNING_ACTIONS


class SkillRunner:
    def __init__(self, idle):
        self.idle = idle

    def _definition(self, activity):
        params = activity['plan']['parameters']
        return self.idle.controller.memory.resolve_skill(params['id'], params['revision'])

    @staticmethod
    def _steps(definition, progress):
        return (progress.get('resolved_steps', []) if definition['kind'] == 'javascript'
                else definition['steps'])

    def can_resume(self, activity):
        try:
            definition = self._definition(activity)
            progress = activity.get('result') or {}
            steps = self._steps(definition, progress)
            index = progress.get('next_step', 0)
            if index >= len(steps): return True
            action = steps[index]['action']; policy = self.idle.engine.policy
            from .mini_task import available as mini_available
            return not ((action == 'generate_image' and (not policy.allow_images or
                        self.idle.engine.snapshot()['images_remaining'] == 0)) or
                        (action == 'email_owner' and not policy.allow_owner_email) or
                        (action == 'read_knowledge' and not policy.allow_knowledge) or
                        (action == 'read_skill' and not (policy.allow_skills or policy.allow_learning)) or
                        (action == 'mini_task' and (not policy.allow_skills or not mini_available())) or
                        (action in LEARNING_ACTIONS and not policy.allow_learning))
        except (ValueError, RuntimeError, KeyError):
            return False

    def _emit(self, kind, record, **data):
        self.idle.controller.emit(kind, idle_id=record['id'], run_token=record['run_token'], **data)

    def _checkpoint(self, activity, progress):
        return self.idle.engine.checkpoint(activity['id'], activity['run_token'],
            max(activity['step'], 2 + int(progress.get('next_step', 0))), progress)

    def advance(self, activity):
        idle = self.idle
        if idle.cancel.is_set(): return
        activity = idle.engine._active(activity['id'], activity['run_token'], time.time())
        if time.time() < (activity.get('result') or {}).get('resume_after', 0): return
        definition = self._definition(activity)
        progress = activity.get('result') or {}
        if progress.get('_design_queue_handoff'):
            # A queued concept releases this worker. Resume the saved next step
            # only after the image queue and its renderer have both drained.
            if idle.busy(): return
            progress = dict(progress)
            for key in ('_design_queue_handoff', 'remaining_steps', 'continuation'):
                progress.pop(key, None)
            activity = self._checkpoint(activity, progress)
        if progress.get('stopped_after_vm_failure') is True or progress.get('status') == 'decision_needed':
            finished = idle.engine.complete(activity['id'], activity['run_token'], progress)
            self._emit('idle_complete', activity, activity=finished, result=progress)
            return
        if not progress.get('skill_prepared'):
            from .local_skills import skill_context
            context = skill_context(definition, activity['plan']['parameters'],
                idle.context() | {'self_state': idle.controller.character_state.snapshot(),
                                  'working_agenda': idle.controller.memory.current_agenda().get('text', '')})
            progress = {'skill_prepared': True, 'skill_id': definition['id'],
                        'revision': definition['revision'], 'next_step': 0, 'results': [],
                        'workflow_image_attempts': []}
            if definition['kind'] == 'javascript':
                idle.phase = 'skill_code'
                cancel = idle.cancel
                def evaluate():
                    try:
                        from .skill_sandbox import MAX_OUTPUT_TEXT_CHARS, run_skill, valid_output_text
                        from .local_skills import validate_skill_steps
                        output = run_skill(definition['code'], context, cancel=cancel)
                        steps = output.get('actions', [])
                        if steps: steps = validate_skill_steps(steps)
                        from .local_skills import MAX_SKILL_BYTES
                        if len(json.dumps(steps, ensure_ascii=False).encode('utf8')) > MAX_SKILL_BYTES:
                            raise ReflectionError('Skill action output exceeds its checkpoint budget.')
                        text = output.get('text', '')
                        if not valid_output_text(text):
                            raise ReflectionError(f'Skill text must contain at most {MAX_OUTPUT_TEXT_CHARS} characters without NUL.')
                        if cancel.is_set(): return
                        ready = progress | {'resolved_steps': steps, 'code_text': text}
                        self._checkpoint(activity, ready)
                        self._emit('idle_skill_advance', activity)
                    except Exception as exc:
                        idle._fail(activity, cancel, exc)
                    finally:
                        idle.controller.emit('idle_refresh')
                idle.worker = threading.Thread(target=evaluate, daemon=True, name='Pandora skill VM')
                idle.worker.start()
                return
            activity = self._checkpoint(activity, progress)
        steps = self._steps(definition, progress)
        if definition['kind'] != 'javascript' and progress.get('resolved_steps') != steps:
            # Also upgrades a paused pre-existing workflow before any new effect.
            progress = dict(progress, resolved_steps=steps)
            activity = self._checkpoint(activity, progress)
        index = progress['next_step']
        if index >= len(steps):
            finished = idle.engine.complete(activity['id'], activity['run_token'], progress)
            self._emit('idle_complete', activity, activity=finished, result=progress)
            return
        if not self.can_resume(activity):
            idle.interrupt('Skill paused by its capability or image budget.')
            return
        step = steps[index]
        if step['action'] == 'generate_image':
            # This is trusted execution bookkeeping, never model-supplied state.
            with idle.engine._lock:
                fresh = idle.engine._active(activity['id'], activity['run_token'], time.time())
                if idle.engine.snapshot()['images_remaining'] == 0:
                    idle.interrupt('Hourly image budget reached; skill checkpoint saved.')
                    return
                progress = dict(fresh['result'])
                progress['workflow_image_attempts'] = (progress.get('workflow_image_attempts', []) + [time.time()])[-64:]
                activity = self._checkpoint(fresh, progress)
        idle.activity = activity
        idle.status_text = f"Skill: {definition['name']} · {index + 1}/{len(steps)}"
        def completed(result):
            with idle.engine._lock:
                fresh = idle.engine._active(activity['id'], activity['run_token'], time.time())
                if idle.cancel.is_set(): return
                saved = dict(fresh['result'])
                from .workflow_drafts import PUBLIC_DRAFT_ACTIONS, persist_workflow_draft, draft_reference, workflow_export_receipt
                if step['action'] in PUBLIC_DRAFT_ACTIONS:
                    result = persist_workflow_draft(idle.controller.memory, fresh['id'], fresh['run_token'], index, step, result, cancel=idle.cancel)
                    saved.setdefault('workflow_drafts', {})[str(index)] = draft_reference(result)
                # Keep the durable result small; full image/graph artifacts live
                # in their existing stores and are presented separately.
                excerpt = json.dumps(result, ensure_ascii=False, default=str)[:900]
                from .skill_workspace import step_evidence, failed_step
                workspace = step_evidence(step, result)
                saved['results'] = saved.get('results', []) + [{'action': step['action'], 'excerpt': excerpt,
                    **workspace,
                    **workflow_export_receipt(step, result),
                    **({'draft_id': result['activity_id']} if step['action'] in PUBLIC_DRAFT_ACTIONS else {})}]
                saved['next_step'] = index + 1
                saved['resume_after'] = time.time() + result['rest_seconds'] if step['action'] == 'wait' else 0
                for key in ('seed', 'prompt', 'resume_mode'): saved.pop(key, None)
                if result.get('status') == 'decision_needed':
                    saved.update(status='decision_needed', waiting_for_user=False, decision=result,
                                 remaining_steps=len(steps) - index - 1)
                if failed_step(workspace):
                    saved.update(stopped_after_vm_failure=True, failed_step=index,
                                 remaining_steps=len(steps) - index - 1)
                handoff = result.get('_design_queue_handoff')
                if handoff:
                    saved.update(_design_queue_handoff=handoff,
                        remaining_steps=len(steps) - index - 1,
                        continuation='Project concept queued; later workflow steps have not executed.')
                self._checkpoint(fresh, saved)
                if failed_step(workspace) or result.get('status') == 'decision_needed':
                    finished = idle.engine.complete(activity['id'], activity['run_token'], saved)
                    self._emit('idle_complete', activity, activity=finished, result=saved)
                    return
            if handoff:
                # UI-thread pause preserves the continuation without reporting
                # a user interruption or leaving the queue blocked by this skill.
                self._emit('idle_skill_image_handoff', activity)
                return
            self._emit('idle_skill_output', activity, action=step['action'], result=result)
            self._emit('idle_skill_advance', activity)
        from .workflow_drafts import PUBLIC_DRAFT_ACTIONS, load_workflow_draft
        if step['action'] in PUBLIC_DRAFT_ACTIONS:
            with idle.engine._lock:
                result = load_workflow_draft(idle.controller.memory, activity['id'], activity['run_token'], index, step, cancel=idle.cancel)
            if result is not None:
                completed(result)
                return
        idle.execute(primitive=step, on_complete=completed)

    def handle(self, event):
        idle = self.idle
        activity = idle.activity
        if not activity or idle.cancel.is_set() or event.get('idle_id') != activity['id'] or event.get('run_token') != activity['run_token']:
            return
        if event['type'] == 'idle_skill_image_handoff':
            idle.interrupt('Project concept queued; skill checkpoint saved until image generation finishes.')
            idle.status_text = 'Project concept queued · skill checkpoint saved'
        elif event['type'] == 'idle_skill_advance':
            # The thread may still be returning from emit; the normal timer
            # waits for it to drain before dispatching the next primitive.
            idle.activity = idle.controller.memory.get_activity(activity['id'])
            idle.phase = 'planning'
        elif event['type'] == 'idle_skill_output':
            action, result = event['action'], event['result']
            window = idle.controller.window
            if action == 'generate_image':
                window.set_generated_image(result['path'], result['metadata'])
                window.append_image(result['path'], result['metadata'])
            elif action in {'journal', 'write_draft', 'image_draft', 'ask_user', 'speak'}:
                if action == 'ask_user' and (result.get('already_asked') or result.get('status') == 'decision_needed'):
                    idle.refresh()
                    return
                from .pending_questions import idle_draft_preview
                text = (idle_draft_preview(action, result, activity.get('context') or {})
                        if action in {'journal', 'write_draft', 'image_draft'} else result['text'])
                window.append_message('Harley · skill', text)
                if action in {'ask_user', 'speak'} and idle.controller.current().get('memory_history_enabled', True):
                    if not result.get('message_id'):
                        idle.controller.memory.add_message(idle.controller.memory_session_id, 'assistant', result['text'])
                    idle.controller.history.append({'role': 'assistant', 'content': result['text']})
                    idle.controller.history = idle.controller.history[-24:]
        idle.refresh()
