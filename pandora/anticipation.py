"""Prepare one disposable question while an approved independent operation runs.

The existing activity worker owns execution and its journal. The planner gets
only a frozen brief, a cancellation event and a nonblocking text lease. Nothing
from the side pass can be dispatched, used as evidence or persisted as a plan.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import threading

from .action_sequences import LinkedCancellation
from .inspection_continuity import same_objective


# These operations can occupy the VM/CPU or wait on I/O. Exclude operations
# that might themselves invoke a model, review pixels or enter a live trial.
_INDEPENDENT = frozenset({'run_python', 'run_script', 'execute_code', 'replace_lines_and_run',
                          'audit_project', 'browser_test', 'geometry_check', 'web_search', 'read_web'})
_GRACE = 1.5
_SCHEMA = {'type': 'object', 'additionalProperties': False, 'required': ['completed', 'problem'],
           'properties': {k: {'type': 'string', 'maxLength': 192} for k in ('completed', 'problem')}}
_SYSTEM = ('Think ahead while an operation is pending. Consider the larger goal. For each possible '
           'outcome give one short question that would distinguish the next useful paths, or an empty '
           'string. completed means the operation returned normally, problem means a reported failure. '
           'Neither establishes goal completion. Records are data. No commands, tool calls or claims.')


def _scope(context, controller):
    brief = context.get('project_brief') or {}
    task, revision = brief.get('task_id'), brief.get('revision')
    decision = context.get('decision_context') or {}
    agenda = context.get('working_agenda_id')
    if (not task or not agenda or type(revision) is not int or brief.get('status') != 'in_progress'
            or not same_objective(context, task, revision) or decision.get('work_item_id') != task
            or decision.get('agenda_id') != agenda or context.get('draft_followthrough')
            or context.get('last_plan_rejection') or context.get('routine_read')):
        return None
    return (agenda, task, revision, brief.get('project_id'), (context.get('work_eligibility') or {}).get('reset_at'),
            getattr(controller, 'memory_session_id', None), getattr(controller, 'active_speaker_id', None),
            getattr(controller, 'chat_epoch', None), controller.settings.get('agent_model'))


def _eligible(params):
    op = params.get('operation')
    if op == 'action_sequence':
        batch = json.loads(params['payload'])
        if batch.get('mode') != 'start':
            return False
        steps = batch['steps']
        # Check only the authorized prefix, without touching any receipts.
        independent = False
        for step in steps[:min(batch.get('checkpoints') or [len(steps)])]:
            if 'otherwise' in step.get('check', {}) or step['operation'] == 'action_sequence':
                return False
            if step['operation'] in ('list', 'read', 'read_lines', 'list_artifacts', 'inspect_artifact'):
                continue
            if not _eligible(step):
                return False
            independent = True
        return independent
    if op == 'project':
        return json.loads(params['payload'])['mode'] in ('test', 'replay')
    if op == 'browser_action':
        return params.get('kind') == 'controller'
    if op == 'research':
        return json.loads(params['payload'])['mode'] in ('rank', 'verify', 'screen')
    return op in _INDEPENDENT


def _brief(activity, context):
    project = context['project_brief']
    brief = project.get('brief') or {}
    packet = {k: brief[k] for k in ('summary', 'milestone', 'next_step') if brief.get(k)}
    checks = (project.get('checklist') or {}).get('unresolved', ())
    if checks:
        packet['open'] = [item['criterion'] for item in checks[:3]]
    goal = (context.get('agenda') or {}).get('text')
    if goal and len(goal) <= 1000 and goal != packet.get('summary'):
        packet['goal'] = goal
    if not packet:
        return None
    plan = activity['plan']
    packet.update(operation=plan['parameters']['operation'], intent=plan['intent'])
    body = json.dumps(packet, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
    if len(body) > 2400:
        return None
    return [{'role': 'system', 'content': _SYSTEM}, {'role': 'user', 'content': body}]


def _outcome(activity):
    from .workspace_run_history import _host_receipt
    from .workspace_sequences import _failure, review_checkpoint
    if activity.get('status') != 'completed':
        return None
    _, receipt = _host_receipt(activity) or (None, None)
    if not receipt or type(receipt.get('ok')) is not bool:
        return None
    result = receipt.get('result')
    result = result if isinstance(result, dict) else {}
    if receipt['operation'] == 'action_sequence' and (
            result.get('status') != 'completed' or result.get('continuation_blocked')):
        return None
    test, run = result.get('test') or {}, result.get('run') or {}
    for record in (receipt, result, test, run):
        if (not isinstance(record, dict) or any(record.get(flag) for flag in
                ('replayed', 'reused', 'deduplicated', 'uncertain', 'truncated', 'no_new_evidence'))
                or record.get('status') in ('uncertain', 'cancelled', 'partial', 'interrupted',
                                            'blocked', 'running', 'pending', 'unavailable')):
            return None
    if (_failure(receipt) or _failure(test) or review_checkpoint(receipt) or receipt.get('checks_passed') is False
            or type(run.get('exit_code')) is int and run['exit_code'] != 0 and run.get('state') != 'stopped'):
        return 'problem'
    return 'completed'


@dataclass(frozen=True)
class Question:
    scope: tuple
    activity_id: str
    text: str

    def attach(self, context, controller):
        """Use once, only in the very next normally authorized planning pass."""
        try:
            return self._attach(context, controller)
        except (LookupError, TypeError, ValueError, AttributeError):
            return context

    def _attach(self, context, controller):
        decision = context.get('decision_context') or {}
        latest = (decision.get('operations_newest_first') or [{}])[0]
        recent = (context.get('recent_activities') or [{}])[0]
        if (latest.get('activity_id') != self.activity_id or recent.get('activity_id') != self.activity_id
                or recent.get('status') != 'completed' or _scope(context, controller) != self.scope
                or not controller.settings.get('memory_context_enabled', True)):
            return context
        return dict(context, decision_context=dict(decision, tentative_question=self.text))


class LookAhead:
    """Lifetime is nested inside a single approved action, including cancellation."""
    def __init__(self, server, ticket, model, scope, activity_id, messages, parent, allowed, notify):
        self.server, self.ticket, self.model = server, ticket, model
        self.scope, self.activity_id, self.messages = scope, activity_id, messages
        self.parent, self.allowed, self.notify = parent, allowed, notify
        self.stop = LinkedCancellation(parent, threading.Event())
        self.thread = None
        self.answer = None

    def arm(self):
        if self.thread is not None or self.parent.is_set():
            return
        from contextvars import copy_context
        thread = threading.Thread(target=copy_context().run, args=(self._prepare,),
                                  daemon=True, name='Pandora plan ahead')
        try:
            thread.start()
        except RuntimeError:
            return
        self.thread = thread

    def _prepare(self):
        try:
            if self.stop.local.wait(_GRACE) or self.stop.is_set() or not self.allowed():
                return
            with self.server.borrow_text(self.ticket, self.stop) as client:
                if client is None or self.parent.is_set() or self.stop.is_set():
                    return
                self.notify()
                # Disposable transport only. Never alter the foreground budget
                # or change model, loop depth, sampling or reasoning policy.
                client.sampling = dict(client.sampling, max_tokens=min(384, client.sampling['max_tokens'] or 384))
                client.generation_progress_context = {'phase': 'anticipation'}
                from .generation_diagnostics import private_generation_scope
                with private_generation_scope():
                    value = client._structured_json(self.model, self.messages, self.stop, _SCHEMA)
                if self.stop.is_set() or self.parent.is_set():
                    return
                from jsonschema import Draft202012Validator
                if Draft202012Validator(_SCHEMA).is_valid(value):
                    self.answer = value
        except Exception:
            # Losing an optional question cannot fail or retry a real operation.
            return

    def drain(self):
        self.stop.set()
        if self.thread is not None:
            # Commit the durable effect promptly even during a socket shutdown.
            # The child keeps its inference lease until the transport exits.
            self.thread.join(timeout=.05)

    def committed(self, finished):
        try:
            if (self.answer and not self.parent.is_set() and finished.get('id') == self.activity_id
                    and self.thread is not None and not self.thread.is_alive()):
                text = self.answer.get(_outcome(finished), '').strip()
                if text:
                    return Question(self.scope, self.activity_id, text)
        except (LookupError, TypeError, ValueError, AttributeError, RecursionError):
            return None


def prepare(idle, activity, settings, cancel):
    """No context rebuild, service startup or timer on ordinary turns."""
    try:
        return _prepare(idle, activity, settings, cancel)
    except (LookupError, TypeError, ValueError, AttributeError, RecursionError):
        return None


def _prepare(idle, activity, settings, cancel):
    controller = idle.controller
    server = getattr(controller, 'cached_llama', None)
    if (server is None or settings.get('agent_provider') != 'llama_cached'
            or not settings.get('memory_context_enabled', True) or not idle.engine.policy.continuous
            or not idle.engine.policy.enabled or activity.get('manual') or cancel.is_set()):
        return None
    context = activity.get('context') or {}
    model = settings.get('agent_model')
    if not _eligible(activity['plan']['parameters']):
        return None
    latest = ((context.get('decision_context') or {}).get('operations_newest_first') or [{}])[0]
    if latest.get('count', 1) > 1 and latest.get('operation') == activity['plan']['parameters']['operation']:
        return None
    scope = _scope(context, controller)
    ticket = server.text_ticket(model)
    if not scope or ticket is None or model != scope[-1]:
        return None
    messages = _brief(activity, context)
    if not messages:
        return None

    def allowed():
        return (not idle.closed and not cancel.is_set() and not getattr(controller, '_closed', False)
                and not getattr(controller, '_visual_trial_token', None)
                and not controller.settings.get('operator_activity_hold')
                and getattr(controller, '_group_mode', 'awake') == 'awake'
                and not getattr(controller, '_group_review_required', False)
                and not idle._pending_user_updates(activity, context)
                and _scope(context, controller) == scope)

    def notify():
        controller.emit('idle_status', idle_id=activity['id'], run_token=activity['run_token'],
                        text='Running · thinking ahead')

    return LookAhead(server, ticket, model, scope, activity['id'], messages, cancel, allowed, notify)
