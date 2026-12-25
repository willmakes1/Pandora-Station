"""Recognize routine follow-ups from host receipts, never prompt text.

This changes effort for one selection only. A new choice's arguments, goals,
edits, reviews and replies still have their own independent reasoning policy.
"""
import json


def bounded_routine_effort(main, routine):
    """Routine work may lower the owner's main effort, never raise it."""
    ranks = {'off': 0, 'none': 0, 'low': 1, 'medium': 2, 'high': 3, 'xhigh': 4}
    if main in ranks and routine in ranks and ranks[routine] < ranks[main]:
        return routine
    return main


def rejected_selection(context, validation):
    """Only an unsubmitted argument object can justify a cheaper correction.

    Record host route identifiers, never the generated payload or private text.
    Do not mistake a transport failure, selector, reply or run for a bad call.
    """
    if (context.get('phase') not in ('arguments', 'idle_agenda_arguments')
            or not context.get('action') or not isinstance(validation, dict)
            or validation.get('category') not in ('invalid_json', 'schema_violation')
            or validation.get('phase') not in ('parse', 'schema')):
        return None
    target = {k: context[k] for k in ('action', 'operation', 'payload_mode') if context.get(k)}
    if target['action'] == 'mini_task' and not target.get('operation'):
        return None
    if context.get('argument_recovery') is True:
        target['retried'] = True
    return target


def matches_rejected_route(context, selection):
    """Identify a repeated tool choice independently of its reasoning effort."""
    if (not selection.get('action') or not selection.get('task_id')
            or selection['action'] == 'mini_task' and not selection.get('operation')):
        return False
    feedback = context.get('last_plan_rejection') or {}
    if not isinstance(feedback, dict):
        return False
    target = feedback.get('rejected_selection')
    return (isinstance(target, dict) and feedback.get('task_id') == selection['task_id']
            and all(target.get(k) == selection.get(k) for k in ('action', 'operation', 'payload_mode')))


def same_rejected_selection(context, selection):
    """Only use routine effort for a matching route without steering or scope changes."""
    return (not context.get('user_updates') and not context.get('accepted_project_handoff')
            and not (context.get('project_brief') or {}).get('brief_scope_changed')
            and matches_rejected_route(context, selection))


def _metadata(operation, mode):
    return (operation in ('list', 'list_artifacts', 'tool_help', 'blender_help', 'cad_help')
            or operation == 'project' and mode in ('list', 'capabilities')
            or operation == 'harness' and mode in ('list', 'brief', 'discover'))


def _follow_up(receipt):
    if (receipt.get('type') != 'completed_tool_observation' or receipt.get('ok') is not True
            or receipt.get('failure_kind') or receipt.get('presentation_incomplete')):
        return False
    call = receipt.get('call') or {}
    if call.get('action') == 'read_self':
        page = receipt.get('inspection') or {}
        return page.get('status') == 'partial' and bool(page.get('next_read'))
    args = call.get('parameters') or {}
    operation = args.get('operation')
    result = receipt.get('outcome') or {}
    if (call.get('action') != 'mini_task' or result.get('status') != 'execution_completed'
            or result.get('operation') != operation or result.get('uncertain') or result.get('recovery')):
        return False
    page = result.get('read_progress') or {}
    if (page.get('operation') == operation and page.get('status') == 'partial'
            and page.get('next_read')):
        return True
    mode = None
    if operation in ('project', 'harness'):
        try:
            payload = json.loads(args.get('payload') or '{}')
        except (ValueError, TypeError, RecursionError):
            return False
        mode = payload.get('mode') if isinstance(payload, dict) else None
    return _metadata(operation, mode)


def routine_selection(messages=(), *, context=None, decision_review=False):
    """Unknown evidence, steering, new goals and retries keep the main effort."""
    if decision_review:
        return False
    if context is None:
        return bool(messages and _follow_up(messages[-1].get('_tool_receipt') or {}))

    goal = context.get('goal_reconsideration') or {}
    decision = context.get('decision_context') or {}
    brief = context.get('project_brief') or {}
    agenda_id = context.get('working_agenda_id')
    if (not agenda_id or goal.get('continue_current_goal') is not True or goal.get('due')
            or (brief.get('decision_review') or {}).get('effort') == 'review'
            or agenda_id != (goal.get('current_goal') or {}).get('id')
            or agenda_id != decision.get('agenda_id')
            or brief.get('brief_scope_changed') or (decision.get('checks') or {}).get('scope_changed')
            or brief.get('task_id') != decision.get('work_item_id')
            or any(context.get(k) for k in ('user_updates', 'accepted_project_handoff',
                'draft_followthrough', 'last_plan_rejection', 'design_recovery', 'design_followthrough'))):
        return False
    # Scoped history can omit a rejected plan or an operation from another task.
    # Match the actual last activity before trusting a summarized operation.
    calls = decision.get('operations_newest_first') or ()
    recent = context.get('recent_activities') or ()
    if not calls or not recent:
        return False
    last = calls[0]
    return bool(last.get('activity_id') and last['activity_id'] == recent[0].get('activity_id')
        and last.get('status') == recent[0].get('status') == 'completed'
        and last.get('tool_ok') is True and not last.get('precondition') and last.get('count', 1) == 1
        and _metadata(last.get('operation'), last.get('mode')))
