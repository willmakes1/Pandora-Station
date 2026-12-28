"""Public activity and agenda projections for the Harley tab."""
import json
import re

from .draft_followthrough import external_obligations
from .draft_edit_history import REJECTION_MESSAGES as _REJECTIONS
from .memory import _rows
from .pending_questions import _scope


_ACTIVITY_LIMIT = 8
_QUERY_LIMIT = 30
_ACTION_LABELS = {
    'write_draft': 'Write a draft', 'read_self': 'Read own records',
    'ask_user': 'Ask a question', 'update_agenda': 'Update agenda',
    'test_skill': 'Test a skill', 'read_knowledge': 'Consult project knowledge',
    'update_knowledge': 'Update knowledge', 'wait': 'Wait',
    'workflow': 'Run a workflow', 'code_assist': 'Request coding help',
}
_PRIVATE_MARKER = re.compile(r'<\s*/?\s*(?:think|thinking|analysis)\b|\[\s*/?analysis\s*\]|<\|(?:channel|im_start)\|>', re.I)
_GOAL_CHOICES = {
    'keep': 'Continue the current goal', 'revise': 'Revise the goal',
    'park': 'Set the goal aside', 'abandon': 'Stop pursuing this goal',
    'choose': 'Choose a goal', 'wait': 'Wait',
}


def _display_text(value, limit):
    if not isinstance(value, str) or _PRIVATE_MARKER.search(value):
        return ''
    text = ' '.join(value.split())
    return text if len(text) <= limit else text[:limit - 1].rstrip() + '…'


def empty_overview(scheduler='', *, error=''):
    return {'scheduler': scheduler, 'agenda': {}, 'external': [], 'questions': [], 'recent': [], 'error': error}


def _result_summary(activity):
    plan = activity.get('plan') or {}
    action = plan.get('action', '')
    result = activity.get('result') or {}
    if not isinstance(result, dict):
        result = {}
    status = activity.get('status')
    if status == 'failed':
        # Diagnostic strings and rejected model output can contain private or untrusted material.
        reason = activity.get('reason') or ''
        for prefix, message in _REJECTIONS.items():
            if reason.startswith(prefix):
                return message
        if not action:
            return 'No action accepted.'
        return 'Action failed.'
    if status == 'paused':
        return 'Work paused.'
    if status == 'cancelled':
        return 'Action cancelled.'
    if status == 'running':
        return 'Action selected.' if action else 'Selecting an action.'
    if status != 'completed':
        return ''
    if action == 'mini_task':
        if result.get('operation') == 'action_sequence':
            from .mini_task import task_outcome
            if (task_outcome(activity['plan'], result) or {}).get('review_required'):
                return 'Sequence paused for review. Check the last result before continuing.'
        if result.get('source') == 'pandora.improvement_experiments':
            experiment = result.get('experiment') or {}
            if experiment:
                return ('Improvement experiment · ' + _display_text(experiment.get('id'), 60)
                        + ' · ' + _display_text(experiment.get('status'), 60)
                        + '. Evidence applies to its recorded tests.')
        if result.get('passed') is False:
            return 'The saved-file check ran and failed; the project remains unverified.'
        from .workspace_activity_evidence import workspace_activity_evidence
        receipt = workspace_activity_evidence(activity)
        if receipt:
            operation = _display_text(receipt.get('operation'), 60)
            path = _display_text(receipt.get('path'), 100)
            if receipt['status'] == 'sequence_preview':
                return 'Previewed the proposed sequence. No steps ran.'
            if receipt.get('run_failed') is True:
                return 'Read project ' + receipt['inspection']['mode'] + '. The program run failed.'
            if receipt['status'] == 'review_unavailable':
                return 'Visual report rejected. The saved image remains available for review.'
            if not receipt['ok'] or receipt['status'] == 'execution_failed':
                recovery = receipt.get('read_recovery') or {}
                if recovery.get('status') == 'not_found_in_requested_area':
                    location = _display_text((recovery.get('requested') or {}).get('canonical_path'), 180)
                    return 'Saved file not found' + (f' · {location}' if location else '') + '. No file was changed.'
                return f'Sandbox {operation} reported a failure.'
            if receipt.get('source_committed') and operation in {'write', 'append', 'edit', 'replace_lines'}:
                return f'Saved sandbox source · {path}. Not yet executed or verified.'
            if receipt.get('exit_code') == 0:
                return f'Sandbox {operation} exited successfully. Content quality remains unverified.'
            return f'Sandbox {operation} completed' + (f' · {path}' if path else '') + '.'
    if action == 'run_skill' and result.get('stopped_after_vm_failure') is True:
        from .skill_workspace import skill_review_required
        if skill_review_required(result):
            return 'Skill paused for review. Later steps did not run.'
        return 'A VM step failed; remaining skill steps did not run.'
    if action == 'read_self':
        review = result.get('draft_goal_review') or {}
        focus = (activity.get('context') or {}).get('draft_followthrough') or {}
        if (isinstance(review, dict) and result.get('source') == 'pandora.own_memory.self_inspection'
                and result.get('section') == 'drafts' and result.get('id')
                and review.get('draft_id') == result['id'] == focus.get('draft_id')
                and re.fullmatch(r'[0-9a-f]{64}', str(review.get('draft_sha256')))
                and review['draft_sha256'] == focus.get('draft_sha256')):
            label = {'revise': 'Local review found changes needed.', 'ready': 'Saved draft passed local review.',
                     'blocked': 'Local review recorded an outstanding requirement.'}.get(review.get('verdict'))
            if label:
                unapproved = (review.get('commercial_evidence') or {}).get('unapproved') or []
                count = len({r['line'] for r in unapproved if isinstance(r, dict) and type(r.get('line')) is int})
                if count:
                    label += f" {count} {'line contained' if count == 1 else 'lines contained'} unapproved claims."
                return label
        section = _display_text(result.get('section'), 60).replace('_', ' ')
        return f'Read {section}.' if section else 'Read completed.'
    if action == 'write_draft':
        title = _display_text(result.get('title'), 100)
        edit = result.get('targeted_edit') or {}
        if result.get('activity_id') == activity.get('id') and isinstance(edit, dict) and edit:
            saved = 'Saved targeted edits' + (' to ' + title if title else '') + '.'
            groups = edit.get('removed_groups')
            if edit.get('selected_operation') == 'remove_groups' and isinstance(groups, list) and groups:
                noun = 'group' if len(groups) == 1 else 'groups'
                saved = f'Removed {len(groups)} flagged {noun}' + (' from ' + title if title else '') + '.'
            old, new = edit.get('unsupported_before'), edit.get('unsupported_after')
            if type(old) is int and type(new) is int:
                saved += f' Unapproved claims went from {old} to {new}.'
            return saved
        return f'Saved local draft · {title}' if title else 'Saved a local draft.'
    if action == 'update_agenda':
        if result.get('changed') is False:
            return 'Goal unchanged.'
        dispositions = {'revise': 'Saved a revised goal.', 'park': 'Set the goal aside for later.',
                        'abandon': 'Stopped pursuing the goal.', 'choose': 'Saved a new goal.'}
        if result.get('disposition') in dispositions:
            return dispositions[result['disposition']]
        return 'Saved an agenda revision.'
    if action == 'test_skill' and type(result.get('passed')) is bool:
        return 'Skill tests passed.' if result['passed'] else 'Skill tests found a failure.'
    if action == 'ask_user' and result.get('question_id'):
        return 'Reused the saved question.' if result.get('already_asked') else 'Saved a question.'
    if action == 'wait' and type(result.get('rest_seconds')) is int:
        return f"Rest requested for {result['rest_seconds']} s."
    return 'Tool call completed.'


def _recent(activities, session_id, speaker_id):
    recent = []
    previous_failure = None
    for activity in activities[:_QUERY_LIMIT]:
        context = activity.get('context') or {}
        origin = context.get('origin') or ''
        foreground = origin.startswith('conversation')
        if foreground and (not session_id or context.get('session_id') != session_id):
            previous_failure = None
            continue
        if foreground:
            label = 'Conversation'
        elif origin == 'workflow_output':
            label = 'Skill workflow'
        elif origin == 'operator_guided_visual_trial':
            label = 'Supervised test'
        else:
            label = 'Self-assessment'
        plan = activity.get('plan') or {}
        action = plan.get('action') or ''
        focus = context.get('draft_followthrough') or {}
        reason = activity.get('reason') or ''
        failure = None
        if (activity.get('status') == 'failed' and reason.startswith(tuple(_REJECTIONS))
                and all(focus.get(k) for k in ('agenda_id','draft_id','draft_sha256'))):
            failure = (focus['agenda_id'], focus['draft_id'], focus['draft_sha256'], reason, action,
                       context.get('session_id'), (context.get('current_speaker') or {}).get('id'), origin)
        if failure and failure == previous_failure:
            recent[-1]['attempts'] += 1
            recent[-1]['first_at'] = activity.get('updated_at', '')
            continue
        if len(recent) >= _ACTIVITY_LIMIT:
            break
        previous_failure = failure
        title = _ACTION_LABELS.get(action) or _display_text(action.replace('_', ' ').capitalize(), 60)
        if not title:
            if activity['status'] == 'failed' and reason.startswith(tuple(_REJECTIONS)):
                title = 'Proposed draft edit'
            elif activity['status'] == 'running':
                title = 'Choosing an action'
            else:
                title = 'Planning'
        intent = _display_text(plan.get('intent'), 180)
        if action == 'ask_user' and (context.get('current_speaker') or {}).get('id') != speaker_id:
            intent = ''
        recent.append({'id': activity['id'], 'origin': label, 'action': title,
                       'status': activity['status'], 'intent': intent, 'outcome': _result_summary(activity),
                       'updated_at': activity.get('updated_at', ''), 'attempts': 1,
                       'first_at': activity.get('updated_at', '')})
        assessment = context.get('goal_assessment') or {}
        if (isinstance(assessment, dict) and assessment.get('source') == 'model_goal_assessment'
                and assessment.get('choice') in _GOAL_CHOICES):
            recent[-1]['goal_choice'] = _GOAL_CHOICES[assessment['choice']]
            recent[-1]['goal_reason'] = _display_text(assessment.get('reason'), 240)
    return recent


def activity_overview(memory, session_id, speaker_id, scheduler, *, activities=None, agenda=None):
    """Read small existing records under the graph lock; never recover questions or open a new store for this view."""
    snapshot = empty_overview(scheduler)
    if memory._closed:
        raise RuntimeError('Local memory is closed.')
    if memory._graph is None and not memory.path.exists():
        return snapshot
    with memory._operation() as conn:
        if activities is None:
            rows = _rows(conn, f'MATCH (a:Activity) RETURN a.payload AS payload '
                         f'ORDER BY a.updated_epoch DESC,a.id DESC LIMIT {_QUERY_LIMIT}')
            activities = [json.loads(row['payload']) for row in rows]
        if agenda is None:
            rows = _rows(conn, 'MATCH (a:AgendaRevision) RETURN a.text AS text,a.source AS source,'
                         'a.seq AS revision,a.created_at AS created_at ORDER BY a.seq DESC LIMIT 1')
            agenda = rows[0] if rows else {}
        if session_id:
            scope, params = _scope(session_id, speaker_id)
            rows = _rows(conn, f"MATCH (q:PendingQuestion) WHERE ({scope}) AND q.status='waiting' "
                         "RETURN q.payload AS payload ORDER BY q.updated_at DESC,q.id DESC LIMIT 3", params)
            for row in rows:
                q = json.loads(row['payload'])
                question = _display_text(q.get('prompt') or q.get('text'), 400)
                if question:
                    snapshot['questions'].append({'text': question, 'created_at': q.get('created_at', '')})
    goal = _display_text(agenda.get('text'), 2000)
    if goal:
        snapshot['agenda'] = {'text': goal, 'source': agenda.get('source', ''), 'revision': agenda.get('revision', 0),
                              'created_at': agenda.get('created_at', '')}
        snapshot['external'] = external_obligations(goal)
    snapshot['recent'] = _recent(activities, session_id, speaker_id)
    return snapshot
