"""Decision support over an active work item's saved, host-observed effects.

No retrieval from another card, no execution or journal writes. A preview is
evidence about a previous run, never confirmation of a proposed operation.
"""
from __future__ import annotations

import hashlib
import json

from .problem_solving import DecisionLoop
from .inspection_continuity import same_objective
from .project_experience import project_events, proposed_operation
from .work_eligibility import assert_activity_eligible, eligibility_context
from .workspace_run_history import _host_receipt


class TurnExperience:
    """Bridge tool receipts before a request has a durable project card.

    Discard on steering. Store opaque identities only. Never parse a user's
    text or model-written transcript to manufacture a host observation.
    """
    def __init__(self):
        self.loop = DecisionLoop()

    def observe(self, call, response):
        if (not isinstance(response, dict) or response.get('status') not in ('completed', 'failed')
                or not isinstance(call, dict) or response.get('action') != call.get('action')):
            self.loop = DecisionLoop()
            return
        events = project_events([{'id': response.get('activity_id'), 'status': response['status'],
                                  'plan': call, 'result': response.get('result')}])
        if events:
            self.loop.observe(events[0])
        elif (not isinstance(response.get('result'), dict)
              or response['result'].get('execution_scope') != 'sequence_preview'):
            self.loop = DecisionLoop()

    def packet(self):
        packet = self.loop.review().packet()
        packet.pop('period', None)
        return packet


def _bound(row, task, agenda_id):
    if not isinstance(row, dict):
        return False
    card = row.get('harness_work_item_id')
    context = row.get('context')
    anchor = row.get('harness_agenda_id') or (isinstance(context, dict) and context.get('working_agenda_id'))
    if card:
        return card == task and (not agenda_id or _same_context(row, agenda_id, ''))
    return bool(agenda_id and anchor == agenda_id)


def bound_history(brief, history, eligibility, agenda_id=''):
    """One evidence boundary for checkpoint, inspection and continuation projections."""
    task = brief.get('task_id')
    if (not task or brief.get('status') != 'in_progress' or brief.get('brief_scope_changed')
            or (brief.get('checklist') or {}).get('scope_changed')):
        return []
    bound = []
    for row in history:
        if (not _bound(row, task, agenda_id)
                or (brief.get('project_id') and row.get('project_id')
                    and brief['project_id'] != row['project_id'])):
            continue
        if not same_objective(row.get('context') or {}, task, brief.get('revision')):
            break
        try:
            assert_activity_eligible(row, eligibility, source_refs=(task,))
        except (ValueError, TypeError, AttributeError):
            break  # A hold or reset is a boundary, not a hole to search past.
        bound.append(row)
    return bound


def _observations(brief, history, eligibility, agenda_id='', *, unwrap_checkpoints=False,
                  review_failures=False, bound=None):
    if bound is None:
        bound = bound_history(brief, history, eligibility, agenda_id)
    if unwrap_checkpoints:
        bound = [row for i, row in enumerate(bound)
                 if i + 1 == len(bound) or not _checkpoint_wrapper(row, bound[i + 1], review_failures)]
    loop = DecisionLoop(project_events(bound))
    last = next((row for row in bound if row.get('id') == loop.latest.ref), {}) if loop.latest else {}
    return loop, last


def project_review(brief, history, eligibility, *, agenda_id='', bound=None):
    """Use the very same activity page that supplied the saved work checkpoint."""
    history = list(history)
    loop, last = _observations(brief, history, eligibility, agenda_id, unwrap_checkpoints=True,
                               review_failures=True, bound=bound)
    review = loop.review()
    current = bool(last and history and isinstance(history[0], dict) and last.get('id') == history[0].get('id'))
    snapshots = {}
    if current and loop.latest.inspection and loop.latest.inspection[2] in (
            'vm_read', 'vm_read_lines', 'vm_project_inspect', 'vm_project_logs', 'vm_project_status'):
        # Reuse the page already loaded by the host. Never fetch a second
        # history page, a live process log or the file just to detect a loop.
        from .inspection_history import inspection_history
        snapshots = inspection_history(history, brief['task_id'], eligibility=eligibility,
                                       agenda_id=agenda_id or None, task_revision=brief.get('revision'),
                                       project_id=brief.get('project_id'))
        for item in snapshots.get('unchanged_reads', ()):
            # The immediate result already carries its own content. Longer
            # history normally needs only a pointer, even on a busy project.
            if item['activity_id'] == last['id'] or not review.flags:
                item.pop('untrusted_text', None)
    if not review.flags and not snapshots:
        return {}
    result = dict(review.packet(), **snapshots, effort=review.effort(), task_id=brief['task_id'],
                  revision=brief.get('revision'), observed_at=last.get('created_at', ''))
    repeated = loop.repeated_inspections()
    # A source page may have been reached through different tools. Reuse
    # the existing range/digest match without conflating their operations.
    same_page = any(item['activity_id'] == last.get('id') and item.get(count, 0) >= 3
                    for key, count in (('unchanged_reads', 'reads'), ('covered_files', 'latest_page_reads'))
                    for item in snapshots.get(key, ()))
    if current and (repeated or same_page):
        readers = list(dict.fromkeys(event.inspection[2] for event in repeated if not event.live_poll))
        if same_page and not readers:
            readers = [loop.latest.inspection[2]]
        if readers:
            result['rechecked'] = readers
        if (brief.get('checklist') or {}).get('unresolved'):
            result['meaning'] = ('Repeated evidence. Compare checklist.unresolved with saved results. '
                                 'Record supported findings or identify the remaining gap. Refresh for a specific change.')
        else:
            result['meaning'] = ('Same evidence again. Reassess what is still unknown. Use an existing answer, '
                                 'try a different check or name the blocker. Refresh for a specific change.')
        if any(event.live_poll for event in repeated):
            result['meaning'] += ' Identical polls alone cannot establish that a live job is stalled.'
        if not snapshots.get('covered_files') and not any(
                'untrusted_text' in item for item in snapshots.get('unchanged_reads', ())):
            result.pop('guidance', None)
    _, receipt = _host_receipt(last) or ({}, {})
    if receipt:
        result['operation'] = receipt['operation']
        if receipt['operation'] in ('research', 'market_research'):
            from .decision_context import _request
            workspace = _request(last)[1].get('task_id')
            if isinstance(workspace, str) and workspace:
                result['workspace'] = workspace
    return result


def needs_review(context):
    review = (context.get('project_brief') or {}).get('decision_review') or {}
    return bool(review.get('signals') and review.get('effort') == 'review')


def _preview_source(memory, activity_id):
    if not activity_id or not all(callable(getattr(memory, key, None)) for key in
            ('get_activity', 'current_agenda', 'work_brief', 'list_activities')):
        return None
    parent = memory.get_activity(activity_id)
    agenda = memory.current_agenda() or {}
    if not parent or not agenda.get('id') or not agenda.get('text'):
        return None
    brief = memory.work_brief(agenda_id=agenda['id']) or {}
    if not brief.get('task_id') or not _bound(parent, brief['task_id'], agenda['id']):
        return None
    return parent, agenda['id'], brief


def _same_context(row, agenda_id, project):
    """A matching card cannot override a conflicting agenda or project anchor."""
    if not isinstance(row, dict):
        return False
    context = row.get('context')
    context = context if isinstance(context, dict) else {}
    return (all(not anchor or anchor == agenda_id for anchor in
                (row.get('harness_agenda_id'), context.get('working_agenda_id')))
            and (not project or not row.get('project_id') or row['project_id'] == project))


def _checkpoint_wrapper(row, child, review_failures=False):
    """Only a freshly executed, matching failed child may stand in for its wrapper in review."""
    _, receipt = _host_receipt(row) or ({}, {})
    if receipt.get('operation') != 'action_sequence':
        return False
    batch = receipt.get('result')
    if not isinstance(batch, dict):
        return False
    endpoint = batch.get('checkpoint_result')
    _, observed = _host_receipt(child) or ({}, {})
    context = child.get('context')
    if (not isinstance(endpoint, dict) or not observed or endpoint.get('receipt') != observed
            or not isinstance(context, dict) or context.get('origin') != 'action_sequence_step'):
        return False
    if review_failures and batch.get('status') == 'failed':
        return (receipt.get('ok') is False and observed.get('ok') is False
                and type(batch.get('executed_this_call')) is int and batch['executed_this_call'] > 0
                and not batch.get('deduplicated') and not batch.get('continuation_blocked')
                and endpoint.get('operation') == observed['operation']
                and endpoint.get('status') == child.get('status') == 'failed')
    return (receipt.get('ok') is True and batch.get('status') in ('checkpoint', 'completed')
            and endpoint.get('status') == row.get('status') == child.get('status') == 'completed'
            and observed.get('ok') is True)


def _preview_history(memory, activity_id, *, source=None):
    source = source or _preview_source(memory, activity_id)
    if not source:
        return DecisionLoop(), ''
    parent, agenda_id, brief = source
    project = brief.get('project_id') or parent.get('project_id')
    if not _same_context(parent, agenda_id, project):
        return DecisionLoop(), ''
    eligibility = eligibility_context(memory, limit=None)
    assert_activity_eligible(parent, eligibility, source_refs=(brief['task_id'],))
    history = (row for row in memory.list_activities(limit=64) if _same_context(row, agenda_id, project))
    loop, last = _observations(brief, history, eligibility, agenda_id, unwrap_checkpoints=True)
    receipt = _host_receipt(last)
    return loop, receipt[1]['session_id'] if receipt else ''


def _project_prefix(steps, loop, session, start, boundary, binding):
    """Project exact inputs only. All reported step numbers are one-based and absolute."""
    end = min(boundary, binding - 1 if binding else len(steps))
    projection = loop.project(proposed_operation(steps[i], session) if session else ''
                              for i in range(start, end))
    value = projection.public()
    if projection.first_unconfirmed is not None:
        value['first_unconfirmed_step'] += start
    elif end < len(steps):
        value.update(stop='pending_binding' if end < boundary else 'checkpoint', first_unconfirmed_step=end + 1)
    return value


def sequence_preflight(plan, *, memory, activity_id, start, boundary, continuing):
    """Optional past observations only. Never grant authority or consume a step."""
    if memory is None or (continuing and not plan.get('preflight_scope')):
        return '', None
    try:
        source = _preview_source(memory, activity_id)
        if not source:
            return '', None
        parent, agenda_id, brief = source
        project = brief.get('project_id') or parent.get('project_id')
        if (brief.get('status') != 'in_progress' or brief.get('brief_scope_changed')
                or (brief.get('checklist') or {}).get('scope_changed')
                or not _same_context(parent, agenda_id, project)):
            return '', None
        # Only an opaque identity is saved with the journal. Legacy plans with
        # no such binding still run under normal dispatch controls.
        scope = hashlib.sha256(json.dumps([agenda_id, brief['task_id'], project]).encode()).hexdigest()
        if continuing and plan['preflight_scope'] != scope:
            return '', None
        loop, session = _preview_history(memory, activity_id, source=source)
        if not session or not loop.latest:
            return scope, None
        steps = plan['steps']
        binding = next((i+1 for i in range(start, boundary) if steps[i].get('bindings')), None)
        value = _project_prefix(steps, loop, session, start, boundary, binding)
        report = {key: value[key] for key in ('matched_prefix', 'stop', 'first_unconfirmed_step') if key in value}
        return scope, dict(report, first_step=start + 1, historical_only=True)
    except Exception:
        # This read-only, optional history path must not change a real
        # dispatch, its permissions, or crash recovery on a memory outage.
        return '', None


def preview_steps(request, *, memory=None, activity_id=None):
    """Check only a normalized proposal. Never invent a binding or cross a checkpoint."""
    if request.get('mode') != 'preview':
        raise ValueError('An explicit preview request is required.')
    steps = request['steps']
    checkpoints = request.get('checkpoints') or []
    boundary = min(checkpoints, default=len(steps))
    loop, session = _preview_history(memory, activity_id)
    binding = next((i for i, step in enumerate(steps, 1) if step.get('bindings')), None)
    value = _project_prefix(steps, loop, session, 0, boundary, binding)
    return {'status': 'preview', 'execution_started': False, 'completed_steps': 0,
            'total_steps': len(steps), 'remaining_steps': len(steps), 'checkpoints': checkpoints,
            'first_binding_step': binding, 'projection': value,
            'basis': 'Earlier observations only. No steps ran. Live inputs, permissions and results remain unverified.'}
