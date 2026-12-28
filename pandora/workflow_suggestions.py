"""Read-only bridge from checked runs to editable, parameterized workflows."""

from .workflow_learning import _CHECKS, suggestion
from .workspace_run_history import _host_receipt


def recent_draft(memory, task_id, *, rows=None, automatic=False):
    if not task_id:
        return None
    if rows is None:
        rows = memory.list_activities(limit=64)
    # Retain gaps: two operations separated by unrelated work are not a pair.
    candidates = []
    sequences = checks = 0
    for row in rows:
        host = _host_receipt(row) if row.get('harness_work_item_id') == task_id else None
        op = host[0]['operation'] if host else ''
        sequences += op == 'action_sequence'
        checks += op in _CHECKS or op == 'research'
        candidates.append(row if op in _CHECKS or op in ('read', 'read_lines', 'inspect_artifact',
                                                        'research', 'action_sequence') else {})
    if sequences < 2 and checks < 2:
        return None
    if automatic:
        from .work_eligibility import assert_activity_eligible, eligibility_context
        eligibility = eligibility_context(memory, limit=None)
        allowed = []
        for row in candidates:
            if not row:
                allowed.append({})
                continue
            try:
                assert_activity_eligible(row, eligibility, source_refs=[row['id']])
            except ValueError:
                allowed.append({})
                continue
            allowed.append(row)
        candidates = allowed
    return suggestion(candidates)


def active_draft(memory, *, settings, policy, rows=None, task_id=None):
    if (not getattr(policy, 'allow_learning', False)
            or not settings.get('memory_context_enabled', True)
            or not settings.get('agent_reusable_lessons_enabled', True)):
        return None
    if task_id is None:
        agenda = memory.current_agenda()
        if not agenda.get('id') or not agenda.get('text'):
            return None
        brief = memory.work_brief(agenda_id=agenda['id'])
        task_id = brief.get('task_id')
    draft = recent_draft(memory, task_id, rows=rows, automatic=True)
    if draft and not memory.harness_records('workflows', ident=draft['definition']['id']):
        return draft
    return None


def draft_reference(draft):
    return {'name': draft['definition']['title'], 'checked_runs': draft['repeats'],
            **({'distinct_inputs': draft['distinct_inputs']} if draft.get('distinct_inputs') else {}),
            'state': 'suggestion_only', 'read_self': {'section': 'workflows',
            'id': draft['definition']['id']}}
