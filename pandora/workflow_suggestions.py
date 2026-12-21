"""Read-only bridge from checked runs to editable, parameterized workflows."""

from .workflow_learning import suggestion


def recent_draft(memory, task_id, *, rows=None, automatic=False):
    if not task_id:
        return None
    if rows is None:
        rows = memory.list_activities(status='completed', limit=64)
    candidates = [row for row in rows if row.get('harness_work_item_id') == task_id
                  and ((row.get('plan') or {}).get('parameters') or {}).get('operation') == 'action_sequence']
    if len(candidates) < 2:
        return None
    if automatic:
        from .work_eligibility import assert_activity_eligible, eligibility_context
        eligibility = eligibility_context(memory, limit=None)
        allowed = []
        for row in candidates:
            try:
                assert_activity_eligible(row, eligibility, source_refs=[row['id']])
            except ValueError:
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
            'state': 'suggestion_only', 'read_self': {'section': 'workflows',
            'id': draft['definition']['id']}}
