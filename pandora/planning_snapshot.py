"""Project current host facts into a planner message, never into saved memory.

Only use the already scoped card, workspace and activity records. An agenda
can contain both instructions and old observations, so never rewrite its prose.
"""
from .prompt_layout import has_prompt_reference


def _take(row, *keys):
    return {key: row[key] for key in keys if key in row}


def _snapshot(section, decision):
    facts = {}
    brief = section.get('project_brief') or {}
    if (brief.get('task_id') and brief['task_id'] == decision.get('work_item_id')
            and not brief.get('brief_scope_changed') and type(brief.get('revision')) is int):
        card = _take(brief, 'task_id', 'revision', 'status')
        checks = brief.get('checklist') or {}
        if checks.get('total') and not checks.get('scope_changed'):
            card['checks'] = {k: checks[k] for k in ('total', 'supported', 'observed')
                              if type(checks.get(k)) is int}
        facts['task'] = card
    active = section.get('active_research') or {}
    progress = active.get('progress') or {}
    binding = decision.get('workspace') or {}
    if (active.get('source') == 'host_task_binding' and active.get('task_id')
            and active['task_id'] == binding.get('task_id')
            and type(active.get('revision')) is int
            and active['revision'] == binding.get('revision') == progress.get('workspace_revision')
            and progress.get('source') == 'saved_research_records'):
        workspace = _take(active, 'task_id', 'revision', 'counts')
        workspace.update(_take(progress, 'stage', 'candidate_population', 'unassessed_candidates'))
        screen = progress.get('screening') or {}
        if screen.get('screened'):
            workspace['screen'] = _take(screen, 'current', 'pass', 'fail', 'stale', 'unknown', 'unscreened')
        if progress.get('belief_review'):
            workspace['recheck'] = 'See progress.belief_review'
        facts['workspace'] = workspace
    if facts:
        facts['scope'] = ('These saved facts supersede older progress notes for this work. '
                          'Keep requirements and steering. A read, count or saved check alone proves no conclusion.')
    return facts


def _receipt(row, latest_id, workspace):
    """Page redundant inventories only when the exact original is retrievable."""
    if (not isinstance(row, dict) or row.get('source') != 'host_saved_tool_receipt'
            or row.get('status') != 'execution_completed' or row.get('ok') is not True
            or not row.get('activity_id') or row.get('error') or row.get('failure')):
        return row
    activity = row['activity_id']
    saved = row.get('saved_result')
    if not isinstance(saved, dict) or saved.get('activity_id') != activity:
        return row
    read = saved.get('read') or {}
    if not isinstance(read, dict) or not isinstance(read.get('parameters'), dict):
        return row
    args = read.get('parameters') or {}
    if (saved.get('content_paged') is not True or saved.get('content_included') is not False
            or read.get('action') != 'read_self' or args.get('section') != 'activities'
            or args.get('id') != activity or args.get('pointer') != '/result'
            or saved.get('pointer') != '/result' or not saved.get('sha256')):
        return row
    result = dict(row)
    result['saved_result'] = _take(saved, 'activity_id', 'pointer', 'sha256', 'content_paged',
                                   'content_included', 'read', 'value_type', 'item_count')
    # Only a prior read of this bound workspace can lose a cursor. Never
    # replace an edit, user input, failure or the latest selection this way.
    details = row.get('research') or {}
    if (latest_id and activity != latest_id and workspace and row.get('operation') == 'research'
            and details.get('task_id') == workspace['task_id'] and details.get('mode') in ('read', 'context')
            and type(details.get('workspace_revision')) is int
            and details['workspace_revision'] <= workspace['revision']):
        result['research'] = {k: v for k, v in details.items()
                              if k not in ('counts', 'next_call', 'next_request')}
        request = row.get('saved_request')
        if isinstance(request, dict) and request.get('operation') == 'research' and 'payload' in request:
            result['saved_request'] = {'read': {'action': 'read_self', 'parameters': {
                'section': 'activities', 'id': activity, 'pointer': '/plan/parameters'}}}
    return result


def _project_receipts(data, section, workspace):
    latest = (section.get('inspection_result') or {}).get('activity_id')
    receipts = section.get('workspace_receipts')
    lookup = {}
    if isinstance(receipts, list):
        rows = [_receipt(row, latest, workspace) for row in receipts]
        section['workspace_receipts'] = rows
        lookup = {row['activity_id']: row for row in rows if isinstance(row, dict)
                  and row.get('activity_id') and row.get('source') == 'host_saved_tool_receipt'}
    progress = data.get('results_since_saving_it') or section.get('agenda_progress') or {}
    if (not isinstance(progress, dict) or progress.get('source') != 'host_completed_activity_receipts'
            or not isinstance(progress.get('records'), list)):
        return
    records = []
    for raw in progress['records']:
        row = _receipt(raw, latest, workspace)
        shared = lookup.get(row.get('activity_id')) if isinstance(row, dict) else None
        if (shared and row.get('ok') is True and row.get('status') == 'execution_completed'
                and row.get('action') == 'mini_task' and row == dict(shared, action='mini_task')):
            row = _take(row, 'action', 'activity_id', 'operation', 'status', 'ok', 'correctness_verified')
            row['same_receipt_in'] = 'workspace_receipts by activity_id'
        records.append(row)
    progress['records'] = records


def project_current_work(data):
    """In-place on a *deserialized prompt copy*, before introducing local pointers."""
    if 'current_state' in data:
        return False
    section = data.get('work_evidence') or data.get('context')
    if not isinstance(section, dict):
        return False
    current = data.get('current_work') or section
    decision = current.get('decision_context') if isinstance(current, dict) else None
    if not isinstance(decision, dict) or not decision.get('agenda_id'):
        return False
    agenda = data.get('agenda')
    if isinstance(agenda, dict) and agenda.get('id') != decision['agenda_id']:
        return False
    if not data.get('my_agenda') and not isinstance(agenda, dict):
        return False
    if has_prompt_reference(data):
        return False
    facts = _snapshot(section, decision)
    if not facts:
        return False
    _project_receipts(data, section, facts.get('workspace'))
    active = section.get('active_research') or {}
    if facts.get('workspace') and isinstance(active.get('activity_progress'), dict):
        active['activity_progress'].pop('observed_seconds_without_research_save', None)
    # Put current state after the journal text, including in the arguments
    # turn. No summary replaces the actual observation or the owner's words.
    data['current_state'] = facts
    return True
