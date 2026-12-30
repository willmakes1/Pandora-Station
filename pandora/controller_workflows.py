"""Portable controller presets; saved definitions never start work or grant access."""
from copy import deepcopy
import json


TASK_PRESETS = {
    'source_facts': ('Source facts', 'Extract requested facts from host-read sources with exact citations.'),
    'run_diagnostics': ('Run diagnostics', 'Label observed run diagnostics and preserve their supporting evidence.'),
    'compare_records': ('Compare records', 'Compare requested fields in observed records; keep conflicts visible.'),
    'artifact_check': ('Artifact check', 'Check requested artifact evidence; report missing or uncertain observations.'),
}


def task_payload(role='source_facts'):
    """A public example, never a remembered objective, path, receipt or source."""
    title, description = TASK_PRESETS[role]
    sources = [{'id': 'source', 'read': {'operation': 'read', 'path': '__input__'}}]
    if role == 'run_diagnostics':
        sources = [{'id': 'source', 'activity_id': '__input__'}]
    return {'mode': 'run', 'sources': sources, 'tasks': [{
        'id': 'task', 'role': role, 'objective': description,
        'source_ids': ['source'], 'fields': ['finding']}]}


def task_label(parameters):
    """Friendly card text without adding display metadata to stored parameters."""
    try:
        payload = json.loads(parameters.get('payload', '{}'))
        tasks = payload.get('tasks', [])
        if isinstance(tasks, list) and len(tasks) == 1 and isinstance(tasks[0], dict):
            return TASK_PRESETS.get(tasks[0].get('role'), ('Controller task', ''))[0]
        return {'prepare': 'Prepare controller tasks', 'collect': 'Collect controller results',
                'cancel': 'Cancel controller tasks'}.get(payload.get('mode'), 'Controller tasks')
    except (ValueError, TypeError, AttributeError):
        return 'Controller task'


def controller_starters(identifier=''):
    """Offer drafts through the existing starter catalog and ownership lifecycle."""
    definitions = []
    for role in ('source_facts', 'run_diagnostics'):
        ident = 'work_' + role
        if identifier and identifier != ident:
            continue
        title, description = TASK_PRESETS[role]
        payload = task_payload(role)
        definitions.append({'id': ident, 'title': title, 'lifecycle': 'draft',
            'description': description + ' Supply fresh sources and tasks, then review the result.',
            'graph': {'phase': {'id': ident, 'title': title,
                'guidance': 'Supply host-readable source references and the bounded fields to inspect. '
                    'Review exact citations, unknowns and conflicts. Controller labels are evidence summaries; '
                    'use an independent deterministic check before claiming correctness or task completion. '
                    'Save and activate a reviewed draft through the existing workflow controls before running.',
                'completion_criteria': ['Every reported observation retains its source reference.',
                    'Unknowns and conflicts are explicit; completion claims have independent checks.']},
                'start': 'inspect', 'nodes': [
                    {'id': 'inspect', 'kind': 'operation', 'title': title, 'position': [0, 0],
                     'parameters': {'operation': 'controller_task', 'payload': json.dumps(payload)},
                     'bindings': {'payload.sources': {'source': 'inputs', 'pointer': '/sources'},
                                  'payload.tasks': {'source': 'inputs', 'pointer': '/tasks'}}},
                    {'id': 'review', 'kind': 'checkpoint', 'title': 'Review cited result', 'position': [340, 0],
                     'description': 'Inspect the references and limitations before deciding the next step.'}],
                'edges': [{'source': 'inspect', 'target': 'review', 'port': 'next'}]}})
    return deepcopy(definitions)
