"""Host-enforced concept-before-build workflow for registered visual projects.

This is a project workflow, not a new permission or an autonomous design recipe.
Read/research/code authoring remain available; queued work is not a saved concept.
"""
import re
from pathlib import PurePosixPath

from .mini_task_contract import RUN_OPERATIONS

PROTECTED_OPERATIONS = RUN_OPERATIONS | {'blender_edit', 'design_add_render', 'design_add_views', 'verify_project'}


def relevant_projects(history, memory, params=None):
    """Prefer an explicit project/path over the current agenda's association."""
    params = params or {}
    boards = {row['id']: row for row in history.list()}
    if params.get('project') in boards:
        return [params['project']]
    path = PurePosixPath(params.get('path') or '')
    matches = [part for part in path.parts if part in boards]
    if matches:
        return list(dict.fromkeys(matches))
    # An unknown/shared folder is not proof of a different task: a script
    # anywhere can write the active project's outputs. Follow its agenda.
    current = getattr(memory, 'current_agenda', None)
    agenda = current() if callable(current) else {}
    if not isinstance(agenda, dict) or not agenda.get('text'):
        return []
    from .project_verification import _design_bindings
    # An explicitly parked project is unfinished but is not what this agenda is building now.
    bound = [p for p, _ in _design_bindings(memory, agenda.get('id', '')) if p in boards
             and boards[p].get('status') != 'parked']
    if bound:
        return bound
    # Exact existing IDs only: never classify arbitrary prose as a CAD project.
    found = []
    for identifier in boards:
        match = re.search(r'(?<![a-z0-9_-])' + re.escape(identifier) + r'(?![a-z0-9_-])', agenda['text'], re.I)
        if match:
            found.append((match.start(), identifier))
    return [min(found)[1]] if found else []


def history_for(memory):
    from .design_history import DesignHistory
    from .owner_facts import catalog_root
    return DesignHistory(catalog_root(memory) / 'design_history')


def blocked_execution(params, *, memory, controller=None, history=None):
    """Return a recoverable prerequisite receipt before any VM execution."""
    if params['operation'] not in PROTECTED_OPERATIONS:
        return None
    if history is None:
        if memory is None or not (hasattr(memory, '_owned_data_root') or hasattr(memory, 'path')):
            return None
        history = history_for(memory)
    blocked = []
    for project in relevant_projects(history, memory, params):
        state = history.concept_prerequisite(project)
        if not state['required']:
            continue
        if memory is not None and callable(getattr(memory, 'current_agenda', None)):
            from .project_verification import bind_design_project
            bind_design_project(memory, project)
        if not state['satisfied']:
            row = dict(project=project, **state)
            queue = getattr(controller, 'image_queue', None)
            if queue is not None:
                jobs = {item['id']: item['status'] for item in queue.snapshot()['jobs']}
                row['queue_statuses'] = {key: jobs.get(key, 'not_in_current_queue')
                                         for key in state.get('pending_queue_ids', [])}
            blocked.append(row)
    if not blocked:
        return None
    return dict(ok=False, operation=params['operation'], path=params.get('path'),
        execution_scope='local_project_workflow_gate', execution_started=False,
        correctness_verified=False, error_type='ConceptPrerequisite',
        error='A saved generated concept image is required before building or verifying this visual project.',
        concept_prerequisite={'source':'pandora.design_prerequisites', 'projects':blocked},
        recovery='Read the project with design_list. Choose a supplied reference when present, then call '
                 'design_generate with your own concept prompt and reference_id. A queued request is not a saved image; '
                 'let the image worker finish before resuming CAD. Inspect failures and retry generation when needed. '
                 'Text notes, external photographs and CAD renders do not satisfy this prerequisite. '
                 'Name the project folder in the path (/data/<project>/...) to check only that project; a listed '
                 'project that is not part of the current goal can be parked with design_update status=parked.')


def prerequisite_outcome(call, observed):
    """Keep the actual host gate visible in selector and idle tool evidence."""
    params = call.get('parameters') or {}
    value = observed.get('concept_prerequisite')
    if (observed.get('ok') is not False or observed.get('execution_started') is not False
            or observed.get('execution_scope') != 'local_project_workflow_gate'
            or observed.get('error_type') != 'ConceptPrerequisite'
            or observed.get('operation') != params.get('operation')
            or observed.get('path') != params.get('path') or not isinstance(value, dict)
            or value.get('source') != 'pandora.design_prerequisites'):
        return None
    projects = []
    for row in value.get('projects', [])[:4]:
        if not isinstance(row, dict) or re.fullmatch('[a-z0-9][a-z0-9_-]{0,79}', str(row.get('project', ''))) is None:
            continue
        if row.get('required') is not True or row.get('satisfied') is not False:
            continue
        projects.append({key: row[key] for key in ('project','required','satisfied','status','reference_ids',
            'used_reference_ids','blockers','pending_queue_ids','queue_statuses') if key in row})
    if not projects:
        return None
    return dict(status='prerequisite_required', scope='local_project_workflow_gate',
        operation=observed['operation'], execution_started=False, correctness_verified=False,
        request_id=observed.get('request_id'), concept_prerequisite=projects,
        diagnostic=observed['error'], recovery=observed['recovery'])


def guard_completion(memory):
    history = history_for(memory)
    for project in relevant_projects(history, memory):
        state = history.concept_prerequisite(project)
        if state['required'] and not state['satisfied']:
            raise ValueError('Visual project ' + project + ' still needs its saved generated concept image. '
                             'Use design_generate with a supplied reference when present; a text concept, '
                             'queued image or Blender render cannot replace that step. If this project is not '
                             'part of the current goal, park it with design_update status=parked.')
