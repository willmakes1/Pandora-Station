"""Preserve explicit image references and projects created in the foreground turn.

This uses local board metadata and actual tool receipts. It never selects a task from the agenda
nor treats a saved image listing as visual inspection or permission to generate.
"""
import json
import re


def _named(text, identifier):
    return (isinstance(identifier, str) and 1 <= len(identifier) <= 100
            and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', identifier) is not None
            and re.search(r'(?<![A-Za-z0-9_-])' + re.escape(identifier)
                          + r'(?![A-Za-z0-9_-])', text, re.I) is not None)


def explicit_project_images(request, memory=None, *, history=None):
    """Bind only board and image IDs actually named in this user turn."""
    if not isinstance(request, str) or not request:
        return None
    if history is None:
        if memory is None or not (hasattr(memory, '_owned_data_root') or hasattr(memory, 'path')):
            return None
        from .design_prerequisites import history_for
        try:
            history = history_for(memory)
        except (TypeError, ValueError):
            return None
    try:
        # Enumerate names only; do not load every unrelated historical board.
        projects = sorted(path.name for path in history.root.iterdir()
                          if _named(request, path.name))
    except OSError:
        return None
    bindings = []
    for project in projects[:8]:
        try:
            board = history.read(project)
        except (OSError, ValueError, TypeError):
            continue
        images = []
        for row in board.get('images', []):
            if not isinstance(row, dict):
                continue
            identifier = row.get('id')
            source = row.get('source') if isinstance(row.get('source'), dict) else {}
            if not (_named(request, identifier) or _named(request, source.get('id'))):
                continue
            if not isinstance(identifier, str) or re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,99}', identifier) is None:
                continue
            images.append({'image_id': identifier,
                           **({'named_source_id': source['id']} if _named(request, source.get('id')) else {})})
            if len(images) == 4:
                break
        if images:
            bindings.append({'project': project, 'images': images})
        if len(bindings) == 4:
            break
    if not bindings:
        return None
    prompt_only = bool(re.search(r'\b(?:draft|write|save|compose)\s+(?:(?:an?|the)\s+)?'
                                 r'(?:image\s+)?(?:prompt|description)\b', request, re.I)
                       and not re.search(r'\b(?:then|and)\s+(?:please\s+)?(?:render|generate|create|make)\b',
                                         request, re.I))
    return {'source': 'pandora.explicit_project_images', 'projects': bindings,
            'prompt_only': prompt_only, 'pixels_inspected': False, 'correctness_verified': False}


def scoped_actions(actions, binding):
    if binding is None:
        return actions
    excluded = {'generate_image'}
    if not binding.get('prompt_only'):
        excluded.add('image_draft')
    return [action for action in actions if action not in excluded]


def created_project_binding(call, result, existing=None):
    """Bind a project actually created by this foreground turn, never guessed intent."""
    params = call.get('parameters') or {}
    if call.get('action') != 'mini_task' or params.get('operation') != 'design_create':
        return existing
    observed = (result or {}).get('result') or {}
    board = observed.get('result') or {}
    project = params.get('project')
    if ((result or {}).get('status') != 'completed' or observed.get('ok') is not True
            or observed.get('operation') != 'design_create'
            or observed.get('execution_scope') != 'local_project_design_history'
            or not isinstance(project, str) or re.fullmatch('[a-z0-9][a-z0-9_-]{0,79}', project) is None
            or observed.get('project') != project or not isinstance(board, dict)
            or board.get('id') != project or board.get('already_exists') is True
            or not re.fullmatch('[0-9a-f]{32}', str((result or {}).get('activity_id', '')))):
        return existing
    projects = list((existing or {}).get('projects') or [])
    if not any(row.get('project') == project for row in projects):
        projects.append({'project': project, 'images': [],
                         'creation_activity_id': result['activity_id']})
    return {'source': 'pandora.created_project_this_turn', 'projects': projects,
            'prompt_only': False, 'pixels_inspected': False, 'correctness_verified': False}


def routing_note(binding, *, selection=False):
    if binding is None:
        return ''
    heading = ('Project created by an actual tool in this conversation turn (metadata only): '
               if binding.get('source') == 'pandora.created_project_this_turn' else
               'Host-observed image IDs explicitly named in the current user request (metadata only): ')
    if selection:
        return ('\n' + heading + json.dumps(binding, ensure_ascii=False, separators=(',', ':')) +
                '\nPreserve the project and its observed references. Use project image tools for requested '
                'generation. No tool has run from this metadata. A draft does not generate an image and a '
                'queued concept does not complete a build. Respect requests for discussion only.')
    return ('\n' + heading
            + json.dumps(binding, ensure_ascii=False, separators=(',', ':'))
            + '\nPreserve these project/reference relationships if acting on that request. '
              'The generic generate_image tool cannot accept project or reference_id and is unavailable for this turn. '
              'design_list inspects project history; design_review inspects saved image pixels; design_generate '
              'queues a project image with its observed reference_id and accepts your prompt directly. '
              'For a newly created project without images, omit reference_id. Keep the complete original '
              'request: a queued or completed concept image does not complete a requested artifact build. '
              'Choose the needed enabled operation yourself; no image or tool has run from this metadata. '
              'A text prompt draft is not a generated image. Discussion or an explicit do-not-generate request '
              'still does not authorize generation.')
