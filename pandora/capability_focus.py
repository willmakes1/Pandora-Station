"""Small navigation aids for the existing tool catalog, never a task planner.

Reordering does not remove routes, choose an action, execute code or add permission.
Only the current request and typed tool-call metadata select these fixed headings;
retrieved source, descriptions and tool-result prose never become instructions.
"""
import re

from .operation_routes import OPERATION_ROUTES, route_menu


_FAMILIES = {
    'research': ('Structured evidence, comparison and reports', {'research', 'market_research', 'harness'}),
    'execution': ('Action sequences and checkpoints', {'action_sequence'}),
    'interaction': ('Offline visual interaction', {'visual_interact'}),
    'design': ('Project references and visual comparison',
               {name for name in OPERATION_ROUTES.values() if name.startswith('design_')}),
    'geometry': ('Blender/CAD and saved-file verification',
                 {'blender_help', 'blender_api', 'cad_help', 'cad_api', 'run_blender',
                  'blender_inspect', 'blender_edit', 'blender_preview', 'geometry_check', 'verify_project', 'review_artifact', 'inspect_artifact', 'list_artifacts'}),
    'code': ('Sandbox source and execution',
             {'list', 'read', 'read_lines', 'write', 'append', 'edit', 'delete',
              'execute_code', 'replace_lines', 'replace_lines_and_run', 'run_python', 'run_script'}),
    'web': ('Web research, visible browser and local website checks', {'web_search', 'read_web', 'browser_test', 'audit_project', 'browser_open', 'browser_observe', 'browser_action', 'browser_close', 'browser_login'}),
    'avatar': ('Avatar and wardrobe',
               {name for name in OPERATION_ROUTES.values() if name.startswith(('avatar_', 'wardrobe_'))}),
    'improvement': ('Measured self-improvement',
                    {name for name in OPERATION_ROUTES.values() if name.startswith('improvement_')}),
}
_REQUEST_TERMS = {
    'research': r'\b(?:research|candidates?|rank(?:ing)?|markets?|screening|forecasts?|data (?:comparison|collection))\b',
    'execution': r'\b(?:action sequences?|execution checkpoints?|batch operations?|sequence of (?:actions|operations)|action_sequence)\b',
    'interaction': r'\b(?:play|game|games|arc[- ]agi|visual trial|interactive environment)\b',
    'design': r'\b(?:concept|multi[- ]?view|render|renders|silhouette|visual|design histor(?:y|ies)|reference images?|image references?)\b',
    'geometry': r'\b(?:blender|cad|mesh|geometry|stl|3d|printable|render|renders)\b|\.step\b|\bstep (?:file|model|export)\b',
    'code': r'\b(?:code|coding|script|python|repair|debug|test|tests)\b',
    'web': r'\b(?:website|webpage|browser|research|online)\b',
    'avatar': r'\b(?:avatar|wardrobe|outfit|hair|face|animation|dance)\b',
    'improvement': r'\b(?:self[- ]improvement|regression|experiment|benchmark)\b',
}


def capability_focus(request, receipts=()):
    """Presentation relevance only; no inferred plan or compulsory workflow."""
    selected = [name for name, pattern in _REQUEST_TERMS.items()
                if re.search(pattern, request, flags=re.I)]
    # A short follow-up such as 'continue' can retain the family of an observed
    # operation, without interpreting arbitrary source/log content as a request.
    for receipt in receipts:
        call = receipt.get('call') or {}
        if call.get('action') != 'mini_task':
            continue
        operation = (call.get('parameters') or {}).get('operation')
        for name, (_, operations) in _FAMILIES.items():
            if operation in operations and name not in selected:
                selected.append(name)
    return tuple(selected)


def focused_route_menu(actions, purposes, *, operations=False, focus=()):
    """Show relevant families together; preserve every original allowed line."""
    original = route_menu(actions, purposes, operations=operations)
    if not operations or not focus:
        return original
    remaining = dict(line.split(': ', 1) for line in original.splitlines())
    groups = []
    for family in focus:
        title, members = _FAMILIES[family]
        names = sorted(name for name in remaining if OPERATION_ROUTES.get(name) in members)
        if names:
            groups.append(title + ':\n' + '\n'.join(name + ': ' + remaining.pop(name) for name in names))
    if not groups:
        return original
    if remaining:
        groups.append('Other available choices:\n' + '\n'.join(name + ': ' + purpose
                                                               for name, purpose in remaining.items()))
    return '\n'.join(groups)


def visual_navigation(actions, focus, *, operation_choices=False):
    """Expose the existing workflow's entry points before route selection."""
    if 'mini_task' not in actions or not {'design', 'geometry'}.intersection(focus):
        return ''
    name = lambda operation: ('vm_' if operation_choices else 'mini_task operation=') + operation
    from .design_route_evidence import SCENE_REFINEMENT_GUIDANCE
    scene_navigation = '\nSaved-scene refinement choices: ' + SCENE_REFINEMENT_GUIDANCE
    if 'design' not in focus:
        return scene_navigation
    return ('\nVisual project navigation (use only when relevant): ' + name('design_list')
            + ' discovers project histories and saved concept/render IDs; read_self references searches uploaded documents, not design histories. '
            + name('design_update') + ' records explicit criteria and per-view comparison targets. '
            'Render the actual saved Blender build with harley_blender.render_saved_views; '
            + name('design_add_views') + ' imports its manifest, and ' + name('design_review_views')
            + ' compares matched views. Missing references remain missing; review does not prove printable geometry. '
            'These are available capabilities, not mandatory steps or evidence of completion.'
            + (' Full method: read_self workflows id=design.visual_iteration.' if 'read_self' in actions else '')
            + scene_navigation)


def research_navigation(actions, focus, *, operation_choices=False):
    """Make existing storage/structured paths visible only for relevant requests."""
    if 'mini_task' not in actions or 'research' not in focus:
        return ''
    name = lambda operation: ('vm_' if operation_choices else 'mini_task operation=') + operation
    return ('\nResearch navigation (optional): ' + name('research')
            + ' stores sourced records once and retrieves compact context by observed IDs. '
            + name('market_research')
            + ' can capture public Polymarket US pages into that workspace with candidate skeletons. '
            'Prefer an available structured adapter for collections; otherwise read_web can project whole JSON records. '
            'Do not read a large JSON listing through character fragments or retype it as prose when structured reads fit. '
            'Retain source dates/hashes, assess unknowns explicitly, and verify saved deliverables. '
            'These tools never choose a ranking, grant web access or establish completion.'
            + (' Method: read_self workflows id=research.phases.' if 'read_self' in actions else ''))


_WORDS = re.compile(r'[a-z][a-z0-9_.-]{2,}', re.I)
_STOP_WORDS = frozenset('the and for with this that from your have saved current requested project work use read'.split())


def routing_skill_records(records, request, receipts=()):
    """Keep enabled skills and explicitly referenced disabled records discoverable.

    The full catalog still grounds arguments. Unrelated disabled records are not
    executable options and need not advertise stale descriptions on every turn.
    Broad skill-inventory requests retain disabled records too.
    """
    words = set(_WORDS.findall(request.lower())) - _STOP_WORDS
    inspected = {(row.get('call') or {}).get('parameters', {}).get('id') for row in receipts
                 if (row.get('call') or {}).get('action') in {'read_skill', 'run_skill', 'test_skill', 'read_self'}}
    inventory = bool(re.search(r'\b(?:skills|skill (?:catalog|inventory|list))\b', request, re.I))
    def named(row):
        return any(re.search(r'(?<![\w.-])' + re.escape(row[key]) + r'(?![\w-]|\.[\w-])', request, re.I)
                   for key in ('id', 'name') if row[key])
    kept = [row for row in records if row['enabled'] or inventory or row['id'] in inspected or named(row)]
    def relevance(row):
        tokens = set(_WORDS.findall(' '.join(str(row.get(key, '')) for key in ('id', 'name', 'description')).lower()))
        return (named(row), row['id'] in inspected, row['enabled'], len(words & tokens))
    return sorted(kept, key=relevance, reverse=True)
