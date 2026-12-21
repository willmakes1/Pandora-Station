"""Small navigation aids for the existing tool catalog, never a task planner.

Reordering does not remove routes, choose an action, execute code or add permission.
Only the current request and typed tool-call metadata select these fixed headings;
retrieved source, descriptions and tool-result prose never become instructions.
"""
import re

from .operation_routes import OPERATION_ROUTES, PAYLOAD_MODE_ROUTES, route_menu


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
              'execute_code', 'replace_lines', 'replace_lines_and_run', 'run_python', 'run_script', 'project'}),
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
    'code': r'\b(?:code|coding|script|python|repair|debug|test|tests|software|application|app|godot|gdscript|pygame|javascript|typescript|nodejs|cmake)\b|\bc\+\+(?!\w)',
    'web': r'\b(?:website|webpage|browser|research|online)\b',
    'avatar': r'\b(?:avatar|wardrobe|outfit|hair|face|animation|dance)\b',
    'improvement': r'\b(?:self[- ]improvement|regression|experiment|benchmark)\b',
}


def capability_focus(request, receipts=()):
    """Presentation relevance only; no inferred plan or compulsory workflow."""
    selected = [name for name, pattern in _REQUEST_TERMS.items()
                if re.search(pattern, request, flags=re.I)]
    # Building software and playing an existing visual environment expose the
    # same complete catalog, but should not foreground the same family.
    software_build = re.search(r'\b(?:build|create|make|develop|implement|program|code|design)\b[^.!?\n]{0,140}\b(?:game|app|application|software|program)\b', request, re.I)
    if software_build:
        if 'code' in selected:
            selected.remove('code')
        selected.insert(0, 'code')
        if 'interaction' in selected and not re.search(r'\b(?:arc[- ]agi|visual trial|interactive environment|play (?:the |an? )?existing)\b', request, re.I):
            selected.remove('interaction')
    # A short follow-up such as 'continue' can retain the family of an observed
    # operation, without interpreting arbitrary source/log content as a request.
    for receipt in receipts:
        call = receipt.get('call') or {}
        if call.get('action') != 'mini_task':
            continue
        operation = (call.get('parameters') or {}).get('operation')
        for name in operation_families(operation):
            if name not in selected:
                selected.append(name)
    return tuple(selected)


def family_operations(family):
    return _FAMILIES[family][1]


def operation_families(operation):
    return (name for name, (_, operations) in _FAMILIES.items() if operation in operations)


def focused_route_menu(actions, purposes, *, operations=False, focus=(), payload_modes=False):
    """Show relevant families together; preserve every original allowed line."""
    original = route_menu(actions, purposes, operations=operations, payload_modes=payload_modes)
    if not operations or not focus:
        return original
    remaining = dict(line.split(': ', 1) for line in original.splitlines())
    groups = []
    for family in focus:
        title, members = _FAMILIES[family]
        names = sorted(name for name in remaining
                       if OPERATION_ROUTES.get(name, PAYLOAD_MODE_ROUTES.get(name, (None,))[0]) in members)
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
    scene_navigation = ('\nScene refinement: inspect current .blend IDs/hash, use blender_edit for targeted edits '
        'and blender_preview to check. New processes need scene_input + expected_scene_sha256 (or explicit open); '
        'scene_output saves/reopens. Use Python for unsupported construction and material preview for colors. '
        'Images do not prove saved geometry. Exact operation guides remain available.')
    if 'design' not in focus:
        return scene_navigation
    return ('\nVisual references: ' + name('design_list')
            + ' lists concept/render IDs; read_self references searches uploaded documents, not design histories. '
            + name('design_update') + ' sets criteria/view targets. '
            'Render saved builds with harley_blender.render_saved_views; '
            + name('design_add_views') + ' imports the manifest; ' + name('design_review_views')
            + ' compares matched views.'
            + (' Method: read_self workflows id=design.visual_iteration.' if 'read_self' in actions else '')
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
