"""Local, advisory lookup by desired result. Never run or authorize a match."""

from functools import lru_cache
import re


# Index products separately from inputs. A tool consuming a PNG is not
# necessarily a way to make one. These are planning cues, not argument schemas.
_PRODUCTS = {
    'vm_design_create': ('design project', 'title and goal'),
    'vm_design_generate': ('concept or reference image', 'design project and prompt, then await saved image'),
    'vm_design_generate_component': ('isolated component image', 'declared design component and prompt'),
    'vm_design_generate_views': ('component views', 'reviewed design component image'),
    'vm_design_generate_mesh': ('3D mesh GLB/STL', 'reviewed target image or component views'),
    'vm_import_asset': ('local image asset in /data', 'observed image ID and source'),
    'vm_run_blender': ('Blender scene, render or animation', 'saved bpy script'),
    'vm_blender_preview': ('Blender preview image', 'saved .blend and its file hash'),
    'vm_execute_code': ('scripted Python, CAD or Blender output', 'source code, path and file hash or new'),
    'vm_run_python': ('scripted data or images', 'saved Python script'),
    'vm_geometry_check': ('geometry measurements', 'saved STEP/STL file'),
    'vm_slice_model': ('G-code', 'saved geometry, nozzle and slicer profiles'),
    'vm_project_save': ('project source file', 'path, contents and file hash or new'),
    'vm_project_launch': ('running app or game preview', 'runtime, project revision and any required assets'),
    'vm_project_observe': ('native preview screenshot', 'ready run ID'),
    'vm_project_interact': ('interaction result frame', 'agent-controlled run and input actions'),
    'vm_project_test': ('visual controller test', 'ready agent-controlled run and saved Python controller file hash'),
    'vm_project_replay': ('replayed input trace', 'ready agent-controlled run, comparable start and earlier run/test IDs'),
    'vm_project_logs': ('execution logs', 'run ID'),
    'vm_browser_test': ('local website screenshots', 'saved website path'),
    'vm_review_artifact': ('visual review or comparison', 'saved image, goal and optional earlier image'),
    'vm_verify_project': ('project verification', 'path, kind, required files and evidence IDs'),
    'vm_document_template': ('document template', 'template name and destination'),
    'vm_document_build': ('PDF, DOCX, spreadsheet or slide deck', 'saved document JSON'),
    'vm_document_render': ('document page previews', 'source document and output path'),
    'vm_document_calculate': ('recalculated workbook', 'saved XLSX and output path'),
    'vm_read_web': ('public source text or JSON', 'allowed HTTPS URL'),
    'vm_research_upsert': ('saved research evidence', 'workspace and sourced records'),
    'vm_research_screen': ('screened candidates', 'saved records and numerical criteria'),
    'vm_research_assess': ('candidate assessment', 'research candidate and evidence'),
    'vm_research_rank': ('research candidate ranking', 'assessed candidates and policy'),
    'vm_research_verify': ('verified calculations', 'saved ranking or analysis ID'),
    'vm_research_publish': ('exported research results', 'saved research workspace and results'),
}

# Search terms include formats a script can produce, not promises of a
# built-in generator. Guides remain distinct from executable tool routes.
_TERMS = {
    'vm_design_generate': 'artwork illustration concept art text to image',
    'vm_design_generate_views': 'multiview front side back',
    'vm_design_generate_mesh': 'model',
    'vm_run_blender': 'bpy rig animated pose 3d model frame sprite',
    'vm_run_python': 'python png icon logo sprite sheet atlas csv chart plot pillow transparent mask alpha opencv cv2 harley_cv',
    'vm_execute_code': 'step stl geometry cadquery parametric 3d model',
    'vm_project_save': 'code script python py gdscript html css javascript website webpage',
    'vm_project_launch': 'playable pygame godot software application',
    'vm_project_observe': 'screen capture frame gameplay game',
    'vm_project_test': 'scripted testing interactive control automatic automated feedback app opencv realtime python playtest',
    'vm_project_replay': 'replay repeat test regression',
    'vm_browser_test': 'web browser page',
    'vm_slice_model': 'sliced print',
    'vm_document_build': 'report xlsx pptx workbook presentation',
    'vm_research_rank': 'comparison score shortlist',
    'vm_research_publish': 'report',
    'game.asset_pipeline': 'sprite sheet atlas animation texture',
    'media.raster_assets': 'icon png cutout alpha mask silhouette hitbox collision transparent sprite atlas pixel pillow pygame',
    'design.component_assembly': 'mesh part 3d',
    'code.visual_check': 'screenshot gameplay frame',
    'code.interactive_testing': 'controller visual feedback automation automated app simulation playtest regression test repeatable control',
    'documents.presentation': 'pptx slide deck',
    'documents.spreadsheet': 'xlsx workbook',
    'documents.publication': 'pdf docx',
    'web.portfolio': 'website webpage html',
}

_STOP = frozenset('a an and as at build create for from generate get in into make need of on or saved the to with'.split())
_FORMS = {'meshes': 'mesh', 'ranked': 'rank', 'ranking': 'rank', 'animated': 'animation'}
_GENERIC = frozenset({'file', 'data', '3d', '2d', 'output', 'result'})


def _words(value):
    words = re.findall(r'[^\W_]+', value.casefold().replace('g-code', 'gcode'))
    return frozenset(_FORMS.get(w, w[:-1] if len(w) > 3 and w.endswith('s')
                                and not w.endswith(('ss', 'is')) else w)
                     for w in words if w not in _STOP)


@lru_cache(maxsize=1)
def _catalog():
    from .creative_workflows import WORKFLOWS
    from .operation_routes import OPERATION_ROUTES, PAYLOAD_MODE_ROUTES
    rows = []
    for key, (output, needs) in _PRODUCTS.items():
        if key in OPERATION_ROUTES or key in PAYLOAD_MODE_ROUTES:
            rows.append((dict(kind='tool', id=key, output=output, needs=needs),
                         _words(output), _words(_TERMS.get(key, ''))))
    for entry in WORKFLOWS:
        key = entry['id']
        rows.append((dict(kind='guide', id=key, output=entry['name']),
                     _words(entry['name']), _words(key + ' ' + _TERMS.get(key, ''))))
    return tuple(rows)


def _local(memory):
    """One bounded page per collection. Never cache or emit definitions, code or inputs."""
    for kind, method in (('workflow', 'harness_records'), ('skill', 'list_skills')):
        read = getattr(memory, method, None)
        if not callable(read):
            continue
        rows = read('workflows', limit=32) if kind == 'workflow' else read(limit=32)
        for row in rows:
            if kind == 'workflow' and row.get('lifecycle', 'active') != 'active':
                continue
            if kind == 'skill' and not row.get('enabled'):
                continue
            title = row['title'] if kind == 'workflow' else row['name']
            yield (dict(kind=kind, id=row['id'], revision=row['revision'], output=title[:96]),
                   _words(title), frozenset())


def find_capabilities(query, *, memory=None, limit=4):
    """Rank candidate producers. Permissions and runtime checks stay with dispatch."""
    if not isinstance(query, str) or type(limit) is not int or limit < 1:
        raise ValueError('Use a text output query and a positive integer limit.')
    wanted = _words(query)
    if not wanted:
        return []
    matches = []
    for row, primary, related in (*_catalog(), *_local(memory)):
        direct = wanted & primary
        hits = direct | (wanted & related)
        if hits and (hits - _GENERIC or wanted <= _GENERIC):
            # Coverage first, then exact product words, then specificity.
            rank = (len(hits), len(direct), row['kind'] == 'tool', -len(primary))
            matches.append((rank, row))
    matches.sort(key=lambda item: item[0], reverse=True)
    results = [dict(row) for _, row in matches[:limit]]
    if limit > 1:
        from .cv_guides import cv_catalog
        explicit = bool({'opencv', 'cv2', 'cv'}.intersection(wanted))
        # Keep direct routes ahead of optional examples. Do not expand recipe code.
        remaining = limit - len(results)
        if explicit:
            results = results[:max(1, limit // 2)]
            remaining = limit - len(results)
        if remaining:
            recipes = cv_catalog(query, limit=remaining if explicit else 1)['records']
            for item in recipes:
                if explicit or wanted.intersection(_words(item['name'] + ' ' + item['id'])) - _GENERIC:
                    results.append(dict(kind='guide', id=item['id'], output=item['name']))
    return results
