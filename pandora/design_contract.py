"""Small finite contracts for optional project visual development."""
import re
from pathlib import PurePosixPath


VIEW_PATTERN = r'^[a-z][a-z0-9_-]{0,31}$'
COMPONENT_PATTERN = r'^[a-z][a-z0-9_]{0,39}$'
IMAGE_PROMPT_GUIDANCE = (
    'Keep image-content descriptions minimal: subject plus essential shape, material/color and framing. '
    'Preserve defining details, but drop redundant adjectives, persona, workflow and IDs. '
    'Describe visible content affirmatively. Use negative_prompt only for relevant unwanted elements; '
    'omit exhaustive object/material/quality lists and never exclude wanted features. '
    'Check the prompt against the reference and goal, then finish once intent is clear. '
    'Repeated failure calls for reconsidering the reference or generation approach, not a longer exclusion list.'
)
REFERENCE_GUIDANCE = (
    'For concept/refinement, omitted reference_id or "none" means text-only. '
    'To use an image, supply its ID. If image-to-image preserves unwanted context, describe the desired '
    'subject from the original and try text-only; review the result against the original design. '
    'Keep presentation and isolated modeling references separate. Once a reviewed isolated master exists, '
    'use it for modeling refinements/views. DreamShaper accepts one generation reference; both images '
    'can remain in project history and be compared by design_review.'
)


def clean_view(value):
    """A caller-supplied label, never an inferred camera angle."""
    if not isinstance(value, str):
        raise ValueError('A view needs a lowercase label such as front, back, top or detail.')
    value = value.strip().lower()
    if re.fullmatch(VIEW_PATTERN, value) is None:
        raise ValueError('Use a view label of 1–32 lowercase letters, digits, underscores or hyphens, starting with a letter.')
    return value


def clean_views(values):
    if not isinstance(values, list) or len(values) > 12:
        raise ValueError('Use at most 12 distinct view labels; an empty list clears the requirement.')
    views = [clean_view(value) for value in values]
    if len(set(views)) != len(views):
        raise ValueError('View labels must be distinct.')
    return views


def clean_source_geometry(values):
    """Explicit supplied geometry roles; no filename/text inference of requirements."""
    if not isinstance(values, list) or not 1 <= len(values) <= 32:
        raise ValueError('Bind 1–32 supplied geometry records; omission preserves existing requirements.')
    rows, seen = [], set()
    for row in values:
        if not isinstance(row, dict) or set(row) != {'path', 'sha256', 'role', 'requirement'}:
            raise ValueError('Each source geometry record needs path, sha256, role and requirement.')
        path = row['path']
        if isinstance(path, str) and path.startswith('/data/'):
            path = path[6:]
        if (not isinstance(path, str) or not 1 <= len(path) <= 4096 or '\\' in path or ':' in path
                or any(ord(c) < 32 for c in path) or PurePosixPath(path).is_absolute()
                or any(p in {'', '.', '..'} for p in path.split('/'))):
            raise ValueError('Source geometry needs a relative /data path without traversal.')
        if path in seen:
            raise ValueError('Source geometry paths must be distinct.')
        if not isinstance(row['sha256'], str) or re.fullmatch('[0-9a-f]{64}', row['sha256']) is None:
            raise ValueError('Source geometry needs its actual lowercase SHA256.')
        if row['role'] not in {'required_cell', 'reference_geometry'}:
            raise ValueError('Source geometry role must be required_cell or reference_geometry.')
        if not isinstance(row['requirement'], str) or not 1 <= len(row['requirement'].strip()) <= 1000:
            raise ValueError('Describe the supplied geometry requirement in 1–1000 characters.')
        rows.append(dict(row, path=path, requirement=row['requirement'].strip()))
        seen.add(path)
    return rows


DESIGN_OPERATIONS = {
    'design_search_references': 'search public image candidates with source-page URLs; metadata only, import and review pixels before using',
    'design_import_reference': 'fetch one public HTTPS raster into project history with provenance; not a modeling target or proof of suitability/reuse rights; inspect with design_review',
    'design_list': 'discover existing project design histories by omitting project; pass an observed project ID to read its ordered image IDs; no pixels or inference',
    'design_create': 'start a major-design image history; for a physical object choose subject_type=product and name subject, while scenes/characters use their own types; choose a new lowercase project slug or reuse an existing suitable project',
    'design_add_image': 'snapshot an existing generated concept into a project history, preserving provenance',
    'design_add_render': 'snapshot a hash-checked actual /data PNG/JPEG/WebP render into project history; render CAD SVG/mesh output to raster first; never claim geometry verified',
    'design_add_views': 'import a hash-checked saved multi-view render manifest and its actual raster images, preserving camera labels and artifact provenance; does not render or verify geometry',
    'design_update': 'save criteria, bind actual supplied source_geometry with verified hashes, select a comparison target, annotate/reorder iterations or revise goal/status; supplied geometry requirements outrank generated concepts',
    'design_remove': 'remove one project image and its owned snapshot; original generated/VM source is not deleted',
    'design_generate': 'queue a concept/refinement; omitted reference_id or "none" means text-only; explicit image ID uses that reference; named modeling views use the reviewed target_image_id master',
    'design_generate_component': 'queue an isolated image of ONE declared component (part) of the design, such as a shirt, '
        'trousers, heel or bow, for its own Hunyuan3D mesh; declare components first with design_update components',
    'design_edit_image': 'edit a saved project concept or imported reference with the FLUX.2 klein image-editing model by a plain '
        'instruction, e.g. remove a person, background clutter or an extra object, or change a colour; the edited copy is '
        'saved as a new project image to review (the original is kept)',
    'design_generate_views': 'queue front, left, back and right images of ONE declared part from its reviewed image for '
        'the multi-view mesh model: clothing goes on a flat green form that is turned and then removed (FLUX.2 klein), so '
        'each view shows the garment filled out as worn; the images follow automatically, then design_generate_mesh meshes them',
    'design_review': 'compare a saved iteration with an optional reference using local vision; subjective critique, not CAD verification',
    'design_review_views': 'review saved views of the current build against their selected per-view targets; optional views selects a subset; subjective critique, not CAD verification',
    'design_export': 'copy a saved project image into sandbox /data for Blender references or local website assets',
    'design_generate_mesh': 'turn the reviewed target (default), a declared component (its finished views from '
        'design_generate_views, else its reviewed image), a batch of parts or another saved image into local Hunyuan3D '
        'untextured meshes (GLB, Z-up STL) in /data; a generated mesh is not verified geometry',
}


def design_schema(operation):
    s = lambda n: {'type':'string','minLength':1,'maxLength':n}
    identifier = dict(s(80), pattern='^[a-z0-9][a-z0-9_-]{0,79}$')
    view = dict(s(32), pattern=VIEW_PATTERN)
    fields = {'operation':{'enum':[operation]}, 'project':identifier, 'title':s(120), 'goal':s(4000),
        'image_id':s(80), 'generated_id':dict(s(32),pattern='^[0-9]{8}T[0-9]{6}-[a-f0-9]{10}$'),
        'path':s(4096), 'expected_sha256':dict(s(64),pattern='^[0-9a-f]{64}$'),
        'label':s(120), 'notes':{'type':'string','maxLength':4000}, 'parent_id':s(80),
        'active':{'type':'boolean'}, 'position':{'type':'integer','minimum':0},
        'status':{'enum':['developing','parked','self_assessed_complete']},
        'prompt':{'type':'string','minLength':1,'description':IMAGE_PROMPT_GUIDANCE},
        'negative_prompt':{'type':'string','description':'Only specific unwanted visual elements; omit if unnecessary. Avoid exhaustive generic lists or excluding desired materials/features. Merged with scoped framing exclusions.'},
        'reference_id':dict(s(80), description=REFERENCE_GUIDANCE), 'offset':{'type':'integer','minimum':0},
        'limit':{'type':'integer','minimum':1,'maximum':100},
        'criteria':{'type':'array','minItems':1,'maxItems':12,'items':{'anyOf':[s(300),{
            'type':'object','properties':{'requirement':s(300),'evidence':{'enum':['visual','geometry']}},
            'required':['requirement','evidence'],'additionalProperties':False}]}},
        'source_geometry':{'type':'array','minItems':1,'maxItems':32,
            'description':'Add supplied /data CAD sources after observing their hashes. required_cell preserves actual cell geometry; reference_geometry is a construction reference. Additive: existing requirements cannot be silently removed or weakened. Generated concepts never replace these sources.',
            'items':{'type':'object','properties':{'path':s(4096),'sha256':dict(s(64),pattern='^[0-9a-f]{64}$'),
                'role':{'enum':['required_cell','reference_geometry']},'requirement':s(1000)},
                'required':['path','sha256','role','requirement'],'additionalProperties':False}},
        'target_image_id':s(80), 'subject_type':{'enum':['product','scene','character','general']},
        'subject':s(300), 'purpose':{'enum':['modeling','presentation']},
        'view':view,
        'required_views':{'type':'array','maxItems':12,'uniqueItems':True,'items':view},
        'views':{'type':'array','maxItems':12,'uniqueItems':True,'items':view},
        'view_targets':{'type':'array','maxItems':12,'items':{
            'type':'object','properties':{'view':view,'image_id':s(80)},
            'required':['view','image_id'],'additionalProperties':False}},
        'artifact_paths':{'type':'array','minItems':1,'maxItems':12,'items':s(4096),
            'description':'Observed /data-relative .blend and export paths belonging to this render; the host hashes their actual bytes. Include them for custom-script renders so design history can identify the geometry revision. An image alone does not verify geometry.'},
        'force_review':{'type':'boolean','description':'Request a fresh critique rather than reusing identical saved image/goal/reference/model evidence.'},
        'component':dict(s(40), pattern=COMPONENT_PATTERN, description='Name of a declared component (part) of this design.'),
        'components':{'type':'array','maxItems':12,'description':'The design split into parts that are generated, meshed and assembled separately; replaces the list.',
            'items':{'type':'object','properties':{
                'name':dict(s(40), pattern=COMPONENT_PATTERN),
                'description':dict(s(200), description='What this part looks like, as it would be named in an isolated product photo.'),
                'longest_mm':{'type':'integer','minimum':1,'maximum':3000,'description':'Real longest size of the part in millimetres.'},
                'slot':{'enum':['top','bottom','none'],'description':'Avatar wardrobe slot for a garment; none otherwise.'},
                'attach':dict(s(200), description='Where it goes relative to other parts or the body.')},
                'required':['name','description'],'additionalProperties':False}},
        'batch':{'type':'array','minItems':1,'maxItems':6,'uniqueItems':True,'items':dict(s(40), pattern=COMPONENT_PATTERN),
            'description':'Several component names meshed in one GPU handoff (each uses its newest image that passed review).'}}
    fields.update(query=s(1000), url=s(8192), source_url=s(8192))
    # Mesh-generation options (bounds mirror hunyuan3d_contract.BOUNDS). Inline because the
    # sandbox guest installs this module without the host-only Hunyuan3D modules.
    fields.update(
        seed={'type':'integer','minimum':0,'maximum':2**31-1,'description':'Change the seed for a different shape from the same image.'},
        steps={'type':'integer','minimum':5,'maximum':100,'description':'Diffusion steps (default: the owner\'s mesh setting); more is slower, not always better.'},
        guidance={'type':'number','minimum':1,'maximum':15,'description':'How closely the shape follows the image (default 5).'},
        octree_resolution={'enum':[256,384,512],'description':'Surface detail: 256 fast, 384, 512 slow (default: the owner\'s mesh setting).'},
        face_limit={'type':'integer','minimum':2000,'maximum':400000,'description':'Reduce to at most this many faces (default 40000).'},
        remove_background={'enum':['auto','remove','keep'],'description':'auto removes the background unless the image has transparency.'},
        longest_side_mm={'type':'integer','minimum':5,'maximum':2000,'description':'Optional real size: longest side in millimetres.'})
    definitions = {
        'design_search_references':(('query',),('offset','limit')),
        'design_import_reference':(('project','url','source_url'),('label','notes')),
        'design_list':((),('project','offset','limit')),
        'design_create':(('project','title','goal'),('criteria','subject_type','subject')),
        'design_add_image':(('project','generated_id'),('label','notes','parent_id','active','view','purpose')),
        'design_add_render':(('project','path','expected_sha256'),('label','notes','parent_id','active','artifact_paths','view')),
        'design_add_views':(('project','path','expected_sha256'),('artifact_paths',)),
        'design_update':(('project',),('image_id','label','notes','active','position','goal','status','criteria','target_image_id','required_views','view_targets','subject','components','source_geometry')),
        'design_remove':(('project','image_id'),()),
        'design_generate':(('project','prompt'),('reference_id','view','purpose','negative_prompt')),
        'design_generate_component':(('project','component','prompt'),('reference_id','negative_prompt')),
        'design_edit_image':(('project','image_id','prompt'),()),
        'design_generate_views':(('project','component'),('image_id','views')),
        'design_review':(('project','image_id'),('reference_id','goal','force_review')),
        'design_review_views':(('project',),('views',)),
        'design_export':(('project','image_id'),()),
        'design_generate_mesh':(('project',),('image_id','component','batch','seed','steps','guidance','octree_resolution','face_limit',
                                              'remove_background','longest_side_mm','label','notes')),
    }
    required, optional = definitions[operation]
    return {'type':'object','properties':{k:fields[k] for k in ('operation',*required,*optional)},
        'required':['operation',*required], 'additionalProperties':False,
        **({'x-pandora-unordered-optional':True} if operation == 'design_generate' else {}),
        # Many optional fields: any order, so a field written later is not lost (owner 2026-12-01).
        **({'x-pandora-any-order':True} if operation in ('design_update', 'design_generate_mesh') else {})}
