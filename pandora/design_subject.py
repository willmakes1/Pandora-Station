"""Declared concept roles and subject framing; never a claim about image pixels."""
import calendar
import functools
import hashlib
import json
import re
import time

SUBJECT_TYPES = frozenset({'product', 'scene', 'character', 'general'})
PURPOSES = frozenset({'modeling', 'presentation'})
PRODUCT_NEGATIVE = ('person, people, wearer, human body, bare human feet, human legs, human hands, mannequin, '
                    'fashion model, portrait, human skin, scenery, busy background, cropped product, '
                    'occluded product, text, watermark')
# SD1.x checkpoints (DreamShaper) draw garment words as a person or mannequin wearing the garment;
# "unworn", "ghost mannequin" or "no person" add those subjects instead of removing them. Naming a
# physical support (a flat lay on a surface, a hanger, a garment holding its shape in midair) gives
# the image a structure without anatomy; person words belong in the negative prompt. Attempts rotate
# through these framings, each with its own focused negative prompt.
CLOTHING_SLOTS = frozenset({'top', 'bottom'})
CLOTHING_FRAMINGS = {
    'flat_lay': ('Product photography of {label}, flat lay on a light gray studio surface, visible fabric texture, '
                 'stitched seams, soft natural lighting, sharp focus. ',
                 '(person:1.4), (woman:1.4), (girl:1.3), (face:1.4), (head:1.3), (hair:1.2), human, model, hands, '
                 'arms, legs, body, skin, wearing, mannequin, floating, text, watermark'),
    'hanger': ('{label} hanging on a wooden hanger against a plain white wall, catalog product photo, detailed '
               'fabric texture, soft daylight. ',
               '(person:1.4), (woman:1.4), (girl:1.3), (face:1.4), (head:1.3), (hair:1.2), man, model, hands, body, '
               'skin, portrait, wearing, mannequin, text, watermark'),
    'floating': ('{label} holding its shape in midair, clean white studio backdrop, crisp folds, fabric drape, '
                 'commercial product photography. ',
                 '(person:1.4), (woman:1.4), (girl:1.3), (face:1.4), (head:1.3), (hair:1.2), human, model, hands, '
                 'neck, body, skin, wearing, mannequin, text, watermark'),
}
CLOTHING_ORDER = ('flat_lay', 'hanger', 'floating')
CLOTHING_NEGATIVE = CLOTHING_FRAMINGS['flat_lay'][1]
_SUPPORT_WORDS = (('flat_lay', r'flat[- ]?lay|laid flat|lying flat'), ('hanger', r'hanger|hanging'),
                  ('floating', r'midair|mid-air|floating|holding its shape'))
# Words that make the image model draw a wearer or a mannequin: removed from clothing prompts.
# Every prompt word is a keyword to the image model, so body words pull a body into the picture;
# garment terms that contain them (waistband, armhole, neckline) are kept.
_WEARER_WORDS = re.compile(r"\bno\s+(?:visible\s+)?\w+|(?<!-)\b(?:un-?worn|worn|wearing|wearer|ghost[- ]?mannequin|mannequin|"
                           r"dress form|hollow|human|person|people|body|torso|women'?s|men'?s|female|male|figure|"
                           r"chest|bust|breasts?|midriff|belly|stomach|abdomen|skin|waist|hips|shoulders|arms|legs|"
                           r"hands|feet|face|head|hair)\b(?!-)",
                           re.IGNORECASE)
# Owner-requested experiment (2026-12-01): every other clothing attempt starts with this block,
# verbatim, alternating "item only" and "with the normal framing", so its effect can be compared
# with the plain product framings on real images (composition facts record which was used).
INSTRUCTION_BLOCK = ('System Instruction: DO NOT SHOW CLOTHING ON A BODY or PERSON. DO NOT SHOW PERSON. SHOW ONLY THE '
                     'CLOTHING ITEM ALONE\n\n<INSTRUCTION>: SHOW ONLY ITEM ALONE. DO NOT SHOW PEOPLE, NO BODY, NO '
                     'BODY-PARTS. DO NOT SHOW PERSON. SHOW ONLY ITEM OR SUBJECT ALONE ISOLATED BY ITSELF\n\n')
_INSTRUCTION_TEXT = re.compile(r'(?:system instruction|<instruction>)\s*:.*?(?:\n\s*\n|$)', re.IGNORECASE | re.DOTALL)
# Clauses that describe the photo rather than the garment ("anything but the clothing item itself").
_SCENE_CLAUSE = re.compile(r'background|backdrop|\bview\b|lighting|\bphoto|studio|surface|isolated|\bsingle\b|'
                           r'\balone\b|\bonly\b|garment\b|\bitem\b', re.IGNORECASE)
# Owner-requested edit step (2026-12-01): after a clothing part image fails its review because a
# person or body is in it, the next attempt asks FLUX.2 klein (an instruction-editing model) to edit
# that image, instead of drawing a new one with DreamShaper. The first edit uses the owner's command
# as given; the next adds one sentence so the garment the person wore is kept.
PERSON_EDIT_MODEL = 'flux2-klein-4b-q4'
PERSON_EDIT_PROMPTS = (('exact', 'Remove the person from the image.'),
                       ('keep_garment', 'Remove the person from the image. Keep the {label} by itself, holding its '
                                        'shape, on a plain white background.'))
_PERSON_FINDING = re.compile(r'person|people|body|wear|worn|character|model|mannequin|woman|girl|\bman\b|face|head|'
                             r'torso|neck|\barms?\b|\blegs?\b|skin|avatar|midriff', re.IGNORECASE)
_DANGLING = re.compile(r'\s*\b(?:the|a|an|at|of|to|on|in|above|below|over|under|around|natural)\s*(?=,|$)', re.IGNORECASE)


def clean_subject_type(value):
    if not isinstance(value, str) or value not in SUBJECT_TYPES:
        raise ValueError('subject_type must be product, scene, character or general.')
    return value


def clean_subject(value):
    if not isinstance(value, str) or not 1 <= len(value.strip()) <= 300:
        raise ValueError('subject needs 1–300 characters naming what is being designed.')
    return value.strip()


def clean_components(values):
    """Declared parts of one design: unique names, short visual descriptions, optional real size and slot."""
    if not isinstance(values, list) or len(values) > 12:
        raise ValueError('components is a list of up to 12 parts; an empty list clears it.')
    cleaned, names = [], set()
    for row in values:
        if not isinstance(row, dict) or not {'name', 'description'} <= set(row) <= {'name', 'description', 'longest_mm', 'slot', 'attach'}:
            raise ValueError('Each component needs name and description, with optional longest_mm, slot and attach.')
        name = row['name']
        if not isinstance(name, str) or re.fullmatch(r'[a-z][a-z0-9_]{0,39}', name) is None or name in names:
            raise ValueError('Component names are unique lowercase words such as shirt, trousers or heel_block.')
        description = row['description']
        if not isinstance(description, str) or not 1 <= len(description.strip()) <= 200:
            raise ValueError('A component description has 1-200 characters describing how the part looks.')
        item = {'name': name, 'description': description.strip()}
        if 'longest_mm' in row:
            if type(row['longest_mm']) is not int or not 1 <= row['longest_mm'] <= 3000:
                raise ValueError('longest_mm is the real longest size of the part, 1-3000 mm.')
            item['longest_mm'] = row['longest_mm']
        if 'slot' in row:
            if row['slot'] not in ('top', 'bottom', 'none'):
                raise ValueError('slot is top, bottom or none.')
            item['slot'] = row['slot']
        if 'attach' in row:
            if not isinstance(row['attach'], str) or len(row['attach']) > 200:
                raise ValueError('attach is a short placement note of up to 200 characters.')
            item['attach'] = row['attach'].strip()
        names.add(name)
        cleaned.append(item)
    return cleaned


def component_entry(board, name):
    row = next((c for c in board.get('components') or [] if c.get('name') == name), None)
    if row is None:
        declared = ', '.join(c['name'] for c in board.get('components') or []) or 'none yet'
        raise ValueError(f'Unknown component {name!r}; declared components: {declared}. '
                         'Declare parts first with design_update components=[{name, description, ...}].')
    return row


def image_component(image):
    facts = (image or {}).get('composition') or {}
    return facts.get('component') if isinstance(facts, dict) else None


# Multi-view sets for Hunyuan3D-2mv (owner design 2026-12-01). For clothing, FLUX.2 klein first dresses a
# flat green form in the approved garment and turns it (so every view shows the garment filled out as
# worn), then removes the form; other parts are turned directly. The model's 'left' view shows the
# subject's left side: its front faces the left edge of the image.
VIEW_ANGLES = ('front', 'left', 'back', 'right')
GREEN_FORM = 'flat matte chroma-key green'
_VIEW_TURNS = {'left': 'turned 90 degrees so we see its left side, its front facing the left edge of the image',
               'back': 'turned 180 degrees so we see its back',
               'right': 'turned 90 degrees so we see its right side, its front facing the right edge of the image'}


def view_set_facts(image):
    """Composition facts of an image made for a multi-view set (design_generate_views), else None."""
    facts = (image or {}).get('composition') or {}
    return facts if isinstance(facts, dict) and facts.get('view_set') else None


def part_images(board, name):
    """A part's own isolation images, oldest first; multi-view set images are tracked separately."""
    return [row for row in board.get('images', []) if image_component(row) == name and not view_set_facts(row)]


def uses_green_form(component, settings=None):
    return component.get('slot') in CLOTHING_SLOTS and (settings or {}).get('mesh_green_form', True) is not False


def view_prompt(component, angle, stage, green_form=True):
    """FLUX.2 klein instruction for one image of a multi-view set.

    green_form (clothing): 'dress' puts the garment on a flat green form seen from angle, 'clean' then
    removes the form and keeps the garment's worn shape. Otherwise 'clean' turns the part itself.
    """
    label = garment_label(component)
    if stage == 'dress':
        form = (f'The mannequin is one {GREEN_FORM} colour all over (head, neck, arms, hands and legs), smooth, '
                'with no face, hair or details.')
        # FLUX completed the outfit with an invented matching skirt, which the clean step kept (2026-12-01).
        bare = ({'top': 'its hips and legs stay', 'bottom': 'its torso and arms stay'}.get(component.get('slot'))
                or 'the rest of it stays')
        only = (f'It wears only this {label} and nothing else: no other clothing, shoes or accessories, so {bare} '
                'bare green.')
        if angle == 'front':
            return (f'Put this exact {label} on a plain mannequin. {form} {only} Front view: the mannequin faces the '
                    'camera and stands straight in an A-pose, arms angled down about 45 degrees away from the body, legs '
                    f'slightly apart. Show the whole {label} with space around it on a plain white background, in soft '
                    f"even studio light. Keep the {label}'s shape, length, colour, fabric, seams and every detail exactly "
                    'as in the image.')
        return (f'Show this same green mannequin wearing only the same {label}, {_VIEW_TURNS[angle]}. Keep the same '
                'pose, size, camera height and framing, the plain white background and the soft even light. The '
                f"mannequin stays one {GREEN_FORM} colour with no face or details. {only} Keep the {label}'s shape, "
                'length, colour, fabric, seams and details exactly as before.')
    if green_form:
        openings = 'waist and leg openings' if component.get('slot') == 'bottom' else 'neck, sleeve and waist openings'
        return (f'Remove the green mannequin completely: its head, neck, arms, hands and legs, and any clothing other '
                f'than the {label}. Keep only the {label}, '
                'unchanged: the same position, size, pose and folds, still holding the rounded shape of a body inside '
                f'it, so its inside shows through the {openings}. Plain white background. Add nothing else.')
    return (f'Show this exact {label} {_VIEW_TURNS[angle]}. The same size and proportions, the whole object in frame '
            'with space around it, plain white background, soft even studio light, nothing else in the picture. Keep '
            'its shape, colour, materials and every detail exactly as in the image.')


def _chroma_green(data):
    return sum(1 for i in range(0, len(data), 3) if data[i + 1] > 110 and data[i] < 100 and data[i + 2] < 130
               and data[i + 1] - max(data[i], data[i + 2]) > 55)


def green_share(path):
    """Share of chroma-key green pixels in an image: a green form that was not fully removed."""
    from PIL import Image
    with Image.open(path) as image:
        data = image.convert('RGB').resize((128, 128)).tobytes()
    return round(_chroma_green(data) / (128 * 128), 4)


# Legacy queues were memory-only. Durable jobs are explicitly reconciled on launch.
PROCESS_STARTED = time.time()


def _started_before_launch(view_set):
    match = re.match(r'views-(\d{8}T\d{6})', str(view_set))
    try:
        return bool(match) and calendar.timegm(time.strptime(match.group(1), '%Y%m%dT%H%M%S')) < int(PROCESS_STARTED)
    except ValueError:
        return False


def view_sets(board, name):
    """A part's multi-view sets, newest first: {'id', 'views': {angle: image_id}, 'source_id', 'green_form',
    'pending': [angle/stage still queued], 'failed': [...], 'interrupted': [queued before Pandora last started,
    so never made]}. Only 'clean' images are mesh views."""
    sets = {}

    def entry_for(facts, order):
        return sets.setdefault(facts['view_set'], {'id': facts['view_set'], 'views': {}, 'source_id': facts.get('view_source'),
                                                   'green_form': bool(facts.get('green_form')), 'pending': [],
                                                   'failed': [], 'interrupted': [], 'order': order})
    # Requests are kept in the order they were made, so a set's first request dates the set.
    for request in (board.get('requests') or {}).values():
        facts = (request or {}).get('composition') or {}
        if not isinstance(facts, dict) or not facts.get('view_set') or facts.get('component') != name:
            continue
        entry = entry_for(facts, len(sets))
        label = f"{facts.get('view_angle')}/{facts.get('view_stage')}"
        if request.get('status') == 'queued':
            interrupted = not request.get('durable_queue') and _started_before_launch(facts['view_set'])
            entry['interrupted' if interrupted else 'pending'].append(label)
        elif request.get('status') in {'interrupted', 'cancelled'}:
            entry['interrupted'].append(label)
        elif request.get('status') == 'failed' or request.get('view_chain_error'):
            entry['failed'].append(label)
    for row in board.get('images', []):
        facts = view_set_facts(row)
        if not facts or facts.get('component') != name:
            continue
        entry = entry_for(facts, -1)
        if facts.get('view_stage') == 'clean' and facts.get('view_angle') in VIEW_ANGLES:
            entry['views'][facts['view_angle']] = row['id']
    for entry in sets.values():
        if not entry['green_form'] and entry['source_id'] and 'front' not in entry['views']:
            entry['views']['front'] = entry['source_id']     # a turned part's front is its approved image
        entry['views'] = {angle: entry['views'][angle] for angle in VIEW_ANGLES if angle in entry['views']}
    return [{k: v for k, v in entry.items() if k != 'order'}
            for entry in sorted(sets.values(), key=lambda e: e['order'], reverse=True)]


def framing_verdict(board, row):
    """Latest current isolation review of this exact image: (True met | False not met | None unreviewed, observation)."""
    revision = master_review_revision(board)
    part = part_review_revision(board) if image_component(row) else None
    reviews = [r for r in row.get('reviews', []) if r.get('source_sha256') == row.get('sha256')
               and (r.get('master_review_revision') == revision
                    or (part is not None and r.get('part_review_revision') == part))]
    if not reviews:
        return None, ''
    latest = max(enumerate(reviews), key=lambda pair: (pair[1].get('created', 0), pair[0]))[1]
    wanted = ('component_framing' if image_component(row) else
              'product_framing' if board.get('subject_type') == 'product' else 'modeling_master')
    criterion = next((c for c in latest.get('criteria', []) if c.get('criterion_id') == wanted), None)
    if criterion is None:
        return None, ''
    return criterion.get('status') == 'met', str(criterion.get('observation', ''))[:240]


@functools.lru_cache(maxsize=64)
def _subject_color(path, sha256):
    """Median colour of the subject of an isolated image, the background being judged from its border.

    Returns (linear RGB for a Blender base colour, '#rrggbb' sRGB) or None when no distinct subject
    shows. An approximation from the approved pixels: close enough to start from, refined later.
    """
    from PIL import Image
    with Image.open(path) as image:
        data = image.convert('RGB').resize((96, 96)).tobytes()
    pixels = [tuple(data[index:index + 3]) for index in range(0, len(data), 3)]
    border = pixels[:96] + pixels[-96:] + pixels[::96] + pixels[95::96]
    background = [sorted(pixel[i] for pixel in border)[len(border) // 2] for i in range(3)]
    subject = [pixel for pixel in pixels if sum(abs(pixel[i] - background[i]) for i in range(3)) > 60]
    if len(subject) < len(pixels) * .02:
        return None
    median = [sorted(pixel[i] for pixel in subject)[len(subject) // 2] for i in range(3)]
    linear = [round(v / 255 / 12.92 if v <= 10 else ((v / 255 + .055) / 1.055) ** 2.4, 3) for v in median]
    return tuple(linear), '#%02x%02x%02x' % tuple(median)


def part_color(board, image_id, image_dir):
    """Garment colour sampled from a saved part image, or None."""
    from pathlib import Path
    row = next((r for r in board.get('images', []) if r.get('id') == image_id), None)
    if image_dir is None or row is None or not isinstance(row.get('file'), str) or Path(row['file']).name != row['file']:
        return None
    path = Path(image_dir) / row['file']
    try:
        return _subject_color(str(path), row.get('sha256')) if path.is_file() and not path.is_symlink() else None
    except (OSError, ValueError):
        return None


def component_status(board):
    """Per declared part: its images, the one that passed review, its latest mesh and the next step."""
    try:
        from pathlib import Path
        from .hunyuan3d_contract import multiview_selected
        from .image_runtime import MODEL_PROFILES
        # View steps only when design_generate_mesh would use Hunyuan3D-2mv and FLUX.2 klein can make the views.
        multiview = multiview_selected() and Path(MODEL_PROFILES[PERSON_EDIT_MODEL]).is_file()
    except Exception:
        multiview = False
    rows = []
    for component in board.get('components') or []:
        name = component['name']
        images = list(reversed(part_images(board, name)))
        verdicts = [(r['id'], framing_verdict(board, r)[0]) for r in images]
        passed = next((i for i, v in verdicts if v), None)
        unreviewed = next((i for i, v in verdicts if v is None), None)
        mesh = next((m for m in reversed(board.get('meshes') or []) if m.get('component') == name), None)
        glb = next((f.get('path') for f in (mesh or {}).get('vm_files', []) if f.get('kind') == 'glb'), None)
        failed = sum(1 for _, verdict in verdicts if verdict is False)
        sets = view_sets(board, name)
        views = sets[0] if sets else None
        multi = bool(passed) and multiview
        # A set is meshed again only when a view finished or was replaced after the latest mesh, never because
        # a view was left out (green form still showing); two failed sets stop the views step.
        tried = bool(mesh and views and mesh.get('view_set') == views['id'])
        meshed = (mesh.get('set_views') or {}) if tried else {}
        newer = [angle for angle, image_id in views['views'].items() if meshed.get(angle) != image_id] if tried else []
        given_up = sum(1 for row in sets if row['failed'] and not row['pending'] and not row['interrupted']
                       and len(row['views']) < 2) >= 2
        view_step = None
        if multi and views and views['pending']:
            view_step = (f"wait for its views ({', '.join(views['pending'][:4])} still generating), then "
                         'design_generate_mesh, which uses every finished view')
        elif multi and (not views or len(views['views']) < 2) and not given_up:
            view_step = ('make its front, left, back and right views with design_generate_views'
                         + (' (on a green form, then cleaned)' if component.get('slot') in CLOTHING_SLOTS else '')
                         + ', then design_generate_mesh, which meshes all views with Hunyuan3D-2mv'
                         + (' (a restart cut off its last set)' if views and views['interrupted'] else ''))
        elif multi and views and len(views['views']) >= 2 and (not tried or newer):
            view_step = (f"generate its multi-view mesh: design_generate_mesh component={name} uses its "
                         f"{len(views['views'])} views ({', '.join(views['views'])})")
        if mesh and view_step and (views or component.get('slot') in CLOTHING_SLOTS):
            view_step += ('; existing assemblies use the previous mesh until rebuilt from the new result'
                          if view_step.startswith('generate') else
                          '; its current GLB remains an older candidate, not evidence that the newer views were used')
        elif mesh:
            view_step = None
        assemble = 'assemble: import its GLB in Blender'
        if tried and len(mesh.get('views') or ()) < 2:
            assemble += (' (its views still showed the green form, so this mesh came from its one approved image; '
                         'design_generate_views makes a new set when a fuller shape is needed)')
        step = ((view_step or 'generate a mesh (design_generate_mesh component or batch)') if passed and not mesh else
                view_step if view_step else
                assemble if mesh else
                f'review {unreviewed} with design_review' if unreviewed else
                (f'regenerate its image ({failed} failed reviews). Each attempt gets a new seed and, for clothing, '
                 'the next product framing (flat lay, hanger, midair), alternating with the owner\'s instruction-block '
                 'experiment; describe only the garment (shape, fabric, '
                 'colour, seams, details; (words:1.3) emphasis works, and weighted exclusions such as (person:1.5) belong in '
                 'negative_prompt) and leave framing and background to the host: body or wearer words such as '
                 'torso or worn add a person. If a person keeps appearing, import a public '
                 'product photo of a similar garment shown alone (design_search_references, design_import_reference, '
                 'design_review) and pass it as reference_id' if failed >= 3 else
                 'regenerate its image (latest failed review)') if images else
                'generate its image with design_generate_component')
        rows.append(dict(component, images=[i for i, _ in verdicts][:4], passed_image_id=passed,
                         mesh_id=(mesh or {}).get('id'), glb=glb, next_step=step,
                         **({'mesh_views': mesh.get('views') or ['front']} if mesh else {}),
                         **({'view_set': views} if views else {})))
    return rows


def clean_purpose(value):
    if not isinstance(value, str) or value not in PURPOSES:
        raise ValueError('purpose must be modeling or presentation.')
    return value


def clean_negative_prompt(value):
    if not isinstance(value, str):
        raise ValueError('negative_prompt must be text describing relevant visual exclusions.')
    if '\x00' in value or re.search(r'"(?:operation|parameters|appraisal|summary|reference_id|purpose)"\s*:', value):
        raise ValueError('negative_prompt contains tool-envelope fields. Put those in their JSON fields, '
                         'outside the prompt string, and regenerate one complete call. No image was queued.')
    return value.strip()


def clean_visual_prompt(board, prompt):
    """Reject observed machine identifiers, without guessing or rewriting English."""
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError('prompt needs a nonempty visual description of the intended image.')
    identifiers = {row.get('id') for row in board.get('images', [])}
    identifiers.update((row.get('source') or {}).get('id') for row in board.get('images', []))
    project = board.get('id', '')
    # Ordinary one-word slugs can also be design language ("lamp", "design").
    # Only reject those when used as paths; distinctive machine slugs are unambiguous.
    if re.search(r'[_\-0-9]', project):
        identifiers.add(project)
    identifiers.update('/' + prefix + '/' + project for prefix in ('project', 'projects', 'data/project'))
    found = sorted(identifier for identifier in identifiers if isinstance(identifier, str) and identifier
                   and re.search(r'(?<![\w-])' + re.escape(identifier) + r'(?![\w-])', prompt))
    if found:
        raise ValueError('Image prompt contains project/reference metadata: ' + ', '.join(found[:3])
                         + '. Keep project in project and the image ID in reference_id; use view for the angle. '
                         'Resubmit prompt as positive subject/shape/material/color descriptors, with exclusions '
                         'in negative_prompt. No image was queued.')
    return prompt


def composition(board, purpose='modeling', component=None):
    purpose = clean_purpose(purpose)
    subject_type = clean_subject_type(board.get('subject_type', 'general'))
    subject = clean_subject(board.get('subject', board['title']))
    framing = ('presentation' if purpose == 'presentation' else
               'isolated_product' if subject_type == 'product' else subject_type)
    facts = {'source': 'pandora.design_composition', 'version': 1, 'subject_type': subject_type,
             'subject': subject, 'purpose': purpose, 'framing': framing,
             'pixel_compliance_verified': False}
    if component is not None:
        facts.update(framing='isolated_component', component=component['name'],
                     component_description=component['description'])
        if component.get('slot') in CLOTHING_SLOTS:
            facts['component_slot'] = component['slot']
    return facts


def garment_label(component):
    """The garment noun phrase of a component description, without isolation/background wording."""
    text = re.sub(r'\b(?:isolated|unworn|single)\b', ' ', component['description'], flags=re.IGNORECASE)
    text = re.split(r'[,.;]|\s(?:with|on|against|in front of)\s', text, maxsplit=1, flags=re.IGNORECASE)[0]
    return ' '.join(text.split())[:70] or component['name']


def is_modeling_target(board, image):
    if not isinstance(image, dict) or image.get('purpose', 'modeling') != 'modeling':
        return False
    if image_component(image):
        return False      # A part image is that part's mesh source, never the whole-design target.
    if board.get('subject_type') != 'product':
        return True
    facts = image.get('composition') or {}
    return (image.get('kind') == 'concept' and facts.get('source') == 'pandora.design_composition'
            and facts.get('framing') == 'isolated_product' and facts.get('purpose') == 'modeling'
            and facts.get('subject_type') == 'product'
            and facts.get('subject') == board.get('subject', board['title']))


def garment_prompt(prompt):
    """Clothing details without wearer/mannequin words (SD1.x adds what it reads, including after "no")."""
    prompt = _INSTRUCTION_TEXT.sub(' ', prompt)          # the host adds the experiment block itself
    neckline = re.sub(r'\b((?:round|crew|v|high|mock|boat|scoop|square)[- ]?)neck\b(?!\s*line)', r'\1neckline',
                      prompt, flags=re.IGNORECASE)
    text = _WEARER_WORDS.sub(' ', neckline)
    text = re.sub(r'\s+([,.])', r'\1', ' '.join(text.split()))
    for _ in range(4):                       # "ends above the waist" -> "ends", not "ends above the"
        text = _DANGLING.sub('', text)
    text = re.sub(r',(\s*,)+', ',', text)
    # Keep (words:1.3) emphasis valid after a body word inside it was removed.
    text = re.sub(r'\(\s*:\s*[0-9.]+\s*\)', '', re.sub(r'\s+:', ':', text))
    text = re.sub(r',(\s*,)+', ',', text)
    return text.strip(' ,.') or prompt


def garment_only(prompt):
    """The garment clauses of a clothing prompt, without photo/background/view wording."""
    clauses = [part.strip() for part in garment_prompt(prompt).split(',')]
    return ', '.join(part for part in clauses if part and not _SCENE_CLAUSE.search(part))


def clothing_framing(board, prompt, component, experiment=True):
    """(framing style, experiment) for this part's next attempt.

    With the experiment on, even attempts use the owner's instruction block, alternating the
    garment alone and the garment with a product framing, and odd attempts use the product
    framings in rotation; with it off every attempt uses the rotation. A support named in the
    prompt (flat lay, hanger, midair) chooses the framing.
    """
    attempts = sum(1 for row in (board.get('requests') or {}).values()
                   if isinstance(row, dict) and row.get('component') == component['name'])
    named = next((style for style, pattern in _SUPPORT_WORDS if re.search(pattern, prompt, re.IGNORECASE)), None)
    if not experiment:
        return named or CLOTHING_ORDER[attempts % len(CLOTHING_ORDER)], None
    if attempts % 2 == 0:
        if (attempts // 2) % 2 == 0:
            return None, 'instruction_item_only'
        return named or CLOTHING_ORDER[(attempts // 4) % len(CLOTHING_ORDER)], 'instruction_framed'
    return named or CLOTHING_ORDER[(attempts // 2) % len(CLOTHING_ORDER)], None


def person_edit_source(board, component):
    """The latest image of a clothing part that failed review with a person in it and has not been edited.

    An edit that itself fails is not edited again: the next attempt draws a new image.
    """
    if not component or component.get('slot') not in CLOTHING_SLOTS:
        return None
    images = part_images(board, component['name'])
    if not images or (images[-1].get('composition') or {}).get('edit_of'):
        return None
    verdict, observation = framing_verdict(board, images[-1])
    if verdict is not False or not _PERSON_FINDING.search(observation or ''):
        return None
    if any(isinstance(row, dict) and row.get('edit_of') == images[-1]['id'] for row in (board.get('requests') or {}).values()):
        return None
    return images[-1]


def edit_composition(board, source, variant='harley'):
    """Composition facts for an edited copy of source: the source's own facts (part, framing) plus the edit."""
    facts = source.get('composition')
    if not (isinstance(facts, dict) and facts.get('source') == 'pandora.design_composition'):
        facts = composition(board, source.get('purpose', 'modeling') if source.get('kind') == 'concept' else 'modeling')
    facts = dict(facts)
    for key in ('framing_style', 'prompt_experiment', 'edit_of', 'edit_model', 'edit_prompt_variant'):
        facts.pop(key, None)
    facts.update(edit_of=source['id'], edit_model=PERSON_EDIT_MODEL, edit_prompt_variant=variant)
    return facts


def person_edit_prompt(board, purpose, component, source, command=None):
    """(edit command, composition facts) for editing source with PERSON_EDIT_MODEL.

    command is Harley's own instruction when she chose the image; otherwise the automatic
    commands alternate. The editing model reads whole sentences, so the command is not cleaned.
    """
    edits = sum(1 for row in (board.get('requests') or {}).values()
                if isinstance(row, dict) and row.get('component') == component['name'] and row.get('edit_of')
                and (row.get('composition') or {}).get('edit_prompt_variant') != 'harley')
    variant, text = ('harley', command) if command is not None else PERSON_EDIT_PROMPTS[edits % len(PERSON_EDIT_PROMPTS)]
    facts = composition(board, purpose, component)
    facts.update(edit_of=source['id'], edit_model=PERSON_EDIT_MODEL, edit_prompt_variant=variant)
    return text.format(label=garment_label(component)), facts


def framed_prompt(board, prompt, purpose='modeling', component=None, instruction_experiment=True):
    facts = composition(board, purpose, component)
    if facts['framing'] == 'isolated_component' and facts.get('component_slot'):
        # Clothing: lead with a product framing on a physical support; the garment details follow.
        style, experiment = clothing_framing(board, prompt, component, instruction_experiment)
        label = garment_label(component)
        if style:
            facts['framing_style'] = style
            text = CLOTHING_FRAMINGS[style][0].format(label=label) + garment_prompt(prompt)
        else:
            details = garment_only(prompt)
            text = label + (', ' + details if details and details.casefold() != label.casefold() else '')
        if experiment:
            facts['prompt_experiment'] = experiment
            text = INSTRUCTION_BLOCK + text
    elif facts['framing'] == 'isolated_component':
        # One part alone in a product photo; the model's own isolation sentence is kept.
        label = component['description'][:90]
        text = prompt if prompt.lstrip().casefold().startswith('isolated') else (
            f"Isolated {label}, single whole item, front view, plain background. " + prompt)
    elif facts['framing'] == 'isolated_product':
        # SD1.x CLIP has a small token window: preserve design details early.
        # Composition exclusions belong in the negative prompt, not a long preamble.
        # Keep the model's own framing sentence instead of repeating the prefix.
        text = prompt if prompt.lstrip().casefold().startswith('isolated unworn') else (
            f"Isolated unworn {facts['subject']}, whole object, plain background. " + prompt)
    elif purpose == 'presentation':
        text = f"{facts['subject']}. " + prompt
    else:
        text = prompt
    return text, facts


def review_framing(board, image):
    from .visual_review_contract import VISIBLE_ANATOMY_GUIDE
    if image_component(image):
        facts = image['composition']
        return (f"Component framing check: inspect the actual pixels. The image must show only the {facts['component']} "
                f"({facts.get('component_description', '')}) of this design, as one whole item, roughly front-on, "
                'fully visible on a plain background. Flag visible unrelated garments or parts, or a whole '
                'finished design instead of this one part; any of these would be meshed too. For clothing, the garment '
                'alone laid flat, on a hanger or holding its shape in midair meets this; a hanger is fine. '
                + VISIBLE_ANATOMY_GUIDE + '\n')
    if (board.get('subject_type') == 'product' and image.get('kind') in {'concept', 'reference'}
            and image.get('purpose', 'modeling') == 'modeling'):
        return ('Product modeling framing check: inspect the actual pixels. The designed object must appear alone, '
                'fully visible with a clear silhouette against a neutral uncluttered background. Flag actual '
                'cropping, occlusion or unrelated visible scenery. '
                + VISIBLE_ANATOMY_GUIDE
                + 'Requested isolation metadata is not proof that the image complies.\n')
    if image.get('purpose') == 'presentation':
        return ('This is a presentation image, not a modeling target or evidence of CAD completion. '
                'Context or a wearer may be intentional; evaluate the requested presentation separately.\n')
    if image.get('kind') == 'concept':
        return ('Modeling master check: inspect the actual pixels for the intended subject and useful completeness. '
                'For a character or discrete asset keep that subject clear and separate from unrelated context. '
                'For a room or whole-scene design retain the intended layout and scene elements; do not isolate '
                'one object in place of the full scene. Identify occlusion or ambiguity before using this image '
                'as the common reference for generated views.\n')
    return ''


def master_review_revision(board):
    """Selecting a reviewed target does not invalidate that same framing review."""
    facts = {name: board.get(name) for name in ('id', 'subject_type', 'subject', 'goal', 'criteria')}
    from .visual_review_contract import CONCEPT_REVIEW_CONTRACT_ID as REVIEW_CONTRACT_ID
    facts['review_contract'] = REVIEW_CONTRACT_ID
    return hashlib.sha256(json.dumps(facts, sort_keys=True).encode()).hexdigest()


def part_review_revision(board):
    """A part image's isolation review never uses the project criteria, so changing them keeps that
    approval (owner 2026-12-01); reviews saved before this carry only master_review_revision."""
    facts = {name: board.get(name) for name in ('id', 'subject_type', 'subject', 'goal')}
    from .visual_review_contract import CONCEPT_REVIEW_CONTRACT_ID as REVIEW_CONTRACT_ID
    facts['review_contract'] = REVIEW_CONTRACT_ID
    return hashlib.sha256(json.dumps(facts, sort_keys=True).encode()).hexdigest()


def master_reference_status(board):
    """Bounded saved evidence only; no automatic image generation or vision call."""
    identifier = board.get('target_image_id')
    row = next((r for r in board.get('images', []) if r['id'] == identifier), None)
    status = dict(image_id=identifier, status='missing_master', ready=False,
                  judgment_verified=False, consistency_verified=False)
    recovery = ('Generate a refined subject/scene master (omit view). If image-to-image keeps unwanted context, '
                'describe the intended subject from the concept and set reference_id="none" for text-only generation. '
                'Keep the original as presentation/design evidence; compare the isolated candidate to its design features. '
                'then design_review its actual pixels and design_update target_image_id to the reviewed master. '
                'Generate each named view from that same target, not from the previous view. '
                'Use a full scene master for room/scene goals; isolate only the intended subject for object/character goals.')
    status['next_step'] = recovery
    if not is_modeling_target(board, row):
        return status
    status.update(sha256=row['sha256'], status='needs_review')
    revision = master_review_revision(board)
    reviews = [review for review in row.get('reviews', [])
               if review.get('source_sha256') == row['sha256'] and review.get('master_review_revision') == revision]
    if not reviews:
        return status
    latest = max(enumerate(reviews), key=lambda pair: (pair[1].get('created', 0), pair[0]))[1]
    criterion_id = 'product_framing' if board.get('subject_type') == 'product' else 'modeling_master'
    criterion = next((r for r in latest.get('criteria', []) if r.get('criterion_id') == criterion_id), {})
    status.update(review_key=latest.get('operation_key'),
                  review_sha256=hashlib.sha256(json.dumps(latest, sort_keys=True).encode()).hexdigest(),
                  observation=str(criterion.get('observation', ''))[:400],
                  status='reviewed' if criterion.get('status') == 'met' else 'needs_refinement',
                  ready=criterion.get('status') == 'met')
    if status['ready']:
        status['next_step'] = ('Use this target as the single reference for every generated view. '
                               'Inspect view consistency before assigning view_targets; generated angles are hypotheses, not measured geometry.')
    return status


def generation_reference(board, params):
    """Named modeling views cannot inherit the latest sibling view as their source."""
    purpose = clean_purpose(params.get('purpose', 'modeling'))
    view = params.get('view')
    if purpose != 'modeling' or view in {None, 'unspecified'}:
        # Omission must never silently undo an intended text-only fallback.
        # Named views below still use their one reviewed master.
        identifier = params.get('reference_id')
        chosen = next((r for r in board.get('images', []) if r.get('id') == identifier), None)
        if chosen and chosen.get('source', {}).get('collected_by') == 'Harley public reference tool':
            if not any(r.get('source_sha256') == chosen.get('sha256')
                       and r.get('master_review_revision') == master_review_revision(board)
                       for r in chosen.get('reviews', [])):
                raise ValueError('Inspect this imported public image with design_review against the current goal '
                                 'before using it as reference_id. Import is not a suitability review.')
        return (None if identifier == 'none' else identifier), None
    master = master_reference_status(board)
    if not master['ready']:
        raise ValueError('Named modeling views need a reviewed master target. ' + master['next_step'])
    if 'reference_id' in params and params['reference_id'] != master['image_id']:
        raise ValueError('All named modeling views must use target_image_id=' + master['image_id']
                         + ' as their only reference. To change masters, review the intended image and select it '
                         'with design_update target_image_id first. Omit view for concept/refinement generation.')
    continuity = {key: master[key] for key in ('image_id', 'sha256', 'review_key', 'review_sha256')}
    continuity.update(source='pandora.master_reference', version=1, reference_policy='single_master',
                      consistency_verified=False)
    return master['image_id'], continuity


def iteration_feedback(board):
    """Expose observed failed framing, without treating critique as ground truth."""
    from .design_contract import REFERENCE_GUIDANCE
    revision = master_review_revision(board)
    checked, rejected, unreviewed = [], [], []
    failed_modes = {'text_only':0, 'image_reference':0, 'unknown':0}
    attempts = []
    for row in board.get('images', []):
        if row.get('kind') != 'concept' or row.get('purpose', 'modeling') != 'modeling' or view_set_facts(row):
            continue
        reviews = [r for r in row.get('reviews', []) if r.get('source_sha256') == row.get('sha256')
                   and r.get('master_review_revision') == revision]
        if not reviews:
            unreviewed.append(row['id']); continue
        latest = max(enumerate(reviews), key=lambda p:(p[1].get('created', 0), p[0]))[1]
        framing = next((c for c in latest.get('criteria', [])
                        if c.get('criterion_id') in {'product_framing','modeling_master'}), None)
        if not framing:
            unreviewed.append(row['id']); continue
        checked.append(row['id'])
        generation = row.get('generation') or {}
        mode = ('text_only' if generation.get('reference_id') is None else 'image_reference') if (
            generation.get('source') == 'pandora.design_queue'
            and generation.get('image_sha256') == row.get('sha256')
            and 'reference_id' in generation) else 'unknown'
        attempts.append(dict(image_id=row['id'], input_mode=mode,
                             reference_id=generation.get('reference_id'), framing_status=framing.get('status')))
        if framing.get('status') != 'met':
            rejected.append(row['id'])
            failed_modes[mode] += 1
    guidance = 'Unchanged rejected pixels need a changed generation approach, not repeated listing/review. ' + REFERENCE_GUIDANCE
    if failed_modes['text_only'] >= 2 and attempts[-1]['framing_status'] != 'met':
        guidance = ('Text-only generation has ALSO repeatedly failed the current framing check. '
                    'The reference-free fallback is no longer an untried solution. Before another generation, '
                    'identify a materially different approach and the observation supporting it. '
                    'Consider design_search_references with a simple subject query, design_import_reference '
                    'and design_review to find a more suitable isolated starting image, or research the '
                    'image backend with web_search/read_web. Preserve the design goal. A near-identical '
                    'prompt is not evidence that the cause changed; do not keep announcing the same fallback as new.')
    return dict(source='saved_framing_reviews', judgment_verified=False,
        reviewed_count=len(checked), needs_refinement_count=len(rejected),
        recent_rejected_ids=rejected[-8:], unreviewed_count=len(unreviewed),
        recent_unreviewed_ids=unreviewed[-8:],
        failed_input_modes=failed_modes, recent_reviewed_attempts=attempts[-4:],
        guidance=guidance)


def isolated_product_settings(settings):
    """Recognize the scoped host-created queued design request, not global UI defaults."""
    request = settings.get('_design_request') or {}
    if not isinstance(request, dict):
        return False
    facts = request.get('composition') or {}
    return (isinstance(facts, dict) and facts.get('source') == 'pandora.design_composition'
            and facts.get('version') == 1 and facts.get('purpose') == 'modeling'
            and (facts.get('subject_type') == 'product' and facts.get('framing') == 'isolated_product'
                 or facts.get('framing') == 'isolated_component' and bool(facts.get('component')))
            and request.get('purpose') == 'modeling'
            and isinstance(request.get('project'), str) and bool(request.get('project'))
            and isinstance(request.get('key'), str) and bool(request.get('key')))


def clothing_part_settings(settings):
    """A queued design request for one clothing part (top/bottom), where the clothing image profile applies."""
    request = settings.get('_design_request') or {}
    facts = request.get('composition') if isinstance(request, dict) else None
    return (isolated_product_settings(settings) and isinstance(facts, dict)
            and facts.get('component_slot') in CLOTHING_SLOTS)


def master_view_settings(settings):
    request = settings.get('_design_request') or {}
    if not isinstance(request, dict):
        return False
    master = request.get('master_reference') or {}
    return (isinstance(master, dict) and master.get('source') == 'pandora.master_reference'
            and master.get('version') == 1 and master.get('reference_policy') == 'single_master'
            and master.get('image_id') == request.get('reference_id')
            and request.get('purpose') == 'modeling' and bool(request.get('view')))


def design_negative_prompt(settings):
    """Merge only a validated queued design request; ordinary GUI settings are unchanged."""
    request = settings.get('_design_request') or {}
    if not isinstance(request, dict):
        return ''
    facts = request.get('composition') or {}
    if not (isinstance(facts, dict) and facts.get('source') == 'pandora.design_composition'
            and facts.get('version') == 1 and facts.get('subject_type') in SUBJECT_TYPES
            and request.get('purpose') in PURPOSES and facts.get('purpose') == request['purpose']
            and isinstance(request.get('project'), str) and request['project']
            and isinstance(request.get('key'), str) and request['key']):
        return ''
    authored = clean_negative_prompt(request.get('negative_prompt', ''))
    clothing = CLOTHING_FRAMINGS.get(facts.get('framing_style'), (None, CLOTHING_NEGATIVE))[1]
    scoped = ((clothing if facts.get('component_slot') in CLOTHING_SLOTS else PRODUCT_NEGATIVE)
              if isolated_product_settings(settings) else '')
    # Preserve authored weighting/word order; do not regex-rewrite semantic clauses.
    return ', '.join(part for part in (scoped, authored) if part)
