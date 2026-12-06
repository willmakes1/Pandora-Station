"""Persistent visual acceptance, deliberately separate from geometry validity.

The host verifies identities and freshness. A local vision model's judgment of
visible criteria remains fallible and never establishes physical correctness.
"""
import hashlib
import json
import re
from copy import deepcopy
from .design_revision import issue_id, revision_cycle, dependency_state


def clean_criteria(values):
    if not isinstance(values, list) or not 1 <= len(values) <= 12:
        raise ValueError('Use 1–12 concrete design criteria with visual or geometry evidence.')
    clean, seen = [], set()
    for value in values:
        text = value.get('requirement') if isinstance(value, dict) else value
        if not isinstance(text, str) or not 1 <= len(text.strip()) <= 300:
            raise ValueError('Each design criterion needs 1–300 characters.')
        if isinstance(value, dict) and (set(value) != {'requirement', 'evidence'}
                                      or not isinstance(value.get('evidence'), str)
                                      or value['evidence'] not in {'visual', 'geometry'}):
            raise ValueError('A typed criterion needs requirement and evidence=visual or geometry.')
        text = text.strip()
        if text.casefold() in seen:
            raise ValueError('Design criteria must be distinct.')
        seen.add(text.casefold())
        clean.append(dict(requirement=text, evidence=value['evidence']) if isinstance(value, dict) else text)
    return clean


def criteria_rows(board):
    return [dict(id=f'c{i+1}', **value) if isinstance(value, dict)
            else {'id':f'c{i+1}', 'requirement':value}
            for i,value in enumerate(board.get('criteria', []))]


def geometry_requirements(board):
    """Nonvisual requirements are obligations, never pixel-review conclusions."""
    rows = [dict(row, status='requires_executed_evidence') for row in criteria_rows(board)
            if row.get('evidence') == 'geometry']
    rows.extend(dict(id=f'source{i+1}', requirement=source['requirement'], evidence='geometry',
                     source_path=source['path'], source_sha256=source['sha256'],
                     status='requires_executed_source_fidelity')
                for i, source in enumerate(board.get('source_geometry') or [])
                if source.get('role') == 'required_cell')
    return rows


def concept_prerequisite(board):
    """Structural concept evidence; DesignHistory also checks actual image bytes.

    A missing field is a legacy board. Once present the requirement is durable;
    malformed/false values do not silently turn it off.
    """
    requirement = board.get('concept_requirement')
    if requirement is None:
        return dict(required=False, satisfied=True, status='not_required', concept_id=None,
                    reference_ids=[], used_reference_ids=[], eligible_concept_ids=[], blockers=[], pending_queue_ids=[])
    references = requirement.get('reference_sources') if isinstance(requirement, dict) else None
    valid = (isinstance(requirement, dict) and requirement.get('version') == 1
             and requirement.get('required') is True
             and requirement.get('reference_policy') == 'provided_reference_lineage'
             and isinstance(references, dict)
             and all(isinstance(key, str) and isinstance(digest, str)
                     and re.fullmatch(r'[0-9a-f]{64}', digest) for key, digest in references.items()))
    state = dict(required=True, satisfied=False, status='invalid_requirement', concept_id=None,
                 reference_ids=sorted(references) if isinstance(references, dict) else [],
                 used_reference_ids=[], eligible_concept_ids=[], blockers=[], pending_queue_ids=[])
    if not valid:
        state['blockers'] = ['The saved generated-concept prerequisite is invalid; it has not been disabled.']
        return state
    for request in board.get('requests', {}).values():
        if (request.get('status') == 'queued' and request.get('purpose', 'modeling') == 'modeling'
                and isinstance(request.get('queue_id'), str)):
            state['pending_queue_ids'].append(request['queue_id'])
    from .design_subject import image_component, is_modeling_target
    concepts = []
    for image in board.get('images', []):
        source = image.get('source') or {}
        # In a parts project the generated part images are its concept (they never become the whole target).
        if (image.get('kind') != 'concept' or not (is_modeling_target(board, image) or image_component(image))
                or source.get('kind') != 'generated'
                or not isinstance(source.get('id'), str)
                or re.fullmatch(r'[0-9]{8}T[0-9]{6}-[a-f0-9]{10}', source['id']) is None
                or not isinstance(image.get('sha256'), str)
                or re.fullmatch(r'[0-9a-f]{64}', image['sha256']) is None
                or type(image.get('bytes')) is not int or image['bytes'] <= 0):
            continue
        concepts.append(image)
        generation = image.get('generation') or {}
        if board.get('subject_type') == 'product' and (
                generation.get('source') != 'pandora.design_queue'
                or generation.get('composition') != image.get('composition')):
            continue
        used = []
        if (generation.get('source') == 'pandora.design_queue'
                and generation.get('generated_id') == source['id']
                and generation.get('image_sha256') == image['sha256']
                and generation.get('queue_id')):
            used = sorted({row['image_id'] for row in generation.get('reference_lineage', [])
                if isinstance(row, dict) and row.get('image_id') in references
                and row.get('sha256') == references[row['image_id']]})
        if references and not used:
            continue
        state['eligible_concept_ids'].append(image['id'])
        if state['concept_id'] is None:
            state.update(concept_id=image['id'], used_reference_ids=used)
    if state['eligible_concept_ids']:
        state.update(satisfied=True, status='saved_generated_concept')
    else:
        state['status'] = 'missing_reference_provenance' if concepts and references else 'missing_generated_concept'
        state['blockers'] = [('Save a generated concept image with actual generation lineage from a provided project reference.'
                              if references else 'Save an actual generated concept image before building the visual design.')
                             + ' External references, written concepts, CAD renders and queued requests do not satisfy this prerequisite.']
        if board.get('subject_type') == 'product':
            state['blockers'].append('The product needs purpose=modeling with isolated product framing; presentation images do not satisfy this requirement. Review actual pixels because framing intent is not visual verification.')
    state['scope'] = 'Saved generation metadata; actual image integrity requires the host file check.'
    return state


def target_id(board):
    # Existing histories get their original concept, not the latest self-made
    # render. Active image remains independently selectable for image generation.
    from .design_subject import is_modeling_target
    if 'target_image_id' in board:
        identifier = board['target_image_id']
        row = next((r for r in board['images'] if r['id'] == identifier), None)
        return identifier if is_modeling_target(board, row) else None
    return next((r['id'] for r in board['images'] if r['kind']=='concept' and is_modeling_target(board, r)), None)


def target_for_view(board, view=None):
    """Resolve an explicit view reference without inventing another camera view."""
    from .design_contract import clean_view
    view = clean_view(view) if view else 'unspecified'
    identifier = (board.get('view_targets') or {}).get(view)
    if identifier is None and view in {'hero', 'unspecified'}:
        identifier = target_id(board)
    from .design_subject import is_modeling_target
    row = next((row for row in board['images'] if row['id'] == identifier and is_modeling_target(board, row)), None)
    master = ((row or {}).get('generation') or {}).get('master_reference')
    if master and identifier != target_id(board):
        current = next((image for image in board['images'] if image['id'] == target_id(board)), {})
        if master.get('image_id') != current.get('id') or master.get('sha256') != current.get('sha256'):
            return None
    return row


def _capture(image):
    source = (image or {}).get('source') or {}
    manifest = source.get('view_manifest') or {}
    return deepcopy({
        'view': (image or {}).get('view'),
        'kind': source.get('kind'), 'session_id': source.get('session_id'),
        'path': source.get('path'), 'camera_rig_sha256': source.get('camera_rig_sha256'),
        'framing': source.get('framing'), 'source_scene': source.get('source_scene'),
        'view_manifest': {key: manifest[key] for key in
            ('path', 'sha256', 'rig_sha256', 'view', 'camera') if key in manifest},
        'artifacts': sorted(({key: row.get(key) for key in ('area', 'path', 'sha256', 'bytes')}
            for row in source.get('artifacts', [])), key=lambda row: (str(row['area']), str(row['path']))),
    })


def view_revision(image):
    """Bind a review to the captured view, camera and saved source associations."""
    return hashlib.sha256(json.dumps(_capture(image), sort_keys=True).encode()).hexdigest()


def _has_view_facts(image):
    source = (image or {}).get('source') or {}
    return bool((image or {}).get('view') or source.get('view_manifest')
                or source.get('camera_rig_sha256') or source.get('framing'))


def camera_alignment(image, reference):
    """Compare capture metadata, never infer calibration from image labels."""
    def facts(row):
        capture = _capture(row)
        manifest = capture['view_manifest']
        rig = manifest.get('rig_sha256') or capture.get('camera_rig_sha256')
        camera = manifest.get('camera')
        known = (isinstance(rig, str) and re.fullmatch(r'[0-9a-fA-F]{64}', rig) is not None
                 and isinstance(camera, dict)
                 and {'location', 'rotation_euler', 'projection', 'width', 'height'} <= set(camera)
                 and bool(manifest.get('view')))
        return capture, manifest, rig, camera, known
    left, left_manifest, left_rig, left_camera, left_known = facts(image)
    right, right_manifest, right_rig, right_camera, right_known = facts(reference)
    status = 'unknown'
    note = 'View labels permit semantic review but do not establish matching camera capture.'
    conflict = any(capture.get('view') and manifest.get('view')
                   and capture['view'] != manifest['view']
                   for capture, manifest in ((left, left_manifest), (right, right_manifest)))
    if conflict:
        status, note = 'mismatch', 'A view label disagrees with its captured camera view.'
    elif left_known and right_known:
        matched = (left_rig.lower() == right_rig.lower()
                   and left_manifest['view'] == right_manifest['view']
                   and left_camera == right_camera)
        status = 'matching' if matched else 'mismatch'
        note = ('Captured camera metadata matches; visual judgment and capture provenance remain fallible.'
                if matched else 'Captured camera metadata differs; obtain aligned views before treating this comparison as covered.')
    return dict(status=status, source_rig_sha256=left_rig, reference_rig_sha256=right_rig,
                source_view=left_manifest.get('view'), reference_view=right_manifest.get('view'),
                scope='declared_camera_capture_metadata', independently_verified=False, note=note)


def objective_revision(board):
    from .visual_review_contract import REVIEW_CONTRACT_ID
    target = next((r for r in board['images'] if r['id']==target_id(board)), {})
    payload = dict(goal=board['goal'], criteria=board.get('criteria', []),
                   target_image_id=target_id(board), target_sha256=target.get('sha256'),
                   review_contract=REVIEW_CONTRACT_ID)
    if 'subject_type' in board or 'subject' in board:
        payload.update(subject_type=board.get('subject_type', 'general'), subject=board.get('subject'))
    if 'concept_requirement' in board:
        payload['concept_requirement'] = board['concept_requirement']
    if board.get('source_geometry'):
        payload['source_geometry'] = board['source_geometry']
    # Empty defaults preserve existing, untagged histories. Explicit view goals
    # and target replacements are a new objective, even with unchanged pixels.
    required = board.get('required_views') or []
    mappings = board.get('view_targets') or {}
    if required or mappings:
        payload['required_views'] = required
        images = {row['id']: row for row in board['images']}
        payload['view_targets'] = {view: {'image_id': identifier,
            'sha256': images.get(identifier, {}).get('sha256'),
            'view_revision': view_revision(images[identifier]) if identifier in images else None}
            for view, identifier in mappings.items()}
    if _has_view_facts(target):
        payload['target_view_revision'] = view_revision(target)
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _mesh_generation_ready(board):
    """Object-level image-to-mesh applies to a reviewed single-subject target, not whole scenes."""
    if board.get('source_geometry') or board.get('subject_type') == 'scene' or target_id(board) is None:
        return False
    try:
        from .hunyuan3d_contract import mesh_ready
        return mesh_ready()
    except (ImportError, OSError, ValueError):
        return False


def part_files(board, image_dir=None):
    """Each declared part with the exact /data path of its latest mesh GLB.

    These are the files the host saved and hash-checked when design_generate_mesh imported them
    (the folder name is the file's sha256). Once every clothing part has one, a ready
    harley_blender.assemble plan is included so the paths need no search. With image_dir, each part
    also gets the colour of its approved image (an approximation; texturing comes later).
    """
    from .design_subject import component_status, CLOTHING_SLOTS, part_color
    meshes = {row.get('id'): row for row in board.get('meshes') or []}
    rows = []
    for row in component_status(board):
        item = {'name': row['name'], 'slot': row.get('slot'), 'passed_image_id': row.get('passed_image_id'),
                'mesh_id': row.get('mesh_id'), 'glb': '/data/' + row['glb'] if row.get('glb') else None}
        mesh_record = meshes.get(row.get('mesh_id')) or {}
        item['mesh_sha256'] = next((f.get('sha256') for f in mesh_record.get('vm_files', []) if f.get('kind') == 'glb'), None)
        if row.get('mesh_views'):
            item['mesh_views'] = row['mesh_views']
        if row.get('mesh_id') and not row['next_step'].startswith('assemble'):
            item['next_step'] = row['next_step'].split(';', 1)[0]
        source = (meshes.get(row.get('mesh_id')) or {}).get('source_image_id') or row.get('passed_image_id')
        color = part_color(board, source, image_dir) if source else None
        if color:
            item['color'], item['color_hex'] = list(color[0]), color[1]
        rows.append(item)
    plan = None
    if rows and all(row['glb'] for row in rows) and all(row['slot'] in CLOTHING_SLOTS for row in rows):
        plan = {'parts': [{'name': row['name'], 'mesh': row['glb']} for row in rows],
                'outfit': {'garments': [dict({'part': row['name'], 'slot': row['slot']},
                                             **({'color': row['color']} if row.get('color') else {}))
                                        for row in rows],
                           'export': f"{board.get('id') or 'outfit'}/outfit_v1.glb", 'pose_check': True}}
    return rows, plan


def remesh_steps(parts, assemble_plan=None):
    """'Re-mesh first' steps for garments meshed from one image while the multi-view model is set up.

    part_files gives a meshed part a next_step only for a views step (component_status shows those only when
    design_generate_mesh would use Hunyuan3D-2mv), so a garment with one mesh view and a next_step can be
    re-meshed from front, left, back and right views. A one-image mesh guesses the back and sides, so the
    body shows through and reviews ask for Blender repairs that cannot add the missing shape (owner 2026-12-01).
    Each step stays short: design_followthrough keeps 240 characters of a step.
    """
    from .design_subject import CLOTHING_SLOTS
    then = ('then h.clear() and harley_blender.assemble(assemble_plan)' if assemble_plan else
            'then import the new GLB in Blender')
    steps = []
    for row in parts:
        step, name = row.get('next_step') or '', row['name']
        if not step or row.get('slot') not in CLOTHING_SLOTS or len(row.get('mesh_views') or ()) > 1:
            continue
        action = (f'its views are still generating, then design_generate_mesh component={name}' if step.startswith('wait') else
                  f'its views are finished: design_generate_mesh component={name}' if step.startswith('generate') else
                  f'design_generate_views component={name}, then design_generate_mesh component={name}')
        steps.append(f'Part {name}: re-mesh before Blender repairs: {action}, {then}. '
                     'Its one-image mesh guesses the back and sides.')
    return steps


def quality_summary(board, image_dir=None):
    criteria = criteria_rows(board)
    visible_criteria = [row for row in criteria if row.get('evidence', 'visual') == 'visual']
    visible_ids = {row['id'] for row in visible_criteria}
    physical = geometry_requirements(board)
    sources = board.get('source_geometry') or []
    revision = objective_revision(board)
    required = list(board.get('required_views') or [])
    renders = [r for r in board['images'] if r['kind'] == 'render']
    candidate = max(renders, key=lambda r: r['sequence']) if renders else None
    concept = concept_prerequisite(board)
    findings, next_steps, evidence, reviews, coverage = list(concept['blockers']), [], [], [], []
    revision_findings, nonvisual_findings = [], []
    if concept['required'] and not concept['satisfied']:
        next_steps.append('Generate and save the initial concept image using an actual provided project reference when references exist; await its real saved image before CAD work.')
    if not criteria:
        findings.append('No explicit visual acceptance criteria have been saved.')
        next_steps.append('Use design_update criteria to name visible silhouette, structure and fine-detail requirements before refining.')
    if not candidate:
        findings.append('No actual rendered iteration is saved.')
        meshes = board.get('meshes') or []
        frame = ((meshes[-1].get('mesh') or {}).get('subject_frame') or {}) if meshes else {}
        if sources:
            next_steps.append('Inspect and import the supplied CAD from source_geometry before building. Preserve required_cell '
                              'mesh geometry and source scale; generated concepts guide appearance, not replacement topology. '
                              'Save the editable scene and exports, render, then collect source-fidelity evidence.')
        elif frame.get('touches_edge') or frame.get('coverage', 0) >= .98:
            next_steps.append(f"The latest generated mesh {meshes[-1].get('id')} came from an image whose subject is cut off by the "
                              'frame or not separated from its background (see its warnings). Make an isolated view with clear margin '
                              'around the whole subject on a plain background, review it, set it as target_image_id and run '
                              'design_generate_mesh again before building on that mesh.')
        elif board.get('components'):
            # Parts workflow: each declared part gets its own isolated image and mesh, then assembly.
            from .design_subject import component_status
            parts = component_status(board)
            waiting = [row for row in parts if not row.get('mesh_id')]
            # A meshed part can still have a views step: a clothing part meshed from one image is remeshed
            # from its front/left/back/right views, and a finished view set is meshed.
            fuller = [row for row in parts if row.get('mesh_id') and not row['next_step'].startswith('assemble')]
            if waiting:
                next_steps.extend(f"Part {row['name']}: {row['next_step']}." for row in waiting[:3])
            else:
                next_steps.extend(f"Part {row['name']}: {row['next_step'].split('; its current')[0]}." for row in fuller[:2])
                next_steps.append(f'All {len(parts)} parts have meshes; parts lists each exact GLB path. In sandbox Blender '
                                  'run h.clear(), then harley_blender.assemble(plan) (clothing: assemble_plan), save the '
                                  '.blend, render, then design_add_render with artifact_paths.')
        elif meshes:
            next_steps.append('Import the latest generated mesh GLB into the project Blender scene with harley_blender.import_mesh, '
                              'scale it to real dimensions, refine/add parts, save the .blend, render matching views, then design_add_render with artifact_paths.')
        elif _mesh_generation_ready(board):
            from .design_subject import master_reference_status
            master = master_reference_status(board)
            if master.get('ready'):
                next_steps.append('Generate the starting mesh from the reviewed isolated modeling target with design_generate_mesh '
                                  '(project; image_id defaults to target_image_id), then import its GLB into Blender with harley_blender.import_mesh.')
            else:
                from .design_mesh import _source_candidates
                next_steps.append(f"Before design_generate_mesh, the modeling target {master.get('image_id')} must pass its "
                                  f"isolation review (now {master.get('status')}). " + _source_candidates(board))
        else:
            next_steps.append('Execute Blender/CAD, save the editable scene and exports, render them, then design_add_render with artifact_paths.')

    def inspect_view(image, view, is_required):
        reference = target_for_view(board, view)
        alignment = camera_alignment(image, reference)
        row = dict(view=view or 'unspecified', required=is_required,
                   image_id=image['id'] if image else None,
                   source_sha256=image.get('sha256') if image else None,
                   reference_id=reference['id'] if reference else None,
                   reference_sha256=reference.get('sha256') if reference else None,
                   source_view_revision=view_revision(image) if image else None,
                   reference_view_revision=view_revision(reference) if reference else None,
                   source_capture={key: value for key, value in _capture(image).items() if key != 'artifacts'},
                   camera_alignment=alignment, review_count=0, visible_criteria=0)
        if not image:
            row['status'] = 'missing_render'
            return row, []
        framing = image.get('source', {}).get('framing') or {}
        if framing.get('overflow') is True or framing.get('depth_clipped') is True:
            row['status'] = 'framing_overflow'
            return row, []
        if not reference:
            row['status'] = 'missing_reference'
            return row, []
        if reference['id'] == image['id']:
            row['status'] = 'self_reference'
            return row, []
        if alignment['status'] == 'mismatch':
            row['status'] = 'camera_mismatch'
            return row, []
        matching = []
        for review in image.get('reviews', []):
            if (review.get('objective_revision') != revision
                    or review.get('source_sha256') != image['sha256']
                    or review.get('reference_id') != reference['id']):
                continue
            if 'view' in review and (review['view'] or 'unspecified') != (view or 'unspecified'):
                continue
            # New captures bind source and camera associations as well as pixels.
            # Only untagged legacy records can omit this newly recorded identity.
            if ('source_view_revision' in review or _has_view_facts(image)) and review.get('source_view_revision') != view_revision(image):
                continue
            if ('reference_view_revision' in review or _has_view_facts(reference)) and review.get('reference_view_revision') != view_revision(reference):
                continue
            matching.append(review)
        if matching:
            # An older review of the same view cannot mask a newer uncertain one.
            latest = max(enumerate(matching), key=lambda pair: (pair[1].get('created', 0), pair[0]))[1]
            matching = [latest]
            row['review_count'] = 1
            row['visible_criteria'] = sum(item.get('status') in {'met', 'needs_work'}
                                          for item in latest.get('criteria', []) if item.get('criterion_id') in visible_ids)
            row['status'] = 'reviewed' if row['visible_criteria'] or not visible_criteria else 'not_visible'
        else:
            row['status'] = 'not_reviewed'
        return row, matching

    if candidate:
        artifacts = candidate.get('source', {}).get('artifacts', [])
        evidence.extend(artifacts)
        if not artifacts:
            findings.append('This render has no captured editable-scene/output hashes.')
            next_steps.append('Add the current actual render with artifact_paths naming its saved .blend and geometry exports; a PNG alone is insufficient.')
        def build_key(row):
            return sorted((r['area'], r['path'], r['sha256'])
                          for r in row.get('source', {}).get('artifacts', []))
        family = [r for r in renders if artifacts and build_key(r) == build_key(candidate)] or [candidate]
        latest_views = {}
        for image in sorted(family, key=lambda r: r['sequence']):
            src = image.get('source', {})
            # Named views supersede earlier copies even when output filenames
            # change. Untagged histories retain their existing per-path behavior.
            key = ('view', image['view']) if image.get('view') else ('legacy', src.get('session_id'), src.get('path', image['id']))
            latest_views[key] = image
        family = list(latest_views.values())
        for image in sorted(family, key=lambda r: r['sequence']):
            view = image.get('view') or 'unspecified'
            row, matching = inspect_view(image, view, view in required)
            coverage.append(row)
            reviews.extend(matching)
            src = image.get('source', {})
            if (matching or image is candidate) and src.get('kind') == 'workspace' and src.get('path'):
                evidence.append(dict(area='data', path=src['path'], sha256=image['sha256'], bytes=image['bytes']))
        present = {row['view'] for row in coverage}
        for view in required:
            if view not in present:
                coverage.append(inspect_view(None, view, True)[0])
        if not required:
            candidate_coverage = next(row for row in coverage if row['image_id'] == candidate['id'])
            if candidate_coverage['status'] == 'framing_overflow':
                findings.append('The newest render has clipped framing.')
                next_steps.append('Reframe and rerender the current build without overflow or depth clipping.')
            elif candidate_coverage['status'] in {'missing_reference', 'self_reference', 'camera_mismatch'}:
                findings.append('The newest render has no distinct, usable comparison target for its view.')
                next_steps.append('Choose a distinct matching view target; captured camera mismatches require aligned renders.')
        if not reviews:
            findings.append('The current build lacks a review against the current criteria and target.')
            next_steps.append('Run design_review on current views against their saved per-view targets.')
    else:
        coverage = [inspect_view(None, view, True)[0] for view in required]

    for row in coverage:
        if row['required'] and row['status'] != 'reviewed':
            findings.append('Required view ' + row['view'] + ': ' + row['status'])
            if row['status'] == 'not_visible':
                next_steps.append('For ' + row['view'] + ', supply a useful view or relevant visible criteria; not_visible does not establish acceptance.')
            elif row['status'] == 'missing_reference':
                next_steps.append('Select an actual ' + row['view'] + ' reference with design_update view_targets; another view is not inferred.')
            else:
                next_steps.append("Supply and review the current build's " + row['view'] + ' view against its matching target and camera capture.')
    if reviews:
        for review in reviews:
            physical_assessments = [item for item in review.get('criteria', [])
                                    if item.get('criterion_id') not in visible_ids]
            nonvisual_findings.extend(physical_assessments)
            for issue in review.get('issues', [])[:4]:
                if not isinstance(issue, dict) or not issue.get('observation'):
                    continue
                # A repeated nonvisual criterion is an evidence request, not a
                # visible defect that can be resolved by endless rerendering.
                if any(issue.get('observation') == item.get('observation')
                       or (issue.get('suggestion') and issue.get('suggestion') == item.get('suggestion'))
                       for item in physical_assessments):
                    continue
                revision_findings.append(dict(image_id=review.get('image_id'), view=review.get('view'),
                    issue_id=issue.get('issue_id') or issue_id(review, issue),
                    review_id=review.get('review_id'), artifact_revision=review.get('artifact_revision'),
                    observation=str(issue['observation'])[:400], suggestion=str(issue.get('suggestion', ''))[:400],
                    judgment_verified=False))
        if revision_findings:
            findings.append('The current visual review still reports unresolved visible issues.')
            next_steps = [('Within the supplied CAD constraints: ' if sources else '') + row['suggestion']
                          for row in revision_findings if row['suggestion']] + next_steps
        assessments = {}
        priority = {'not_visible': 0, 'met': 1, 'needs_work': 2}
        for review in sorted(reviews, key=lambda r: r.get('created', 0)):
            for item in review.get('criteria', []):
                # Each view already selected its latest applicable review. A
                # visible defect in any current view survives another angle's
                # pass; obscured details cannot erase visible evidence either.
                existing = assessments.get(item['criterion_id'])
                if (existing is None or priority.get(item['status'], -1)
                        >= priority.get(existing['status'], -1)):
                    assessments[item['criterion_id']] = item
        for criterion in visible_criteria:
            item = assessments.get(criterion['id'], {})
            if item.get('status') != 'met':
                findings.append(criterion['id'] + ': ' + criterion['requirement'] + ' — ' + item.get('status', 'not_reviewed'))
                if item.get('suggestion'):
                    next_steps.append(item['suggestion'])
        if not findings:
            next_steps.append('Run current geometry/tests and verify_project including the captured scene, exports and renders. Visual judgment alone does not verify the product.')
    reference = target_for_view(board, candidate.get('view') if candidate else None)
    parts, assemble_plan = part_files(board, image_dir) if board.get('components') else ([], None)
    if candidate and parts and not sources:
        # Re-meshing a one-image garment from its views comes before the reviewer's repair advice.
        next_steps[:0] = remesh_steps(parts, assemble_plan)[:2]
    cycle = revision_cycle(board, candidate, reviews, revision)
    from .design_pixels import compare_previous_render
    pixel_comparison = compare_previous_render(board, candidate, image_dir)
    if pixel_comparison:
        cycle['pixel_comparison'] = pixel_comparison
        if pixel_comparison['identical_display_pixels'] and findings:
            next_steps.insert(0, 'Latest and previous renders have identical decoded pixels and colour metadata. '
                              'If a visible change was intended, inspect the active camera, scene/render inputs and actual '
                              'saved output before another review. This does not mean scene geometry is unchanged.')
    if physical:
        before_count = len(cycle['issues'])
        cycle['issues'] = [row for row in cycle['issues']
                           if (not row.get('criterion_id') or row['criterion_id'] in visible_ids)
                           and not any(row.get('observation') == item.get('observation')
                                       or (row.get('suggestion') and row.get('suggestion') == item.get('suggestion'))
                                       for item in nonvisual_findings)]
        cycle['total_issues'] -= before_count - len(cycle['issues'])
    dependencies = dependency_state(board, candidate)
    if dependencies['status'] == 'stale':
        findings.append('The rendered assembly records superseded component mesh inputs.')
        next_steps.insert(0, 'Rebuild a new saved assembly revision with the selected component mesh hashes; '
                          'its recorded inputs differ from those selections. Preserve the old revision, then render and review the new one.')
    if cycle['unchanged_review_count'] and any(row['status'] not in {'resolved_by_review', 'not_reported_after_revision'}
                                              for row in cycle['issues']):
        next_steps.insert(1 if dependencies['status'] == 'stale' else 0,
                          'Repeated reviews of these saved scene/geometry bytes do not establish a revision. '
                          'Choose an unresolved issue, change and save a revision, then compare a new render; '
                          'read more only when a needed fact is missing.')
    if physical:
        next_steps.insert(0, 'Check geometry/source requirements using executed measurements of the current saved files. '
                          'Pixels cannot prove source preservation, dimensions or topology. Do not rerender or alter '
                          'required source geometry merely to resolve nonvisual uncertainty; verify_project checks source evidence separately.')
    scene = next((row for row in (candidate or {}).get('source', {}).get('artifacts', [])
                  if row.get('area') == 'data' and str(row.get('path', '')).lower().endswith('.blend')), None)
    source_checks = [dict(operation='blender_inspect', path=scene['path'], source_path=source['path'],
                         source_sha256=source['sha256']) for source in sources
                     if source.get('role') == 'required_cell'] if scene else []
    if source_checks:
        next_steps[0] = ('Reuse a successful source-check activity for these same scene/source hashes in verify_project; '
                         'this visual summary does not query executed receipts. If missing, mini_task ' +
                         json.dumps(source_checks[0], separators=(',', ':')) +
                         '. Check each required source once per changed scene/source; pixels cannot prove preservation.')
    return dict(ready=not findings, ready_for_file_verification=not findings,
                geometry_requirements=physical, geometry_verified=False, source_geometry=deepcopy(sources),
                **({'source_check_requests': source_checks, 'source_check_scene_sha256': scene.get('sha256')}
                   if source_checks else {}),
                blockers=findings, objective_revision=revision, concept_prerequisite=concept,
                revision_cycle=cycle, dependency_state=dependencies,
                **({'pixel_comparison': pixel_comparison} if pixel_comparison else {}),
                **({'parts': parts} if parts else {}), **({'assemble_plan': assemble_plan} if assemble_plan else {}),
                review_id=hashlib.sha256(json.dumps(reviews, sort_keys=True).encode()).hexdigest() if reviews else None,
                image_id=candidate['id'] if candidate else None, reference_id=reference['id'] if reference else None,
                evidence=evidence, next_steps=next_steps[:5],
                criteria=criteria, required_views=required, view_coverage=coverage,
                revision_findings=revision_findings[:12], judgment_verified=False,
                scope='visible_criteria_review_with_captured_artifact_hashes',
                note='Ready means visual review is ready for separate file verification, not physical acceptance. '
                     'Repair observed visual mismatches within the supplied CAD constraints; uncertainty needs the right evidence. '
                     'Missing view targets remain unknown; labels alone establish no camera calibration. '
                     'Captured hashes associate files with this snapshot; they do not independently prove render provenance or geometry correctness.')
