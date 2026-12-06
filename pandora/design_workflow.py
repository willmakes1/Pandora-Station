"""Execute registered visual-history operations using scoped local adapters."""
import hashlib
import json
from copy import deepcopy
from pathlib import Path
import time

from .design_history import DesignHistory, LOCK, MAX_IMAGE_BYTES, generated_bytes
from .design_subject import (clean_purpose, framed_prompt, review_framing, generation_reference,
                             master_review_revision, part_review_revision, clean_visual_prompt, clean_negative_prompt)
from .visual_review_contract import REVIEW_CONTRACT_ID, CONCEPT_CRITERIA, VISIBLE_ANATOMY_GUIDE, current_review, contract_for_stage


def review_registered_artifact(params, *, controller, files, session_id, cancel, check, request_id=None, history=None):
    """Keep a generic render review connected to its exact registered project.

    This is the same requested visual review, with the project's saved target
    pixels and criteria. It authors no geometry and infers no camera angle or
    associated scene files. Unrelated images keep the ordinary review path.
    """
    from pathlib import PurePosixPath
    from .artifact_review import review_artifact
    from .design_prerequisites import history_for
    from .design_quality import (target_for_view, criteria_rows, objective_revision,
                                 camera_alignment, view_revision)
    memory = getattr(controller, 'memory', None)
    if history is None:
        if memory is None or not (hasattr(memory, '_owned_data_root') or hasattr(memory, 'path')):
            return review_artifact(params, controller=controller, files=files,
                session_id=session_id, cancel=cancel, check=check)
        history = history_for(memory)
        history.budget = getattr(controller, 'storage', None)
    known = {row['id'] for row in history.list()}
    projects = list(dict.fromkeys(part for part in PurePosixPath(params['path']).parts if part in known))
    if len(projects) != 1:
        return review_artifact(params, controller=controller, files=files,
            session_id=session_id, cancel=cancel, check=check)
    project = projects[0]
    board = history.read(project)
    check()
    size, body = files.read(session_id, 'data', params['path'], maximum=MAX_IMAGE_BYTES)
    if type(size) is not int or not 0 < size == len(body) <= MAX_IMAGE_BYTES:
        raise ValueError('Incomplete project render transfer; no visual review ran.')
    digest = hashlib.sha256(body).hexdigest()
    from .design_revision import preview_provenance
    provenance = preview_provenance(memory, session_id, params['path'], digest)
    existing = next((row for row in reversed(board['images']) if row.get('kind') == 'render'
        and row.get('sha256') == digest and row.get('source', {}).get('path') == params['path']
        and row.get('source', {}).get('session_id') == session_id), None)
    reference = target_for_view(board, (existing or {}).get('view'))
    semantic_fallback = reference is None
    if reference is None:
        reference = target_for_view(board)
    comparison = ({'label': reference['id'],
        'data': history.image_path(project, reference['id'], reference=True).read_bytes()}
        if reference is not None else None)
    alignment = camera_alignment(existing, reference)
    class Snapshot:
        def read(self, *args, **kwargs): return size, body
    goal = (review_framing(board, existing or {'kind': 'render'}) + board['goal']
            + '\nInspection focus (retain the saved project criteria): ' + params['goal'])
    result = review_artifact(dict(params, goal=goal[:4000]), controller=controller,
        files=Snapshot(), session_id=session_id, cancel=cancel, check=check,
        comparison=comparison, criteria=criteria_rows(board), view_context={
            'source_geometry': board.get('source_geometry', []),
            'view': (existing or {}).get('view'), 'reference_view': (reference or {}).get('view'),
            'camera_alignment': alignment,
            'capture_mode': (provenance or {}).get('capture_mode'),
            'capture_capabilities': (provenance or {}).get('capture_capabilities'),
            'scene_identity': (provenance or {}).get('scene_identity'),
            'reference_selection': 'semantic_concept_fallback' if semantic_fallback else 'saved_project_target',
            'note': 'No camera angle is inferred from a filename. A perspective concept cannot prove unseen sides or calibrated proportions.'})
    check()
    if cancel.is_set(): raise InterruptedError('Visual review cancelled before saving its design evidence.')
    # A goal/target edit while vision was running invalidates the comparison.
    revision = objective_revision(board)
    if objective_revision(history.read(project)) != revision:
        raise ValueError('The design objective changed during visual review; compare against the current target again.')
    source = {'kind': 'workspace', 'session_id': session_id, 'area': 'data', 'path': params['path'], 'artifacts': [],
              **(provenance or {})}
    # An earlier generic review may lack scene association. Preserve it and add
    # a new capture when an exact preview receipt now supplies that evidence.
    if existing and provenance and existing.get('source', {}).get('source_scene') != provenance['source_scene']:
        existing = None
    image = existing or history.add(project, body, source=source, kind='render',
        key='artifact-review:' + (request_id or hashlib.sha256((params['path']+digest+revision+
            str((provenance or {}).get('source_scene', {}).get('sha256', ''))).encode()).hexdigest()),
        notes='Actual image captured by review_artifact. Scene/output association and geometry still need separate verification.')
    review = dict(result['visual_review'], image_id=image['id'], source_sha256=digest,
        reference_id=reference['id'] if reference else None, created=time.time(),
        operation_key='artifact-review:' + (request_id or image['id']) + ':' + revision,
        objective_revision=revision, comparison=result.get('comparison'), view=image.get('view'),
        capture_mode=(provenance or {}).get('capture_mode'), capture_capabilities=(provenance or {}).get('capture_capabilities'),
        source_view_revision=view_revision(image),
        reference_view_revision=view_revision(reference) if reference else None, camera_alignment=alignment)
    history.add_review(project, image['id'], review)
    if memory is not None:
        from .project_verification import bind_design_project
        bind_design_project(memory, project)
    result.update(design_project=project, design_image_id=image['id'], design_quality=history.quality(project))
    result['note'] += (' The actual image and critique were retained with an exact saved preview receipt and scene hash.'
                       if provenance else ' The actual image and critique were retained in this project history; no scene/output files were inferred.')
    return result


def _review_image(params, *, history, controller, session_id, request_id, cancel, check):
    from .artifact_review import review_artifact
    from .design_quality import criteria_rows, objective_revision, target_for_view, view_revision, camera_alignment
    project, image_id = params['project'], params['image_id']
    board = history.read(project)
    row = history.entry(board, image_id)
    design_image = row.get('kind') in {'concept', 'reference'}
    stage = ('reference' if row.get('kind') == 'reference' else 'concept') if design_image else 'artifact'
    contract = contract_for_stage(stage)
    body = history.image_path(project, image_id, reference=True).read_bytes()
    reference = target_for_view(board, row.get('view'))
    if ((row.get('composition') or {}).get('component') if isinstance(row.get('composition'), dict) else None):
        reference = None      # A part is not compared with the whole-design target unless one is chosen.
    if 'reference_id' in params:
        reference = (history.entry(board, params['reference_id'])
                     if params['reference_id'] != 'none' else None)
    comparison = None
    if reference and reference['id'] != image_id:
        comparison = {'label':reference['id'],
                      'data':history.image_path(project, reference['id'], reference=True).read_bytes()}
    alignment = camera_alignment(row, reference)
    revision = objective_revision(board)
    source_revision, reference_revision = view_revision(row), view_revision(reference) if reference else None
    capture = {key: row.get('source', {}).get(key) for key in ('capture_mode', 'capture_capabilities')}
    if not design_image:
        capture['scene_identity'] = row.get('source', {}).get('scene_identity')
    source = row.get('source') or {}
    if (source.get('kind') == 'workspace' and source.get('area') == 'data'
            and (not capture['capture_capabilities'] or (not design_image and 'scene_identity' not in source))):
        # Old image records may predate capability receipts. Recover only by
        # exact session/path/image hash, never by a suggestive filename.
        from .design_revision import preview_provenance
        memory = getattr(controller, 'memory', None)
        if memory is not None:
            original = history.image_path(project, image_id, reference=False).read_bytes()
            original_digest = hashlib.sha256(original).hexdigest()
            if original_digest != row['sha256']:
                raise ValueError('Saved design image changed; no preview capability was inferred.')
            provenance = preview_provenance(memory, source.get('session_id'), source.get('path'), original_digest)
            if provenance:
                capture.update({key: provenance.get(key) for key in capture})
    settings = getattr(controller, 'settings', {})
    review_inputs = [contract, revision, source_revision, reference_revision,
        hashlib.sha256(body).hexdigest(),
        hashlib.sha256(comparison['data']).hexdigest() if comparison else None,
        reference.get('id') if reference else None, params.get('goal'), capture,
        {key:settings.get(key) for key in ('agent_model','agent_provider','agent_temperature',
                                         'agent_top_p','enable_thinking','agent_reasoning_budget')}]
    input_fingerprint = hashlib.sha256(json.dumps(review_inputs, sort_keys=True).encode()).hexdigest()
    if not params.get('force_review', False):
        cached = next((r for r in reversed(row.get('reviews', []))
                       if current_review(r) and r.get('input_fingerprint') == input_fingerprint), None)
        if cached:
            check()
            if cancel.is_set(): raise InterruptedError('Visual review cancelled.')
            return dict(cached, reused=True, no_new_evidence=True,
                reuse_note='Saved critique of identical image/goal/reference/model inputs; no new vision inference. '
                           'Act on its findings or change the relevant input. force_review=true requests a fresh critique.')
    operation_key = request_id+':'+hashlib.sha256(json.dumps([revision,source_revision,reference_revision,
        params.get('goal'),reference.get('id') if reference else None, capture], sort_keys=True).encode()).hexdigest()[:24]
    previous = next((r for r in row.get('reviews', []) if r.get('operation_key') == operation_key
                     and current_review(r)
                     and r.get('objective_revision') == revision
                     and r.get('source_view_revision') == source_revision
                     and r.get('reference_view_revision') == reference_revision), None)
    if previous:
        return previous
    class Snapshot:
        def read(self, *args, **kwargs): return len(body), body
    goal = review_framing(board, row) + board['goal']
    if params.get('goal'):
        goal += '\nInspection focus (retain the saved criteria): '+params['goal']
    saved_criteria = criteria_rows(board)
    # A picture can depict a design; it cannot establish that the actual avatar
    # was changed or that files, rigging, motion and geometry were verified.
    criteria = [dict(item) for item in CONCEPT_CRITERIA] if design_image else saved_criteria
    framing = None
    from .design_subject import image_component
    if image_component(row):
        facts = row['composition']
        # A part is judged on its own isolation; the whole-design criteria describe the assembly.
        framing = {'id': 'component_framing', 'requirement':
            f"The actual pixels show only the {facts['component']} ({facts.get('component_description', '')}) as one whole "
            'item, roughly front-on, fully visible on a plain background; no unrelated visible parts '
            'or whole finished design. For clothing the garment alone laid flat, on a hanger or holding its shape in '
            'midair meets this. '+VISIBLE_ANATOMY_GUIDE}
        criteria = []
    elif board.get('subject_type') == 'product' and row.get('kind') == 'concept' and row.get('purpose', 'modeling') == 'modeling':
        framing = {'id': 'product_framing', 'requirement':
            'The designed product is fully visible with a clear silhouette against a plain background, '
            'without unrelated visible clutter or cropped essential parts. '+VISIBLE_ANATOMY_GUIDE}
    elif row.get('kind') == 'concept' and row.get('purpose', 'modeling') == 'modeling':
        framing = {'id': 'modeling_master', 'requirement':
            'The intended subject is clearly and sufficiently visible for a common modeling reference. '
            'Isolate a discrete object/character from unrelated context; retain the full intended room/scene '
            'when that is the subject. No obstructing or misleading unrelated elements.'}
    if framing:
        # This call answers an observable input-usability question, not the full
        # completion brief. Fit/install language and unrelated quality criteria
        # previously primed an inferred wearer beneath opaque clothing.
        criteria = [framing]
        goal = (review_framing(board, row) + '\nSubject to inspect: '
                + str(board.get('subject') or board.get('title') or 'the depicted design')
                + '. Assess only visible isolation, whole-subject coverage and obstruction. '
                  'Do not assess hidden anatomy, fit to an avatar, rigging, installation, or saved files.')
    view_context = dict(view=row.get('view'), camera_alignment=alignment,
                        source_geometry=board.get('source_geometry', []),
                        **capture,
                        framing=row.get('source', {}).get('framing'),
                        purpose=row.get('purpose', 'modeling'), subject_type=board.get('subject_type', 'general'),
                        composition_intent=row.get('composition'),
                        master_reference=(row.get('generation') or {}).get('master_reference'),
                        reference_view=reference.get('view') if reference else None)
    # Is the candidate itself usable as modeling input? Ask this with only its
    # pixels. A wearer in another image cannot veto the candidate's framing.
    primary_comparison = None if framing else comparison
    primary_context = dict(view_context)
    if framing:
        primary_context.update(camera_alignment={'status':'not_applicable_single_image'},
                               reference_view=None, framing_scope='candidate_image_only')
    label = 'project '+project+', image '+image_id
    result = review_artifact({'operation':'review_artifact','path':image_id+'.jpg','goal':goal[:4000]},
        controller=controller, files=Snapshot(), session_id=session_id, cancel=cancel, check=check,
        comparison=primary_comparison, criteria=criteria, view_context=primary_context,
        review_stage=stage, candidate_label=label)
    framing_observation, comparative = None, None
    if framing:
        assessment = next((item for item in result['visual_review'].get('criteria', [])
                           if item.get('criterion_id') == framing['id']), {})
        framing_observation = dict(source='pandora.candidate_only_framing', review_contract=contract,
            image_id=image_id, source_sha256=row['sha256'], reviewed_image_sha256=hashlib.sha256(body).hexdigest(),
            comparison_supplied=False, judgment_verified=False, criterion=deepcopy(assessment))
        # Fidelity is advisory and separate. Inadequate candidate framing needs
        # no additional pair inference; never merge pair conclusions into the
        # independently observed isolation criterion above.
        if assessment.get('status') == 'met' and comparison is not None:
            compared = review_artifact({'operation':'review_artifact','path':image_id+'.jpg',
                'goal':('Compare the visible design features of candidate A with reference B. '
                        'Framing was assessed separately using A alone. B is the saved target design intent; '
                        'suggest options to bring A closer to B while preserving the brief, without demanding '
                        'exact pixel copying. Do not replace the selected target with A; a different target '
                        'requires a later explicit design selection. Neither picture proves that files exist '
                        'or the avatar was changed. Design brief: '+board['goal'])[:4000]},
                controller=controller, files=Snapshot(), session_id=session_id, cancel=cancel, check=check,
                comparison=comparison, criteria=[{'id':'concept_fidelity','requirement':
                    'Describe visible design differences and suggest changes to candidate A toward saved target B, '
                    'preserving the brief. Do not promote A as the new target without explicit design selection. '
                    'Do not reassess isolation or attribute the reference wearer to A.'}],
                view_context=view_context, review_stage='concept_comparison', candidate_label=label)
            comparative = dict(compared['visual_review'], reference_id=reference['id'],
                comparison=compared.get('comparison'), image_inputs=compared.get('image_inputs', []),
                scope='advisory_design_comparison_not_framing_acceptance', correctness_verified=False)
    review = dict(result['visual_review'], image_id=image_id, source_sha256=row['sha256'],
        reference_id=reference['id'] if primary_comparison or comparative else None, created=time.time(), operation_key=operation_key,
        objective_revision=revision, comparison=result.get('comparison'), view=row.get('view'),
        source_view_revision=source_revision, reference_view_revision=reference_revision, camera_alignment=alignment,
        master_review_revision=master_review_revision(board), input_fingerprint=input_fingerprint,
        **capture,
        review_contract=contract, review_stage=stage, image_inputs=result.get('image_inputs', []),
        **({'framing_observation':framing_observation} if framing_observation else {}),
        **({'comparative_review':comparative} if comparative else {}),
        **({'deferred_project_criteria':saved_criteria,
            'deferred_reason':'Project completion requires actual saved artifact, fit/movement and installation evidence; concept imagery cannot establish it.'}
           if design_image else {}),
        **({'requested_inspection_focus':params['goal'], 'focus_scope':'Retained request; not used to alter candidate-only framing requirements.'}
           if framing and params.get('goal') else {}),
        **({'part_review_revision': part_review_revision(board)} if image_component(row) else {}))
    check()
    history.add_review(project, image_id, review)
    return review


def execute(params, *, controller, files, session_id, request_id, cancel, check, history=None):
    memory = getattr(controller, 'memory', None)
    if history is None:
        from .owner_facts import catalog_root
        history = DesignHistory(catalog_root(memory)/'design_history' if memory is not None else None,
                                budget=getattr(controller,'storage',None))
    check()
    op, project = params['operation'], params.get('project')
    if op == 'design_search_references':
        from .design_references import search_references
        result = search_references(params, cancel=cancel, check=check)
    elif op == 'design_import_reference':
        from .design_references import import_reference
        result = import_reference(params, history=history, request_id=request_id, cancel=cancel, check=check)
    elif op == 'design_list':
        offset, limit = params.get('offset',0), params.get('limit',3)
        if project:
            result = history.describe(project,offset,limit)
            if controller is not None and hasattr(controller,'image_queue'):
                jobs = {r['id']:r['status'] for r in controller.image_queue.snapshot()['jobs']}
                for request in result['requests'].values():
                    if request.get('status')=='queued':
                        request['live_queue_status'] = jobs.get(request.get('queue_id'),'not_in_current_queue')
                        if request['live_queue_status']=='not_in_current_queue':
                            request['note']='No current queue entry; prior process may have stopped. Inspect images before explicitly retrying.'
        else:
            rows = history.list()
            result = dict(projects=rows[offset:offset+limit],total=len(rows),
                          next_offset=offset+limit if offset+limit<len(rows) else None)
    elif op == 'design_create':
        created = history.create(project,params['title'],params['goal'],criteria=params.get('criteria'),
                                 subject_type=params.get('subject_type', 'general'), subject=params.get('subject'))
        result = history.describe(project)
        if created.get('already_exists'):
            result.update(already_exists=True,
                creation_note='Existing project reused unchanged. Continue its design work; use design_update only if its goal needs revision.')
    elif op in {'design_add_image','design_add_render'}:
        if op == 'design_add_image':
            body = generated_bytes(params['generated_id'])
            source = {'kind':'generated','id':params['generated_id']}
            kind = 'concept'
        else:
            size, body = files.read(session_id,'data',params['path'],maximum=MAX_IMAGE_BYTES)
            if size != len(body) or size > MAX_IMAGE_BYTES: raise ValueError('Incomplete design image transfer.')
            if hashlib.sha256(body).hexdigest() != params['expected_sha256']:
                raise ValueError('Render hash changed; inspect the current file before adding it.')
            source = {'kind':'workspace','session_id':session_id,'area':'data','path':params['path']}
            from .design_views import capture_artifacts
            source['artifacts'] = capture_artifacts(params.get('artifact_paths', []), files=files,
                session_id=session_id, check=check, cancel=cancel)
            from .design_revision import preview_provenance
            provenance = preview_provenance(getattr(controller, 'memory', None), session_id,
                                            params['path'], hashlib.sha256(body).hexdigest())
            if provenance:
                # Keep the independently captured scene revision, even when
                # the caller omitted artifact_paths. Never bind a newer file
                # at the same path to pixels made from the previous revision.
                for artifact in provenance.get('artifacts', []):
                    same_path = [row for row in source['artifacts'] if row.get('path') == artifact.get('path')]
                    if any(row.get('sha256') != artifact.get('sha256') for row in same_path):
                        raise ValueError('A supplied scene changed since this preview. Capture a new preview of the current saved scene.')
                    if not same_path:
                        source['artifacts'].append(dict(artifact))
                source.update({key: value for key, value in provenance.items() if key != 'artifacts'})
            kind = 'render'
        check()
        result = {'image':history.add(project,body,source=source,kind=kind,key=request_id,
            **{k:params[k] for k in ('label','notes','parent_id','active','view','purpose') if k in params})}
        if op == 'design_add_render' and not source.get('artifacts'):
            result['artifact_binding'] = {'status': 'missing', 'geometry_verified': False,
                'next_step': 'Image saved, but no geometry revision is associated. Register this render with '
                    'artifact_paths containing its actual saved .blend and exports, or use a hash-checked blender_preview. '
                    'Do not rebuild geometry merely to supply missing history metadata.'}
    elif op == 'design_add_views':
        from .design_views import import_views
        result = import_views(params, history=history, files=files, session_id=session_id,
                              request_id=request_id, check=check, cancel=cancel)
    elif op == 'design_update':
        verified_sources = None
        if 'source_geometry' in params:
            from .design_contract import clean_source_geometry
            from .design_views import capture_artifacts
            sources = clean_source_geometry(params['source_geometry'])
            verified_sources = capture_artifacts([r['path'] for r in sources], files=files,
                session_id=session_id, check=check, cancel=cancel)
            actual = {r['path']:r['sha256'] for r in verified_sources}
            for source in sources:
                if actual[source['path']] != source['sha256']:
                    raise ValueError('Supplied geometry hash changed; inspect the actual source before binding: '+source['path'])
        history.update(params, verified_source_geometry=verified_sources); result = history.describe(project)
    elif op == 'design_remove':
        result = history.remove(project,params['image_id'])
    elif op in {'design_generate', 'design_generate_component'}:
        if controller is None or not hasattr(controller,'image_queue'):
            raise RuntimeError('Project concept generation needs the running image queue.')
        if hasattr(controller,'idle') and not controller.idle.engine.policy.allow_images:
            raise PermissionError('Image generation is disabled in the current activity policy.')
        with LOCK:
            board = history.read(project)
            previous = board['requests'].get(request_id)
            if previous:
                result = dict(previous,already_requested=True)
            else:
                purpose = clean_purpose(params.get('purpose', 'modeling'))
                component = None
                if op == 'design_generate_component':
                    from .design_subject import component_entry
                    component = component_entry(board, params['component'])
                reference_id, master = generation_reference(board, params)
                authored_prompt = clean_visual_prompt(board, params['prompt'])
                negative_prompt = clean_negative_prompt(params.get('negative_prompt', ''))
                if master:
                    authored_prompt = params['view'].replace('_', ' ') + ' view of the same design. ' + authored_prompt
                prompt, composition = framed_prompt(board, authored_prompt, purpose, component,
                    instruction_experiment=controller.settings.get('image_instruction_experiment', True) is not False)
                edit_source = command = None
                if component is not None:
                    from .design_subject import PERSON_EDIT_MODEL, image_component, person_edit_source, person_edit_prompt
                    from .image_runtime import MODEL_PROFILES
                    chosen = next((row for row in board['images'] if row['id'] == params.get('reference_id')), None)
                    if not Path(MODEL_PROFILES[PERSON_EDIT_MODEL]).is_file():
                        pass
                    elif chosen is not None and image_component(chosen) == component['name']:
                        # Harley chose one of this part's own images: her prompt is the edit command.
                        edit_source, command = chosen, authored_prompt
                    elif ('reference_id' not in params
                            and controller.settings.get('image_person_edit', True) is not False):
                        edit_source = person_edit_source(board, component)
                if edit_source is not None:
                    # The image becomes the reference; an instruction-editing model changes it.
                    reference_id, master = edit_source['id'], None
                    prompt, composition = person_edit_prompt(board, purpose, component, edit_source, command)
                prerequisite = history.concept_prerequisite(project)
                if (component is None and purpose == 'modeling' and prerequisite['required'] and not prerequisite['satisfied']
                        and prerequisite['reference_ids']):
                    if reference_id not in prerequisite['reference_ids']:
                        raise ValueError('Choose a supplied reference_id for the initial concept image. '
                            'Use design_list to inspect the available references; active/none cannot silently skip them. '
                            'Available IDs: ' + ', '.join(prerequisite['reference_ids'][:12]))
                references = [str(history.image_path(project,reference_id,reference=True))] if reference_id else []
                # Runtime settings are snapshotted; GUI persona references are never inherited.
                settings = dict(controller.settings)
                request = dict(project=project,key=request_id,reference_id=reference_id,
                               purpose=purpose,composition=composition,negative_prompt=negative_prompt)
                if not master:
                    # A fixed seed redraws the same picture for a repeated prompt and keeps the same
                    # layout across rewordings. Each project request gets its own reproducible seed;
                    # named master views keep the configured seed.
                    base = settings.get('image_seed', 0)
                    base = base if type(base) is int and 0 <= base < 2**31 else 0
                    settings['image_seed'] = request['seed'] = (base + 7919 * len(board['requests'])) % (2**31 - 1)
                if master: request['master_reference'] = master
                if 'view' in params: request['view'] = params['view']
                if edit_source is not None:
                    from .design_subject import PERSON_EDIT_MODEL
                    request['edit_of'] = edit_source['id']
                    settings.update(image_model=PERSON_EDIT_MODEL, image_steps=4, image_guidance=1.0)
                settings.update(image_reference_paths=references,_design_request=request)
                request['durable_queue'] = getattr(controller.image_queue, 'path', None) is not None
                check()
                receipt = controller.image_queue.enqueue(prompt,settings,fullscreen=False,
                    history=[],source='design_project',compose_prompt=False,
                    session_id=controller.memory_session_id,design=request)
                result = history.request(project,request_id,status='queued',queue_id=receipt['id'],
                    durable_queue=request['durable_queue'],
                    reference_id=reference_id,prompt=params['prompt'],generation_prompt=prompt,
                    purpose=purpose,composition=composition,view=params.get('view'),negative_prompt=negative_prompt,
                    **({'master_reference':master} if master else {}),
                    **({'seed':request['seed']} if 'seed' in request else {}),
                    **({'edit_of':edit_source['id'], 'image_model':settings['image_model'],
                        'note':(f"Edit of {edit_source['id']} with FLUX.2 klein using your prompt as the instruction."
                                if command is not None else
                                f"Automatic edit: {edit_source['id']} failed review with a person in it, so this attempt "
                                'asks FLUX.2 klein to edit that image with the command in generation_prompt. Review the '
                                'result as usual; if it fails, the next attempt draws a new image from your prompt.')}
                       if edit_source is not None else {}),
                    **({'component':component['name']} if component else {}))
                controller.emit('design_image_queued')
    elif op == 'design_edit_image':
        # A second, instruction-editing model cleans up a saved image (owner-requested 2026-12-01).
        if controller is None or not hasattr(controller,'image_queue'):
            raise RuntimeError('Project image editing needs the running image queue.')
        if hasattr(controller,'idle') and not controller.idle.engine.policy.allow_images:
            raise PermissionError('Image generation is disabled in the current activity policy.')
        from .design_subject import PERSON_EDIT_MODEL, edit_composition, image_component
        from .image_runtime import MODEL_PROFILES
        if not Path(MODEL_PROFILES[PERSON_EDIT_MODEL]).is_file():
            raise RuntimeError('The FLUX.2 klein editing model is not installed, so saved images cannot be edited. '
                               'Use design_generate (or design_generate_component) for a new image instead.')
        with LOCK:
            board = history.read(project)
            previous = board['requests'].get(request_id)
            if previous:
                result = dict(previous,already_requested=True)
            else:
                source = history.entry(board, params['image_id'])
                if source.get('kind') not in {'concept', 'reference'}:
                    raise ValueError('design_edit_image edits generated concepts and imported references. Change a render '
                                     'in Blender and render it again instead. No image was queued.')
                instruction = clean_visual_prompt(board, params['prompt'])
                facts = edit_composition(board, source)
                purpose = source.get('purpose', 'modeling') if source.get('kind') == 'concept' else 'modeling'
                settings = dict(controller.settings)
                request = dict(project=project,key=request_id,reference_id=source['id'],purpose=purpose,
                               composition=facts,negative_prompt='',edit_of=source['id'])
                request['durable_queue'] = getattr(controller.image_queue, 'path', None) is not None
                if source.get('view'): request['view'] = source['view']
                base = settings.get('image_seed', 0)
                base = base if type(base) is int and 0 <= base < 2**31 else 0
                request['seed'] = (base + 7919 * len(board['requests'])) % (2**31 - 1)
                settings.update(image_model=PERSON_EDIT_MODEL, image_steps=4, image_guidance=1.0, image_seed=request['seed'],
                                image_reference_paths=[str(history.image_path(project, source['id'], reference=True))],
                                _design_request=request)
                check()
                receipt = controller.image_queue.enqueue(instruction,settings,fullscreen=False,
                    history=[],source='design_project',compose_prompt=False,
                    session_id=controller.memory_session_id,design=request)
                component = image_component(source)
                result = history.request(project,request_id,status='queued',queue_id=receipt['id'],
                    durable_queue=request['durable_queue'],
                    reference_id=source['id'],prompt=params['prompt'],generation_prompt=instruction,purpose=purpose,
                    composition=facts,view=source.get('view'),negative_prompt='',seed=request['seed'],
                    edit_of=source['id'],image_model=PERSON_EDIT_MODEL,
                    note=(f"FLUX.2 klein is editing {source['id']} with your instruction; the result is saved as a new image. "
                          'Review it with design_review before using it.'),
                    **({'component':component} if component else {}))
                controller.emit('design_image_queued')
    elif op == 'design_generate_views':
        # Front, left, back and right images of one part for the multi-view mesh model (owner design 2026-12-01).
        result = queue_view_set(params, controller=controller, history=history, request_id=request_id, check=check)
    elif op == 'design_review':
        review = _review_image(params, history=history, controller=controller, session_id=session_id,
                               request_id=request_id, cancel=cancel, check=check)
        result = {'review':review,'image_id':params['image_id'],'quality':history.quality(project)}
    elif op == 'design_review_views':
        from .design_contract import clean_views
        from .design_quality import quality_summary, objective_revision
        board = history.read(project)
        quality = quality_summary(board)
        selected = clean_views(params['views']) if 'views' in params else (
            board.get('required_views') or list(dict.fromkeys(r['view'] for r in quality['view_coverage'] if r['image_id'])))
        if not selected:
            raise ValueError('Save named render views before reviewing them; choose required_views or views.')
        if 'unspecified' in selected:
            raise ValueError('This build has unlabelled renders; use design_review or import named views first.')
        coverage = {r['view']:r for r in quality['view_coverage']}
        reviews, skipped = [], []
        for view in selected:
            check()
            if cancel.is_set(): raise InterruptedError('View review cancelled; completed reviews remain saved.')
            current = quality_summary(history.read(project))
            if (current['objective_revision'] != objective_revision(board)
                    or current['image_id'] != quality['image_id']):
                raise ValueError('The goal or current build changed during view review; resume from the new current build.')
            row = coverage.get(view)
            if not row or not row.get('image_id') or row['status'] in {
                    'missing_reference','self_reference','camera_mismatch','framing_overflow'}:
                skipped.append(dict(view=view, reason=row['status'] if row else 'missing_render'))
                continue
            review = _review_image(dict(project=project,image_id=row['image_id']), history=history,
                controller=controller, session_id=session_id, request_id=request_id+':'+view,
                cancel=cancel, check=check)
            reviews.append(dict(view=view, image_id=row['image_id'], review=review))
        result = dict(reviews=reviews, skipped=skipped, quality=history.quality(project),
                      note='Per-view visual judgments only. Repair the named differences, rerender the saved build with its fixed camera rig, then review again.')
    elif op == 'design_export':
        row = history.entry(history.read(project),params['image_id'])
        path = history.image_path(project,params['image_id'])
        with path.open('rb') as source:
            result = files.upload(session_id,source,name=project+'-'+path.name,size=row['bytes'],
                sha256=row['sha256'],request_id=request_id,cancel=cancel,check=check)
        if result.get('ok') is False: raise RuntimeError('Project image export failed.')
    elif op == 'design_generate_mesh':
        from .design_mesh import generate_mesh
        result = generate_mesh(params, controller=controller, history=history, files=files, session_id=session_id,
                               request_id=request_id, cancel=cancel, check=check)
    else: raise ValueError('Unknown design operation.')
    if memory is not None and op in {'design_create','design_generate','design_add_render','design_add_views'}:
        from .project_verification import bind_design_project
        bind_design_project(memory, project)
    receipt = dict(ok=True,operation=op,project=project,**{'result':result},
                   execution_scope='local_project_design_history',correctness_verified=False)
    if op=='design_generate' and result.get('status')=='queued':
        receipt['_design_queue_handoff'] = {'project':project,'queue_id':result['queue_id']}
    return receipt


def _view_settings(controller, history, project, reference_ids, request, seed):
    """Image settings for one multi-view set image: FLUX.2 klein edit at the owner's view size."""
    from .design_subject import PERSON_EDIT_MODEL
    chain = request.get('view_chain') or {}
    settings = dict(chain.get('generation_settings') or controller.settings)
    size = settings.get('mesh_view_size', 768)
    size = size if size in (512, 768, 1024) else 768
    settings.update(image_model=PERSON_EDIT_MODEL, image_steps=4, image_guidance=1.0, image_seed=seed,
                    image_width=size, image_height=size, _design_request=request,
                    image_reference_paths=[str(history.image_path(project, rid, reference=True)) for rid in reference_ids])
    return settings


def queue_view_image(controller, history, project, chain, angle, stage, reference_ids, follow_up=False):
    """Queue one image of a multi-view set; returns its request key, or None when the set already has it.
    follow_up: queued by the set itself after one of its images finished (never refused by the queue cap)."""
    from .design_subject import PERSON_EDIT_MODEL, component_entry, composition, view_prompt
    key = f"{chain['root']}:{angle}:{stage}"
    with LOCK:
        board = history.read(project)
        if controller.image_queue.chain_cancelled(project, chain['root']):
            return None
        if key in board['requests']:
            return None
        component = dict(chain.get('component_spec') or component_entry(board, chain['component']))
        prompt = view_prompt(component, angle, stage, chain['green_form'])
        facts = dict(chain.get('composition') or composition(board, 'modeling', component))
        facts.update(view_set=chain['set'], view_angle=angle, view_stage=stage, view_source=chain['source'],
                     view_references=list(reference_ids), green_form=chain['green_form'], edit_model=PERSON_EDIT_MODEL)
        base = (chain.get('generation_settings') or controller.settings).get('image_seed', 0)
        base = base if type(base) is int and 0 <= base < 2**31 else 0
        seed = (base + int(hashlib.sha256(key.encode('utf8')).hexdigest()[:8], 16)) % (2**31 - 1)
        request = dict(project=project, key=key, reference_id=reference_ids[0], purpose='modeling', composition=facts,
                       negative_prompt='', seed=seed, view_chain=dict(chain, angle=angle, stage=stage))
        durable = getattr(controller.image_queue, 'path', None) is not None
        request['durable_queue'] = durable
        settings = _view_settings(controller, history, project, reference_ids, request, seed)
        receipt = controller.image_queue.enqueue(prompt, settings, fullscreen=False, history=[], source='design_project',
                                                 compose_prompt=False, session_id=controller.memory_session_id, design=request,
                                                 follow_up=follow_up)
        history.request(project, key, status='queued', queue_id=receipt['id'], reference_id=reference_ids[0],
                        prompt=prompt, generation_prompt=prompt, purpose='modeling', composition=facts,
                        negative_prompt='', seed=seed, image_model=PERSON_EDIT_MODEL, component=component['name'],
                        view_set=chain['set'], view_angle=angle, view_stage=stage,
                        durable_queue=durable, view_chain=request['view_chain'])
    controller.emit('design_image_queued')
    return key


def queue_view_set(params, *, controller, history, request_id, check):
    """design_generate_views: start a multi-view set of one declared part; later images follow automatically."""
    if controller is None or not hasattr(controller, 'image_queue'):
        raise RuntimeError('Multi-view images need the running image queue.')
    if hasattr(controller, 'idle') and not controller.idle.engine.policy.allow_images:
        raise PermissionError('Image generation is disabled in the current activity policy.')
    from .design_subject import (PERSON_EDIT_MODEL, VIEW_ANGLES, component_entry, image_component, uses_green_form,
                                 view_set_facts, composition as subject_composition)
    from .image_runtime import MODEL_PROFILES
    if not Path(MODEL_PROFILES[PERSON_EDIT_MODEL]).is_file():
        raise RuntimeError('Multi-view images are made with the FLUX.2 klein editing model, which is not installed. '
                           'design_generate_mesh still meshes the part from its one approved image.')
    project = params['project']
    board = history.read(project)
    earlier = [row for key, row in board['requests'].items() if key.startswith(request_id + ':')]
    if earlier:
        return {'already_requested': True, 'view_set': earlier[0].get('view_set'),
                'component': earlier[0].get('component')}
    component = component_entry(board, params['component'])
    if 'image_id' in params:
        source = history.entry(board, params['image_id'])
        if image_component(source) != component['name'] or view_set_facts(source):
            raise ValueError(f"Image {params['image_id']} is not one of {component['name']}'s own part images. "
                             'No image was queued.')
        source_id = source['id']
    else:
        from .design_mesh import _component_image
        source_id = _component_image(board, component['name'])
    angles = params.get('views') or list(VIEW_ANGLES)
    unknown = [angle for angle in angles if angle not in VIEW_ANGLES]
    if unknown:
        raise ValueError('views are front, left, back and right (the multi-view mesh model\'s four views); not '
                         + ', '.join(unknown) + '. No image was queued.')
    green = uses_green_form(component, controller.settings)
    angles = [angle for angle in VIEW_ANGLES if angle in angles or (green and angle == 'front')]
    if len([angle for angle in angles if angle != 'front']) < 1:
        raise ValueError('Ask for at least one of left, back or right; the front alone is the approved image. '
                         'No image was queued.')
    view_set = 'views-' + time.strftime('%Y%m%dT%H%M%S', time.gmtime()) + '-' + request_id.replace('-', '')[:6]
    chain = {'set': view_set, 'root': request_id, 'component': component['name'], 'source': source_id,
             'green_form': green, 'angles': angles,
             'component_spec': dict(component), 'composition': deepcopy(subject_composition(board, 'modeling', component)),
             'generation_settings': {key: value for key, value in controller.settings.items()
                 if key.startswith(('image_', 'mesh_view_')) or key.endswith('_gpu_device')}}
    check()
    if green:
        queued = [queue_view_image(controller, history, project, chain, 'front', 'dress', [source_id])]
        total = 2 * len(angles)
        note = (f'FLUX.2 klein first dresses a flat green form in {source_id} (front view), then turns it to the '
                f"{', '.join(angle for angle in angles if angle != 'front')} and removes the form from every view, "
                f'automatically: {total} images, saved to this project as they finish. Clean views show the garment '
                'filled out as worn.')
    else:
        queued = [queue_view_image(controller, history, project, chain, angle, 'clean', [source_id])
                  for angle in angles if angle != 'front']
        total = len(queued)
        note = (f'FLUX.2 klein turns {source_id} to the {", ".join(angle for angle in angles if angle != "front")} '
                f'({total} images); the approved image is the front view.')
    note += (f" When design_list shows {component['name']}'s views finished (its next_step), run design_generate_mesh "
             f"component={component['name']}: Hunyuan3D-2mv meshes all clean views. A view that still shows green is "
             'left out; reviewing each view is optional.')
    return {'status': 'queued', 'view_set': view_set, 'component': component['name'], 'source_image_id': source_id,
            'views': angles, 'green_form': green, 'queued_now': [key for key in queued if key],
            'images_expected': total, 'image_model': PERSON_EDIT_MODEL, 'note': note}


def continue_view_set(controller, history, project, chain, image_id):
    """After a 'dress' image finishes, queue its cleaned copy (and, after the front, the other dressed views)."""
    angle, stage = chain['angle'], chain['stage']
    base = {key: value for key, value in chain.items() if key not in ('angle', 'stage')}
    if stage != 'dress':
        return []
    queued = [queue_view_image(controller, history, project, base, angle, 'clean', [image_id], follow_up=True)]
    if angle == 'front':
        for other in base['angles']:
            if other != 'front':
                queued.append(queue_view_image(controller, history, project, base, other, 'dress',
                                               [image_id, base['source']], follow_up=True))
    return queued


def finish_generation(settings, result, *, budget=None, controller=None):
    request = settings.get('_design_request')
    queue = getattr(controller, 'image_queue', None)
    queue_id = (settings.get('_image_queue_receipt') or {}).get('id')
    if queue is not None and queue_id:
        queue.record_result(queue_id, result)
    if not request: return
    from pathlib import Path
    history = DesignHistory(budget=budget)
    identifier = Path(result['path']).stem
    body = generated_bytes(identifier)
    entry = history.add(request['project'],body,source={'kind':'generated','id':identifier},
        kind='concept',parent_id=request['reference_id'],key=request['key'],
        view=request.get('view'),purpose=request.get('purpose','modeling'),
        notes=('Generated presentation; not a modeling target or CAD evidence.' if request.get('purpose') == 'presentation'
               else 'Generated modeling concept; review actual framing and validate CAD/code separately.'))
    history.request(request['project'],request['key'],status='completed',image_id=entry['id'],generated_id=identifier)
    result['metadata']['design_project'] = request['project']
    result['metadata']['design_image_id'] = entry['id']
    result['metadata']['design_purpose'] = entry.get('purpose', 'modeling')
    result['metadata']['design_composition'] = entry.get('composition')
    chain = request.get('view_chain')
    if (chain and controller is not None and not getattr(queue, '_suspended', False)
            and not getattr(controller, '_closed', False) and not getattr(controller, '_deactivation', None)):
        # A multi-view set continues on its own: the next images are queued as each one finishes.
        try:
            continue_view_set(controller, history, request['project'], chain, entry['id'])
        except Exception as exc:
            history.request(request['project'], request['key'], view_chain_error=str(exc)[:300])


def finish_failed(settings, reason, *, budget=None, controller=None):
    request = settings.get('_design_request')
    if request:
        queue = getattr(controller, 'image_queue', None)
        if (getattr(queue, '_suspended', False) or getattr(controller, '_closed', False)
                or getattr(controller, '_deactivation', None)):
            # Shutdown interrupts computation, not the admitted design stage.
            return
        from .image_queue import ImageQueue
        key = ImageQueue.design_key(request)
        row = next((r for r in queue.saved_items() if r.get('idempotency_key') == key), None) if queue else None
        status = 'cancelled' if row and row['status'] == 'cancelled' else 'failed'
        DesignHistory(budget=budget).request(request['project'],request['key'],status=status,error=str(reason)[:400])


def sync_cancelled_design_jobs(queue, *, budget=None, history=None):
    history = history or DesignHistory(budget=budget)
    known = {row['id'] for row in history.list()}
    for job in queue.saved_items():
        request = job.get('design') or {}
        if job['status'] != 'cancelled' or request.get('project') not in known:
            continue
        board = history.read(request['project'])
        prior = board.get('requests', {}).get(request['key'], {})
        if prior.get('status') not in {'cancelled', 'completed'}:
            history.request(request['project'], request['key'], status='cancelled', durable_queue=True)


def sync_failed_design_job(job, *, budget=None, history=None):
    request = job.get('design')
    if request and job['status'] == 'failed':
        history = history or DesignHistory(budget=budget)
        history.request(request['project'], request['key'], status='failed', durable_queue=True,
                        error=job.get('progress', 'Image stage failed.'))


def _recover_saved_outputs(queue, output_dir):
    """Read host-created sidecars once, matching queue ID and actual image hash."""
    expected = {row['id']: row for row in queue.saved_items() if row['status'] in {'queued', 'preparing', 'running', 'failed'}}
    found = {}
    if not expected:
        return found
    for sidecar in Path(output_dir).glob('*.json'):
        try:
            if sidecar.is_symlink() or sidecar.stat().st_size > 1024 * 1024:
                continue
            metadata = json.loads(sidecar.read_text('utf8'))
            if not isinstance(metadata, dict):
                continue
            link = metadata.get('image_queue_receipt') or {}
            if not isinstance(link, dict):
                continue
            row = expected.get(link.get('id'))
            if row is None:
                continue
            design = row.get('design') or {}
            admitted = {'id': row['id'], **({'design_project': design['project'], 'design_key': design['key']}
                if queue.design_key(design) else {})}
            if row.get('request_sha256'):
                admitted['request_sha256'] = row['request_sha256']
            if link != admitted:
                continue
            path = sidecar.with_suffix('.png')
            if path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_IMAGE_BYTES:
                continue
            with path.open('rb') as stream:
                digest = hashlib.file_digest(stream, 'sha256').hexdigest()
            if digest != metadata.get('image_sha256'):
                continue
            if row['id'] in found:
                raise ValueError('Multiple saved outputs claim one image job; inspect the saved results before retrying.')
            found[row['id']] = {'path': str(path), 'metadata': metadata}
        except (OSError, json.JSONDecodeError, TypeError):
            continue
    return found


def recover_design_jobs(controller, *, history=None, output_dir=None):
    """Reconcile admitted snapshots and committed images; never ask a model to replay work."""
    from .image_queue import ACTIVE
    from .image_runtime import OUTPUT_DIR
    queue = controller.image_queue
    history = history or DesignHistory(budget=getattr(controller, 'storage', None))
    outputs = _recover_saved_outputs(queue, output_dir or OUTPUT_DIR)
    recovered = []
    restored_sets = set()
    for job in queue.saved_items():
        request = job.get('design')
        if not isinstance(request, dict):
            result = outputs.get(job['id'])
            if result:
                queue.complete_saved(job['id'], result['path'])
            continue
        project, key = request['project'], request['key']
        try:
            board = history.read(project)
        except ValueError:
            if job['status'] in ACTIVE:
                queue.update(job['id'], 'failed', progress='Design project no longer exists; no image was generated.')
            continue
        entry = next((row for row in board['images'] if row.get('operation_key') == key), None)
        if job['status'] == 'cancelled':
            if not entry and (board.get('requests', {}).get(key) or {}).get('status') != 'cancelled':
                history.request(project, key, status='cancelled', durable_queue=True)
            continue
        previous = board.get('requests', {}).get(key) or {}
        chain = request.get('view_chain') or {}
        set_key = (project, chain.get('root'))
        if (chain and not chain.get('green_form') and set_key not in restored_sets
                and not queue.chain_cancelled(project, chain['root'])):
            # Non-garment sets admit several independent initial views. A
            # crash between those admissions must not silently drop the rest.
            restored_sets.add(set_key)
            for angle in chain['angles']:
                if angle != 'front':
                    queue_view_image(controller, history, project, chain, angle, 'clean',
                                     [chain['source']], follow_up=True)
        if not previous:
            # Crash after durable enqueue and before history.request: recreate
            # only the metadata from that exact admitted immutable snapshot.
            facts = request.get('composition') or {}
            chain = request.get('view_chain') or {}
            history.request(project, key, status='queued', queue_id=job['id'], durable_queue=True,
                reference_id=request.get('reference_id'), purpose=request.get('purpose', 'modeling'),
                prompt=job['prompt'], generation_prompt=job['prompt'], composition=facts,
                seed=request.get('seed'), negative_prompt=request.get('negative_prompt', ''),
                view=request.get('view'), view_chain=request.get('view_chain'),
                **({k: chain[v] for k, v in (('component', 'component'), ('view_set', 'set'),
                    ('view_angle', 'angle'), ('view_stage', 'stage')) if v in chain}))
        if entry is None and job['id'] in outputs:
            result = outputs[job['id']]
            # finish_generation is idempotent by the host operation key, but
            # use this history explicitly (isolated tests/recovery stores too).
            identifier = Path(result['path']).stem
            if previous.get('status') != 'queued':
                history.request(project, key, status='queued', queue_id=job['id'], durable_queue=True)
            entry = history.add(project, Path(result['path']).read_bytes(), source={'kind': 'generated', 'id': identifier},
                kind='concept', parent_id=request.get('reference_id'), key=key,
                view=request.get('view'), purpose=request.get('purpose', 'modeling'))
        if entry is not None:
            history.image_path(project, entry['id'])  # Verify immutable saved bytes before claiming completion.
            if previous.get('status') != 'completed' or previous.get('image_id') != entry['id']:
                history.request(project, key, status='completed', image_id=entry['id'], durable_queue=True,
                                generated_id=(entry.get('source') or {}).get('id'))
            chain = request.get('view_chain')
            if chain and not queue.chain_cancelled(project, chain['root']):
                continue_view_set(controller, history, project, chain, entry['id'])
            queue.complete_saved(job['id'], job.get('path') or (outputs.get(job['id']) or {}).get('path') or
                                 str(history.image_path(project, entry['id'])))
            recovered.append(job['id'])
        elif job['status'] in ACTIVE:
            history.request(project, key, status='queued', queue_id=job['id'], durable_queue=True,
                            recovery_note='Admitted snapshot restored; unfinished computation will resume.')
        elif job['status'] == 'failed' and previous.get('status') != 'failed':
            history.request(project, key, status='failed', durable_queue=True, error=job.get('progress', 'Image stage failed.'))
        elif job['status'] == 'completed' and previous.get('status') != 'interrupted':
            history.request(project, key, status='interrupted', durable_queue=True,
                            recovery_note='Completed output was removed from this design history; request a new stage explicitly.')
    # A durable flag must not leave a missing job waiting forever after a manual
    # queue-file loss. Never reconstruct inference from unpinned current settings.
    keys = {queue.design_key(job.get('design')) for job in queue.saved_items()}
    for project in history.list():
        board = history.read(project['id'])
        for key, row in board.get('requests', {}).items():
            if (row.get('durable_queue') is True and row.get('status') == 'queued'
                    and queue.design_key({'project': project['id'], 'key': key}) not in keys):
                history.request(project['id'], key, status='interrupted', recovery_note='Saved queue job is unavailable; request a new stage explicitly.')
    return {'recovered_output_jobs': recovered}
