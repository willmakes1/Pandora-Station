"""design_generate_mesh: saved project images -> local Hunyuan3D untextured mesh.

Hunyuan3D-2mv (default) meshes a part from its multi-view set (front, left, back, right from
design_generate_views) or from one image; Hunyuan3D-2.1 uses one image. The mesh is a generated
starting shape, never verified geometry. Outputs are kept in the project's design history
(meshes/) and imported into sandbox /data so the existing Blender, geometry_check and review
tools can refine and test them.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import time
import uuid

NOTE = ('Generated untextured starting mesh from {sources}, not verified geometry. In sandbox Blender, '
        "body = harley_blender.import_mesh('{glb}', 'body', longest_side=<real longest size in mm>) imports it as one "
        'evenly scaled, centred and grounded object. Keep its proportions: scale evenly, never one axis at a time, '
        'and measure after import; the raw files are in model units about 2 across. parts lists separate bodies; for a '
        'pair or set, harley_blender.split_parts(body) gives one object per item, then size each with '
        'harley_blender.fit(item, longest=...). Render and compare with the concept, then refine, or regenerate '
        'with a different seed, steps, guidance, octree_resolution or a revised source image.')
# A killed reasoner's VRAM is returned by the driver shortly after its process exits.
RELEASE_WAIT_SECONDS = 30.


def _framing_review(board, row):
    """Latest current isolation review of this exact image: True met, False not met, None unreviewed."""
    from .design_subject import framing_verdict
    return framing_verdict(board, row)


def _source_candidates(board):
    """Name reviewed-passing and unreviewed isolated images so the next call can choose one."""
    passed, unreviewed = [], []
    from .design_subject import image_component
    for row in reversed(board.get('images', [])):
        if row.get('kind') != 'concept' or row.get('purpose', 'modeling') != 'modeling' or image_component(row):
            continue
        verdict, _ = _framing_review(board, row)
        (passed if verdict else unreviewed if verdict is None else []).append(row['id'])
    if passed:
        return (f'{passed[0]} passed its isolation review: run design_update target_image_id={passed[0]} '
                f'or pass image_id={passed[0]}.')
    if unreviewed:
        return f"Review {', '.join(unreviewed[:3])} with design_review first, then set the passing one as target_image_id."
    return 'Generate an isolated subject image (whole subject, plain background), review it, then set it as target_image_id.'


def check_mesh_source(board, image_id, *, explicit):
    """Hunyuan3D meshes everything visible, so a modeling concept must have passed its isolation review."""
    row = next((r for r in board.get('images', []) if r.get('id') == image_id), None)
    if row is None or row.get('kind') != 'concept' or row.get('purpose', 'modeling') != 'modeling':
        if explicit:
            return                       # an owner-chosen reference or render is used as given
        raise ValueError('This project has no reviewed isolated modeling target yet. ' + _source_candidates(board))
    verdict, observation = _framing_review(board, row)
    if verdict:
        return
    state = (f'failed its isolation review ({observation})' if verdict is False and observation else
             'failed its isolation review' if verdict is False else 'has no isolation review yet')
    raise ValueError(f'Image {image_id} {state}; Hunyuan3D would mesh everything in it, such as legs or background. '
                     + _source_candidates(board) + ' No mesh was generated and the GPU was not used.')


def mesh_runtime(controller):
    runtime = getattr(controller, 'mesh_runtime', None)
    if runtime is None:
        from .hunyuan3d_runtime import MeshRuntime
        runtime = MeshRuntime()
        if controller is not None:
            controller.mesh_runtime = runtime
    return runtime


def _free_mib(selector):
    from .gpu_devices import memory_snapshot
    return memory_snapshot(selector, role='mesh')['free'] // (1024 * 1024)


def _wait_for_free(device, needed, released, check):
    free = _free_mib(device['uuid'])
    deadline = time.monotonic() + (RELEASE_WAIT_SECONDS if released else 0)
    while free < needed and time.monotonic() < deadline:
        time.sleep(.5)
        check()
        free = _free_mib(device['uuid'])
    return free


@contextmanager
def gpu_handoff(controller, settings, plan, check):
    """Lend the mesh GPU: release a resident reasoner/image model sharing it, then restore lazily.

    The cached llama server lease is held for the whole job, so no reasoning request can
    reload weights onto the lent GPU; the next request reloads them (about 16 s on the 3060).
    """
    if plan['mode'] == 'cpu':
        yield None
        return
    from .compute_policy import devices_share_gpu
    from .gpu_devices import resolve_gpu
    device = resolve_gpu(plan['gpu_selector'], role='mesh')
    scoped = dict(settings, mesh_gpu_device=device['uuid'])
    server = getattr(controller, 'cached_llama', None)
    held = released = False
    try:
        if devices_share_gpu(scoped, 'mesh', 'reasoning') and server is not None:
            while not server.lease.acquire(timeout=.2):
                check()
            held = True
            if hasattr(controller, '_release_cached_llama_gpu'):
                controller._release_cached_llama_gpu()
                released = True
            from .compute_policy import native_resides_on_gpu
            native = getattr(controller, 'native_agent', None)
            if native_resides_on_gpu(native):
                native.close()
                controller.resident_reasoning = None
                released = True
        if devices_share_gpu(scoped, 'mesh', 'image'):
            job = getattr(controller, 'image_job', None)
            if job is not None and job.is_alive():
                raise RuntimeError('An image render is using the mesh GPU; retry after it finishes.')
            if getattr(controller, 'image_runtime', None) is not None:
                controller.image_runtime.close()
                controller.image_runtime = None
                released = True
        check()
        free = _wait_for_free(device, plan['free_mib'], released, check)
        if free < plan['free_mib']:
            waited = f' after Pandora released its own models and waited {RELEASE_WAIT_SECONDS:.0f} s' if released else ''
            raise RuntimeError(f"{device['name']} has {free:,} MiB free{waited}; mesh_compute_mode={plan['mode']} needs about "
                               f"{plan['free_mib']:,} MiB, so another program is using that GPU. mesh_compute_mode is an "
                               'owner setting, not a tool argument; smaller steps, octree_resolution or face_limit do not '
                               'change this check. Report the blocker instead of retrying unchanged.')
        yield device
    finally:
        if held:
            server.lease.release()


def _component_image(board, name):
    """Newest image of a declared component that passed its isolation review."""
    from .design_subject import component_entry, part_images
    component_entry(board, name)
    rows = list(reversed(part_images(board, name)))
    for row in rows:
        verdict, _ = _framing_review(board, row)
        if verdict:
            return row['id']
    unreviewed = [r['id'] for r in rows if _framing_review(board, r)[0] is None]
    raise ValueError(f'Component {name!r} has no image that passed its isolation review. ' + (
        f"Review {', '.join(unreviewed[:3])} with design_review first." if unreviewed else
        'Generate one with design_generate_component, then review it.') + ' No mesh was generated and the GPU was not used.')


def _mesh_jobs(board, history, params):
    """(image_id, component) pairs to mesh; every source is checked before the GPU is touched."""
    from .design_subject import image_component
    if 'batch' in params:
        if 'image_id' in params or 'component' in params:
            raise ValueError('Use batch on its own, or image_id/component for one mesh.')
        return [(_component_image(board, name), name) for name in params['batch']]
    if 'component' in params:
        if 'image_id' in params:
            if image_component(history.entry(board, params['image_id'])) != params['component']:
                raise ValueError(f"Image {params['image_id']} is not an image of component {params['component']!r}.")
            check_mesh_source(board, params['image_id'], explicit=True)
            return [(params['image_id'], params['component'])]
        return [(_component_image(board, params['component']), params['component'])]
    image_id = params.get('image_id')
    explicit = image_id is not None
    if image_id is None:
        from .design_quality import target_id
        image_id = target_id(board)
        if image_id is None:
            raise ValueError('This project has no reviewed isolated modeling target yet. ' + _source_candidates(board))
    row = history.entry(board, image_id)                     # known project image
    check_mesh_source(board, image_id, explicit=explicit)
    return [(image_id, image_component(row))]


# A view counts as not cleaned when this share of its pixels is still the green form's colour.
GREEN_LIMIT = .004


def _view_inputs(board, history, project, component, image_id, image_path):
    """What one multi-view mesh job uses: {'inputs': {angle: path} or one path, 'views': {angle: image_id} used,
    'view_set': the set considered or None, 'set_views': that set's finished views, 'notes': [...]}.

    A part's newest multi-view set (design_generate_views) with a front and at least one more view is used;
    a view that still shows the green form is left out. Otherwise the approved image is the front view.
    """
    from .design_subject import green_share, view_sets
    notes = []
    single = {'inputs': image_path, 'views': {'front': image_id}, 'view_set': None, 'set_views': {}, 'notes': notes}
    sets = [row for row in view_sets(board, component) if len(row['views']) >= 2 and 'front' in row['views']] if component else []
    if not sets:
        return single
    chosen = sets[0]
    single.update(view_set=chosen['id'], set_views=dict(chosen['views']))
    if chosen['pending']:
        notes.append(f"Views {', '.join(chosen['pending'][:4])} were still generating, so this mesh used the finished ones.")
    source_green = 0.
    if chosen['green_form'] and chosen.get('source_id'):
        try:   # a green garment is not a leftover form
            source_green = green_share(history.image_path(project, chosen['source_id']))
        except (OSError, ValueError):
            source_green = 0.
    paths, used = {}, {}
    for angle, view_id in chosen['views'].items():
        path = history.image_path(project, view_id)                          # hash-verified saved pixels
        if chosen['green_form'] and source_green < .02:
            share = green_share(path)
            if share > GREEN_LIMIT:
                notes.append(f'The {angle} view ({view_id}) still shows the green form ({share:.1%} of its pixels), so it '
                             'was left out; design_edit_image it with "Remove the green mannequin completely." or run '
                             'design_generate_views again.')
                continue
        paths[angle], used[angle] = path, view_id
    if 'front' not in paths or len(paths) < 2:
        notes.append("Too few clean views remained, so this mesh used the part's approved image alone.")
        return single
    return dict(single, inputs=paths, views=used)


def generate_mesh(params, *, controller, history, files, session_id, request_id, cancel, check):
    from .hunyuan3d_contract import clean_params, compute_plan, mesh_model
    project = params['project']
    settings = dict(getattr(controller, 'settings', None) or {})
    board = history.read(project)
    jobs = _mesh_jobs(board, history, params)
    model = mesh_model(settings)
    status = model['status']
    options = clean_params(params, settings, model['family'])
    sources = []
    for image_id, component in jobs:
        image_path = history.image_path(project, image_id)                    # hash-verified saved pixels
        picked = (_view_inputs(board, history, project, component, image_id, image_path) if model['family'] == '2mv' else
                  {'inputs': image_path, 'views': {'front': image_id}, 'view_set': None, 'set_views': {}, 'notes': []})
        front = picked['inputs']['front'] if isinstance(picked['inputs'], dict) else picked['inputs']
        sources.append(dict(picked, image_id=picked['views']['front'], component=component,
                            image_sha256=hashlib.sha256(front.read_bytes()).hexdigest()))
    plan = compute_plan(settings, model['family'])
    plan.update(family=model['family'], variant=model['variant'], checkpoint=model['checkpoint'], config=model['config'])
    folder = history._path(project) / 'meshes'
    folder.mkdir(parents=True, exist_ok=True)
    last = [0.]

    def progress(text):
        # Throttled: per-step updates would otherwise refresh the GUI every second.
        now = time.monotonic()
        if text.startswith('Shape diffusion step') and now - last[0] < 5:
            return
        last[0] = now
        if controller is not None and hasattr(controller, 'emit'):
            controller.emit('idle_status', text='Mesh: ' + text)

    check()
    produced_rows, failed = [], []
    with history._allocation(64 * 1024 * 1024 * len(sources)) as growth:
        # One handoff for the whole batch: the shape model loads once and the reasoner reloads once.
        with gpu_handoff(controller, settings, plan, check) as device:
            runtime = mesh_runtime(controller)
            try:
                for source in sources:
                    mesh_id = 'mesh-' + time.strftime('%Y%m%dT%H%M%S', time.gmtime()) + '-' + uuid.uuid4().hex[:8]
                    started = time.time()
                    try:
                        check()
                        produced = runtime.generate(source['inputs'], folder, mesh_id, options, plan=plan,
                            gpu_uuid=device['uuid'] if device else None, cancel=cancel, check=check, progress=progress)
                    except Exception as exc:
                        if not produced_rows:
                            raise
                        # Keep the parts already meshed; report the rest instead of discarding GPU work.
                        failed = [{'component': row['component'],
                                   'error': str(exc)[:300] if row is source else 'not started'}
                                  for row in sources[len(produced_rows):]]
                        break
                    produced_rows.append((source, mesh_id, started, produced))
            finally:
                if plan['mode'] == 'exclusive' and callable(getattr(runtime, 'close', None)):
                    # Exit the worker so its CUDA context leaves the lent GPU before the reasoner reloads.
                    runtime.close()
        records = []
        model_facts = {'family': model['family'], 'variant': model['variant'],
                       **{k: status.get(k) for k in ('checkpoint_sha256', 'config_sha256', 'source_commit', 'revision')
                          if status.get(k) is not None}}
        for source, mesh_id, started, produced in produced_rows:
            outputs = {}
            for kind in ('glb', 'stl'):
                path = folder / (mesh_id + '.' + kind)
                body = path.read_bytes()
                outputs[kind] = {'file': path.name, 'bytes': len(body), 'sha256': hashlib.sha256(body).hexdigest()}
            record = {'id': mesh_id, 'project': project, 'source_image_id': source['image_id'],
                      'source_image_sha256': source['image_sha256'], 'views': list(source['views']),
                      'source_views': source['views'],
                      'created_epoch': started, 'parameters': options, 'compute': {k: plan[k] for k in ('mode', 'dtype')}
                      | {'gpu': device['name'] if device else 'cpu'}, 'model': model_facts, 'outputs': outputs,
                      'mesh': {k: produced.get(k) for k in ('vertices', 'faces', 'watertight', 'bodies', 'extents_z_up',
                      'units', 'scale_applied', 'background_removed', 'subject_frame', 'parts', 'warnings')}, 'timings': produced.get('timings', {}),
                      'label': params.get('label', ''), 'notes': params.get('notes', ''),
                      'provenance': 'local_hunyuan3d_2mv_generated' if model['family'] == '2mv' else 'local_hunyuan3d_2_1_generated'}
            if source['view_set']:
                record['view_set'], record['set_views'] = source['view_set'], source['set_views']
            if source['notes']:
                record['view_notes'] = source['notes']
            if source['component']:
                record['component'] = source['component']
            (folder / (mesh_id + '.json')).write_text(json.dumps(record, indent=2), 'utf8')
            records.append(record)
        growth[0] = sum(row['bytes'] for record in records for row in record['outputs'].values())
    results = []
    for index, record in enumerate(records):
        vm_files = []
        for kind in ('glb', 'stl'):
            check()
            path, row = folder / record['outputs'][kind]['file'], record['outputs'][kind]
            upload_id = (str(uuid.uuid5(uuid.UUID(request_id), kind)) if len(records) == 1 else
                         str(uuid.uuid5(uuid.UUID(request_id), f'{index}:{kind}')))
            with path.open('rb') as source:
                receipt = files.upload(session_id, source, name=project + '-' + path.name, size=row['bytes'],
                                       sha256=row['sha256'], request_id=upload_id, cancel=cancel, check=check)
            if receipt.get('ok') is False:
                raise RuntimeError('Mesh import into /data failed.')
            vm_files.append({'kind': kind, 'path': receipt.get('path'), 'sha256': row['sha256'], 'bytes': row['bytes'],
                             'axis': 'Y-up glTF' if kind == 'glb' else 'Z-up STL'})
        if hasattr(history, 'add_mesh'):
            history.add_mesh(project, {'id': record['id'], 'source_image_id': record['source_image_id'],
                'created_epoch': record['created_epoch'], 'parameters': options, 'mesh': record['mesh'],
                'label': record['label'], 'views': record['views'], 'model': record['model'],
                **{key: record[key] for key in ('component', 'view_set', 'set_views', 'source_views') if key in record},
                'vm_files': [{k: row[k] for k in ('kind', 'path', 'sha256', 'axis')} for row in vm_files]})
        described = ('one image' if len(record['views']) < 2 else
                     f"{len(record['views'])} views ({', '.join(record['views'])})")
        name = 'Hunyuan3D-2mv' if model['family'] == '2mv' else 'Hunyuan3D-2.1'
        note = NOTE.replace('{glb}', next((row['path'] for row in vm_files if row['kind'] == 'glb'), '<glb path>'))
        note = note.replace('{sources}', f'{described} with {name}')
        if model.get('fallback_reason'):
            note += (' The selected mesh model is not set up (' + model['fallback_reason'][:160] + '), so ' + name +
                     " was used; setting models up is the owner's step on the Models page.")
        results.append({'mesh_id': record['id'], 'source_image_id': record['source_image_id'], 'parameters': options,
            **({'component': record['component']} if 'component' in record else {}),
            'model': record['model'], 'views': record['source_views'],
            **({'view_notes': record['view_notes']} if 'view_notes' in record else {}),
            'mesh': record['mesh'], 'compute': record['compute'],
            'timings': record['timings'] | {'total_seconds': round(time.time() - record['created_epoch'], 3)},
            'vm_files': vm_files, 'note': note})
    if 'batch' not in params:
        return results[0]
    return {'batch': [{key: row[key] for key in ('mesh_id', 'component', 'source_image_id', 'views', 'mesh', 'vm_files')
                       if key in row} for row in results], **({'failed': failed} if failed else {}),
            'note': results[0]['note'].split(' In sandbox Blender')[0] + ' Assemble the parts in Blender: '
                    'harley_blender.assemble(plan) or import_mesh each GLB path above, then fit/attach them.'}
