"""Fast saved-scene geometry previews inside the existing Blender sandbox.

No saved scene is modified. Workbench previews are inspection aids, not material,
visual-quality or manufacturing verification. This module is not a sandbox.
"""
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import sys
import uuid

import bpy
from mathutils import Matrix
import harley_blender as h
from blender_scene_tools import assembly_inputs

DATA_ROOT = Path('/data')
PREFIX = 'PANDORA_BLENDER_SCENE='
VIEWS = {'front': (0, -1, 0), 'back': (0, 1, 0), 'left': (-1, 0, 0),
         'right': (1, 0, 0), 'top': (0, 0, 1), 'three_quarter': (1.2, -1.65, 1.25)}
CAMERA_FIELDS = ('type', 'ortho_scale', 'lens', 'sensor_fit', 'sensor_width', 'sensor_height',
                 'shift_x', 'shift_y', 'clip_start', 'clip_end')


def _hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _path(name, suffix):
    if (not isinstance(name, str) or not 0 < len(name) <= 4096 or '\\' in name or ':' in name
            or any(ord(c) < 32 for c in name) or name.startswith('/')
            or any(p in {'', '.', '..'} for p in name.split('/'))
            or PurePosixPath(name).as_posix() != name):
        raise ValueError('Choose a relative /data path without traversal or links.')
    raw = DATA_ROOT / name
    if any(p.is_symlink() for p in (raw, *raw.parents)):
        raise ValueError('Preview paths cannot use symbolic links.')
    path = raw.resolve()
    if not path.is_relative_to(DATA_ROOT.resolve()) or path.suffix.lower() != suffix:
        raise ValueError('Unexpected preview file type or path.')
    return path


def _distinct(path, protected):
    for other in protected:
        if path == other or (path.exists() and other.exists() and path.samefile(other)):
            raise ValueError('Preview outputs cannot overwrite an input scene or camera rig.')


def _fabric_color(obj):
    """Base colour of a fitted garment's material, else the preview grey."""
    for slot in obj.material_slots:
        material = slot.material
        if material is not None and material.use_nodes:
            for node in material.node_tree.nodes:
                if node.type == 'BSDF_PRINCIPLED':
                    return tuple(node.inputs['Base Color'].default_value)[:3]
    return (.64, .68, .74)


def _resolution(value):
    if type(value) is not int or not 64 <= value <= 1024:
        raise ValueError('Preview resolution must be an integer from 64 to 1024.')
    return value


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _camera_record(cam):
    return dict(matrix_world=[list(row) for row in cam.matrix_world],
                **{key: getattr(cam.data, key) for key in CAMERA_FIELDS})


def _checked_rig(rig):
    if (not isinstance(rig, dict) or set(rig) != {'source', 'version', 'view', 'width', 'height',
            'unit_scale_meters', 'camera'} or rig['source'] != 'pandora.blender_preview_camera'
            or type(rig['version']) is not int or rig['version'] != 1
            or rig['view'] not in {*VIEWS, 'current'}):
        raise ValueError('Expected a saved version 1 Blender preview camera rig.')
    _resolution(rig['width']); _resolution(rig['height'])
    if not _finite(rig['unit_scale_meters']) or rig['unit_scale_meters'] <= 0:
        raise ValueError('Camera rig has invalid scene units.')
    row = rig['camera']
    if not isinstance(row, dict) or set(row) != {'matrix_world', *CAMERA_FIELDS}:
        raise ValueError('Camera parameters are incomplete or unsupported.')
    if row['type'] not in {'ORTHO', 'PERSP'} or row['sensor_fit'] not in {'AUTO', 'HORIZONTAL', 'VERTICAL'}:
        raise ValueError('Only orthographic and perspective preview cameras are supported.')
    matrix = row['matrix_world']
    if (not isinstance(matrix, list) or len(matrix) != 4 or any(not isinstance(v, list) or len(v) != 4
            or not all(_finite(x) for x in v) for v in matrix)
            or any(abs(matrix[3][i] - (1 if i == 3 else 0)) > 1e-6 for i in range(4))
            or abs(Matrix(matrix).determinant()) < 1e-12):
        raise ValueError('Camera transform must be a finite, invertible affine matrix.')
    for key in ('ortho_scale', 'lens', 'sensor_width', 'sensor_height', 'clip_start', 'clip_end'):
        if not _finite(row[key]) or row[key] <= 0:
            raise ValueError('Camera scales and clip distances must be positive and finite.')
    for key in ('shift_x', 'shift_y'):
        if not _finite(row[key]) or not -10 <= row[key] <= 10:
            raise ValueError('Camera shift is invalid.')
    if row['clip_end'] <= row['clip_start']:
        raise ValueError('Camera far clipping distance must exceed near clipping distance.')
    return rig


def _camera_from_record(row):
    data = bpy.data.cameras.new('Pandora preview camera')
    cam = bpy.data.objects.new('Pandora preview camera', data)
    bpy.context.scene.collection.objects.link(cam)
    for key in CAMERA_FIELDS:
        setattr(data, key, row[key])
    cam.matrix_world = Matrix(row['matrix_world'])
    bpy.context.scene.camera = cam
    return cam


def _wire_proxies(objects):
    """Display evaluated face edges without changing the original scene geometry."""
    graph = bpy.context.evaluated_depsgraph_get()
    low, high = h.bounds(objects)
    thickness = max((high-low).length * .0015, .000001)
    proxies, meshes, loose = [], [], 0
    try:
        for original in objects:
            evaluated = original.evaluated_get(graph)
            mesh = bpy.data.meshes.new_from_object(evaluated, depsgraph=graph)
            meshes.append(mesh)
            mesh.transform(original.matrix_world)
            loose += sum(edge.is_loose for edge in mesh.edges)
            proxy = bpy.data.objects.new('Preview edges: ' + original.name, mesh)
            bpy.context.scene.collection.objects.link(proxy)
            proxies.append(proxy)
            wire = proxy.modifiers.new('Temporary edge visualization', 'WIREFRAME')
            wire.thickness = thickness
            wire.use_replace = True
            wire.use_even_offset = True
            original.hide_render = True
        return proxies, meshes, loose
    except Exception:
        for obj in proxies:
            bpy.data.objects.remove(obj, do_unlink=True)
        for mesh in meshes:
            bpy.data.meshes.remove(mesh)
        raise


def dispatch(request):
    required = {'operation', 'path', 'expected_sha256', 'output_path'}
    optional = {'view', 'mode', 'width', 'height', 'camera_rig_path'}
    if (not isinstance(request, dict) or not required <= set(request) <= required | optional
            or request['operation'] != 'blender_preview'):
        raise ValueError('Expected the blender_preview request fields.')
    expected = request['expected_sha256']
    if not isinstance(expected, str) or re.fullmatch('[0-9a-f]{64}', expected) is None:
        raise ValueError('Use the observed saved scene SHA256.')
    source, target = _path(request['path'], '.blend'), _path(request['output_path'], '.png')
    camera_path = target.with_suffix('.camera.json')
    _path(camera_path.relative_to(DATA_ROOT.resolve()).as_posix(), '.json')
    protected = [source]
    rig = None
    if 'camera_rig_path' in request:
        rig_path = _path(request['camera_rig_path'], '.json')
        if rig_path.stat().st_size > 16384:
            raise ValueError('Preview camera rig is too large.')
        rig = _checked_rig(json.loads(rig_path.read_text('utf8')))
        protected.append(rig_path)
    _distinct(target, protected); _distinct(camera_path, protected)
    if target.exists() or camera_path.exists():
        raise ValueError('Choose a new preview revision; image and camera outputs must not already exist.')
    if not source.is_file() or _hash(source) != expected:
        raise ValueError('Saved scene hash changed or is unavailable; inspect its current revision first.')
    mode = request.get('mode', 'solid')
    if mode not in {'solid', 'wireframe', 'material'}:
        raise ValueError('Preview mode must be solid, wireframe or material.')
    view = request.get('view', rig['view'] if rig else 'three_quarter')
    if view not in {*VIEWS, 'current'}:
        raise ValueError('Unsupported preview view.')
    width = _resolution(request.get('width', rig['width'] if rig else 640))
    height = _resolution(request.get('height', rig['height'] if rig else 640))
    if rig and (view != rig['view'] or width != rig['width'] or height != rig['height']):
        raise ValueError('A reused rig owns its view and resolution; omit conflicting parameters.')
    bpy.ops.wm.open_mainfile(filepath=str(source), load_ui=False, use_scripts=False)
    scene = bpy.context.scene
    identity = dict(h.scene_identity(), scene_path=request['path'], scene_sha256=expected)
    if rig and not math.isclose(rig['unit_scale_meters'], scene.unit_settings.scale_length, rel_tol=1e-7):
        raise ValueError('Saved rig scene units differ; do not silently rescale the camera.')
    objects = [obj for obj in scene.objects if obj.type in {'MESH', 'CURVE', 'FONT', 'SURFACE', 'META'}
               and not obj.hide_render and obj.get('harley_role') != 'staging']
    if not objects:
        raise ValueError('No visible design geometry in the saved scene.')
    if view == 'current' and not rig and (scene.camera is None or scene.camera.data.type not in {'ORTHO', 'PERSP'}):
        raise ValueError('The saved scene needs an orthographic or perspective camera for current view.')
    shading = scene.display.shading
    groups = [(scene.render, ('engine', 'filepath', 'resolution_x', 'resolution_y', 'resolution_percentage',
                            'pixel_aspect_x', 'pixel_aspect_y', 'film_transparent', 'use_compositing', 'use_sequencer')),
              (scene.render.image_settings, ('file_format', 'color_mode')),
              (shading, ('light', 'color_type', 'single_color', 'background_type', 'background_color',
                         'show_shadows', 'show_cavity', 'show_object_outline', 'show_xray', 'use_dof', 'type')),
              (scene.display, ('render_aa',)),
              (scene.view_settings, ('view_transform', 'look', 'exposure', 'gamma'))]
    settings = [(owner, key, tuple(getattr(owner, key)) if hasattr(getattr(owner, key), '__len__')
                 and not isinstance(getattr(owner, key), str) else getattr(owner, key))
                for owner, keys in groups for key in keys]
    old_camera = scene.camera
    visibility = [(obj, obj.hide_render) for obj in scene.objects]
    colors = [(obj, tuple(obj.color)) for obj in scene.objects]
    material_colors = []
    palette = []
    old_selection, old_active = list(bpy.context.selected_objects), bpy.context.view_layer.objects.active
    temporary_camera = None
    proxies, meshes, loose_edges = [], [], 0
    published = []
    finished = False
    temporary_png = target.with_name('.' + target.stem + '.' + uuid.uuid4().hex + '.png')
    temporary_json = camera_path.with_name('.' + camera_path.name + '.' + uuid.uuid4().hex)
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        try:
            scene.render.engine = 'BLENDER_WORKBENCH'
        except (TypeError, ValueError) as exc:
            raise RuntimeError('Workbench preview engine is unavailable; no slow renderer was substituted.') from exc
        scene.render.resolution_x, scene.render.resolution_y, scene.render.resolution_percentage = width, height, 100
        scene.render.pixel_aspect_x = scene.render.pixel_aspect_y = 1
        scene.render.film_transparent = scene.render.use_compositing = scene.render.use_sequencer = False
        scene.render.image_settings.file_format, scene.render.image_settings.color_mode = 'PNG', 'RGBA'
        shading.type, shading.light, shading.color_type = 'SOLID', 'STUDIO', 'SINGLE'
        shading.single_color, shading.background_type, shading.background_color = (.64, .68, .74), 'WORLD', (.035, .04, .05)
        # Workbench background uses its explicit theme color, independent of scene lights/world nodes.
        shading.background_type = 'VIEWPORT'
        shading.show_shadows, shading.show_cavity, shading.show_object_outline, shading.show_xray = True, True, True, False
        shading.use_dof = False
        if mode == 'material':
            shading.color_type = 'MATERIAL'
            seen = set()
            for obj in objects:
                for slot in obj.material_slots:
                    mat = slot.material
                    if mat is None or mat.as_pointer() in seen:
                        continue
                    seen.add(mat.as_pointer())
                    material_colors.append((mat, tuple(mat.diffuse_color)))
                    nodes = [node for node in mat.node_tree.nodes if node.type == 'BSDF_PRINCIPLED'] if mat.use_nodes else []
                    socket = nodes[0].inputs.get('Base Color') if len(nodes) == 1 else None
                    resolved = socket is not None and not socket.is_linked
                    if resolved:
                        mat.diffuse_color = tuple(socket.default_value)
                    palette.append({'material': mat.name, 'color': list(mat.diffuse_color),
                        'source': 'unlinked_principled_base_color' if resolved else 'viewport_diffuse_fallback',
                        'shader_color_resolved': resolved})
        elif mode == 'solid' and any(obj.get('harley_garment') for obj in objects):
            # Fitted garments keep their fabric colour so they read apart from the grey body.
            shading.color_type = 'OBJECT'
            for obj in objects:
                obj.color = (*(_fabric_color(obj) if obj.get('harley_garment') else (.64, .68, .74)), 1)
        scene.display.render_aa = '8'
        scene.view_settings.view_transform, scene.view_settings.look = 'Standard', 'None'
        scene.view_settings.exposure, scene.view_settings.gamma = 0, 1
        if rig:
            temporary_camera = _camera_from_record(rig['camera'])
        elif view != 'current':
            temporary_camera = h.frame(objects, VIEWS[view], width, height, 1.18)
        bpy.context.view_layer.update()
        camera_record = _camera_record(scene.camera)
        saved_rig = rig or {'source': 'pandora.blender_preview_camera', 'version': 1, 'view': view,
                           'width': width, 'height': height, 'unit_scale_meters': scene.unit_settings.scale_length,
                           'camera': camera_record}
        _checked_rig(saved_rig)
        framing = h.camera_check(objects)
        for obj, _ in visibility:
            if obj.get('harley_role') == 'staging':
                obj.hide_render = True
        if mode == 'wireframe':
            proxies, meshes, loose_edges = _wire_proxies(objects)
        scene.render.filepath = str(temporary_png)
        bpy.ops.render.render(write_still=True)
        if not temporary_png.is_file():
            raise RuntimeError('Workbench returned without saving the preview image.')
        observed = h.image_report(str(temporary_png))
        if (observed['width'], observed['height']) != (width, height):
            raise RuntimeError('Rendered preview dimensions differ from the request.')
        if _hash(source) != expected:
            raise RuntimeError('Saved scene changed during preview; output is not current revision evidence.')
        temporary_json.write_text(json.dumps(saved_rig, sort_keys=True, indent=2, allow_nan=False), 'utf8')
        # Same-directory hard links publish complete files atomically and fail
        # if a destination appeared after validation; never replace prior work.
        for temporary, destination in ((temporary_png, target), (temporary_json, camera_path)):
            os.link(temporary, destination)
            published.append((temporary, destination))
        finished = True
        return {'ok': True, 'source': 'pandora.blender_preview', 'operation': 'blender_preview',
                'blender': bpy.app.version_string, 'mode': mode, 'view': view,
                'scene': {'path': request['path'], 'sha256_before': expected, 'sha256_after': expected, 'unchanged': True},
                'assembly_inputs': assembly_inputs(),
                'scene_identity': identity,
                'image': {'path': request['output_path'], 'sha256': _hash(target), **observed},
                'camera': {'path': camera_path.relative_to(DATA_ROOT.resolve()).as_posix(), 'sha256': _hash(camera_path),
                           'reused': rig is not None, 'view': view, **camera_record},
                'framing': framing, 'preview_only': True, 'correctness_verified': False,
                'capture_capabilities': {'base_color_palette': mode == 'material', 'shader_textures': False,
                    'original_lighting': False, 'material_response': False, 'geometry_edges': mode == 'wireframe'},
                'palette': palette[:128], 'palette_omitted': max(0, len(palette)-128),
                'limitations': [('Workbench material preview shows unlinked Principled base colours per material slot; '
                                 'linked/procedural/ambiguous shaders use reported viewport diffuse fallbacks. '
                                 'It does not evaluate textures, metallic/roughness, transparency or original lighting.')
                                if mode == 'material' else
                                ('Workbench solid/wireframe previews do not establish the material palette; '
                                 'solid fitted garments may show a fabric base colour. Do not infer missing colours from this capture.'),
                    'Wireframe displays evaluated face edges using temporary visualization geometry; loose edges omitted: ' + str(loose_edges),
                    'A rendered image does not verify design quality, watertightness, dimensions or printability.']}
    finally:
        if not finished:
            for temporary, destination in published:
                if destination.exists() and temporary.exists() and destination.samefile(temporary):
                    destination.unlink()
        scene.camera = old_camera
        for obj in proxies:
            bpy.data.objects.remove(obj, do_unlink=True)
        for mesh in meshes:
            bpy.data.meshes.remove(mesh)
        if temporary_camera is not None:
            data = temporary_camera.data
            bpy.data.objects.remove(temporary_camera, do_unlink=True)
            bpy.data.cameras.remove(data)
        for obj, hidden in visibility:
            obj.hide_render = hidden
        for obj, color in colors:
            obj.color = color
        for mat, color in material_colors:
            mat.diffuse_color = color
        for owner, key, value in settings:
            setattr(owner, key, value)
        bpy.ops.object.select_all(action='DESELECT')
        for obj in old_selection:
            obj.select_set(True)
        bpy.context.view_layer.objects.active = old_active
        temporary_png.unlink(missing_ok=True); temporary_json.unlink(missing_ok=True)


def main():
    try:
        args = sys.argv[sys.argv.index('--') + 1:]
        if len(args) != 1 or len(args[0]) > 65536:
            raise ValueError('Pass one bounded JSON preview request after --.')
        result = dispatch(json.loads(args[0]))
    except Exception as exc:
        print(PREFIX + json.dumps({'ok': False, 'source': 'pandora.blender_preview',
            'operation': 'blender_preview', 'error': str(exc)[:1200], 'preview_only': True,
            'correctness_verified': False}, allow_nan=False))
        raise SystemExit(1)
    print(PREFIX + json.dumps(result, allow_nan=False))


if __name__ == '__main__':
    main()
