"""Small, editable design tools for Blender 4.3+ in Harley's offline VM.

This module is an aid, not a security boundary or a CAD/print certification tool.
All functions return ordinary bpy objects; scripts retain the complete Blender API.
Lengths are Blender units; units('mm') makes one coordinate unit one millimeter.
"""
from contextlib import contextmanager
from array import array
import hashlib
import html
import json
import math
from pathlib import Path
import shutil
import struct
import bpy
import bmesh
from mathutils import Matrix, Vector
from print_workshop import check_print_envelope as _print_envelope
from harley_geometry import (repeat_cell, panelize_cells, panel_mesh, map_cells,
                             pattern, geometry_hash, resolve_selection)

_OUTPUT_ROOT = Path('/data')


def output(name):
    root = _OUTPUT_ROOT.resolve()
    path = (root / name).resolve()
    if not path.is_relative_to(root) or path == root:
        raise ValueError("Choose an artifact path inside /data")
    path.parent.mkdir(parents=True, exist_ok=True)
    return str(path)


def clear():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def _drop_startup_cube():
    """Remove Blender's untouched startup cube so it cannot hide what is imported next.

    A script that does not begin with clear() still holds the factory scene: a 2 m cube at the
    origin (which covers an avatar from the chest down), a camera and a light. Only that exact,
    untouched scene loses its cube; a scene that was built or opened is kept, as are the camera and light.
    """
    objects = {obj.name: obj for obj in bpy.data.objects}
    if set(objects) != {'Cube', 'Camera', 'Light'}:
        return False
    cube = objects['Cube']
    if (cube.type != 'MESH' or cube.parent is not None or len(cube.modifiers) or len(cube.data.vertices) != 8
            or cube.matrix_world != Matrix.Identity(4) or any(abs(size - 2) > 1e-6 for size in cube.dimensions)):
        return False
    data = cube.data
    bpy.data.objects.remove(cube, do_unlink=True)
    if data.users == 0:
        bpy.data.meshes.remove(data)
    return True


def mesh(name, vertices, faces):
    data = bpy.data.meshes.new(name)
    data.from_pydata(vertices, [], faces)
    data.validate()
    data.update()
    obj = bpy.data.objects.new(name, data)
    bpy.context.collection.objects.link(obj)
    return obj


def units(unit='mm'):
    """Set display/export scale without silently resizing existing geometry."""
    scale, label = {'mm': (.001, 'MILLIMETERS'), 'cm': (.01, 'CENTIMETERS'),
                    'm': (1., 'METERS')}[unit]
    settings = bpy.context.scene.unit_settings
    settings.system, settings.scale_length, settings.length_unit = 'METRIC', scale, label


def _positive(value, name):
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f'{name} must be finite and positive')
    return value


@contextmanager
def _selected(objects):
    """Operators act only on these objects, then restore surviving selection."""
    old = list(bpy.context.selected_objects)
    active = bpy.context.view_layer.objects.active
    if bpy.context.object and bpy.context.object.mode != 'OBJECT':
        raise ValueError('Switch to OBJECT mode before this operation')
    bpy.ops.object.select_all(action='DESELECT')
    try:
        for obj in objects:
            obj.select_set(True)
        bpy.context.view_layer.objects.active = objects[0] if objects else None
        yield
    finally:
        bpy.ops.object.select_all(action='DESELECT')
        for obj in old:
            if bpy.context.view_layer.objects.get(obj.name) is obj:
                obj.select_set(True)
        if active and bpy.context.view_layer.objects.get(active.name) is active:
            bpy.context.view_layer.objects.active = active


def apply(obj, mod=None):
    """Apply one modifier (object or name), or all modifiers in stack order."""
    names = [mod if isinstance(mod, str) else mod.name] if mod else [m.name for m in obj.modifiers]
    with _selected([obj]):
        for name in names:
            bpy.ops.object.modifier_apply(modifier=name)
    return obj


def box(name, size, location=(0, 0, 0), bevel=0, segments=3):
    """Exact outside dimensions, applied scale, optional editable edge rounding."""
    dimensions = tuple(_positive(v, 'size') for v in size)
    if len(dimensions) != 3 or not 0 <= bevel < min(dimensions) / 2:
        raise ValueError('size needs three lengths; bevel must be less than half the smallest')
    obj = primitive('cube', name, location)
    obj.dimensions = dimensions
    with _selected([obj]):
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    if bevel:
        modifier(obj, 'BEVEL', width=bevel, segments=segments)
    return obj


def cylinder(name, radius, depth, location=(0, 0, 0), vertices=64):
    bpy.ops.mesh.primitive_cylinder_add(vertices=vertices, radius=_positive(radius, 'radius'),
                                        depth=_positive(depth, 'depth'), location=location)
    obj = bpy.context.object
    obj.name = name
    return obj


def boolean(obj, cutter, operation='DIFFERENCE', apply_result=True, remove_cutter=True):
    """Exact mesh Boolean; keep cutter for editable non-applied operations."""
    if obj is cutter or obj.type != 'MESH' or cutter.type != 'MESH':
        raise ValueError('Boolean needs two different mesh objects')
    if operation not in {'DIFFERENCE', 'UNION', 'INTERSECT'}:
        raise ValueError('operation must be DIFFERENCE, UNION or INTERSECT')
    if remove_cutter and not apply_result:
        raise ValueError('An unapplied Boolean needs its cutter; use remove_cutter=False')
    mod = modifier(obj, 'BOOLEAN', operation=operation, solver='EXACT', object=cutter)
    if apply_result:
        apply(obj, mod)
        if remove_cutter:
            bpy.data.objects.remove(cutter, do_unlink=True)
    return obj


def extrude(name, points, depth, z=0):
    """Extrude a simple, non-self-intersecting XY polygon; no holes. CCW normalized."""
    points = [tuple(map(float, p)) for p in points]
    depth = _positive(depth, 'depth')
    if len(points) < 3 or any(len(p) != 2 or not all(map(math.isfinite, p)) for p in points):
        raise ValueError('Provide at least three finite XY points')
    if points[0] == points[-1]:
        points.pop()
    area2 = sum(a[0]*b[1] - b[0]*a[1] for a, b in zip(points, points[1:] + points[:1]))
    if abs(area2) < 1e-12:
        raise ValueError('Polygon has no signed area')
    if area2 < 0:
        points.reverse()
    count = len(points)
    vertices = [(x, y, z) for x, y in points] + [(x, y, z + depth) for x, y in points]
    faces = [tuple(reversed(range(count))), tuple(range(count, count * 2))]
    faces += [(i, (i+1) % count, (i+1) % count + count, i+count) for i in range(count)]
    return mesh(name, vertices, faces)


def rounded_outline(width, depth, radius, segments=8):
    """CCW rounded rectangle XY points, centered on origin, for extrude()."""
    width, depth = _positive(width, 'width'), _positive(depth, 'depth')
    if not 0 < radius <= min(width, depth)/2 or segments < 1:
        raise ValueError('radius must fit the rectangle and segments must be positive')
    points = []
    for x, y, start in ((width/2-radius, depth/2-radius, 0),
                         (-width/2+radius, depth/2-radius, math.pi/2),
                         (-width/2+radius, -depth/2+radius, math.pi),
                         (width/2-radius, -depth/2+radius, 3*math.pi/2)):
        for i in range(segments+1):
            angle = start + math.pi/2*i/segments
            point = (x+radius*math.cos(angle), y+radius*math.sin(angle))
            if not points or math.dist(point, points[-1]) > 1e-9:
                points.append(point)
    if math.dist(points[0], points[-1]) < 1e-9:
        points.pop()
    return points


def lathe(name, profile, segments=96, closed=False):
    """Revolve (radius,z) profile. Axis endpoints collapse to single vertices.

    For a closed vessel use a profile from bottom center around the outside,
    over the lip and down the inside to the inner floor center. No end caps
    are invented; report() identifies an open profile's boundary edges.
    """
    if segments < 3 or len(profile) < 2:
        raise ValueError('Need at least two profile points and three segments')
    vertices, rings, faces = [], [], []
    for radius, z in profile:
        if radius < 0 or not all(map(math.isfinite, (radius, z))):
            raise ValueError('Profile radius must be nonnegative and coordinates finite')
        ring = []
        for i in range(1 if radius == 0 else segments):
            angle = math.tau * i / segments
            ring.append(len(vertices))
            vertices.append((radius*math.cos(angle), radius*math.sin(angle), z))
        rings.append(ring)
    for a, b in zip(rings, rings[1:] + ([rings[0]] if closed else [])):
        if len(a) == len(b) == 1:
            continue
        for i in range(segments):
            j = (i+1) % segments
            if len(a) == 1:
                faces.append((a[0], b[j], b[i]))
            elif len(b) == 1:
                faces.append((a[i], a[j], b[0]))
            else:
                faces.append((a[i], a[j], b[j], b[i]))
    obj = mesh(name, vertices, faces)
    bm = bmesh.new()
    try:
        bm.from_mesh(obj.data)
        bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
        bm.to_mesh(obj.data)
    finally:
        bm.free()
    return obj


def _xyz_points(points, minimum=2):
    points = [tuple(map(float, p)) for p in points]
    if len(points) < minimum or any(len(p) != 3 or not all(map(math.isfinite, p)) for p in points):
        raise ValueError(f'Provide at least {minimum} finite XYZ points')
    return [Vector(p) for p in points]


def _orient_mesh(obj):
    bm = bmesh.new()
    try:
        bm.from_mesh(obj.data)
        bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
        bm.to_mesh(obj.data)
    finally:
        bm.free()
    return obj


def loft(name, sections, cap=True):
    """Bridge matching XYZ rings into real mesh geometry, optionally with end caps.

    Supply >=2 rings of >=3 vertices in matching order/winding. For an arch,
    blade, buttress or shaped panel, vary the rings' positions and profiles.
    Sections must not cross, twist into each other or repeat their first point.
    This helper does not infer correspondences, smooth or certify intersections.
    """
    rings = [_xyz_points(ring, 3) for ring in sections]
    if len(rings) < 2 or len({len(ring) for ring in rings}) != 1:
        raise ValueError('Need at least two rings with the same vertex count')
    count = len(rings[0])
    if any((a-b).length <= 1e-9 for ring in rings for a, b in zip(ring, ring[1:]+ring[:1])):
        raise ValueError('Ring vertices must be distinct neighbors; do not repeat the first point')
    vertices = [tuple(point) for ring in rings for point in ring]
    faces = [(j*count+i, j*count+(i+1) % count, (j+1)*count+(i+1) % count, (j+1)*count+i)
             for j in range(len(rings)-1) for i in range(count)]
    if cap:
        faces += [tuple(reversed(range(count))), tuple(range(len(vertices)-count, len(vertices)))]
    return _orient_mesh(mesh(name, vertices, faces))


def sweep(name, points, radius=1, radii=None, sides=12, cap=True):
    """Sweep circular sections along an open XYZ path using transported frames.

    Produces real mesh ribs, cables, roots, pipes or carved-trim cutters. Per-point
    radii taper the mesh; use enough path samples for the intended curvature.
    No bevel, automatic smoothing, self-intersection repair or path closure is
    invented. Tight bends need a radius small enough to avoid overlapping rings.
    """
    points = _xyz_points(points)
    if type(sides) is not int or not 3 <= sides <= 512:
        raise ValueError('sides must be an integer from 3 to 512')
    radii = [_positive(r, 'radius') for r in radii] if radii is not None else [_positive(radius, 'radius')]*len(points)
    if len(radii) != len(points):
        raise ValueError('radii must have one positive value per path point')
    steps = [b-a for a, b in zip(points, points[1:])]
    if any(step.length <= 1e-9 for step in steps):
        raise ValueError('Path cannot contain repeated neighboring points')
    directions = [step.normalized() for step in steps]
    tangents = [directions[0]]
    for a, b in zip(directions, directions[1:]):
        if a.dot(b) < -.999:
            raise ValueError('A reversing path has no stable sweep frame')
        tangents.append((a+b).normalized())
    tangents.append(directions[-1])
    tangent = tangents[0]
    axis = min((Vector((1, 0, 0)), Vector((0, 1, 0)), Vector((0, 0, 1))), key=lambda v: abs(v.dot(tangent)))
    normal = tangent.cross(axis).normalized()
    rings = []
    for index, (point, tangent, r) in enumerate(zip(points, tangents, radii)):
        if index:
            normal = tangents[index-1].rotation_difference(tangent) @ normal
            normal = (normal-tangent*normal.dot(tangent)).normalized()
        binormal = tangent.cross(normal).normalized()
        rings.append([point + r*(normal*math.cos(math.tau*i/sides)+binormal*math.sin(math.tau*i/sides))
                      for i in range(sides)])
    return loft(name, rings, cap=cap)


def primitive(kind, name, location=(0, 0, 0), scale=(1, 1, 1)):
    add = {"cube": bpy.ops.mesh.primitive_cube_add, "sphere": bpy.ops.mesh.primitive_uv_sphere_add,
           "plane": bpy.ops.mesh.primitive_plane_add, "cylinder": bpy.ops.mesh.primitive_cylinder_add,
           "cone": bpy.ops.mesh.primitive_cone_add, "torus": bpy.ops.mesh.primitive_torus_add}
    add[kind](location=location)
    obj = bpy.context.object
    obj.name, obj.scale = name, scale
    return obj


def curve(name, points, radius=.03, closed=False):
    data = bpy.data.curves.new(name, "CURVE")
    data.dimensions = "3D"
    data.bevel_depth = radius
    spline = data.splines.new("BEZIER")
    spline.bezier_points.add(len(points) - 1)
    for point, co in zip(spline.bezier_points, points):
        point.co = co
        point.handle_left_type = point.handle_right_type = "AUTO"
    spline.use_cyclic_u = closed
    obj = bpy.data.objects.new(name, data)
    bpy.context.collection.objects.link(obj)
    return obj


def text(name, body, size=1, depth=.025):
    data = bpy.data.curves.new(name, "FONT")
    data.body, data.size, data.extrude = body, size, depth
    obj = bpy.data.objects.new(name, data)
    bpy.context.collection.objects.link(obj)
    return obj


def material(obj, name, rgb, metallic=0, roughness=.4):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    shader = mat.node_tree.nodes.get("Principled BSDF")
    shader.inputs["Base Color"].default_value = (*rgb, 1)
    shader.inputs["Metallic"].default_value = metallic
    shader.inputs["Roughness"].default_value = roughness
    obj.data.materials.append(mat)
    return mat


def uv_unwrap(obj, uv_map='HarleyUV', method='SMART', margin=.02, angle_limit=66,
              overwrite=False):
    """Unwrap a mesh into a named UV layer without applying modifiers or scale.

    SMART projects hard surfaces; ANGLE_BASED/CONFORMAL use authored seams.
    Existing layers are preserved unless overwrite=True explicitly names one.
    Copy shared mesh data first. Returns the active UV layer; mesh topology,
    vertex positions, shape keys and object selection are retained. Requires
    OBJECT mode and visible faces; this helper does not change sculpt state.
    """
    if obj.type != 'MESH' or not obj.data.polygons:
        raise ValueError('UV unwrap needs a mesh with faces')
    if obj.data.users > 1:
        raise ValueError('Copy shared mesh data before unwrapping: obj.data = obj.data.copy()')
    if any(face.hide for face in obj.data.polygons):
        raise ValueError('Unhide target mesh faces before unwrapping')
    if method not in {'SMART', 'ANGLE_BASED', 'CONFORMAL'}:
        raise ValueError('method must be SMART, ANGLE_BASED or CONFORMAL')
    if not isinstance(uv_map, str) or not uv_map.strip() or len(uv_map) > 63:
        raise ValueError('Choose a nonempty UV layer name up to 63 characters')
    if not math.isfinite(margin) or not 0 <= margin <= 1 or not math.isfinite(angle_limit) or not 0 < angle_limit <= 90:
        raise ValueError('margin must be 0..1 and angle_limit must be 0..90 degrees')
    existing = obj.data.uv_layers.get(uv_map)
    if existing and not overwrite:
        raise ValueError('UV layer already exists; choose a new name or explicitly set overwrite=True')
    # _selected rejects edit/sculpt mode before any UV layer is added.
    with _selected([obj]):
        layer = existing or obj.data.uv_layers.new(name=uv_map)
        obj.data.uv_layers.active = layer
        selection = [[item.select for item in items] for items in
                     (obj.data.vertices, obj.data.edges, obj.data.polygons)]
        try:
            bpy.ops.object.mode_set(mode='EDIT')
            bpy.ops.mesh.select_all(action='SELECT')
            if method == 'SMART':
                bpy.ops.uv.smart_project(angle_limit=math.radians(angle_limit), island_margin=margin,
                                          margin_method='FRACTION', correct_aspect=True)
            else:
                bpy.ops.uv.unwrap(method=method, margin=margin)
        finally:
            if obj.mode != 'OBJECT':
                bpy.ops.object.mode_set(mode='OBJECT')
            for items, flags in zip((obj.data.vertices, obj.data.edges, obj.data.polygons), selection):
                for item, selected in zip(items, flags):
                    item.select = selected
    return obj.data.uv_layers[uv_map]


def pbr_material(obj, name, textures, uv_map=None, color=(.5, .5, .5),
                 metallic=0, roughness=.4, normal_strength=1, pack=True,
                 assign=True, use_color_alpha=False):
    """Build editable Principled PBR nodes from existing images inside /data.

    textures maps base_color/roughness/metallic/normal/alpha to image paths.
    Scalar maps use grayscale Color; alpha means a separate grayscale opacity
    map, while use_color_alpha reads the base-color image's Alpha output.
    Normal maps use tangent-space +Y/OpenGL convention and the same UV layer.
    Color is sRGB; scalar/normal maps are Non-Color with separate image datablocks
    to avoid altering another material's interpretation of the same file.

    pack=True embeds images in the saved .blend. assign=True assigns all faces;
    use assign=False to append the material and set selected face indices yourself.
    This does not unwrap, bake, fetch assets, displace geometry or certify GLB parity.
    """
    if obj.type != 'MESH' or obj.data.users > 1:
        raise ValueError('Use a mesh with private data; copy shared data before editing materials')
    if not isinstance(textures, dict) or not textures or set(textures)-{'base_color', 'roughness', 'metallic', 'normal', 'alpha'}:
        raise ValueError('Provide base_color, roughness, metallic, normal and/or alpha image paths')
    uv_map = uv_map or (obj.data.uv_layers.active.name if obj.data.uv_layers.active else None)
    if not uv_map or obj.data.uv_layers.get(uv_map) is None:
        raise ValueError('Choose an existing UV layer or call uv_unwrap first')
    if use_color_alpha and ('base_color' not in textures or 'alpha' in textures):
        raise ValueError('use_color_alpha needs base_color and no separate alpha map')
    color = tuple(map(float, color))
    if len(color) != 3 or any(not math.isfinite(v) or not 0 <= v <= 1 for v in (*color, metallic, roughness)):
        raise ValueError('color, metallic and roughness must be finite values from 0 to 1')
    if not math.isfinite(normal_strength) or normal_strength < 0:
        raise ValueError('normal_strength must be finite and nonnegative')
    paths = {}
    root = _OUTPUT_ROOT.resolve()
    for kind, supplied in textures.items():
        path = (root/str(supplied)).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError(f'{kind}: choose an existing image file inside /data')
        paths[kind] = path
    images, mat = {}, None
    try:
        for kind, path in paths.items():
            img = bpy.data.images.load(str(path), check_existing=False)
            images[kind] = img
            img.colorspace_settings.name = 'sRGB' if kind == 'base_color' else 'Non-Color'
            if not img.size[0] or not img.size[1]:
                raise ValueError(f'{kind}: image has no decoded pixels')
            if pack:
                img.pack()
        mat = bpy.data.materials.new(name)
        mat.use_nodes = True
        nodes, links = mat.node_tree.nodes, mat.node_tree.links
        shader = nodes.get('Principled BSDF')
        shader.inputs['Base Color'].default_value = (*color, 1)
        shader.inputs['Metallic'].default_value = metallic
        shader.inputs['Roughness'].default_value = roughness
        uv = nodes.new('ShaderNodeUVMap')
        uv.uv_map, uv.label = uv_map, uv_map
        for index, (kind, img) in enumerate(images.items()):
            tex = nodes.new('ShaderNodeTexImage')
            tex.image, tex.label, tex.name = img, kind, 'Texture '+kind
            tex.location = (-500, 300-index*220)
            links.new(uv.outputs['UV'], tex.inputs['Vector'])
            if kind == 'normal':
                normal = nodes.new('ShaderNodeNormalMap')
                normal.space, normal.uv_map = 'TANGENT', uv_map
                normal.inputs['Strength'].default_value = normal_strength
                links.new(tex.outputs['Color'], normal.inputs['Color'])
                links.new(normal.outputs['Normal'], shader.inputs['Normal'])
            else:
                field = {'base_color': 'Base Color', 'roughness': 'Roughness', 'metallic': 'Metallic', 'alpha': 'Alpha'}[kind]
                links.new(tex.outputs['Color'], shader.inputs[field])
                if kind == 'base_color' and use_color_alpha:
                    links.new(tex.outputs['Alpha'], shader.inputs['Alpha'])
        if 'alpha' in textures or use_color_alpha:
            mat.surface_render_method = 'DITHERED'
        mat['harley_texture_sources'] = json.dumps({key: str(path.relative_to(root)) for key, path in paths.items()})
        obj.data.materials.append(mat)
        if assign:
            for face in obj.data.polygons:
                face.material_index = len(obj.data.materials)-1
        return mat
    except BaseException:
        if mat is not None:
            bpy.data.materials.remove(mat, do_unlink=True)
        for img in images.values():
            bpy.data.images.remove(img)
        raise


def surface(obj, name, kind='ceramic', color=(.15, .35, .32), accent=None,
            scale=8, bump=.12, stretch=(1, 1, 1)):
    """Procedural ceramic, polymer, stone, wood or metal. No image downloads.

    Generated coordinates follow object bounds; stretch controls grain direction.
    Returned material/node tree remains fully editable. GLB cannot preserve
    arbitrary procedural nodes: bundle warns and .blend retains their source.
    """
    presets = {'ceramic': (0, .28), 'polymer': (0, .48), 'stone': (0, .72),
               'wood': (0, .42), 'metal': (.92, .28)}
    if kind not in presets:
        raise ValueError(f'Unknown surface {kind!r}; choose {", ".join(presets)}')
    metallic, roughness = presets[kind]
    mat = material(obj, name, color, metallic, roughness)
    if obj.type == 'MESH':
        for polygon in obj.data.polygons:
            polygon.material_index = len(obj.data.materials)-1
    mat['harley_procedural'] = kind
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    shader = nodes.get('Principled BSDF')
    coords = nodes.new('ShaderNodeTexCoord')
    mapping = nodes.new('ShaderNodeVectorMath')
    mapping.operation = 'MULTIPLY'
    mapping.inputs[1].default_value = stretch
    links.new(coords.outputs['Generated'], mapping.inputs[0])
    texture = nodes.new('ShaderNodeTexNoise')
    texture.inputs['Scale'].default_value = _positive(scale, 'scale')
    texture.inputs['Detail'].default_value = 3
    texture.inputs['Roughness'].default_value = .7
    links.new(mapping.outputs['Vector'], texture.inputs['Vector'])
    signal = texture.outputs['Fac']
    if kind == 'wood':
        wave = nodes.new('ShaderNodeTexWave')
        wave.wave_type, wave.bands_direction = 'BANDS', 'X'
        wave.inputs['Scale'].default_value = scale
        wave.inputs['Distortion'].default_value = 5
        wave.inputs['Detail Scale'].default_value = 1.3
        links.new(mapping.outputs['Vector'], wave.inputs['Vector'])
        signal = wave.outputs['Fac']
    ramp = nodes.new('ShaderNodeValToRGB')
    accent = tuple(min(1., max(0., c * 1.35 + .03)) for c in color) if accent is None else accent
    ramp.color_ramp.elements[0].position = .2
    ramp.color_ramp.elements[0].color = (*color, 1)
    ramp.color_ramp.elements[1].position = .8
    ramp.color_ramp.elements[1].color = (*accent, 1)
    links.new(signal, ramp.inputs['Fac'])
    links.new(ramp.outputs['Color'], shader.inputs['Base Color'])
    micro = nodes.new('ShaderNodeBump')
    micro.inputs['Strength'].default_value = bump
    # Distance is in object coordinate units, scaled for tiny and mm models.
    micro.inputs['Distance'].default_value = max(obj.dimensions) * .001
    links.new(texture.outputs['Fac'], micro.inputs['Height'])
    links.new(micro.outputs['Normal'], shader.inputs['Normal'])
    rough = nodes.new('ShaderNodeMapRange')
    rough.inputs['To Min'].default_value = max(.03, roughness - .08)
    rough.inputs['To Max'].default_value = min(1., roughness + .08)
    links.new(texture.outputs['Fac'], rough.inputs['Value'])
    links.new(rough.outputs['Result'], shader.inputs['Roughness'])
    return mat


def modifier(obj, kind, **properties):
    mod = obj.modifiers.new(kind.title(), kind)
    for field, value in properties.items():
        setattr(mod, field, value)
    return mod


def smooth(obj):
    for face in obj.data.polygons:
        face.use_smooth = True


def aim(obj, target):
    obj.rotation_euler = (Vector(target) - obj.location).to_track_quat("-Z", "Y").to_euler()


def camera(location=(4, -6, 3), target=(0, 0, 0), lens=50):
    bpy.ops.object.camera_add(location=location)
    obj = bpy.context.object
    aim(obj, target)
    obj.data.lens = lens
    bpy.context.scene.camera = obj
    return obj


def area(name, location, target=(0, 0, 0), watts=700, size=4, color=(1, 1, 1)):
    bpy.ops.object.light_add(type="AREA", location=location)
    obj = bpy.context.object
    obj.name = name
    obj.data.energy, obj.data.size, obj.data.color = watts, size, color
    aim(obj, target)
    return obj


def keyframe(obj, field, frames):
    for frame, value in frames:
        setattr(obj, field, value)
        obj.keyframe_insert(data_path=field, frame=frame)


def save(name):
    """Actually save a .blend. A returned path is not a quality/geometry check.

    For an independently reopened final checkpoint, use the tool call's
    scene_output argument with a new /data-relative revision path.
    """
    path = output(name)
    if Path(path).suffix.lower() != '.blend':
        raise ValueError('save requires a .blend filename.')
    bpy.context.preferences.filepaths.save_version = 0
    saved = bpy.ops.wm.save_as_mainfile(filepath=path)
    if 'FINISHED' not in saved or not Path(path).is_file() or Path(path).stat().st_size < 12:
        raise RuntimeError('Blender did not save the requested .blend file.')
    return path


def reopen(name):
    bpy.ops.wm.open_mainfile(filepath=output(name), load_ui=False, use_scripts=False)


def render(name, width=960, height=720, samples=32, denoise=True, *, objects=None, require_framing=False):
    """Render with the existing camera; optionally reject missing/clipped framing before rendering.

    require_framing=True checks the supplied objects (default: visible design geometry).
    It never moves a camera. Use camera_check for diagnostics and explicitly choose frame,
    studio or render_views to create suitable framing. Intentional detail crops may keep
    require_framing=False. Lighting/material visibility still needs an actual image review.
    denoise=False explicitly requests raw samples. If denoise=True is unavailable in
    this build, the helper reports that fallback and records harley_denoise_used=False;
    direct bpy.ops.render.render does not perform this helper's compatibility retry.
    """
    if type(require_framing) is not bool:
        raise ValueError('require_framing must be a boolean.')
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = samples
    scene.cycles.use_denoising = denoise
    if denoise:
        try:
            scene.cycles.denoiser = 'OPENIMAGEDENOISE'
        except (TypeError, ValueError) as exc:
            # Debian's Blender build can expose the property with no compiled
            # denoisers, raising before the render operator is even called.
            print(f'Denoising unavailable in this Blender build; using raw samples: {exc}')
            scene.cycles.use_denoising = False
    scene.cycles.seed = 17
    scene.cycles.max_bounces = 6
    scene.render.threads_mode, scene.render.threads = "FIXED", 2
    scene.render.resolution_x, scene.render.resolution_y = width, height
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    if require_framing:
        observed = camera_check(objects)
        if not observed['fully_in_frame']:
            raise ValueError('Camera does not frame the requested geometry: '+ '; '.join(observed['warnings'])+
                             '. Inspect camera_check(objects), then explicitly use frame(objects), studio(objects), '
                             'or render_views. The camera was not moved and no image was rendered.')
    path = output(name)
    scene.render.filepath = path
    try:
        bpy.ops.render.render(write_still=True)
    except RuntimeError as exc:
        if not denoise or 'denois' not in str(exc).lower():
            raise
        print(f'Denoising unavailable; rendering without it: {exc}')
        scene.cycles.use_denoising = False
        bpy.ops.render.render(write_still=True)
    scene['harley_denoise_used'] = scene.cycles.use_denoising
    return path


def _name_and_objects(name, objects, function):
    """Accept (name, objects), (objects, name) and a single object; name is the /data output path."""
    if not isinstance(name, (str, Path)) and isinstance(objects, (str, Path)):
        name, objects = objects, name
    if objects is not None and hasattr(objects, 'type') and hasattr(objects, 'matrix_world'):
        objects = [objects]
    if not isinstance(name, (str, Path)):
        raise ValueError(f"{function}(name, objects): name is the output path inside /data, such as "
                         f"'project/part.{function}', and objects is a list of objects")
    return str(name), objects


def glb(name, objects=None):
    """Export objects (default: the whole scene) as a GLB inside /data; glb(obj, 'p/x.glb') also works."""
    name, objects = _name_and_objects(name, objects, 'glb')
    path = output(name)
    if objects is None:
        bpy.ops.export_scene.gltf(filepath=path, export_format="GLB", export_apply=True)
    else:
        with _selected(list(objects)):
            bpy.ops.export_scene.gltf(filepath=path, export_format="GLB", use_selection=True,
                                      export_apply=True)
    # Blender's glTF exporter uses raw coordinate units, ignoring scale_length.
    # A common scene root preserves mesh/animation data and converts to glTF meters.
    scale = bpy.context.scene.unit_settings.scale_length
    if abs(scale-1) > 1e-9:
        _scale_glb(path, scale)
    return path


def _scale_glb(path, scale):
    temporary = Path(path).with_suffix('.glb.tmp')
    try:
        with open(path, 'rb') as source, open(temporary, 'wb') as target:
            magic, version, total = struct.unpack('<4sII', source.read(12))
            length, kind = struct.unpack('<I4s', source.read(8))
            if magic != b'glTF' or version != 2 or kind != b'JSON':
                raise ValueError('Unexpected GLB header')
            data = json.loads(source.read(length))
            nodes = data.setdefault('nodes', [])
            for scene in data.get('scenes', []):
                roots = scene.get('nodes', [])
                if roots:
                    index = len(nodes)
                    nodes.append({'name': 'Scene units to meters', 'scale': [scale]*3, 'children': roots})
                    scene['nodes'] = [index]
            encoded = json.dumps(data, separators=(',', ':')).encode('utf8')
            encoded += b' ' * (-len(encoded) % 4)
            target.write(struct.pack('<4sII', magic, version, total-length+len(encoded)))
            target.write(struct.pack('<I4s', len(encoded), b'JSON'))
            target.write(encoded)
            shutil.copyfileobj(source, target, 1024*1024)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def stl(name, objects=None, unit='mm'):
    """Write evaluated world-space triangles as binary STL; deliberately unitless.

    stl('project/part.stl', [obj, ...]); a single object or stl(obj, 'project/part.stl') also
    works, and objects=None writes every visible mesh. Coordinates are converted from
    scene.unit_settings.scale_length to the requested output unit (mm by default). STL carries
    neither units nor materials. Writing directly avoids exporter add-on differences across 4.x.
    """
    name, objects = _name_and_objects(name, objects, 'stl')
    if objects is None:
        objects = [obj for obj in bpy.context.scene.objects if obj.visible_get()]
    factor = bpy.context.scene.unit_settings.scale_length / {'mm': .001, 'cm': .01, 'm': 1}[unit]
    path = output(name)
    count = 0
    with open(path, 'wb') as stream:
        stream.write(f'Harley mesh export; coordinates in {unit}; verify scale before manufacture'.encode()[:80].ljust(80, b' '))
        stream.write(struct.pack('<I', 0))
        for obj in objects:
            if obj.type not in {'MESH', 'CURVE', 'FONT', 'SURFACE'}:
                continue
            evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
            data = evaluated.to_mesh()
            try:
                data.calc_loop_triangles()
                for triangle in data.loop_triangles:
                    vertices = [(evaluated.matrix_world @ data.vertices[i].co)*factor for i in triangle.vertices]
                    if evaluated.matrix_world.determinant() < 0:
                        vertices[1], vertices[2] = vertices[2], vertices[1]
                    normal = (vertices[1]-vertices[0]).cross(vertices[2]-vertices[0]).normalized()
                    stream.write(struct.pack('<12fH', *normal, *vertices[0], *vertices[1], *vertices[2], 0))
                    count += 1
            finally:
                evaluated.to_mesh_clear()
        stream.seek(80)
        stream.write(struct.pack('<I', count))
    if not count:
        raise ValueError('No triangles to export')
    return path


def bounds(objects):
    bpy.context.view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    points = [obj.matrix_world @ Vector(corner) for source in objects
              for obj in [source.evaluated_get(depsgraph)] for corner in obj.bound_box]
    if not points:
        raise ValueError('No objects to measure')
    low = Vector(tuple(min(p[i] for p in points) for i in range(3)))
    high = Vector(tuple(max(p[i] for p in points) for i in range(3)))
    return low, high


def print_envelope(objects, **allowances):
    """Check evaluated assembly bounds in mm against the requested print envelope."""
    low, high = bounds(objects)
    millimeters = bpy.context.scene.unit_settings.scale_length*1000
    dimensions = [(high[i]-low[i])*millimeters for i in range(3)]
    if min(dimensions) <= 0:
        return {'applicable': False, 'dimensions_mm': dimensions,
                'note': 'Zero-thickness geometry is not a physical print part.'}
    return _print_envelope(dimensions, **allowances)


def frame(objects, direction=(1.2, -1.65, 1.25), width=640, height=480, margin=1.22):
    """Create, return and activate an orthographic camera fitted to evaluated bounds.

    A later scene.camera assignment overrides this framing. Use the intended
    camera and matching width/height at render time; camera_check reports its bounds.
    """
    low, high = bounds(objects)
    target = (low+high)/2
    span = max((high-low).length, .001)
    direction = Vector(direction)
    if direction.length == 0 or width <= 0 or height <= 0 or margin < 1:
        raise ValueError('Nonzero direction, positive resolution and margin >= 1 required')
    obj = camera(target + direction.normalized()*span*2.5, target)
    obj.data.type = 'ORTHO'
    rotation = obj.rotation_euler.to_quaternion().inverted()
    corners = [rotation @ (Vector((x, y, z))-target)
               for x in (low.x, high.x) for y in (low.y, high.y) for z in (low.z, high.z)]
    xspan = max(v.x for v in corners)-min(v.x for v in corners)
    yspan = max(v.y for v in corners)-min(v.y for v in corners)
    # Blender ortho_scale is camera width for landscape, height for portrait.
    aspect = width/height
    obj.data.ortho_scale = max(xspan, yspan*aspect)*margin if aspect >= 1 else max(yspan, xspan/aspect)*margin
    obj.data.clip_start, obj.data.clip_end = span*.001, span*20
    bpy.context.scene.render.resolution_x, bpy.context.scene.render.resolution_y = width, height
    bpy.context.scene.render.resolution_percentage = 100
    return obj


def studio(objects, width=640, height=480, floor_color=(.055, .065, .075),
           direction=(1.2, -1.65, 1.25)):
    """Replace helper-owned staging, then frame the supplied product objects."""
    objects = list(objects)
    for previous in list(bpy.context.scene.objects):
        if previous.get('harley_role') == 'staging' and previous not in objects:
            bpy.data.objects.remove(previous, do_unlink=True)
    low, high = bounds(objects)
    center, span = (low+high)/2, max(max(high-low), .001)
    cam = frame(objects, direction, width, height)
    cam['harley_role'] = 'staging'
    floor = primitive('plane', 'Studio floor', (center.x, center.y, low.z-span*.006),
                      (span*20, span*20, 1))
    floor['harley_role'] = 'staging'
    material(floor, 'Studio matte', floor_color, roughness=.82)
    for name, offset, power, size, color in (
            ('Key softbox', (-.7, -.9, 1.6), 1000, 1.1, (1., .89, .76)),
            ('Fill softbox', (1.1, -.2, .7), 500, 1.0, (.76, .86, 1.)),
            ('Rim softbox', (.2, 1.1, 1.4), 1300, .8, (1., .96, .85))):
        light = area(name, center+Vector(offset)*span, center, power*(span/4)**2, size*span, color)
        light['harley_role'] = 'staging'
    world = bpy.context.scene.world or bpy.data.worlds.new('Studio world')
    world.use_nodes = True
    world.node_tree.nodes.get('Background').inputs['Color'].default_value = (.12, .15, .2, 1)
    world.node_tree.nodes.get('Background').inputs['Strength'].default_value = .35
    bpy.context.scene.world = world
    bpy.context.scene.view_settings.view_transform = 'AgX'
    return cam


def describe(objects=None, offset=0, limit=30, include_staging=False):
    """Return a paged JSON-safe scene inventory for targeted edits, not acceptance.

    Bounds include evaluated modifiers; transforms are local to the parent.
    Use report() for topology/volume. Object names allow precise bpy.data edits
    after reopening an existing design instead of rebuilding its entire scene.
    """
    if type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= 100:
        raise ValueError('offset must be nonnegative; limit must be from 1 to 100')
    scene = bpy.context.scene
    selected = sorted(list(objects) if objects is not None else list(scene.objects), key=lambda obj: obj.name)
    selected = [obj for obj in selected if include_staging or obj.get('harley_role') != 'staging']
    bpy.context.view_layer.update()
    rows = []
    for obj in selected[offset:offset+limit]:
        row = {'name': obj.name, 'type': obj.type, 'parent': obj.parent.name if obj.parent else None,
               'location': list(obj.location), 'rotation_euler': list(obj.rotation_euler), 'scale': list(obj.scale),
               'hidden_render': obj.hide_render, 'collections': [col.name for col in obj.users_collection],
               'materials': [slot.material.name if slot.material else None for slot in obj.material_slots],
               'modifiers': [{'name': mod.name, 'type': mod.type, 'render': mod.show_render,
                              'viewport': mod.show_viewport} for mod in obj.modifiers]}
        if obj.type in {'MESH', 'CURVE', 'FONT', 'SURFACE', 'META'}:
            low, high = bounds([obj])
            row.update(bounds_min=list(low), bounds_max=list(high), dimensions=list(high-low))
        if obj.type == 'MESH':
            row['source_vertices'], row['source_faces'] = len(obj.data.vertices), len(obj.data.polygons)
        rows.append(row)
    return {'blender': bpy.app.version_string, 'scene': scene.name,
            'camera': scene.camera.name if scene.camera else None,
            'unit_scale_meters': scene.unit_settings.scale_length, 'frame': scene.frame_current,
            'total_objects': len(selected), 'offset': offset, 'objects': rows,
            'next_offset': offset+len(rows) if offset+len(rows) < len(selected) else None}


def _contact_sheet(name, paths, columns=2, gutter=8):
    images = []
    sheet = None
    try:
        for path in paths:
            images.append(bpy.data.images.load(path, check_existing=False))
        width, height = images[0].size
        if any(tuple(img.size) != (width, height) for img in images):
            raise ValueError('Contact-sheet images must have matching dimensions')
        columns = min(columns, len(images))
        rows = math.ceil(len(images)/columns)
        sheet_width, sheet_height = columns*(width+gutter)-gutter, rows*(height+gutter)-gutter
        pixels = array('f', [.035, .035, .035, 1.])*(sheet_width*sheet_height)
        for index, img in enumerate(images):
            source = array('f', [0.])*(width*height*4)
            img.pixels.foreach_get(source)
            x = (index % columns)*(width+gutter)
            y = (rows-1-index//columns)*(height+gutter)
            for row in range(height):
                start = ((y+row)*sheet_width+x)*4
                pixels[start:start+width*4] = source[row*width*4:(row+1)*width*4]
        sheet = bpy.data.images.new('Harley review sheet', sheet_width, sheet_height, alpha=True)
        sheet.pixels.foreach_set(pixels)
        sheet.filepath_raw, sheet.file_format = output(name), 'PNG'
        sheet.save()
        return sheet.filepath_raw
    finally:
        for img in images:
            bpy.data.images.remove(img)
        if sheet is not None:
            bpy.data.images.remove(sheet)


CANONICAL_VIEWS = {'front': (0, -1, 0), 'back': (0, 1, 0), 'left': (-1, 0, 0),
                   'right': (1, 0, 0), 'top': (0, 0, 1), 'hero': (1.2, -1.65, 1.25)}


def _rig_digest(rig):
    return hashlib.sha256(json.dumps(rig, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode('utf8')).hexdigest()


def _view_name(name):
    if not isinstance(name, str):
        raise ValueError('View names must be text')
    name = name.strip().lower()
    if (not 1 <= len(name) <= 32 or name[0] not in 'abcdefghijklmnopqrstuvwxyz'
            or any(c not in 'abcdefghijklmnopqrstuvwxyz0123456789_-' for c in name)):
        raise ValueError('View names need a letter first, then letters/digits/hyphens/underscores; at most 32 characters')
    return name


def _view_output(name, protected=None):
    """Do not let render outputs redirect into the saved source through links."""
    raw = Path(name)
    if not raw.is_absolute():
        raw = _OUTPUT_ROOT/raw
    if any(candidate.is_symlink() for candidate in (raw, *raw.parents)):
        raise ValueError('Render output paths cannot use symbolic links')
    path = Path(output(name))
    if protected:
        source = Path(protected).resolve()
        if path == source or (path.exists() and source.exists() and path.samefile(source)):
            raise ValueError('Render output cannot overwrite the saved source scene')
    return str(path)


def _camera_rig_copy(rig):
    """Validate a data-only immutable camera specification, never scene code."""
    try:
        rig = json.loads(json.dumps(rig, allow_nan=False))
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError('Camera rig must be finite JSON data') from exc
    if (not isinstance(rig, dict) or set(rig) != {'source', 'schema_version', 'width', 'height', 'unit_scale_meters', 'views'}
            or rig['source'] != 'pandora.camera_rig' or type(rig['schema_version']) is not int or rig['schema_version'] != 1):
        raise ValueError('Expected a version 1 pandora.camera_rig')
    if any(type(rig[k]) is not int or not 1 <= rig[k] <= 8192 for k in ('width', 'height')):
        raise ValueError('Camera rig resolution must be from 1 to 8192 pixels')
    if type(rig['unit_scale_meters']) not in (int, float):
        raise ValueError('Camera rig unit scale must be a finite number')
    _positive(rig['unit_scale_meters'], 'unit_scale_meters')
    if not isinstance(rig['views'], list) or not 1 <= len(rig['views']) <= 12:
        raise ValueError('Camera rig needs between 1 and 12 views')
    names = set()
    fields = {'name', 'direction', 'location', 'rotation_euler', 'rotation_mode', 'projection',
              'ortho_scale', 'clip_start', 'clip_end', 'target', 'width', 'height'}
    for row in rig['views']:
        if not isinstance(row, dict) or set(row) != fields:
            raise ValueError('Camera rig view fields are incomplete or unsupported')
        if _view_name(row['name']) != row['name']:
            raise ValueError('Saved camera names must already be normalized lowercase labels')
        if row['name'] in names:
            raise ValueError('Camera rig view names must be unique')
        names.add(row['name'])
        if row['projection'] != 'ORTHO' or row['rotation_mode'] != 'XYZ':
            raise ValueError('Camera rig requires orthographic XYZ cameras')
        for key in ('direction', 'location', 'rotation_euler', 'target'):
            if (not isinstance(row[key], list) or len(row[key]) != 3
                    or any(type(value) not in (int, float) or not math.isfinite(value) for value in row[key])):
                raise ValueError('Camera vectors must contain three finite numbers')
            _xyz_points([row[key]], 1)
        if Vector(row['direction']).length <= 1e-9:
            raise ValueError('Camera direction must be nonzero')
        for key in ('ortho_scale', 'clip_start', 'clip_end'):
            if type(row[key]) not in (int, float):
                raise ValueError('Camera scale and clips must be finite numbers')
            _positive(row[key], key)
        if row['clip_end'] <= row['clip_start']:
            raise ValueError('Camera far clip must exceed near clip')
        if any(type(row[k]) is not int or row[k] != rig[k] for k in ('width', 'height')):
            raise ValueError('Every camera must use the rig resolution')
    return rig


def _camera_record(name, cam, direction, target, width, height):
    return {'name': name, 'direction': list(direction), 'location': list(cam.location),
            'rotation_euler': list(cam.rotation_euler), 'rotation_mode': 'XYZ',
            'projection': 'ORTHO', 'ortho_scale': cam.data.ortho_scale,
            'clip_start': cam.data.clip_start, 'clip_end': cam.data.clip_end,
            'target': list(target), 'width': width, 'height': height}


def _camera_from_record(row):
    cam = camera(row['location'], row['target'])
    cam.rotation_mode = 'XYZ'
    cam.rotation_euler = row['rotation_euler']
    cam.data.type = 'ORTHO'
    cam.data.ortho_scale = row['ortho_scale']
    cam.data.clip_start, cam.data.clip_end = row['clip_start'], row['clip_end']
    cam.data.sensor_fit = 'AUTO'
    cam.data.shift_x = cam.data.shift_y = 0
    return cam


def _framing_observation(objects, cam):
    """Conservative evaluated bounding-box coverage, not a similarity score."""
    from bpy_extras.object_utils import world_to_camera_view
    bpy.context.view_layer.update()
    graph = bpy.context.evaluated_depsgraph_get()
    points = [world_to_camera_view(bpy.context.scene, cam, obj.matrix_world @ Vector(corner))
              for source in objects for obj in [source.evaluated_get(graph)] for corner in obj.bound_box]
    minimum = [min(p[i] for p in points) for i in range(3)]
    maximum = [max(p[i] for p in points) for i in range(3)]
    return {'bounds_ndc': {'min': minimum[:2], 'max': maximum[:2]},
            'depth_range': [minimum[2], maximum[2]],
            'clip_range': [cam.data.clip_start, cam.data.clip_end],
            'overflow': any(minimum[i] < -1e-5 or maximum[i] > 1+1e-5 for i in (0, 1)),
            'depth_clipped': minimum[2] < cam.data.clip_start or maximum[2] > cam.data.clip_end,
            'scope': 'Conservative evaluated object bounds; no automatic camera reframing.'}


def camera_check(objects=None, camera=None):
    """Cheap read-only camera/geometry bounds check, without rendering or moving a camera.

    Uses the current resolution/aspect. fully_in_frame means conservative evaluated
    bounds are inside this camera's image and clip range, not that lighting, materials,
    occlusion or the final pixels are correct. Explicit frame/studio/render_views create
    appropriate cameras; never assume the startup Camera fits newly imported geometry.
    """
    scene = bpy.context.scene
    if objects is None:
        objects = [obj for obj in scene.objects if obj.type in {'MESH','CURVE','FONT','SURFACE','META'}
                   and not obj.hide_render and obj.get('harley_role') != 'staging']
    elif hasattr(objects, 'type'):
        objects = [objects]
    else:
        objects = list(objects)
    cam = camera if camera is not None else scene.camera
    result = {'source':'pandora.camera_check', 'camera':cam.name if cam else None,
              'objects':[obj.name for obj in objects], 'fully_in_frame':False, 'warnings':[],
              'camera_modified':False, 'unit_scale_meters':scene.unit_settings.scale_length,
              'scope':'Evaluated bounds only; no rendered-pixel, lighting, occlusion or quality verification.'}
    if not objects:
        result['warnings'].append('No visible design geometry was supplied')
        return result
    if cam is None or cam.type != 'CAMERA' or cam.data.type not in {'ORTHO','PERSP'}:
        result['warnings'].append('An orthographic or perspective camera is required')
        return result
    low, high = bounds(objects)
    observation = _framing_observation(objects, cam)
    result.update(observation, bounds_min=list(low), bounds_max=list(high),
                  dimensions=list(high-low), camera_location=list(cam.matrix_world.translation))
    finite = all(math.isfinite(v) for row in observation['bounds_ndc'].values() for v in row)
    finite = finite and all(math.isfinite(v) for v in observation['depth_range'])
    if not finite:
        result['warnings'].append('Projection is not finite; camera or geometry placement needs inspection')
    if observation['overflow']:
        result['warnings'].append('Geometry extends outside the image; inspect camera distance, framing and scene units')
    if observation['depth_clipped']:
        result['warnings'].append('Geometry crosses the camera near/far clipping range or lies behind it')
    result['fully_in_frame'] = finite and not observation['overflow'] and not observation['depth_clipped']
    result['next'] = ('Review the actual pixels; this check cannot prove a useful render' if result['fully_in_frame'] else
                      'Explicitly frame the intended objects, or keep this camera if the crop is intentional')
    return result


def render_views(directory, objects, views=None, width=None, height=None, samples=12,
                 denoise=True, margin=1.18, clay=False, isolate=False, camera_rig=None):
    """Render named views and a reusable camera rig using deterministic CPU Cycles.

    Default order is hero/front/right/top. A views mapping supplies custom camera
    directions, e.g. {'rear': (0,1,0)}. Supply a part subset for close-up framing;
    isolate=True temporarily hides other design geometry. clay=True temporarily
    overrides materials to expose actual modeled detail. Existing lights/floor
    are used: call studio(parts) first or set up your own lighting.

    Pass camera_rig=previous['camera_rig'] to reuse exactly the same cameras and
    resolution after edits. Geometry changes never silently reframe that rig;
    each output reports bounding-box overflow/clipping. CANONICAL_VIEWS adds
    back/left views for a six-view product review. A new rig defaults to 480x360.

    Restores camera, render settings, selection, material override and visibility,
    including on failure. Each PNG plus review.json records framing and hashes.
    This is observation evidence, not a reference similarity or approval score.
    """
    objects = list(objects)
    rig = _camera_rig_copy(camera_rig) if camera_rig is not None else None
    if rig is not None:
        if views is not None or (width is not None and width != rig['width']) or (height is not None and height != rig['height']):
            raise ValueError('A reused camera rig owns its views and resolution')
        if not math.isclose(rig['unit_scale_meters'], bpy.context.scene.unit_settings.scale_length, rel_tol=1e-7):
            raise ValueError('Scene units changed; reuse requires the original coordinate-unit scale')
        width, height = rig['width'], rig['height']
        views = {row['name']: row['direction'] for row in rig['views']}
    else:
        width, height = 480 if width is None else width, 360 if height is None else height
        requested = dict(views) if views is not None else {'hero': (1.2, -1.65, 1.25),
                     'front': (0, -1, 0), 'right': (1, 0, 0), 'top': (0, 0, 1)}
        views = {}
        for name, direction in requested.items():
            name = _view_name(name)
            if name in views:
                raise ValueError('View names collide after lowercase normalization')
            views[name] = direction
    if not objects or not 1 <= len(views) <= 12:
        raise ValueError('Provide geometry and between 1 and 12 views')
    if any(obj.type not in {'MESH', 'CURVE', 'FONT', 'SURFACE', 'META'} for obj in objects):
        raise ValueError('Frame design geometry, excluding cameras, lights and empty objects')
    if any(type(v) is not int or v <= 0 for v in (width, height, samples)):
        raise ValueError('Resolution and samples must be positive integers')
    if max(width, height) > 8192:
        raise ValueError('View capture resolution cannot exceed 8192 pixels')
    if not math.isfinite(margin) or margin < 1:
        raise ValueError('margin must be finite and at least 1')
    for name, direction in views.items():
        _view_name(name)
        vector = _xyz_points([direction], 1)[0]
        if vector.length <= 1e-9:
            raise ValueError('View directions must be nonzero')
    # Validate paths before changing any scene state.
    protected = bpy.data.filepath or None
    manifest = _view_output(f'{directory}/review.json', protected)
    for name in [*views, 'sheet']:
        _view_output(f'{directory}/{name}.png', protected)
    low, high = bounds(objects)
    target = (low+high)/2
    scene, layer = bpy.context.scene, bpy.context.view_layer
    saved_camera, saved_override = scene.camera, layer.material_override
    groups = [(scene.render, ('engine', 'filepath', 'resolution_x', 'resolution_y', 'resolution_percentage',
                             'threads_mode', 'threads', 'pixel_aspect_x', 'pixel_aspect_y')),
              (scene.render.image_settings, ('file_format',)),
              (scene.cycles, ('device', 'samples', 'use_denoising', 'denoiser', 'seed', 'max_bounces'))]
    settings = [(owner, key, getattr(owner, key)) for owner, keys in groups for key in keys]
    old_denoise = scene.get('harley_denoise_used')
    visibility = [(obj, obj.hide_render) for obj in scene.objects if obj.type in {'MESH', 'CURVE', 'FONT', 'SURFACE', 'META'}]
    temporary_material, temporary_camera = None, None
    records = []
    # A failed rerun must not leave an old success manifest beside partial PNGs.
    Path(manifest).unlink(missing_ok=True)
    try:
        scene.render.pixel_aspect_x = scene.render.pixel_aspect_y = 1
        scene.render.resolution_x, scene.render.resolution_y = width, height
        scene.render.resolution_percentage = 100
        if clay:
            temporary_material = bpy.data.materials.new('Harley geometry review')
            temporary_material.use_nodes = True
            shader = temporary_material.node_tree.nodes.get('Principled BSDF')
            shader.inputs['Base Color'].default_value = (.48, .48, .48, 1)
            shader.inputs['Roughness'].default_value = .7
            layer.material_override = temporary_material
        if isolate:
            for obj, hidden in visibility:
                if obj not in objects and obj.get('harley_role') != 'staging':
                    obj.hide_render = True
        with _selected([]):
            for index, (name, direction) in enumerate(views.items()):
                if rig is None:
                    temporary_camera = frame(objects, direction, width, height, margin)
                    camera_record = _camera_record(name, temporary_camera, direction, target, width, height)
                else:
                    camera_record = rig['views'][index]
                    temporary_camera = _camera_from_record(camera_record)
                framing = _framing_observation(objects, temporary_camera)
                path = render(f'{directory}/{name}.png', width, height, samples, denoise)
                records.append({'name': name, 'path': Path(path).relative_to(_OUTPUT_ROOT.resolve()).as_posix(),
                                'direction': list(direction), 'camera_location': list(temporary_camera.location),
                                'ortho_scale': temporary_camera.data.ortho_scale, 'sha256': _hash_file(path),
                                'camera': camera_record, 'framing': framing,
                                'denoise_used': bool(scene.cycles.use_denoising)})
                data = temporary_camera.data
                bpy.data.objects.remove(temporary_camera, do_unlink=True)
                bpy.data.cameras.remove(data)
                temporary_camera = None
        sheet = _contact_sheet(f'{directory}/sheet.png', [output(row['path']) for row in records])
        if rig is None:
            rig = _camera_rig_copy({'source': 'pandora.camera_rig', 'schema_version': 1,
                    'width': width, 'height': height, 'unit_scale_meters': scene.unit_settings.scale_length,
                    'views': [row['camera'] for row in records]})
        result = {'source': 'pandora.render_views', 'schema_version': 2,
                  'camera_rig': rig, 'camera_rig_sha256': _rig_digest(rig),
                  'camera_rig_reused': camera_rig is not None,
                  'blender': bpy.app.version_string, 'objects': [obj.name for obj in objects],
                  'style': 'clay' if clay else 'material', 'isolated': isolate, 'samples': samples,
                  'width': width, 'height': height, 'views': records,
                  'sheet': {'path': Path(sheet).relative_to(_OUTPUT_ROOT.resolve()).as_posix(),
                            'sha256': _hash_file(sheet), 'order': list(views), 'columns': min(2, len(views))},
                  'limitations': ['Review actual images against design criteria; these files do not score visual fidelity.',
                                  'New rigs fit initial evaluated bounds; reused rigs preserve cameras and report framing overflow.',
                                  'Rendering the scene does not verify exported meshes, manufacturing suitability or unseen reference geometry.']}
        Path(manifest).write_text(json.dumps(result, indent=2), 'utf8')
        return result
    finally:
        scene.camera, layer.material_override = saved_camera, saved_override
        if temporary_camera is not None:
            data = temporary_camera.data
            bpy.data.objects.remove(temporary_camera, do_unlink=True)
            bpy.data.cameras.remove(data)
        if temporary_material is not None:
            bpy.data.materials.remove(temporary_material)
        for obj, hidden in visibility:
            obj.hide_render = hidden
        for owner, key, value in settings:
            if getattr(owner, key) != value:
                setattr(owner, key, value)
        if old_denoise is None:
            if 'harley_denoise_used' in scene:
                del scene['harley_denoise_used']
        else:
            scene['harley_denoise_used'] = old_denoise


def render_saved_views(scene_path, directory, object_names=None, **options):
    """Reopen an actual /data .blend with scripts disabled, then render its meshes.

    Replaces the in-memory Blender scene, but never saves or overwrites the
    source file. Run in a separate script after explicitly saving a revision.
    Reuse camera_rig through options for comparable subsequent revisions.
    """
    path = Path(output(scene_path))
    if path.suffix.lower() != '.blend' or not path.is_file():
        raise ValueError('Choose an existing saved .blend inside /data')
    if object_names is not None and (not isinstance(object_names, (list, tuple)) or not object_names
            or any(not isinstance(name, str) or not name for name in object_names)
            or len(set(object_names)) != len(object_names)):
        raise ValueError('object_names must contain distinct existing mesh names')
    manifest = Path(_view_output(f'{directory}/review.json', path))
    before = _hash_file(path)
    manifest.unlink(missing_ok=True)
    reopen(str(path))  # Installed Blender open_mainfile(..., use_scripts=False).
    if object_names is None:
        objects = [obj for obj in bpy.context.scene.objects
                   if obj.type == 'MESH' and obj.get('harley_role') != 'staging']
    else:
        objects = [bpy.context.scene.objects.get(name) for name in object_names]
        if any(obj is None or obj.type != 'MESH' or obj.get('harley_role') == 'staging' for obj in objects):
            raise ValueError('Every selected object must be a non-staging mesh in the saved scene')
    try:
        result = render_views(directory, objects, **options)
        after = _hash_file(path)
        if after != before:
            raise ValueError('Saved scene changed during rendering; rerender its current revision')
        result['source_scene'] = {'path': path.relative_to(_OUTPUT_ROOT.resolve()).as_posix(),
                                 'sha256_before': before, 'sha256_after': after, 'unchanged': True}
        manifest.write_text(json.dumps(result, indent=2), 'utf8')
        return result
    except BaseException:
        manifest.unlink(missing_ok=True)
        raise


def save_review_bundle(scene_path, directory, objects=None, *, camera_rig=None, views=None,
                       samples=12, width=None, height=None, clay=False, isolate=False):
    """Save a fresh revision, measure geometry, reopen it and capture comparable views.

    One sandbox call; no design changes, model calls or visual approval. Set up
    lighting first. Uses new output paths and preserves partial work on failure.
    Full measurements live in bundle.json; the return value is a compact receipt.
    Reopening invalidates existing bpy object references: finish authoring first.
    """
    scene = Path(output(scene_path))
    if scene.suffix.lower() != '.blend' or scene.exists():
        raise ValueError('Choose a new .blend revision path; existing source is preserved.')
    folder = Path(output(str(directory).rstrip('/') + '/bundle.json')).parent
    if any(folder.iterdir()):
        raise ValueError('Choose an empty review directory for this revision.')
    meshes = list(objects) if objects is not None else [obj for obj in bpy.context.scene.objects
        if obj.type == 'MESH' and obj.get('harley_role') != 'staging' and not obj.hide_render]
    if not meshes or any(obj.type != 'MESH' or obj.get('harley_role') == 'staging' for obj in meshes):
        raise ValueError('Provide non-staging design meshes to capture.')
    names = [obj.name for obj in meshes]
    if len(set(names)) != len(names):
        raise ValueError('Capture each mesh once.')
    receipt = {'source': 'pandora.review_bundle', 'status': 'running', 'stage': 'save',
               'correctness_verified': False, 'objects': names, 'artifacts': []}
    manifest = folder / 'bundle.json'

    def checkpoint():
        temporary = manifest.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(receipt, indent=2, allow_nan=False), 'utf8')
        temporary.replace(manifest)

    try:
        saved = save(str(scene))
        receipt['artifacts'].append({'path': str(saved), 'sha256': _hash_file(saved), 'kind': 'blend'})
        receipt['stage'] = 'geometry'
        checkpoint()
        measurements = report(meshes)
        json.dumps(measurements, allow_nan=False)  # Leave a valid failed receipt if geometry is non-finite.
        receipt['geometry'] = measurements
        receipt['stage'] = 'reopen_and_render'
        checkpoint()
        capture = render_saved_views(str(scene), str(directory), names, camera_rig=camera_rig,
            views=views, samples=samples, width=width, height=height, clay=clay, isolate=isolate)
        json.dumps(capture, allow_nan=False)
        receipt.update(status='completed', stage='captured', capture=capture)
        checkpoint()
    except Exception as exc:
        receipt.update(status='failed', error=str(exc))
        try:
            checkpoint()
        except (OSError, TypeError, ValueError):
            pass  # Preserve the original failure, including a full disk.
        raise RuntimeError(f'Review bundle failed at {receipt["stage"]}; saved work remains. '
                           f'Receipt: {manifest}. {exc}') from exc
    return {'status': 'captured', 'correctness_verified': False,
            'scene': receipt['artifacts'][0],
            'geometry': {'ok': receipt['geometry']['ok'], 'errors': receipt['geometry']['errors']},
            'source_scene': capture['source_scene'],
            'views': [{key: row[key] for key in ('name', 'path', 'sha256', 'framing') if key in row}
                      for row in capture['views']],
            'sheet': capture['sheet'], 'camera_rig': capture['camera_rig'],
            'full_receipt': {'path': str(manifest), 'sha256': _hash_file(manifest)},
            'next': 'Review the images against the goal; read bundle.json for measurements. '
                    'Capture completion is not visual, fit, printability or project approval.'}


def inspect_mesh(obj):
    """Measure evaluated mesh (modifiers included), in world coordinate units."""
    evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    data = evaluated.to_mesh()
    bm = bmesh.new()
    try:
        bm.from_mesh(data)
        bm.transform(evaluated.matrix_world)
        bm.normal_update()
        dimensions = list(bounds([obj])[1]-bounds([obj])[0])
        tolerance = max(max(dimensions), 1e-6)**2*1e-12
        remaining = set(bm.verts)
        components = 0
        while remaining:
            components += 1
            stack = [remaining.pop()]
            while stack:
                for edge in stack.pop().link_edges:
                    for vertex in edge.verts:
                        if vertex in remaining:
                            remaining.remove(vertex)
                            stack.append(vertex)
        data.calc_loop_triangles()
        inverted = sum(triangle.normal.dot(data.polygons[triangle.polygon_index].normal) < -.01
                       for triangle in data.loop_triangles)
        boundary = sum(edge.is_boundary for edge in bm.edges)
        nonmanifold = sum(not edge.is_manifold for edge in bm.edges)
        loose = sum(not vertex.link_faces for vertex in bm.verts)
        return {'name': obj.name, 'vertices': len(bm.verts), 'faces': len(bm.faces),
                'triangles': len(data.loop_triangles), 'dimensions': dimensions,
                'boundary_edges': boundary, 'nonmanifold_edges': nonmanifold,
                'inconsistent_edges': sum(edge.is_manifold and not edge.is_contiguous for edge in bm.edges),
                'loose_vertices': loose, 'degenerate_faces': sum(face.calc_area() <= tolerance for face in bm.faces),
                'inverted_triangles': inverted,
                'finite_coordinates': all(math.isfinite(c) for v in bm.verts for c in v.co),
                'watertight': bool(bm.faces) and nonmanifold == 0 and loose == 0,
                'components': components, 'volume': abs(bm.calc_volume(signed=True)),
                'warnings': [obj['harley_construction_warning']] if obj.get('harley_construction_warning') else [],
                'materials': [mat.name if mat else None for mat in obj.data.materials],
                'modifiers': [m.type for m in obj.modifiers]}
    finally:
        bm.free()
        evaluated.to_mesh_clear()


def report(objects=None, expected_dimensions=None, tolerance=.05, require_watertight=False):
    """Return JSON-safe evidence/errors; expected_dimensions maps object names to XYZ."""
    objects = list(objects) if objects is not None else [o for o in bpy.context.scene.objects
               if o.type == 'MESH' and o.get('harley_role') != 'staging']
    bpy.context.view_layer.update()
    measurements = [inspect_mesh(obj) for obj in objects if obj.type in {'MESH', 'CURVE', 'FONT', 'SURFACE'}]
    errors = [] if measurements else ['No design geometry']
    expected_dimensions = expected_dimensions or {}
    for row in measurements:
        name = row['name']
        if not row['finite_coordinates'] or not row['faces'] or row['degenerate_faces']:
            errors.append(f'{name}: empty, non-finite or degenerate geometry')
        if row['inverted_triangles']:
            errors.append(f'{name}: inverted tessellation; inspect self-crossing polygons or overlapping bevels')
        if require_watertight and (not row['watertight'] or row['inconsistent_edges'] or row['volume'] <= 0):
            errors.append(f'{name}: not a consistently oriented closed mesh with volume')
        if name in expected_dimensions:
            expected = expected_dimensions[name]
            if len(expected) != 3 or any(abs(a-b) > tolerance for a, b in zip(row['dimensions'], expected)):
                errors.append(f'{name}: dimensions {row["dimensions"]} differ from {expected}')
    for name in expected_dimensions:
        if name not in {row['name'] for row in measurements}:
            errors.append(f'Missing required object: {name}')
    return {'ok': not errors, 'errors': errors, 'blender': bpy.app.version_string,
            'unit_scale_meters': bpy.context.scene.unit_settings.scale_length, 'objects': measurements,
            'limits': ['Topology checks do not detect all self-intersections, wall thickness or manufacturing suitability.',
                       'Polygon meshes are not a CAD boundary representation and are not STEP solids.']}


def checked_bevel(obj, width, segments=3):
    """Try the requested edge break, shrinking only when evaluated geometry fails.

    Boolean intersections can make a bevel self-cross even on a manifold mesh.
    Keep a valid base mesh if no tested width works, and record the compromise
    in the object's/report's warnings. This is not a wall-thickness check.
    """
    width = _positive(width, 'width')
    original = report([obj], require_watertight=True)
    if not original['ok']:
        raise ValueError('; '.join(original['errors']))
    mod = modifier(obj, 'BEVEL', width=width, segments=segments,
                   miter_outer='MITER_ARC', miter_inner='MITER_ARC')
    for attempt in range(6):
        mod.width = width / 2**attempt
        if report([obj], require_watertight=True)['ok']:
            if attempt:
                obj['harley_construction_warning'] = (
                    f'Edge bevel reduced from {width:g} to {mod.width:g} scene units to avoid invalid tessellation; inspect edge finish.')
            return mod
    obj.modifiers.remove(mod)
    obj['harley_construction_warning'] = (
        'Edge bevel omitted: the tested widths produced invalid tessellation. Rounded outline remains; inspect sharp rim edges.')
    return None


def image_report(name):
    """Read rendered pixels, not just PNG header: diagnose empty/flat previews."""
    img = bpy.data.images.load(output(name), check_existing=False)
    try:
        pixels = img.pixels[:]
        stride = max(1, math.ceil(len(pixels)/4/65536))
        values = [sum(pixels[i:i+3])/3 for i in range(0, len(pixels), 4*stride)]
        average = sum(values)/max(1, len(values))
        variance = sum((v-average)**2 for v in values)/max(1, len(values))
        return {'width': img.size[0], 'height': img.size[1], 'sampled_pixels': len(values),
                'luminance_min': min(values, default=0), 'luminance_max': max(values, default=0),
                'luminance_variance': variance, 'nonflat': variance > 1e-5}
    finally:
        bpy.data.images.remove(img)


def bundle(directory, objects, source=None, width=960, height=720, samples=32,
           expected_dimensions=None, require_watertight=True, denoise=True, print_margin_mm=None):
    """Save source + helper, blend, PNG, selected GLB/STL, JSON checks and hashes.

    Call studio() or configure your own scene first. Pass source=__file__ for
    reproducibility. Explicit object list keeps floor/lights out of mesh exports.
    Checks fail loudly; a successful render is not evidence of functional design.
    """
    objects = list(objects)
    result = report(objects, expected_dimensions, require_watertight=require_watertight)
    result['print_envelope'] = {'assembly': print_envelope(objects, margin_mm=print_margin_mm),
        'parts': {obj.name: print_envelope([obj], margin_mm=print_margin_mm) for obj in objects}}
    check_path = output(f'{directory}/checks.json')
    Path(check_path).write_text(json.dumps(result, indent=2), 'utf8')
    if not result['ok']:
        raise ValueError('; '.join(result['errors']))
    artifacts = []
    if source:
        destination = Path(output(f'{directory}/design.py'))
        if Path(source).resolve() != destination.resolve():
            shutil.copyfile(source, destination)
        artifacts.append(str(destination))
    helper_path = output(f'{directory}/harley_blender.py')
    if Path(__file__).resolve() != Path(helper_path).resolve():
        shutil.copyfile(__file__, helper_path)
    artifacts.append(helper_path)
    fabrication_source = Path(__file__).with_name('print_workshop.py')
    fabrication_path = output(f'{directory}/print_workshop.py')
    if fabrication_source.resolve() != Path(fabrication_path).resolve():
        shutil.copyfile(fabrication_source, fabrication_path)
    artifacts.append(fabrication_path)
    artifacts.append(glb(f'{directory}/model.glb', objects))
    artifacts.append(stl(f'{directory}/model.stl', objects))
    artifacts.append(render(f'{directory}/preview.png', width, height, samples, denoise))
    artifacts.append(save(f'{directory}/model.blend'))
    result['preview'] = image_report(f'{directory}/preview.png')
    result['preview']['denoise_used'] = bpy.context.scene.cycles.use_denoising
    if not result['preview']['nonflat']:
        result['ok'] = False
        result['errors'].append('Rendered preview is flat; inspect camera, lighting and geometry')
    result['warnings'] = ['GLB has mesh and base material fallback; procedural shaders stay in .blend unless explicitly baked.',
                          'STL coordinates are millimeters; STL has no embedded unit/material metadata.']
    result['warnings'].extend(message for row in result['objects'] for message in row['warnings'])
    artifacts.append(_portfolio(directory, result))
    result['artifacts'] = [{'path': Path(p).relative_to(_OUTPUT_ROOT.resolve()).as_posix(),
                            'bytes': Path(p).stat().st_size,
                            'sha256': _hash_file(p)} for p in artifacts]
    Path(check_path).write_text(json.dumps(result, indent=2), 'utf8')
    print('HARLEY_DESIGN_REPORT ' + json.dumps(result, separators=(',', ':')))
    if not result['ok']:
        raise ValueError('; '.join(result['errors']))
    return result


def _hash_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _portfolio(directory, result):
    """A local, dependency-free handoff page showing the real render and files."""
    title = html.escape(Path(directory).name.replace('_', ' ').replace('-', ' ').title())
    rows = ''.join(f'<tr><td>{html.escape(row["name"])}</td><td>'
                   + ' × '.join(f'{v:g}' for v in row['dimensions'])
                   + f'</td><td>{row["triangles"]:,}</td><td>{"Closed" if row["watertight"] else "Open"}</td></tr>'
                   for row in result['objects'])
    links = ''.join(f'<a href="{name}">{label}<span>↗</span></a>' for name, label in (
        ('model.blend', 'Editable Blender project'), ('model.glb', 'GLB mesh preview'),
        ('model.stl', 'STL · millimeter coordinates'), ('checks.json', 'Geometry & artifact checks'),
        ('harley_blender.py', 'Reusable design tools')))
    if Path(output(f'{directory}/design.py')).is_file():
        links += '<a href="design.py">Parametric Python source<span>↗</span></a>'
    links += ''.join('<p role="note">'+html.escape(message)+'</p>'
                     for row in result['objects'] for message in row.get('warnings', []))
    page = '''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>TITLE · Design study</title><style>
:root{color-scheme:dark;font:16px/1.55 system-ui,sans-serif;background:#121b20;color:#e5eee9}*{box-sizing:border-box}
body{margin:0}main{max-width:1440px;margin:auto;padding:4vw}header{display:flex;align-items:end;justify-content:space-between;gap:2rem;border-bottom:1px solid #45605f;padding-bottom:2rem}
.eyebrow{font:12px ui-monospace,monospace;letter-spacing:.18em;text-transform:uppercase;color:#9dc1b2}h1{font:clamp(36px,6vw,84px)/1.05 Georgia,serif;font-weight:400;margin:1rem 0 0}header p{max-width:25rem;color:#b4c8c6}
.study{display:grid;grid-template-columns:minmax(0,1.7fr) minmax(230px,1fr);gap:3vw;margin-top:3vw}figure{margin:0}img{display:block;width:100%;height:auto;background:#253139;border-radius:2px}figcaption{font:12px ui-monospace,monospace;color:#aac0ba;margin-top:1rem}
h2{font:24px Georgia,serif;margin:0 0 1rem}a{color:#c1e3ce;text-decoration:none;display:flex;justify-content:space-between;border-top:1px solid #39514f;padding:14px 0}a:hover{color:white}aside p{color:#aac0ba;font-size:14px}
table{border-collapse:collapse;width:100%;margin-top:2rem;text-align:left;font-size:14px}th,td{padding:14px 10px;border-bottom:1px solid #39514f}th{font-size:12px;color:#9dc1b2}footer{color:#9bb4ae;font-size:13px;margin-top:2rem;max-width:950px}@media(max-width:800px){.study{grid-template-columns:1fr}header{display:block}main{padding:24px}table{font-size:12px}td,th{padding:10px 4px}}
</style><main><header><div><div class="eyebrow">Local workshop / parametric design</div><h1>TITLE</h1></div><p>A dimensional mesh study with editable geometry, procedural materials and reproducible source.</p></header>
<section class="study"><figure><img src="preview.png" alt="Rendered product study: TITLE"><figcaption>CPU render · Blender VERSION · SIZE</figcaption></figure><aside><h2>Open the work</h2>LINKS<p>Shape, color, material grain, camera and light remain editable in Blender. The source records the construction parameters.</p></aside></section>
<table><thead><tr><th>Part</th><th>Measured XYZ · scene units</th><th>Triangles</th><th>Topology</th></tr></thead><tbody>ROWS</tbody></table>
<footer>These are mesh checks, not manufacturing certification. Self-intersections, minimum wall thickness, mechanical strength and fit need separate review. STL has no unit metadata; this export uses millimeters. GLB carries a base material fallback; procedural textures remain editable in the Blender project. No STEP solid is supplied.</footer></main></html>'''
    preview = result['preview']
    for token, value in (('TITLE', title), ('VERSION', html.escape(result['blender'])),
                         ('SIZE', f'{preview["width"]} × {preview["height"]}'), ('LINKS', links), ('ROWS', rows)):
        page = page.replace(token, value)
    path = output(f'{directory}/index.html')
    Path(path).write_text(page, 'utf8')
    return path


_RECIPES = {
    'desk_organizer': {
        'description': 'Rounded divided catchall: one closed mesh, three compartments and a cable notch.',
        'parameters': {'width': 180., 'depth': 110., 'height': 28., 'wall': 3.,
                       'color': (.035, .20, .17), 'directory': 'desk_organizer',
                       'render_width': 960, 'render_height': 720, 'samples': 32},
        'source': '''import harley_blender as h
import bpy
import math

PARAMETERS = PARAMETERS_VALUE
width, depth, height, wall = (PARAMETERS[k] for k in ('width', 'depth', 'height', 'wall'))
if min(width, depth) < 8*wall or height < 4*wall or wall <= 0:
    raise ValueError('Need width/depth >= 8 walls, height >= 4 walls and positive wall')
h.clear()
h.units('mm')
radius = max(2*wall, min(width, depth)*.10)
tray = h.extrude('Three compartment tray', h.rounded_outline(width, depth, radius), height)
cavity = h.extrude('Interior cutter', h.rounded_outline(width-2*wall, depth-2*wall, radius-wall), height+wall, z=wall)
h.boolean(tray, cavity)
# Rear compartment spans the full width; the front is divided asymmetrically.
divider_y = depth*.08
divider = h.box('Cross divider', (width-wall, wall, height-wall/2), (0, divider_y, (height+wall/2)/2))
h.boolean(tray, divider, 'UNION')
front_depth = depth/2 + divider_y
divider = h.box('Short divider', (wall, front_depth, height-wall/2), (width*.12, (divider_y-depth/2)/2, (height+wall/2)/2))
h.boolean(tray, divider, 'UNION')
# A rounded charging-cable relief through the rear rim.
notch = h.cylinder('Cable notch cutter', wall*1.5, wall*4, (width*.28, depth/2, height), vertices=48)
notch.rotation_euler.x = math.pi/2
h.boolean(tray, notch)
h.checked_bevel(tray, width=wall*.16, segments=3)
h.surface(tray, 'Satin mineral green', 'polymer', color=PARAMETERS['color'], scale=95, bump=.075)
tray['design_notes'] = 'Three storage compartments; rounded corners; rear cable relief. Nominal floor and walls set by wall.'
tray['parameters_json'] = __import__('json').dumps(PARAMETERS)
parts = [tray]
h.studio(parts, PARAMETERS['render_width'], PARAMETERS['render_height'])
h.bundle(PARAMETERS['directory'], parts, source=__file__,
         width=PARAMETERS['render_width'], height=PARAMETERS['render_height'], samples=PARAMETERS['samples'],
         expected_dimensions={tray.name: (width, depth, height)})
''',
    },
    'turned_vessel': {
        'description': 'Closed revolved vessel with an open mouth, real inner wall and foot; editable radial profile.',
        'parameters': {'radius': 45., 'height': 100., 'wall': 3., 'color': (.30, .09, .035),
                       'directory': 'turned_vessel', 'render_width': 960, 'render_height': 720, 'samples': 32},
        'source': '''import harley_blender as h
PARAMETERS = PARAMETERS_VALUE
r, z, t = (PARAMETERS[k] for k in ('radius', 'height', 'wall'))
if t <= 0 or r < 5*t or z < 8*t:
    raise ValueError('Need positive wall, radius >= 5 walls and height >= 8 walls')
h.clear()
h.units('mm')
# Start on the bottom axis; follow the exterior, lip and inner floor back to axis.
profile = [(0,0),(.65*r,0),(.69*r,t),(.72*r,.12*z),(r,.7*z),(.94*r,z-t),(.9*r,z),
           (.9*r-t,z),(.94*r-t,z-t),(r-t,.7*z),(.72*r-t,.12*z),(.65*r-t,t),(0,t)]
vessel = h.lathe('Terracotta vessel', profile, segments=96)
h.modifier(vessel, 'BEVEL', width=t*.15, segments=3)
h.smooth(vessel)
h.surface(vessel, 'Kiln terracotta', 'ceramic', color=PARAMETERS['color'], scale=32, bump=.2)
vessel['parameters_json'] = __import__('json').dumps(PARAMETERS)
parts = [vessel]
h.studio(parts, PARAMETERS['render_width'], PARAMETERS['render_height'], direction=(1,-1.4,.9))
h.bundle(PARAMETERS['directory'], parts, source=__file__, width=PARAMETERS['render_width'],
         height=PARAMETERS['render_height'], samples=PARAMETERS['samples'])
''',
    },
}


def recipes():
    """Discover recipes and editable default parameters without building a scene."""
    return {name: {'description': item['description'], 'parameters': dict(item['parameters'])}
            for name, item in _RECIPES.items()}


def recipe_source(name, **parameters):
    """Return complete editable Python, suitable for saving in /work then run_blender."""
    item = _RECIPES[name]
    if set(parameters)-set(item['parameters']):
        raise ValueError(f'Unknown parameters: {sorted(set(parameters)-set(item["parameters"]))}')
    values = {**item['parameters'], **parameters}
    return item['source'].replace('PARAMETERS_VALUE', repr(values))


def recipe(name, **parameters):
    """Build an example and deliver its source/artifacts; adapt the source freely."""
    source = recipe_source(name, **parameters)
    directory = parameters.get('directory', _RECIPES[name]['parameters']['directory'])
    path = output(f'{directory}/design.py')
    Path(path).write_text(source, 'utf8')
    exec(compile(source, path, 'exec'), {'__name__': '__main__', '__file__': path})
    return json.loads(Path(output(f'{directory}/checks.json')).read_text('utf8'))


# --- Generated and external meshes (2026-11-29) -------------------------------------
# A generated mesh (for example from design_generate_mesh) is a starting shape. These
# helpers bring it into the scene as one editable object and combine it with modeled
# parts; they do not judge or repair design quality.

def _data_file(path):
    root = _OUTPUT_ROOT.resolve()
    text = str(path)
    candidate = (Path(text) if text.startswith('/') else root / text).resolve()
    if not candidate.is_relative_to(root) or not candidate.is_file():
        raise ValueError(f'{text} is not an existing file inside /data. Generated Hunyuan3D meshes are GLBs under '
                         '/data/imports/<sha256>/; harley_blender.generated_meshes() lists them and design_list '
                         'shows each mesh with its vm_files paths')
    return candidate


def _join(meshes, name):
    target = meshes[0]
    if len(meshes) > 1:
        with bpy.context.temp_override(active_object=target, object=target, selected_objects=meshes,
                                       selected_editable_objects=meshes):
            bpy.ops.object.join()
    target.name = name
    target.data.name = name
    return target


def _local_bounds(obj):
    points = [vertex.co for vertex in obj.data.vertices]
    if not points:
        raise ValueError(f'{obj.name} has no vertices')
    low = Vector(tuple(min(p[i] for p in points) for i in range(3)))
    high = Vector(tuple(max(p[i] for p in points) for i in range(3)))
    return low, high


def import_mesh(path, name=None, longest_side=None, center=True, ground=True):
    """Import a /data GLB, glTF, OBJ or STL as ONE mesh object with transforms baked in.

    longest_side scales it uniformly so its largest dimension is that many scene units
    (millimetres after units('mm')). center puts its X/Y middle at the origin and ground
    puts its lowest point at z=0. Blender converts glTF Y-up to Z-up on import. Imported
    cameras, lights and empties are removed; the original file is never modified.
    """
    source = _data_file(path)
    _drop_startup_cube()
    before = set(bpy.data.objects)
    suffix = source.suffix.lower()
    if suffix in {'.glb', '.gltf'}:
        bpy.ops.import_scene.gltf(filepath=str(source))
    elif suffix == '.obj':
        bpy.ops.wm.obj_import(filepath=str(source))
    elif suffix == '.stl':
        bpy.ops.wm.stl_import(filepath=str(source))
    elif suffix == '.blend':
        raise ValueError('import_mesh reads mesh files (.glb, .gltf, .obj, .stl). A .blend is a saved scene: '
                         'reopen it with harley_blender.reopen(path) or bpy.ops.wm.open_mainfile, or append objects '
                         'with bpy.ops.wm.append. For the original generated mesh use its GLB from '
                         'harley_blender.generated_meshes() rather than a re-exported STL')
    else:
        raise ValueError('import_mesh reads .glb, .gltf, .obj or .stl files; harley_blender.generated_meshes() '
                         'lists the generated GLBs in /data/imports')
    created = [obj for obj in bpy.data.objects if obj not in before]
    meshes = [obj for obj in created if obj.type == 'MESH']
    if not meshes:
        for obj in created:
            bpy.data.objects.remove(obj, do_unlink=True)
        raise ValueError('The file contained no mesh objects')
    for obj in meshes:
        if obj.data.users > 1:
            obj.data = obj.data.copy()
        matrix = obj.matrix_world.copy()
        obj.parent = None
        obj.data.transform(matrix)
        obj.matrix_world = Matrix.Identity(4)
    for obj in created:
        if obj.type != 'MESH':
            bpy.data.objects.remove(obj, do_unlink=True)
    obj = _join(meshes, name or source.stem)
    low, high = _local_bounds(obj)
    if longest_side is not None:
        size = max(high - low)
        if size <= 0:
            raise ValueError('The imported mesh has no extent to scale')
        factor = _positive(longest_side, 'longest_side') / size
        obj.data.transform(Matrix.Scale(factor, 4))
        low, high = _local_bounds(obj)
    middle = (low + high) / 2
    shift = Vector((middle.x if center else 0, middle.y if center else 0, low.z if ground else 0))
    obj.data.transform(Matrix.Translation(-shift))
    obj.data.update()
    obj['harley_mesh_source_path'] = source.relative_to(_OUTPUT_ROOT.resolve()).as_posix()
    obj['harley_mesh_source_sha256'] = _hash_file(source)
    bpy.context.view_layer.update()
    return obj


def split_parts(obj, name=None):
    """Separate loose parts into objects, largest first, named <name>_1, <name>_2, ...

    A generated pair or set becomes one object per item (refine one, then mirror or copy it);
    tiny pieces are usually background leftovers. Origins move to each part's centre without
    moving any geometry. Returns the list of parts ([obj] when it is already one piece).
    """
    if obj.type != 'MESH':
        raise ValueError('split_parts needs a mesh object')
    base = name or obj.name
    with _selected([obj]):
        bpy.ops.object.mode_set(mode='EDIT')
        bpy.ops.mesh.select_all(action='SELECT')
        bpy.ops.mesh.separate(type='LOOSE')
        bpy.ops.object.mode_set(mode='OBJECT')
        parts = [part for part in bpy.context.selected_objects if part.type == 'MESH']
        bpy.ops.object.origin_set(type='ORIGIN_GEOMETRY', center='BOUNDS')
    parts.sort(key=lambda part: -len(part.data.polygons))
    for index, part in enumerate(parts):
        part.name = part.data.name = f'_split_{index}'
    for index, part in enumerate(parts, 1):
        part.name = part.data.name = base if len(parts) == 1 else f'{base}_{index}'
    bpy.context.view_layer.update()
    return parts


def fit(obj, longest=None, dimensions=None):
    """Scale an object (and bake the scale) to a longest side or to (x, y, z) sizes; None keeps an axis."""
    if (longest is None) == (dimensions is None):
        raise ValueError('Give either longest or dimensions')
    low, high = bounds([obj])
    size = high - low
    if longest is not None:
        factor = _positive(longest, 'longest') / max(size)
        scale = (factor, factor, factor)
    else:
        if len(dimensions) != 3:
            raise ValueError('dimensions needs three values (None keeps that axis)')
        scale = tuple(1. if target is None else _positive(target, 'dimension') / size[i]
                      for i, target in enumerate(dimensions))
    obj.scale = tuple(obj.scale[i] * scale[i] for i in range(3))
    with _selected([obj]):
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    return obj


def align(obj, target=None, x='center', y='center', z=None, offset=(0, 0, 0), to=(0, 0, 0)):
    """Move obj so its bounding box meets target's box (or the point `to`) on each axis.

    Per axis: 'min', 'center', 'max' match those sides; 'above' puts obj's min at the
    target's max; 'below' puts obj's max at the target's min; None leaves the axis.
    offset is added afterwards, in scene units.
    """
    low, high = bounds([obj])
    if target is not None:
        t_low, t_high = bounds([target])
    else:
        t_low = t_high = Vector(to)
    move = Vector((0, 0, 0))
    for index, mode in enumerate((x, y, z)):
        if mode is None:
            continue
        mine = {'min': low[index], 'center': (low[index] + high[index]) / 2, 'max': high[index],
                'above': low[index], 'below': high[index]}
        theirs = {'min': t_low[index], 'center': (t_low[index] + t_high[index]) / 2, 'max': t_high[index],
                  'above': t_high[index], 'below': t_low[index]}
        if mode not in mine:
            raise ValueError("Axis modes are 'min', 'center', 'max', 'above', 'below' or None")
        move[index] = theirs[mode] - mine[mode]
    obj.location = obj.location + move + Vector(offset)
    bpy.context.view_layer.update()
    return obj


def join(objects, name=None):
    """Join mesh objects into the first one (modifiers are applied first)."""
    meshes = [obj for obj in objects if obj.type == 'MESH']
    if len(meshes) != len(objects) or not meshes:
        raise ValueError('join needs mesh objects')
    for obj in meshes:
        if obj.modifiers:
            apply(obj)
    return _join(meshes, name or meshes[0].name)


def remesh(obj, voxel_size, adaptivity=0.):
    """Voxel remesh into one closed surface (useful before Booleans or printing); fine detail
    smaller than voxel_size is lost, so compare renders afterwards."""
    mod = modifier(obj, 'REMESH', mode='VOXEL', voxel_size=_positive(voxel_size, 'voxel_size'),
                   adaptivity=float(adaptivity))
    return apply(obj, mod)


def decimate(obj, max_faces):
    """Reduce a heavy mesh to about max_faces triangles (collapse decimation)."""
    triangles = sum(len(face.vertices) - 2 for face in obj.data.polygons)
    if triangles > int(max_faces):
        apply(obj, modifier(obj, 'DECIMATE', ratio=max(.001, int(max_faces) / triangles)))
    return obj


def replace(old, new, keep_old=False):
    """Put new where old was (bounding-box centre), take its name and materials if new has none."""
    align(new, old, x='center', y='center', z='center')
    if not new.data.materials and getattr(old.data, 'materials', None):
        for mat in old.data.materials:
            new.data.materials.append(mat)
    name = old.name
    if keep_old:
        old.name = name + '_previous'
        old.hide_render = old.hide_viewport = True
    else:
        bpy.data.objects.remove(old, do_unlink=True)
    new.name = name
    return new


def inventory():
    scene = bpy.context.scene
    return {"objects": {obj.name: obj.type for obj in scene.objects},
            "camera": scene.camera.name if scene.camera else None,
            "materials": sorted(mat.name for mat in bpy.data.materials),
            "frames": [scene.frame_start, scene.frame_end]}


# ---------------------------------------------------------------------------
# Assembling generated parts and fitting outfits to Harley's avatar.
# design_generate_mesh (component=<name> or batch=[names]) puts one GLB per part in
# /data/imports; these helpers place, connect and check them. They are conveniences:
# the full bpy API stays available, and no report here replaces looking at renders.

def generated_meshes(project=None):
    """Hunyuan3D GLBs imported by design_generate_mesh, newest first.

    Returns [{'path', 'project', 'mesh_id'}]; each GLB has a Z-up .stl twin beside it. design_list
    shows which declared component each mesh belongs to. A .blend is a saved scene, not a mesh file.
    """
    rows = []
    for path in _OUTPUT_ROOT.glob('imports/*/*-mesh-*.glb'):
        owner, _, rest = path.stem.partition('-mesh-')
        if project is None or owner == project:
            rows.append({'path': str(path), 'project': owner, 'mesh_id': 'mesh-' + rest,
                         'modified': path.stat().st_mtime})
    rows.sort(key=lambda row: -row['modified'])
    return [{key: row[key] for key in ('path', 'project', 'mesh_id')} for row in rows]


_AXES = {'x': (1, 0, 0), '-x': (-1, 0, 0), 'y': (0, 1, 0), '-y': (0, -1, 0), 'z': (0, 0, 1), '-z': (0, 0, -1)}
# side -> (axis index, align mode). Blender front view looks along +Y, so 'front' is -Y.
_SIDES = {'top': (2, 'above'), 'bottom': (2, 'below'), 'front': (1, 'below'), 'back': (1, 'above'),
          '+x': (0, 'above'), '-x': (0, 'below')}


def orient(obj, rotate_deg=(0, 0, 0), up=None):
    """Turn a part about its bounding-box centre and bake the rotation into its mesh.

    up='x', '-y', ... first turns that axis of the part to +Z (a part generated lying on its side);
    rotate_deg=(x, y, z) degrees is applied afterwards. The centre stays where it was.
    """
    if obj.type != 'MESH':
        raise ValueError('orient needs a mesh object')
    rotation = Matrix.Identity(4)
    if up is not None:
        if up not in _AXES:
            raise ValueError("up is one of 'x', '-x', 'y', '-y', 'z', '-z'")
        rotation = Vector(_AXES[up]).rotation_difference(Vector((0, 0, 1))).to_matrix().to_4x4()
    if len(rotate_deg) != 3:
        raise ValueError('rotate_deg needs three angles (x, y, z) in degrees')
    for index, angle in enumerate(rotate_deg):
        if angle:
            rotation = Matrix.Rotation(math.radians(float(angle)), 4, 'XYZ'[index]) @ rotation
    low, high = bounds([obj])
    centre = (low + high) / 2
    obj.matrix_world = Matrix.Translation(centre) @ rotation @ Matrix.Translation(-centre) @ obj.matrix_world
    with _selected([obj]):
        bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
    bpy.context.view_layer.update()
    return obj


def attach(part, target, side='top', gap=0., offset=(0, 0, 0), centre=True):
    """Put part against one side of target's bounding box, centred on the other two axes.

    side: 'top', 'bottom', 'front' (-Y, toward Blender's front view), 'back', '+x' or '-x'.
    gap > 0 leaves space; gap < 0 sinks the part in by that much (e.g. gap=-2 embeds 2 mm).
    offset moves it afterwards; centre=False keeps its position on the other axes.
    Bounding boxes touching does not mean surfaces touch: check with contact(part, target).
    """
    if side not in _SIDES:
        raise ValueError(f"side is one of {', '.join(_SIDES)}")
    axis, mode = _SIDES[side]
    modes = ['center' if centre else None] * 3
    modes[axis] = mode
    shift = Vector((0, 0, 0))
    shift[axis] = float(gap) if mode == 'above' else -float(gap)
    return align(part, target, x=modes[0], y=modes[1], z=modes[2], offset=Vector(offset) + shift)


def _world_mesh(obj):
    """Evaluated world-space vertices and polygons (posed, with modifiers)."""
    depsgraph = bpy.context.evaluated_depsgraph_get()
    evaluated = obj.evaluated_get(depsgraph)
    data = evaluated.to_mesh()
    try:
        matrix = evaluated.matrix_world.copy()
        vertices = [matrix @ vertex.co for vertex in data.vertices]
        polygons = [tuple(polygon.vertices) for polygon in data.polygons]
    finally:
        evaluated.to_mesh_clear()
    if not polygons:
        raise ValueError(f'{obj.name} has no faces')
    return vertices, polygons


def _tree(obj):
    from mathutils.bvhtree import BVHTree
    vertices, polygons = _world_mesh(obj)
    return BVHTree.FromPolygons(vertices, polygons), vertices


def _sample(points, count=3000):
    step = max(1, len(points) // count)
    return points[::step]


def contact(a, b):
    """How two parts meet: {'gap': nearest surface distance (0 when they intersect), 'intersecting',
    'crossing_faces'}, in scene units. A large gap means a floating part; intersecting parts
    interpenetrate (wanted for an embedded joint, a defect for parts meant only to touch)."""
    tree_a, points_a = _tree(a)
    tree_b, points_b = _tree(b)
    crossing = tree_a.overlap(tree_b)
    gap = 0.
    if not crossing:
        gap = min(min(tree_b.find_nearest(p)[3] for p in _sample(points_a)),
                  min(tree_a.find_nearest(p)[3] for p in _sample(points_b)))
    return {'a': a.name, 'b': b.name, 'gap': round(gap, 6), 'intersecting': bool(crossing),
            'crossing_faces': len(crossing)}


def _mirror_copy(obj, name, axis='x'):
    """Mirrored copy across the world plane through the origin normal to axis, normals kept outward."""
    if axis not in ('x', 'y', 'z'):
        raise ValueError("mirror axis is 'x', 'y' or 'z'")
    copy = obj.copy()
    copy.data = obj.data.copy()
    bpy.context.collection.objects.link(copy)
    matrix = Matrix.Scale(-1, 4, Vector(_AXES[axis])) @ obj.matrix_world
    copy.parent = None
    copy.data.transform(matrix)
    copy.matrix_world = Matrix.Identity(4)
    if matrix.determinant() < 0:
        mesh_data = bmesh.new()
        mesh_data.from_mesh(copy.data)
        bmesh.ops.reverse_faces(mesh_data, faces=list(mesh_data.faces))
        mesh_data.to_mesh(copy.data)
        mesh_data.free()
    copy.name = copy.data.name = name
    copy.data.update()
    return copy


def _plan(plan):
    if isinstance(plan, (str, Path)):
        text = str(plan)
        path = (Path(text) if text.startswith('/') else _OUTPUT_ROOT / text).resolve()
        if not (path.is_relative_to(Path('/data').resolve()) or path.is_relative_to(Path('/work').resolve())):
            raise ValueError('A plan file must be in /data or /work')
        plan = json.loads(path.read_text('utf8'))
    if not isinstance(plan, dict) or not isinstance(plan.get('parts'), list) or not plan['parts']:
        raise ValueError('plan needs a non-empty "parts" list')
    return plan


def assemble(plan):
    """Build a design from generated part meshes in one call and return a report dict.

    plan (a dict, or a JSON file path in /data or /work):
      {"units": "mm",
       "parts": [
         {"name": "upper", "mesh": "/data/imports/<sha>/shoe-mesh-<id>.glb", "longest": 262},
         {"name": "sole", "mesh": "<glb path>", "longest": 270, "up": "z", "rotate_deg": [0, 0, 0],
          "attach": {"to": "upper", "side": "bottom", "gap": -2, "offset": [0, 0, 0]}},
         {"name": "heel", "object": "Heel", "location": [0, 60, 0]},
         {"name": "shoe_r", "mirror": {"of": "upper", "axis": "x"}, "offset": [0, 0, 0]}],
       "outfit": {"garments": [{"part": "shirt", "slot": "top"},
                               {"part": "trousers", "slot": "bottom", "length": 0.95}],
                  "export": "outfit_project/outfit_v1.glb", "pose_check": true}}
    Parts are built in order: mesh imports a GLB/OBJ/STL (longest = real longest side in scene units),
    object reuses a scene object, mirror copies an earlier part. attach places it against an earlier
    part (see attach); location puts its bounding-box bottom centre at a point. With "outfit", Harley's
    avatar is imported first (metres) and each garment part is fitted to it with fit_garment, then
    optionally checked in motion with pose_check and exported for wardrobe_install with export_outfit.
    The report lists each part's size and position, attach contacts, fit results and warnings.
    """
    plan = _plan(plan)
    outfit = plan.get('outfit')
    report = {'parts': {}, 'contacts': [], 'warnings': []}
    provenance = {'version': 1, 'source': 'pandora.assembly', 'status': 'building',
                  'parts': [], 'correctness_verified': False}
    bpy.context.scene['pandora_assembly_inputs'] = json.dumps(provenance)
    avatar = None
    if outfit is not None:
        avatar = import_avatar(outfit.get('avatar'))
        report['avatar'] = {'rig': avatar['rig'].name, 'body': avatar['body'].name, 'path': avatar['path']}
    elif plan.get('units'):
        units(plan['units'])
    built = {}
    for index, row in enumerate(plan['parts']):
        name = row.get('name') or f'part_{index + 1}'
        if name in built:
            raise ValueError(f'Part name {name!r} is used twice')
        if 'mesh' in row:
            obj = import_mesh(row['mesh'], name, longest_side=row.get('longest'))
        elif 'object' in row:
            obj = bpy.data.objects.get(row['object'])
            if obj is None:
                raise ValueError(f"Part {name!r}: no object named {row['object']!r} in the scene")
            if 'longest' in row:
                fit(obj, longest=row['longest'])
        elif 'mirror' in row:
            source = built.get(row['mirror'].get('of'))
            if source is None:
                raise ValueError(f'Part {name!r}: mirror.of must name an earlier part')
            obj = _mirror_copy(source, name, row['mirror'].get('axis', 'x'))
        else:
            raise ValueError(f'Part {name!r} needs mesh, object or mirror')
        if row.get('up') or any(row.get('rotate_deg', (0, 0, 0))):
            orient(obj, row.get('rotate_deg', (0, 0, 0)), row.get('up'))
        joint = row.get('attach')
        if joint:
            target = built.get(joint.get('to'))
            if target is None:
                raise ValueError(f'Part {name!r}: attach.to must name an earlier part')
            attach(obj, target, joint.get('side', 'top'), joint.get('gap', 0), joint.get('offset', (0, 0, 0)),
                   joint.get('centre', True))
            meeting = contact(obj, target)
            report['contacts'].append(meeting)
            low, high = bounds([obj])
            if float(joint.get('gap', 0)) <= 0 and meeting['gap'] > max(high - low) * .02:
                report['warnings'].append(f"{name} floats {meeting['gap']:.4g} from {target.name}: use a negative "
                                          'gap or an offset so the surfaces meet')
        elif 'location' in row:
            align(obj, None, x='center', y='center', z='min', to=row['location'])
        if 'offset' in row and not joint:
            obj.location = obj.location + Vector(row['offset'])
            bpy.context.view_layer.update()
        built[name] = obj
        low, high = bounds([obj])
        report['parts'][name] = {'object': obj.name, 'size': [round(v, 4) for v in high - low],
                                 'low': [round(v, 4) for v in low], 'high': [round(v, 4) for v in high]}
        if obj.get('harley_mesh_source_path') and obj.get('harley_mesh_source_sha256'):
            source_mesh = {'path': obj['harley_mesh_source_path'], 'sha256': obj['harley_mesh_source_sha256']}
            report['parts'][name]['source_mesh'] = source_mesh
            provenance['parts'].append({'name': name, **source_mesh})
    if outfit is not None:
        garments = []
        for row in outfit.get('garments', []):
            source = built.get(row.get('part'))
            if source is None:
                raise ValueError('Each outfit garment names an earlier part with "part"')
            options = {key: row[key] for key in ('length', 'method', 'clearance', 'ease', 'reach', 'thickness',
                                                 'color', 'top', 'max_displacement') if key in row}
            garment = fit_garment(source, row.get('slot'), avatar, **options)
            garments.append(garment)
            fitted = json.loads(garment['fit_report'])
            report['parts'][row['part']]['fit'] = fitted
            for part in provenance['parts']:
                if part['name'] == row['part']:
                    part['fit_method'] = fitted['method']
            report['warnings'].extend(fitted['warnings'])
        if outfit.get('pose_check') and garments:
            report['pose_check'] = pose_check(garments, avatar)
            report['warnings'].extend(report['pose_check']['warnings'])
        if outfit.get('export') and garments:
            report['export'] = export_outfit(outfit['export'], garments, avatar)
    provenance['status'] = 'assembled'
    bpy.context.scene['pandora_assembly_inputs'] = json.dumps(provenance)
    report['assembly_inputs'] = provenance
    return report


# Clothing slots draw on the body vertices mostly driven by these bones; the generated
# garment then decides how much of that area it covers (sleeve length, hem, trouser length).
_SLOT_BONES = {'top': {'pelvis', 'spine_01', 'spine_02', 'spine_03', 'chest_l', 'chest_r', 'clavicle_l',
                       'clavicle_r', 'upperarm_l', 'upperarm_r', 'lowerarm_l', 'lowerarm_r', 'neck_01'},
               'bottom': {'pelvis', 'spine_01', 'glute_l', 'glute_r', 'thigh_l', 'thigh_r', 'calf_l', 'calf_r'}}
_TORSO_BONES = {'pelvis', 'spine_01', 'spine_02', 'spine_03'}


def _avatar_file(path=None):
    if path:
        return _data_file(path)
    found = sorted(_OUTPUT_ROOT.glob('imports/*/harley-reference.glb'), key=lambda p: p.stat().st_mtime)
    if not found:
        raise ValueError('No avatar copy in /data yet: run the mini_task operation wardrobe_source (it copies the '
                         'current rigged avatar to /data/imports/<sha256>/harley-reference.glb), then import_avatar()')
    return found[-1]


def import_avatar(path=None, show_outfits=False):
    """Import Harley's current rigged avatar as the fitting reference (metres, rest pose).

    path defaults to the newest harley-reference.glb that wardrobe_source copied into /data.
    Returns {'rig', 'body', 'outfits', 'path'}: the armature, the body mesh, and the built-in
    outfit pieces by name (hidden unless show_outfits). Do not edit or rename the rig or its
    bones; export_outfit binds garments to the live avatar by bone name. Sets units('m').
    """
    source = _avatar_file(path)
    _drop_startup_cube()
    if abs(bpy.context.scene.unit_settings.scale_length - 1) > 1e-9:
        units('m')
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(source))
    created = [obj for obj in bpy.data.objects if obj not in before]
    rig = next((obj for obj in created if obj.type == 'ARMATURE'), None)
    if rig is None:
        raise ValueError(f'{source} has no armature')
    meshes = [obj for obj in created if obj.type == 'MESH']
    skinned = [obj for obj in meshes if obj.find_armature() is rig]
    body = next((obj for obj in skinned if obj.name.split('.')[0] == 'Harley_Body'), None) or max(
        (obj for obj in skinned if not obj.get('outfit')), key=lambda obj: len(obj.data.vertices))
    rig.data.pose_position = 'REST'
    rig['harley_avatar'] = str(source)
    with source.open('rb') as stream:
        rig['harley_avatar_source_sha256'] = hashlib.file_digest(stream, 'sha256').hexdigest()
    body['harley_avatar_body'] = True
    outfits = {}
    for obj in meshes:
        if obj.get('outfit') or obj.find_armature() is not rig:
            if obj.get('outfit'):
                outfits.setdefault(str(obj['outfit']), []).append(obj.name)
            if not show_outfits:
                obj.hide_set(True)
                obj.hide_render = True
    bpy.context.view_layer.update()
    return {'rig': rig, 'body': body, 'outfits': outfits, 'path': str(source)}


def _avatar_parts(avatar=None):
    if isinstance(avatar, dict):
        return avatar['rig'], avatar['body']
    rigs = [obj for obj in bpy.data.objects if obj.type == 'ARMATURE' and obj.get('harley_avatar')]
    bodies = [obj for obj in bpy.data.objects if obj.get('harley_avatar_body')]
    if not rigs or not bodies:
        raise ValueError('Import the avatar first: avatar = harley_blender.import_avatar()')
    return rigs[-1], bodies[-1]


def scene_identity():
    """Observe actual scene bindings and source files, never infer identity from names.

    Object properties are editable provenance hints, not proof that a body/rig is
    the original or unchanged. This check neither imports nor edits anything.
    """
    objects = list(bpy.context.scene.objects)
    rigs = [obj for obj in objects if obj.type == 'ARMATURE']
    bound = [obj for obj in objects if obj.type == 'MESH' and obj.find_armature() in rigs]
    def weighted(obj):
        bones = set(obj.find_armature().data.bones.keys())
        groups = {group.index for group in obj.vertex_groups if group.name in bones}
        return bool(groups) and any(g.group in groups and g.weight > 0
                                    for vertex in obj.data.vertices for g in vertex.groups)
    skinned = [obj for obj in bound if weighted(obj)]
    candidates = []
    for rig in rigs:
        source_name = rig.get('harley_avatar')
        if not isinstance(source_name, str):
            continue
        bodies = [obj for obj in skinned if obj.find_armature() is rig and obj.get('harley_avatar_body')]
        recorded = rig.get('harley_avatar_source_sha256')
        row = dict(rig=rig.name, bone_count=len(rig.data.bones), body_meshes=[obj.name for obj in bodies],
                   source_path=source_name, source_sha256=None, recorded_source_matches=False,
                   actual_skin_binding=bool(bodies), identity_verified=False)
        try:
            source = _data_file(source_name)
            if source.suffix.lower() != '.glb':
                raise ValueError('Avatar reference must be an observed GLB source.')
            with source.open('rb') as stream:
                row['source_sha256'] = hashlib.file_digest(stream, 'sha256').hexdigest()
            row['source_path'] = source.relative_to(_OUTPUT_ROOT.resolve()).as_posix()
            row['recorded_source_matches'] = (isinstance(recorded, str) and recorded == row['source_sha256'])
        except (OSError, ValueError, TypeError) as exc:
            row['source_warning'] = str(exc)[:180]
        candidates.append(row)
    associated = any(row['recorded_source_matches'] and row['actual_skin_binding'] for row in candidates)
    return dict(source='pandora.scene_identity', armature_count=len(rigs), armature_bound_mesh_count=len(bound),
                bone_count=sum(len(rig.data.bones) for rig in rigs), skinned_mesh_count=len(skinned),
                visible_skinned_mesh_count=sum(not obj.hide_render for obj in skinned),
                avatar_reference_candidates=candidates, source_bound_avatar_candidate=associated,
                identity_verified=False, body_unchanged_verified=False, rig_unchanged_verified=False,
                scene_modified=False,
                scope='Counts and current source-file hashes are observed. Editable tags only identify candidates; '
                      'they do not prove original identity, unchanged body/hair/face/rig, fit, motion or installation.',
                wardrobe_next=('For avatar fitting, run wardrobe_source and import_avatar on its observed GLB; '
                               'then body_region, fit_garment and outfit_status. An isolated generated outfit or '
                               'a mesh named body_1 is not the existing avatar. Do not invent a body to fill this gap.'
                               if not associated else
                               'Inspect actual outfit_status bindings and pose_check; source association alone '
                               'does not verify fit or preservation.'))


def outfit_status(garments=None, avatar=None):
    """Read-only fitting/rig readiness, using measured scene units and actual skin bindings.

    Pass candidate or fitted garment objects; omitted means existing fitted garments.
    This does not import, fit, alter weights, switch poses or certify collision clearance.
    Run import_avatar and body_region before fitting, then inspect fit_report/pose_check.
    """
    scene = bpy.context.scene
    garments = ([obj for obj in scene.objects if obj.get('harley_garment')] if garments is None else
                [garments] if hasattr(garments, 'type') else list(garments))
    result = {'source':'pandora.outfit_status', 'unit_scale_meters':scene.unit_settings.scale_length,
              'avatar_present':False, 'ready_for_pose_check':False, 'garments':[], 'warnings':[],
              'fit_verified':False, 'scene_modified':False}
    try:
        rig, body = _avatar_parts(avatar)
    except (ValueError,KeyError,TypeError) as exc:
        result['warnings'].append(str(exc))
        result['next'] = 'Use wardrobe_source, then import_avatar on its observed GLB path; an isolated outfit is not a fitted avatar'
        return result
    if rig.type != 'ARMATURE' or body.type != 'MESH' or body.find_armature() is not rig:
        result['warnings'].append('The supplied avatar needs its actual skinned body and matching armature')
        return result
    low, high = bounds([body])
    body_size = (high-low)*scene.unit_settings.scale_length
    result.update(avatar_present=True, rig=rig.name, body=body.name, body_dimensions_m=list(body_size),
                  pose_position=rig.data.pose_position)
    if not math.isclose(scene.unit_settings.scale_length,1.,rel_tol=1e-9):
        result['warnings'].append('Fitting helpers require metre coordinates; changing a unit label does not rescale existing mesh geometry')
    if not garments:
        result['warnings'].append('No fitted garments; pass candidate objects to inspect their actual binding')
    for garment in garments:
        if garment.type != 'MESH' or not garment.data.vertices:
            raise ValueError('outfit_status needs nonempty mesh garments.')
        armature = garment.find_armature()
        names = {group.index:group.name for group in garment.vertex_groups}
        bones = set(rig.data.bones.keys())
        unweighted = sum(not any(g.weight > 0 and names.get(g.group) in bones for g in vertex.groups)
                         for vertex in garment.data.vertices)
        gl, gh = bounds([garment])
        size = (gh-gl)*scene.unit_settings.scale_length
        slot = garment.get('clothingSlot')
        ready = (armature is rig and unweighted == 0 and slot in {'top','bottom'} and garment is not body)
        row = {'name':garment.name,'dimensions_m':list(size),'slot':slot,
               'armature':armature.name if armature else None,'unweighted_vertices':unweighted,
               'vertices':len(garment.data.vertices),'binding_ready':ready}
        if body_size.z > 0 and size.z/body_size.z > 3:
            row['scale_warning'] = 'Garment exceeds three body heights; inspect actual units and placement before fitting'
        result['garments'].append(row)
        if not ready:
            result['warnings'].append(garment.name+': actual skin binding, weights or top/bottom slot is missing')
    result['ready_for_pose_check'] = bool(garments) and not result['warnings']
    result['next'] = ('Run pose_check and matching dressed-avatar views; binding alone does not verify fit' if result['ready_for_pose_check'] else
                      'Measure body_region for the intended slot; fit_garment works on a copy and records fit_report. Preserve the avatar and original source.')
    return result


def _bone_z(rig, name, end='head'):
    bone = rig.data.bones.get(name)
    if bone is None:
        raise ValueError(f'The avatar rig has no {name!r} bone; outfit helpers expect the Harley rig bone names')
    return (rig.matrix_world @ getattr(bone, end + '_local')).z


def _dominant_bones(obj):
    """Name of the strongest vertex group per vertex (None when unweighted)."""
    names = {group.index: group.name for group in obj.vertex_groups}
    result = []
    for vertex in obj.data.vertices:
        best = max(vertex.groups, key=lambda item: item.weight, default=None)
        result.append(names.get(best.group) if best is not None and best.weight > 0 else None)
    return result


def body_region(slot='top', avatar=None):
    """Rest-pose bounds of the body area a clothing slot can cover, with key joint heights (metres).

    Returns {'low', 'high', 'size', 'levels'}; levels holds neck, shoulder, elbow, wrist, waist,
    hip, knee and ankle heights from the rig, useful for hem and sleeve lengths.
    """
    if slot not in _SLOT_BONES:
        raise ValueError("slot is 'top' or 'bottom'")
    rig, body = _avatar_parts(avatar)
    dominant = _dominant_bones(body)
    matrix = body.matrix_world
    points = [matrix @ vertex.co for vertex, bone in zip(body.data.vertices, dominant) if bone in _SLOT_BONES[slot]]
    if not points:
        raise ValueError('No body vertices are weighted to the expected Harley bones')
    low = Vector(tuple(min(p[i] for p in points) for i in range(3)))
    high = Vector(tuple(max(p[i] for p in points) for i in range(3)))
    levels = {'neck': _bone_z(rig, 'neck_01'), 'shoulder': _bone_z(rig, 'upperarm_l'),
              'elbow': _bone_z(rig, 'lowerarm_l'), 'wrist': _bone_z(rig, 'hand_l'),
              'waist': _bone_z(rig, 'spine_01'), 'hip': _bone_z(rig, 'pelvis'),
              'knee': _bone_z(rig, 'calf_l'), 'ankle': _bone_z(rig, 'foot_l')}
    return {'low': low, 'high': high, 'size': high - low, 'levels': {k: round(v, 4) for k, v in levels.items()}}


def _garment_profile(garment):
    """World bounds whose top ignores a thin hanger hook or label, and whether the garment is flat.

    A flat lay or hanger photo meshes as a thin panel (little depth compared with its width and height).
    """
    points = [garment.matrix_world @ vertex.co for vertex in garment.data.vertices]
    if not points:
        raise ValueError(f'{garment.name} has no vertices')
    low = Vector(tuple(min(p[i] for p in points) for i in range(3)))
    high = Vector(tuple(max(p[i] for p in points) for i in range(3)))
    rows, height = 40, max(high.z - low.z, 1e-9)
    spans = [[math.inf, -math.inf] for _ in range(rows)]
    for point in points:
        row = spans[min(rows - 1, int((point.z - low.z) / height * rows))]
        row[0], row[1] = min(row[0], point.x), max(row[1], point.x)
    widths = [max(0., right - left) for left, right in spans]
    top_row = max(index for index, width in enumerate(widths) if width >= .2 * max(widths))
    top = min(high.z, low.z + (top_row + 1) * height / rows)
    size = high - low
    return low, Vector((high.x, high.y, top)), size.y < .3 * min(size.x, top - low.z)


def _place_garment(garment, slot, rig, body, length, top, reach):
    """Uniformly scale the generated garment and hang it from the slot's anchor height.

    With length, its height becomes exactly length. Without it, the smallest size between 0.8 and
    1.3 times the slot's usual span that still surrounds the core body area (torso, or hips and
    thighs) is chosen, so a generated garment's own proportions decide the rest. A flat garment
    (flat lay or hanger photo) has no depth to measure against, so it gets the usual span.
    Returns (scale factor, flat, height of the garment's top edge).
    """
    from mathutils.bvhtree import BVHTree
    levels = body_region(slot, {'rig': rig, 'body': body})['levels']
    anchor = float(top) if top is not None else levels['neck'] if slot == 'top' else levels['waist']
    usual = anchor - levels['hip'] if slot == 'top' else anchor - levels['ankle']
    if length is not None and float(length) <= 0:
        raise ValueError('length must be positive (metres from the top edge to the hem)')
    with _selected([garment]):
        if garment.parent is not None:
            bpy.ops.object.parent_clear(type='CLEAR_KEEP_TRANSFORM')
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    low, high, flat = _garment_profile(garment)
    height = max(high.z - low.z, 1e-9)
    dominant = _dominant_bones(body)
    torso = [body.matrix_world @ vertex.co for vertex, bone in zip(body.data.vertices, dominant) if bone in _TORSO_BONES]
    centre_y = (min(p.y for p in torso) + max(p.y for p in torso)) / 2
    centre = Vector(((low.x + high.x) / 2, (low.y + high.y) / 2, high.z))

    def placement(span):
        factor = span / height
        return factor, (Matrix.Translation(Vector((0, centre_y, anchor))) @ Matrix.Scale(factor, 4)
                        @ Matrix.Translation(-centre))

    if length is not None:
        factor, matrix = placement(float(length))
    elif flat:
        factor, matrix = placement(usual)
    else:
        core = {'top': _AREAS['torso'], 'bottom': _AREAS['hips'] | _AREAS['thighs']}[slot]
        points = _sample([body.matrix_world @ vertex.co for vertex, bone in zip(body.data.vertices, dominant)
                          if bone in core], 800)
        tree = BVHTree.FromPolygons([garment.matrix_world @ v.co for v in garment.data.vertices],
                                    [tuple(p.vertices) for p in garment.data.polygons])
        scored = []
        for step in range(11):
            span = usual * (.8 + .05 * step)
            factor, matrix = placement(span)
            inverse = matrix.inverted()
            hits = 0
            for point in points:
                local = inverse @ point
                location, normal, _, distance = tree.find_nearest(local)
                if location is not None and ((local - location).dot(normal) < 0 or distance * factor <= reach):
                    hits += 1
            scored.append((hits / max(1, len(points)), span))
        best = max(score for score, _ in scored)
        factor, matrix = placement(min(span for score, span in scored if score >= best - .02))
    garment.data.transform(matrix)
    garment.data.update()
    bpy.context.view_layer.update()
    return factor, flat, anchor


def _fill_small_holes(mesh_data, keep, largest=.25):
    """Close body openings (e.g. under built-in briefs) that lie wholly inside the covered area."""
    pending = {edge for edge in mesh_data.edges if edge.is_boundary}
    while pending:
        seed = pending.pop()
        loop, queue = {seed}, list(seed.verts)
        while queue:
            vertex = queue.pop()
            for edge in vertex.link_edges:
                if edge in pending:
                    pending.remove(edge)
                    loop.add(edge)
                    queue.extend(edge.verts)
        vertices = {vertex for edge in loop for vertex in edge.verts}
        low = Vector(tuple(min(v.co[i] for v in vertices) for i in range(3)))
        high = Vector(tuple(max(v.co[i] for v in vertices) for i in range(3)))
        if vertices <= keep and (high - low).length < largest:
            filled = bmesh.ops.holes_fill(mesh_data, edges=list(loop), sides=0)
            bmesh.ops.triangulate(mesh_data, faces=filled['faces'])


def _drop_crumbs(mesh_data, smallest=40):
    """Delete tiny disconnected islands left where coverage was patchy."""
    seen = set()
    for face in list(mesh_data.faces):
        if not face.is_valid or face in seen:
            continue
        island, queue = {face}, [face]
        while queue:
            current = queue.pop()
            for edge in current.edges:
                for other in edge.link_faces:
                    if other not in island:
                        island.add(other)
                        queue.append(other)
        seen |= island
        if len(island) < smallest:
            bmesh.ops.delete(mesh_data, geom=list(island), context='FACES')


def _conform(garment, slot, body, clearance, ease, reach, name, flat=False, top=None):
    """A body-topology garment shaped by the generated one: openings, arms and weights come from the body.

    A flat garment covers the body where its front outline does (seen along Y) and sits close to the
    skin, since a flat lay carries no depth; nothing is covered above the garment's top edge.
    """
    tree, _ = _tree(garment)
    garment_low, garment_high = bounds([garment])
    fitted = body.copy()
    fitted.data = body.data.copy()
    bpy.context.collection.objects.link(fitted)
    for key in list(fitted.keys()):
        del fitted[key]
    if fitted.data.shape_keys:
        fitted.shape_key_clear()
    fitted.hide_set(False)
    fitted.hide_render = False
    dominant = _dominant_bones(fitted)
    mesh_data = bmesh.new()
    mesh_data.from_mesh(fitted.data)
    mesh_data.verts.ensure_lookup_table()
    allowed = {mesh_data.verts[i] for i, bone in enumerate(dominant) if bone in _SLOT_BONES[slot]}
    matrix = fitted.matrix_world.copy()
    for vertex in mesh_data.verts:
        vertex.co = matrix @ vertex.co
    bmesh.ops.remove_doubles(mesh_data, verts=list(mesh_data.verts), dist=1e-5)   # stitch split body seams
    allowed = {vertex for vertex in allowed if vertex.is_valid}
    mesh_data.normal_update()
    offsets = {}
    for vertex in allowed:
        if top is not None and vertex.co.z > top + .01:
            continue
        if flat:
            start = Vector((vertex.co.x, garment_low.y - 1, vertex.co.z))
            if tree.ray_cast(start, Vector((0, 1, 0)), garment_high.y - garment_low.y + 2)[0] is not None:
                offsets[vertex] = min(ease, 2 * clearance)
            continue
        location, normal, _, distance = tree.find_nearest(vertex.co)
        if location is None:
            continue
        inside = (vertex.co - location).dot(normal) < 0
        if not inside and distance > reach:
            continue
        hit = tree.ray_cast(vertex.co + vertex.normal * 1e-4, vertex.normal, ease)
        offsets[vertex] = max(clearance, min(ease, hit[3] if hit[0] is not None else ease if inside else clearance))
    if not offsets:
        mesh_data.free()
        bpy.data.objects.remove(fitted, do_unlink=True)
        raise ValueError('The generated garment does not overlap the body: check its orientation (front is -Y), '
                         'length and slot')
    covered = set(offsets)
    _fill_small_holes(mesh_data, covered)
    for _ in range(4):
        smoothed = {}
        for vertex in covered:
            near = [offsets[edge.other_vert(vertex)] for edge in vertex.link_edges if edge.other_vert(vertex) in offsets]
            smoothed[vertex] = (offsets[vertex] + sum(near) / len(near)) / 2 if near else offsets[vertex]
        offsets = smoothed
    bmesh.ops.smooth_vert(mesh_data, verts=list(covered), factor=.3, use_axis_x=True, use_axis_y=True, use_axis_z=True)
    mesh_data.normal_update()
    for vertex in covered:
        vertex.co += vertex.normal * offsets[vertex]
    # Even out body contours carried into the fabric (a light pass; strong smoothing shrinks it into the body).
    bmesh.ops.smooth_vert(mesh_data, verts=list(covered), factor=.5, use_axis_x=True, use_axis_y=True, use_axis_z=True)
    bmesh.ops.delete(mesh_data, geom=[face for face in mesh_data.faces if not all(v in covered for v in face.verts)],
                     context='FACES')
    bmesh.ops.delete(mesh_data, geom=[v for v in mesh_data.verts if not v.link_faces], context='VERTS')
    _drop_crumbs(mesh_data)
    inverse = matrix.inverted()
    for vertex in mesh_data.verts:
        vertex.co = inverse @ vertex.co
    mesh_data.to_mesh(fitted.data)
    mesh_data.free()
    fitted.name = fitted.data.name = name
    fitted.data.update()
    return fitted


def _body_collision_tree(body):
    """Rest-body surface used by garment collision corrections (not a fit certification)."""
    from mathutils.bvhtree import BVHTree
    rig = body.find_armature()
    skin = [body] + [obj for obj in bpy.data.objects if obj.type == 'MESH' and obj is not body and rig is not None
                     and obj.find_armature() is rig and obj.name.split('.')[0] == 'Harley_Face']
    vertices, polygons = [], []
    for obj in skin:                   # the face mesh carries the neck above the body's collar line
        points, faces = _world_mesh(obj)
        polygons += [tuple(i + len(vertices) for i in face) for face in faces]
        vertices += points
    return BVHTree.FromPolygons(vertices, polygons)


def _fit_copy(garment, name):
    """An independent mesh; never duplicate the saved-scene object identifier."""
    target = garment.copy()
    target.data = garment.data.copy()
    bpy.context.collection.objects.link(target)
    world = garment.matrix_world.copy()
    target.parent = None
    target.matrix_world = world
    target.name = target.data.name = name
    target.hide_set(False)
    target.hide_render = False
    target.hide_viewport = False
    if 'pandora_object_id' in target:
        del target['pandora_object_id']
    return target


def _fit_observation(obj):
    """Hashes and dimensions of raw rest geometry; no arrays are added to the prompt."""
    geometry, topology = hashlib.sha256(), hashlib.sha256()
    edges = {}
    low, high = [math.inf] * 3, [-math.inf] * 3
    for vertex in obj.data.vertices:
        point = obj.matrix_world @ vertex.co
        geometry.update(struct.pack('<3d', *point))
        for axis in range(3):
            low[axis], high[axis] = min(low[axis], point[axis]), max(high[axis], point[axis])
    for face in obj.data.polygons:
        topology.update(struct.pack('<I', len(face.vertices)))
        topology.update(array('I', face.vertices).tobytes())
        corners = list(face.vertices)
        for a, b in zip(corners, corners[1:] + corners[:1]):
            edge = (min(a, b), max(a, b))
            edges[edge] = edges.get(edge, 0) + 1
    geometry.update(topology.digest())
    return {'vertices': len(obj.data.vertices), 'faces': len(obj.data.polygons),
            'boundary_edges': sum(count == 1 for count in edges.values()),
            'nonmanifold_edges': sum(count > 2 for count in edges.values()),
            'dimensions_m': [round(high[i] - low[i], 7) for i in range(3)],
            'geometry_sha256': geometry.hexdigest(), 'topology_sha256': topology.hexdigest()}


def _fit_method(requested, flat):
    if requested not in ('auto', 'preserve', 'conform', 'wrap'):
        raise ValueError("method is 'auto', 'preserve', 'conform' or 'wrap'")
    return ('conform' if flat else 'preserve') if requested == 'auto' else requested


def _fit_contact_offset(signed_distance, clearance, maximum):
    """No pull towards the body. Large penetrations need placement/mesh repair, not a forced snap."""
    needed = max(0., clearance - signed_distance)
    return (0., True) if needed > maximum else (needed, False)


def _preserve(garment, body, clearance, maximum, name):
    """Keep source faces/vertices and detail; only move small surface collisions outwards.

    Deep intersections remain visible and are reported instead of cutting faces or
    collapsing the mesh onto the skin. Caps, mannequin remnants and bad orientation
    require an explicit repair; local nearest-normal signs are an approximation.
    """
    if garment.data.shape_keys or garment.modifiers:
        raise ValueError('preserve fitting needs a static generated mesh; apply modifiers/shape keys on a copy first')
    tree = _body_collision_tree(body)
    target = _fit_copy(garment, name)
    target.data.transform(garment.matrix_world)
    target.matrix_world = Matrix.Identity(4)
    moved = unresolved = 0
    largest = total = 0.
    for vertex in target.data.vertices:
        location, normal, _, distance = tree.find_nearest(vertex.co)
        if location is None:
            unresolved += 1
            continue
        signed = -distance if (vertex.co - location).dot(normal) < 0 else distance
        offset, blocked = _fit_contact_offset(signed, clearance, maximum)
        if blocked:
            unresolved += 1
        elif offset > 1e-8:
            vertex.co += normal * offset
            moved += 1
            largest, total = max(largest, offset), total + offset
    for group in list(target.vertex_groups):
        target.vertex_groups.remove(group)
    target.data.update()
    count = max(1, len(target.data.vertices))
    return target, {'moved_vertices': moved, 'moved_fraction': round(moved / count, 5),
                    'unresolved_vertices': unresolved, 'unresolved_fraction': round(unresolved / count, 5),
                    'max_displacement_m': round(largest, 7), 'mean_displacement_m': round(total / count, 7),
                    'allowed_displacement_m': maximum, 'face_tests_performed': False}


def _wrap(garment, body, clearance, cut, name):
    """Explicit destructive fitting: cut buried caps, weld and push the remaining mesh outwards."""
    tree = _body_collision_tree(body)
    target = _fit_copy(garment, name)
    target.data.transform(garment.matrix_world)
    target.matrix_world = Matrix.Identity(4)
    target.data.transform(garment.matrix_world)
    target.matrix_world = Matrix.Identity(4)
    for group in list(target.vertex_groups):
        target.vertex_groups.remove(group)
    mesh_data = bmesh.new()
    mesh_data.from_mesh(target.data)
    bmesh.ops.remove_doubles(mesh_data, verts=list(mesh_data.verts), dist=1e-5)   # rejoin split (flat-shaded) faces
    signed = {}
    for vertex in mesh_data.verts:
        location, normal, _, distance = tree.find_nearest(vertex.co)
        if location is not None:
            inside = (vertex.co - location).dot(normal) < 0
            signed[vertex] = (-distance if inside else distance, location, normal)
    buried = [face for face in mesh_data.faces if all(signed.get(v, (1,))[0] < -cut for v in face.verts)]
    bmesh.ops.delete(mesh_data, geom=buried, context='FACES')
    bmesh.ops.delete(mesh_data, geom=[v for v in mesh_data.verts if not v.link_faces], context='VERTS')
    pushed = []
    for vertex in mesh_data.verts:
        row = signed.get(vertex)
        if row and row[0] < clearance:
            vertex.co = row[1] + row[2] * clearance
            pushed.append(vertex)
    if pushed:
        bmesh.ops.smooth_vert(mesh_data, verts=pushed, factor=.25, use_axis_x=True, use_axis_y=True, use_axis_z=True)
    _drop_crumbs(mesh_data)
    mesh_data.to_mesh(target.data)
    mesh_data.free()
    target.name = target.data.name = name
    target.data.update()
    return target


def skin_to_body(garment, avatar=None, max_influences=4):
    """Give a garment the body's bone weights (nearest body surface), an Armature modifier and the rig as parent.

    Garments made by fit_garment(method='conform') already carry body weights; this then only limits
    each vertex to max_influences bones and normalises them.
    """
    from mathutils.bvhtree import BVHTree
    from mathutils.interpolate import poly_3d_calc
    rig, body = _avatar_parts(avatar)
    if garment.type != 'MESH':
        raise ValueError('skin_to_body needs a mesh object')
    bones = set(rig.data.bones.keys())
    if not any(group.name in bones for group in garment.vertex_groups):
        names = {group.index: group.name for group in body.vertex_groups}
        rest = rig.data.pose_position
        rig.data.pose_position = 'REST'
        bpy.context.view_layer.update()
        try:
            vertices = [body.matrix_world @ vertex.co for vertex in body.data.vertices]
            polygons = [tuple(polygon.vertices) for polygon in body.data.polygons]
            tree = BVHTree.FromPolygons(vertices, polygons)
            weights = [{names[g.group]: g.weight for g in vertex.groups if names.get(g.group) in bones}
                       for vertex in body.data.vertices]
            for name in sorted({name for row in weights for name in row}):
                if garment.vertex_groups.get(name) is None:
                    garment.vertex_groups.new(name=name)
            matrix = garment.matrix_world.copy()
            for vertex in garment.data.vertices:
                location, _, index, _ = tree.find_nearest(matrix @ vertex.co)
                if index is None:
                    continue
                corners = polygons[index]
                factors = poly_3d_calc([vertices[i] for i in corners], location)
                total = {}
                for corner, factor in zip(corners, factors):
                    for name, weight in weights[corner].items():
                        total[name] = total.get(name, 0.) + weight * factor
                for name, weight in sorted(total.items(), key=lambda item: -item[1])[:max_influences]:
                    if weight > 1e-4:
                        garment.vertex_groups[name].add([vertex.index], weight, 'REPLACE')
        finally:
            rig.data.pose_position = rest
    with _selected([garment]):
        bpy.ops.object.vertex_group_limit_total(group_select_mode='ALL', limit=int(max_influences))
        bpy.ops.object.vertex_group_normalize_all(group_select_mode='ALL', lock_active=False)
    for mod in [mod for mod in garment.modifiers if mod.type == 'ARMATURE']:
        garment.modifiers.remove(mod)
    mod = garment.modifiers.new('Armature', 'ARMATURE')
    mod.object = rig
    if len(garment.modifiers) > 1:
        garment.modifiers.move(len(garment.modifiers) - 1, 0)
    if garment.parent is not rig:
        world = garment.matrix_world.copy()
        garment.parent = rig
        garment.matrix_world = world
    return garment


def _fabric(name, color):
    material = bpy.data.materials.new(name)
    material.use_nodes = True
    shader = material.node_tree.nodes.get('Principled BSDF')
    shader.inputs['Base Color'].default_value = (*color, 1)
    shader.inputs['Roughness'].default_value = .8
    return material


_AREAS = {'torso': {'pelvis', 'spine_01', 'spine_02', 'spine_03', 'chest_l', 'chest_r'},
          'shoulders': {'clavicle_l', 'clavicle_r'}, 'upper_arms': {'upperarm_l', 'upperarm_r'},
          'forearms': {'lowerarm_l', 'lowerarm_r'}, 'neck': {'neck_01'}, 'hips': {'pelvis', 'glute_l', 'glute_r'},
          'thighs': {'thigh_l', 'thigh_r'}, 'calves': {'calf_l', 'calf_r'}}


def _coverage(fitted, body, slot, reach=.15):
    """Share of each body area that the garment lies over (a ray out along the skin normal meets it)."""
    from mathutils.bvhtree import BVHTree
    vertices, polygons = _world_mesh(fitted)
    tree = BVHTree.FromPolygons(vertices, polygons)
    dominant = _dominant_bones(body)
    matrix, turn = body.matrix_world, body.matrix_world.to_3x3()
    wanted = ('torso', 'shoulders', 'upper_arms', 'forearms', 'neck') if slot == 'top' else ('hips', 'thighs', 'calves')
    result = {}
    for area in wanted:
        rows = _sample([(matrix @ vertex.co, (turn @ vertex.normal).normalized())
                        for vertex, bone in zip(body.data.vertices, dominant) if bone in _AREAS[area]], 600)
        if rows:
            hits = sum(1 for point, normal in rows if tree.ray_cast(point + normal * 1e-4, normal, reach)[0] is not None)
            result[area] = round(hits / len(rows), 2)
    return result


def fit_garment(garment, slot, avatar=None, length=None, method='auto', clearance=.01, ease=.12, reach=.04,
                thickness=.002, color=None, top=None, name=None, max_displacement=None):
    """Fit a copy of a generated garment, retaining the imported source for comparison.

    All distances are metres. Give length/top to preserve the intended hem/anchor.
    auto uses conform only for a flat panel; a dimensional garment uses preserve.
    preserve keeps its topology and details, correcting only local collisions up
    to max_displacement (default min(4 cm, 5% of placed longest dimension)). It
    never cuts caps, removes components, smooths or pulls loose fabric onto skin.
    Deep overlaps remain reported for an explicit placement/mesh repair.
    conform deliberately rebuilds from body topology (useful for flat outlines or
    skin-tight designs); wrap explicitly welds, cuts buried faces and smooths.
    None guarantees sleeve/leg openings, good deformation or visual acceptance.
    fit_report records source identity, strategy and geometry changes. Thickness
    is applied after the preserved surface measurement and may add topology.
    """
    if slot not in ('top', 'bottom'):
        raise ValueError("slot is 'top' or 'bottom' (the avatar's clothing slots)")
    _fit_method(method, False)  # Validate the requested policy before touching a scene.
    for key, value in {'clearance': clearance, 'ease': ease, 'reach': reach, 'thickness': thickness,
                       'length': length, 'top': top, 'max_displacement': max_displacement}.items():
        if value is None and key in ('length', 'top', 'max_displacement'):
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f'{key} must be a finite number in metres')
        if key != 'top' and (value < 0 or key == 'length' and value == 0):
            raise ValueError(f'{key} must be nonnegative (length must be positive)')
    if ease < clearance:
        raise ValueError('ease must be at least clearance')
    if garment.type != 'MESH' or not garment.data.vertices:
        raise ValueError('fit_garment needs a nonempty mesh object')
    if abs(bpy.context.scene.unit_settings.scale_length - 1) > 1e-9:
        raise ValueError("Outfits are in metres: call import_avatar() (it sets units('m')) before fitting")
    rig, body = _avatar_parts(avatar)
    rest = rig.data.pose_position
    rig.data.pose_position = 'REST'
    bpy.context.view_layer.update()
    working = fitted = None
    try:
        source = {'name': garment.name, 'object_id': garment.get('pandora_object_id'),
                  'path': garment.get('harley_mesh_source_path'), 'sha256': garment.get('harley_mesh_source_sha256'),
                  'geometry': _fit_observation(garment)}
        # Placement must not destructively resize the imported source. Re-fitting
        # the same source with another strategy starts from identical geometry.
        working = _fit_copy(garment, garment.name + '_fit_input')
        factor, flat, edge = _place_garment(working, slot, rig, body, length, top, float(reach))
        label = name or f'{garment.name}_fitted'
        selected = _fit_method(method, flat)
        placed = _fit_observation(working)
        corrections = None
        if selected == 'conform':
            fitted = _conform(working, slot, body, float(clearance), float(ease), float(reach), label, flat, edge)
        elif selected == 'wrap':
            fitted = _wrap(working, body, float(clearance), max(.015, 1.5 * float(clearance)), label)
        else:
            maximum = (min(.04, .05 * max(placed['dimensions_m'])) if max_displacement is None
                       else float(max_displacement))
            fitted, corrections = _preserve(working, body, float(clearance), maximum, label)
        if not fitted.data.vertices or not fitted.data.polygons:
            raise ValueError('Fitting produced an empty surface; revise placement or the input mesh')
        surface = _fit_observation(fitted)
        preserved = (surface['vertices'] == placed['vertices'] and surface['faces'] == placed['faces']
                     and surface['topology_sha256'] == placed['topology_sha256'])
        source_materials = [material for material in garment.data.materials if material]
        fitted.data.materials.clear()
        if source_materials and color is None:
            for material in source_materials:
                fitted.data.materials.append(material)
        else:
            fitted.data.materials.append(_fabric(label + ' fabric', tuple(color or (.35, .38, .42))[:3]))
        for polygon in fitted.data.polygons:
            polygon.use_smooth = True
            polygon.material_index = min(polygon.material_index, len(fitted.data.materials) - 1)
        skin_to_body(fitted, {'rig': rig, 'body': body})
        if thickness:
            solid = fitted.modifiers.new('Fabric thickness', 'SOLIDIFY')
            solid.thickness, solid.offset = float(thickness), 0
            apply(fitted, solid)
        fitted['clothingSlot'] = slot
        fitted['outfit'] = 'designed'
        fitted['harley_garment'] = True
        coverage = _coverage(fitted, body, slot)
        main = 'torso' if slot == 'top' else 'hips'
        warnings = []
        if coverage.get(main, 0) < .6:
            warnings.append(f'{label}: only {coverage.get(main, 0):.0%} of the {main} is covered; inspect '
                            'orientation, length, anchor and the source component before changing fitting strategy')
        if flat and selected in ('preserve', 'wrap'):
            warnings.append(f'{label}: this input is flat; preserving it does not create a wearable shell. '
                            'Use conform explicitly or generate a dimensional mesh')
        if selected == 'conform' and not flat:
            warnings.append(f'{label}: conform rebuilt a dimensional garment from body topology; compare '
                            'silhouette and tailoring with the source, or try preserve')
        if selected == 'wrap':
            warnings.append(f'{label}: wrap can weld, cut buried faces and remove small components; inspect '
                            'openings and lost detail against the retained source')
        if selected == 'preserve' and surface['boundary_edges'] == 0:
            warnings.append(f'{label}: the preserved surface has no open boundaries; check for sealed '
                            'neck/sleeve/waist/leg caps. A watertight generated solid is not automatically wearable')
        if corrections and corrections['unresolved_vertices']:
            warnings.append(f"{label}: {corrections['unresolved_vertices']} vertices need more than the allowed "
                            'collision correction or have no surface match; revise placement or repair the mesh. '
                            'No faces were cut to conceal these intersections')
        if corrections and corrections['moved_fraction'] > .25:
            warnings.append(f'{label}: more than a quarter of source vertices needed correction; inspect '
                            'the fit against the source and consider different placement')
        report = {'garment': fitted.name, 'slot': slot, 'requested_method': method, 'method': selected,
                  'selection_reason': ('flat input uses body reconstruction' if flat else
                                       'dimensional input retains its source surface') if method == 'auto' else 'explicit choice',
                  'scale_applied': round(factor, 5), 'shape': 'flat' if flat else 'three-dimensional',
                  'source': source, 'source_geometry_preserved': _fit_observation(garment) == source['geometry'],
                  'placed_input': placed, 'fitted_surface_before_thickness': surface,
                  'surface_topology_preserved': preserved, 'collision_corrections': corrections,
                  'dimension_change_m': [round(after - before, 7) for before, after in
                                         zip(placed['dimensions_m'], surface['dimensions_m'])],
                  'thickness_m': thickness, 'vertices': len(fitted.data.vertices), 'coverage': coverage,
                  'warnings': warnings, 'correctness_verified': False,
                  'next': 'Compare source and fitted renders at the same views; inspect openings/remnants, '
                          'then run pose_check. Topology, coverage and export success do not verify design quality.'}
        fitted['fit_report'] = json.dumps(report, allow_nan=False)
        garment.hide_set(True)
        garment.hide_render = True
        return fitted
    except Exception:
        if fitted is not None:
            data = fitted.data
            bpy.data.objects.remove(fitted, do_unlink=True)
            if data.users == 0:
                bpy.data.meshes.remove(data)
        raise
    finally:
        if working is not None:
            data = working.data
            bpy.data.objects.remove(working, do_unlink=True)
            if data.users == 0:
                bpy.data.meshes.remove(data)
        rig.data.pose_position = rest
        bpy.context.view_layer.update()


def _action(name):
    for action in bpy.data.actions:
        if action.name == name or action.name.startswith(name + '_'):
            return action
    return None


def _limb(bone):
    """Body part a bone moves with: arm_l/arm_r, leg_l/leg_r, head or torso."""
    name = bone or ''
    if name.startswith(('upperarm', 'lowerarm', 'hand', 'index', 'middle', 'ring', 'pinky', 'thumb')):
        return 'arm' + name[-2:]
    if name.startswith(('thigh', 'calf', 'foot', 'ball', 'glute')):
        return 'leg' + name[-2:]
    if name.startswith(('neck', 'head', 'jaw', 'hair')):
        return 'head'
    return 'torso'


def _anchor_points(body, body_vertices, polygons, garment, reach=.03):
    """Tie garment points to the rest-pose body surface under them on the same limb.

    Returns rows of (corners, barycentric weights, signed offset) or None for points that are
    further than reach from the skin (loose fabric) or unweighted.
    """
    from mathutils.bvhtree import BVHTree
    from mathutils.interpolate import poly_3d_calc
    body_limbs = [_limb(bone) for bone in _dominant_bones(body)]
    groups = {}
    for corners in polygons:
        groups.setdefault(body_limbs[corners[0]], []).append(corners)
    trees = {limb: (BVHTree.FromPolygons(body_vertices, rows), rows) for limb, rows in groups.items()}
    points = _world_mesh(garment)[0]
    limbs = [_limb(bone) for bone in _dominant_bones(garment)]
    if len(limbs) != len(points):            # a topology-changing modifier: fall back to one tree
        limbs = ['torso'] * len(points)
    result = []
    for point, limb in zip(_sample(points, 2500), _sample(limbs, 2500)):
        tree, rows = trees.get(limb) or trees.get('torso') or next(iter(trees.values()))
        location, normal, index, distance = tree.find_nearest(point, reach)
        if location is None:
            result.append(None)
            continue
        corners = rows[index]
        result.append((corners, poly_3d_calc([body_vertices[i] for i in corners], location),
                       distance if (point - location).dot(normal) >= 0 else -distance))
    return result


def _offsets_now(body_vertices, anchors, points):
    """Signed offset of each garment point from the same body surface point it was tied to at rest."""
    from mathutils.geometry import normal as polygon_normal
    rows = []
    for anchor, point in zip(anchors, points):
        if anchor is None:
            rows.append(None)
            continue
        corners, weights, _ = anchor
        surface = sum((body_vertices[i] * w for i, w in zip(corners, weights)), Vector((0, 0, 0)))
        rows.append((point - surface).dot(polygon_normal([body_vertices[i] for i in corners])))
    return rows


def pose_check(garments=None, avatar=None, actions=('idle', 'walk'), samples=6, tolerance=.004):
    """Play avatar animations and measure where each garment sinks into the body (metres).

    Each garment point within 3 cm of the skin at rest is tied to the body surface point under it
    on the same limb; it counts when, in a posed frame, it lies more than tolerance under that same body point (skin
    poking through close-fitting fabric). Returns {action: {garment: {'worst_inside_share',
    'worst_depth', 'worst_frame'}}, 'frames', 'warnings'}. Loose fabric is not measured (an arm
    passing through a wide sleeve or side): render the frames with render_views to see it.
    """
    rig, body = _avatar_parts(avatar)
    garments = list(garments or [obj for obj in bpy.context.scene.objects if obj.get('harley_garment')])
    if not garments:
        raise ValueError('No garments: pass fit_garment results')
    scene = bpy.context.scene
    if rig.animation_data is None:
        rig.animation_data_create()
    saved = (rig.data.pose_position, rig.animation_data.action, scene.frame_current)
    result, warnings = {'frames': {}}, []
    try:
        rig.data.pose_position = 'REST'
        bpy.context.view_layer.update()
        body_vertices, polygons = _world_mesh(body)
        anchors = {garment.name: _anchor_points(body, body_vertices, polygons, garment) for garment in garments}
        rig.data.pose_position = 'POSE'
        for name in actions:
            action = _action(name)
            if action is None:
                warnings.append(f'No {name!r} animation on the avatar')
                continue
            rig.animation_data.action = action
            start, end = (int(v) for v in action.frame_range)
            frames = sorted({round(start + (end - start) * i / max(1, samples - 1)) for i in range(samples)})
            result['frames'][name] = frames
            worst = {garment.name: {'worst_inside_share': 0., 'worst_depth': 0., 'worst_frame': None}
                     for garment in garments}
            for frame in frames:
                scene.frame_set(frame)
                posed_body = _world_mesh(body)[0]
                for garment in garments:
                    rows = anchors[garment.name]
                    now = _offsets_now(posed_body, rows, _sample(_world_mesh(garment)[0], 2500))
                    depths = [-value for value, anchor in zip(now, rows)
                              if value is not None and value < -tolerance and anchor[2] > -tolerance]
                    row = worst[garment.name]
                    share = len(depths) / max(1, sum(1 for anchor in rows if anchor is not None))
                    if share > row['worst_inside_share']:
                        row.update(worst_inside_share=round(share, 4), worst_frame=frame)
                    row['worst_depth'] = round(max([row['worst_depth'], *depths]), 4)
            result[name] = worst
            for garment, row in worst.items():
                if row['worst_inside_share'] > .01:
                    warnings.append(f"{name}: {row['worst_inside_share']:.1%} of {garment} sinks under the skin "
                                    f"(frame {row['worst_frame']}, up to {row['worst_depth'] * 1000:.0f} mm); "
                                    'render that frame, then refit with more clearance or check its weights')
    finally:
        rig.data.pose_position = saved[0]
        rig.animation_data.action = saved[1]
        scene.frame_set(saved[2])
    result['warnings'] = warnings
    return result


def export_outfit(name, garments=None, avatar=None):
    """Export fitted garments with Harley's rig as a clothing-only GLB for wardrobe_install.

    name is the /data path, e.g. 'outfit_project/outfit_v1.glb'. Checks the structure the installer
    checks and returns {'path', 'sha256', 'pieces', 'next'}; then call the mini_task operation
    wardrobe_install(path, expected_sha256) and change_outfit to wear it.
    """
    rig, body = _avatar_parts(avatar)
    garments = list(garments or [obj for obj in bpy.context.scene.objects if obj.get('harley_garment')])
    if not garments:
        raise ValueError('No garments to export: pass fit_garment results')
    if abs(bpy.context.scene.unit_settings.scale_length - 1) > 1e-9:
        raise ValueError("Outfits are exported in metres: units('m')")
    for garment in garments:
        if garment.get('clothingSlot') not in ('top', 'bottom'):
            raise ValueError(f"{garment.name}: set garment['clothingSlot'] to 'top' or 'bottom' (fit_garment does)")
        if not any(mod.type == 'ARMATURE' and mod.object == rig for mod in garment.modifiers):
            raise ValueError(f'{garment.name} is not skinned to the avatar rig: run skin_to_body first')
        garment['outfit'] = 'designed'
    path = output(name)
    if Path(path).suffix.lower() != '.glb':
        raise ValueError('export_outfit writes a .glb file')
    rest = rig.data.pose_position
    shown = [(obj, obj.hide_get()) for obj in [rig, *garments]]
    try:
        rig.data.pose_position = 'REST'
        for obj, _ in shown:
            obj.hide_set(False)
        bpy.context.view_layer.update()
        with _selected([rig, *garments]):
            bpy.ops.export_scene.gltf(filepath=path, export_format='GLB', use_selection=True, export_extras=True,
                                      export_animations=False, export_apply=False, export_yup=True)
    finally:
        rig.data.pose_position = rest
        for obj, hidden in shown:
            obj.hide_set(hidden)
    data = Path(path).read_bytes()
    length = struct.unpack_from('<I', data, 12)[0]
    document = json.loads(data[20:20 + length])
    nodes = document.get('nodes', [])
    bones = set(rig.data.bones.keys())
    problems, pieces = [], set()
    if document.get('animations') or document.get('extensionsRequired'):
        problems.append('animations or required extensions were exported')
    for node in nodes:
        if 'mesh' not in node:
            continue
        extras = node.get('extras', {})
        if extras.get('outfit') != 'designed' or extras.get('clothingSlot') not in ('top', 'bottom') or 'skin' not in node:
            problems.append(f"mesh {node.get('name')} is not a skinned designed top/bottom")
        else:
            pieces.add(extras['clothingSlot'])
    for skin in document.get('skins', []):
        if any(nodes[j].get('name') not in bones for j in skin['joints']):
            problems.append('a skin uses bones that are not in the Harley rig')
    if problems or not pieces:
        raise ValueError('The exported outfit would be rejected: ' + ('; '.join(problems) or 'no garments'))
    relative = str(Path(path).relative_to(_OUTPUT_ROOT.resolve()))
    digest = hashlib.sha256(data).hexdigest()
    return {'path': relative, 'sha256': digest, 'pieces': sorted(pieces),
            'next': f'mini_task wardrobe_install path={relative} expected_sha256={digest}, then change_outfit with '
                    'designed for the installed pieces; check idle and walk on the live avatar'}
