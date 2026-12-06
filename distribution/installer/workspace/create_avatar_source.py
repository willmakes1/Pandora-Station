"""Reconstruct an editable source from the public GLB with recipient Blender."""
import hashlib
import json
from pathlib import Path
import bpy

source = Path('/var/lib/pandora-install/source/assets/harley.glb')
destination = Path('/var/lib/pandora-install/harley.blend')
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=str(source))
rigs = [obj for obj in bpy.data.objects if obj.type == 'ARMATURE']
if not rigs or not any(len(rig.data.bones) > 0 for rig in rigs):
    raise RuntimeError('Public avatar import did not preserve the rig')
if not bpy.data.actions:
    raise RuntimeError('Public avatar import did not preserve animations')
for action in bpy.data.actions:
    action.use_fake_user = True
for image in bpy.data.images:
    if image.type != 'RENDER_RESULT':
        if not image.packed_file:
            image.pack()
        image.filepath = ''
for text in list(bpy.data.texts):
    bpy.data.texts.remove(text)
bpy.context.scene.render.engine = 'BLENDER_EEVEE'
bpy.context.scene.unit_settings.system = 'METRIC'
bpy.context.scene.unit_settings.scale_length = 1.0
bpy.ops.wm.save_as_mainfile(filepath=str(destination), compress=True)
# Actual save/reopen proves the recipient's own Blender version can use it.
bpy.ops.wm.open_mainfile(filepath=str(destination), load_ui=False, use_scripts=False)
assert any(obj.type == 'ARMATURE' for obj in bpy.data.objects)
assert bpy.data.actions
report = {'source': 'bundled_public_glb', 'blender_version': bpy.app.version_string,
    'rig_bones': {obj.name: len(obj.data.bones) for obj in bpy.data.objects if obj.type == 'ARMATURE'},
    'animation_actions': len(bpy.data.actions), 'meshes': len(bpy.data.meshes),
    'saved_reopened': True, 'visual_quality_verified': False,
    'sha256': hashlib.sha256(destination.read_bytes()).hexdigest()}
destination.with_suffix('.json').write_text(json.dumps(report, indent=2)+'\n')
