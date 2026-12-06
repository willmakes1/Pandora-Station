"""Hash-checked import of saved Blender view captures into local design history.

Capture metadata associates observed bytes; it is not independent proof that a
scene produced an image, nor a geometry or manufacturability test.
"""
import hashlib
import io
import json
import math
import re

from .design_contract import clean_view
from .design_history import MAX_IMAGE_BYTES
from .mini_task_contract import relative_path

MAX_MANIFEST_BYTES = 1024 * 1024


def data_path(path):
    if isinstance(path, str) and path.startswith('/data/'):
        path = path[6:]
    return relative_path(path)


def _digest(value):
    if not isinstance(value, str) or re.fullmatch('[0-9a-f]{64}', value) is None:
        raise ValueError('View capture needs a full lowercase SHA256.')
    return value


def capture_artifacts(paths, *, files, session_id, check, cancel):
    artifacts = []
    for path in dict.fromkeys(data_path(path) for path in paths):
        digest, count = hashlib.sha256(), [0]
        class Sink:
            def write(self, chunk):
                check()
                if cancel.is_set():
                    raise InterruptedError('Artifact capture cancelled.')
                digest.update(chunk)
                count[0] += len(chunk)
                return len(chunk)
        size = files.copy(session_id, 'data', path, Sink())
        if type(size) is not int or not size or size != count[0]:
            raise ValueError('Incomplete or empty design artifact: '+path)
        artifacts.append(dict(area='data', path=path, sha256=digest.hexdigest(), bytes=size))
    return artifacts


def _read(files, session_id, path, digest, maximum):
    size, body = files.read(session_id, 'data', path, maximum=maximum)
    if type(size) is not int or not 0 < size == len(body) <= maximum:
        raise ValueError('Incomplete view capture: '+path)
    if hashlib.sha256(body).hexdigest() != _digest(digest):
        raise ValueError('View capture hash changed: '+path+'; render or inspect the current capture again.')
    return body


def _camera(row):
    if (not isinstance(row, dict) or set(row) != {'name','direction','location','rotation_euler',
            'rotation_mode','projection','ortho_scale','clip_start','clip_end','target','width','height'}):
        raise ValueError('Each captured view needs its full camera.')
    name = clean_view(row.get('name'))
    for key in ('location', 'rotation_euler', 'direction', 'target'):
        values = row.get(key)
        if (not isinstance(values, list) or len(values) != 3
                or any(type(v) not in (int,float) or not math.isfinite(v) for v in values)):
            raise ValueError('Camera '+key+' must have three finite coordinates.')
    if row.get('projection') != 'ORTHO' or row.get('rotation_mode') != 'XYZ':
        raise ValueError('Saved comparison cameras currently require orthographic XYZ captures.')
    for key in ('ortho_scale', 'clip_start', 'clip_end'):
        value = row.get(key)
        if type(value) not in (int,float) or not math.isfinite(value) or value <= 0:
            raise ValueError('Invalid camera '+key+'.')
    if row['clip_end'] <= row['clip_start']:
        raise ValueError('Camera clipping range is invalid.')
    for key in ('width', 'height'):
        if type(row.get(key)) is not int or not 1 <= row[key] <= 8192:
            raise ValueError('Invalid camera image dimensions.')
    return name


def import_views(params, *, history, files, session_id, request_id, check, cancel):
    """Validate every file before adding snapshots; retries reuse per-view keys."""
    from PIL import Image
    project = params['project']
    history.read(project)  # Fail an unknown board before reading files.
    path = data_path(params['path'])
    body = _read(files, session_id, path, params['expected_sha256'], MAX_MANIFEST_BYTES)
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError('Duplicate view manifest field: '+key)
            result[key] = value
        return result
    manifest = json.loads(body, object_pairs_hook=unique,
                          parse_constant=lambda v: (_ for _ in ()).throw(ValueError('Nonfinite manifest value.')))
    if (not isinstance(manifest, dict) or manifest.get('source') != 'pandora.render_views'
            or manifest.get('schema_version') != 2):
        raise ValueError('Import a version 2 harley_blender render_views manifest.')
    rig = manifest.get('camera_rig')
    if (not isinstance(rig, dict) or set(rig) != {'source','schema_version','width','height','unit_scale_meters','views'}
            or rig.get('source') != 'pandora.camera_rig' or rig.get('schema_version') != 1):
        raise ValueError('View manifest needs a reusable saved camera rig.')
    if type(rig['unit_scale_meters']) not in (int,float) or not math.isfinite(rig['unit_scale_meters']) or rig['unit_scale_meters'] <= 0:
        raise ValueError('The camera rig needs finite positive scene units.')
    rig_hash = hashlib.sha256(json.dumps(rig, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf8')).hexdigest()
    if rig_hash != _digest(manifest.get('camera_rig_sha256')):
        raise ValueError('Camera rig hash does not match the capture.')
    cameras = rig.get('views')
    if not isinstance(cameras, list) or not 1 <= len(cameras) <= 12:
        raise ValueError('Use 1–12 saved cameras per capture.')
    by_name = {}
    for camera in cameras:
        name = _camera(camera)
        if (rig['width'],rig['height']) != (camera['width'],camera['height']):
            raise ValueError('Every camera must use the saved rig resolution.')
        if name in by_name:
            raise ValueError('Captured camera labels must be unique.')
        by_name[name] = camera
    rows = manifest.get('views')
    if not isinstance(rows, list) or len(rows) != len(by_name):
        raise ValueError('Every saved camera needs exactly one captured image.')
    staged, names, paths = [], set(), set()
    for row in rows:
        check()
        if not isinstance(row, dict):
            raise ValueError('Invalid captured view record.')
        name = clean_view(row.get('name'))
        if name in names or name not in by_name or row.get('camera') != by_name[name]:
            raise ValueError('Captured views must match their saved cameras exactly.')
        names.add(name)
        image_path = data_path(row.get('path'))
        if image_path in paths:
            raise ValueError('Each camera needs a distinct image path.')
        paths.add(image_path)
        image = _read(files, session_id, image_path, row.get('sha256'), MAX_IMAGE_BYTES)
        with Image.open(io.BytesIO(image)) as decoded:
            if decoded.format not in {'PNG','JPEG','WEBP'} or getattr(decoded, 'n_frames', 1) != 1:
                raise ValueError('Use single raster images for view captures.')
            if decoded.width * decoded.height > 64_000_000:
                raise ValueError('Design snapshot exceeds the decoded pixel budget.')
            if decoded.size != (by_name[name]['width'], by_name[name]['height']):
                raise ValueError('Image dimensions differ from the saved camera capture.')
            decoded.verify()
        framing = row.get('framing')
        if not isinstance(framing, dict) or type(framing.get('overflow')) is not bool or type(framing.get('depth_clipped')) is not bool:
            raise ValueError('Each view needs its framing diagnostics.')
        # Persist only bounded diagnostics; arbitrary manifest fields must never
        # become large instructions or hidden payloads in a later vision prompt.
        compact_framing = {k:framing[k] for k in ('overflow','depth_clipped')}
        bounds = framing.get('bounds_ndc')
        def pair(values):
            return isinstance(values,list) and len(values)==2 and all(type(v) in (int,float) and math.isfinite(v) for v in values)
        if isinstance(bounds,dict) and pair(bounds.get('min')) and pair(bounds.get('max')):
            compact_framing['bounds_ndc'] = {k:bounds[k] for k in ('min','max')}
        if pair(framing.get('depth_range')):
            compact_framing['depth_range'] = framing['depth_range']
        staged.append((name, image_path, image, compact_framing))
    scene = manifest.get('source_scene')
    artifact_paths = list(params.get('artifact_paths', []))
    if scene is not None:
        if (not isinstance(scene, dict) or scene.get('unchanged') is not True
                or _digest(scene.get('sha256_before')) != _digest(scene.get('sha256_after'))):
            raise ValueError('Saved source scene changed during rendering; capture it again.')
        scene = dict(path=data_path(scene.get('path')),sha256_before=scene['sha256_before'],
                     sha256_after=scene['sha256_after'],unchanged=True)
        if not scene['path'].lower().endswith('.blend'):
            raise ValueError('The captured source scene must be a saved .blend file.')
        artifact_paths.insert(0, scene['path'])
    artifacts = capture_artifacts(artifact_paths, files=files, session_id=session_id, check=check, cancel=cancel)
    if scene and next(row for row in artifacts if row['path'] == scene['path'])['sha256'] != scene['sha256_after']:
        raise ValueError('Saved source scene hash changed since these views were rendered; render the current build.')
    # A retry can finish a partial import, but cannot silently return older
    # snapshots when its request identity is reused for changed input files.
    existing = {r.get('operation_key'):r for r in history.read(project)['images']}
    for name, _, image, _ in staged:
        old = existing.get(request_id+':'+name)
        if old and (old['sha256'] != hashlib.sha256(image).hexdigest()
                    or old['source'].get('artifacts') != artifacts
                    or old['source'].get('view_manifest',{}).get('sha256') != params['expected_sha256']):
            raise ValueError('This capture request already saved different bytes; import the new revision as a new operation.')
    imported = []
    for name, image_path, image, framing in staged:
        check()
        if cancel.is_set():
            raise InterruptedError('View import cancelled; already saved views are retained for retry.')
        source = dict(kind='workspace', session_id=session_id, area='data', path=image_path, artifacts=artifacts,
                      view_manifest=dict(path=path, sha256=params['expected_sha256'], rig_sha256=rig_hash,
                                         view=name, camera=by_name[name]), framing=framing)
        if scene:
            source['source_scene'] = scene
        row = history.add(project, image, source=source, kind='render', view=name,
                          label=name.title()+' — saved render', key=request_id+':'+name)
        imported.append({key:row[key] for key in ('id','view','sha256','sequence','label')})
    return dict(images=imported, camera_rig_sha256=rig_hash, source_scene=scene,
                framing_issues=[name for name, _, _, framing in staged if framing['overflow'] or framing['depth_clipped']],
                quality=history.quality(project),
                note='Saved file identities captured. Reuse this manifest camera_rig for the next iteration. '
                     'Camera framing and visual quality need review; geometry is not verified.')
