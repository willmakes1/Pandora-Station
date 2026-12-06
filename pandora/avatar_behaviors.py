"""Editable, data-only performances. Animation authoring stays in sandbox Blender."""
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import re
import struct
import threading

MAX_DURATION = 2**31 - 1
LOCK = threading.RLock()
ID = re.compile(r'[a-z][a-z0-9_]{0,63}\Z')

def library_path():
    from .config import DATA
    return DATA / 'avatar_revisions/behaviors.json'

@lru_cache(maxsize=8)
def _asset(path, stamp, size):
    from .avatar_commands import RETIRED_BUILTIN_CLIPS
    # Read only the GLB JSON header, never all textures on each tool turn.
    with open(path, 'rb') as source:
        head = source.read(20)
        magic, version, total, length, kind = struct.unpack('<5I', head)
        if magic != 0x46546c67 or version != 2 or kind != 0x4e4f534a or length > 16*1024**2:
            raise ValueError('Invalid avatar header.')
        doc = json.loads(source.read(length))
        source.seek(0)
        digest = hashlib.file_digest(source, 'sha256').hexdigest()
    clips = {}
    for anim in doc.get('animations', []):
        name = anim.get('name', '')
        if not ID.fullmatch(name) or name in RETIRED_BUILTIN_CLIPS: continue
        times = [doc['accessors'][s['input']].get('max', [0])[0] for s in anim.get('samplers', [])]
        clips[name] = max(.25, max(times, default=0))
    return {'clips': clips, 'sha256': digest, 'bytes': size,
            'morph_targets': sorted({n for m in doc.get('meshes', []) for n in m.get('extras', {}).get('targetNames', [])}),
            'facial_bones': sorted({n.get('name') for n in doc.get('nodes', [])
                                   if re.fullmatch(r'(?:head|jaw|eye[._].+|brow[._].+|lid[._].+)', n.get('name', ''), re.I)})}

def asset_catalog():
    from .avatar_revision import current
    path, revision = current()
    stat = path.stat()
    return dict(_asset(str(path), stat.st_mtime_ns, stat.st_size), revision=revision)

def load(path=None):
    path = library_path() if path is None else Path(path)
    if not path.exists(): return {'presets': {}, 'removed': []}
    if path.stat().st_size > 1024*1024: raise ValueError('Avatar behavior library is oversized.')
    value = json.loads(path.read_text('utf8'))
    if not isinstance(value.get('presets'), dict) or not isinstance(value.get('removed'), list):
        raise ValueError('Invalid avatar behavior library.')
    return value


def catalog_snapshot(project_root, data_root):
    """Small derived evidence for the existing configuration/Kuzu mirror.

    No file is written here. Asset bytes are hashed once per observed stat;
    animation durations are declared GLB metadata, not verified playback.
    """
    project_root, data_root = Path(project_root), Path(data_root)
    active = data_root / 'avatar_revisions/active.json'
    revision = 'original'
    if active.is_file():
        if active.stat().st_size > 65536:
            raise ValueError('Active avatar pointer is oversized.')
        selected = json.loads(active.read_text('utf8')).get('active')
        if isinstance(selected, str) and re.fullmatch(r'[a-f0-9]{64}', selected):
            revision = selected
    candidate = data_root / 'avatar_revisions' / (revision + '.glb')
    if revision == 'original' or not candidate.is_file():
        revision = 'original'
        candidate = project_root / 'assets/avatar/harley/harley.glb'
    if not candidate.is_file():
        return {'source': 'pandora.avatar_behaviors', 'available': False,
                'revision': revision, 'reason': 'Active avatar asset is unavailable.'}
    info = candidate.stat()
    asset = _asset(str(candidate), info.st_mtime_ns, info.st_size)
    library = load(data_root / 'avatar_revisions/behaviors.json')
    removed = set(library['removed'])
    clips = [{'id': name, 'duration_seconds': duration, 'kind': 'glb_animation',
              'hidden': name in removed and name not in {'idle', 'walk', 'talk'}}
             for name, duration in sorted(asset['clips'].items())]
    presets = []
    for identifier, definition in sorted(library['presets'].items()):
        row = {'id': identifier, 'kind': 'behavior_preset', 'hidden': identifier in removed}
        try:
            value = validate(definition, asset)
            row.update(available=True, clip=value.get('clip'),
                duration_seconds=value.get('duration', asset['clips'].get(value.get('clip'), 4) / value.get('speed', 1)),
                speed=value.get('speed', 1), loop=value.get('loop', False),
                description=value.get('description', ''))
        except (TypeError, ValueError) as exc:
            row.update(available=False, error=str(exc)[:300])
        presets.append(row)
    relative = ('assets/avatar/harley/harley.glb' if revision == 'original'
                else 'user_data/avatar_revisions/' + revision + '.glb')
    return {'source': 'pandora.avatar_behaviors', 'available': True,
            'asset': {'revision': revision, 'path': relative, 'sha256': asset['sha256'], 'bytes': asset['bytes']},
            'clips': clips, 'presets': presets,
            'duration_scope': 'GLB time-accessor maxima and preset playback settings; keyframe motion and visual playback remain unverified.',
            'render_verified': False}

def clip_names():
    value = load()
    return tuple(n for n in asset_catalog()['clips'] if n not in value['removed'] or n in {'idle','walk','talk'})

def _number(value, low, high):
    if type(value) not in (int, float) or not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f'Expected a finite number in {low}..{high}.')
    return value

def validate(definition, asset=None):
    asset = asset or asset_catalog()
    if not isinstance(definition, dict) or set(definition) - {'description','clip','duration','speed','blend','loop','expression','state'}:
        raise ValueError('Performance fields: description, clip, duration, speed, blend, loop, expression, state.')
    if not any(k in definition for k in ('clip','expression','state')):
        raise ValueError('A performance needs a clip, expression or state.')
    value = dict(definition)
    if 'description' in value and (not isinstance(value['description'], str) or len(value['description']) > 1000):
        raise ValueError('Description must be text up to 1000 characters.')
    if 'clip' in value and value['clip'] not in asset['clips']:
        raise ValueError('Clip absent from current avatar; author/export/stage/activate it first.')
    for key, low, high in (('duration',.25,MAX_DURATION),('speed',.25,2),('blend',.05,2)):
        if key in value: _number(value[key],low,high)
    if 'loop' in value and type(value['loop']) is not bool: raise ValueError('loop must be boolean.')
    if 'expression' in value:
        expression=value['expression']
        if not isinstance(expression,dict) or set(expression)-{'weights','bones'}: raise ValueError('Expression uses weights and bones.')
        for key, available in (('weights',asset['morph_targets']),('bones',asset['facial_bones'])):
            mapping=expression.get(key,{})
            if not isinstance(mapping,dict) or len(mapping)>128 or set(mapping)-set(available):
                raise ValueError('Unknown '+key+'; inspect avatar_behaviors. Missing face shape keys must be authored in Blender first.')
            for amount in mapping.values():
                if key=='weights': _number(amount,0,1)
                else:
                    if not isinstance(amount,list) or len(amount)!=3: raise ValueError('Bone rotation is [x,y,z] radians.')
                    for angle in amount: _number(angle,-.5,.5)
    if 'state' in value:
        from .character_state import MOODS, NUMERIC_FIELDS
        state=value['state']
        if not isinstance(state,dict) or set(state)-{'mood',*NUMERIC_FIELDS}: raise ValueError('Unknown presentation state fields.')
        for key, amount in state.items():
            if key=='mood':
                if amount not in MOODS: raise ValueError('Use a supported base mood; the preset ID can name a new emotion.')
            else: _number(amount,-1 if key=='valence' else 0,1)
    return value

def resolve(identifier):
    library=load();asset=asset_catalog()
    if identifier in library['removed']: raise ValueError('This behavior was removed. Save it again to restore it.')
    definition=library['presets'].get(identifier)
    if definition is None:
        if identifier not in asset['clips']: raise ValueError('Unknown behavior; call avatar_behaviors.')
        definition={'clip':identifier}
    value=validate(definition,asset)
    command={k:v for k,v in value.items() if k not in {'description','state'}}
    command.setdefault('duration',asset['clips'].get(value.get('clip'),4)/value.get('speed',1))
    command.setdefault('blend',.4);command.setdefault('speed',1);command.setdefault('loop',False)
    return command, value.get('state',{})

def execute(params, controller=None, budget=None):
    from .config import atomic_json
    op=params['operation'];asset=asset_catalog()
    if op=='avatar_behaviors':
        library=load();rows=[]
        for name in sorted(set(asset['clips'])|set(library['presets'])):
            if name in library['removed']: continue
            try:
                command,state=resolve(name);rows.append({'id':name,'command':command,'state':state,'description':library['presets'].get(name,{}).get('description','')})
            except ValueError as exc: rows.append({'id':name,'unavailable':str(exc)})
        return {'ok':True,'operation':op,**asset,'behaviors':rows,'removed':library['removed'],
                'instructions':GUIDE}
    identifier=params['id']
    if not isinstance(identifier,str) or not ID.fullmatch(identifier): raise ValueError('Use a lowercase behavior ID, up to 64 characters.')
    if op=='avatar_perform':
        command,state=resolve(identifier)
        if controller is None or getattr(controller,'_closed',False): raise RuntimeError('No live avatar controller is available.')
        controller.emit('avatar_performance',command=command,state=state)
        return {'ok':True,'operation':op,'id':identifier,'requested':True,'render_verified':False,'command':command,'state':state}
    with LOCK:
        library=load()
        if op=='avatar_behavior_save':
            definition=validate(json.loads(params['content']),asset)
            library['presets'][identifier]=definition
            library['removed']=[n for n in library['removed'] if n!=identifier]
        elif op=='avatar_behavior_remove':
            if identifier in {'idle','walk','talk'}: raise ValueError('Core idle/walk/talk are required for stopping, travel and speech; edit their Blender motion or save a new preset instead.')
            if identifier not in library['presets'] and identifier not in asset['clips']: raise ValueError('Unknown behavior ID.')
            library['presets'].pop(identifier,None)
            if identifier not in library['removed']: library['removed'].append(identifier)
        else: raise ValueError('Unknown avatar operation.')
        size=len(json.dumps(library).encode('utf8'))
        if size>1024*1024: raise ValueError('Avatar behavior library exceeds 1 MiB; remove unused presets.')
        token=budget.reserve(size+1024) if budget is not None else None
        before=library_path().stat().st_size if library_path().exists() else 0
        try: atomic_json(library_path(),library)
        finally:
            if token is not None: budget.commit(token,max(0,library_path().stat().st_size-before) if library_path().exists() else 0)
    if controller is not None: controller.emit('avatar_behaviors_changed')
    return {'ok':True,'operation':op,'id':identifier,'saved':op=='avatar_behavior_save','removed':op=='avatar_behavior_remove'}

GUIDE='''Choose performances from conversation and your state, without random selection. avatar_behavior_save(id,content) saves a JSON string with description and optional clip/duration/speed/blend/loop, expression:{weights:{observed_shape_key:0..1},bones:{observed_facial_bone:[x,y,z] radians}}, state:{supported numeric fields/base mood}. A named emotion can combine state, face and movement; it is simulated presentation. avatar_perform(id) requests it; a request is not proof it rendered. avatar_behavior_remove(id) deletes a preset/hides an authored clip; original assets stay recoverable. idle/walk/talk remain essential fallbacks. For genuinely new motion or face shape keys use avatar_source -> execute_code(complete source importing bpy; runtime selected from imports) -> inspect_artifact -> avatar_stage -> avatar_activate, then this catalog updates from the active GLB. Save editable .blend and source. Author full-duration Actions/NLA clips; do not claim a repeated short loop is a newly choreographed dance. No 8/20-second playback cap. A 300-second action is supported; a five-second sample suffices for a smoke check. Preview full-body poses, feet, clothing and transitions before activation. Existing task/tool loops already support inspect, author, execute, repair, rerun and verification.'''
