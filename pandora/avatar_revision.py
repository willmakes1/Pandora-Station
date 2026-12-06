"""Versioned, data-only avatar revisions; Blender execution remains in the VM."""
import hashlib
import io
import json
import math
import re
import struct
import threading
from pathlib import Path
from .wardrobe_design import glb_json, MAX_BYTES

LOCK = threading.RLock()
REVISION = re.compile(r'[a-f0-9]{64}\Z')

def root():
    from .config import DATA
    return DATA / 'avatar_revisions'

def original():
    from .config import ROOT
    return ROOT / 'assets/avatar/harley/harley.glb'

def state():
    try:
        value=json.loads((root()/'active.json').read_text('utf8'))
        if value.get('active') == 'original' or REVISION.fullmatch(str(value.get('active',''))): return value
    except (OSError, ValueError, AttributeError): pass
    return {'active':'original'}

def current():
    revision=state()['active']
    path=root()/(revision+'.glb')
    return (path,revision) if revision!='original' and path.is_file() else (original(),'original')

def activate(revision):
    from .config import atomic_json
    with LOCK:
        if revision!='original':
            if not REVISION.fullmatch(revision): raise ValueError('Choose an observed revision hash or original.')
            path=root()/(revision+'.glb')
            receipt=root()/(revision+'.json')
            if not path.is_file() or not receipt.is_file(): raise ValueError('Stage this revision before activating it.')
            if hashlib.sha256(path.read_bytes()).hexdigest()!=revision: raise ValueError('Staged avatar bytes changed.')
        previous=state()['active']
        atomic_json(root()/'active.json',{'active':revision,'previous':previous})
        return previous

def rollback_failed(revision):
    with LOCK:
        if revision=='original' or state()['active']!=revision:return False
        activate('original')
        return True

def _resources(doc):
    supported={'KHR_materials_specular','KHR_materials_clearcoat','KHR_materials_ior'}
    if set(doc.get('extensionsRequired',[]))-supported: raise ValueError('Unsupported required GLB extension.')
    def walk(value):
        if isinstance(value,dict):
            if 'uri' in value: raise ValueError('Avatar must embed all textures/buffers; no external URIs.')
            if set(value.get('extensions',{}))-supported: raise ValueError('Unsupported avatar extension.')
            for item in value.values():walk(item)
        elif isinstance(value,list):
            for item in value:walk(item)
        elif isinstance(value,float) and not math.isfinite(value):raise ValueError('Nonfinite avatar data.')
    walk(doc)

def validate_avatar(data, baseline):
    doc,base=glb_json(data),glb_json(baseline)
    _resources(doc)
    nodes=doc.get('nodes',[])
    names={n.get('name'):n for n in nodes if n.get('name')}
    if len(names)!=len([n for n in nodes if n.get('name')]):raise ValueError('Avatar node names must be unique.')
    def bones(model):
        return {model['nodes'][j]['name']:model['nodes'][j] for skin in model.get('skins',[]) for j in skin['joints']}
    expected,actual=bones(base),bones(doc)
    if not expected or not set(expected)<=set(actual):raise ValueError('Preserve all original rig bone names.')
    defaults={'translation':[0,0,0],'rotation':[0,0,0,1],'scale':[1,1,1],
              'matrix':[1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]}
    for name,node in expected.items():
        for field,default in defaults.items():
            before,after=node.get(field,default),actual[name].get(field,default)
            if len(before)!=len(after) or any(not math.isclose(a,b,rel_tol=1e-5,abs_tol=1e-5) for a,b in zip(before,after)):
                raise ValueError('Preserve rest transforms of bone '+name+'; edit the mesh instead.')
        old_children={base['nodes'][i].get('name') for i in node.get('children',[]) if base['nodes'][i].get('name') in expected}
        new_children={nodes[i].get('name') for i in actual[name].get('children',[]) if nodes[i].get('name') in expected}
        if old_children!=new_children:raise ValueError('Preserve bone hierarchy for '+name)
    for node in base['nodes']:
        if 'mesh' not in node:continue
        candidate=names.get(node.get('name'),{})
        if 'mesh' not in candidate:raise ValueError('Preserve named mesh '+str(node.get('name')))
        if 'skin' in node and 'skin' not in candidate:raise ValueError('Preserve mesh skinning.')
        for key in ('outfit','clothingSlot','pandoraColorSlots'):
            if node.get('extras',{}).get(key)!=candidate.get('extras',{}).get(key):raise ValueError('Preserve clothing metadata: '+key)
        mesh=doc['meshes'][candidate['mesh']]
        if not mesh.get('primitives'):raise ValueError('Mesh has no geometry.')
        for primitive in mesh['primitives']:
            attrs=primitive.get('attributes',{})
            required={'POSITION','JOINTS_0','WEIGHTS_0'} if 'skin' in candidate else {'POSITION'}
            if not required<=attrs.keys():raise ValueError('Preserve positions and required skin weights.')
            pos=doc['accessors'][attrs['POSITION']]
            if not 0<pos.get('count',0)<=1_000_000:raise ValueError('Invalid or excessive mesh vertex count.')
    clips={a.get('name'):a for a in doc.get('animations',[])}
    if len(clips)!=len(doc.get('animations',[])) or any(not isinstance(n,str) or re.fullmatch(r'[a-z][a-z0-9_]{0,63}',n) is None for n in clips):
        raise ValueError('Animation names must be unique lowercase IDs.')
    required_clips={'idle','walk','talk'}
    if not required_clips<=clips.keys() or any(not clips[n].get('channels') for n in required_clips):
        raise ValueError('Preserve core idle, walk and talk clips; other motions may be added, edited or removed.')
    for name,anim in clips.items():
        if not anim.get('channels') or not anim.get('samplers'): raise ValueError('Empty animation: '+name)
        for sampler in anim['samplers']:
            times=doc['accessors'][sampler['input']]
            if times.get('type')!='SCALAR' or times.get('componentType')!=5126 or times.get('count',0)<1:
                raise ValueError('Invalid animation time accessor: '+name)
            if not times.get('max') or not 0<=times['max'][0]<=2**31-1: raise ValueError('Invalid animation duration: '+name)
    # Preserve host-authored runtime physics/framing metadata across re-export.
    doc.setdefault('asset',{})['extras']=base.get('asset',{}).get('extras',{})
    raw=json.dumps(doc,separators=(',',':'),allow_nan=False).encode();raw+=b' '*((-len(raw))%4)
    old_length=struct.unpack_from('<I',data,12)[0]
    tail=data[20+old_length:]
    output=struct.pack('<5I',0x46546c67,2,20+len(raw)+len(tail),len(raw),0x4e4f534a)+raw+tail
    if len(output)>MAX_BYTES:raise ValueError('Avatar exceeds the viewer asset budget.')
    return output,{'bones':len(actual),'clips':sorted(clips),'fit_verified':False,'visual_quality_verified':False}

def execute(params, *, files, session_id, request_id, cancel, check, budget=None):
    from .config import atomic_json
    op=params['operation'];check()
    if op=='avatar_source':
        path,revision=current();data=path.read_bytes()
        result=files.upload(session_id,io.BytesIO(data),name='harley-avatar.glb',size=len(data),
            sha256=hashlib.sha256(data).hexdigest(),request_id=request_id,cancel=cancel,check=check)
        return dict(result,operation=op,revision=revision,instructions=GUIDE)
    if op=='avatar_versions':
        rows=[]
        if root().exists():
            for path in sorted(root().glob('*.json'),key=lambda p:p.stat().st_mtime,reverse=True):
                if REVISION.fullmatch(path.stem):rows.append(json.loads(path.read_text('utf8')))
                if len(rows)>=10:break
        return {'ok':True,'operation':op,**state(),'original_available':True,'recent_revisions':rows}
    if op=='avatar_activate':
        previous=activate(params['id'])
        return {'ok':True,'operation':op,'active':params['id'],'previous':previous,'reload_requested':True,
                'visual_quality_verified':False,'note':'Activation requested. Inspect the live face, hair, clothing fit and movement; restore original if needed.'}
    _,data=files.read(session_id,'data',params['path'],MAX_BYTES);check()
    source_hash=hashlib.sha256(data).hexdigest()
    if source_hash!=params['expected_sha256']:raise ValueError('Avatar changed; inspect the saved file hash again.')
    output,report=validate_avatar(data,original().read_bytes())
    digest=hashlib.sha256(output).hexdigest()
    target=root();target.mkdir(parents=True,exist_ok=True)
    path=target/(digest+'.glb');temp=target/(digest+'.tmp')
    needed=0 if path.exists() else len(output)
    token=budget.reserve(needed+4096) if budget is not None else None
    receipt={'id':digest,'source_sha256':source_hash,'source_path':params['path'],**report}
    try:
        with LOCK:
            if needed:temp.write_bytes(output);temp.replace(path)
            check();atomic_json(target/(digest+'.json'),receipt)
    finally:
        if token is not None:
            growth=needed if path.exists() else (temp.stat().st_size if temp.exists() else 0)
            budget.commit(token,growth+4096)
    return {'ok':True,'operation':op,'staged':True,'activated':False,**receipt,
            'next':'Review rendered reference comparisons and poses, then avatar_activate(id) to wear it. original always restores the baseline.'}

GUIDE='''Use the returned current avatar GLB as your actual body/rig reference. Import in sandbox Blender; save authoring Python under /work and editable .blend plus exported GLB under /data. Use scene_output with a new /data-relative .blend revision on Blender execution to obtain an independently reopened scene checkpoint. Discover reference images with read_self references, then import_asset(source=reference,id). Compare front/side/three-quarter renders and a side-by-side reference contact sheet through review_artifact; this is fallible visual critique, not proof of identity or fit. Start with mesh-only face sculpting and hair volume/color/strand changes. Preserve every original named mesh, armature bone name, hierarchy, rest transform, skin weights and core idle/walk/talk clips. Other Actions/NLA clips may be added, edited or removed; lowercase unique names become selectable after activation. Bake rig constraints into bone keyframes. Custom facial shape keys export as glTF morph targets. Rest-bone changes require a compatible rig migration; pose animation and added controls must preserve the runtime named-bone contract. Keep clothing outfit/clothingSlot/pandoraColorSlots custom properties. Transfer/reweight changed topology; retain hair spring bones so movement works. Do not overwrite the imported source. Export a complete embedded GLB with all original objects/animations and export_extras=True. Test facial silhouette, eyes, jaw, hair roots/ends, idle/walk/dance and clothing clearance. inspect_artifact gives its hash; avatar_stage(path,expected_sha256) validates compatibility and retains a separate revision without changing your appearance. Review renders before avatar_activate(id from stage receipt). avatar_versions lists recent revisions and active id. avatar_activate(id=original) restores the original. Activation reloads only the avatar, not reasoning/speech. Structural validation is not visual quality verification. Changes can be revised again from avatar_source; never claim an improvement before inspecting evidence.'''
