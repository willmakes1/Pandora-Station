"""Data-only bridge between sandbox clothing design and the avatar viewer."""
import hashlib
import io
import json
import struct
from pathlib import Path

MAX_BYTES = 64 * 1024**2

def accept_owner_request(memory):
    for filename, title in [('clothing_design_request.json', 'Owner request: avatar clothing design 2026-11-24'),
                            ('appearance_design_request.json', 'Owner request: face and hair design 2026-11-24')]:
        _accept_request(memory, filename, title)

def _accept_request(memory, filename, title):
    """Consume an operator-authored request using the GUI-owned memory handle."""
    from .config import DATA, atomic_json
    path = DATA / filename
    if not path.exists(): return
    request = json.loads(path.read_text('utf8'))
    if request.get('accepted'): return
    from datetime import datetime, timezone
    from .work_eligibility import filter_goal_request_records
    request_source = {'id': request.get('source_message_id', filename), 'role': 'user',
                      'created_at': request.get('created_at') or datetime.fromtimestamp(
                          path.stat().st_mtime, timezone.utc).isoformat()}
    if not filter_goal_request_records(memory, [request_source]):
        return  # The saved file remains readable; an old request cannot undo a reset.
    text = request['text']
    if not isinstance(text, str) or not 1 <= len(text) <= 1000: return
    if not any(n.get('title') == title for n in memory.list_notes()):
        memory.add_note(text, title=title, source='user', global_scope=True)
    agenda = memory.current_agenda() or {}
    previous = agenda.get('text', '')
    if text not in previous and len(previous) + len(text) + 2 <= 2000:
        memory.update_agenda((previous + '\n\n' + text).strip(), source='user', expected_agenda_id=agenda.get('id'))
    else:
        # Preserve a full working agenda; the new recommendation remains memory.
        request['deferred_to_memory'] = text not in previous
    memory.checkpoint()
    atomic_json(path, dict(request, accepted=True))

def root():
    from .config import DATA
    return DATA / 'designed_wardrobe'

def glb_json(data):
    if len(data) < 20 or len(data) > MAX_BYTES:
        raise ValueError('Garment GLB must be at most 64 MiB.')
    magic, version, size, length, kind = struct.unpack_from('<5I', data)
    if magic != 0x46546c67 or version != 2 or size != len(data) or kind != 0x4e4f534a or length > len(data)-20:
        raise ValueError('Invalid GLB container.')
    return json.loads(data[20:20+length])

def avatar_family(document):
    """A garment's body generation matters even when bone names are unchanged."""
    family = document.get('asset', {}).get('extras', {}).get('avatarFamily')
    if isinstance(family, str) and family:
        return family
    # Blender exports made by the agent may omit asset extras, but compatible
    # avatar revisions retain the original named clothing meshes and tags.
    if any(n.get('extras', {}).get('outfit') in ('storybook', 'modern') for n in document.get('nodes', [])):
        return 'storybook-v1'
    return 'legacy-v1'

def validate_garment(data, baseline):
    doc = glb_json(data)
    base = glb_json(baseline)
    if doc.get('animations') or doc.get('extensionsRequired'):
        raise ValueError('Export clothing and its rest armature only; no animations or required extensions.')
    def scan(value):
        if isinstance(value, dict):
            if 'uri' in value or set(value.get('extensions', {})) - {'KHR_materials_specular', 'KHR_materials_clearcoat', 'KHR_materials_ior'}:
                raise ValueError('Use embedded GLB resources without extensions or external URIs.')
            for child in value.values(): scan(child)
        elif isinstance(value, list):
            for child in value: scan(child)
    scan(doc)
    bones = {base['nodes'][j]['name'] for s in base['skins'] for j in s['joints']}
    nodes = doc.get('nodes', [])
    pieces = set()
    if not doc.get('skins') or not doc.get('meshes'):
        raise ValueError('Clothing must be skinned to the existing Harley armature.')
    for skin in doc['skins']:
        names = [nodes[j].get('name') for j in skin['joints']]
        if not names or len(set(names)) != len(names) or any(n not in bones for n in names):
            raise ValueError('Garment bones must use the existing Harley bone names.')
    for node in nodes:
        if 'mesh' not in node: continue
        extra = node.get('extras', {})
        if extra.get('outfit') != 'designed' or extra.get('clothingSlot') not in ('top', 'bottom') or 'skin' not in node:
            raise ValueError('Every mesh must be a skinned designed top/bottom; omit body, hair and shoes.')
        pieces.add(extra['clothingSlot'])
        for primitive in doc['meshes'][node['mesh']]['primitives']:
            if not {'POSITION','JOINTS_0','WEIGHTS_0'} <= primitive.get('attributes', {}).keys():
                raise ValueError('Export positions and skin weights for every garment mesh.')
    if not pieces: raise ValueError('No clothing meshes found.')
    return sorted(pieces)

def execute(params, *, files, session_id, request_id, cancel, check, budget=None, activity_id=None):
    from .config import ROOT, atomic_json
    model = ROOT / 'assets/avatar/harley'
    op = params['operation']
    check()
    if op == 'wardrobe_source':
        from .avatar_revision import current
        path, _ = current()
        data = path.read_bytes()
        result = files.upload(session_id, io.BytesIO(data), name='harley-reference.glb', size=len(data),
                              sha256=hashlib.sha256(data).hexdigest(), request_id=request_id, cancel=cancel, check=check)
        return dict(result, operation=op, instructions=GUIDE)
    _, data = files.read(session_id, 'data', params['path'], MAX_BYTES)
    check()
    digest = hashlib.sha256(data).hexdigest()
    if digest != params['expected_sha256']: raise ValueError('Garment changed; inspect its hash again.')
    from .avatar_revision import current
    baseline = current()[0].read_bytes()
    pieces = validate_garment(data, baseline)
    family = avatar_family(glb_json(baseline))
    from .wardrobe_provenance import installation_provenance
    origin = installation_provenance(digest, session_id=session_id, request_id=request_id,
                                     activity_id=activity_id, source_path=params['path'])
    target = root(); target.mkdir(parents=True, exist_ok=True)
    # Immutable revisions preserve rollback and prevent half-written previews.
    artifact = target / (digest + '.glb')
    needed = 0 if artifact.exists() else len(data)
    reservation = budget.reserve(needed + 4096) if budget is not None else None
    committed = False
    try:
        if needed:
            temp = target / (digest + '.tmp'); temp.write_bytes(data); temp.replace(artifact)
        check()
        atomic_json(target / 'manifest.json', {'file': artifact.name, 'pieces': pieces, 'sha256': digest,
                                             'avatar_family': family, 'provenance': origin})
        if reservation is not None:
            budget.commit(reservation, needed + 4096)
            committed = True
    finally:
        if reservation is not None and not committed:
            partial = (target / (digest + '.tmp'))
            actual = needed if needed and artifact.exists() else (partial.stat().st_size if partial.exists() else 0)
            budget.commit(reservation, actual)
            budget.request_scan()
    return {'ok': True, 'operation': op, 'outfit': 'designed', 'pieces': pieces, 'sha256': digest, 'provenance': origin,
            'fit_verified': False, 'note': 'Installed structurally checked garment. Use change_outfit with designed for installed pieces. Inspect idle/walk/dance fit; a successful import does not prove fit. Built-in outfits remain available for rollback.'}

GUIDE = '''Use the actual returned avatar GLB: avatar = harley_blender.import_avatar(observed_path). It imports the rig/body in metres and hides built-in clothing. Reopen an existing design with scene_input/expected_scene_sha256 before editing; scripts start fresh otherwise. Preserve body, face, hair, bone names, rest transforms and the original garment. Inspect scene_identity(), body_region(slot, avatar) and outfit_status([candidate], avatar); generated body_1 names or skin materials are not the original avatar; changing a unit label does not resize geometry. Prepare real top/bottom pieces and openings; a generated full-outfit solid is not automatically wearable. fit_garment(candidate, slot, avatar, method="auto") fits a copy and transfers weights: dimensional inputs preserve topology, flat panels conform to the body. Read fit_report before deliberate strategy changes. outfit_status reports actual binding readiness; pose_check and framed dressed-avatar renders assess movement, with remaining limits. Use blender_preview mode=material for a fast palette check; its camera is temporary. camera_check plus explicit frame/studio/render_views prevent a custom render from reusing an unrelated startup camera. Save a new editable .blend and source. export_outfit(path, garments, avatar) exports only garments and the existing rig with embedded resources, named top/bottom slots and no animations. Use its actual path/hash with wardrobe_install, then change_outfit to designed for installed pieces. Inspect the moving avatar; built-in outfits remain available. Saved/imported/exported files and valid bindings do not by themselves establish fit, artistic quality or collision-free movement.'''
