"""Durable ordered visual design histories, independent of model/context residency.

Images are immutable snapshots. Agent notes and visual judgments are not CAD
verification. Paths supplied by the model never select a host file.
"""
from contextlib import contextmanager
from copy import deepcopy
import hashlib
import io
import json
from pathlib import Path
import re
import threading
import time

from .config import DATA, atomic_json
from .design_contract import clean_view, clean_views

LOCK = threading.RLock()
MAX_IMAGE_BYTES = 64 * 1024**2


class DesignHistory:
    def __init__(self, root=None, *, budget=None):
        self.root = Path(root) if root is not None else DATA / 'design_history'
        self.budget = budget

    def _path(self, project):
        if not isinstance(project, str) or re.fullmatch('[a-z0-9][a-z0-9_-]{0,79}', project) is None:
            raise ValueError('Use a discovered project ID or a new lowercase project name.')
        path = self.root / project
        for parent in (self.root, path):
            if parent.is_symlink() or (hasattr(parent, 'is_junction') and parent.is_junction()):
                raise ValueError('Design history cannot use linked directories.')
        return path

    def read(self, project):
        with LOCK:
            path = self._path(project) / 'history.json'
            if not path.is_file():
                raise ValueError('Unknown design project; use design_list or design_create.')
            if path.is_symlink():
                raise ValueError('Linked history files are not supported.')
            value = json.loads(path.read_text('utf8'))
            if value.get('id') != project:
                raise ValueError('Design project identity mismatch.')
            # Legacy histories remain unchanged on disk until an actual edit.
            # An absent image view stays absent; filenames do not prove angles.
            value.setdefault('required_views', [])
            value.setdefault('view_targets', {})
            value.setdefault('meshes', [])
            value.setdefault('components', [])
            value.setdefault('source_geometry', [])
            return value

    def list(self):
        with LOCK:
            if not self.root.exists(): return []
            result = []
            for path in self.root.iterdir():
                if path.is_dir() and (path / 'history.json').is_file():
                    row = self.read(path.name)
                    result.append({k:row[k] for k in ('id','title','goal','status','active_image_id','updated','required_views','view_targets')}
                                  | {k:row[k] for k in ('subject_type','subject') if k in row}
                                  | {'image_count':len(row['images'])})
            return sorted(result, key=lambda r:r['updated'], reverse=True)

    @contextmanager
    def _allocation(self, amount):
        token = self.budget.reserve(amount) if self.budget else None
        written = [0]
        try:
            yield written
        finally:
            if token:
                if written[0]: self.budget.commit(token, written[0])
                else: self.budget.release(token)

    def _save(self, value):
        value['updated'] = time.time()
        path = self._path(value['id']) / 'history.json'
        old = path.stat().st_size if path.exists() else 0
        # Reserve serialization headroom before an atomic replacement.
        amount = len(json.dumps(value, ensure_ascii=False, indent=2).encode('utf8')) + 4096
        with self._allocation(amount) as growth:
            atomic_json(path, value)
            growth[0] = max(0, path.stat().st_size - old)

    def create(self, project, title, goal, *, criteria=None, subject_type='general', subject=None):
        from .design_subject import clean_subject_type, clean_subject
        subject_type, subject = clean_subject_type(subject_type), clean_subject(title if subject is None else subject)
        with LOCK:
            path = self._path(project) / 'history.json'
            if path.exists(): return self.read(project) | {'already_exists':True}
            value = dict(id=project,title=title,goal=goal,status='developing',active_image_id=None,
                         subject_type=subject_type,subject=subject,
                         images=[],requests={},next_sequence=1,created=time.time(),required_views=[],view_targets={},
                         concept_requirement={'version':1,'required':True,
                             'reference_policy':'provided_reference_lineage','reference_sources':{}})
            if criteria is not None:
                from .design_quality import clean_criteria
                value['criteria'] = clean_criteria(criteria)
            self._save(value)
            return value

    def require_generated_concept(self, project):
        """Host-only monotonic migration for an explicitly selected legacy board."""
        with LOCK:
            value = self.read(project)
            requirement = deepcopy(value.get('concept_requirement'))
            if requirement is None:
                requirement = {'version':1,'required':True,'reference_policy':'provided_reference_lineage',
                               'reference_sources':{}}
            if (not isinstance(requirement, dict) or requirement.get('required') is not True
                    or not isinstance(requirement.get('reference_sources'), dict)):
                raise ValueError('Repair the invalid saved concept requirement; it cannot be disabled.')
            requirement['reference_sources'].update({row['id']: row['sha256'] for row in value['images']
                                                    if row.get('kind') == 'reference'})
            if requirement != value.get('concept_requirement'):
                value['concept_requirement'] = requirement
                value['status'] = 'developing'
                self._save(value)
            return deepcopy(requirement)

    def concept_prerequisite(self, project):
        """Check the durable prerequisite against real immutable saved images."""
        from .design_quality import concept_prerequisite
        with LOCK:
            board = self.read(project)
            state = concept_prerequisite(board)
            if not state['required'] or not state['satisfied']:
                return state
            unavailable = []
            for identifier in state['eligible_concept_ids']:
                try:
                    self.image_path(project, identifier)
                    self.image_path(project, identifier, reference=True)
                except (OSError, ValueError, KeyError) as exc:
                    unavailable.append({'image_id':identifier, 'reason':str(exc)[:180]})
                    continue
                selected = concept_prerequisite(dict(board, images=[self.entry(board, identifier)]))
                state.update(concept_id=identifier, used_reference_ids=selected['used_reference_ids'],
                             image_integrity_verified=True)
                return state
            state.update(satisfied=False, status='saved_concept_unavailable', concept_id=None,
                         image_integrity_verified=False, unavailable_images=unavailable,
                         blockers=['The generated concept snapshot is missing or has changed; restore or regenerate an intact saved image before proceeding.'])
            return state

    @staticmethod
    def entry(value, image_id):
        entry = next((r for r in value['images'] if r['id'] == image_id), None)
        if entry is None: raise ValueError('Image ID is not in this project; use design_list.')
        return entry

    def image_path(self, project, image_id, *, reference=False):
        with LOCK:
            value = self.read(project)
            entry = self.entry(value, image_id)
            name = entry['reference_file' if reference else 'file']
            folder = self._path(project)
            path = folder / name
            if Path(name).name != name or path.is_symlink() or not path.is_file():
                raise ValueError('Saved design image is missing or changed.')
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest != entry['reference_sha256' if reference else 'sha256']:
                raise ValueError('Saved design image hash changed; reimport it as a new iteration.')
            return path

    def add(self, project, body, *, source, kind, label='', notes='', parent_id=None, active=False, key=None, view=None, purpose='modeling'):
        from PIL import Image, ImageOps
        from .design_subject import clean_purpose, is_modeling_target
        purpose = clean_purpose(purpose)
        view = clean_view(view) if view is not None else None
        if not isinstance(body, bytes) or not 0 < len(body) <= MAX_IMAGE_BYTES:
            raise ValueError('Design snapshots must be nonempty images up to 64 MiB.')
        digest = hashlib.sha256(body).hexdigest()
        with Image.open(io.BytesIO(body)) as original:
            if original.format not in {'PNG','JPEG','WEBP'} or getattr(original,'n_frames',1) != 1:
                raise ValueError('Use a single PNG, JPEG or WebP image.')
            if original.width * original.height > 64_000_000:
                raise ValueError('Design snapshot exceeds the decoded pixel budget.')
            suffix = {'PNG':'.png','JPEG':'.jpg','WEBP':'.webp'}[original.format]
            dimensions = list(original.size)
            from .design_pixels import decoded_identity
            pixel_identity = dict(decoded_identity(original), file_sha256=digest)
            preview = ImageOps.exif_transpose(original).convert('RGB')
            preview.thumbnail((2048,2048))
            stream = io.BytesIO(); preview.save(stream,format='JPEG',quality=92)
            reference = stream.getvalue()
        with LOCK:
            value = self.read(project)
            existing = next((r for r in value['images'] if key and r.get('operation_key') == key), None)
            if existing: return existing
            if parent_id: self.entry(value, parent_id)
            request = value.get('requests', {}).get(key) if key else None
            if kind == 'concept' and isinstance(request, dict) and request.get('queue_id'):
                purpose = clean_purpose(request.get('purpose', purpose))
            seq = value['next_sequence']
            image_id = f'v{seq:04d}-{digest[:12]}'
            folder = self._path(project)
            name, ref_name = image_id + suffix, image_id + '.reference.jpg'
            with self._allocation(len(body)+len(reference)) as growth:
                # New immutable names only; a failed metadata commit leaves inspectable orphans.
                for filename, data in ((name,body),(ref_name,reference)):
                    path = folder / filename
                    if path.exists():
                        if path.is_symlink() or path.read_bytes() != data:
                            raise ValueError('A design snapshot name is already occupied.')
                    else:
                        with path.open('xb') as target: target.write(data)
                        growth[0] += len(data)
            entry = dict(id=image_id,sequence=seq,kind=kind,label=label or f'{kind.title()} {seq}',
                notes=notes,parent_id=parent_id,source=source,sha256=digest,bytes=len(body),
                dimensions=dimensions,file=name,reference_file=ref_name,
                reference_sha256=hashlib.sha256(reference).hexdigest(),reference_dimensions=list(preview.size),
                pixel_identity=pixel_identity,
                operation_key=key,created=time.time(),reviews=[],correctness_verified=False)
            if kind == 'concept':
                entry['purpose'] = purpose
                if purpose == 'presentation' and not label:
                    entry['label'] = f'Presentation {seq}'
            # Only the fixed generator completion path has a previously queued
            # request with this host key. A model-chosen parent_id alone cannot
            # establish that the reference was actually used for generation.
            if (kind == 'concept' and source.get('kind') == 'generated' and isinstance(request, dict)
                    and request.get('queue_id') and request.get('status') in {'queued', 'completed'}
                    and request.get('reference_id') == parent_id):
                lineage = []
                if parent_id:
                    parent = self.entry(value, parent_id)
                    if parent.get('kind') == 'reference':
                        lineage = [{'image_id':parent['id'], 'sha256':parent['sha256']}]
                    else:
                        prior = parent.get('generation') or {}
                        if (prior.get('source') == 'pandora.design_queue'
                                and prior.get('image_sha256') == parent.get('sha256')):
                            lineage = deepcopy(prior.get('reference_lineage', []))
                entry['generation'] = {'source':'pandora.design_queue', 'queue_id':request['queue_id'],
                    'request_key':key, 'generated_id':source.get('id'), 'image_sha256':digest,
                    'reference_id':parent_id, 'reference_lineage':lineage}
                if isinstance(request.get('composition'), dict):
                    entry['composition'] = deepcopy(request['composition'])
                    entry['generation']['composition'] = deepcopy(request['composition'])
                if isinstance(request.get('master_reference'), dict):
                    entry['generation']['master_reference'] = deepcopy(request['master_reference'])
            if view is not None:
                entry['view'] = view
            value['images'].append(entry)
            if kind == 'reference' and isinstance(value.get('concept_requirement'), dict):
                value['concept_requirement'].setdefault('reference_sources', {})[image_id] = digest
            value['next_sequence'] += 1
            current_target = next((r for r in value['images'] if r['id'] == value.get('target_image_id')), None)
            if kind == 'concept' and not is_modeling_target(value, current_target) and is_modeling_target(value, entry):
                value['target_image_id'] = image_id
            if kind == 'render':
                value['status'] = 'developing'
            if active or not value['active_image_id']: value['active_image_id'] = image_id
            self._save(value)
            return entry

    def update(self, params, *, verified_source_geometry=None):
        with LOCK:
            value = self.read(params['project'])
            from .design_quality import clean_criteria, objective_revision, quality_summary
            previous = {k:deepcopy(value.get(k)) for k in ('goal','criteria','target_image_id','required_views','view_targets','subject','source_geometry')}
            revision = objective_revision(value)
            image_id = params.get('image_id')
            if any(k in params for k in ('label','notes','active','position')) and not image_id:
                raise ValueError('Image edits need image_id; project edits use goal/status.')
            if not any(k in params for k in ('label','notes','active','position','goal','status','criteria','target_image_id','required_views','view_targets','subject','components','source_geometry')):
                raise ValueError('Choose at least one field to update.')
            if 'source_geometry' in params:
                from .design_contract import clean_source_geometry
                sources = clean_source_geometry(params['source_geometry'])
                captured = {r.get('path'):r for r in verified_source_geometry or []}
                existing = {r['path']:r for r in value['source_geometry']}
                for source in sources:
                    fact = captured.get(source['path'], {})
                    if (fact.get('sha256') != source['sha256'] or type(fact.get('bytes')) is not int
                            or fact['bytes'] <= 0):
                        raise ValueError('Source geometry must be hash-verified from sandbox bytes before binding: '+source['path'])
                    old = existing.get(source['path'])
                    if old and any(old.get(k) != source[k] for k in ('sha256','role','requirement')):
                        raise ValueError('A supplied geometry requirement cannot be silently replaced or weakened: '+source['path'])
                    if not old:
                        existing[source['path']] = dict(source, bytes=fact['bytes'], bound_at=time.time())
                if len(existing) > 32:
                    raise ValueError('This project already has 32 bound geometry sources.')
                value['source_geometry'] = list(existing.values())
            if image_id:
                row = self.entry(value,image_id)
                for key in ('label','notes'):
                    if key in params: row[key] = params[key]
                if 'active' in params:
                    if params['active']: value['active_image_id'] = image_id
                    elif value['active_image_id'] == image_id: value['active_image_id'] = None
                if 'position' in params:
                    if params['position'] >= len(value['images']): raise ValueError('Position is outside this history.')
                    value['images'].remove(row); value['images'].insert(params['position'],row)
            for key in ('goal','status'):
                if key in params: value[key] = params[key]
            if 'subject' in params:
                from .design_subject import clean_subject
                value['subject'] = clean_subject(params['subject'])
            if 'criteria' in params:
                value['criteria'] = clean_criteria(params['criteria'])
            if 'components' in params:
                from .design_subject import clean_components
                value['components'] = clean_components(params['components'])
            if 'target_image_id' in params:
                from .design_subject import is_modeling_target
                if not is_modeling_target(value, self.entry(value, params['target_image_id'])):
                    raise ValueError('A presentation or unframed product image cannot be the modeling target; generate an isolated modeling concept.')
                value['target_image_id'] = params['target_image_id']
            if 'required_views' in params:
                value['required_views'] = clean_views(params['required_views'])
            if 'view_targets' in params:
                targets = params['view_targets']
                if not isinstance(targets, list) or len(targets) > 12:
                    raise ValueError('Use up to 12 view target records; an empty list clears them.')
                mapping = {}
                for target in targets:
                    if not isinstance(target, dict) or set(target) != {'view','image_id'}:
                        raise ValueError('Each view target needs exactly view and image_id.')
                    view = clean_view(target['view'])
                    if view in mapping:
                        raise ValueError('Each view may have only one comparison target.')
                    image_id = target['image_id']
                    if not isinstance(image_id, str) or not 1 <= len(image_id) <= 80:
                        raise ValueError('A view target needs an image ID from this project.')
                    from .design_subject import is_modeling_target
                    if not is_modeling_target(value, self.entry(value, image_id)):
                        raise ValueError('View targets must be modeling references, not presentation or unframed product images.')
                    mapping[view] = image_id
                value['view_targets'] = mapping
            if objective_revision(value) != revision or value.get('source_geometry') != previous['source_geometry']:
                value.setdefault('objective_history', []).append(dict(previous, revision=revision, changed=time.time()))
                value['status'] = 'developing'
            if params.get('status') == 'self_assessed_complete':
                concept = self.concept_prerequisite(params['project'])
                if concept['required'] and not concept['satisfied']:
                    raise ValueError('Visual design is not ready for self-assessed completion: ' + '; '.join(concept['blockers'][:3]))
                quality = quality_summary(value)
                if not quality['ready']:
                    raise ValueError('Visual design is not ready for self-assessed completion: ' + '; '.join(quality['blockers'][:3]))
                value['status'] = 'self_assessed_complete'
            self._save(value)
            return value

    def remove(self, project, image_id):
        with LOCK:
            value = self.read(project)
            row = self.entry(value,image_id)
            from .design_quality import objective_revision
            revision = objective_revision(value)
            previous = {k:deepcopy(value.get(k)) for k in ('goal','criteria','target_image_id','required_views','view_targets')}
            # Resolve/hash-check both owned files before unlinking. Never delete source files.
            paths = [self.image_path(project,image_id,reference=ref) for ref in (False,True)]
            value['images'].remove(row)
            value['status'] = 'developing'
            if value['active_image_id'] == image_id: value['active_image_id'] = None
            value['view_targets'] = {view:target for view,target in value.get('view_targets', {}).items() if target != image_id}
            if value.get('target_image_id') == image_id:
                value['target_image_id'] = None  # Never silently promote a different render/concept.
            if objective_revision(value) != revision:
                value.setdefault('objective_history', []).append(dict(previous, revision=revision, changed=time.time()))
            for child in value['images']:
                if child.get('parent_id') == image_id: child['parent_removed'] = True
            self._save(value)
            for path in paths: path.unlink(missing_ok=True)
            return {'removed':image_id,'original_source_deleted':False}

    def request(self, project, key, **values):
        with LOCK:
            value = self.read(project)
            value['requests'].setdefault(key,{}).update(values,updated=time.time())
            self._save(value)
            return deepcopy(value['requests'][key])

    def add_review(self, project, image_id, review):
        with LOCK:
            value = self.read(project)
            image = self.entry(value, image_id)
            from .design_revision import decorate_review
            review = decorate_review(value, image, review)
            review.setdefault('image_id', image_id)
            reviews = image['reviews']
            if not any(r.get('operation_key')==review.get('operation_key') for r in reviews):
                reviews.append(review)
            self._save(value)

    def forget_generated(self, identifier):
        with LOCK:
            for board in self.list():
                value = self.read(board['id'])
                for row in list(value['images']):
                    if row.get('source',{}).get('kind')=='generated' and row['source'].get('id')==identifier:
                        self.remove(board['id'],row['id'])
                value = self.read(board['id'])
                keys = [k for k,r in value['requests'].items() if r.get('generated_id')==identifier]
                if keys:
                    for key in keys: del value['requests'][key]
                    self._save(value)

    def describe(self, project, offset=0, limit=20):
        value = self.read(project)
        from .design_subject import iteration_feedback
        value['iteration_feedback'] = iteration_feedback(value)
        from .design_quality import quality_summary, target_id
        value['quality'] = quality_summary(value, image_dir=self._path(project))
        value['target_image_id'] = target_id(value)
        from .design_subject import master_reference_status
        value['master_reference'] = master_reference_status(value)
        images = value.pop('images')
        value['images'] = [{k:v for k,v in row.items() if k not in {'file','reference_file','operation_key'}}
                           for row in images[offset:offset+limit]]
        value['total_meshes'], value['meshes'] = len(value['meshes']), value['meshes'][-6:]
        if value.get('components'):
            from .design_subject import component_status
            value['components'] = component_status(dict(value, images=images, meshes=self.read(project)['meshes']))
        value.update(total_images=len(images),next_offset=offset+limit if offset+limit<len(images) else None,
            note='Ordered snapshots. Active reference is for image generation; target_image_id/view_targets define the visual objective. '
                 'Concept generations and model critiques never establish CAD correctness. '
                  'Bound source_geometry requirements outrank generated concepts; inspect actual source reuse and geometry separately. '
                 'self_assessed_complete is an agent judgment; run verify_project for actual outputs. '
                 'Project images are stored and hash-checked in the design history on the PC, so design_list is their '
                 'current file check; they are not files in /work or /data unless design_export copies one, and an empty '
                 '/data project folder does not mean they are missing.')
        return value

    def add_mesh(self, project, record):
        """Remember a generated starting mesh; its GLB/STL/JSON stay in meshes/."""
        with LOCK:
            value = self.read(project)
            value['meshes'] = [row for row in value['meshes'] if row.get('id') != record['id']] + [record]
            self._save(value)
            return record

    def quality(self, project):
        from .design_quality import quality_summary
        return quality_summary(self.read(project), image_dir=self._path(project))

    def planning_snapshot(self, project, limit=8):
        """Bounded working set, not page one of a growing reference archive."""
        from .design_quality import quality_summary, target_id
        value = self.read(project)
        images = value.pop('images')
        complete = dict(value, images=images)
        from .design_subject import iteration_feedback
        value['iteration_feedback'] = iteration_feedback(complete)
        value['quality'] = quality_summary(complete, image_dir=self._path(project))
        value['target_image_id'] = target_id(complete)
        from .design_subject import master_reference_status
        value['master_reference'] = master_reference_status(complete)
        ordered = []
        def include(row):
            if row is not None and row['id'] not in {item['id'] for item in ordered}:
                ordered.append(row)
        for identifier in (value['target_image_id'], value.get('active_image_id')):
            include(next((row for row in images if row['id'] == identifier), None))
        for row in sorted((row for row in images if row.get('kind') == 'render'),
                          key=lambda row: row['sequence'], reverse=True)[:4]:
            include(row)
        for row in images:
            if row.get('kind') == 'reference': include(row)
        for row in reversed(images): include(row)
        selected = ordered[:limit]
        if value.get('components'):
            from .design_subject import component_status
            value['components'] = component_status(complete)
        value['total_meshes'], value['meshes'] = len(value['meshes']), value['meshes'][-3:]
        value['images'] = [{k:v for k,v in row.items() if k not in {'file','reference_file','operation_key'}}
                           for row in selected]
        value.update(total_images=len(images), next_offset=0 if len(selected)<len(images) else None,
            image_selection='target_active_recent_renders_then_references',
            unselected_images=len(images)-len(selected), image_offset=None,
            note='Prioritized metadata working set, not a contiguous page. Use design_list offset 0 for the full ordered archive. No pixels or verification are implied.')
        return value


def generated_bytes(identifier, root=None):
    if re.fullmatch('[0-9]{8}T[0-9]{6}-[a-f0-9]{10}', identifier) is None:
        raise ValueError('Use an observed generated image ID.')
    root = Path(root) if root is not None else DATA / 'generated_images'
    path = root / (identifier + '.png')
    if path.is_symlink() or not path.is_file() or path.resolve().parent != root.resolve():
        raise ValueError('Generated image is unavailable.')
    if path.stat().st_size > MAX_IMAGE_BYTES: raise ValueError('Generated image exceeds snapshot budget.')
    return path.read_bytes()
