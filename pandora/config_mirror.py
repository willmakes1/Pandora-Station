"""Bounded baseline/current configuration evidence and opt-in modification capture.

Copies in Kuzu and on disk are descriptive. They are never imported as Python,
executed, or used to expand the agent's permissions. Detailed logging starts off.
"""
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import queue
import threading
import time
import uuid

from .config_artifacts import validate_artifacts, MAX_ARTIFACT_BYTES, MAX_TOTAL_BYTES
from .modification_log import COMMIT_LOCK, subscribe, unsubscribe, modification_context, provenance
from .storage_budget import StorageBudget, _network_path, _reparse

MAX_MANIFEST_BYTES=16*1024*1024
MAX_LOG_BYTES=32*1024*1024
MAX_EVENT_BYTES=4*1024*1024
COPY_RECHECK_SECONDS=300
DATA_FILES={
    'saved.harness_templates':('harness_templates/overrides.json','Versioned harness prompt and schema customizations'),
    'request.appearance_design':('appearance_design_request.json','Owner face/hair design recommendation'),
    'avatar.behaviors':('avatar_revisions/behaviors.json','Editable movements, facial expressions and emotion presets'),
    'avatar.active_revision':('avatar_revisions/active.json','Active and previous avatar revision'),
    'request.clothing_design':('clothing_design_request.json','Owner clothing-design recommendation and ingestion status'),
    'wardrobe.designed':('designed_wardrobe/manifest.json','Installed clothing-only GLB revision'),
    'workspace.backend':('local_vm/config.json','Operator-selected local VM transport'),
    'saved.settings':('settings.json','Saved settings and raw initialization prompts'),
    'saved.self_style':('self_style.json','Self-adjusted voice and persona controls'),
    'state.character':('memory/character_state.json','Current modeled self state'),
    'saved.wardrobe':('avatar_wardrobe.json','Clothing items and RGB palettes'),
    'saved.desktop':('avatar_desktop.json','Desktop appearance placement controls'),
    'saved.motion':('avatar_motion.json','Motion and physics controls'),
    'recovery.baseline':('recovery/baseline.json','Existing known-good recovery baseline'),
}
SOURCE_FILES=('expert_library.py','expert_library_ui.py','fabrication_contract.py','prompt_files.py','harley_geometry.py','slicer_backend.py','slicer_profiles.py','slicer_runner.py','slicer_gcode.py','design_subject.py','design_prerequisites.py','idle_design_context.py','design_freshness.py','design_route_evidence.py','design_recovery_context.py','visual_review_contract.py','workspace_route_source.py','capability_focus.py','tool_recovery.py','owner_email.py','config.py','persona.py','character_state.py','self_controls.py','avatar_commands.py','image_queue.py','qwen_reasoned_tools.py',
              'cached_llama.py','llamampere_runtime.py','coding_specialist.py','specialist_runtime.py','model_context.py','model_file_identity.py','project_image_request.py','owned_trash.py',
              'gpu_devices.py','compute_policy.py','image_runtime.py','gemma_runtime.py',
              'omni_cache.py','omni_profile.py','omni_runtime.py','omni_worker.py','omni_controller.py','omni_speech.py','omni_delivery.py',
              'vision_messages.py','harley_blender.py','blender_scene_tools.py','blender_preview.py','blender_scene_contract.py','harley_cad.py','print_workshop.py','context_pages.py','design_quality.py','design_contract.py','design_history.py','design_workflow.py','design_views.py',
              'generation_diagnostics.py','generation_stream.py','generation_rain.py','generation_recovery.py','generation_repetition.py','task_handoff.py',
              'mini_task_contract.py','operation_routes.py','workspace_source.py','workspace_edits.py','cad_api_probe.py','blender_api_probe.py','workspace_effects.py','asset_import.py','artifact_review.py','workspace_progress.py','skill_workspace.py',
              'public_web.py','design_references.py','workspace_activity_evidence.py','workspace_run_history.py','improvement_contract.py','improvement_experiments.py','tool_reconsideration.py','wardrobe_provenance.py',
              'harley_assembly.py','assembly_design.py','vm_file_client.py','mini_workspace_view.py','local_website.py','config_mirror.py','storage_budget.py',
              'collaboration_mailbox.py','mini_harley_worker.py','peer_dialogue.py','peer_planning.py','peer_work.py','joint_work_view.py','peer_work_protocol.py','mini_task.py','mini_task_executor.py','mini_task_runner.py','reference_library.py','reference_worker.py','group_control.py','harley_tray.py','runtime.py',
              'data_cleanup.py','data_cleanup_controller.py','project_cleanup.py','project_cleanup_ui.py','vm_workspace_cleanup.py','vm_cleanup_helper.py','drafts.py','workflow_drafts.py','skill_output_drafts.py','skill_input_sources.py','drafts_ui.py','reflection_ui.py','skills_ui.py','tools_skills_ui.py',
              'tool_manual.py','creative_workflows.py','project_audit.py','workspace_registry.py','workspace_backend.py','website_catalog.py','capability_registry.py','contract_validation.py','schema_grammar.py','browser_checks.py','geometry_probe.py','project_verification.py','creator_mission.py','source_assembly.py','task_requirements.py','skill_catalog.py',
              'skill_testing.py','skill_test_limits.py','automatic_skill_tests.py','guarded_skill_update.py','skill_patches.py','bundled_skills.py','bundled_creator_file.py','bundled_calculator.py','bundled_topic_normalizer.py','tool_grammar.py','conversation_router.py','tool_grounding.py','tool_outcomes.py',
              'coding_proposals.py','skill_creation.py','skill_repairs.py','expert_consultation.py','expert_planning.py','plan_comparison.py','consultation_assessment.py','expert_evidence.py','background_coder.py','owned_process.py',
              'code_assist_service.py','code_assist_controller.py','repair_worker.py','repair_ui.py','proposal_adoption.py','proposal_installation.py','proposal_requests.py',
              'wardrobe.py','wardrobe_design.py','avatar_revision.py','avatar_behaviors.py','reflection.py','reflection_grammar.py','idle_runtime.py','idle_evidence.py','idle_recall.py','idle_agenda.py','agenda_items.py','idle_draft_review.py','draft_followthrough.py','draft_goal_review.py','draft_structure.py','commercial_review.py','draft_target_edits.py','draft_edit_history.py','goal_review.py','owner_facts.py','owner_facts_ui.py','idle_skill_review.py','idle_creation_contract.py','gui.py','app.py',
              'self_knowledge.py','self_inspection.py','skill_inspection.py','config_artifacts.py','local_skills.py','memory.py','ram_memory.py','relationship_migration.py','runtime_charter.py',
              'semantic_memory.py','repair_lessons.py','generation_metrics.py','generation_diagnostics.py','prompt_layout.py',
              'activity_context.py','design_revision.py','working_record.py',
              'avatar_rendering.py','skill_runtime.py','skill_sandbox.py','skill_sandbox_worker.py','recovery.py',
              'desktop_control.py','desktop_agent.py','desktop_controller.py','session_commands.py',
              'agent_runtime.py','route_labels.py','native_tool_route.py','native_conversation.py','conversation.py','conversation_tools.py','conversation_actions.py','conversation_controller.py','chat_display.py','conversation_grammar.py')
SOURCE_FILES += ('website_themes.py','website_sources.py','website_renderer.py','website_publisher.py','website_lifecycle.py')
SOURCE_FILES += ('project_brief.py', 'project_brief_ui.py', 'performance_timeline.py', 'performance_ui.py', 'asset_catalog.py', 'asset_catalog_ui.py')
SOURCE_FILES += ('output_plan.py', 'output_capabilities.py', 'deliverable_observations.py')
SOURCE_FILES += ('cv_guides.py', 'harley_cv.py')

SOURCE_FILES += ('limits_policy.py', 'limits_ui.py', 'sandbox_runtime_sync.py')
SOURCE_FILES += ('lesson_contract.py','reusable_lessons.py','improvement_dashboard.py','improvement_ui.py',
                 'research_workflows.py')
SOURCE_FILES += ('agent_profiles.py', 'agent_archive.py', 'agent_profiles_ui.py',
                 'profile_workspace.py', 'profile_workspace_restore.py',
                 'workspace_snapshot.py', 'settings_workspace_ui.py', 'settings_sections.py', 'ui_theme.py')
ORIGINAL_FILES=('settings.json','persona.py','config.py')
SOURCE_FILES += ('harness_store.py','harness_workflows.py','harness_templates.py','harness_profiles.py',
                 'harness_reports.py','harness_packages.py','harness_runtime_manifest.py',
                 'structured_json.py','structured_response.py','trial_models.py')
SOURCE_FILES += ('document_contract.py','document_guides.py','document_templates.py','document_publications.py',
                 'document_spreadsheets.py','document_edits.py','document_office.py','document_runner.py','document_verification.py','harley_documents.py')
SOURCE_FILES += ('agent_web_policy.py','agent_browser.py','browser_network.py','browser_tools.py',
                 'private_file_context.py','private_credential_vault.py','private_analysis.py')
SOURCE_FILES += ('connector_contract.py','connectors.py','connector_ui.py')
ASSET_FILES=('physicsrig.json','animation_manifest.json','outfits.json')
GUIDE_WEBSITE_FILES = ('docs/automatic-websites.md',)
GUIDE_FILES=('docs/EXPERT_LIBRARIES.md','docs/LOCAL_SLICER.md','docs/FABRICATION_OVERVIEW.md','docs/AVATAR_BEHAVIORS.md','docs/AVATAR_APPEARANCE_REVISIONS.md','docs/AVATAR_CLOTHING_DESIGN.md','docs/LOCAL_WORKSPACE.md','pandora/blender_guide.md','pandora/cad_guide.md','pandora/assembly_guide.md','docs/TOOL_REGISTRY_AND_VERIFICATION.md','docs/CREATIVE_WORKFLOWS.md','docs/CREATIVE_WORK_FOLLOWTHROUGH.md','docs/CREATIVE_WORKSHOP_STATUS.md',
             'docs/REUSABLE_VM_TOOLS.md','docs/PRINT_PRODUCT_WORKSHOP.md','docs/PRINTABLE_PRODUCT_SESSION.md','docs/REASONING.md','docs/IMAGES.md',
             'docs/AGENT_OPERATING_MODEL.md','docs/RECOVERY.md','docs/DUAL_GPU.md','docs/REASONER_LATENCY_AUDIT.md','docs/OMNI_TRIAL.md','docs/OWNER_EMAIL.md','docs/CONTEXT_MEMORY.md','docs/DOCUMENT_WORKSHOP.md') + GUIDE_WEBSITE_FILES


GUIDE_FILES += ('docs/AGENT_WEB_ACCESS.md', 'docs/CONNECTORS.md')

def _now():return datetime.now(timezone.utc).isoformat()
def _encoded(value):return json.dumps(value,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)
def _sha(content):return hashlib.sha256(content.encode('utf-8')).hexdigest()
def _copy_path(folder,row):
    suffix='.'+row['sha256'] if row['version']=='current' else ''
    return folder/row['version']/(row['artifact']+suffix+'.txt')


def _local(path,root):
    path=Path(path).absolute();root=Path(root).absolute()
    if not path.is_relative_to(root) or _network_path(path):raise ValueError('Configuration path is outside the local owned root.')
    for ancestor in reversed((path,*path.parents)):
        # lstat alone checks existence without following a dangling link. This
        # path runs for every mirror copy on every committed settings change.
        try:info=ancestor.lstat()
        except FileNotFoundError:continue
        if _reparse(info):raise ValueError('Configuration links/junctions are not allowed.')
    return path


def _read(path,root):
    path=_local(path,root)
    if not path.exists():return None
    if not path.is_file() or path.stat().st_size>MAX_ARTIFACT_BYTES:raise ValueError('Configuration artifact is not a bounded text file.')
    data=path.read_bytes()
    if len(data)>MAX_ARTIFACT_BYTES:raise ValueError('Configuration artifact grew beyond its bound.')
    return data.decode('utf-8')


def load_preserved_config_artifacts(data_root):
    """Exact validated rows, without opening the original graph during recovery."""
    root=Path(data_root).absolute();folder=_local(root/'configuration_mirror',root)
    manifest=_local(folder/'manifest.json',root)
    if not manifest.exists():
        if folder.exists() and any(p.name!='modifications.jsonl' for p in folder.iterdir()):
            raise ValueError('Configuration mirror manifest is missing; refusing to recapture its baseline.')
        return []
    if manifest.stat().st_size>MAX_MANIFEST_BYTES:raise ValueError('Configuration manifest is oversized.')
    document=json.loads(manifest.read_text(encoding='utf-8'))
    if not isinstance(document,dict) or set(document)!={'schema_version','records'} or document['schema_version']!=1:
        raise ValueError('Invalid configuration mirror manifest.')
    rows=validate_artifacts(document['records'])
    for row in rows:
        path=_local(_copy_path(folder,row),root)
        # The committed manifest is authoritative for replaceable current copies.
        # A service can repair them from these exact validated bytes. Never repair
        # or recapture an immutable original on a baseline mismatch.
        if row['version']=='baseline' and (not path.is_file() or path.stat().st_size>MAX_ARTIFACT_BYTES or path.read_bytes()!=row['content'].encode('utf-8')):
            raise ValueError('Configuration mirror copy failed integrity validation: '+row['id'])
    return rows


class ConfigurationCapture:
    def __init__(self,memory,data_root,project_root,*,storage=None,status_callback=None):
        self.memory=memory;self.data_root=Path(data_root).absolute();self.project_root=Path(project_root).absolute()
        _local(self.data_root,self.data_root);_local(self.project_root,self.project_root)
        from .relationship_migration import retire_saved_preferences
        retire_saved_preferences(self.data_root)
        self.folder=self.data_root/'configuration_mirror'
        budget_root=self.project_root if self.data_root.is_relative_to(self.project_root) else self.data_root
        self.storage=storage or StorageBudget(budget_root,metadata_path=self.data_root/'configuration_budget.json')
        self.status_callback=status_callback
        self.enabled=False;self.capture_error='';self.mirror_error='';self.closed=False;self._capture_id='';self._session='';self._prompt=''
        self._rows={row['id']:row for row in load_preserved_config_artifacts(self.data_root)}
        self._graph_dirty=bool(self._rows)
        self._derived={};self._file_cache={};self._copy_cache={};self._queue=queue.Queue(maxsize=128);self._state_lock=threading.RLock()
        self._stopping=False
        self._stop_queued=False
        self._paths={os.path.normcase(str(self.data_root/relative)):key for key,(relative,_) in DATA_FILES.items()}
        self._subscription=subscribe([self.data_root/v[0] for v in DATA_FILES.values()],self._observe)
        self._worker=threading.Thread(target=self._work,name='Pandora configuration capture',daemon=True);self._worker.start()
        self._enqueue('restore',{})

    @property
    def error(self):return self.mirror_error or self.capture_error

    def _status(self,message=''):
        result={'enabled':self.enabled,'error':self.error,'message':message or self.error or ('Capturing changes' if self.enabled else 'Capture off')}
        if self.status_callback:
            try:self.status_callback(dict(result))
            except Exception:pass
        return result

    def _fail(self,exc,*,mirror=False):
        with self._state_lock:
            self.enabled=False
            if mirror:self.mirror_error=str(exc)[:500]
            else:self.capture_error=str(exc)[:500]
        self._status('Capture stopped: '+self.error)

    def _enqueue(self,kind,payload,*,event_context=None,capture_id=None):
        with COMMIT_LOCK:
            if self._stopping or self.closed:return
            context={'observed_at':_now(),'session_id':self._session,'prompt_id':self._prompt,**(event_context or provenance())}
            try:self._queue.put_nowait((kind,payload,context,self._capture_id if capture_id is None and self.enabled else (capture_id or '')))
            except queue.Full:self._fail('Configuration capture queue is full; completed saves are unaffected.')

    def _observe(self,event):
        try:
            if event['read_error']:raise ValueError(event['read_error'])
            if len(event['after'])>MAX_ARTIFACT_BYTES:raise ValueError('Committed configuration is oversized.')
            payload=dict(event,artifact=self._paths[os.path.normcase(event['path'])])
            self._enqueue('commit',payload,event_context=event['provenance'])
            if payload['artifact'] in {'avatar.active_revision', 'avatar.behaviors'}:
                self._enqueue('sync', {'avatar.motion_catalog': self._motion_catalog_snapshot()},
                              event_context=event['provenance'])
        except Exception as exc:self._fail(exc,mirror=True)

    def context(self,actor,source,session_id=None,prompt_id=None,activity_id=None):
        return modification_context(actor,source,session_id,prompt_id,activity_id)

    def _snapshots(self):
        result={}
        for key,(relative,title) in DATA_FILES.items():
            result[key]={'content':self._cached_read(self.data_root/relative,self.data_root),'title':title,
                         'source_path':'user_data/'+relative,'format':'json'}
        result['avatar.motion_catalog'] = self._motion_catalog_snapshot()
        for name in SOURCE_FILES:
            result['source.'+name]={'content':self._cached_read(self.project_root/'pandora'/name,self.project_root),
                 'title':'Raw application source: '+name,'source_path':'pandora/'+name,'format':'python'}
        for relative in GUIDE_FILES:
            artifact='guide.'+relative.replace('/','.').lower()
            result[artifact]={'content':self._cached_read(self.project_root/relative,self.project_root),
                 'title':'Application capability guide: '+Path(relative).name,'source_path':relative,'format':'text'}
        result['source.main.py']={'content':self._cached_read(self.project_root/'main.py',self.project_root),
            'title':'Raw application startup entry point','source_path':'main.py','format':'python'}
        for name in ASSET_FILES:
            relative='assets/avatar/harley/'+name
            result['asset.'+name]={'content':self._cached_read(self.project_root/relative,self.project_root),
                'title':'Authored avatar configuration: '+name,'source_path':relative,'format':'json'}
        mesh=_local(self.project_root/'assets/avatar/harley/harley.glb',self.project_root)
        reference={'path':'assets/avatar/harley/harley.glb','available':mesh.is_file(),'binary_copied':False}
        if mesh.is_file():
            info=mesh.stat();fingerprint=(info.st_mtime_ns,info.st_size)
            if info.st_size>128*1024*1024:raise ValueError('Avatar integrity reference exceeds its bounded hash size.')
            key='hash:'+str(mesh);cached=self._file_cache.get(key)
            if not cached or cached[0]!=fingerprint:
                with mesh.open('rb') as stream:digest=hashlib.file_digest(stream,'sha256').hexdigest()
                cached=(fingerprint,digest);self._file_cache[key]=cached
            reference.update(bytes=info.st_size,sha256=cached[1])
        result['asset.avatar_mesh']={'content':_encoded(reference),'title':'Avatar GLB integrity reference; no binary copy',
            'source_path':'assets/avatar/harley/harley.glb','format':'json'}
        for name in ORIGINAL_FILES:
            relative='recovery/before-protective-preference-20261107/'+name
            content=self._cached_read(self.data_root/relative,self.data_root)
            if content is not None:
                result['original.preprotective.'+name]={'content':content,'title':'Preserved configuration before protective preference: '+name,
                    'source_path':'user_data/'+relative,'format':'json' if name.endswith('.json') else 'python',
                    'baseline_provenance':'existing_prechange_snapshot_20261107'}
        from .config import DEFAULTS
        result['factory.defaults']={'content':_encoded(DEFAULTS),'title':'Factory defaults for this application revision',
                                    'source_path':'pandora/config.py:DEFAULTS','format':'json'}
        result.update(self._derived)
        return result

    def _motion_catalog_snapshot(self):
        from .avatar_behaviors import catalog_snapshot
        try:
            catalog = catalog_snapshot(self.project_root, self.data_root)
        except (OSError, ValueError, TypeError, KeyError) as exc:
            catalog = {'source': 'pandora.avatar_behaviors', 'available': False, 'error': str(exc)[:500]}
        return {'content': _encoded(catalog), 'title': 'Current avatar animation clips and separate saved presets',
                'source_path': 'derived:avatar.motion_catalog', 'format': 'json'}

    def _cached_read(self,path,root):
        path=_local(path,root)
        info=path.stat() if path.exists() else None
        fingerprint=(info.st_mtime_ns,info.st_size) if info else None
        cached=self._file_cache.get(str(path))
        if cached and cached[0]==fingerprint:return cached[1]
        content=_read(path,root);self._file_cache[str(path)]=(fingerprint,content)
        return content

    def sync(self,settings=None,runtime=None,effective_prompts=None,gui_parameters=None,source='application'):
        try:
            with COMMIT_LOCK:
                if self._stopping or self.closed:return self._status()
                for key,value,title in (('effective.settings',settings,'Effective merged settings'),
                    ('effective.runtime',runtime,'Observed runtime state'),('effective.prompts',effective_prompts,'Effective composed prompts'),
                    ('effective.gui_parameters',gui_parameters,'All exposed GUI parameters')):
                    if value is not None:
                        content=_encoded(value)
                        if len(content.encode('utf-8'))>MAX_ARTIFACT_BYTES:raise ValueError('Effective configuration snapshot is oversized.')
                        self._derived[key]={'content':content,'title':title,'source_path':'runtime:'+key,'format':'json'}
                self._enqueue('sync',self._snapshots(),event_context=provenance(source=source))
        except Exception as exc:self._fail(exc,mirror=True)
        return self._status()

    def start(self,session_id='',prompt_id=''):
        with COMMIT_LOCK:
            if self._stopping or self.closed:raise RuntimeError('Configuration capture is closed.')
            if self.error:raise RuntimeError('Resolve the capture error before restarting: '+self.error)
            if self.enabled:return self._status()
            context=provenance(source='capture.start',session_id=session_id,prompt_id=prompt_id)
            self._session=session_id;self._prompt=prompt_id;self._capture_id=uuid.uuid4().hex
            snapshots=self._snapshots()
            self.enabled=True
            self._enqueue('start',snapshots,event_context=context,capture_id=self._capture_id)
        return self._status()

    def stop(self):
        with COMMIT_LOCK:
            if self.enabled:
                capture=self._capture_id;self.enabled=False
                try:self._enqueue('stop',self._snapshots(),event_context=provenance(source='capture.stop',session_id=self._session,prompt_id=self._prompt),capture_id=capture)
                except Exception as exc:self._fail(exc)
        return self._status()

    def record_change(self,kind,target,before,after,*,actor=None,source=None,session_id=None,prompt_id=None,activity_id=None):
        """Call only after committed graph/skill/agenda CRUD, never for a proposal."""
        if not self.enabled:return False
        try:
            if not isinstance(kind,str) or not isinstance(target,str) or len(kind)>80 or len(target)>240:raise ValueError('Invalid change identity.')
            payload={'kind':kind,'target':target,'before':before,'after':after,'committed_at':_now()}
            if len(_encoded(payload).encode('utf-8'))>MAX_EVENT_BYTES//2:raise ValueError('Modification payload exceeds the event limit.')
            self._enqueue('change',json.loads(_encoded(payload)),event_context=provenance(actor=actor,source=source,session_id=session_id,prompt_id=prompt_id,activity_id=activity_id))
            return True
        except Exception as exc:self._fail(exc);return False

    def _row(self,key,snapshot,version,*,baseline_provenance='first_capture_existing_configuration'):
        content=snapshot['content'];exists=content is not None;content=content or ''
        return {'id':version+':'+key,'artifact':key,'version':version,'title':snapshot['title'],
                'content':content,'sha256':_sha(content),'source_path':snapshot['source_path'],
                'source_identity':'pandora.application.configuration',
                'provenance':baseline_provenance if version=='baseline' else 'current_committed_configuration',
                'captured_at':_now(),'format':snapshot['format'],'exists':exists}

    def _apply(self,key,snapshot,*,before=None,precommit=False):
        old=self._rows.get('current:'+key)
        if 'baseline:'+key not in self._rows:
            initial={**snapshot,'content':before} if precommit else snapshot
            provenance_value='first_observed_precommit_configuration' if precommit else snapshot.get('baseline_provenance',('factory_defaults_at_first_capture' if key=='factory.defaults' else 'first_capture_existing_configuration'))
            self._rows['baseline:'+key]=self._row(key,initial,'baseline',baseline_provenance=provenance_value)
        candidate=self._row(key,snapshot,'current')
        if old and all(candidate[k]==old[k] for k in candidate if k!='captured_at'):return None
        self._rows[candidate['id']]=candidate
        return {'kind':'configuration','target':key,'before':old,'after':candidate}

    def _size(self):
        total=0
        if self.folder.exists():
            for path in self.folder.rglob('*'):
                if path.is_file() and not path.is_symlink():total+=path.stat().st_size
        for path in self.memory.path.parent.glob(self.memory.path.name+'*'):
            if path.is_file():total+=path.stat().st_size
        return total

    def _reserve(self):
        state=self.storage.snapshot()
        if not state['known'] or state['stale']:self.storage.scan_now()
        return self.storage.reserve(64*1024*1024)

    @staticmethod
    def _copy_fingerprint(info):
        return (info.st_dev,info.st_ino,info.st_mode,info.st_size,info.st_mtime_ns,info.st_ctime_ns)

    def _copy_matches(self,path,data,digest):
        """Avoid rereading every unchanged source copy on a state-only update.

        The cache is local to this worker and bounded by retained artifact paths.
        Replacement/in-place metadata changes invalidate it; periodic byte
        rechecks cover files whose size/timestamps were deliberately preserved.
        Startup and recovery still perform full baseline integrity validation.
        """
        key=str(path)
        try:info=path.stat()
        except FileNotFoundError:
            self._copy_cache.pop(key,None);return False
        fingerprint=self._copy_fingerprint(info);cached=self._copy_cache.get(key);now=time.monotonic()
        if (cached and cached[0]==fingerprint and cached[1]==digest
                and 0<=now-cached[2]<COPY_RECHECK_SECONDS):return True
        matches=info.st_size==len(data) and path.read_bytes()==data
        if matches and self._copy_fingerprint(path.stat())==fingerprint:
            self._copy_cache[key]=(fingerprint,digest,now)
            return True
        self._copy_cache.pop(key,None)
        return False

    def _persist(self):
        rows=validate_artifacts(list(self._rows.values()))
        self.folder.mkdir(parents=True,exist_ok=True)
        for row in rows:
            path=_local(_copy_path(self.folder,row),self.data_root)
            data=row['content'].encode('utf-8')
            if self._copy_matches(path,data,row['sha256']):continue
            if path.exists() and row['version']=='baseline':raise ValueError('Immutable baseline copy differs; refusing overwrite.')
            path.parent.mkdir(parents=True,exist_ok=True)
            temporary=path.with_suffix('.tmp');temporary.write_bytes(data);os.replace(temporary,path)
        document={'schema_version':1,'records':rows};encoded=_encoded(document).encode('utf-8')
        if len(encoded)>MAX_MANIFEST_BYTES:raise ValueError('Configuration manifest exceeds the disk bound.')
        temporary=self.folder/'manifest.json.tmp';temporary.write_bytes(encoded);os.replace(temporary,self.folder/'manifest.json')
        self._graph_dirty=True
        self.memory.import_config_artifacts(rows,sync_current=True)
        self._graph_dirty=False
        # Current content-addressed files make manifest publication atomic. Keep
        # only the committed generation, never an unbounded off-mode history.
        keep={_copy_path(self.folder,row) for row in rows if row['version']=='current'}
        current=self.folder/'current'
        if current.exists():
            for path in current.iterdir():
                if path in keep:continue  # Already checked above; no cleanup needed.
                _local(path,self.data_root)
                if path.is_file():
                    path.unlink();self._copy_cache.pop(str(path),None)

    def _log(self,event,capture,context):
        if not capture or self.capture_error or self.mirror_error:return
        document={'schema_version':1,'capture_id':capture,'at':context.get('observed_at',_now()),'written_at':_now(),**context,**event}
        data=(json.dumps(document,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n').encode('utf-8')
        path=_local(self.folder/'modifications.jsonl',self.data_root)
        previous=path.stat().st_size if path.exists() else 0
        # Start/stop carry the full already-bounded configuration manifest,
        # which can exceed an ordinary change event as the source inventory
        # grows. Keep the total opt-in log allowance unchanged.
        event_limit = MAX_MANIFEST_BYTES if event.get('kind') in {'start_snapshot','stop_snapshot'} else MAX_EVENT_BYTES
        if len(data)>event_limit:raise ValueError('Modification event size limit reached; capture stopped.')
        if previous+len(data)>MAX_LOG_BYTES:raise ValueError('Modification log limit reached; capture stopped.')
        with path.open('ab') as stream:stream.write(data);stream.flush();os.fsync(stream.fileno())

    def _work(self):
        while True:
            item=self._queue.get()
            if item is None:self._queue.task_done();return
            kind,payload,context,capture=item;ticket=None;before_size=0
            old_rows=dict(self._rows)
            try:
                if kind=='barrier':payload.set();continue
                if kind=='restore':
                    if self._rows:
                        ticket=self._reserve();before_size=self._size();self._persist()
                    continue
                changes=[]
                if kind in {'sync','start','stop'}:
                    for key,snapshot in payload.items():
                        changed=self._apply(key,snapshot)
                        if changed:changes.append(changed)
                elif kind=='commit':
                    key=payload['artifact'];relative,title=DATA_FILES[key]
                    snapshot={'content':payload['after'].decode('utf-8'),'title':title,'source_path':'user_data/'+relative,'format':'json'}
                    changed=self._apply(key,snapshot,before=payload['before'].decode('utf-8') if payload['before'] is not None else None,precommit=True)
                    if changed:
                        # These are the actual bytes immediately before/after
                        # the successful atomic replace, even if an external
                        # editor changed the file since the last mirror sync.
                        changed.update(commit_sequence=payload['commit_sequence'],committed_at=payload['committed_at'],
                                       before_content=payload['before'].decode('utf-8') if payload['before'] is not None else None,
                                       after_content=snapshot['content'])
                        changes.append(changed)
                if not changes and not self._graph_dirty and kind not in {'start','stop','change'}:continue
                ticket=self._reserve();before_size=self._size()
                if changes or self._graph_dirty:self._persist()
                self.mirror_error=''
                try:
                    if kind in {'start','stop'}:
                        self._log({'kind':kind+'_snapshot','artifacts':list(self._rows.values())},capture,context)
                    elif kind=='change':self._log(payload,capture,context)
                    else:
                        for change in changes:self._log(change,capture,context)
                except Exception as exc:self._fail(exc)
            except Exception as exc:
                # The manifest may already have committed before graph IO failed.
                # Its original metadata is authoritative; never recapture an
                # initial row with a new timestamp/provenance during retry.
                try:
                    committed=load_preserved_config_artifacts(self.data_root)
                    self._rows={r['id']:r for r in committed} if committed else old_rows
                except Exception:
                    self._rows=old_rows
                self._fail(exc,mirror=True)
            finally:
                if ticket:
                    try:self.storage.commit(ticket,max(0,self._size()-before_size))
                    except Exception as exc:self._fail(exc,mirror=True)
                self._queue.task_done()

    def flush(self,timeout=15):
        with COMMIT_LOCK:
            if self.closed:return not self.error
            ready=None
            if not self._stopping:
                ready=threading.Event()
                try:self._queue.put(('barrier',ready,{},''),timeout=timeout)
                except queue.Full:self._fail('Configuration capture could not drain.');return False
        if ready is None:
            self._worker.join(timeout=timeout)
            return not self._worker.is_alive() and not self.error
        if not ready.wait(timeout):self._fail('Configuration capture did not finish before its drain deadline.');return False
        return not self.error

    def begin_close(self):
        """Fence new commits, then poll one ordered stop marker without blocking Qt."""
        with COMMIT_LOCK:
            if self.closed:return True
            if not self._stopping:
                self.stop()
                unsubscribe(self._subscription)
                self._stopping=True
            if not self._stop_queued:
                try:self._queue.put_nowait(None)
                except queue.Full:return False  # Retry on a later event turn.
                self._stop_queued=True
        return not self._worker.is_alive()

    def close(self):
        if self.closed:return
        # The FIFO marker itself drains earlier commits. A flush barrier here
        # could be queued behind an earlier stop, with nobody left to signal it.
        self.begin_close()
        if not self._stop_queued:
            with COMMIT_LOCK:
                if not self._stop_queued:
                    try:self._queue.put(None,timeout=1)
                    except queue.Full:raise RuntimeError('Configuration worker has not drained; keep its memory store open.')
                    self._stop_queued=True
        self._worker.join(timeout=15)
        if self._worker.is_alive():raise RuntimeError('Configuration worker is still draining; keep its memory store open.')
        self.closed=True
