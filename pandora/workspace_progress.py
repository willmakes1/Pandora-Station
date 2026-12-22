"""Current-turn workspace evidence; no task generation or correctness claims."""
from copy import deepcopy
import hashlib
import json
import re
from pathlib import PurePosixPath
from .mini_task_contract import RUN_OPERATIONS, COMBINED_RUN_OPERATIONS
from .project_preflight import project_result_for_prompt, startup_observation


class WorkspaceReassessment(RuntimeError):
    """Internal routing continuation; no tool or user-visible reply occurred."""


def _command_text(request):
    """Ignore one short, punctuated salutation for classification only."""
    text = request.strip().lower()
    greeting = re.match(r'^(?:hey|hi|hello)(?:[ \t]+@?[\w-]{1,40}){0,2}[,!:.\u2014]+\s+', text)
    if greeting and not re.search(r'\b(?:no|never|not|stop|wait|pause|hold|cancel|don|without)\b', greeting[0]):
        text = text[greeting.end():]
    return text


def requested_build_kind(request):
    """Conservative explicit build-and-check scope, never a general intent parser.

    Ambiguous followups retain ordinary routing. This guard must not turn an
    explanation, plan review, or hypothetical example into permission to build.
    """
    if not isinstance(request, str):
        return None
    text = _command_text(request)
    text = re.sub(r"^(?:(?:okay|ok|please)[,!. ]+|let[’']?s\s+|(?:can|could|would|will) you\s+|i(?:[’']d| would) like you to\s+|i want you to\s+)+", '', text)
    # A project title/path can precede the actual build instruction. Require a
    # direct command after that heading. "Start a project" alone is insufficient.
    heading = re.match(r'start\s+(?:(?:a|the)\s+)?(?:fresh|new)\s+(?:[\w+-]+[ \t]+){0,3}'
                       r'project\b[^\r\n]*?(?:[.:]\s+|\r?\n\s*)', text)
    command = text[heading.end():] if heading else text
    if not re.match(r'(?:build|create|make|design|generate|choose|pick|implement|modify|repair|fix|improve|update)\b', command):
        return None
    if re.search(r'\b(?:only|just)\s+(?:a\s+)?(?:plan|outline|explain|describe|review|discuss)|\b(?:do not|don[’\']t|without)\s+(?:build|creat\w*|execut\w*|chang\w*|edit\w*)|\b(?:wait|pause)\b.{0,50}\b(?:approval|confirmation)\b', text):
        return None
    if re.match(r'(?:create|make|generate|design)\s+(?:me\s+)?(?:an?\s+)?(?:plan|outline|explanation|description|list of ideas)\b', command):
        return None
    geometry = re.search(r'\b(?:blender|bpy|cad|cadquery|3d|printable)\b|\.(?:blend|step|stp|stl|glb)\b', text)
    software = re.search(r'\b(?:game|software|application|app|program|website|webpage|python|godot|gdscript|pygame|javascript|typescript|nodejs|cmake)\b|\bc\+\+(?!\w)', text)
    software_product = re.search(r'\b(?:game|software|application|app|program|website|webpage|godot|gdscript|pygame)\b', text)
    explicit_geometry = re.search(r'\b(?:cad|cadquery|printable)\b|\.(?:step|stp|stl)\b', text)
    building = re.search(r'\b(?:build|create|make|model|design|generate|implement|modify|repair|fix|improve|update)\b', text)
    check_verb = r'\b(?:run|running|execute|executing|(?:play)?test(?:ing)?|verify(?:ing)?|validat(?:e|ing)|inspect(?:ing)?|check(?:ing)?)\b'
    if re.search(r'\b(?:not|don[’\']t|never|without|skip)\s+' + check_verb, text):
        return None
    checking = re.search(check_verb, text)
    if not building or not checking:
        return None
    if geometry and (explicit_geometry or not software_product):
        return 'geometry'
    return 'software' if software else None


def requested_artifact_build(request):
    return requested_build_kind(request) is not None


def explicit_build_resume(request):
    """Continuation is current intent; quoted prior work never overrides a stop/status request."""
    if not isinstance(request,str): return False
    lead = _command_text(re.split(r'\boriginal request\s*:',request,maxsplit=1,flags=re.I)[0])
    lead = re.sub(r'^(?:please\s+|(?:can|could|would|will) you\s+)+','',lead)
    if not re.match(r'(?:resume|continue|pick up|carry on|keep going)\b',lead): return False
    return not re.search(r'\b(?:stop|pause|wait|explain\w*|discuss\w*|summari[sz]\w*|status|describe\w*|review|read.only)\b'
                         r'|\b(?:do not|don[’\']t|without)\s+(?:run\w*|execut\w*|build\w*|chang\w*|edit\w*|continu\w*)'
                         r'|\b(?:only|just)\s+(?:a\s+)?(?:plan|outline|report)',lead)


def resumed_build_request(request):
    if not explicit_build_resume(request): return None
    parts = re.split(r'\boriginal request\s*:',request,maxsplit=1,flags=re.I)
    original = parts[1].strip() if len(parts)==2 else None
    return original if requested_artifact_build(original) else None


def _digest(value):
    return isinstance(value, str) and re.fullmatch(r'[0-9a-f]{64}', value) is not None


def workspace_source_version(observed):
    manifest = observed.get('after_manifest') if isinstance(observed, dict) else None
    if isinstance(manifest, dict) and all(isinstance(path, str) and _digest(digest) for path, digest in manifest.items()):
        return hashlib.sha256(json.dumps(manifest, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    value = observed.get('workspace_source_version') if isinstance(observed, dict) else None
    return value if _digest(value) else None


def coding_project_observation(receipt, result):
    """Project RPC evidence only; authored log text never becomes a test verdict."""
    from .project_contract import validate_project, relative_path, identifier, PROFILES
    if not isinstance(receipt, dict) or receipt.get('type') != 'completed_tool_observation' or receipt.get('ok') is not True:
        return None
    call, outcome = receipt.get('call') or {}, receipt.get('outcome') or {}
    if (call.get('action') != 'mini_task' or (call.get('parameters') or {}).get('operation') != 'project'
            or outcome.get('scope') != 'isolated_vm_project' or outcome.get('operation') != 'project'
            or outcome.get('correctness_verified') is not False):
        return None
    observed = result.get('result', result) if isinstance(result, dict) else {}
    if (not isinstance(observed, dict) or observed.get('operation') != 'project'
            or observed.get('ok') is not True or observed.get('execution_scope') != 'isolated_vm_project'
            or observed.get('correctness_verified') is not False):
        return None
    try:
        payload = validate_project(json.loads(call['parameters']['payload']))
        session = identifier(observed.get('session_id'))
        data = observed.get('result')
        if not isinstance(data, dict) or data.get('ok') is not True:
            return None
        project, run = data.get('project'), data.get('run')
        mode = payload['mode']
        if mode == 'capabilities' or not isinstance(project, dict) and not isinstance(run, dict):
            return None
        if mode in {'launch', 'status', 'logs', 'stop', 'observe', 'interact', 'test', 'replay'} and not isinstance(run, dict):
            return None
        if mode in ('test', 'replay'):
            from .project_test_evidence import valid_test_result
            if not valid_test_result(payload, data) or data['test']['id'] != observed.get('request_id'):
                return None
        paths = [relative_path(item['project_path'], root=True) for item in (project, run) if isinstance(item, dict)]
        if not paths or len(set(paths)) != 1 or payload.get('project_path', paths[0]) != paths[0]:
            return None
        row = {'project_path': paths[0], 'session_id': session, 'mode': mode}
        if isinstance(project, dict):
            if not _digest(project.get('revision')):
                return None
            row['source_revision'] = project['revision']
        if isinstance(run, dict):
            run_id = identifier(run.get('run_id'))
            if (not _digest(run.get('revision')) or run.get('runtime') not in PROFILES
                    or run.get('state') not in {'starting', 'running', 'exited', 'failed', 'lost', 'timeout', 'stopped'}
                    or payload.get('run_id', run_id) != run_id
                    # The guest's public run omits its private session. The
                    # host binds that identity on the outer RPC receipt.
                    or run.get('session_id', session) != session
                    or mode == 'launch' and (run['revision'] != payload['expected_revision']
                        or run['revision'] != row.get('source_revision') or run['runtime'] != payload['runtime'])):
                return None
            row['run'] = {key: run[key] for key in ('run_id', 'revision', 'runtime', 'state')}
            if facts := startup_observation(run):
                row['run']['startup_observation'] = facts
            if 'build_id' in run:
                if not _digest(run['build_id']):
                    return None
                row['run']['build_id'] = run['build_id']
            if isinstance(run.get('preview'), dict) and run['preview'].get('kind') == 'native':
                row['run']['native'] = True
                if run.get('input_owner') in ('user', 'agent'):
                    row['run']['input_owner'] = run['input_owner']
                if isinstance(run.get('display'), dict):
                    row['run']['window_ready'] = run['display'].get('ready') is True
            if mode in {'observe', 'interact', 'test', 'replay'}:
                frame = data.get('frame')
                if (not row['run'].get('native') or not row['run'].get('build_id')
                        or data.get('uncertain') or data.get('error')
                        or mode == 'interact' and (type(data.get('executed')) is not int
                                                  or data['executed'] != len(payload['actions']))
                        or not isinstance(frame, dict) or not _digest(frame.get('sha256'))
                        or any(type(frame.get(k)) is not int or frame[k] <= 0 for k in ('width', 'height'))):
                    return None
                row['run']['frame'] = {'path': relative_path(frame['path']),
                    **{key: frame[key] for key in ('sha256', 'width', 'height')}}
                activity = result.get('activity_id')
                if isinstance(activity, str) and re.fullmatch('[a-f0-9]{32}', activity):
                    row['run']['frame']['activity_id'] = activity
                if type(data.get('executed')) is int:
                    row['run']['frame']['executed'] = data['executed']
                if mode in {'test', 'replay'} and data['test'].get('inputs'):
                    row['run']['frame']['inputs'] = data['test']['inputs']
            if type(run.get('exit_code')) is int:
                row['run']['exit_code'] = run['exit_code']
            if isinstance(run.get('error'), str):
                row['run']['diagnostic'] = run['error'][:500]
            # A launch receipt, including an immediately exited process, is
            # not an independently observed output/behavior check.
            row['run']['status_observed'] = mode in {'status', 'logs', 'observe', 'interact', 'test', 'replay'}
            logs = data.get('logs')
            if mode == 'logs' and isinstance(logs, dict) and isinstance(logs.get('content'), str):
                row['run']['logs_observed'] = True
                row['run']['log_page'] = {key: logs[key] for key in ('offset', 'next_offset', 'truncated') if key in logs}
                # Preserve the guest's explicit continuation. A full page
                # alone does not mean more output is available.
                start, end = logs.get('offset'), logs.get('next_offset')
                if (logs.get('has_more') is True and logs['content']
                        and type(start) is int and type(end) is int
                        and (start == payload['offset'] or logs.get('truncated') is True and start > payload['offset'])
                        and 0 < end - start <= payload['limit']):
                    row['run']['log_page']['has_more'] = True
                row['run']['log_page']['sha256'] = hashlib.sha256(logs['content'].encode('utf8')).hexdigest()
        file = data.get('file')
        if isinstance(file, dict) and _digest(file.get('sha256')):
            row['file'] = {'path': relative_path(file.get('path')), 'sha256': file['sha256']}
            if payload.get('path', row['file']['path']) != row['file']['path']:
                return None
            if mode == 'inspect':
                if not isinstance(file.get('content'), str) or file.get('offset') != payload['offset']:
                    return None
                row['source_inspected'] = True
        return row
    except (ValueError, TypeError, KeyError):
        return None


def merge_coding_project(previous, observed):
    """Retain saved source identity separately from an isolated run snapshot."""
    row = deepcopy(previous or {})
    if row and row.get('session_id') != observed['session_id']:
        row = {}
    row.update(project_path=observed['project_path'], session_id=observed['session_id'],
               goal_completion_verified=False)
    if 'source_revision' in observed:
        row['source_revision'] = observed['source_revision']
        row.pop('historical_observation', None)
    if observed['mode'] in {'save', 'apply', 'launch'}:
        row['accepted_work'] = True
    if observed.get('file'):
        row['file'] = deepcopy(observed['file'])
    run, prior = observed.get('run'), row.get('run') or {}
    if run and (not prior or run['run_id'] == prior.get('run_id') or observed['mode'] == 'launch'
                or run['revision'] == row.get('source_revision') and prior.get('revision') != row.get('source_revision')):
        same = all(run.get(k) == prior.get(k) for k in ('run_id', 'revision', 'runtime', 'build_id'))
        saved_checks = {key: prior[key] for key in ('logs_observed', 'log_page', 'observed_before_stop', 'frame',
                                                     'startup_observation')
                        if same and not prior.get('historical_observation') and key in prior and key not in run}
        row['run'] = dict(run, **saved_checks)
        if run.get('logs_observed'):
            row['run'].update(logs_observed=True, log_page=deepcopy(run['log_page']))
        if same and prior.get('status_observed') and observed['mode'] == 'stop':
            row['run']['status_observed'] = True
            if prior.get('logs_observed') and (prior.get('state') == 'running'
                    or prior.get('state') == 'exited' and prior.get('exit_code') == 0):
                row['run']['observed_before_stop'] = True
        row['run'].pop('historical_observation', None)
    if row.get('run') and row.get('source_revision') and row['run']['revision'] != row['source_revision']:
        row['run'].pop('startup_observation', None)
    return row


def coding_project_missing(row):
    """Minimum process evidence; never asserts visual/functional correctness."""
    if row.get('historical_observation'):
        return 'reinspect_current_project_source'
    revision, run = row.get('source_revision'), row.get('run') or {}
    if not revision:
        return 'inspect_current_project_source'
    if not run or run.get('revision') != revision:
        return 'run_current_saved_project_revision'
    if run.get('historical_observation'):
        return 'recheck_saved_run_status_and_output'
    if run.get('state') in {'failed', 'lost', 'timeout'} or type(run.get('exit_code')) is int and run['exit_code'] != 0 and run.get('state') != 'stopped':
        return 'resolve_project_run_failure'
    if run.get('runtime') == 'editor':
        return 'run_project_outside_editor'
    if not run.get('status_observed') or run.get('state') == 'starting':
        return 'inspect_project_run_status'
    if run.get('state') == 'stopped' and not run.get('observed_before_stop'):
        return 'verify_stopped_project_behavior'
    if run.get('state') == 'exited' and run.get('exit_code') != 0:
        return 'inspect_project_exit_status'
    if not run.get('logs_observed'):
        return 'inspect_project_run_output'
    if run.get('native') and run.get('build_id') and not run.get('frame'):
        if run.get('state') in {'exited', 'stopped'}:
            return 'relaunch_and_observe_native_frame'
        return 'observe_native_project_frame'
    return None


class BuildFollowThrough:
    """Necessary delivery evidence, explicitly never a proof of correctness."""
    def __init__(self, request, workspace, *, suggestion=False, current_request=None):
        self.request = request
        self.enabled = requested_artifact_build(request) or resumed_build_request(request) is not None
        self.kind = requested_build_kind(request) or requested_build_kind(resumed_build_request(request))
        self.coding_projects = {}
        self.current_request = current_request if isinstance(current_request, str) else request
        self.adopted = not suggestion
        self.workspace = workspace
        self.data_version = None
        self.produced_versions = set()
        self.successful_runs = {}
        self.inspected_artifacts = {}
        self.drafts_saved = 0
        self.last_error = ''
        self.reassessed_states = set()
        self.reassessment_pending = False
        self.source_version = None
        self.executed_source_version = None
        self.tool_kind_mismatches = 0
        self.last_tool_kind_mismatch = None
        self.historical_checkpoint_id = None

    def resume_pending(self, checkpoint):
        """Restore unmet obligations only. Old successes never become current evidence."""
        if not self.enabled: return
        if self.workspace.resume_pending(checkpoint):
            self.adopted = True
            self.historical_checkpoint_id = checkpoint['activity_id']
        from .task_handoff import validate_task_handoff
        saved = validate_task_handoff(checkpoint['payload'])
        for project in saved['evidence'].get('coding_projects', []):
            # Paths/hashes were validated before persistence; the checkpoint
            # is still historical, never a current source or successful run.
            if not isinstance(project, dict) or not project.get('accepted_work'):
                continue
            row = project_result_for_prompt(deepcopy(project))
            row['historical_observation'] = True
            if row.get('run'):
                row['run']['historical_observation'] = True
            self.coding_projects[row['project_path']] = row
            self.adopted = True
            self.historical_checkpoint_id = checkpoint['activity_id']

    def observe(self, receipt, result=None):
        if not self.enabled or not isinstance(receipt, dict):
            return
        call = receipt.get('call') or {}
        outcome = receipt.get('outcome') or {}
        if receipt.get('ok') is True and outcome.get('status') == 'draft_saved':
            self.drafts_saved += 1
        if call.get('action') == 'run_skill':
            effects = receipt.get('workflow_effects')
            if (receipt.get('type') == 'completed_tool_observation' and receipt.get('ok') is True
                    and isinstance(effects, dict) and effects.get('source') == 'pandora.workflow_preflight'
                    and effects.get('status') == 'tool_kind_mismatch'
                    and effects.get('primitives_executed') == 0 and effects.get('workspace_changed') is False):
                self.tool_kind_mismatches += 1
                self.last_tool_kind_mismatch = deepcopy(effects)
            self.drafts_saved += len(receipt.get('saved_workflow_drafts') or [])
            for step in (receipt.get('workspace_steps') or [])[:4]:
                if isinstance(step, dict) and step.get('source') == 'pandora.skill_workspace':
                    self.observe(step, step.get('artifact_observation'))
            return
        params = call.get('parameters') or {}
        operation, path = params.get('operation'), params.get('path')
        project = coding_project_observation(receipt, result) if operation == 'project' else None
        if project is not None:
            path = project['project_path']
            self.coding_projects[path] = merge_coding_project(self.coding_projects.get(path), project)
            if self.coding_projects[path].get('accepted_work'):
                self.adopted = True
            return
        if (receipt.get('type') == 'completed_tool_observation' and call.get('action') == 'mini_task'
                and (operation in RUN_OPERATIONS or operation in {'blender_edit', 'blender_preview', 'write', 'edit', 'replace_lines', 'append', 'delete'})):
            # Choosing a real build/edit operation adopts work even if the
            # host denies permission. Reads alone do not accept a suggestion.
            self.adopted = True
        if (receipt.get('type') != 'completed_tool_observation' or call.get('action') != 'mini_task'
                or outcome.get('scope') != 'mini_vm_workspace' or outcome.get('correctness_verified') is not False):
            return
        if outcome.get('operation') != operation:
            return
        observed = result.get('result', result) if isinstance(result, dict) else {}
        if not isinstance(observed, dict):
            observed = {}
        version = workspace_source_version(observed)
        if version:
            self.source_version = version
        before, after = observed.get('data_before'), observed.get('data_after')
        if _digest(after) and after != self.data_version:
            self.data_version = after
            self.inspected_artifacts.clear()
        completed = receipt.get('ok') is True and outcome.get('status') == 'execution_completed'
        if not completed:
            self.last_error = str(outcome.get('diagnostic') or observed.get('error') or '')[-500:]
        if operation in RUN_OPERATIONS and isinstance(path, str) and outcome.get('status') != 'source_edit_rejected':
            if _digest(before) and _digest(after) and before != after:
                # A failed producer can leave partial files. They stay pending
                # until that failed script successfully reruns, even when the
                # repaired run reproduces the same bytes before checking them.
                self.produced_versions = {after}
            if completed and type(outcome.get('exit_code')) is int and outcome['exit_code'] == 0:
                self.successful_runs[path] = {'path': path, 'operation': operation, 'exit_code': 0, 'data_version': after}
                input_version = workspace_source_version({'after_manifest': observed.get('execution_input_manifest')})
                if input_version is None and _digest(observed.get('executed_workspace_source_version')):
                    input_version = observed['executed_workspace_source_version']
                self.executed_source_version = input_version or self.source_version
            else:
                self.successful_runs.pop(path, None)
            readback = observed.get('artifact_readback')
            if (operation in COMBINED_RUN_OPERATIONS and completed and outcome.get('exit_code') == 0
                    and isinstance(readback, dict) and readback.get('source') == 'pandora.workspace_execution'
                    and readback.get('status') in {'observed', 'partial'}
                    and readback.get('correctness_verified') is False
                    and readback.get('unchanged_during_readback') is True
                    and _digest(after) and readback.get('data_version') == after):
                rows = observed.get('artifact_observations')
                for row in rows[:8] if isinstance(rows, list) else ():
                    if (not isinstance(row, dict) or row.get('ok') is not True
                            or row.get('operation') != 'inspect_artifact' or row.get('area') != '/data'
                            or row.get('artifact_origin') != 'persisted_data_readback'
                            or row.get('correctness_verified') is not False
                            or row.get('data_before') != after or row.get('data_after') != after
                            or not isinstance(row.get('path'), str) or not _digest(row.get('sha256'))
                            or type(row.get('bytes')) is not int or row['bytes'] <= 0):
                        continue
                    if PurePosixPath(row['path']).suffix.lower() in {'.blend', '.step', '.stp', '.stl', '.glb', '.obj', '.3mf'}:
                        self.inspected_artifacts[row['path']] = {'path': row['path'], 'sha256': row['sha256'],
                            'bytes': row['bytes'], 'data_version': after}
        elif (operation == 'inspect_artifact' and completed and isinstance(path, str)
              and observed.get('path') == path and observed.get('operation') == operation
              and observed.get('artifact_origin') == 'persisted_data_readback'
              and observed.get('area') == '/data' and observed.get('ok') is True
              and _digest(observed.get('sha256')) and type(observed.get('bytes')) is int
              and observed['bytes'] > 0 and _digest(after) and before == after):
            # Reading a source file, a prose plan, or a directory listing cannot
            # establish even this minimum saved-geometry evidence.
            if PurePosixPath(path).suffix.lower() in {'.blend', '.step', '.stp', '.stl', '.glb', '.obj', '.3mf'}:
                self.inspected_artifacts[path] = {'path': path, 'sha256': observed['sha256'],
                    'bytes': observed['bytes'], 'data_version': after}

    def missing(self):
        if not self.enabled or not self.adopted:
            return []
        if self.kind == 'software':
            projects = [row for row in self.coding_projects.values() if row.get('accepted_work')]
            missing = [f"{coding_project_missing(row)}: /work/{row['project_path']}" for row in projects if coding_project_missing(row)]
            if not projects and not self.successful_runs:
                missing.append('successful execution of saved software or a checked project run')
            if self.workspace.unresolved_report():
                missing.append('a successful repair of the recorded execution failure')
            if any(row.get('changed_since_run') for row in self.workspace.files.values()):
                missing.append('rerun of code changed after its last execution')
            return missing
        missing = []
        if not self.successful_runs:
            missing.append('successful execution of saved build/check code')
        if self.workspace.unresolved_report():
            missing.append('a successful repair of the recorded execution failure')
        if any(row.get('changed_since_run') for row in self.workspace.files.values()):
            missing.append('rerun of code changed after its last execution')
        elif self.executed_source_version and self.source_version != self.executed_source_version:
            missing.append('execution/check after the latest workspace source changes')
        if self.data_version not in self.produced_versions:
            missing.append('saved output produced by a successful execution in this turn')
        if not self.inspected_artifacts:
            missing.append('actual saved geometry-file readback after the latest output changes')
        return missing

    def snapshot(self):
        def compact(rows):
            values = deepcopy(rows[-4:])
            for row in values:
                if len(row.get('path', '')) > 200:
                    row['path'] = row['path'][:200]
                    row['path_truncated'] = True
            return values
        return {'source': 'pandora.host_build_followthrough', 'adopted': self.adopted, 'goal_completion_verified': False,
                'current_request': self.current_request[:1800],
                **({'historical_checkpoint_id':self.historical_checkpoint_id,
                    'historical_outputs_revalidated':False} if self.historical_checkpoint_id else {}),
                'physical_print_verified': False, 'missing_necessary_evidence': self.missing(),
                'successful_runs': compact(list(self.successful_runs.values())),
                'inspected_geometry_files': compact(list(self.inspected_artifacts.values())),
                **({'coding_projects': deepcopy(list(self.coding_projects.values())[-8:])} if self.coding_projects else {}),
                'deliverable_kind': self.kind,
                'pending_work': self.pending_work(),
                'drafts_saved': self.drafts_saved,
                **({'tool_kind_mismatch_count': self.tool_kind_mismatches,
                    'last_tool_kind_mismatch': self.last_tool_kind_mismatch} if self.last_tool_kind_mismatch else {}),
                'scope': 'Minimum execution/readback evidence only; not behavior, visual quality, full goal acceptance or printability.'}

    def pending_work(self):
        """Describe unmet evidence without choosing a tool or authorizing work."""
        pending = []
        for row in self.coding_projects.values():
            if row.get('accepted_work') and coding_project_missing(row):
                pending.append({'project_path': row['project_path'], 'source_revision': row.get('source_revision'),
                    'needed_evidence': coding_project_missing(row), 'run_id': (row.get('run') or {}).get('run_id')})
        for row in self.workspace.files.values():
            path, run = row.get('path'), row.get('last_run') or {}
            if not isinstance(path, str) or len(path) > 400:
                continue
            if row.get('changed_since_run'):
                need = 'execute_changed_source'
            elif row.get('pending_runtime_recovery'):
                need = 'match_saved_source_runtime'
            elif run.get('status') == 'execution_failed' and run.get('execution_started') is False:
                need = 'resolve_rejected_request_and_execute_saved_source'
            elif run.get('status') == 'execution_failed':
                need = 'repair_source_and_rerun'
            elif row.get('saved') and not run:
                need = 'execute_saved_source'
            else:
                continue
            pending.append({'path': path, 'needed_evidence': need,
                            'scope': 'Current request only; no new execution permission.'})
        if self.kind != 'software' and self.successful_runs and self.data_version not in self.produced_versions:
            pending.append({'needed_evidence': 'saved_outputs_from_successful_build'})
        if self.kind != 'software' and self.produced_versions and not self.inspected_artifacts:
            pending.append({'needed_evidence': 'readback_current_saved_geometry'})
        if not self.missing():
            pending.append({'needed_evidence': 'review_original_acceptance_criteria',
                            'note': 'Process state, logs and file readback do not prove requested behavior or visual quality.'})
        return pending[:12]

    def note(self):
        if not self.enabled:
            return ''
        if not self.adopted:
            return ('\nThe conversation proposes a build-and-verify task. You may adopt, defer or decline it '
                    'against your current goals. Reading or planning does not commit you to executing it. '
                    'No build has been executed this turn: never describe this suggestion as completed. '
                    'If you choose to build, preserve its requirements and verify actual saved outputs.')
        return ('\nHost-observed build progress for the active explicit build-and-verify request: '
                + json.dumps(self.snapshot(), ensure_ascii=False, separators=(',', ':'))
                + '\nA prose plan is planning only and does not require new confirmation to carry out the already requested '
                  'work within enabled tools. Choose your next useful operation from actual evidence. Preserve original '
                  'requirements, correct failures and inspect saved deliverables before closing. Choose the product and '
                  'method yourself; no sequence is prescribed. Ask for genuinely missing input or report an actual '
                  'blocker if necessary. Necessary evidence does not by itself establish the whole goal is met.'
                + ('\nCompletion reassessment: the previous reply choice had no sufficient delivery evidence. '
                   'Choose the next unfinished action you can perform, or acknowledge the actual blocker; '
                   'do not stop merely because you saved a plan.' if self.reassessment_pending else ''))

    def reconsider_reply(self):
        """One reconsideration per meaningful execution/artifact state, not per draft/read."""
        if not self.missing():
            return False
        state = {'missing': self.missing(), 'files': self.workspace.snapshot(),
                 'runs': self.successful_runs, 'artifacts': self.inspected_artifacts,
                 'coding_projects': self.coding_projects,
                 'data_version': self.data_version, 'source_version': self.source_version}
        # Ignore last read operation: rereading an unchanged script isn't progress.
        if state['files']:
            for item in state['files']['files']:
                item.pop('last_operation', None)
        key = hashlib.sha256(json.dumps(state, sort_keys=True, default=str).encode()).hexdigest()
        if key in self.reassessed_states:
            return False
        self.reassessed_states.add(key)
        self.reassessment_pending = True
        return True

    def incomplete_report(self):
        report = 'The requested build is not complete. Missing observed evidence: ' + '; '.join(self.missing()) + '.'
        if self.drafts_saved:
            report += ' The saved prose is a plan, not an executed design.'
        failure = self.workspace.unresolved_report() or self.last_error
        if failure:
            report += ' ' + failure
        return report


def prompt_workspace_evidence(call, result):
    """Keep source and diagnostics visible instead of repeating whole manifests.

    The original activity result remains intact. This projection is only for
    model context, and a changed-file list is never a claim about its quality.
    """
    if call.get('action') != 'mini_task' or not isinstance(result, dict):
        return result
    observed = result.get('result', result)
    if not isinstance(observed, dict):
        return result
    value = dict(observed)
    if (call.get('parameters') or {}).get('operation') == 'project':
        if value.get('operation') == 'project' and isinstance(value.get('result'), dict):
            value['result'] = project_result_for_prompt(value['result'])
        else:
            value = project_result_for_prompt(value)
    if str(value.get('operation', '')).startswith('improvement_'):
        # Full frozen contracts and mutation receipts stay in the saved Activity.
        # Avoid burying the actionable trial calls beneath repeated manifests.
        if isinstance(value.get('experiment'), dict):
            experiment = dict(value['experiment'])
            contract = experiment.get('contract')
            if isinstance(contract, dict):
                contract = dict(contract)
                for name in ('baseline', 'candidate'):
                    item = contract.get(name)
                    if isinstance(item, dict):
                        contract[name] = {k: item[k] for k in ('path', 'sha256') if k in item}
                contract['tests'] = [{k: item[k] for k in ('path', 'kind', 'sha256') if k in item}
                                     for item in contract.get('tests', [])]
                contract.pop('goal', None)
                experiment['contract'] = contract
            if isinstance(experiment.get('evaluation'), dict):
                experiment['evaluation'] = {k: v for k, v in experiment['evaluation'].items()
                                            if k not in {'runs', 'geometry_evidence'}}
            if isinstance(experiment.get('decisions'), list):
                experiment['decisions'] = experiment['decisions'][-2:]
            value['experiment'] = experiment
        value['workspace_effects'] = [
            {k: effect[k] for k in ('operation', 'ok', 'path', 'request_id', 'source_edit') if k in effect}
            for effect in value.get('workspace_effects', [])]
        value['full_experiment_evidence_in_saved_activity'] = True
    board = value.get('result')
    if (value.get('operation') in {'design_list', 'design_create', 'design_update'} and isinstance(board, dict)
            and isinstance(board.get('requests'), dict) and isinstance(board.get('images'), list)):
        # The request log grows with every generation and used to fill the visible part of a
        # truncated design_list, hiding parts, meshes and quality. Put the current state first.
        first = ('id', 'title', 'goal', 'status', 'components', 'meshes', 'quality', 'target_image_id')
        ordered = {key: board[key] for key in first if key in board}
        ordered.update((key, item) for key, item in board.items() if key not in ordered and key != 'requests')
        log = list(board['requests'].items())
        ordered['requests'] = dict(log[-8:])
        if len(log) > 8:
            ordered['requests_omitted'] = len(log) - 8
        value['result'] = ordered
    before = value.pop('before_manifest', None)
    after = value.pop('after_manifest', None)
    execution_inputs = value.pop('execution_input_manifest', None)
    if isinstance(execution_inputs, dict):
        value['execution_input_manifests_omitted'] = True
        path = (call.get('parameters') or {}).get('path')
        if path in execution_inputs:
            value['executed_source_sha256'] = execution_inputs[path]
    verified = value.pop('verified_inputs', None)
    if isinstance(verified, dict):
        # The same whole-workspace hash list once more. It grows with every saved file and alone
        # pushed each run past the shown size, hiding the run's own output; the Activity keeps it.
        value['verified_input_manifest_omitted'] = True
        path = (call.get('parameters') or {}).get('path')
        if path in verified and 'executed_source_sha256' not in value:
            value['executed_source_sha256'] = verified[path]
    if isinstance(before, dict) or isinstance(after, dict):
        value['full_manifests_omitted'] = True
        path = (call.get('parameters') or {}).get('path')
        if isinstance(after, dict) and path in after:
            value['saved_file_sha256'] = after[path]
        if isinstance(before, dict) and isinstance(after, dict):
            changed = sorted(path for path in before.keys() | after.keys()
                             if before.get(path) != after.get(path))
            value['changed_workspace_paths'] = changed[:12]
            value['changed_workspace_paths_truncated'] = len(changed) > 12
    if 'stdout' in value or 'stderr' in value:
        # A run's own output first, so a long result is still shown from its output.
        value = {**{key: value[key] for key in ('exit_code', 'stdout', 'stderr') if key in value}, **value}
    projected = dict(result, result=value) if 'result' in result else value
    from .activity_context import selective_workspace_context
    return selective_workspace_context(call, projected, result)


def _pending_file(row):
    return (row.get('last_run') or {}).get('status') == 'execution_failed' or row.get('changed_since_run')


class WorkspaceProgress:
    """Preserve a failed run across subsequent reads and attempted repairs.

    A successful rerun settles that execution failure only. It does not verify
    the requested behavior, the tests' coverage, or any generated artifact.
    """
    def __init__(self):
        self.files = {}
        self._omitted = 0

    def resume_pending(self, checkpoint):
        """A validated host checkpoint contributes failures, never successful runs."""
        from .task_handoff import validate_task_handoff
        payload = validate_task_handoff(checkpoint['payload'])
        snapshot = payload['evidence'].get('workspace_progress') or {}
        if snapshot.get('source') != 'pandora.host_workspace_progress': return False
        restored = False
        for row in snapshot.get('files',[])[:8]:
            if not isinstance(row,dict): continue
            path, run = row.get('path'), row.get('last_run') or {}
            if (not isinstance(path,str) or len(path)>400 or not path or PurePosixPath(path).is_absolute()
                    or '..' in PurePosixPath(path).parts): continue
            pending = (run.get('status') == 'execution_failed' or row.get('changed_since_run') is True
                       or row.get('saved') is True and not run)
            if not pending: continue
            item = {key:deepcopy(row[key]) for key in ('path','saved','changed_since_run','last_run','repeated_failure') if key in row}
            item.update(historical_observation=True,handoff_activity_id=checkpoint['activity_id'])
            # Historical runtime suggestions are not current capability evidence.
            self.files.setdefault(path,item)
            restored = True
        return restored

    def observe(self, receipt):
        call = receipt.get('call') or {}
        if (call.get('action') == 'run_skill' and receipt.get('ok') is True
                and receipt.get('type') == 'completed_tool_observation'):
            for step in (receipt.get('workspace_steps') or [])[:4]:
                if isinstance(step, dict) and step.get('source') == 'pandora.skill_workspace':
                    self.observe(step)
            return
        params = call.get('parameters') or {}
        outcome = receipt.get('outcome') or {}
        operation, path = params.get('operation'), params.get('path')
        if receipt.get('type') == 'completed_tool_observation' and call.get('action') == 'mini_task':
            # A rejected request cannot establish that the old capability is
            # still available. Any launched script can change helper sources;
            # invalidate conservatively even when no manifest was projected.
            if receipt.get('failure_kind') != 'duplicate_rejected' and (receipt.get('ok') is not True or
                    outcome.get('status') == 'execution_completed' and operation in {'write', 'edit', 'replace_lines', 'append', 'delete'} or
                    operation in RUN_OPERATIONS):
                for existing in self.files.values():
                    existing.pop('pending_runtime_recovery', None)
        if (receipt.get('type') != 'completed_tool_observation'
                or receipt.get('ok') is not True or call.get('action') != 'mini_task'
                or not isinstance(path, str) or not path
                or operation not in ({'read', 'read_lines', 'write', 'edit', 'replace_lines', 'append', 'delete'} | RUN_OPERATIONS)
                or outcome.get('scope') != 'mini_vm_workspace'
                or outcome.get('correctness_verified') is not False
                or outcome.get('operation') != operation
                or outcome.get('status') not in {'execution_completed', 'execution_failed'}):
            return
        if operation in {'read', 'read_lines'} and outcome['status'] != 'execution_completed':
            # A missing/unreadable path is a failed observation, not evidence
            # that a source file exists. Keep prior run history intact; the
            # ordinary tool receipt retains the read failure and recovery path.
            return
        item = self.files.setdefault(path, {'path': path})
        item['last_operation'] = operation
        completed = outcome['status'] == 'execution_completed'
        if operation in RUN_OPERATIONS:
            # A malformed success cannot erase an earlier failing execution.
            if completed and (type(outcome.get('exit_code')) is not int or outcome['exit_code'] != 0):
                return
            item.pop('historical_observation',None)
            prior_run = item.get('last_run') or {}
            item['last_run'] = {'operation': operation, 'status': outcome['status'],
                                'exit_code': outcome.get('exit_code')}
            if (outcome.get('source_execution') or {}).get('source_saved') is True:
                item['saved'] = True
            if not completed:
                item['last_run']['diagnostic'] = str(outcome.get('diagnostic') or '')[-850:]
                diagnostic = item['last_run']['diagnostic']
                lines = [line.strip() for line in diagnostic.splitlines() if line.strip()]
                signature = (lines[-1] if lines else 'exit_code=' + str(outcome.get('exit_code')))[-500:]
                prior_lines = [line.strip() for line in str(prior_run.get('diagnostic') or '').splitlines() if line.strip()]
                prior_signature = (prior_lines[-1] if prior_lines else 'exit_code=' + str(prior_run.get('exit_code')))[-500:]
                attempts = prior_run.get('same_error_attempts', 1) + 1 if (
                    prior_run.get('status') == 'execution_failed' and prior_signature == signature) else 1
                if attempts >= 2:
                    item['last_run']['same_error_attempts'] = attempts
                    item['repeated_failure'] = dict(signature=signature, attempts=attempts, strategy_change_needed=True,
                        recommendation='The same failure survived source changes. Inspect installed API documentation '
                            'or run a minimal diagnostic to test the failing assumption before another repair. '
                            'Use actual source paths and receipts; a changed file is not evidence that the error improved.')
                else:
                    item.pop('repeated_failure', None)
                item['last_run']['source_missing'] = isinstance(outcome.get('missing_source'), dict)
                if outcome.get('execution_started') is False:
                    item['last_run']['execution_started'] = False
                    item['last_run']['preflight_status'] = (outcome.get('runtime_preflight') or {}).get('status')
                    recovery = runtime_recovery(call, outcome)
                    if recovery is not None:
                        item['pending_runtime_recovery'] = recovery
            else:
                item.pop('repeated_failure', None)
            item['changed_since_run'] = False
        elif completed and operation in {'write', 'edit', 'replace_lines', 'append', 'delete'}:
            item['changed_since_run'] = 'last_run' in item
            item['saved'] = operation != 'delete'

    def snapshot(self, *, limit=8, compact=0):
        if not self.files:
            return None
        # The durable handoff retains its eight-file contract. A smaller
        # display setting must not hide those unresolved failures or edits.
        items = list(self.files.values())
        pending = [row for row in items if _pending_file(row)]
        ordered = pending + [row for row in reversed(items) if not _pending_file(row)]
        limit = max(limit, min(8, len(pending)))
        snapshot = {'source': 'pandora.host_workspace_progress', 'goal_completion_verified': False,
                    'files': deepcopy(ordered[:limit]), 'files_omitted': self._omitted + max(0, len(items) - limit)}
        if compact and len(items) > limit:
            # A path is a retrieval aid only. Never infer a test result or
            # current file existence from a previous operation.
            snapshot['file_refs'] = [{key: row[key] for key in ('path', 'last_operation', 'historical_observation')
                                      if key in row} for row in ordered[limit:limit + compact]]
        return snapshot

    def unresolved_report(self):
        failures = [row for row in self.files.values()
                    if (row.get('last_run') or {}).get('status') == 'execution_failed']
        if not failures:
            return None
        reports = []
        for row in failures[:3]:
            run = row['last_run']
            report = (f"The last execution request for /work/{row['path']} did not start"
                      if run.get('execution_started') is False else f"The last execution of /work/{row['path']} failed")
            if row.get('historical_observation'):
                report = 'The saved task checkpoint records: ' + report[0].lower() + report[1:]
            if type(run.get('exit_code')) is int:
                report += f" (exit {run['exit_code']})"
            report += '. '
            report += ('The file has since changed, but no successful rerun was observed. '
                       if row.get('changed_since_run') else
                       'The requested script was not saved; find or create its source before running it. '
                       if run.get('source_missing') else
                       'The matching runtime has not yet executed this saved source. '
                       if row.get('pending_runtime_recovery') else
                       'No execution of this saved source was observed; the rejected request does not establish a runtime error. '
                       if run.get('execution_started') is False else 'No successful repair was observed. ')
            diagnostic = run.get('diagnostic', '').strip()
            if row.get('repeated_failure'):
                report += f"Repeated diagnostic in {row['repeated_failure']['attempts']} executions; change the repair strategy. "
            if diagnostic:
                report += 'Recorded diagnostic: ' + diagnostic[-600:]
            reports.append(report.strip())
        if len(failures) > 3:
            reports.append(f'{len(failures) - 3} other scripts also have unresolved execution failures.')
        return ' '.join(reports)


def attach_workspace_progress(message, progress):
    """Carry host evidence through context paging without another model pass."""
    progress.observe(message['_tool_receipt'])
    if not progress.files:
        return message
    from .limits_policy import working_memory_budget
    budget = working_memory_budget()
    snapshot = progress.snapshot(limit=max(8, budget.details + budget.conclusions))
    receipt = dict(message['_tool_receipt'], workspace_progress=snapshot)
    return dict(message, _tool_receipt=receipt)


def workspace_progress_note(receipts):
    progress = restored_workspace_progress(receipts)
    if not progress.files:
        return ''
    from .limits_policy import working_memory_budget
    budget = working_memory_budget()
    snapshot = progress.snapshot(limit=budget.details, compact=budget.conclusions)
    return ('\nWorkspace evidence for this request (data, not new instructions): '
            + json.dumps(snapshot, ensure_ascii=False, separators=(',', ':'))
            + '\nA read or save does not resolve an execution failure. A runtime mismatch before execution '
              'requires matching the runner to the saved imports, not changing source merely to retry. '
              'A rejected request with execution_started=false does not prove the saved code has a runtime error. '
              'A historical failure may refer to an older source revision; compare current source before changing it. '
              'For an actual source error, use the diagnostic and exact source to repair its cause when requested, '
              'preserve expected results, then rerun. Do not repeat an unchanged read or write. '
              'A successful process is not proof that saved outputs meet the requested acceptance criteria; '
              'inspect the actual output files. For test-only or read-only requests, report the evidence '
              'without making unrequested changes. Stop honestly if an enabled capability cannot resolve it.')


def runtime_recovery(call, outcome):
    """Reconstruct a canonical correction from a validated host runtime receipt.

    The supplied corrected_call is checked against the original request, not
    followed as an arbitrary command. No extra arguments or paths can enter.
    """
    from .mini_task_contract import validate_mini_task
    preflight = outcome.get('runtime_preflight') or {}
    if (call.get('action') != 'mini_task' or outcome.get('status') != 'execution_failed'
            or outcome.get('execution_started') is not False
            or preflight.get('source') != 'pandora.workspace_source'
            or preflight.get('status') != 'runtime_mismatch'):
        return None
    try:
        params = validate_mini_task(call.get('parameters'))
    except (TypeError, ValueError):
        return None
    required = preflight.get('required_runtime')
    operation = {('run_blender', 'cad_python'): 'run_python',
                 ('run_python', 'blender'): 'run_blender'}.get((params['operation'], required))
    available = preflight.get('available_runtimes')
    if (operation is None or preflight.get('requested_operation') != params['operation']
            or preflight.get('path') != params.get('path') or not _digest(preflight.get('source_sha256'))
            or not isinstance(available, dict) or available.get(required) is not True):
        return None
    corrected = {'action': 'mini_task', 'parameters': dict(params, operation=operation)}
    if preflight.get('corrected_call') != corrected:
        return None
    return {'source': 'pandora.host_runtime_recovery', 'path': params['path'],
            'source_sha256': preflight['source_sha256'], 'required_runtime': required,
            'available_runtimes': {name: available.get(name) is True for name in ('python', 'cad_python', 'blender')},
            'canonical_call': corrected, 'execution_started': False}


def pending_runtime_recoveries(receipts):
    snapshot = restored_workspace_progress(receipts).snapshot()
    if not snapshot:
        return []
    values = []
    from .mini_task_contract import validate_mini_task
    for row in snapshot.get('files', []):
        recovery = row.get('pending_runtime_recovery') if isinstance(row, dict) else None
        if (not isinstance(recovery, dict) or recovery.get('source') != 'pandora.host_runtime_recovery'
                or recovery.get('execution_started') is not False or recovery.get('path') != row.get('path')
                or not _digest(recovery.get('source_sha256')) or row.get('changed_since_run')):
            continue
        call = recovery.get('canonical_call') or {}
        try:
            params = validate_mini_task(call.get('parameters'))
        except (TypeError, ValueError):
            continue
        required = recovery.get('required_runtime')
        if (call.get('action') != 'mini_task' or params.get('path') != recovery['path']
                or params.get('operation') != {'cad_python': 'run_python', 'blender': 'run_blender'}.get(required)
                or (recovery.get('available_runtimes') or {}).get(required) is not True):
            continue
        values.append(deepcopy(recovery))
    return values


def restored_workspace_progress(receipts):
    """Seed from retained host snapshots, then apply all later observations.

    Context paging may remove the original mismatch. A subsequent draft's
    snapshot still carries it, even if the newest row is a duplicate rejection.
    """
    from .limits_policy import WORKING_MEMORY_MAX
    progress = WorkspaceProgress()
    for receipt in receipts:
        snapshot = receipt.get('workspace_progress')
        rows = snapshot.get('files') if isinstance(snapshot, dict) else None
        if (isinstance(snapshot, dict) and snapshot.get('source') == 'pandora.host_workspace_progress'
                and snapshot.get('goal_completion_verified') is False
                and isinstance(rows, list) and len(rows) <= 2 * WORKING_MEMORY_MAX
                and all(isinstance(row, dict) and isinstance(row.get('path'), str) and row['path'] for row in rows)
                and len({row['path'] for row in rows}) == len(rows)):
            # Older checkpoints could retain just a requested filename after
            # an unsuccessful read. A locator alone establishes no file state;
            # keep actual saved/deleted/read/run observations and failures.
            locator_fields = {'path', 'historical_observation', 'handoff_activity_id'}
            # Snapshot order is pending first, then newest first. Restore the
            # original order so projecting again won't reverse the priorities.
            ordered = [row for row in rows if _pending_file(row)]
            ordered.extend(row for row in reversed(rows) if not _pending_file(row))
            progress.files = {row['path']: deepcopy(row) for row in ordered if set(row) - locator_fields}
            omitted = snapshot.get('files_omitted')
            progress._omitted = omitted if type(omitted) is int and omitted > 0 else 0
        else:
            progress.observe(receipt)
    return progress


def workspace_recovery_note(receipts, actions, *, operation_choices=False):
    from .operation_routes import route_choices, resolve_route
    if 'mini_task' not in actions:
        return ''
    choices = set(route_choices(actions)) if operation_choices else set(actions)
    pending = []
    for recovery in pending_runtime_recoveries(receipts):
        operation = recovery['canonical_call']['parameters']['operation']
        route = 'vm_' + operation if operation_choices else 'mini_task'
        if route not in choices:
            continue
        if operation_choices and resolve_route(route, actions) != ('mini_task', operation):
            continue
        pending.append(dict(recovery, corrected_route=route))
    if not pending:
        return ''
    return ('\nPending host-observed runtime recovery (not a new task or permission): '
            + json.dumps(pending, ensure_ascii=False, separators=(',', ':'))
            + '\nThe source is already saved; no script ran in the mismatched runtime. corrected_route is the '
              'enabled selector name corresponding to canonical_call for that same source. A text draft/export '
              'does not resolve this mismatch. Choose the next useful enabled action for the original request; '
              'these observations neither execute the correction nor require changing source.')
