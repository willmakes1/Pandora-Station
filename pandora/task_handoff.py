"""Durable host-observed work checkpoints, never execution or renewed authority."""
from copy import deepcopy
import hashlib
import json
import re
import uuid

from .mini_task_contract import RUN_OPERATIONS
from .project_preflight import project_result_for_prompt

SOURCE = 'pandora.host_task_handoff'
MAX_BYTES = 1024 * 1024
_ID = re.compile(r'[0-9a-f]{32}')
_HASH = re.compile(r'[0-9a-f]{64}')
_CONTINUE = re.compile(r'\b(?:continue|resume|unfinished|pick up|carry on|keep going|previous task|last task)\b', re.I)


def _json(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(',', ':'))


def _hash(value):
    return hashlib.sha256(_json(value).encode('utf8')).hexdigest()


def _id(value):
    return isinstance(value, str) and _ID.fullmatch(value) is not None


def _digest(value):
    return isinstance(value, str) and _HASH.fullmatch(value) is not None


def _read(identifier):
    return {'action': 'read_self', 'parameters': {'section': 'activities', 'id': identifier}}


def _session(value):
    try:
        return value if isinstance(value, str) and str(uuid.UUID(value)) == value else None
    except ValueError:
        return None


def validate_task_handoff(payload):
    """Validate an internal persistence envelope, not a model-callable tool."""
    if not isinstance(payload, dict):
        raise ValueError('Task handoff must be host-observed JSON data.')
    encoded = _json(payload)
    if len(encoded.encode('utf8')) > MAX_BYTES:
        raise ValueError('Task handoff exceeds its checkpoint size.')
    if (payload.get('type') != 'workspace_task_handoff' or payload.get('source') != SOURCE
            or type(payload.get('version')) is not int or payload['version'] != 1 or payload.get('goal_completion_verified') is not False
            or payload.get('execution_authorized') is not False
            or payload.get('physical_print_verified') is not False
            or not _digest(payload.get('evidence_revision'))
            or not isinstance(payload.get('original_request'), dict)
            or not _digest(payload['original_request'].get('sha256'))
            or not isinstance(payload.get('speaker_id'), str)
            or not isinstance(payload.get('evidence'), dict)
            or _hash(payload['evidence']) != payload['evidence_revision']
            or payload.get('previous_checkpoint_id') is not None and not _id(payload['previous_checkpoint_id'])
            or not isinstance(payload.get('receipt_activity_ids'), list)
            or not all(_id(item) for item in payload['receipt_activity_ids'])):
        raise ValueError('Invalid host task handoff provenance or evidence identity.')
    original = payload['original_request']
    current = payload.get('current_request')
    if current is not None and (not isinstance(current, dict) or not isinstance(current.get('text'), str)
            or len(current['text']) > 200_000 or current.get('sha256') != _hash(current['text'])):
        raise ValueError('Invalid current task reference.')
    if ('text' in original and (not isinstance(original['text'], str) or len(original['text']) > 200_000
                               or _hash(original['text']) != original['sha256'])
            or 'text' not in original and (original.get('text_omitted') is not True
                or not isinstance(original.get('text_excerpt'), str) or len(original['text_excerpt']) > 1800)
            or any(original.get(key) is not None and (not isinstance(original[key], str) or len(original[key]) > 140)
                   for key in ('session_id', 'prompt_id'))
            or len(payload['speaker_id']) > 140 or len(payload['receipt_activity_ids']) > 32):
        raise ValueError('Invalid original task reference.')
    vm_session = payload['evidence'].get('workspace_session_id')
    if vm_session is not None and _session(vm_session) is None:
        raise ValueError('Invalid saved workspace identity.')
    from .project_contract import relative_path
    coding = payload['evidence'].get('coding_projects', [])
    if not isinstance(coding, list) or len(coding) > 8:
        raise ValueError('Invalid saved coding-project observations.')
    for project in coding:
        if (not isinstance(project, dict) or project.get('goal_completion_verified') is not False
                or _session(project.get('session_id')) is None
                or project.get('source_revision') is not None and not _digest(project['source_revision'])
                or project.get('creation_activity_id') is not None and not _id(project['creation_activity_id'])):
            raise ValueError('Invalid saved coding-project identity.')
        relative_path(project.get('project_path'), root=True)
        run = project.get('run')
        if run is not None and (not isinstance(run, dict) or _session(run.get('run_id')) is None
                               or not _digest(run.get('revision'))):
            raise ValueError('Invalid saved coding-project run.')
    return json.loads(encoded)


def _compact_path_rows(rows, maximum=32):
    eligible = [deepcopy(row) for row in rows if isinstance(row.get('path'), str) and len(row['path'].encode('utf8')) <= 400]
    return eligible[:maximum], len(rows) - min(maximum, len(eligible))


class TaskHandoff:
    """Checkpoint meaningful workspace changes; reads and text drafts add no progress."""
    def __init__(self, request, *, session_id, prompt_id, speaker_id='', current_request=None):
        if not isinstance(request, str) or len(request) > 200_000:
            raise ValueError('Task handoff needs the actual original request.')
        self.request = request
        self.current_request = request if current_request is None else current_request
        if not isinstance(self.current_request, str) or len(self.current_request) > 200_000:
            raise ValueError('Task handoff needs the actual current request.')
        self.session_id, self.prompt_id = session_id, prompt_id
        self.speaker_id = speaker_id if isinstance(speaker_id, str) else ''
        self.evidence_revision = None
        self.saved_revision = None
        self.checkpoint_id = None
        self.workspace_session_id = None
        self.source_files = {}
        self.source_manifest_complete = False
        self.receipt_activity_ids = []
        self.observed_steps = {}
        self.design_requests = {}
        self.coding_projects = {}

    def capture(self, receipt, result, workspace, completion=None):
        if not isinstance(receipt, dict) or receipt.get('type') != 'completed_tool_observation':
            return None
        call, outcome = receipt.get('call') or {}, receipt.get('outcome') or {}
        if call.get('action') == 'run_skill' and receipt.get('ok') is True:
            payload = None
            for step in (receipt.get('workspace_steps') or [])[:4]:
                if not isinstance(step, dict) or step.get('source') != 'pandora.skill_workspace':
                    continue
                nested = dict(step, activity_id=receipt.get('activity_id'))
                candidate = self.capture(nested, {'result':step.get('artifact_observation') or {}}, workspace, completion)
                if candidate is not None:
                    payload = candidate
            return payload
        observed = result.get('result', result) if isinstance(result, dict) else {}
        from .workspace_progress import coding_project_observation, merge_coding_project
        coding = coding_project_observation(receipt, result)
        if (call.get('action') != 'mini_task' or receipt.get('ok') is not True
                or outcome.get('scope') != ('local_project_design_history'
                    if outcome.get('operation') in {'design_create', 'design_generate'} else
                    'isolated_vm_project' if outcome.get('operation') == 'project' else 'mini_vm_workspace')
                or outcome.get('correctness_verified') is not False
                or outcome.get('operation') != (call.get('parameters') or {}).get('operation')
                or not isinstance(observed, dict)):
            return None
        operation = outcome.get('operation')
        if operation == 'design_create':
            from .project_image_request import created_project_binding
            # The helper validates the actual outer receipt and saved board identity.
            binding = created_project_binding(call, result)
            if binding is None:
                return None
            project = binding['projects'][0]['project']
            self.design_requests[project] = {
                'project': project, 'creation_activity_id': receipt.get('activity_id'),
                'status_at_checkpoint': 'created', 'image_generated': False, 'cad_verified': False,
                'read': {'action': 'mini_task', 'parameters': {'operation': 'design_list', 'project': project}},
                'note': 'The project was created for the original request; its requested deliverables remain unverified.'}
        elif operation == 'design_generate':
            params = call.get('parameters') or {}
            queued = observed.get('result') or {}
            handoff = observed.get('_design_queue_handoff') or {}
            project = params.get('project')
            if (observed.get('execution_scope') != 'local_project_design_history'
                    or not isinstance(project, str) or re.fullmatch('[a-z0-9][a-z0-9_-]{0,79}', project) is None
                    or observed.get('project') != project or handoff.get('project') != project
                    or queued.get('status') != 'queued' or not isinstance(queued.get('queue_id'), str)
                    or not re.fullmatch('image-[0-9a-f]{12}', queued['queue_id'])
                    or handoff.get('queue_id') != queued['queue_id']):
                return None
            self.design_requests[project] = {
                **self.design_requests.get(project, {}),
                'project': project, 'queue_id': queued['queue_id'], 'status_at_checkpoint': 'queued',
                'image_generated': False, 'cad_verified': False,
                'read': {'action':'mini_task','parameters':{'operation':'design_list','project':project}},
                'note':'Recheck history and live queue before continuing. Queued is not completed; never blindly requeue.'}
        elif operation == 'project':
            if coding is None:
                return None
        elif operation not in {'read', 'read_lines', 'write', 'edit', 'replace_lines', 'append', 'delete', 'inspect_artifact'} | RUN_OPERATIONS:
            return None
        session = _session(observed.get('session_id'))
        if session is None and receipt.get('source') == 'pandora.skill_workspace':
            session = _session(receipt.get('session_id'))
        if session and self.workspace_session_id and session != self.workspace_session_id:
            # An executor admission switch invalidates old source identities.
            self.source_files = {}
            self.source_manifest_complete = False
            self.observed_steps = {}
            self.coding_projects = {}
        if session:
            self.workspace_session_id = session
        if coding is not None:
            path = coding['project_path']
            previous = self.coding_projects.get(path)
            if (previous is None and self.checkpoint_id is not None and completion is not None
                    and completion.historical_checkpoint_id == self.checkpoint_id):
                candidate = completion.coding_projects.get(path)
                if candidate and candidate.get('session_id') == coding['session_id']:
                    previous = candidate
            project = merge_coding_project(previous, coding)
            identifier = receipt.get('activity_id')
            if project.get('accepted_work') and not project.get('creation_activity_id') and _id(identifier):
                project['creation_activity_id'] = identifier
            self.coding_projects[path] = project
        manifest = observed.get('after_manifest')
        if isinstance(manifest, dict) and all(isinstance(k, str) and _digest(v) for k, v in manifest.items()):
            self.source_files = dict(manifest)
            self.source_manifest_complete = True
        identifier = receipt.get('activity_id')
        if _id(identifier) and identifier not in self.receipt_activity_ids:
            self.receipt_activity_ids = [*self.receipt_activity_ids[-31:], identifier]
        params = call.get('parameters') or {}
        path = params.get('path')
        if receipt.get('source') == 'pandora.skill_workspace' and not isinstance(manifest, dict):
            if operation in RUN_OPERATIONS:
                # A run can modify helpers as well as the entry point. The
                # compact workflow projection did not return their hashes.
                self.source_files = {}
                self.source_manifest_complete = False
            elif operation == 'delete' and outcome.get('status') == 'execution_completed':
                self.source_files.pop(path, None)
                self.source_manifest_complete = False
        if (receipt.get('source') == 'pandora.skill_workspace' and isinstance(path, str)
                and _digest(receipt.get('saved_file_sha256')) and not isinstance(manifest, dict)):
            self.source_files[path] = receipt['saved_file_sha256']
            self.source_manifest_complete = False
        # Reads carry current hashes but do not replace an actual execution step.
        if isinstance(path, str) and len(path.encode('utf8')) <= 400 and operation not in {'read', 'read_lines'}:
            step = {'path': path, 'operation': operation, 'status': outcome.get('status'),
                    'exit_code': outcome.get('exit_code'), 'correctness_verified': False}
            if operation in RUN_OPERATIONS:
                step['execution_started'] = outcome.get('execution_started', type(outcome.get('exit_code')) is int) is True
            self.observed_steps[path] = step
        snapshot = deepcopy(workspace.snapshot()) if workspace is not None else None
        if snapshot:
            snapshot['files'], extra_omitted = _compact_path_rows(snapshot.get('files', []), 8)
            snapshot['files_omitted'] = snapshot.get('files_omitted', 0) + extra_omitted
            for row in snapshot.get('files', []):
                row.pop('last_operation', None)
                # Preserve the first strategy-change warning without writing
                # another checkpoint for every identical failed retry count.
                if isinstance(row.get('last_run'), dict):
                    row['last_run'].pop('same_error_attempts', None)
                if isinstance(row.get('repeated_failure'), dict):
                    row['repeated_failure'].pop('attempts', None)
                recovery = row.pop('pending_runtime_recovery', None)
                if isinstance(recovery, dict):
                    row['pending_runtime_recovery'] = {key: recovery.get(key) for key in (
                        'source', 'path', 'source_sha256', 'required_runtime', 'execution_started')}
                    row['pending_runtime_recovery']['full_call_in_receipt_activity'] = True
        files, omitted = _compact_path_rows([{'path': k, 'sha256': v} for k, v in sorted(self.source_files.items())])
        build = completion.snapshot() if completion is not None else None
        if build:
            # Draft count and repeated selection are not build progress.
            for key in ('drafts_saved', 'tool_kind_mismatch_count', 'last_tool_kind_mismatch'):
                build.pop(key, None)
        evidence = {'workspace_session_id': self.workspace_session_id,
                    'source_files': files, 'source_files_omitted': omitted,
                    'source_index_sha256': _hash(self.source_files),
                    'source_manifest_complete': self.source_manifest_complete,
                    'workspace_progress': snapshot, 'build_progress': build,
                    'observed_steps': list(self.observed_steps.values())[-16:],
                    'observed_steps_omitted': max(0, len(self.observed_steps) - 16)}
        if self.design_requests:
            evidence['design_requests'] = list(self.design_requests.values())[-8:]
        if self.coding_projects:
            evidence['coding_projects'] = deepcopy(list(self.coding_projects.values())[-8:])
        revision = _hash(evidence)
        self.evidence_revision = revision
        if revision == self.saved_revision:
            return None
        original = {'sha256': _hash(self.request), 'session_id': self.session_id,
                    'prompt_id': self.prompt_id, 'text': self.request}
        payload = {'type': 'workspace_task_handoff', 'source': SOURCE, 'version': 1,
                   'original_request': original, 'speaker_id': self.speaker_id,
                   'current_request': {'text': self.current_request, 'sha256': _hash(self.current_request)},
                   'evidence_revision': revision, 'evidence': evidence,
                   'previous_checkpoint_id': self.checkpoint_id,
                   'receipt_activity_ids': list(self.receipt_activity_ids),
                   'goal_completion_verified': False, 'execution_authorized': False,
                   'physical_print_verified': False,
                   'scope': 'Historical host-observed source, runs and output readbacks. Reinspect the named VM workspace before using its files; saving this checkpoint is not goal completion or permission to continue.'}
        return validate_task_handoff(payload)

    def acknowledge(self, activity_id, evidence_revision):
        if not _id(activity_id) or evidence_revision != self.evidence_revision:
            raise ValueError('Checkpoint acknowledgement does not match current work evidence.')
        self.checkpoint_id, self.saved_revision = activity_id, evidence_revision

    def attach(self, message):
        if self.checkpoint_id is None:
            return message
        reference = {'source': SOURCE, 'activity_id': self.checkpoint_id,
                     'evidence_revision': self.saved_revision, 'read': _read(self.checkpoint_id),
                     'goal_completion_verified': False}
        receipt = dict(message.get('_tool_receipt') or {}, task_handoff=reference)
        return dict(message, _tool_receipt=receipt,
                    _observed_record_ids=list(dict.fromkeys([*message.get('_observed_record_ids', []), self.checkpoint_id])))


def _saved_handoffs(memory):
    if callable(getattr(memory, '_operation', None)):
        from .memory import _rows
        with memory._operation() as connection:
            rows = _rows(connection, "MATCH (a:Activity {status:'completed'}) WHERE a.payload CONTAINS $marker "
                         "RETURN a.payload AS payload ORDER BY a.updated_epoch DESC LIMIT 32",
                         {'marker': 'workspace_task_handoff'})
        return [json.loads(row['payload']) for row in rows]
    return memory.list_activities(status='completed', limit=32)


def handoff_listing_metadata(record):
    """Identify a validated local checkpoint without making its prose authority."""
    if (not isinstance(record, dict) or record.get('status') != 'completed'
            or (record.get('context') or {}).get('phase') != 'task_handoff'
            or not _id(record.get('id'))):
        return None
    try:
        payload = validate_task_handoff(record.get('result'))
    except (ValueError, TypeError, OverflowError):
        return None
    projects = list(dict.fromkeys(item['project'] for item in payload['evidence'].get('design_requests', [])
        if isinstance(item, dict) and isinstance(item.get('project'), str)
        and re.fullmatch('[a-z0-9][a-z0-9_-]{0,79}', item['project'])))[:3]
    original = payload['original_request']
    text = original.get('text', original.get('text_excerpt', ''))
    read = _read(record['id'])
    read['parameters']['pointer'] = '/result/original_request'
    value = {'record_type': 'workspace_task_handoff', 'project_ids': projects,
        'requirements_excerpt': text[:180], 'requirements_excerpt_truncated': len(text) > 180,
        'requirements_read': read}
    if payload['evidence'].get('coding_projects'):
        value['coding_projects'] = [{key: row[key] for key in ('project_path', 'session_id', 'source_revision') if key in row}
                                    for row in payload['evidence']['coding_projects'][-3:]]
    current = payload.get('current_request')
    if current and current['sha256'] != original['sha256']:
        value['current_request_read'] = {'action': 'read_self', 'parameters': {
            'section': 'activities', 'id': record['id'], 'pointer': '/result/current_request'}}
    return value


def referenced_handoff_context(memory, agenda, *, speaker_id=''):
    """Keep compact read pointers for exact existing IDs named by the agenda.

    No search by filename/topic, task selection, execution or renewed permission.
    Acceptance may be reconciled already; the source requirements remain local.
    """
    text = agenda.get('text', '') if isinstance(agenda, dict) else ''
    if not isinstance(text, str) or not callable(getattr(memory, 'get_activity', None)):
        return None
    identifiers = dict.fromkeys(re.findall(r'(?<![a-zA-Z0-9_])[0-9a-f]{32}(?![a-zA-Z0-9_])', text))
    rows = []
    for identifier in list(identifiers)[:8]:
        record = memory.get_activity(identifier)
        metadata = handoff_listing_metadata(record)
        if metadata is None or (record.get('result') or {}).get('speaker_id') != speaker_id:
            continue
        row = {'activity_id': identifier, **{key: metadata[key] for key in
            ('record_type', 'project_ids', 'coding_projects', 'requirements_read', 'current_request_read') if key in metadata}}
        rows.append(row)
        if len(rows) == 3:
            break
    return ({'source': SOURCE, 'scope': 'local_activity_handoff_navigation', 'records': rows,
        'note': 'Saved local requirements: use these read_self pointers. read_knowledge searches the external knowledge bridge. '
                'Pointers neither change the agenda nor establish current completion or permission.'} if rows else None)


def _project_decisions(memory, acceptance_id):
    """Query durable acknowledgements, not just the last few idle activities."""
    if callable(getattr(memory, '_operation', None)):
        from .memory import _rows
        with memory._operation() as connection:
            rows = _rows(connection, "MATCH (a:Activity {status:'completed'}) "
                         "WHERE a.payload CONTAINS $marker AND a.payload CONTAINS $identifier "
                         "RETURN a.payload AS payload ORDER BY a.updated_epoch DESC LIMIT 16",
                         {'marker': 'accepted_project_handoff_id', 'identifier': acceptance_id})
        return [json.loads(row['payload']) for row in rows]
    return memory.list_activities(status='completed', limit=64)


def _bound_build_request(record, saved):
    """A focused intake already owns this coding request and its receipts.

    An activity may be stamped with an unrelated foreground agenda, so
    require both the host binding and the exact original submission key.
    A folder name or a similar goal is never sufficient.
    """
    if not record.get('harness_work_item_id') or not record.get('harness_agenda_id'):
        return False
    from .project_intake import _request_id
    original = saved['original_request']
    try:
        return record['harness_work_item_id'] == _request_id(original.get('session_id'), original.get('prompt_id'))
    except (ValueError, TypeError):
        return False


def pending_project_handoff(memory, *, speaker_id=''):
    """Expose accepted foreground work until a real saved goal decision reconciles it.

    A creation receipt is the stable acceptance identity. Image queue/completion
    checkpoints may change, but cannot resurrect an already reconciled request.
    This is planning evidence only: no task, agenda or tool is executed here.
    """
    seen = set()
    for row in _saved_handoffs(memory):
        if (not isinstance(row, dict) or row.get('status') != 'completed'
                or (row.get('context') or {}).get('phase') != 'task_handoff' or not _id(row.get('id'))):
            continue
        try:
            saved = validate_task_handoff(row.get('result'))
        except (ValueError, TypeError, OverflowError):
            continue
        if saved['speaker_id'] != speaker_id:
            continue
        projects = [item for item in saved['evidence'].get('design_requests', [])
                    if isinstance(item, dict) and _id(item.get('creation_activity_id'))
                    and isinstance(item.get('project'), str)
                    and re.fullmatch('[a-z0-9][a-z0-9_-]{0,79}', item['project'])]
        coding = [dict(project_result_for_prompt(item), kind='coding_project')
                  for item in saved['evidence'].get('coding_projects', [])
                  if item.get('accepted_work') and _id(item.get('creation_activity_id'))]
        projects.extend(coding)
        if not projects or not saved['original_request'].get('text'):
            continue
        from .work_eligibility import assert_work_eligible
        try:
            assert_work_eligible(memory, activity=row, source_refs=[item.get('project') or item['creation_activity_id'] for item in projects])
        except ValueError:
            # Preserve the checkpoint as history; owner-held or reset work is
            # no longer a pending request for the autonomous goal selector.
            continue
        acceptance_id = projects[0]['creation_activity_id']
        if acceptance_id in seen:
            continue
        seen.add(acceptance_id)
        if coding and len(coding) == len(projects) and _bound_build_request(row, saved):
            # Already scheduled by explicit intake. Do not make a second
            # model decision merely to copy internal IDs into the same goal.
            continue
        acknowledged = False
        for decision in _project_decisions(memory, acceptance_id):
            assessment = (decision.get('context') or {}).get('goal_assessment') or {}
            if (decision.get('status') != 'completed' or assessment.get('source') != 'model_goal_assessment'
                    or assessment.get('accepted_project_handoff_id') != acceptance_id):
                continue
            choice = assessment.get('choice')
            if choice == 'keep' and assessment.get('accepted_project_already_scheduled') is True:
                acknowledged = True
                break
            plan = decision.get('plan') or {}
            result = decision.get('result') or {}
            if (choice in {'choose', 'revise', 'park', 'abandon'} and plan.get('action') == 'update_agenda'
                    and (plan.get('parameters') or {}).get('disposition') == choice
                    and result.get('disposition') == choice
                    and result.get('text') == assessment.get('goal')
                    and (result.get('activity_id') == decision.get('id')
                         or result.get('assessment_activity_id') == decision.get('id'))):
                acknowledged = True
                break
        if acknowledged:
            continue
        return {'source': SOURCE, 'acceptance_id': acceptance_id, 'activity_id': row['id'],
                'read': _read(row['id']), 'original_request': saved['original_request'],
                'speaker_id': saved['speaker_id'], 'projects': deepcopy(projects),
                'receipt_activity_ids': saved['receipt_activity_ids'],
                'goal_completion_verified': False, 'execution_authorized': False,
                'note': 'Foreground work was accepted by creating or editing this project. Preserve the full original '
                        'request when reconciling it with the active agenda. Queue/run status is historical; '
                        'recheck the project before continuing. A concept image or process launch is not a finished deliverable.'}
    return None


def resumed_build_handoff(memory, request, *, speaker_id=''):
    """Resolve an explicit continuation to same-speaker host evidence, not current success."""
    from .workspace_progress import explicit_build_resume, requested_artifact_build, resumed_build_request
    if not explicit_build_resume(request): return None
    explicit = resumed_build_request(request)
    words = set(re.findall(r'[a-z][a-z0-9_]{3,}',request.casefold())) - {
        'resume','continue','task','saved','progress','after','technical','restart','original','request','from','please',
        'previous','last','unfinished','work','project'}
    candidates, seen = [], set()
    for record in _saved_handoffs(memory):
        if (not isinstance(record,dict) or (record.get('context') or {}).get('phase') != 'task_handoff'
                or record.get('status') != 'completed' or not _id(record.get('id'))): continue
        try: payload = validate_task_handoff(record.get('result'))
        except (ValueError,TypeError,OverflowError): continue
        original = payload['original_request'].get('text')
        if payload['speaker_id'] != speaker_id or not requested_artifact_build(original): continue
        identity = payload['original_request']['sha256'],payload['evidence'].get('workspace_session_id')
        if identity in seen: continue
        seen.add(identity)  # Never fall back to an older failed revision of a completed checkpoint.
        if explicit is not None and original != explicit: continue
        score = len(words & set(re.findall(r'[a-z][a-z0-9_]{3,}',original.casefold())))
        if explicit is None and words and score < 2: continue
        candidates.append((score,{'activity_id':record['id'],'payload':payload,'original_request':original}))
    if not candidates: return None
    candidates.sort(key=lambda item:item[0],reverse=True)
    if len(candidates)>1 and candidates[0][0] == candidates[1][0] and words:
        return None  # Ambiguous named continuations must not adopt another task's failures.
    return candidates[0][1]


def historical_task_handoff_context(memory, request, *, speaker_id='', limit=3, max_chars=5000):
    """Offer relevant saved pointers; never hydrate old success into current execution."""
    if not isinstance(request, str) or not request.strip():
        return None
    if type(limit) is not int or not 1 <= limit <= 3 or type(max_chars) is not int or not 1000 <= max_chars <= 8000:
        raise ValueError('Historical task context has invalid presentation bounds.')
    words = set(re.findall(r'[a-z][a-z0-9_]{3,}', request.casefold())) - {'please', 'would', 'could', 'with', 'that', 'this', 'have', 'some', 'from', 'your', 'them', 'then', 'what'}
    candidates, seen = [], set()
    for record in _saved_handoffs(memory):
        if ((record.get('context') or {}).get('phase') != 'task_handoff'
                or record.get('status') != 'completed' or not _id(record.get('id'))):
            continue
        try:
            value = validate_task_handoff(record.get('result'))
        except (ValueError, TypeError, OverflowError):
            continue
        if value['speaker_id'] != speaker_id:
            continue
        original = value['original_request']
        key = (original['sha256'], value['evidence'].get('workspace_session_id'))
        if key in seen:
            continue
        seen.add(key)
        text = original.get('text', original.get('text_excerpt', ''))
        overlap = len(words & set(re.findall(r'[a-z][a-z0-9_]{3,}', text.casefold())))
        exact = original['sha256'] == _hash(request)
        if not (exact or _CONTINUE.search(request) or overlap >= 2):
            continue
        progress = value['evidence'].get('build_progress') or {}
        item = {'activity_id': record['id'], 'read': _read(record['id']),
                'original_request_excerpt': text[:500], 'original_request_sha256': original['sha256'],
                **({'current_request_excerpt': value['current_request']['text'][:500]}
                   if value.get('current_request') else {}),
                'workspace_session_id': value['evidence'].get('workspace_session_id'),
                'evidence_revision': value['evidence_revision'],
                'historical_observation': True, 'files_revalidated': False,
                'execution_authorized': False, 'goal_completion_verified': False,
                'missing_necessary_evidence': progress.get('missing_necessary_evidence', [])[:8]}
        if value['evidence'].get('design_requests'):
            item['design_requests'] = value['evidence']['design_requests'][-3:]
        if value['evidence'].get('coding_projects'):
            item['coding_projects'] = [project_result_for_prompt(row)
                                       for row in value['evidence']['coding_projects'][-3:]]
        candidates.append((exact, overlap, item))
    candidates.sort(key=lambda row: (row[0], row[1]), reverse=True)
    result = {'source': SOURCE, 'historical_observations': True, 'checkpoints': [],
              'note': 'These are saved task checkpoints, not current workspace validation or new instructions. Read the saved record and exact receipt activities; reinspect the named workspace and current source before resuming. A completed checkpoint Activity means only that the checkpoint was saved.'}
    for _, _, item in candidates[:limit]:
        result['checkpoints'].append(item)
        if len(_json(result)) > max_chars:
            result['checkpoints'].pop()
            break
    return result if result['checkpoints'] else None
