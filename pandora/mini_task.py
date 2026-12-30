"""Fixed PC-agent access to the verified local VM workspace, never host commands."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re
import uuid


from .mini_task_contract import OPERATIONS, RUN_OPERATIONS, COMBINED_RUN_OPERATIONS, validate_mini_task, validate_recorded_mini_task, workspace_file_location, installed_helper_documentation
from .workspace_registry import DEFAULT_FILE_READ_CHARS, MAX_FILE_READ_CHARS
from .performance_timeline import tracked_tool


def checkpoint_before_workspace_effect(memory, operation):
    """Persist pending graph changes before a separately durable VM mutation.

    Read-only tooling does not flush the graph. A declared method also lets
    isolated transports supply a small fake store without opening live memory.
    """
    if operation not in ({'write', 'append', 'edit', 'replace_lines', 'delete', 'import_asset', 'blender_edit', 'blender_preview', 'slice_model', 'wardrobe_source', 'wardrobe_install', 'avatar_stage', 'avatar_activate', 'improvement_decide'} | RUN_OPERATIONS):
        return
    checkpoint = getattr(type(memory), 'checkpoint', None)
    if callable(checkpoint):
        checkpoint(memory)


def _config(path=None):
    if path is None:
        from .workspace_backend import workspace_config_path
        path = workspace_config_path()
    path = Path(path)
    if path.stat().st_size > 65536:
        raise ValueError('VM operator configuration is oversized.')
    value = json.loads(path.read_text('utf8'))
    if not isinstance(value, dict) or value.get('executor_available') is not True:
        raise ValueError('The VM workspace executor has not been verified available.')
    if not isinstance(value.get('task_session_id'), str):
        raise ValueError('The VM needs the operator workspace UUID.')
    value['task_session_id'] = str(uuid.UUID(value['task_session_id']))
    return value


def available():
    """The host exposes this tool only after explicit executor verification."""
    try:
        _config()
        return True
    except (OSError, ValueError, TypeError, KeyError):
        return False


@tracked_tool
def execute_mini_task(params, *, activity_id, cancel, controller=None, client=None, store=None, config_path=None,
                      authorize=None, on_sequence_step=None, parent_activity_id=None, invocation_source='autonomous',
                      validate_page=None):
    """Called from an existing action worker; remote identity is host-injected."""
    params = validate_mini_task(params)
    if validate_page is not None and params['operation'] != 'research':
        raise ValueError('A research page guard requires a saved research read.')
    if invocation_source not in ('autonomous', 'conversation', 'user'):
        raise ValueError('Unknown workspace invocation source.')
    if not isinstance(activity_id, str) or not 1 <= len(activity_id) <= 140:
        raise ValueError('Tasks need the host activity identity.')
    if authorize is not None:
        if not callable(authorize):
            raise ValueError('The activity authorization guard must be callable.')
        authorize()
    if on_sequence_step is not None and not callable(on_sequence_step):
        raise ValueError('The sequence observation callback must be callable.')
    if params['operation'] in {'connector_list', 'connector_call'}:
        from .editor_mcp import dispatch as dispatch_connector
        def connector_check():
            if cancel.is_set() or getattr(controller, '_closed', False):
                raise RuntimeError('Connector operation interrupted.')
            if callable(authorize):
                authorize()
        value = dispatch_connector(params, controller=controller, session=lambda: _config(config_path)['task_session_id'],
                                   cancel=cancel, check=connector_check)
        return dict(ok=value.get('ok', False), operation=params['operation'], result=value,
                    actor='harley-pc', request_id=str(uuid.uuid5(uuid.NAMESPACE_URL, 'pandora:mini-task:' + activity_id)),
                    session_id=str(uuid.uuid5(uuid.NAMESPACE_URL, 'pandora:connectors')),
                    execution_scope=('local_read_only_editor' if value.get('execution_scope') == 'local_read_only_editor'
                                     else 'operator_approved_connector'), correctness_verified=False)
    if params['operation'] == 'tool_help':
        from .tool_documentation import uses_host_documentation
        if uses_host_documentation(params['id'], params.get('mode')):
            from .tool_documentation import documentation_page
            if cancel.is_set() or controller is not None and getattr(controller, '_closed', False):
                raise RuntimeError('Tool documentation read interrupted.')
            page = documentation_page(params, controller=controller,
                                      foreground=invocation_source != 'autonomous')
            return dict(page, ok=True, operation='tool_help', actor='harley-pc',
                request_id=str(uuid.uuid5(uuid.NAMESPACE_URL, 'pandora:mini-task:' + activity_id)),
                session_id=str(uuid.uuid5(uuid.NAMESPACE_URL, 'pandora:action-documentation')),
                execution_scope='read_only_host_tool_documentation', correctness_verified=False)
    if params['operation'] in {'research', 'market_research'}:
        from .research_tools import execute_research_tool
        return execute_research_tool(params, activity_id=activity_id, cancel=cancel, controller=controller,
                                     store=store, authorize=authorize, invocation_source=invocation_source,
                                     parent_activity_id=parent_activity_id, validate_page=validate_page)
    if params['operation'] == 'browser_action' and params['kind'] == 'controller':
        from .agent_web_policy import require_access
        require_access(interaction=True)
    elif params['operation'] in {'browser_open', 'browser_observe', 'browser_action', 'browser_close', 'browser_login'}:
        from .browser_tools import execute_browser_tool
        return execute_browser_tool(params, activity_id=activity_id, cancel=cancel, controller=controller,
                                    authorize=authorize, config_path=config_path)
    if params['operation'] == 'benchmark_report':
        from .harness_reports import execute_report
        if cancel.is_set():
            raise RuntimeError('Benchmark report interrupted.')
        return {'ok': True, 'operation': 'benchmark_report', 'result': execute_report(json.loads(params['payload'])),
                'execution_scope': 'read_only_benchmark_metadata', 'correctness_verified': False,
                'actor': 'harley-pc', 'request_id': str(uuid.uuid5(uuid.NAMESPACE_URL, 'pandora:mini-task:' + activity_id)),
                'session_id': str(uuid.uuid5(uuid.NAMESPACE_URL, 'pandora:benchmark-reports'))}
    if params['operation'] == 'controller_task':
        from .controller_jobs import execute_controller_job
        if controller is None:
            raise RuntimeError('Controller tasks need the active local application.')
        def controller_check():
            if cancel.is_set() or getattr(controller, '_closed', False):
                raise RuntimeError('Controller task interrupted.')
            if getattr(controller, '_group_mode', 'awake') != 'awake':
                raise PermissionError('Controller work is paused.')
            if callable(authorize):
                authorize()
        def controller_dispatch(step, child_id):
            controller_check()
            result = execute_mini_task(step, activity_id=child_id, cancel=cancel, controller=controller,
                client=client, store=store, config_path=config_path, authorize=authorize,
                invocation_source=invocation_source, parent_activity_id=parent_activity_id or activity_id)
            from .sequence_activity import record_sequence_step
            return record_sequence_step(getattr(controller, 'memory', None), child_id, step, result,
                parent_request_activity_id=activity_id, parent_activity_id=parent_activity_id)
        result = execute_controller_job(params['payload'], host=controller, dispatch=controller_dispatch,
            cancel=cancel, invocation=activity_id, check=controller_check)
        result = dict(result, mode=json.loads(params['payload'])['mode'])
        return {'ok': result.get('status') in {'completed', 'running', 'review', 'cancelled'},
                'operation': 'controller_task', 'result': result, 'correctness_verified': False,
                'execution_scope': 'local_controller_existing_permissions', 'actor': 'harley-pc',
                'request_id': str(uuid.uuid5(uuid.NAMESPACE_URL, 'pandora:mini-task:' + activity_id)),
                'session_id': str(uuid.uuid5(uuid.NAMESPACE_URL, 'pandora:controller-tasks'))}
    if params['operation'] == 'harness':
        from .harness_workflows import execute_harness
        memory = getattr(controller, 'memory', None)
        if memory is None or cancel.is_set() or getattr(controller, '_closed', False):
            raise RuntimeError('Harness access needs an active local controller and memory.')
        request = json.loads(params['payload'])
        if request['mode'] not in {'list', 'brief', 'discover'}:
            if store is None:
                from .group_control import GroupControlStore, default_path
                store = GroupControlStore(default_path())
            state = store.status()
            if (getattr(controller, '_group_mode', 'awake') != 'awake' or not state.get('valid')
                    or state.get('mode') != 'awake' or state.get('review_required') is not False):
                raise PermissionError('Harness changes are paused or require owner review.')
            if (state.get('headless') or {}).get('running') is True:
                raise RuntimeError('The joint-work runner currently owns the workspace.')
            policy = getattr(getattr(getattr(controller, 'idle', None), 'engine', None), 'policy', None)
            if policy is not None and not getattr(policy, 'allow_skills', False):
                raise PermissionError('Workflow execution and editing are disabled by the activity policy.')
            if policy is not None and not getattr(policy, 'allow_learning', False):
                raise PermissionError('Learning and task changes are disabled by the activity policy.')
        def harness_dispatch(step, child_id):
            result = execute_mini_task(step, activity_id=child_id, cancel=cancel, controller=controller,
                client=client, store=store, config_path=config_path, authorize=authorize,
                invocation_source=invocation_source, parent_activity_id=parent_activity_id or activity_id)
            from .sequence_activity import record_sequence_step
            return record_sequence_step(memory, child_id, step, result, parent_request_activity_id=activity_id,
                                        parent_activity_id=parent_activity_id)
        result = execute_harness(memory, request, dispatch=harness_dispatch,
            cancel=cancel, invocation_id=activity_id, activity_id=parent_activity_id, source='agent')
        return {'ok': result.get('status') not in {'failed', 'uncertain'}, 'operation': 'harness',
                'result': result, 'correctness_verified': False, 'execution_scope': 'existing_workspace_operations',
                'actor': 'harley-pc', 'request_id': str(uuid.uuid5(uuid.NAMESPACE_URL, 'pandora:mini-task:' + activity_id)),
                'session_id': str(uuid.uuid5(uuid.NAMESPACE_URL, 'pandora:harness-workflows'))}
    if params['operation'] == 'action_sequence':
        from .workspace_sequences import execute_workspace_sequence
        if cancel.is_set() or controller is not None and getattr(controller, '_closed', False):
            raise RuntimeError('Action sequence interrupted.')
        def dispatch(step, child_activity_id):
            # Every step passes through the ordinary permissions, workspace,
            # cancellation, source/revision checks and effect recording above.
            result = execute_mini_task(step, activity_id=child_activity_id, cancel=cancel,
                controller=controller, client=client, store=store, config_path=config_path,
                authorize=authorize, invocation_source=invocation_source,
                parent_activity_id=parent_activity_id or activity_id)
            from .sequence_activity import record_sequence_step
            result = record_sequence_step(getattr(controller, 'memory', None), child_activity_id,
                step, result, parent_request_activity_id=activity_id, parent_activity_id=parent_activity_id)
            if on_sequence_step is not None:
                on_sequence_step(step, result)
            return result
        value = execute_workspace_sequence(params['payload'], activity_id=activity_id,
            cancel=cancel, dispatch=dispatch, storage=getattr(controller, 'storage', None),
            memory=getattr(controller, 'memory', None), parent_activity_id=parent_activity_id)
        preview = value.get('status') == 'preview'
        return dict(ok=value.get('status') not in {'failed', 'uncertain', 'blocked'},
            operation='action_sequence', result=value, actor='harley-pc',
            request_id=str(uuid.uuid5(uuid.NAMESPACE_URL, 'pandora:mini-task:' + activity_id)),
            session_id=str(uuid.uuid5(uuid.NAMESPACE_URL, 'pandora:action-sequences')),
            execution_scope='sequence_preview' if preview else 'existing_workspace_operations',
            correctness_verified=False, **({'execution_started': False} if preview else {}))
    if params['operation'] == 'visual_interact':
        if cancel.is_set() or controller is None or getattr(controller, '_closed', False):
            raise RuntimeError('Visual interaction is unavailable or interrupted.')
        if getattr(controller, '_group_mode', 'awake') != 'awake':
            raise PermissionError('Local group activity is paused.')
        if store is None:
            from .group_control import GroupControlStore, default_path
            store = GroupControlStore(default_path())
        state = store.status()
        if not state.get('valid') or state.get('mode') != 'awake' or state.get('review_required') is not False:
            raise PermissionError('Visual interaction is paused or requires owner review.')
        if (state.get('headless') or {}).get('running') is True:
            raise RuntimeError('The joint-work runner owns inference; close it before visual interaction.')
        service = getattr(controller, 'visual_trials', None)
        if service is None:
            raise RuntimeError('The fixed offline visual interaction service is unavailable.')
        request_id = str(uuid.uuid5(uuid.NAMESPACE_URL, 'pandora:mini-task:' + activity_id))
        value = service.interact(params, cancel, request_id=request_id)
        return dict(ok=True, operation='visual_interact', result=value, actor='harley-pc',
                    request_id=request_id, session_id=str(uuid.uuid5(uuid.NAMESPACE_URL, 'pandora:visual-interaction')),
                    execution_scope='fixed_offline_visual_environment', correctness_verified=False)
    if params['operation'] == 'lesson':
        from .reusable_lessons import execute_lesson
        memory = getattr(controller, 'memory', None)
        if memory is None:
            raise RuntimeError('Local knowledge storage is unavailable.')
        request = json.loads(params['payload'])
        policy = getattr(getattr(getattr(controller, 'idle', None), 'engine', None), 'policy', None)
        if request['mode'] in {'save', 'retire'} and invocation_source != 'user' and not (getattr(policy, 'allow_knowledge', False) and getattr(policy, 'allow_learning', False)):
            raise PermissionError('Knowledge updates are disabled in the activity policy.')
        def lesson_check():
            if cancel.is_set() or getattr(controller, '_closed', False):
                raise RuntimeError('Lesson operation interrupted.')
            if callable(authorize):
                authorize()
        lesson_check()
        value = execute_lesson(memory, request, settings=controller.current(),
                               source='user' if invocation_source == 'user' else 'agent',
                               budget=getattr(controller, 'storage', None), check=lesson_check)
        return dict(ok=True, operation='lesson', result=value, actor='harley-pc',
                    request_id=str(uuid.uuid5(uuid.NAMESPACE_URL, 'pandora:mini-task:' + activity_id)),
                    session_id=str(uuid.uuid5(uuid.NAMESPACE_URL, 'pandora:local-lessons')),
                    correctness_verified=False)
    if params['operation'] == 'library':
        from .expert_library import library_execute
        if cancel.is_set() or controller is not None and getattr(controller, '_closed', False):
            raise RuntimeError('Library operation interrupted.')
        memory = getattr(controller, 'memory', None)
        if memory is None:
            raise RuntimeError('Local knowledge storage is unavailable.')
        request = json.loads(params['payload'])
        mode = request.get('mode', 'search')
        if not isinstance(mode, str):
            raise ValueError('Library mode must be search, read, import or retract.')
        policy = getattr(getattr(getattr(controller, 'idle', None), 'engine', None), 'policy', None)
        if mode in {'import', 'retract'} and policy is not None and not (getattr(policy, 'allow_knowledge', False) and getattr(policy, 'allow_learning', False)):
            raise PermissionError('Knowledge updates are disabled in the activity policy.')
        def library_check():
            if cancel.is_set() or getattr(controller, '_closed', False):
                raise RuntimeError('Library operation interrupted.')
        value = library_execute(memory, params, actor='agent', budget=getattr(controller, 'storage', None), check=library_check)
        try:
            library_session = _config(config_path)['task_session_id']
        except (OSError, ValueError, KeyError):
            library_session = str(uuid.uuid5(uuid.NAMESPACE_URL, 'pandora:local-library'))
        return dict(ok=True, operation='library', result=value, actor='harley-pc',
                    request_id=str(uuid.uuid5(uuid.NAMESPACE_URL, 'pandora:mini-task:' + activity_id)),
                    session_id=library_session, execution_scope='local_expert_library', correctness_verified=False)
    config = _config(config_path)
    if 'controller' in params and params['operation'] in {'browser_action', 'browser_test'}:
        if config.get('location') != 'this_pc' or config.get('backend') not in ('wsl2', 'lima'):
            raise PermissionError('Browser pixels can only be sent to a local Pandora VM.')
    session_id = config['task_session_id']
    request_id = str(uuid.uuid5(uuid.NAMESPACE_URL, 'pandora:mini-task:' + activity_id))
    from .code_activity import observe_operation
    payload = json.loads(params['payload']) if params['operation'] == 'project' else None
    return observe_operation(params, activity_id=activity_id, request_id=request_id,
        session_id=session_id, controller=controller, payload=payload,
        dispatch=lambda: _execute_workspace(params, session_id=session_id, request_id=request_id,
            activity_id=activity_id, controller=controller, client=client, store=store,
            config_path=config_path, cancel=cancel, authorize=authorize,
            invocation_source=invocation_source, payload=payload))


def _execute_workspace(params, *, session_id, request_id, activity_id, controller, client, store,
                       config_path, cancel, authorize, invocation_source, payload):
    if store is None:
        from .group_control import GroupControlStore, default_path
        store = GroupControlStore(default_path())

    def check():
        if cancel.is_set() or controller is not None and getattr(controller, '_closed', False):
            raise RuntimeError('VM task interrupted.')
        state = store.status()
        if not state.get('valid') or state.get('mode') != 'awake' or state.get('review_required') is not False:
            raise PermissionError('VM work is paused or requires owner review.')
        if (state.get('headless') or {}).get('running') is True:
            raise RuntimeError('The joint-work runner currently owns the workspace; wait until it closes.')
        if controller is not None and getattr(controller, '_group_mode', 'awake') != 'awake':
            raise PermissionError('Local group activity is paused.')
    check()
    from .design_prerequisites import blocked_execution
    blocked = blocked_execution(params, memory=getattr(controller, 'memory', None), controller=controller)
    if blocked is not None:
        return dict(blocked, request_id=request_id, actor='harley-pc', session_id=session_id)
    if client is None:
        from .peer_work import configured_sandbox_client
        client = configured_sandbox_client(config_path)
    status = client.status()
    if status.get('execution_available') is not True:
        raise RuntimeError('The VM did not confirm a working sandbox executor.')
    if params['operation'] in {'blender_help', 'blender_api', 'blender_inspect', 'blender_edit', 'blender_preview'} and status.get('blender_available') is False:
        raise RuntimeError('The VM reports that its Blender installation or private data volume is unavailable.')
    if params['operation'] in {'cad_help', 'cad_api'} and status.get('cad_available') is False:
        raise RuntimeError('The VM reports that its isolated CAD runtime is unavailable.')
    if status.get('active_work_session') not in (None, session_id):
        raise RuntimeError('The VM is working in a different workspace; this tool cannot replace it.')
    check()
    opened = client.open(session_id)
    if opened.get('opened') is not True or opened.get('session_id') != session_id or opened.get('review_required') is not False:
        raise RuntimeError('The VM did not acknowledge the configured workspace.')
    check()
    checkpoint_before_workspace_effect(getattr(controller, 'memory', None), params['operation'])
    check()
    if params['operation'] == 'browser_action' and params['kind'] == 'controller':
        from .browser_controller import controller_pipe
        from .browser_tools import execute_browser_tool
        def verify():
            check()
            if authorize:
                authorize()
        return execute_browser_tool(params, activity_id=activity_id, cancel=cancel, controller=controller,
            authorize=verify, config_path=config_path,
            visual_channel=lambda opts, guard: controller_pipe(client.remote, session_id, opts, guard))
    if params['operation'] == 'project':
        if payload['mode'] in {'save', 'apply'}:
            checkpoint_before_workspace_effect(getattr(controller, 'memory', None), 'write')
        check()
        if callable(authorize):
            authorize()
        request = {'op': 'project_control', 'session_id': session_id, 'payload': payload}
        # Callers cannot supply this identity. Mark every agent request for a
        # run, including status and logs, so the guest can protect IDE checkouts.
        if payload['mode'] == 'launch' or 'run_id' in payload:
            request['request_id'] = request_id
        if payload['mode'] in ('test', 'replay'):
            result = client.remote.visual_test(request, check)
        else:
            result = client.remote.request(request)
        if not isinstance(result, dict):
            raise RuntimeError('Project operation returned an invalid result.')
        if payload['mode'] == 'capabilities' and isinstance(result.get('profiles'), dict):
            result = dict(result, profiles={k: v for k, v in result['profiles'].items() if k != 'editor'})
        receipt = dict(ok=result.get('ok', True) is True, operation='project', result=result,
                       request_id=request_id, actor='harley-pc', session_id=session_id,
                       execution_scope='isolated_vm_project', correctness_verified=False)
    elif params['operation'].startswith('design_'):
        from .design_workflow import execute
        from .vm_file_client import VMFileClient
        receipt = execute(params,controller=controller,files=VMFileClient(sandbox=client),
            session_id=session_id,request_id=request_id,cancel=cancel,check=check)
        receipt.update(request_id=request_id,actor='harley-pc',session_id=session_id)
    elif params['operation'] in {'avatar_behaviors','avatar_behavior_save','avatar_behavior_remove','avatar_perform'}:
        from .avatar_behaviors import execute
        receipt=execute(params,controller=controller,budget=getattr(controller,'storage',None))
        receipt.update(request_id=request_id, actor='harley-pc', session_id=session_id)
    elif params['operation'] in {'avatar_source', 'avatar_stage', 'avatar_activate', 'avatar_versions'}:
        from .avatar_revision import execute
        from .vm_file_client import VMFileClient
        receipt = execute(params, files=VMFileClient(sandbox=client), session_id=session_id, request_id=request_id,
                          cancel=cancel, check=check, budget=getattr(controller, 'storage', None))
        receipt.update(request_id=request_id, actor='harley-pc', session_id=session_id)
        if receipt.get('reload_requested') and controller is not None:
            controller.emit('avatar_revision_changed')
    elif params['operation'] in {'wardrobe_source', 'wardrobe_install'}:
        from .wardrobe_design import execute
        from .vm_file_client import VMFileClient
        receipt = execute(params, files=VMFileClient(sandbox=client), session_id=session_id, request_id=request_id, cancel=cancel, check=check, budget=getattr(controller, 'storage', None), activity_id=activity_id)
        receipt.update(request_id=request_id, actor='harley-pc', session_id=session_id)
    elif params['operation'] == 'audit_project':
        from .project_audit import audit_project
        from .vm_file_client import VMFileClient
        receipt = audit_project(params, files=VMFileClient(sandbox=client), session_id=session_id, cancel=cancel, check=check)
        receipt.update(request_id=request_id, actor='harley-pc', session_id=session_id)
    elif params['operation'] in {'browser_test','verify_project'}:
        from .vm_file_client import VMFileClient
        files=VMFileClient(sandbox=client)
        if params['operation']=='browser_test':
            from .browser_checks import browser_test
            def browser_check():
                check()
                if authorize:
                    authorize()
            receipt=browser_test(params,files=files,session_id=session_id,cancel=cancel,check=browser_check)
        else:
            from .project_verification import verify_project
            receipt=verify_project(params,memory=getattr(controller,'memory',None),files=files,session_id=session_id,cancel=cancel,check=check)
        receipt.update(request_id=request_id,actor='harley-pc',session_id=session_id)
    elif params['operation'] == 'review_artifact':
        from .artifact_review import ReviewReportError
        from .design_workflow import review_registered_artifact
        from .vm_file_client import VMFileClient
        try:
            receipt = review_registered_artifact(params, controller=controller, files=VMFileClient(sandbox=client),
                                      session_id=session_id, request_id=request_id, cancel=cancel, check=check)
        except ReviewReportError as exc:
            check()
            receipt = dict(ok=False, operation='review_artifact', path=params['path'], area='data',
                           execution_scope='read_only_visual_review', review_error='report_format',
                           error=str(exc), workspace_changed=False)
        receipt.update(request_id=request_id, actor='harley-pc', session_id=session_id)
    elif params['operation'].startswith('improvement_'):
        from .improvement_experiments import execute
        from .improvement_dashboard import enforce_improvement_policy
        enforce_improvement_policy(params, controller.current() if controller else {},
                                   source='user' if invocation_source == 'user' else 'agent')
        from .vm_file_client import VMFileClient
        receipt = execute(params, memory=getattr(controller, 'memory', None), files=VMFileClient(sandbox=client),
                          client=client, session_id=session_id, check=check, cancel=cancel,
                          budget=getattr(controller, 'storage', None))
        receipt.update(request_id=request_id, actor='harley-pc', session_id=session_id)
        from .project_verification import record_workspace_result
        for effect in receipt.get('workspace_effects', []):
            record_workspace_result(getattr(controller, 'memory', None), effect)
            for key in ('before_manifest', 'after_manifest', 'data_before', 'data_after'):
                if key in effect:
                    receipt[key] = effect[key]
    elif params['operation'] in {'web_search', 'read_web'}:
        from .public_web import research_web
        receipt = research_web(params, cancel=cancel, check=check)
        receipt.update(request_id=request_id, actor='harley-pc', session_id=session_id)
    elif params['operation'] == 'import_asset':
        from .asset_import import import_asset
        from .vm_file_client import VMFileClient
        receipt = import_asset(params, controller=controller, files=VMFileClient(sandbox=client),
                               session_id=session_id, request_id=request_id, cancel=cancel, check=check)
    else:
        from .limits_policy import limit_value, policy_settings, has_limit_scope
        settings = (controller.current() if not has_limit_scope() and
                    callable(getattr(controller, 'current', None)) else None)
        read_options = {'character_policy': policy_settings(settings)}
        if params['operation'] in {'read', 'read_lines', 'inspect_artifact'}:
            read_options['workspace_read_chars'] = limit_value('workspace_read_chars', settings) or 0
        receipt = client.invoke(params, cancel=cancel, request_id=request_id,
                                actor='harley-pc', session_id=session_id, **read_options)
    if (not isinstance(receipt, dict) or type(receipt.get('ok')) is not bool
            or receipt.get('request_id') != request_id or receipt.get('session_id') != session_id
            or receipt.get('actor') != 'harley-pc' or receipt.get('operation') != params['operation']):
        raise RuntimeError('Mini returned a mismatched task receipt.')
    from .project_verification import record_workspace_result
    record_workspace_result(getattr(controller,'memory',None),receipt,activity_id=activity_id)
    if controller is not None and receipt['ok']:
        from .visual_outputs import publish_receipt
        publish_receipt(controller, activity_id, params, receipt)
    return dict(receipt, execution_scope=receipt.get('execution_scope', 'mini_vm_workspace'), correctness_verified=False)


def _read_location_matches(params, observed):
    area = 'data' if params['operation'] == 'inspect_artifact' else 'work'
    expected = workspace_file_location(area, params['path'])
    return all(key not in observed or observed[key] == value for key, value in expected.items())


def _workspace_read_evidence(call, observed):
    """Keep locations and bounded recovery through the compact selector boundary."""
    try:
        params = validate_mini_task(call.get('parameters'))
    except (TypeError, ValueError):
        return {}
    operation = params['operation']
    if observed.get('operation') != operation:
        return {}
    if operation in {'write', 'append', 'edit', 'replace_lines'} and observed.get('ok') is True:
        location = workspace_file_location('work', params['path'])
        edit, after = observed.get('source_edit') or {}, observed.get('after_manifest') or {}
        digest = edit.get('content_sha256')
        if (observed.get('path') == params['path'] and edit.get('source') == 'pandora.workspace_edits'
                and edit.get('status') == 'committed' and edit.get('operation') == operation
                and isinstance(digest, str) and re.fullmatch('[a-f0-9]{64}', digest)
                and after.get(params['path']) == digest
                and all(observed.get(key, value) == value for key, value in location.items())):
            return {'file_location': location, 'source_save': {
                **location, 'source_sha256': digest, 'code_executed': False, 'artifact_created': False,
                'next_read': {'action': 'mini_task', 'parameters': {
                    'operation': 'read', 'path': location['canonical_path'], 'offset': 0}}}}
        return {}
    if operation == 'list_artifacts' and observed.get('ok') is False:
        failure = observed.get('listing_failure') or {}
        path = params.get('path', '')
        requested = {'area': '/data', 'path': path,
            'canonical_path': '/data' + ('/' + path if path else ''), 'list_operation': 'list_artifacts'}
        files = observed.get('before_manifest')
        if (failure.get('source') != 'pandora.workspace_listing'
                or failure.get('status') != 'not_a_saved_output_directory'
                or observed.get('error_type') not in {'NotADirectoryError', 'FileNotFoundError'}
                or failure.get('requested') != requested or not isinstance(files, dict)
                or any(observed.get(key) != value for key, value in requested.items())):
            return {}
        matches, length = [], 0
        for name, digest in sorted(files.items()):
            if not isinstance(name, str) or len(name) > 400 or (path and name != path and not name.startswith(path + '/')):
                continue
            if not isinstance(digest, str) or re.fullmatch('[a-f0-9]{64}', digest) is None:
                continue
            try: location = workspace_file_location('work', name)
            except ValueError: continue
            size = len(json.dumps(location, separators=(',', ':')))
            if len(matches) >= 8 or length + size > 2000:
                break
            matches.append(location)
            length += size
        return {'listing_location': requested, 'listing_recovery': {
            'status': 'not_a_saved_output_directory', 'requested': requested,
            'source_matches': matches, 'source_inventory_complete': False,
            'next_source_lookup': {'action': 'mini_task', 'parameters': {'operation': 'list'}},
            'code_executed': False, 'artifact_created': False,
            'note': 'The requested /data directory was not found as an output directory. '
                'write saves text/source under /work; use list/read to inspect that source inventory. '
                'This lookup did not run code or create/verify an output.'}}
    if operation in {'list', 'list_artifacts'} and observed.get('ok') is True:
        area = 'data' if operation == 'list_artifacts' else 'work'
        rows = observed.get('artifacts' if area == 'data' else 'files')
        if not isinstance(rows, list):
            return {}
        locations, location_chars = [], 0
        for row in rows[:20]:
            path = row.get('path') if isinstance(row, dict) else row
            if not isinstance(path, str) or len(path) > 400:
                continue
            try:
                location = workspace_file_location(area, path)
            except ValueError:
                continue
            if area == 'data':
                if not isinstance(row, dict):
                    continue
                kind = row.get('kind')
                location.update(kind=kind, read_operation=('inspect_artifact' if kind == 'file' else
                    'list_artifacts' if kind == 'directory' else None))
            size = len(json.dumps(location, ensure_ascii=False, separators=(',', ':')))
            if location_chars + size > 2400:
                break
            locations.append(location)
            location_chars += size
        return {'file_inventory': {'area': '/' + area, 'locations': locations,
                                  'locations_truncated': len(locations) != len(rows)}}
    if operation not in {'read', 'read_lines', 'inspect_artifact'} or not _read_location_matches(params, observed):
        return {}
    if observed.get('path') != params['path']:
        return {}
    area = 'data' if operation == 'inspect_artifact' else 'work'
    location = workspace_file_location(area, params['path'])
    evidence = {'file_location': location}
    failure = observed.get('read_failure')
    if (observed.get('ok') is not False or not isinstance(failure, dict)
            or failure.get('source') != 'pandora.workspace_read'
            or failure.get('status') != 'not_found_in_requested_area'):
        return evidence
    requested = dict(location, operation=operation,
                     offset=params.get('start_line', 1) if operation == 'read_lines' else params.get('offset', 0),
                     offset_unit='lines' if operation == 'read_lines' else 'bytes' if area == 'data' else 'characters')
    if (failure.get('requested') != requested
            or type(failure['requested'].get('offset')) is not int):
        return evidence
    alternate = failure.get('alternate')
    expected_alternate = workspace_file_location('work' if area == 'data' else 'data', params['path'])
    if alternate is not None and alternate != expected_alternate:
        return evidence
    # Reconstruct from the validated request/location, never a raw returned call.
    recovery = ({'operation': expected_alternate['read_operation'], 'path': expected_alternate['canonical_path'], 'offset': 0}
                if alternate is not None else {'operation': 'list_artifacts' if area == 'data' else 'list'})
    listing_parent = failure.get('listing_parent')
    if listing_parent is not None:
        if (alternate is not None or area != 'data' or '/' not in params['path']
                or listing_parent != params['path'].rsplit('/', 1)[0]):
            return evidence
        recovery.update(path=listing_parent, limit=100)
    evidence['read_recovery'] = {'status': 'not_found_in_requested_area', 'requested': requested,
        'alternate': expected_alternate if alternate is not None else None,
        'next_read': {'action': 'mini_task', 'parameters': recovery},
        'code_executed': False, 'artifact_created': False}
    documentation = installed_helper_documentation(params['path']) if area == 'work' and alternate is None else None
    if documentation:
        evidence['read_recovery']['documentation_lookup'] = documentation
        evidence['read_recovery']['next_read'] = documentation['next_read']
    return evidence


def _text_read_progress(call, observed):
    """Describe a validated page, without treating its text as instructions.

    The action selector receives compact host outcomes rather than the full
    tool body. Reconstruct its continuation from page arithmetic and the
    original request, never from a returned executable-looking next_call.
    """
    if observed.get('ok') is not True:
        return None
    try:
        params = validate_recorded_mini_task(call.get('parameters'))
    except (TypeError, ValueError):
        return None
    operation = params['operation']
    if operation not in {'read', 'tool_help', 'blender_help', 'blender_api', 'cad_help', 'cad_api'} or observed.get('operation') != operation:
        return None
    if operation == 'tool_help':
        if (observed.get('documentation_id') != params['id']
                or observed.get('documentation_mode') != params.get('mode')):
            return None
    if operation == 'read' and (observed.get('path') != params['path'] or not _read_location_matches(params, observed)):
        return None
    if operation in {'cad_api', 'blender_api'} and observed.get('symbol') != params['symbol']:
        return None
    offset, limit = params.get('offset', 0), params.get('limit', 3000)
    if 'page_limit' in observed:
        limit = observed['page_limit']
        requested = params.get('limit')
        if (type(limit) is not int or limit < 1
                or requested is not None and limit > requested):
            return None
    host_documentation = False
    if operation == 'tool_help':
        from .tool_documentation import DEFAULT_PAGE_CHARS, uses_host_documentation
        host_documentation = uses_host_documentation(params['id'], params.get('mode'))
        if host_documentation and 'page_limit' not in observed:
            limit = params.get('limit', DEFAULT_PAGE_CHARS)
    content, total = observed.get('content'), observed.get('total_characters')
    digest = observed.get('content_sha256')
    if (observed.get('offset_unit') != 'characters'
            or type(observed.get('offset')) is not int or observed['offset'] != offset
            or type(total) is not int or not 0 <= offset <= total <= 2**63-1
            or not isinstance(content, str) or len(content) != min(limit, total-offset)
            or not isinstance(digest, str) or re.fullmatch(r'[0-9a-f]{64}', digest) is None):
        return None
    end = offset + len(content)
    next_offset = end if end < total else None
    observed_next = observed.get('next_offset')
    if (('next_offset' not in observed)
            or (next_offset is None and observed_next is not None)
            or (next_offset is not None and (type(observed_next) is not int or observed_next != next_offset))):
        return None
    next_parameters = dict(params, offset=next_offset, limit=limit if host_documentation or operation == 'read' or 'page_limit' in observed else 5000)
    return {
        'status': 'partial' if next_offset is not None else 'end_of_source',
        'operation': operation, 'documentation_only': operation in {'tool_help', 'blender_help', 'blender_api', 'cad_help', 'cad_api'},
        'source_kind': 'installed_guide_not_workspace_file' if operation != 'read' else 'workspace_text_file',
        **(workspace_file_location('work', params['path']) if operation == 'read' else {}),
        **({'symbol': params['symbol']} if operation in {'cad_api', 'blender_api'} else {}),
        'offset': offset, 'offset_unit': 'characters', 'characters_read': len(content),
        'total_characters': total, 'source_sha256': digest,
        'page_reaches_source_end': end == total, 'whole_source_in_page': offset == 0 and end == total,
        'next_offset': next_offset,
        'next_read': {'action': 'mini_task', 'parameters': next_parameters} if next_offset is not None else None,
        'code_executed': False, 'artifact_created': False,
    }


def _web_read_progress(call, observed):
    """Keep actual page coverage through context clipping, including focused reads."""
    if (observed.get('ok') is not True or observed.get('operation') != 'read_web'
            or observed.get('source_trust') != 'untrusted_public_web'
            or observed.get('found') is False):
        return None
    try:
        params = validate_recorded_mini_task(call.get('parameters'))
    except (TypeError, ValueError):
        return None
    if params['operation'] != 'read_web' or observed.get('requested_url') != params['url']:
        return None
    snapshot = observed.get('snapshot_id')
    if snapshot is not None and (not isinstance(snapshot, str) or re.fullmatch(r'[a-f0-9]{64}', snapshot) is None):
        return None
    if params.get('snapshot_id') is not None and params['snapshot_id'] != snapshot:
        return None
    if 'json_pointer' in params:
        return _web_record_progress(params, observed, snapshot)
    offset, total = observed.get('offset'), observed.get('total_characters')
    content, digest = observed.get('content'), observed.get('content_sha256')
    if (observed.get('offset_unit') != 'characters' or type(offset) is not int or type(total) is not int
            or not 0 <= offset <= total <= 2**63-1 or not isinstance(content, str)
            or len(content) != min(params.get('limit', 4000), total-offset)
            or not isinstance(digest, str) or re.fullmatch(r'[0-9a-f]{64}', digest) is None):
        return None
    end = offset + len(content)
    next_offset = end if end < total else None
    if ('next_offset' not in observed or observed['next_offset'] != next_offset
            or next_offset is not None and type(observed['next_offset']) is not int):
        return None
    # Reconstruct from the validated call, not an executable-looking page link.
    continuation = {k: v for k, v in params.items() if k not in {'find', 'refresh'}}
    continuation.update(offset=next_offset, limit=params.get('limit', 4000))
    if snapshot is not None:
        continuation['snapshot_id'] = snapshot
    return {'status': 'partial' if next_offset is not None else 'end_of_source',
            'operation': 'read_web', 'documentation_only': True, 'source_kind': 'untrusted_public_web',
            'snapshot_id': snapshot,
            'offset': offset, 'offset_unit': 'characters', 'characters_read': len(content),
            'total_characters': total, 'source_sha256': digest,
            'page_reaches_source_end': end == total, 'whole_source_in_page': offset == 0 and end == total,
            'next_offset': next_offset,
            'next_read': {'action': 'mini_task', 'parameters': continuation} if next_offset is not None else None,
            'code_executed': False, 'artifact_created': False}


def _web_record_progress(params, observed, snapshot):
    """Rebuild record cursors only from checked request/provenance metadata."""
    offset, total = observed.get('offset'), observed.get('total_records')
    rows, count, digest = observed.get('records'), observed.get('record_count'), observed.get('content_sha256')
    if (snapshot is None or observed.get('offset_unit') != 'records' or type(offset) is not int
            or type(total) is not int or not 0 <= offset <= total <= 2**63-1
            or offset != params.get('offset', 0) or not isinstance(rows, list) or type(count) is not int
            or count != len(rows) or not 0 <= count <= min(params.get('limit', 50), total-offset)
            or count == 0 and offset < total or observed.get('json_pointer') != params['json_pointer']
            or observed.get('fields') != params.get('fields') or not isinstance(digest, str)
            or re.fullmatch(r'[a-f0-9]{64}', digest) is None):
        return None
    try:
        characters = len(json.dumps(rows, ensure_ascii=False, separators=(',', ':'), allow_nan=False))
    except (ValueError, TypeError, RecursionError):
        return None
    if observed.get('characters_read') != characters:
        return None
    end = offset + count
    next_offset = end if end < total else None
    if ('next_offset' not in observed or observed['next_offset'] != next_offset
            or next_offset is not None and type(observed['next_offset']) is not int):
        return None
    continuation = {key: value for key, value in params.items() if key != 'refresh'}
    continuation.update(snapshot_id=snapshot, offset=next_offset, limit=params.get('limit', 50))
    return {'status': 'partial' if next_offset is not None else 'end_of_source',
            'operation': 'read_web', 'documentation_only': True, 'source_kind': 'untrusted_public_web',
            'snapshot_id': snapshot, 'source_sha256': digest, 'json_pointer': params['json_pointer'],
            'offset': offset, 'offset_unit': 'records', 'records_read': count, 'total_records': total,
            'characters_read': characters, 'page_reaches_source_end': end == total,
            'whole_source_in_page': offset == 0 and end == total, 'next_offset': next_offset,
            'next_read': {'action': 'mini_task', 'parameters': continuation} if next_offset is not None else None,
            'code_executed': False, 'artifact_created': False}


def _line_read_progress(call, observed):
    if observed.get('ok') is not True or observed.get('operation') != 'read_lines':
        return None
    try:
        params = validate_recorded_mini_task(call.get('parameters'))
    except (TypeError, ValueError):
        return None
    if (params['operation'] != 'read_lines' or observed.get('path') != params['path']
            or not _read_location_matches(params, observed)):
        return None
    start, limit = params.get('start_line', 1), params.get('limit', 80)
    rows, total = observed.get('lines'), observed.get('total_lines')
    digest = observed.get('content_sha256')
    character_offset = observed.get('character_offset')
    if (not isinstance(rows, list) or type(total) is not int or not 0 <= total < 2**63
            or not 1 <= start <= total+1 or len(rows) > limit
            or observed.get('offset_unit') != 'lines' or type(observed.get('start_line')) is not int
            or observed['start_line'] != start or not isinstance(digest, str)
            or type(character_offset) is not int or not start-1 <= character_offset < 2**63
            or start == 1 and character_offset != 0
            or re.fullmatch(r'[0-9a-f]{64}', digest) is None):
        return None
    if any(not isinstance(row, dict) or set(row) != {'line', 'text'}
           or type(row['line']) is not int or row['line'] != start+index
           or not isinstance(row['text'], str) for index, row in enumerate(rows)):
        return None
    end = start+len(rows)-1
    characters = sum(len(row['text']) for row in rows)
    character_limit = observed.get('page_character_limit', 5000)
    if type(character_limit) is not int or character_limit < 0:
        return None
    next_line = end+1 if end < total else None
    if (end > total or (not rows and start <= total) or character_limit and characters > character_limit
            or type(observed.get('end_line')) is not int or observed['end_line'] != end
            or type(observed.get('characters_read')) is not int or observed['characters_read'] != characters
            or 'next_line' not in observed or (next_line is None and observed['next_line'] is not None)
            or (next_line is not None and (type(observed['next_line']) is not int or observed['next_line'] != next_line))):
        return None
    if start == 1 and next_line is None and hashlib.sha256(''.join(row['text'] for row in rows).encode('utf8')).hexdigest() != digest:
        return None
    return {'status': 'partial' if next_line is not None else 'end_of_source',
            'operation': 'read_lines', 'documentation_only': False, 'source_kind': 'workspace_numbered_source',
            **workspace_file_location('work', params['path']),
            'offset': start, 'offset_unit': 'lines', 'start_line': start, 'end_line': end,
            'lines_read': len(rows), 'total_lines': total, 'characters_read': characters, 'source_sha256': digest,
            'character_offset': character_offset,
            'page_reaches_source_end': next_line is None, 'whole_source_in_page': start == 1 and next_line is None,
            'next_offset': next_line, 'next_read': ({'action': 'mini_task', 'parameters': {
                'operation': 'read_lines', 'path': params['path'], 'start_line': next_line, 'limit': limit}}
                if next_line is not None else None), 'code_executed': False, 'artifact_created': False}


def _source_execution_binding(call, observed):
    """Bind combined-run metadata to requested source and the saved input snapshot."""
    params = call.get('parameters') or {}
    try:
        params = validate_recorded_mini_task(params)
    except (TypeError, ValueError):
        return None
    operation, path = params['operation'], params.get('path')
    if operation not in COMBINED_RUN_OPERATIONS or observed.get('operation') != operation or observed.get('path') != path:
        return None
    preparation, before = observed.get('source_execution'), observed.get('before_manifest')
    if not isinstance(preparation, dict) or not isinstance(before, dict):
        return None
    if any(not isinstance(name, str) or not isinstance(value, str) or re.fullmatch(r'[0-9a-f]{64}', value) is None
           for name, value in before.items()):
        return None
    expected, saved_hash = params['expected_sha256'], preparation.get('source_sha256')
    saved = preparation.get('source_saved')
    if (preparation.get('source') != 'pandora.workspace_execution' or preparation.get('operation') != operation
            or preparation.get('path') != path or preparation.get('expected_sha256') != expected
            or preparation.get('before_sha256') != before.get(path)
            or (expected == 'new' and path in before) or (expected != 'new' and before.get(path) != expected)
            or not isinstance(saved_hash, str) or re.fullmatch(r'[0-9a-f]{64}', saved_hash) is None
            or type(saved) is not bool
            or preparation.get('status') != ('saved_for_execution' if saved else 'candidate_only')):
        return None
    if operation == 'execute_code' and saved_hash != hashlib.sha256(params['content'].encode('utf8')).hexdigest():
        return None
    candidate = {**before, path: saved_hash}
    if saved and observed.get('execution_input_manifest') != candidate:
        return None
    return dict(preparation), candidate, candidate if saved else {}


def missing_source_evidence(params, observed):
    """Use the failed request's own file manifest, never guess or run a substitute."""
    try:
        params = validate_mini_task(params)
    except (ValueError, TypeError):
        return None
    path = params.get('path')
    files = observed.get('before_manifest')
    if (params['operation'] not in {'run_python', 'run_blender', 'run_script'}
            or observed.get('operation') != params['operation'] or observed.get('path') != path
            or observed.get('ok') is not False or observed.get('error_type') != 'FileNotFoundError'
            or observed.get('error') != path or observed.get('execution_started') is True
            or observed.get('exit_code') is not None or not isinstance(files, dict) or path in files):
        return None
    candidates = []
    for name, digest in files.items():
        if (isinstance(name, str) and name.rsplit('/', 1)[-1] == path.rsplit('/', 1)[-1]
                and isinstance(digest, str) and re.fullmatch(r'[0-9a-f]{64}', digest)):
            try: validate_mini_task({'operation': 'read', 'path': name})
            except ValueError: continue
            candidates.append(name)
    return {'requested_path': path, 'source_saved': False, 'candidate_paths': sorted(candidates)[:4],
            'next_read': {'action': 'mini_task', 'parameters':
                {'operation': 'read', 'path': candidates[0]} if len(candidates) == 1 else {'operation': 'list'}},
            'recovery': ('The requested script is absent from the saved /work source inventory; no Blender/Python execution started. '
                'Inspect an observed matching file or list saved source paths. If the requested design source has not been created, '
                'author and save/run the complete source with execute_code and expected_sha256=new. '
                'Do not repeatedly read, edit or run the missing filename. Paths are relative to /work: '
                'work/name.py means a real nested work folder, not the workspace root. '
                'Use a source path returned by list/write; never invent a successful repair.')}


def unchanged_source_recovery(params, observed):
    """Reconstruct bounded choices from an actual unchanged-source rejection."""
    try:
        params = validate_mini_task(params)
    except (TypeError, ValueError):
        return None
    operation, path = params['operation'], params.get('path')
    edit, before, after = (observed.get(key) for key in ('source_edit', 'before_manifest', 'after_manifest'))
    if (operation not in {'edit', 'replace_lines', 'replace_lines_and_run'}
            or observed.get('operation') != operation or observed.get('path') != path
            or observed.get('ok') is not False or observed.get('error_type') != 'SourceEditError'
            or observed.get('execution_started') is True or observed.get('execution_attempted') is True
            or observed.get('exit_code') is not None or not isinstance(edit, dict)
            or edit.get('source') != 'pandora.workspace_edits' or edit.get('status') != 'rejected'
            or edit.get('reason') != 'unchanged_source' or edit.get('workspace_changed') is not False
            or not isinstance(before, dict) or before != after
            or not isinstance(before.get(path), str) or re.fullmatch(r'[0-9a-f]{64}', before[path]) is None
            or edit.get('content_sha256') != before[path]
            or observed.get('data_before') != observed.get('data_after')
            or ('expected_sha256' in params and params['expected_sha256'] != before[path])):
        return None
    recovery = {'source': 'pandora.workspace_edits', 'reason': 'unchanged_source',
        'path': path, 'source_sha256': before[path], 'workspace_changed': False,
        'execution_started': False, 'next_read': {'action': 'mini_task', 'parameters': {
            'operation': 'read_lines', 'path': path, 'start_line': max(1, params.get('start_line', 1)-3), 'limit': 80}}}
    if operation == 'replace_lines_and_run':
        recovery['next_run'] = {'action': 'mini_task', 'parameters': {
            'operation': 'run_script', 'path': path,
            **{key: params[key] for key in ('args', 'timeout_seconds') if key in params}}}
    return recovery


def editable_scene_evidence(params, observed):
    """Keep a fixed-runner checkpoint distinct from arbitrary printed filenames."""
    scene = observed.get('editable_scene')
    if (not isinstance(scene, dict) or scene.get('correctness_verified') is not False
            or params.get('operation') != observed.get('operation')
            or observed.get('operation') not in RUN_OPERATIONS
            or observed.get('resolved_operation') != 'run_blender'):
        return None
    status = scene.get('status')
    if status == 'not_requested' and not params.get('scene_output') and scene.get('reopened') is False:
        return {'status': status, 'reopened': False, 'correctness_verified': False,
            'recovery': 'No fixed-runner scene checkpoint was requested. Inspect actual outputs; for a Blender '
                        'build needing further mesh edits, run with a new scene_output .blend path. PNG/STL output is not a saved scene.'}
    if status not in {'failed', 'saved_reopened'} or scene.get('path') != params.get('scene_output'):
        return None
    try:
        params = validate_mini_task(params)
    except (TypeError, ValueError):
        return None
    if 'scene_output' not in params or scene['path'] != params['scene_output']:
        return None
    if status == 'failed' and scene.get('reopened') is False:
        return {'status': status, 'path': scene['path'], 'reopened': False, 'correctness_verified': False,
            'diagnostic': str(scene.get('error') or observed.get('error') or observed.get('failure') or '')[:600],
            'recovery': 'The requested editable scene was not confirmed. Inspect the failure, repair its cause '
                        'and rerun with an unused scene_output path; do not treat this path as an editable build.'}
    preflight = observed.get('runtime_preflight') or {}
    source_hash = preflight.get('source_sha256')
    manifest = observed.get('verified_inputs') or observed.get('execution_input_manifest') or {}
    if (scene.get('source') != 'pandora.blender_scene_save' or scene.get('reopened') is not True
            or scene.get('new_revision') is not True or scene.get('area') != 'data'
            or observed.get('ok') is not True or observed.get('exit_code') != 0
            or observed.get('execution_started') is not True
            or preflight.get('source') != 'pandora.workspace_source' or preflight.get('status') != 'ready'
            or preflight.get('path') != params.get('path') or scene.get('source_sha256') != source_hash
            or not isinstance(source_hash, str) or re.fullmatch('[0-9a-f]{64}', source_hash) is None
            or not isinstance(manifest, dict) or manifest.get(params.get('path')) != source_hash
            or not isinstance(scene.get('sha256'), str) or re.fullmatch('[0-9a-f]{64}', scene['sha256']) is None
            or type(scene.get('bytes')) is not int or scene['bytes'] <= 0):
        return None
    evidence = {key: scene[key] for key in ('source', 'status', 'path', 'area', 'sha256', 'bytes',
            'source_sha256', 'reopened', 'new_revision', 'correctness_verified')} | {
        'inspect': {'operation': 'blender_inspect', 'path': scene['path'], 'detail': 'summary', 'limit': 100},
        'meaning': 'Independently reopened final-scene checkpoint of this execution. Render correspondence, '
                   'external dependencies, design quality and geometry checks remain unverified.'}
    summary = scene.get('scene_summary') if isinstance(scene.get('scene_summary'), dict) else {}
    meshes = [row for row in summary.get('meshes') or [] if isinstance(row, dict)
              and type(row.get('vertices')) is int and isinstance(row.get('name'), str)][:12]
    if meshes:
        evidence['meshes'] = [{key: row[key] for key in ('name', 'vertices', 'faces', 'dimensions') if key in row}
                              for row in meshes]
    empty = [str(name)[:60] for name in summary.get('empty_meshes') or [] if isinstance(name, str)][:12]
    if empty:
        evidence['empty_meshes'] = empty
        evidence['warning'] = ('These meshes have no vertices in the saved scene, so exports and renders of them are '
                               'empty: ' + ', '.join(empty) + '. Repair the step that removed their geometry before building on it.')
    return evidence


def _camera_brief(value):
    """Bounded observed Camera datablock fields, never scene-authored custom claims."""
    if not isinstance(value, dict):
        return {}
    result = {key: value[key] for key in ('lens', 'sensor_width', 'sensor_height',
              'ortho_scale', 'clip_start', 'clip_end', 'shift_x', 'shift_y')
              if type(value.get(key)) in (float, int) and math.isfinite(value[key])}
    for key in ('type', 'sensor_fit'):
        if isinstance(value.get(key), str):
            result[key] = value[key][:32]
    return result


def _object_brief(index, obj):
    """Compact identity and size of one inspected object; survives when full details are cut."""
    row = {'index': index, 'name': str(obj.get('name', ''))[:60], 'type': obj.get('type'),
           'object_id': obj.get('object_id')}
    for key in ('object_ref', 'modifier_count', 'material_count', 'hidden_render'):
        if key in obj:
            row[key] = obj[key]
    if isinstance(obj.get('dimensions'), list):
        row['dimensions'] = [round(float(v), 2) for v in obj['dimensions'][:3] if isinstance(v, (int, float))]
    mesh = obj.get('mesh')
    if isinstance(mesh, dict) and type(mesh.get('vertices')) is int:
        row['vertices'] = mesh['vertices']
    if obj.get('modifiers'):
        row['modifiers'] = [str(m.get('name'))[:40] for m in obj['modifiers'][:6] if isinstance(m, dict)]
    if obj.get('type') == 'CAMERA' and (camera := _camera_brief(obj.get('camera'))):
        row['camera'] = camera
    return row


def _project_read_hint(outcome, mode, **page):
    """Only issue validated read suggestions for an observed run."""
    params = {'operation': 'project', 'payload': json.dumps(
        {'mode': mode, 'run_id': outcome['run']['run_id'], **page}, separators=(',', ':'))}
    try:
        outcome['recovery_read'] = {'action': 'mini_task', 'parameters': validate_mini_task(params)}
    except (ValueError, TypeError):
        pass


def _project_failure(call, observed, outcome):
    """Distinguish a failed command from a successful read of its output."""
    from .project_contract import validate_project
    from .project_diagnostics import failed_log_review
    from .workspace_progress import coding_project_observation
    data = observed.get('result') or {}
    run = outcome['run']
    if not run.get('run_id'):
        # A rejected launch never created a process. Its saved preflight is
        # the evidence to use instead of looking for output from a prior run.
        if data.get('error') == 'ProjectRevisionConflict':
            outcome.update(execution_started=False, note='Launch refused before execution.',
                           recovery='List the same project. Set expected_revision to project.revision.')
            return
        preflight = data.get('preflight')
        if (data.get('error') == 'project_preflight' and data.get('code_executed') is False
                and isinstance(preflight, dict) and preflight.get('source') == 'pandora.project_runtime'):
            outcome.update(execution_started=False,
                note='Launch blocked before execution. No run logs exist for this attempt.',
                recovery='Use the preflight findings to resolve the missing input or reference before launching again.')
        return
    # Keep uncertainty distinct. Never repeat an input, launch or edit.
    if data.get('uncertain'):
        outcome['recovery'] = 'Input may have reached the window. Check status and observe before choosing another action.'
        check = ('logs' if run.get('state') in {'failed', 'lost', 'timeout', 'exited'} else
                 'observe' if (run.get('display') or {}).get('ready') else 'status')
        _project_read_hint(outcome, check)
        return
    if run.get('state') not in {'failed', 'lost', 'timeout', 'exited'}:
        outcome['recovery'] = 'Check this run’s status, display readiness and input owner.'
        _project_read_hint(outcome, 'status')
        return
    # Require the same validated VM envelope, session, run, revision and
    # request binding as the durable execution history. No output parsing
    # can turn a failed read or a mismatched receipt into a successful read.
    receipt = {'type': 'completed_tool_observation', 'ok': observed.get('ok'), 'call': call, 'outcome': outcome}
    record = coding_project_observation(receipt, {'result': observed})
    mode = (record or {}).get('mode')
    if mode in ('logs', 'status'):
        if mode == 'logs':
            payload = validate_project(json.loads(call['parameters']['payload']))
            review = failed_log_review(payload, data.get('logs'))
            if not review:
                outcome['recovery'] = 'The log page does not match its requested range. Check the saved receipt.'
                return
            outcome.update(status='inspection_completed', run_failed=True,
                inspection={'mode': mode, **review},
                note='Run failed. Log page received. Reuse this evidence to address the cause and verify a revised run.')
            if review['state'] == 'more_output':
                _project_read_hint(outcome, 'logs', offset=review['next_offset'])
            return
        outcome.update(status='inspection_completed', run_failed=True, inspection={'mode': mode},
                       note='Status received. The run failed.')
    outcome['recovery'] = 'Use this run’s saved diagnostic. Read logs only if evidence is missing.'
    _project_read_hint(outcome, 'logs')


def task_outcome(call, observed):
    if not isinstance(call, dict) or call.get('action') != 'mini_task' or not isinstance(observed, dict):
        return None
    if observed.get('execution_scope') == 'operator_file_hold' and observed.get('execution_started') is False:
        return {'scope': 'operator_file_hold', 'status': 'blocked', 'operation': observed.get('operation'),
                'request_id': observed.get('request_id'), 'execution_started': False,
                'workspace_changed': False, 'correctness_verified': False, 'review_required': True,
                'recovery': observed.get('error')}
    if (call.get('parameters') or {}).get('operation') in {'research', 'market_research'}:
        from .research_tools import research_outcome
        outcome = research_outcome(call, observed)
        if outcome is not None:
            return outcome
    from .design_prerequisites import prerequisite_outcome
    prerequisite = prerequisite_outcome(call, observed)
    if prerequisite is not None:
        return prerequisite
    failed = observed.get('ok') is not True or (observed.get('operation') in RUN_OPERATIONS and observed.get('exit_code') != 0)
    outcome = {'status': 'execution_failed' if failed else 'execution_completed',
            'scope': 'mini_vm_workspace', 'correctness_verified': False,
            'operation': observed.get('operation'), 'exit_code': observed.get('exit_code'),
            'request_id': observed.get('request_id')}
    outcome.update(_workspace_read_evidence(call, observed))
    if observed.get('operation') == 'project':
        from .project_preflight import startup_observation
        result = observed.get('result') or {}
        project, run = result.get('project') or {}, result.get('run') or {}
        outcome.update(scope='isolated_vm_project',
            project={key: project[key] for key in ('project_path', 'revision') if key in project},
            run={key: run[key] for key in ('run_id', 'state', 'runtime', 'exit_code', 'revision', 'build_id',
                                          'input_owner', 'display', 'error', 'reused') if key in run},
            note='Use same-revision evidence. Only check missing status, output or behavior before claiming success.')
        if facts := startup_observation(run):
            outcome['run']['startup_observation'] = facts
        if isinstance(result.get('active_runs'), list) and project.get('revision'):
            outcome['active_runs'] = [
                {**{key: item[key] for key in ('run_id', 'runtime', 'state', 'revision') if key in item},
                 'native': (item.get('preview') or {}).get('kind') == 'native',
                 'matches_observed_source': item.get('revision') == project['revision']}
                for item in result['active_runs'] if isinstance(item, dict) and item.get('run_id')
                and item.get('project_path') == project.get('project_path')]
        for key in ('frame', 'executed', 'uncertain', 'message'):
            if key in result:
                outcome[key] = result[key]
        if result.get('frame'):
            outcome['note'] = 'Review the saved frame with review_artifact. Delivered input alone does not prove the result.'
        if isinstance(result.get('test'), dict):
            test = result['test']
            outcome['test'] = {key: test[key] for key in ('id', 'steps', 'status', 'replay_available') if key in test}
            outcome['note'] = ('Use the recorded frames to verify behavior. Controller metrics and input delivery '
                               'are observations only. Never replay an uncertain input.')
        if failed or result.get('ok') is False or result.get('uncertain'):
            outcome['status'] = 'execution_failed'
        elif run.get('state') in {'starting', 'running'}:
            outcome['status'] = 'execution_running'
        elif run.get('state') in {'failed', 'lost', 'timeout'} or (
                type(run.get('exit_code')) is int and run['exit_code'] != 0 and run.get('state') != 'stopped'):
            outcome['status'] = 'execution_failed'
        if outcome['status'] == 'execution_failed':
            _project_failure(call, observed, outcome)
    if observed.get('operation') == 'action_sequence':
        result = observed.get('result') or {}
        if result.get('status') == 'preview' and observed.get('execution_scope') == 'sequence_preview':
            fields = ('status', 'total_steps', 'completed_steps', 'remaining_steps', 'first_binding_step', 'projection')
            outcome.update(status='sequence_preview', scope='sequence_preview', execution_started=False,
                           sequence={key: result[key] for key in fields if key in result},
                           note='Historical projection only. No step ran, no journal was created and no result was verified.')
            return outcome
        outcome.update(scope='existing_workspace_operations', sequence={key: result[key] for key in
            ('id', 'status', 'next_index', 'total_steps', 'completed_steps', 'remaining_steps', 'next_checkpoint',
             'next_call', 'read_receipts', 'checkpoint_result', 'checkpoint_reason', 'receipt_check',
             'continuation_blocked', 'deduplicated', 'executed_this_call', 'error', 'steps', 'next_offset') if key in result},
            note='Execution receipts only; a checkpoint or completed sequence does not verify the whole project. '
                 'Inspect a failed or uncertain step before choosing a revised sequence. Completed steps are not replayed.')
        # A successful invocation can still have a guard that stopped the work.
        # A status read only describes that earlier attempt. It has no branch of its own.
        check = result.get('receipt_check')
        pending = isinstance(check, dict) and (
            result.get('status') != 'completed' or check.get('route') == 'stop')
        if not failed and (result.get('continuation_blocked') or pending):
            from .structured_json import _strict_loads
            try:
                request = _strict_loads(call['parameters']['payload'])
            except (KeyError, TypeError, ValueError, RecursionError):
                request = None
            if not (isinstance(request, dict) and request.get('mode') == 'status'
                    and request.get('id') == result.get('id') and result.get('id')):
                outcome.update(review_required=True,
                    note='Sequence paused. Inspect the recorded check before choosing any further action.')
    if str(observed.get('operation','')).startswith('design_'):
        result = observed.get('result') or {}
        outcome.update(scope='local_project_design_history',
                       design_status='failed' if failed else result.get('status','saved_or_read'),
                       project=observed.get('project'))
        outcome['design'] = {k:result[k] for k in ('queue_id','image_id','active_image_id','total_images','next_offset') if k in result}
        if isinstance(result.get('image'),dict):
            outcome['design'].update(image_id=result['image'].get('id'),kind=result['image'].get('kind'))
        if isinstance(result.get('review'),dict):
            outcome['design']['visual_summary'] = result['review'].get('summary','')[:800]
        outcome['note']='Concept requests may be pending. Image history and model critique do not prove CAD execution or correctness.'
    elif str(observed.get('operation', '')).startswith('improvement_'):
        record = observed.get('experiment') or {}
        outcome.update(scope='sandbox_improvement_experiment',
                       experiment={key: record[key] for key in ('id', 'status', 'goal') if key in record},
                       source_changed=bool(observed.get('workspace_effects')),
                       note='Comparison evidence covers the recorded checks only; inspect the experiment for scope and limitations.')
        evaluation = record.get('evaluation')
        if isinstance(evaluation, dict):
            outcome['experiment']['evaluation'] = {key: evaluation[key] for key in
                ('eligible', 'candidate_passes', 'baseline_failures', 'findings', 'evaluated_at') if key in evaluation}
    read_progress = (_text_read_progress(call, observed) or _line_read_progress(call, observed)
                     or _web_read_progress(call, observed))
    if read_progress is not None:
        outcome['read_progress'] = read_progress
    if observed.get('operation') in {'write', 'append', 'edit', 'replace_lines'} | COMBINED_RUN_OPERATIONS:
        check = observed.get('syntax_check')
        if (isinstance(check, dict) and check.get('source') == 'pandora.workspace_source'
                and check.get('origin') == 'candidate_source' and check.get('path') == observed.get('path')):
            outcome['candidate_syntax'] = check
            outcome['candidate_committed'] = observed.get('ok') is True
        edit = observed.get('source_edit')
        if isinstance(edit, dict) and edit.get('source') == 'pandora.workspace_edits':
            outcome['source_edit'] = edit
    if observed.get('operation') == 'review_artifact':
        from .workspace_run_history import rejected_review
        outcome.update(scope='read_only_visual_review', judgment_verified=False)
        if failed and rejected_review(call, observed):
            outcome.update(status='review_unavailable', review_error='report_format',
                           note='The report was rejected. No defect was established. Reuse the saved image.')
        if isinstance(observed.get('scene_identity'), dict):
            outcome['scene_identity'] = observed['scene_identity']
        artifact = observed.get('artifact')
        if isinstance(artifact, dict):
            outcome['reviewed_image_sha256'] = artifact.get('sha256')
    elif observed.get('operation') in {'blender_inspect', 'blender_edit', 'blender_preview'}:
        outcome.update(scene_operation=True, correctness_verified=False,
            scene_summary={key: (observed.get('scene_tool') or {}).get(key) for key in
                ('source', 'operation', 'path', 'source_sha256', 'output_path', 'output_sha256', 'total_objects', 'offset', 'next_offset',
                 'detail', 'inspection_scope', 'requested_limit', 'returned_count', 'page_complete', 'inventory_complete',
                 'detailed_object_ids', 'object_id_scope', 'resolved_object_refs', 'requested_object_id', 'resolved_object_id')
                + (('scene_total_objects', 'object_index') if 'object_index' in (observed.get('scene_tool') or {}) else ())},
            outputs=observed.get('outputs', []),
            source_sha256=observed.get('source_sha256'), scene_modified=observed.get('scene_modified'),
            next_offset=observed.get('next_offset'), follow_up_required=True,
            note='Observed scene inspection/edit/preview only; this is not visual acceptance or geometry verification.')
        identity = (observed.get('scene_tool') or {}).get('scene_identity', observed.get('scene_identity'))
        if isinstance(identity, dict):
            outcome['scene_identity'] = identity
        if observed.get('operation') == 'blender_inspect':
            if isinstance(observed.get('source_geometry'), dict):
                outcome['source_geometry'] = observed['source_geometry']
            params = call.get('parameters') or {}
            scene = observed.get('scene_tool') or {}
            if isinstance(scene.get('camera_check'), dict):
                outcome['camera_check'] = scene['camera_check']
            total, position = scene.get('scene_total_objects'), scene.get('object_index')
            complete = (observed.get('ok') is True and scene.get('offset') == 0
                        and type(scene.get('total_objects')) is int
                        and len(scene.get('objects', [])) == scene['total_objects']
                        and 'next_offset' in scene and scene['next_offset'] is None
                        and (not params.get('object_id') or total == 1))
            outcome['all_objects_inspected'] = complete
            outcome['inventory_complete'] = complete
            outcome['inspection_scope'] = scene.get('inspection_scope', 'object_details')
            others = [index for index in range(total) if index != position] if (
                type(total) is int and type(position) is int) else []
            name = ((scene.get('objects') or [{}])[0] or {}).get('name')
            outcome['inspection_guidance'] = (
                'The saved scene object inventory is complete at this hash. Use the observed object IDs/properties '
                '(never a file sha256; outcome.object_list keeps every ID even when the full details are cut) '
                'to choose a targeted change for an unresolved review issue, then save and preview the revision. '
                'Read extra vertex/property detail only for a specific missing fact. Inspection alone does not '
                'resolve a visual finding or verify the design.' if complete else
                (f'This by-ID page shows only object {name!r}, object {position + 1} of {total} in name order; its '
                 'total_objects and next_offset count this one object, not the scene. To see the others, call '
                 'blender_inspect without object_id at offset=0 with detail=summary and limit=100 if needed; outcome.object_list '
                 'then lists every object. '
                 'object_id values come only from inspected objects, never from a file sha256.') if others else
                ('This by-ID page shows only the requested object, so its total_objects and next_offset count that '
                 'one object, not the scene. To see other objects, call blender_inspect without object_id and page '
                 'with detail=summary, offset=0 and limit=100 if needed.') if params.get('object_id') else
                'Use next_page only if remaining objects are relevant. Reuse saved pages at the same scene hash; '
                'request object/vertex detail only for information still needed to choose an edit.'
                if type(observed.get('next_offset')) is int else
                (f"This is the last page (from offset {scene.get('offset')}). The saved scene_inventory merges every "
                 'page at this scene hash with object names and IDs; read missing offsets only when needed, and '
                 'request object/vertex detail only for information still needed to choose an edit.'))
            outcome['inspection_guidance'] += (
                ' A summary is an object index, not a geometry check. Reuse its object_ref short handles or canonical '
                'object_ids only for this exact scene; edits require expected_sha256. Read full details only for '
                'objects relevant to the next operation, not every object.')
            first = position if params.get('object_id') and type(position) is int else (
                scene.get('offset') if type(scene.get('offset')) is int else 0)
            outcome['object_list'] = [_object_brief(first + step, obj) for step, obj in
                                      enumerate((scene.get('objects') or [])[:100]) if isinstance(obj, dict)]
            if type(observed.get('next_offset')) is int:
                outcome['next_page'] = {'action': 'mini_task', 'parameters': dict(params, offset=observed['next_offset'])}
            elif others:
                outcome['next_page'] = {'action': 'mini_task', 'parameters': {
                    'operation': 'blender_inspect', 'path': params.get('path'), 'detail': 'summary', 'offset': 0, 'limit': 100}}
    elif str(observed.get('operation', '')).startswith('document_'):
        if failed and observed.get('failure_stage') == 'document_preflight':
            from .document_contract import DOCUMENT_RECOVERY
            try:
                requested = validate_mini_task(call.get('parameters'))
            except (TypeError, ValueError):
                requested = {}
            check = observed.get('document_preflight')
            if (requested.get('operation') in {'document_build', 'document_template', 'document_inspect'}
                    and isinstance(check, dict) and check.get('source') == 'pandora.documents'
                    and check.get('operation') == observed.get('operation') == requested.get('operation')
                    and check.get('path') == observed.get('path') == requested.get('path')
                    and observed.get('ok') is False and observed.get('execution_started') is False
                    and observed.get('artifact_created') is False and observed.get('code_executed') is False
                    and observed.get('before_manifest') == observed.get('after_manifest')
                    and observed.get('data_before') == observed.get('data_after')
                    and isinstance(check.get('status'), str) and check['status'] in DOCUMENT_RECOVERY):
                # Use local guidance only. Never forward a suggested action from a VM receipt.
                outcome.update(execution_started=False, artifact_created=False,
                    document_preflight={key: check[key] for key in ('operation', 'path', 'status')},
                    diagnostic=str(observed.get('error', ''))[:400], recovery=DOCUMENT_RECOVERY[check['status']])
                return outcome
        doc = observed.get('document_tool') if isinstance(observed.get('document_tool'), dict) else {}
        outcome['document'] = {k: doc[k] for k in ('operation', 'output', 'format', 'artifacts', 'manifest_path',
            'page_count', 'next_offset', 'calculation_verified', 'formula_results_verified') if k in doc}
        outcome['document'].update({k: observed[k] for k in ('inspection', 'reopened', 'evidence', 'calculation_verified') if k in observed})
        outcome['follow_up_required'] = observed.get('operation') in {'document_template', 'document_build', 'document_edit', 'document_calculate', 'document_render'}
        outcome['inspection_guidance'] = ('Saved-file readback and calculation receipts concern the current file bytes. '
            'Inspect required pages/records and real rendered previews; they do not automatically verify facts, formulas against the brief, or visual quality. '
            'Reuse unchanged source/data and fetch only the needed document_help topic; ordinary checks can be chained with action_sequence.')
    elif observed.get('operation') in {'browser_test','geometry_check','verify_project'}:
        outcome['verification']={k:observed.get(k) for k in ('operation','passed','path','area','completion_verified','verification_scope','findings','errors','evidence','check_activities','screenshot','limits') if k in observed}
        if observed.get('operation') == 'browser_test' and isinstance(observed.get('test'), dict):
            test = observed['test']
            outcome['verification']['test'] = {key:test[key] for key in
                ('status','steps','inputs','metrics','replay','same_pixels') if key in test}
            outcome['verification']['test']['frames'] = [
                {k:f[k] for k in ('step','path') if k in f} for f in test.get('frames', [])[:4]]
        outcome['follow_up_required']=observed.get('passed') is not True
    elif observed.get('operation') == 'audit_project':
        outcome.update(scope='read_only_vm_project_audit', audit={key: observed.get(key) for key in
            ('area', 'path', 'checks_passed', 'complete', 'findings', 'finding_count', 'findings_truncated', 'next_offset', 'inventory_complete',
             'runtime_tests_executed', 'visual_review_performed', 'next_step')})
        outcome['follow_up_required'] = True
        outcome['recovery'] = ('This audit read saved files only; it did not execute tests or verify the project. '
            'Resolve concrete findings, finish paged or skipped inspections, execute the relevant tests/geometry checks '
            'and inspect the actual preview before closing the task. A successful audit call is not a passed project.')
    elif observed.get('operation') in {'web_search', 'read_web'}:
        outcome.update(scope='public_web_read', source_trust='untrusted_public_web',
                       source_url=observed.get('url'), source_sha256=observed.get('source_sha256'),
                       retrieved_at=observed.get('fetched_at'))
        if failed:
            if isinstance(observed.get('web_error'), dict):
                outcome['web_error'] = dict(observed['web_error'])
                if observed.get('snapshot_id'):
                    outcome['snapshot_id'] = observed['snapshot_id']
            if observed.get('status') in {'blocked', 'cooldown'}:
                outcome['web_access'] = {key: observed[key] for key in (
                    'status', 'reason', 'origin', 'http_status', 'retry_after_seconds',
                    'requires_operator', 'retry_action') if key in observed}
    elif observed.get('operation') in {'cad_api', 'blender_api'}:
        params = call.get('parameters') or {}
        api_operation = observed['operation']
        if (read_progress is not None and read_progress['operation'] == api_operation
                and params.get('operation') == api_operation
                and observed.get('source') == 'pandora.installed_' + api_operation
                and observed.get('symbol') == params.get('symbol')
                and observed.get('origin') == 'agent_selected_' + api_operation and observed.get('agent_selected') is True
                and (api_operation != 'blender_api' or observed.get('scene_modified') is False)
                and observed.get('user_code_executed') is False and observed.get('artifact_created') is False):
            outcome['api_documentation'] = {key: observed[key] for key in (
                'source', 'symbol', 'cadquery_version', 'blender_version', 'exists', 'kind', 'signature', 'signature_source',
                'origin', 'agent_selected', 'content', 'content_sha256', 'offset', 'next_offset', 'total_characters',
                'user_code_executed', 'artifact_created', 'scene_modified') if key in observed}
    elif observed.get('operation') == 'import_asset':
        outcome.update(scope='mini_vm_asset_import', path=observed.get('path'),
                       source_sha256=observed.get('sha256'), bytes=observed.get('bytes'),
                       extracted=False, executed=False)
    params = call.get('parameters') or {}
    if (read_progress is not None and params.get('operation') == observed.get('operation') == 'cad_help'
            and params.get('offset', 0) == 0):
        from .cad_api_probe import valid_contract
        api = observed.get('installed_api_evidence')
        if valid_contract(api, origin='host_cad_help_contract'):
            outcome['installed_api_evidence'] = api
    if (read_progress is not None and params.get('operation') == observed.get('operation') == 'blender_help'
            and params.get('offset', 0) == 0):
        from .blender_api_probe import valid_contract
        api = observed.get('installed_blender_api_evidence')
        if valid_contract(api, origin='host_blender_help_contract'):
            outcome['installed_blender_api_evidence'] = api
    path, content = params.get('path'), params.get('content')
    if failed:
        outcome['diagnostic'] = str(observed.get('stderr') or observed.get('error') or observed.get('failure')
                                    or observed.get('error_type') or observed.get('stdout') or '')[-850:]
        recovery = observed.get('runtime_path_recovery')
        if isinstance(recovery, dict) and recovery.get('source') == 'pandora.workspace_runtime_path':
            outcome['runtime_path_recovery'] = recovery
    if observed.get('operation') in RUN_OPERATIONS:
        outcome['script'] = path
        scene = editable_scene_evidence(params, observed)
        if scene is not None:
            outcome['editable_scene'] = scene
        outcome['data_changed'] = observed.get('data_before') != observed.get('data_after')
        binding = _source_execution_binding(call, observed)
        if observed.get('operation') in COMBINED_RUN_OPERATIONS:
            preflight_manifest, execution_manifest = {}, {}
            outcome['execution_started'] = observed.get('execution_started') is True
            if binding is not None:
                outcome['source_execution'], preflight_manifest, execution_manifest = binding
        else:
            preflight_manifest = execution_manifest = observed.get('before_manifest') or {}
        if failed:
            # Keep the actual terminal error when the outer receipt preview
            # truncates a long stdout, source file or manifest before stderr.
            outcome['diagnostic'] = str(observed.get('stderr') or observed.get('error') or observed.get('failure')
                                        or observed.get('error_type') or observed.get('stdout') or '')[-850:]
            outcome['recovery'] = ('Reuse the diagnostic and unchanged source. Inspect missing evidence, correct the cause, '
                                   'rerun and verify outputs. Partial files may remain.')
            stderr = str(observed.get('stderr') or '')
            if 'export_artifacts' in stderr and 'UnicodeDecodeError' in stderr:
                outcome['recovery'] = ('The script wrote a non-text file (for example an STL, PNG, GLB or .blend) under /work. '
                    'Scripts run with /work as the current folder, so relative output paths land there, and /work keeps text '
                    'source only; this run\'s /work changes were not kept. Save binary outputs with an absolute /data path, '
                    'for example /data/project/<name>/model.stl, then run it again.')
        failure_source = observed.get('failure_source')
        if (failed and isinstance(failure_source, dict)
                and failure_source.get('source') == 'pandora.workspace_source'
                and failure_source.get('origin') == 'execution_input_snapshot'
                and isinstance(failure_source.get('path'), str)
                and isinstance(failure_source.get('source_sha256'), str)
                and execution_manifest.get(failure_source['path']) == failure_source['source_sha256']):
            outcome['failure_source'] = {key: failure_source[key] for key in (
                'source', 'status', 'path', 'line', 'source_sha256', 'origin',
                'location_source', 'exception_cause_verified', 'context') if key in failure_source}
        preflight = observed.get('runtime_preflight')
        if (isinstance(preflight, dict) and preflight.get('source') == 'pandora.workspace_source'
                and preflight.get('requested_operation') == params.get('operation') == observed.get('operation')
                and preflight.get('path') == path
                and isinstance(preflight.get('source_sha256'), str)
                and preflight_manifest.get(path) == preflight['source_sha256']):
            outcome['runtime_preflight'] = {key: preflight[key] for key in (
                'source', 'status', 'path', 'source_sha256', 'requested_operation', 'resolved_operation',
                'required_runtime', 'selected_runtime', 'available_runtimes', 'runtime_imports',
                'corrected_call', 'syntax_check', 'source_origin') if key in preflight}
            outcome['execution_started'] = observed.get('execution_started') is True
            if failed and preflight.get('required_runtime') == 'cad_python':
                from .cad_api_probe import error_lookup
                lookup = error_lookup(observed.get('stderr'))
                if lookup is not None and lookup == observed.get('api_lookup'):
                    outcome['api_lookup'] = lookup
                    from .cad_api_probe import valid_contract
                    api = observed.get('installed_api_evidence')
                    if (observed.get('execution_started') is True and preflight.get('status') == 'ready'
                            and observed.get('path') == path and observed.get('failure') != 'cancelled'
                            and valid_contract(api, origin='host_runtime_diagnostic', requested_symbol=lookup['symbol'])):
                        outcome['installed_api_evidence'] = api
                    outcome['recovery'] = ('Use the installed API signature/documentation evidence or cad_api to check the failing call. '
                        'Read the actual saved source, author a targeted compatible repair, execute it, and inspect the resulting files. '
                        'Documentation is not a source repair or successful execution.')
            if failed and preflight.get('required_runtime') == 'blender':
                from .blender_api_probe import error_lookup, valid_contract
                lookup = error_lookup(observed.get('stderr'))
                if lookup is not None and lookup == observed.get('blender_api_lookup'):
                    outcome['blender_api_lookup'] = lookup
                    api = observed.get('installed_blender_api_evidence')
                    if (observed.get('execution_started') is True and preflight.get('status') == 'ready'
                            and observed.get('path') == path and observed.get('failure') != 'cancelled'
                            and valid_contract(api, origin='host_blender_runtime_diagnostic', requested_symbol=lookup['symbol'])):
                        outcome['installed_blender_api_evidence'] = api
                    outcome['recovery'] = ('Read actual Blender API evidence or blender_api and the numbered current source. '
                        'Repair the actual failing call, preserve helper definitions, rerun and inspect saved geometry.')
            if preflight.get('status') == 'runtime_mismatch':
                outcome['recovery'] = ('The saved source was not executed in the wrong runtime. '
                    'Review its actual imports and the available runtimes; corrected_call, when present, '
                    'uses the matching installed runner for this same saved source. No source edit is required merely to change runners.')
            elif preflight.get('status') == 'syntax_error':
                outcome['recovery'] = (('The candidate was not saved or executed. ' if binding and not binding[0]['source_saved'] else 'No script executed. ')
                    + 'Use the syntax_check path/hash/line/column and exact context to repair the actual syntax; '
                    'do not reinterpret it as a missing package.')
    blender_run = (params.get('operation') == observed.get('operation') == 'run_blender'
                   or outcome.get('runtime_preflight', {}).get('selected_runtime') == 'blender')
    if (failed and observed.get('operation') in RUN_OPERATIONS
            and observed.get('exit_code') in {-24, 152} and type(params.get('timeout_seconds')) is int):
        outcome['execution_limit'] = {'source': 'pandora.runtime_exit_diagnostic',
            'exit_code': observed['exit_code'], 'possible_signal': 'SIGXCPU',
            'requested_timeout_seconds': params['timeout_seconds'], 'cause_verified': False}
        outcome['recovery'] = (
            'The exit status is consistent with SIGXCPU (CPU-time limit); it does not by itself prove that cause. '
            'Earlier runners also applied timeout_seconds to aggregate CPU time, which can expire before elapsed '
            'time in a multithreaded render. Current runners have no CPU-time or elapsed-time cutoff. Check execution '
            'limits before rewriting working source or geometry; EGL warnings alone do not establish the cause. '
            'A successful rerun and actual output are still required.')
    if failed and blender_run and re.search(
            r'Cannot open (?:file )?[\"\']?/work/[^\r\n]*\.blend@?[\"\']? for writing',
            str(observed.get('stderr') or ''), re.I):
        outcome['recovery'] = (
            'Blender reported a raw save under /work. Tool scene_output is /data-relative, but Python file APIs '
            'resolve relative paths under /work. With scene_output the runner saves after successful completion; '
            'remove the redundant failing save, or use an absolute /data output path and create its parent. '
            'Keep the existing input geometry, rerun the repaired source, and verify the actual saved revision.')
    if blender_run and observed.get('execution_started') is not False and not params.get('scene_input'):
        # A fresh process never inherits the scene from a preceding inspect/run.
        # Python may load it explicitly, so absence of a runner input is a fact,
        # not proof that the scene or requested object is missing from disk.
        outcome['scene_lifecycle'] = {
            'runner_scene_input_requested': False,
            'script_scene_loading_observed': False,
            'meaning': 'Each Blender run starts a new process. No scene_input was requested; '
                       'scene loading inside Python is not established by this receipt.',
            'recovery': 'For work on an existing saved scene, use its observed path and hash as '
                        'scene_input and expected_scene_sha256, or explicitly open it in the script. '
                        'A missing object in a fresh process does not establish deletion from the saved file. '
                        'Use the current saved-scene evidence; do not rebuild geometry to recover process state.'}
    if (not failed and params.get('operation') == observed.get('operation') == 'write'
            and isinstance(path, str) and path == observed.get('path')
            and PurePosixPath(path).name.lower() == 'index.html' and isinstance(content, str)
            and (observed.get('after_manifest') or {}).get(path) == hashlib.sha256(content.encode('utf-8')).hexdigest()):
        outcome['local_site_preview'] = {'workspace': 'Harley’s workspace', 'area': '/work',
                                         'path': path, 'open_with': 'VM Files → Open site preview'}
    missing = missing_source_evidence(params, observed)
    if missing is not None:
        outcome.update(execution_started=False, missing_source=missing, recovery=missing['recovery'],
                       diagnostic='Source file was not saved at /work/' + missing['requested_path'] +
                       '. No execution started. Inspect saved source paths or create the requested script first.')
    unchanged = unchanged_source_recovery(params, observed)
    if unchanged is not None:
        outcome.update(status='source_edit_rejected', execution_started=False, source_recovery=unchanged,
            recovery=('The proposed replacement is identical to the saved source; no file changed and no code ran. '
                'This is not a runtime failure. Inspect the saved lines and make a real change if needed. '
                'If the saved code already expresses the intended change, select next_run when offered to execute it unchanged. '
                'Do not repeat the same replacement or claim the code was tested.'))
    return outcome
