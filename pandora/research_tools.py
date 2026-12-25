"""Lazy, on-demand research tools; no scheduler, model calls or extra authority."""
import json
import math
from time import monotonic
import uuid


RESEARCH_UPDATE_MODES = frozenset({'create', 'upsert', 'assess', 'rank', 'publish', 'cost',
                                 'screen', 'sensitivity', 'forecast', 'resolve', 'calibration'})


def research_updates(operation, mode):
    return (operation == 'research' and mode in RESEARCH_UPDATE_MODES
            or operation == 'market_research' and mode == 'capture')


def research_permissions(policy, *, invocation_source='autonomous'):
    """Share current save permission between execution and capability guidance."""
    reason = None
    if policy is not None:
        if not getattr(policy, 'allow_learning', False):
            reason = ('Research updates are disabled because Adapt own memory '
                      '(reflection_allow_learning) is off.')
        elif invocation_source == 'autonomous' and not getattr(policy, 'allow_research', True):
            reason = ('Autonomous research updates are disabled because Save task research '
                      '(reflection_allow_research) is off.')
    return {'updates_enabled': None if policy is None else reason is None,
            'update_block_reason': reason,
            'guidance': ((reason + ' Read existing research or public market data; do not retry saves '
                          'until the owner changes the setting. ') if reason else '') +
                        'Task research saves use Adapt own memory and, for autonomous work, Save task research. '
                        'Read knowledge bridge is a separate optional read-only source and is not required. '
                        'Host-identified user requests may save with Save task research off, but never with '
                        'Adapt own memory off. This does not grant knowledge, persona or other permissions.'}


def payload_schema(operation):
    if operation == 'market_research':
        from .market_research import market_research_schema
        return market_research_schema()
    if operation == 'research':
        from .research_workspace import research_request_schema
        return research_request_schema()
    raise ValueError('Unknown research operation.')


def parse_request(operation, payload):
    from jsonschema import Draft202012Validator
    if not isinstance(payload, str):
        raise ValueError('Research payload must be JSON text.')
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError('Duplicate research field: ' + key)
            result[key] = value
        return result
    def invalid(value):
        raise ValueError('Research values must be finite JSON: ' + value)
    def number(text):
        result = float(text)
        if not math.isfinite(result):
            invalid(text)
        return result
    value = json.loads(payload, object_pairs_hook=pairs, parse_constant=invalid, parse_float=number)
    schema = payload_schema(operation)
    if isinstance(value, dict):
        variants = schema.get('oneOf', [])
        selected = [part for part in variants
                    if part.get('properties', {}).get('mode', {}).get('const') == value.get('mode')]
        if variants and not selected:
            raise ValueError('Unknown research mode. Read the operation payload schema for available modes.')
        if len(selected) == 1:
            schema = selected[0]
    error = next(Draft202012Validator(schema).iter_errors(value), None)
    if error is not None:
        pointer = ''.join('/' + str(v).replace('~', '~0').replace('/', '~1') for v in error.absolute_path)
        guidance = ''
        if (operation == 'research' and isinstance(value, dict) and value.get('mode') == 'read'
                and error.validator == 'dependentRequired'
                and set(value) & {'revision', 'content_offset', 'content_limit'}):
            guidance = (' Single-record reads with revision, content_offset or content_limit require '
                        'task_id, kind and an observed record id. Collection reads use offset/limit; '
                        'omit the single-record fields when listing records to find their ids.')
        raise ValueError(f'Research {pointer or "/"}: {error.message}{guidance}')
    return value


def execute_research_tool(params, *, activity_id, cancel, controller, store=None, authorize=None,
                          invocation_source='autonomous', parent_activity_id=None, validate_page=None):
    # Host provenance, never a field in the model's tool payload. A requested
    # project save does not authorize independent edits to long-term knowledge.
    if invocation_source not in ('autonomous', 'conversation', 'user'):
        raise ValueError('Unknown research invocation source.')
    operation = params['operation']
    request = parse_request(operation, params['payload'])
    if validate_page is not None and operation != 'research':
        raise ValueError('A research page guard requires a saved research read.')
    if controller is None:
        raise RuntimeError('Research needs an active local controller.')
    if store is None:
        from .group_control import GroupControlStore, default_path
        store = GroupControlStore(default_path())
    memory = getattr(controller, 'memory', None)
    if memory is None and (operation == 'research' or request['mode'] == 'capture'):
        raise RuntimeError('Local research storage is unavailable.')
    next_policy_check = 0.0
    def check_local():
        if cancel.is_set() or getattr(controller, '_closed', False):
            raise InterruptedError('Research interrupted.')
        if (getattr(controller, '_group_mode', 'awake') != 'awake'
                or (invocation_source == 'autonomous'
                    and (getattr(controller, 'settings', None) or {}).get('operator_activity_hold'))):
            raise PermissionError('Research is paused by the activity controls.')
        if getattr(controller, '_visual_trial_token', None) is not None:
            raise RuntimeError('Research cannot enter or interrupt an active visual trial.')

    def check():
        nonlocal next_policy_check
        check_local()
        if authorize is not None:
            authorize()
        state = store.status()
        if (getattr(controller, '_group_mode', 'awake') != 'awake' or not state.get('valid')
                or state.get('mode') != 'awake' or state.get('review_required') is not False):
            raise PermissionError('Research is paused by the activity controls.')
        if (state.get('headless') or {}).get('running') is True:
            raise RuntimeError('The joint-work runner currently owns the workspace.')
        if research_updates(operation, request['mode']):
            policy = getattr(getattr(getattr(controller, 'idle', None), 'engine', None), 'policy', None)
            permissions = research_permissions(policy, invocation_source=invocation_source)
            if permissions['updates_enabled'] is False:
                raise PermissionError(permissions['guidance'])
        next_policy_check = monotonic() + 0.25

    def poll():
        # Pure computation only. Keep stop signals immediate, without a disk
        # and activity database read per record. All I/O boundaries use check.
        check_local()
        if monotonic() >= next_policy_check:
            check()

    check()
    from .research_continuity import assert_bound_write, execute_bound_research, research_scope
    keys = []
    if request['mode'] == 'create' or (invocation_source == 'autonomous' and research_updates(operation, request['mode'])):
        keys = research_scope(memory, activity_id=parent_activity_id or activity_id,
                              foreground=invocation_source != 'autonomous')
    scoped_update = (invocation_source == 'autonomous' and request['mode'] != 'create'
                     and research_updates(operation, request['mode']) and callable(getattr(memory, '_operation', None)))
    if operation == 'research' and scoped_update and not keys:
        assert_bound_write(memory, keys, request.get('task_id'))
    if operation == 'market_research' and scoped_update:
        from .market_capture import execute_market_capture
        assert_bound_write(memory, keys, request.get('task_id'))
        result = execute_market_capture(request, memory=memory, cancel=cancel, check=check, poll=poll,
                                        scope_keys=keys, budget=getattr(controller, 'storage', None))
    elif operation == 'market_research':
        from .market_research import execute_market_research
        result = execute_market_research(request, memory=memory, cancel=cancel, check=check, poll=poll,
                                         budget=getattr(controller, 'storage', None))
    else:
        result = execute_bound_research(request, memory=memory, scope_keys=keys, cancel=cancel, check=check,
                                        poll=poll, validate_page=validate_page, budget=getattr(controller, 'storage', None))
        if not research_updates(operation, request['mode']):
            check()
    # Preserve successful effect receipts even if cancellation arrives after a write.
    return {'ok': result.get('ok', True) is True, 'operation': operation, 'result': result,
            'execution_scope': ('public_market_data_and_local_research_workspace' if request['mode'] == 'capture'
                                else 'public_market_data') if operation == 'market_research' else 'local_research_workspace',
            'correctness_verified': False, 'actor': 'harley-pc',
            'request_id': str(uuid.uuid5(uuid.NAMESPACE_URL, 'pandora:mini-task:' + activity_id)),
            'session_id': str(uuid.uuid5(uuid.NAMESPACE_URL, 'pandora:research-tools'))}


def research_outcome(call, observed):
    """Retain small host receipts through normal planner feedback, never raw pages."""
    params = call.get('parameters') or {}
    operation = params.get('operation')
    if operation not in {'research', 'market_research'} or observed.get('operation') != operation:
        return None
    result = observed.get('result')
    scopes = {'local_research_workspace', 'public_market_data', 'public_market_data_and_local_research_workspace'}
    if not isinstance(result, dict) or observed.get('execution_scope') not in scopes:
        return None
    try:
        request = parse_request(operation, params.get('payload'))
    except (ValueError, TypeError):
        return None
    progress = {'mode': request['mode']}
    for key in ('task_id', 'revision', 'workspace_revision', 'ranking_id', 'record_id', 'record_revision', 'source_complete',
                'next_content_offset', 'next_offset', 'saved', 'projection', 'forecast_verified',
                'arithmetic_reproducible', 'inputs_current', 'record_kind', 'analysis_type', 'full_fill', 'status',
                'reused', 'requested_task_id', 'continuity', 'continuity_warning',
                'new_candidates_decided', 'revised_decisions', 'unchanged_decisions', 'retired_duplicates',
                'kind', 'view', 'offset', 'limit', 'returned_count', 'total', 'projection_complete'):
        if key in result and (result[key] is None or type(result[key]) in (str, int, bool)):
            progress[key] = result[key]
    for key in ('source_evidence_ids', 'counts', 'recent_result_ids', 'saved_exclusion_counts', 'coverage',
                'unknown_measurements', 'sample_paths_by_source', 'screen_repeat', 'pointer_basis'):
        if key in result and len(json.dumps(result[key], ensure_ascii=False)) <= 1000:
            progress[key] = result[key]
    if request['mode'] == 'cost' and 'budget' in result:
        progress['sizing'] = {key: result[key] for key in
                              ('budget', 'quantity', 'total_cost', 'unspent_budget') if key in result}
    if isinstance(result.get('budget_check'), dict):
        progress['budget_check'] = {key: result['budget_check'][key] for key in
                                    ('within_budget', 'total_budget', 'total_cost', 'unspent_budget',
                                     'over_budget_by', 'selected_count') if key in result['budget_check']}
    following = result.get('next_call')
    if (following is None and operation == 'research' and request['mode'] == 'context'
            and type(result.get('next_offset')) is int and type(result.get('workspace_revision')) is int):
        next_request = dict(request, offset=result['next_offset'], expected_revision=result['workspace_revision'])
        following = {'action': 'mini_task', 'parameters': {'operation': operation,
                     'payload': json.dumps(next_request, ensure_ascii=False, separators=(',', ':'))}}
    if following is None and isinstance(result.get('next_request'), dict):
        following = {'action': 'mini_task', 'parameters': {'operation': operation,
                     'payload': json.dumps(result['next_request'], ensure_ascii=False, separators=(',', ':'))}}
    if isinstance(following, dict) and following.get('action') == 'mini_task':
        next_params = following.get('parameters') or {}
        if next_params.get('operation') == operation and set(next_params) == {'operation', 'payload'}:
            try:
                parse_request(operation, next_params['payload'])
            except (ValueError, TypeError):
                pass
            else:
                if len(json.dumps(following, ensure_ascii=False)) <= 2000:
                    progress['next_call'] = following
    failed = observed.get('ok') is not True or result.get('ok') is False
    outcome = {'status': 'execution_failed' if failed else 'execution_completed',
               'scope': observed['execution_scope'], 'operation': operation,
               'request_id': observed.get('request_id'), 'correctness_verified': False,
               'research': progress}
    if failed:
        outcome['diagnostic'] = str(result.get('error') or observed.get('error') or 'Research operation failed.')[:850]
    return outcome


def research_read_visibility(call, outcome, *, complete):
    """Never advance a read cursor past records hidden by feedback clipping."""
    progress = outcome.get('research') if isinstance(outcome, dict) else None
    if (not isinstance(progress, dict) or outcome.get('operation') != 'research'
            or progress.get('mode') not in {'read', 'context'}):
        return
    progress['visible_complete'] = complete
    if complete:
        return
    progress.pop('next_call', None)
    progress.pop('next_offset', None)
    progress.pop('next_content_offset', None)
    progress['source_complete'] = False
    progress['coverage_note'] = 'Feedback omitted part of this page. Retry the same offset; unseen records were not read.'
    try:
        request = parse_request('research', call['parameters']['payload'])
        if request['mode'] == 'context':
            request['budget_chars'] = max(1000, request.get('budget_chars', 6000) // 2)
            request['limit'] = max(1, request.get('limit', 8) // 2)
            if type(progress.get('workspace_revision')) is int:
                request['expected_revision'] = progress['workspace_revision']
        elif 'id' in request:
            from .research_read_limits import RECORD_PAGE_DEFAULT_CHARS, RECORD_PAGE_MIN_CHARS
            request['content_limit'] = max(RECORD_PAGE_MIN_CHARS,
                request.get('content_limit', RECORD_PAGE_DEFAULT_CHARS) // 2)
            if type(progress.get('record_revision')) is int:
                request['revision'] = progress['record_revision']
        else:
            request['limit'] = max(1, request.get('limit', 20) // 2)
        retry = {'action': 'mini_task', 'parameters': {'operation': 'research',
                 'payload': json.dumps(request, ensure_ascii=False, separators=(',', ':'))}}
        parse_request('research', retry['parameters']['payload'])
    except (KeyError, TypeError, ValueError):
        return
    if len(json.dumps(retry, ensure_ascii=False)) <= 2000:
        progress['next_call'] = retry
