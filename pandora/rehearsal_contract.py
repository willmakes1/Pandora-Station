"""Optional main-authored work on an isolated branch, never live authority.

Rehearsal actions use the ordinary action schema. Adaptive follow-ups reuse the
existing controller delegation; pixel checks reuse the public measurement
language. No model-authored prose is promoted to a verified result here.
"""
from copy import deepcopy
import json

from jsonschema import Draft202012Validator

from .controller_delegation import delegation_schema, validate_delegation
from .visual_measurements import MEASURE_SCHEMA, comparison, validate_measure


MAX_REHEARSAL_ACTIONS = 64
REHEARSAL_GUIDANCE = (
    'Optional rehearsal tests a question on a separate local branch while live work continues: '
    '{question, actions:[current action objects], expected, max_actions:1..64, measure?, controller?}. '
    'Consider it when uncertain action consequences would benefit from an isolated test; it is not required. '
    'Question names the uncertainty affecting the next decision; expected names the observable distinction. '
    'Use at least one proposed action and an explicit total action allowance. '
    'Optional measure uses the existing {expr, expected, each?} public pixel test; '
    'optional controller uses the existing bounded controller assignment for adaptive follow-ups. '
    'Without a measure, a completed test collects observations; it does not confirm the expected outcome. '
    'Rehearsal results describe that branch and its origin, not the current live state. '
    'Model assessments remain unverified; branch references cannot support live archive claims.')
REHEARSAL_EFFORT_GUIDANCE = (
    'Optional rehearsal.controller_effort requires controller. Use an exact value from '
    'rehearsal.controller_effort_policy.allowed_requests; it applies to this assignment only. '
    'Omit it to use the configured controller policy.')
REHEARSAL_REQUIRED_GUIDANCE = REHEARSAL_GUIDANCE.replace(
    'Optional rehearsal tests', 'Required rehearsal tests', 1).replace(
    'Consider it when uncertain action consequences would benefit from an isolated test; it is not required.',
    'Include at least one useful rehearsal with each main action decision when capacity is available; choose the test yourself.')


def _checked_effort_policy(value):
    """Derive allowed requests from host model/policy values, never a supplied menu."""
    if value is None:
        return None
    if (not isinstance(value, dict) or set(value) - {'model_id', 'mode', 'level', 'allowed_requests'}
            or not {'model_id', 'mode', 'level'} <= value.keys()):
        raise ValueError('Controller effort policy requires model_id, mode and level.')
    from .fcm_effort import resolve_effort, supported_efforts
    model, mode, level = (value[key] for key in ('model_id', 'mode', 'level'))
    resolve_effort(model, mode, level)
    allowed = []
    if mode == 'auto':
        for effort in supported_efforts(model):
            try:
                resolve_effort(model, mode, level, requested=effort)
            except ValueError:
                continue
            allowed.append(effort)
    if 'allowed_requests' in value and value['allowed_requests'] != allowed:
        raise ValueError('Controller effort request menu differs from its model and policy.')
    return {'model_id': model, 'mode': mode, 'level': level, 'allowed_requests': allowed}


def make_controller_effort_policy(controller):
    """Read an existing controller without loading a model or changing its settings."""
    if controller is None:
        return None
    return _checked_effort_policy({'model_id': controller.model_id,
        'mode': getattr(controller, 'effort_mode', 'user'),
        'level': getattr(controller, 'effort_level', 'off')})


def assignment_capacity(context):
    """Read the host's bounded admission snapshot; absent means legacy singular."""
    capacity = context.get('capacity') if isinstance(context, dict) else None
    if capacity is None:
        return None
    if (not isinstance(capacity, dict) or set(capacity) != {'maximum', 'active', 'available'}
            or any(type(value) is not int for value in capacity.values())
            or not 1 <= capacity['maximum'] <= 8
            or not 0 <= capacity['active'] <= capacity['maximum']
            or not 0 <= capacity['available'] <= capacity['maximum'] - capacity['active']):
        raise ValueError('Invalid host rehearsal capacity.')
    return capacity['available']


def _assignment_limit(value):
    if value is not None and (type(value) is not int or not 0 <= value <= 8):
        raise ValueError('Rehearsal capacity must be an integer from 0 to 8.')
    return value


def rehearsal_guidance(policy=None, *, require_assignment=False, max_assignments=None):
    _assignment_limit(max_assignments)
    if max_assignments == 0:
        return 'No rehearsal capacity is available. Omit rehearsal while the active tasks continue.'
    policy = _checked_effort_policy(policy)
    base = REHEARSAL_REQUIRED_GUIDANCE if require_assignment else REHEARSAL_GUIDANCE
    if max_assignments is not None:
        base += (f' rehearsal accepts one assignment object or an array of 1..{max_assignments} independent assignments. '
                 'Capacity is a ceiling, not a target; do not manufacture tests to fill it.')
    return base + (' ' + REHEARSAL_EFFORT_GUIDANCE if policy and policy['allowed_requests'] else '')


def rehearsal_schema(action_schema, *, controller_effort_policy=None, max_assignments=None):
    """Describe a bounded sequence without enlarging any action permission."""
    text = {'type': 'string', 'minLength': 1, 'pattern': r'\S'}
    properties = {
        'question': deepcopy(text),
        'actions': {'type': 'array', 'items': deepcopy(action_schema),
                    'minItems': 1, 'maxItems': MAX_REHEARSAL_ACTIONS},
        'expected': deepcopy(text),
        'max_actions': {'type': 'integer', 'minimum': 1, 'maximum': MAX_REHEARSAL_ACTIONS},
        'measure': deepcopy(MEASURE_SCHEMA),
    }
    controller = delegation_schema(action_schema)
    if controller is not None:
        properties['controller'] = controller
    result = {'type': 'object', 'properties': properties,
              'required': ['question', 'actions', 'expected', 'max_actions'],
              'additionalProperties': False}
    policy = _checked_effort_policy(controller_effort_policy)
    if controller is not None and policy and policy['allowed_requests']:
        requested = deepcopy(result)
        requested['properties']['controller_effort'] = {
            'type': 'string', 'enum': list(policy['allowed_requests'])}
        requested['required'].extend(['controller', 'controller_effort'])
        # Native grammars understand complete alternatives. Keep the ordinary
        # assignment intact rather than relying on a sibling dependency keyword.
        result = {'anyOf': [result, requested]}
    _assignment_limit(max_assignments)
    if max_assignments == 0:
        raise ValueError('No rehearsal capacity is available.')
    if max_assignments is not None:
        result = {'anyOf': [*result.get('anyOf', [result]),
            {'type': 'array', 'minItems': 1, 'maxItems': max_assignments, 'items': deepcopy(result)}]}
    return result


def validate_rehearsal(value, action_schema, *, controller_effort_policy=None, path=('rehearsal',)):
    """Validate before starting a branch; never repair or truncate a proposal."""
    policy = _checked_effort_policy(controller_effort_policy)
    if isinstance(value, dict) and 'controller_effort' in value:
        if 'controller' not in value or policy is None:
            raise ValueError('Rehearsal controller_effort requires a controller assignment and its host effort policy.')
        from .fcm_effort import resolve_effort
        resolve_effort(policy['model_id'], policy['mode'], policy['level'], requested=value['controller_effort'])
    error = next(Draft202012Validator(rehearsal_schema(action_schema,
        controller_effort_policy=policy)).iter_errors(value), None)
    if error is not None:
        location = '/'.join(str(item) for item in (*path, *error.absolute_path))
        raise ValueError(f'Invalid rehearsal at {location}: {error.message}')
    try:
        copied = json.loads(json.dumps(value, ensure_ascii=False, allow_nan=False))
        if copied != value:
            raise ValueError('Rehearsal requires finite JSON values.')
    except (TypeError, ValueError, RecursionError) as exc:
        raise ValueError('Rehearsal requires finite JSON values.') from exc
    if type(value['max_actions']) is not int:
        raise ValueError('Rehearsal max_actions must be an integer action count.')
    if len(value['actions']) > value['max_actions']:
        raise ValueError('Rehearsal actions exceed max_actions; no actions were scheduled.')
    if 'controller' in value:
        validate_delegation(value['controller'], action_schema)
    if 'measure' in value:
        validate_measure(value['measure'], expr_path=(*path, 'measure', 'expr'))
    return copied


def validate_rehearsal_request(value, action_schema, *, controller_effort_policy=None, max_assignments=None):
    """Validate the entire requested batch before any branch is admitted."""
    _assignment_limit(max_assignments)
    if max_assignments == 0:
        raise ValueError('No rehearsal capacity is available.')
    if isinstance(value, list):
        if max_assignments is None or not 1 <= len(value) <= max_assignments:
            raise ValueError('Rehearsal assignments exceed the available capacity or are empty.')
        return [validate_rehearsal(row, action_schema, controller_effort_policy=controller_effort_policy,
                                  path=('rehearsal', index)) for index, row in enumerate(value)]
    return validate_rehearsal(value, action_schema, controller_effort_policy=controller_effort_policy)


def _nonempty_actions(branch, definitions):
    """Recognize the existing complete normal-action branches conservatively."""
    if 'actions' not in branch.get('required', ()) or 'preview' in branch.get('properties', {}):
        return False
    actions = branch.get('properties', {}).get('actions', {})
    if set(actions) == {'$ref'} and actions['$ref'].startswith('#/$defs/'):
        actions = definitions.get(actions['$ref'].removeprefix('#/$defs/'), {})
    return actions.get('type') == 'array' and actions.get('minItems', 0) >= 1


def with_rehearsal_schema(response_schema, action_schema, *, controller_effort_policy=None, require_assignment=False,
                          max_assignments=None):
    """Add the optional assignment only to existing nonempty action branches.

    Availability and main/controller routing remain the caller's responsibility.
    Preview and memory-only turns retain their exact contracts.
    """
    if type(require_assignment) is not bool:
        raise ValueError('Rehearsal assignment requirement must be an explicit boolean.')
    result = deepcopy(response_schema)
    _assignment_limit(max_assignments)
    if max_assignments == 0:
        if require_assignment:
            raise ValueError('Cannot require an assignment without available capacity.')
        return result
    definitions = result.get('$defs', {})
    branches = result.get('anyOf', [result])
    eligible = [branch for branch in branches if _nonempty_actions(branch, definitions)]
    if not eligible:
        return result
    contract = rehearsal_schema(action_schema, controller_effort_policy=controller_effort_policy,
                                 max_assignments=max_assignments)
    if 'anyOf' in result:
        result.setdefault('$defs', {})['rehearsal'] = contract
        contract = {'$ref': '#/$defs/rehearsal'}
    for branch in eligible:
        branch['properties']['rehearsal'] = deepcopy(contract)
        if require_assignment and 'rehearsal' not in branch['required']:
            branch['required'].append('rehearsal')
    return result


def compare_rehearsal_measure(test, before, after):
    """Evaluate only public PNG observations; prose alone is inconclusive.

    The caller chooses endpoint versus per-step application using ``each`` and
    must report incomplete execution separately. Temporary frame keys are local
    to this comparison and never enter the live evidence archive.
    """
    if test is None:
        return {'result': 'inconclusive', 'reason': 'no_measure', 'scope': 'branch_pixels'}
    validate_measure(test, expr_path=('rehearsal', 'measure', 'expr'))
    result = comparison({'f1': before, 'f2': after}, test, 'f1', 'f2')
    result['result'] = {'mismatch': 'mismatched'}.get(result['result'], result['result'])
    return dict(result, scope='branch_pixels')
