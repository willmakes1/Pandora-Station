"""Captured task plans are persistent proposals, never instructions to execute."""
import hashlib
import json
from .coding_limits import MAX_GOAL_CHARS

from .skill_input_sources import input_sources
from .task_requirements import requirements_messages, validate_requirements


def validate_plan_request(params):
    if set(params) not in ({'operation'}, {'operation', 'goal'}) or params.get('operation') != 'plan':
        raise ValueError('Planning requires operation=plan and optional goal.')
    if 'goal' in params:
        goal = params['goal']
        if not isinstance(goal, str) or not goal.strip() or len(goal) > MAX_GOAL_CHARS or '\x00' in goal:
            raise ValueError(f'Planning focus must contain 1–{MAX_GOAL_CHARS} characters.')
        goal.encode('utf-8')
    return dict(params)


def capture_plan_source(memory, context, params, request_context=None):
    """Read before acquiring the graph writer; retain literal JSON order in text."""
    params = validate_plan_request(params)
    if request_context is not None:
        request, origin = request_context, 'foreground_request'
    else:
        request, origin = params.get('goal'), 'self_directed_goal'
    if not isinstance(request, str) or not request.strip() or len(request) > 24000 or '\x00' in request:
        raise ValueError('Planning needs the original bounded request, or an explicit idle goal.')
    request.encode('utf-8')
    actions = sorted(set((context or {}).get('configured_actions', [])))
    if not actions:
        raise ValueError('Refresh the configured action snapshot before requesting a plan.')
    rows = memory.list_skills(include_disabled=False, limit=13)
    from .skill_catalog import catalog_description
    skills = [{key: row[key] for key in ('id', 'name', 'revision')} |
              {'description': str(catalog_description(row))[:240]} for row in rows[:12]]
    source = {'request': request, 'origin': origin, 'focus': params.get('goal', ''),
              'actions': actions, 'skills': skills, 'skill_catalog_truncated': len(rows) > 12}
    planning_messages(source)  # Reject oversize capture without silently truncating the task.
    return source


def sources_for(source):
    return input_sources([{'role': 'user', 'content': source['request']}])


def planning_messages(source):
    messages = requirements_messages(source['request'], source['actions'], source, sources_for(source))
    messages[0]['content'] += ('\nThis is an asynchronous planning proposal. Nothing will be executed. '
        'The skill catalog can be incomplete. Focus is subordinate to the original request; do not invent work. '
        'Origin: ' + source['origin'] + '. Catalog truncated: ' + str(source['skill_catalog_truncated']) + '.')
    if source.get('focus'):
        messages.append({'role': 'user', 'content': 'Optional planning focus (original request remains authoritative): ' + source['focus']})
    if len(json.dumps(messages, ensure_ascii=False).encode('utf-8')) > 1048576:
        raise ValueError('Complete planning context exceeds its budget; no task text was truncated.')
    return messages


def validate_plan(raw, source):
    return validate_requirements(raw, source['request'], source['actions'], sources=sources_for(source))


def render_plan(plan):
    lines = ['Unverified proposed plan. No steps executed; task coverage is not verified.']
    lines.extend(f"{i+1}. {step['action']}: {step['quote']}" +
                 (f" (depends on step {step['source_step']+1})" if step['source_step'] >= 0 else '')
                 for i, step in enumerate(plan['steps']))
    lines.extend('Unhandled: ' + quote for quote in plan['unhandled'])
    return '\n'.join(lines)


def plan_frame(row):
    if row.get('kind') != 'planning' or row.get('status') != 'reviewed':
        return None
    raw = row.get('plan_json', '')
    from .coding_proposals import _digest
    if _digest(row['source']) != row.get('source_sha256'):
        raise ValueError('Stored planning source does not match its fingerprint.')
    if hashlib.sha256(raw.encode('utf-8')).hexdigest() != row.get('plan_sha256'):
        raise ValueError('Stored planning output does not match its fingerprint.')
    return validate_plan(raw, row['source']) | {'job_id': row['id'],
        'request_origin': row['source']['origin'], 'source_sha256': row['source_sha256'],
        'steps_executed': False, 'goal_completion_verified': False}
