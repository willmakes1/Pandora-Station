"""Turn a direct request and its literal text examples into a draft, pending testing."""
import json
import re

from .conversation_tools import ConversationToolStream
from .idle_skill_review import _capability_goal, _planner_data
from .skill_creation import validate_creation
from .tool_grounding import validate_grounded_call


_EXAMPLE_START = re.compile(
    r'(?:for example[:,]? |my (?:first|second|third|next) example is input )', re.I)
_LITERAL = re.compile(r"[\w][\w :,'!+%/\-]{0,99}\Z")


def literal_contract(request):
    """Accept unambiguous, bounded single-field text examples; keep their exact characters."""
    starts = list(_EXAMPLE_START.finditer(request))
    if not 1 <= len(starts) <= 8:
        return None
    requirement = request[:starts[0].start()].strip()
    if not requirement.endswith('.') or not re.match(
            r'(?:harley,? )?(?:please )?(?:add|build|create|develop|make|implement) '
            r'(?:a |an |the )?(?:(?:new|local|reusable) )*(?:tool|skill|capability)\b',
            requirement, re.I):
        return None
    # Preserve a simple explicitly named input field. A more complex interface
    # needs a different contract; do not silently choose another shape.
    fields = re.findall(r'\bcontext\.input\b(?:\.([A-Za-z_]\w*))?', requirement)
    if fields and (not all(field == fields[0] and field for field in fields)
                   or re.search(r'context\.input(?:\[|\.\w+(?:\[|\.\w))', requirement)):
        return None
    field = fields[0] if fields else 'text'
    cases = []
    for i, start in enumerate(starts):
        end = starts[i + 1].start() if i + 1 < len(starts) else len(request)
        literal = request[start.end():end].strip()
        separator = ' should give ' if start.group().lower().startswith('for example') else ' and output '
        pair = re.split(re.escape(separator), literal, flags=re.I)
        if len(pair) != 2:
            return None
        given, expected = pair
        # An unquoted final full stop terminates the example sentence. Inputs
        # containing full stops need a quoted/structured interface elsewhere.
        expected = expected.removesuffix('.')
        if not _LITERAL.fullmatch(given) or not _LITERAL.fullmatch(expected):
            return None
        cases.append({'context': {'input': {field: given}}, 'expected': {'text': expected}})
    return cases


def creation_inventory_available(memory, request):
    """Exclude active work, current uninstalled proposals and prior requests for this exact draft."""
    from .coding_proposals import ACTIVE, code_job_observation
    from .skill_repairs import ACTIVE as ACTIVE_REPAIRS
    if any(row['status'] in ACTIVE_REPAIRS for row in memory.list_skill_repairs()):
        return False
    for job in memory.list_code_proposals():
        if job['status'] in ACTIVE:
            return False
        if job.get('kind') == 'creation' and job.get('goal') == request[:180]:
            # Summaries cap their goal at 180 characters. Compare the complete
            # stored goal even when only the requested text ends at that boundary.
            full = memory.code_proposal(job['id']) if len(job['goal']) == 180 else job
            if full is None or full['goal'] == request:
                return False
        if job['status'] == 'ready' and code_job_observation(memory, job).get('source_current') is not False:
            return False
    return True


def _pin_examples(parameters, request, cases):
    pinned = validate_creation(dict(parameters, goal=request, cases=cases))
    if parameters['cases'] != pinned['cases']:
        raise ValueError('The draft changed a supplied example. No coding job was submitted.')
    return pinned


def guard_direct_creation(plan, messages, memory):
    """Enforce the same fixed examples and inventory check if a later planner retries creation."""
    if plan['action'] != 'code_assist' or plan['parameters']['operation'] != 'create':
        return plan
    data = _planner_data(messages)
    active = _capability_goal(data) if data else None
    if not active or active[0] != active[1].get('content'):
        return plan
    request = active[0]
    cases = literal_contract(request)
    if cases is None:
        return plan
    if not creation_inventory_available(memory, request):
        raise ValueError('A matching creation request or outstanding coding job already exists. No duplicate was queued.')
    return dict(plan, parameters=_pin_examples(plan['parameters'], request, cases))


def author_creation_plan(client, model, messages, cancel, *, catalog, memory, service, observe=None):
    """Return one validated create-only idle plan, or defer to normal planning."""
    if not callable(getattr(type(client), 'stream_tool', None)) or cancel.is_set():
        return None
    data = _planner_data(messages)
    active = _capability_goal(data) if data else None
    if not active:
        return None
    request, user, agenda = active
    if user.get('content') != request:
        return None
    cases = literal_contract(request)
    if not cases or not creation_inventory_available(memory, request):
        return None
    status = service.status()
    if (status.get('allowed') is not True or status.get('stopping') or
            status.get('runtime', {}).get('cached') is not True):
        return None
    prompt = [
        {'role': 'system', 'content':
         'The user requested a reusable local data transformation and supplied fixed examples. '
         'Author its uninstalled coding draft request. Output [tool] followed by a JSON object with '
         'action "code_assist" and parameters {operation:"create",id,name,description,goal,cases}. '
         'Choose a new descriptive lowercase identifier, short name and description. '
         'Copy every supplied case exactly, preserving text, case and spacing. The entire original '
         'request will go to the expert as its goal. Do not add actions, examples or tests. '
         'If preferences or an existing skill conflict, choose operation "plan" to defer instead.'},
        {'role': 'user', 'content': json.dumps({
            'request': request, 'cases': cases, 'existing_skills': catalog.get('skills', []), 'agenda': agenda,
            'activity_preferences': data.get('activity_preferences', '')}, ensure_ascii=False)},
    ]
    if observe:
        observe('creation_contract', prompt)
    stream = client.stream_tool(model, prompt, cancel, 'code_assist', catalog=catalog)
    parser = ConversationToolStream(['code_assist'])
    try:
        for piece in stream:
            if cancel.is_set():
                return None
            parser.feed(piece)
            call = parser.completed_tool()
            if call:
                break
        else:
            call = parser.finish()
    finally:
        close = getattr(stream, 'close', None)
        if close:
            close()
    if cancel.is_set() or call is None or call['parameters']['operation'] != 'create':
        return None
    pinned = _pin_examples(call['parameters'], request, cases)
    checked = {'action': 'code_assist', 'parameters': pinned}
    validate_grounded_call(checked, catalog)
    return json.dumps(dict(checked, appraisal={}, intent='Queue a new skill draft for the requested transformation.',
                           summary='The user supplied the fixed examples for this draft request.'))
