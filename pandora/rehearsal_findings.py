"""Compact, source-labelled rehearsal findings owned by the main reasoner."""
from copy import deepcopy

DISPOSITIONS = ('used', 'rejected', 'needs_confirmation')
REVIEW_GUIDANCE = (
    'Optional rehearsal_review lists {request_id, disposition, finding}. '
    'Use a shown rehearsal request_id and disposition used, rejected or needs_confirmation. '
    'State the decision-relevant finding and its conditions briefly. '
    'Branch findings remain separate from live evidence; unreviewed reports stay available.')


def known_requests(context):
    return list(dict.fromkeys(row['request_id']
        for name in ('reports', 'findings') for row in context.get(name, ())
        if isinstance(row, dict) and isinstance(row.get('request_id'), str)))


def review_schema(request_ids):
    return {'type': 'array', 'minItems': 1, 'maxItems': len(request_ids), 'items': {
        'type': 'object', 'properties': {
            'request_id': {'type': 'string', 'enum': list(request_ids)},
            'disposition': {'type': 'string', 'enum': list(DISPOSITIONS)},
            'finding': {'type': 'string', 'minLength': 1}},
        'required': ['request_id', 'disposition', 'finding'], 'additionalProperties': False}}


def with_rehearsal_review_schema(schema, request_ids):
    """Add optional main reviews and a review-only turn, preserving all gates."""
    if not request_ids:
        return schema
    result = deepcopy(schema)
    contract = review_schema(request_ids)
    branches = result.get('anyOf', [result])
    if 'anyOf' in result:
        result.setdefault('$defs', {})['rehearsal_review'] = contract
        contract = {'$ref': '#/$defs/rehearsal_review'}
    eligible = [branch for branch in branches if 'preview' not in branch.get('required', ())]
    for branch in eligible:
        branch['properties']['rehearsal_review'] = deepcopy(contract)
    if eligible:
        # A review may finish without any live effect or additional rehearsal.
        branch = deepcopy(eligible[0])
        if 'no_actions' in result.get('$defs', {}):
            branch['properties']['actions'] = {'$ref': '#/$defs/no_actions'}
        else:
            actions = deepcopy(branch['properties']['actions'])
            actions.update(minItems=0, maxItems=0)
            branch['properties']['actions'] = actions
        if 'prediction' in branch['properties']:
            branch['properties']['prediction'] = {'type': 'null'}
        branch['properties'].pop('rehearsal', None)
        branch['properties'].pop('controller', None)
        branch['required'] = [name for name in branch.get('required', ())
                              if name not in ('rehearsal', 'controller')]
        if 'rehearsal_review' not in branch['required']:
            branch['required'].append('rehearsal_review')
        if 'anyOf' in result:
            result['anyOf'].append(branch)
        else:
            wrapped = {'anyOf': [result, branch]}
            for key in ('$defs', 'definitions'):
                if key in result:
                    wrapped[key] = result.pop(key)
                    branch.pop(key, None)
            result = wrapped
    return result


def validate_reviews(value, context):
    """Validate exact references without promoting model conclusions to facts."""
    from jsonschema import Draft202012Validator
    ids = known_requests(context)
    if not ids or not Draft202012Validator(review_schema(ids)).is_valid(value):
        raise ValueError('Rehearsal review requires shown request IDs, a disposition and a nonempty finding.')
    used = set()
    for row in value:
        if row['request_id'] in used or not row['finding'].strip():
            raise ValueError('Review each rehearsal request once with a nonempty finding.')
        used.add(row['request_id'])
    return deepcopy(value)


def retain_findings(findings, reports, reviews, *, limit):
    """Keep compact reports through subsequent turns using the existing capacity."""
    rows = {row['request_id']: deepcopy(row) for row in findings}
    for report in reports:
        key = report['request_id']
        row = {name: deepcopy(report[name]) for name in (
            'request_id', 'branch_id', 'origin', 'question', 'expected', 'status',
            'result', 'measurement', 'accepted_runs', 'failure_category') if name in report}
        row.update(disposition='unreviewed', scope='rehearsal', verified=False)
        rows.pop(key, None)
        rows[key] = row
    for review in reviews:
        key = review['request_id']
        row = rows.pop(key)
        row.update(deepcopy(review), verified=False)
        # The exact model-authored finding carries its conditions; the report
        # receipt retains the original action details for operator inspection.
        row.pop('accepted_runs', None)
        rows[key] = row
    return list(rows.values())[-limit:]
