"""Shared experiment tool schemas; no host imports or execution rights."""
OPERATIONS = {
    'improvement_begin': 'freeze an existing baseline/candidate Python or Blender helper and distinct regression/transfer test sources before paired trials',
    'improvement_list': 'inspect saved improvement experiments, frozen contracts and required ordinary sandbox trial calls',
    'improvement_evaluate': 'compare actual paired sandbox run receipts against a frozen improvement contract; no tests are executed by this read/check operation',
    'improvement_decide': 'adopt a qualified candidate or reject it, or restore the pinned baseline with a source-hash compare-and-swap; never executes code',
}


def schema(operation):
    if operation not in OPERATIONS:
        raise ValueError('Unknown improvement operation.')
    slug = {'type': 'string', 'pattern': '^[a-z][a-z0-9_-]{0,63}$'}
    path = {'type': 'string', 'minLength': 1, 'maxLength': 4096}
    activity = {'type': 'string', 'pattern': '^[a-f0-9]{32}$'}
    fields = {'operation': {'type': 'string', 'enum': [operation]}, 'id': slug,
        'goal': {'type': 'string', 'minLength': 1, 'maxLength': 1200},
        'baseline_path': path, 'candidate_path': path,
        'kind': {'type': 'string', 'enum': ['python', 'blender', 'cad']},
        'tests': {'type': 'array', 'minItems': 2, 'maxItems': 8, 'items': {
            'type': 'object', 'properties': {'path': path,
                'kind': {'type': 'string', 'enum': ['regression', 'transfer']}},
            'required': ['path', 'kind'], 'additionalProperties': False}},
        'run_ids': {'type': 'array', 'minItems': 4, 'maxItems': 16, 'uniqueItems': True, 'items': activity},
        'check_ids': {'type': 'array', 'maxItems': 16, 'uniqueItems': True, 'items': activity},
        'decision': {'type': 'string', 'enum': ['adopt', 'reject', 'rollback']},
        'reason': {'type': 'string', 'minLength': 1, 'maxLength': 600}}
    fields.update(offset={'type':'integer','minimum':0}, limit={'type':'integer','minimum':1,'maximum':20})
    required, optional = {
        'improvement_begin': (['id', 'goal', 'baseline_path', 'candidate_path', 'tests'], ['kind']),
        'improvement_list': ([], ['id','offset','limit']),
        'improvement_evaluate': (['id', 'run_ids'], ['check_ids']),
        'improvement_decide': (['id', 'decision', 'reason'], []),
    }[operation]
    required = ['operation', *required]
    return {'type': 'object', 'properties': {k: fields[k] for k in required+optional},
            'required': required, 'additionalProperties': False}
