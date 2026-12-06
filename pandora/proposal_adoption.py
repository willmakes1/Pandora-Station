"""Bind a ready proposal to its unchanged skill, request and regression receipt."""
import hashlib
import re

from .coding_proposals import _digest, source_definition, validate_code_job_id
from .local_skills import validate_skill_reference


def validate_proposal_adoption(params):
    fields = {'id', 'expected_revision', 'proposal_id'}
    if not isinstance(params, dict) or set(params) not in (fields, fields | {'from_test'}):
        raise ValueError('Proposal adoption requires id,expected_revision,proposal_id and optional from_test.')
    if type(params['expected_revision']) is int and params['expected_revision'] == 0:
        from .local_skills import validate_skill_id
        validate_skill_id(params['id'])
        if 'from_test' in params: raise ValueError('New skill adoption uses its captured creation cases, not from_test.')
    else: validate_skill_reference({'id': params['id'], 'revision': params['expected_revision']})
    validate_code_job_id(params['proposal_id'])
    if 'from_test' in params and (not isinstance(params['from_test'], str) or
                                not re.fullmatch(r'[a-f0-9]{32}', params['from_test'])):
        raise ValueError('from_test must identify a saved test activity.')
    return dict(params)


def materialize_proposal(memory, request):
    request = validate_proposal_adoption(request)
    row = memory.code_proposal(request['proposal_id'])
    creating = request['expected_revision'] == 0
    if not row or row.get('kind', 'proposal') != ('creation' if creating else 'proposal') or row['status'] != 'ready' or row.get('syntax_checked') is not True:
        raise ValueError('Only an existing ready code proposal can be adopted.')
    if creating:
        from .skill_creation import ensure_unused, validate_source
        ensure_unused(memory, request['id']); source = validate_source(row['source'])
    else: source = source_definition(memory.get_skill(request['id']))
    if (row['skill_id'] != request['id'] or source['id'] != request['id'] or row['source_revision'] != request['expected_revision'] or
            source['revision'] != request['expected_revision'] or row['source'] != source or
            row['source_sha256'] != _digest(source)):
        raise ValueError('The proposal source no longer matches the current enabled skill; request a new proposal.')
    code = row.get('code')
    if not isinstance(code, str) or not code.strip() or len(code) > 262144:
        raise ValueError('Invalid saved code proposal.')
    code_hash = hashlib.sha256(code.encode('utf-8')).hexdigest()
    if row.get('code_sha256') != code_hash:
        raise ValueError('Saved code proposal fingerprint does not match.')
    definition = {key: source[key] for key in ('id', 'name', 'description')}
    definition.update(expected_revision=request['expected_revision'], code=code)
    if 'from_test' in request: definition['from_test'] = request['from_test']
    digest = _digest({'id': request['id'], 'revision': request['expected_revision'] + 1,
                      'kind': 'javascript', 'code': code})
    receipt = {'mode': 'ready_code_proposal', 'proposal_id': row['id'],
        'source_revision': request['expected_revision'], 'request_sha256': _digest(request),
        'source_sha256': row['source_sha256'], 'candidate_sha256': code_hash,
        'candidate_definition_sha256': digest}
    return definition, receipt


def proposal_receipt_matches(request, receipt, candidate_digest):
    try: request = validate_proposal_adoption(request)
    except (ValueError, TypeError): return False
    fields = {'mode', 'proposal_id', 'source_revision', 'request_sha256', 'source_sha256',
              'candidate_sha256', 'candidate_definition_sha256'}
    return (isinstance(receipt, dict) and set(receipt) == fields and
        receipt['mode'] == 'ready_code_proposal' and receipt['proposal_id'] == request['proposal_id'] and
        type(receipt['source_revision']) is int and receipt['source_revision'] == request['expected_revision'] and
        all(isinstance(receipt[key], str) and re.fullmatch(r'[a-f0-9]{64}', receipt[key]) for key in
            ('request_sha256', 'source_sha256', 'candidate_sha256', 'candidate_definition_sha256')) and
        receipt['request_sha256'] == _digest(request) and receipt['candidate_definition_sha256'] == candidate_digest)
