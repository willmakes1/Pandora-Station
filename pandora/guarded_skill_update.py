"""Evaluate a proposed definition before the caller's existing commit boundary.

No candidate is installed or given action dispatch during testing. The caller
owns storage reservation, current policy, activity persistence and commit locks.
"""
from copy import deepcopy

from .local_skills import validate_skill_update, SkillConflictError
from . import skill_sandbox
from .skill_sandbox import SkillSandboxCancelled
from .skill_testing import test_saved_skill, resolve_test_cases


def apply_skill_update(memory, params, *, commit, cancel=None, authorize=None, before_commit=None):
    params = validate_skill_update(params)
    if params.get('expected_revision') == 0 and 'proposal_id' in params:
        from .skill_creation import apply_creation_proposal
        return apply_creation_proposal(memory, params, commit=commit, cancel=cancel,
                                       authorize=authorize, before_commit=before_commit)
    patch = None
    proposal = None
    proposal_request = None
    if 'proposal_id' in params:
        if authorize is not None: authorize(True)
        if cancel is not None and cancel.is_set():
            raise SkillSandboxCancelled('Proposal adoption interrupted.')
        from .proposal_adoption import materialize_proposal
        proposal_request = dict(params)
        params, proposal = materialize_proposal(memory, params)
    if 'edits' in params:
        # Check cancellation/permissions before reading or constructing source.
        if authorize is not None: authorize('from_test' in params)
        if cancel is not None and cancel.is_set():
            raise SkillSandboxCancelled('Skill update interrupted before applying the patch.')
        from .skill_patches import materialize_skill_patch
        params, patch = materialize_skill_patch(memory.get_skill(params['id']), params)
    guarded = 'from_test' in params
    automatic = None
    definition = {key: value for key, value in params.items() if key != 'from_test'}

    def check():
        if authorize is not None: authorize(guarded)
        if cancel is not None and cancel.is_set():
            raise SkillSandboxCancelled('Skill update interrupted before commit.')

    def head():
        current = memory.resolve_skill(params['id'], params['expected_revision'])
        if current['current_revision'] != params['expected_revision']:
            raise SkillConflictError('Skill head changed while evaluating the candidate.')
        return current

    def verify_proposal():
        # The caller executes this inside its engine/COMMIT_LOCK boundary;
        # queue cancellation/deletion uses that same lock. No Qt callbacks here.
        if cancel is not None and cancel.is_set():
            raise SkillSandboxCancelled('Proposal adoption interrupted before commit.')
        _, current_receipt = materialize_proposal(memory, proposal_request)
        if current_receipt != proposal:
            raise SkillConflictError('The code proposal changed during testing.')

    check()
    if guarded:
        head()
    elif params['expected_revision'] > 0:
        current = memory.get_skill(params['id'])
        if not current or current['revision'] != params['expected_revision']:
            raise SkillConflictError('Skill head changed before regression discovery.')
        from .automatic_skill_tests import automatic_regression_suite
        automatic = automatic_regression_suite(memory, current, check=check)
        if automatic:
            params = dict(params, **{key: automatic[key] for key in ('from_test', 'from_tests') if key in automatic})
            guarded = True
            check()  # Test permission is needed even though the caller omitted from_test.
            head()
    if proposal and not guarded:
        raise ValueError('Code proposal adoption requires saved regression cases. Test the original skill first and supply from_test.')
    if 'code' in definition: skill_sandbox.check_skill_code(definition['code'], cancel=cancel)
    check()
    if not guarded:
        saved = commit(definition)
        return dict(saved, patch_receipt=patch) if patch else saved

    candidate = {key: deepcopy(value) for key, value in definition.items() if key != 'expected_revision'}
    candidate.update(revision=params['expected_revision'] + 1,
                     kind='javascript' if 'code' in definition else 'workflow')
    suite_reference = {key: params[key] for key in ('from_test', 'from_tests') if key in params}
    from .automatic_skill_tests import regression_coverage
    selected_cases, _ = resolve_test_cases(memory, {'id': params['id'],
        'revision': candidate['revision'], **suite_reference}, check=check)
    coverage = regression_coverage(memory, head(), selected_cases, check=check)
    if coverage['status'] != 'compared':
        raise ValueError('Current regression evidence is unavailable or inconsistent; candidate not saved. Inspect saved skill tests before retrying.')
    if coverage['omitted_case_count']:
        raise ValueError('Selected regression suite omits '+str(coverage['omitted_case_count'])+
            ' known passing cases; candidate not saved. Omit from_test to combine compatible current suites automatically, '
            'or use test_skill from_tests to consolidate these saved suites: '+', '.join(coverage['omitted_suite_ids']))

    class CandidateView:
        def get_activity(self, identifier):
            return memory.get_activity(identifier)

        def resolve_skill(self, identifier, revision):
            if identifier != params['id'] or revision != candidate['revision']:
                raise SkillConflictError('Candidate test attempted a different skill revision.')
            head()  # Includes current enabled state; repeat for every test case.
            return deepcopy(candidate)

    tests = test_saved_skill(CandidateView(), {'id': params['id'], 'revision': candidate['revision'],
        **suite_reference}, cancel=cancel, authorize=check)
    tests['test_scope'] = 'Proposed definition in the bounded VM before save; returned actions were not dispatched.'
    check(); head()
    if not tests['passed']:
        return {'id': params['id'], 'revision': params['expected_revision'], 'candidate_saved': False,
                'candidate_tests': tests, 'regression_coverage': coverage,
                **({'automatic_test': automatic} if automatic else {}),
                **({'patch_receipt': patch} if patch else {}),
                **({'proposal_receipt': proposal} if proposal else {})}
    prepared = {'id': candidate['id'], 'revision': candidate['revision'], 'candidate_saved': True,
            'candidate_tests': tests, 'regression_coverage': coverage,
            **({'automatic_test': automatic} if automatic else {}),
            **({'patch_receipt': patch} if patch else {}),
            **({'proposal_receipt': proposal} if proposal else {})}
    if before_commit is not None:
        # Durable worker evidence, never model code. Mutation of the callback's
        # copy cannot rewrite tests, source or the actual commit arguments.
        before_commit(dict(deepcopy(prepared), candidate_saved=False, commit_pending=True))
        check(); head()
        if proposal: verify_proposal()
    # The callback must retain the existing atomic expected_revision check.
    saved = commit(definition, verify=verify_proposal) if proposal else commit(definition)
    return dict(prepared, id=saved['id'], revision=saved['revision'])
