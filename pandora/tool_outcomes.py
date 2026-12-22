"""Small host-derived outcomes, separate from successful tool execution.

Only known result fields are summarized. Generated source, error strings and
retrieved instructions are never copied into the selector's outcome status.
"""
from .local_skills import validate_skill_reference
from .skill_test_limits import MAX_TEST_CASES, MAX_RESOLVED_TEST_CASES, MAX_SAVED_SUITES
from copy import deepcopy
import re
import hashlib
import json


def is_test_id(value):
    return isinstance(value, str) and re.fullmatch(r'[a-f0-9]{32}', value) is not None


def skill_source_inspection(call, observed, *, visible_complete=True):
    """Reading saved executable source is neither running tests nor expert review."""
    if not isinstance(call, dict) or call.get('action') != 'read_skill' or not isinstance(observed, dict):
        return None
    try:
        params = validate_skill_reference(call.get('parameters'))
        identity = validate_skill_reference({key: observed.get(key) for key in ('id', 'revision')})
    except (ValueError, TypeError): return None
    if params != identity or observed.get('kind') not in {'javascript', 'workflow'}:
        return None
    if (observed['kind'] == 'javascript' and not isinstance(observed.get('code'), str)
            or observed['kind'] == 'workflow' and not isinstance(observed.get('steps'), list)):
        return None
    complete = visible_complete is True and observed.get('truncated') is not True
    result = {'section': 'skills', **identity, 'scope': 'skill_source_only',
            'status': 'complete' if complete else 'partial', 'source_complete': complete,
            'visible_complete': visible_complete is True,
            'test_results_included': False, 'expert_advice_included': False, 'tests_executed_now': False,
            'saved_tests_read': {'action': 'read_self', 'parameters': {'section': 'skill_tests', 'query': identity['id']}},
            'expert_jobs_read': {'action': 'read_self', 'parameters': {'section': 'code_jobs', 'query': identity['id']}}}
    from .skill_inspection import related_evidence_metadata
    related = related_evidence_metadata(observed, visible_complete=complete)
    if related is not None: result.update(related)
    return result


def inspection_outcome(call, observed, *, visible_complete=True):
    """Typed inspection progress without copying retrieved code/instructions."""
    if isinstance(call, dict) and call.get('action') == 'read_skill':
        return skill_source_inspection(call, observed, visible_complete=visible_complete)
    from .self_inspection import inspection_call
    call = inspection_call(call)
    if call is None or not isinstance(observed, dict):
        return None
    from .self_inspection import validate_self_read
    try: params = validate_self_read(call.get('parameters'))
    except ValueError: return None
    if (observed.get('source') != 'pandora.own_memory.self_inspection'
            or observed.get('section') != params['section']):
        return None
    if params['section'] == 'tools' and observed.get('operation_tool') == 'mini_task':
        from .mini_task_contract import OPERATIONS
        alias = params['id']
        if (alias in OPERATIONS and '_' in alias and observed.get('matched_operation') == alias
                and observed.get('requested_id') == alias and observed.get('id') == 'mini_task'):
            # A verified documentation alias keeps the real guide identity and
            # continuation cursor. It never changes the executable tool call.
            params = dict(params, id='mini_task')
    if (('pointer' in params) != ('pointer' in observed) or params.get('pointer') != observed.get('pointer')
            or 'pointer' in params and observed.get('id') != params['id']):
        return None
    if (('compare_to' in params) != ('compare_to' in observed)
            or params.get('compare_to') != observed.get('compare_to')):
        return None
    if (params.get('view') != observed.get('view')
            or 'view' in params and params['id'] != observed.get('id')):
        return None
    if params.get('fields') != observed.get('fields'):
        return None
    status = ('disabled' if observed.get('disabled') is True else
              'selection_unavailable' if observed.get('selection_available') is False else
              'field_not_found' if observed.get('record_found') is True and observed.get('field_found') is False else
              'not_found' if observed.get('found') is False else
              'partial' if observed.get('truncated') is True or not visible_complete else 'complete')
    result = {'section': params['section'], 'id': params['id'], 'offset': params['offset'], 'status': status,
              'visible_complete': visible_complete is True}
    if params['section'] == 'tools':
        result['documentation_only'] = True
    if observed.get('offset_unit') in {'bytes', 'rows', 'characters', 'candidate_activity_rows', 'candidate_completed_activity_rows'}:
        result['offset_unit'] = observed['offset_unit']
    if type(observed.get('source_complete')) is bool:
        result['source_complete'] = observed['source_complete'] and visible_complete
    if observed.get('next_offset') is None:
        result['next_offset'] = None
    elif type(observed['next_offset']) is int and params['offset'] < observed['next_offset'] <= (4 * 1024**3 if params['section'] == 'references' else 1_000_000):
        result['next_offset'] = observed['next_offset']
    # A complete visible source page can offer its exact next read, instead
    # of asking the planner to reconstruct the identifier/offset combination.
    # This is a descriptive cursor, never an automatic dispatch or permission.
    source_page = (visible_complete and params['id'] and status not in {'not_found', 'disabled'}
            and observed.get('id') == params['id'] and observed.get('offset') == params['offset']
            and observed.get('offset_unit') == 'characters' and isinstance(observed.get('content'), str)
            and type(observed.get('full_content_chars')) is int
            and 0 <= params['offset'] + len(observed['content']) <= observed['full_content_chars'])
    if source_page:
        result['page_reaches_source_end'] = params['offset'] + len(observed['content']) == observed['full_content_chars']
    if (source_page and status == 'partial' and type(result.get('next_offset')) is int
            and params['offset'] + len(observed['content']) == result['next_offset']
            and result['next_offset'] < observed['full_content_chars']):
        result['next_read'] = {'action': 'read_self', 'parameters': dict(params, offset=result['next_offset'])}
    if (visible_complete and params['section'] == 'references' and observed.get('offset_unit') == 'bytes'
            and observed.get('id') == params['id'] and type(result.get('next_offset')) is int):
        result['next_read'] = {'action': 'read_self', 'parameters': dict(params, offset=result['next_offset'])}
    if isinstance(observed.get('rows'), list): result['record_count'] = len(observed['rows'])
    if params['section'] == 'artifacts' and isinstance(observed.get('rows'), list):
        from .owned_trash import design_artifact_metadata
        bindings = []
        for row in observed['rows'][:5]:
            if (not isinstance(row, dict) or row.get('kind') != 'artifact'
                    or not isinstance(row.get('id'), str)
                    or re.fullmatch(r'[0-9]{8}T[0-9]{6}-[a-f0-9]{10}', row['id']) is None):
                continue
            binding = design_artifact_metadata(row)
            if binding:
                bindings.append({'artifact_id': row['id'], **binding})
        if bindings:
            result['design_artifacts'] = bindings
    if observed.get('subject') == 'assistant_character' and params['section'] == 'state':
        result['subject'] = 'assistant_character'
        if params['id'] == observed.get('id') == 'state' and observed.get('scope') == 'character_state_snapshot':
            result['scope'] = 'character_state_snapshot'
    rows = observed.get('rows')
    if isinstance(rows, list):
        excerpts = [row for row in rows if isinstance(row, dict) and row.get('record_truncated') is True]
        result['record_values_complete'] = not excerpts and visible_complete
        if excerpts:
            result['truncated_record_ids'] = [row['id'] for row in excerpts
                if isinstance(row.get('id'), str) and re.fullmatch(r'[A-Za-z0-9_.:-]{1,140}', row['id'])][:10]
        if (visible_complete and status == 'partial' and observed.get('truncated') is True
                and observed.get('offset_unit') == 'rows' and observed.get('offset') == params['offset']
                and rows and type(result.get('next_offset')) is int
                and result['next_offset'] == params['offset'] + len(rows)):
            result['next_read'] = {'action': 'read_self', 'parameters': dict(params, offset=result['next_offset'])}
    if params.get('view') == 'fields':
        result.update(view='fields', scope='configuration_fields', values_included=False)
        for key in ('field_index_complete', 'selection_available'):
            if type(observed.get(key)) is bool: result[key] = observed[key]
        if (visible_complete and observed.get('offset') == params['offset']
                and type(result.get('next_offset')) is int):
            result['next_read'] = {'action': 'read_self', 'parameters': dict(params, offset=result['next_offset'])}
    if params.get('view') == 'records':
        result.update(view='records', scope='selected_json_records')
        result['record_values_complete'] = visible_complete and observed.get('omitted_values') is not True
        # End of the row selection and completeness of its values are separate.
        # A later page is not the whole source, even when that page is lossless.
        for key in ('page_exhausted', 'page_values_complete'):
            if visible_complete and type(observed.get(key)) is bool:
                result[key] = observed[key]
        for key in ('total_rows', 'selected_kind', 'omitted_values', 'document_sha256', 'sha256'):
            if key in observed: result[key] = observed[key]
        if 'fields' in params: result['fields'] = params['fields']
    hint = observed.get('field_index_read')
    if (visible_complete and params['section'] in {'configuration', 'activities', 'work_items', 'harness_workflows', 'harness_runs'} and status == 'field_not_found'
            and isinstance(hint, dict) and hint.get('action') == 'read_self'):
        try: hint_params = validate_self_read(hint.get('parameters'))
        except ValueError: pass
        else:
            if (hint_params.get('view') == 'fields' and hint_params['id'] == params['id']
                    and hint_params['section'] == params['section']):
                result['field_index_read'] = {'action': 'read_self', 'parameters': hint_params}
    comparison = observed.get('comparison')
    if ('compare_to' in params and isinstance(comparison, dict)
            and comparison.get('ids') == [params['id'], params['compare_to']]
            and comparison.get('status') in {'same_content', 'different_content', 'unavailable'}
            and comparison.get('basis') in {'selected_JSON_serialization', 'captured_UTF8_source'}
            and type(comparison.get('contents_complete')) is bool):
        result['comparison'] = {key: comparison[key] for key in ('ids', 'status', 'basis', 'contents_complete')}
        if comparison['status'] == 'unavailable': result['status'] = 'comparison_unavailable'
    if (params['section'] == 'configuration' and params['id'] == observed.get('id')
            and observed.get('version') in {'baseline', 'current'}):
        result['configuration_version'] = observed['version']
    if 'pointer' in params and params['id'] == observed.get('id') and params['pointer'] == observed.get('pointer'):
        result.update(pointer=params['pointer'], scope='selected_json_value')
        for key in ('record_found', 'field_found', 'selection_available'):
            if type(observed.get(key)) is bool: result[key] = observed[key]
    if params['section'] == 'tasks':
        # This counter describes the snapshot's whole queue, even when rows
        # are filtered/paged. A missing exact job is still not an empty queue.
        active = observed.get('active_count')
        if type(active) is int and 0 <= active <= 1_000_000:
            result['unfinished_jobs_in_whole_queue'] = active
        count = observed.get('snapshot_job_count')
        if type(count) is int and 0 <= count <= 1_000_000:
            result['jobs_in_snapshot'] = count
    if params['section'] == 'drafts':
        result['draft_view'] = 'text_record' if params['id'] else 'title_index_only'
        if not params['id'] and isinstance(observed.get('rows'), list):
            result['available_draft_ids'] = [row['id'] for row in observed['rows'][:5]
                if isinstance(row, dict) and is_test_id(row.get('id'))]
            result['complete_text_ids'] = [row['id'] for row in observed['rows'][:5]
                if isinstance(row, dict) and is_test_id(row.get('id')) and row.get('full_text_included') is True and
                isinstance(row.get('text'), str) and visible_complete]
            if result['complete_text_ids']: result['draft_view'] = 'text_search_results'
    if params['section'] == 'code_jobs' and params['id'] and observed.get('code_job'):
        # Only fixed host metadata reaches routing. Source, goal, errors and
        # generated instructions remain in the untrusted detailed observation.
        from .coding_proposals import validate_job_observation
        job = observed['code_job']
        try:
            validate_job_observation(job, currency=True)
            if job['id'] != params['id']:
                raise ValueError('Mismatched job metadata.')
        except (ValueError, TypeError): pass
        else:
            result['code_job'] = dict(job)
            from .proposal_installation import installation_outcome, skill_tests_outcome
            installation = installation_outcome(observed.get('current_installation'), job, observed.get('sha256'))
            if installation is not None: result['current_installation'] = installation
            tests = skill_tests_outcome(observed.get('current_skill_tests'), installation)
            if tests is not None: result['current_skill_tests'] = tests
            sources = observed.get('consultation_sources')
            if (isinstance(sources, dict) and sources.get('job_id') == params['id']
                    and sources.get('scope') == 'captured_record_references_only'
                    and sources.get('test_case_values_included') is False
                    and isinstance(sources.get('reads'), list) and 1 <= len(sources['reads']) <= 3):
                reads = sources['reads']
                if all(isinstance(read, dict) and set(read) == {'action', 'parameters'} and read['action'] == 'read_self'
                       and isinstance(read['parameters'], dict) and set(read['parameters']) == {'section', 'id'}
                       and read['parameters']['section'] in {'skill_tests', 'activities', 'agenda', 'drafts'}
                       and is_test_id(read['parameters']['id']) for read in reads):
                    result['source_record_reads'] = deepcopy(reads)
                    result['test_case_values_included'] = False
            from .expert_evidence import evidence_outcome
            evidence = evidence_outcome(observed.get('consultation_evidence'), params['id'],
                sources.get('source_sha256') if isinstance(sources, dict) else None, visible_complete=visible_complete)
            if evidence is not None: result.update(evidence)
            frame = observed.get('consultation_advice')
            if (job.get('kind') == 'consultation' and job['status'] == 'reviewed'
                    and isinstance(frame, dict) and frame.get('job_id') == params['id']
                    and frame.get('advice_complete') is True and frame.get('advice_verified') is False):
                result['advice_complete'] = visible_complete is True
                result['advice_verified'] = False
    return result


def decision_outcome(call, observed):
    """Project the dispatcher's no-question receipt, not arbitrary skill text."""
    if not isinstance(observed, dict) or call.get('action') not in {'ask_user', 'run_skill'}:
        return None
    action, params = call['action'], call.get('parameters') or {}
    decision = observed if action == 'ask_user' else observed.get('decision')
    if (not isinstance(decision, dict) or decision.get('status') != 'decision_needed'
            or decision.get('provenance') != 'host_decision_policy'
            or decision.get('waiting_for_user') is not False or decision.get('question_created') is not False
            or decision.get('executed') is not False):
        return None
    if action == 'run_skill':
        count, remaining = observed.get('next_step'), observed.get('remaining_steps')
        steps, results = observed.get('resolved_steps'), observed.get('results')
        if (observed.get('status') != 'decision_needed' or observed.get('waiting_for_user') is not False
                or observed.get('skill_prepared') is not True
                or observed.get('skill_id') != params.get('id') or observed.get('revision') != params.get('revision')
                or type(count) is not int or count < 1 or type(remaining) is not int or remaining < 0
                or not isinstance(steps, list) or len(steps) != count + remaining
                or not isinstance(results, list) or len(results) != count):
            return None
        step, last = steps[count - 1], results[-1]
        if (not isinstance(step, dict) or step.get('action') != 'ask_user'
                or not isinstance(last, dict) or last.get('action') != 'ask_user'):
            return None
        # The runner stores only a bounded excerpt. Match that exact host
        # projection; JavaScript's returned text cannot supply these fields.
        if last.get('excerpt') != json.dumps(decision, ensure_ascii=False, default=str)[:900]:
            return None
        params = step.get('parameters') or {}
    question, options = decision.get('proposed_question'), decision.get('options')
    if (not isinstance(question, str) or not 1 <= len(question) <= 400
            or question != params.get('text') or not isinstance(options, list)
            or options != list(params.get('options', ())) or len(options) > 12
            or any(not isinstance(option, str) or not 1 <= len(option) <= 120 for option in options)):
        return None
    return {'status': 'decision_needed', 'waiting_for_user': False, 'question_created': False,
            'proposed_question': question, 'options': options,
            'provenance': 'host_decision_policy'}


def skill_outcome(call, observed, *, test_id=None):
    action = call.get('action')
    if action == 'adopt_skill': action = 'update_skill'
    if action not in {'test_skill', 'update_skill'}:
        return None
    unavailable = {'status': 'test_evidence_unavailable' if action == 'test_skill' else 'save_evidence_unavailable'}
    if not isinstance(observed, dict):
        return unavailable
    params = call.get('parameters') or {}
    if action == 'update_skill' and params.get('expected_revision') == 0 and 'proposal_id' in params:
        from .skill_creation import creation_outcome
        return creation_outcome(call, observed, test_id=test_id)
    try:
        reference = validate_skill_reference({
            'id': observed.get('skill_id') if action == 'test_skill' else observed.get('id'),
            'revision': observed.get('revision')})
    except (ValueError, TypeError):
        return unavailable
    if reference['id'] != params.get('id'):
        return unavailable
    identity = {'skill_id': reference['id'], 'revision': reference['revision']}
    if action == 'update_skill':
        previous = params.get('expected_revision')
        automatic = observed.get('automatic_test')
        suite = params.get('from_test')
        suites = None
        if automatic is not None:
            shared = {'tested_revision', 'definition_sha256', 'case_count', 'selection'}
            single = (isinstance(automatic, dict) and set(automatic) == shared | {'from_test', 'evidence_activity'}
                      and is_test_id(automatic['from_test']) and is_test_id(automatic['evidence_activity'])
                      and automatic['selection'] == 'largest_passed_current_revision')
            grouped_auto = (isinstance(automatic, dict) and set(automatic) == shared | {'from_tests', 'evidence_activities'}
                      and isinstance(automatic['from_tests'], list) and isinstance(automatic['evidence_activities'], list)
                      and 2 <= len(automatic['from_tests']) <= MAX_SAVED_SUITES
                      and len(automatic['evidence_activities']) == len(automatic['from_tests'])
                      and all(is_test_id(item) for item in automatic['from_tests'] + automatic['evidence_activities'])
                      and len(set(automatic['from_tests'])) == len(automatic['from_tests'])
                      and len(set(automatic['evidence_activities'])) == len(automatic['evidence_activities'])
                      and automatic['selection'] == 'combined_passed_current_revision')
            if ('from_test' in params or not (single or grouped_auto) or
                    type(automatic['tested_revision']) is not int or automatic['tested_revision'] != previous or
                    type(automatic['case_count']) is not int or not 1 <= automatic['case_count'] <= MAX_RESOLVED_TEST_CASES or
                    not isinstance(automatic['definition_sha256'], str) or
                    re.fullmatch(r'[a-f0-9]{64}', automatic['definition_sha256']) is None):
                return unavailable
            suite = automatic.get('from_test')
            suites = automatic.get('from_tests')
        if suite is not None or suites is not None:
            if type(previous) is not int or previous < 1 or type(observed.get('candidate_saved')) is not bool:
                return unavailable
            saved = observed['candidate_saved']
            if reference['revision'] != previous + int(saved): return unavailable
            tests = observed.get('candidate_tests')
            tested = skill_outcome({'action': 'test_skill', 'parameters': {'id': params['id'],
                'revision': previous + 1, **({'from_tests': suites} if suites is not None else {'from_test': suite})}},
                tests, test_id=test_id if suites is not None else None)
            if tested['status'] != ('tests_passed' if saved else 'tests_failed'): return unavailable
            if automatic is not None and tested.get('tests_total') != automatic['case_count']: return unavailable
            coverage = observed.get('regression_coverage')
            if coverage is not None:
                if not _valid_regression_coverage(coverage, previous, tests.get('cases_sha256'), tested['tests_total']):
                    return unavailable
            if 'proposal_id' in params:
                from .proposal_adoption import proposal_receipt_matches
                if not proposal_receipt_matches(params, observed.get('proposal_receipt'), tests.get('definition_sha256')):
                    return unavailable
            elif 'edits' in params:
                from .skill_patches import patch_receipt_matches
                if not patch_receipt_matches(params, observed.get('patch_receipt'), tests.get('definition_sha256')):
                    return unavailable
            else:
                key = 'code' if 'code' in params else 'steps'
                if key not in params: return unavailable
                definition = {'id': params['id'], 'revision': previous + 1,
                              'kind': 'javascript' if key == 'code' else 'workflow', key: params[key]}
                try:
                    digest = hashlib.sha256(json.dumps(definition, ensure_ascii=False, allow_nan=False,
                        sort_keys=True, separators=(',', ':')).encode('utf-8')).hexdigest()
                except (ValueError, TypeError, UnicodeError): return unavailable
                if tests.get('definition_sha256') != digest: return unavailable
            return {**tested, **identity, 'status': 'skill_saved_tested' if saved else 'candidate_tests_failed',
                    'candidate_revision': previous + 1, 'candidate_saved': saved,
                    **({'regression_coverage': {key: coverage[key] for key in
                        (('status', 'omitted_case_count') if coverage['status'] == 'compared' else ('status',))}}
                        if coverage is not None and (coverage['status'] != 'compared' or coverage['omitted_case_count']) else {}),
                    **({'automatic_test': True} if automatic is not None else {})}
        if type(previous) is not int or reference['revision'] != previous + 1:
            return unavailable
        if 'proposal_id' in params:
            return unavailable  # Proposal adoption always requires regression evidence.
        if 'edits' in params:
            from .skill_patches import patch_receipt_matches
            if observed.get('kind') != 'javascript' or not isinstance(observed.get('code'), str): return unavailable
            definition = {'id': params['id'], 'revision': previous + 1, 'kind': 'javascript', 'code': observed['code']}
            digest = hashlib.sha256(json.dumps(definition, ensure_ascii=False, allow_nan=False,
                sort_keys=True, separators=(',', ':')).encode('utf-8')).hexdigest()
            if not patch_receipt_matches(params, observed.get('patch_receipt'), digest): return unavailable
            if observed['patch_receipt']['candidate_sha256'] != hashlib.sha256(observed['code'].encode('utf-8')).hexdigest():
                return unavailable
        return {'status': 'skill_saved_unverified', **identity}
    rows = observed.get('cases')
    requested = params.get('cases')
    fingerprint = (isinstance(observed.get('cases_sha256'), str) and
                   re.fullmatch(r'[a-f0-9]{64}', observed['cases_sha256']) is not None)
    reused = ('from_test' in params and 'cases' not in params and 'from_tests' not in params and is_test_id(params['from_test'])
              and observed.get('reused_test_id') == params['from_test']
              and is_test_id(observed.get('source_test_id'))
              and fingerprint)
    ids, roots = params.get('from_tests'), observed.get('source_test_ids')
    grouped = ('from_tests' in params and 'from_test' not in params and 'cases' not in params and
               isinstance(ids, list) and 2 <= len(ids) <= MAX_SAVED_SUITES and
               all(is_test_id(item) for item in ids) and len(set(ids)) == len(ids) and
               observed.get('reused_test_ids') == ids and isinstance(roots, list) and len(roots) == len(ids) and
               all(is_test_id(item) for item in roots) and fingerprint)
    if (reference['revision'] != params.get('revision') or
            not isinstance(rows, list) or not 1 <= len(rows) <= (MAX_RESOLVED_TEST_CASES if reused or grouped else MAX_TEST_CASES) or
            not (reused or grouped or ('from_test' not in params and 'from_tests' not in params and isinstance(requested, list) and len(requested) == len(rows))) or
            type(observed.get('passed')) is not bool or
            type(observed.get('actions_executed')) is not int or observed['actions_executed'] != 0 or
            any(not isinstance(row, dict) or type(row.get('passed')) is not bool for row in rows)):
        return unavailable
    passed = sum(row['passed'] for row in rows)
    if observed['passed'] != (passed == len(rows)):
        return unavailable
    suite_id = observed.get('source_test_id') if reused else test_id
    return {'status': 'tests_passed' if observed['passed'] else 'tests_failed', **identity,
            **({'suite_id': suite_id} if is_test_id(suite_id) else {}),
            'tests_total': len(rows), 'tests_passed': passed,
            'failed_cases': [index for index, row in enumerate(rows, 1) if not row['passed']]}


def _valid_regression_coverage(value, revision, cases_sha256, selected_count):
    """Only bounded host metadata reaches the selector, never case contents."""
    if not isinstance(value, dict) or type(value.get('source_revision')) is not int or value['source_revision'] != revision:
        return False
    if value.get('status') == 'unavailable':
        return set(value) == {'status', 'source_revision'}
    fields = {'status', 'source_revision', 'definition_sha256', 'selected_cases_sha256',
              'known_case_count', 'covered_case_count', 'omitted_case_count', 'omitted_suite_count',
              'omitted_suite_ids', 'suite_ids_truncated'}
    if set(value) != fields or value['status'] != 'compared': return False
    if any(not isinstance(value[key], str) or re.fullmatch(r'[a-f0-9]{64}', value[key]) is None
           for key in ('definition_sha256', 'selected_cases_sha256')): return False
    if value['selected_cases_sha256'] != cases_sha256: return False
    if any(type(value[key]) is not int or not 0 <= value[key] <= 64 * MAX_RESOLVED_TEST_CASES
           for key in ('known_case_count', 'covered_case_count', 'omitted_case_count')): return False
    if value['known_case_count'] != value['covered_case_count'] + value['omitted_case_count']: return False
    if value['covered_case_count'] > selected_count: return False
    count, ids = value['omitted_suite_count'], value['omitted_suite_ids']
    return (type(count) is int and 0 <= count <= 64 and isinstance(ids, list) and
            len(ids) == min(count, 8) and all(is_test_id(item) for item in ids) and len(set(ids)) == len(ids) and
            type(value['suite_ids_truncated']) is bool and value['suite_ids_truncated'] == (count > 8) and
            (count > 0) == (value['omitted_case_count'] > 0))


def code_job_outcome(call, observed):
    from .self_inspection import inspection_call
    call = inspection_call(call) or call
    if not isinstance(observed, dict): return None
    inspection = None
    if call.get('action') == 'read_self':
        inspection = inspection_outcome(call, observed)
        row = (inspection or {}).get('code_job')
    elif call.get('action') == 'code_assist':
        row = observed
    else: return None
    if not isinstance(row, dict): return None
    from .coding_proposals import validate_code_job_id, validate_job_observation, ACTIVE, TERMINAL
    if row.get('kind') in {'consultation', 'planning'}:
        try: validate_job_observation({key: row.get(key) for key in ('id', 'kind', 'status')})
        except ValueError: return None
        status = 'complete' if row['status'] == 'reviewed' else row['status']
        return {'status': ('expert_plan_' if row['kind'] == 'planning' else 'expert_consultation_') + status, 'proposal_id': row['id'],
                'kind': row['kind'], 'installed': False, 'tests_run': False, 'advice_verified': False}
    try:
        validate_code_job_id(row.get('id'))
        if row.get('kind') == 'creation':
            validate_job_observation({key:row.get(key) for key in ('id','status','kind','skill_id','source_revision')})
        else: validate_skill_reference({'id': row.get('skill_id'), 'revision': row.get('source_revision')})
        if row.get('status') not in ACTIVE | TERMINAL: return None
    except (ValueError, TypeError): return None
    review = row['status'] == 'reviewed'
    status = 'stale' if row['status'] in {'ready', 'reviewed'} and row.get('source_current') is False else row['status']
    outcome = ('code_review_stale' if status == 'stale' else 'code_review_complete') if review else 'code_proposal_' + status
    return {'status': outcome, 'proposal_id': row['id'],
            'skill_id': row['skill_id'], 'source_revision': row['source_revision'],
            **({'kind':'creation'} if row.get('kind') == 'creation' else {}),
            'installed': False, 'tests_run': False,
            **({'current_installation': inspection['current_installation']} if inspection and 'current_installation' in inspection else {}),
            **({'current_skill_tests': inspection['current_skill_tests']} if inspection and 'current_skill_tests' in inspection else {}),
            **({'source_current': row['source_current']} if type(row.get('source_current')) is bool else {})}


OUTCOME_NOTES = {
    'email_sent': 'SMTP accepted this owner-only message; inbox delivery or reading is not confirmed. Retain its receipt; do not send it again.',
    'email_queued': 'The owner-only message is queued, not confirmed sent. Retain its receipt and check status later; do not submit duplicate sends.',
    'email_failed': 'The email was not confirmed sent. Report the actual receipt error; do not claim delivery or resend automatically.',
    'email_unknown': 'Email delivery is uncertain. Do not resend automatically; check the observed receipt_id later.',
    'email_ready': 'Owner email configuration is ready. No email was sent by this status check.',
    'email_unavailable': 'Owner email setup is unavailable; no email was sent by this status check.', 
    'decision_needed': 'No user question was created and no answer is awaited. Choose routine details yourself from goals and evidence; record assumptions as your own, never as owner facts or permission. Missing credentials or external authority remain unavailable; choose other permitted work or rest. A stopped workflow tail did not run.',
    'sequence_preview': 'Compared proposed steps with historical observations. No steps ran. The projection grants no permission and provides no verification.',
    'execution_completed': 'The VM operation completed. Inspect saved outputs and test results against the requested goal before claiming the task is verified. Continue the next authorized step when needed.',
    'execution_failed': 'The VM operation failed. Use saved evidence, correct the cause, rerun, and check saved outputs. Partial files may exist. Report observed evidence accurately.',
    'review_unavailable': 'The visual report was rejected. No verdict on the work. Use the saved image if further review is needed.',
    'inspection_completed': 'The inspection succeeded. The observed run failed. Use the diagnostic to decide a correction or report a concrete blocker.',
    'execution_running': 'Run in progress. Use same-revision status and output to assess behavior. Starting a run does not verify the result.',
    'prerequisite_required': 'The host blocked execution because this visual project still needs a saved generated concept. No VM operation started. Inspect concept_prerequisite, choose a supplied reference when present and use design_generate; wait for the image worker to save the result before resuming CAD. A text brief, queued request or CAD render does not satisfy this requirement.',
    'source_edit_rejected': 'The proposed edit was identical to saved source. No source changed or code ran. Inspect the source_recovery choices; use the existing source if it is already correct, or make a real repair. Do not repeat the same edit or claim execution.',
    'plan_evidence_compared': 'Read-only comparison of selected historical receipts with unverified plan predicates. Matched is action evidence only; pending means no matching selected evidence, not proof work was never done. Review original request and current state before deciding further work. Whole-task coverage/completion and request-context association remain unverified; no actions ran from this comparison.',
    'expert_plan_queued': 'Plan queued on the CPU expert; acknowledge once and inspect code_jobs later. No same-turn polling. Other conversation can continue.',
    'expert_plan_running': 'The expert is planning in the background; no proposed steps have executed.',
    'expert_plan_complete': 'Unverified plan available. task_plan_complete describes frame coverage only. Read the original captured request and current tools before acting. No steps executed; overall task coverage and completion remain unverified.',
    'expert_plan_failed': 'Planning failed; inspect the error. No steps executed.',
    'expert_plan_cancelled': 'Planning cancelled; no steps executed.',
    'repair_pending': 'Repair continues in the background, not saved. Acknowledge this observed status unless another independent action is requested. No same-turn polling, duplicate requests or separate adoption. A later turn may use repair_skill status.',
    'repair_completed': 'The exact repair was saved after the original tests passed. This is historical; check current_matches_saved when describing the current revision.',
    'repair_rejected': 'The proposed repair failed original tests and was not saved. Keep the expectations unchanged.',
    'repair_failed': 'Repair stopped with a failure. Inspect its record; save_status records whether any work was retained.',
    'repair_cancelled': 'Repair was cancelled. Inspect save_status for retained work.',
    'repair_interrupted': 'Repair was interrupted. Inspect retained evidence before retrying.',
    'repair_deleted': 'Only the terminal repair record was deleted; the skill and proposal history were not deleted.',
    'repair_evidence_unavailable': 'Repair status could not be verified; do not claim completion.',
    'expert_consultation_queued': 'Consultation is queued on the background CPU expert. Acknowledge once; read_self code_jobs later for progress/advice. No work was executed from its advice.',
    'expert_consultation_running': 'The background expert is still considering captured evidence. Other conversation may continue; no advice is ready yet.',
    'expert_consultation_complete': 'Unverified advice is available. A complete consultation_advice frame contains its findings/step/check; underlying captured evidence may still be paged. Advice is not code, a test, a permission or an executed action.',
    'expert_consultation_failed': 'The consultation failed; inspect its error. No model advice was executed or installed.',
    'expert_consultation_cancelled': 'The consultation was cancelled; no model advice was executed or installed.',
    'code_review_complete': 'Unverified advice about the pinned source is available in this job. Read all result pages before summarizing. No tests or installation occurred; a review cannot be adopted as code.',
    'code_review_stale': 'This review describes an older or disabled source. It cannot be adopted or treated as findings about the current revision. Inspect the pinned and current sources before using its advice.',
    'draft_saved': 'Saved in the activity graph, not yet a file. If the user also requested a text file, export_draft with draft_id next; otherwise reply.',
    'draft_exported': 'Exact text was exported to the returned local path. This is not publication or execution.',
    'draft_export_reused': 'The existing export already has the exact bytes; no duplicate file was created.',
    'draft_evidence_unavailable': 'Draft save/export evidence was inconsistent; do not claim a saved file.',
    'code_proposal_stale': 'The proposal no longer matches the current enabled source. Do not adopt it or rewrite the skill to force it in. Inspect the current revision; request fresh coding help only if authorized.',
    'code_proposal_queued': 'Coding help is queued, not completed or installed. A brief acknowledgement is enough; use read_self code_jobs later for status.',
    'code_proposal_running': 'The background expert is still working. No candidate tests or installation have occurred.',
    'code_proposal_ready': 'The background job produced a draft; its installed/tests_run flags describe that job only. Use current_installation, when present, for the current skill state; this snapshot does not verify adoption provenance. current_skill_tests separately summarizes bounded saved tests without execution. If adoption is requested and still needed, call adopt_skill with proposal_id; new creation uses expected_revision0 and captured cases, existing revisions use saved regressions. A reply promising adoption does not do it.',
    'code_proposal_failed': 'The coding request failed. It did not test or install a skill. Inspect its error before deciding whether to request another proposal.',
    'code_proposal_cancelled': 'The coding request was cancelled. It did not install a skill.',
    'tests_passed': 'The supplied cases passed for this exact revision. This is not proof of general correctness.',
    'tests_failed': 'The test call finished but some cases failed. Report the failure; repair only when requested or already authorized, then retest the new revision.',
    'test_evidence_unavailable': 'The test call returned no consistent verifiable case summary. Do not claim that tests passed.',
    'skill_saved_unverified': 'Tests have NOT run for this new revision. If the user requested testing or verification, the next action is test_skill on this revision with the original cases. Do not stop at a promise to test.',
    'save_evidence_unavailable': 'The returned save evidence is incomplete or inconsistent. Inspect the registry before claiming a saved revision.',
    'candidate_tests_failed': 'The proposed code failed the original cases and was NOT saved. The previous skill revision remains unchanged. Use the failure evidence to revise the proposal with the same from_test suite; do not retest the unchanged head as if a repair was installed.',
    'skill_saved_tested': 'The proposed definition passed the original supplied cases and that exact definition was saved. This is limited regression evidence, not proof of general correctness.',
}


def verified_configuration_failure(receipt):
    """If the latest exact config lookup failed, do not invent its value.

    This only replaces a terminal reply; the model can still select a corrected
    read or another authorized action. A later observation clears this guard.
    """
    call = receipt.get('call') or {}
    inspection = receipt.get('inspection') or {}
    if call.get('action') != 'read_self' or receipt.get('ok') is not True:
        return None
    from .self_inspection import validate_self_read
    try: params = validate_self_read(call.get('parameters'))
    except ValueError: return None
    if params['section'] != 'configuration' or not params['id'] or inspection.get('id') != params['id']:
        return None
    if inspection.get('status') == 'comparison_unavailable' and 'compare_to' in params:
        return ('I could not compare ' + params['id'] + ' with ' + params['compare_to']
                + ': a captured record or requested JSON value was unavailable.')
    if inspection.get('status') == 'not_found':
        return 'The configuration record ' + params['id'] + ' was not found.'
    if 'pointer' not in params or inspection.get('pointer') != params['pointer']:
        return None
    if inspection.get('status') == 'field_not_found':
        return ('JSON field ' + json.dumps(params['pointer'], ensure_ascii=False) + ' was not found in '
                + params['id'] + '. I do not have a verified value for it.')
    if inspection.get('status') == 'selection_unavailable':
        return 'The captured record ' + params['id'] + ' could not be read as unambiguous JSON; the requested value is unavailable.'
    return None


def verified_configuration_report(receipt):
    """Report lookup/discovery/comparison limits when the planner stops early."""
    failed = verified_configuration_failure(receipt)
    if failed is not None: return failed
    call = receipt.get('call') or {}
    from .self_inspection import validate_self_read
    try: params = validate_self_read(call.get('parameters'))
    except ValueError: return None
    inspection = receipt.get('inspection') or {}
    if (call.get('action') == 'read_self' and receipt.get('ok') is True
            and params.get('view') == inspection.get('view') == 'fields'
            and params['id'] == inspection.get('id')):
        if inspection.get('selection_available') is False:
            return 'The configuration field list for ' + params['id'] + ' is unavailable.'
        count = inspection.get('record_count', 0)
        coverage = ' The bounded field scan is incomplete.' if inspection.get('field_index_complete') is False else ''
        return ('Read ' + str(count) + ' matching field paths from ' + params['id']
                + '; their values were not included.' + coverage)
    comparison = inspection.get('comparison') or {}
    if (call.get('action') != 'read_self' or receipt.get('ok') is not True
            or params.get('section') != 'configuration' or 'compare_to' not in params
            or comparison.get('ids') != [params.get('id'), params['compare_to']]
            or comparison.get('contents_complete') is not False
            or comparison.get('basis') not in {'selected_JSON_serialization', 'captured_UTF8_source'}
            or comparison.get('status') not in {'same_content', 'different_content'}):
        return None
    subject = 'Selected JSON content' if comparison['basis'] == 'selected_JSON_serialization' else 'Captured source content'
    relation = 'matches' if comparison['status'] == 'same_content' else 'differs'
    return (subject + ' ' + relation + ' between ' + params['id'] + ' and ' + params['compare_to']
            + '. Full values were not included; their individual contents are not yet visible in this comparison.')


def partial_state_report(receipt, result):
    """Do not let a stopped partial state read invent unseen state values."""
    inspection = receipt.get('inspection') or {}
    call = receipt.get('call') or {}
    if (receipt.get('ok') is not True or call.get('action') != 'read_self'
            or (call.get('parameters') or {}).get('section') != 'state'
            or inspection.get('section') != 'state'
            or not (inspection.get('status') == 'partial' or inspection.get('record_values_complete') is False)):
        return None
    observed = result.get('result', result) if isinstance(result, dict) else {}
    values = []
    if (isinstance(observed, dict) and inspection.get('visible_complete') is True
            and observed.get('source') == 'pandora.own_memory.self_inspection'
            and observed.get('section') == 'state' and observed.get('offset') == inspection.get('offset')):
        rows = observed.get('rows')
        for row in rows[:10] if isinstance(rows, list) else []:
            if (not isinstance(row, dict) or row.get('record_truncated') is True
                    or not isinstance(row.get('id'), str) or not row['id'].startswith('state.')
                    or re.fullmatch(r'[A-Za-z0-9_.:-]{1,140}', row['id']) is None
                    or type(row.get('value')) not in (str, int, float, bool, type(None))):
                continue
            try: value = json.dumps(row['value'], ensure_ascii=False, allow_nan=False)
            except (ValueError, OverflowError): continue
            if len(value) <= 80: values.append(row['id'] + ' = ' + value)
    observed_text = ' Observed: ' + '; '.join(values) + '.' if values else ''
    return 'The state inspection is partial.' + observed_text + ' Other values are not established by this page.'


def inspection_reply_notice(receipt):
    """Show actual coverage limits if a reply ends after incomplete inspection."""
    from .self_inspection import inspection_call, validate_self_read
    original = receipt.get('call') or {}
    inspection = receipt.get('inspection') or {}
    if receipt.get('ok') is not True:
        return None
    if original.get('action') == 'read_skill':
        try: reference = validate_skill_reference(original.get('parameters'))
        except (ValueError, TypeError): return None
        if any(inspection.get(key) != value for key, value in reference.items()): return None
        params = {'section': 'skills'}
    else:
        call = inspection_call(original)
        if call is None: return None
        try:
            params = validate_self_read(call['parameters'])
        except (KeyError, ValueError):
            return None
    if inspection.get('section') != params['section']:
        return None
    if inspection.get('status') == 'partial':
        return 'The ' + params['section'] + ' inspection is partial; this answer covers only the data read.'
    if inspection.get('record_values_complete') is False:
        return 'Some ' + params['section'] + ' entries were shown only as excerpts.'
    return None


class VerifiedReportLedger:
    """At most three actual tool results per turn; refresh the same record in place."""
    def __init__(self):
        self.reports = {}

    def record(self, receipt, report):
        outcome = receipt.get('outcome') or {}
        key = next(((field, outcome[field]) for field in ('receipt_id', 'repair_id', 'proposal_id', 'draft_id')
                    if isinstance(outcome.get(field), str)), None)
        if key is None and isinstance(outcome.get('skill_id'), str):
            key = ('skill', outcome['skill_id'], outcome.get('revision'))
        if key is None:
            call = receipt.get('call') or {}
            key = ('action', call.get('action'))
        if key in self.reports or len(self.reports) < 3:
            self.reports[key] = report
        return ' '.join(self.reports.values())

    def clear(self):
        self.reports.clear()


def verified_skill_report(receipt):
    """Terminal operation status from host evidence, never model-written prose.

    The controller retains independent verified reports in a bounded ledger.
    A later observation of the same record refreshes its earlier report.
    """
    action = (receipt.get('call') or {}).get('action')
    outcome = receipt.get('outcome') or {}
    status = outcome.get('status', '')
    if action == 'email_owner':
        return OUTCOME_NOTES.get(status, 'Email delivery is unconfirmed; inspect its receipt.')
    if status.startswith('repair_') and receipt.get('ok') is True:
        identifier = outcome['repair_id']
        if status == 'repair_pending': return 'Repair ' + identifier + ' is ' + outcome['stage'] + '; it has not been saved yet. You can keep talking.'
        if status == 'repair_completed':
            current = ' The current source has since changed or been disabled.' if outcome.get('current_matches_saved') is False else ''
            return f"Repair saved {outcome['skill_id']} revision {outcome['saved_revision']}; all {outcome['tests_total']} original supplied tests passed." + current
        if status == 'repair_rejected': return f"The repair was not saved: {outcome['tests_passed']} of {outcome['tests_total']} original supplied tests passed."
        if status == 'repair_deleted': return 'Deleted the repair record; its skill and proposal history remain.'
        if status == 'repair_evidence_unavailable': return 'I cannot verify that repair’s outcome.'
        retained = ' A source change may have been retained; inspect its record.' if outcome.get('save_status') == 'saved_unverified' else ''
        return 'Repair ' + identifier + ' is ' + outcome['stage'] + '.' + retained
    if action == 'repair_skill' and receipt.get('ok') is not True:
        return 'The repair operation failed; inspect its recorded error.'
    if action in {'write_draft', 'export_draft'}:
        if receipt.get('ok') is not True: return 'The draft ' + ('export' if action == 'export_draft' else 'save') + ' failed. See its recorded error.'
        outcome = receipt.get('outcome') or {}; status = outcome.get('status')
        presentation = ' An on-screen preview could not be refreshed.' if receipt.get('presentation_incomplete') is True else ''
        if status == 'draft_saved':
            return ('Saved a new draft linked to the previous version; the original was not edited.'
                    if outcome.get('revises') else 'Saved the draft in Pandora.') + presentation
        if status in {'draft_exported', 'draft_export_reused'}:
            prefix = 'The matching export is already at ' if status == 'draft_export_reused' else 'Exported the draft to '
            return prefix + outcome['path'] + '.' + presentation
        return 'I could not verify the draft save or export.'
    if action == 'adopt_skill': action = 'update_skill'
    if action in {'code_assist', 'compare_plan', 'read_self'} and receipt.get('ok') is True:
        outcome = receipt.get('outcome') or {}
        identifier = outcome.get('proposal_id')
        from .coding_proposals import validate_code_job_id
        try: validate_code_job_id(identifier)
        except ValueError: return None
        status = outcome.get('status')
        from .self_inspection import inspection_call
        if status == 'plan_evidence_compared':
            pending='Pending proposed steps: '+', '.join(str(i+1) for i in outcome['pending_steps'])+'. ' if outcome['pending_steps'] else ''
            return ('The last comparison matched '+str(len(outcome['matched_steps']))+' of '+str(outcome['total_steps'])+
                    ' proposed steps against selected saved results; '+str(len(outcome['pending_steps']))+
                    ' had no matching selected evidence. '+pending+'Overall task completion remains unverified.')
        if inspection_call(receipt.get('call')) is not None and status in {'expert_consultation_queued', 'code_proposal_queued', 'expert_plan_queued'}:
            return 'Background expert job ' + identifier + ' is queued; no new work was requested.'
        if status == 'expert_plan_queued': return 'Queued background planning as ' + identifier + '.'
        if status == 'expert_plan_running': return 'Planning job ' + identifier + ' is still running.'
        if status == 'expert_plan_failed': return 'Planning job ' + identifier + ' failed; no steps were executed.'
        if status == 'expert_plan_cancelled': return 'Planning job ' + identifier + ' was cancelled.'
        if status == 'expert_consultation_queued': return 'Queued background advice as ' + identifier + '.'
        if status == 'expert_consultation_running': return 'Background consultation ' + identifier + ' is still running.'
        if status == 'expert_consultation_failed': return 'Background consultation ' + identifier + ' failed; no advice was executed.'
        if status == 'expert_consultation_cancelled': return 'Background consultation ' + identifier + ' was cancelled.'
        if status == 'code_proposal_queued': return 'Queued coding help as ' + identifier + '.'
        if status == 'code_proposal_running': return 'Coding job ' + identifier + ' is still running.'
        if status in {'code_proposal_ready', 'code_proposal_stale'} and outcome.get('current_installation'):
            from .proposal_installation import installation_report
            return installation_report(outcome['current_installation'], outcome.get('current_skill_tests'))
        if status == 'code_proposal_ready':
            return 'Proposal ' + identifier + ' is ready; its job record does not confirm testing or installation.'
        if status == 'code_proposal_stale':
            return 'The proposal’s source no longer matches the current enabled skill. Inspect the current revision before adopting it.'
        if status == 'code_proposal_failed': return 'Coding job ' + identifier + ' failed; no installation was confirmed.'
        if status == 'code_proposal_cancelled': return 'Coding job ' + identifier + ' was cancelled.'
    if action not in {'test_skill', 'update_skill'}: return None
    if receipt.get('ok') is not True:
        return 'The skill ' + ('test' if action == 'test_skill' else 'update') + ' call failed. See its recorded error.'
    outcome = receipt.get('outcome') or {}
    status = outcome.get('status')
    if status in {'test_evidence_unavailable', 'save_evidence_unavailable'}:
        return 'I cannot verify the ' + ('test result.' if action == 'test_skill' else 'saved revision.')
    if status not in {'tests_passed', 'tests_failed', 'candidate_tests_failed', 'skill_saved_tested', 'skill_saved_unverified'}:
        return None
    label = outcome['skill_id'] + ' revision ' + str(outcome['revision'])
    if status == 'skill_saved_unverified': return 'Saved ' + label + '; this revision has not been tested.'
    total, passed = outcome['tests_total'], outcome['tests_passed']
    if status == 'candidate_tests_failed':
        if (receipt.get('call') or {}).get('parameters', {}).get('expected_revision') == 0:
            return f'The proposed skill was not saved: {passed} of {total} supplied tests passed.'
        return f'The proposed edit was not saved: {passed} of {total} supplied tests passed. {label} remains unchanged.'
    if status == 'skill_saved_tested':
        report = f'Saved {label}; all {total} supplied tests passed.'
        coverage = outcome.get('regression_coverage') or {}
        if coverage.get('status') == 'unavailable':
            return report + ' Coverage against earlier passing examples could not be checked.'
        if coverage.get('omitted_case_count'):
            return report + f" {coverage['omitted_case_count']} earlier passing examples were not checked by this suite."
        return report
    if status == 'tests_passed': return f'All {total} supplied tests passed for {label}.'
    failed = ', '.join(str(index) for index in outcome['failed_cases'])
    return f'{passed} of {total} supplied tests passed for {label}; cases {failed} failed.'


def prompt_inspection_evidence(call, result):
    """Lossless presentation of a complete exact JSON record, never authority.

    Keep the saved source and its hash untouched. Partial/noncanonical source
    stays text so quoting, numeric precision and character offsets stay exact.
    """
    from .self_inspection import inspection_call
    call = inspection_call(call)
    if call is None or not isinstance(result, dict):
        return result
    from .self_inspection import validate_self_read, SOURCE_PAGE_CHARS
    try: params = validate_self_read(call.get('parameters'))
    except ValueError: return result
    observed = result.get('result', result)
    if (not isinstance(observed, dict) or not params['id'] or params['offset'] != 0
            or observed.get('source') != 'pandora.own_memory.self_inspection'
            or observed.get('section') != params['section'] or observed.get('id') != params['id']
            or observed.get('format') != 'json' or observed.get('offset_unit') != 'characters'
            or observed.get('offset') != 0 or observed.get('source_complete') is not True
            or observed.get('truncated') is not False or observed.get('next_offset') is not None
            or observed.get('found') is False or observed.get('disabled') is True):
        return result
    content = observed.get('content')
    if (not isinstance(content, str) or not 1 <= len(content) <= SOURCE_PAGE_CHARS
            or type(observed.get('full_content_chars')) is not int
            or observed['full_content_chars'] != len(content)):
        return result
    try:
        if hashlib.sha256(content.encode('utf-8')).hexdigest() != observed.get('sha256'):
            return result
        record = json.loads(content)
        # Exact canonical round trip rejects duplicate keys, changed numeric
        # literals, nonfinite values, scalars and ambiguous formatting.
        if (not isinstance(record, (dict, list)) or
                json.dumps(record, ensure_ascii=False, allow_nan=False, separators=(',', ':')) != content):
            return result
    except (ValueError, TypeError, RecursionError, UnicodeError):
        return result
    displayed = {key: deepcopy(value) for key, value in observed.items() if key != 'content'}
    displayed.update(record=record, representation='decoded_complete_json')
    return dict(result, result=displayed) if observed is not result else displayed


def prompt_test_evidence(result, outcome):
    """Keep useful case values in the prompt; retain forensic hashes in Activity.

    This is a presentation copy, not a replacement for the saved test receipt.
    Unknown/malformed records keep the existing generic result representation.
    """
    if (isinstance(result, dict) and is_test_id(result.get('activity_id')) and isinstance(outcome, dict)
            and outcome.get('status') in {'candidate_tests_failed', 'skill_saved_tested'}):
        observed = result['result']
        nested = prompt_test_evidence({'activity_id': result['activity_id'], 'status': result.get('status'),
            'result': observed['candidate_tests']}, {'status': 'tests_passed' if observed['candidate_saved'] else 'tests_failed'})
        nested['result'] = {key: observed[key] for key in ('id', 'revision', 'candidate_saved')} | {'candidate_tests': nested['result']}
        if 'automatic_test' in observed:
            nested['result']['automatic_test'] = deepcopy(observed['automatic_test'])
        if 'regression_coverage' in observed:
            nested['result']['regression_coverage'] = deepcopy(observed['regression_coverage'])
        if 'patch_receipt' in observed:
            nested['result']['patch_receipt'] = deepcopy(observed['patch_receipt'])
        if 'proposal_receipt' in observed:
            nested['result']['proposal_receipt'] = deepcopy(observed['proposal_receipt'])
        return nested
    if (not isinstance(result, dict) or not is_test_id(result.get('activity_id'))
            or not isinstance(outcome, dict) or outcome.get('status') not in {'tests_passed', 'tests_failed'}
            or not isinstance(result.get('result'), dict)):
        return result
    observed = result['result']
    rows = []
    for original in observed.get('cases', []):
        row = deepcopy(original)
        for field in ('input', 'expected', 'actual'):
            evidence = row.get(field)
            if not isinstance(evidence, dict):
                continue
            # Remove only host wrapper fields, never identically named user data
            # nested inside value. Preserve excerpts and explicit truncation.
            if (isinstance(evidence.get('sha256'), str)
                    and re.fullmatch(r'[a-f0-9]{64}', evidence['sha256'])
                    and type(evidence.get('characters')) is int
                    and ('value' in evidence or evidence.get('truncated') is True)):
                row[field] = {key: value for key, value in evidence.items() if key not in {'sha256', 'characters'}}
        rows.append(row)
    summary = {key: deepcopy(value) for key, value in observed.items()
               if key not in {'cases', 'cases_sha256', 'definition_sha256'}}
    summary['cases'] = rows
    return {'status': result.get('status'), 'activity_id': result['activity_id'], 'result': summary,
            'full_evidence': {'action': 'read_self', 'parameters': {'section': 'skill_tests', 'id': result['activity_id']}},
            'presentation': 'Case values and outcomes retained; integrity hashes are in the saved full evidence.'}
