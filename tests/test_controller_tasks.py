"""Evidence adapters use synthetic operation receipts and never run inference."""
from concurrent.futures import Future
from copy import deepcopy
import threading
from types import SimpleNamespace

import pytest
from jsonschema import Draft202012Validator

from pandora.controller_tasks import (
    TaskResultCache, execute_task, request_schema, result_schema, validate_task_request)
from pandora.fast_controller import ControllerDecision, ControllerRequest
from pandora.fast_controller_pool import FCMPoolBusy


def source(identity='source', content='Release: 2.1\nPlatform: Windows\n', revision=1):
    return {'id': identity, 'revision': revision, 'content': content,
            'provenance': {'operation': 'read_source', 'receipt_id': 'receipt-1'}}


def task(**changes):
    return dict({'role': 'source_facts', 'objective': 'Extract the stated release.',
                 'source_ids': ['source'], 'fields': ['release']}, **changes)


def known(field='release', value='2.1', quote='Release: 2.1', identity='source'):
    return {'field': field, 'status': 'known', 'value': value,
            'evidence': [{'source_id': identity, 'quote': quote}]}


def unknown(field):
    return {'field': field, 'status': 'unknown', 'value': None, 'evidence': []}


class Pool:
    def __init__(self, response=None, *, during=None, route='act', error=None):
        self.response = response if response is not None else {'items': [known()]}
        self.during, self.route, self.error = during, route, error
        self.requests = []

    def submit(self, request, *, cancel, is_current):
        self.requests.append(deepcopy(request))
        assert isinstance(request, ControllerRequest)
        assert request.action_affordances is None
        assert callable(is_current)
        if self.error is not None:
            raise self.error
        if self.during:
            self.during()
        future = Future()
        future.set_result(ControllerDecision(self.route, deepcopy(self.response)))
        return SimpleNamespace(future=future)


def run(payload=None, *, pool=None, evidence=None, **kwargs):
    return execute_task(payload if payload is not None else task(),
        evidence=evidence if evidence is not None else [source()],
        pool=pool if pool is not None else Pool(), scope=kwargs.pop('scope', 'scope'),
        cancel=kwargs.pop('cancel', threading.Event()),
        is_current=kwargs.pop('is_current', lambda: True), **kwargs)


def test_source_to_facts_fixture_attaches_host_provenance_and_exact_spans():
    records = [source()]
    payload = task(fields=['release', 'platform'])
    pool = Pool({'items': [known('platform', 'Windows', 'Platform: Windows'), known()]})
    receipt = run(payload, evidence=records, pool=pool)
    assert receipt['status'] == 'completed'
    assert receipt['verification'] == 'references_only'
    assert [item['field'] for item in receipt['result']['items']] == ['release', 'platform']
    assert receipt['evidence'] == [{key: records[0][key] for key in ('id', 'revision', 'provenance')}]
    for item in receipt['result']['items']:
        ref = item['evidence'][0]
        assert records[0]['content'][ref['start']:ref['end']] == ref['quote']
        assert ref['revision'] == 1
    request, = pool.requests
    assert request.observation['sources'] == [
        {'source_id': 'source', 'content': records[0]['content']}]
    assert 'revision' not in str(request.response_schema)
    assert 'start' not in str(request.response_schema)
    assert 'role' not in request.response_schema['properties']
    assert request.beliefs == ()


def test_failed_run_to_diagnostics_fixture_keeps_root_cause_unknown():
    content = ('Command: pytest tests/test_parser.py\n'
               'FAILED tests/test_parser.py::test_empty\n'
               'AssertionError: expected one item, got 0\nSummary: 1 failed\n')
    payload = task(role='run_diagnostics', objective='Extract the recorded failure.',
                   fields=['command', 'failed_test', 'error', 'root_cause'],
                   checks=['tests_succeeded'])
    response = {'items': [
        known('command', 'pytest tests/test_parser.py', 'Command: pytest tests/test_parser.py'),
        known('failed_test', 'tests/test_parser.py::test_empty',
              'FAILED tests/test_parser.py::test_empty'),
        known('error', 'AssertionError: expected one item, got 0',
              'AssertionError: expected one item, got 0'),
        unknown('root_cause'), known('tests_succeeded', 'fail', 'Summary: 1 failed')]}
    pool = Pool(response)
    receipt = run(payload, evidence=[source(content=content)], pool=pool)
    assert receipt['status'] == 'unknown'
    assert receipt['result']['items'][3] == unknown('root_cause')
    assert receipt['result']['items'][4]['value'] == 'fail'
    assert 'Do not infer root causes' in pool.requests[0].instructions


@pytest.mark.parametrize('changes', [
    {'role': 'write_code'}, {'source_ids': []}, {'source_ids': ['source', 'source']},
    {'fields': []}, {'fields': ['release', 'release']}, {'checks': ['release']},
    {'fields': ['field'] * 33}, {'objective': ' '}, {'content': 'agent says true'},
    {'tool': 'read_file'}, {'path': 'secret.txt'}, {'model': 'another-model'},
])
def test_task_contract_is_closed_and_bounded(changes):
    with pytest.raises(ValueError):
        validate_task_request(task(**changes))


def test_schema_requires_at_least_one_field_or_check_and_normalizes_optional_lists():
    payload = task()
    assert Draft202012Validator(request_schema()).is_valid(payload)
    assert validate_task_request(payload)['checks'] == []
    del payload['fields']
    assert not Draft202012Validator(request_schema()).is_valid(payload)
    payload['checks'] = ['exists']
    assert validate_task_request(payload)['fields'] == []


@pytest.mark.parametrize('response', [
    {'items': [dict(known(), evidence=[{'source_id': 'invented', 'quote': 'Release: 2.1'}])]},
    {'items': [dict(known(), evidence=[{'source_id': 'source', 'quote': 'Release: 9.9'}])]},
    {'items': [dict(known(), evidence=[{'source_id': 'source', 'quote': 'Release: 2.1', 'start': 0}])]},
    {'items': [dict(known(), evidence=[])]},
    {'items': [dict(known(), value='A programming bug caused this.')]},
    {'items': [dict(known(), status='unknown')]},
    {'items': [dict(unknown('release'), value='probably 2.1')]},
    {'items': [dict(known(), status='conflict', value=None)]},
    {'items': [known()], 'actions': [{'operation': 'write_file'}]},
    {'items': [known()], 'role': 'source_facts'},
    {'items': [known(), known()]},
])
def test_unbound_or_repurposed_outputs_are_withheld_without_repair(response):
    pool = Pool(response)
    receipt = run(pool=pool)
    assert receipt['status'] == 'invalid'
    assert receipt['result'] is None
    assert len(pool.requests) == 1


def test_ambiguous_quote_is_rejected_instead_of_guessing_offset():
    receipt = run(evidence=[source(content='Release: 2.1\nRelease: 2.1\n')])
    assert receipt['status'] == 'invalid' and receipt['result'] is None


def test_overlapping_quote_occurrences_are_also_ambiguous():
    receipt = run(evidence=[source(content='aaaa')],
                  pool=Pool({'items': [known(value='aa', quote='aaa')]}))
    assert receipt['status'] == 'invalid'


def test_duplicate_labels_cannot_hide_a_missing_requested_field():
    receipt = run(task(fields=['release', 'platform']), pool=Pool({'items': [known(), known()]}))
    assert receipt['status'] == 'invalid'


def test_unknown_is_preserved_with_no_fabricated_evidence():
    receipt = run(pool=Pool({'items': [unknown('release')]}))
    assert receipt['status'] == 'unknown'
    assert receipt['result'] == {'items': [unknown('release')]}


def test_conflicting_records_keep_both_sources_without_selecting_truth():
    payload = task(role='compare_records', source_ids=['source', 'other'])
    response = {'items': [{'field': 'release', 'status': 'conflict', 'value': None,
        'evidence': [{'source_id': 'source', 'quote': 'Release: 2.1'},
                     {'source_id': 'other', 'quote': 'Release: 2.0'}]}]}
    receipt = run(payload, evidence=[source(), source('other', 'Release: 2.0', 'rev-2')],
                  pool=Pool(response))
    assert receipt['status'] == 'unknown'
    assert receipt['result']['items'][0]['status'] == 'conflict'
    assert receipt['result']['items'][0]['evidence'][1]['revision'] == 'rev-2'


@pytest.mark.parametrize('role', ['artifact_check', 'test_outcome', 'inspect'])
def test_check_roles_tag_only_host_recorded_evidence(role):
    payload = task(role=role, fields=[], checks=['reported_check_passed'])
    response = {'items': [known('reported_check_passed', 'pass', 'Validation: passed')]}
    receipt = run(payload, evidence=[source(content='Validation: passed')], pool=Pool(response))
    assert receipt['status'] == 'completed'
    assert receipt['verification'] == 'references_only'
    response['items'][0]['value'] = 'whole project is certified'
    assert run(payload, evidence=[source(content='Validation: passed')],
               pool=Pool(response))['status'] == 'invalid'


def test_comparison_check_requires_both_records():
    payload = task(role='compare_records', source_ids=['source', 'other'],
                   fields=[], checks=['same_release'])
    response = {'items': [known('same_release', 'pass')]}
    assert run(payload, evidence=[source(), source('other')],
               pool=Pool(response))['status'] == 'invalid'
    response['items'][0]['evidence'].append({'source_id': 'other', 'quote': 'Release: 2.1'})
    assert run(payload, evidence=[source(), source('other')],
               pool=Pool(response))['status'] == 'completed'


@pytest.mark.parametrize('records', [
    [], [source(), source()], [dict(source(), revision=True)],
    [dict(source(), revision=0)], [dict(source(), content={'release': '2.1'})],
    [dict(source(), provenance={})], [dict(source(), provenance={'operation': 'read_source'})],
])
def test_missing_or_unprovenanced_host_evidence_never_reaches_pool(records):
    pool = Pool()
    receipt = run(evidence=records, pool=pool)
    assert receipt['status'] == 'invalid'
    assert not pool.requests


def test_host_evidence_is_frozen_before_submission():
    records = [source()]
    pool = Pool(during=lambda: records[0].update(content='Release: 9.9', revision=2))
    receipt = run(evidence=records, pool=pool)
    assert receipt['status'] == 'completed'
    assert receipt['result']['items'][0]['evidence'][0]['revision'] == 1
    assert 'Release: 2.1' in pool.requests[0].observation['sources'][0]['content']


@pytest.mark.parametrize('guard', [None, lambda: False, lambda: 1 / 0])
def test_missing_stale_or_failing_freshness_guard_denies_submission(guard):
    pool = Pool()
    receipt = run(pool=pool, is_current=guard)
    assert receipt['status'] == 'stale' and receipt['result'] is None
    assert not pool.requests


def test_source_replacement_during_inference_withholds_result():
    current = [True]
    pool = Pool(during=lambda: current.__setitem__(0, False))
    receipt = run(pool=pool, is_current=lambda: current[0])
    assert receipt['status'] == 'stale' and receipt['result'] is None
    assert len(pool.requests) == 1


def test_cancellation_before_or_during_submission_withholds_result():
    cancel = threading.Event()
    cancel.set()
    pool = Pool()
    assert run(pool=pool, cancel=cancel)['status'] == 'cancelled'
    assert not pool.requests
    cancel.clear()
    pool.during = cancel.set
    receipt = run(pool=pool, cancel=cancel)
    assert receipt['status'] == 'cancelled' and receipt['result'] is None
    assert len(pool.requests) == 1


@pytest.mark.parametrize('error', [FCMPoolBusy('busy'), RuntimeError('provider failed')])
def test_unavailable_pool_never_retries(error):
    pool = Pool(error=error)
    receipt = run(pool=pool)
    assert receipt['status'] == 'unavailable' and len(pool.requests) == 1


def test_controller_escalation_does_not_publish_a_partial_result():
    receipt = run(pool=Pool(route='escalate'))
    assert receipt['status'] == 'unavailable' and receipt['result'] is None


def cached_run(cache, pool, **kwargs):
    return run(cache=cache, pool=pool, model_identity=kwargs.pop('model_identity', 'controller350m-v1'),
               settings_identity=kwargs.pop('settings_identity', {'temperature': 0, 'effort': 'off'}),
               **kwargs)


def test_cache_reuses_only_detached_validated_fresh_output():
    cache, pool = TaskResultCache(), Pool()
    first = cached_run(cache, pool)
    first['result']['items'][0]['value'] = 'mutated by consumer'
    second = cached_run(cache, pool)
    assert second['cached'] and second['result']['items'][0]['value'] == '2.1'
    assert len(pool.requests) == 1
    assert cached_run(cache, pool, is_current=lambda: False)['status'] == 'stale'
    assert len(pool.requests) == 1


@pytest.mark.parametrize('change', [
    {'evidence': [source(revision=2)]},
    {'evidence': [source(content='Release: 2.1\nNew metadata')]},
    {'evidence': [dict(source(), provenance={'operation': 'read_source', 'receipt_id': 'new-receipt'})]},
    {'evidence': [dict(source(), host_metadata={'version': 2})]},
    {'payload': task(objective='Extract the release without interpretation.')},
    {'model_identity': 'controller350m-v2'},
    {'settings_identity': {'temperature': 0.1, 'effort': 'off'}},
    {'scope': 'another-work-scope'},
])
def test_cache_identity_covers_full_sources_request_model_and_settings(change):
    cache, pool = TaskResultCache(), Pool()
    cached_run(cache, pool)
    second = cached_run(cache, pool, **change)
    assert second['status'] == 'completed' and not second['cached']
    assert len(pool.requests) == 2


@pytest.mark.parametrize('identities', [
    {'model_identity': None}, {'settings_identity': None},
])
def test_incomplete_identity_disables_cache(identities):
    cache, pool = TaskResultCache(), Pool()
    for _ in range(2):
        assert not cached_run(cache, pool, **identities)['cached']
    assert len(pool.requests) == 2 and not cache._entries


def test_invalid_or_stale_outputs_are_never_cached():
    cache, pool = TaskResultCache(), Pool({'items': [known(value='invented')]})
    assert cached_run(cache, pool)['status'] == 'invalid'
    assert not cache._entries
    current = [True]
    pool = Pool(during=lambda: current.__setitem__(0, False))
    assert cached_run(cache, pool, is_current=lambda: current[0])['status'] == 'stale'
    assert not cache._entries


def test_staleness_at_cache_commit_discards_the_inserted_result(monkeypatch):
    cache, pool, current = TaskResultCache(), Pool(), [True]
    original = cache._put

    def put(key, value):
        original(key, value)
        current[0] = False

    monkeypatch.setattr(cache, '_put', put)
    receipt = cached_run(cache, pool, is_current=lambda: current[0])
    assert receipt['status'] == 'stale' and receipt['result'] is None
    assert not cache._entries and cache._bytes == 0


def test_cached_unknown_is_not_promoted_to_a_known_result():
    cache, pool = TaskResultCache(), Pool({'items': [unknown('release')]})
    first, second = cached_run(cache, pool), cached_run(cache, pool)
    assert first['status'] == second['status'] == 'unknown'
    assert second['cached'] and second['result'] == {'items': [unknown('release')]}
    assert len(pool.requests) == 1


def test_cache_entry_and_byte_limits_are_enforced_and_clear_is_explicit():
    cache, pool = TaskResultCache(max_entries=1), Pool()
    cached_run(cache, pool)
    cached_run(cache, pool, model_identity='second')
    assert len(cache._entries) == 1
    assert not cached_run(cache, pool)['cached']
    assert len(pool.requests) == 3
    cache.clear()
    assert not cache._entries and cache._bytes == 0
    small = TaskResultCache(max_bytes=1)
    cached_run(small, pool)
    assert not small._entries and small._bytes == 0


def test_result_schema_is_valid_json_schema_and_exactly_one_result():
    schema = result_schema(task())
    Draft202012Validator.check_schema(schema)
    validator = Draft202012Validator(schema)
    assert validator.is_valid({'items': [known()]})
    assert not validator.is_valid([{'items': [known()]}])
    assert not validator.is_valid({'items': [known()], 'memory_updates': []})
