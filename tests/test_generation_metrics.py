import io
import json
import threading
from unittest.mock import patch

from pandora.conversation import LlamaCppClient
from pandora.generation_diagnostics import GenerationTracker
from pandora.generation_metrics import persist_generation
from pandora.prompt_layout import planner_json


def test_terminal_metrics_keep_observed_counts_without_private_text(tmp_path, monkeypatch):
    from pandora import generation_metrics
    monkeypatch.setattr(generation_metrics, 'DIRECTORY', tmp_path)
    client = LlamaCppClient(context_size=65536)
    client.generation_metrics_enabled = True
    client.generation_progress_context = {'phase': 'idle_planning'}
    client.generation_runtime_metrics = {'agent_worker_pid': 123, 'agent_worker_reused': True,
        'agent_prompt_cache_every_tokens': 512, 'agent_conversation_cache_mib': 8192,
        'agent_prompt_cache_policy_source': 'pandora_default'}
    tracker = GenerationTracker(client, 'qwen38-27b-ai3')
    tracker.observe_reasoning(11, text='secret text')
    tracker.accept('private public output')
    client.last_metrics.update(agent_processed_prompt_tokens=20, agent_reused_prefix_tokens=80,
        agent_draft_tokens=10, agent_accepted_draft_tokens=7, agent_tokens_per_second=32., agent_qwen4_mtp_depth=2,
        agent_output_tokens=12, agent_prompt_eval_seconds=.2, agent_template_seconds=.03,
        agent_reasoning_budget_tokens=16384, agent_reasoning_budget_scope='metadata_arguments',
        agent_routine_reasoning_scope='lookup_arguments', agent_reasoning_effort='low',
        private_text='private content')
    assert not (tmp_path/'generation_metrics.json').exists()
    tracker.finish('complete')
    doc = json.loads((tmp_path/'generation_metrics.json').read_text())
    row = doc['generations'][0]
    assert doc['content_recorded'] is False and row['phase'] == 'idle_planning'
    assert row['context_capacity'] == 65536 and row['agent_worker_reused'] is True
    assert row['observed_prompt_cache_fraction'] == .8
    assert row['observed_draft_acceptance_fraction'] == .7
    assert row['agent_qwen4_mtp_depth'] == 2
    assert row['tokens_per_second'] == 32. and row['output_tokens'] == 12
    assert row['agent_template_seconds'] == .03
    assert row['agent_reasoning_budget_tokens'] == 16384
    assert row['agent_reasoning_budget_scope'] == 'metadata_arguments'
    assert row['agent_routine_reasoning_scope'] == 'lookup_arguments'
    assert row['agent_reasoning_effort'] == 'low'
    assert row['agent_prompt_cache_every_tokens'] == 512
    assert row['agent_conversation_cache_mib'] == 8192
    assert row['agent_prompt_cache_policy_source'] == 'pandora_default'
    assert 'secret' not in json.dumps(doc) and 'private' not in json.dumps(doc)


def test_shared_lanes_worker_receipt_only_reports_observed_version_and_budget():
    from pandora.generation_metrics import _record
    assert 'agent_strata_lane_version' not in _record({'agent_strata_shared_lanes': True})
    observed = {'agent_strata_shared_lanes': True, 'agent_strata_lane_version': 2, 'agent_strata_lane_budget': 16}
    assert observed.items() <= _record(observed).items()


def test_cache_policy_receipt_preserves_actual_launch_without_inventing_hits():
    from pandora.generation_metrics import cache_runtime_metrics, _record
    from pandora.strata_runtime import DEFAULT_PROMPT_CACHE_EVERY
    assert DEFAULT_PROMPT_CACHE_EVERY == 1024
    # An already-running worker may still have the old policy. Report that,
    # including an explicit disabled interval, without claiming cache reuse.
    for interval in (0, 512, 1024, 16384):
        receipt = cache_runtime_metrics({'prompt_cache_every_tokens': interval,
            'conversation_cache_mib': 8192, 'prompt_cache_every_source': 'startup_environment',
            'secret': 'private token'})
        row = _record(receipt)
        assert row['agent_prompt_cache_every_tokens'] == interval
        assert row['agent_conversation_cache_mib'] == 8192
        assert row['agent_prompt_cache_policy_source'] == 'startup_environment'
        assert 'observed_prompt_cache_fraction' not in row
        assert 'private' not in json.dumps(row)
    assert cache_runtime_metrics({}) == {}
    invalid = {'prompt_cache_every_tokens': True, 'conversation_cache_mib': -1,
               'prompt_cache_every_source': {'private': 'text'}}
    assert cache_runtime_metrics(invalid) == {}
    assert 'agent_prompt_cache_policy_source' not in _record(
        {'agent_prompt_cache_policy_source': 'private source content'})


def test_metrics_bound_history_and_do_not_invent_missing_token_counts(tmp_path, monkeypatch):
    from pandora import generation_metrics
    monkeypatch.setattr(generation_metrics, 'MAX_RECORDS', 3)
    for n in range(8):
        assert persist_generation({'generation_id': f'{n:032x}', 'state': 'closed'},
            {'agent_prompt_tokens': None, 'agent_draft_tokens': True, 'agent_tokens_per_second': float('nan')},
            provider='test', directory=tmp_path)
    doc = json.loads((tmp_path/'generation_metrics.json').read_text())
    assert len(doc['generations']) == 3
    assert doc['generations'][-1]['generation_id'] == f'{7:032x}'
    assert all('prompt_tokens' not in r and 'observed_draft_acceptance_fraction' not in r for r in doc['generations'])


def test_validation_diagnostic_survives_next_generation_without_payloads(tmp_path):
    receipt = {'category': 'schema_violation', 'validator': 'required', 'path': ['parameters'],
               'missing_fields': ['payload'], 'message': 'PRIVATE BODY'}
    assert persist_generation({'generation_id': 'a' * 32, 'state': 'failed'},
        {'agent_structured_validation': 'rejected', 'agent_response_validation_summary': receipt},
        provider='test', directory=tmp_path)
    assert persist_generation({'generation_id': 'b' * 32, 'state': 'complete'}, {},
                              provider='test', directory=tmp_path)
    rows = json.loads((tmp_path / 'generation_metrics.json').read_text())['generations']
    assert rows[0]['response_validation']['missing_fields'] == ['payload']
    assert rows[0]['response_validation']['path'] == ['parameters']
    assert 'PRIVATE' not in json.dumps(rows)


def test_template_failure_stages_are_fixed_labels_not_error_bodies():
    from pandora.generation_metrics import _record
    from pandora.generation_diagnostics import _safe_failure
    for sanitize in (_record, _safe_failure):
        for stage in ('template_transport', 'thinking_prefix_mismatch'):
            assert sanitize({'agent_failure_stage': stage})['agent_failure_stage'] == stage
        for untrusted in ('private error body', '/tmp/private', 'unknown_stage', {'text': 'private'}):
            assert 'agent_failure_stage' not in sanitize({'agent_failure_stage': untrusted})


def test_llama_reported_mtp_and_prefill_timings_reach_metrics():
    event = {'choices': [{'delta': {'content': 'done'}, 'finish_reason': 'stop'}],
             'timings': {'draft_n': 10, 'draft_n_accepted': 7, 'prompt_per_second': 200.}}
    stream = io.BytesIO(('data: '+json.dumps(event)+'\n\ndata: [DONE]\n\n').encode())
    client = LlamaCppClient()
    with patch.object(client, 'models', return_value=['local']), patch.object(client, '_open', return_value=stream):
        assert ''.join(client.stream_chat('local', [], threading.Event())) == 'done'
    assert client.last_metrics['agent_draft_tokens'] == 10
    assert client.last_metrics['agent_accepted_draft_tokens'] == 7
    assert client.last_metrics['agent_prompt_tokens_per_second'] == 200.


def test_telemetry_failure_cannot_fail_completed_generation(tmp_path, monkeypatch):
    from pandora import generation_metrics
    monkeypatch.setattr(generation_metrics, 'DIRECTORY', tmp_path)
    client = LlamaCppClient()
    client.generation_metrics_enabled = True
    tracker = GenerationTracker(client, 'local')
    tracker.accept('done')
    with patch('pandora.config.atomic_json', side_effect=RuntimeError('diagnostic storage failed')):
        tracker.finish('complete')
    assert client.last_generation_text == 'done'
    assert client.last_metrics['agent_generation_state'] == 'complete'
    assert client.last_metrics['agent_metrics_record_unavailable'] is True


def test_planner_layout_keeps_complete_values_and_stable_prefix():
    data = {'type':'untrusted_reflection_context', 'state':{'energy':.5},
            'agenda':{'id':'agenda', 'text':'Complete the saved work'},
            'context':{'latest_receipt':{'source':'private source text'},
                       'creator_mission':{'objective':'Same objective'}, 'knowledge_types':[{'name':'Fact'}]},
            'persona':{'name':'Harley'}, 'activity_preferences':'Same preferences'}
    encoded = planner_json(data)
    assert json.loads(encoded) == data
    changed = dict(data, state={'energy':.6})
    a, b = encoded, planner_json(changed)
    prefix = next(i for i, pair in enumerate(zip(a, b)) if pair[0] != pair[1])
    assert prefix > a.index('private source text')
    assert list(json.loads(encoded))[-1] == 'state'


def test_prompt_reuse_off_receipt_reports_disabled_cache_without_inventing_hits():
    from pandora.generation_metrics import cache_runtime_metrics, _record
    receipt = cache_runtime_metrics({'prompt_cache_every_tokens': 0, 'conversation_cache_mib': 0,
                                     'prompt_cache_every_source': 'prompt_cache_off', 'prompt_cache_enabled': False})
    row = _record(receipt)
    assert row['agent_prompt_cache_every_tokens'] == row['agent_conversation_cache_mib'] == 0
    assert row['agent_prompt_cache_policy_source'] == 'prompt_cache_off'
    assert 'observed_prompt_cache_fraction' not in row


def test_compiled_schema_counts_remain_estimates_not_invented_prompt_tokens():
    from pandora.generation_metrics import _record
    row = _record({'agent_submitted_text_characters': 4200, 'agent_schema_text_characters': 1200,
                   'agent_context_capacity': 98304, 'agent_requested_reasoning_budget_tokens': 90000,
                   'agent_context_preflight_method': 'complete_text_estimate_server_tokenizes',
                   'schema': {'private': 'not recorded'}})
    assert row['agent_schema_text_characters'] == 1200
    assert row['agent_requested_reasoning_budget_tokens'] == 90000
    assert row['agent_context_preflight_method'] == 'complete_text_estimate_server_tokenizes'
    assert 'prompt_tokens' not in row and 'schema' not in row
