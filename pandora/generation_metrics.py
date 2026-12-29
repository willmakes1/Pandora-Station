"""Bounded operational timing receipts; never store prompts or generated text."""
import json
import math
import re
import threading
import time
from pathlib import Path

DIRECTORY = None
MAX_RECORDS = 128
MAX_BYTES = 512 * 1024
_LOCK = threading.Lock()
_LABELS = ('generation_id', 'task_id', 'model', 'provider', 'phase', 'generation_pass',
           'agent_dory_mode', 'agent_weight_format',
           'action', 'operation', 'state', 'finish_reason', 'runtime',
           'agent_argument_field', 'agent_argument_operation', 'generation_finish_reason', 'agent_route_menu_source',
           'agent_reasoning_budget_scope', 'agent_routine_reasoning_scope', 'agent_reasoning_effort')
_NUMBERS = ('captured_at', 'elapsed_seconds', 'output_characters', 'reasoning_characters',
            'context_capacity', 'prompt_tokens', 'output_tokens', 'tokens_per_second',
            'agent_metadata_seconds', 'agent_first_token_seconds', 'agent_total_seconds',
            'agent_first_server_event_seconds', 'agent_template_seconds', 'agent_submitted_text_characters',
            'agent_schema_text_characters', 'agent_context_capacity', 'agent_requested_reasoning_budget_tokens',
            'agent_route_choice_count',
            'agent_reasoning_budget_tokens', 'agent_dory_loops', 'agent_qwen4_mtp_depth',
            'agent_strata_lane_version', 'agent_strata_lane_budget',
            'agent_generation_seconds', 'agent_prompt_eval_seconds', 'agent_prompt_tokens_per_second',
            'agent_reused_prefix_tokens', 'agent_processed_prompt_tokens', 'agent_draft_tokens',
            'agent_accepted_draft_tokens', 'agent_worker_pid', 'agent_worker_load_seconds',
            'agent_server_lease_wait_seconds', 'agent_decode_threads', 'agent_batch_threads',
            'agent_prompt_cache_every_tokens', 'agent_conversation_cache_mib',
            'agent_argument_max_characters', 'agent_argument_characters')
_CACHE_SOURCES = {'startup_environment', 'pinned_runtime_default', 'pandora_default', 'prompt_cache_off'}


def cache_runtime_metrics(metadata):
    """Report the owned worker's launch policy, never infer it from new defaults.

    Missing metadata remains unknown. This is configuration evidence only; the
    server's observed reused/processed token counts remain the hit measurement.
    """
    result = {}
    for key in ('prompt_cache_every_tokens', 'conversation_cache_mib'):
        value = metadata.get(key)
        if type(value) is int and value >= 0:
            result['agent_' + key] = value
    source = metadata.get('prompt_cache_every_source')
    if isinstance(source, str) and source in _CACHE_SOURCES:
        result['agent_prompt_cache_policy_source'] = source
    return result


def _record(value):
    row = {'version': 1}
    if value.get('agent_context_preflight_method') == 'complete_text_estimate_server_tokenizes':
        row['agent_context_preflight_method'] = value['agent_context_preflight_method']
    source = value.get('agent_prompt_cache_policy_source')
    if isinstance(source, str) and source in _CACHE_SOURCES:
        row['agent_prompt_cache_policy_source'] = source
    if value.get('agent_failure_stage') in ('template_transport', 'thinking_prefix_mismatch', 'response_validation'):
        row['agent_failure_stage'] = value['agent_failure_stage']
    from .generation_diagnostics import _validation_receipt
    _validation_receipt(value, row)
    for key in _LABELS:
        item = value.get(key)
        if (isinstance(item, str) and re.fullmatch(r'[A-Za-z0-9_.:/@+\-]{1,160}', item)
                and not item.startswith('/') and re.match(r'^[A-Za-z]:', item) is None):
            row[key] = item
    for key in _NUMBERS:
        item = value.get(key)
        if type(item) in (int, float) and math.isfinite(item) and item >= 0:
            row[key] = item
    for key in ('agent_worker_reused', 'agent_context_truncated', 'agent_strata_qwen4_dflash2',
                'agent_strata_coordinated_requested', 'agent_strata_coordinated_effective',
                'agent_strata_shared_lanes'):
        if type(value.get(key)) is bool:
            row[key] = value[key]
    # These are ratios of actual reported counts, not inferred tokens or savings.
    cached, processed = (row.get(k) for k in ('agent_reused_prefix_tokens', 'agent_processed_prompt_tokens'))
    if type(cached) is int and type(processed) is int and cached + processed:
        row['observed_prompt_cache_fraction'] = cached / (cached + processed)
    draft, accepted = (row.get(k) for k in ('agent_draft_tokens', 'agent_accepted_draft_tokens'))
    if type(draft) is int and type(accepted) is int and 0 <= accepted <= draft and draft:
        row['observed_draft_acceptance_fraction'] = accepted / draft
    return row


def persist_generation(snapshot, metrics, *, provider, directory=None):
    """One small write at stream termination, including failures/early closes."""
    from .config import DATA, atomic_json
    try:
        row = _record(dict(metrics, **snapshot, provider=provider, captured_at=time.time()))
        if re.fullmatch('[0-9a-f]{32}', row.get('generation_id', '')) is None:
            return False
        folder = Path(directory if directory is not None else DIRECTORY if DIRECTORY is not None else DATA)
        path = folder / 'generation_metrics.json'
        with _LOCK:
            if path.is_symlink() or getattr(path, 'is_junction', lambda: False)():
                return False
            history = []
            if path.exists():
                if path.stat().st_size > MAX_BYTES:
                    return False
                try:
                    history = json.loads(path.read_text('utf8')).get('generations', [])
                except (ValueError, AttributeError):
                    history = []
            history = [_record(r) for r in history[-MAX_RECORDS:] if isinstance(r, dict)
                       and r.get('generation_id') != row['generation_id']] if isinstance(history, list) else []
            history = [*history[-(MAX_RECORDS-1):], row]
            document = {'version': 1, 'content_recorded': False, 'generations': history}
            while len(json.dumps(document, ensure_ascii=False).encode('utf8')) > MAX_BYTES // 2 and len(history) > 1:
                history.pop(0)
            atomic_json(path, document)
        from .performance_timeline import record_generation
        record_generation(row, directory=folder)
        return True
    except Exception:
        return False  # Telemetry must never fail or replay the underlying work.
