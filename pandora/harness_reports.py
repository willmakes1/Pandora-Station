"""Read-only experiment summaries. No frames, game notes or solutions returned."""
import csv
import hashlib
import json
import math
from pathlib import Path
import re

PROFILE_FIELDS = ('agent_model', 'agent_provider', 'runtime_engine', 'agent_qwen4_engine',
    'agent_fcm_enabled', 'agent_fcm_model', 'agent_fcm_context', 'agent_fcm_max_tokens', 'agent_fcm_threads', 'agent_fcm_device', 'agent_fcm_max_workers',
    'agent_context', 'enable_thinking', 'agent_reasoning_budget', 'agent_route_reasoning_budget',
    'agent_lookup_reasoning_budget', 'agent_routine_reasoning_effort', 'agent_max_tokens',
    'agent_temperature', 'agent_top_p', 'agent_top_k', 'agent_min_p', 'agent_native_threads',
    'agent_native_batch_threads', 'reasoning_gpu_device', 'agent_strata_vision_gpu_device',
    'agent_strata_vision_min_tokens', 'agent_strata_vision_max_tokens', 'visual_citation_chars',
    'working_memory_details', 'working_memory_conclusions',
    'agent_strata_prompt_cache', 'agent_strata_helper_gpu_device', 'agent_strata_helper_cache_mib', 'agent_gpu_layers', 'agent_reasoning_effort', 'agent_cpu',
    'agent_qwen4_mtp', 'agent_strata_qwen4_mtp', 'agent_strata_qwen4_dflash2', 'agent_qwen4_mtp_depth', 'agent_strata_prefill', 'dory_loops', 'agent_dory_self_draft', 'agent_dory_lookup_draft', 'agent_dory_plain_q4', 'agent_dory_q4_lanes', 'agent_dory_lane_count', 'agent_dory_lookahead',
    'strata_shared_lanes', 'strata_lane_version', 'strata_lane_budget', 'agent_strata_qwen4_coordinated',
    'agent_dory_draft_tokens', 'agent_dory_adaptive_draft', 'agent_dory_draft_window_max', 'agent_dory_parallel_draft', 'agent_dory_parallel_window',
    'agent_model_variant', 'sampling_revision', 'context_budget_revision')
PROTOCOL_FIELDS = ('model_ids', 'environment_ids', 'repetitions', 'carry_notes', 'competition_mode',
    'competition_rehearsal', 'seed', 'max_actions', 'visual_observer_model', 'visual_observer_device',
    'visual_observer_context', 'visual_observer_temperature', 'visual_observer_image_tokens',
    'visual_observer_max_tokens', 'visual_observer_threads', 'model_engines')
_OUTCOMES = {'win', 'loss', 'incomplete', 'error'}


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
        separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def _selected(value, keys):
    return {key: value[key] for key in keys if key in value} if isinstance(value, dict) else {}


def _root(root):
    if root is None:
        from .config import DATA
        root = DATA / 'visual_trials' / 'runs'
    return Path(root).resolve()


def _folder(root, ident):
    if not isinstance(ident, str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,100}', ident):
        raise ValueError('Choose an observed benchmark run ID, not a path.')
    folder = (root / ident).resolve()
    if not folder.is_relative_to(root) or not folder.is_dir():
        raise ValueError('Unknown local benchmark run.')
    return folder


def _file(folder, name):
    path = (folder / name).resolve()
    if not path.is_relative_to(folder):
        raise ValueError('Benchmark metadata cannot point outside its run.')
    return path


def _json(folder, name):
    path = _file(folder, name)
    if not path.is_file():
        return {}
    if path.stat().st_size > 8 * 1024**2:
        raise ValueError('Benchmark metadata is unusually large; inspect it manually.')
    value = json.loads(path.read_text(encoding='utf8'))
    if not isinstance(value, dict):
        raise ValueError('Benchmark metadata must be a JSON object.')
    return value


def _csv(folder, name):
    path = _file(folder, name)
    if not path.is_file():
        return []
    with path.open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def _number(row, key):
    try:
        raw = row.get(key)
        if raw is None or raw == '' or type(raw) is bool:
            return None
        value = float(raw)
        return value if 0 <= value and math.isfinite(value) else None
    except (ValueError, TypeError):
        return None


def _total(rows, key):
    values = [_number(row, key) for row in rows]
    available = [v for v in values if v is not None]
    return {'total': sum(available) if len(available) == len(rows) else None,
            'recorded_sum': sum(available), 'recorded_rows': len(available), 'missing_rows': len(rows) - len(available)}


def _decision_efficiency(row, segment):
    """Describe each observed segment, including failed/incomplete visits."""
    attempt = _number(row, 'level_attempt')
    known = attempt is not None and attempt >= 1 and attempt.is_integer()
    measures = {key: _number(row, key) if known else None
                for key in ('moves', 'decision_calls', 'inference_seconds')}
    def ratio(numerator, denominator):
        a, b = measures[numerator], measures[denominator]
        return a / b if a is not None and b is not None and b > 0 else None
    outcome = row.get('outcome')
    return {'segment': segment, 'boundary_known': known,
        'outcome': outcome if outcome in {'completed', 'reset', 'loss', 'incomplete', 'error', 'running'} else 'unknown',
        **measures,
        'moves_per_decision': ratio('moves', 'decision_calls'),
        'inference_seconds_per_decision': ratio('inference_seconds', 'decision_calls'),
        'inference_seconds_per_move': ratio('inference_seconds', 'moves')}


def _configuration(saved):
    profiles = {}
    for name, profile in saved.get('profiles', {}).items():
        if not isinstance(profile, dict):
            continue
        row = _selected(profile, PROFILE_FIELDS)
        row['cached_runtime_options'] = _selected(profile.get('cached_runtime_options'),
            ('runtime_engine', 'threads_batch', 'gpu_reserve_mib', 'mtp_enabled', 'mtp_depth', 'strata_dflash2', 'strata_prefill', 'vision_gpu_device',
             'strata_shared_lanes', 'strata_lane_version', 'strata_lane_budget', 'strata_coordinated',
             'vision_min_tokens', 'vision_max_tokens', 'prompt_cache', 'reasoning_effort'))
        if row['cached_runtime_options'].get('runtime_engine') == 'llama_cpp_qwen4':
            from .benchmark_manifest import llama_tuning_fields
            row.update(llama_tuning_fields(profile))
            tuning = llama_tuning_fields(profile['cached_runtime_options'].get('llama_tuning'))
            if tuning:
                row['cached_runtime_options']['llama_tuning'] = tuning
        row['model_system'] = _selected(profile.get('model_system'),
            ('mode', 'reasoner', 'observer', 'observer_device', 'observer_context', 'observer_temperature',
             'observer_image_tokens', 'observer_max_tokens', 'observer_threads',
             'observer_placement_policy', 'observer_cache_policy'))
        # Customized prompt contents remain private, but comparisons detect changes.
        row['profile_sha256'] = _digest(profile)
        profiles[name] = row
    manifest = saved.get('benchmark_manifest') or {}
    hardware = manifest.get('hardware') or {}
    cpu = _selected(hardware.get('cpu'), ('model', 'architecture', 'logical_cores', 'physical_cores'))
    gpus = [_selected(gpu, ('index', 'name', 'total_mib', 'compute_capability', 'driver_version'))
            for gpu in hardware.get('gpus', []) if isinstance(gpu, dict)]
    machine = {'cpu': cpu, 'gpus': gpus,
        'ram_total_bytes': (hardware.get('ram') or {}).get('total_bytes'),
        'cpu_affinity': hardware.get('host_process_cpu_affinity')}
    software = manifest.get('software') or {}
    versions = _selected(software, ('os', 'python', 'packages', 'torch_build_metadata_without_import'))
    fingerprints = {name: _digest(value) if value else None for name, value in {
        'harness': saved.get('harness'), 'evaluation_protocol': saved.get('evaluation_protocol'),
        'models': manifest.get('models'), 'runtime': manifest.get('runtime'),
        'goal': (saved.get('config') or {}).get('goal'),
        'software': software, 'prompt_and_parameters': manifest.get('private_prompt_and_parameter_hashes')}.items()}
    return {'profiles': profiles, 'protocol': _selected(saved.get('config', {}), PROTOCOL_FIELDS),
            'hardware': machine, 'software': versions, 'provenance_fingerprints': fingerprints}


def report(ident, *, root=None):
    root = _root(root); folder = _folder(root, ident)
    saved = _json(folder, 'config.json')
    results = _csv(folder, 'results.csv'); levels = _csv(folder, 'levels.csv')
    settings = _configuration(saved)
    level_groups = {}
    for row in levels:
        number = _number(row, 'level')
        if number is None or number < 1 or not number.is_integer():
            continue
        key = (row.get('model_id', ''), row.get('environment_id', ''), int(number))
        level_groups.setdefault(key, []).append(row)
    level_metrics = []
    for (model, environment, level), rows in sorted(level_groups.items()):
        # CSV omits boundary_known; LevelTracker emits level_attempt only when
        # its entry/action boundary was observed. Missing never means zero cost.
        known = [r for r in rows if (n := _number(r, 'level_attempt')) is not None and n >= 1 and n.is_integer()]
        complete = [r for r in known if r.get('outcome') == 'completed']
        entry = {'model': model, 'environment': environment, 'level': int(level),
            'segments': len(rows), 'known_boundaries': len(known), 'unknown_boundaries': len(rows) - len(known),
            'completed': len(complete), 'unobserved_completions': sum(r.get('outcome') == 'completed' for r in rows) - len(complete),
            'outcomes': {outcome: sum(r.get('outcome') == outcome for r in rows)
                         for outcome in ('completed', 'reset', 'loss', 'incomplete', 'error', 'running')},
            'moves': _total(rows, 'moves')['total'], 'seconds': _total(rows, 'elapsed_seconds')['total'],
            'coverage': {key: _total(rows, key) for key in ('moves', 'total_actions', 'decision_calls', 'elapsed_seconds', 'inference_seconds')},
            'decision_efficiency': [_decision_efficiency(row, index) for index, row in enumerate(rows, 1)],
            'efficiency_measurement': 'Per recorded level segment, including resets and incomplete visits. '
                'Descriptive ratios, not scores or proof of solution quality. Unknown boundaries, missing inputs '
                'and zero denominators yield null; zero moves is not a successful completion.',
            'completed_moves': [v for r in complete if (v := _number(r, 'moves')) is not None],
            'completed_decision_calls': [v for r in complete if (v := _number(r, 'decision_calls')) is not None],
            'completed_seconds': [v for r in complete if (v := _number(r, 'elapsed_seconds')) is not None]}
        level_metrics.append(entry)
    counts = {}
    for row in results:
        outcome = row.get('outcome') if row.get('outcome') in _OUTCOMES else 'unknown'
        counts[outcome] = counts.get(outcome, 0) + 1
    coverage = {key: _total(results, key) for key in
             ('moves', 'resets', 'total_actions', 'invalid_decisions', 'technical_failures', 'transport_failures',
              'inference_failures', 'elapsed_seconds', 'inference_seconds', 'environment_seconds',
              'format_repair_attempts', 'format_repair_successes', 'format_repair_seconds', 'routine_continuations')}
    incomplete = [r for r in results if r.get('outcome') == 'incomplete']
    stopped = sum(r.get('reason') == 'Stopped by operator.' for r in incomplete)
    budget = sum(r.get('reason') == 'Configured action budget reached.' for r in incomplete)
    return {'id': ident, 'source': 'saved_trial_csv_receipts', 'config_sha256': _digest(settings), **settings,
        'source_files': {'config_present': _file(folder, 'config.json').is_file(),
                         'results_present': _file(folder, 'results.csv').is_file(), 'levels_present': _file(folder, 'levels.csv').is_file()},
        'attempts': len(results), 'outcomes': counts,
        'stops': {'operator': stopped, 'action_budget': budget, 'other_incomplete': len(incomplete) - stopped - budget},
        'totals': {key: value['total'] for key, value in coverage.items()}, 'metric_coverage': coverage, 'levels': level_metrics,
        'conclusions': 'Recorded outcomes only. Operator stops and technical failures are not game losses. '
                       'Carry-over runs measure learning practice, not independent fresh attempts. '
                       'Different models, observers, settings, hardware or harness revisions are different systems.',
        'contains_game_notes_or_images': False}


def execute_report(request, *, root=None):
    if not isinstance(request, dict) or request.get('mode') not in {'list', 'read', 'compare'}:
        raise ValueError('Benchmark report mode is list, read or compare.')
    root = _root(root)
    mode = request['mode']
    if mode == 'list':
        if set(request) - {'mode', 'offset', 'limit'}:
            raise ValueError('List accepts only offset and limit.')
        offset, limit = request.get('offset', 0), request.get('limit', 20)
        if type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= 100:
            raise ValueError('Use a nonnegative offset and a page size of 1–100.')
        entries = sorted((p.name for p in root.iterdir() if p.is_dir() and p.resolve().is_relative_to(root)
                          and re.fullmatch(r'[A-Za-z0-9_-]{1,100}', p.name)), reverse=True) if root.exists() else []
        return {'run_ids': entries[offset:offset + limit], 'next_offset': offset + limit if offset + limit < len(entries) else None,
                'use': 'Read exact IDs for metrics; compare two saved runs. This does not run a benchmark or alter any agent agenda.'}
    expected = {'mode', 'id'} if mode == 'read' else {'mode', 'baseline', 'candidate'}
    if set(request) != expected:
        raise ValueError('Read needs id; compare needs baseline and candidate run IDs.')
    if mode == 'read':
        return report(request['id'], root=root)
    if request['baseline'] == request['candidate']:
        raise ValueError('Choose two distinct runs to compare.')
    before, after = report(request['baseline'], root=root), report(request['candidate'], root=root)
    differences = {}
    for key in ('profiles', 'protocol', 'hardware', 'software', 'provenance_fingerprints'):
        if before[key] != after[key]: differences[key] = {'baseline': before[key], 'candidate': after[key]}
    return {'baseline': before, 'candidate': after, 'configuration_differences': differences,
            'controlled_comparison_proven': False,
            'interpretation': 'Inspect differences and per-level success, moves and time together. '
            'Raw totals from different attempt counts are not evidence of improvement. '
            'These summaries do not choose a winner, adopt a change or provide game solutions.'}
