"""Portable, read-only runtime tuning recipes without machine identity.

This is a configuration/implementation manifest, not a probe of a live worker.
It never resolves weights, queries devices/services, starts executables or exports
environment variables wholesale. Conditional allocations remain explicitly unknown.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from pathlib import Path
from .limits_policy import WORKING_MEMORY_DEFAULTS, validate_working_memory


def _number(settings, key, default):
    value = settings.get(key, default)
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError('Invalid numeric runtime setting: ' + key)
    return value


def _boolean(settings, key, default=False):
    value = settings.get(key, default)
    if type(value) is not bool:
        raise ValueError('Invalid boolean runtime setting: ' + key)
    return value


def _placement(value):
    return 'cpu' if value == 'cpu' else 'automatic_gpu' if value in (None, 'auto') else 'explicit_gpu'


def _constraint(value, source, *, conditional=False):
    return {'value': value, 'editable': False, 'source': source,
            'kind': 'derived' if conditional else 'pinned'}


def strata_parallel_asset_recipe():
    """Conditional asset pins only; never inspect an installation or a running worker."""
    from . import strata_runtime as strata
    return {
        'selection': 'Resolved and verified at worker launch; not observed by this recipe.',
        'ordinary_parallel_worker': {
            'optional': {'engine_component': 'qwen4-lanes-v3', 'source_commit': strata.SHARED_LANES_COMMIT,
                         'binary_pin': strata.SHARED_LANES_V3_PIN.name,
                         'condition': 'Installed verified worker on Windows sm86, with Shared Lanes disabled.',
                         'shared_lanes': False, 'environment': strata.parallel_core_env()},
            'fallback': {'engine_component': 'strata-q4-lite',
                         'expected_executable_sha256': strata.PARALLEL_EXE_SHA256,
                         'expected_receipt_sha256': strata.PARALLEL_RECEIPT_SHA256}},
        'dflash2_pack': {
            'optional': {'source': strata.PARALLEL_AGENT_SOURCE, 'revision': strata.PARALLEL_AGENT_REVISION,
                         'expected_size': strata.PARALLEL_AGENT_PACK['size'],
                         'expected_sha256': strata.PARALLEL_AGENT_PACK['sha256'],
                         'condition': 'Optimized ordinary worker or Shared Lanes V3, with an installed agent drafter verified at launch.'},
            'fallback': {'expected_sha256': strata.PARALLEL_PACK_SHA256,
                         'condition': 'Optional agent drafter is absent or the selected worker uses the original draft path.'}}}


def runtime_tuning_manifest(settings, *, env=None):
    """Return a safe recipe and fingerprint; this result is never applied as knobs."""
    from .cache import is_dory_model, is_dory_q4_model, QWEN4_IQ4_XS_ID, QWEN4_MODEL_IDS, SPECS
    from .model_runtimes import runtime_engine_for
    from .config import (QWEN4_MTP_DEPTH_DEFAULT, STRATA_PREFILL_DEFAULT, effective_llama_tuning, validate_llama_qwen4,
                         validate_qwen4_mtp_depth, validate_strata_prefill)
    from . import strata_runtime, llamampere_runtime, alternative_runtime
    from .strata_qwen36 import KV_FORMAT
    settings = dict(settings)
    environment = os.environ if env is None else env
    model = settings.get('agent_model', '')
    provider = settings.get('agent_provider', 'llama_cached')
    provider = provider if provider in {'llama_cached', 'ollama', 'gemma_local', 'omni_local'} else 'other'
    family = ('dory2' if is_dory_model(model) else 'qwen4' if model in QWEN4_MODEL_IDS else 'qwen35moe' if model == 'qwen36-35b-a3b-q4'
              else 'ampere_ai3' if model == llamampere_runtime.MODEL_ID else 'other_or_custom')
    notes = ['Configuration-derived recipe; no running worker, hardware or installed binary was probed.',
             'Import compares these constraints; it does not install engines, replay commands or change environment variables.',
             'Requested context is preserved. Worker/model limits and actual free memory are validated separately at launch.']
    try:
        selected_engine = runtime_engine_for(settings, model) if provider == 'llama_cached' else provider
    except ValueError:
        selected_engine = 'unsupported'
        notes.append('The selected engine/model pairing is not registered; no substitute was selected.')
    engine = ('llamampere' if family == 'ampere_ai3' else 'llama.cpp' if selected_engine in ('auto', 'llama_cpp_qwen4')
              else selected_engine)
    defaults = {'agent_context': 65536, 'agent_max_tokens': 0, 'agent_reasoning_budget': 65536,
                'agent_route_reasoning_budget': 65536, 'agent_lookup_reasoning_budget': 16384,
                'agent_temperature': 0., 'agent_top_p': .9, 'agent_top_k': 20, 'agent_min_p': 0.,
                'agent_native_threads': 8, 'agent_native_batch_threads': settings.get('agent_native_threads', 8)}
    values = {key: _number(settings, key, default) for key, default in defaults.items()}
    for key, default in WORKING_MEMORY_DEFAULTS.items():
        values[key] = validate_working_memory(key, settings.get(key, default))
    for key in ('agent_route_reasoning_budget', 'agent_lookup_reasoning_budget'):
        if type(values[key]) is not int or not 64 <= values[key] <= 131072:
            raise ValueError('Invalid stage thinking-token ceiling: ' + key)
    for key in ('enable_thinking', 'agent_strata_prompt_cache'):
        values[key] = _boolean(settings, key)
    if family == 'qwen4' and engine == 'strata':
        values['agent_strata_prefill'] = validate_strata_prefill(
            settings.get('agent_strata_prefill', STRATA_PREFILL_DEFAULT))
        if model == QWEN4_IQ4_XS_ID and sys.platform == 'win32':
            values['agent_strata_qwen4_dflash2'] = _boolean(settings, 'agent_strata_qwen4_dflash2')
            values['agent_strata_qwen4_coordinated'] = _boolean(settings, 'agent_strata_qwen4_coordinated')
    dflash2 = values.get('agent_strata_qwen4_dflash2', False)
    if family == 'qwen4' and engine == 'llama.cpp':
        values.update(validate_llama_qwen4(settings))
    if family == 'qwen4' and engine in ('strata', 'llama.cpp') and not dflash2:
        mtp_key = 'agent_strata_qwen4_mtp' if engine == 'strata' else 'agent_qwen4_mtp'
        values[mtp_key] = _boolean(settings, mtp_key)
        values['agent_qwen4_mtp_depth'] = validate_qwen4_mtp_depth(
            settings.get('agent_qwen4_mtp_depth', QWEN4_MTP_DEPTH_DEFAULT))
    effort = settings.get('agent_reasoning_effort', 'xhigh')
    if effort not in ('low', 'high', 'xhigh'):
        raise ValueError('Invalid reasoning effort selection.')
    values['agent_reasoning_effort'] = effort
    routine_effort = settings.get('agent_routine_reasoning_effort', 'low')
    if routine_effort not in ('low', 'high', 'xhigh', 'off', 'inherit'):
        raise ValueError('Invalid routine reasoning effort selection.')
    values['agent_routine_reasoning_effort'] = routine_effort
    context, threads, batch_threads = values['agent_context'], values['agent_native_threads'], values['agent_native_batch_threads']
    gpu = settings.get('reasoning_gpu_device') != 'cpu'
    native_qwen4 = family == 'qwen4' and engine == 'llama.cpp'
    if family == 'dory2':
        from .config import (DORY_LOOPS_DEFAULT, validate_dory_loops, DORY_DRAFT_TOKENS_DEFAULT, validate_dory_draft_tokens,
                             DORY_DRAFT_WINDOW_MAX_DEFAULT, validate_dory_draft_window_max,
                             DORY_PARALLEL_WINDOW_DEFAULT, validate_dory_parallel_window, validate_dory_draft_modes,
                             DORY_LANES_DEFAULT, DORY_LOOKAHEAD_DEFAULT, validate_dory_lane_count, validate_dory_lookahead)
        values['dory_loops'] = validate_dory_loops(settings.get('dory_loops', DORY_LOOPS_DEFAULT))
        if engine == 'strata_dory':
            values['agent_dory_self_draft'] = _boolean(settings, 'agent_dory_self_draft')
            values['agent_dory_lookup_draft'] = _boolean(settings, 'agent_dory_lookup_draft')
            values['agent_dory_q4_lanes'] = _boolean(settings, 'agent_dory_q4_lanes')
            values['agent_dory_plain_q4'] = _boolean(settings, 'agent_dory_plain_q4')
            values['agent_dory_lane_count'] = validate_dory_lane_count(settings.get('agent_dory_lane_count', DORY_LANES_DEFAULT))
            values['agent_dory_lookahead'] = validate_dory_lookahead(settings.get('agent_dory_lookahead', DORY_LOOKAHEAD_DEFAULT))
            values['agent_dory_draft_tokens'] = validate_dory_draft_tokens(
                settings.get('agent_dory_draft_tokens', DORY_DRAFT_TOKENS_DEFAULT))
            values['agent_dory_adaptive_draft'] = _boolean(settings, 'agent_dory_adaptive_draft')
            values['agent_dory_draft_window_max'] = validate_dory_draft_window_max(
                settings.get('agent_dory_draft_window_max', DORY_DRAFT_WINDOW_MAX_DEFAULT))
            values['agent_dory_parallel_draft'] = _boolean(settings, 'agent_dory_parallel_draft')
            values['agent_dory_parallel_window'] = validate_dory_parallel_window(
                settings.get('agent_dory_parallel_window', DORY_PARALLEL_WINDOW_DEFAULT))
            validate_dory_draft_modes(values['agent_dory_adaptive_draft'], values['agent_dory_parallel_draft'],
                                      lookup=values['agent_dory_lookup_draft'], self_draft=values['agent_dory_self_draft'],
                                      q4_lanes=values['agent_dory_q4_lanes'],
                                      plain_q4=values['agent_dory_plain_q4'] or (is_dory_q4_model(model) and not values['agent_dory_q4_lanes']))
        elif engine != 'strata':
            values.pop('agent_strata_prompt_cache')
        vision_placement = 'separate_observer'
    elif engine == 'strata' or (native_qwen4 and gpu and sys.platform == 'win32'):
        vision_placement = _placement((settings.get('agent_strata_vision_devices') or {}).get(
            model, settings.get('agent_strata_vision_gpu_device', 'cpu')))
    else:
        vision_placement = 'cpu' if native_qwen4 else 'runtime_profile'
    configured = {key: {'value': value, 'editable': True, 'setting': key} for key, value in values.items()}
    effective = {'requested_context_tokens': context, 'decode_threads': threads, 'prompt_batch_threads': batch_threads,
                 'reasoning_placement': _placement(settings.get('reasoning_gpu_device')),
                 'vision_placement': vision_placement,
                 'expert_helper_placement': _placement(settings.get('agent_strata_helper_gpu_device', 'cpu')) if engine == 'strata' else 'off',
                 'expert_helper_cache_mib': settings.get('agent_strata_helper_cache_mib', 3072) if engine == 'strata' else None,
                 'thinking_default': values['enable_thinking'], 'sampling': {
                     key.removeprefix('agent_'): values[key] for key in ('agent_temperature', 'agent_top_p', 'agent_top_k', 'agent_min_p', 'agent_max_tokens')}}
    constraints = {'parallel_slots': _constraint(1, 'owned runtime launch'),
                   'runtime_agent_tools': _constraint(False, 'Pandora owns tool execution'),
                   'offline_inference': _constraint(True, 'owned runtime launch'),
                   'gpu_reserve_mib': _constraint(None, '512 for speech-disabled AI3; otherwise 2048 if speech/studio share reasoning GPU, else 1024. Resolved at launch.', conditional=True),
                   'actual_gpu_layers': _constraint(None, 'Measured auto-fit at launch; not a portable setting.', conditional=True),
                   'reasoning_budget_policy': _constraint({'route_ceiling': values['agent_route_reasoning_budget'], 'lookup_argument_ceiling': values['agent_lookup_reasoning_budget'],
                       'other_turns': values['agent_reasoning_budget'], 'finite_output_fraction_ceiling': .75,
                       'routine_lookup_thinking': routine_effort, 'overall_budget_remains_ceiling': True}, 'qwen_reasoned_tools._reasoning_budget', conditional=True)}
    if family == 'qwen4':
        # Both adapters share controls. Preserve the catalog quantization in the recipe fingerprint.
        constraints['weight_quantization'] = _constraint(Path(SPECS[model].required[0]).parent.name, 'Qwen4 catalog')
    versions = {'verification': 'pinned recipe only; installed binary not probed'}
    exported_environment = {'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1',
                            'ignored_external_prefixes': ['LLAMA_ARG_'], 'secrets_and_device_identifiers': 'excluded'}
    cli = []
    if family == 'dory2' and engine in ('llama.cpp', 'strata', 'strata_dory'):
        from . import dory_runtime
        cuda = engine == 'strata_dory'
        kv = dory_runtime.kv_type(context, native=cuda)
        if not cuda:
            versions.update(source_commit=dory_runtime.COMMIT)
        loops = values['dory_loops']
        effective.update(dory_loops=loops, expert_helper_placement='off', expert_helper_cache_mib=None,
                         kv_cache=kv, recurrent_kv_cache_mode='per_loop',
                         mtp_enabled=False, backend=dory_runtime.NATIVE_BACKEND if cuda else
                         dory_runtime.BACKEND if engine == 'strata' else 'llama_cpp_dory2')
        source_q4 = is_dory_q4_model(model)
        constraints['weight_quantization'] = _constraint('Q4_K_M' if source_q4 else 'Q8_0', 'Dory catalog')
        if loops == 'auto':
            notes.append('Loop depth follows the pass effort. Off uses 1, low uses 2, high and xhigh use 4.')
        count = '<PASS_LOOPS>' if loops == 'auto' else str(loops)
        if engine in ('strata', 'strata_dory'):
            versions.update(frontend=strata_runtime.VERSION)
            cli = ['<PYTHON>', '-I', '<DORY_STRATA_SERVER>', '--model', '<MODEL>', '--loops',
                   '4' if loops == 'auto' else count, '--ctx-size', str(context), '--kv-type', kv]
            if cuda:
                cli.append('--native')
                constraints['actual_gpu_layers'] = _constraint('all', 'Dory CUDA')
                constraints['gpu_required'] = _constraint('NVIDIA CUDA', 'Dory CUDA')
                effective['dory_self_draft'] = values['agent_dory_self_draft'] and loops != 1
                effective['dory_lookup_draft'] = values['agent_dory_lookup_draft']
                effective['dory_q4_lanes'] = values['agent_dory_q4_lanes']
                effective['dory_plain_q4'] = values['agent_dory_plain_q4'] or (source_q4 and not effective['dory_q4_lanes'])
                effective['dory_lane_count'] = values['agent_dory_lane_count'] if effective['dory_q4_lanes'] else 0
                effective['dory_lookahead'] = values['agent_dory_lookahead'] if effective['dory_q4_lanes'] else 0
                effective['weight_format'] = ('q4_k_m' if source_q4 else 'q4_0-derived'
                    if effective['dory_q4_lanes'] or effective['dory_plain_q4'] else 'q8_0')
                effective['dory_draft_tokens'] = (values['agent_dory_draft_tokens']
                    if effective['dory_self_draft'] or effective['dory_lookup_draft'] else 0)
                effective['dory_adaptive_draft'] = values['agent_dory_adaptive_draft'] and effective['dory_self_draft']
                effective['dory_draft_window_max'] = values['agent_dory_draft_window_max'] if effective['dory_adaptive_draft'] else 0
                effective['dory_parallel_draft'] = values['agent_dory_parallel_draft'] and effective['dory_self_draft']
                effective['dory_parallel_window'] = values['agent_dory_parallel_window'] if effective['dory_parallel_draft'] else 0
                if effective['dory_q4_lanes']:
                    effective['dory_mode'] = 'shared_q4_lookup' if effective['dory_lookup_draft'] else 'shared_q4'
                elif effective['dory_lookup_draft']:
                    effective['dory_mode'] = 'lookup_q4' if effective['dory_plain_q4'] else 'lookup_q8'
                elif effective['dory_self_draft']:
                    effective['dory_mode'] = 'loopdraft_q8'
                else:
                    effective['dory_mode'] = 'plain_q4' if effective['dory_plain_q4'] else 'q8'
                if effective['dory_self_draft']:
                    cli.extend(['--self-draft', '--draft-tokens', str(effective['dory_draft_tokens'])])
                    if effective['dory_adaptive_draft']:
                        cli.extend(['--adaptive-draft', '--draft-window-max', str(effective['dory_draft_window_max'])])
                        notes.append('Adaptive Draft Window is experimental. It starts at 3 tokens and adjusts below the selected ceiling; fixed Draft tokens is dormant.')
                    if effective['dory_parallel_draft']:
                        cli.extend(['--parallel-draft', '--parallel-window', str(effective['dory_parallel_window'])])
                        notes.append('Parallel drafting is experimental. One-loop proposals are refined together; target verification uses bounded chunks without lowering context.')
                if effective['dory_lookup_draft']:
                    cli.extend(['--lookup-draft', '--draft-tokens', str(effective['dory_draft_tokens'])])
                    notes.append('Lookup Drafting is experimental. Repeated token sequences propose up to the selected batch size; the target sampler verifies each proposal at the selected loop depth, including one loop. Context stays unchanged.')
                if effective['dory_q4_lanes']:
                    cli.extend(['--q4-lanes', '--lanes', str(effective['dory_lane_count']),
                                '--lookahead', str(effective['dory_lookahead'])])
                    notes.append('Shared Q4 lanes is experimental. Parallel candidate continuations share the selected Q4 weights. The selected-depth Q4 target validates output; context is unchanged. Q8 quality and speedups are not guaranteed.')
                    if effective['dory_lookup_draft']:
                        notes.append('Lookup Drafting seeds one Shared Q4 lane from repeated token sequences, capped by Lookup batch and lookahead. Other lanes retain their normal continuations. No neural drafter is used.')
                if effective['dory_plain_q4']:
                    cli.append('--plain-q4')
                    notes.append(('Q4_K_M weights are read directly from the selected cached model. '
                                  if source_q4 else 'Q4 weights are experimental and locally derived from the cached Q8 model. ')
                                 + 'Used for normal decoding or Lookup Drafting. Context and loop depth stay unchanged; Q8 quality is not guaranteed.')
                if not gpu:
                    notes.append('This configuration requires a reasoning GPU. CPU selection prevents startup.')
            if loops == 'auto':
                cli.append('--adaptive')
            cache = values['agent_strata_prompt_cache']
            effective.update(prompt_cache=cache, conversation_cache_mib=256 if cache else 0)
            if cache:
                cli.append('--prompt-cache')
        else:
            cli = ['<LLAMA_SERVER>', '--offline', '-m', '<MODEL>', '--override-kv', 'dory2.num_loops=int:' + count,
                   '-c', str(context), '--cache-type-k', kv, '--cache-type-v', kv]
    elif engine == 'strata':
        versions['frontend'] = strata_runtime.VERSION
        if dflash2:
            versions.update(frontend_source_commit=strata_runtime.SOURCE_COMMIT,
                frontend_archive_sha256=strata_runtime.ARCHIVE_SHA256, engine_component='conditional DFlash2 worker',
                engine=strata_runtime.PARALLEL_ENGINE_VERSION, engine_release=strata_runtime.PARALLEL_VERSION,
                base_receipt_sha256=strata_runtime.PARALLEL_RECEIPT_SHA256,
                base_executable_sha256=strata_runtime.PARALLEL_EXE_SHA256,
                base_dflash2_pack_sha256=strata_runtime.PARALLEL_PACK_SHA256,
                parallel_assets=strata_parallel_asset_recipe(), draft_vocab_sha256=strata_runtime.MTP_VOCAB_SHA256)
        else:
            versions.update(engine=strata_runtime.ENGINE_VERSION, source_commit=strata_runtime.SOURCE_COMMIT,
                            archive_sha256=strata_runtime.ARCHIVE_SHA256)
        cache = values['agent_strata_prompt_cache']
        from .strata_vision import qwen4_vision_tokens, vision_reserve_mib
        if family == 'qwen4':
            minimum, maximum = qwen4_vision_tokens(settings)
        else:
            from .strata_qwen36 import VISION_MIN_TOKENS, VISION_MAX_TOKENS
            minimum, maximum = VISION_MIN_TOKENS, VISION_MAX_TOKENS
        reader_mib = vision_reserve_mib(maximum)
        prefill = values.get('agent_strata_prefill', 'auto')
        effective.update(vision_min_tokens=minimum, vision_max_tokens=maximum, prefill_batch=prefill)
        constraints.update(context_max_tokens=_constraint(131072, 'Strata adapter launch validation'),
            kv_dtype=_constraint('int8' if family == 'qwen4' else KV_FORMAT, 'pinned model-specific Strata recipe'),
            prefill_batch=_constraint(prefill, 'agent_strata_prefill', conditional=True) if family == 'qwen4'
                else _constraint('auto', 'pinned model-specific Strata recipe'),
            vision_tokens=_constraint({'minimum': minimum, 'maximum': maximum}, 'strata_vision'),
            vision_device_constraint=_constraint(f'Compatible GPU with at least {reader_mib} MiB free. Qwen4 may share its primary with {reader_mib} MiB extra reserved. Shared placement must be confirmed on GPU at startup.', 'strata_vision'),
            fit_max_tokens=_constraint(False, 'Strata frontend config'),
            schema_enforcement=_constraint('Schema prompt plus complete host validation; raw GBNF unsupported.', 'strata_tools'))
        checkpoint = None
        if family == 'qwen4':
            checkpoint = strata_runtime.prompt_cache_every(environment)
            mtp = values.get('agent_strata_qwen4_mtp', False)
            depth = values['agent_qwen4_mtp_depth'] if mtp else None
            # Current preferences use one acceleration switch. Legacy lane fields belong to frozen trial snapshots.
            spec = (strata_runtime.PARALLEL_SPEC if dflash2
                    else depth + 1 if mtp else 2)
            effective.update(mtp_enabled=mtp, mtp_max_draft_tokens=depth, spec_tokens=spec, strata_dflash2=dflash2,
                             speculation='DFlash2' if dflash2 else 'MTP' if mtp else 'suffix/prompt lookup',
                             spec_min_p=0.5 if mtp else None, coupled_draft=mtp)
            coordinated_requested = values.get('agent_strata_qwen4_coordinated', False)
            effective['coordinated_prefetch'] = {'requested': coordinated_requested,
                'effective': None if dflash2 and coordinated_requested else False,
                'status': 'requires_verified_worker' if dflash2 and coordinated_requested else 'inactive'}
            if coordinated_requested:
                constraints['coordinated_prefetch'] = _constraint('Ordinary DFlash2, Windows CUDA sm86, verified worker capability',
                    'strata_runtime.coordinated_files', conditional=True)
                notes.append('Coordinated prefetch uses bounded route forecasts and verifier prefixes with exact target routing. '
                             'Worker capability is checked at load; activation is observed per request. Unsupported workers keep ordinary DFlash2. Speed is workload-dependent.')
            if dflash2:
                effective.update(draft_fallback='none', draft_tap='block-input', draft_conf=strata_runtime.PARALLEL_CONF,
                                 lookup_chain=strata_runtime.PARALLEL_LOOKUP_CHAIN,
                                 expert_helper_placement='off', expert_helper_cache_mib=None)
                constraints['gpu_required'] = _constraint('NVIDIA CUDA', 'Strata Qwen4 parallel engine on Windows')
                notes.append('DFlash2 requires the local parallel engine, draft pack and vocabulary. '
                             'Saved MTP and expert helper preferences stay inactive while parallel drafting is enabled.')
                notes.append('Ordinary parallel drafting can use the installed verified sm86 worker without Shared Lanes. '
                             'An installed verified agent drafter can replace the stock draft pack. '
                             'Absent optional components use their stock fallbacks; selected assets are not probed here.')
            effective.update(prompt_reuse=cache, conversation_cache_mib=strata_runtime.CONVERSATION_CACHE_MIB if cache else 0,
                             checkpoint_every_tokens=checkpoint if cache else 0)
            constraints.update(conversation_cache_mib=_constraint(strata_runtime.CONVERSATION_CACHE_MIB if cache else 0, 'strata_runtime.prompt_cache_args'),
                checkpoint_every_tokens=_constraint(checkpoint if cache else 0, 'startup environment' if strata_runtime.PROMPT_CACHE_EVERY_ENV in environment else 'pinned default'),
                checkpoint_default_tokens=_constraint(strata_runtime.DEFAULT_PROMPT_CACHE_EVERY, 'strata_runtime'),
                mtp_enabled=_constraint(mtp, 'DFlash2 disables MTP' if dflash2 else
                    'agent_strata_qwen4_mtp; requires cached qwen4-mtp-q8 and verified native draft pack', conditional=True),
                speculation_tokens=_constraint(spec, 'DFlash2 verification window' if dflash2 else
                                               'draft depth plus one verification position' if mtp else
                                               'suffix/prompt lookup', conditional=mtp),
                ple_storage=_constraint('RAM', 'explicit RAM PLE recipe'),
                expert_cache=_constraint('auto', 'Strata expert cache'))
            exported_environment['PANDORA_STRATA_PROMPT_CACHE_EVERY'] = {
                'value': checkpoint, 'explicit_override': strata_runtime.PROMPT_CACHE_EVERY_ENV in environment,
                'active': cache, 'editable': False, 'source': 'launch environment; not imported automatically'}
            draft_args = (strata_runtime.parallel_args('<DFLASH2_PACK>', '<DRAFT_VOCAB>') if dflash2
                          else ['--spec', str(spec)])
            cli = ['<strata-engine>', '--pack', '<DERIVED_PACK>', '--native', '<TRUNK>', '--native-dense-gguf', '<TRUNK>',
                   '--ple-gguf', '<PLE>', '--expert-profile', '<EXPERT_PROFILE>', '--expert-cache', 'auto',
                   '--prefill', str(prefill), '--max-context', str(context), '--kv', 'int8', '--ple-io', 'ram',
                   '--pool-workers', str(threads), '--vram-reserve-mib', '<DERIVED_HEADROOM>',
                   *strata_runtime.prompt_cache_args(cache, checkpoint), *draft_args]
            if mtp:
                cli += strata_runtime.mtp_args(depth, '<MTP_PACK>',
                    vocab='<DRAFT_VOCAB>' if strata_runtime.draft_vocabulary() else None)
        else:
            constraints['mtp_enabled'] = _constraint(False, 'Qwen3.6 Strata adapter')
            effective.update(prompt_reuse=cache, conversation_cache_mib=None if cache else 0,
                             checkpoint_every_tokens=None if cache else 0)
            constraints.update(conversation_cache_mib=_constraint('upstream default' if cache else 0, 'Qwen3.6 adapter leaves enabled caching to Strata'),
                checkpoint_every_tokens=_constraint('upstream default' if cache else 0, 'Qwen3.6 does not consume the Qwen4 checkpoint override'),
                expert_vram_gib=_constraint(None, 'max(0, free GPU GiB - 3 - headroom MiB / 1024), measured at launch', conditional=True))
            cli = ['<strata-engine>', '--native', '<MODEL>', '--max-context', str(context), '--prefill', 'auto',
                   '--mtp', '0', '--kv', KV_FORMAT, '--pool-workers', str(threads), '--expert-vram', '<DERIVED_EXPERT_VRAM>', '--vision']
            if not cache:
                cli += strata_runtime.prompt_cache_args(False, 0)
        exported_environment.update(OMP_NUM_THREADS=str(threads if family == 'qwen4' else batch_threads),
            STRATA_NO_UPDATE_CHECK='1', PYTHONNOUSERSITE='1', CUDA_DEVICE_ORDER='PCI_BUS_ID',
            ignored_external_prefixes=['LLAMA_ARG_', 'STRATA_', 'PYTHON'])
        if family == 'qwen4':
            exported_environment['STRATA_ROUTE_TAIL_SKIP'] = '0'
        effective['vision_threads'] = batch_threads
    elif engine in ('llama.cpp', 'llamampere'):
        ampere = engine == 'llamampere'
        qwen4 = family == 'qwen4'
        long_qwen = gpu and model in {'qwen35-9b-q4', 'qwen36-35b-a3b-q4', 'qwen38-27b-q4'} and context >= 65536
        versions['engine'] = (llamampere_runtime.VERSION if ampere else alternative_runtime.runtime_spec('llama_cpp_qwen4').version if qwen4 else 'installed legacy build; not probed')
        if ampere:
            versions['archive_sha256'] = llamampere_runtime.ARCHIVE_SHA256
        elif qwen4:
            versions['archive_sha256'] = alternative_runtime.runtime_spec('llama_cpp_qwen4').assets[0].sha256
        native = effective_llama_tuning(values, gpu=gpu) if qwen4 else {}
        batch = native.get('agent_llama_batch', 256)
        microbatch = native.get('agent_llama_ubatch', 256)
        auto_fit = gpu and not native.get('agent_llama_n_cpu_moe')
        cache_value = 8192 if qwen4 else None if ampere or long_qwen else 128
        constraints.update(kv_dtype=_constraint('preset-owned' if ampere else 'q8_0' if qwen4 or long_qwen else 'runtime default', 'owned model/runtime launch recipe'),
            batch_tokens=_constraint('preset-owned' if ampere else batch, 'agent_llama_batch' if qwen4 else 'owned model/runtime launch recipe', conditional=qwen4),
            microbatch_tokens=_constraint('preset-owned' if ampere else microbatch, 'agent_llama_ubatch' if qwen4 else 'owned model/runtime launch recipe', conditional=qwen4),
            prefix_cache_mib=_constraint(cache_value, 'Qwen4: 8192; long-context Qwen/AI3: 8192 if free system RAM >=32 GiB, else 128; other models: 128.', conditional=cache_value is None),
            mmproj_placement=_constraint(vision_placement if qwen4 else 'cpu' if ampere or not gpu else 'selected GPU if a matching projector is registered', 'owned launch recipe'),
            flash_attention=_constraint('preset-owned' if ampere else 'on' if qwen4 or long_qwen else 'runtime default', 'owned launch recipe'),
            fit=_constraint('on' if auto_fit else 'off', 'configured CPU/GPU policy; actual GPU occupancy evaluated at launch', conditional=True),
            seed=_constraint(0, 'local request payload'))
        cli = ['<llama-server>', '-m', '<MODEL>', '--offline', '--host', '127.0.0.1', '--port', '<OWNED_PORT>',
               '--api-key-file', '<EPHEMERAL_KEY>', '-c', str(context), '-np', '1', '-t', str(threads), '-tb', str(batch_threads),
               '--cache-ram', str(cache_value) if cache_value is not None else '<RAM_DEPENDENT_CACHE>', '--metrics']
        if ampere:
            cli += ['--preset', '12dense', 'headless', '--attn-sparse-map', '<SIDECAR>', '--image-min-tokens', '1024',
                    '--checkpoint-min-step', '1024', '--cache-ram-checkpoints', '8']
            constraints.update(checkpoint_min_step=_constraint(1024, 'llamAmpere launch recipe'),
                ram_checkpoints=_constraint(8, 'llamAmpere launch recipe'))
            exported_environment['GGML_CUDA_STACK_LIMIT'] = str(llamampere_runtime.CUDA_STACK_LIMIT_BYTES)
        else:
            cli += ['-b', str(batch), '-ub', str(microbatch)]
        if qwen4 or long_qwen:
            cli += ['--flash-attn', 'on', '--cache-type-k', 'q8_0', '--cache-type-v', 'q8_0']
        cli += ['--device', '<SELECTED_GPU>', '--split-mode', 'none'] if gpu else ['--device', 'none', '-ngl', '0']
        cli += ['--fit', 'on', '--fit-target', '<DERIVED_HEADROOM>'] if auto_fit else ['--fit', 'off']
        if qwen4:
            effective['llama_tuning'] = native
            constraints['gpu_reserve_mib'] = _constraint(None,
                'Larger of the requested reserve and automatic headroom at launch (1024 MiB, or 2048 MiB when sharing with voice).'
                if auto_fit else 'Unused while automatic fitting is off.', conditional=True)
            if native['agent_llama_n_cpu_moe']:
                cli += ['--n-cpu-moe', str(native['agent_llama_n_cpu_moe'])]
            if native['agent_llama_moe_cache_mib']:
                cli += ['--moe-cache-mib', str(native['agent_llama_moe_cache_mib']),
                        '--moe-cache-cpu-share', str(native['agent_llama_moe_cpu_share'])]
            constraints['ple_storage'] = _constraint('CPU/RAM; lazy-mode off; no OS memory lock', 'Qwen4 native launch recipe')
            constraints['mtp_enabled'] = _constraint(values['agent_qwen4_mtp'], 'owner setting; requires approved cached sidecar')
            cli += ['--lazy-mode', 'off', '--no-agent', '--jinja']
            cli += ['--mmproj', '<PROJECTOR>']
            cli += ['--no-mmproj-offload'] if vision_placement == 'cpu' else ['--mmproj-device', '<SELECTED_VISION_GPU>']
            depth = values['agent_qwen4_mtp_depth'] if values['agent_qwen4_mtp'] else None
            effective['mtp_max_draft_tokens'] = depth
            if depth is not None:
                cli += ['--spec-type', 'draft-mtp', '--spec-draft-n-max', str(depth), '--spec-draft-model', '<MTP>']
        if model == 'nemotron-3-super-120b':
            cli += ['--cpu-moe', '--no-repack']
            constraints['expert_placement'] = _constraint('CPU MoE; repacking disabled', 'owned Super profile')
    elif engine == 'rustingstrata':
        versions['engine'] = alternative_runtime.runtime_spec('rustingstrata').version
        constraints['support'] = _constraint('Experimental text adapter; pinned Qwen4 vision is unavailable.', 'runtime capability registry')
        cli = ['<rustingstrata>', 'serve', '--model', '<MODEL>', '--ctx', str(context), '--threads', str(threads), '--parallel', '1', '--no-webui', '--mcp', '<EMPTY_MCP_CONFIG>']
    else:
        notes.append('Provider-specific binary defaults are not inferred. The provider owns unsupported tuning controls.')
    code_names = ('cached_llama.py', 'model_runtimes.py', 'strata_runtime.py', 'strata_qwen36.py',
                  'alternative_runtime.py', 'llamampere_runtime.py', 'qwen_reasoned_tools.py', 'strata_tools.py')
    if family == 'dory2':
        code_names += ('dory_runtime.py',)
    source = Path(__file__).parent
    source_hashes = {name: hashlib.sha256((source / name).read_bytes()).hexdigest() for name in code_names}
    result = {'schema_version': 1, 'engine': engine, 'model_family': family, 'provider': provider,
              'configurable': configured, 'effective': effective, 'constraints': constraints,
              'versions': versions, 'cli_recipe': {'tokens': cli, 'executable': False, 'placeholders': True,
                  'purpose': 'Illustrative selected tuning flags; resource/auth/asset checks remain owned by Pandora.'},
              'environment': exported_environment, 'implementation_sha256': source_hashes, 'notes': notes}
    result['fingerprint'] = hashlib.sha256(json.dumps(result, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
    return result
