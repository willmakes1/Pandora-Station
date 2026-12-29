"""Read-only, bounded provenance capture for future local benchmark sets.

No model load, inference, acquisition, network service query or live Kuzu access.
Collection failures produce explicit unknowns, never a failed benchmark attempt.
"""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import ast
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import re
import subprocess
import sys

from .config import DORY_LANES_DEFAULT, DORY_LOOKAHEAD_DEFAULT, DORY_DRAFT_TOKENS_DEFAULT, DORY_DRAFT_WINDOW_MAX_DEFAULT, DORY_PARALLEL_WINDOW_DEFAULT, LLAMA_QWEN4_DEFAULTS
from .cache import is_dory_model, is_dory_q4_model, QWEN4_IQ4_XS_ID


PROFILE_KEYS = ('agent_provider', 'agent_model', 'agent_context', 'enable_thinking',
    'agent_fcm_enabled', 'agent_fcm_model', 'agent_fcm_context', 'agent_fcm_max_tokens', 'agent_fcm_threads', 'agent_fcm_device',
    'agent_fcm_effort_mode', 'agent_fcm_reasoning_effort', 'agent_fcm_max_workers',
    'agent_reasoning_budget', 'agent_reasoning_effort', 'agent_route_reasoning_budget', 'agent_lookup_reasoning_budget',
    'agent_routine_reasoning_effort', 'agent_max_tokens', 'agent_temperature', 'agent_top_p',
    'agent_top_k', 'agent_min_p', 'agent_native_threads', 'agent_native_batch_threads',
    'agent_gpu_layers', 'agent_cpu', 'agent_model_variant', 'agent_keep_alive',
    'agent_qwen4_engine', 'agent_qwen4_mtp', 'agent_strata_qwen4_mtp', 'agent_strata_qwen4_dflash2', 'agent_strata_qwen4_coordinated',
    'strata_shared_lanes', 'strata_lane_version', 'strata_lane_budget',
    'agent_model_engines', 'agent_strata_vision_gpu_device',
    'agent_qwen4_mtp_depth', 'agent_strata_prefill', 'dory_loops', 'agent_dory_self_draft', 'agent_dory_lookup_draft', 'agent_dory_plain_q4', 'agent_dory_q4_lanes', 'agent_dory_lane_count', 'agent_dory_lookahead',
    'agent_dory_draft_tokens', 'agent_dory_adaptive_draft', 'agent_dory_draft_window_max', 'agent_dory_parallel_draft', 'agent_dory_parallel_window',
    'agent_strata_vision_min_tokens', 'agent_strata_vision_max_tokens',
    'working_memory_details', 'working_memory_conclusions',
    'agent_strata_prompt_cache', 'agent_strata_helper_gpu_device', 'agent_strata_helper_cache_mib', 'agent_strata_vision_devices',
    'agent_steering_profile', 'agent_steering_l14', 'agent_steering_l13',
    'reasoning_gpu_device', 'speech_gpu_device', 'studio_gpu_device', 'image_gpu_device',
    'speech_models_enabled', 'share_reasoning_voice_gpu', 'live_tts_model', 'tts_model',
    'device', 'image_compute_mode', 'image_model', 'sampling_revision', 'context_budget_revision',
    'visual_trial_workflow', 'visual_citation_chars', 'visual_observer_temperature',
    'visual_observer_image_tokens', 'visual_observer_max_tokens', 'visual_observer_threads')
SETTINGS_KEYS = PROFILE_KEYS + (
    'conversation_tools_enabled', 'autonomous_decisions', 'conversation_max_tool_calls',
    'fast_spoken_replies', 'coding_specialist_enabled', 'coding_specialist_model',
    'memory_ram_enabled', 'memory_ram_checkpoint_seconds', 'memory_buffer_pool_mib',
    'memory_history_enabled', 'memory_context_enabled', 'reflection_enabled',
    'reflection_allow_images', 'reflection_allow_knowledge', 'reflection_allow_learning',
    'reflection_allow_research', 'reflection_allow_skills', 'reflection_idle_seconds', 'reflection_interval_seconds',
    'reflection_max_cycles_per_hour', 'reflection_max_images_per_hour',
    'image_steps', 'image_guidance', 'image_threads', 'image_width', 'image_height',
    'image_seed', 'image_sampler', 'image_scheduler', 'image_clip_skip',
    'image_use_agent_prompt', 'mesh_model', 'mesh_compute_mode', 'mesh_mv_variant',
    'mesh_dtype', 'mesh_steps', 'mesh_guidance', 'mesh_flashvdm', 'mesh_view_size',
    'asr_device', 'asr_language', 'asr_threads', 'diarization_backend', 'diarization_threads',
    'tts_threads', 'tts_interop_threads', 'kokoro_threads', 'kokoro_device',
    'system_prompt_override_enabled', 'voice_prompt_override_enabled')
PROMPT_KEYS = ('system_prompt_override', 'conversation_tool_instruction', 'voice_prompt_override',
    'reflection_instruction', 'memory_instruction', 'avatar_instruction', 'image_prompt_instruction',
    'creator_mission')
PARAMETER_KEYS = ('traits', 'persona_sliders', 'voice_sliders')
RUNTIME_OPTION_KEYS = ('threads_batch', 'gpu_reserve_mib', 'runtime_engine', 'mtp_enabled', 'strata_dflash2', 'vision_gpu_device', 'prompt_cache',
                       'strata_coordinated',
                       'strata_shared_lanes', 'strata_lane_version', 'strata_lane_budget',
                       'vision_min_tokens', 'vision_max_tokens', 'mtp_depth', 'strata_prefill',
                       'reasoning_effort', 'helper_gpu_device', 'helper_cache_mib', 'dory_loops', 'dory_self_draft', 'dory_lookup_draft', 'dory_q4_lanes', 'dory_lane_count', 'dory_lookahead',
                       'dory_draft_tokens', 'dory_adaptive_draft', 'dory_draft_window_max', 'dory_parallel_draft', 'dory_parallel_window')
# Both the broader benchmark record and the visual trial identity cover the
# same decision path. Project-only changes must not alter visual trial identity.
VISUAL_DECISION_SOURCES = (
    'problem_solving.py', 'prompt_layout.py', 'visual_decision.py', 'visual_workflow.py', 'visual_interaction.py',
    'decision_checks.py', 'decision_contract.py', 'visual_measurements.py',
    'visual_evidence.py', 'visual_experience_adapter.py', 'visual_memory_projection.py', 'visual_changes.py',
    'visual_inspection.py', 'visual_scene.py', 'visual_expression.py',
    'visual_memory_commit.py', 'visual_predictions.py', 'visual_prediction_ledger.py',
    'visual_repetition.py', 'visual_recovery.py', 'visual_response_schema.py', 'working_record.py', 'observer_comparison.py')
SOURCE_FILES = ('benchmark_manifest.py', 'visual_trials.py', 'visual_trials_controller.py',
    'strata_vision.py', 'strata_vision_server.py', 'strata_gpu_plan.py', 'gpu_resource_leases.py', 'image_runtime.py',
    'system_resources.py', 'native_runtime_diagnostics.py', 'inference_failures.py', 'visual_level_stats.py',
    *VISUAL_DECISION_SOURCES, 'trial_models.py', 'project_decision.py', 'project_experience.py',
    'structured_json.py', 'schema_correction.py', 'schema_presentation.py', 'vision_messages.py', 'action_sequences.py', 'workspace_sequences.py',
    'workspace_registry.py', 'mini_task_contract.py', 'conversation.py', 'cached_llama.py',
    'qwen_reasoned_tools.py', 'qwen4_tools.py', 'alternative_runtime.py', 'strata_runtime.py', 'strata_qwen36.py', 'model_runtimes.py', 'strata_tools.py', 'owned_process.py',
    'conversation_grammar.py', 'agent_runtime.py', 'model_context.py',
    'compute_policy.py', 'gpu_devices.py', 'arc_environment.py', 'arc_environment_worker.py',
    'arc_scoring.py', 'llamampere_runtime.py', 'config.py', 'self_knowledge.py')
PACKAGES = ('PyQt6', 'numpy', 'Pillow', 'jsonschema', 'kuzu', 'psutil', 'requests',
            'torch', 'transformers', 'llama-cpp-python', 'ollama', 'arc-agi', 'arcengine',
            'nvidia-cuda-runtime-cu12', 'nvidia-cublas-cu12', 'nvidia-cudnn-cu12',
            'ctranslate2', 'onnxruntime-gpu', 'faster-whisper')
ENVIRONMENT_KEYS = ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
    'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'CUDA_DEVICE_ORDER',
    'CUDA_VISIBLE_DEVICES', 'HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE')


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    ensure_ascii=False, allow_nan=False).encode('utf8')).hexdigest()


def _scalars(source, keys):
    if not isinstance(source, dict):
        return {}
    return {key: value for key in keys if key in source
            and ((value := source[key]) is None or type(value) in (str, int, bool)
                 or type(value) is float and math.isfinite(value))}


def llama_tuning_fields(source):
    """Retain only the six numeric controls. Never export arbitrary nested options."""
    return {key: value for key, value in _scalars(source, LLAMA_QWEN4_DEFAULTS).items()
            if type(value) in (int, float)}


def _runtime_snapshot(options):
    result = _scalars(options, RUNTIME_OPTION_KEYS)
    if result.get('runtime_engine') == 'llama_cpp_qwen4':
        tuning = llama_tuning_fields(options.get('llama_tuning'))
        if tuning:
            result['llama_tuning'] = tuning
    return result


def _unknown(exc=None):
    # Exceptions can contain paths, endpoints or credentials; retain only class.
    return {'status': 'unavailable', 'reason': type(exc).__name__ if exc else 'Not collected'}


def _small_json(path):
    path = Path(path)
    if path.stat().st_size > 1024 * 1024:
        raise ValueError('Metadata exceeds its bounded read budget.')
    value = json.loads(path.read_text(encoding='utf8'))
    if not isinstance(value, dict):
        raise ValueError('Expected metadata object.')
    return value


def _file_identity(path, *, hash_small=False):
    """Stat large files. Hash only a small source/runtime file when requested."""
    path = Path(path)
    stat = path.stat()
    value = {'filename': path.name, 'bytes': stat.st_size, 'mtime_ns': stat.st_mtime_ns}
    if hash_small and stat.st_size <= 4 * 1024**2:
        value['sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
        value['sha256_source'] = 'current_small_file'
    return value


def _hardware(_context):
    from .gpu_devices import gpu_inventory, nvidia_smi_path
    cpu = {'model': platform.processor() or None, 'logical_cores': os.cpu_count(),
           'physical_cores': None, 'architecture': platform.machine()}
    memory = {'total_bytes': None, 'available_bytes_at_capture': None}
    process_affinity = None
    try:
        import psutil
        cpu['physical_cores'] = psutil.cpu_count(logical=False)
        vm = psutil.virtual_memory()
        memory.update(total_bytes=int(vm.total), available_bytes_at_capture=int(vm.available))
        try:
            process_affinity = psutil.Process().cpu_affinity()
        except (AttributeError, OSError, psutil.Error):
            pass
    except (ImportError, OSError, RuntimeError):
        pass
    if os.name != 'nt':
        from .system_resources import system_resources
        native = system_resources()
        cpu['physical_cores'] = cpu['physical_cores'] or native['physical_cores']
        for key in memory:
            if memory[key] is None:
                memory[key] = native[key]
        if process_affinity is None:
            process_affinity = native['host_process_cpu_affinity']
    if os.name == 'nt':
        # psutil is optional in the GUI environment; native APIs keep resource
        # evidence available without installing a dependency or importing Torch.
        try:
            from .system_resources import windows_resources
            native = windows_resources()
            cpu['physical_cores'] = cpu['physical_cores'] or native['physical_cores']
            for key in memory:
                if memory[key] is None:
                    memory[key] = native[key]
            if process_affinity is None:
                process_affinity = native['host_process_cpu_affinity']
        except (OSError, AttributeError, ValueError):
            pass
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                    r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as key:
                cpu['model'] = winreg.QueryValueEx(key, 'ProcessorNameString')[0].strip()
        except OSError:
            pass
    drivers = {}
    try:
        executable = nvidia_smi_path()
        if executable:
            probe = subprocess.run([executable, '--query-gpu=index,driver_version',
                '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=3,
                check=True, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            for line in probe.stdout.splitlines():
                index, version = [x.strip() for x in line.split(',', 1)]
                drivers[int(index)] = version
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    gpus = []
    for row in gpu_inventory():
        gpu = _scalars(row, ('index', 'uuid', 'name', 'total_mib', 'free_mib', 'used_mib', 'compute_capability'))
        gpu['driver_version'] = drivers.get(row['index'])
        gpus.append(gpu)
    return {'status': 'available', 'cpu': cpu, 'ram': memory, 'gpus': gpus,
            'host_process_cpu_affinity': process_affinity,
            'gpu_probe': 'NVIDIA inventory only; empty means unavailable or no NVIDIA device',
            'probe_timeout_seconds': {'inventory': 5, 'driver': 3}}


def _software(_context):
    packages = {}
    for name in PACKAGES:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    installed = {}
    try:
        for distribution in importlib.metadata.distributions():
            name = distribution.metadata.get('Name')
            if name:
                installed[str(name)] = str(distribution.version)
    except (OSError, ValueError):
        pass
    torch_build = {}
    try:
        version_file = Path(importlib.metadata.distribution('torch').locate_file('torch/version.py'))
        if version_file.stat().st_size <= 65536:
            for node in ast.parse(version_file.read_text('utf8')).body:
                name = (node.targets[0].id if isinstance(node, ast.Assign) and len(node.targets) == 1
                        and isinstance(node.targets[0], ast.Name) else
                        node.target.id if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) else None)
                if name in {'cuda', 'hip', '__version__', 'debug'}:
                    try:
                        torch_build[name] = ast.literal_eval(node.value)
                    except (ValueError, TypeError):
                        pass
    except (OSError, SyntaxError, importlib.metadata.PackageNotFoundError):
        pass
    return {'status': 'available', 'os': {'system': platform.system(), 'release': platform.release(),
            'version': platform.version(), 'machine': platform.machine()},
            'python': {'version': platform.python_version(), 'implementation': platform.python_implementation(),
                       'bits': 64 if sys.maxsize > 2**32 else 32}, 'packages': packages,
            'installed_distributions': dict(sorted(installed.items(), key=lambda item:item[0].lower())),
            'torch_build_metadata_without_import': torch_build or None,
            'ollama_python_client_version': packages['ollama'],
            'ollama_server_version': {'status':'not_queried', 'reason':'No running service queries or binary launches.'},
            'scope': 'Host packages; environment-specific SDK versions are captured in environment receipts.'}


def _quantization(filename):
    match = re.search(r'(?:UD-)?I?Q\d(?:_[A-Z0-9]+)*|MXFP\d|AI\d|F(?:16|32)|BF16', filename, re.I)
    return match.group(0) if match else None


def _server_version(executable):
    """Version-only local process: no model arguments or existing service query."""
    try:
        output = subprocess.run([str(executable), '--version'], capture_output=True, text=True,
            encoding='utf8', errors='replace', timeout=3, check=False,
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        if output.returncode != 0:
            return {'status':'unavailable', 'reason':'Version command did not complete successfully.'}
        for line in (output.stdout + '\n' + output.stderr)[:8192].splitlines():
            match = re.fullmatch(r'\s*(?:llama(?:\.cpp)?(?:[- ]server)?\s+)?(?:version|build)\s*[:=]\s*'
                r'([A-Za-z0-9.+_-]+)(?:\s+\(([a-f0-9]{7,40})\))?\s*', line, re.I)
            if match:
                return {'status':'available', 'build':match.group(1), 'commit':match.group(2),
                        'source':'local executable --version'}
        return {'status':'unavailable', 'reason':'Version output did not contain a recognized build identifier.'}
    except (OSError, subprocess.SubprocessError) as exc:
        return _unknown(exc)


def _cached_asset(identifier, cache):
    from .cache import SPECS
    from .cached_llama import SHARED_MODELS
    spec = SPECS.get(identifier)
    if spec is None:
        shared = SHARED_MODELS.get(identifier)
        if shared is None:
            return dict(id=identifier, **_unknown())
        path, expected_size = shared
        return {'id': identifier, 'status': 'available', 'file': _file_identity(path),
                'expected_bytes': expected_size, 'revision': None, 'sha256': None,
                'checksum_status': 'No registered digest; weights were not hashed.',
                'quantization_label': _quantization(Path(path).name)}
    info = {'id': identifier, 'repository': spec.repo, 'catalog_revision': spec.revision or None,
            'expected_sha256': spec.sha256 or None, 'expected_bytes': spec.file_bytes or None,
            'quantization_label': _quantization(spec.required[0]), 'quantization_source': 'declared filename',
            'checksum_status': 'Pinned expected digest; current file not rehashed or certified by this capture.'}
    if spec.files:
        info['expected_bytes'] = sum(size for _, size, _ in spec.files)
        info['files'] = [{'relative_filename':name, 'expected_bytes':size, 'expected_sha256':digest}
                         for name, size, digest in spec.files]
    try:
        folder = cache.resolve(identifier)
        path = folder / spec.required[0]
        info.update(status='available', file=_file_identity(path))
        for file in info.get('files', []):
            file['file'] = _file_identity(folder / file['relative_filename'])
        try:
            entry = _small_json(cache.manifest).get(identifier, {})
            info['cache_registration'] = _scalars(entry, ('repo', 'revision', 'sha256', 'verified_at'))
        except (OSError, ValueError):
            info['cache_registration'] = None
        if path.suffix.lower() == '.gguf':
            from .model_context import gguf_context_info
            try:
                header = gguf_context_info(path)
                info['gguf_header'] = _scalars(header, ('architecture', 'metadata_key', 'native_context_length'))
            except (OSError, ValueError, RuntimeError):
                info['gguf_header'] = _unknown()
    except Exception as exc:
        info.update(_unknown(exc))
    return info


def _qwen4_engine(settings, options):
    """A trial can override the app's selected engine without losing its saved MTP preference."""
    from .alternative_runtime import DEFAULT_QWEN4_ENGINE
    engine = options.get('runtime_engine') or settings.get('agent_qwen4_engine') or DEFAULT_QWEN4_ENGINE
    return DEFAULT_QWEN4_ENGINE if engine == 'auto' else engine


def _qwen4_drafting(model, settings, options):
    """Resolve MTP and DFlash2 from the trial's frozen options before saved preferences."""
    engine = _qwen4_engine(settings, options)
    if engine == 'strata':
        if (sys.platform == 'win32' and model == QWEN4_IQ4_XS_ID
                and options.get('strata_dflash2', settings.get('agent_strata_qwen4_dflash2')) is True):
            return False, True
        # Older snapshots can include the native preference even on Strata.
        mtp = settings.get('agent_strata_qwen4_mtp') is True and options.get('mtp_enabled', True) is True
    else:
        mtp = engine == 'llama_cpp_qwen4' and bool(options.get('mtp_enabled', settings.get('agent_qwen4_mtp', False)))
    return mtp, False


def _models(context):
    from .cache import ModelCache, QWEN4_MODEL_IDS
    from .cached_llama import VISION_PROJECTORS
    from .llamampere_runtime import MODEL_ID, SIDECAR_ID
    cache, results = ModelCache(), {}
    for model in context['profiles']:
        if context['profiles'][model].get('agent_provider') != 'llama_cached':
            results[model] = {'status': 'unavailable', 'reason': 'Provider not inspected; no Ollama/service query was made.'}
            continue
        item = {'model': _cached_asset(model, cache), 'projector': None, 'sidecar': None}
        if model in VISION_PROJECTORS:
            item['projector'] = _cached_asset(VISION_PROJECTORS[model], cache)
        if model == MODEL_ID:
            item['sidecar'] = _cached_asset(SIDECAR_ID, cache)
        if model in QWEN4_MODEL_IDS:
            profile = context['profiles'][model]
            item['mtp_enabled'], item['strata_dflash2'] = _qwen4_drafting(
                model, dict(context.get('settings', {}), **profile), profile.get('cached_runtime_options') or {})
            item['mtp'] = None if item['strata_dflash2'] else _cached_asset('qwen4-mtp-q8', cache)
        results[model] = item
    return results


def _vision_projector_policy(settings, options, inventory, *, allow_gpu=True):
    from .gpu_devices import resolve_gpu
    selector = options.get('vision_gpu_device', settings.get('agent_strata_vision_gpu_device', 'cpu')) if allow_gpu else 'cpu'
    device = resolve_gpu(selector, role='speech', devices=inventory) if selector != 'cpu' else None
    return {'vision_projector_selector': selector,
            'vision_projector_device': device['uuid'] if device else 'cpu',
            'vision_projector_gpu': _scalars(device or {}, ('index', 'uuid', 'name', 'total_mib'))}


def _strata_vision_policy(settings, options, inventory):
    return {**_vision_projector_policy(settings, options, inventory),
            'expert_helper_selector': options.get('helper_gpu_device', 'cpu'),
            'expert_helper_budget_mib': options.get('helper_cache_mib', 3072),
            'expert_helper_note': 'Qwen4 only, experimental. Actual slots and primary vision reserve are captured at worker load.'}


def _strata_prompt_cache(settings, options):
    """Strata prompt reuse as launched: the run's options, else the saved opt-in (default off)."""
    return bool(options.get('prompt_cache', settings.get('agent_strata_prompt_cache', False)))


def _strata_parallel_runtime(row, options, device):
    """Record the optional native engine separately from the original server and vision runtime."""
    from . import strata_runtime as strata
    from .cache import CacheMissing
    from .config import (STRATA_LANE_BUDGET_DEFAULT, validate_strata_lane_budget,
                         STRATA_LANE_VERSION_DEFAULT, validate_strata_lane_version)
    from .harness_runtime_manifest import strata_parallel_asset_recipe
    executable, pack = strata.parallel_paths()
    row['runtime_attestation'] = {
        'frontend': row['runtime_attestation'], 'version': strata.PARALLEL_VERSION,
        'engine_component': 'conditional DFlash2 worker', 'engine_version': strata.PARALLEL_ENGINE_VERSION,
        'stock_receipt_sha256': strata.PARALLEL_RECEIPT_SHA256,
        'stock_executable_sha256': strata.PARALLEL_EXE_SHA256,
        'stock_dflash2_pack_sha256': strata.PARALLEL_PACK_SHA256,
        'parallel_assets': strata_parallel_asset_recipe(),
        'asset_selection': 'unobserved; expected pins and local file metadata do not attest a running worker',
        'draft_vocab_sha256': strata.MTP_VOCAB_SHA256}
    row['runtime_version'] = {'version': strata.PARALLEL_VERSION, 'frontend': strata.VERSION,
        'source': 'Conditional DFlash2 recipe and stock fallback file metadata. Selected engine and pack are not observed.'}
    row['frontend_executable'] = row.pop('executable')
    row['cuda_build_label'] = 'strata-q4-lite CUDA 12'
    for key, path in (('stock_executable', executable), ('stock_dflash2_pack', pack)):
        try:
            if not path.is_file():
                raise FileNotFoundError
            row[key] = _file_identity(path)
        except OSError as exc:
            row[key] = _unknown(exc)
            row.update(_unknown(exc))
    for key in ('executable', 'dflash2_pack'):
        row[key] = {'status': 'unobserved',
                    'reason': 'Conditional asset selection is verified at worker launch, which this capture did not observe.'}
    try:
        if strata.draft_vocabulary() is None:
            raise FileNotFoundError
    except (OSError, ValueError) as exc:
        row.update(_unknown(exc))
        row['draft_vocabulary'] = _unknown(exc)
    row['runtime_version']['status'] = row['status']
    row['launch_policy'].update(speculation='DFlash2', spec_tokens=strata.PARALLEL_SPEC,
        draft_fallback='none', draft_tap='block-input', draft_conf=strata.PARALLEL_CONF,
        lookup_chain=strata.PARALLEL_LOOKUP_CHAIN,
        gpu_required=True, expert_helper_selector='cpu', expert_helper_budget_mib=0,
        expert_helper_note='Parallel drafting disables the expert helper.')
    coordinated = options.get('strata_coordinated') is True
    row['launch_policy'].update(strata_coordinated_requested=coordinated, strata_coordinated=False)
    if coordinated and options.get('strata_shared_lanes') is not True:
        try:
            _, coordinated_digest = strata.coordinated_files(device)
        except CacheMissing as exc:
            row['launch_policy']['coordinated_note'] = str(exc)
        else:
            row['launch_policy'].update(strata_coordinated=True, coordinated_worker_sha256=coordinated_digest,
                coordinated_note='Eligible verified recipe at capture; running-worker activation was not observed.')
    # Frozen pre-lane trials must retain their original recipe even if the
    # operator has since enabled Shared Lanes for new generations.
    if options.get('strata_shared_lanes') is not True:
        return
    policy = row['launch_policy']
    version = validate_strata_lane_version(options.get('strata_lane_version', STRATA_LANE_VERSION_DEFAULT))
    budget = validate_strata_lane_budget(options.get('strata_lane_budget', STRATA_LANE_BUDGET_DEFAULT))
    policy.update(strata_shared_lanes_requested=True, strata_shared_lanes=False,
                  strata_lane_version=version, strata_lane_budget=budget)
    if not strata.shared_lanes_supported(device):
        policy['shared_lanes_note'] = 'Standard DFlash2 selected. No supported sm86 reasoning GPU in the snapshot.'
        return
    try:
        worker, digest = strata.shared_lanes_files(version=version)
    except CacheMissing:
        policy['shared_lanes_note'] = 'Standard DFlash2 selected. Optional component absent.'
        return
    row['base_executable'] = row['stock_executable']
    row['executable'] = _file_identity(worker)
    attestation = row['runtime_attestation']
    attestation['base_executable_sha256'] = attestation['stock_executable_sha256']
    attestation.update(engine_component=f'qwen4-lanes-v{version}', expected_executable_sha256=digest)
    row['runtime_version']['source'] = f'Shared Lanes V{version} on Strata DFlash2. Local worker hash verified.'
    policy.update(strata_shared_lanes=True, spec_tokens=strata.SHARED_LANES_SPEC, lookup_chain=0)


def _runtime(context):
    from .background_coder import SERVER
    from .cache import QWEN4_MODEL_IDS
    from .cached_llama import cached_runtime_options, VISION_PROJECTORS
    from .compute_policy import reasoning_gpu_conflict
    from .gpu_devices import resolve_gpu
    from .llamampere_runtime import MODEL_ID, VERSION, RUNTIME_DIR, ARCHIVE_SHA256, CUDA_STACK_LIMIT_BYTES
    hardware = context.get('hardware', {})
    inventory = hardware.get('gpus', [])
    available_ram = (hardware.get('ram') or {}).get('available_bytes_at_capture')
    results = {}
    for model, profile in context['profiles'].items():
        configured = dict(context['settings'], **profile)
        if configured.get('agent_provider') != 'llama_cached':
            results[model] = {'status': 'unavailable', 'reason': 'External runtime not queried; configured values retained.'}
            continue
        ampere = model == MODEL_ID
        qwen4 = model in QWEN4_MODEL_IDS
        settings = _scalars(configured, PROFILE_KEYS)
        if qwen4:
            settings.update(llama_tuning_fields(configured))
        settings['agent_model'] = model
        try:
            options = profile.get('cached_runtime_options') or cached_runtime_options(settings)
            gpu = settings.get('reasoning_gpu_device') != 'cpu' and not reasoning_gpu_conflict(
                settings, image_priority=settings.get('image_compute_mode') == 'gpu_image_priority')
            selected = resolve_gpu(settings.get('reasoning_gpu_device', 'auto'), devices=inventory) if gpu else None
            native = (((context.get('models', {}).get(model) or {}).get('model') or {}).get('gguf_header') or {}).get('native_context_length')
            requested = settings.get('agent_context') or 65536
            effective = min(requested, native) if type(native) is int and type(requested) is int else requested
            long_qwen = gpu and model in {'qwen35-9b-q4','qwen36-35b-a3b-q4','qwen38-27b-q4'} and effective >= 65536
            row = {'status': 'available', 'implementation': 'llamAmpere' if ampere else 'llama.cpp',
                'configured_context': requested, 'effective_context_from_model_header': effective,
                'native_context': native, 'runtime_options': _runtime_snapshot(options),
                'thread_allocation': {'reasoning_decode_threads':settings.get('agent_native_threads',8),
                    'reasoning_prompt_batch_threads':options.get('threads_batch'),
                    'asr_threads':context['settings'].get('asr_threads'),
                    'tts_threads':context['settings'].get('tts_threads'),
                    'tts_interop_threads':context['settings'].get('tts_interop_threads'),
                    'image_threads':context['settings'].get('image_threads'),
                    'kokoro_threads':context['settings'].get('kokoro_threads')},
                'reasoning_device': _scalars(selected or {}, ('index', 'uuid', 'name', 'total_mib')) if gpu else 'cpu',
                'launch_policy': {'parallel_slots': 1, 'offline': True, 'seed': 0,
                    'auto_fit': gpu, 'actual_gpu_layers': None, 'split_mode': 'none' if gpu else None,
                    'kv_type_k': 'preset' if ampere else 'q8_0' if long_qwen or qwen4 else 'runtime default',
                    'kv_type_v': 'preset' if ampere else 'q8_0' if long_qwen or qwen4 else 'runtime default',
                    'flash_attention': 'preset' if ampere else 'on' if long_qwen or qwen4 else 'runtime default',
                    'batch_size': 'preset' if ampere else 256, 'microbatch_size': 'preset' if ampere else 256,
                    'prefix_cache_mib_at_capture': 8192 if qwen4 else
                        ((8192 if (long_qwen or ampere) and available_ram >= 32*1024**3 else 128)
                         if type(available_ram) is int else None),
                    'vision_projector_device': ('cpu' if not gpu or ampere or qwen4 else 'selected GPU') if model in VISION_PROJECTORS else None,
                    'cpu_moe': model == 'nemotron-3-super-120b'},
                'effective_runtime_note': 'Launch policy snapshot, not proof of resident allocation; actual auto-fit layers/KV memory remain unknown. Per-decision metrics record worker reuse, timings and effective context.'}
            row['configured_role_mapping'] = {}
            for role in ('reasoning', 'speech', 'studio', 'image'):
                selector = settings.get(role + '_gpu_device') or 'auto'
                if role == 'studio' and selector == 'auto':
                    selector = settings.get('speech_gpu_device') or 'auto'
                try:
                    device = resolve_gpu(selector, role='speech' if role == 'studio' else role, devices=inventory)
                    row['configured_role_mapping'][role] = {'selector': selector,
                        'device': _scalars(device, ('index','uuid','name','total_mib')) if device else 'cpu'}
                except (ValueError, RuntimeError, OSError) as exc:
                    row['configured_role_mapping'][role] = {'selector':selector, **_unknown(exc)}
            if qwen4:
                from .alternative_runtime import runtime_files, runtime_spec, require_capabilities
                from .config import (QWEN4_MTP_DEPTH_DEFAULT, STRATA_PREFILL_DEFAULT,
                                     validate_qwen4_mtp_depth, validate_strata_prefill)
                engine = _qwen4_engine(settings, options)
                spec = runtime_spec(engine)
                require_capabilities(engine, vision=model in VISION_PROJECTORS, grammar=engine != 'strata', schema=True)
                executable = runtime_files(engine)
                row['implementation'] = 'llama.cpp' if engine == 'llama_cpp_qwen4' else engine
                row['runtime_engine'] = engine
                row['runtime_version'] = {'status':'available', 'version':spec.version, 'source':'verified local runtime registration'}
                row['runtime_attestation'] = {'version':spec.version, 'assets':[
                    {'filename':asset.filename, 'expected_bytes':asset.size, 'expected_sha256':asset.sha256}
                    for asset in spec.assets]}
                row['executable'] = _file_identity(executable, hash_small=True)
                row['cuda_build_label'] = ('CUDA12.4 from the pinned runtime archive name' if engine == 'llama_cpp_qwen4'
                                           else 'CUDA12.9 from the pinned runtime archive name' if engine == 'strata' else None)
                mtp_enabled, dflash2 = _qwen4_drafting(model, settings, options)
                depth = validate_qwen4_mtp_depth(options.get('mtp_depth', settings.get(
                    'agent_qwen4_mtp_depth', QWEN4_MTP_DEPTH_DEFAULT))) if mtp_enabled else None
                row['launch_policy'].update(ple_device='cpu', ple_mode='ram', lazy_mode='off',
                    ple_tensor_override=None, ple_placement='upstream_CPU_input_tensor', os_memory_lock=False,
                    mtp_enabled=mtp_enabled, mtp_max_draft_tokens=depth,
                    runtime_agent_enabled=False)
                if engine == 'llama_cpp_qwen4':
                    from .config import effective_llama_tuning
                    tuning = effective_llama_tuning(options.get('llama_tuning') or settings, gpu=gpu)
                    auto_fit = gpu and not tuning['agent_llama_n_cpu_moe']
                    row['launch_policy'].update(
                        batch_size=tuning['agent_llama_batch'], microbatch_size=tuning['agent_llama_ubatch'],
                        auto_fit=auto_fit, gpu_reserve_mib=options.get('gpu_reserve_mib') if auto_fit else None,
                        moe_cache_mib=tuning['agent_llama_moe_cache_mib'],
                        moe_cache_cpu_share=tuning['agent_llama_moe_cpu_share'],
                        n_cpu_moe=tuning['agent_llama_n_cpu_moe'] or None)
                    row['launch_policy'].update(_vision_projector_policy(
                        settings, options, inventory, allow_gpu=gpu and sys.platform == 'win32'))
                elif engine == 'strata':
                    from .strata_runtime import (SOURCE_COMMIT, ENGINE_VERSION, ARCHIVE_SHA256, CONVERSATION_CACHE_MIB,
                                                 derived_directory, prompt_cache_every, PROMPT_CACHE_EVERY_ENV)
                    from .strata_vision import qwen4_vision_tokens
                    vision_min, vision_max = qwen4_vision_tokens(settings, options)
                    prompt_cache = _strata_prompt_cache(settings, options)
                    prefill = validate_strata_prefill(options.get('strata_prefill', settings.get(
                        'agent_strata_prefill', STRATA_PREFILL_DEFAULT)))
                    derived = derived_directory(model)
                    row['runtime_attestation'].update(source_commit=SOURCE_COMMIT,
                        engine_version=ENGINE_VERSION, archive_sha256=ARCHIVE_SHA256)
                    if mtp_enabled:
                        from .strata_runtime import MTP_PACK, MTP_VOCAB_SHA256, draft_vocabulary
                        row['runtime_attestation']['expected_mtp_pack'] = deepcopy(MTP_PACK)
                        if draft_vocabulary():
                            row['runtime_attestation']['draft_vocab_sha256'] = MTP_VOCAB_SHA256
                    # A fresh install can capture settings before conversion. The
                    # worker still requires a verified model before it can start.
                    try:
                        row['derived_model_receipt'] = _small_json(derived / 'derived-receipt.json')
                    except (OSError, ValueError, RecursionError) as exc:
                        row['derived_model_receipt'] = _unknown(exc)
                    row['tool_adapter'] = 'pandora.strata_tools.StrataToolClient; JSON schema plus host validation'
                    row['schema_enforcement'] = 'prompted JSON with buffered host validation; no raw GBNF'
                    row['launch_policy'].update(kv_type_k='int8', kv_type_v='int8',
                        auto_fit='expert-cache auto', actual_gpu_layers=None, split_mode=None,
                        flash_attention='runtime default', batch_size=prefill, prefill_batch=prefill, microbatch_size=None,
                        ple_placement='original shard2 via --ple-gguf',
                        strata_dflash2=dflash2,
                        speculation='MTP' if mtp_enabled else 'suffix/prompt lookup',
                        spec_tokens=depth + 1 if mtp_enabled else 2,
                        spec_min_p=0.5 if mtp_enabled else None, coupled_draft=mtp_enabled,
                        prompt_cache_enabled=prompt_cache,
                        conversation_cache_mib=CONVERSATION_CACHE_MIB if prompt_cache else 0,
                        prefix_cache_mib_at_capture=CONVERSATION_CACHE_MIB if prompt_cache else 0,
                        prompt_cache_every_tokens=prompt_cache_every() if prompt_cache else 0,
                        prompt_cache_every_source=('prompt_cache_off' if not prompt_cache
                                                   else 'startup_environment' if PROMPT_CACHE_EVERY_ENV in os.environ
                                                   else 'pandora_default'),
                        vision_min_tokens=vision_min, vision_max_tokens=vision_max,
                        seed='request-scoped', **_strata_vision_policy(settings, options, inventory))
                    if dflash2:
                        _strata_parallel_runtime(row, options, selected)
            elif is_dory_model(model):
                from . import dory_runtime
                engine = options.get('runtime_engine', 'auto')
                cuda = engine == 'strata_dory'
                strata = engine in ('strata', 'strata_dory')
                executable = dory_runtime.runtime_files(engine)
                row.update(implementation=dory_runtime.NATIVE_BACKEND if cuda else
                    dory_runtime.BACKEND if strata else 'llama.cpp',
                    runtime_engine=engine if strata else 'llama_cpp_dory2',
                    executable=_file_identity(executable, hash_small=True),
                    runtime_attestation={'backend': dory_runtime.NATIVE_BACKEND} if cuda else
                                        {'source_commit': dory_runtime.COMMIT},
                    tool_adapter='Strata schema + host validation' if strata else 'budgeted grammar + host validation')
                kv = dory_runtime.kv_type(effective, native=cuda)
                row['launch_policy'].update(dory_loops=options.get('dory_loops', 4), recurrent_kv_cache_mode='per_loop',
                    kv_type_k=kv, kv_type_v=kv, batch_size=512, microbatch_size=512,
                    flash_attention='on' if kv == 'q8_0' or (strata and gpu) else 'runtime default',
                    auto_fit=gpu and not strata, mtp_enabled=False,
                    prefix_cache_mib_at_capture=(256 if options.get('prompt_cache') else 0) if strata else 128)
                if cuda:
                    row['runtime_attestation']['cuda_library'] = _file_identity(
                        dory_runtime.ROOT / 'native' / 'dory_cuda.dll', hash_small=True)
                    drafting = options.get('dory_self_draft', False) and options.get('dory_loops') != 1
                    lookup = options.get('dory_lookup_draft', False)
                    q4 = options.get('dory_q4_lanes', False)
                    plain_q4 = options.get('dory_plain_q4', False) or (is_dory_q4_model(model) and not q4)
                    adaptive = drafting and options.get('dory_adaptive_draft', False)
                    parallel = drafting and options.get('dory_parallel_draft', False)
                    row['launch_policy'].update(gpu_required=True, flash_attention='native CUDA',
                        dory_self_draft=drafting, dory_lookup_draft=lookup,
                        dory_q4_lanes=q4, dory_plain_q4=plain_q4,
                        dory_lane_count=options.get('dory_lane_count', DORY_LANES_DEFAULT) if q4 else 0,
                        dory_lookahead=options.get('dory_lookahead', DORY_LOOKAHEAD_DEFAULT) if q4 else 0,
                        weight_format=('q4_k_m' if is_dory_q4_model(model) else 'q4_0-derived' if q4 or plain_q4 else 'q8_0'),
                        dory_draft_tokens=options.get('dory_draft_tokens', DORY_DRAFT_TOKENS_DEFAULT) if drafting or lookup else 0,
                        dory_adaptive_draft=adaptive,
                        dory_draft_window_max=options.get('dory_draft_window_max', DORY_DRAFT_WINDOW_MAX_DEFAULT) if adaptive else 0,
                        dory_parallel_draft=parallel,
                        dory_parallel_window=options.get('dory_parallel_window', DORY_PARALLEL_WINDOW_DEFAULT) if parallel else 0)
            elif model == 'qwen36-35b-a3b-q4' and options.get('runtime_engine') == 'strata':
                from .strata_runtime import VERSION as STRATA_VERSION, ENGINE_VERSION, SOURCE_COMMIT
                from .strata_qwen36 import runtime_files as q36_runtime_files, VISION_MIN_TOKENS, VISION_MAX_TOKENS
                row.update(implementation='strata', runtime_engine='strata',
                    runtime_version={'status': 'available', 'version': STRATA_VERSION},
                    executable=_file_identity(q36_runtime_files(), hash_small=True),
                    runtime_attestation={'engine_version': ENGINE_VERSION, 'source_commit': SOURCE_COMMIT},
                    cuda_build_label='CUDA12.9 from the pinned Strata runtime',
                    tool_adapter='pandora.strata_tools.StrataToolClient; JSON schema plus host validation',
                    schema_enforcement='prompted JSON with buffered host validation; no raw GBNF')
                row['launch_policy'].update(kv_type_k='fp16', kv_type_v='fp16',
                    auto_fit='Strata native qwen35moe expert placement', mtp_enabled=False,
                    microbatch_size=None, flash_attention='runtime default', actual_gpu_layers=None,
                    prefix_cache_mib_at_capture=None,
                    vision_min_tokens=VISION_MIN_TOKENS, vision_max_tokens=VISION_MAX_TOKENS,
                    runtime_agent_enabled=False, seed='request-scoped', **_strata_vision_policy(settings, options, inventory),
                    prompt_cache_enabled=_strata_prompt_cache(settings, options))
            elif ampere:
                marker = _small_json(RUNTIME_DIR/'verified.json')
                relative = Path(marker.get('server', ''))
                executable = (RUNTIME_DIR/relative).resolve()
                if not executable.is_relative_to(RUNTIME_DIR.resolve()):
                    raise ValueError('Runtime executable must stay inside its pinned directory.')
                row['runtime_version'] = VERSION
                row['cuda_build_label'] = 'CUDA12 from the pinned runtime archive name'
                row['runtime_attestation'] = _scalars(marker, ('version','archive_sha256','archive_bytes','server_bytes','server_sha256'))
                row['runtime_attestation']['matches_pinned_archive'] = marker.get('archive_sha256') == ARCHIVE_SHA256
                row['executable'] = _file_identity(executable, hash_small=True)
                row['launch_policy'].update(preset=['12dense','headless'], image_min_tokens=1024,
                                            checkpoint_min_step=1024, ram_checkpoints=8,
                                            cuda_stack_limit_bytes=CUDA_STACK_LIMIT_BYTES,
                                            cuda_stack_policy='Restore documented driver default; overrides zero-stack optimization')
            else:
                row['runtime_version'] = _server_version(SERVER)
                row['cuda_build_label'] = None
                row['executable'] = _file_identity(SERVER, hash_small=True)
            results[model] = row
        except Exception as exc:
            results[model] = _unknown(exc)
    return results


def _harness(_context):
    from .visual_decision import SYSTEM_PROMPT, VisualDecisionLimits, visual_system_prompt
    from .workspace_registry import WORKSPACE_REGISTRY
    from .self_knowledge import ARCHITECTURE_VERSION
    from dataclasses import asdict
    files = {}
    for filename in SOURCE_FILES:
        try:
            files[filename] = _file_identity(Path(__file__).with_name(filename), hash_small=True)
        except OSError as exc:
            files[filename] = _unknown(exc)
    return {'source_files_at_capture': files,
            'loaded_visual_system_prompt_sha256': hashlib.sha256(SYSTEM_PROMPT.encode('utf8')).hexdigest(),
            'loaded_visual_evidence_prompt_sha256': hashlib.sha256(visual_system_prompt(evidence_enabled=True).encode('utf8')).hexdigest(),
            'visual_evidence_protocol': 'public-evidence-linked-text-v3',
            'workspace_registry_sha256': _digest(WORKSPACE_REGISTRY),
            'self_knowledge_architecture': ARCHITECTURE_VERSION,
            'visual_decision_defaults': asdict(VisualDecisionLimits()),
            'prompt_scope': 'Visual decisions use their isolated public protocol; private persona/startup prompts are not submitted.'}


def capture_benchmark_manifest(profiles, settings=None, *, collectors=None):
    """Return an immutable JSON snapshot; injecting collectors avoids any probes.

    Each collector receives a detached context and returns finite JSON. Unknown
    data is explicit. No call here changes settings, agendas or an active trial.
    """
    from .cache import QWEN4_MODEL_IDS
    raw_settings = settings if isinstance(settings, dict) else {}
    safe_profiles = {}
    for identifier, profile in (profiles.items() if isinstance(profiles, dict) else ()):
        if not isinstance(identifier, str) or not isinstance(profile, dict):
            continue
        row = _scalars(profile, PROFILE_KEYS)
        # Retain only the selected model's vision device, never the whole per-model mapping.
        placements = profile.get('agent_strata_vision_devices') or raw_settings.get('agent_strata_vision_devices')
        if isinstance(placements, dict) and isinstance(placements.get(identifier), str):
            row['agent_strata_vision_gpu_device'] = placements[identifier]
        row['cached_runtime_options'] = _runtime_snapshot(profile.get('cached_runtime_options'))
        if identifier in QWEN4_MODEL_IDS and _qwen4_engine(
                raw_settings | row, row['cached_runtime_options']) == 'llama_cpp_qwen4':
            row.update(llama_tuning_fields(raw_settings) | llama_tuning_fields(profile))
        safe_profiles[identifier] = row
    hashes = {}
    for key in PROMPT_KEYS + PARAMETER_KEYS:
        if key in raw_settings:
            try:
                hashes[key] = _digest(raw_settings[key])
            except (TypeError, ValueError, RecursionError):
                hashes[key] = None
    try:
        complete_settings_hash = _digest(raw_settings)
    except (TypeError, ValueError, RecursionError):
        complete_settings_hash = None
    context = {'settings': _scalars(raw_settings, SETTINGS_KEYS), 'profiles': safe_profiles}
    selected = collectors if collectors is not None else {
        'hardware': _hardware, 'software': _software, 'models': _models, 'runtime': _runtime, 'harness': _harness}
    result = {'version': 1, 'captured_at_utc': datetime.now(timezone.utc).isoformat(),
              **deepcopy(context), 'private_prompt_and_parameter_hashes': hashes,
              'complete_settings_sha256': complete_settings_hash,
              'complete_settings_hash_note': 'Canonical full configuration fingerprint only; unknown/new fields affect this hash but their values are not exported.',
              'selected_host_environment_knobs': {key:os.environ.get(key) for key in ENVIRONMENT_KEYS},
              'environment_note': 'Only listed threading/offline/CUDA controls. Cached worker launch removes LLAMA_ARG_* and sets explicit CUDA device/offline controls; no raw environment dump.',
              'capture_policy': {'local_only': True, 'models_loaded': False, 'weights_rehashed': False,
                                 'secrets_raw_prompts_and_user_content_excluded': True},
              'comparison_note': 'Compare model, hardware, driver, runtime, harness/prompt hashes, settings and trial protocol. Different conditions require separate groups; a score change alone does not establish self-improvement.'}
    for name in ('hardware', 'software', 'models', 'runtime', 'harness'):
        collect = selected.get(name)
        try:
            section = collect(deepcopy(context)) if callable(collect) else _unknown()
            section = json.loads(json.dumps(section, allow_nan=False))
        except Exception as exc:
            section = _unknown(exc)
        result[name] = section
        context[name] = deepcopy(section)
    result['snapshot_sha256'] = _digest(result)
    return result
