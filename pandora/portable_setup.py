"""Read-only first-run planning. No downloads, provisioning or settings writes.

The returned settings are proposals for a *new* installation. Existing owners
must explicitly choose any changes; inspecting this plan never changes runtime.
"""
from __future__ import annotations

from copy import deepcopy
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess

from .cache import SPECS

GIB = 1024 ** 3
DEFAULT_VM_DISK_GIB = 32
DEFAULT_WORKSPACE_QUOTA_BYTES = 400_000_000_000
CORE_MODELS = (
    'qwen35-9b-q4', 'qwen35-9b-projector-f16',
    'qwen4-35b-a3b-q4', 'qwen4-projector-f16',
    'dreamshaper-8', 'hunyuan3d-2mv',
)



def _nvidia_driver():
    binary = shutil.which('nvidia-smi')
    if not binary:
        candidate = Path(os.environ.get('SystemRoot', 'C:/Windows')) / 'System32/nvidia-smi.exe'
        binary = str(candidate) if candidate.is_file() else None
    if not binary:
        return ''
    try:
        result = subprocess.run([binary, '--query-gpu=driver_version', '--format=csv,noheader'],
            capture_output=True, text=True, timeout=5,
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        return result.stdout.strip().splitlines()[0] if result.returncode == 0 and result.stdout.strip() else ''
    except (OSError, subprocess.SubprocessError):
        return ''


def strata_supported(hardware, gpu):
    try:
        driver = tuple(int(value) for value in hardware.get('nvidia_driver', '').split('.')[:2])
        sm = int(round(float((gpu or {}).get('compute_capability', '0')) * 10))
        return len(driver) == 2 and driver >= (576, 2) and sm in {60, 61, 70, 75, 80, 86, 89, 120}
    except (ValueError, TypeError):
        return False


def detect_hardware(project_root=None):
    """Small inventory only; no model imports, disk scans, or VM startup."""
    from .gpu_devices import gpu_inventory
    from .system_resources import system_resources
    native = system_resources()
    root = Path(project_root or Path(__file__).resolve().parents[1]).resolve()
    while not root.exists() and root != root.parent:
        root = root.parent
    try:
        disk_free = shutil.disk_usage(root).free
    except OSError:
        disk_free = None
    return {
        'nvidia_driver': _nvidia_driver(),
        'platform': platform.system(),
        'machine': platform.machine(),
        'cpu_logical_threads': os.cpu_count() or 1,
        'cpu_physical_cores': native.get('physical_cores'),
        'ram_bytes': native.get('total_bytes'),
        'disk_free_bytes': disk_free,
        'gpus': gpu_inventory(),
    }


def model_download_entry(model_id):
    """Pinned *model* bytes. Do not mislabel them as full installed disk use."""
    spec = SPECS[model_id]
    size = sum(row[1] for row in spec.files) if spec.files else spec.file_bytes
    # A file manifest may list only the weights while required also contains
    # configs/tokenizers. Count complete only when every required file has a
    # known size, never because the manifest merely happens to be nonempty.
    covered = {row[0] for row in spec.files if row[1] > 0}
    if not spec.files and spec.file_bytes and spec.required:
        covered.add(spec.required[0])
    complete = bool(size) and set(spec.required).issubset(covered) and not any(
        any(char in filename for char in '*?[') for filename in spec.required)
    return {
        'id': spec.id, 'name': spec.name, 'repo': spec.repo,
        'revision': spec.revision, 'bytes': size or None,
        'bytes_complete': complete,
        'byte_scope': 'listed model files' if complete else 'weights only; supporting files extra',
    }


def model_download_approval(rows):
    """Bind a user's size review to the exact missing package identities."""
    return {row['id']: {'bytes': row['bytes'], 'revision': row['revision']}
            for row in rows if row['bytes_complete']}


def _positive_integer(value, default):
    return value if type(value) is int and value > 0 else default


def build_setup_plan(hardware, *, include_mesh=True, vm_disk_gib=DEFAULT_VM_DISK_GIB,
                     workspace_quota_bytes=DEFAULT_WORKSPACE_QUOTA_BYTES):
    """Recommend a conservative profile; user approval must precede acquisition.

    The 32 GiB private artifact volume, the host WSL VHD capacity, and Pandora's
    400 GB accounting quota are separate. This records a future provisioning
    preference; it does not resize any existing filesystem.
    """
    if type(vm_disk_gib) is not int or vm_disk_gib < 1:
        raise ValueError('VM artifact disk size must be a positive whole number of GiB.')
    if type(workspace_quota_bytes) is not int or workspace_quota_bytes < vm_disk_gib * GIB:
        raise ValueError('Workspace quota must be at least the VM artifact disk size.')
    gpus = sorted((dict(gpu) for gpu in hardware.get('gpus', [])
                   if _positive_integer(gpu.get('total_mib'), 0)),
                  key=lambda gpu: gpu['total_mib'], reverse=True)
    primary = gpus[0] if gpus else None
    secondary = gpus[1] if len(gpus) > 1 and gpus[1]['total_mib'] >= 4096 else None
    ram = _positive_integer(hardware.get('ram_bytes'), 0)
    mac = hardware.get('platform') == 'Darwin'
    apple_silicon = mac and hardware.get('machine', '').lower() in {'arm64', 'aarch64'}
    large = bool(primary and primary['total_mib'] >= 12288 and ram >= 64 * GIB)
    reasoner = 'qwen4-35b-a3b-q4' if large else 'qwen35-9b-q4'
    projector = 'qwen4-projector-f16' if large else 'qwen35-9b-projector-f16'
    selected = {reasoner, projector, 'dreamshaper-8'}
    if mac:
        # macOS starts with the small, native GGUF path. Do not propose CUDA
        # image/mesh packages as installed Mac capabilities.
        reasoner, projector = 'qwen35-9b-q4', 'qwen35-9b-projector-f16'
        selected = {reasoner, projector}
    mesh_supported = bool(primary and primary['total_mib'] >= 12288 and ram >= 16 * GIB)
    if include_mesh and mesh_supported:
        selected.add('hunyuan3d-2mv')
    models = []
    for model_id in CORE_MODELS:
        row = model_download_entry(model_id)
        row.update(selected=model_id in selected, recommended=model_id in selected,
                   optional=model_id == 'hunyuan3d-2mv')
        models.append(row)
    logical = _positive_integer(hardware.get('cpu_logical_threads'), 1)
    physical = _positive_integer(hardware.get('cpu_physical_cores'), max(1, logical // 2))
    threads = min(12, physical, logical)
    # Small machines must not inherit the owner's fixed 16 GiB graph buffer.
    memory_mib = min(8192, max(512, ram // (16 * 1024 ** 2))) if ram else 512
    reasoning_gpu = primary.get('uuid', 'auto') if primary else 'cpu'
    image_gpu = (secondary or primary or {}).get('uuid', 'auto' if primary else 'cpu')
    vision_gpu = secondary.get('uuid', 'auto') if secondary else 'cpu'
    settings = {
        'agent_provider': 'llama_cached', 'agent_model': reasoner,
        'agent_context': 65536, 'enable_thinking': True,
        'agent_reasoning_budget': 65536,
        'agent_temperature': 1.0, 'agent_top_p': 0.95,
        'agent_top_k': 20, 'agent_min_p': 0.0,
        'agent_qwen4_engine': 'strata' if strata_supported(hardware, primary) else 'llama_cpp_qwen4', 'agent_qwen4_mtp': False,
        'agent_model_engines': {}, 'agent_cpu': not bool(primary),
        'agent_native_threads': threads, 'agent_native_batch_threads': threads,
        'reasoning_gpu_device': reasoning_gpu,
        'agent_strata_vision_gpu_device': vision_gpu,
        'image_gpu_device': image_gpu, 'image_model': 'dreamshaper-8',
        'image_steps': 20, 'image_guidance': 6.5, 'image_threads': threads,
        'image_compute_mode': 'auto' if primary else 'cpu',
        'memory_buffer_pool_mib': memory_mib,
        'speech_models_enabled': False, 'live_speak': False,
        'speech_gpu_device': 'cpu', 'studio_gpu_device': 'cpu',
        'asr_device': 'cpu', 'device': 'cpu', 'kokoro_device': 'cpu',
        'share_reasoning_voice_gpu': False, 'owner_email_enabled': False,
        'agent_steering_l14': 0.0, 'agent_steering_l13': 0.0,
        'coding_specialist_enabled': False, 'reflection_enabled': False,
    }
    if mac:
        context = 65536 if ram >= 64 * GIB else 32768 if ram >= 32 * GIB else 8192
        settings.update(agent_cpu=not apple_silicon,
                        reasoning_gpu_device='auto' if apple_silicon else 'cpu',
                        agent_qwen4_engine='llama_cpp_qwen4',
                        agent_context=context, agent_reasoning_budget=min(context // 2, 16384),
                        image_gpu_device='cpu', image_compute_mode='cpu')
    warnings = [
        'Recommendations are estimates, not a guarantee of speed or 64k context fit. Runtime memory checks still apply.',
        'Model byte totals exclude runtimes, Python libraries, Blender/CAD/slicer, temporary downloads, and derived Strata caches.',
        'Changing the VM disk preference does not resize the existing VM.',
    ]
    if large and not strata_supported(hardware, primary):
        warnings.append('Strata needs a supported NVIDIA architecture and driver 576.02 or newer; native llama.cpp is selected. Check driver compatibility before enabling GPU inference.')
    if not primary and not mac:
        warnings.append('No NVIDIA GPU detected. The 9B model uses CPU/RAM and may be slow; GPU mesh generation is not selected.')
    if not ram or ram < 16 * GIB:
        warnings.append('RAM is unknown or below 16 GiB; check capacity before approving the 9B model and 64k context.')
    if primary and not secondary:
        warnings.append('One suitable GPU: reasoning and image generation must share/offload; Strata vision defaults to CPU.')
    if include_mesh and not mesh_supported:
        warnings.append('Mesh generation remains an optional download; this conservative profile expects 12 GiB VRAM and 16 GiB RAM.')
    if mac:
        warnings.extend([
            'Native llama.cpp uses Metal on Apple Silicon; Intel starts with CPU inference. Install a model-compatible llama-server before activation.',
            'Strata, RustingStrata, AI3 and CUDA-only image/mesh runtimes are not supported by this Mac setup. Ollama is an optional local alternative.',
            'Mac workspace provisioning uses Lima: the requested artifact capacity plus 16 GiB of sparse OS space. No host home-directory mounts are created.',
        ])
        if ram < 16 * GIB:
            warnings.append('Below 16 GiB RAM: the suggested 9B may not fit comfortably. Use a smaller compatible local model; do not approve downloads solely from this recommendation.')
    total = sum(row['bytes'] or 0 for row in models if row['selected'])
    free = hardware.get('disk_free_bytes')
    if type(free) is int and free < total + vm_disk_gib * GIB:
        warnings.append('Available disk space is below the selected weights plus VM artifact disk, before software and working headroom.')
    return {
        'version': 1, 'hardware': deepcopy(hardware),
        'recommended_reasoner': reasoner, 'models': models,
        'selected_model_bytes': total,
        'selected_bytes_complete': all(row['bytes_complete'] for row in models if row['selected']),
        'download_approval_required': True, 'speech_optional': True,
        'storage': {'vm_disk_gib': vm_disk_gib, 'vm_disk_bytes': vm_disk_gib * GIB,
                    'vm_disk_kind': 'private artifact ext4 volume',
                    'backend': 'lima' if mac else 'wsl2',
                    'workspace_quota_bytes': workspace_quota_bytes,
                    'host_wsl_vhd_capacity_bytes': None},
        'settings': settings, 'warnings': warnings,
    }


def build_fresh_settings(plan):
    """Return a detached proposal; callers decide whether/how to save it."""
    settings = deepcopy(plan['settings'])
    # Keep the reusable persona, but a recipient must not inherit the owner's
    # identity, donation address, contact integration, or ongoing activities.
    from .creator_mission import DEFAULT_CREATOR_MISSION
    mission = deepcopy(DEFAULT_CREATOR_MISSION)
    settings.update(user_title='User', creator_mission=mission,
                    operator_activity_hold='', owner_email_enabled=False)
    return settings


def _small_mapping(path):
    """Read configuration only, without ever executing a configured command."""
    try:
        if path.stat().st_size > 1024 * 1024:
            return None
        value = json.loads(path.read_text(encoding='utf-8'))
        return value if isinstance(value, dict) else None
    except (OSError, ValueError):
        return None


def installation_readiness(plan, *, project_root=None, cache=None):
    """Local inventory for Setup UI, not a launch/health or integrity test.

    Checks all displayed models through the cache's offline resolver, so an
    unselected but already cached option is still shown correctly. Byte totals
    apply only to selected missing models. Runtime
    executables/receipts are checked for presence only; normal launch performs
    integrity checks. Never starts WSL, a model, or a download. ``cache`` may be
    injected by the caller so the UI uses its normal cache registry.
    """
    from .cache import CacheMissing, ModelCache
    from .model_runtimes import runtime_engine_for

    root = Path(project_root or Path(__file__).resolve().parents[1]).resolve()
    data = root / 'user_data'
    cache = cache if cache is not None else ModelCache(data / 'models')
    selected = [row for row in plan['models'] if row.get('selected')]
    models = []
    for row in plan['models']:
        try:
            cache.resolve(row['id'])
            cached = True
        except (CacheMissing, OSError, ValueError, KeyError, TypeError, AttributeError):
            cached = False
        models.append({'id': row['id'], 'name': row['name'], 'cached': cached,
                       'status': 'cached' if cached else 'missing or incomplete'})

    components = []

    def files_status(component_id, name, paths, *, external=False):
        present = all(path.is_file() for path in paths)
        components.append({'id': component_id, 'name': name,
            'status': ('external' if external else 'present') if present else 'missing',
            'detail': ('Installed outside Pandora; not included in a handoff.' if external and present
                       else 'Files present; verified again by the runtime before use.' if present
                       else 'Required local files are not installed.')})

    mac = plan['hardware'].get('platform') == 'Darwin'
    files_status('python', 'Pandora Python environment', [root / ('.venv/bin/python' if mac else '.venv/Scripts/python.exe')])
    settings = plan['settings']
    try:
        engine = runtime_engine_for(settings)
    except ValueError:
        engine = 'unsupported'
    if mac:
        candidates = [os.environ.get('PANDORA_LLAMA_SERVER', ''),
                      str(data / 'runtime/llama.cpp/llama-server'), shutil.which('llama-server'),
                      '/opt/homebrew/bin/llama-server', '/usr/local/bin/llama-server']
        server = next((Path(p) for p in candidates if p and Path(p).is_file()),
                      data / 'runtime/llama.cpp/llama-server')
        files_status('reasoning', 'Native llama.cpp (Metal/CPU)', [server],
                     external=not server.is_relative_to(data))
        lima = shutil.which('limactl') or next((p for p in (
            '/opt/homebrew/bin/limactl', '/usr/local/bin/limactl') if Path(p).is_file()), '')
        components.append({'id': 'lima', 'name': 'Lima VM launcher',
                           'status': 'present' if lima else 'missing',
                           'detail': 'Run Pandora.command workspace to provision the isolated tool environment.'})
        config = _small_mapping(data / 'local_vm/config.json')
        local = bool(config and config.get('backend') == 'lima' and config.get('location') == 'this_pc')
        components.append({'id': 'vm', 'name': 'Local Lima workspace',
                           'status': 'configured' if local else 'not configured',
                           'detail': 'Configuration only; no VM was started by this check.'})
        components.append({'id': 'optional', 'name': 'Optional image/mesh/speech runtimes',
                           'status': 'not installed by Mac setup',
                           'detail': 'The Windows CUDA/Strata runtime packages are not Mac binaries. See the macOS guide for supported capabilities.'})
        missing = {row['id'] for row in models if not row['cached']}
        return {'models': models, 'components': components,
                'missing_model_bytes': sum(row.get('bytes') or 0 for row in selected if row['id'] in missing),
                'missing_bytes_complete': all(row.get('bytes_complete', False) for row in selected if row['id'] in missing),
                'runtime_verified': False, 'vm_probed': False}
    if engine == 'strata':
        from .strata_runtime import VERSION
        folder = data / 'runtime/alternative/strata' / VERSION
        files_status('reasoning', 'Strata runtime',
                     [folder / 'strata.exe', folder / 'strata-vision.exe', folder / 'verified-program.json'])
        files_status('reasoning_derived', 'Prepared Qwen4 Strata cache',
                     [data / 'models/strata-qwen4-derived/derived-receipt.json',
                      data / 'models/strata-qwen4-derived/trunk40.gguf'])
    elif engine == 'auto' and settings.get('agent_model') == 'qwen35-9b-q4':
        # Match cached_llama.legacy_runtime_executable's local-first policy.
        local_server = data / 'runtime/llama.cpp/llama-server.exe'
        external = not local_server.is_file()
        from .optional_integrations import external_cache_path
        server = external_cache_path('tools/llama.cpp/llama-server.exe', local_server, root=root) if external else local_server
        external = external and server != local_server
        files_status('reasoning', 'llama.cpp runtime',
                     [server], external=external)
    elif engine in {'llama_cpp_qwen4', 'rustingstrata'}:
        from .alternative_runtime import RUNTIMES
        spec = RUNTIMES[engine]
        folder = data / 'runtime/alternative' / spec.id / spec.version
        files_status('reasoning', 'Reasoning runtime', [folder / spec.executable, folder / 'verified.json'])
    else:
        components.append({'id': 'reasoning', 'name': 'Reasoning runtime', 'status': 'unknown',
                           'detail': 'This setup inventory does not cover the selected runtime.'})
    files_status('image_cpu', 'Image runtime (base)', [data / 'runtime/image-cpu/sd-server.exe'])
    if settings.get('image_compute_mode') != 'cpu':
        files_status('image_gpu', 'Image runtime (GPU)',
                     [data / 'runtime/image-vulkan/bin/sd-server.exe', data / 'runtime/image-vulkan/profile.json'])
    if any(row['id'] == 'hunyuan3d-2mv' for row in selected):
        files_status('mesh', 'Mesh Python environment', [root / '.venv-hunyuan3d/Scripts/python.exe'])

    wsl = Path(os.environ.get('SystemRoot', 'C:/Windows')) / 'System32/wsl.exe'
    wsl_present = wsl.is_file() or bool(shutil.which('wsl.exe'))
    components.append({'id': 'wsl', 'name': 'WSL launcher',
                       'status': 'present' if wsl_present else 'missing',
                       'detail': 'Launcher only; distribution and Windows features were not started or checked.'})
    config = _small_mapping(data / 'local_vm/config.json')
    local = bool(config and config.get('backend') == 'wsl2'
                 and config.get('location') == 'this_pc' and config.get('distro'))
    components.append({'id': 'vm', 'name': 'Local VM configuration',
        'status': 'configured' if local else 'not configured',
        'detail': 'Local configuration found; live VM status has not been probed.' if local
                  else 'A local sandbox needs provisioning; no remote/Mac fallback is used.'})
    components.append({'id': 'vm_tools', 'name': 'Blender, CAD and slicer inside VM',
        'status': 'not probed', 'detail': 'Tool installation is checked inside the sandbox when used; no VM was started here.'})
    missing = {row['id'] for row in models if not row['cached']}
    return {
        'models': models, 'components': components,
        'missing_model_bytes': sum(row.get('bytes') or 0 for row in selected if row['id'] in missing),
        'missing_bytes_complete': all(row.get('bytes_complete', False) for row in selected if row['id'] in missing),
        'runtime_verified': False, 'vm_probed': False,
    }
