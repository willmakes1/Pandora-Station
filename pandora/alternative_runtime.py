"""Optional pinned engines; local resolution and launch preparation never download.

The owner of a process retains cancellation, serialization and tool execution.
These helpers do not spawn a process or turn the runtime's agent features on.
Capabilities describe upstream documentation, not a completed local model test.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
import os
import sys
from pathlib import Path

from .cache import CacheMissing
from .config import (DATA, SHARED_DATA, STRATA_VISION_TOKEN_DEFAULT, STRATA_PREFILL_DEFAULT,
                     QWEN4_MTP_DEPTH_DEFAULT, validate_qwen4_mtp_depth, effective_llama_tuning)


ROOT = SHARED_DATA / 'runtime' / 'alternative'
DEFAULT_QWEN4_ENGINE = 'llama_cpp_qwen4' if sys.platform == 'darwin' else 'strata'


class RuntimeUnsupported(ValueError):
    pass


@dataclass(frozen=True)
class RuntimeAsset:
    filename: str
    size: int
    sha256: str
    url: str


@dataclass(frozen=True)
class RuntimeSpec:
    id: str
    version: str
    executable: str
    assets: tuple[RuntimeAsset, ...]
    qwen4: bool
    qwen4_vision: bool
    gbnf: bool
    json_schema: str
    llama_completion: bool
    notes: tuple[str, ...]
    source: str


_LLAMA_URL = 'https://github.com/ggml-org/llama.cpp/releases/download/b12977/'
_STRATA_URL = 'https://github.com/RustingStudio/RustingStrata/releases/download/v1.5.0/'
RUNTIMES = {
    'llama_cpp_qwen4': RuntimeSpec('llama_cpp_qwen4', 'b12977', 'llama-server.exe', (
        RuntimeAsset('llama-b12977-bin-win-cuda-12.4-x64.zip', 375547503,
            '0a95aeee1a1289fb88b982f40885d9a404a5d924d127c8f8b75e6242a24a9591',
            _LLAMA_URL + 'llama-b12977-bin-win-cuda-12.4-x64.zip'),
        RuntimeAsset('cudart-llama-bin-win-cuda-12.4-x64.zip', 391443627,
            '8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6',
            _LLAMA_URL + 'cudart-llama-bin-win-cuda-12.4-x64.zip'),
    ), True, True, True, 'grammar_subset', True, (
        'Pinned Windows CUDA 12.4 build includes upstream Qwen4 tokenizer and chat support.',
        'Host schema validation remains required; no JSON Schema engine implements every keyword.',
        'GPU/RAM placement and Qwen4 performance require separate local validation.',
    ), 'https://github.com/ggml-org/llama.cpp/releases/tag/b12977'),
    'rustingstrata': RuntimeSpec('rustingstrata', 'v1.5.0', 'rustingstrata-windows-x86_64.exe', (
        RuntimeAsset('rustingstrata-windows-x86_64.exe', 27515392,
            'f6c8d40f36d94d4404641dbdf710f6837f5a640d6c9954f5162613c9c8f04bf9',
            _STRATA_URL + 'rustingstrata-windows-x86_64.exe'),
    ), True, False, True, 'limited_grammar_subset', False, (
        'Version 1.5.0 documents Qwen4 text support; Qwen4 vision is not yet attested here.',
        'Schema lengths/counts, pattern, format and numeric bounds are not enforced.',
        'Grammar also constrains reasoning and disables GPU speculative drafts.',
        'The llama.cpp /completion and /apply-template routes are not established.',
    ), 'https://github.com/RustingStudio/RustingStrata/releases/tag/v1.5.0'),
    'strata': RuntimeSpec('strata', 'v0.2.26', 'strata.exe', (), True, True, False,
        'prompt_and_host_validation', False, (
            'Verified local Qwen4 CUDA engine 0.1.74, pinned headless Python server and CPU vision.',
            'Schema-guided output requires host validation; raw GBNF is unsupported.',
            'Uses the separately verified local derived model pack; never downloads or converts at launch.',
        ), 'https://github.com/Niko1221/Strata/releases/tag/v0.2.26'),
}


def runtime_spec(engine):
    try:
        return RUNTIMES[engine]
    except (KeyError, TypeError) as exc:
        raise RuntimeUnsupported('Unknown optional runtime.') from exc


def runtime_directory(engine, root=None):
    spec = runtime_spec(engine)
    return Path(root or ROOT) / spec.id / spec.version


def _sha(path):
    with Path(path).open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def _file_identity(path):
    info = path.stat()
    return info.st_size, info.st_mtime_ns, info.st_ctime_ns, info.st_ino


@lru_cache(maxsize=4096)
def _installed_sha(path, identity):
    digest = _sha(path)
    if _file_identity(Path(path)) != identity:
        raise ValueError('Runtime file changed during verification.')
    return digest


def runtime_files(engine, *, root=None):
    """Resolve only the verified isolated install. No PATH/hub/automatic fallback."""
    if sys.platform == 'darwin':
        if engine != 'llama_cpp_qwen4':
            raise RuntimeUnsupported('This runtime package is Windows-only; use native llama.cpp on macOS.')
        from .platform_runtime import native_llama_server
        executable = native_llama_server(SHARED_DATA)
        if not executable.is_file() or not os.access(executable, os.X_OK):
            raise CacheMissing('Install native llama.cpp (brew install llama.cpp), or set PANDORA_LLAMA_SERVER.')
        return executable
    if engine == 'strata':
        from .strata_runtime import runtime_files as strata_runtime_files
        return strata_runtime_files(root=root)
    spec = runtime_spec(engine)
    if not spec.assets:
        raise RuntimeUnsupported('; '.join(spec.notes))
    folder = runtime_directory(engine, root).resolve()
    try:
        marker = folder / 'verified.json'
        if marker.stat().st_size > 1024 * 1024:
            raise ValueError('Oversized runtime marker.')
        data = json.loads(marker.read_text(encoding='utf-8'))
        expected = {a.filename: {'size': a.size, 'sha256': a.sha256} for a in spec.assets}
        if not isinstance(data, dict) or data.get('engine') != engine or data.get('version') != spec.version or data.get('assets') != expected:
            raise ValueError('Pinned runtime identity differs.')
        files = data['files']
        if not isinstance(files, dict) or not files or len(files) > 2048:
            raise ValueError('Invalid installed-file inventory.')
        for relative, details in files.items():
            candidate = (folder / relative).resolve()
            if not candidate.is_relative_to(folder) or not candidate.is_file():
                raise ValueError('Missing or escaped runtime file.')
            identity = _file_identity(candidate)
            if identity[0] != details['size']:
                raise ValueError('Installed runtime file size changed.')
            if _installed_sha(str(candidate), identity) != details['sha256']:
                raise ValueError('Installed runtime file differs from verified bytes.')
        relative = data['executable']
        executable = (folder / relative).resolve()
        if executable.name != spec.executable or relative not in files:
            raise ValueError('Installed executable differs from verified bytes.')
        return executable
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise CacheMissing(f'{engine} {spec.version} is not verified locally. '
            'Run scripts/acquire_alternative_runtime.py explicitly; no download was attempted.') from exc


def require_capabilities(engine, *, model_family='qwen4', vision=False,
                         grammar=False, schema=False, llama_completion=False):
    spec = runtime_spec(engine)
    if (not spec.assets and engine != 'strata') or model_family == 'qwen4' and not spec.qwen4:
        raise RuntimeUnsupported(f'{engine} has no verified launch support for {model_family}.')
    if vision and (model_family != 'qwen4' or not spec.qwen4_vision):
        raise RuntimeUnsupported(f'{engine}: {model_family} vision compatibility has not been established.')
    if grammar and not spec.gbnf or schema and spec.json_schema == 'unverified':
        raise RuntimeUnsupported(f'{engine} cannot supply the requested constrained output.')
    if llama_completion and not spec.llama_completion:
        raise RuntimeUnsupported(f'{engine} has no established llama.cpp /completion or /apply-template compatibility.')
    return spec


def adapt_chat_request(engine, payload, *, model_family='qwen4'):
    """Retain constraints; normalize only a documented alternate wire envelope."""
    if not isinstance(payload, dict):
        raise ValueError('Chat payload must be an object.')
    request = deepcopy(payload)
    images = any(isinstance(part, dict) and part.get('type') == 'image_url'
        for message in request.get('messages', []) if isinstance(message, dict)
        for part in (message.get('content') if isinstance(message.get('content'), list) else []))
    grammar, response = request.get('grammar'), request.get('response_format')
    if response is not None and (not isinstance(response, dict) or response.get('type') not in
                                 ('text', 'json_object', 'json_schema')):
        raise RuntimeUnsupported('Unknown structured-output envelope.')
    schema_constraint = response is not None and response['type'] != 'text'
    require_capabilities(engine, model_family=model_family, vision=images,
                         grammar=grammar is not None, schema=schema_constraint)
    if grammar is not None and response is not None:
        raise RuntimeUnsupported('Use grammar or response_format, never both.')
    if engine == 'rustingstrata':
        if grammar is not None or schema_constraint:
            template = request.setdefault('chat_template_kwargs', {})
            if template.get('enable_thinking') is True:
                raise RuntimeUnsupported('RustingStrata constrains thinking text too; reasoning with this constraint is not compatible.')
            template['enable_thinking'] = False
        if response and response.get('type') == 'json_schema' and 'schema' in response:
            request['response_format'] = {'type': 'json_schema', 'json_schema': {'schema': response['schema']}}
    return request


@dataclass(frozen=True)
class RuntimeLaunch:
    command: tuple[str, ...]
    env: dict[str, str]
    cwd: Path
    endpoint: str
    health_path: str


def _local_file(value, name):
    path = Path(value)
    if not path.is_absolute() or str(path).startswith(('\\\\', '//')) or not path.is_file():
        raise ValueError(f'{name} must be an existing absolute local file.')
    return path.resolve()


def build_launch(engine, executable, model_path, *, port, context, gpu=True, threads=8,
                 threads_batch=12, projector=None, ple=None, alias='pandora-local',
                 keyfile=None, secret=None, gpu_reserve_mib=1024, cpu_moe=False,
                 n_cpu_moe=None, empty_mcp_config=None, model_family='qwen4', env=None,
                 mtp=None, mtp_enabled=False, mtp_depth=QWEN4_MTP_DEPTH_DEFAULT,
                 strata_prefill=STRATA_PREFILL_DEFAULT, ple_mode='ram', run_directory=None,
                 vision_gpu_device='cpu', prompt_cache=True,
                 vision_min_tokens=STRATA_VISION_TOKEN_DEFAULT, vision_max_tokens=STRATA_VISION_TOKEN_DEFAULT,
                 helper_gpu_device='cpu', helper_cache_mib=3072, llama_tuning=None, strata_dflash2=False,
                 strata_shared_lanes=False, strata_lane_budget=16, strata_lane_version=1, strata_coordinated=False,
                 native_vision_enabled=True):
    """Prepare an owned loopback process; caller applies GPU selection and spawns."""
    from .config import validate_strata_coordinated
    if type(native_vision_enabled) is not bool:
        raise ValueError('Native vision enablement must be boolean.')
    if not native_vision_enabled:
        projector = None
    validate_strata_coordinated(strata_coordinated)
    if type(strata_shared_lanes) is not bool or (strata_shared_lanes and not strata_dflash2):
        raise RuntimeUnsupported('Shared Lanes requires DFlash2.')
    if type(strata_dflash2) is not bool or (strata_dflash2 and engine != 'strata'):
        raise RuntimeUnsupported('The Qwen4 parallel engine requires Strata.')
    if engine == 'strata':
        from .strata_runtime import build_launch as build_strata_launch
        if model_family != 'qwen4' or cpu_moe or n_cpu_moe is not None or ple is not None or ple_mode != 'ram':
            raise RuntimeUnsupported('Strata uses its verified Qwen4 pack and RAM PLE policy.')
        if run_directory is None:
            raise ValueError('Strata requires an owned runtime directory.')
        return build_strata_launch(executable, model_path, port=port, context=context, gpu=gpu,
            threads=threads, threads_batch=threads_batch, projector=projector, alias=alias,
            secret=secret, gpu_reserve_mib=gpu_reserve_mib, env=env, mtp=mtp,
            mtp_enabled=mtp_enabled, mtp_depth=mtp_depth, strata_prefill=strata_prefill, strata_dflash2=strata_dflash2,
            strata_coordinated=strata_coordinated,
            strata_shared_lanes=strata_shared_lanes, strata_lane_budget=strata_lane_budget, strata_lane_version=strata_lane_version,
            run_directory=run_directory, vision_gpu_device=vision_gpu_device,
            vision_min_tokens=vision_min_tokens, vision_max_tokens=vision_max_tokens,
            prompt_cache=prompt_cache, helper_gpu_device=helper_gpu_device, helper_cache_mib=helper_cache_mib,
            native_vision_enabled=native_vision_enabled)
    spec = require_capabilities(engine, model_family=model_family, vision=projector is not None)
    executable, model_path = _local_file(executable, 'Executable'), _local_file(model_path, 'Model')
    if executable.name != spec.executable and not (sys.platform == 'darwin' and engine == 'llama_cpp_qwen4'):
        raise ValueError('Executable does not match the selected runtime.')
    for name, value, lower, upper in [('port', port, 1, 65535), ('context', context, 512, 1048576),
            ('threads', threads, 1, 256), ('threads_batch', threads_batch, 1, 256),
            ('gpu_reserve_mib', gpu_reserve_mib, 1024, 1048576)]:
        if type(value) is not int or not lower <= value <= upper:
            raise ValueError(f'Invalid {name}.')
    if type(gpu) is not bool or type(cpu_moe) is not bool:
        raise ValueError('GPU and MoE choices must be boolean.')
    if n_cpu_moe is not None and (type(n_cpu_moe) is not int or not 0 <= n_cpu_moe <= 1024 or cpu_moe):
        raise ValueError('Use one valid CPU expert placement option.')
    if not isinstance(alias, str) or not alias or any(c in alias for c in '\r\n\x00'):
        raise ValueError('Invalid local model alias.')
    projector = _local_file(projector, 'Projector') if projector is not None else None
    ple = _local_file(ple, 'PLE shard') if ple is not None else None
    if type(mtp_enabled) is not bool or ple_mode not in ('ram', 'lazy'):
        raise ValueError('Invalid MTP or PLE policy.')
    if mtp is not None and not mtp_enabled:
        raise ValueError('An MTP path requires explicit MTP enablement.')
    mtp = _local_file(mtp, 'MTP model') if mtp is not None else None
    environment = {k: v for k, v in (os.environ if env is None else env).items()
        if not k.upper().startswith(('LLAMA_ARG_', 'STRATA_')) and k.upper() != 'LLAMA_API_KEY'}
    environment.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    endpoint = f'http://127.0.0.1:{port}'
    if engine == 'llama_cpp_qwen4':
        tune = effective_llama_tuning({} if llama_tuning is None else llama_tuning, gpu=gpu)
        gpu_reserve_mib = max(gpu_reserve_mib, tune['agent_llama_reserve_mib'])
        if tune['agent_llama_n_cpu_moe']:
            if cpu_moe or n_cpu_moe is not None:
                raise ValueError('Choose one source of manual MoE layer placement.')
            n_cpu_moe = tune['agent_llama_n_cpu_moe']
        key = _local_file(keyfile, 'API key file') if keyfile is not None else None
        if key is None or not key.read_text(encoding='utf-8').strip():
            raise ValueError('A nonempty local API key file is required.')
        command = [str(executable), '-m', str(model_path), '--alias', alias, '--offline',
            '--host', '127.0.0.1', '--port', str(port), '--api-key-file', str(key),
            '--no-agent', '--no-webui', '--no-webui-mcp-proxy', '--mcp-servers-json', '{"mcpServers":{}}',
            '--jinja', '--no-prefill-assistant', '--timeout', '172800',
            '-c', str(context), '-np', '1', '-t', str(threads),
            '-b', str(tune['agent_llama_batch']), '-ub', str(tune['agent_llama_ubatch']),
            '--flash-attn', 'on', '--cache-type-k', 'q8_0', '--cache-type-v', 'q8_0',
            '-tb', str(threads_batch), '--lazy-mode', 'off' if ple_mode == 'ram' else 'auto',
            '--cache-ram', '8192', '--metrics']
        # b12977 classifies PLE as an input tensor, which already lives on CPU.
        # Do not add a redundant CPU tensor override: common/fit.cpp refuses
        # expert-aware fitting when user tensor overrides are present. Lazy
        # mode off still prefaults the input table; this is not an OS mlock.
        # b12977 accepts a separate mtmd backend. The server is still bound
        # to CUDA0 for the language model, even with the second card visible.
        environment = {k: v for k, v in environment.items()
                       if k.upper() not in ('MTMD_BACKEND_DEVICE', 'LLAMA_MOE_CACHE_TRACE')}
        if projector is None:
            command += ['--no-mmproj']
        elif sys.platform == 'win32' and gpu and vision_gpu_device != 'cpu':
            from .gpu_devices import validate_selector
            primary = validate_selector(environment.get('CUDA_VISIBLE_DEVICES', ''))
            vision = validate_selector(vision_gpu_device)
            if primary in ('cpu', 'auto') or vision == 'auto':
                raise ValueError('Native GPU vision requires resolved device UUIDs.')
            second = vision.lower() != primary.lower()
            if second:
                environment['CUDA_VISIBLE_DEVICES'] = primary + ',' + vision
            command += ['--mmproj', str(projector), '--mmproj-device', 'CUDA1' if second else 'CUDA0']
        else:
            command += ['--mmproj', str(projector), '--no-mmproj-offload']
        if ple:
            command += ['--ple', str(ple)]
        if gpu:
            if sys.platform != 'darwin':
                command += ['--device', 'CUDA0', '--split-mode', 'none', '--main-gpu', '0']
            # b12977 cannot auto-fit over a user tensor layout. The expert
            # cache itself is included in the fit estimate, not extra reserve.
            if cpu_moe or n_cpu_moe:
                command += ['--fit', 'off']
            else:
                command += ['--fit', 'on', '--fit-target', str(gpu_reserve_mib)]
            if tune['agent_llama_moe_cache_mib']:
                command += ['--moe-cache-mib', str(tune['agent_llama_moe_cache_mib']),
                            '--moe-cache-cpu-share', str(tune['agent_llama_moe_cpu_share'])]
        else:
            command += ['--device', 'none', '-ngl', '0', '--fit', 'off']
            if sys.platform == 'win32':
                # The pinned b12977 CPU repacker can access-violate during
                # Qwen4 prefill on Windows. Keep the original GGUF layout.
                command.append('--no-repack')
        if cpu_moe:
            command += ['--cpu-moe']
        if n_cpu_moe is not None:
            command += ['--n-cpu-moe', str(n_cpu_moe)]
        if mtp_enabled:
            command += ['--spec-type', 'draft-mtp', '--spec-draft-n-max', str(validate_qwen4_mtp_depth(mtp_depth))]
            if mtp:
                command += ['--spec-draft-model', str(mtp)]
        return RuntimeLaunch(tuple(command), environment, executable.parent, endpoint, '/health')
    if engine == 'rustingstrata':
        if mtp_enabled or ple_mode != 'ram':
            raise RuntimeUnsupported('RustingStrata MTP/PLE policy compatibility is not established for this adapter.')
        if cpu_moe or n_cpu_moe is not None:
            raise RuntimeUnsupported('RustingStrata chooses its own expert placement; llama.cpp CPU-MoE flags do not transfer.')
        if not isinstance(secret, str) or len(secret) < 24 or any(c in secret for c in '\r\n\x00'):
            raise ValueError('A private runtime API key is required.')
        mcp = _local_file(empty_mcp_config, 'Empty MCP configuration') if empty_mcp_config is not None else None
        if mcp is None or mcp.stat().st_size > 256 or json.loads(mcp.read_text(encoding='utf-8')) != {'mcpServers': {}}:
            raise ValueError('RustingStrata requires an explicit empty MCP configuration.')
        environment.update(STRATA_API_KEY=secret, STRATA_NO_UPDATE_CHECK='1')
        command = [str(executable), 'serve', '--model', str(model_path), '--addr', f'127.0.0.1:{port}',
            '--ctx', str(context), '--threads', str(threads), '--parallel', '1', '--no-webui', '--mcp', str(mcp)]
        if gpu:
            command += ['--gpu', '--device', '0']
        if ple:
            command += ['--ple', str(ple)]
        # Qwen4 vision is gated above until the exact model/projector pair is validated.
        if projector:
            command += ['--mmproj', str(projector)]
        return RuntimeLaunch(tuple(command), environment, executable.parent, endpoint, '/v1/models')
    raise RuntimeUnsupported('This engine has no reviewed no-tools launch command.')
