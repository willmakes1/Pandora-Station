"""Pinned, local-only Strata worker preparation; the caller owns its process tree.

The derived Qwen4 pack is an explicitly prepared cache, never an implicit model
conversion/download. Hashes are reused only while each file's stat identity is
unchanged. Strata's JSON schema path is host validated, not a GBNF decoder.
"""
from __future__ import annotations

from functools import lru_cache
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from .cache import CacheMissing, ModelCache, SPECS, QWEN4_MODEL_ID, QWEN4_IQ4_XS_ID
from .config import (DATA, SHARED_DATA, STRATA_VISION_TOKEN_DEFAULT,
                     STRATA_PREFILL_DEFAULT, validate_strata_prefill)

VERSION = 'v0.2.26'
ENGINE_VERSION = '0.1.74'
SOURCE_COMMIT = '119f81f2eff98c9a4516fe563c90cb51ff9fd9f3'
ARCHIVE_SHA256 = '2954fdefa51d8473efe011391f5784147ef52bafd04277edc76fc4d4c38e7d96'
PROGRAM_RECEIPT_SHA256 = 'f59845bf7878c8c70b9eb03ce19258d64d6c0b8f70a0c9d4c757280463791452'
DERIVED_RECEIPT_SHA256 = 'eac3a64e7a608400efd92554c5644b7fa8795b2fe5abab906aebcf951e5b9220'
PORTABLE_DERIVED_RECEIPT_SHA256 = '043b07ef050322a0f355ebfe8130976f82b2adb1a9d9da50be91e54884c6fca6'
IQ4_XS_DERIVED_RECEIPT_SHA256 = '751b5cf23f20bd63b645f9569b5444237d10913e2336534120d179544523affe'
PORTABLE_SOURCE_RECEIPT_SHA256 = '39e55357d60ffdf40f75574e1065fc4b5daa48a5c5b1cf685a7aa5d0c5a2e519'
MODEL_ID = QWEN4_MODEL_ID
PROJECTOR_ID = 'qwen4-projector-f16'
ROOT = SHARED_DATA / 'runtime' / 'alternative'
DERIVED = SHARED_DATA / 'models' / 'strata-qwen4-derived'
PROMPT_CACHE_EVERY_ENV = 'PANDORA_STRATA_PROMPT_CACHE_EVERY'
# User-selected spacing, persistent across ordinary IDE launches. The earlier
# 512-token experiment demonstrated reuse; 1,024 is the requested next trial,
# not a measured improvement. A process-local override previously got lost.
DEFAULT_PROMPT_CACHE_EVERY = 1024
# RAM budget for parked conversations when prompt reuse is enabled. Reuse is an
# owner opt-in (AI Agent tab); when off, the engine's own off switches are passed.
CONVERSATION_CACHE_MIB = 8192
VISION_MIN_TOKENS = VISION_MAX_TOKENS = STRATA_VISION_TOKEN_DEFAULT


def prompt_cache_every(env=None):
    """Qwen4 startup checkpoint spacing; zero disables periodic checkpoints.

    Use Pandora's selected default unless an explicit app launch overrides it.
    This affects checkpoint placement, not context capacity or model input.
    """
    raw = (os.environ if env is None else env).get(PROMPT_CACHE_EVERY_ENV)
    if raw is None:
        return DEFAULT_PROMPT_CACHE_EVERY
    if (not isinstance(raw, str) or not raw.isascii() or not raw.isdigit()
            or len(raw) > 5 or not 0 <= int(raw) <= 65536):
        raise ValueError(f'{PROMPT_CACHE_EVERY_ENV} must be an integer from 0 to 65536.')
    return int(raw)


def prompt_cache_args(enabled, checkpoint_every):
    """Strata prompt-reuse flags for one launch.

    Enabled keeps the 8,192 MiB conversation cache and periodic checkpoints.
    Disabled passes the engine's documented off switches: nothing is parked,
    no checkpoint is kept and every request's prompt is read in full. The
    wrapper's RAM-based cache sizing leaves either explicit choice unchanged.
    """
    if type(enabled) is not bool:
        raise ValueError('Strata prompt reuse must be explicitly enabled or disabled.')
    if enabled:
        return ['--conversation-cache-mib', str(CONVERSATION_CACHE_MIB), '--prompt-cache-every', str(checkpoint_every)]
    return ['--conversation-cache-mib', '0', '--prompt-cache', '0', '--prompt-cache-every', '0']


def cleanup_directory(directory, *, timeout=3.):
    """Remove the owned TemporaryDirectory after process exit and short OS locks.

    Antivirus/file-indexer handles can briefly outlive process termination. A
    persistent failure still surfaces to the caller; no orphan is called clean.
    """
    deadline = time.monotonic() + timeout
    while True:
        try:
            directory.cleanup()
            return
        except PermissionError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(.05)


def validate_health(health, *, context, alias):
    """A listening HTTP server alone does not prove the intended model loaded."""
    expected = {'max_context': context, 'model': alias, 'family': 'qwen4',
                'images': True, 'api_key': True, 'loaded': True, 'service': 'strata'}
    if any(health.get(key) != value for key, value in expected.items()):
        raise ValueError('Strata loaded with unexpected model, context, vision or authentication settings.')


def _inside(folder, relative):
    """All manifest paths must stay inside their explicit local cache."""
    if not isinstance(relative, str) or not relative or '\\' in relative or ':' in relative:
        raise ValueError('Invalid local cache member.')
    path = (folder / relative).resolve(strict=True)
    if Path(relative).is_absolute() or not path.is_relative_to(folder.resolve()) or not path.is_file():
        raise ValueError('Missing or escaped cached runtime member.')
    return path


def _receipt(folder, filename, digest):
    from .alternative_runtime import _file_identity, _installed_sha
    path = _inside(folder, filename)
    identity = _file_identity(path)
    accepted = (digest,) if isinstance(digest, str) else tuple(digest)
    if identity[0] > 1024 * 1024 or _installed_sha(str(path), identity) not in accepted:
        raise ValueError('Pinned Strata receipt changed.')
    return json.loads(path.read_text(encoding='utf-8'))


def _inventory(folder, files, required):
    from .alternative_runtime import _file_identity, _installed_sha
    if not isinstance(files, dict) or not required.issubset(files) or len(files) > 4096:
        raise ValueError('Invalid Strata cache inventory.')
    for relative, expected in files.items():
        path = _inside(folder, relative)
        identity = _file_identity(path)
        if identity[0] != expected['size'] or _installed_sha(str(path), identity) != expected['sha256']:
            raise ValueError(f'Cached Strata bytes differ from the verified inventory: {relative}.')


def _git_executable():
    """Desktop IDE launches need not inherit the developer shell's PATH.

    Resolve an existing Git installation; never download it or skip the source
    integrity check. Use an absolute path so CreateProcess has no PATH dependency.
    """
    executable = shutil.which('git')
    if executable:
        return str(Path(executable).resolve())
    locations = [(name, 'Git/cmd/git.exe') for name in
                 ('ProgramW6432', 'ProgramFiles', 'ProgramFiles(x86)')]
    locations.append(('LOCALAPPDATA', 'Programs/Git/cmd/git.exe'))
    for variable, relative in locations:
        root = os.environ.get(variable)
        if root:
            candidate = Path(root) / relative
            if candidate.is_absolute() and candidate.is_file():
                return str(candidate.resolve())
    raise FileNotFoundError('Git was not found on PATH or in its standard install folders. '
                            'Strata needs the existing Git executable to verify its cached source.')


def _git(source, *arguments):
    return subprocess.check_output([_git_executable(), '-C', str(source), *arguments],
        text=True, encoding='utf-8', stderr=subprocess.PIPE, timeout=120,
        creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))


@lru_cache(maxsize=8)
def _tracked_source(source):
    # Use the pinned tree rather than the mutable index to define the inventory.
    return tuple(x for x in _git(source, 'ls-tree', '-r', '--name-only', '-z',
        SOURCE_COMMIT, '--', 'terminal').split('\0') if x)


@lru_cache(maxsize=8)
def _source_clean(source, fingerprint):
    # Git applies the checkout's line-ending normalization. Raw hashing would
    # incorrectly reject a legitimate Windows CRLF checkout of pinned LF blobs.
    try:
        _git(source, 'diff', '--no-ext-diff', '--quiet', SOURCE_COMMIT, '--', 'terminal')
    except subprocess.CalledProcessError as exc:
        if exc.returncode == 1:
            raise ValueError('Strata serving source differs from its pinned revision.') from exc
        raise
    return True


def _verify_source(source):
    from .alternative_runtime import _file_identity
    if (source / 'portable-source.json').is_file():
        marker = _receipt(source, 'portable-source.json', PORTABLE_SOURCE_RECEIPT_SHA256)
        if marker.get('source_commit') != SOURCE_COMMIT:
            raise ValueError('Portable Strata source revision changed.')
        _inventory(source, marker['files'], {'terminal/serve/server.py'})
        for path in (source / 'terminal').rglob('*'):
            if (path.is_file() and path.suffix.lower() in {'.py', '.pyd', '.dll'}
                    and path.relative_to(source).as_posix() not in marker['files']):
                raise ValueError('Unreviewed source or extension in Strata runtime.')
        return source / 'terminal/serve/server.py'
    if _git(source, 'rev-parse', 'HEAD').strip() != SOURCE_COMMIT:
        raise ValueError('Strata serving source revision changed.')
    tracked = _tracked_source(str(source))
    if 'terminal/serve/server.py' not in tracked:
        raise ValueError('Strata serving source is incomplete.')
    fingerprint = tuple((relative, _file_identity(_inside(source, relative))) for relative in tracked)
    # Reject added importable source too; a clean tracked diff alone misses it.
    tracked_set = set(tracked)
    for path in (source / 'terminal').rglob('*'):
        if path.is_file() and path.suffix.lower() in {'.py', '.pyd', '.dll'}:
            if path.relative_to(source).as_posix() not in tracked_set:
                raise ValueError('Unreviewed source or extension in Strata runtime.')
    _source_clean(str(source), fingerprint)
    return source / 'terminal' / 'serve' / 'server.py'


def runtime_files(*, root=None):
    """Resolve verified program bytes and source, without touching model weights."""
    root = Path(root or ROOT).resolve()
    folder, source = root / 'strata' / VERSION, root / 'strata' / ('source-' + VERSION)
    try:
        marker = _receipt(folder, 'verified-program.json', PROGRAM_RECEIPT_SHA256)
        if (marker.get('version'), marker.get('engine_version'), marker.get('source_commit'),
                marker.get('archive_sha256')) != (VERSION, ENGINE_VERSION, SOURCE_COMMIT, ARCHIVE_SHA256):
            raise ValueError('Strata program pin changed.')
        _inventory(folder, marker['files'], {'strata.exe', 'strata-vision.exe', 'strata-q4-lite.exe'})
        _verify_source(source)
        return (folder / 'strata.exe').resolve()
    except (OSError, ValueError, TypeError, KeyError, subprocess.SubprocessError) as exc:
        detail = str(exc).strip()
        if isinstance(exc, subprocess.CalledProcessError) and exc.stderr:
            detail = str(exc.stderr).strip()
        raise CacheMissing(f'Strata {VERSION} is not verified locally: {detail}; '
                           'no download was attempted.') from exc


def derived_directory(model_id=MODEL_ID):
    if model_id == MODEL_ID:
        return DERIVED
    if model_id == QWEN4_IQ4_XS_ID:
        return DERIVED.with_name('strata-qwen4-iq4-xs-derived')
    raise ValueError('Unsupported Strata Qwen4 model.')


def derived_pins(model_id=MODEL_ID):
    if model_id == MODEL_ID:
        return (DERIVED_RECEIPT_SHA256, PORTABLE_DERIVED_RECEIPT_SHA256)
    if model_id == QWEN4_IQ4_XS_ID:
        return (IQ4_XS_DERIVED_RECEIPT_SHA256,)
    raise ValueError('Unsupported Strata Qwen4 model.')


def derived_files(model_id=MODEL_ID, *, folder=None):
    folder = Path(folder or derived_directory(model_id)).resolve()
    try:
        marker = _receipt(folder, 'derived-receipt.json', derived_pins(model_id))
        if (marker.get('source_commit'), marker.get('source_model'), marker.get('source_revision')) != (
                SOURCE_COMMIT, model_id, SPECS[model_id].revision):
            raise ValueError('Derived Strata model identity changed.')
        _inventory(folder, marker['files'], {'trunk40.gguf', 'expert-profile.bin',
            'pack/native_experts.txt', 'pack/index.txt', 'pack/dense.bin', 'pack/tokenizer/tokenizer.json'})
        return folder
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise CacheMissing('Strata derived Qwen4 cache is missing or changed; no conversion or download was attempted.') from exc


def build_launch(executable, model_path, *, port, context, run_directory, secret,
                 gpu=True, threads=8, threads_batch=12, projector=None, alias=MODEL_ID,
                 gpu_reserve_mib=1024, env=None, mtp_enabled=False, mtp=None,
                 vision_gpu_device='cpu', prompt_cache=True, strata_prefill=STRATA_PREFILL_DEFAULT,
                 vision_min_tokens=VISION_MIN_TOKENS, vision_max_tokens=VISION_MAX_TOKENS,
                 helper_gpu_device='cpu', helper_cache_mib=3072):
    """Prepare an authenticated offline server; caller cleans run_directory."""
    from .alternative_runtime import RuntimeLaunch, RuntimeUnsupported, _local_file
    if not gpu:
        raise RuntimeUnsupported('This verified Strata profile requires a CUDA GPU; select llama.cpp for CPU use.')
    if mtp_enabled or mtp is not None:
        raise RuntimeUnsupported('Strata MTP sidecar support is not verified; disable MTP or select llama.cpp.')
    validate_strata_prefill(strata_prefill)
    checkpoint_every = prompt_cache_every(env)
    for name, value, lower, upper in [('port', port, 1, 65535), ('context', context, 512, 131072),
            ('threads', threads, 1, 256), ('threads_batch', threads_batch, 1, 256),
            ('gpu_reserve_mib', gpu_reserve_mib, 1024, 1048576)]:
        if type(value) is not int or not lower <= value <= upper:
            raise ValueError(f'Invalid Strata {name}.')
    if not isinstance(secret, str) or len(secret) < 24 or any(c in secret for c in '\r\n\x00'):
        raise ValueError('A private runtime API key is required.')
    if not isinstance(alias, str) or not alias or any(c in alias for c in '\r\n\x00'):
        raise ValueError('Invalid local model alias.')
    executable = _local_file(executable, 'Executable')
    if executable != runtime_files():
        raise ValueError('Strata executable is not the verified isolated install.')
    cache = ModelCache()
    model_id = QWEN4_IQ4_XS_ID if alias == QWEN4_IQ4_XS_ID else MODEL_ID
    model_dir = cache.resolve(model_id).resolve()
    if _local_file(model_path, 'Model') != (model_dir / SPECS[model_id].required[0]).resolve():
        raise ValueError('Strata requires its matching cached Qwen4 source weights.')
    expected_projector = cache.resolve(PROJECTOR_ID) / SPECS[PROJECTOR_ID].required[0]
    if projector is None or _local_file(projector, 'Projector') != expected_projector.resolve():
        raise ValueError('Strata requires its matching cached Qwen4 vision projector.')
    ple_names = [p for p in SPECS[model_id].required if p.endswith('00002-of-00002.gguf')]
    if len(ple_names) != 1:
        raise ValueError('The registered Qwen4 PLE shard is ambiguous.')
    ple = _local_file(model_dir / ple_names[0], 'PLE shard')
    derived = derived_files() if model_id == MODEL_ID else derived_files(model_id)
    run_directory = Path(run_directory).resolve(strict=True)
    if not run_directory.is_dir():
        raise ValueError('Strata needs an owned local runtime directory.')
    environment = {k: v for k, v in (os.environ if env is None else env).items()
        if not k.upper().startswith(('LLAMA_ARG_', 'STRATA_', 'PYTHON')) and k.upper() != 'LLAMA_API_KEY'}
    selected_gpu = environment.get('CUDA_VISIBLE_DEVICES')
    if not selected_gpu or ',' in selected_gpu:
        raise ValueError('Strata requires one explicitly selected CUDA device.')
    from .strata_gpu_plan import helper_plan
    plan = (helper_plan(selected_gpu, helper_gpu_device, helper_cache_mib, derived)
            if helper_gpu_device != 'cpu' else {'primary': selected_gpu, 'helper': None, 'helper_slots': 0})
    visible = ','.join(filter(None, (selected_gpu, plan['helper'])))
    environment['CUDA_VISIBLE_DEVICES'] = visible
    environment.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', STRATA_API_KEY=secret,
        STRATA_NO_UPDATE_CHECK='1', OMP_NUM_THREADS=str(threads), NO_COLOR='1',
        PYTHONNOUSERSITE='1', PYTHONPYCACHEPREFIX=str(run_directory / 'pycache'),
        LOCALAPPDATA=str(run_directory / 'appdata'), APPDATA=str(run_directory / 'appdata'),
        CUDA_DEVICE_ORDER='PCI_BUS_ID')
    args = ['--pack', str(derived / 'pack'), '--native', str(derived / 'trunk40.gguf'),
        '--native-dense-gguf', str(derived / 'trunk40.gguf'), '--ple-gguf', str(ple),
        '--expert-profile', str(derived / 'expert-profile.bin'), '--expert-cache', 'auto',
        '--prefill', str(strata_prefill), '--max-context', str(context), '--kv', 'int8', '--spec', '2',
        '--ple-io', 'ram', '--pool-workers', str(threads), '--vram-reserve-mib', str(gpu_reserve_mib),
        *prompt_cache_args(prompt_cache, checkpoint_every)]
    from .strata_vision import build_vision_config, vision_reserve_mib
    vision = build_vision_config(executable, derived / 'trunk40.gguf', expected_projector,
        threads_batch=threads_batch, vision_gpu_device=vision_gpu_device,
        reasoning_gpu_device=selected_gpu, allow_shared=True,
        vision_min_tokens=vision_min_tokens, vision_max_tokens=vision_max_tokens)
    reader_mib = vision_reserve_mib(vision_max_tokens)
    if plan['helper'] and vision.get('gpu') and vision['env']['CUDA_VISIBLE_DEVICES'].lower() == plan['helper'].lower():
        plan = helper_plan(selected_gpu, plan['helper'], helper_cache_mib, derived,
                           vision_reserve_mib=reader_mib)
    if vision.get('gpu') and vision['env']['CUDA_VISIBLE_DEVICES'].lower() == selected_gpu.lower():
        # A fixed reservation is compatible with helper caches. Do not enable
        # elastic caches or allow the helper to turn this into a layer split.
        args[args.index('--vram-reserve-mib') + 1] = str(gpu_reserve_mib + reader_mib)
        plan['shared_vision'] = True
        plan['primary_reserve_mib'] = gpu_reserve_mib + reader_mib
    if plan['helper']:
        args += ['--expert-cache-device1', str(plan['helper_slots']), '--remote-expert-opt']
    config = {'exe': str(executable), 'cwd': str(executable.parent), 'args': args,
        'tokenizer': str(derived / 'pack/tokenizer'), 'model_name': alias,
        'backend': 'cuda', 'threads': threads, 'parallel': 1,
        'log': str(run_directory / 'engine.log'), 'lib_dirs': [str(executable.parent)],
        'mcp_servers': {}, 'fit_max_tokens': False,
        # On EOS inside thinking with no answer, Strata closes it and continues once.
        'reasoning_close_retry': True,
        'env': {'CUDA_VISIBLE_DEVICES': visible, 'CUDA_DEVICE_ORDER': 'PCI_BUS_ID', 'STRATA_ROUTE_TAIL_SKIP': '0'},
        'pandora_gpu_plan': plan,
        # The reader's default minimum of 8 turns a 64x64 input into only
        # 9 image tokens. Preserve spatial detail through encoder preprocessing;
        # this changes neither source pixels nor the action coordinate space.
        'vision': vision}
    config_path = run_directory / 'strata-config.json'
    config_path.write_text(json.dumps(config, indent=2) + '\n', encoding='utf-8')
    source = executable.parent.parent / ('source-' + VERSION)
    command = (sys.executable, '-s', str(source / 'terminal/serve/server.py'), '--engine', 'strata',
        '--config', str(config_path), '--host', '127.0.0.1', '--port', str(port), '--offline', '--parallel', '1')
    if vision['gpu']:
        command = (sys.executable, '-s', str(Path(__file__).with_name('strata_vision_server.py')),
                   '--source-server', str(source / 'terminal/serve/server.py'), *command[3:])
    return RuntimeLaunch(command, environment, source / 'terminal', f'http://127.0.0.1:{port}', '/health')
