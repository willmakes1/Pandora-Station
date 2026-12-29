"""Direct-GGUF Strata launch for the cached Qwen3.6 model, with local tokenizer preparation."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from .cache import CacheMissing, ModelCache, SPECS
from .config import DATA, SHARED_DATA, atomic_json
from . import strata_runtime


MODEL_ID = 'qwen36-35b-a3b-q4'
PROJECTOR_ID = 'qwen36-35b-projector-f16'
VISION_MIN_TOKENS = 256
VISION_MAX_TOKENS = 300
TOKENIZER_CACHE = SHARED_DATA / 'models' / 'strata-qwen36-tokenizer'
RECEIPT = 'tokenizer-receipt.json'
TOKENIZER_FILES = frozenset('tokenizer/' + name for name in (
    'vocab.json', 'merges.txt', 'token_type.json', 'tokenizer.json', 'chat_template.jinja'))
KV_FORMAT = 'fp16'


def runtime_files(*, root=None):
    """Reuse the pinned program/source inventory; this executable advertises qwen35moe."""
    return strata_runtime.runtime_files(root=root)


def _model_path():
    return (ModelCache().resolve(MODEL_ID) / SPECS[MODEL_ID].required[0]).resolve(strict=True)


def _source_identity(path):
    from .alternative_runtime import _file_identity
    return {'path': str(path), 'stat': list(_file_identity(path)),
            'model': MODEL_ID, 'revision': SPECS[MODEL_ID].revision}


def tokenizer_files(*, folder=None, model_path=None):
    """Validate prepared tokenizer bytes; ordinary startup never extracts or downloads."""
    folder = Path(folder or TOKENIZER_CACHE).resolve()
    model_path = Path(model_path).resolve(strict=True) if model_path is not None else _model_path()
    try:
        receipt = strata_runtime._inside(folder, RECEIPT)
        if receipt.stat().st_size > 1024 * 1024:
            raise ValueError('Tokenizer receipt exceeds its size budget.')
        marker = json.loads(receipt.read_text(encoding='utf-8'))
        if (marker.get('version') != 1 or marker.get('source_commit') != strata_runtime.SOURCE_COMMIT
                or marker.get('source') != _source_identity(model_path)
                or set(marker.get('files', {})) != TOKENIZER_FILES):
            raise ValueError('Prepared Qwen3.6 tokenizer identity changed.')
        strata_runtime._inventory(folder, marker['files'], TOKENIZER_FILES)
        return folder / 'tokenizer'
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise CacheMissing('Strata Qwen3.6 tokenizer is missing or changed. Run '
                           'scripts/prepare_strata_qwen36.py; no extraction or download was attempted.') from exc


def prepare_tokenizer():
    """Explicitly export only the tokenizer from the existing model using pinned upstream code."""
    from .alternative_runtime import _sha
    executable = strata_runtime.runtime_files()
    model_path = _model_path()
    source_identity = _source_identity(model_path)
    folder = TOKENIZER_CACHE.resolve()
    try:
        return tokenizer_files(folder=folder, model_path=model_path)
    except CacheMissing:
        pass
    folder.parent.mkdir(parents=True, exist_ok=True)
    source = executable.parent.parent / ('source-' + strata_runtime.VERSION)
    # A fresh sibling directory holds only generated tokenizer metadata, never model weights.
    with tempfile.TemporaryDirectory(prefix='.strata-qwen36-', dir=folder.parent) as temporary:
        staging = Path(temporary).resolve()
        environment = {key: value for key, value in os.environ.items()
                       if not key.upper().startswith(('PYTHON', 'STRATA_', 'LLAMA_ARG_'))
                       and key.upper() != 'LLAMA_API_KEY'}
        environment.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', PYTHONDONTWRITEBYTECODE='1')
        subprocess.run([sys.executable, '-B', '-s', str(source / 'terminal/tools/strata_tokenizer.py'),
                        '--gguf', str(model_path), '--out', str(staging)], check=True, env=environment,
                       cwd=source / 'terminal', timeout=120,
                       creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        if _source_identity(model_path) != source_identity:
            raise ValueError('The Qwen3.6 model changed while its tokenizer was prepared.')
        files = {}
        for relative in sorted(TOKENIZER_FILES):
            path = strata_runtime._inside(staging, relative)
            files[relative] = {'size': path.stat().st_size, 'sha256': _sha(path)}
        folder.mkdir(exist_ok=True)
        (folder / 'tokenizer').mkdir(exist_ok=True)
        for relative in sorted(TOKENIZER_FILES):
            target = (folder / relative).resolve()
            if not target.is_relative_to(folder):
                raise ValueError('Tokenizer destination escaped its cache.')
            os.replace(staging / relative, target)
        atomic_json(folder / RECEIPT, {'version': 1, 'source_commit': strata_runtime.SOURCE_COMMIT,
                                      'source': source_identity, 'files': files})
    return tokenizer_files(folder=folder, model_path=model_path)


def validate_health(health, *, context, alias, native_vision_enabled=True):
    # Upstream uses family=None for the ordinary Qwen template (arch=qwen35moe).
    expected = {'max_context': context, 'model': alias, 'family': None, 'images': native_vision_enabled,
                'api_key': True, 'loaded': True, 'service': 'strata'}
    if any(key not in health or health[key] != value for key, value in expected.items()):
        raise ValueError('Strata Qwen3.6 loaded with unexpected model, context, vision or authentication settings.')


def build_launch(executable, model_path, *, port, context, run_directory, secret,
                 gpu=True, threads=8, threads_batch=12, projector=None, alias=MODEL_ID,
                 gpu_reserve_mib=1024, env=None, mtp_enabled=False, mtp=None,
                 vision_gpu_device='cpu', prompt_cache=True, native_vision_enabled=True):
    """Use the native qwen35moe engine path; the caller owns the authenticated worker."""
    from .alternative_runtime import RuntimeLaunch, RuntimeUnsupported, _local_file
    from .gpu_devices import memory_snapshot
    if type(native_vision_enabled) is not bool:
        raise ValueError('Native vision enablement must be boolean.')
    if not gpu:
        raise RuntimeUnsupported('This Strata Qwen3.6 profile requires a CUDA GPU; select llama.cpp for CPU use.')
    if alias != MODEL_ID:
        raise RuntimeUnsupported('Strata Qwen3.6 requires its registered model.')
    if mtp_enabled or mtp is not None:
        raise RuntimeUnsupported('This cached Qwen3.6 model has no MTP block; disable MTP.')
    for name, value, lower, upper in [('port', port, 1, 65535), ('context', context, 512, 131072),
            ('threads', threads, 1, 256), ('threads_batch', threads_batch, 1, 256),
            ('gpu_reserve_mib', gpu_reserve_mib, 1024, 1048576)]:
        if type(value) is not int or not lower <= value <= upper:
            raise ValueError(f'Invalid Strata Qwen3.6 {name}.')
    if not isinstance(secret, str) or len(secret) < 24 or any(c in secret for c in '\r\n\x00'):
        raise ValueError('A private runtime API key is required.')
    executable = _local_file(executable, 'Executable')
    if executable != strata_runtime.runtime_files():
        raise ValueError('Strata executable is not the verified isolated install.')
    model_path = _local_file(model_path, 'Model')
    if model_path != _model_path():
        raise ValueError('Strata requires its matching cached Qwen3.6 source weights.')
    expected_projector = None
    if native_vision_enabled:
        expected_projector = ModelCache().resolve(PROJECTOR_ID) / SPECS[PROJECTOR_ID].required[0]
        if projector is None or _local_file(projector, 'Projector') != expected_projector.resolve():
            raise ValueError('Strata requires its matching cached Qwen3.6 vision projector.')
    tokenizer = tokenizer_files(model_path=model_path)
    run_directory = Path(run_directory).resolve(strict=True)
    if not run_directory.is_dir():
        raise ValueError('Strata needs an owned local runtime directory.')
    environment = {key: value for key, value in (os.environ if env is None else env).items()
                   if not key.upper().startswith(('LLAMA_ARG_', 'STRATA_', 'PYTHON'))
                   and key.upper() != 'LLAMA_API_KEY'}
    selected_gpu = environment.get('CUDA_VISIBLE_DEVICES')
    if not selected_gpu or ',' in selected_gpu:
        raise ValueError('Strata requires one explicitly selected CUDA device.')
    memory = memory_snapshot(selected_gpu)
    if not memory or type(memory.get('free')) is not int or memory['free'] <= 0:
        raise RuntimeUnsupported('Strata Qwen3.6 requires an available GPU memory snapshot.')
    # Upstream reserves 3 GiB for the dense path and KV, then the requested headroom.
    # Use free memory rather than total so other resident applications retain their allocation.
    expert_vram = max(0., memory['free'] / 1024**3 - 3.0 - gpu_reserve_mib / 1024)
    environment.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', STRATA_API_KEY=secret,
        STRATA_NO_UPDATE_CHECK='1', OMP_NUM_THREADS=str(threads_batch), NO_COLOR='1',
        PYTHONNOUSERSITE='1', PYTHONPYCACHEPREFIX=str(run_directory / 'pycache'),
        LOCALAPPDATA=str(run_directory / 'appdata'), APPDATA=str(run_directory / 'appdata'),
        CUDA_DEVICE_ORDER='PCI_BUS_ID')
    args = ['--native', str(model_path), '--max-context', str(context), '--prefill', 'auto',
            '--mtp', '0', '--kv', KV_FORMAT, '--pool-workers', str(threads),
            '--expert-vram', f'{expert_vram:.3f}', *(['--vision'] if native_vision_enabled else [])]
    if type(prompt_cache) is not bool:
        raise ValueError('Strata prompt reuse must be explicitly enabled or disabled.')
    if not prompt_cache:
        # Owner opt-out (AI Agent tab). Enabled keeps Strata's own cache policy unchanged.
        args += strata_runtime.prompt_cache_args(False, 0)
    from .strata_vision import build_vision_config
    vision = build_vision_config(executable, model_path, expected_projector,
        threads_batch=threads_batch, vision_gpu_device=vision_gpu_device,
        reasoning_gpu_device=selected_gpu, vision_min_tokens=VISION_MIN_TOKENS,
        vision_max_tokens=VISION_MAX_TOKENS) if native_vision_enabled else {}
    config = {'exe': str(executable), 'cwd': str(executable.parent), 'args': args,
        'tokenizer': str(tokenizer), 'model_name': alias, 'arch': 'qwen35moe',
        'backend': 'cuda', 'threads': threads_batch, 'parallel': 1,
        'log': str(run_directory / 'engine.log'), 'lib_dirs': [str(executable.parent)],
        'mcp_servers': {}, 'fit_max_tokens': False,
        'reasoning_close_retry': True,
        'env': {'CUDA_VISIBLE_DEVICES': selected_gpu, 'CUDA_DEVICE_ORDER': 'PCI_BUS_ID'},
        **({'vision': vision} if native_vision_enabled else {})}
    config_path = run_directory / 'strata-config.json'
    config_path.write_text(json.dumps(config, indent=2) + '\n', encoding='utf-8')
    source = executable.parent.parent / ('source-' + strata_runtime.VERSION)
    command = (sys.executable, '-s', str(source / 'terminal/serve/server.py'), '--engine', 'strata',
               '--config', str(config_path), '--host', '127.0.0.1', '--port', str(port), '--offline', '--parallel', '1')
    if vision.get('gpu'):
        command = (sys.executable, '-s', str(Path(__file__).with_name('strata_vision_server.py')),
                   '--source-server', str(source / 'terminal/serve/server.py'), *command[3:])
    return RuntimeLaunch(command, environment, source / 'terminal', f'http://127.0.0.1:{port}', '/health')
