"""Configure Strata's picture reader independently of its reasoning GPU.

Callers validate the pinned runtime and cached assets before using this helper.
This module neither loads CUDA nor downloads models. The pinned frontend may
fall back to CPU if the reader fails at startup; its status.engine.vision_note
and startup log report that fallback. It never exposes a different GPU here.
"""
from pathlib import Path
import json
import re

from .gpu_devices import GPUSelectionError, memory_snapshot, resolve_gpu, validate_selector
from .config import STRATA_VISION_TOKEN_DEFAULT, validate_strata_vision_tokens


# The upstream reader budgets 1,536 MiB at <= 1,024 tokens. Leave another
# 512 MiB for the driver/display and concurrent allocation changes.
VISION_GPU_REQUIRED_MIB = 2048


def qwen4_vision_tokens(settings, options=None):
    """A frozen client selection takes precedence over current GUI preferences."""
    options = options or {}
    return validate_strata_vision_tokens(*(
        options.get('vision_' + side + '_tokens',
                    settings.get('agent_strata_vision_' + side + '_tokens', STRATA_VISION_TOKEN_DEFAULT))
        for side in ('min', 'max')))


def vision_reserve_mib(max_tokens):
    """Pinned Strata reader_room estimate plus Pandora's 512 MiB margin."""
    # Interpolate the reader's 1536..3674 MiB planning range, rounding up.
    extra = max(0, max_tokens - 1024)
    span = 16384 - 1024
    return VISION_GPU_REQUIRED_MIB + (extra * (3674 - 1536) + span - 1) // span


def _reader_architectures(folder):
    try:
        build = json.loads((folder / 'BUILD.json').read_text(encoding='utf-8'))
        if build.get('vision') != 'gpu-cuda12':
            raise ValueError('The pinned reader is not a CUDA 12 vision build.')
        raw = build['vision_archs']
        values = raw.split(';') if isinstance(raw, str) else raw
        if not isinstance(values, (list, tuple)) or not values:
            raise ValueError('Missing picture-reader architecture list.')
        result = set()
        for value in values:
            value = str(value)
            if not re.fullmatch(r'\d{2,3}', value):
                raise ValueError('Invalid picture-reader architecture list.')
            result.add(int(value))
        return result
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise GPUSelectionError('The cached Strata vision build does not declare a usable CUDA architecture list.') from exc


GTX_READER_SHA256 = '9e18ba5c002b340dae824d01e7bec8dab266bed614ace820eb95c9891a2d5b87'


def _gtx_reader(executable, device):
    """Use the optional verified Qwen4 reader only on non-Tensor Core GTX 16 hardware."""
    if device.get('compute_capability') != '7.5' or not re.search(r'\bGTX 16\d\d\b', device.get('name', '')):
        return None
    from .alternative_runtime import _file_identity, _installed_sha
    from .strata_runtime import VERSION
    if executable.parent.name != VERSION:
        return None
    folder = executable.parent.parent / 'gtx-reader-v1'
    reader = folder / 'strata-vision-gtx.exe'
    try:
        # Stock installs have no such folder. Never run unverified local builds
        # or accept side-loaded libraries beside the optional executable.
        if (not reader.is_file() or reader.resolve() != reader or list(folder.iterdir()) != [reader]
                or _installed_sha(str(reader), _file_identity(reader)) != GTX_READER_SHA256):
            return None
    except (OSError, ValueError):
        return None
    return reader


def build_vision_config(executable, model_path, projector, threads_batch,
                        vision_gpu_device='cpu', reasoning_gpu_device=None, allow_shared=False, qwen4_reader=False,
                        vision_min_tokens=STRATA_VISION_TOKEN_DEFAULT, vision_max_tokens=STRATA_VISION_TOKEN_DEFAULT):
    """Return an isolated reader config; sharing requires a reserved profile.

    ``cuda_device`` tells upstream that this is a separate card, avoiding its
    shared-card elastic policy. The reader-only environment then pins a stable
    UUID, overriding the ordinal without changing the reasoner's environment.
    """
    from .alternative_runtime import _local_file
    minimum, maximum = validate_strata_vision_tokens(vision_min_tokens, vision_max_tokens)

    if type(threads_batch) is not int or not 1 <= threads_batch <= 256:
        raise ValueError('Vision CPU threads must be an integer between 1 and 256.')
    validate_selector(vision_gpu_device)
    executable = _local_file(executable, 'Executable')
    reader = _local_file(executable.parent / 'strata-vision.exe', 'Vision executable')
    config = {'exe': str(reader), 'model': str(_local_file(model_path, 'Model')),
              'mmproj': str(_local_file(projector, 'Projector')), 'gpu': False,
              'min_tokens': minimum, 'max_tokens': maximum,
              'threads': threads_batch}
    if vision_gpu_device == 'cpu':
        config['env'] = {'CUDA_VISIBLE_DEVICES': ''}
        return config

    # Auto follows the secondary-card preference; explicit UUIDs never switch
    # to another GPU. Qwen4 can explicitly reserve room on its reasoning card.
    device = resolve_gpu(vision_gpu_device, role='speech')
    reasoner = resolve_gpu(reasoning_gpu_device or 'auto', role='reasoning')
    if not allow_shared and reasoner and device['uuid'].lower() == reasoner['uuid'].lower():
        raise GPUSelectionError('Strata vision needs a separate GPU or CPU; the selected card is already assigned to reasoning.')
    capability = str(device.get('compute_capability', ''))
    match = re.fullmatch(r'(\d+)\.(\d)', capability)
    architecture = int(match[1]) * 10 + int(match[2]) if match else None
    if architecture not in _reader_architectures(executable.parent):
        raise GPUSelectionError(f'The cached Strata vision reader does not support the selected GPU compute capability ({capability}). Choose CPU.')
    snapshot = memory_snapshot(device['uuid'])
    required = vision_reserve_mib(maximum)
    if snapshot.get('free', 0) < required * 1024**2:
        raise GPUSelectionError(f'The selected vision GPU needs at least {required} MiB free. Free its memory or choose CPU; no other GPU was substituted.')
    config.update(gpu=True, cuda_device=device['index'], elastic=False,
                  env={'CUDA_VISIBLE_DEVICES': device['uuid'], 'CUDA_DEVICE_ORDER': 'PCI_BUS_ID',
                       'PANDORA_GPU_UUID': device['uuid']})
    if qwen4_reader and maximum <= 1024:
        accelerated = _gtx_reader(executable, device)
        if accelerated is not None:
            config['exe'] = str(accelerated)
            config['env']['PANDORA_VIT_SGEMM'] = '3'
    return config
