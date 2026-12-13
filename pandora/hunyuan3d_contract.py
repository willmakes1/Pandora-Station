"""Local Hunyuan3D image-to-shape contract: pinned files, compute plan and bounds.

Two shape models: Hunyuan3D-2mv (default since 2026-12-01; front/left/back/right views, any
subset with a front) and Hunyuan3D-2.1 (one image). Inference reads only the files recorded
here. Setup (scripts/acquire_hunyuan3d.py, scripts/acquire_hunyuan3d_mv.py or the Models page)
is the only step that downloads anything. Texture generation (hy3dpaint, about 21 GB VRAM) is
intentionally out of scope on this workstation.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
try:
    from .agent_profiles import startup_paths
except ImportError:  # Standalone model worker.
    from agent_profiles import startup_paths
DATA, SHARED_DATA, _PROFILE_ID = startup_paths(ROOT)
MODEL_DIR = ROOT / 'Hunyuan3D'
CHECKPOINT = MODEL_DIR / 'model.fp16.ckpt'
CONFIG = MODEL_DIR / 'config.yaml'
SOURCE_COMMIT = '82920d643c0dc2f7bfd7255f45f62d386edfe60c'
SOURCE_ROOT = MODEL_DIR / 'src' / ('hy3dshape-' + SOURCE_COMMIT[:12])   # holds the hy3dshape package
VENV_PYTHON = ROOT / '.venv-hunyuan3d' / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
CACHE_DIR = SHARED_DATA / 'models' / 'hunyuan3d'
U2NET_DIR = CACHE_DIR / 'u2net'
U2NET_FILE = U2NET_DIR / 'u2net.onnx'
U2NET_SHA256 = '8d10d2f3bb75ae3b6d527c77944fc5e7dcd94b29809d47a739a7a728a912b491'
PROFILE = CACHE_DIR / 'profile.json'
WORKER = ROOT / 'pandora' / 'hunyuan3d_worker.py'
WORKER_LOG = DATA / 'hunyuan3d_worker.log'

# exclusive: the 3060 is lent to the mesh job (reasoner released, reloads after).
# offload:   a smaller GPU (the 1660) streams DiT layers from RAM; slower, experimental.
# cpu:       no GPU; very slow fallback for testing.
COMPUTE_MODES = ('exclusive', 'offload', 'cpu')
DTYPES = ('float16', 'float32')
OCTREE_RESOLUTIONS = (256, 384, 512)
BACKGROUND = ('auto', 'remove', 'keep')
DEFAULTS = {'seed': 1234, 'steps': 30, 'guidance': 5.0, 'octree_resolution': 256,
            'face_limit': 40000, 'remove_background': 'auto'}
BOUNDS = {'seed': (0, 2**31 - 1), 'steps': (5, 100), 'guidance': (1.0, 15.0),
          'face_limit': (2000, 400000), 'longest_side_mm': (5, 2000)}
# Free VRAM wanted before starting; Tencent lists ~10 GB for shape generation.
FREE_MIB = {'exclusive': 10240, 'offload': 2560}
MESH_CHUNKS = {'exclusive': 8000, 'offload': 4000, 'cpu': 8000}


# ---- Hunyuan3D-2mv: multi-view shape model (Tencent-Hunyuan/Hunyuan3D-2, hy3dgen) ----------------
# The default mesh model from 2026-12-01. One safetensors file holds the DiT, the shape VAE and the
# DINOv2 image encoder, so nothing else is fetched at load time.
MV_ROOT = SHARED_DATA / 'models' / 'hunyuan3d-2mv'
MV_REPO = 'tencent/Hunyuan3D-2mv'
MV_REVISION = '3a761b539b29fe4ff64714813aa9560fd66f5de0'
MV_SOURCE_COMMIT = 'f8db63096c8282cb27354314d896feba5ba6ff8a'       # Tencent-Hunyuan/Hunyuan3D-2 (hy3dgen)
MV_SOURCE_ROOT = MV_ROOT / 'src' / ('hy3dgen-' + MV_SOURCE_COMMIT[:12])  # holds the hy3dgen package
MV_PROFILE = MV_ROOT / 'profile.json'
MV_VIEWS = ('front', 'left', 'back', 'right')   # the model's view order; left shows the subject's left side
MV_VARIANTS = {
    'standard': {'subfolder': 'hunyuan3d-dit-v2-mv', 'bytes': 4928151562, 'config_bytes': 1608,
                 'sha256': 'd36f5881bcdc56726b73e517cd444c13c60732431622da7268145355c8d38e9c',
                 'steps': 50, 'flashvdm': False, 'label': 'Standard: best quality (50 steps with guidance)'},
    'fast': {'subfolder': 'hunyuan3d-dit-v2-mv-fast', 'bytes': 4930777530, 'config_bytes': 1633,
             'sha256': 'dcd6e2716ff13f2de1e4480bcfe779f330f6494af6f1bedbd4f1e503f198e785',
             'steps': 30, 'flashvdm': False, 'label': 'Fast: guidance-distilled, about twice as fast'},
    'turbo': {'subfolder': 'hunyuan3d-dit-v2-mv-turbo', 'bytes': 4930777530, 'config_bytes': 1667,
              'sha256': '172d7a989b99f66af760da0080d8c6f6350c72609536cf0c55b87a4afa574e45',
              'steps': 5, 'flashvdm': True, 'label': 'Turbo: 5 steps with FlashVDM decoding, fastest'},
}
MESH_MODELS = ('hunyuan3d-2mv', 'hunyuan3d-2.1')
# The 2mv checkpoint (4.9 GB fp16) needs far less memory than 2.1 (7.4 GB).
MV_FREE_MIB = {'exclusive': 7168, 'offload': 3584}
MV_MESH_CHUNKS = {'exclusive': 20000, 'offload': 8000, 'cpu': 8000}


def mv_files(variant='standard'):
    """(weights, config) of one 2mv variant, as installed by its setup."""
    folder = MV_ROOT / MV_VARIANTS[variant]['subfolder']
    return folder / 'model.fp16.safetensors', folder / 'config.yaml'


def _display_path(path):
    """Cache storage may be outside the application after profile separation."""
    path = Path(path)
    if path.is_relative_to(ROOT):
        return path.relative_to(ROOT).as_posix()
    if path.is_relative_to(SHARED_DATA):
        return 'shared/' + path.relative_to(SHARED_DATA).as_posix()
    return str(path)


def mv_readiness(variant='standard'):
    """Report missing local 2mv pieces without hashing the 4.9 GB weights each time."""
    if variant not in MV_VARIANTS:
        return {'ready': False, 'reason': 'mesh_mv_variant must be standard, fast or turbo.'}
    weights, config = mv_files(variant)
    missing = []
    for label, path in (('model weights', weights), ('model config', config), ('Hunyuan3D venv', VENV_PYTHON),
                        ('hy3dgen source', MV_SOURCE_ROOT / 'hy3dgen' / 'shapegen' / 'pipelines.py'),
                        ('background-removal weights', U2NET_FILE), ('setup profile', MV_PROFILE), ('worker', WORKER)):
        if not path.is_file():
            missing.append(f'{label} ({_display_path(path)})')
    if missing:
        return {'ready': False, 'reason': f'Hunyuan3D-2mv ({variant}) is not set up: missing ' + ', '.join(missing)
                + '. Download it on the Models page (Hunyuan3D-2mv) or run the Models page Hunyuan3D-2mv setup once; '
                  'inference never downloads.'}
    try:
        profile = json.loads(MV_PROFILE.read_text('utf8'))
        entry = (profile.get('variants') or {}).get(variant) or {}
        stat = weights.stat()
        if (entry.get('bytes') != stat.st_size or entry.get('mtime_ns') != stat.st_mtime_ns
                or entry.get('sha256') != MV_VARIANTS[variant]['sha256']
                or profile.get('source_commit') != MV_SOURCE_COMMIT):
            return {'ready': False, 'reason': f'Hunyuan3D-2mv ({variant}) files changed since setup verified them; '
                                              'download it again on the Models page.'}
    except (OSError, ValueError, AttributeError) as exc:
        return {'ready': False, 'reason': 'Hunyuan3D-2mv setup profile is unreadable: ' + str(exc)[:200]}
    return {'ready': True, 'family': '2mv', 'variant': variant, 'checkpoint_sha256': entry['sha256'],
            'config_sha256': entry.get('config_sha256'), 'source_commit': MV_SOURCE_COMMIT, 'revision': MV_REVISION}


def multiview_ready():
    """Whether any 2mv variant is set up (cheap: file stats and a small JSON read)."""
    return any(mv_readiness(variant)['ready'] for variant in MV_VARIANTS)


def multiview_selected(settings=None):
    """Whether design_generate_mesh would use Hunyuan3D-2mv with these settings (default: the owner's saved
    settings): the model and variant chosen on the Images page when set up, or 2mv as the only model set up."""
    if settings is None:
        from . import config
        try:
            settings = config.DEFAULTS | config.read_json(config.DATA / 'settings.json', {})
        except (OSError, ValueError, TypeError):
            settings = dict(config.DEFAULTS)
    try:
        return mesh_model(settings)['family'] == '2mv'
    except (RuntimeError, ValueError):
        return False


def mesh_ready():
    return readiness()['ready'] or multiview_ready()


def mesh_model(settings):
    """The shape model a job uses: the selected one when it is set up, otherwise the other installed one.

    Returns {'family': '2mv'|'2.1', 'variant', 'status', 'checkpoint', 'config'} plus fallback_reason
    when the selected model is not set up. Raises when neither model is ready.
    """
    chosen = settings.get('mesh_model', 'hunyuan3d-2mv')
    variant = settings.get('mesh_mv_variant', 'standard')
    if chosen not in MESH_MODELS:
        raise ValueError('mesh_model must be hunyuan3d-2mv or hunyuan3d-2.1.')
    if variant not in MV_VARIANTS:
        raise ValueError('mesh_mv_variant must be standard, fast or turbo.')

    def multiview():
        status = mv_readiness(variant)
        weights, config = mv_files(variant)
        return {'family': '2mv', 'variant': variant, 'status': status,
                'checkpoint': str(weights), 'config': str(config)}

    def single():
        return {'family': '2.1', 'variant': None, 'status': readiness(),
                'checkpoint': str(CHECKPOINT), 'config': str(CONFIG)}
    first, second = (multiview, single) if chosen == 'hunyuan3d-2mv' else (single, multiview)
    selected = first()
    if selected['status']['ready']:
        return selected
    other = second()
    if other['status']['ready']:
        return dict(other, fallback_reason=selected['status']['reason'])
    raise RuntimeError(selected['status']['reason'])


def schema_fields():  # documentation copy; design_contract carries the live schema
    """JSON-schema fields merged into design_schema; descriptions are model guidance."""
    return {
        'seed': {'type': 'integer', 'minimum': BOUNDS['seed'][0], 'maximum': BOUNDS['seed'][1],
                 'description': 'Change the seed to get a different shape from the same image.'},
        'steps': {'type': 'integer', 'minimum': BOUNDS['steps'][0], 'maximum': BOUNDS['steps'][1],
                  'description': 'Diffusion steps (default 30); more is slower, not always better.'},
        'guidance': {'type': 'number', 'minimum': BOUNDS['guidance'][0], 'maximum': BOUNDS['guidance'][1],
                     'description': 'How closely the shape follows the image (default 5.0).'},
        'octree_resolution': {'enum': list(OCTREE_RESOLUTIONS),
                              'description': 'Surface extraction detail: 256 (default, fast), 384, 512 (slow).'},
        'face_limit': {'type': 'integer', 'minimum': BOUNDS['face_limit'][0], 'maximum': BOUNDS['face_limit'][1],
                       'description': 'Reduce the mesh to at most this many faces (default 40000).'},
        'remove_background': {'enum': list(BACKGROUND),
                              'description': 'auto removes the background unless the image already has transparency.'},
        'longest_side_mm': {'type': 'integer', 'minimum': BOUNDS['longest_side_mm'][0],
                            'maximum': BOUNDS['longest_side_mm'][1],
                            'description': 'Optional real size: scale so the longest side is this many millimetres.'},
    }


def owner_defaults(settings):
    """Generation defaults from the owner's mesh settings (GUI), bounded; invalid values are ignored."""
    options = dict(DEFAULTS)
    for key, name in (('steps', 'mesh_steps'), ('face_limit', 'mesh_face_limit')):
        value = settings.get(name)
        if type(value) is int and BOUNDS[key][0] <= value <= BOUNDS[key][1]:
            options[key] = value
    value = settings.get('mesh_guidance')
    if type(value) in (int, float) and math.isfinite(value) and BOUNDS['guidance'][0] <= value <= BOUNDS['guidance'][1]:
        options['guidance'] = float(value)
    if settings.get('mesh_octree_resolution') in OCTREE_RESOLUTIONS:
        options['octree_resolution'] = settings['mesh_octree_resolution']
    if settings.get('mesh_remove_background') in BACKGROUND:
        options['remove_background'] = settings['mesh_remove_background']
    return options


def clean_params(params, settings=None, family='2.1'):
    """Bounded generation options with defaults; unknown keys never reach the worker.

    settings supplies the owner's defaults; values the caller passes override them.
    """
    options = owner_defaults(settings) if settings else dict(DEFAULTS)
    if family == '2mv':
        default = MV_VARIANTS.get((settings or {}).get('mesh_mv_variant', 'standard'), MV_VARIANTS['standard'])['flashvdm']
        value = (settings or {}).get('mesh_flashvdm')
        options['flashvdm'] = value if type(value) is bool else default
    for key in ('seed', 'steps', 'face_limit', 'longest_side_mm'):
        if key in params:
            value = params[key]
            low, high = BOUNDS[key]
            if type(value) is not int or not low <= value <= high:
                raise ValueError(f'{key} must be an integer from {low} to {high}.')
            options[key] = value
    if 'guidance' in params:
        value = params['guidance']
        if type(value) not in (int, float) or not math.isfinite(value) or not \
                BOUNDS['guidance'][0] <= value <= BOUNDS['guidance'][1]:
            raise ValueError('guidance must be a number from 1 to 15.')
        options['guidance'] = float(value)
    if 'octree_resolution' in params:
        if params['octree_resolution'] not in OCTREE_RESOLUTIONS:
            raise ValueError('octree_resolution must be 256, 384 or 512.')
        options['octree_resolution'] = params['octree_resolution']
    if 'remove_background' in params:
        if params['remove_background'] not in BACKGROUND:
            raise ValueError('remove_background must be auto, remove or keep.')
        options['remove_background'] = params['remove_background']
    return options


def compute_plan(settings, family='2.1'):
    """Resolve mode, GPU selector and dtype from saved settings (defaults: 3060 exclusive)."""
    mode = settings.get('mesh_compute_mode', 'exclusive')
    if mode not in COMPUTE_MODES:
        raise ValueError('mesh_compute_mode must be exclusive, offload or cpu.')
    if mode == 'cpu':
        selector = 'cpu'
    else:
        fallback = settings.get('reasoning_gpu_device' if mode == 'exclusive' else 'image_gpu_device', 'auto')
        selector = settings.get('mesh_gpu_device') or fallback or 'auto'
        if selector == 'cpu':
            raise ValueError('A GPU mesh mode needs a GPU; choose mesh_compute_mode=cpu for CPU.')
    dtype = 'float32' if mode == 'cpu' else settings.get('mesh_dtype', 'float16')
    if dtype not in DTYPES:
        raise ValueError('mesh_dtype must be float16 or float32.')
    chunks, free = (MV_MESH_CHUNKS, MV_FREE_MIB) if family == '2mv' else (MESH_CHUNKS, FREE_MIB)
    return {'mode': mode, 'gpu_selector': selector, 'dtype': dtype,
            'num_chunks': chunks[mode], 'free_mib': free.get(mode, 0),
            'cpu_threads': int(settings.get('mesh_cpu_threads', 16))}


def readiness():
    """Report missing local pieces without hashing the 7 GB checkpoint each time."""
    missing = []
    for label, path in (('model checkpoint', CHECKPOINT), ('model config', CONFIG),
                        ('Hunyuan3D venv', VENV_PYTHON), ('hy3dshape source', SOURCE_ROOT / 'hy3dshape' / 'pipelines.py'),
                        ('background-removal weights', U2NET_FILE), ('setup profile', PROFILE), ('worker', WORKER)):
        if not path.is_file():
            missing.append(f'{label} ({_display_path(path)})')
    if missing:
        return {'ready': False, 'reason': 'Hunyuan3D is not set up: missing ' + ', '.join(missing)
                + '. Run the Models page Hunyuan3D setup once; inference never downloads.'}
    try:
        profile = json.loads(PROFILE.read_text('utf8'))
        stat = CHECKPOINT.stat()
        if (profile.get('checkpoint_bytes') != stat.st_size or profile.get('checkpoint_mtime_ns') != stat.st_mtime_ns
                or profile.get('source_commit') != SOURCE_COMMIT):
            return {'ready': False, 'reason': 'Hunyuan3D files changed since setup verified them; rerun the setup script.'}
    except (OSError, ValueError) as exc:
        return {'ready': False, 'reason': 'Hunyuan3D setup profile is unreadable: ' + str(exc)[:200]}
    return {'ready': True, 'checkpoint_sha256': profile.get('checkpoint_sha256'),
            'config_sha256': profile.get('config_sha256'), 'source_commit': SOURCE_COMMIT}
