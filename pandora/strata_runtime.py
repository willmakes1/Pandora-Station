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
from .config import (DATA, SHARED_DATA, STRATA_VISION_TOKEN_DEFAULT, QWEN4_MTP_DEPTH_DEFAULT, validate_qwen4_mtp_depth,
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


def validate_health(health, *, context, alias, native_vision_enabled=True):
    """A listening HTTP server alone does not prove the intended model loaded."""
    expected = {'max_context': context, 'model': alias, 'family': 'qwen4',
                'images': native_vision_enabled, 'api_key': True, 'loaded': True, 'service': 'strata'}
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


MTP_ID = 'qwen4-mtp-q8'
MTP_VOCAB_SHA256 = 'b1e1d3a7a9e4bf862dcd5923ce661fb59bbd07907e594df5cf86a62ac235cb91'
# terminal/tools/qwen4_mtp_rt.py --experts native, from our pinned Q8 sidecar.
# The embedding and full output projection are shared with the target.
MTP_PACK = {
    'dense.bin': {'size': 67713024, 'sha256': 'e2a8a5de2682c9b7f7f293745cd06058debab3c2e9807b6413d1a04ba646450d'},
    'dense.txt': {'size': 1660, 'sha256': 'e6be583a122872803dd3c02b476ca5a31de32e9c3a882c254b43a5d8830aad83'},
    'experts.bin': {'size': 855638016, 'sha256': '1a5c664e05796ecb46cf2dccf53f0c8b7725862798f740b88df5fae4ee9b067b'},
    'experts.txt': {'size': 93, 'sha256': 'a691c21d8f93d6a5474799799bcf17c1cfa7002dab09d00da1227d9b2cd9c8fc'},
}


def mtp_directory():
    return DERIVED.with_name('strata-qwen4-mtp-native')


def mtp_files(*, folder=None):
    path = Path(folder or mtp_directory())
    try:
        # Even a fifth file can affect decoding (implicit draft_vocab.bin).
        if {f.name for f in path.iterdir()} != set(MTP_PACK):
            raise ValueError('Unexpected Strata draft pack contents.')
        _inventory(path, MTP_PACK, set(MTP_PACK))
        return path.resolve(strict=True)
    except (OSError, ValueError) as exc:
        raise CacheMissing('Missing or changed local Strata Qwen4 draft pack. Run python scripts/prepare_strata_mtp.py '
                           'or turn off Strata MTP. No download was attempted.') from exc


def mtp_source():
    cache = ModelCache()
    return cache.resolve(MTP_ID) / SPECS[MTP_ID].required[0]


def mtp_args(depth, path, *, vocab=None):
    validate_qwen4_mtp_depth(depth)
    args = ['--mtp', str(path), '--spec-min-p', '0.5', '--coupled-draft']
    # Restrict only the draft projection. Every proposed token must still
    # match a sample from the full target vocabulary. Some portable runtime
    # installs omit the optional multilingual shortlist, so retain full MTP.
    if vocab is not None:
        args.extend(['--mtp-draft-vocab', str(vocab)])
    return args


def draft_vocabulary():
    from .alternative_runtime import _file_identity, _installed_sha
    vocab = ROOT / 'strata' / ('source-' + VERSION) / 'terminal/data/draft_vocab.bin'
    if vocab.is_file():
        if _installed_sha(str(vocab), _file_identity(vocab)) != MTP_VOCAB_SHA256:
            raise ValueError('The local Strata draft vocabulary differs from its verified copy.')
        return vocab
    return None


QWEN4_RANKS_SHA256 = '0e0001755c0483faeab341816dbc47e98e0cfc465b4e1d64530f6e43b8b5a628'
PARALLEL_VERSION = 'v0.2.34'
PARALLEL_ENGINE_VERSION = '0.1.84'
PARALLEL_RECEIPT_SHA256 = '485c70ef831670a4a4eab3f924a6d32260483ddf02483ce528369600270335c4'
PARALLEL_EXE_SHA256 = 'c538aaa12c02b4c9f2e015a61f38ab1a8fdf6cf5b03a5211bd5c7f73258efb86'
PARALLEL_PACK_SHA256 = 'f20f22aee50d2887aa8e9fbdb43b9f47f3df094962b5b437bb6a680899ecb6e6'
PARALLEL_SPEC = 6
PARALLEL_CONF = 0.35
PARALLEL_LOOKUP_CHAIN = 2
SHARED_LANES_SPEC = 16
SHARED_LANES_COMMIT = 'eb6613fa60b2cf8ce565bd240950988ff67baf22'
SHARED_LANES_PIN = Path(__file__).resolve().parents[1] / 'assets/runtime/qwen4-lanes-sm86.json'


def shared_lanes_supported(device):
    return sys.platform == 'win32' and bool(device) and device.get('compute_capability') == '8.6'


SHARED_LANES_V2_PIN = SHARED_LANES_PIN.with_name('qwen4-lanes-v2-sm86.json')
SHARED_LANES_V3_PIN = SHARED_LANES_PIN.with_name('qwen4-lanes-v3-sm86.json')


def shared_lanes_pin(version):
    from .config import validate_strata_lane_version
    return {1: SHARED_LANES_PIN, 2: SHARED_LANES_V2_PIN, 3: SHARED_LANES_V3_PIN}[validate_strata_lane_version(version)]


def parallel_core_env():
    """Exact acceleration paths; native guards retain unsupported-device fallbacks."""
    return dict(STRATA_POOL_DEP='1', STRATA_FUSE_HITS='1', STRATA_SM86_Q8_PAIR='1',
                STRATA_VERIFY_DIRECT_ROWS='1', STRATA_VERIFY_SPLIT_PLE='1')


def shared_lanes_env(version, budget):
    """Keep launched settings and exported workflow recipes in sync."""
    from .config import validate_strata_lane_version, validate_strata_lane_budget
    version = validate_strata_lane_version(version)
    env = dict(PANDORA_QWEN_LANES=str(validate_strata_lane_budget(budget)),
               STRATA_RTX30_Q4_EXACT='1', STRATA_RTX30_Q4_TREE='1')
    if version >= 2:
        env['PANDORA_QWEN_LANES_V2'] = '1'
    if version == 3:
        env.update(PANDORA_QWEN_LANES_V3='1', STRATA_DF2_KV_FUSE='1', STRATA_EXP_MODE='8',
                   **parallel_core_env())
    return env


def shared_lanes_path(version=1):
    from .config import validate_strata_lane_version
    return ROOT / 'strata' / f'qwen4-lanes-v{validate_strata_lane_version(version)}' / 'strata.exe'


def shared_lanes_files(*, version=1):
    """Only a separately pinned local build may supplement the stock engine."""
    exe = shared_lanes_path(version) if version != 1 else shared_lanes_path()
    folder = exe.parent
    if not folder.exists() and not folder.is_symlink():
        raise CacheMissing('Optional Shared Lanes component absent.')
    try:
        pin_file = shared_lanes_pin(version)
        pin = json.loads(pin_file.read_text(encoding='utf-8'))
        if (folder.resolve(strict=True) != folder.absolute() or set(folder.iterdir()) != {exe}
                or exe.is_symlink() or exe.stat().st_nlink != 1
                or pin.get('version', 1) != version or pin['commit'] != SHARED_LANES_COMMIT or pin['rows'] != SHARED_LANES_SPEC):
            raise ValueError('Unrecognized Shared Lanes component.')
        _inventory(folder, {exe.name: pin}, {exe.name})
        return exe.resolve(strict=True), pin['sha256']
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise ValueError('Shared Lanes verification failed. Disable Qwen acceleration or reinstall its local build.') from exc


def parallel_paths():
    """For diagnostics only. Launchers must use parallel_files()."""
    root = ROOT / 'strata' / 'qwen4-parallel-v1'
    return root / 'engine' / 'strata.exe', root / 'qwen4-dflash2.pack'


def coordinated_files(card):
    """Return only a verified compatible core explicitly advertising this feature."""
    if not shared_lanes_supported(card):
        raise CacheMissing('Coordinated prefetch requires Windows CUDA sm86.')
    worker, digest = shared_lanes_files(version=3)
    pin = json.loads(shared_lanes_pin(3).read_text(encoding='utf8'))
    if pin.get('sha256') != digest:
        raise ValueError('Qwen acceleration pin changed during verification.')
    capabilities = pin.get('capabilities', [])
    if not isinstance(capabilities, list) or 'coordinated_prefetch' not in capabilities:
        raise CacheMissing('This local Qwen acceleration worker does not support coordinated prefetch.')
    return worker, digest


def coordinated_request_probe(log):
    """Observe only this request's native activation marker, retaining no text."""
    log = Path(log)
    try:
        offset = log.stat().st_size
    except OSError:
        return lambda: False

    def observed():
        try:
            with log.open('rb') as stream:
                stream.seek(offset)
                # Activation is a request-start fact. A bounded read also keeps
                # unavailable or unexpectedly verbose logs out of inference.
                lines = stream.read(64 * 1024).splitlines()
            return b'strata coordinated: active' in (line.strip() for line in lines)
        except OSError:
            return False
    return observed


def parallel_files(*, folder=None):
    """Verify the complete isolated Windows CUDA component and Qwen4 drafter.

    The ordinary 'strata-engine' release has the same executable name but a
    different geometry. Only the pinned q4_lite build is compatible here.
    """
    base = Path(folder) if folder is not None else parallel_paths()[1].parent
    component = base / 'engine'
    pack = 'qwen4-dflash2.pack'
    receipt = 'engine-component.json'
    try:
        if base.resolve(strict=True) != base.absolute() or component.resolve(strict=True) != component.absolute():
            raise ValueError('Unexpected parallel cache link.')
        marker = _receipt(component, receipt, PARALLEL_RECEIPT_SHA256)
        if (marker['id'], marker['version'], marker['shape'], marker['variant']) != (
                'strata-q4-lite', PARALLEL_ENGINE_VERSION, 'q4_lite', 'cuda12'):
            raise ValueError('Expected the Qwen4 CUDA 12 component.')
        files = {f['path']: {'sha256': f['sha256'], 'size': f['bytes']} for f in marker['files']}
        if files['strata.exe']['sha256'] != PARALLEL_EXE_SHA256:
            raise ValueError('Unexpected Qwen4 executable.')
        _inventory(component, files, {'strata.exe', 'cudart64_12.dll', 'cublas64_12.dll', 'cublasLt64_12.dll'})
        if {p.relative_to(component).as_posix() for p in component.rglob('*') if p.is_file()} != set(files) | {receipt}:
            raise ValueError('Unexpected files in the parallel engine directory.')
        # Ignore Strata's mutable .ok shortcut when attesting the actual bytes.
        _inventory(base, {pack: {'size': 222655488, 'sha256': PARALLEL_PACK_SHA256}}, {pack})
        ok = base / (pack + '.ok')
        if ok.is_symlink() or (ok.exists() and (
                not ok.is_file() or ok.stat().st_nlink != 1 or ok.stat().st_size > 4096)):
            raise ValueError('Unexpected draft marker.')
        return _inside(component, 'strata.exe'), _inside(base, pack)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise CacheMissing('The local Qwen4 parallel engine is missing or changed. Disable Qwen acceleration '
                           'in Agent Config or run scripts/prepare_strata_parallel.py with verified local files.') from exc


PARALLEL_AGENT_SOURCE = 'dari-ai/Qwen4-35B-A3B-DFlash2-Agent'
PARALLEL_AGENT_REVISION = '3c4b6387b3e90fd0bf0cf4b1fbb0a6ae4d26d8f9'
PARALLEL_AGENT_PACK = {'size': 222655488, 'sha256': '4ef02f1339e2f248b48de1855f681a19e08db375939928b701462802c7aa31a7'}
PARALLEL_AGENT_INPUTS = {
    'model.safetensors': {'size': 790326328, 'sha256': 'c2f9f5cf51477acd210f79da64de2cba8053b784979bc8e3d4995cefc96e8b39'},
    'config.json': {'size': 2071, 'sha256': 'a4c2da2f9d899b8c67761200f10ec2bd51e571e10bd1734207c6fa411cdc1288'},
}


def parallel_agent_draft_path():
    return SHARED_DATA / 'models' / 'qwen4-dflash2-agent' / 'draft.pack'


def parallel_agent_draft(stock):
    """Use the prepared local agent drafter; absence keeps the original pack.

    Selection happens once at launch. An installed but changed pack fails
    verification. No network access, conversion or per-token check occurs here.
    """
    pack = parallel_agent_draft_path()
    if not pack.exists() and not pack.is_symlink():
        return stock
    try:
        if (pack.parent.resolve(strict=True) != pack.parent.absolute() or pack.is_symlink()
                or not pack.is_file() or pack.stat().st_nlink != 1):
            raise ValueError('Unexpected agent draft cache link.')
        _inventory(pack.parent, {pack.name: PARALLEL_AGENT_PACK}, {pack.name})
        return pack.resolve(strict=True)
    except (OSError, TypeError, ValueError) as exc:
        raise ValueError('Agent draft verification failed. Reinstall the prepared local pack, '
                         'or remove draft.pack to use the original drafter.') from exc


def parallel_args(pack, vocab, *, shared_lanes=False):
    if vocab is None:
        raise CacheMissing('The parallel engine requires the verified local Strata draft vocabulary.')
    return ['--spec', str(SHARED_LANES_SPEC if shared_lanes else PARALLEL_SPEC), '--draft', 'dflash2', '--draft-model', str(pack),
            '--draft-fallback', 'none', '--draft-tap', 'block-input', '--mtp-draft-vocab', str(vocab),
            '--draft-conf', str(PARALLEL_CONF), *(['--draft-cap', str(SHARED_LANES_SPEC)] if shared_lanes else
                                               ['--lookup-chain', str(PARALLEL_LOOKUP_CHAIN)])]


def validate_parallel_start(metrics, log, *, budget=None, version=1):
    """Once per worker. An engine can accept the flags and still disable drafting."""
    engine = metrics.get('engine') if isinstance(metrics, dict) else None
    with Path(log).open('rb') as f:
        lines = f.read(1024 * 1024).splitlines()
    if budget is not None:
        sampling = 'probability' if version in (2, 3) else 'depth'
        marker = f'strata serve: Pandora Shared Lanes v{version} budget={budget} rows={SHARED_LANES_SPEC} target-sampling={sampling}'
        if marker.encode('ascii') not in lines:
            raise ValueError('Strata did not confirm Shared Lanes. Start a new trial with Qwen acceleration.')
    if (not isinstance(engine, dict) or engine.get('drafting') != 'dflash2' or engine.get('drafting_note')
            or not any(line.startswith(b'strata serve: DFlash2 drafter on (') and
                       b'no MTP layer is loaded' in line for line in lines)):
        raise ValueError('Strata did not activate DFlash2. Disable Qwen acceleration to use the standard worker.')


def _ranked_cache(primary, model_id, context, plan):
    """Opt in with the pinned v0.2.34 STRP file. Never replace the derived pack.

    Rank affects initial residency only. The engine may reclaim expert slots
    for growing attention state. Shared allocations must stay fixed.
    """
    if (model_id != QWEN4_IQ4_XS_ID or context <= 32768
            or plan.get('helper') or plan.get('shared_vision')):
        return None
    from .gpu_devices import gpu_inventory
    folder = ROOT / 'strata'
    name = 'qwen4_strp_ranks.bin'
    if not (folder / name).is_file():
        return None
    try:
        _inventory(folder, {name: {'size': 81944, 'sha256': QWEN4_RANKS_SHA256}}, {name})
    except (OSError, ValueError):
        return None
    if any(card['uuid'].lower() == primary.lower() and card['compute_capability'] == '8.6'
           and 10240 <= card['total_mib'] <= 16384 for card in gpu_inventory()):
        return _inside(folder, name)
    return None


def build_launch(executable, model_path, *, port, context, run_directory, secret,
                 gpu=True, threads=8, threads_batch=12, projector=None, alias=MODEL_ID,
                 gpu_reserve_mib=1024, env=None, mtp_enabled=False, mtp=None, mtp_depth=QWEN4_MTP_DEPTH_DEFAULT,
                 vision_gpu_device='cpu', prompt_cache=True, strata_prefill=STRATA_PREFILL_DEFAULT,
                 vision_min_tokens=VISION_MIN_TOKENS, vision_max_tokens=VISION_MAX_TOKENS,
                 helper_gpu_device='cpu', helper_cache_mib=3072, strata_dflash2=False,
                 strata_shared_lanes=False, strata_lane_budget=16, strata_lane_version=1, strata_coordinated=False,
                 native_vision_enabled=True):
    """Prepare an authenticated offline server; caller cleans run_directory."""
    from .alternative_runtime import RuntimeLaunch, RuntimeUnsupported, _local_file
    if type(native_vision_enabled) is not bool:
        raise ValueError('Native vision enablement must be boolean.')
    if not gpu:
        raise RuntimeUnsupported('This verified Strata profile requires a CUDA GPU; select llama.cpp for CPU use.')
    if type(strata_dflash2) is not bool or (strata_dflash2 and (
            sys.platform != 'win32' or alias != QWEN4_IQ4_XS_ID or mtp_enabled or helper_gpu_device != 'cpu')):
        raise RuntimeUnsupported('DFlash2 needs Windows, Qwen4 IQ4_XS and one reasoning GPU without MTP.')
    from .config import validate_strata_shared_lanes, validate_strata_lane_budget, validate_strata_lane_version, validate_strata_coordinated
    validate_strata_coordinated(strata_coordinated)
    if validate_strata_shared_lanes(strata_shared_lanes):
        validate_strata_lane_budget(strata_lane_budget)
        validate_strata_lane_version(strata_lane_version)
        if not strata_dflash2:
            raise RuntimeUnsupported('Shared Lanes requires the Qwen4 parallel engine.')
    if type(mtp_enabled) is not bool or mtp_enabled != (mtp is not None):
        raise ValueError('Strata MTP requires explicit opt-in and the matching cached Qwen4 sidecar.')
    if mtp_enabled:
        validate_qwen4_mtp_depth(mtp_depth)
        if alias not in (MODEL_ID, QWEN4_IQ4_XS_ID) or _local_file(mtp, 'MTP') != mtp_source().resolve():
            raise ValueError('Strata MTP requires a matching Qwen4 target and cached draft weights.')
        draft = mtp_files()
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
    expected_projector = None
    if native_vision_enabled:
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
        if not k.upper().startswith(('LLAMA_ARG_', 'STRATA_', 'PANDORA_QWEN_LANES', 'PYTHON')) and k.upper() != 'LLAMA_API_KEY'}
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
        '--prefill', str(strata_prefill), '--max-context', str(context), '--kv', 'int8',
        '--ple-io', 'ram', '--pool-workers', str(threads), '--vram-reserve-mib', str(gpu_reserve_mib),
        *prompt_cache_args(prompt_cache, checkpoint_every)]
    coordinated_active = False
    if strata_dflash2:
        parallel_exe, pack = parallel_files()
        vocab = draft_vocabulary()
        stock_folder = parallel_exe.parent
        optimized_parallel = False
        from .gpu_devices import gpu_inventory
        card = next((c for c in gpu_inventory() if c['uuid'].lower() == selected_gpu.lower()), None)
        if strata_shared_lanes:
            if not shared_lanes_supported(card):
                raise RuntimeUnsupported('This Shared Lanes component requires Windows CUDA sm86.')
            parallel_exe, _ = shared_lanes_files(version=strata_lane_version) if strata_lane_version != 1 else shared_lanes_files()
        elif shared_lanes_supported(card):
            # Reuse the verified current worker's exact kernels with ordinary
            # DFlash2. A missing optional build falls back; changed bytes fail.
            try:
                parallel_exe, _ = shared_lanes_files(version=3)
                optimized_parallel = True
            except CacheMissing:
                pass
        if optimized_parallel or (strata_shared_lanes and strata_lane_version == 3):
            pack = parallel_agent_draft(pack)
        if strata_coordinated and optimized_parallel and not strata_shared_lanes:
            try:
                coordinated_worker, _ = coordinated_files(card)
            except CacheMissing:
                pass
            else:
                coordinated_active = coordinated_worker == parallel_exe
        args.extend(parallel_args(pack, vocab, shared_lanes=strata_shared_lanes))
    else:
        # Strata counts the anchor token in its verification window.
        args.extend(['--spec', str(1 + mtp_depth) if mtp_enabled else '2'])
    if mtp_enabled:
        args.extend(mtp_args(mtp_depth, draft, vocab=draft_vocabulary()))
    from .strata_vision import build_vision_config, vision_reserve_mib
    vision = build_vision_config(executable, derived / 'trunk40.gguf', expected_projector,
        threads_batch=threads_batch, vision_gpu_device=vision_gpu_device,
        reasoning_gpu_device=selected_gpu, allow_shared=True, qwen4_reader=True,
        vision_min_tokens=vision_min_tokens, vision_max_tokens=vision_max_tokens) if native_vision_enabled else {}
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
        **({'vision': vision} if native_vision_enabled else {})}
    ranked = _ranked_cache(selected_gpu, model_id, context, plan)
    if ranked:
        args[args.index('--expert-profile') + 1] = str(ranked)
        args.append('--kv-grow')
        config['env'].update(STRATA_KV_GROW_INIT='32768', STRATA_GRAPH_PRIO='1')
        plan['kv_initial_tokens'] = 32768
    if strata_dflash2:
        # Keep the original server, tokenizer and independent image reader.
        # The server rewrites unpinned draft flags using its own model defaults.
        if ranked:
            # Batch the proposal projections and fuse their postprocessing on
            # the measured Ampere path. No expert skipping or lower target precision.
            config['env'].update(STRATA_PLE_BATCH='1', STRATA_DF_PLE='1')
        if strata_shared_lanes:
            config['env'].update(shared_lanes_env(strata_lane_version, strata_lane_budget))
        elif optimized_parallel:
            config['env'].update(parallel_core_env())
        if coordinated_active:
            config['env']['STRATA_COORDINATED_PREFETCH'] = '1'
        config.update(exe=str(parallel_exe), cwd=str(parallel_exe.parent),
                      lib_dirs=list(dict.fromkeys([str(parallel_exe.parent), str(stock_folder), str(executable.parent)])),
                      drafting='dflash2', dflash2={'pack': str(pack), 'tap': 'block-input'},
                      user_args=['--spec', str(SHARED_LANES_SPEC if strata_shared_lanes else PARALLEL_SPEC),
                                 *(['--draft-cap', str(SHARED_LANES_SPEC)] if strata_shared_lanes else []),
                                 '--draft-conf', str(PARALLEL_CONF),
                                 '--mtp-draft-vocab', str(vocab)])
    elif mtp_enabled:
        config['drafting'] = 'mtp'
        config['env']['STRATA_SPEC_MIN_TEMP'] = '0.7'
    # Explicit launch state, independent of inherited shell feature switches.
    config['coordinated_prefetch'] = {'requested': strata_coordinated, 'eligible': coordinated_active}
    env.pop('STRATA_COORDINATED_PREFETCH', None)
    config_path = run_directory / 'strata-config.json'
    config_path.write_text(json.dumps(config, indent=2) + '\n', encoding='utf-8')
    source = executable.parent.parent / ('source-' + VERSION)
    command = (sys.executable, '-s', str(source / 'terminal/serve/server.py'), '--engine', 'strata',
        '--config', str(config_path), '--host', '127.0.0.1', '--port', str(port), '--offline', '--parallel', '1')
    if vision.get('gpu'):
        command = (sys.executable, '-s', str(Path(__file__).with_name('strata_vision_server.py')),
                   '--source-server', str(source / 'terminal/serve/server.py'), *command[3:])
    return RuntimeLaunch(command, environment, source / 'terminal', f'http://127.0.0.1:{port}', '/health')
