"""Isolated Dory 2.0 runtime. No fallback, model conversion or network lookup."""
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import sys
from .routing_effort import bounded_routine_effort

from .cache import CacheMissing, is_dory_q4_model
from .config import (SHARED_DATA, DORY_DRAFT_TOKENS_DEFAULT, validate_dory_draft_tokens,
                     validate_dory_loops, validate_dory_self_draft, validate_dory_lookup_draft,
                     DORY_LANES_DEFAULT, DORY_LOOKAHEAD_DEFAULT, validate_dory_q4_lanes,
                     validate_dory_lane_count, validate_dory_lookahead, validate_dory_plain_q4,
                     DORY_DRAFT_WINDOW_MAX_DEFAULT, validate_dory_adaptive_draft, validate_dory_draft_window_max,
                     DORY_PARALLEL_WINDOW_DEFAULT, validate_dory_parallel_draft, validate_dory_parallel_window,
                     validate_dory_draft_modes)

COMMIT = 'c7a2009584dce855eb7dece379010e89f1ceb521'
ROOT = SHARED_DATA / 'runtime' / 'dory2'
SERVER_SCRIPT = Path(__file__).resolve().parents[1] / 'tools' / 'dory_strata' / 'server.py'
BACKEND = 'strata-dory-llama'
NATIVE_BACKEND = 'strata-dory-cuda'
_CUDA_DEPS = ('cublas64_12.dll', 'cublasLt64_12.dll')


def pass_loops(setting, *, thinking, effort, routine, routine_effort):
    """Use the existing host phase classification, never prompt contents."""
    setting = validate_dory_loops(setting)
    if setting != 'auto':
        return setting
    if routine and routine_effort != 'inherit':
        effort = bounded_routine_effort(effort, routine_effort)
    if not thinking or effort in ('off', 'none'):
        return 1
    return 2 if effort in ('low', 'medium') else 4


def _terminal():
    from .strata_runtime import ROOT as alternative, VERSION
    return alternative / 'strata' / ('source-' + VERSION) / 'terminal'


def hybrid_available():
    return (sys.platform == 'win32' and SERVER_SCRIPT.is_file()
            and (ROOT / 'strata' / 'dory_strata.dll').is_file()
            and (ROOT / 'strata' / 'manifest.json').is_file() and _terminal().is_dir())


def native_available():
    """Fast offline inventory. Verify the actual CUDA binaries only at load."""
    return (sys.platform == 'win32' and SERVER_SCRIPT.is_file() and _terminal().is_dir()
            and (ROOT / 'native' / 'dory_cuda.dll').is_file()
            and (ROOT / 'native' / 'manifest.json').is_file()
            and all((ROOT / COMMIT[:7] / name).is_file() for name in (*_CUDA_DEPS, 'manifest.json')))


@lru_cache(maxsize=64)
def _digest(path, size, modified, changed):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _verify(directory, required, *, commit=None, required_only=False):
    receipt = json.loads((directory / 'manifest.json').read_text(encoding='utf-8-sig'))
    if commit and receipt.get('commit') != commit:
        raise ValueError('Dory build revision mismatch')
    files = receipt['files']
    if not isinstance(files, dict) or not set(required).issubset(files):
        raise ValueError('Incomplete Dory build receipt')
    for name in (required if required_only else files):
        expected = files[name]
        if Path(name).name != name:
            raise ValueError('Invalid Dory build receipt')
        path = directory / name
        stat = path.stat()
        if _digest(path, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns) != expected.lower():
            raise ValueError(f'Dory file changed: {name}')


def runtime_files(engine='auto', *, verify=True):
    if engine in ('strata', 'strata_dory') and sys.platform != 'win32':
        raise CacheMissing('The custom Dory Strata engines are packaged for Windows x64 only. '
                           'Select an installed standard runtime on this platform.')
    folder = ROOT / COMMIT[:7]
    if engine == 'strata_dory':
        if not native_available():
            raise CacheMissing('The local Dory CUDA engine or its cuBLAS libraries are missing.')
        if verify:
            try:
                from . import strata_runtime
                strata_runtime.runtime_files()
                _verify(ROOT / 'native', ['dory_cuda.dll'])
                # Only cuBLAS is shared with the llama.cpp build.
                _verify(folder, _CUDA_DEPS, commit=COMMIT, required_only=True)
            except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
                raise CacheMissing(f'Local Dory CUDA verification failed: {exc}') from exc
        return Path(sys.executable)
    native = folder / ('llama-server.exe' if sys.platform == 'win32' else 'llama-server')
    if not native.is_file() or not (folder / 'manifest.json').is_file():
        raise CacheMissing('Dory 2.0 requires its local llama.cpp build. Run scripts/build_dory_llama.py.')
    if engine not in ('auto', 'strata'):
        raise ValueError('Unsupported Dory runtime')
    try:
        if verify:
            _verify(folder, [native.name], commit=COMMIT)
        if engine == 'strata':
            if not hybrid_available():
                raise CacheMissing('The local Dory Strata backend is missing.')
            if verify:
                from . import strata_runtime
                strata_runtime.runtime_files()
                _verify(ROOT / 'strata', ['dory_strata.dll'])
            return Path(sys.executable)
        return native
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise CacheMissing(f'Local Dory runtime verification failed: {exc}') from exc


def kv_type(context, *, native=False):
    # Preserve independent attention history for each loop. At 98,304
    # tokens this cuts the four-loop KV allocation from 5760 to 3060 MiB.
    return 'q8_0' if native or context >= 65536 else 'f16'


def native_args(loops, context):
    if validate_dory_loops(loops) == 'auto':
        raise ValueError('Resolve the loop count before launching Dory')
    kv = kv_type(context)
    return ['--jinja', '--reasoning-format', 'deepseek', '--override-kv',
            f'dory2.num_loops=int:{loops}', '--cache-type-k', kv, '--cache-type-v', kv,
            '-b', '512', '-ub', '512'] + (['--flash-attn', 'on'] if kv == 'q8_0' else [])


def hybrid_launch(executable, model, *, port, context, gpu, threads, threads_batch, loops, alias, secret, env,
                  prompt_cache=False, native=False, self_draft=False, draft_tokens=DORY_DRAFT_TOKENS_DEFAULT,
                  adaptive_draft=False, draft_window_max=DORY_DRAFT_WINDOW_MAX_DEFAULT,
                  parallel_draft=False, parallel_window=DORY_PARALLEL_WINDOW_DEFAULT, lookup_draft=False,
                  q4_lanes=False, lanes=DORY_LANES_DEFAULT, lookahead=DORY_LOOKAHEAD_DEFAULT, plain_q4=False):
    from .alternative_runtime import RuntimeLaunch
    adaptive = validate_dory_loops(loops) == 'auto'
    if native and not gpu:
        raise ValueError('Dory CUDA requires a reasoning GPU.')
    if validate_dory_self_draft(self_draft) and not native:
        raise ValueError('Self-draft requires Dory CUDA.')
    q4_lanes = validate_dory_q4_lanes(q4_lanes)
    plain_q4 = validate_dory_plain_q4(plain_q4)
    if native and is_dory_q4_model(alias):
        plain_q4 = not q4_lanes
    lanes = validate_dory_lane_count(lanes)
    lookahead = validate_dory_lookahead(lookahead)
    if q4_lanes and not native:
        raise ValueError('Shared Q4 lanes require Dory CUDA.')
    if plain_q4 and not native:
        raise ValueError('Plain Q4 requires Dory CUDA.')
    lookup_draft = validate_dory_lookup_draft(lookup_draft)
    if lookup_draft and not native:
        raise ValueError('Lookup Drafting requires Dory CUDA.')
    adaptive_draft = validate_dory_adaptive_draft(adaptive_draft)
    draft_window_max = validate_dory_draft_window_max(draft_window_max)
    parallel_draft = validate_dory_parallel_draft(parallel_draft)
    parallel_window = validate_dory_parallel_window(parallel_window)
    validate_dory_draft_modes(adaptive_draft, parallel_draft, lookup=lookup_draft, self_draft=self_draft,
                             q4_lanes=q4_lanes, plain_q4=plain_q4)
    if parallel_draft and not native:
        raise ValueError("Parallel drafting requires Dory CUDA.")
    if adaptive_draft and not native:
        raise ValueError('Adaptive Draft Window requires Dory CUDA.')
    self_draft = self_draft and loops != 1
    env = {k: v for k, v in env.items()
           if not k.upper().startswith(('STRATA_', 'PYTHON', 'LLAMA_ARG_', 'HF_', 'HUGGING_FACE_'))}
    env.update(STRATA_API_KEY=secret, STRATA_NO_UPDATE_CHECK='1', HF_HUB_OFFLINE='1',
               TRANSFORMERS_OFFLINE='1')
    command = [str(executable), '-I', '-B', str(SERVER_SCRIPT), '--terminal', str(_terminal()),
               '--bin', str(ROOT / COMMIT[:7]), '--model', str(model), '--alias', alias,
               '--port', str(port), '--ctx-size', str(context), '--loops', str(4 if adaptive else loops),
               '--threads', str(threads), '--threads-batch', str(threads_batch), '--kv-type', kv_type(context, native=native)]
    if native:
        command.append('--native')
    if adaptive:
        command.append('--adaptive')
    if q4_lanes:
        command.extend(['--q4-lanes', '--lanes', str(lanes), '--lookahead', str(lookahead)])
    if plain_q4:
        # Kept for saved launch compatibility: selects Q4 weights, with
        # optional LookupDraft below.
        command.append('--plain-q4')
    if lookup_draft:
        command.extend(['--lookup-draft', '--draft-tokens', str(validate_dory_draft_tokens(draft_tokens))])
    if self_draft:
        command.extend(['--self-draft', '--draft-tokens', str(validate_dory_draft_tokens(draft_tokens))])
        if adaptive_draft:
            command.extend(['--adaptive-draft', '--draft-window-max', str(draft_window_max)])
        if parallel_draft:
            command.extend(['--parallel-draft', '--parallel-window', str(parallel_window)])
    if prompt_cache:
        command.append('--prompt-cache')
    if not gpu:
        command.append('--cpu')
    return RuntimeLaunch(tuple(command), env, ROOT / ('native' if native else 'strata'), f'http://127.0.0.1:{port}', '/health')


def validate_health(health, *, context, alias, loops, prompt_cache=None, native=False, self_draft=False,
                    draft_tokens=DORY_DRAFT_TOKENS_DEFAULT, adaptive_draft=False,
                    draft_window_max=DORY_DRAFT_WINDOW_MAX_DEFAULT,
                    parallel_draft=False, parallel_window=DORY_PARALLEL_WINDOW_DEFAULT, lookup_draft=False,
                    q4_lanes=False, lanes=DORY_LANES_DEFAULT, lookahead=DORY_LOOKAHEAD_DEFAULT, plain_q4=False):
    q4_lanes = validate_dory_q4_lanes(q4_lanes)
    plain_q4 = validate_dory_plain_q4(plain_q4)
    if native and is_dory_q4_model(alias):
        plain_q4 = not q4_lanes
    lanes = validate_dory_lane_count(lanes)
    lookahead = validate_dory_lookahead(lookahead)
    if q4_lanes and not native:
        raise ValueError('Shared Q4 lanes require Dory CUDA.')
    if plain_q4 and not native:
        raise ValueError('Plain Q4 requires Dory CUDA.')
    lookup_draft = validate_dory_lookup_draft(lookup_draft)
    validate_dory_draft_modes(adaptive_draft, parallel_draft, lookup=lookup_draft, self_draft=self_draft,
                             q4_lanes=q4_lanes, plain_q4=plain_q4)
    if lookup_draft and not native:
        raise ValueError('Lookup Drafting requires Dory CUDA.')
    expected = dict(service='strata', api_key=True, loaded=True, model=alias, max_context=context,
                    images=False, family='dory2', loops=4 if loops == 'auto' else loops,
                    adaptive=loops == 'auto', backend=NATIVE_BACKEND if native else BACKEND,
                    kv_type=kv_type(context, native=native), kv_mode='per_loop')
    if native:
        drafting = validate_dory_self_draft(self_draft) and loops != 1
        expected.update(device='cuda', self_draft=drafting,
                        draft_tokens=validate_dory_draft_tokens(draft_tokens) if drafting or lookup_draft else 0)
        if q4_lanes or 'q4_lanes' in health:
            expected.update(q4_lanes=q4_lanes, lanes=lanes if q4_lanes else 0,
                            lookahead=lookahead if q4_lanes else 0)
        if plain_q4 or 'plain_q4' in health:
            expected['plain_q4'] = plain_q4
        if q4_lanes or plain_q4 or 'weight_format' in health:
            expected['weight_format'] = ('q4_k_m' if is_dory_q4_model(alias) else
                                         'q4_0-derived' if q4_lanes or plain_q4 else 'q8_0')
        if q4_lanes:
            effective = health.get('effective_lookahead', lookahead if lookahead <= 16 else None)
            if (type(effective) is not int or not 1 <= effective <= lookahead
                    or lanes * (effective + 1) > 512
                    or lookahead <= 16 and effective != lookahead):
                raise ValueError('Unexpected Dory fitted lookahead; rebuild the engine for wider windows.')
        # Existing workers remain usable when lookup drafting is off.
        if lookup_draft or 'lookup_draft' in health:
            expected['lookup_draft'] = lookup_draft
        parallel = validate_dory_parallel_draft(parallel_draft) and drafting
        if parallel or "parallel_draft" in health or "parallel_window" in health:
            expected.update(parallel_draft=parallel,
                            parallel_window=validate_dory_parallel_window(parallel_window) if parallel else 0)
        window = validate_dory_adaptive_draft(adaptive_draft) and drafting
        # Old fixed-path workers did not advertise these fields. Adaptive
        # requests must explicitly match the new worker's effective controls.
        if window or 'adaptive_draft' in health or 'draft_window_max' in health:
            expected.update(adaptive_draft=window,
                            draft_window_max=validate_dory_draft_window_max(draft_window_max) if window else 0)
    if prompt_cache is not None:
        expected['prompt_cache'] = prompt_cache
    for field, value in expected.items():
        if type(health.get(field)) != type(value) or health[field] != value:
            raise ValueError(f'Unexpected Dory server identity or configuration ({field})')
