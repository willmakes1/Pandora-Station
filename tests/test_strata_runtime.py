"""Cached bytes, launch boundaries and proxy intent; no model/GPU is started."""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from unittest.mock import Mock, patch

import pytest

from pandora import strata_runtime as runtime
from pandora import alternative_runtime
from pandora.cache import CacheMissing, SPECS
from pandora.cached_llama import CachedLlamaClient, CachedLlamaServer
from pandora.owned_process import OwnedProcessJob


def test_cleanup_retries_transient_lock_but_reports_persistent_failure(monkeypatch):
    directory = Mock()
    directory.cleanup.side_effect = [PermissionError('native log still closing'), None]
    monkeypatch.setattr(runtime.time, 'sleep', lambda seconds: None)
    runtime.cleanup_directory(directory)
    assert directory.cleanup.call_count == 2
    directory.cleanup.side_effect = PermissionError('persistent lock')
    with pytest.raises(PermissionError, match='persistent'):
        runtime.cleanup_directory(directory, timeout=0)


@pytest.mark.skipif(os.name != 'nt', reason='Windows job lifetime contract')
def test_owned_job_waits_for_child_file_handles_before_cleanup(tmp_path):
    held = tmp_path / 'held.log'
    ready = tmp_path / 'ready'
    child_code = (f'import time; from pathlib import Path; f=open({str(held)!r}, "wb"); '
                  f'f.write(b"held"); f.flush(); Path({str(ready)!r}).touch(); time.sleep(30)')
    parent_code = ('import sys, subprocess, time; sys.stdin.read(1); '
        f'subprocess.Popen([sys.executable, "-c", {child_code!r}]); time.sleep(30)')
    process = subprocess.Popen([sys.executable, '-c', parent_code], stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    job = OwnedProcessJob(process)
    try:
        process.stdin.write(b'1')
        process.stdin.flush()
        deadline = time.monotonic() + 5
        while not ready.exists() and time.monotonic() < deadline:
            time.sleep(.02)
        assert ready.exists(), 'Child fixture never acquired its file handle.'
        job.close(wait_timeout=5)
        process.wait(timeout=5)
        held.unlink()  # Would fail on Windows if the child still owned the log.
        assert not held.exists() and job.handle is None
    finally:
        job.close()
        if process.poll() is None:
            process.kill()
        process.wait(timeout=5)
        process.stdin.close()


def receipt(folder, filename, content):
    path = folder / filename
    path.write_text(json.dumps(content), encoding='utf8')
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inventory(folder, names):
    files = {}
    for name in names:
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(('fixture ' + name).encode())
        files[name] = {'size': path.stat().st_size, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
    return files


def test_program_verifies_receipt_and_cached_hash_then_rejects_changed_bytes(tmp_path, monkeypatch):
    folder = tmp_path / 'strata' / runtime.VERSION
    files = inventory(folder, ['strata.exe', 'strata-vision.exe', 'strata-q4-lite.exe'])
    digest = receipt(folder, 'verified-program.json', dict(version=runtime.VERSION,
        engine_version=runtime.ENGINE_VERSION, source_commit=runtime.SOURCE_COMMIT,
        archive_sha256=runtime.ARCHIVE_SHA256, files=files))
    monkeypatch.setattr(runtime, 'PROGRAM_RECEIPT_SHA256', digest)
    monkeypatch.setattr(runtime, '_verify_source', lambda source: source / 'terminal/serve/server.py')
    sha, reads = alternative_runtime._sha, []
    def counted(path):
        reads.append(Path(path).name)
        return sha(path)
    monkeypatch.setattr(alternative_runtime, '_sha', counted)
    assert runtime.runtime_files(root=tmp_path) == folder / 'strata.exe'
    assert runtime.runtime_files(root=tmp_path) == folder / 'strata.exe'
    assert reads.count('strata.exe') == 1
    (folder / 'strata.exe').write_bytes(b'changed runtime')
    with pytest.raises(CacheMissing):
        runtime.runtime_files(root=tmp_path)


def test_source_verification_finds_installed_git_when_ide_path_omits_it(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime.shutil, 'which', lambda name: None)
    for name in ('ProgramW6432', 'ProgramFiles', 'ProgramFiles(x86)', 'LOCALAPPDATA'):
        monkeypatch.delenv(name, raising=False)
    git = tmp_path / 'Git/cmd/git.exe'
    git.parent.mkdir(parents=True)
    git.write_bytes(b'fixture')
    monkeypatch.setenv('ProgramFiles', str(tmp_path))
    calls = []
    def run(command, **kwargs):
        calls.append(command)
        return runtime.SOURCE_COMMIT + '\n'
    monkeypatch.setattr(runtime.subprocess, 'check_output', run)
    assert runtime._git(tmp_path, 'rev-parse', 'HEAD').strip() == runtime.SOURCE_COMMIT
    assert calls == [[str(git.resolve()), '-C', str(tmp_path), 'rev-parse', 'HEAD']]


def test_missing_git_remains_an_actionable_verification_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime.shutil, 'which', lambda name: None)
    for name in ('ProgramW6432', 'ProgramFiles', 'ProgramFiles(x86)', 'LOCALAPPDATA'):
        monkeypatch.delenv(name, raising=False)
    marker = dict(version=runtime.VERSION, engine_version=runtime.ENGINE_VERSION,
                  source_commit=runtime.SOURCE_COMMIT, archive_sha256=runtime.ARCHIVE_SHA256, files={})
    monkeypatch.setattr(runtime, '_receipt', lambda *args: marker)
    monkeypatch.setattr(runtime, '_inventory', lambda *args: None)
    with pytest.raises(CacheMissing, match='Git was not found.*no download was attempted'):
        runtime.runtime_files(root=tmp_path)


def test_derived_inventory_is_receipt_bound_and_rejects_missing_or_changed_input(tmp_path, monkeypatch):
    names = ['trunk40.gguf', 'expert-profile.bin', 'pack/native_experts.txt', 'pack/index.txt',
             'pack/dense.bin', 'pack/tokenizer/tokenizer.json']
    files = inventory(tmp_path, names)
    digest = receipt(tmp_path, 'derived-receipt.json', dict(source_commit=runtime.SOURCE_COMMIT,
        source_model=runtime.MODEL_ID, source_revision=SPECS[runtime.MODEL_ID].revision, files=files))
    monkeypatch.setattr(runtime, 'DERIVED_RECEIPT_SHA256', digest)
    assert runtime.derived_files(folder=tmp_path) == tmp_path
    (tmp_path / 'pack/dense.bin').unlink()
    with pytest.raises(CacheMissing, match='no conversion or download'):
        runtime.derived_files(folder=tmp_path)


def test_manifest_cannot_escape_local_cache(tmp_path):
    outside = tmp_path / 'outside.exe'
    outside.write_bytes(b'x')
    child = tmp_path / 'child'
    child.mkdir()
    with pytest.raises(ValueError, match='escaped'):
        runtime._inside(child, '../outside.exe')


def test_health_checks_applied_model_context_vision_and_authentication():
    health = dict(max_context=65536, model=runtime.MODEL_ID, family='qwen4',
                  images=True, api_key=True, loaded=True, service='strata')
    runtime.validate_health(health, context=65536, alias=runtime.MODEL_ID)
    for change in ({'max_context': 4096}, {'images': False}, {'api_key': False}, {'model': 'other'}):
        with pytest.raises(ValueError, match='unexpected'):
            runtime.validate_health(dict(health, **change), context=65536, alias=runtime.MODEL_ID)


def test_source_checks_revision_dirty_files_and_added_imports(tmp_path, monkeypatch):
    files = inventory(tmp_path, ['terminal/serve/server.py'])
    monkeypatch.setattr(runtime, '_tracked_source', lambda source: tuple(files))
    monkeypatch.setattr(runtime, '_git', lambda *args: runtime.SOURCE_COMMIT)
    checks = []
    monkeypatch.setattr(runtime, '_source_clean', lambda source, fingerprint: checks.append(fingerprint))
    runtime._verify_source(tmp_path)
    assert checks and checks[0][0][0] == 'terminal/serve/server.py'
    (tmp_path / 'terminal/injected.py').write_text('import os')
    with pytest.raises(ValueError, match='Unreviewed'):
        runtime._verify_source(tmp_path)
    monkeypatch.setattr(runtime, '_git', lambda *args: 'different commit')
    with pytest.raises(ValueError, match='revision'):
        runtime._verify_source(tmp_path)


@pytest.fixture
def launch_inputs(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime, 'ROOT', tmp_path / 'runtime')
    monkeypatch.setattr(runtime, 'SHARED_DATA', tmp_path)
    monkeypatch.setattr('pandora.gpu_devices.gpu_inventory', lambda: [])
    monkeypatch.setattr(runtime, 'parallel_agent_draft', lambda pack: pack, raising=False)
    folder = tmp_path / 'runtime/strata' / runtime.VERSION
    inventory(folder, ['strata.exe', 'strata-vision.exe'])
    cache = tmp_path / 'models'
    model_dir, projector_dir = cache / runtime.MODEL_ID, cache / runtime.PROJECTOR_ID
    inventory(model_dir, SPECS[runtime.MODEL_ID].required)
    inventory(projector_dir, SPECS[runtime.PROJECTOR_ID].required)
    monkeypatch.setattr(runtime, 'runtime_files', lambda: folder / 'strata.exe')
    monkeypatch.setattr(runtime, 'derived_files', lambda: tmp_path / 'derived')
    inventory(tmp_path / 'derived', ['trunk40.gguf'])
    monkeypatch.setattr(runtime.ModelCache, 'resolve', lambda self, name: cache / name)
    return dict(executable=folder / 'strata.exe', model_path=model_dir / SPECS[runtime.MODEL_ID].required[0],
        projector=projector_dir / SPECS[runtime.PROJECTOR_ID].required[0], port=32112, context=65536,
        run_directory=tmp_path, secret='private-runtime-key-never-in-command',
        env={'CUDA_VISIBLE_DEVICES': 'GPU-selected', 'STRATA_MCP': 'bad', 'STRATA_SPEC': '99',
             'LLAMA_ARG_TOOLS': 'all', 'PYTHONPATH': 'unreviewed', 'LLAMA_API_KEY': 'inherited'})


def test_iq4_launch_selects_matching_ple_and_pack_and_rejects_original(launch_inputs, monkeypatch, tmp_path):
    from pandora.cache import QWEN4_IQ4_XS_ID as model
    base = tmp_path / 'models' / model
    inventory(base, SPECS[model].required)
    derived = tmp_path / 'derived-iq'
    inventory(derived, ['trunk40.gguf'])
    lookup = Mock(return_value=derived)
    monkeypatch.setattr(runtime, 'derived_files', lookup)
    with pytest.raises(ValueError, match='matching cached'):
        runtime.build_launch(**launch_inputs, alias=model)
    launch_inputs['model_path'] = base / SPECS[model].required[0]
    runtime.build_launch(**launch_inputs, alias=model)
    lookup.assert_called_once_with(model)
    cfg = json.loads((tmp_path/'strata-config.json').read_text())
    args = cfg['args']
    assert '--kv-grow' not in args
    assert args[args.index('--ple-gguf')+1] == str(base / SPECS[model].required[1])
    assert cfg['vision']['model'] == str(derived / 'trunk40.gguf')


def test_parallel_engine_launch_with_independent_vision(launch_inputs, monkeypatch, tmp_path):
    monkeypatch.setattr(sys, 'platform', 'win32')
    model = runtime.QWEN4_IQ4_XS_ID
    base = tmp_path / 'models' / model
    inventory(base, SPECS[model].required)
    launch_inputs.update(model_path=base / SPECS[model].required[0], context=98304)
    monkeypatch.setattr(runtime, 'derived_files', lambda _: tmp_path / 'derived')
    exe, pack = tmp_path / 'parallel' / 'strata.exe', tmp_path / 'dflash2.pack'
    monkeypatch.setattr(runtime, 'parallel_files', lambda: (exe, pack))
    monkeypatch.setattr(runtime, 'draft_vocabulary', lambda: tmp_path / 'vocab.bin')
    monkeypatch.setattr(runtime, '_ranked_cache', lambda *_: tmp_path / 'ranks.bin')
    call = lambda **opts: alternative_runtime.build_launch(
        'strata', **launch_inputs, alias=model, strata_dflash2=True, **opts)
    call()
    cfg = json.loads((tmp_path/'strata-config.json').read_text())
    args = cfg['args']
    assert cfg['exe'] == str(exe) and cfg['drafting'] == 'dflash2'
    assert cfg['vision']['model'] == str(tmp_path / 'derived' / 'trunk40.gguf')
    assert '--mtp' not in args and '--expert-cache-device1' not in args
    for key, expected in [('--draft-model', str(pack)), ('--draft-fallback', 'none'),
                          ('--spec', '6'), ('--draft-conf', '0.35'), ('--lookup-chain', '2'),
                          ('--max-context', '98304'), ('--kv', 'int8')]:
        assert args.count(key) == 1 and args[args.index(key) + 1] == expected
    assert '--kv-grow' in args and cfg['env']['STRATA_ROUTE_TAIL_SKIP'] == '0'
    assert cfg['env']['STRATA_DF_PLE'] == '1'
    with pytest.raises(alternative_runtime.RuntimeUnsupported):
        call(mtp_enabled=True)
    with pytest.raises(alternative_runtime.RuntimeUnsupported):
        call(helper_gpu_device='auto')
    monkeypatch.setattr(runtime, 'draft_vocabulary', lambda: None)
    with pytest.raises(CacheMissing):
        call()


@pytest.mark.parametrize('component', ['verified', 'absent', 'unsupported', 'unknown_gpu', 'changed'])
def test_ordinary_parallel_uses_verified_optimized_worker_without_lanes(launch_inputs, monkeypatch, tmp_path, component):
    monkeypatch.setattr(sys, 'platform', 'win32')
    model = runtime.QWEN4_IQ4_XS_ID
    base = tmp_path / 'models' / model
    inventory(base, SPECS[model].required)
    launch_inputs.update(model_path=base / SPECS[model].required[0], context=98304)
    launch_inputs['env'].update(PANDORA_QWEN_LANES='512', PANDORA_QWEN_LANES_V2='1',
                                PANDORA_QWEN_LANES_V3='1', STRATA_RTX30_Q4_TREE='1')
    monkeypatch.setattr(runtime, 'derived_files', lambda _: tmp_path / 'derived')
    stock, pack = tmp_path / 'stock' / 'strata.exe', tmp_path / 'dflash2.pack'
    monkeypatch.setattr(runtime, 'parallel_files', lambda: (stock, pack))
    monkeypatch.setattr(runtime, 'draft_vocabulary', lambda: tmp_path / 'vocab.bin')
    monkeypatch.setattr(runtime, '_ranked_cache', lambda *_: None)
    capability = '8.9' if component == 'unsupported' else '8.6'
    devices = [] if component == 'unknown_gpu' else [dict(uuid='GPU-selected', compute_capability=capability)]
    monkeypatch.setattr('pandora.gpu_devices.gpu_inventory', lambda: devices)
    monkeypatch.setattr(runtime, 'SHARED_LANES_V3_PIN', tmp_path / 'optimized.json')
    worker = runtime.shared_lanes_path(3)
    if component != 'absent':
        worker.parent.mkdir(parents=True)
        worker.write_bytes(b'changed' if component in ('changed', 'unsupported', 'unknown_gpu') else b'native')
        runtime.SHARED_LANES_V3_PIN.write_text(json.dumps(dict(
            version=3, commit=runtime.SHARED_LANES_COMMIT, rows=runtime.SHARED_LANES_SPEC,
            size=6, sha256=hashlib.sha256(b'native').hexdigest())))
    agent_pack = tmp_path / 'agent-dflash2.pack'
    select_draft = Mock(return_value=agent_pack)
    monkeypatch.setattr(runtime, 'parallel_agent_draft', select_draft)
    call = lambda: alternative_runtime.build_launch(
        'strata', **launch_inputs, alias=model, strata_dflash2=True, strata_shared_lanes=False)
    if component == 'changed':
        with pytest.raises(ValueError, match='verification failed'):
            call()
        select_draft.assert_not_called()
        return
    launch = call()
    cfg = json.loads((tmp_path / 'strata-config.json').read_text())
    optimized = component == 'verified'
    expected_pack = agent_pack if optimized else pack
    assert Path(cfg['exe']) == (worker.resolve() if optimized else stock)
    assert cfg['dflash2']['pack'] == str(expected_pack)
    assert str(stock.parent) in cfg['lib_dirs']
    assert cfg['vision']['model'] == str(tmp_path / 'derived' / 'trunk40.gguf')
    for key, expected in [('--draft-model', str(expected_pack)), ('--spec', '6'), ('--draft-conf', '0.35'),
                          ('--lookup-chain', '2'), ('--max-context', '98304'), ('--kv', 'int8')]:
        assert cfg['args'].count(key) == 1 and cfg['args'][cfg['args'].index(key) + 1] == expected
    assert '--draft-cap' not in cfg['args'] and '--mtp' not in cfg['args']
    assert not any(k.startswith('PANDORA_QWEN_LANES') for env in (launch.env, cfg['env']) for k in env)
    assert 'STRATA_RTX30_Q4_TREE' not in cfg['env'] and 'STRATA_RTX30_Q4_TREE' not in launch.env
    if optimized:
        select_draft.assert_called_once_with(pack)
        assert {k: cfg['env'][k] for k in runtime.parallel_core_env()} == runtime.parallel_core_env()
    else:
        select_draft.assert_not_called()
        assert not set(runtime.parallel_core_env()).intersection(cfg['env'])


def test_shared_lanes_selects_separate_verified_worker_and_bounds(launch_inputs, monkeypatch, tmp_path):
    monkeypatch.setattr(sys, 'platform', 'win32')
    model = runtime.QWEN4_IQ4_XS_ID
    base = tmp_path / 'models' / model
    inventory(base, SPECS[model].required)
    launch_inputs.update(model_path=base / SPECS[model].required[0], context=98304)
    launch_inputs['env']['PANDORA_QWEN_LANES'] = '2048'
    launch_inputs['env']['PANDORA_QWEN_LANES_V3'] = '1'
    monkeypatch.setattr(runtime, 'derived_files', lambda _: tmp_path / 'derived')
    stock = tmp_path / 'stock' / 'strata.exe'
    monkeypatch.setattr(runtime, 'parallel_files', lambda: (stock, tmp_path / 'dflash2.pack'))
    monkeypatch.setattr(runtime, 'draft_vocabulary', lambda: tmp_path / 'vocab.bin')
    monkeypatch.setattr(runtime, '_ranked_cache', lambda *_: None)
    monkeypatch.setattr('pandora.gpu_devices.gpu_inventory',
                        lambda: [dict(uuid='GPU-selected', compute_capability='8.6')])
    monkeypatch.setattr(runtime, 'ROOT', tmp_path)
    monkeypatch.setattr(runtime, 'SHARED_LANES_PIN', tmp_path / 'pin.json')
    worker = runtime.shared_lanes_path()
    with pytest.raises(CacheMissing):
        runtime.shared_lanes_files()
    worker.parent.mkdir(parents=True)
    worker.write_bytes(b'native')
    runtime.SHARED_LANES_PIN.write_text(json.dumps(dict(commit=runtime.SHARED_LANES_COMMIT,
        size=6, rows=runtime.SHARED_LANES_SPEC, sha256=hashlib.sha256(b'native').hexdigest())))
    for budget in (1, 16, 512):
        launch = alternative_runtime.build_launch('strata', **launch_inputs, alias=model,
            strata_dflash2=True, strata_shared_lanes=True, strata_lane_budget=budget)
        cfg = json.loads((tmp_path/'strata-config.json').read_text())
        assert Path(cfg['exe']) == worker and str(stock.parent) in cfg['lib_dirs']
        assert cfg['env']['PANDORA_QWEN_LANES'] == str(budget)
        assert cfg['env']['STRATA_RTX30_Q4_EXACT'] == '1'
        assert 'PANDORA_QWEN_LANES' not in launch.env
        assert 'PANDORA_QWEN_LANES_V3' not in launch.env
        assert 'PANDORA_QWEN_LANES_V3' not in cfg['env']
        assert cfg['args'][cfg['args'].index('--spec')+1] == str(runtime.SHARED_LANES_SPEC)
        assert '--lookup-chain' not in cfg['args'] and '--mtp' not in cfg['args']
        assert cfg['args'][cfg['args'].index('--max-context')+1] == '98304'
    worker.write_bytes(b'unsafe')
    with pytest.raises(ValueError, match='verification failed'):
        runtime.shared_lanes_files()
    monkeypatch.setattr(runtime, 'SHARED_LANES_V3_PIN', tmp_path / 'v3.json')
    v3 = runtime.shared_lanes_path(3)
    v3.parent.mkdir(parents=True)
    v3.write_bytes(b'worker3')
    runtime.SHARED_LANES_V3_PIN.write_text(json.dumps(dict(
        version=3, commit=runtime.SHARED_LANES_COMMIT, size=7, rows=runtime.SHARED_LANES_SPEC,
        sha256=hashlib.sha256(v3.read_bytes()).hexdigest())))
    launch = alternative_runtime.build_launch('strata', **launch_inputs, alias=model,
        strata_dflash2=True, strata_shared_lanes=True, strata_lane_version=3, strata_lane_budget=16)
    cfg = json.loads((tmp_path/'strata-config.json').read_text())
    assert Path(cfg['exe']) == v3 and cfg['env']['PANDORA_QWEN_LANES_V3'] == '1'
    assert cfg['env']['PANDORA_QWEN_LANES_V2'] == '1' and cfg['env']['STRATA_DF2_KV_FUSE'] == '1'
    assert {k: cfg['env'][k] for k in ('STRATA_POOL_DEP', 'STRATA_FUSE_HITS', 'STRATA_SM86_Q8_PAIR')} == dict(STRATA_POOL_DEP='1', STRATA_FUSE_HITS='1', STRATA_SM86_Q8_PAIR='1')
    assert cfg['env']['STRATA_VERIFY_DIRECT_ROWS'] == '1'
    assert cfg['env']['STRATA_VERIFY_SPLIT_PLE'] == '1'
    assert cfg['args'][cfg['args'].index('--max-context')+1] == '98304'
    assert 'PANDORA_QWEN_LANES_V3' not in launch.env


def test_shared_lanes_activation_requires_correct_budget_and_sampling(tmp_path):
    log = tmp_path / 'engine.log'
    metrics = {'engine': {'drafting': 'dflash2'}}
    log.write_text('strata serve: DFlash2 drafter on (pack); no MTP layer is loaded\n'
                   f'strata serve: Pandora Shared Lanes v1 budget=512 rows={runtime.SHARED_LANES_SPEC} target-sampling=depth\n')
    runtime.validate_parallel_start(metrics, log, budget=512)
    with pytest.raises(ValueError, match='confirm'):
        runtime.validate_parallel_start(metrics, log, budget=16)
    with pytest.raises(ValueError, match='confirm'):
        runtime.validate_parallel_start(metrics, log, budget=512, version=2)
    log.write_text('strata serve: DFlash2 drafter on (pack); no MTP layer is loaded\n'
                   f'strata serve: Pandora Shared Lanes v2 budget=32 rows={runtime.SHARED_LANES_SPEC} target-sampling=probability\n')
    runtime.validate_parallel_start(metrics, log, budget=32, version=2)
    with pytest.raises(ValueError, match='confirm'):
        runtime.validate_parallel_start(metrics, log, budget=32, version=3)
    log.write_text(log.read_text().replace('v2 budget', 'v3 budget'))
    runtime.validate_parallel_start(metrics, log, budget=32, version=3)
    with pytest.raises(ValueError, match='confirm'):
        runtime.validate_parallel_start(metrics, log, budget=32)


def test_qwen_lanes_versions_use_distinct_pins_and_workers(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime, 'ROOT', tmp_path)
    monkeypatch.setattr(runtime, 'SHARED_LANES_PIN', tmp_path / 'one.json')
    monkeypatch.setattr(runtime, 'SHARED_LANES_V2_PIN', tmp_path / 'two.json')
    monkeypatch.setattr(runtime, 'SHARED_LANES_V3_PIN', tmp_path / 'three.json')
    for version, pin in enumerate((runtime.SHARED_LANES_PIN, runtime.SHARED_LANES_V2_PIN, runtime.SHARED_LANES_V3_PIN), 1):
        worker = runtime.shared_lanes_path(version)
        worker.parent.mkdir(parents=True)
        data = bytes([version])
        worker.write_bytes(data)
        pin.write_text(json.dumps(dict(version=version, commit=runtime.SHARED_LANES_COMMIT, size=len(data),
                                       rows=runtime.SHARED_LANES_SPEC, sha256=hashlib.sha256(data).hexdigest())))
        assert runtime.shared_lanes_files(version=version)[0] == worker.resolve()
    runtime.SHARED_LANES_V3_PIN.write_bytes(runtime.SHARED_LANES_V2_PIN.read_bytes())
    with pytest.raises(ValueError, match='verification failed'):
        runtime.shared_lanes_files(version=3)
    runtime.SHARED_LANES_V2_PIN.write_bytes(runtime.SHARED_LANES_PIN.read_bytes())
    with pytest.raises(ValueError, match='verification failed'):
        runtime.shared_lanes_files(version=2)
    assert runtime.shared_lanes_files()[0] == runtime.shared_lanes_path().resolve()


def test_parallel_worker_activation_requires_runtime_and_native_confirmation(tmp_path):
    log = tmp_path / 'engine.log'
    metrics = {'engine': {'drafting': 'dflash2', 'drafting_note': ''}}
    log.write_text('strata generate: --draft dflash2\n')
    with pytest.raises(ValueError):
        runtime.validate_parallel_start(metrics, log)
    log.write_text('strata serve: DFlash2 drafter on (pack); no MTP layer is loaded (--draft-fallback none)\n')
    runtime.validate_parallel_start(metrics, log)
    for result in ({}, {'engine': {'drafting': 'mtp'}},
                   {'engine': {'drafting': 'dflash2', 'drafting_note': 'disabled'}}):
        with pytest.raises(ValueError):
            runtime.validate_parallel_start(result, log)
    with pytest.raises(CacheMissing):
        runtime.parallel_files(folder=tmp_path)


def test_parallel_trial_switch_restores_standard_preferences(monkeypatch):
    from pandora.cached_llama import cached_runtime_options
    from pandora.trial_models import selected_profile
    monkeypatch.setattr(sys, 'platform', 'win32')
    model = runtime.QWEN4_IQ4_XS_ID
    settings = dict(agent_model=model, agent_qwen4_engine='strata', agent_context=98304,
                    agent_model_engines={model: 'strata'}, agent_strata_qwen4_mtp=True,
                    agent_strata_qwen4_dflash2=True, agent_qwen4_mtp_depth=2,
                    agent_strata_helper_gpu_device='auto', agent_strata_prompt_cache=True)
    profile = selected_profile(settings, model)
    opts = cached_runtime_options(profile)
    assert opts['strata_dflash2'] and not opts['mtp_enabled'] and opts['helper_gpu_device'] == 'cpu'
    assert 'mtp_depth' not in opts and opts['prompt_cache']
    standard = cached_runtime_options(dict(profile, agent_strata_qwen4_dflash2=False))
    assert standard['mtp_enabled'] and standard['mtp_depth'] == 2 and standard['helper_gpu_device'] == 'auto'
    assert 'strata_dflash2' not in standard
    assert not cached_runtime_options(selected_profile(settings, model, engine='llama_cpp_qwen4')).get('strata_dflash2')
    assert not cached_runtime_options(dict(settings, agent_model=runtime.MODEL_ID)).get('strata_dflash2')
    monkeypatch.setattr(sys, 'platform', 'linux')
    assert not cached_runtime_options(settings).get('strata_dflash2')


def test_ranked_cache_preserves_context_and_strict_routing(launch_inputs, monkeypatch, tmp_path):
    import hashlib
    from pandora import gpu_devices
    model = runtime.QWEN4_IQ4_XS_ID
    base = tmp_path / 'models' / model
    inventory(base, SPECS[model].required)
    monkeypatch.setattr(runtime, 'derived_files', lambda _: tmp_path / 'derived')
    monkeypatch.setattr(runtime, 'ROOT', tmp_path / 'runtime')
    profile = runtime.ROOT / 'strata' / 'qwen4_strp_ranks.bin'
    device = dict(uuid='GPU-selected', compute_capability='8.6', total_mib=12288)
    monkeypatch.setattr(gpu_devices, 'gpu_inventory', lambda: [device])
    check = lambda **plan: runtime._ranked_cache(device['uuid'], model, 98304, plan)
    assert check() is None
    profile.write_bytes(b'x' * 81944)
    assert check() is None
    monkeypatch.setattr(runtime, 'QWEN4_RANKS_SHA256', hashlib.sha256(profile.read_bytes()).hexdigest())
    assert check(helper='GPU-other') is None
    assert check(shared_vision=True) is None
    assert runtime._ranked_cache(device['uuid'], model, 32768, {}) is None
    assert runtime._ranked_cache(device['uuid'], runtime.MODEL_ID, 98304, {}) is None
    assert runtime._ranked_cache('GPU-other', model, 98304, {}) is None
    launch_inputs.update(model_path=base / SPECS[model].required[0], context=98304)
    runtime.build_launch(**launch_inputs, alias=model)
    cfg = json.loads((tmp_path/'strata-config.json').read_text())
    args = cfg['args']
    assert args[args.index('--max-context')+1] == '98304'
    assert args[args.index('--expert-profile')+1] == str(profile.resolve())
    assert '--kv-grow' in args and '--mtp' not in args
    assert cfg['env']['STRATA_KV_GROW_INIT'] == '32768'
    assert cfg['env']['STRATA_ROUTE_TAIL_SKIP'] == '0'
    assert cfg['env']['STRATA_GRAPH_PRIO'] == '1'
    device['compute_capability'] = '8.9'
    assert check() is None


@pytest.mark.parametrize('depth', [1, 2, 3])
def test_strata_mtp_uses_verified_draft_and_counts_anchor(launch_inputs, tmp_path, monkeypatch, depth):
    source = tmp_path / 'models' / runtime.MTP_ID
    inventory(source, SPECS[runtime.MTP_ID].required)
    pack = tmp_path / 'draft'
    monkeypatch.setattr(runtime, 'mtp_files', lambda: pack)
    opts = dict(launch_inputs, alias=runtime.MODEL_ID, mtp_enabled=True,
                mtp=source / SPECS[runtime.MTP_ID].required[0], mtp_depth=depth)
    alternative_runtime.build_launch('strata', **opts)
    cfg = json.loads((tmp_path / 'strata-config.json').read_text())
    args = cfg['args']
    assert args.count('--spec') == args.count('--mtp') == 1
    assert args[args.index('--spec') + 1] == str(depth + 1)
    assert args[args.index('--mtp') + 1] == str(pack)
    assert cfg['drafting'] == 'mtp' and '--coupled-draft' in args
    assert cfg['env']['STRATA_ROUTE_TAIL_SKIP'] == '0'
    for changes in ({'mtp_depth': 4}, {'mtp': opts['model_path']}, {'mtp_enabled': False}):
        with pytest.raises(ValueError):
            runtime.build_launch(**dict(opts, **changes))


def test_mtp_pack_rejects_implicit_vocabulary_or_changed_bytes(tmp_path, monkeypatch):
    from hashlib import sha256
    monkeypatch.setattr(runtime, 'MTP_PACK', {'dense.bin': {'size': 1, 'sha256': sha256(b'a').hexdigest()}})
    file = tmp_path / 'dense.bin'
    file.write_bytes(b'a')
    assert runtime.mtp_files(folder=tmp_path) == tmp_path.resolve()
    vocab = tmp_path / 'draft_vocab.bin'
    vocab.write_bytes(b'')
    with pytest.raises(runtime.CacheMissing):
        runtime.mtp_files(folder=tmp_path)
    vocab.unlink()
    file.write_bytes(b'bad')
    with pytest.raises(runtime.CacheMissing):
        runtime.mtp_files(folder=tmp_path)


def test_shortlist_is_draft_only_and_requires_the_pinned_bytes(tmp_path, monkeypatch):
    import hashlib
    monkeypatch.setattr(runtime, 'ROOT', tmp_path)
    assert runtime.draft_vocabulary() is None
    vocab = tmp_path / 'strata' / ('source-' + runtime.VERSION) / 'terminal/data/draft_vocab.bin'
    vocab.parent.mkdir(parents=True)
    vocab.write_bytes(b'approved shortlist')
    monkeypatch.setattr(runtime, 'MTP_VOCAB_SHA256', hashlib.sha256(vocab.read_bytes()).hexdigest())
    args = runtime.mtp_args(2, 'pack', vocab=runtime.draft_vocabulary())
    assert args[-2:] == ['--mtp-draft-vocab', str(vocab)]
    vocab.write_bytes(b'changed')
    with pytest.raises(ValueError, match='draft vocabulary'):
        runtime.draft_vocabulary()


def test_optional_gtx_reader_checks_card_and_installation(tmp_path, monkeypatch):
    from pandora import strata_vision
    import hashlib
    exe = tmp_path / runtime.VERSION / 'strata.exe'
    reader = tmp_path / 'gtx-reader-v1/strata-vision-gtx.exe'
    device = {'name': 'NVIDIA GeForce GTX 1660', 'compute_capability': '7.5'}
    assert strata_vision._gtx_reader(exe, device) is None
    reader.parent.mkdir()
    reader.write_bytes(b'local-reader')
    monkeypatch.setattr(strata_vision, 'GTX_READER_SHA256', hashlib.sha256(reader.read_bytes()).hexdigest())
    assert strata_vision._gtx_reader(exe, device) == reader
    assert strata_vision._gtx_reader(exe, dict(device, name='NVIDIA GeForce RTX 2060')) is None
    (reader.parent / 'unknown.dll').touch()
    assert strata_vision._gtx_reader(exe, device) is None
    (reader.parent / 'unknown.dll').unlink()
    reader.write_bytes(b'corrupt')
    assert strata_vision._gtx_reader(exe, device) is None


def test_strata_launch_forwards_custom_vision_budget(launch_inputs):
    alternative_runtime.build_launch('strata', **launch_inputs, alias=runtime.MODEL_ID,
                                     vision_min_tokens=512, vision_max_tokens=2048, strata_prefill=1024)
    cfg = json.loads((launch_inputs['run_directory'] / 'strata-config.json').read_text())
    assert (cfg['vision']['min_tokens'], cfg['vision']['max_tokens']) == (512, 2048)
    assert cfg['args'].count('--prefill') == 1
    assert cfg['args'][cfg['args'].index('--prefill') + 1] == '1024'


def test_launch_uses_private_local_auth_explicit_context_gpu_and_cpu_vision(launch_inputs):
    launch = runtime.build_launch(**launch_inputs)
    config = json.loads((launch_inputs['run_directory'] / 'strata-config.json').read_text())
    assert launch.endpoint == 'http://127.0.0.1:32112'
    assert launch.health_path == '/health' and '--offline' in launch.command
    assert launch_inputs['secret'] not in repr(launch.command) and launch_inputs['secret'] not in repr(config)
    assert launch.env['STRATA_API_KEY'] == launch_inputs['secret']
    assert config['mcp_servers'] == {} and 'before_load' not in config
    assert config['fit_max_tokens'] is False and config['parallel'] == 1
    assert config['reasoning_close_retry'] is True
    assert config['vision']['gpu'] is False and config['vision']['threads'] == 12
    assert config['vision']['min_tokens'] == 1024
    assert config['vision']['max_tokens'] == 1024
    assert config['env']['CUDA_VISIBLE_DEVICES'] == 'GPU-selected'
    assert config['args'][config['args'].index('--max-context') + 1] == '65536'
    assert config['args'][config['args'].index('--prefill') + 1] == '4096'
    assert config['args'][config['args'].index('--conversation-cache-mib') + 1] == '8192'
    assert config['args'][config['args'].index('--prompt-cache-every') + 1] == '1024'
    assert config['args'][config['args'].index('--spec') + 1] == '2'
    assert '--mtp' not in config['args'] and '--draft-model' not in config['args']
    assert not {'PYTHONPATH', 'LLAMA_API_KEY', 'STRATA_MCP', 'STRATA_SPEC', 'LLAMA_ARG_TOOLS'} & launch.env.keys()
    assert launch.env['HF_HUB_OFFLINE'] == launch.env['TRANSFORMERS_OFFLINE'] == '1'
    assert Path(launch.env['PYTHONPYCACHEPREFIX']).is_relative_to(launch_inputs['run_directory'])


def test_external_observer_launch_omits_unused_reader_preserving_engine(launch_inputs):
    alternative_runtime.build_launch('strata', **launch_inputs, alias=runtime.MODEL_ID)
    path = launch_inputs['run_directory'] / 'strata-config.json'
    normal = json.loads(path.read_text())
    launch = alternative_runtime.build_launch('strata', **launch_inputs, alias=runtime.MODEL_ID,
                                              native_vision_enabled=False)
    text = json.loads(path.read_text())
    assert 'vision' not in text
    assert text['args'] == normal['args']
    assert 'strata_vision_server.py' not in str(launch.command)
    health = {'max_context': 65536, 'model': runtime.MODEL_ID, 'family': 'qwen4',
              'images': False, 'api_key': True, 'loaded': True, 'service': 'strata'}
    runtime.validate_health(health, context=65536, alias=runtime.MODEL_ID, native_vision_enabled=False)
    with pytest.raises(ValueError):
        runtime.validate_health(dict(health, images=True), context=65536, alias=runtime.MODEL_ID,
                                native_vision_enabled=False)


@pytest.mark.parametrize('interval', ['0', '512', '1024', '16384', '65536'])
def test_checkpoint_override_is_explicit_without_changing_context_or_other_settings(launch_inputs, interval):
    runtime.build_launch(**launch_inputs)
    path = launch_inputs['run_directory'] / 'strata-config.json'
    baseline = json.loads(path.read_text())
    env = dict(launch_inputs['env'], **{runtime.PROMPT_CACHE_EVERY_ENV: interval})
    runtime.build_launch(**dict(launch_inputs, env=env))
    config = json.loads(path.read_text())
    index = config['args'].index('--prompt-cache-every') + 1
    assert config['args'][index] == interval
    config['args'][index] = baseline['args'][index]
    assert config == baseline


def test_helper_routes_core_and_reader_to_primary_with_fixed_headroom(launch_inputs, monkeypatch):
    import pandora.strata_gpu_plan as planner
    import pandora.strata_vision as vision
    monkeypatch.setattr(planner, 'helper_plan', lambda *a: {
        'primary': 'GPU-selected', 'helper': 'GPU-helper', 'helper_slots': 1200})
    monkeypatch.setattr(vision, 'build_vision_config', lambda *a, **k: {
        'gpu': True, 'elastic': False, 'env': {'CUDA_VISIBLE_DEVICES': 'GPU-selected'}})
    launch = runtime.build_launch(**launch_inputs, helper_gpu_device='auto', vision_gpu_device='GPU-selected')
    cfg = json.loads((launch_inputs['run_directory'] / 'strata-config.json').read_text())
    assert cfg['env']['CUDA_VISIBLE_DEVICES'] == launch.env['CUDA_VISIBLE_DEVICES'] == 'GPU-selected,GPU-helper'
    assert cfg['vision']['env']['CUDA_VISIBLE_DEVICES'] == 'GPU-selected'
    assert cfg['args'][cfg['args'].index('--expert-cache-device1') + 1] == '1200'
    assert cfg['args'][cfg['args'].index('--vram-reserve-mib') + 1] == '3072'
    assert '--remote-expert-opt' in cfg['args'] and '--layer-split' not in cfg['args']
    assert cfg['pandora_gpu_plan']['shared_vision'] is True
    assert any('strata_vision_server.py' in str(item) for item in launch.command)
    assert Path(launch.command[launch.command.index('--config') + 1]) == launch_inputs['run_directory'] / 'strata-config.json'
    assert cfg['reasoning_close_retry'] is True


@pytest.mark.parametrize('invalid', ['', '-1', '1.5', '512;command', '65537', '１２３', 512])
def test_invalid_checkpoint_override_fails_before_worker_preparation(launch_inputs, invalid):
    env = dict(launch_inputs['env'], **{runtime.PROMPT_CACHE_EVERY_ENV: invalid})
    with pytest.raises(ValueError, match=runtime.PROMPT_CACHE_EVERY_ENV):
        runtime.build_launch(**dict(launch_inputs, env=env))
    assert not (launch_inputs['run_directory'] / 'strata-config.json').exists()


def test_ordinary_launch_keeps_selected_checkpoint_default_after_override_removed(monkeypatch):
    monkeypatch.delenv(runtime.PROMPT_CACHE_EVERY_ENV, raising=False)
    assert runtime.prompt_cache_every() == runtime.DEFAULT_PROMPT_CACHE_EVERY == 1024
    monkeypatch.setenv(runtime.PROMPT_CACHE_EVERY_ENV, '16384')
    assert runtime.prompt_cache_every() == 16384
    assert runtime.prompt_cache_every({}) == 1024
    monkeypatch.delenv(runtime.PROMPT_CACHE_EVERY_ENV)
    assert runtime.prompt_cache_every() == 1024


@pytest.mark.parametrize('changes', [{'gpu': False}, {'mtp_enabled': True}, {'context': 131073},
    {'secret': 'short'}, {'env': {'CUDA_VISIBLE_DEVICES': '0,1'}}])
def test_unverified_launch_variants_fail_before_start(launch_inputs, changes):
    with pytest.raises((ValueError, alternative_runtime.RuntimeUnsupported)):
        runtime.build_launch(**dict(launch_inputs, **changes))


@pytest.mark.parametrize('method,args,kwargs', [
    ('stream_route', (['read_self'],), {}), ('stream_tool', ('read_self',), {'operation': 'skills', 'catalog': None, 'allow_reconsider': False}),
    ('stream_reply_fast', (), {}), ('stream_grounded_plan', (), {'catalog': {}, 'actions': None}),
    ('stream_requirements', (['read_self'],), {'quotes_only': True}),
    ('stream_draft_review', (2, 3), {}), ('stream_goal_assessment', (['continue'], ['e1']), {})])
def test_cached_strata_proxy_preserves_typed_intent_without_building_gbnf(tmp_path, method, args, kwargs):
    with patch('pandora.cached_llama.cached_models', return_value={}):
        client = CachedLlamaClient(CachedLlamaServer(), gpu=True, threads=8,
            model_id=runtime.MODEL_ID, runtime_engine='strata', context_size=65536)
    inner = Mock(last_metrics={'checked': True}, last_generation_text='typed', last_generation_id='generation')
    getattr(inner, method).return_value = iter(['typed result'])
    @contextmanager
    def connect(model, cancel):
        yield inner
    client._connect = connect
    cancel = threading.Event()
    assert list(getattr(client, method)(runtime.MODEL_ID, [], cancel, *args, **kwargs)) == ['typed result']
    getattr(inner, method).assert_called_once_with(runtime.MODEL_ID, [], cancel, *args, **kwargs)
    assert client.last_metrics == {'checked': True} and client.last_generation_id == 'generation'
    assert client._active_cancel is None


def _without_prompt_reuse_flags(config):
    args, kept, index = config['args'], [], 0
    while index < len(args):
        if args[index] in {'--conversation-cache-mib', '--prompt-cache', '--prompt-cache-every'}:
            index += 2
            continue
        kept.append(args[index])
        index += 1
    return dict(config, args=kept)


def test_prompt_reuse_off_passes_engine_off_switches_and_changes_nothing_else(launch_inputs):
    path = launch_inputs['run_directory'] / 'strata-config.json'
    runtime.build_launch(**dict(launch_inputs, prompt_cache=True))
    enabled = json.loads(path.read_text())
    runtime.build_launch(**dict(launch_inputs, prompt_cache=False))
    disabled = json.loads(path.read_text())
    on, off = enabled['args'], disabled['args']
    assert on[on.index('--conversation-cache-mib') + 1] == '8192' and '--prompt-cache' not in on
    assert on[on.index('--prompt-cache-every') + 1] == '1024'
    assert off[off.index('--conversation-cache-mib') + 1] == '0'
    assert off[off.index('--prompt-cache') + 1] == '0'
    assert off[off.index('--prompt-cache-every') + 1] == '0'
    assert _without_prompt_reuse_flags(disabled) == _without_prompt_reuse_flags(enabled)


@pytest.mark.parametrize('choice', [None, 0, 1, 'off'])
def test_prompt_reuse_choice_must_be_explicit_before_worker_preparation(launch_inputs, choice):
    with pytest.raises(ValueError, match='prompt reuse'):
        runtime.build_launch(**dict(launch_inputs, prompt_cache=choice))
    assert not (launch_inputs['run_directory'] / 'strata-config.json').exists()


def test_runtime_dispatch_forwards_prompt_reuse_choice(monkeypatch):
    launch = Mock(return_value='launch')
    monkeypatch.setattr(runtime, 'build_launch', launch)
    for choice in (False, True):
        assert alternative_runtime.build_launch('strata', 'strata.exe', 'model.gguf', port=1, context=4096,
            run_directory='run', secret='s' * 32, prompt_cache=choice) == 'launch'
        assert launch.call_args.kwargs['prompt_cache'] is choice
