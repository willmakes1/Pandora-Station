"""Prepare Strata locally from already approved, verified Qwen4 GGUF files.

No download or model inference. Extra persistent disk use is 23,890,489,831
bytes plus small reports; allow at least 25 GB free. Run only after explicit
approval. A completed matching cache is verified and reused.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys


def digest(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def verify(path, expected):
    if not path.is_file() or path.stat().st_size != expected['size'] or digest(path) != expected['sha256']:
        raise ValueError('Prepared model differs from pinned output: ' + path.name)


def prepare(app_root):
    app_root = Path(app_root).resolve()
    sys.path.insert(0, str(app_root))
    from pandora.cache import ModelCache, SPECS
    from pandora import strata_runtime as runtime
    if not (app_root / 'assets/runtime/strata-derived-receipt.json').is_file():
        raise ValueError('This preparation tool is only for the clean portable installation, not the owner runtime.')
    runtime.runtime_files()  # Verifies software and public source; no launch.
    template = app_root / 'assets/runtime/strata-derived-receipt.json'
    if digest(template) != runtime.PORTABLE_DERIVED_RECEIPT_SHA256:
        raise ValueError('Portable derived-cache recipe differs from runtime pin')
    expected = json.loads(template.read_text(encoding='utf8'))
    target = app_root / 'user_data/models/strata-qwen4-derived'
    if target.exists():
        runtime.derived_files(folder=target)
        print('Existing derived Strata cache verified; no conversion.', flush=True)
        return
    cache = ModelCache()
    model = cache.resolve(runtime.MODEL_ID)
    cache.resolve(runtime.PROJECTOR_ID)
    spec = SPECS[runtime.MODEL_ID]
    for name, size, sha256 in spec.files:
        print('Verifying approved local shard: ' + name, flush=True)
        verify(model / name, {'size': size, 'sha256': sha256})
    needed = sum(row['size'] for row in expected['files'].values()) + 1024**3
    if shutil.disk_usage(app_root).free < needed:
        raise OSError('Preparing Strata needs at least 25 GB additional free disk space')
    source = app_root / 'user_data/runtime/alternative/strata/source-v0.2.26'
    pending = target.with_name(target.name + '.preparing')
    pending.mkdir(parents=True, exist_ok=True)
    trunk = pending / 'trunk40.gguf'
    # A verified completed trunk can survive interruption. Unexpected partial
    # bytes are replaced only within this dedicated preparation directory.
    trunk_expected = expected['files']['trunk40.gguf']
    trunk_valid = trunk.is_file() and trunk.stat().st_size == trunk_expected['size'] and digest(trunk) == trunk_expected['sha256']
    if not trunk_valid:
        subprocess.run([sys.executable, str(source / 'terminal/tools/qwen4_split_gguf.py'),
                        '--gguf', str(model / spec.required[0]), '--out', str(trunk)], check=True)
    verify(trunk, trunk_expected)
    subprocess.run([sys.executable, str(source / 'terminal/tools/iq_pack.py'), '--gguf', str(trunk),
                    '--out', str(pending / 'pack'), '--compat-bf16'], check=True)
    subprocess.run([sys.executable, str(source / 'terminal/tools/qwen4_neutral_profile.py'),
                    str(pending / 'expert-profile.bin')], check=True)
    for name, details in expected['files'].items():
        candidate = (pending / name).resolve()
        if not candidate.is_relative_to(pending.resolve()):
            raise ValueError('Escaped derived-cache output')
        verify(candidate, details)
    # Make the informational report portable too. No runtime decision depends
    # on a former owner's absolute path or any benchmark/expert trace.
    report = pending / 'pack/compat-bf16.json'
    if report.is_file():
        value = json.loads(report.read_text(encoding='utf8'))
        value['source'] = 'trunk40.gguf'
        report.write_text(json.dumps(value, indent=2) + '\n', encoding='utf8')
    shutil.copyfile(template, pending / 'derived-receipt.json')
    pending.rename(target)
    runtime.derived_files(folder=target)
    print('Strata prepared and verified locally. No model inference or downloads occurred.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--app-root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--yes', action='store_true', help='Confirm the additional local 23.891 GB cache allocation')
    args = parser.parse_args()
    if not args.yes:
        parser.error('Explicit --yes approval is required for the additional local cache')
    prepare(args.app_root)
