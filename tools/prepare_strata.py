"""Prepare Strata locally from already approved, verified Qwen4 GGUF files.

No download or model inference. Allow 25 GB free per quantization. Run only after explicit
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


def prepare(app_root, model_id=None):
    app_root = Path(app_root).resolve()
    sys.path.insert(0, str(app_root))
    from pandora.cache import ModelCache, SPECS, QWEN4_IQ4_XS_ID
    from pandora import strata_runtime as runtime
    model_id = model_id or runtime.MODEL_ID
    target = runtime.derived_directory(model_id)
    recipe = ('strata-iq4-xs-derived-receipt.json' if model_id == QWEN4_IQ4_XS_ID
              else 'strata-derived-receipt.json')
    runtime.runtime_files()  # Verifies software and public source; no launch.
    template = app_root / 'assets/runtime' / recipe
    if digest(template) != runtime.derived_pins(model_id)[-1]:
        raise ValueError('Portable derived-cache recipe differs from runtime pin')
    expected = json.loads(template.read_text(encoding='utf8'))
    if expected['source_model'] != model_id or expected['source_revision'] != SPECS[model_id].revision:
        raise ValueError('Incorrect Strata source model for this recipe.')
    if target.exists():
        runtime.derived_files(model_id, folder=target)
        print('Existing derived Strata cache verified; no conversion.', flush=True)
        return
    cache = ModelCache()
    model = cache.resolve(model_id)
    cache.resolve(runtime.PROJECTOR_ID)
    spec = SPECS[model_id]
    for name, size, sha256 in spec.files:
        print('Verifying approved local shard: ' + name, flush=True)
        verify(model / name, {'size': size, 'sha256': sha256})
    needed = sum(row['size'] for row in expected['files'].values()) + 1024**3
    if shutil.disk_usage(target.parent).free < needed:
        raise OSError('Preparing Strata needs at least 25 GB additional free disk space')
    source = runtime.ROOT / 'strata' / ('source-' + runtime.VERSION)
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
    runtime.derived_files(model_id, folder=target)
    print('Strata prepared and verified locally. No model inference or downloads occurred.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--app-root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--model', help='Registered Qwen4 model ID (default UD-Q4_K_M)')
    parser.add_argument('--yes', action='store_true', help='Confirm the additional local cache allocation')
    args = parser.parse_args()
    if not args.yes:
        parser.error('Explicit --yes approval is required for the additional local cache')
    prepare(args.app_root, args.model)
