r"""Explicit, pinned Hunyuan3D-2mv (multi-view) shape-model setup. The only 2mv step that downloads.

Run from the project folder (scripts/acquire_hunyuan3d_mv.py, or Models -> Hunyuan3D-2mv -> Download):
    .venv\Scripts\python.exe scripts\acquire_hunyuan3d_mv.py [--variants standard,fast,turbo]

It (1) reuses .venv-hunyuan3d and the u2net background-removal weights from the Hunyuan3D-2.1 setup,
creating them if missing, (2) installs the pinned hy3dgen shape source (20 files checked against fixed
SHA-256 values), (3) downloads each chosen variant's config.yaml and model.fp16.safetensors from
tencent/Hunyuan3D-2mv at a pinned revision (resumable; the weights are checked against fixed SHA-256
values), (4) loads each variant once on the CPU to confirm the files and code fit, and (5) writes the
profile Pandora checks before every mesh. Re-running reuses everything that already verifies.
Downloads: hy3dgen source zip ~80 MB and 4.9 GB per variant (standard only by default).
Inference never downloads: the weights hold the DiT, shape VAE and DINOv2 image encoder.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from pandora.hunyuan3d_contract import (MV_PROFILE, MV_REPO, MV_REVISION, MV_ROOT, MV_SOURCE_COMMIT,  # noqa: E402
                                        MV_SOURCE_ROOT, MV_VARIANTS, U2NET_DIR, VENV_PYTHON, mv_files)
from scripts.acquire_hunyuan3d import create_venv, download, install_u2net, log, sha256_file  # noqa: E402

SOURCE_URL = f'https://codeload.github.com/Tencent-Hunyuan/Hunyuan3D-2/zip/{MV_SOURCE_COMMIT}'
# SHA-256 of hy3dgen/__init__.py and every hy3dgen/shapegen/*.py file at the pinned commit.
MANIFEST = {
    'hy3dgen/__init__.py': 'e1a0f10f65a41667fadafc1fa2fe31a5b2c7f5dea7a659b3039e029d75ce1db0',
    'hy3dgen/shapegen/__init__.py': 'd233d923a912621c986201e482b1c7b9a5fc014974e6bb952ceb7b36f3c4020f',
    'hy3dgen/shapegen/models/__init__.py': '2f56106c91dfc126f3e20551e8a7a48f049be7b33eda814ae1c184bc979328fe',
    'hy3dgen/shapegen/models/autoencoders/__init__.py': 'f1c91751fa8db7ecf531189aae33a59b5b9e3e10aa0d524edf33f6857eea8cfd',
    'hy3dgen/shapegen/models/autoencoders/attention_blocks.py': '86590fe6b7dae1e3250d08df8291bc2825f754663a2335f31887c5f8065b6ed0',
    'hy3dgen/shapegen/models/autoencoders/attention_processors.py': '9a461ddde9a2bf5ca0cd3961c3c1b86f9c81772066fe5b815bc497e0b5a8f053',
    'hy3dgen/shapegen/models/autoencoders/model.py': '22ea23cb832017e628f139b06743de5ef54c4fcb298f532f94c99a4a25996893',
    'hy3dgen/shapegen/models/autoencoders/surface_extractors.py': '4b53ab319955b22957963e7d9872de46e2c47b2aa5d5d897d62ede64aecc13cd',
    'hy3dgen/shapegen/models/autoencoders/volume_decoders.py': '95ffab6bd0a11034bc2b7415fef1379e27c4d2238638f831a0456019d90484eb',
    'hy3dgen/shapegen/models/conditioner.py': 'c735ef7abbdd0fad089e684a237ef30a6cb7616c2faa49a30571d3640c2865c9',
    'hy3dgen/shapegen/models/denoisers/__init__.py': '8ab24870a628fb94a3d903d7d149d3eb3d20b32cadf8f6680c6e457562384a41',
    'hy3dgen/shapegen/models/denoisers/hunyuan3ddit.py': '0288db52767927a03bbbd687eba253f4567493d3d6c24c97b289ea7a1acd13c3',
    'hy3dgen/shapegen/models/denoisers/hunyuandit.py': 'b9a51ac5338c6f886f4312a5967933a23969fb293cfc5c0b9c40236207cf89b5',
    'hy3dgen/shapegen/models/denoisers/moe_layers.py': 'afd9ca7511c2cd028d220f18c4b4e31a457cda19a1de34bfb925af663a24f3af',
    'hy3dgen/shapegen/pipelines.py': '3eb438997fca59f682866f529f1984d4852d717577c24743e5d9bfd5566fa467',
    'hy3dgen/shapegen/postprocessors.py': '3899ef49fbc7453553d264d16c14305a9ee9c6f8a3341a8850b960f018640a17',
    'hy3dgen/shapegen/preprocessors.py': '284dc24fabbf974bd6793ebd58e95b7700550d90371cacb96ad0889ec558de1e',
    'hy3dgen/shapegen/schedulers.py': 'd3b25b84dac26f0e862cfc866da08df2d6592f01a0aaeda965782ab0fc1d8bba',
    'hy3dgen/shapegen/surface_loaders.py': '59498b96540d3915c1afbdb52fa125b6e4564c6261a54de2d402a729b0ffc624',
    'hy3dgen/shapegen/utils.py': '434987747ec07c734b64cc933f7829bf6d10800a7c5e97f649547aa5979c1fbd',
}
# Facts every variant's config.yaml must state (Tencent's file at the pinned revision is used as is).
CONFIG_FACTS = ('hy3dgen.shapegen.models.Hunyuan3DDiT', 'hy3dgen.shapegen.models.ShapeVAE',
                'DinoImageEncoderMV', 'hy3dgen.shapegen.preprocessors.MVImageProcessorV2')


def source_verified():
    return all((MV_SOURCE_ROOT / name).is_file() and sha256_file(MV_SOURCE_ROOT / name) == digest
               for name, digest in MANIFEST.items())


def install_source(keep_archive=False):
    if source_verified():
        log('hy3dgen source already verified.')
        return
    archive = MV_ROOT / f'Hunyuan3D-2-{MV_SOURCE_COMMIT[:12]}.zip'
    if not archive.is_file():
        download(SOURCE_URL, archive)
    prefix = f'Hunyuan3D-2-{MV_SOURCE_COMMIT}/'
    staging = MV_SOURCE_ROOT.with_name(MV_SOURCE_ROOT.name + '.staging')
    shutil.rmtree(staging, ignore_errors=True)
    with zipfile.ZipFile(archive) as bundle:
        for name in bundle.namelist():
            relative = name[len(prefix):] if name.startswith(prefix) else None
            if not relative or name.endswith('/'):
                continue
            if not (relative in MANIFEST or relative in {'LICENSE', 'NOTICE'}):
                continue
            if '..' in Path(relative).parts:
                raise SystemExit('Unsafe path in source archive.')
            destination = staging / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(bundle.read(name))
    for name, digest in MANIFEST.items():
        path = staging / name
        if not path.is_file() or sha256_file(path) != digest:
            shutil.rmtree(staging, ignore_errors=True)
            raise SystemExit(f'Source file {name} does not match the pinned commit; nothing was installed.')
    shutil.rmtree(MV_SOURCE_ROOT, ignore_errors=True)
    MV_SOURCE_ROOT.parent.mkdir(parents=True, exist_ok=True)
    staging.replace(MV_SOURCE_ROOT)
    if not keep_archive:
        archive.unlink(missing_ok=True)
    log(f'hy3dgen source installed at {MV_SOURCE_ROOT.relative_to(ROOT)} ({len(MANIFEST)} files verified).')


def install_variant(variant):
    """Config and weights of one variant at the pinned revision; returns the profile entry facts."""
    from pandora.pinned_download import fetch
    row = MV_VARIANTS[variant]
    weights, config = mv_files(variant)
    folder = weights.parent
    folder.mkdir(parents=True, exist_ok=True)
    remote = f"{row['subfolder']}/config.yaml"
    if not config.is_file() or config.stat().st_size != row['config_bytes']:
        download(f'https://huggingface.co/{MV_REPO}/resolve/{MV_REVISION}/{remote}', config)
    text = config.read_text('utf8')
    if config.stat().st_size != row['config_bytes'] or not all(fact in text for fact in CONFIG_FACTS):
        config.unlink(missing_ok=True)
        raise SystemExit(f'{remote} is not the expected multi-view config; nothing was installed.')
    if weights.is_file() and weights.stat().st_size == row['bytes'] and sha256_file(weights, weights.name) == row['sha256']:
        log(f'{variant} weights already verified.')
    else:
        spec = SimpleNamespace(name=f'Hunyuan3D-2mv {variant}', repo=MV_REPO, revision=MV_REVISION,
                               file_bytes=row['bytes'], sha256=row['sha256'], required=('model.fp16.safetensors',))
        log(f"Downloading {variant} weights ({row['bytes'] / 1e9:.2f} GB, resumable)...")
        fetch(spec, folder, log, remote=f"{row['subfolder']}/model.fp16.safetensors")
        log(f'Checking {weights.name} ...')
        if sha256_file(weights, weights.name) != row['sha256']:
            (folder / (row['sha256'] + '.ranges.json')).unlink(missing_ok=True)
            raise SystemExit(f'{variant} weights failed SHA-256 verification; download them again.')
    (folder / (row['sha256'] + '.ranges.json')).unlink(missing_ok=True)
    stat = weights.stat()
    return {'bytes': stat.st_size, 'mtime_ns': stat.st_mtime_ns, 'sha256': row['sha256'],
            'config_bytes': config.stat().st_size, 'config_sha256': sha256_file(config)}


def load_check(variant):
    """Build the pipeline from the files on the CPU (briefly about 15 GB of RAM, a minute or two); offline."""
    weights, config = mv_files(variant)
    code = ('import json, sys, torch\n'
            'from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline as P\n'
            'p = P.from_single_file(ckpt_path=sys.argv[1], config_path=sys.argv[2], device="cpu",\n'
            '                       dtype=torch.float16, use_safetensors=True)\n'
            'print(json.dumps({"torch": torch.__version__, "cuda": torch.cuda.is_available(),\n'
            '    "devices": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],\n'
            '    "guidance_embed": bool(getattr(p.model, "guidance_embed", False))}))\n')
    from pandora.offline import offline_environment
    env = {k: v for k, v in offline_environment().items() if not k.startswith('PYTHON')}
    env.update(PYTHONPATH=os.pathsep.join((str(MV_SOURCE_ROOT), str(ROOT))), PYTHONDONTWRITEBYTECODE='1',
               U2NET_HOME=str(U2NET_DIR))
    log(f'Loading the {variant} model once on the CPU to check the files (a minute or two)...')
    result = subprocess.run([str(VENV_PYTHON), '-c', code, str(weights), str(config)], capture_output=True, text=True,
                            cwd=ROOT, env=env)
    if result.returncode:
        print(result.stderr[-4000:])
        raise SystemExit(f'The {variant} model did not load; see the error above.')
    report = json.loads(result.stdout.strip().splitlines()[-1])
    log(f"Load check passed: torch {report['torch']}, CUDA {report['cuda']}, devices {report['devices']}")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--variants', default='standard', help='comma list of standard, fast, turbo (default standard)')
    parser.add_argument('--skip-venv', action='store_true', help='do not create .venv-hunyuan3d when it is missing')
    parser.add_argument('--skip-load-check', action='store_true', help='skip the one-time CPU load test')
    parser.add_argument('--keep-archive', action='store_true', help='keep the downloaded source zip')
    args = parser.parse_args(argv)
    variants = [name.strip() for name in args.variants.split(',') if name.strip()]
    unknown = [name for name in variants if name not in MV_VARIANTS]
    if not variants or unknown:
        raise SystemExit('Choose --variants from standard, fast, turbo.')
    MV_ROOT.mkdir(parents=True, exist_ok=True)
    install_u2net()
    if not VENV_PYTHON.is_file():
        if args.skip_venv:
            raise SystemExit('.venv-hunyuan3d is missing; run without --skip-venv or run scripts/acquire_hunyuan3d.py.')
        create_venv()
    install_source(args.keep_archive)
    profile = json.loads(MV_PROFILE.read_text('utf8')) if MV_PROFILE.is_file() else {}
    if profile.get('source_commit') != MV_SOURCE_COMMIT or profile.get('revision') != MV_REVISION:
        profile = {}
    entries = dict(profile.get('variants') or {})
    smoke = profile.get('smoke')
    for variant in variants:
        entry = install_variant(variant)
        if not args.skip_load_check:
            smoke = load_check(variant)
            entry['load_verified'] = True
        entry['verified_at'] = time.strftime('%Y-%m-%dT%H:%M:%S')
        entries[variant] = entry
    profile = {'version': 1, 'repo': MV_REPO, 'revision': MV_REVISION, 'source_commit': MV_SOURCE_COMMIT,
               'venv_python': str(VENV_PYTHON.relative_to(ROOT)), 'variants': entries, 'smoke': smoke,
               'verified_at': time.strftime('%Y-%m-%dT%H:%M:%S')}
    MV_PROFILE.write_text(json.dumps(profile, indent=2), 'utf8')
    log(f'Profile written: {MV_PROFILE.relative_to(ROOT)}')
    log('Hunyuan3D-2mv is ready (' + ', '.join(variants) + '). It is the default mesh model and is used from the '
        'next mesh on; Images -> 3D meshes shows its status.')


if __name__ == '__main__':
    main()
