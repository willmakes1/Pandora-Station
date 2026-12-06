r"""Explicit, pinned Hunyuan3D-2.1 shape-generation setup. The only Hunyuan3D step that downloads.

Optional setup (normally requested through the Models page):
    .venv\Scripts\python.exe scripts\acquire_hunyuan3d.py

It (1) verifies your Hunyuan3D/model.fp16.ckpt and config.yaml and records their hashes,
(2) installs the pinned hy3dshape source (41 files checked against fixed SHA-256 values),
(3) caches the rembg u2net background-removal weights (fixed SHA-256),
(4) creates .venv-hunyuan3d with PyTorch 2.5.1 + CUDA 12.4 and the pinned shape requirements,
(5) runs an import smoke test. Re-running reuses everything that already verifies.
Downloads: hy3dshape source zip ~156 MB, u2net 176 MB, Python packages ~3-4 GB.
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pandora.hunyuan3d_contract import (CACHE_DIR, CHECKPOINT, CONFIG, PROFILE, SOURCE_COMMIT, SOURCE_ROOT,  # noqa: E402
                                        U2NET_FILE, U2NET_SHA256, VENV_PYTHON)

SOURCE_URL = f'https://codeload.github.com/Tencent-Hunyuan/Hunyuan3D-2.1/zip/{SOURCE_COMMIT}'
U2NET_URL = 'https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2net.onnx'
TORCH = ['torch==2.5.1', 'torchvision==0.20.1']
TORCH_INDEX = 'https://download.pytorch.org/whl/cu124'
# Optional model packages stay in their own Python 3.10/3.11 environment. They
# conflict with the core application's pins and must not enter requirements.txt.
SHAPE_REQUIREMENTS = (
    'diffusers==0.30.0', 'transformers==4.46.0', 'accelerate==1.1.1',
    'huggingface-hub==0.30.2', 'safetensors==0.4.4', 'numpy==1.24.4',
    'scipy==1.14.1', 'einops==0.8.0', 'timm==1.0.11', 'omegaconf==2.3.0',
    'pyyaml==6.0.2', 'tqdm==4.66.5', 'opencv-python==4.10.0.84',
    'scikit-image==0.24.0', 'pillow==10.4.0', 'trimesh==4.4.7',
    'pymeshlab==2022.2.post3', 'rembg==2.0.65', 'onnxruntime==1.16.3',
    'pooch==1.8.2',
)
VENV = VENV_PYTHON.parents[1]
# SHA-256 of every hy3dshape/hy3dshape/*.py file at the pinned commit.
MANIFEST = {
    'hy3dshape/__init__.py': 'd233d923a912621c986201e482b1c7b9a5fc014974e6bb952ceb7b36f3c4020f',
    'hy3dshape/data/dit_asl.py': 'ff5c8c9b57fec20998783100fb5fb4f5e4c57943afcafb0d9f6a985803e0eb87',
    'hy3dshape/data/utils.py': 'a2c24c5243f0cacfd323ab969bd9ab26928e54393ce439eaf6ab4de73eb951fb',
    'hy3dshape/models/__init__.py': '2f56106c91dfc126f3e20551e8a7a48f049be7b33eda814ae1c184bc979328fe',
    'hy3dshape/models/autoencoders/__init__.py': 'f1c91751fa8db7ecf531189aae33a59b5b9e3e10aa0d524edf33f6857eea8cfd',
    'hy3dshape/models/autoencoders/attention_blocks.py': '1cbd34f21102a33eed2106e445ec6a96b896b80e187564f40e2029779bb2cba8',
    'hy3dshape/models/autoencoders/attention_processors.py': '9a461ddde9a2bf5ca0cd3961c3c1b86f9c81772066fe5b815bc497e0b5a8f053',
    'hy3dshape/models/autoencoders/model.py': 'b81a4586cc1148def7fe157c18071fb7dc50753cfbf1930932bbcbecbcb35829',
    'hy3dshape/models/autoencoders/surface_extractors.py': '203d1551ccef37e86f9809b9ac0fac68e8e4a2f633ca72a85408535595ae68e5',
    'hy3dshape/models/autoencoders/volume_decoders.py': '95ffab6bd0a11034bc2b7415fef1379e27c4d2238638f831a0456019d90484eb',
    'hy3dshape/models/conditioner.py': '137434197ff42e337cfb83fb67c317cce42c5b73c256bec5744af1497dc98cde',
    'hy3dshape/models/denoisers/__init__.py': '8ab24870a628fb94a3d903d7d149d3eb3d20b32cadf8f6680c6e457562384a41',
    'hy3dshape/models/denoisers/hunyuan3ddit.py': '0e47af4644344c0900adb216164b3be26b2d97085017711a72f27fda66f2b755',
    'hy3dshape/models/denoisers/hunyuandit.py': 'cb4d9f3504dea0ed3eba94963a8efd7bf92221b26613a7c8bba58e4ef7b6cd25',
    'hy3dshape/models/denoisers/moe_layers.py': 'a8d756a5fbe6941ad0dd68e4d1b0ea4fc6a84418f4c2e2b0a28cb4f2144ec240',
    'hy3dshape/models/diffusion/flow_matching_sit.py': '32925fd014a147825a002edcd07e84b1e616b1da3ab0081ab76401f5c5bc8e3a',
    'hy3dshape/models/diffusion/transport/__init__.py': '3a84f703c88bc0ad9b4be89cd2cb880e59763ef59548fc2d32ac35eab0a8ed42',
    'hy3dshape/models/diffusion/transport/integrators.py': '7edc1ed10518ccb0527ccf59deccbdfc4ddc14221c8299cac859a1e242094e2a',
    'hy3dshape/models/diffusion/transport/path.py': '16321f9f76ab0385ec7433e8500453a5bebc46029a87966926f961d641a64187',
    'hy3dshape/models/diffusion/transport/transport.py': '749ab441b9a301d50c323ebed7b2465a6dded439fe41fa8a1c0d30847b9ac90f',
    'hy3dshape/models/diffusion/transport/utils.py': '28aa55be314c180a57358215adb8cb0abf9d9a6e1992fb841f90578fde782ee0',
    'hy3dshape/pipelines.py': '80d3d66be03e2ebe2f988cefcf488f2e5fa52656e8547c72dd44aaae4ad45714',
    'hy3dshape/postprocessors.py': '3899ef49fbc7453553d264d16c14305a9ee9c6f8a3341a8850b960f018640a17',
    'hy3dshape/preprocessors.py': '284dc24fabbf974bd6793ebd58e95b7700550d90371cacb96ad0889ec558de1e',
    'hy3dshape/rembg.py': 'e372426c19bc51447129b72862e330777e7ce4a9e07212c1abdff5d1947292dc',
    'hy3dshape/schedulers.py': 'd3b25b84dac26f0e862cfc866da08df2d6592f01a0aaeda965782ab0fc1d8bba',
    'hy3dshape/surface_loaders.py': 'c4a821fffd9ea9f121ac07a034faaa9e52350859cc667db955ae91c17ee1c001',
    'hy3dshape/utils/__init__.py': '0be86a4b0a9c7885550f80fd6f9900855246f6fb0d8df6000e07414258d6590f',
    'hy3dshape/utils/ema.py': 'cadb5b3a3ac8fb23a8fb3554fac3ac45c147f99d765cfa1f0af0db5f8ac9476c',
    'hy3dshape/utils/misc.py': '12d3378fa71c2569897ac27f8dbf3dcd3857b25f8d008c564e6b8e1df73ea3d0',
    'hy3dshape/utils/trainings/__init__.py': '8b084a9f378124b2b1a51563bf3c22444eb7ff33692017da28b2136ae56987ed',
    'hy3dshape/utils/trainings/callback.py': 'e829e12bc17212dd8e343b4a2b263ae46d15755dd7aca0ca8f633a1740ff7e1d',
    'hy3dshape/utils/trainings/lr_scheduler.py': '48462dc6c67b5ecfcdf15d780ffffa728b13b53b6d094e38b7402d45aa47e201',
    'hy3dshape/utils/trainings/mesh.py': 'c913ae260f7c535e38a501a2c17031e027884545cd8842fbe2953d8f64aa5656',
    'hy3dshape/utils/trainings/mesh_log_callback.py': 'adfa2c81b7167bf617173907cc1dd6f022cc88406a9bc0d2176ed61271f096e5',
    'hy3dshape/utils/trainings/peft.py': 'd9975eb27fc688f82265a6d116c80dd3de0dbadf0c6141539f73bcb5448a02cf',
    'hy3dshape/utils/utils.py': '09fda07cb7e7aafbbc2d0a0a808d312d6687bcb1a939c33cdf9f88dc07d42ca0',
    'hy3dshape/utils/visualizers/__init__.py': '8b084a9f378124b2b1a51563bf3c22444eb7ff33692017da28b2136ae56987ed',
    'hy3dshape/utils/visualizers/color_util.py': '4805fade6c1ea57fa8ef661365cdf4bdad923ca9d58dcc9a448b3bc99e037f73',
    'hy3dshape/utils/visualizers/html_util.py': '1ad73fe86a126c76f88d7a91bf3743788601801a3b53bf9f6439df7726ec6af8',
    'hy3dshape/utils/visualizers/pythreejs_viewer.py': '3cb87aac8493e2a22c8a240b4a5d6a4f4869355ef4433f7a25313c406643de24',
}


def log(text):
    print(time.strftime('%H:%M:%S'), text, flush=True)


def sha256_file(path, label=None):
    digest, size, done, last = hashlib.sha256(), path.stat().st_size, 0, time.monotonic()
    with path.open('rb') as source:
        while chunk := source.read(8 * 1024 * 1024):
            digest.update(chunk)
            done += len(chunk)
            if label and time.monotonic() - last > 5:
                log(f'  hashing {label}: {100 * done // max(size, 1)}%')
                last = time.monotonic()
    return digest.hexdigest()


def download(url, target, sha256=None):
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix + '.part')
    log(f'Downloading {url}')
    with urllib.request.urlopen(url, timeout=60) as response, partial.open('wb') as out:
        total, done, last = int(response.headers.get('Content-Length') or 0), 0, time.monotonic()
        while chunk := response.read(1024 * 1024):
            out.write(chunk)
            done += len(chunk)
            if time.monotonic() - last > 5:
                log(f'  {done // 2**20} MiB' + (f' of {total // 2**20} MiB' if total else ''))
                last = time.monotonic()
    if sha256 and sha256_file(partial) != sha256:
        partial.unlink()
        raise SystemExit(f'Downloaded file hash mismatch for {url}; nothing was installed.')
    partial.replace(target)


def source_verified():
    package = SOURCE_ROOT / 'hy3dshape'
    return all((package.parent / name).is_file() and sha256_file(package.parent / name) == digest
               for name, digest in MANIFEST.items())


def install_source(keep_archive=False):
    if source_verified():
        log('hy3dshape source already verified.')
        return
    archive = CACHE_DIR / f'Hunyuan3D-2.1-{SOURCE_COMMIT[:12]}.zip'
    if not archive.is_file():
        download(SOURCE_URL, archive)
    prefix = f'Hunyuan3D-2.1-{SOURCE_COMMIT}/hy3dshape/'
    staging = SOURCE_ROOT.with_name(SOURCE_ROOT.name + '.staging')
    shutil.rmtree(staging, ignore_errors=True)
    with zipfile.ZipFile(archive) as bundle:
        for name in bundle.namelist():
            relative = name[len(prefix):] if name.startswith(prefix) else None
            if not relative or name.endswith('/'):
                continue
            if not (relative.startswith('hy3dshape/') or relative in {'LICENSE', 'NOTICE'}):
                continue
            destination = staging / relative
            if '..' in Path(relative).parts:
                raise SystemExit('Unsafe path in source archive.')
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(bundle.read(name))
    for name, digest in MANIFEST.items():
        path = staging / name
        if not path.is_file() or sha256_file(path) != digest:
            shutil.rmtree(staging, ignore_errors=True)
            raise SystemExit(f'Source file {name} does not match the pinned commit; nothing was installed.')
    shutil.rmtree(SOURCE_ROOT, ignore_errors=True)
    staging.replace(SOURCE_ROOT)
    if not keep_archive:
        archive.unlink(missing_ok=True)
    log(f'hy3dshape source installed at {SOURCE_ROOT.relative_to(ROOT)} (41 files verified).')


def install_u2net():
    if U2NET_FILE.is_file() and sha256_file(U2NET_FILE) == U2NET_SHA256:
        log('Background-removal weights already verified.')
        return
    download(U2NET_URL, U2NET_FILE, U2NET_SHA256)
    log('Background-removal weights installed.')


def run(command):
    log('> ' + ' '.join(map(str, command)))
    subprocess.run([str(part) for part in command], check=True, cwd=ROOT)


def create_venv():
    uv = shutil.which('uv')
    if not VENV_PYTHON.is_file():
        if uv:
            run([uv, 'venv', '--python', '3.10', VENV])
        elif shutil.which('py'):
            for version in ('-3.10', '-3.11'):
                if subprocess.run(['py', version, '--version'], capture_output=True).returncode == 0:
                    run(['py', version, '-m', 'venv', VENV])
                    break
            else:
                raise SystemExit('Python 3.10 or 3.11 is required (install it or uv).')
        else:
            raise SystemExit('Neither uv nor the py launcher was found.')
    if uv:
        run([uv, 'pip', 'install', '--python', VENV_PYTHON, *TORCH, '--index-url', TORCH_INDEX])
        run([uv, 'pip', 'install', '--python', VENV_PYTHON, *SHAPE_REQUIREMENTS])
    else:
        run([VENV_PYTHON, '-m', 'pip', 'install', '--upgrade', 'pip'])
        run([VENV_PYTHON, '-m', 'pip', 'install', *TORCH, '--index-url', TORCH_INDEX])
        run([VENV_PYTHON, '-m', 'pip', 'install', *SHAPE_REQUIREMENTS])


def smoke():
    code = ('import json, torch, trimesh, pymeshlab, rembg, diffusers, transformers;'
            'import hy3dshape;from hy3dshape.pipelines import Hunyuan3DDiTFlowMatchingPipeline;'
            'print(json.dumps({"torch": torch.__version__, "cuda": torch.cuda.is_available(),'
            '"devices": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]}))')
    env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(SOURCE_ROOT), str(ROOT))), PYTHONDONTWRITEBYTECODE='1')
    result = subprocess.run([str(VENV_PYTHON), '-c', code], capture_output=True, text=True, cwd=ROOT, env=env)
    if result.returncode:
        print(result.stderr[-4000:])
        raise SystemExit('Import smoke test failed; see the error above.')
    report = json.loads(result.stdout.strip().splitlines()[-1])
    log(f'Smoke test: torch {report["torch"]}, CUDA {report["cuda"]}, devices {report["devices"]}')
    return report


def write_profile(smoke_report):
    for path in (CHECKPOINT, CONFIG):
        if not path.is_file():
            raise SystemExit(f'Missing {path.relative_to(ROOT)}; place the Hunyuan3D-2.1 shape files first.')
    stat = CHECKPOINT.stat()
    old = json.loads(PROFILE.read_text('utf8')) if PROFILE.is_file() else {}
    if old.get('checkpoint_bytes') == stat.st_size and old.get('checkpoint_mtime_ns') == stat.st_mtime_ns:
        checkpoint_sha = old['checkpoint_sha256']
    else:
        log(f'Hashing {CHECKPOINT.name} ({stat.st_size / 1e9:.2f} GB) once...')
        checkpoint_sha = sha256_file(CHECKPOINT, CHECKPOINT.name)
    profile = {'version': 1, 'checkpoint': str(CHECKPOINT.relative_to(ROOT)), 'checkpoint_bytes': stat.st_size,
               'checkpoint_mtime_ns': stat.st_mtime_ns, 'checkpoint_sha256': checkpoint_sha,
               'config': str(CONFIG.relative_to(ROOT)), 'config_sha256': sha256_file(CONFIG),
               'source_commit': SOURCE_COMMIT, 'u2net_sha256': U2NET_SHA256,
               'venv_python': str(VENV_PYTHON.relative_to(ROOT)), 'smoke': smoke_report,
               'verified_at': time.strftime('%Y-%m-%dT%H:%M:%S')}
    PROFILE.parent.mkdir(parents=True, exist_ok=True)
    PROFILE.write_text(json.dumps(profile, indent=2), 'utf8')
    log(f'Profile written: {PROFILE.relative_to(ROOT)}  checkpoint sha256 {checkpoint_sha}')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--skip-venv', action='store_true', help='do not create/update .venv-hunyuan3d')
    parser.add_argument('--keep-archive', action='store_true', help='keep the downloaded source zip')
    args = parser.parse_args()
    for path in (CHECKPOINT, CONFIG):
        if not path.is_file():
            raise SystemExit(f'Missing {path.relative_to(ROOT)}.')
    install_source(args.keep_archive)
    install_u2net()
    if not args.skip_venv:
        create_venv()
    write_profile(smoke())
    log('Hunyuan3D-2.1 shape generation is ready. Restart Pandora to use design_generate_mesh.')


if __name__ == '__main__':
    main()
