"""Explicit native Mac image/speech software setup; inference weights are separate."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import uuid


def run(args, root, *, capture=False):
    return subprocess.run([str(item) for item in args], cwd=root, check=True,
                          text=True, capture_output=capture)


def image_build_options(machine):
    if machine not in {'arm64', 'x86_64'}:
        raise ValueError('Use native Apple silicon or Intel Python.')
    return ['-DCMAKE_BUILD_TYPE=Release', '-DSD_BUILD_EXAMPLES=ON',
            '-DSD_SERVER_BUILD_FRONTEND=OFF', '-DSD_BUILD_SHARED_LIBS=OFF',
            '-DSD_BUILD_SHARED_GGML_LIB=OFF', '-DSD_CUDA=OFF', '-DSD_VULKAN=OFF',
            '-DGGML_METAL_EMBED_LIBRARY=ON',
            '-DSD_METAL=' + ('ON' if machine == 'arm64' else 'OFF')]


def install_images(root):
    from pandora.config import SHARED_DATA, atomic_json
    from pandora.native_image_runtime import (SOURCE_COMMIT, SOURCE_URL, file_record, native_manifest,
                                             runtime_root, device_capabilities)
    machine = platform.machine()
    def record_devices(receipt):
        result = run([receipt['files']['server']['path'], '--list-devices'], root, capture=True)
        receipt.update(device_capabilities(result.stdout, result.stderr, machine=machine))
        receipt['built_backends'] = ['cpu', 'metal'] if machine == 'arm64' else ['cpu']
        atomic_json(runtime_root(SHARED_DATA) / 'profile.json', receipt)
        native_manifest(SHARED_DATA, mode='cpu', verify=True)
        print('Enumerated image devices: ' + ', '.join(row['name'] for row in receipt['device_probe']['devices']))
        if machine == 'arm64' and 'metal' not in receipt['backends']:
            print('Metal was built, but no Metal device is exposed. Auto uses CPU; explicit Metal is unavailable.')
        else:
            print('Image devices: ' + ', '.join(receipt['backends']).upper() + '. Device enumeration only; image inference was not tested.')
    try:
        existing = native_manifest(SHARED_DATA, mode='cpu', verify=True)
    except (OSError, ValueError, KeyError, TypeError):
        existing = None
    if existing is not None:
        record_devices(existing)
        print('Verified native image runtime is already installed.')
        return
    if not shutil.which('git') or not shutil.which('cmake'):
        raise RuntimeError('Install Apple Command Line Tools (xcode-select --install) and CMake '
                           '(brew install cmake), then retry. No administrator command is run automatically.')
    run(['/usr/bin/xcode-select', '-p'], root, capture=True)
    cache = runtime_root(SHARED_DATA)
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / (SOURCE_COMMIT[:12] + '-' + machine + '-' + uuid.uuid4().hex[:8])
    # Existing version directories remain intact while any workers use them.
    with tempfile.TemporaryDirectory(prefix='image-build-', dir=cache) as temporary:
        source, build = Path(temporary) / 'source', Path(temporary) / 'build'
        run(['git', 'init', source], root)
        run(['git', '-C', source, 'remote', 'add', 'origin', SOURCE_URL], root)
        run(['git', '-C', source, 'fetch', '--depth', '1', 'origin', SOURCE_COMMIT], root)
        run(['git', '-C', source, 'checkout', '--detach', 'FETCH_HEAD'], root)
        revision = run(['git', '-C', source, 'rev-parse', 'HEAD'], root, capture=True).stdout.strip()
        if revision != SOURCE_COMMIT:
            raise RuntimeError('Downloaded image runtime source revision did not match.')
        run(['git', '-C', source, 'submodule', 'update', '--init', '--recursive', '--depth', '1'], root)
        run(['cmake', '-S', source, '-B', build, *image_build_options(machine)], root)
        run(['cmake', '--build', build, '--config', 'Release', '--target', 'sd-server',
             '--parallel', str(min(8, os.cpu_count() or 2))], root)
        if not (build / 'bin/sd-server').is_file():
            raise RuntimeError('The source build did not produce sd-server.')
        shutil.copytree(build / 'bin', target)
        notices = target / 'notices'
        notices.mkdir()
        for label, license_path in (
                ('stable-diffusion.cpp', source / 'LICENSE'),
                ('ggml', source / 'ggml/LICENSE')):
            if license_path.is_file():
                shutil.copyfile(license_path, notices / (label + '-LICENSE'))
        if not (notices / 'stable-diffusion.cpp-LICENSE').is_file():
            raise RuntimeError('Built image runtime is missing its upstream license notice.')
    artifacts = {path.relative_to(target).as_posix(): file_record(path)
                 for path in target.rglob('*') if path.is_file()}
    receipt = {'schema_version': 1, 'platform': 'darwin', 'architecture': machine,
               'commit': SOURCE_COMMIT, 'source_url': SOURCE_URL,
               'artifacts': artifacts, 'files': {'server': artifacts['sd-server']}}
    record_devices(receipt)
    print('Native image runtime installed. Approve image weights separately in Models; select Auto or CPU in Images.')


def speech_packages(machine):
    if machine not in {'arm64', 'x86_64'}:
        raise ValueError('Unsupported speech architecture.')
    # PyTorch ended Intel Mac wheels after 2.2.x. Keep its NumPy ABI compatible.
    base = (['torch==2.2.2', 'numpy==1.26.4', 'transformers==4.44.2'] if machine == 'x86_64'
            else ['torch==2.7.1', 'numpy>=1.26,<3', 'transformers==4.57.3'])
    return base + ['scipy>=1.14,<2', 'huggingface-hub==0.36.0', 'loguru==0.7.3',
                   'addict==2.4.0', 'num2words==0.5.14', 'spacy==3.8.18',
                   'phonemizer-fork==3.3.2', 'espeakng-loader==0.2.4', 'soundfile==0.13.1']


def validate_python(python, expected_prefix, root):
    info = json.loads(run([python, '-c', 'import json,platform,sys;print(json.dumps({'
                         '"machine":platform.machine(),"prefix":sys.prefix,"base":sys.base_prefix,'
                         '"version":list(sys.version_info[:2])}))'], root, capture=True).stdout)
    if (info['machine'] != platform.machine() or Path(info['prefix']).resolve() != expected_prefix.resolve()
            or info['prefix'] == info['base'] or tuple(info['version']) not in {(3, 11), (3, 12)}):
        raise RuntimeError('The selected environment is not an isolated native Python 3.11/3.12 environment; it was not modified.')


def install_speech(root):
    core = root / '.venv/bin/python'
    if not core.is_file():
        raise RuntimeError('Run bash Pandora.command setup first.')
    validate_python(core, root / '.venv', root)
    env = root / '.venv-kokoro'
    python = env / 'bin/python'
    if env.exists() and not python.is_file():
        raise RuntimeError('Existing .venv-kokoro is incomplete or from another OS; rename it yourself and retry.')
    if not env.exists():
        run([core, '-m', 'venv', env], root)
    validate_python(python, env, root)
    run([core, '-m', 'pip', '--isolated', 'install', '--prefer-binary',
         'faster-whisper==1.2.1', 'ctranslate2==4.8.5'], root)
    run([python, '-m', 'pip', '--isolated', 'install', '--upgrade', 'pip'], root)
    run([python, '-m', 'pip', '--isolated', 'install', '--prefer-binary',
         '--only-binary=torch,numpy,spacy,thinc,blis,cymem,preshed,murmurhash,srsly',
         *speech_packages(platform.machine())], root)
    run([python, '-m', 'pip', '--isolated', 'install', '--no-deps',
         'kokoro @ https://github.com/hexgrad/kokoro/archive/dfb907a02bba8152ca444717ca5d78747ccb4bec.zip',
         'misaki @ https://github.com/hexgrad/misaki/archive/fba1236595f2d2bf21d414ba6e57d25256afada3.zip',
         'https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl'], root)
    run([python, '-c', 'from pandora.offline import enforce_offline;enforce_offline();'
         'import spacy;from misaki.espeak import EspeakFallback;from kokoro import KModel,KPipeline;'
         'assert spacy.util.is_package("en_core_web_sm");EspeakFallback(british=False);'
         'print("Offline CPU speech software ready; inference weights are separate.")'], root)
    run([core, '-c', 'import faster_whisper,ctranslate2;'
         'print("CPU ASR runtime ready:",ctranslate2.get_supported_compute_types("cpu"))'], root)
    print('In Models approve Whisper and Kokoro weights. Enable speech in Agent Config; use CPU and .venv-kokoro/bin/python.')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('component', choices=('images', 'speech'))
    parser.add_argument('--app-root', type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument('--yes', action='store_true')
    args = parser.parse_args(argv)
    if sys.platform != 'darwin' or platform.machine() not in {'arm64', 'x86_64'}:
        parser.error('Run this installer on a native Apple silicon or Intel Mac.')
    if os.geteuid() == 0:
        parser.error('Run as your regular user, not sudo.')
    root = args.app_root.resolve(strict=True)
    sys.path.insert(0, str(root))
    print('Software setup only. No image, reasoning, Whisper or Kokoro inference weights are downloaded.')
    if args.component == 'speech':
        print('Speech includes the 12.806 MB English NLP support package; PyTorch and other software are additional.')
    if not args.yes and (not sys.stdin.isatty() or input('Approve software installation? [y/N] ').lower().strip() not in {'y', 'yes'}):
        raise SystemExit('Cancelled.')
    {'images': install_images, 'speech': install_speech}[args.component](root)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
