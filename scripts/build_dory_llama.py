"""Build a separate, pinned Dory 2.0 llama-server for Windows x64.

Run from a VS 2022 x64 developer prompt with CMake, Git and Ninja available.
    python scripts/build_dory_llama.py --fetch-source --fetch-cuda
Only these switches permit downloads. The second stages NVIDIA CUDA 12.9.1
components locally (~684 MB download). An existing CUDA 12.9 installation
can instead be passed via --cuda-root. No models or agent settings are changed.
The optional Dory loop adapter builds by default. Its Strata runtime must
already be installed locally to use the hybrid backend.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile

COMMIT = 'c7a2009584dce855eb7dece379010e89f1ceb521'
REPO = 'https://github.com/shan18/llama.cpp.git'
LOOP_PATCH = Path(__file__).resolve().parents[1] / 'tools' / 'dory_strata' / 'dory_loops.patch'
PATCH_SHA256 = '858acbf5cb30ca62e54052bdcd393df93d8d4e4aa960bb574ba98fbe035d326b'
PATCHED_TREE = '324ed19a1b9574e130341abd9020016d414e4659'
GPU_FILES = ('cublas64_12.dll', 'cublasLt64_12.dll', 'cudart64_12.dll')
SERVER_FILES = ('ggml-base.dll', 'ggml-cpu.dll', 'ggml-cuda.dll', 'ggml.dll',
                'llama.dll', 'llama-common.dll', 'mtmd.dll', 'llama-server-impl.dll', 'llama-server.exe')
# NVIDIA redistrib_12.9.1.json, windows-x86_64.
COMPONENTS = (
    ('cuda_nvcc', '12.9.86', '227b109663b5e57d2718bcabb24a4ba0d9d4e52d958e327dc476f7c28691be85'),
    ('cuda_cudart', '12.9.79', '179e9c43b0735ffe67207b3da556eb5a0c50f3047961882b7657d3b822d34ef8'),
    ('cuda_cccl', '12.9.27', '17aaa7c6b8f94a417d8f3261780b7e34b9cbdfab7513bce86768623b06aa28b5'),
    ('libcublas', '12.9.1.4', 'd534d98b0b453a98914dbf3adf47d7e84b55037abf02f87466439e1dcef581ed'),
    ('cuda_nvtx', '12.9.79', 'b9d506ce9ba056bf171b60e9dada06fb3d8bed5453a6399d0541960bf9b81659'),
    ('cuda_nvml_dev', '12.9.79', '1894b70c5487a739c740929263fa3fbca80e53790647abc02b74eac024b97be8'),
)


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def fetch_cuda(cuda):
    with tempfile.TemporaryDirectory(dir=cuda.parent) as temp:
        stage = Path(temp) / 'cuda'
        archive = Path(temp) / 'component.zip'
        for name, version, expected in COMPONENTS:
            print('Fetching', name, version, flush=True)
            url = (f'https://developer.download.nvidia.com/compute/cuda/redist/{name}/windows-x86_64/'
                   f'{name}-windows-x86_64-{version}-archive.zip')
            with urllib.request.urlopen(url, timeout=90) as data, archive.open('wb') as out:
                shutil.copyfileobj(data, out, 1024**2)
            if digest(archive) != expected:
                raise ValueError(f'CUDA download failed verification for {name}')
            with zipfile.ZipFile(archive) as bundle:
                for entry in bundle.infolist():
                    if entry.is_dir():
                        continue
                    parts = Path(entry.filename).parts[1:]
                    if len(parts) == 1:
                        parts = ('licenses', name, *parts)
                    target = stage.joinpath(*parts).resolve()
                    target.relative_to(stage)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with bundle.open(entry) as src, target.open('wb') as dst:
                        shutil.copyfileobj(src, dst, 1024**2)
        stage.rename(cuda)


def verify_source(source, *, prepare=False):
    if subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=source, text=True).strip() != COMMIT:
        raise ValueError('Expected the pinned Dory llama.cpp commit')
    changes = subprocess.check_output(['git', 'status', '--porcelain', '--untracked-files=all'], cwd=source)
    patch = LOOP_PATCH.read_bytes().replace(b'\r\n', b'\n')
    if hashlib.sha256(patch).hexdigest() != PATCH_SHA256:
        raise ValueError('Dory loop adapter patch failed verification')
    if prepare and not changes:
        subprocess.run(['git', 'apply', '--index', '-'], cwd=source, check=True, input=patch)
    if (subprocess.check_output(['git', 'write-tree'], cwd=source, text=True).strip() != PATCHED_TREE
            or b'?? ' in changes or subprocess.run(['git', 'diff', '--quiet'], cwd=source).returncode):
        raise ValueError('Expected only the verified Dory loop adapter patch')


def stage_runtime(root, cuda, architectures):
    source = root / 'src'
    verify_source(source)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp) / 'server'
        stage.mkdir()
        files = {}
        for name in GPU_FILES + SERVER_FILES:
            src = (cuda if name in GPU_FILES else root / 'build') / 'bin' / name
            dst = stage / name
            shutil.copy2(src, dst)
            files[name] = digest(dst)
            if not dst.stat().st_size or files[name] != digest(src):
                raise ValueError(f'Invalid staged runtime file {name}')
        shutil.copy2(source / 'LICENSE', stage / 'llama.cpp-LICENSE.txt')
        for name in ('libcublas', 'cuda_cudart'):
            license_file = cuda / 'licenses' / name / 'LICENSE'
            if license_file.is_file():
                shutil.copy2(license_file, stage / f'{name}-LICENSE.txt')
        env = {k: v for k, v in os.environ.items() if not k.startswith(('LLAMA_', 'HF_', 'GGML_', 'CUDA_'))}
        system = os.environ['SystemRoot']
        env['PATH'] = os.pathsep.join((str(stage), str(Path(system) / 'System32'), system))
        subprocess.run([stage / 'llama-server.exe', '--version'], env=env, cwd=stage, check=True, timeout=45)
        manifest = dict(commit=COMMIT, source=REPO, patch_sha256=PATCH_SHA256, tree=PATCHED_TREE,
                        gpu_architectures=architectures, files=files)
        (stage / 'manifest.json').write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n', encoding='utf8')
        stage.rename(root / COMMIT[:7])


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument('--fetch-source', action='store_true')
    cuda_options = cli.add_mutually_exclusive_group()
    cuda_options.add_argument('--fetch-cuda', action='store_true')
    cuda_options.add_argument('--cuda-root', type=Path)
    cli.add_argument('--architectures', type=int, nargs='+', default=[75, 86])
    cli.add_argument('--jobs', type=int, default=8)
    cli.add_argument('--native-only', action='store_true', help='Skip the Strata adapter build.')
    cli.add_argument('--runtime-root', type=Path,
                     help='Explicit isolated build/cache root; release builds should use a neutral path outside user profiles.')
    args = cli.parse_args()
    if sys.platform != 'win32' or args.jobs < 1:
        cli.error('Use a Windows x64 developer prompt and a positive job count.')
    if any(not shutil.which(name) for name in ('cmake', 'ninja', 'git', 'cl', 'rc')):
        cli.error('Missing CMake, Ninja, Git, Visual C++ or Windows SDK. Open the x64 developer prompt.')
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    if args.runtime_root is not None:
        root = args.runtime_root.resolve()
    else:
        from pandora.agent_profiles import ProfileStore
        root = ProfileStore().shared_data_root() / 'runtime' / 'dory2'
    root.mkdir(parents=True, exist_ok=True)
    if (root / COMMIT[:7]).exists():
        cli.error('The Dory runtime already exists. Move it aside before rebuilding.')
    source, cuda = root / 'src', (args.cuda_root or root / 'cuda129').resolve()
    if not source.exists() and args.fetch_source:
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            checkout = Path(tmp) / 'src'
            subprocess.run(['git', 'init', checkout], check=True)
            subprocess.run(['git', '-c', 'credential.helper=', 'fetch', '--depth=1', '--no-tags', REPO, COMMIT],
                           cwd=checkout, check=True, env=dict(os.environ, GIT_TERMINAL_PROMPT='0'))
            subprocess.run(['git', 'checkout', '--detach', COMMIT], cwd=checkout, check=True)
            checkout.rename(source)
    if not source.is_dir():
        cli.error('Missing Dory source. Supply --fetch-source to download it.')
    verify_source(source, prepare=True)
    if not cuda.exists() and args.fetch_cuda:
        fetch_cuda(cuda)
    if not (cuda / 'bin' / 'nvcc.exe').is_file():
        cli.error('Supply --fetch-cuda or --cuda-root pointing at a CUDA 12.9 toolkit.')
    arch = ';'.join(f'{sm}-real' for sm in args.architectures)
    env = dict(os.environ, CUDA_PATH=str(cuda), CUDA_PATH_V12_9=str(cuda), CUDACXX=str(cuda / 'bin' / 'nvcc.exe'),
               PATH=str(cuda / 'bin') + os.pathsep + os.environ['PATH'])
    # CUDA/compiler diagnostics can embed temporary source paths in binaries.
    # Keep all intermediates beneath the explicitly selected release build root.
    build_temp = root / 'build-tmp'
    build_temp.mkdir(exist_ok=True)
    env.update(TEMP=str(build_temp), TMP=str(build_temp))
    subprocess.run(['cmake', '-S', 'src', '-B', 'build', '-G', 'Ninja', '-DBUILD_SHARED_LIBS=ON',
        '-DCMAKE_BUILD_TYPE=Release', f'-DCUDAToolkit_ROOT={cuda}', f'-DCMAKE_CUDA_ARCHITECTURES={arch}',
        '-DGGML_CUDA=ON', '-DGGML_NATIVE=OFF', '-DGGML_AVX=ON', '-DGGML_AVX2=ON', '-DGGML_FMA=ON',
        '-DGGML_F16C=ON', '-DGGML_CUDA_GRAPHS=ON', '-DGGML_CUDA_COMPRESSION_MODE=speed',
        '-DGGML_CUDA_FA_QUANTS=f16-f16;q8_0-q8_0', '-DLLAMA_BUILD_TESTS=OFF', '-DLLAMA_BUILD_EXAMPLES=OFF',
        '-DLLAMA_BUILD_APP=OFF', '-DLLAMA_BUILD_UI=OFF', '-DLLAMA_USE_PREBUILT_UI=OFF', '-DLLAMA_OPENSSL=OFF',
        '-DLLAMA_BUILD_SERVER=ON', '-DLLAMA_BUILD_TOOLS=ON', '-DGGML_CCACHE=OFF'], cwd=root, env=env, check=True)
    subprocess.run(['cmake', '--build', 'build', '--target', 'llama-server', '--parallel', str(args.jobs)],
                   cwd=root, env=env, check=True)
    if not args.native_only:
        subprocess.run(['cmake', '-S', LOOP_PATCH.parent, '-B', 'strata', '-G', 'Visual Studio 17 2022',
                        '-A', 'x64', f'-DDORY_SOURCE={source}', f'-DDORY_BUILD={root / "build"}'],
                       cwd=root, env=env, check=True)
        subprocess.run(['cmake', '--build', 'strata', '--config', 'Release', '--target', 'dory_strata'],
                       cwd=root, env=env, check=True)
    stage_runtime(root, cuda, args.architectures)
    print('Installed', root / COMMIT[:7])


if __name__ == '__main__':
    main()
