"""Build the standalone Windows x64 Dory CUDA engine, entirely offline.

Run python scripts/build_dory_native.py with CUDA 12.9 in the shared
runtime/dory2/cuda129 folder (or point --cuda-root at a local toolkit).
Uses a VS 2022 x64 developer prompt or activates one automatically.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory


PROJECT = Path(__file__).resolve().parents[1]
SOURCE = PROJECT / 'tools' / 'dory_strata'
BASE_FLAGS = ['-std=c++17', '-O3', '-DNDEBUG', '-DNOMINMAX', '-Xcompiler=/MT,/utf-8',
              '--cudart=static']
# Native code for Turing, Ampere, Ada and consumer Blackwell. Generic Ampere
# PTX covers newer devices without requiring architecture-specific features.
DEFAULT_ARCHITECTURES = (75, 80, 86, 89, 120)
PTX_ARCHITECTURE = 80


def architecture_flags(architectures):
    return [f'-gencode=arch=compute_{n},code=sm_{n}' for n in architectures] + [
        f'-gencode=arch=compute_{PTX_ARCHITECTURE},code=compute_{PTX_ARCHITECTURE}']


# Retain this import for small standalone developer checks. main() uses the
# toolkit's actual supported set, not the local GPU or this constant blindly.
FLAGS = BASE_FLAGS + architecture_flags(DEFAULT_ARCHITECTURES)


def parse_targets(text, prefix):
    # Exclude architecture-conditional variants such as sm_90a and sm_100f.
    return {int(match.group(1)) for line in text.splitlines()
            if (match := re.fullmatch(re.escape(prefix) + r'_(\d+)', line.strip()))}


def select_architectures(codes, virtual, requested=None):
    if PTX_ARCHITECTURE not in virtual:
        raise ValueError('The toolkit must support compute_80 PTX. Use the staged CUDA 12.9 toolkit.')
    explicit = requested is not None
    selected = tuple(requested) if explicit else DEFAULT_ARCHITECTURES
    if not selected or any(type(n) is not int or n < 75 for n in selected):
        raise ValueError('Native GPU targets must be integer compute capabilities of 75 or newer.')
    supported = codes & virtual
    missing = sorted(set(selected) - supported)
    if explicit and missing:
        names = ', '.join(f'sm_{n}' for n in missing)
        raise ValueError(f'The selected CUDA toolkit cannot build {names}. Use a newer toolkit or supported targets.')
    selected = sorted(set(selected) & supported)
    if not selected:
        raise ValueError('The toolkit has no supported native Dory GPU targets. Use the staged CUDA 12.9 toolkit.')
    return selected, missing


def toolkit_targets(nvcc, env, requested=None):
    def query(option):
        return subprocess.check_output([nvcc, option], env=env, text=True)
    version = compiler_version(query('--version'))
    codes = parse_targets(query('--list-gpu-code'), 'sm')
    virtual = parse_targets(query('--list-gpu-arch'), 'compute')
    targets, omitted = select_architectures(codes, virtual, requested)
    return targets, omitted, version


def compiler_version(text):
    match = re.search(r'release\s+(\d+)\.(\d+),\s+V[\d.]+', text)
    if not match:
        raise ValueError('Could not identify the local CUDA compiler version.')
    # The worker loads the pinned CUDA 12.9 cuBLAS package. In particular, a
    # CUDA 13 link cannot be paired silently with those CUDA 12 libraries.
    if tuple(map(int, match.group(1, 2))) != (12, 9):
        raise ValueError('Dory currently requires CUDA 12.9 to match its packaged cuBLAS libraries. '
                         'Use the staged toolkit or --cuda-root pointing to CUDA 12.9.')
    return match.group(0)


def build_env(cuda):
    env = dict(os.environ)
    if not shutil.which('cl') or env.get('VSCMD_ARG_TGT_ARCH') != 'x64':
        base = Path(env['PROGRAMFILES']) / 'Microsoft Visual Studio' / '2022'
        vcvars = next((p for p in base.glob('*/VC/Auxiliary/Build/vcvars64.bat')), None)
        if not vcvars:
            raise SystemExit('Open an x64 Visual Studio 2022 developer prompt and retry.')
        cmd = Path(env['SYSTEMROOT']) / 'System32' / 'cmd.exe'
        env['PATH'] = os.pathsep.join((str(cmd.parent), env['SYSTEMROOT'], env['PATH']))
        raw = subprocess.check_output(
            f'"{cmd}" /d /c call "{vcvars}" >nul && set', encoding='oem', env=env)
        env = dict(line.split('=', 1) for line in raw.splitlines() if '=' in line and not line.startswith('='))
    env = {key.upper(): value for key, value in env.items()}
    env.update(CUDA_PATH=str(cuda), CUDA_PATH_V12_9=str(cuda),
               PATH=str(cuda / 'bin') + os.pathsep + env['PATH'])
    return env


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument('--cuda-root', type=Path)
    cli.add_argument('--jobs', type=int, default=4)
    cli.add_argument('--architectures', type=int, nargs='+', metavar='CC',
                     help='Native GPU targets, e.g. 75 80 86 89 120. Generic compute_80 PTX is always included.')
    cli.add_argument('--objects-only', action='store_true', help='Build only the kernel objects.')
    args = cli.parse_args()
    if (sys.platform != 'win32' or struct.calcsize('P') != 8 or
            platform.machine().upper() not in ('AMD64', 'X86_64') or args.jobs < 1):
        cli.error('Requires Windows x64, 64-bit Python and a positive job count.')
    sys.path.insert(0, str(PROJECT))
    from pandora.agent_profiles import ProfileStore
    root = ProfileStore().shared_data_root() / 'runtime' / 'dory2'
    cuda = (args.cuda_root or root / 'cuda129').resolve()
    nvcc = cuda / 'bin' / 'nvcc.exe'
    if not nvcc.is_file():
        cli.error('Missing local CUDA toolkit. Set --cuda-root or install the staged toolkit.')
    env = build_env(cuda)
    try:
        architectures, omitted, version = toolkit_targets(nvcc, env, args.architectures)
    except (ValueError, subprocess.CalledProcessError) as exc:
        cli.error(str(exc))
    flags = BASE_FLAGS + architecture_flags(architectures)
    if omitted:
        print('Toolkit omits native targets:', ', '.join(f'sm_{n}' for n in omitted),
              '(generic PTX retained)', flush=True)
    print('GPU targets:', ', '.join(f'sm_{n}' for n in architectures),
          f'+ compute_{PTX_ARCHITECTURE} PTX', flush=True)
    out = root / 'native'
    objects = out / 'obj'
    objects.mkdir(parents=True, exist_ok=True)
    names = ['attention', 'gdp', 'linear', 'order']
    if not args.objects_only:
        names.append('engine')
    compiler = (str(nvcc), nvcc.stat().st_mtime_ns, version, env.get('VCTOOLSVERSION'), flags)
    headers = sorted(p for p in (SOURCE / 'native').iterdir() if p.suffix in ('.h', '.hpp', '.cuh'))
    source_files = [*(SOURCE / 'native').glob('*.cu'), *headers,
                    SOURCE / 'vendor' / 'nc_sampling.hpp', SOURCE / 'dory_sampling.hpp']
    source_hashes = {p.relative_to(SOURCE).as_posix(): digest(p) for p in sorted(source_files)}

    def compile_unit(name):
        src = SOURCE / 'native' / (name + '.cu')
        obj = objects / (name + '.obj')
        stamp = obj.with_suffix('.json')
        inputs = [src, *headers]
        if name in ('engine','order'):
            inputs.append(SOURCE / 'vendor' / 'nc_sampling.hpp')
        if name == 'engine':
            inputs.append(SOURCE / 'dory_sampling.hpp')
        key = json.dumps([compiler, {p.relative_to(SOURCE).as_posix():
                                    source_hashes[p.relative_to(SOURCE).as_posix()] for p in inputs}], sort_keys=True)
        if obj.is_file() and stamp.is_file() and stamp.read_text(encoding='utf8') == key:
            return obj
        print('Compiling', src.name, flush=True)
        with TemporaryDirectory(dir=objects) as temp:
            built = Path(temp) / obj.name
            subprocess.run([nvcc, *flags, '-I', SOURCE, '-c', src, '-o', built],
                           env=env, cwd=temp, check=True)
            built.replace(obj)
            stamp.write_text(key, encoding='utf8')
        return obj

    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        units = list(pool.map(compile_unit, names))
    if args.objects_only:
        return
    if any(digest(SOURCE / name) != value for name, value in source_hashes.items()):
        raise SystemExit('Dory sources changed during compilation. Retry before installing the runtime.')
    with TemporaryDirectory(dir=out) as temp:
        dll = Path(temp) / 'dory_cuda.dll'
        print('Linking', dll.name, flush=True)
        subprocess.run([nvcc, '--shared', '--cudart=static', *units,
                        cuda / 'lib' / 'x64' / 'cublas.lib', '-o', dll],
                       cwd=temp, env=env, check=True)
        receipt = Path(temp) / 'manifest.json'
        receipt.write_text(json.dumps({'files': {dll.name: digest(dll)},
            'gpu_architectures': architectures, 'ptx_architecture': PTX_ARCHITECTURE,
            'cuda_compiler': version, 'sources': source_hashes}, indent=2, sort_keys=True) + '\n', encoding='utf8')
        dll.replace(out / dll.name)
        receipt.replace(out / receipt.name)
    print('Installed', out / dll.name)


if __name__ == '__main__':
    main()
