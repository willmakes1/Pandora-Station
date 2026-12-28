"""Prepare the optional Qwen4 DFlash2 profile entirely from local files."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pandora import strata_runtime as runtime
from pandora.alternative_runtime import _file_identity, _installed_sha


def _convert(source, target):
    """Use the pinned packer. Its template embeds the older model's name."""
    weights, config = source / 'model.safetensors', source / 'config.json'
    for file, digest in (
        (weights, '50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d'),
        (config, '62812584d0cb5a1824a8141d7996cd546a97df952fe785a8e6e0c07e96a0801f'),
    ):
        if _installed_sha(str(file), _file_identity(file)) != digest:
            raise ValueError(f'Unexpected DFlash2 input: {file.name}')
    program = runtime.runtime_files()
    packer = program.parent.parent / ('source-' + runtime.VERSION) / 'terminal/tools/dflash2_pack.py'
    subprocess.run([sys.executable, '-B', '-s', str(packer), str(weights), str(config), str(target),
                    '--q4_0-selector'], check=True,
                   env=dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1'))
    with target.open('r+b') as stream:
        header = stream.read(8192)
        old = b'cfg source incoai/Qwen3.8-Flash-Next-DFlash2_a22a1744'
        if not header.startswith(b'DF2P') or header.count(old) != 1:
            raise ValueError('Unexpected draft pack header.')
        header = header.replace(old, b'cfg source RadixArk/Qwen4-35B-A3B-Dflash2_162f0a55')
        stream.seek(0)
        stream.write(header.rstrip(b' ').ljust(8192, b' '))


def prepare(component, *, pack=None, source=None):
    """Verify before publishing. Never overwrite either installed runtime."""
    if sys.platform != 'win32':
        raise RuntimeError('The parallel component requires Windows CUDA.')
    if (pack is None) == (source is None):
        raise ValueError('Supply either a local pack or a local model folder.')
    directory = runtime.parallel_paths()[1].parent
    if directory.exists():
        return runtime.parallel_files()
    runtime.runtime_files()
    if runtime.draft_vocabulary() is None:
        raise FileNotFoundError('Missing Strata draft vocabulary.')
    receipt = 'engine-component.json'
    manifest = runtime._receipt(component, receipt, runtime.PARALLEL_RECEIPT_SHA256)
    with tempfile.TemporaryDirectory(prefix='.qwen4-parallel-', dir=directory.parent) as tmp:
        staged = Path(tmp) / 'profile'
        engine = staged / 'engine'
        engine.mkdir(parents=True)
        for name in [receipt, *(row['path'] for row in manifest['files'])]:
            dest = engine / name
            dest.parent.mkdir(exist_ok=True)
            shutil.copyfile(runtime._inside(component, name), dest)
        output = staged / 'qwen4-dflash2.pack'
        if pack is not None:
            shutil.copyfile(pack, output)
        else:
            _convert(source, output)
        exe, _ = runtime.parallel_files(folder=staged)
        if subprocess.check_output([str(exe), '--geometry'], cwd=engine).strip() != b'q4_lite':
            raise ValueError('Wrong Qwen4 component geometry.')
        staged.rename(directory)
    return runtime.parallel_files()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--component', type=Path, required=True, help='Extracted strata-q4-lite CUDA 12 directory')
    model = parser.add_mutually_exclusive_group(required=True)
    model.add_argument('--pack', type=Path, help='Converted Qwen4 DFlash2 pack')
    model.add_argument('--source', type=Path, help='RadixArk Qwen4 DFlash2 snapshot at 162f0a55')
    print(*prepare(**vars(parser.parse_args())), sep='\n')
