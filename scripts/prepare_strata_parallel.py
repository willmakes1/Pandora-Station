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


def _convert(source, target, *, agent=False):
    """Use the pinned packer. Its template embeds the older model's name."""
    weights, config = source / 'model.safetensors', source / 'config.json'
    inputs = (
        (weights, '50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d'),
        (config, '62812584d0cb5a1824a8141d7996cd546a97df952fe785a8e6e0c07e96a0801f'),
    ) if not agent else tuple((source / name, spec['sha256']) for name, spec in runtime.PARALLEL_AGENT_INPUTS.items())
    for file, digest in inputs:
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
        identity = (runtime.PARALLEL_AGENT_SOURCE + '_' + runtime.PARALLEL_AGENT_REVISION[:8]).encode('ascii') if agent else b'RadixArk/Qwen4-35B-A3B-Dflash2_162f0a55'
        header = header.replace(old, b'cfg source ' + identity)
        stream.seek(0)
        stream.write(header.rstrip(b' ').ljust(8192, b' '))


def prepare_agent_draft(*, pack=None, source=None):
    """Install the optional agent-trained drafter; keep the original pack intact."""
    if (pack is None) == (source is None):
        raise ValueError('Supply either a local pack or a local model folder.')
    output = runtime.parallel_agent_draft_path()
    if output.exists() or output.is_symlink():
        return runtime.parallel_agent_draft(None)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.parent.resolve(strict=True) != output.parent.absolute():
        raise ValueError('Unexpected agent draft cache link.')
    with tempfile.TemporaryDirectory(prefix='.agent-draft-', dir=output.parent) as tmp:
        staged = Path(tmp) / output.name
        if pack is not None:
            shutil.copyfile(pack, staged)
        else:
            _convert(source, staged, agent=True)
        runtime._inventory(staged.parent, {staged.name: runtime.PARALLEL_AGENT_PACK}, {staged.name})
        # On Windows rename refuses to overwrite an existing destination.
        if output.exists():
            raise FileExistsError('Agent draft was installed by another process.')
        staged.rename(output)
    return runtime.parallel_agent_draft(None)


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
    parser.add_argument('--component', type=Path, help='Extracted strata-q4-lite CUDA 12 directory')
    parser.add_argument('--agent-draft', action='store_true', help='Prepare the optional pinned Dari agent drafter only')
    model = parser.add_mutually_exclusive_group(required=True)
    model.add_argument('--pack', type=Path, help='Converted Qwen4 DFlash2 pack')
    model.add_argument('--source', type=Path, help='Pinned local DFlash2 snapshot (RadixArk, or Dari with --agent-draft)')
    options = vars(parser.parse_args())
    if options.pop('agent_draft'):
        if options.pop('component') is not None:
            parser.error('--agent-draft does not replace an engine component')
        print(prepare_agent_draft(**options))
    else:
        if options['component'] is None:
            parser.error('--component is required unless --agent-draft is selected')
        print(*prepare(**options), sep='\n')
