"""Prepare Strata's native Qwen4 draft pack offline from the cached Q8_0 sidecar."""
from pathlib import Path
import os
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pandora import strata_runtime as runtime
from pandora.alternative_runtime import _file_identity, _installed_sha


def prepare():
    target = runtime.mtp_directory()
    if target.exists():
        return runtime.mtp_files()
    program = runtime.runtime_files()
    converter = program.parent.parent / ('source-' + runtime.VERSION) / 'terminal/tools/qwen4_mtp_rt.py'
    if not converter.is_file():
        raise FileNotFoundError('The verified local Strata install does not include the Qwen4 converter.')
    source = runtime.mtp_source().resolve(strict=True)
    _, size, sha = runtime.SPECS[runtime.MTP_ID].files[0]
    identity = _file_identity(source)
    if identity[0] != size or _installed_sha(str(source), identity) != sha:
        raise ValueError('Unexpected Qwen4 draft weights. Verify the cached Q8_0 sidecar.')
    # Leave no partially built cache behind, even if a conversion fails.
    with tempfile.TemporaryDirectory(prefix='.qwen4-draft-', dir=target.parent) as temp:
        staged = Path(temp) / 'pack'
        subprocess.run([sys.executable, '-B', '-s', str(converter), '--gguf', str(source),
                        '--experts', 'native', '--out', str(staged)], check=True,
                       env=dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1'))
        runtime.mtp_files(folder=staged)
        staged.rename(target)
    return target


if __name__ == '__main__':
    print('Verified local Strata Qwen4 draft pack at', prepare())
