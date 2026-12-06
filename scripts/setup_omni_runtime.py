"""Install an isolated, version-pinned Omni worker without loading model weights."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import venv

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / '.venv-omni'
PINS = {'transformers': '4.57.3', 'bitsandbytes': '0.50.2', 'accelerate': '1.12.0',
        'qwen-omni-utils': '0.0.9', 'audioread': '3.1.0',
        'standard-aifc': '3.13.0', 'standard-sunau': '3.13.0',
        'standard-chunk': '3.13.0', 'audioop-lts': '0.2.2'}
EXPECTED_TORCH = '2.7.1+cu118'


def metadata_code():
    return ('import importlib.metadata as m,json,sys; '
            'names=' + repr(['torch', *PINS, 'safetensors', 'tokenizers', 'huggingface-hub']) + '; '
            'print(json.dumps({"python":sys.executable,"versions":{n:m.version(n) for n in names}}))')


def setup(environment=RUNTIME):
    environment = Path(environment).resolve()
    if environment != RUNTIME.resolve():
        raise ValueError('Omni setup writes only to the project .venv-omni environment.')
    # This host already has the approved CUDA Torch in its base Python. It is
    # reused read-only; pip is always addressed through the owned interpreter.
    import importlib.metadata as metadata
    if metadata.version('torch') != EXPECTED_TORCH:
        raise RuntimeError('Omni setup requires the existing Torch ' + EXPECTED_TORCH + '; it will not replace Torch.')
    if sys.version_info[:2] != (3, 13):
        raise RuntimeError('Use the existing Python 3.13 interpreter for Omni setup.')
    python = environment / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
    if not python.exists():
        venv.EnvBuilder(system_site_packages=True, with_pip=True).create(environment)
    env = dict(os.environ, PIP_DISABLE_PIP_VERSION_CHECK='1', PIP_NO_INPUT='1', PYTHONDONTWRITEBYTECODE='1')
    # --ignore-installed creates local overrides rather than editing shared
    # packages. Dependencies are subsequently resolved with those pins in place.
    packages = [name + '==' + version for name, version in PINS.items()]
    subprocess.run([str(python), '-m', 'pip', 'install', '--no-cache-dir', '--ignore-installed',
                    '--no-deps', *packages], cwd=ROOT, env=env, check=True)
    subprocess.run([str(python), '-m', 'pip', 'install', '--no-cache-dir',
                    'torch==' + EXPECTED_TORCH, *packages], cwd=ROOT, env=env, check=True)
    result = json.loads(subprocess.check_output([str(python), '-c', metadata_code()],
                        cwd=ROOT, env=env, text=True))
    if result['versions']['torch'] != EXPECTED_TORCH or any(result['versions'][n] != v for n, v in PINS.items()):
        raise RuntimeError('Omni environment versions differ from the pinned profile.')
    # qwen-omni-utils imports audioread directly; recent librosa versions no
    # longer install it transitively. Validate the actual offline import path.
    subprocess.run([str(python), '-c',
        'from pandora.offline import enforce_offline; enforce_offline(); '
        'import torch; '
        'from transformers import Qwen3OmniMoeForConditionalGeneration,Qwen3OmniMoeProcessor; '
        'from qwen_omni_utils import process_mm_info; '
        'assert not torch.cuda.is_initialized()'], cwd=ROOT, env=env, check=True)
    result.update(models_downloaded=False, model_loaded=False, gpu_initialized=False,
                  shared_torch_read_only=True, audio_implemented=True, audio_validated=False,
                  weights_include_talker=True, status='installed_not_inference_tested')
    (environment / 'pandora-runtime.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    return result


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    print(json.dumps(setup(), indent=2))


if __name__ == '__main__':
    main()
