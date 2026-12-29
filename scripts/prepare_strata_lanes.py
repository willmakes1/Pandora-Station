"""Install only a pinned, locally built Pandora Strata worker alongside DFlash2.

This does not repin imported executables, install models, start a worker or edit
a profile. Build maintainers review the artifact separately before pinning it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from pandora import strata_runtime as strata


def install(source: Path, *, version: int = 1) -> Path:
    if sys.platform != 'win32':
        raise RuntimeError('This component is for Windows CUDA sm86.')
    strata.parallel_files()
    source = source.resolve(strict=True)
    from pandora.config import validate_strata_lane_version
    version = validate_strata_lane_version(version)
    pin_file = strata.shared_lanes_pin(version)
    pin = json.loads(pin_file.read_text(encoding='utf-8'))
    if pin.get('version', 1) != version:
        raise ValueError('Shared Lanes worker version does not match the requested version.')
    if pin.get('commit') != strata.SHARED_LANES_COMMIT or pin.get('rows') != strata.SHARED_LANES_SPEC:
        raise ValueError('Unexpected Shared Lanes version.')
    def verify(file):
        if not file.is_file() or file.stat().st_size != pin['size']:
            raise ValueError('Unexpected Shared Lanes file size.')
        with file.open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != pin['sha256']:
                raise ValueError('This build does not match the reviewed Shared Lanes worker.')
    verify(source)
    dest = strata.shared_lanes_path(version)
    if dest.parent.exists() or dest.parent.is_symlink():
        # Never overwrite the existing installation, including a partial one.
        return strata.shared_lanes_files(version=version)[0]
    with tempfile.TemporaryDirectory(dir=dest.parent.parent, prefix='lanes-staging-') as tmp:
        stage = Path(tmp) / 'component'
        stage.mkdir()
        shutil.copyfile(source, stage / dest.name)
        verify(stage / dest.name)
        stage.rename(dest.parent)
    return strata.shared_lanes_files(version=version)[0]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('worker', type=Path, nargs='?', default=PROJECT/'tmp/lanes-build/main/strata.exe')
    parser.add_argument('--version', type=int, choices=(1, 2, 3), default=1)
    args = parser.parse_args()
    print(install(args.worker, version=args.version))
