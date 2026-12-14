"""Build an operator source transfer, never copy a live VM or application data."""
from __future__ import annotations
import argparse
from pathlib import Path
import tarfile


def build(app: Path, installer: Path, payloads: Path | None, output: Path):
    sources = []
    for path in sorted((app / 'pandora').glob('*')):
        if (path.is_file() and not path.is_symlink() and not path.name.startswith(('.', 'private_', '_private'))
                and (path.suffix in {'.py', '.md'} or path.name == 'install_document_runtime.sh')):
            sources.append((path, 'pandora/' + path.name))
    for path in sorted((installer / 'workspace').glob('*')):
        if path.is_file() and not path.is_symlink() and path.suffix in {'.py', '.sh', '.json', '.md'}:
            sources.append((path, 'workspace/' + path.name))
    avatar = app / 'assets/avatar/harley/harley.glb'
    if avatar.is_file() and not avatar.is_symlink():
        sources.append((avatar, 'assets/harley.glb'))
    if payloads:
        for name in ('OrcaSlicer_Linux_AppImage_Ubuntu2404_V2.5.3.AppImage', 'orca-source-40c0512.tar.gz'):
            path = payloads / 'workspace' / name
            if path.is_file() and not path.is_symlink():
                sources.append((path, 'payloads/' + name))
    if not any(name == 'pandora/mini_task_executor.py' for _, name in sources):
        raise ValueError('Missing application executor source')
    output.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(output, 'w:gz') as archive:
        for path, name in sources:
            info = archive.gettarinfo(str(path), arcname=name)
            info.uid = info.gid = 0
            info.uname = info.gname = ''
            info.mode = 0o644
            with path.open('rb') as stream:
                archive.addfile(info, stream)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for key in ('app', 'installer', 'output'):
        parser.add_argument('--' + key, type=Path, required=True)
    parser.add_argument('--payloads', default='')
    args = parser.parse_args()
    build(args.app, args.installer, Path(args.payloads) if args.payloads else None, args.output)
