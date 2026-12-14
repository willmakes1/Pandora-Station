"""Install bundled, hash-verified software only. Never fetch or load a model."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
try:
    from profile_paths import resolve_paths
except ModuleNotFoundError:
    from distribution.installer.profile_paths import resolve_paths


def safe(root, relative):
    value = PurePosixPath(relative)
    if value.is_absolute() or '..' in value.parts or ':' in str(value) or '\\' in str(value):
        raise ValueError('Unsafe runtime member')
    result = root.joinpath(*value.parts).resolve()
    if not result.is_relative_to(root.resolve()):
        raise ValueError('Runtime member escaped root')
    return result


def digest(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def verify(path, expected):
    if path.is_symlink() or not path.is_file() or path.stat().st_size != expected['size'] or digest(path) != expected['sha256']:
        raise ValueError('Runtime payload failed verification: ' + path.name)


def install(app_root, payload_root, download_root=None):
    app_root, payload_root = Path(app_root).resolve(), Path(payload_root).resolve()
    shared_root = Path(resolve_paths(app_root)['shared_root'])
    def runtime_target(value):
        relative = PurePosixPath(value)
        if relative.parts[:2] != ('user_data', 'runtime'):
            raise ValueError('Software target outside runtime tree')
        return safe(shared_root, relative.relative_to('user_data').as_posix())
    manifest = json.loads((payload_root.parent / 'runtime_manifest.json').read_text(encoding='utf8'))
    if manifest.get('schema_version') != 1 or manifest.get('models_included') is not False:
        raise ValueError('Unsupported runtime payload manifest')
    pending = []
    for component in manifest['components']:
        target = runtime_target(component['target'])
        for relative, expected in component['files'].items():
            source = safe(payload_root / 'runtimes' / component['id'], relative)
            if not source.exists() and download_root is not None:
                source = safe(Path(download_root) / 'runtimes' / component['id'], relative)
            destination = safe(target, relative)
            verify(source, expected)
            if destination.exists():
                verify(destination, expected)  # Preserve unexpected recipient changes.
            else:
                pending.append((source, destination))
    disk_root = next(path for path in (shared_root, *shared_root.parents) if path.exists())
    free = shutil.disk_usage(disk_root).free
    needed = sum(source.stat().st_size for source, _ in pending)
    if free < needed + 512 * 1024**2:
        raise OSError('Insufficient disk space for bundled runtimes and working headroom')
    for source, destination in pending:
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)

    # 9B's generic launcher uses this stable path; Qwen4 retains the pinned
    # alternative-runtime path. Hardlinks avoid duplicate bundled DLL storage.
    llama = next(c for c in manifest['components'] if c['id'] == 'llama_cpp_qwen4')
    source_root = runtime_target(llama['target'])
    alias_root = shared_root / 'runtime/llama.cpp'
    alias_root.mkdir(parents=True, exist_ok=True)
    for relative, expected in llama['files'].items():
        if relative == 'verified.json':
            continue
        source, target = safe(source_root, relative), safe(alias_root, relative)
        if target.exists():
            verify(target, expected)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            target.hardlink_to(source)
        except OSError:
            shutil.copyfile(source, target)

    gpu = next(c for c in manifest['components'] if c['id'] == 'image_vulkan')
    folder = runtime_target(gpu['target'])
    artifacts = {}
    for relative, expected in gpu['files'].items():
        if not relative.startswith('bin/') or Path(relative).suffix.lower() not in {'.dll', '.exe'}:
            continue
        path = safe(folder, relative)
        artifacts[path.name] = {'path': str(path), 'size_bytes': expected['size'],
                                'sha256': expected['sha256'], 'mtime_ns': path.stat().st_mtime_ns}
    profile = {'schema_version': 1, 'id': 'sdcpp-master-1053-5a1ba5d-vulkan',
               'release': 'master-1053-5a1ba5d', 'commit': '5a1ba5d895bec4e07deab80d6d791721cd59d9c2',
               'backend': 'vulkan', 'device': 'vulkan0', 'artifacts': artifacts,
               'files': {'server': artifacts['sd-server.exe'], 'cli': artifacts['sd-cli.exe']}}
    (folder / 'profile.json').write_text(json.dumps(profile, indent=2) + '\n', encoding='utf8')
    print('Verified local inference runtimes installed. No models were downloaded or started.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--app-root', type=Path, required=True)
    parser.add_argument('--payload-root', type=Path, required=True)
    parser.add_argument('--download-root', type=Path)
    args = parser.parse_args()
    install(args.app_root, args.payload_root, args.download_root)
