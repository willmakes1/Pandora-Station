"""Build a small source-based Mac package from committed files, never user state."""
from pathlib import Path
import argparse
import hashlib
import subprocess
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('dist'))
    args = parser.parse_args()
    # Read blobs from HEAD, rather than copying the live working directory.
    rows = subprocess.check_output(['git', 'ls-tree', '-rz', 'HEAD'], cwd=ROOT).split(b'\0')
    entries = []
    for row in rows:
        if not row:
            continue
        metadata, raw_name = row.split(b'\t', 1)
        mode, kind, sha = metadata.split()
        name = raw_name.decode('utf8')
        parts = Path(name).parts
        if kind != b'blob' or mode not in {b'100644', b'100755'}:
            raise ValueError('Refusing linked or non-file entry: ' + name)
        if (any(p in {'user_data', '.venv', 'models', '.git'} or p.startswith('.env') for p in parts)
                or name.startswith('pandora/private_') or name.endswith(('.gguf', '.safetensors', '.key', '.pem'))):
            raise ValueError('Private/runtime material must not be committed: ' + name)
        entries.append((name, mode, sha))
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    target = out / 'Pandora-Station-macOS-v0.2.1.zip'
    prefix = 'Pandora-Station/'
    with zipfile.ZipFile(target, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for name, mode, sha in entries:
            contents = subprocess.check_output(['git', 'cat-file', 'blob', sha.decode()], cwd=ROOT)
            info = zipfile.ZipInfo(prefix + name)
            info.create_system = 3
            info.external_attr = (int(mode, 8) << 16)
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, contents)
    with zipfile.ZipFile(target) as archive:
        if archive.testzip() is not None:
            raise ValueError('Archive CRC verification failed.')
        if archive.getinfo(prefix + 'Pandora.command').external_attr >> 16 & 0o111 == 0:
            raise ValueError('Mac launcher lost its executable permission.')
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    target.with_suffix('.zip.sha256').write_text(digest + '  ' + target.name + '\n', encoding='utf8')
    print(f'{target.name}: {target.stat().st_size:,} bytes; SHA256 {digest}')


if __name__ == '__main__':
    main()
