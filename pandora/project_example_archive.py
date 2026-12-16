"""Streaming, lossless project-example archives. Nothing is executed or redacted."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import unicodedata
import zipfile

FORMAT = 'pandora-project-example'
VERSION = 1
EXTENSION = '.pandora-project.zip'
MANIFEST = 'manifest.json'
MAX_MANIFEST_BYTES = 64 * 1024**2
MAX_ENTRIES = 200_000
MAX_TOTAL_BYTES = 1024**4
CHUNK = 1024**2


def _json(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(',', ':'))


def _hash(value):
    return hashlib.sha256(_json(value).encode('utf8')).hexdigest()


def _unique_json(value):
    def pairs(rows):
        result = {}
        for key, item in rows:
            if key in result:
                raise ValueError('Duplicate project metadata field.')
            result[key] = item
        return result
    return json.loads(value, object_pairs_hook=pairs,
        parse_constant=lambda value: (_ for _ in ()).throw(ValueError('Non-finite project metadata.')))


def _path(value):
    if (not isinstance(value, str) or not value or any(c in value for c in '\\:<>"|?*')
            or any(ord(c) < 32 for c in value)):
        raise ValueError('Project paths must be relative portable POSIX paths.')
    path = PurePosixPath(value)
    reserved = {'CON', 'PRN', 'AUX', 'NUL', *(f'COM{i}' for i in range(1, 10)), *(f'LPT{i}' for i in range(1, 10))}
    if (path.is_absolute() or path.as_posix() != value
            or any(p in {'', '.', '..'} or p.endswith((' ', '.')) or p.split('.')[0].upper() in reserved for p in path.parts)):
        raise ValueError('Project archive contains traversal or an ambiguous filename.')
    return value


def _unlinked(path):
    path = Path(path).absolute()
    for part in (path, *path.parents):
        if part.is_symlink() or getattr(part, 'is_junction', lambda: False)():
            raise ValueError('Project package paths cannot contain links or junctions.')
    return path


def _digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _fingerprint(value):
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def _validate_manifest(value):
    if (not isinstance(value, dict) or value.get('format') != FORMAT
            or type(value.get('format_version')) is not int or value['format_version'] != VERSION):
        raise ValueError('Unsupported project example format.')
    if not isinstance(value.get('name'), str) or not value['name'].strip():
        raise ValueError('Project example needs a name.')
    if not isinstance(value.get('description', ''), str) or not isinstance(value.get('start_prompt'), str):
        raise ValueError('Project description and start prompt must be text.')
    if not isinstance(value.get('project', {}), dict) or not isinstance(value.get('definitions'), dict):
        raise ValueError('Project example needs structured project and definition metadata.')
    if not isinstance(value.get('files'), list) or len(value['files']) > MAX_ENTRIES:
        raise ValueError('Invalid project file inventory.')
    if value.get('content_sha256') != _hash({k: v for k, v in value.items() if k != 'content_sha256'}):
        raise ValueError('Project manifest checksum does not match.')
    seen, total = {MANIFEST.casefold()}, 0
    for row in value['files']:
        if (not isinstance(row, dict) or set(row) - {'archive_path', 'bytes', 'sha256', 'mode'}
                or not {'archive_path', 'bytes', 'sha256'} <= row.keys()):
            raise ValueError('Invalid project file descriptor.')
        name = _path(row['archive_path'])
        key = unicodedata.normalize('NFC', name).casefold()
        if key in seen:
            raise ValueError('Duplicate, case-colliding or overlapping project path.')
        seen.add(key)
        if type(row['bytes']) is not int or row['bytes'] < 0 or not _fingerprint(row['sha256']):
            raise ValueError('Invalid project file size or checksum.')
        if 'mode' in row and (type(row['mode']) is not int or not 0 <= row['mode'] <= 0o777):
            raise ValueError('Project file mode must contain ordinary permission bits only.')
        total += row['bytes']
    if any('/'.join(parts[:index]) in seen
           for name in seen for parts in [name.split('/')] for index in range(1, len(parts))):
        raise ValueError('Overlapping project archive paths.')
    if total > MAX_TOTAL_BYTES:
        raise ValueError('Project package exceeds the supported 1 TiB unpacked size.')
    return total


def write_archive(destination, metadata, files):
    """Copy exactly selected regular files; fail if any reviewed bytes changed."""
    destination = _unlinked(destination)
    if not destination.name.endswith(EXTENSION):
        raise ValueError('Use the ' + EXTENSION + ' extension.')
    if destination.exists():
        raise FileExistsError('Choose a new project package filename.')
    if not isinstance(metadata, dict) or set(metadata) & {'format', 'format_version', 'files', 'content_sha256'}:
        raise ValueError('Project metadata contains reserved package fields.')
    rows = []
    for row in files:
        mode = row.get('mode')
        if mode is None:
            mode = _unlinked(row['source_path']).stat().st_mode
        if type(mode) is not int or mode < 0:
            raise ValueError('Invalid selected file permission metadata.')
        rows.append(dict(row, mode=mode & 0o777))
    manifest = {'format': FORMAT, 'format_version': VERSION, **deepcopy(metadata),
                'files': [{k: row[k] for k in ('archive_path', 'bytes', 'sha256', 'mode')} for row in rows]}
    manifest['content_sha256'] = _hash(manifest)
    _validate_manifest(manifest)
    encoded = (_json(manifest) + '\n').encode('utf8')
    if len(encoded) > MAX_MANIFEST_BYTES:
        raise ValueError('Project manifest exceeds 64 MiB.')
    destination.parent.mkdir(parents=True, exist_ok=True)
    created = False
    try:
        with destination.open('xb') as output:
            created = True
            with zipfile.ZipFile(output, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6, allowZip64=True) as archive:
                archive.writestr(MANIFEST, encoded)
                for row in rows:
                    source = _unlinked(row['source_path'])
                    before = source.stat()
                    if not stat.S_ISREG(before.st_mode) or before.st_size != row['bytes']:
                        raise ValueError('Selected project file changed; refresh the preview.')
                    digest, copied = hashlib.sha256(), 0
                    info = zipfile.ZipInfo(row['archive_path'])
                    info.compress_type = zipfile.ZIP_DEFLATED
                    info.external_attr = (stat.S_IFREG | row['mode']) << 16
                    with source.open('rb') as incoming, archive.open(info, 'w', force_zip64=True) as outgoing:
                        if os.fstat(incoming.fileno()).st_ino != before.st_ino:
                            raise ValueError('Selected project file changed before reading.')
                        while block := incoming.read(CHUNK):
                            copied += len(block)
                            if copied > row['bytes']:
                                raise ValueError('Selected project file grew while exporting.')
                            digest.update(block); outgoing.write(block)
                    after = source.stat()
                    if (copied != row['bytes'] or digest.hexdigest() != row['sha256']
                            or (after.st_ino, after.st_size, after.st_mtime_ns) != (before.st_ino, before.st_size, before.st_mtime_ns)):
                        raise ValueError('Selected project file changed; refresh the preview.')
            output.flush(); os.fsync(output.fileno())
        return {'path': str(destination), 'manifest': manifest, 'package_sha256': _digest(destination),
                'bytes': destination.stat().st_size, 'status': 'exported', 'executed': False}
    except BaseException:
        if created:
            _unlinked(destination).unlink(missing_ok=True)
        raise


def _checked_archive(archive):
    infos = archive.infolist()
    if len(infos) > MAX_ENTRIES + 1:
        raise ValueError('Project archive has too many members.')
    seen = set()
    for info in infos:
        name = _path(info.filename)
        key = unicodedata.normalize('NFC', name).casefold()
        mode = info.external_attr >> 16
        if key in seen or info.is_dir() or stat.S_ISLNK(mode) or stat.S_IFMT(mode) not in (0, stat.S_IFREG):
            raise ValueError('Duplicate or non-regular project archive entry.')
        if info.flag_bits & 1:
            raise ValueError('Encrypted project entries are not supported.')
        seen.add(key)
    try:
        info = archive.getinfo(MANIFEST)
    except KeyError as exc:
        raise ValueError('Project manifest is missing.') from exc
    if info.file_size > MAX_MANIFEST_BYTES:
        raise ValueError('Project manifest exceeds 64 MiB.')
    manifest = _unique_json(archive.read(info).decode('utf8'))
    total = _validate_manifest(manifest)
    expected = {row['archive_path']: row for row in manifest['files']}
    if {i.filename for i in infos} != {MANIFEST, *expected}:
        raise ValueError('Project archive contains missing or undeclared files.')
    for name, row in expected.items():
        if archive.getinfo(name).file_size != row['bytes']:
            raise ValueError('Project file size differs from its manifest.')
    return manifest, total


def _stream_files(archive, manifest, destination=None):
    for row in manifest['files']:
        digest, copied = hashlib.sha256(), 0
        target = None
        if destination is not None:
            target = _unlinked(destination.joinpath(*row['archive_path'].split('/')))
            if not target.is_relative_to(destination):
                raise ValueError('Project extraction escaped its new directory.')
            target.parent.mkdir(parents=True, exist_ok=True)
        outgoing = target.open('xb') if target else None
        try:
            with archive.open(row['archive_path']) as incoming:
                while block := incoming.read(CHUNK):
                    copied += len(block)
                    if copied > row['bytes']:
                        raise ValueError('Project file exceeds its declared size.')
                    digest.update(block)
                    if outgoing: outgoing.write(block)
            if copied != row['bytes'] or digest.hexdigest() != row['sha256']:
                raise ValueError('Project file checksum does not match.')
        finally:
            if outgoing: outgoing.close()
        if target is not None and os.name != 'nt':
            # Preserve executable intent, not foreign ownership/world-write or
            # privilege bits. Windows carries the mode for later VM transfer.
            os.chmod(target, 0o700 if row.get('mode', 0) & 0o111 else 0o600)


def inspect_archive(path):
    path = _unlinked(path)
    before = path.stat()
    with zipfile.ZipFile(path) as archive:
        manifest, total = _checked_archive(archive)
        _stream_files(archive, manifest)
    digest = _digest(path)
    after = path.stat()
    if (before.st_ino, before.st_size, before.st_mtime_ns) != (after.st_ino, after.st_size, after.st_mtime_ns):
        raise ValueError('Project package changed during inspection.')
    return {'manifest': manifest, 'package_sha256': digest, 'path': str(path),
            'bytes': before.st_size, 'unpacked_bytes': total, 'file_count': len(manifest['files']), 'executed': False}


def extract_archive(path, destination, *, expected_sha256):
    """Verify and extract into an exclusively created destination."""
    path, destination = _unlinked(path), _unlinked(destination)
    if not _fingerprint(expected_sha256) or _digest(path) != expected_sha256:
        raise ValueError('Project package changed since review.')
    if destination.exists():
        raise FileExistsError('Project import destination already exists.')
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Exclusively reserve the destination before writing. Portable rename() can
    # replace an empty directory on POSIX, so do not use it as a no-clobber gate.
    destination.mkdir()
    stage = destination
    committed = False
    try:
        with zipfile.ZipFile(path) as archive:
            manifest, total = _checked_archive(archive)
            if shutil.disk_usage(stage).free < total + MAX_MANIFEST_BYTES:
                raise OSError('Insufficient free space for this project.')
            _stream_files(archive, manifest, stage)
        if _digest(path) != expected_sha256:
            raise ValueError('Project package changed during import.')
        (stage/MANIFEST).write_text(_json(manifest)+'\n',encoding='utf8')
        committed = True
        return {'path': str(destination), 'manifest': manifest, 'package_sha256': expected_sha256,
                'file_count': len(manifest['files']), 'unpacked_bytes': total, 'executed': False}
    finally:
        if not committed and stage.exists():
            # This exact destination was exclusively created above.
            checked = _unlinked(stage)
            if checked != destination or checked.parent != destination.parent:
                raise ValueError('Project import cleanup escaped its stage.')
            shutil.rmtree(checked)
