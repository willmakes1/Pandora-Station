"""Offline document facade. Saved Python may call ``build(spec)``.

The fixed document runner also uses ``invoke`` for readback, rendering and
recalculation. Ordinary Python retains its existing no-process syscall policy;
importing this module never grants permission to start an office process.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import stat

PREFIX = 'PANDORA_DOCUMENT='
FORMATS = frozenset({'pdf', 'docx', 'pptx', 'xlsx'})
MAX_SPEC_BYTES = 16 * 1024**2
MAX_DOCUMENT_BYTES = 4 * 1024**3


def relative(value, mount='data'):
    if not isinstance(value, str):
        raise ValueError('Document paths must be text')
    if value.startswith('/' + mount + '/'):
        value = value[len(mount) + 2:]
    if (not value or len(value) > 240 or PurePosixPath(value).is_absolute()
            or '\\' in value or ':' in value or any(ord(char) < 32 for char in value)
            or any(part in {'', '.', '..'} for part in value.split('/'))):
        raise ValueError('Document paths must stay under /' + mount)
    return value


def safe_path(root, value, *, mount='data', existing=False):
    root = Path(root)
    name = relative(value, mount)
    target = root / name
    for node in (root, *(root.joinpath(*name.split('/')[:index]) for index in range(1, len(name.split('/')) + 1))):
        try:
            info = node.lstat()
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400:
            raise ValueError('Document paths cannot follow symlinks or reparse points')
        if node != target and not stat.S_ISDIR(info.st_mode):
            raise ValueError('Document path parent /' + mount + '/' + node.relative_to(root).as_posix() + ' must be a directory')
    if not target.resolve().is_relative_to(root.resolve()):
        raise ValueError('Document path escaped its workspace')
    if existing:
        info = target.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError('Document inputs must be independent regular files')
        if info.st_size > MAX_DOCUMENT_BYTES:
            raise ValueError('Document exceeds the file size limit')
    return target


def _new(root, value):
    target = safe_path(root, value)
    if target.exists():
        raise FileExistsError('Output already exists; choose a new revision: ' + relative(value))
    return target


def _identity(path, root):
    name = path.relative_to(root).as_posix()
    target = safe_path(root, name, existing=True)
    before = target.stat()
    digest = hashlib.sha256()
    with target.open('rb') as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    after = target.stat()
    if (before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns):
        raise RuntimeError('Document changed during readback')
    return {'path': name, 'sha256': digest.hexdigest(), 'bytes': after.st_size}


def _inspect(path, offset=0, limit=20):
    if path.suffix.lower() == '.xlsx':
        try:
            from .document_spreadsheets import inspect_workbook
        except ImportError:
            from document_spreadsheets import inspect_workbook
        return inspect_workbook(path, offset=offset, limit=limit)
    if path.suffix.lower().lstrip('.') not in FORMATS:
        raise ValueError('Supported documents are PDF, DOCX, PPTX and XLSX')
    try:
        from .document_publications import inspect_publication
    except ImportError:
        from document_publications import inspect_publication
    return inspect_publication(path, offset=offset, limit=limit)


def _write_manifest(root, name, result):
    target = _new(root, name)
    target.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive publication; never replace a previous manifest or saved output.
    with target.open('x', encoding='utf8', newline='\n') as stream:
        json.dump(result, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write('\n')
    result['manifest_path'] = relative(name)
    result['artifacts'].append(_identity(target, root))
    return result


def build_paths(spec):
    """Check both paths before a template is saved or a build is dispatched."""
    if not isinstance(spec, dict) or not isinstance(spec.get('format'), str) or spec['format'] not in FORMATS:
        raise ValueError('Document specification requires format pdf, docx, pptx or xlsx')
    if not spec.get('output'):
        raise ValueError('Document specification requires a new /data output path')
    name = relative(spec.get('output'))
    if PurePosixPath(name).suffix.lower() != '.' + spec['format']:
        raise ValueError('Document output extension must match format')
    return name, relative(name + '.manifest.json')


def _build(spec, root, *, source_path=None, source_sha256=None):
    name, manifest_name = build_paths(spec)
    target = _new(root, name)
    _new(root, manifest_name)
    spec = dict(spec, output=name)
    if spec['format'] == 'xlsx':
        try:
            from .document_spreadsheets import build_workbook
        except ImportError:
            from document_spreadsheets import build_workbook
        built = build_workbook(spec, target)
    else:
        try:
            from .document_publications import build_publication
        except ImportError:
            from document_publications import build_publication
        built = build_publication(spec, target, root)
    observed = _identity(target, root)
    inspection = _inspect(target)
    result = {'ok': True, 'source': 'pandora.documents', 'operation': 'document_build',
              'path': source_path, 'source_sha256': source_sha256, 'output': name,
              'artifacts': [observed], 'inspection': inspection, 'reopened': True,
              'source_assets': built.get('source_assets', []),
              'correctness_verified': False, 'visual_review_performed': False}
    return _write_manifest(root, manifest_name, result)


def build(spec, output=None, *, asset_root=Path('/data')):
    """Build a new PDF/DOCX/PPTX/XLSX from a validated declarative specification."""
    if not isinstance(spec, dict):
        raise ValueError('Document specification must be an object')
    spec = dict(spec)
    if output is not None:
        spec['output'] = output
    encoded = json.dumps(spec, ensure_ascii=False, allow_nan=False, sort_keys=True).encode('utf8')
    return _build(spec, Path(asset_root), source_sha256=hashlib.sha256(encoded).hexdigest())


def _json_spec(raw):
    def unique(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError('Duplicate document specification key: ' + key)
            result[key] = value
        return result
    def finite(value):
        number = float(value)
        if not math.isfinite(number):
            raise ValueError('Document numbers must be finite')
        return number
    return json.loads(raw.decode('utf8'), object_pairs_hook=unique, parse_float=finite,
                      parse_constant=lambda value: (_ for _ in ()).throw(ValueError('Document numbers must be finite')))


def invoke(params, work_root=Path('/work'), data_root=Path('/data')):
    """Invoke the fixed document tool; inputs are names inside the mounted roots."""
    if not isinstance(params, dict):
        raise ValueError('Document request must be an object')
    root, work = Path(data_root), Path(work_root)
    operation = params.get('operation')
    if operation in {'document_build', 'document_edit'}:
        path = relative(params.get('path'), 'work')
        source = safe_path(work, path, mount='work', existing=True)
        if source.stat().st_size > MAX_SPEC_BYTES:
            raise ValueError('Document specification exceeds 16 MiB')
        raw = source.read_bytes()
        spec = _json_spec(raw)
        if operation == 'document_build':
            return _build(spec, root, source_path=path,
                          source_sha256=hashlib.sha256(raw).hexdigest())
        if not isinstance(spec, dict):
            raise ValueError('Document edit specification must be an object')
        original = safe_path(root, spec.get('source'), existing=True)
        before = _identity(original, root)
        if spec.get('source_sha256') != before['sha256']:
            raise ValueError('Source document revision changed; inspect the saved file and update the edit specification')
        name = relative(spec.get('output'))
        target = _new(root, name)
        manifest_name = name + '.manifest.json'
        _new(root, manifest_name)
        try:
            from .document_edits import edit_document
        except ImportError:
            from document_edits import edit_document
        edited = edit_document(original, target, spec)
        if _identity(original, root) != before:
            raise RuntimeError('Source document changed during editing')
        result = {'ok': True, 'source': 'pandora.documents', 'operation': operation,
                  'path': path, 'source_sha256': hashlib.sha256(raw).hexdigest(),
                  'edited_source': before, 'output': name, 'artifacts': [_identity(target, root)],
                  'inspection': _inspect(target), 'edit_count': edited['edit_count'],
                  'warnings': edited['warnings'], 'reopened': True,
                  'correctness_verified': False, 'visual_review_performed': False,
                  'calculation_verified': False}
        return _write_manifest(root, manifest_name, result)
    if operation not in {'document_inspect', 'document_render', 'document_calculate'}:
        raise ValueError('Unknown document operation')
    path = relative(params.get('path'))
    source = safe_path(root, path, existing=True)
    if source.suffix.lower().lstrip('.') not in FORMATS:
        raise ValueError('Supported documents are PDF, DOCX, PPTX and XLSX')
    before = _identity(source, root)
    offset, limit = params.get('offset', 0), params.get('limit', 10 if operation == 'document_render' else 20)
    if type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= 200:
        raise ValueError('Document pagination requires offset >= 0 and limit 1..200')
    result = {'ok': True, 'source': 'pandora.documents', 'operation': operation,
              'path': path, 'source_sha256': before['sha256'], 'artifacts': [],
              'correctness_verified': False, 'visual_review_performed': False}
    if operation == 'document_inspect':
        result.update(inspection=_inspect(source, offset, limit), reopened=True)
    elif operation == 'document_calculate':
        if source.suffix.lower() != '.xlsx':
            raise ValueError('Document calculation requires an XLSX workbook')
        name = relative(params.get('output'))
        target = _new(root, name)
        if target.suffix.lower() != '.xlsx':
            raise ValueError('Calculated output must be a new XLSX workbook')
        manifest_name = name + '.manifest.json'
        _new(root, manifest_name)
        try:
            from .document_office import office_convert
        except ImportError:
            from document_office import office_convert
        converted = office_convert(source, target, recalculate=True)
        result.update(output=name, artifacts=[_identity(target, root)], inspection=_inspect(target),
                      reopened=True, recalculated=converted.get('recalculated') is True,
                      calculation_verified=converted.get('calculation_verified') is True)
    else:
        import fitz
        if limit > 50:
            raise ValueError('Render at most 50 pages per call; request another page with a new output directory')
        name = relative(params.get('output'))
        destination = _new(root, name)
        destination.mkdir(parents=True, exist_ok=False)
        pdf = source
        if source.suffix.lower() != '.pdf':
            try:
                from .document_office import office_convert
            except ImportError:
                from document_office import office_convert
            pdf = destination / 'document.pdf'
            office_convert(source, pdf)
            result['artifacts'].append(_identity(pdf, root))
        previews = []
        with fitz.open(str(pdf)) as document:
            if document.needs_pass:
                raise ValueError('Encrypted PDF cannot be rendered')
            total = len(document)
            if offset >= total and total:
                raise ValueError('Render offset exceeds the document page count')
            end = min(offset + limit, total)
            for index in range(offset, end):
                page = document[index]
                area = page.rect.width * page.rect.height
                if not math.isfinite(area) or area <= 0:
                    raise ValueError('PDF page has invalid dimensions')
                scale = min(1.5, math.sqrt(16_000_000 / area))
                pixmap = page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False)
                target = destination / ('page-%04d.png' % (index + 1))
                with target.open('xb') as stream:
                    stream.write(pixmap.tobytes('png'))
                observed = _identity(target, root)
                result['artifacts'].append(observed)
                previews.append(dict(observed, page=index + 1, width=pixmap.width, height=pixmap.height))
        manifest_name = name + '/manifest.json'
        result.update(output=name, previews=previews, total_pages=total, offset=offset, limit=limit,
                      next_offset=end if end < total else None, more_pages=end < total,
                      inspection=_inspect(pdf, offset, limit), reopened=True)
    if _identity(source, root) != before:
        raise RuntimeError('Source document changed during the operation')
    if operation != 'document_inspect':
        return _write_manifest(root, manifest_name, result)
    return result
