"""Copy observed reference/image assets into the fixed VM import area."""
from contextlib import contextmanager
from pathlib import Path
import re

from .mini_task_contract import validate_mini_task
from .reference_library import open_reference_asset, _source, _file_digest


def safe_asset_name(name):
    """Preserve useful names while excluding platform path metacharacters."""
    name = re.sub(r'[^\w .()\-]', '_', name, flags=re.UNICODE).strip(' .')
    if not name:
        name = 'asset.bin'
    suffix = Path(name).suffix[:20]
    stem = name[:-len(suffix)] if suffix else name
    while len((stem + suffix).encode('utf8')) > 240:
        stem = stem[:-1]
    return stem + suffix


@contextmanager
def resolved_asset(params, *, controller=None, reference_root=None, cancel=None):
    validate_mini_task(params)
    if params['source'] == 'reference':
        with open_reference_asset(params['id'], root=reference_root, cancel=cancel) as item:
            yield item
    elif params['source'] == 'design':
        from .design_prerequisites import history_for
        history = history_for(getattr(controller, 'memory', None))
        path = history.image_path(params['project'], params['id'])
        with _source(path, path.parent, cancel) as (source, key):
            digest = _file_digest(source, key, cancel)
            yield source, {'name': path.name, 'bytes': key[2], 'sha256': digest}
    else:
        memory = getattr(controller, 'memory', None)
        if memory is None:
            raise RuntimeError('Generated image inventory is unavailable')
        path = memory.resolve_owned_image(params['id'])
        # The existing inventory validates the parent-owned generation sidecar.
        # Read the same regular source through its checked handle throughout.
        with _source(path, path.parent, cancel) as (source, key):
            digest = _file_digest(source, key, cancel)
            yield source, {'name': path.name, 'bytes': key[2], 'sha256': digest}


def import_asset(params, *, controller, files, session_id, request_id, cancel, check, reference_root=None):
    check()
    with resolved_asset(params, controller=controller, reference_root=reference_root, cancel=cancel) as (source, metadata):
        check()
        result = files.upload(session_id, source, name=safe_asset_name(metadata['name']),
                              size=metadata['bytes'], sha256=metadata['sha256'], request_id=request_id,
                              cancel=cancel, check=check)
        check()
    return dict(result, source_kind=params['source'], source_id=params['id'],
                source_name=metadata['name'], execution_scope='mini_vm_asset_import',
                instruction='Use the returned /data path from Python or Blender; archives remain unextracted and unexecuted.')
