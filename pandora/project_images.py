"""Read-only image discovery; metadata first, pixels only on selection."""
from collections import deque
from pathlib import Path, PurePosixPath
import os

from .mini_workspace_view import workspace_path


IMAGE_SUFFIXES = {'.png', '.jpg', '.jpeg', '.webp', '.gif', '.bmp', '.tif', '.tiff', '.svg', '.avif'}
DEPENDENCY_FOLDERS = {'.git', '.venv', 'venv', '__pycache__', 'node_modules'}
PREVIEW_BYTES = 64 * 1024**2


def local_images(root, cancelled):
    root = Path(root).resolve()
    for folder, directories, files in os.walk(root, followlinks=False):
        if cancelled.is_set():
            return
        directories[:] = [d for d in directories if not (Path(folder) / d).is_symlink()]
        for name in files:
            path = Path(folder) / name
            if path.suffix.lower() not in IMAGE_SUFFIXES or path.is_symlink():
                continue
            try:
                info = path.stat()
                relative = path.relative_to(root).as_posix()
            except OSError:
                continue
            yield dict(source='Generated', session='', area='', path=relative,
                       bytes=info.st_size, modified=info.st_mtime)


def workspace_images(client, session, cancelled, errors):
    """Use the same scoped transport as VM Files, including every listing page."""
    pending = deque((area, '', 0) for area in ('data', 'work'))
    visited = set()
    while pending and not cancelled.is_set():
        area, folder, offset = pending.popleft()
        key = (area, folder, offset)
        if key in visited:
            continue
        visited.add(key)
        try:
            page = client.entries(session, area, folder, offset)
            for entry in page['entries']:
                if cancelled.is_set():
                    return
                name = workspace_path(entry['name'])
                if '/' in name:
                    raise ValueError('Invalid name in workspace listing')
                path = f'{folder}/{name}' if folder else name
                if entry['directory']:
                    if name not in DEPENDENCY_FOLDERS:
                        pending.append((area, path, 0))
                elif PurePosixPath(name).suffix.lower() in IMAGE_SUFFIXES:
                    yield dict(source='Workspace', session=session, area=area, path=path,
                               bytes=entry['bytes'], modified=entry.get('modified', 0))
            more = page.get('next_offset')
            if more is not None:
                if type(more) is not int or more <= offset:
                    raise ValueError('Invalid workspace listing page')
                pending.appendleft((area, folder, more))
        except (OSError, ValueError, RuntimeError) as exc:
            errors.append(f'/{area}/{folder}: {exc}')


def image_key(row):
    return row['source'], row['session'], row['area'], row['path']


def local_image_path(root, row):
    root = Path(root).resolve()
    path = root.joinpath(workspace_path(row['path'])).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise OSError('The saved image is unavailable. Refresh the library.')
    return path


def read_preview(client, root, row):
    if row['source'] in {'Generated','Design'}:
        path = local_image_path(Path(root).parent / 'design_history' if row['source']=='Design' else root, row)
        with path.open('rb') as stream:
            body = stream.read(PREVIEW_BYTES + 1)
        size = len(body)
    else:
        size, body = client.read(row['session'], row['area'], row['path'], PREVIEW_BYTES)
    if size > PREVIEW_BYTES or size != len(body):
        raise ValueError('Image exceeds the 64 MiB preview budget. Use Save copy to view the full file.')
    return body


def design_images(history, project):
    board = history.read(project)
    active = next((r for r in board['images'] if r['id']==board['active_image_id']),None)
    for position, entry in enumerate(board['images']):
        yield dict(source='Design',session='',area='',path=project+'/'+entry['file'],
            bytes=entry['bytes'],modified=entry['created'],project=project,image_id=entry['id'],
            position=position,label=entry['label'],kind=entry['kind'],notes=entry['notes'],
            active=entry['id']==board['active_image_id'],reviews=entry.get('reviews',[]),
            generated_id=entry['source'].get('id') if entry['source'].get('kind')=='generated' else None,
            reference_generated_id=active['source'].get('id') if active and active['source'].get('kind')=='generated' else None,
            reference_path=project+'/'+active['file'] if active else None,
            reference_bytes=active['bytes'] if active else None)
