"""Project images for the operator. No model calls, extra captures or directory scans.

Only completed host receipts produce pointers. Reading/decoding belongs to the
monitor worker, never to the agent tool thread or Qt's event loop.
"""
import hashlib
import json
from pathlib import Path, PurePosixPath
import re

from .mini_task_contract import RUN_OPERATIONS, relative_path


_IMAGE_EXTENSIONS = {'.png', '.jpg', '.jpeg', '.webp'}
_DESIGN_ID = re.compile(r'v[0-9]{4,}-[0-9a-f]{12}')
_SHA = re.compile('[0-9a-f]{64}')
_VISUAL = RUN_OPERATIONS | {'project', 'blender_preview', 'document_render', 'browser_test',
                            'review_artifact', 'design_review', 'design_review_views',
                            'design_add_render', 'design_add_views'}


def _allowed(controller):
    from .generation_diagnostics import _PRIVATE_GENERATION
    return (callable(getattr(controller, 'emit', None)) and not getattr(controller, '_closed', False)
            and not getattr(controller, '_private_analysis_active', False) and not _PRIVATE_GENERATION.get())


def _event(path, digest, label, *, project='', revision='', run='', source_path='', source='data', reviewed=False):
    if not _SHA.fullmatch(digest or ''):
        return None
    if source == 'design':
        if not _DESIGN_ID.fullmatch(path) or not path.endswith('-' + digest[:12]):
            return None
    elif PurePosixPath(relative_path(path)).suffix.lower() not in _IMAGE_EXTENSIONS:
        return None
    return dict(path=path, sha256=digest, source=source, label=label,
                project_path=relative_path(project) if project else '',
                source_path=relative_path(source_path) if source_path else '',
                revision=revision if _SHA.fullmatch(revision or '') else '', run_id=run,
                kind='review' if reviewed else 'capture')


def _parent(path):
    return path.rpartition('/')[0]


def _overlay(frame):
    """Only controller geometry and input categories belong in the local history."""
    trace = {}
    if frame.get('boxes'):
        trace['boxes'] = [list(b) for b in frame['boxes'][:24]]
    event = frame.get('input') or {}
    kind = event.get('type')
    if kind in ('key', 'wait', 'click', 'move', 'scroll', 'drag'):
        trace['input'] = kind.capitalize()
        if kind == 'key':
            # Never copy typed characters or chords into the display cache.
            key = (event.get('key') or '').lower()
            if key in ('left', 'right', 'up', 'down', 'enter', 'space', 'escape', 'tab'):
                trace['input'] = key.capitalize()
        elif 'x' in event and 'y' in event:
            trace['point'] = [event.get('to_x', event['x']), event.get('to_y', event['y'])]
    return trace


def _images(params, receipt):
    """Keep the exact identity and minimal presentation fields, never tool content."""
    from .visual_review_contract import current_review
    op = params['operation']
    if op == 'project':
        from .project_verification import _native_frame
        data = receipt['result']
        if not data.get('frame'):
            return
        raw = data['run']
        project = raw['project_path']
        # Reuse the native frame contract for run, revision, input and scope.
        run = _native_frame({'action': 'mini_task', 'parameters': params}, receipt, project)
        frame = run['frame']
        entry = raw.get('entry', '')
        path = '/'.join(filter(None, (project, entry))) if entry and entry != '.' else ''
        if data.get('test'):
            mode = json.loads(params['payload']).get('mode')
            if mode not in ('test', 'replay'):
                return
            # The native frame contract validates the entire trace, including
            # the terminal frame. Emit each retained step exactly once.
            for sample in data['test']['frames']:
                event = _event(sample['path'], sample['sha256'], f"{mode.capitalize()} · {sample['step']}",
                               project=project, revision=run['revision'], run=run['run_id'], source_path=path)
                if event:
                    yield dict(event, runtime=run['runtime'], test_id=data['test']['id'], trace=_overlay(sample))
            return
        event = _event(frame['path'], frame['sha256'], 'Frame captured', project=project,
                       revision=run['revision'], run=run['run_id'], source_path=path)
        if event:
            yield dict(event, runtime=run['runtime'])
    elif op in RUN_OPERATIONS:
        report = receipt.get('artifact_readback') or {}
        if (report.get('source') != 'pandora.workspace_execution' or not report.get('unchanged_during_readback')
                or report.get('data_version') != receipt.get('data_after')):
            return
        path = params['path']
        for item in receipt['artifact_observations']:
            if (item.get('ok') is True and item.get('artifact_origin') == 'persisted_data_readback'
                    and item.get('area') == '/data'):
                yield _event(item['path'], item['sha256'], 'Render' if op == 'run_blender' else 'Image output',
                             project=_parent(path), source_path=path, revision=receipt['after_manifest'].get(path))
    elif op in {'blender_preview', 'document_render'}:
        for row in receipt['outputs']:
            if row.get('area') != 'data':
                continue
            if op == 'document_render':
                page = re.fullmatch(r'page-(\d+)\.png', PurePosixPath(row['path']).name)
                if not page:
                    continue
                label = 'Page ' + str(int(page[1]))
            else:
                preview = receipt['scene_tool']
                if row['path'] != preview['image']['path']:
                    continue
                label = ' · '.join(filter(None, ['Blender', preview.get('view'), preview.get('mode')]))
            yield _event(row['path'], row['sha256'], label, project=_parent(params['path']),
                         revision=receipt.get('source_sha256'))
    elif op == 'browser_test':
        # This operation renders saved local files on a private loopback site.
        # Online browser sessions, login and external browsing have no route here.
        item = receipt.get('screenshot') or {}
        if receipt.get('scope') == 'actual_local_browser_check' and item.get('area') == 'data':
            path = params['path']
            test = receipt.get('test') or {}
            for sample in test.get('frames', [])[:4]:
                if sample.get('area') == 'data':
                    event = _event(sample['path'], sample['sha256'], f"Local web · {sample['step']}",
                                   project=_parent(path), source_path=path if receipt.get('area') == 'work' else '')
                    if event:
                        yield dict(event, runtime='web', test_id=test['id'], trace=_overlay(sample))
            if test.get('frames') and test['frames'][-1]['sha256'] == item['sha256']:
                return
            yield _event(item['path'], item['sha256'], 'Local website', project=_parent(path),
                         source_path=path if receipt.get('area') == 'work' else '')
    elif op == 'review_artifact':
        artifact = receipt.get('artifact') or {}
        review = receipt.get('visual_review') or {}
        if (receipt.get('execution_scope') == 'read_only_visual_review' and current_review(review)
                and not review.get('reused') and not review.get('no_new_evidence')
                and review.get('review_stage') != 'reference'
                and artifact.get('image_decoded') is True and receipt.get('path') == params['path']):
            yield _event(params['path'], artifact['sha256'], 'Frame reviewed', reviewed=True,
                         project=receipt.get('design_project', ''))
    elif op in {'design_add_render', 'design_add_views', 'design_review', 'design_review_views'}:
        result = receipt['result']
        if op in {'design_add_render', 'design_add_views'}:
            images = [result['image']] if op == 'design_add_render' else result['images']
            for image in images:
                yield _event(image['id'], image['sha256'], 'Render · ' + (image.get('view') or 'Saved'),
                             source='design', project=receipt['project'])
        else:
            for item in [result] if op == 'design_review' else result['reviews']:
                review = item['review']
                if (current_review(review) and review.get('image_id') == item['image_id']
                        and review.get('review_stage') != 'reference'
                        and not review.get('reused') and not review.get('no_new_evidence')):
                    yield _event(item['image_id'], review['source_sha256'], 'Design reviewed',
                                 source='design', project=receipt['project'], reviewed=True)


def publish_receipt(controller, activity_id, params, receipt):
    """A failed display notification must never turn a completed tool into a retry."""
    try:
        op = params['operation']
        if (op not in _VISUAL or receipt.get('ok') is not True or receipt.get('operation') != op
                or not _allowed(controller)):
            return
        for event in _images(params, receipt):
            if event:
                # Design images are immutable profile assets. Use the same key as
                # their generated-image event, regardless of VM session.
                session = '' if event['source'] == 'design' else receipt['session_id']
                controller.emit('visual_output', visual=dict(event, session_id=session,
                                activity_id=activity_id, operation=op))
    except Exception:
        return


def publish_generated(controller, event):
    """Use a local gallery ID only. Never expose prompts or reference paths."""
    try:
        if not _allowed(controller):
            return
        metadata = event['metadata']
        path = Path(event['path'])
        if not re.fullmatch(r'[0-9]{8}T[0-9]{6}-[a-f0-9]{10}\.png', path.name):
            return
        project = metadata.get('design_project', '')
        design_id = metadata.get('design_image_id') if project else None
        item = _event(design_id or path.name, metadata['image_sha256'], 'Generated image',
                      source='design' if design_id else 'generated', project=project)
        if item:
            controller.emit('visual_output', visual=dict(item, session_id='', activity_id=path.stem,
                            already_visible=bool(event.get('fullscreen')),
                            operation='generate_image'))
    except Exception:
        return


def read_visual(event):
    """Fetch only the identified bytes within the active workspace or gallery."""
    from .design_history import DesignHistory, MAX_IMAGE_BYTES, generated_bytes
    source, path = event['source'], relative_path(event['path'])
    if source == 'generated':
        if not re.fullmatch(r'[0-9]{8}T[0-9]{6}-[a-f0-9]{10}\.png', path):
            raise ValueError('Invalid gallery image.')
        from .config import DATA
        folder = DATA / 'generated_images'
        if folder.resolve() != DATA.resolve() / 'generated_images':
            raise ValueError('Linked gallery folder.')
        body = generated_bytes(path[:-4], root=folder)
    elif source == 'design' and _DESIGN_ID.fullmatch(path):
        history = DesignHistory()
        project = event['project_path']
        row = history.entry(history.read(project), path)
        if (row['file'] not in {path + ext for ext in _IMAGE_EXTENSIONS} or row['kind'] not in {'render', 'concept'}
                or row['sha256'] != event['sha256'] or not 0 < row['bytes'] <= MAX_IMAGE_BYTES):
            raise ValueError('Invalid design image.')
        asset = history._path(project) / row['file']
        if asset.is_symlink() or not asset.is_file() or asset.stat().st_size != row['bytes']:
            raise ValueError('Design image is missing or changed.')
        with asset.open('rb') as stream:
            body = stream.read(row['bytes'] + 1)
    elif source == 'data' and PurePosixPath(path).suffix.lower() in _IMAGE_EXTENSIONS:
        from .peer_work import configured_sandbox_client
        from .workspace_backend import workspace_config_path
        from .vm_file_client import VMFileClient
        # Use the existing operator transport. A preview must never install or
        # synchronize a runtime, open another workspace, or use a host path.
        files = VMFileClient(sandbox=configured_sandbox_client(workspace_config_path()))
        session = files.default_workspace
        if not session or session != event['session_id']:
            raise ValueError('The active workspace changed.')
        size, body = files.read(session, 'data', path, maximum=MAX_IMAGE_BYTES)
        if size != len(body):
            raise ValueError('Incomplete visual transfer.')
    else:
        raise ValueError('Unsupported visual source.')
    if not 0 < len(body) <= MAX_IMAGE_BYTES or hashlib.sha256(body).hexdigest() != event['sha256']:
        raise ValueError('The image changed since this event.')
    return body
