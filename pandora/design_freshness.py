"""Compare captured render identities with bounded historical execution receipts.

This projection performs no IO or inference and never captures/reviews a render.
The caller supplies only recent_workspace_runs()'s validated host observations.
"""
import json
import math
import re

from .mini_task_contract import RUN_OPERATIONS, relative_path


def _digest(value):
    return isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value) is not None


def _epoch(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def _identity(image):
    source = image.get('source')
    identifier = image.get('id')
    if (not isinstance(source, dict) or not isinstance(identifier, str) or not 0 < len(identifier) <= 128
            or image.get('kind') != 'render' or source.get('kind') != 'workspace'
            or source.get('area') != 'data' or not _digest(image.get('sha256'))):
        return None
    path, session = source.get('path'), source.get('session_id')
    if (not isinstance(path, str) or len(path) > 768 or not isinstance(session, str)
            or not 0 < len(session) <= 128):
        return None
    try:
        if relative_path(path) != path:
            return None
    except (ValueError, UnicodeError):
        return None
    return session, path


def render_freshness(images, workspace_runs, *, max_chars=3000):
    """Report changed bytes, matching bytes, or unknown; never infer new geometry.

    Only the latest captured image per exact session/path matters. A newer run
    without that output hash makes freshness unknown, even after an earlier
    successful observation. Failed runs may still have observed changed bytes.
    """
    latest = {}
    for image in images if isinstance(images, (list, tuple)) else []:
        if not isinstance(image, dict):
            continue
        key = _identity(image)
        sequence = image.get('sequence')
        if key is None or type(sequence) is not int or sequence < 0:
            continue
        if key not in latest or sequence > latest[key]['sequence']:
            latest[key] = image
    runs = [row for row in (workspace_runs[:3] if isinstance(workspace_runs, (list, tuple)) else []) if isinstance(row, dict)
            and row.get('source') == 'host_saved_tool_receipt'
            and row.get('operation') in RUN_OPERATIONS
            and row.get('execution_started') is True
            and row.get('correctness_verified') is False
            and type(row.get('exit_code')) is int
            and _epoch(row.get('observed_epoch'))]
    rows, omitted = [], max(0, len(latest)-4)
    for (session, path), image in sorted(latest.items(), key=lambda pair: pair[1]['sequence'], reverse=True)[:4]:
        row = {'image_id': image['id'], 'path': path, 'session_id': session,
               'captured_sha256': image['sha256'], 'status': 'unknown',
               'current_visual_quality': 'unknown',
               'reason': 'No comparable execution output observation is available.'}
        candidates = [run for run in runs if run.get('session_id') == session]
        newest = max(candidates, key=lambda run: run['observed_epoch']) if candidates else None
        if newest is not None:
            row.update(activity_id=newest.get('activity_id'), observed_epoch=newest['observed_epoch'],
                       exit_code=newest['exit_code'])
            artifacts = newest.get('host_observed_artifacts')
            artifact = next((item for item in (artifacts[:4] if isinstance(artifacts, list) else [])
                if isinstance(item, dict) and item.get('path') == path and item.get('area') == '/data'
                and item.get('origin') == 'persisted_data_readback'
                and item.get('readback_status') in {'observed', 'partial'}
                and item.get('correctness_verified') is False and _digest(item.get('sha256'))), None)
            if artifact is None:
                row['reason'] = 'The newest execution has no retained hash for this exact render.'
            elif artifact['sha256'] == image['sha256']:
                row.update(status='matches_capture', observed_sha256=artifact['sha256'],
                           reason='Observed bytes match the captured image; this is not a current filesystem or quality check.')
            elif _epoch(image.get('created')) and newest['observed_epoch'] > image['created']:
                row.update(status='changed_since_capture', observed_sha256=artifact['sha256'],
                           current_visual_quality='new_output_not_captured_or_reviewed',
                           reason='Newer observed bytes differ. The saved critique describes the earlier capture only.')
            else:
                row['reason'] = 'The differing observation is not proven newer than this capture.'
        if len(json.dumps(rows + [row], ensure_ascii=False)) > max_chars:
            omitted += 1
        else:
            rows.append(row)
    return {'scope': 'captured_render_vs_historical_host_output_hashes', 'renders': rows,
            'omitted': omitted, 'changed_render_count': sum(row['status'] == 'changed_since_capture' for row in rows),
            'meaning': 'Saved critiques remain historical. Changed bytes have no inherited visual review. '
                       'Unknown does not mean unchanged. No camera, scene association, or geometry verification is inferred.'}
