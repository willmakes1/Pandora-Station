"""Derived revision evidence; no model-authored completion flags or task choices."""
from copy import deepcopy
import hashlib
import json
from pathlib import PurePosixPath
import re

HEX = re.compile(r'[0-9a-f]{64}')
GEOMETRY = {'.blend', '.glb', '.gltf', '.stl', '.obj', '.ply', '.step', '.stp'}


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def artifact_revision(image):
    """Only captured geometry bytes establish a changed build, not renamed PNGs."""
    artifacts = (image.get('source') or {}).get('artifacts') or []
    # A scene can be captured alone by fixed preview or alongside its exports
    # by design_add_render. Extra exports must not invent a new scene revision.
    scenes = [row for row in artifacts if isinstance(row, dict)
              and PurePosixPath(str(row.get('path', ''))).suffix.lower() == '.blend'
              and isinstance(row.get('sha256'), str) and HEX.fullmatch(row['sha256'])]
    artifacts = scenes or artifacts
    content = sorted({(PurePosixPath(str(row.get('path', ''))).suffix.lower(), row.get('sha256'))
                      for row in artifacts if isinstance(row, dict)
                      and PurePosixPath(str(row.get('path', ''))).suffix.lower() in GEOMETRY
                      and isinstance(row.get('sha256'), str) and HEX.fullmatch(row['sha256'])})
    return _digest(content) if content else None


def issue_id(review, issue, *, criterion_id=None):
    identity = criterion_id or ' '.join(str(issue.get('observation', '')).casefold().split())
    return 'issue-' + _digest([review.get('objective_revision'), review.get('reference_id'), review.get('view'),
                              'criterion' if criterion_id else 'observation', identity])[:20]


def decorate_review(board, image, review):
    """Persist stable issue identities without changing a reviewer's assessment."""
    result = deepcopy(review)
    result['artifact_revision'] = artifact_revision(image)
    result['reference_sha256'] = next((r.get('sha256') for r in board.get('images', [])
                                      if r['id'] == result.get('reference_id')), None)
    for issue in result.get('issues', []):
        if isinstance(issue, dict) and issue.get('observation'):
            issue['issue_id'] = issue_id(result, issue)
    for criterion in result.get('criteria', []):
        if isinstance(criterion, dict) and criterion.get('criterion_id'):
            criterion['issue_id'] = issue_id(result, criterion, criterion_id=criterion['criterion_id'])
    result['review_id'] = 'review-' + _digest({k:result.get(k) for k in
        ('objective_revision', 'source_sha256', 'reference_id', 'reference_sha256', 'source_view_revision',
         'reference_view_revision', 'artifact_revision', 'criteria', 'issues')})[:20]
    return result


def revision_cycle(board, candidate, current_reviews, objective):
    """Explain what changed after a critique; reads/re-reviews aren't revisions.

    Only a fresh matching criterion assessment may resolve a criterion issue.
    Free-form issues that disappear are merely not reported, never proved fixed.
    """
    current = artifact_revision(candidate) if candidate else None
    history, repeated, review_captures, builds = {}, 0, {}, {}
    for image in sorted((r for r in board.get('images', []) if r.get('kind') == 'render'),
                        key=lambda r:r.get('sequence', 0)):
        recorded = artifact_revision(image)
        if recorded:
            builds.setdefault(recorded, dict(artifact_revision=recorded, image_id=image['id'],
                source_sha256=image.get('sha256'), sequence=image.get('sequence', 0)))
        for review in image.get('reviews', []):
            if review.get('objective_revision') != objective or review.get('source_sha256') != image.get('sha256'):
                continue
            if current and recorded == current:
                repeated += 1
                capture = (image.get('sha256'), review.get('reference_id'), review.get('view'),
                           review.get('source_view_revision'), review.get('reference_view_revision'))
                review_captures[capture] = review_captures.get(capture, 0) + 1
            findings = [(row, None) for row in review.get('issues', []) if isinstance(row, dict) and row.get('observation')]
            findings += [(row, row.get('criterion_id')) for row in review.get('criteria', [])
                         if isinstance(row, dict) and row.get('status') == 'needs_work']
            for finding, criterion in findings:
                identifier = issue_id(review, finding, criterion_id=criterion)
                stored = history.setdefault(identifier, dict(issue_id=identifier, criterion_id=criterion,
                    observation=str(finding.get('observation', ''))[:400],
                    suggestion=str(finding.get('suggestion', ''))[:400],
                    image_id=image['id'], source_sha256=image.get('sha256'),
                    view=image.get('view'), reference_id=review.get('reference_id'),
                    originating_artifact_revision=recorded, first_sequence=image.get('sequence', 0)))
                stored['last_seen_sequence'] = image.get('sequence', 0)
    rows = []
    for issue in history.values():
        origin = issue['originating_artifact_revision']
        status = ('source_revision_unknown' if not current or not origin else
                  'unresolved' if current == origin else 'changed_needs_review')
        applicable = [r for r in current_reviews if r.get('reference_id') == issue['reference_id']
                      and (r.get('view') or None) == issue['view']]
        if current and origin and current != origin and applicable:
            if issue['criterion_id']:
                assessments = [c.get('status') for r in applicable for c in r.get('criteria', [])
                               if c.get('criterion_id') == issue['criterion_id']]
                if 'needs_work' in assessments:
                    status = 'unresolved_after_revision'
                elif 'met' in assessments:
                    status = 'resolved_by_review'
                elif assessments:
                    status = 'needs_visible_review'
            else:
                present = any(issue_id(r, item) == issue['issue_id'] for r in applicable
                              for item in r.get('issues', []) if isinstance(item, dict))
                status = 'unresolved_after_revision' if present else 'not_reported_after_revision'
        attempts = [row for key, row in builds.items()
                    if key != origin and row['sequence'] > issue['first_sequence']]
        rows.append(dict(issue, status=status, current_artifact_revision=current,
            attempted_revision_count=len(attempts), attempted_revisions=attempts[-3:],
            current_review_ids=[r.get('review_id') for r in applicable if r.get('review_id')],
            judgment_verified=False))
    # Unresolved findings first; full historical reviews remain in design_list.
    rows.sort(key=lambda r:(r['status'] in {'resolved_by_review', 'not_reported_after_revision'}, -r['last_seen_sequence']))
    return dict(source='pandora.design_revision', artifact_revision=current, issues=rows[:12],
                total_issues=len(rows), reviews_on_current_build=repeated,
                unchanged_review_count=sum(max(0, count - 1) for count in review_captures.values()),
                note='A different saved scene/geometry hash establishes an attempted revision, not improvement. '
                     'Criterion resolutions are fallible visual judgments. Renamed files, repeated reviews and inspections '
                     'do not establish geometry progress; unassociated renders have unknown revision identity.')


def dependency_state(board, candidate):
    """Compare captured assembly inputs with the currently selected component mesh files."""
    source = (candidate or {}).get('source') or {}
    captured = source.get('assembly_inputs') or {}
    if not board.get('components'):
        return dict(status='not_applicable', stale_parts=[], unknown_parts=[])
    current = {}
    for mesh in board.get('meshes', []):
        if mesh.get('component'):
            file = next((f for f in mesh.get('vm_files', []) if f.get('kind') == 'glb'), None)
            if file:
                current[mesh['component']] = dict(mesh_id=mesh['id'], path=file['path'], sha256=file['sha256'])
    parts = {r.get('name'):r for r in captured.get('parts', []) if isinstance(r, dict)}
    stale, unknown = [], []
    for component in board['components']:
        name = component['name']; expected = current.get(name); actual = parts.get(name)
        if not expected or not actual or captured.get('status') != 'assembled':
            unknown.append(name)
        elif actual.get('sha256') != expected['sha256']:
            stale.append(dict(name=name, captured_sha256=actual.get('sha256'), **expected))
        elif actual.get('input_bytes_match') is not True:
            unknown.append(name)
    return dict(status='stale' if stale else 'unknown' if unknown else 'recorded_inputs_current',
                stale_parts=stale, unknown_parts=unknown,
                note='Recorded assembly input hashes describe source versions. They do not prove the final geometry '
                     'still resembles those sources or passes visual/fit checks.')


def preview_provenance(memory, session_id, path, digest):
    """Reuse only an exact host-validated preview receipt; no filename inference."""
    if memory is None or not callable(getattr(memory, 'list_activities', None)):
        return None
    try:
        activities = memory.list_activities(status='completed', limit=64)
    except (RuntimeError, ValueError, OSError):
        return None  # Absent receipt evidence remains unknown; never infer it.
    if not isinstance(activities, list):
        return None
    for activity in activities:
        result = activity.get('result') or {}
        tool = result.get('scene_tool') or {}
        image, scene = tool.get('image') or {}, tool.get('scene') or {}
        if (result.get('ok') is not True or result.get('operation') != 'blender_preview'
                or result.get('session_id') != session_id or tool.get('source') != 'pandora.blender_preview'
                or image.get('path') != path or image.get('sha256') != digest
                or scene.get('unchanged') is not True or scene.get('sha256_before') != scene.get('sha256_after')):
            continue
        artifact = next((r for r in result.get('evidence', []) if r.get('path') == scene.get('path')
                         and r.get('sha256') == scene.get('sha256_before')), None)
        if not artifact:
            continue
        identity = tool.get('scene_identity')
        if not (isinstance(identity, dict) and identity.get('source') == 'pandora.scene_identity'
                and identity.get('scene_path') == scene.get('path')
                and identity.get('scene_sha256') == scene.get('sha256_before')):
            identity = None
        return dict(artifacts=[deepcopy(artifact)], source_scene=deepcopy(artifact),
                    preview_activity_id=activity.get('id'), assembly_inputs=deepcopy(result.get('assembly_inputs') or {}),
                    capture_mode=tool.get('mode'), capture_capabilities=deepcopy(tool.get('capture_capabilities') or {
                        'base_color_palette': False, 'shader_textures': False, 'original_lighting': False,
                        'material_response': False}),
                    provenance='saved_fixed_preview_receipt', captured_view=tool.get('view'),
                    scene_identity=deepcopy(identity))
    return None
