"""Outfit origin and installation evidence are different facts.

Only the exact operator-attested asset below has known authorship. Installing,
wearing, recoloring or selecting an outfit does not establish its designer.
"""
from copy import deepcopy
from datetime import datetime, timezone
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re

PROFESSIONAL_SHA256 = '2c17a983c76ca410831efb9ccad40bb790f70dec61d960c8e7a8a569eba0e92a'
PROFESSIONAL_CREATION = {
    'status': 'operator_attested',
    'creator': 'Codex',
    'source_path': 'scripts/avatar/build_professional_wardrobe.py',
    'source_sha256': 'a2d3ebbe9de9034305381686d5c1611fc76d7ec601db71f29de47f61bc7e0551',
    'reference_artifact': 'user_data/professional-wardrobe-20261126/professional.glb',
    'statement': 'Codex created this professional outfit; Harley did not design it.',
}


def creation_for(digest):
    if digest == PROFESSIONAL_SHA256:
        return deepcopy(PROFESSIONAL_CREATION)
    return {'status': 'unknown', 'creator': None,
            'statement': 'Original creator has not been established by installation evidence.'}


def installation_provenance(digest, *, session_id, request_id, activity_id, source_path):
    return {
        'schema_version': 1, 'asset_sha256': digest, 'creation': creation_for(digest),
        'installation': {
            'actor': 'harley-pc', 'activity_id': activity_id,
            'request_id': request_id, 'workspace_id': session_id,
            'source_area': 'data', 'source_path': source_path, 'source_sha256': digest,
            'observed_at': datetime.now(timezone.utc).isoformat(),
            'meaning': 'Observed installation action; not proof of original authorship.',
        },
    }


@lru_cache(maxsize=8)
def _artifact_hash(path, size, mtime_ns, ctime_ns):
    # Recheck on replacement while avoiding a large GLB read for every tooltip.
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_manifest(directory):
    """Read without rewriting or dropping name/provenance/other metadata."""
    directory = Path(directory)
    path = directory/'manifest.json'
    if path.stat().st_size > 65536:
        raise ValueError('Wardrobe manifest is oversized.')
    value = json.loads(path.read_text('utf8'))
    if not isinstance(value, dict):
        raise ValueError('Invalid wardrobe manifest.')
    digest = value.get('sha256')
    if not isinstance(digest, str) or re.fullmatch('[0-9a-f]{64}', digest) is None:
        raise ValueError('Invalid wardrobe asset hash.')
    if value.get('file') != digest+'.glb':
        raise ValueError('Wardrobe filename does not match its asset hash.')
    if not isinstance(value.get('pieces'), list) or not value['pieces'] or any(
            piece not in ('top', 'bottom') for piece in value['pieces']):
        raise ValueError('Invalid wardrobe pieces.')
    artifact = directory/value['file']
    if artifact.is_symlink() or not artifact.is_file():
        raise ValueError('Wardrobe asset is unavailable.')
    stat = artifact.stat()
    if _artifact_hash(str(artifact.resolve()), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns) != digest:
        raise ValueError('Wardrobe asset does not match its recorded hash.')
    return value


def outfit_tooltip(manifest):
    if not isinstance(manifest, dict):
        return 'Designed clothing: no verified installed asset is available.'
    digest = manifest.get('sha256')
    creation = creation_for(digest)
    lines = ['Designed clothing', 'Designer: '+(creation['creator'] or 'unknown')]
    if creation['creator']:
        lines.append('Source: '+creation['source_path'])
        lines.append('Harley did not design this outfit.')
    else:
        lines.append('Installing or wearing an outfit does not establish its designer.')
    record = manifest.get('provenance')
    if isinstance(record, dict) and record.get('asset_sha256') == digest:
        install = record.get('installation')
        if isinstance(install, dict) and install.get('source_sha256') == digest:
            lines.append('Installed by: '+str(install.get('actor') or 'unknown'))
            if install.get('source_path'):
                lines.append('Installed from /data/'+str(install['source_path']))
            if install.get('activity_id'):
                lines.append('Activity: '+str(install['activity_id']))
    lines.append('Asset: '+str(digest))
    return '\n'.join(lines)
