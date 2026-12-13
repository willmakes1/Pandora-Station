"""Compatibility cleanup for a retired relationship-template format.

Only the complete legacy directive/profile format is recognized. Ordinary
conversation, custom names and independently authored prompts remain intact.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import uuid

MIGRATION_ID = 'user_relationship_preference_retired_20261123'
_LEGACY = re.compile(
    r"(?:\n[ \t]*){0,2}RELATIONSHIP PREFERENCE: By the user's request, [^\n]{1,160} fictional persona "
    r"regards the primary user (?P<label>[^\n]{1,60}?) as her boyfriend and portrays liking and loving him, "
    r"with affection, playful flirting and warmth\. This is a roleplay preference, not a claim "
    r"of real feelings or a real-world relationship\. Express it naturally when appropriate; "
    r"brief, accurate task completion still takes priority\. Respect his independence\. "
    r"Apply this relationship preference only to (?P=label); retain each other speaker's separate identity\.",
    re.IGNORECASE,
)
_OLD_PROFILE = re.compile(r'<p>Relationship:\s*[^<>\n]{1,60}\s*\(boyfriend roleplay\)</p>', re.IGNORECASE)


def _encoded(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def sanitize_text(value):
    if not isinstance(value, str):
        return value
    stripped = value.lstrip()
    if stripped.startswith(('{', '[')):
        try:
            original = json.loads(value)
            changed = sanitize_value(original)
            return _encoded(changed) if changed != original else value
        except (ValueError, RecursionError):
            pass
    return _OLD_PROFILE.sub('', _LEGACY.sub('', value))


def sanitize_value(value):
    if isinstance(value, str):
        return sanitize_text(value)
    if isinstance(value, list):
        return [sanitize_value(item) for item in value]
    if not isinstance(value, dict):
        return value
    # Source mirrors are exact archival code, not an active prompt. Rewriting
    # Python would corrupt both evidence and this migration's own match rule.
    if value.get('source_identity') == 'pandora.application.configuration' and value.get('format') == 'python':
        return value
    result = {key: sanitize_value(item) for key, item in value.items()}
    if result == value:
        return value
    if set(result) == {'schema_version', 'created_at', 'behavior', 'sha256'}:
        payload = {key: item for key, item in result.items() if key != 'sha256'}
        result['sha256'] = hashlib.sha256(_encoded(payload).encode()).hexdigest()
    if result.get('source_identity') == 'pandora.application.configuration' and 'content' in result:
        result['sha256'] = hashlib.sha256(result['content'].encode()).hexdigest()
        result['provenance'] = MIGRATION_ID
    return result


def _write(path, data):
    path = Path(path)
    for item in (path,*path.parents):
        if item.is_symlink() or getattr(item, 'is_junction', lambda: False)():
            raise ValueError('Preference migration cannot replace a linked file.')
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.preference-' + uuid.uuid4().hex)
    with temporary.open('xb') as stream:
        stream.write(data); stream.flush(); os.fsync(stream.fileno())
    os.replace(temporary, path)


def retire_saved_preferences(data_root, *, dry_run=False):
    """Idempotent fixed-path migration; interrupted writes can be retried.

    Baseline copies may differ only by this exact authorized transformation.
    Unrelated baseline damage still fails instead of being silently repaired.
    """
    from .config_artifacts import validate_artifacts
    root = Path(data_root).resolve()
    files = [root / name for name in ('settings.json', 'self_style.json', 'owner_facts.json',
              'creator_mission.json', 'recovery/baseline.json',
              'recovery/before-protective-preference-20261107/settings.json')]
    writes = []
    for path in files:
        if not path.is_file():
            continue
        raw = path.read_text('utf8')
        if 'relationship preference:' not in raw.lower() and 'boyfriend roleplay' not in raw.lower():
            continue
        original = json.loads(raw)
        clean = sanitize_value(original)
        if clean != original:
            writes.append((path, (json.dumps(clean, ensure_ascii=False, indent=2)+'\n').encode()))
    manifest = root / 'configuration_mirror/manifest.json'
    changed_rows = 0
    if manifest.is_file():
        document = json.loads(manifest.read_text('utf8'))
        rows = validate_artifacts(document['records'])
        replacements = []
        for row in rows:
            clean = sanitize_value(row)
            replacements.append(clean)
            if clean == row:
                continue
            changed_rows += 1
            suffix = '.'+clean['sha256'] if clean['version']=='current' else ''
            target = manifest.parent / clean['version'] / (clean['artifact']+suffix+'.txt')
            if row['version']=='baseline' and target.exists():
                actual = target.read_bytes().decode('utf8')
                if actual not in {row['content'], clean['content']}:
                    raise ValueError('Unrelated baseline content differs: '+row['id'])
            writes.append((target, clean['content'].encode()))
        if changed_rows:
            validate_artifacts(replacements)
            writes.append((manifest, (json.dumps({'schema_version':1,'records':replacements},
                                                ensure_ascii=False,indent=2)+'\n').encode()))
    report = {'migration':MIGRATION_ID,'dry_run':dry_run,'files_changed':len(writes),
              'configuration_records_changed':changed_rows,
              'files':[{'path':str(path.relative_to(root)), 'sha256':hashlib.sha256(data).hexdigest()}
                       for path,data in writes]}
    if not dry_run:
        for path,data in writes:
            _write(path,data)
        if writes:
            _write(root/'maintenance'/f'{MIGRATION_ID}.json',(_encoded(report)+'\n').encode())
    return report


def retire_graph_preferences(connection):
    """Normalize exact retired text in node string fields, in one transaction.

    Schema names come solely from the installed local schema. No model text
    supplies Cypher or a path. Record identities and unrelated values remain.
    """
    def rows(statement, params=None):
        result = connection.execute(statement, params or {})
        output = []
        try:
            while result.has_next(): output.append(result.get_next())
        finally: result.close()
        return output
    changes = []
    for table, kind in rows('CALL show_tables() RETURN name,type'):
        if kind != 'NODE' or not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]*',table):
            continue
        for (record,) in rows(f'MATCH (n:`{table}`) RETURN n'):
            fields = {key:sanitize_text(value) for key,value in record.items()
                      if isinstance(value,str) and re.fullmatch(r'[A-Za-z][A-Za-z0-9_]*',key)}
            fields = {key:value for key,value in fields.items() if value != record[key]}
            if not fields:
                continue
            identity = 'id' if 'id' in record else 'name' if 'name' in record else None
            if identity is None:
                raise ValueError('Preference migration needs a stable node identity: '+table)
            changes.append((table,identity,record[identity],fields))
    if changes:
        rows('BEGIN TRANSACTION')
        try:
            for table,identity,key,fields in changes:
                for field,value in fields.items():
                    rows(f'MATCH (n:`{table}`) WHERE n.`{identity}`=$id SET n.`{field}`=$value',
                         {'id':key,'value':value})
            rows('COMMIT')
        except BaseException:
            rows('ROLLBACK')
            raise
    return {'migration':MIGRATION_ID,'nodes_changed':len(changes),
            'fields_changed':sum(len(item[3]) for item in changes),
            'tables':{table:sum(item[0]==table for item in changes) for table in sorted({item[0] for item in changes})}}
