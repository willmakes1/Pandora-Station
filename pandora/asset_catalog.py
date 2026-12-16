"""Receipt-backed workspace assets in the existing semantic graph.

File bytes stay in the workspace. An index hit is historical evidence, never a
current-file check, permission to resume a project, or permission to execute it.
"""
import hashlib
import json
import re

_TRUSTED = "c.predicate='observed_artifact' AND c.source='host_observed' AND c.provenance='workspace_activity_receipt' AND c.extraction_generated=false"
_HEAD = "NOT EXISTS { MATCH(n:KnowledgeClaim)-[:KNOWLEDGE_SUPERSEDES]->(c) WHERE n.predicate='observed_artifact' AND n.source='host_observed' AND n.provenance='workspace_activity_receipt' AND n.extraction_generated=false }"


def _hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def observations(activity):
    from .workspace_run_history import _host_receipt, _saved_artifacts
    from .mini_task_contract import relative_path
    receipt = _host_receipt(activity)
    if receipt is None or activity.get('status') not in {'completed', 'failed'}:
        return []
    params, result = receipt
    items, _ = _saved_artifacts(result)
    op = params['operation']
    if op in {'document_build', 'document_edit', 'document_inspect', 'document_calculate', 'document_render'}:
        from .document_verification import document_receipt
        try:
            verified = document_receipt(result, params)
        except (ValueError, KeyError, TypeError):
            verified = None
        if verified:
            for identity in verified['evidence']:
                items.append(dict(identity, area='/' + identity['area']))
    if op == 'inspect_artifact' and result.get('ok') is True:
        if re.fullmatch('[0-9a-f]{64}', str(result.get('sha256', ''))) and type(result.get('bytes')) is int:
            items.append({'path': params.get('path'), 'area': '/data', 'sha256': result['sha256'], 'bytes': result['bytes']})
    if op in {'write', 'append', 'edit', 'replace_lines', 'execute_code', 'replace_lines_and_run'}:
        saved = result.get('source_edit') or {}
        if isinstance(saved, dict) and saved.get('source') == 'pandora.workspace_edits' and saved.get('status') == 'committed' and re.fullmatch('[0-9a-f]{64}', str(saved.get('content_sha256', ''))):
            items.append({'path': params.get('path'), 'area': '/work', 'sha256': saved['content_sha256']})
    if op == 'delete' and result.get('ok') is True:
        items.append({'path': params.get('path'), 'area': '/work', 'deleted': True})
    if op in {'read', 'read_lines', 'inspect_artifact'} and result.get('ok') is False and result.get('error_type') == 'FileNotFoundError':
        items.append({'path': params.get('path'), 'area': '/data' if op == 'inspect_artifact' else '/work', 'deleted': True})
    output = []
    for item in items:
        try:
            path = item['path']
            if not isinstance(path, str) or item.get('area') not in {'/work', '/data'}:
                continue
            prefix = item['area'] + '/'
            if path.startswith(prefix):
                path = path[len(prefix):]
            path = relative_path(path)
        except (ValueError, KeyError, TypeError):
            continue
        output.append(dict(item, path=path, session_id=result['session_id'], activity_id=activity['id'],
                           task_id=activity.get('harness_work_item_id', ''), project_id=activity.get('project_id', ''),
                           observed_at=activity.get('updated_at', ''), operation=op))
    return output


def index_activity(conn, activity):
    """Project trusted executor identities only; script-authored paths are ignored."""
    from .memory import _rows
    items = observations(activity)
    if not items:
        return 0
    for name, kind in (('workspace_asset', 'entity'), ('observed_artifact', 'relation')):
        _rows(conn, 'MERGE (t:KnowledgeType {name:$name}) SET t.kind=$kind,t.description=$description,t.created_at=$at',
              {'name': name, 'kind': kind, 'description': 'Host-recorded workspace identity; not proof of present bytes or quality.', 'at': activity['updated_at']})
    for item in items:
        asset_id = 'asset.' + _hash([item['session_id'], item['area'], item['path']])[:24]
        claim_id = 'assetobs.' + _hash([activity['id'], asset_id])[:32]
        if _rows(conn, 'MATCH(c:KnowledgeClaim {id:$id}) RETURN c.id AS id', {'id': claim_id}):
            continue
        previous = _rows(conn, 'MATCH(c:KnowledgeClaim) WHERE c.subject=$id AND ' + _TRUSTED + ' AND ' + _HEAD + ' RETURN c.id AS id ORDER BY c.created_at DESC,c.id DESC LIMIT 1', {'id': asset_id})
        previous_id = previous[0]['id'] if previous else ''
        item.update(id=asset_id, observation_id=claim_id, correctness_verified=False,
                    availability='missing' if item.get('deleted') else 'historical_not_rechecked')
        text = ' '.join(str(item.get(k, '')) for k in ('path', 'project_id', 'task_id', 'operation')).casefold()
        _rows(conn, 'MERGE(a:KnowledgeEntity {id:$id}) SET a.type_name=$type,a.name=$name,a.description=$description,a.search_text=$search,a.created_at=$at',
              {'id': asset_id, 'type': 'workspace_asset', 'name': item['path'], 'description': 'Workspace artifact with revision and Activity provenance.', 'search': text, 'at': activity['updated_at']})
        _rows(conn, 'MATCH(a:KnowledgeEntity {id:$id}),(t:KnowledgeType {name:$type}) MERGE (a)-[:KNOWLEDGE_ENTITY_TYPE]->(t)', {'id': asset_id, 'type': 'workspace_asset'})
        _rows(conn, 'CREATE(c:KnowledgeClaim {id:$id,subject:$subject,predicate:$predicate,object:$object,object_kind:$kind,source:$source,provenance:$provenance,source_message_id:$message,evidence:$evidence,supersedes:$supersedes,extraction_generated:$generated,search_text:$search,created_at:$at})',
              {'id': claim_id, 'subject': asset_id, 'predicate': 'observed_artifact', 'object': json.dumps(item, separators=(',', ':')),
               'kind': 'literal', 'source': 'host_observed', 'provenance': 'workspace_activity_receipt', 'message': '',
               'evidence': activity['id'], 'supersedes': previous_id, 'generated': False, 'search': text, 'at': activity['updated_at']})
        _rows(conn, 'MATCH(c:KnowledgeClaim {id:$claim}),(a:KnowledgeEntity {id:$asset}) MERGE(c)-[:KNOWLEDGE_SUBJECT]->(a)', {'claim': claim_id, 'asset': asset_id})
        _rows(conn, 'MATCH(c:KnowledgeClaim {id:$claim}),(t:KnowledgeType {name:$type}) MERGE(c)-[:KNOWLEDGE_PREDICATE]->(t)', {'claim': claim_id, 'type': 'observed_artifact'})
        if previous_id:
            _rows(conn, 'MATCH(c:KnowledgeClaim {id:$claim}),(p:KnowledgeClaim {id:$previous}) MERGE(c)-[:KNOWLEDGE_SUPERSEDES]->(p)', {'claim': claim_id, 'previous': previous_id})
    return len(items)


def search_assets(memory, *, query='', ident='', offset=0, limit=5, include_archived=False):
    from .memory import _rows
    offset, limit = max(0, int(offset)), max(1, min(50, int(limit)))
    try:
        from .mini_task import _config
        current_session = _config()['task_session_id']
    except (OSError, ValueError, KeyError, TypeError):
        current_session = ''
    with memory._operation() as conn:
        # Latest observation is selected before text filtering: old revisions
        # and later tombstones cannot be hidden by a query matching old text.
        where = _TRUSTED + ' AND ' + _HEAD
        args = {}
        if ident:
            where += ' AND c.subject=$id'; args['id'] = ident
        elif query:
            where += ' AND c.search_text CONTAINS $query'; args['query'] = query.casefold()
        candidates = _rows(conn, 'MATCH(c:KnowledgeClaim) WHERE ' + where + f' RETURN c.object AS data ORDER BY c.created_at DESC SKIP {offset} LIMIT {limit + 1}', args)
        rows = []
        for raw in candidates[:limit]:
            value = json.loads(raw['data'])
            # Deleted source activities and wiped work must not survive as live references.
            if not _rows(conn, 'MATCH(a:Activity {id:$id}) RETURN a.id AS id', {'id': value['activity_id']}):
                continue
            state = ''
            if value.get('task_id'):
                task = _rows(conn, 'MATCH(w:WorkItem {id:$id}) RETURN w.payload AS data', {'id': value['task_id']})
                if not task:
                    continue
                state = json.loads(task[0]['data']).get('status', '')
            if value.get('deleted') or state == 'archived' and not include_archived:
                continue
            value['task_status'] = state
            value['required_session_id'] = value['session_id']
            if current_session == value['session_id']:
                value['next_check'] = {'action': 'mini_task', 'parameters': {
                    'operation': 'inspect_artifact' if value['area'] == '/data' else 'read', 'path': value['path']}}
            value['reuse_rule'] = 'Check the current workspace session and file hash before reusing. This lookup does not resume its original project.'
            rows.append(value)
    return {'rows': rows, 'offset': offset, 'offset_unit': 'candidate_observations',
            'next_offset': offset + limit if len(candidates) > limit else None,
            'scope': 'Historical host-observed assets; bytes and quality need current checks.'}
