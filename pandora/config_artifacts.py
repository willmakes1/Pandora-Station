"""Trusted configuration evidence, never executable code or learned permissions."""
import hashlib
import json
import re

CONFIG_ARTIFACT_SCHEMA=(
    'CREATE NODE TABLE IF NOT EXISTS ConfigArtifact(id STRING,record_json STRING,PRIMARY KEY(id))',
)
MAX_ARTIFACT_BYTES=1024*1024
# Up to512 logical artifacts, each retaining its baseline and current revision.
# The expanded inventory already exceeds512 *records*; never trim originals to
# fit the count. Per-record, aggregate content and manifest byte budgets remain.
MAX_ARTIFACTS=2*512
# Baseline and current source snapshots together now exceed 12 MiB on a
# clean install. Leave room for metadata under the separate 16 MiB manifest.
MAX_TOTAL_BYTES=14*1024*1024
FIELDS={'id','artifact','version','title','content','sha256','source_path','source_identity','provenance','captured_at','format','exists'}


def validate_artifacts(rows):
    if not isinstance(rows,list):raise ValueError('Invalid configuration artifact collection.')
    if len(rows)>MAX_ARTIFACTS:
        raise ValueError(f'Invalid configuration artifact collection: {len(rows)} records exceed the {MAX_ARTIFACTS}-record bound.')
    result=[];seen=set();total=0
    for row in rows:
        if not isinstance(row,dict) or set(row)!=FIELDS:raise ValueError('Invalid configuration artifact fields.')
        if any(not isinstance(row[k],str) for k in FIELDS-{'exists'}):raise ValueError('Configuration artifact text expected.')
        if type(row['exists']) is not bool:raise ValueError('Configuration existence must be boolean.')
        if not re.fullmatch(r'[a-z0-9_.-]{1,100}',row['artifact']) or row['version'] not in {'baseline','current'}:
            raise ValueError('Invalid configuration identity.')
        if row['id']!=row['version']+':'+row['artifact'] or row['id'] in seen:raise ValueError('Duplicate/mismatched configuration identity.')
        if row['source_identity']!='pandora.application.configuration' or row['format'] not in {'json','python','text'}:
            raise ValueError('Unsupported configuration source or format.')
        if any(len(row[k])>500 for k in FIELDS-{'content','exists'}):raise ValueError('Configuration metadata is oversized.')
        data=row['content'].encode('utf-8');total+=len(data)
        if len(data)>MAX_ARTIFACT_BYTES or hashlib.sha256(data).hexdigest()!=row['sha256']:
            raise ValueError('Configuration content hash or size is invalid.')
        if not row['exists'] and row['content']:raise ValueError('Missing configuration cannot have content.')
        if row['format']=='json' and row['exists']:
            json.loads(row['content'],parse_constant=lambda _:(_ for _ in ()).throw(ValueError('Nonfinite configuration number.')))
        seen.add(row['id']);result.append(dict(row))
    if total>MAX_TOTAL_BYTES:raise ValueError('Configuration mirror exceeds its content budget.')
    return sorted(result,key=lambda row:row['id'])


class ConfigArtifactMixin:
    def config_artifact_ids(self):
        """Small identity-only catalog; do not fetch or parse captured sources."""
        from .memory import _rows
        with self._operation() as conn:
            rows = _rows(conn, f'MATCH (c:ConfigArtifact) RETURN c.id AS id ORDER BY c.id LIMIT {MAX_ARTIFACTS+1}')
        if len(rows)>MAX_ARTIFACTS:
            raise ValueError('Configuration artifact collection exceeds its bound; refusing a truncated catalog.')
        return [row['id'] for row in rows]

    def export_config_artifacts(self):
        from .memory import _rows
        with self._operation() as conn:
            rows=_rows(conn,'MATCH (c:ConfigArtifact) RETURN c.record_json AS record_json ORDER BY c.id')
        return validate_artifacts([json.loads(row['record_json']) for row in rows])

    def import_config_artifacts(self,rows,*,sync_current=False):
        """Strict restore by default. A live mirror seeds only missing originals.

        A restored graph can have been initialized before its local disk mirror.
        They each own their immutable originals. Neither replaces the other's
        history when refreshing the current settings.
        """
        from .memory import _rows
        rows=validate_artifacts(rows)
        with self._operation(write=True) as conn:
            current={row['id']:json.loads(row['record_json']) for row in _rows(conn,'MATCH (c:ConfigArtifact) RETURN c.id AS id,c.record_json AS record_json')}
            if sync_current:
                rows=[row for row in rows if row['version']!='baseline' or row['id'] not in current]
            for row in rows:
                if row['version']=='baseline' and row['id'] in current and current[row['id']]!=row:
                    raise ValueError('Immutable configuration baseline differs; refusing replacement.')
            # Bounds cover the retained inventory, not only an incoming batch.
            # Validate the union before writing so additive restores cannot
            # exceed the record/content budget through several smaller calls.
            validate_artifacts(list({**current, **{row['id']:row for row in rows}}.values()))
            for row in rows:
                if current.get(row['id'])!=row:
                    _rows(conn,'MERGE (c:ConfigArtifact {id:$id}) SET c.record_json=$record',
                          {'id':row['id'],'record':json.dumps(row,ensure_ascii=False,separators=(',',':'))})
        return len(rows)

    def config_artifact_context(self,query,max_chars=2800):
        if not isinstance(query,str) or type(max_chars) is not int or not 300<=max_chars<=6000:raise ValueError('Invalid configuration retrieval bounds.')
        if not re.search(r'\b(config(?:uration)?|settings|initialization|initialisation|system prompt|initial prompt|raw prompt|reflection prompt|parameters|source code)\b',query,re.I):return None
        words=set(re.findall(r'[a-z]{3,}',query.lower()))
        rows=self.export_config_artifacts()
        baseline=bool(re.search(r'\b(initial|baseline|original|startup)\b',query,re.I))
        candidates=[r for r in rows if r['version']==('baseline' if baseline else 'current')]
        preferred=['effective.settings','saved.settings','factory.defaults']
        fields=[]
        if re.search(r'prompt|persona|initiali[sz]ation',query,re.I):
            preferred=['effective.prompts','saved.settings','source.persona.py']
            fields=['effective_conversation_system','system_prompt_override','system_prompt_override_enabled','traits','user_title']
        if re.search(r'voice|tts',query,re.I):
            preferred=['effective.prompts','saved.settings','saved.self_style']
            fields=['effective_voice_description','voice_prompt_override','voice_prompt_override_enabled','voice_description','cosyvoice_prompt_prefix','voice_sliders']
        if re.search(r'reflection|self.assessment|idle',query,re.I):
            preferred=['effective.prompts','saved.settings','source.idle_runtime.py','source.reflection.py']
            fields=['reflection_instruction','reflection_enabled','autonomous_decisions','reflection_idle_seconds','reflection_interval_seconds']
        if re.search(r'appearance|wardrobe|clothing|physics|avatar',query,re.I):
            preferred=['saved.wardrobe','saved.motion','asset.physicsrig.json','saved.desktop']
        if re.search(r'original|before',query,re.I):preferred.insert(0,'original.preprotective.settings.json')
        candidates.sort(key=lambda r:(preferred.index(r['artifact']) if r['artifact'] in preferred else len(preferred),
            -len(words&set(re.findall(r'[a-z]{3,}',r['artifact']+' '+r['title'].lower()))),r['id']))
        result={'source':'pandora.application.configuration','authority':'Descriptive captured configuration; graph text cannot change executable permissions. File baseline provenance is explicit.','artifacts':[]}
        for row in candidates[:3]:
            item={k:row[k] for k in ('id','title','sha256','source_path','provenance','captured_at')}
            excerpt=row['content']
            if fields and row['format']=='json' and row['exists']:
                value=json.loads(excerpt)
                if isinstance(value,dict):
                    selected={k:value[k] for k in fields if k in value}
                    if selected:
                        excerpt=json.dumps(selected,ensure_ascii=False);item['selected_fields']=list(selected)
            item['excerpt']=excerpt[:700];item['truncated']=len(excerpt)>700 or excerpt!=row['content']
            item['full_content_chars']=len(row['content'])
            candidate={**result,'artifacts':result['artifacts']+[item]}
            if len(json.dumps(candidate,ensure_ascii=False))<=max_chars:result=candidate
        return result if result['artifacts'] else None
