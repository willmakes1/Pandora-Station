"""Copy pinned, completed data-only skill output into a draft without inference."""
from copy import deepcopy
import hashlib
import re

ID = re.compile(r'[a-f0-9]{32}')
HASH = re.compile(r'[a-f0-9]{64}')


def validate_write_draft(params):
    from .limits_policy import limit_value
    if not isinstance(params, dict): raise ValueError('Draft parameters must be an object.')
    keys = set(params) - {'revises'}
    if keys not in ({'title','text'}, {'title','from_skill_result','source_sha256'}):
        raise ValueError('Use title with exactly text OR from_skill_result and source_sha256.')
    for key, maximum in (('title',120), ('text',limit_value('draft_text_chars'))):
        if key in params:
            value = params[key]
            if not isinstance(value,str) or not value.strip() or maximum is not None and len(value)>maximum:
                raise ValueError(f'{key} requires 1 to {maximum} characters.')
            value.encode('utf-8')
    for key, pattern in (('revises',ID), ('from_skill_result',ID), ('source_sha256',HASH)):
        if key in params and (not isinstance(params[key],str) or not pattern.fullmatch(params[key])):
            raise ValueError(f'{key} requires an observed identifier/fingerprint.')
    return deepcopy(params)


def skill_output_record(activity):
    """Pure projection of host-recorded output; never evaluate or rerun code."""
    from .skill_sandbox import valid_output_text
    if not isinstance(activity,dict) or activity.get('status')!='completed': return None
    plan=activity.get('plan') or {}; result=activity.get('result') or {}
    if not isinstance(plan,dict) or not isinstance(result,dict) or plan.get('action')!='run_skill': return None
    identifier=activity.get('id'); params=plan.get('parameters') or {}; text=result.get('code_text')
    if (not isinstance(identifier,str) or not ID.fullmatch(identifier) or not isinstance(params,dict)
            or not valid_output_text(text) or not text.strip()
            or result.get('resolved_steps')!=[] or result.get('results')!=[]
            or type(result.get('next_step')) is not int or result['next_step']!=0
            or type(result.get('revision')) is not int
            or result.get('skill_id')!=params.get('id') or result.get('revision')!=params.get('revision')):
        return None
    from .local_skills import validate_skill_run
    try:
        validate_skill_run(params)
        digest=hashlib.sha256(text.encode('utf-8')).hexdigest()
    except (ValueError,UnicodeError): return None
    return {'id':identifier,'skill_id':params['id'],'revision':params['revision'],
            'sha256':digest,'characters':len(text),'text':text}


def source_fields(params,result):
    """Validate durable copy lineage without needing the source to still exist."""
    if not isinstance(params,dict) or not isinstance(result,dict): return None
    keys={'from_skill_result','source_sha256'}
    if not keys & set(params): return {} if not keys & set(result) else None
    try: validate_write_draft(params)
    except (ValueError,UnicodeError): return None
    text=result.get('text')
    if (not isinstance(text,str) or any(result.get(k)!=params[k] for k in keys)):
        return None
    try: digest=hashlib.sha256(text.encode('utf-8')).hexdigest()
    except UnicodeError: return None
    if digest!=params['source_sha256']: return None
    return {key:params[key] for key in keys}


def prepare_draft(memory,params,*,cancel=None):
    params=validate_write_draft(params)
    def check():
        if cancel is not None and cancel.is_set(): raise RuntimeError('Draft creation cancelled.')
    check()
    result=dict(params)
    if 'from_skill_result' in params:
        source=skill_output_record(memory.get_activity(params['from_skill_result']))
        if source is None: raise ValueError('Discover a completed data-only skill result before copying it.')
        if source['sha256']!=params['source_sha256']:
            raise ValueError('Skill output differs from the observed fingerprint; read the result again.')
        result['text']=source['text']
    check()
    from .drafts import draft_revision_metadata
    result.update(draft_revision_metadata(memory,params,cancel=cancel))
    check()
    return result
