"""Bounded observed identifiers for native argument generation, never authority."""
import json
import re
from .skill_test_limits import MAX_RESOLVED_TEST_CASES

MAX_ROWS = 32
MAX_SKILL_DESCRIPTION = 1000
DESCRIPTION_OMITTED = 'Description omitted for catalog budget. Read the saved skill before choosing it or supplying its input.'
ID_PATTERN = re.compile(r'[A-Za-z0-9_.:-]{1,140}')
CONFIG_ID_PATTERN = re.compile(r'(?:baseline|current):[a-z0-9_.-]{1,100}')


def validate_catalog(value):
    if (not isinstance(value, dict) or not {'skills', 'tasks'} <= set(value)
            or set(value) - {'skills', 'tasks', 'lookup_ids', 'test_suites', 'code_jobs', 'repair_jobs', 'drafts', 'configuration_lookup_ids', 'skill_outputs', 'revisable_draft_ids', 'required_draft_parent', 'input_sources', 'activities', 'image_ids', 'knowledge_targets', 'explicit_image_target', 'local_website_edit'}):
        raise ValueError('Argument catalog requires skills and tasks.')
    normalized = {}
    for section in ('skills', 'tasks'):
        rows=value[section]
        if not isinstance(rows,list) or len(rows)>MAX_ROWS:
            raise ValueError('Argument catalog exceeds its row limit.')
        output=[]; seen=set()
        for row in rows:
            fields=({'id','name','revision','enabled'} if section=='skills' else {'id','status'})
            if not isinstance(row,dict) or set(row) not in (fields, fields | ({'description'} if section == 'skills' else set())):
                raise ValueError('Unexpected catalog fields.')
            identifier=row['id']
            if not isinstance(identifier,str) or not ID_PATTERN.fullmatch(identifier) or identifier in seen:
                raise ValueError('Invalid or duplicate catalog identifier.')
            seen.add(identifier)
            if section=='skills':
                if not isinstance(row['name'],str) or len(row['name'])>80 or type(row['enabled']) is not bool:
                    raise ValueError('Invalid skill catalog metadata.')
                if type(row['revision']) is not int or not 1<=row['revision']<=1_000_000:
                    raise ValueError('Invalid catalog revision.')
                if 'description' in row and (not isinstance(row['description'], str) or len(row['description']) > MAX_SKILL_DESCRIPTION):
                    raise ValueError('Invalid skill catalog description.')
            elif not isinstance(row['status'],str) or len(row['status'])>24:
                raise ValueError('Invalid task catalog status.')
            output.append(dict(row))
        normalized[section]=output
    if 'lookup_ids' in value:
        lookup=value['lookup_ids']
        if not isinstance(lookup,dict) or set(lookup)!={'skills','tasks'}:
            raise ValueError('Invalid exact-lookup catalog.')
        normalized['lookup_ids']={}
        for section in ('skills','tasks'):
            ids=lookup[section]
            if (not isinstance(ids,list) or len(ids)>MAX_ROWS or any(not isinstance(item,str) for item in ids)
                    or len(set(ids))!=len(ids) or not set(ids)<={row['id'] for row in normalized[section]}):
                raise ValueError('Exact lookup identifiers must refer to catalog records.')
            normalized['lookup_ids'][section]=list(ids)
    if 'configuration_lookup_ids' in value:
        ids = value['configuration_lookup_ids']
        if (not isinstance(ids, list) or len(ids) > MAX_ROWS
                or any(not isinstance(item, str) or not CONFIG_ID_PATTERN.fullmatch(item) for item in ids)
                or len(set(ids)) != len(ids)):
            raise ValueError('Invalid configuration lookup targets.')
        normalized['configuration_lookup_ids'] = list(ids)
    if 'test_suites' in value:
        from .tool_outcomes import is_test_id
        rows = value['test_suites']
        if not isinstance(rows, list) or len(rows) > 8:
            raise ValueError('Test suite catalog exceeds its row limit.')
        suites, seen = [], set()
        skills = {row['id'] for row in normalized['skills']}
        for row in rows:
            if (not isinstance(row, dict) or set(row) != {'id', 'skill_id', 'tested_revision', 'case_count'}
                    or not is_test_id(row['id']) or row['id'] in seen or not isinstance(row['skill_id'], str) or row['skill_id'] not in skills
                    or type(row['tested_revision']) is not int or not 1 <= row['tested_revision'] <= 2_147_483_647
                    or type(row['case_count']) is not int or not 1 <= row['case_count'] <= MAX_RESOLVED_TEST_CASES):
                raise ValueError('Invalid saved test suite metadata.')
            suites.append(dict(row)); seen.add(row['id'])
        normalized['test_suites'] = suites
    if 'code_jobs' in value:
        from .coding_proposals import validate_job_observation
        jobs = value['code_jobs']
        if not isinstance(jobs, list) or len(jobs) > 16: raise ValueError('Too many code jobs in catalog.')
        normalized['code_jobs'] = []; seen = set()
        for row in jobs:
            validate_job_observation(row, currency=row.get('kind') == 'creation')
            if row['id'] in seen:
                raise ValueError('Invalid code job catalog status or duplicate.')
            seen.add(row['id']); normalized['code_jobs'].append(dict(row))
    if 'repair_jobs' in value:
        from .skill_repairs import validate_repair_id, ACTIVE, TERMINAL
        from .local_skills import validate_skill_reference
        jobs = value['repair_jobs']; seen = set(); normalized['repair_jobs'] = []
        if not isinstance(jobs, list) or len(jobs) > 16: raise ValueError('Too many repair jobs.')
        for row in jobs:
            if not isinstance(row, dict) or set(row) != {'id', 'status', 'skill_id', 'source_revision'}:
                raise ValueError('Invalid repair catalog entry.')
            validate_repair_id(row['id'])
            validate_skill_reference({'id': row['skill_id'], 'revision': row['source_revision']})
            if row['id'] in seen or row['status'] not in ACTIVE | TERMINAL: raise ValueError('Invalid or duplicate repair status.')
            seen.add(row['id']); normalized['repair_jobs'].append(dict(row))
    if 'drafts' in value:
        rows = value['drafts']; seen = set()
        if not isinstance(rows, list) or len(rows) > 16: raise ValueError('Too many draft targets.')
        normalized['drafts'] = []
        for row in rows:
            if (not isinstance(row, dict) or set(row) != {'id', 'title', 'kind'} or
                    not isinstance(row['id'], str) or not re.fullmatch(r'[a-f0-9]{32}', row['id']) or row['id'] in seen or
                    not isinstance(row['title'], str) or len(row['title']) > 120 or row['kind'] not in {'write_draft', 'image_draft'}):
                raise ValueError('Invalid draft target.')
            seen.add(row['id']); normalized['drafts'].append(dict(row))
    if 'revisable_draft_ids' in value:
        ids=value['revisable_draft_ids']
        if (not isinstance(ids,list) or len(ids)>16 or any(not isinstance(i,str) for i in ids)
                or len(ids)!=len(set(ids)) or not set(ids)<={r['id'] for r in normalized.get('drafts',[])}):
            raise ValueError('Revision targets must be observed or explicitly named drafts.')
        normalized['revisable_draft_ids']=list(ids)
    if 'required_draft_parent' in value:
        parent = value['required_draft_parent']
        if parent not in normalized.get('revisable_draft_ids', ()):
            raise ValueError('The required parent must be an observed revision target.')
        normalized['required_draft_parent'] = parent
    if 'skill_outputs' in value:
        from .skill_output_drafts import ID, HASH
        from .local_skills import validate_skill_reference
        rows=value['skill_outputs']; seen=set()
        if not isinstance(rows,list) or len(rows)>8: raise ValueError('Too many skill output sources.')
        normalized['skill_outputs']=[]
        for row in rows:
            if (not isinstance(row,dict) or set(row)!={'id','skill_id','revision','sha256','characters'}
                    or not isinstance(row['id'],str) or not ID.fullmatch(row['id']) or row['id'] in seen
                    or not isinstance(row['sha256'],str) or not HASH.fullmatch(row['sha256'])
                    or type(row['characters']) is not int or not 1<=row['characters']<=6000):
                raise ValueError('Invalid skill output source.')
            validate_skill_reference({'id':row['skill_id'],'revision':row['revision']})
            normalized['skill_outputs'].append(dict(row)); seen.add(row['id'])
    if 'input_sources' in value:
        from .skill_input_sources import INPUT_REF
        rows = value['input_sources']; seen = set()
        if not isinstance(rows, list) or len(rows) > 4:
            raise ValueError('Too many input sources.')
        for row in rows:
            if (not isinstance(row, dict) or set(row) != {'ref', 'keys'}
                    or not isinstance(row['ref'], str) or not INPUT_REF.fullmatch(row['ref']) or row['ref'] in seen
                    or not isinstance(row['keys'], list) or len(row['keys']) > 12
                    or any(not isinstance(key, str) or len(key) > 3000 for key in row['keys'])):
                raise ValueError('Invalid input source metadata.')
            seen.add(row['ref'])
        normalized['input_sources'] = [{'ref': r['ref'], 'keys': list(r['keys'])} for r in rows]
    if 'activities' in value:
        from .tool_outcomes import is_test_id
        rows=value['activities']; seen=set()
        if not isinstance(rows,list) or len(rows)>12: raise ValueError('Too many activity comparison targets.')
        for row in rows:
            if (not isinstance(row,dict) or set(row)!={'id','action','status'} or not is_test_id(row['id'])
                    or row['id'] in seen or not isinstance(row['action'],str) or len(row['action'])>64
                    or row['status'] not in {'running','paused','completed','failed','cancelled'}):
                raise ValueError('Invalid activity comparison target.')
            seen.add(row['id'])
        normalized['activities']=[dict(row) for row in rows]
    if 'knowledge_targets' in value:
        from .owned_trash import validate_remove_knowledge
        rows = value['knowledge_targets']
        if not isinstance(rows, list) or len(rows) > 3 * MAX_ROWS:
            raise ValueError('Too many knowledge targets.')
        checked = [validate_remove_knowledge(row) for row in rows]
        if len({(row['kind'], row['id']) for row in checked}) != len(checked):
            raise ValueError('Duplicate knowledge target.')
        normalized['knowledge_targets'] = checked
    if 'image_ids' in value:
        from .owned_trash import validate_remove_artifact
        ids = value['image_ids']
        if not isinstance(ids, list) or len(ids) > 8:
            raise ValueError('Too many saved image identifiers.')
        for identifier in ids:
            validate_remove_artifact({'id': identifier})
        if len(set(ids)) != len(ids):
            raise ValueError('Duplicate saved image identifier.')
        normalized['image_ids'] = list(ids)
    if 'explicit_image_target' in value:
        if 'image_ids' not in value or type(value['explicit_image_target']) is not bool:
            raise ValueError('Invalid saved image target.')
        normalized['explicit_image_target'] = value['explicit_image_target']
    if 'local_website_edit' in value:
        if value['local_website_edit'] is not True:
            raise ValueError('Invalid local website scope.')
        normalized['local_website_edit'] = True
    if len(json.dumps(normalized,ensure_ascii=False).encode('utf-8'))>16000:
        raise ValueError('Argument catalog exceeds its byte limit.')
    return normalized


def record_identifiers(value):
    """Bounded identity hints; consumers must verify records before trusting them."""
    identifiers=[]
    def visit(value,depth=0):
        if depth>8 or len(identifiers)>=32:return
        if isinstance(value,dict):
            for key in ('id', 'skill_id', 'suite_id', 'proposal_id', 'draft_id', 'revises', 'activity_id', 'from_skill_result'):
                identifier=value.get(key)
                if isinstance(identifier,str) and ID_PATTERN.fullmatch(identifier):identifiers.append(identifier)
            for key,item in value.items():
                if key=='content' and isinstance(item,str) and len(item)<6000:
                    try:visit(json.loads(item),depth+1)
                    except (ValueError,RecursionError):pass
                else:visit(item,depth+1)
        elif isinstance(value,list):
            for item in value[:32]:visit(item,depth+1)
    visit(value)
    return list(dict.fromkeys(identifiers))[:32]


def _observed_ids(messages):
    """Only host-marked tool observations are candidates, and Kuzu verifies them."""
    identifiers=[]
    for message in messages[-8:]:
        if not isinstance(message.get('_tool_receipt'),dict):continue
        receipt = message['_tool_receipt']
        call = receipt.get('call')
        reference = call.get('parameters') if isinstance(call, dict) else None
        reference = reference if isinstance(reference, dict) else {}
        outcome = receipt.get('outcome')
        for item in (reference.get('id'), reference.get('from_test'), reference.get('from_skill_result'), outcome.get('suite_id') if isinstance(outcome, dict) else None):
            if isinstance(item, str) and ID_PATTERN.fullmatch(item): identifiers.append(item)
        if isinstance(reference.get('from_tests'), list):
            identifiers.extend(item for item in reference['from_tests'][:4] if isinstance(item, str) and ID_PATTERN.fullmatch(item))
        hints=message.get('_observed_record_ids',[])
        if isinstance(hints,list):
            identifiers.extend(item for item in hints[:32] if isinstance(item,str) and ID_PATTERN.fullmatch(item))
        content=message.get('content','')
        if not isinstance(content,str) or len(content)>6000:continue
        try:identifiers.extend(record_identifiers(json.loads(content)))
        except (ValueError,RecursionError):continue
    return list(dict.fromkeys(identifiers))[:32]


def argument_catalog(memory, queue=None, messages=(), *, include_descriptions=False, include_test_suites=False,
                     include_configurations=False, include_images=False, include_knowledge=False, idle=False):
    """Current small catalog, plus independently verified recently inspected IDs."""
    # Put inspected IDs first so a later page remains usable beyond the catalog's
    # ordinary first page. get_skill performs its own ID and trash checks.
    skills=[]; seen=set()
    observed=_observed_ids(messages)
    for identifier in observed:
        try:row=memory.get_skill(identifier)
        except ValueError:continue
        if row is not None:
            row=dict(row,revision=row['current_revision'],enabled=row['current_enabled'])
            skills.append(row);seen.add(identifier)
    for row in memory.list_skills(include_disabled=True,limit=MAX_ROWS):
        if row['id'] not in seen:
            skills.append(row);seen.add(row['id'])
    skill_rows=[{'id':row['id'],'name':str(row['name'])[:80],'revision':row['revision'],'enabled':bool(row['enabled'])}
                for row in skills[:MAX_ROWS]]
    jobs=queue.snapshot(limit=MAX_ROWS).get('jobs',[]) if queue is not None else []
    catalog={'skills':skill_rows,
        'tasks':[{'id':row['id'],'status':str(row['status'])[:24]} for row in jobs[:MAX_ROWS]]}
    if include_knowledge:
        methods = [('claim', 'list_knowledge_claims', 'id'), ('entity', 'list_knowledge_entities', 'id'),
                   ('type', 'list_knowledge_types', 'name')]
        if all(callable(getattr(memory, method, None)) for _, method, _ in methods):
            catalog['knowledge_targets'] = [
                {'kind': kind, 'id': row[key]}
                for kind, method, key in methods
                for row in getattr(memory, method)(limit=MAX_ROWS)]
    if not idle:
        from .skill_input_sources import input_sources, input_catalog
        sources = input_catalog(input_sources(messages))
        if sources:
            catalog['input_sources'] = sources
    # A catalog is available evidence, not a request to select its first row.
    # Exact lookup requires a user-named ID or an earlier inspected record.
    from .vision_messages import text_only_content
    request=''
    for message in reversed(messages):
        if message.get('role')!='user' or message.get('_tool_receipt'):continue
        content=text_only_content(message.get('content',''))
        try:payload=json.loads(content)
        except (ValueError,RecursionError):payload=None
        if isinstance(payload,dict) and payload.get('type')=='pandora_context_data':continue
        request=payload['text'] if isinstance(payload,dict) and payload.get('type')=='speaker_turn' and isinstance(payload.get('text'),str) else content
        break
    if include_images and hasattr(memory, 'list_owned_artifacts'):
        from .owned_trash import _IMAGE_ID
        explicit = re.findall(r'(?<![\w-])' + _IMAGE_ID.pattern.removesuffix(r'\Z') + r'(?![\w-])', request)
        verified = []
        for identifier in list(dict.fromkeys(explicit))[:8]:
            try:
                memory.resolve_owned_image(identifier)
            except (ValueError, OSError):
                continue
            verified.append(identifier)
        catalog['explicit_image_target'] = bool(explicit)
        catalog['image_ids'] = verified if explicit else [
            row['id'] for row in memory.list_owned_artifacts(limit=8)]
    catalog['lookup_ids']={section:[row['id'] for row in catalog[section]
        if row['id'] in observed or re.search(r'(?<![\w-])'+re.escape(row['id'])+r'(?![\w-])',request)]
        for section in ('skills','tasks')}
    if include_configurations and hasattr(memory, 'config_artifact_ids'):
        # Exact user-named missing records remain queryable. These are bounded
        # read targets, not proof of existence, values, or permission to edit.
        actual = memory.config_artifact_ids()
        named = re.findall(r'(?<![\w:.-])(?:baseline|current):[a-z0-9_.-]{1,100}(?![\w:.-])', request)
        # A sentence-ending period is not a new missing record when the exact
        # known identifier precedes it. Preserve genuinely unknown targets.
        named = [item.rstrip('.') if item not in actual and item.rstrip('.') in actual else item for item in named]
        preferred = ['current:effective.settings', 'current:saved.settings', 'baseline:saved.settings',
                     'current:factory.defaults', 'baseline:factory.defaults']
        ordered = named + observed + [item for item in preferred if item in actual] + actual
        catalog['configuration_lookup_ids'] = list(dict.fromkeys(item for item in ordered
            if CONFIG_ID_PATTERN.fullmatch(item) and (item in named or item in observed or item in actual)))[:MAX_ROWS]
    catalog['drafts'] = []
    if hasattr(memory, '_operation') and hasattr(memory, 'get_activity'):
        from .drafts import get_draft, list_drafts
        candidates = observed + re.findall(r'\b[a-f0-9]{32}\b', request)
        targets = [draft for identifier in dict.fromkeys(candidates) if (draft := get_draft(memory, identifier))]
        targets += list_drafts(memory, limit=50)['rows']
        seen_drafts = set()
        for row in targets:
            if row['id'] in seen_drafts: continue
            catalog['drafts'].append({key: row[key] for key in ('id', 'title', 'kind')})
            if len(json.dumps(catalog, ensure_ascii=False).encode('utf-8')) > 14000:
                catalog['drafts'].pop(); break
            seen_drafts.add(row['id'])
            if len(catalog['drafts']) == 16: break
        catalog['revisable_draft_ids']=[row['id'] for row in catalog['drafts'] if idle or row['id'] in candidates]
        from .skill_output_drafts import skill_output_record, ID
        output_candidates=list(reversed(candidates))
        if idle:
            output_candidates += [row['id'] for row in memory.list_activities(limit=8) if skill_output_record(row)]
        outputs=[]
        for identifier in list(dict.fromkeys(output_candidates))[:32]:
            if not ID.fullmatch(identifier): continue
            source=skill_output_record(memory.get_activity(identifier))
            if source is None: continue
            outputs.append({key:source[key] for key in ('id','skill_id','revision','sha256','characters')})
            if len(json.dumps(dict(catalog,skill_outputs=outputs),ensure_ascii=False).encode('utf-8'))>14000:
                outputs.pop(); break
            if len(outputs)==(3 if idle else 8): break
        if outputs: catalog['skill_outputs']=outputs
    if hasattr(memory, 'list_code_proposals'):
        coding_jobs = memory.list_code_proposals()
        # Keep the current user-named retained job inside the bounded page.
        # Membership still comes from Kuzu; text cannot invent a job or grant permission.
        coding_jobs.sort(key=lambda row: (
            not re.search(r'(?<![\w-])' + re.escape(row['id']) + r'(?![\w-])', request),
            row['id'] not in observed))
        if coding_jobs:
            catalog['code_jobs'] = []
            for row in coding_jobs[:16]:
                keys = ('id', 'status', 'kind') if row.get('kind') in {'consultation', 'planning'} else ('id', 'skill_id', 'source_revision', 'status')
                if row.get('kind') == 'creation':
                    from .coding_proposals import code_job_observation
                    item = code_job_observation(memory, memory.code_proposal(row['id']))
                else: item = {key: row[key] for key in keys}
                catalog['code_jobs'].append(item)
                if len(json.dumps(catalog, ensure_ascii=False).encode('utf-8')) > 15000:
                    catalog['code_jobs'].pop(); break
        if any(row.get('kind')=='planning' and row['status']=='reviewed' for row in coding_jobs):
            from .tool_outcomes import is_test_id
            records=[];seen_activities=set()
            for identifier in observed:
                if not is_test_id(identifier):continue
                record=memory.get_activity(identifier)
                if record is not None:records.append(record);seen_activities.add(identifier)
            records.extend(row for row in memory.list_activities(limit=12) if row['id'] not in seen_activities)
            catalog['activities']=[]
            for row in records:
                plan=row.get('plan') or {}
                if plan.get('action')=='compare_plan' or (plan.get('action')=='code_assist' and (plan.get('parameters') or {}).get('operation')=='compare'):
                    continue  # A comparison is not evidence of any proposed work executing.
                catalog['activities'].append({'id':row['id'],'action':str((row.get('plan') or {}).get('action',''))[:64],
                                              'status':row['status']})
                if len(json.dumps(catalog, ensure_ascii=False).encode('utf-8')) > 15000:
                    catalog['activities'].pop(); break
                if len(catalog['activities'])==12:break
    if hasattr(memory, 'list_skill_repairs'):
        repairs = memory.list_skill_repairs()
        repairs.sort(key=lambda row: (row['id'] not in observed, -row['created_epoch']))
        if repairs:
            catalog['repair_jobs'] = []
            for row in repairs[:16]:
                catalog['repair_jobs'].append({k:row[k] for k in ('id', 'status', 'skill_id', 'source_revision')})
                if len(json.dumps(catalog, ensure_ascii=False).encode('utf-8')) > 15000:
                    catalog['repair_jobs'].pop(); break
    if include_test_suites:
        from .skill_testing import saved_test_reference
        from .tool_outcomes import is_test_id
        candidates = observed + re.findall(r'\b[a-f0-9]{32}\b', request)
        candidates += [row['id'] for row in memory.list_activities(limit=24)
                       if (row.get('plan') or {}).get('action') == 'test_skill']
        suites, seen = [], set()
        skill_ids = {row['id'] for row in catalog['skills']}
        catalog['test_suites'] = suites
        for identifier in dict.fromkeys(candidates):
            if not is_test_id(identifier): continue
            try: row = saved_test_reference(memory, identifier)
            except (ValueError, KeyError, TypeError): continue
            if row['skill_id'] not in skill_ids or row['id'] in seen: continue
            suites.append(row)
            if len(json.dumps(catalog, ensure_ascii=False).encode('utf-8')) > 16000:
                suites.pop(); break
            seen.add(row['id'])
            if len(suites) == 8: break
    if include_descriptions:
        from .skill_catalog import catalog_description
        for row, source in zip(catalog['skills'], skills[:MAX_ROWS]):
            description = str(catalog_description(source))
            if not description:
                continue
            # Purpose, input limits and non-effects may occur anywhere in a
            # saved description. Never turn a complete contract into a prefix
            # that silently drops its qualifications. This is presentation
            # only: the stored skill and its revision remain unchanged.
            row['description'] = description if len(description) <= MAX_SKILL_DESCRIPTION else DESCRIPTION_OMITTED
            if len(json.dumps(catalog, ensure_ascii=False).encode('utf-8')) > 16000:
                row['description'] = DESCRIPTION_OMITTED
                if len(json.dumps(catalog, ensure_ascii=False).encode('utf-8')) > 16000:
                    row.pop('description')
    return validate_catalog(catalog)


def validate_grounded_call(call,catalog):
    """Reject an out-of-catalog exact lookup; querying the section stays available."""
    if isinstance(call,dict) and call.get('action')=='compare_plan':
        from .plan_comparison import comparison_call
        validate_grounded_call(comparison_call(call),catalog)
        return call
    if catalog is None:return call
    catalog=validate_catalog(catalog)
    if call['action'] == 'remove_knowledge' and 'knowledge_targets' in catalog:
        if call['parameters'] not in catalog['knowledge_targets']:
            raise ValueError('Choose an observed knowledge kind and matching record ID, not an activity, draft or agenda ID.')
    if call['action'] in {'show_image', 'remove_artifact'} and 'image_ids' in catalog:
        identifiers = catalog['image_ids']
        identifier = call['parameters'].get('id')
        latest_allowed = (call['action'] == 'show_image' and identifier == 'latest'
                          and identifiers and not catalog.get('explicit_image_target'))
        if identifier not in identifiers and not latest_allowed:
            raise ValueError('Choose an available saved image ID. Paths, website links and job IDs cannot identify saved images.')
    if call['action'] == 'export_draft':
        if not any(row['id'] == call['parameters'].get('id') for row in catalog.get('drafts', [])):
            raise ValueError('Discover the existing completed draft with read_self drafts before exporting.')
    if call['action'] == 'write_draft':
        params=call['parameters']
        revisable=catalog.get('revisable_draft_ids',[row['id'] for row in catalog.get('drafts',[])])
        if 'required_draft_parent' in catalog and params.get('revises') != catalog['required_draft_parent']:
            raise ValueError('A correction must revise the selected draft parent.')
        if 'revises' in params and params['revises'] not in revisable:
            raise ValueError('Discover or explicitly name the existing draft before revising it.')
        if 'from_skill_result' in params and not any(row['id']==params['from_skill_result'] and
                row['sha256']==params['source_sha256'] for row in catalog.get('skill_outputs',[])):
            raise ValueError('Run or inspect the completed skill result before copying its exact output.')
        return call
    if call['action'] == 'adopt_skill':
        validate_grounded_call({'action': 'update_skill', 'parameters': call['parameters']}, catalog)
        return call
    if call['action'] == 'repair_skill':
        params = call['parameters']
        if params['operation'] == 'request':
            row = next((r for r in catalog['skills'] if r['id'] == params['id']), None)
            if not row or not row['enabled'] or row['revision'] != params['revision']:
                raise ValueError('Repair needs an observed current enabled skill revision.')
            if not any(r['id'] == params['from_test'] and r['skill_id'] == params['id'] for r in catalog.get('test_suites', [])):
                raise ValueError('Discover the original same-skill test suite before requesting repair.')
        elif not any(r['id'] == params['id'] for r in catalog.get('repair_jobs', [])):
            raise ValueError('Discover the repair with read_self repairs before using its id.')
        return call
    if call['action'] == 'code_assist':
        params = call['parameters']
        if params['operation'] == 'compare':
            from .plan_comparison import validate_comparison, comparison_targets
            validate_comparison(params)
            if not any(row['id']==params['id'] and row.get('kind')=='planning' and row['status']=='reviewed'
                       for row in catalog.get('code_jobs',[])):
                raise ValueError('Discover the completed planning job before comparing its evidence.')
            if not set(params['activity_ids']) <= set(comparison_targets(catalog)):
                raise ValueError('Discover saved activities before selecting them as plan evidence.')
        elif params['operation'] == 'plan':
            from .expert_planning import validate_plan_request
            validate_plan_request(params)
        elif params['operation'] == 'consult':
            if 'draft_id' in params and not any(row['id'] == params['draft_id'] for row in catalog.get('drafts', [])):
                raise ValueError('Discover the completed draft with read_self drafts before requesting its consultation.')
        elif params['operation'] == 'create':
            from .skill_creation import validate_creation
            validate_creation(params)
            if any(row['id'] == params['id'] for row in catalog['skills']):
                raise ValueError('Create requires a new skill name; use request for an existing skill.')
        elif params['operation'] in {'request', 'review'}:
            row = next((row for row in catalog['skills'] if row['id'] == params['id']), None)
            if not row or not row['enabled'] or row['revision'] != params['revision']:
                raise ValueError('Code assistance requires an observed enabled current skill revision.')
        elif not any(row['id'] == params['id'] for row in catalog.get('code_jobs', [])):
            raise ValueError('Discover the code job with read_self code_jobs before using its id.')
        return call
    if call['action'] == 'update_skill':
        params = call['parameters']
        row = next((row for row in catalog['skills'] if row['id'] == params['id']), None)
        expected = row['revision'] if row is not None else 0
        if 'edits' in params and row is None:
            raise ValueError('An exact patch needs an observed existing skill; discover its source and revision first.')
        if params['expected_revision'] != expected:
            raise ValueError('expected_revision must be the current saved revision (' + str(expected) +
                             '), not the new revision. Discover an existing skill first if it is absent from this catalog.')
        new_proposal = expected == 0 and row is None and any(job['id'] == params.get('proposal_id')
            and job.get('kind') == 'creation' and job['skill_id'] == params['id'] for job in adoptable_proposals(catalog))
        if 'proposal_id' in params and not new_proposal and (not row or not row['enabled'] or not any(
                job['id'] == params['proposal_id'] and job['status'] == 'ready' and
                job['skill_id'] == params['id'] and job['source_revision'] == expected
                for job in catalog.get('code_jobs', []))):
            raise ValueError('Adoption requires an observed ready proposal for this enabled current skill.')
        if 'from_test' in params and (not row or not row['enabled'] or not any(
                suite['id'] == params['from_test'] and suite['skill_id'] == params['id'] for suite in catalog.get('test_suites', []))):
            raise ValueError('Test-before-save requires an enabled observed skill and its observed saved test suite.')
        return call
    if call['action'] in {'read_skill', 'run_skill', 'test_skill'}:
        if call['action'] == 'run_skill' and 'input_ref' in call['parameters']:
            if call['parameters']['input_ref'] not in {row['ref'] for row in catalog.get('input_sources', [])}:
                raise ValueError('Use an input_ref observed in this user turn, or supply input.')
        permitted = {row['id'] for row in catalog['skills']
                     if call['action'] == 'read_skill' or row['enabled']}
        if call['parameters']['id'] not in permitted:
            raise ValueError('That saved skill id is not in the observed catalog. Discover the actual skill first.')
        current = next(row['revision'] for row in catalog['skills'] if row['id'] == call['parameters']['id'])
        if call['parameters']['revision'] > current:
            raise ValueError('That revision has not been saved; the observed current revision is ' + str(current) +
                             '. A rejected candidate does not create a new revision.')
        if call['action'] == 'test_skill' and {'from_test', 'from_tests'} & call['parameters'].keys():
            params = call['parameters']
            references = [params['from_test']] if 'from_test' in params else params['from_tests']
            if not all(any(row['id'] == identifier and row['skill_id'] == params['id']
                           for row in catalog.get('test_suites', [])) for identifier in references):
                raise ValueError('That test suite was not observed for this skill. Discover it with read_self section skill_tests.')
        return call
    if call['action'] != 'read_self': return call
    params=call['parameters']; section=params['section']; identifier=params.get('id','')
    if (section == 'configuration' and identifier and 'configuration_lookup_ids' in catalog
            and any(item not in catalog['configuration_lookup_ids'] for item in
                    (identifier, *([params['compare_to']] if 'compare_to' in params else [])))):
        raise ValueError('Use a configuration_lookup_ids record id, or omit id to discover configurations; field names belong in pointer.')
    permitted=catalog.get('lookup_ids',{}).get(section,[row['id'] for row in catalog.get(section,[])])
    if section == 'repairs': permitted = list(permitted) + [row['id'] for row in catalog.get('repair_jobs', [])]
    if section in ('skills','tasks','code_jobs','repairs','drafts') and identifier and identifier not in permitted:
        raise ValueError('That exact '+section+' id was not observed. Omit id and search using query or page the catalog.')
    return call


def adoptable_proposals(catalog):
    """Observed readiness plus current enabled head; never permission to adopt."""
    catalog = validate_catalog(catalog)
    skills = {row['id']: row for row in catalog['skills'] if row['enabled']}
    return [job for job in catalog.get('code_jobs', []) if job['status'] == 'ready' and (
            (job.get('kind') == 'creation' and job.get('source_current') is True and job['skill_id'] not in skills)
            or (job.get('kind') != 'creation' and job['skill_id'] in skills and job['source_revision'] == skills[job['skill_id']]['revision']))]


def available_route_actions(actions, catalog):
    """Remove operations with no current target; capability gates still apply."""
    if catalog is None: return list(actions)
    catalog = validate_catalog(catalog)
    unavailable = set()
    if 'knowledge_targets' in catalog and not catalog['knowledge_targets']:
        unavailable.add('remove_knowledge')
    if not catalog.get('activities') or not any(r.get('kind')=='planning' and r['status']=='reviewed' for r in catalog.get('code_jobs',[])):
        unavailable.add('compare_plan')
    if not catalog['skills']: unavailable.add('read_skill')
    enabled = any(row['enabled'] for row in catalog['skills'])
    if not enabled: unavailable.update(('run_skill', 'test_skill'))
    if not enabled and not catalog.get('repair_jobs'): unavailable.add('repair_skill')
    if 'test_suites' in catalog and not catalog.get('repair_jobs'):
        eligible = {r['id'] for r in catalog['skills'] if r['enabled']}
        if not any(r['skill_id'] in eligible for r in catalog['test_suites']): unavailable.add('repair_skill')
    # General consultation needs no installed skill; permission gates still apply.
    if not adoptable_proposals(catalog): unavailable.add('adopt_skill')
    if not catalog.get('drafts'): unavailable.add('export_draft')
    if 'image_ids' in catalog and not catalog['image_ids']:
        unavailable.update(('show_image', 'remove_artifact'))
    return [action for action in actions if action not in unavailable]
