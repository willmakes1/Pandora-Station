"""Evidence-bound helper experiments; saved tests never grant host execution.

The fixed host compares receipts, not stdout claims. Tests remain agent-authored:
passing them establishes their observed process outcomes, not independent
generalization, design quality, physical validity, or consciousness.
"""
from copy import deepcopy
from contextlib import contextmanager
from datetime import datetime, timezone
import ast
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import threading
import uuid

from .improvement_contract import OPERATIONS, schema

LOCK = threading.RLock()
MAX_SOURCE_BYTES = 256 * 1024
SOURCE = 'pandora.improvement_experiments'
LIMITS = ('Frozen agent-authored test process outcomes and optional fixed geometry checks only. '
          'Transfer cases are declared distinct tests, not independent hidden holdouts. '
          'Data/environment isolation, test adequacy, general competence, visual fidelity and physical product safety remain unverified.')


def _now():
    return datetime.now(timezone.utc).isoformat()


def _hash(body):
    return hashlib.sha256(body).hexdigest()


def _encoded(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False, indent=2).encode('utf8')


def _active(check, cancel):
    if cancel is not None and cancel.is_set():
        raise InterruptedError('Improvement operation cancelled.')
    if check is not None:
        check()


def _stamp(value):
    if not isinstance(value, str):
        raise ValueError('Execution evidence needs a saved timestamp.')
    parsed = datetime.fromisoformat(value.replace('Z', '+00:00'))
    if parsed.tzinfo is None:
        raise ValueError('Execution timestamps must include a timezone.')
    return parsed


def _root(memory):
    if memory is None:
        raise ValueError('Improvement experiments require saved activity memory.')
    from .owner_facts import catalog_root
    path = catalog_root(memory) / 'improvements'
    _safe(path)
    return path


def _safe(path):
    for parent in (path, *path.parents):
        if parent.is_symlink() or getattr(parent, 'is_junction', lambda: False)():
            raise ValueError('Improvement files cannot use linked paths.')


def _folder(memory, identifier):
    if not isinstance(identifier, str) or not re.fullmatch('[a-z][a-z0-9_-]{0,63}', identifier):
        raise ValueError('Use a lowercase improvement ID.')
    path = _root(memory) / identifier
    _safe(path)
    return path


@contextmanager
def _allocation(budget, amount):
    token = budget.reserve(amount) if budget is not None else None
    growth = [0]
    try:
        yield growth
    finally:
        if token is not None:
            if growth[0]: budget.commit(token, growth[0])
            else: budget.release(token)


def _write(path, body, budget=None):
    _safe(path)
    old = path.stat().st_size if path.exists() else 0
    with _allocation(budget, len(body)+4096) as growth:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
        try:
            with temporary.open('xb') as stream:
                stream.write(body); stream.flush(); os.fsync(stream.fileno())
            os.replace(temporary, path)
            growth[0] = max(0, len(body)-old)
        finally:
            temporary.unlink(missing_ok=True)


def _save(memory, record, budget):
    record['updated_at'] = _now()
    _write(_folder(memory, record['id'])/'record.json', _encoded(record), budget)


def _read(memory, identifier):
    path = _folder(memory, identifier)/'record.json'
    _safe(path)
    if not path.is_file() or path.stat().st_size > 16*1024**2:
        raise ValueError('Unknown or oversized improvement experiment; use improvement_list.')
    record = json.loads(path.read_text('utf8'))
    if record.get('id') != identifier or record.get('schema_version') != 1:
        raise ValueError('Improvement record identity is invalid.')
    if _hash(_encoded(record['contract'])) != record.get('contract_sha256'):
        raise ValueError('Frozen improvement contract hash changed.')
    return record


def _source(files, session_id, path):
    from .mini_task_contract import relative_path
    path = relative_path(path)
    if PurePosixPath(path).suffix != '.py':
        raise ValueError('Improvement sources and tests must be existing .py files.')
    size, body = files.read(session_id, 'work', path, maximum=MAX_SOURCE_BYTES+1)
    if type(size) is not int or not 0 < size <= MAX_SOURCE_BYTES or size != len(body):
        raise ValueError('Improvement source must be a complete nonempty file up to256KiB.')
    text = body.decode('utf8')
    if not text.strip() or '\x00' in text:
        raise ValueError('Improvement source is empty or contains NUL.')
    tree = ast.parse(text, filename=path)
    return body, tree


def _assertions(tree):
    # Filters trivial assertion-free demonstrations. This is never a proof of
    # coverage: tests may still be weak, dishonest or select the wrong behavior.
    return sum(isinstance(n, ast.Assert) and not isinstance(n.test, ast.Constant)
               or isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
               and n.func.attr.startswith('assert') and bool(n.args)
               for n in ast.walk(tree))


def _snapshot(memory, record, item):
    path = _folder(memory, record['id'])/item['snapshot']
    _safe(path)
    body = path.read_bytes()
    if len(body) != item['bytes'] or _hash(body) != item['sha256']:
        raise ValueError('Pinned improvement source snapshot changed.')
    return body


def _items(record):
    contract = record['contract']
    return [contract['baseline'], contract['candidate'], *contract['tests']]


def _current(record, files, session_id, check, cancel):
    for item in _items(record):
        _active(check, cancel)
        body, _ = _source(files, session_id, item['path'])
        if _hash(body) != item['sha256']:
            raise ValueError('Frozen experiment source changed: '+item['path']+'. Begin a new experiment.')


def _summary(record, *, detail=False):
    contract = record['contract']
    result = {k: record[k] for k in ('id','status','created_at','updated_at','contract_sha256')}
    result.update(goal=contract['goal'], kind=contract['kind'], workspace_id=contract['workspace_id'],
                  limits=LIMITS, general_improvement_verified=False)
    if record.get('evaluation'):
        evaluation = record['evaluation']
        result['evaluation'] = deepcopy(evaluation if detail else {k: evaluation[k] for k in (
            'eligible','candidate_passes','baseline_failures','findings','evaluated_at')})
    if record.get('pending_mutation'):
        result['pending_mutation'] = {k:record['pending_mutation'][k] for k in ('decision','request_id','before_sha256','target_sha256')}
    if detail:
        result['contract'] = deepcopy(contract)
        result['decisions'] = deepcopy(record['decisions'][-20:])
        result['decision_count'] = record.get('decision_count', len(record['decisions']))
        if record['status'] in {'awaiting_trials','evaluated','not_improved'}:
            result['trial_calls'] = [
                {'test': test['path'], 'kind': test['kind'], 'variant': variant,
                 'call': {'action': 'mini_task', 'parameters': {
                     'operation': 'run_blender' if contract['kind']=='blender' else 'run_python',
                     'path': test['path'], 'args': ['--candidate','/work/'+contract[variant]['path']]}}}
                for test in contract['tests'] for variant in ('baseline','candidate')]
    result['read'] = {'operation':'improvement_list','id':record['id']}
    return result


def _mirror(memory, record, budget):
    """The JSON contract is authoritative; notes are a compact retrieval mirror."""
    text = json.dumps({'source':SOURCE, **_summary(record)}, ensure_ascii=False, sort_keys=True)
    digest = _hash(text.encode('utf8'))
    try:
        source = SOURCE+':'+record['id']
        notes = memory.list_notes(limit=1000)
        note = next((row for row in notes if row.get('source') == source), None)
        if record.get('mirror_sha256') == digest and note is not None and note.get('content') == text:
            return
        if note is None:
            note = memory.add_note(text, title='Improvement experiment: '+record['id'], source=source, global_scope=False)
        elif note.get('content') != text:
            note = memory.update_note(note['id'], text, title='Improvement experiment: '+record['id'], source=source)
        record['mirror_note_id'], record['mirror_sha256'] = note['id'], digest
        # Avoid updated_at changing the mirrored payload on every read.
        _write(_folder(memory, record['id'])/'record.json', _encoded(record), budget)
    except (OSError, ValueError, RuntimeError, AttributeError):
        # A model-memory outage cannot erase the durable contract or hide a
        # committed workspace mutation. Later explicit inspections retry sync.
        return


def _begin(params, memory, files, session_id, check, cancel, budget):
    folder = _folder(memory, params['id'])
    declaration = {k:deepcopy(v) for k,v in params.items() if k != 'operation'}
    declaration.setdefault('kind','python')
    if (folder/'record.json').exists():
        existing = _read(memory,params['id'])
        if existing['declaration'] != declaration or existing['contract']['workspace_id'] != session_id:
            raise ValueError('This improvement ID already pins a different contract.')
        return existing
    paths = [params['baseline_path'],params['candidate_path'],*(t['path'] for t in params['tests'])]
    if len(paths) != len(set(paths)) or {t['kind'] for t in params['tests']} != {'regression','transfer'}:
        raise ValueError('Use distinct source/test paths and at least one regression and one transfer test.')
    snapshots=[]
    for index,path in enumerate(paths):
        _active(check,cancel)
        body,tree=_source(files,session_id,path)
        item={'path':path,'sha256':_hash(body),'bytes':len(body),'snapshot':f'source-{index}.py',
              'ast_sha256':_hash(ast.dump(tree,include_attributes=False).encode('utf8'))}
        if index >= 2:
            item.update(kind=params['tests'][index-2]['kind'],declared_assertions=_assertions(tree))
            if not item['declared_assertions']:
                raise ValueError('Each frozen test needs a nonconstant assert or assertion call; test adequacy remains unverified.')
        snapshots.append((item,body))
    if snapshots[0][0]['ast_sha256'] == snapshots[1][0]['ast_sha256']:
        raise ValueError('Candidate must differ from the baseline beyond comments/formatting.')
    if len({item['ast_sha256'] for item,_ in snapshots[2:]}) != len(snapshots)-2:
        raise ValueError('Regression and transfer tests must differ beyond comments/formatting.')
    contract={'goal':params['goal'],'kind':declaration['kind'],'workspace_id':session_id,
              'baseline':snapshots[0][0],'candidate':snapshots[1][0],
              'tests':[item for item,_ in snapshots[2:]]}
    stamp=_now()
    record={'schema_version':1,'id':params['id'],'created_at':stamp,'updated_at':stamp,
            'declaration':declaration,'contract':contract,'contract_sha256':_hash(_encoded(contract)),
            'status':'awaiting_trials','evaluation':None,'decisions':[],'pending_mutation':None}
    _current(record,files,session_id,check,cancel)
    for item,body in snapshots:
        _write(folder/item['snapshot'],body,budget)
    _save(memory,record,budget)
    return record


def _run(record, memory, identifier):
    activity=memory.get_activity(identifier)
    if not isinstance(activity,dict) or activity.get('status') not in {'completed','failed'}:
        raise ValueError('Trial is not a completed saved execution: '+identifier)
    plan=activity.get('plan') or {}; params=plan.get('parameters') or {}; result=activity.get('result') or {}
    contract=record['contract']
    if (plan.get('action')!='mini_task' or params.get('operation') not in {'run_python','run_blender','run_script'}
            or result.get('operation')!=params['operation'] or result.get('path')!=params.get('path')
            or result.get('session_id')!=contract['workspace_id']
            or result.get('actor')!='harley-pc' or not result.get('request_id') or result.get('execution_started') is not True
            or type(result.get('exit_code')) is not int or type(result.get('duration_seconds')) not in (int,float)
            or not math.isfinite(result['duration_seconds']) or result['duration_seconds']<0):
        raise ValueError('Trial lacks matching actual sandbox execution metadata: '+identifier)
    if not _request_matches(params,result):
        raise ValueError('Trial receipt does not bind the exact saved tool arguments.')
    if result.get('failure') or result['exit_code']<0:
        raise ValueError('Cancelled, interrupted or infrastructure-failed trials are inconclusive; rerun the test.')
    if _stamp(activity.get('created_at')) < _stamp(record['created_at']):
        raise ValueError('Trials must run after their contract was frozen: '+identifier)
    if _stamp(activity.get('updated_at')) < _stamp(activity.get('created_at')):
        raise ValueError('Trial timestamps are reversed.')
    test=next((t for t in contract['tests'] if t['path']==params.get('path')),None)
    variant=next((name for name in ('baseline','candidate')
                  if params.get('args')==['--candidate','/work/'+contract[name]['path']]),None)
    if test is None or variant is None:
        raise ValueError('Trial must run one frozen test against exactly one pinned variant using --candidate.')
    preflight=result.get('runtime_preflight') or {}
    if (preflight.get('source')!='pandora.workspace_source' or preflight.get('status')!='ready'
            or preflight.get('path')!=test['path'] or preflight.get('source_sha256')!=test['sha256']
            or preflight.get('requested_operation')!=params['operation']
            or preflight.get('resolved_operation')!=result.get('resolved_operation')):
        raise ValueError('Trial runtime preflight does not bind the frozen test source and selected runtime.')
    manifest=result.get('execution_input_manifest')
    if (not isinstance(manifest,dict) or not manifest or len(manifest)>10000
            or any(not isinstance(k,str) or not isinstance(v,str) or re.fullmatch('[a-f0-9]{64}',v) is None for k,v in manifest.items())
            or result.get('before_manifest')!=manifest or result.get('after_manifest')!=manifest):
        raise ValueError('Trial requires unchanged complete source manifests; test/source mutations invalidate comparison.')
    if any(manifest.get(item['path'])!=item['sha256'] for item in _items(record)):
        raise ValueError('Trial did not execute the frozen baseline, candidate and test sources.')
    runtime=result.get('resolved_operation',params['operation'])
    if contract['kind']=='blender' and runtime!='run_blender':
        raise ValueError('Blender experiments require actual Blender execution.')
    if contract['kind']!='blender' and runtime!='run_python':
        raise ValueError('Python/CAD experiments require actual Python execution.')
    return {'activity_id':identifier,'test':test['path'],'kind':test['kind'],'variant':variant,
            'passed':result['exit_code']==0 and result.get('ok') is True,
            'exit_code':result['exit_code'],'duration_seconds':result['duration_seconds'],
            'completed_at':activity['updated_at'],'manifest':manifest,'result':result,'runtime':runtime}


def _request_matches(params, receipt):
    from .mini_task_contract import validate_mini_task
    request={'session_id':receipt.get('session_id'),'request_id':receipt.get('request_id'),**validate_mini_task(params)}
    body=json.dumps({'actor':'harley-pc','request':request},ensure_ascii=False,sort_keys=True,separators=(',',':')).encode('utf8')
    return receipt.get('request_digest')==_hash(body)


def _geometry(record, runs, check_ids, memory, files, session_id, check, cancel):
    if record['contract']['kind']=='python': return [],[]
    checks=[];findings=[]
    for identifier in check_ids:
        _active(check,cancel)
        row=memory.get_activity(identifier) or {}; plan=row.get('plan') or {}; params=plan.get('parameters') or {}; result=row.get('result') or {}
        if (row.get('status')!='completed' or plan.get('action')!='mini_task' or params.get('operation')!='geometry_check'
                or result.get('operation')!='geometry_check' or result.get('session_id')!=session_id
                or result.get('actor')!='harley-pc' or not result.get('request_id')
                or result.get('source')!='pandora.fixed_geometry_probe' or result.get('path')!=params.get('path')
                or result.get('geometry_executed') is not True or not _request_matches(params,result)
                or result.get('ok') is not True or result.get('passed') is not True
                or result.get('data_before')!=result.get('data_after') or not result.get('data_after')):
            raise ValueError('A geometry check needs matching passing fixed host evidence: '+identifier)
        checks.append((identifier,row,result))
    evidence=[]
    for trial in (r for r in runs if r['variant']=='candidate' and r['passed']):
        result=trial['result']; readback=result.get('artifact_readback') or {}
        artifacts=result.get('artifact_observations') or []
        if (readback.get('source')!='pandora.workspace_execution' or readback.get('unchanged_during_readback') is not True
                or readback.get('data_version')!=result.get('data_after') or readback.get('status')!='observed'
                or readback.get('omitted')!=0 or readback.get('errors')!=[]):
            findings.append('Candidate trial lacks host-captured changed output bytes: '+trial['activity_id']);continue
        geometry=[a for a in artifacts if a.get('ok') is True and a.get('artifact_origin')=='persisted_data_readback'
                  and PurePosixPath(str(a.get('path',''))).suffix.lower() in {'.stl','.step','.stp'}
                  and a.get('area') in {'data','/data'} and a.get('data_before')==a.get('data_after')==result.get('data_after')
                  and type(a.get('bytes')) is int and a['bytes']>0
                  and isinstance(a.get('sha256'),str) and re.fullmatch('[a-f0-9]{64}',a['sha256'])]
        if any(PurePosixPath(str(a.get('path',''))).suffix.lower() in {'.stl','.step','.stp'}
               and a not in geometry for a in artifacts):
            findings.append('Candidate geometry readback is incomplete or invalid: '+trial['activity_id'])
        if not geometry:
            findings.append('Candidate trial produced no captured geometry: '+trial['activity_id']);continue
        for artifact in geometry:
            matching=[]
            for identifier,row,checked in checks:
                if (_stamp(row.get('created_at')) >= _stamp(trial['completed_at'])
                        and checked.get('data_after')==result.get('data_after')
                        and any(e.get('path')==artifact['path'] and e.get('sha256')==artifact['sha256']
                                and e.get('area')=='data' and e.get('bytes')==artifact.get('bytes') for e in checked.get('evidence',[]))):
                    matching.append(identifier)
            if not matching:
                findings.append('Captured geometry needs a matching fixed check: '+artifact['path']);continue
            body_hash=hashlib.sha256()
            class Sink:
                def write(self,body): _active(check,cancel);body_hash.update(body);return len(body)
            size=files.copy(session_id,'data',artifact['path'],Sink())
            if size!=artifact.get('bytes') or body_hash.hexdigest()!=artifact['sha256']:
                findings.append('Checked geometry changed after the trial: '+artifact['path']);continue
            evidence.append({'run_id':trial['activity_id'],'path':artifact['path'],'sha256':artifact['sha256'],'check_id':matching[0]})
    return findings,evidence


def _evaluate(record, params, memory, files, client, session_id, check, cancel):
    _current(record,files,session_id,check,cancel)
    if len(set(params['run_ids']))!=len(params['run_ids']) or len(set(params.get('check_ids',[])))!=len(params.get('check_ids',[])):
        raise ValueError('Use distinct saved activity IDs.')
    runs=[]
    for identifier in params['run_ids']:
        _active(check,cancel); runs.append(_run(record,memory,identifier))
    keys={(r['test'],r['variant']) for r in runs}
    expected={(t['path'],variant) for t in record['contract']['tests'] for variant in ('baseline','candidate')}
    if len(keys)!=len(runs) or keys!=expected:
        raise ValueError('Supply exactly one baseline and candidate trial per frozen test.')
    if any(r['manifest']!=runs[0]['manifest'] or r['runtime']!=runs[0]['runtime'] for r in runs[1:]):
        raise ValueError('Paired trials require identical full dependency source manifests and runtime.')
    if record['contract']['kind']=='python':
        for test in record['contract']['tests']:
            pair=[r['result'] for r in runs if r['test']==test['path']]
            if (not pair[0].get('data_before') or pair[0]['data_before']!=pair[1].get('data_before')
                    or any(r.get('data_after')!=r['data_before'] for r in pair)):
                raise ValueError('Python helper trials require identical unchanged data revisions for each pair.')
    _active(check,cancel)
    request={'operation':'list','limit':1};request_id=str(uuid.uuid4())
    snapshot=client.invoke(request,cancel=cancel,request_id=request_id,actor='harley-pc',session_id=session_id)
    if (not isinstance(snapshot,dict) or snapshot.get('ok') is not True or snapshot.get('operation')!='list'
            or snapshot.get('session_id')!=session_id or snapshot.get('actor')!='harley-pc'
            or snapshot.get('request_id')!=request_id or not _request_matches(request,snapshot)
            or snapshot.get('before_manifest')!=runs[0]['manifest'] or snapshot.get('after_manifest')!=runs[0]['manifest']):
        raise ValueError('A trial dependency changed or a new workspace file was added; use a new frozen experiment.')
    candidates=[r for r in runs if r['variant']=='candidate']
    failures=sum(not r['passed'] for r in runs if r['variant']=='baseline')
    findings,geometry=_geometry(record,runs,params.get('check_ids',[]),memory,files,session_id,check,cancel)
    if not all(r['passed'] for r in candidates): findings.append('Candidate did not pass every frozen test process.')
    if not failures: findings.append('No measured correctness improvement over baseline; retain as an unproven alternative.')
    return {'eligible':not findings,'evaluated_at':_now(),'contract_sha256':record['contract_sha256'],
            'candidate_passes':sum(r['passed'] for r in candidates),'baseline_failures':failures,
            'findings':findings,'runs':[{k:v for k,v in r.items() if k not in {'manifest','result'}} for r in runs],
            'run_ids':list(params['run_ids']),'check_ids':list(params.get('check_ids',[])),
            'dependency_manifest_sha256':_hash(_encoded(runs[0]['manifest'])),'geometry_evidence':geometry,
            'test_adequacy_verified':False,'independent_holdout':False,'limits':LIMITS}


def _valid_mutation(receipt, record, pending):
    edit=(receipt or {}).get('source_edit') or {}
    return (isinstance(receipt,dict) and receipt.get('ok') is True and receipt.get('operation')=='replace_lines'
            and receipt.get('session_id')==record['contract']['workspace_id'] and receipt.get('actor')=='harley-pc'
            and receipt.get('request_id')==pending['request_id'] and receipt.get('path')==record['contract']['baseline']['path']
            and edit.get('source')=='pandora.workspace_edits' and edit.get('status')=='committed'
            and edit.get('before_sha256')==pending['before_sha256'] and edit.get('content_sha256')==pending['target_sha256']
            and (receipt.get('after_manifest') or {}).get(receipt['path'])==pending['target_sha256'])


def _decision(record, entry, memory, budget):
    """Keep compact recent decisions in context and complete small history on disk."""
    entry=deepcopy(entry)
    identifier=entry.get('request_id') or str(uuid.uuid4())
    _write(_folder(memory,record['id'])/('decision-'+identifier+'.json'),_encoded(entry),budget)
    record['decision_count']=record.get('decision_count',len(record['decisions']))+1
    record['decisions']=(record['decisions']+[entry])[-20:]


def _abandon_pending(record, memory, budget, reason):
    pending=record['pending_mutation']
    _decision(record,{**pending,'completed_at':_now(),'outcome':'not_applied','diagnostic':reason},memory,budget)
    record['pending_mutation']=None
    _save(memory,record,budget)


def _finish_mutation(record, receipt, memory, files, session_id, check, cancel, budget):
    pending=record['pending_mutation']
    if not _valid_mutation(receipt,record,pending):
        raise ValueError('Mutation receipt is unavailable or mismatched; the pending decision was not replayed.')
    body,_=_source(files,session_id,record['contract']['baseline']['path'])
    if _hash(body)!=pending['target_sha256']:
        raise ValueError('The helper changed after the pending mutation; preserve it and inspect the conflict.')
    # After an actual effect, finalize the durable journal even when cancellation
    # arrives. Never replay the mutation or discard knowledge of that effect.
    record['status']='adopted' if pending['decision']=='adopt' else 'rolled_back'
    provenance={k:deepcopy(receipt[k]) for k in ('operation','session_id','request_id','actor','path','source_edit')}
    _decision(record,{**pending,'completed_at':_now(),'outcome':'applied','source_receipt':provenance},memory,budget)
    record['pending_mutation']=None
    _save(memory,record,budget)
    return receipt


def _reconcile(record, memory, files, client, session_id, check, cancel, budget):
    if not record.get('pending_mutation'): return []
    _active(check,cancel)
    pending=record['pending_mutation']
    if pending.get('phase')=='prepared':
        _abandon_pending(record,memory,budget,'Interrupted before dispatch; no sandbox request was admitted.')
        return []
    receipt=client.result(session_id,pending['request_id'])
    if _valid_mutation(receipt,record,pending):
        return [_finish_mutation(record,receipt,memory,files,session_id,check,cancel,budget)]
    if (isinstance(receipt,dict) and receipt.get('ok') is False and receipt.get('operation')=='replace_lines'
            and receipt.get('request_id')==pending['request_id'] and receipt.get('session_id')==session_id
            and receipt.get('actor')=='harley-pc' and receipt.get('path')==record['contract']['baseline']['path']
            and receipt.get('before_manifest')==receipt.get('after_manifest')
            and (receipt.get('after_manifest') or {}).get(receipt['path'])==pending['before_sha256']):
        body,_=_source(files,session_id,record['contract']['baseline']['path'])
        if _hash(body)==pending['before_sha256']:
            _abandon_pending(record,memory,budget,'Sandbox returned a terminal non-mutating failure; a new decision may retry.')
    # Unknown or still-running requests remain inspectable and are never
    # replayed. A later read can recover a separately durable terminal receipt.
    return []


def _decide(record, params, memory, files, client, session_id, check, cancel, budget):
    decision=params['decision']
    if decision=='reject':
        if record['status']=='adopted': raise ValueError('Use rollback to restore an adopted helper.')
        if record['status']=='rejected': return []
        record['status']='rejected'
        _decision(record,{'decision':'reject','reason':params['reason'],'completed_at':_now()},memory,budget)
        _save(memory,record,budget);return []
    if decision=='adopt':
        if record['status']=='adopted': return []
        if record['status'] in {'rejected','rolled_back'}: raise ValueError('Begin a new experiment after a final rejection or rollback.')
        evaluation=record.get('evaluation') or {}
        if not evaluation.get('eligible'): raise ValueError('Evaluate paired trials before adopting a candidate.')
        fresh=_evaluate(record,evaluation,memory,files,client,session_id,check,cancel)
        if not fresh['eligible']: raise ValueError('Current experiment evidence no longer supports adoption.')
        record['evaluation']=fresh
        before=record['contract']['baseline'];target=record['contract']['candidate']
    else:
        if record['status']=='rolled_back': return []
        if record['status']!='adopted': raise ValueError('Only this experiment’s adopted helper can be rolled back.')
        before=record['contract']['candidate'];target=record['contract']['baseline']
    path=record['contract']['baseline']['path']
    current,_=_source(files,session_id,path)
    if _hash(current)!=before['sha256']:
        raise ValueError('Current helper differs from the expected experiment version; no overwrite was attempted.')
    replacement=_snapshot(memory,record,target).decode('utf8')
    pending={'decision':decision,'reason':params['reason'],'request_id':str(uuid.uuid4()),
             'before_sha256':before['sha256'],'target_sha256':target['sha256'],'started_at':_now(),'phase':'prepared'}
    record['pending_mutation']=pending
    _save(memory,record,budget)  # Durable intent precedes the separately durable VM write.
    try:
        _active(check,cancel)
    except BaseException:
        _abandon_pending(record,memory,budget,'Cancelled before dispatch; no sandbox request was admitted.')
        raise
    pending['phase']='dispatched'
    _save(memory,record,budget)
    receipt=client.invoke({'operation':'replace_lines','path':path,'expected_sha256':before['sha256'],
        'start_line':1,'end_line':len(current.decode('utf8').splitlines()),'replacement':replacement},
        cancel=cancel,request_id=pending['request_id'],actor='harley-pc',session_id=session_id)
    if _valid_mutation(receipt,record,pending):
        return [_finish_mutation(record,receipt,memory,files,session_id,check,cancel,budget)]
    _reconcile(record,memory,files,client,session_id,check,cancel,budget)
    raise ValueError('Sandbox mutation did not commit; inspect improvement_list before deciding again.')


def _list_page(memory, offset=0, limit=6):
    with LOCK:
        root=_root(memory)
        records=[]
        for path in root.iterdir() if root.exists() else ():
            if path.is_dir() and (path/'record.json').is_file():
                try: records.append(_summary(_read(memory,path.name)))
                except (OSError,ValueError,KeyError,TypeError): continue
        records.sort(key=lambda r:(bool(r.get('pending_mutation')),r['updated_at']),reverse=True)
        end=offset+limit
        return {'experiments':records[offset:end],'total_count':len(records),'source':SOURCE,
                'offset':offset,'next_offset':end if end<len(records) else None,
                'meaning':'Frozen comparison contracts, not autonomous competence. Read an experiment for exact trial calls and evidence.'}


def context(memory):
    """Small read-only discovery, with no VM requests or model inference."""
    page = _list_page(memory)
    compact = []
    for record in page['experiments']:
        row = {k: record[k] for k in ('id', 'status', 'kind', 'read') if k in record}
        row['goal'] = record['goal'][:240]
        row['goal_truncated'] = len(record['goal']) > 240
        if record.get('pending_mutation'):
            row['pending_mutation'] = {'decision': record['pending_mutation']['decision']}
        if record.get('evaluation'):
            row['evaluation'] = {k: record['evaluation'][k] for k in
                ('eligible', 'candidate_passes', 'baseline_failures') if k in record['evaluation']}
        compact.append(row)
    return {'source': SOURCE, 'experiments': compact, 'total_count': page['total_count'],
            'read_more': {'operation': 'improvement_list'},
            'scope': 'Summaries only; retrieve exact experiments when relevant.'}


def execute(params, *, memory, files, client, session_id, check, cancel=None, budget=None):
    from .contract_validation import validate_contract
    validate_contract(params,schema(params.get('operation')))
    from .mini_task_contract import validate_mini_task
    params=validate_mini_task(params)
    session_id=str(uuid.UUID(session_id))
    _active(check,cancel)
    with LOCK:
        operation=params['operation'];effects=[]
        if operation=='improvement_list' and 'id' not in params:
            return {'ok':True,'operation':operation,**_list_page(memory,params.get('offset',0),params.get('limit',6)),
                    'workspace_effects':[], 'correctness_verified':False}
        if operation=='improvement_list' and any(k in params for k in ('offset','limit')):
            raise ValueError('Use either an experiment ID or list pagination, not both.')
        if operation=='improvement_begin':
            record=_begin(params,memory,files,session_id,check,cancel,budget)
        else:
            record=_read(memory,params['id'])
            if record['contract']['workspace_id']!=session_id:
                raise ValueError('Improvement belongs to a different sandbox workspace.')
            effects.extend(_reconcile(record,memory,files,client,session_id,check,cancel,budget))
            if record.get('pending_mutation') and operation!='improvement_list':
                raise ValueError('A pending sandbox decision is still uncertain; it was not replayed. Inspect improvement_list.')
            if operation=='improvement_evaluate':
                if record['status'] in {'adopted','rolled_back','rejected'}:
                    raise ValueError('This experiment is finalized; begin a new comparison.')
                record['evaluation']=_evaluate(record,params,memory,files,client,session_id,check,cancel)
                record['status']='evaluated' if record['evaluation']['eligible'] else 'not_improved'
                _save(memory,record,budget)
            elif operation=='improvement_decide':
                effects.extend(_decide(record,params,memory,files,client,session_id,check,cancel,budget))
        _mirror(memory,record,budget)
        return {'ok':True,'operation':operation,'source':SOURCE,'experiment':_summary(record,detail=True),
                'workspace_effects':effects,'correctness_verified':False}
