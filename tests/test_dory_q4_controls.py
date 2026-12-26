"""Q4 launch boundaries, persistent controls and portable harness metadata."""
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from pandora import cached_llama, config, dory_runtime, benchmark_manifest
from pandora.cache import DORY2_MODEL_ID as DORY
from pandora.harness_profiles import harness_profile, validate_profile_changes, validate_import_context
from pandora.harness_runtime_manifest import runtime_tuning_manifest
from pandora.strata_tools import StrataToolClient


def health(context=98304, loops=1, enabled=True, lanes=2, lookahead=4):
    return dict(status='ready', service='strata', api_key=True, loaded=True, model=DORY,
                max_context=context, images=False, family='dory2', loops=loops, adaptive=False,
                backend=dory_runtime.NATIVE_BACKEND, kv_type='q8_0', kv_mode='per_loop',
                device='cuda', self_draft=False, lookup_draft=False, draft_tokens=0,
                q4_lanes=enabled, lanes=lanes if enabled else 0, lookahead=lookahead if enabled else 0,
                weight_format='q4_0-derived' if enabled else 'q8_0', prompt_cache=True)


def profile(**overrides):
    return dict(config.DEFAULTS, **(dict(agent_model=DORY, agent_provider='llama_cached',
                agent_model_engines={DORY: 'strata_dory'}, agent_context=98304,
                dory_loops=1, agent_dory_q4_lanes=True, agent_dory_lane_count=2,
                agent_dory_lookahead=4, reasoning_gpu_device='auto') | overrides))


@pytest.mark.parametrize('context,loops,lanes,lookahead', [(98304,1,2,1),(128000,4,4,16)])
def test_q4_launch_health_and_metadata_keep_explicit_configuration(tmp_path, context, loops, lanes, lookahead):
    kw=dict(port=34567, context=context, gpu=True, threads=8, threads_batch=12,
            loops=loops, alias=DORY, secret='fixture', prompt_cache=True, native=True,
            q4_lanes=True, lanes=lanes, lookahead=lookahead, env={})
    command=dory_runtime.hybrid_launch(Path('python'), tmp_path/'model.gguf', **kw).command
    for flag,value in (('--ctx-size',context),('--loops',loops),('--lanes',lanes),('--lookahead',lookahead)):
        assert command[command.index(flag)+1] == str(value)
    assert '--q4-lanes' in command
    assert not {'--self-draft','--lookup-draft','--parallel-draft'} & set(command)
    expected={k:kw[k] for k in ('context','loops','alias','prompt_cache','native','q4_lanes','lanes','lookahead')}
    row=health(context,loops,True,lanes,lookahead)
    dory_runtime.validate_health(row,**expected)
    for bad in ({'q4_lanes':False},{'lanes':0},{'lookahead':0},{'weight_format':'q8_0'}):
        with pytest.raises(ValueError): dory_runtime.validate_health(row|bad,**expected)
    old={k:v for k,v in row.items() if k not in {'q4_lanes','lanes','lookahead','weight_format'}}
    with pytest.raises(ValueError): dory_runtime.validate_health(old,**expected)
    dory_runtime.validate_health(old,**(expected|{'q4_lanes':False}))


@pytest.mark.parametrize('conflict', ['self_draft','adaptive_draft','parallel_draft'])
def test_q4_rejects_other_modes_before_launch_and_import(tmp_path, monkeypatch, conflict):
    monkeypatch.setattr(config,'DATA',tmp_path)
    saved=profile(**{'agent_dory_'+conflict:True})
    with pytest.raises(ValueError,match='Shared Q4 lanes cannot'):
        config.save_settings(saved)
    assert not (tmp_path/'settings.json').exists()
    with pytest.raises(ValueError,match='Shared Q4 lanes cannot'):
        validate_profile_changes(profile(),{'agent_dory_'+conflict:True})
    with pytest.raises(ValueError,match='Shared Q4 lanes cannot'):
        cached_llama.CachedLlamaClient(SimpleNamespace(),model_id=DORY,gpu=True,threads=8,
            runtime_engine='strata_dory',dory_loops=1,dory_q4_lanes=True,**{'dory_'+conflict:True})


@pytest.mark.parametrize('field,value', [('agent_dory_q4_lanes',1),('agent_dory_lane_count',1),
     ('agent_dory_lane_count',5),('agent_dory_lane_count',True),('agent_dory_lookahead',0),
     ('agent_dory_lookahead',129),('agent_dory_lookahead',True)])
def test_q4_invalid_preferences_do_not_write(tmp_path,monkeypatch,field,value):
    monkeypatch.setattr(config,'DATA',tmp_path)
    with pytest.raises(ValueError): config.save_settings(profile(**{field:value}))
    assert not (tmp_path/'settings.json').exists()


@pytest.mark.parametrize('lookahead', [16, 40, 128])
def test_q4_preferences_and_harness_roundtrip(tmp_path,monkeypatch,lookahead):
    monkeypatch.setattr(config,'DATA',tmp_path)
    monkeypatch.setattr(dory_runtime,'native_available',lambda:True)
    monkeypatch.setattr(cached_llama,'cached_models',lambda:{})
    monkeypatch.setattr('pandora.gpu_devices.gpu_inventory',lambda **kw:[])
    monkeypatch.setattr('pandora.harness_profiles._import_context_evidence',lambda _: {'native_context_length':262144})
    saved=profile(agent_context=128000,agent_dory_lane_count=4,agent_dory_lookahead=lookahead)
    config.save_settings(saved)
    loaded=config.load_settings()
    options=cached_llama.cached_runtime_options(loaded)
    assert options['dory_q4_lanes'] and options['dory_lane_count']==4 and options['dory_lookahead']==lookahead
    assert loaded['agent_context']==128000
    client=cached_llama.CachedLlamaClient(SimpleNamespace(),model_id=DORY,gpu=True,threads=8,
            runtime_engine='strata_dory',dory_loops=1,dory_q4_lanes=True,dory_lane_count=4,dory_lookahead=lookahead)
    assert client.options['dory_q4_lanes'] and client.options['dory_lane_count']==4
    recipe=runtime_tuning_manifest(saved,env={})
    assert recipe['effective']['weight_format']=='q4_0-derived'
    assert recipe['effective']['requested_context_tokens']==128000
    assert recipe['effective']['dory_draft_tokens']==0
    assert '--q4-lanes' in recipe['cli_recipe']['tokens']
    node=next(n for n in harness_profile(saved)['graph']['nodes'] if n['id']=='runtime')
    assert node['attributes']['agent_dory_lane_count']==4
    assert node['attributes']['agent_dory_lookahead']==lookahead
    assert node['attribute_schema']['agent_dory_lookahead']['maximum']==128
    assert validate_import_context(saved,{'agent_dory_lookahead':8})['valid']
    collectors={name:lambda _:{} for name in ('hardware','software','models','runtime','harness')}
    captured=benchmark_manifest.capture_benchmark_manifest({DORY:saved},saved,collectors=collectors)
    assert captured['profiles'][DORY]['agent_dory_q4_lanes'] is True
    assert captured['profiles'][DORY]['agent_dory_lane_count']==4


def test_q4_worker_identity_reloads_only_for_effective_configuration(tmp_path,monkeypatch):
    server=cached_llama.CachedLlamaServer();starts=[]
    monkeypatch.setattr(cached_llama,'sys',SimpleNamespace(platform='win32'))
    monkeypatch.setattr(cached_llama,'cached_models',lambda:{DORY:tmp_path/'model.gguf'})
    monkeypatch.setattr(cached_llama,'resolve_gpu',lambda *a,**k:{'uuid':'GPU-1'})
    monkeypatch.setattr(cached_llama,'capped_context',lambda n,path:(n,n))
    monkeypatch.setattr(server,'close',lambda **k:None)
    def start(identity,path):
        starts.append(identity);server.identity=identity
        server.process=SimpleNamespace(poll=lambda:None)
        server.endpoint,server.secret='http://127.0.0.1:1234','x'*32
    monkeypatch.setattr(server,'_start',start)
    monkeypatch.setattr(StrataToolClient,'models',lambda self:[DORY])
    for enabled,lanes,lookahead,count in [(False,2,4,1),(False,4,16,1),(True,2,4,2),
        (True,2,4,2),(True,3,4,3),(True,3,8,4),(False,2,4,5)]:
        monkeypatch.setattr(StrataToolClient,'_json',lambda self,path:health(98304,1,enabled,lanes,lookahead))
        with server.connect(DORY,{'context_size':98304},True,8,Event(),runtime_engine='strata_dory',
                dory_loops=1,dory_q4_lanes=enabled,dory_lane_count=lanes,dory_lookahead=lookahead,prompt_cache=True):
            pass
        assert len(starts)==count
        assert len(starts[-1])==(21 if enabled else 13)
        if enabled: assert starts[-1][18:]==(True,lanes,lookahead)


@pytest.mark.parametrize('lookup_draft', [False, True])
def test_q4_identity_launches_native_flags(tmp_path,monkeypatch,lookup_draft):
    path=tmp_path/'model.gguf';path.write_bytes(b'fixture')
    server,process=cached_llama.CachedLlamaServer(),Mock();process.poll.return_value=None
    launch=Mock(return_value=process)
    monkeypatch.setattr(dory_runtime,'runtime_files',lambda engine:Path('python.exe'))
    monkeypatch.setattr(cached_llama,'cached_projector',lambda name:None)
    monkeypatch.setattr(cached_llama,'worker_gpu_environment',lambda *a,env,**k:env)
    monkeypatch.setattr(cached_llama.subprocess,'Popen',launch)
    monkeypatch.setattr(cached_llama,'OwnedProcessJob',Mock())
    monkeypatch.setattr(cached_llama.threading,'Thread',Mock())
    identity=(DORY,128000,True,8,'GPU-1',12,2048,'strata_dory',False,'cpu',4,
              False,3 if lookup_draft else 0,False,0,False,0,lookup_draft,True,3,8)
    try:
        server._start(identity,path)
        cmd=launch.call_args.args[0]
        assert '--q4-lanes' in cmd and cmd[cmd.index('--lanes')+1]=='3'
        assert ('--lookup-draft' in cmd)==lookup_draft
        assert '--self-draft' not in cmd
        assert cmd[cmd.index('--lookahead')+1]=='8' and cmd[cmd.index('--ctx-size')+1]=='128000'
        meta=server._worker_diagnostic['metadata']
        assert meta['dory_q4_lanes'] and meta['weight_format']=='q4_0-derived'
        assert meta['dory_mode']==('shared_q4_lookup' if lookup_draft else 'shared_q4')
    finally: server.close()


def test_q4_portable_harness_package_keeps_controls_as_reviewed_preferences(tmp_path, monkeypatch):
    from pandora import harness_packages as packages
    from pandora.memory import MemoryStore
    monkeypatch.setattr(packages, '_templates', lambda: {})
    monkeypatch.setattr(dory_runtime, 'native_available', lambda: True)
    monkeypatch.setattr('pandora.gpu_devices.gpu_inventory', lambda **kw: [])
    monkeypatch.setattr('pandora.harness_profiles._import_context_evidence', lambda _: {
        'native_context_length': 131072, 'weights_loaded': False})
    source=MemoryStore(tmp_path/'source'/'memory.kuzu', owned_data_root=tmp_path/'source')
    target=MemoryStore(tmp_path/'target'/'memory.kuzu', owned_data_root=tmp_path/'target')
    saved=profile(agent_context=128000, agent_dory_lane_count=3, agent_dory_lookahead=40)
    destination=profile(agent_dory_q4_lanes=False)
    keys=('agent_dory_q4_lanes','agent_dory_lane_count','agent_dory_lookahead')
    try:
        inventory=packages.inventory(source,saved)
        selected=['setting:'+key for key in keys]
        assert set(selected)<=set(inventory['default_selection'])
        path=tmp_path/'q4.pandora-harness.json'
        packages.export_package(source,saved,selected,path,
            expected_snapshot=inventory['snapshot'],reviewed=True)
        preview=packages.preview_import(target,destination,path)
        assert preview['can_import'], preview['incompatible']
        result=packages.import_package(target,destination,path,
            expected_snapshot=preview['snapshot'],expected_package_sha256=preview['package_sha256'],reviewed=True)
        assert {key:result['policy_changes'][key] for key in keys}=={key:saved[key] for key in keys}
        assert not result['settings_applied']
        assert destination['agent_dory_q4_lanes'] is False
    finally:
        source.close(); target.close()
