"""Install/cache the official ARC runtime separately from Harley and its models.

Run with Pandora's Python after local workspace setup. Reuses verified caches.
The acquisition stage has network access; the installed runtime never does.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import urllib.request

ROOT = Path('/opt/pandora-arc')
PACKAGES = ('arc-agi==0.9.10','arcengine==0.9.3')
GAMES = ('ls20','ft09','vc33')
BASE = 'https://three.arcprize.org'


def operator_command(*command):
    project = Path(__file__).resolve().parents[1]
    if str(project) not in sys.path:
        sys.path.insert(0, str(project))
    from pandora.workspace_backend import configured_local_operator_argv
    return configured_local_operator_argv(list(command))

def host_data_root():
    project = Path(__file__).resolve().parents[1]
    if str(project) not in sys.path:
        sys.path.insert(0, str(project))
    from pandora.agent_profiles import startup_paths
    return startup_paths(project)[0]


LAUNCH = '''import os,resource
resource.setrlimit(resource.RLIMIT_AS,(2*1024**3,2*1024**3))
resource.setrlimit(resource.RLIMIT_NOFILE,(128,128))
command=['/usr/bin/bwrap','--unshare-all','--die-with-parent','--new-session','--cap-drop','ALL',
 '--uid','65534','--gid','65534','--ro-bind','/usr','/usr','--symlink','usr/lib','/lib',
 '--symlink','usr/lib64','/lib64','--proc','/proc','--dev','/dev','--size','134217728','--tmpfs','/tmp',
 '--ro-bind','/opt/pandora-arc/venv','/opt/pandora-arc/venv',
 '--ro-bind','/opt/pandora-arc/games','/opt/pandora-arc/games',
 '--ro-bind','/opt/pandora-arc/manifest.json','/opt/pandora-arc/manifest.json',
 '--ro-bind','/opt/pandora-arc/worker.py','/opt/pandora-arc/worker.py',
 '--remount-ro','/proc','--remount-ro','/dev','--remount-ro','/','--clearenv',
 '--setenv','HOME','/tmp','--setenv','PATH','/usr/bin','--setenv','MPLBACKEND','Agg',
 '--setenv','MPLCONFIGDIR','/tmp/mpl','--setenv','OPENBLAS_NUM_THREADS','1',
 '--setenv','OMP_NUM_THREADS','1','--setenv','PYTHONDONTWRITEBYTECODE','1',
 '--chdir','/tmp','--','/opt/pandora-arc/venv/bin/python','-I','-B','/opt/pandora-arc/worker.py']
os.execv(command[0],command)
'''

# A separate launcher preserves every worker/cohort of an already running
# unscored trial. Only a newly imported host bridge chooses this entry point.
SCORED_LAUNCH = LAUNCH.replace(
    "'--ro-bind','/opt/pandora-arc/worker.py','/opt/pandora-arc/worker.py'",
    "'--ro-bind','/opt/pandora-arc/worker_scored.py','/opt/pandora-arc/worker.py'")


def install_scoring_worker():
    """Offline side-by-side code update; leave active workers/cache untouched."""
    project = Path(__file__).resolve().parents[1]
    payload = {'worker_scored.py': (project/'pandora/arc_environment_worker.py').read_text('utf8'),
               'launch_scored.py': SCORED_LAUNCH}
    bootstrap = '''import ast,hashlib,json,os,pathlib,sys
root=pathlib.Path('/opt/pandora-arc')
if not (root/'manifest.json').is_file() or not (root/'venv/bin/python').is_file():
    raise RuntimeError('Install the cached ARC runtime first.')
payload=json.load(sys.stdin)
if set(payload)!={'worker_scored.py','launch_scored.py'}: raise ValueError('Unexpected files.')
before={n:hashlib.sha256((root/n).read_bytes()).hexdigest() for n in ('worker.py','launch.py','manifest.json')}
installed={}
for name,body in payload.items():
    ast.parse(body,filename=name)
    path=root/name; temp=path.with_suffix('.tmp')
    temp.write_text(body,encoding='utf8');os.chmod(temp,0o644);temp.replace(path)
    installed[name]=hashlib.sha256(path.read_bytes()).hexdigest()
after={n:hashlib.sha256((root/n).read_bytes()).hexdigest() for n in before}
if before!=after: raise RuntimeError('Legacy runtime changed unexpectedly.')
print(json.dumps({'installed':installed,'legacy_runtime_unchanged':True,'network_used':False}))
'''
    raw = subprocess.check_output(operator_command('/usr/bin/python3','-c',bootstrap),
                                  input=json.dumps(payload),text=True,encoding='utf8')
    report = json.loads(raw)
    out = host_data_root()/'arc_environment';out.mkdir(parents=True,exist_ok=True)
    (out/'scored_runtime.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
    print(json.dumps(report))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fetch(url,headers=None):
    request=urllib.request.Request(url,headers={'User-Agent':'Pandora-local-ARC-setup/1',**(headers or {})})
    with urllib.request.urlopen(request,timeout=60) as response:
        return response.read()


def guest():
    if os.getuid()!=0:
        raise RuntimeError('Run the fixed installer as the local VM operator.')
    ROOT.mkdir(parents=True,exist_ok=True)
    wheels=ROOT/'wheels';wheels.mkdir(exist_ok=True)
    python=ROOT/'venv/bin/python'
    if not python.exists():
        subprocess.run(['/usr/bin/python3','-m','venv',str(ROOT/'venv')],check=True)
    installed=json.loads(subprocess.check_output([str(python),'-m','pip','list','--format=json'],text=True))
    versions={item['name'].lower():item['version'] for item in installed}
    if any(versions.get(spec.split('==')[0])!=spec.split('==')[1] for spec in PACKAGES):
        # pip uses existing wheel-cache files on retry. No dependency upgrades to
        # the application/system environment, and no model libraries are needed.
        subprocess.run([str(python),'-m','pip','download','--only-binary=:all:','--dest',str(wheels),*PACKAGES],check=True)
        subprocess.run([str(python),'-m','pip','install','--no-index','--find-links',str(wheels),*PACKAGES],check=True)
    old=json.loads((ROOT/'manifest.json').read_text()) if (ROOT/'manifest.json').exists() else {}
    game_rows=[];api_key=None
    for game in GAMES:
        previous=next((row for row in old.get('games',[]) if row.get('base_id')==game),None)
        if previous and all((ROOT/item['path']).is_file() and digest(ROOT/item['path'])==item['sha256'] for item in previous['files']):
            game_rows.append(previous);continue
        if api_key is None:
            api_key=json.loads(fetch(BASE+'/api/games/anonkey'))['api_key']
        headers={'X-Api-Key':api_key,'Accept':'application/json'}
        metadata=json.loads(fetch(BASE+'/api/games/'+game,headers))
        full_id=metadata.get('game_id','')
        version=metadata.get('version') or (full_id.split('-',1)[1] if '-' in full_id else None)
        if not version or not re.fullmatch(r'[A-Za-z0-9_-]{1,80}',str(version)):
            raise RuntimeError('Official API did not return a usable game version.')
        full_id=game+'-'+str(version)
        class_name=metadata.get('class_name') or game[0].upper()+game[1:]
        if re.fullmatch(r'[A-Za-z][A-Za-z0-9_]{0,79}',class_name) is None:
            raise RuntimeError('Invalid official game class name.')
        folder=ROOT/'games'/game/str(version);folder.mkdir(parents=True,exist_ok=True)
        source=folder/(class_name.lower()+'.py')
        # Cache bytes without printing/reading game mechanics or solution logic.
        source.write_bytes(fetch(BASE+'/api/games/'+full_id+'/source',headers))
        metadata.update(game_id=full_id,class_name=class_name)
        metadata_file=folder/'metadata.json';metadata_file.write_text(json.dumps(metadata,indent=2),'utf8')
        game_rows.append({'base_id':game,'game_id':full_id,'source_sha256':digest(source),
            'source_url':BASE+'/api/games/'+full_id+'/source',
            'license':metadata.get('license') or 'Not declared by official download metadata; toolkit/engine MIT does not assert game-license terms.',
            'files':[{'path':str(path.relative_to(ROOT)),'bytes':path.stat().st_size,'sha256':digest(path)} for path in (source,metadata_file)]})
    (ROOT/'launch.py').write_text(LAUNCH,'utf8')
    (ROOT/'launch_scored.py').write_text(SCORED_LAUNCH,'utf8')
    packages=json.loads(subprocess.check_output([str(python),'-m','pip','list','--format=json'],text=True))
    manifest={'format':1,'packages':{item['name']:item['version'] for item in packages},
        'games':game_rows,'worker_sha256':digest(ROOT/'worker.py'),'launcher_sha256':digest(ROOT/'launch.py'),
        'wheel_files':[{'name':p.name,'bytes':p.stat().st_size,'sha256':digest(p)} for p in sorted(wheels.glob('*.whl'))],
        'licenses':{'arc-agi':'MIT','arcengine':'MIT'},'acquisition_source':BASE,
        'runtime':'OFFLINE; Bubblewrap no network; private read-only cache; uid65534'}
    (ROOT/'manifest.json').write_text(json.dumps(manifest,indent=2),'utf8')
    # The worker's nobody UID may read runtime/cache but cannot change either.
    for parent,dirs,files in os.walk(ROOT):
        os.chmod(parent,0o755)
        for name in files:
            path=Path(parent)/name
            if not path.is_symlink():
                os.chmod(path,0o755 if os.access(path,os.X_OK) else 0o644)
    print('ARC_INSTALL='+json.dumps({'games':[r['game_id'] for r in game_rows],
        'wheel_bytes':sum(x['bytes'] for x in manifest['wheel_files']),
        'cached_game_bytes':sum(x['bytes'] for r in game_rows for x in r['files']),
        'root':str(ROOT)}))


def main():
    if '--scoring-only' in sys.argv:
        install_scoring_worker();return
    if '--guest' in sys.argv:
        guest();return
    project=Path(__file__).resolve().parents[1]
    payload={'setup':Path(__file__).read_text('utf8'),
             'worker':(project/'pandora/arc_environment_worker.py').read_text('utf8')}
    bootstrap='''import json,pathlib,subprocess,sys
root=pathlib.Path('/opt/pandora-arc');root.mkdir(parents=True,exist_ok=True)
payload=json.load(sys.stdin)
(root/'setup.py').write_text(payload['setup'],encoding='utf8')
(root/'worker.py').write_text(payload['worker'],encoding='utf8')
(root/'worker_scored.py').write_text(payload['worker'],encoding='utf8')
subprocess.run(['/usr/bin/python3',str(root/'setup.py'),'--guest'],check=True)
'''
    subprocess.run(operator_command('/usr/bin/python3','-c',bootstrap),
                   input=json.dumps(payload),text=True,encoding='utf8',check=True)
    # User-visible local manifest copy, without private game metadata/content.
    raw=subprocess.check_output(operator_command('/usr/bin/cat','/opt/pandora-arc/manifest.json'))
    out=host_data_root()/'arc_environment';out.mkdir(parents=True,exist_ok=True)
    (out/'manifest.json').write_bytes(raw)


if __name__=='__main__':
    main()
