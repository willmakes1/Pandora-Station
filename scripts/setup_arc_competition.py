"""Install only the fixed online Competition worker beside offline practice.

No downloads, API keys or network calls occur during installation. The separate
Bubblewrap worker shares network solely to call the fixed official API; Harley's
workspace and the offline game runtime remain isolated and unchanged.
"""
from __future__ import annotations
import json
from pathlib import Path
import subprocess
import sys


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
command=['/usr/bin/bwrap','--unshare-all','--share-net','--die-with-parent','--new-session','--cap-drop','ALL',
 '--uid','65534','--gid','65534','--ro-bind','/usr','/usr','--symlink','usr/lib','/lib',
 '--symlink','usr/lib64','/lib64','--proc','/proc','--dev','/dev','--size','134217728','--tmpfs','/tmp',
 '--ro-bind','/etc/ssl/certs','/etc/ssl/certs','--ro-bind','/etc/resolv.conf','/etc/resolv.conf',
 '--ro-bind','/etc/hosts','/etc/hosts','--ro-bind','/etc/nsswitch.conf','/etc/nsswitch.conf',
 '--ro-bind','/opt/pandora-arc/venv','/opt/pandora-arc/venv',
 '--ro-bind','/opt/pandora-arc/worker_competition.py','/opt/pandora-arc/worker_competition.py',
 '--ro-bind','/opt/pandora-arc/competition_codec.py','/opt/pandora-arc/competition_codec.py',
 '--remount-ro','/proc','--remount-ro','/dev','--remount-ro','/','--clearenv',
 '--setenv','HOME','/tmp','--setenv','PATH','/usr/bin','--setenv','MPLBACKEND','Agg',
 '--setenv','MPLCONFIGDIR','/tmp/mpl','--setenv','OPENBLAS_NUM_THREADS','1',
 '--setenv','OMP_NUM_THREADS','1','--setenv','PYTHONDONTWRITEBYTECODE','1',
 '--chdir','/tmp','--','/opt/pandora-arc/venv/bin/python','-I','-B','/opt/pandora-arc/worker_competition.py']
os.execv(command[0],command)
'''


def install():
    project = Path(__file__).resolve().parents[1]
    payload = {
        'launch_competition.py': LAUNCH,
        'worker_competition.py': (project / 'pandora/arc_competition_worker.py').read_text('utf8'),
        'competition_codec.py': (project / 'pandora/arc_environment_worker.py').read_text('utf8'),
    }
    bootstrap = '''import ast,hashlib,json,os,pathlib,sys
root=pathlib.Path('/opt/pandora-arc')
if not (root/'venv/bin/python').is_file(): raise RuntimeError('Install the cached ARC SDK first.')
payload=json.load(sys.stdin)
if set(payload)!={'launch_competition.py','worker_competition.py','competition_codec.py'}:
    raise ValueError('Unexpected installation files.')
legacy=('worker.py','worker_scored.py','launch.py','launch_scored.py','manifest.json')
before={n:hashlib.sha256((root/n).read_bytes()).hexdigest() for n in legacy if (root/n).is_file()}
for name,body in payload.items(): ast.parse(body,filename=name)
installed={}
for name,body in payload.items():
    path=root/name;tmp=path.with_suffix('.tmp')
    tmp.write_text(body,encoding='utf8');os.chmod(tmp,0o644);tmp.replace(path)
    installed[name]=hashlib.sha256(path.read_bytes()).hexdigest()
if before!={n:hashlib.sha256((root/n).read_bytes()).hexdigest() for n in before}:
    raise RuntimeError('Offline runtime changed unexpectedly.')
print(json.dumps({'installed':installed,'offline_runtime_unchanged':True,'network_used':False}))
'''
    result = subprocess.check_output(operator_command('/usr/bin/python3', '-c', bootstrap),
        input=json.dumps(payload), text=True, encoding='utf8')
    report = json.loads(result)
    folder = host_data_root() / 'arc_environment'
    folder.mkdir(parents=True, exist_ok=True)
    (folder / 'competition_runtime.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf8')
    print(json.dumps(report))


if __name__ == '__main__':
    install()
