"""Install speaker dependencies only into their dedicated CPU environments."""
from __future__ import annotations
import argparse,json,os,shutil,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from pandora.storage_budget import StorageBudget

def size(path):
    return sum(p.stat().st_size for p in path.rglob('*') if p.is_file() and not p.is_symlink()) if path.exists() else 0

def main():
    parser=argparse.ArgumentParser();parser.add_argument('backend',choices=('sherpa','diart','whisperx'));args=parser.parse_args()
    uv=shutil.which('uv')
    base=Path(os.environ['LOCALAPPDATA'])/'Programs/Python/Python311/python.exe'
    if not uv or not base.is_file():raise RuntimeError('The isolated setup requires installed uv and Python3.11.')
    environment=(ROOT/f'.venv-diarization-{args.backend}').resolve()
    if not environment.is_relative_to(ROOT.resolve()):raise ValueError('Runtime path escaped project.')
    budget=StorageBudget(ROOT);budget.scan_now();token=budget.reserve(5_000_000_000);before=size(environment)
    env=os.environ.copy();env.update(UV_CONCURRENT_INSTALLS='1',UV_CONCURRENT_DOWNLOADS='2',PYTHONDONTWRITEBYTECODE='1')
    def run(arguments):subprocess.run([uv,*arguments],cwd=ROOT,env=env,check=True)
    try:
        python=environment/'Scripts/python.exe'
        if not python.exists():run(['venv','--python',str(base),str(environment)])
        if args.backend=='sherpa':
            run(['pip','install','--python',str(python),'numpy==1.26.4','soundfile==0.13.1','sherpa-onnx==1.13.8'])
        elif args.backend=='diart':
            run(['pip','install','--python',str(python),'--index-url','https://download.pytorch.org/whl/cpu',
                 'torch==2.5.1+cpu','torchaudio==2.5.1+cpu','torchvision==0.20.1+cpu'])
            run(['pip','install','--python',str(python),'numpy==1.26.4','onnxruntime==1.20.1','soundfile==0.13.1','matplotlib==3.8.4',
                 'pyannote.audio==3.3.2','pyannote.core==5.0.0','pyannote.database==5.1.3','pyannote.metrics==3.2.1',
                 'diart @ git+https://github.com/juanmc2005/diart.git@b140da50488471eb2adda0123116bebf54baa530'])
        else:
            # Community-1 requires pyannote4. Keep it separate from diart's
            # older API. This installs code only, never gated model weights.
            run(['pip','install','--python',str(python),'--index-url','https://download.pytorch.org/whl/cpu',
                 'torch==2.8.0+cpu','torchaudio==2.8.0+cpu'])
            run(['pip','install','--python',str(python),'pyannote.audio==4.0.3'])
        packages=subprocess.check_output([uv,'pip','freeze','--python',str(python)],cwd=ROOT,env=env,text=True)
        (environment/'runtime-packages.txt').write_text(packages,encoding='utf-8')
        (environment/'pandora-runtime.json').write_text(json.dumps({'backend':args.backend,'python':str(python),'models_downloaded':False,'cpu_only':True},indent=2))
    finally:
        budget.commit(token,max(0,size(environment)-before));budget.scan_now()
        print(json.dumps({'backend':args.backend,'storage':budget.snapshot()}),flush=True)

if __name__=='__main__':main()
