"""Build the isolated reader from the pinned, local Strata Git object store."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
import shutil
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = ROOT / 'tmp' / 'build_strata_gtx_vision'
SRC = BASE / "src"
BUILD = BASE / "build"
PIN = "119f81f2eff98c9a4516fe563c90cb51ff9fd9f3"
GIT = ROOT / "user_data/runtime/alternative/strata/source-v0.2.26"
CUDA = ROOT / "user_data/runtime/dory2/cuda129"
SOURCES = "gguf_lite vit_geometry image_prep image_resize vit_ref own_reader vit_cpu cpu_ops cpu_kernels_scalar cpu_kernels_sse41 cpu_kernels_avx cpu_kernels_avx2 cpu_kernels_avx512 cpu_kernels_neon own_main".split()
HEADERS = "cpu_caps cpu_kernels_impl cpu_kernels cpu_team cpu_tier gguf_lite image_prep own_reader vit_cpu vit_f16 vit_geometry vit_gpu vit_ref".split()
COMMON = ["-DNDEBUG", "-DNOMINMAX", "-DSTRATA_VIT_GPU", "-DSTRATA_VIT_CUDA", "-D_CRT_SECURE_NO_WARNINGS"]

def setup():
    for d in (SRC, BUILD, BASE / "temp"):
        d.mkdir(exist_ok=True)
    env = dict(os.environ, GIT_NO_LAZY_FETCH="1", TEMP=str(BASE / "temp"), TMP=str(BASE / "temp"),
               VSCMD_SKIP_SENDTELEMETRY="1")
    cmd = Path(env["SYSTEMROOT"]) / "System32/cmd.exe"
    env["PATH"] = os.pathsep.join((str(cmd.parent),env["SYSTEMROOT"], env["PATH"]))
    vcvars = next((Path(env["PROGRAMFILES"])/"Microsoft Visual Studio/2022").glob("*/VC/Auxiliary/Build/vcvars64.bat"))
    raw = subprocess.check_output(f'"{cmd}" /d /c call "{vcvars}" >nul && set', cwd=BASE, env=env, encoding="oem")
    env = {k.upper(): v for k, v in (line.split("=",1) for line in raw.splitlines() if "=" in line and not line.startswith("="))}
    env.update(CUDA_PATH=str(CUDA), CUDA_PATH_V12_9=str(CUDA), PATH=str(CUDA / "bin") + os.pathsep + env["PATH"])
    def read(rel):
        return subprocess.check_output(["git", "-C", str(GIT), "show", PIN+":"+rel], cwd=BASE, env=env)
    (BASE / "Strata-LICENSE.txt").write_bytes(read("LICENSE"))
    (BASE / "stb-LICENSE.txt").write_bytes(read("engine/third_party/stb/LICENSE"))
    def copy(name):
        origin = ("engine/third_party/stb/" if name == "stb_image.h" else "terminal/tools/vision/own/") + name
        raw = read(origin)
        dst = SRC / name
        if not dst.is_file() or dst.read_bytes() != raw:
            dst.write_bytes(raw)
    with ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(copy, [x+".cpp" for x in SOURCES]+[x+".h" for x in HEADERS]+["stb_image.h"]))
    gpu = SRC / "vit_gpu.cu"
    patch = HERE / "vit_gpu.patch"
    origin = read("terminal/tools/vision/own/vit_gpu.cu")
    if not patch.exists():
        raise SystemExit("Missing reader patch")
    env["GIT_CEILING_DIRECTORIES"] = str(BASE)
    gpu.write_bytes(origin)
    subprocess.run(["git","-c","core.autocrlf=false","apply","--no-index","--whitespace=nowarn",str(patch)], cwd=SRC, env=env, check=True)
    return env

def main():
    env = setup()
    def run(args):
        args[0]=shutil.which(args[0],path=env["PATH"]) or args[0]
        subprocess.run(args, cwd=BUILD, env=env, check=True)
    def cpu(name):
        src = SRC / (name+".cpp")
        obj = BUILD / (name+".obj")
        if obj.exists() and obj.stat().st_mtime_ns > max(f.stat().st_mtime_ns for f in [src, *SRC.glob("*.h"),Path(__file__)]):
            return
        arch = {"cpu_kernels_avx":"/arch:AVX","cpu_kernels_avx2":"/arch:AVX2","cpu_kernels_avx512":"/arch:AVX512"}.get(name)
        run(["cl.exe","/nologo","/utf-8","/std:c++17","/MT","/EHsc","/O2","/fp:precise",*COMMON,*([arch] if arch else []),
             "/c",str(src),"/Fo"+str(obj)])
    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(cpu, SOURCES))
    if "--cpu" in sys.argv:
        return
    # NVCC's MSVC probe cannot quote a TEMP path with spaces.
    env.update(TEMP=r"..\temp", TMP=r"..\temp")
    run([str(CUDA/"bin/nvcc.exe"), "-std=c++17","-O3","--cudart=static","-Xcompiler=/MT,/utf-8,/EHsc",
         "-gencode=arch=compute_75,code=sm_75","-gencode=arch=compute_86,code=sm_86",
         "-gencode=arch=compute_75,code=compute_75",*COMMON,"-c",str(SRC/"vit_gpu.cu"),"-o","vit_gpu.obj"])
    exe=BASE/"strata-vision-gtx.exe"
    run(["link.exe","/nologo","/INCREMENTAL:NO","/OUT:"+str(exe),*[n+".obj" for n in SOURCES],"vit_gpu.obj",
         "/LIBPATH:"+str(CUDA/"lib/x64"),"cublas.lib","cudart_static.lib","advapi32.lib","user32.lib","shell32.lib"])
    print(exe, hashlib.sha256(exe.read_bytes()).hexdigest(),flush=True)

if __name__ == "__main__":
    main()
