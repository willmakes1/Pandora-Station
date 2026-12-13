"""Build Pandora's small bridge to the already cached native llama.cpp runtime.

Run explicitly during setup. Normal inference never invokes this script/network.
Headers are pinned to the exact installed runtime revision and downloaded once.
Sibling runtime files are only read; copied files live in Pandora's user_data.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import urllib.request


ROOT = Path(__file__).resolve().parents[1]
REVISION = "be4a6a63e"
import sys
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from pandora.optional_integrations import external_cache_path
from pandora.config import SHARED_DATA
DEST = SHARED_DATA / 'runtime' / 'agent-native'
SOURCE = external_cache_path("tools/llama.cpp", SHARED_DATA / "runtime/llama.cpp")
HEADERS = {"llama.h": "include/llama.h", **{
    name: f"ggml/include/{name}" for name in
    ("ggml.h", "ggml-cpu.h", "ggml-backend.h", "ggml-opt.h", "ggml-alloc.h", "gguf.h")}}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    DEST.mkdir(parents=True, exist_ok=True)
    provenance_path = DEST / "build-provenance.json"
    previous = json.loads(provenance_path.read_text(encoding="utf-8")) if provenance_path.exists() else {}
    dll_records = previous.get("dlls", {})
    if dll_records and previous.get("llama_cpp_revision") == REVISION:
        # A complete recorded runtime is self-contained; a sibling update or
        # removal does not replace any cached DLL or require a network request.
        for relative, item in dll_records.items():
            target = (DEST / relative).resolve()
            if not target.is_relative_to(DEST.resolve()) or not target.is_file() or sha256(target) != item["sha256"]:
                raise RuntimeError(f"Cached native runtime changed: {relative}. Preserve and inspect it before rebuilding.")
        runtime_version = previous.get("runtime_version", REVISION)
    else:
        executable = SOURCE / "llama-server.exe"
        if not executable.is_file():
            raise RuntimeError(f"Need cached llama.cpp {REVISION}; the matching sibling runtime is missing at {SOURCE}.")
        probe = subprocess.run([str(executable), "--version"], capture_output=True, text=True,
                               encoding="utf-8", errors="replace", timeout=20, cwd=SOURCE)
        runtime_version = (probe.stdout + probe.stderr).strip()
        if probe.returncode or REVISION not in runtime_version:
            raise RuntimeError(f"Native ABI mismatch: this bridge requires llama.cpp {REVISION}. "
                               f"The sibling runtime reported {runtime_version!r}. No DLLs were copied.")
        # Validate existing copies rather than silently overwriting a different
        # runtime. Only missing files are copied from the version-checked source.
        sources = [p for p in SOURCE.glob("*.dll") if not p.name.startswith("llama-")
                   and p.name not in {"mtmd.dll", "llama-common.dll"}]
        pairs = [(source, DEST / source.name) for source in sources]
        pairs += [(source, DEST / "cpu-backends" / source.name)
                  for source in SOURCE.glob("ggml-cpu-*.dll")]
        if not {"llama.dll", "ggml.dll", "ggml-base.dll"}.issubset({p.name for p in sources}):
            raise RuntimeError("The version-checked native runtime is missing required DLLs.")
        for source, target in pairs:
            digest = sha256(source)
            if target.exists() and sha256(target) != digest:
                raise RuntimeError(f"Cached DLL differs from the matching native runtime: {target}. No replacement was made.")
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                shutil.copy2(source, target)
            dll_records[str(target.relative_to(DEST))] = {"sha256": digest, "size_bytes": target.stat().st_size}
    include = DEST / "include"
    include.mkdir(exist_ok=True)
    records = {}
    for name, source in {**HEADERS, "LICENSE.llama.cpp": "LICENSE"}.items():
        target = include / name
        url = f"https://raw.githubusercontent.com/ggml-org/llama.cpp/{REVISION}/{source}"
        if not target.exists():
            with urllib.request.urlopen(url, timeout=60) as response:
                data = response.read(2_000_000)
            target.write_bytes(data)
        digest = sha256(target)
        expected = previous.get("headers", {}).get(name, {}).get("sha256")
        if expected and digest != expected:
            raise RuntimeError(f"Cached native header changed: {name}. No replacement was made.")
        records[name] = {"source": url, "sha256": digest}
    vcvars = Path(r"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat")
    if not vcvars.is_file():
        raise RuntimeError("The installed Visual Studio x64 build tools were not found.")
    script = DEST / "build.cmd"
    script.write_text(
        '@echo off\nset "PATH=%SystemRoot%\\System32;%PATH%"\ncall "' + str(vcvars) + '" >nul\n'
        'cl /nologo /std:c++17 /O2 /EHsc /LD /MT /I "' + str(include) + '" "'
        + str(ROOT / "native" / "agent_bridge.cpp") + '" /Fe:"'
        + str(DEST / "pandora-agent.dll") + '" /Fo:"' + str(DEST / "agent_bridge.obj") + '"\n',
        encoding="utf-8",
    )
    subprocess.run(["cmd.exe", "/d", "/c", str(script)], check=True, cwd=DEST)
    provenance_path.write_text(json.dumps({
        "llama_cpp_revision": REVISION,
        "cached_runtime_source": previous.get("cached_runtime_source", str(SOURCE)),
        "runtime_version": runtime_version, "dlls": dll_records, "headers": records,
        "bridge_sha256": sha256(DEST / "pandora-agent.dll"),
    }, indent=2), encoding="utf-8")
    print(DEST / "pandora-agent.dll")


if __name__ == "__main__":
    main()
