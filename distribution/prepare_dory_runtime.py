"""Stage receipt-verified Dory Windows software, never models or owner data.

Reads only enumerated runtime files, source hashes and license texts. Does not
compile, load a DLL, start a service or access the network.
"""
from __future__ import annotations
import argparse
import ast
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil

ROOT = Path(__file__).resolve().parents[1]
COMPONENT_IDS = {'dory_llama', 'dory_native', 'dory_strata'}
CRT_FILES = ('MSVCP140.dll', 'VCRUNTIME140.dll', 'VCRUNTIME140_1.dll')
NATIVE_RELEASE_ARCHITECTURES = {75, 80, 86, 89, 120}


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def member(root, name):
    relative = PurePosixPath(name)
    if not name or relative.is_absolute() or '..' in relative.parts or ':' in name or '\\' in name:
        raise ValueError('Invalid Dory software member')
    path = root.joinpath(*relative.parts)
    if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(root.resolve()):
        raise ValueError('Dory software member is missing or linked outside its root')
    return path


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n', encoding='utf8')


def _copy(source, target, expected=None):
    sha = digest(source)
    if expected is not None and sha != expected:
        raise ValueError('Dory software receipt mismatch: ' + source.name)
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists() or digest(target) != sha:
        shutil.copyfile(source, target)
    return {'size': target.stat().st_size, 'sha256': sha}


def _pins(source_root):
    tree = ast.parse((source_root / 'scripts/build_dory_llama.py').read_text('utf8'))
    names = {'COMMIT', 'REPO', 'PATCH_SHA256', 'PATCHED_TREE', 'GPU_FILES', 'SERVER_FILES'}
    return {node.targets[0].id: ast.literal_eval(node.value) for node in tree.body
            if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id in names}


def validate_native_receipt(receipt, source_root=ROOT):
    """Reject incomplete source inventories and nonportable release builds."""
    source = Path(source_root) / 'tools/dory_strata'
    expected = {p.relative_to(source).as_posix() for p in (source / 'native').iterdir()
                if p.suffix in ('.cu', '.h', '.hpp', '.cuh')}
    expected.update(('vendor/nc_sampling.hpp', 'dory_sampling.hpp'))
    sources = receipt.get('sources')
    if not isinstance(sources, dict) or set(sources) != expected:
        raise ValueError('Dory CUDA source inventory is incomplete or differs from the build recipe')
    architectures = receipt.get('gpu_architectures')
    if (not isinstance(architectures, list) or any(type(n) is not int for n in architectures)
            or not NATIVE_RELEASE_ARCHITECTURES.issubset(architectures)
            or type(receipt.get('ptx_architecture')) is not int or receipt['ptx_architecture'] != 80):
        raise ValueError('Dory CUDA release requires native sm_75/80/86/89/120 and compute_80 PTX')
    compiler = receipt.get('cuda_compiler')
    if not isinstance(compiler, str) or not compiler.startswith('release 12.9,'):
        raise ValueError('Dory CUDA release requires CUDA 12.9 toolkit provenance')
    for name, expected_hash in sources.items():
        if digest(member(source, name)) != expected_hash:
            raise ValueError('Dory native source differs from its built DLL: ' + name)


def prepare_components(cache, payload_root, runtime_manifest, *, source_root=ROOT, strata_runtime=None, openmp_runtime=None):
    """Return installable components after validating all source bytes first."""
    cache, payload_root, source_root = Path(cache), Path(payload_root), Path(source_root)
    pins = _pins(source_root)
    revision = pins['COMMIT'][:7]
    definitions = [('dory_llama', revision, pins['GPU_FILES'] + pins['SERVER_FILES']),
                   ('dory_native', 'native', ('dory_cuda.dll',)),
                   ('dory_strata', 'strata', ('dory_strata.dll',))]
    receipts = {}
    for identifier, folder, required in definitions:
        receipt = json.loads(member(cache / folder, 'manifest.json').read_text('utf-8-sig'))
        allowed = set(required) | (set(CRT_FILES) | {'vcomp140.dll'} if identifier == 'dory_llama' else set())
        if not set(required).issubset(receipt.get('files', {})) or set(receipt['files']) - allowed:
            raise ValueError('Unexpected or missing files in ' + identifier + ' receipt')
        for name in required:
            if digest(member(cache / folder, name)) != receipt['files'][name]:
                raise ValueError('Dory software receipt mismatch: ' + name)
        receipts[identifier] = receipt
    base = receipts['dory_llama']
    if (base.get('commit'), base.get('tree'), base.get('patch_sha256')) != (
            pins['COMMIT'], pins['PATCHED_TREE'], pins['PATCH_SHA256']):
        raise ValueError('Dory llama build provenance differs from the pinned source recipe')
    if hashlib.sha256(member(source_root / 'tools/dory_strata', 'dory_loops.patch').read_bytes().replace(b'\r\n', b'\n')).hexdigest() != pins['PATCH_SHA256']:
        raise ValueError('Dory loop patch changed')
    native = receipts['dory_native']
    validate_native_receipt(native, source_root)
    manifest = json.loads(Path(runtime_manifest).read_text('utf8'))
    strata = next(row for row in manifest['components'] if row['id'] == 'strata')
    crt_root = Path(strata_runtime) if strata_runtime is not None else cache.parent / 'alternative/strata/v0.2.26'
    crt = {}
    for name in CRT_FILES:
        expected = strata['files'][name]
        path = member(crt_root, name)
        if path.stat().st_size != expected['size'] or digest(path) != expected['sha256']:
            raise ValueError('Pinned Microsoft runtime differs: ' + name)
        crt[name] = path
    openmp_pin = json.loads(member(source_root, 'assets/runtime/dory-msvc-openmp.json').read_text('utf8'))
    openmp_path = Path(openmp_runtime) if openmp_runtime is not None else cache / revision / 'vcomp140.dll'
    openmp_path = member(openmp_path.parent, openmp_path.name)
    if (openmp_pin['name'] != 'vcomp140.dll' or openmp_path.stat().st_size != openmp_pin['size']
            or digest(openmp_path) != openmp_pin['sha256']):
        raise ValueError('Pinned Microsoft OpenMP runtime differs')
    # Every license is explicit; never sweep a developer cache or build log.
    licenses = {
        'llama.cpp-LICENSE.txt': member(cache / revision, 'llama.cpp-LICENSE.txt'),
        'libcublas-LICENSE.txt': member(cache / revision, 'libcublas-LICENSE.txt'),
        'cuda_cudart-LICENSE.txt': member(cache / revision, 'cuda_cudart-LICENSE.txt'),
        'Microsoft-runtime-LICENSE.txt': member(crt_root, 'licenses/microsoft-vc-runtime.txt'),
        'Pandora-0BSD.txt': member(source_root, 'LICENSE'),
        'Strata-MIT.txt': member(source_root / 'tools/dory_strata/vendor', 'LICENSE'),
        'Strata-NOTICE.md': member(source_root / 'tools/dory_strata/vendor', 'NOTICE.md')}
    components = []
    for identifier, folder, required in definitions:
        destination, files = payload_root / identifier, {}
        source_receipt = receipts[identifier]
        for name in required:
            files[name] = _copy(member(cache / folder, name), destination / name, source_receipt['files'][name])
        receipt = {'files': {name: files[name]['sha256'] for name in required}}
        if identifier == 'dory_llama':
            receipt.update(commit=pins['COMMIT'], tree=pins['PATCHED_TREE'], patch_sha256=pins['PATCH_SHA256'],
                           source=pins['REPO'], gpu_architectures=base.get('gpu_architectures', []))
            for name, path in crt.items():
                files[name] = _copy(path, destination / name, strata['files'][name]['sha256'])
                receipt['files'][name] = files[name]['sha256']
            files['vcomp140.dll'] = _copy(openmp_path, destination / 'vcomp140.dll', openmp_pin['sha256'])
            receipt['files']['vcomp140.dll'] = files['vcomp140.dll']['sha256']
            for name, path in licenses.items():
                files['licenses/' + name] = _copy(path, destination / 'licenses' / name)
        elif identifier == 'dory_native':
            receipt.update({key: native[key] for key in ('cuda_compiler', 'gpu_architectures', 'ptx_architecture', 'sources')})
        write_json(destination / 'manifest.json', receipt)
        path = destination / 'manifest.json'
        files['manifest.json'] = {'size': path.stat().st_size, 'sha256': digest(path)}
        components.append({'id': identifier, 'target': 'user_data/runtime/dory2/' + folder,
            'platform': 'windows-x86_64', 'source_url': pins['REPO'],
            'license': '0BSD/MIT; bundled NVIDIA CUDA and Microsoft redistributable notices', 'files': files})
    return components


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, default=ROOT / 'user_data/runtime/dory2')
    parser.add_argument('--payload-root', type=Path, default=ROOT / 'distribution/payloads/runtimes')
    parser.add_argument('--manifest', type=Path, default=ROOT / 'distribution/runtime_manifest.json')
    parser.add_argument('--strata-runtime', type=Path,
                        help='Existing pinned Strata directory supplying Microsoft redistributable DLLs.')
    parser.add_argument('--openmp-runtime', type=Path,
                        help='Pinned Microsoft x64 vcomp140.dll; defaults to the isolated Dory runtime folder.')
    args = parser.parse_args()
    components = prepare_components(args.cache, args.payload_root, args.manifest,
                                    strata_runtime=args.strata_runtime, openmp_runtime=args.openmp_runtime)
    manifest = json.loads(args.manifest.read_text('utf8'))
    manifest['components'] = [row for row in manifest['components'] if row['id'] not in COMPONENT_IDS] + components
    manifest['total_payload_bytes'] = sum(file['size'] for row in manifest['components'] for file in row['files'].values())
    write_json(args.manifest, manifest)
    print(json.dumps({'components': [row['id'] for row in components],
        'bytes': sum(file['size'] for row in components for file in row['files'].values()), 'models_included': False}))


if __name__ == '__main__':
    main()
