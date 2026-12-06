"""Fixed offline slicing entrypoint, executed only inside the workspace sandbox."""
from __future__ import annotations
import json
import html
import os
from pathlib import Path, PurePosixPath
import subprocess
import select
import sys
import time
import uuid
import zipfile

try:
    from .slicer_profiles import ProfileLibrary, RUNTIME, sha256
    from .slicer_gcode import inspect_gcode, write_preview
except ImportError:
    from slicer_profiles import ProfileLibrary, RUNTIME, sha256
    from slicer_gcode import inspect_gcode, write_preview

PREFIX = 'PANDORA_SLICER '


def data_path(value, root=Path('/data')):
    value = str(value)
    if value.startswith('/data/'):
        value = value[6:]
    relative = PurePosixPath(value)
    if not value or relative.is_absolute() or '..' in relative.parts or '\\' in value or ':' in value:
        raise ValueError('Slicer paths must stay under /data')
    target = root / relative
    for node in [target, *target.parents]:
        if node == root:
            break
        if node.is_symlink():
            raise ValueError('Slicer paths cannot use symbolic links')
    if not target.resolve().is_relative_to(root.resolve()):
        raise ValueError('Slicer path escaped /data')
    return target


def _json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n', encoding='utf8')
    temporary.replace(path)


def _check_3mf(path):
    with zipfile.ZipFile(path) as archive:
        members = archive.infolist()
        if len(members) > 4096 or sum(row.file_size for row in members) > 512 * 1024**2:
            raise ValueError('3MF archive exceeds bounded size/member limits')
        for row in members:
            name = PurePosixPath(row.filename)
            if name.is_absolute() or '..' in name.parts or '\\' in row.filename or row.flag_bits & 1:
                raise ValueError('3MF archive contains unsafe or encrypted members')
            if row.compress_size and row.file_size > 1000 * row.compress_size:
                raise ValueError('3MF archive has an excessive compression ratio')


def slice_model(params, library=None, root=Path('/data')):
    library = library or ProfileLibrary()
    profiles, sources = library.selected(params)
    model = data_path(params['path'], root)
    if model.suffix.lower() not in {'.stl', '.obj', '.3mf'} or not model.is_file():
        raise ValueError('Slicing needs an existing STL, OBJ or 3MF; export STEP through the CAD environment first')
    if model.stat().st_size > 512 * 1024**2:
        raise ValueError('Model exceeds 512 MiB slicing input limit')
    if model.suffix.lower() == '.3mf':
        _check_3mf(model)
    destination = data_path(params.get('output_dir') or ('slices/' + uuid.uuid4().hex), root)
    if destination.exists():
        raise ValueError('Use a fresh output_dir; existing slice jobs are immutable')
    destination.mkdir(parents=True)
    job = {'schema': 1, 'state': 'preparing', 'input': {'path': model.relative_to(root).as_posix(),
           'sha256': sha256(model), 'bytes': model.stat().st_size}, 'profiles': sources,
           'selected_profiles': {k: params[k] for k in ('machine_profile', 'filament_profile', 'process_profile', 'nozzle_mm')},
           'slicer': json.loads((RUNTIME / 'manifest.json').read_text('utf8')),
           'physical_print_verified': False, 'printer_dispatched': False, 'started_epoch': time.time()}
    def stage(state):
        job['state'] = state
        job['updated_epoch'] = time.time()
        _json(destination / 'job.json', job)
        print('PANDORA_SLICER_PROGRESS ' + json.dumps({'state': state, 'job': destination.relative_to(root).as_posix()}), flush=True)
    stage('preparing')
    try:
        if sha256(RUNTIME/'squashfs-root/bin/orca-slicer') != job['slicer'].get('executable_sha256'):
            raise RuntimeError('Installed slicer executable differs from its pinned installation manifest')
        settings = destination / 'settings'
        settings.mkdir()
        for kind, value in profiles.items():
            # Resolve source inheritance before passing exact profiles to the CLI.
            value = dict(value)
            if kind == 'process':
                value['post_process'] = []
            else:
                value.pop('post_process', None)
            # Keep system provenance. Orca's User branch expects an inheritance
            # option; these snapshots have already resolved that inheritance.
            _json(settings / (kind + '.json'), value)
        beds = {'1': 'Cool Plate', '2': 'Engineering Plate', '3': 'High Temp Plate',
                '4': 'Textured PEI Plate', '5': 'Supertack Plate'}
        bed_type = beds.get(str(profiles['machine'].get('default_bed_type', '')))
        if not bed_type:
            raise ValueError('Machine preset has no recognized default build plate; explicit supported bed selection is required')
        job['resolved_build_plate'] = bed_type
        command = [str(RUNTIME / 'squashfs-root/bin/orca-slicer'), '--datadir', '/tmp/pandora-slicer-user',
                   '--debug', '2', '--load-settings', str(settings/'machine.json')+';'+str(settings/'process.json'),
                   '--load-filaments', str(settings/'filament.json'), '--skip-modified-gcodes',
                   '--curr-bed-type', bed_type,
                   '--arrange', '1', '--orient', '0', '--ensure-on-bed', '--slice', '0', '--strict',
                   '--export-statistics', '--outputdir', str(destination),
                   '--export-settings', str(destination/'effective-settings.json'), str(model)]
        progress_pipe = Path('/tmp/pandora-slicer-progress-' + uuid.uuid4().hex)
        os.mkfifo(progress_pipe, 0o600)
        progress_fd = os.open(progress_pipe, os.O_RDWR | os.O_NONBLOCK)
        command[1:1] = ['--pipe', str(progress_pipe)]
        job['command'] = command
        stage('slicing')
        env = dict(os.environ, HOME='/tmp', XDG_CONFIG_HOME='/tmp/pandora-slicer-user',
                   XDG_CACHE_HOME='/tmp/pandora-slicer-cache', LC_ALL='C', OMP_NUM_THREADS='2',
                   APPDIR=str(RUNTIME/'squashfs-root'),
                   LD_LIBRARY_PATH=str(RUNTIME/'squashfs-root/lib/orca-runtime')+':'+str(RUNTIME/'squashfs-root/bin'))
        # Restrict native thread pools as well as OpenMP without modifying the host.
        def cpu_limit():
            if hasattr(os, 'sched_getaffinity'):
                os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:2])
        try:
            with (destination/'slicer.log').open('wb') as log, (destination/'progress.jsonl').open('w', encoding='utf8') as progress_log:
                process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                           env=env, preexec_fn=cpu_limit)
                deadline = time.monotonic() + params.get('timeout_seconds', 900)
                pending, count = b'', 0
                try:
                    while True:
                        readable = select.select([progress_fd], [], [], .1)[0]
                        if readable:
                            pending += os.read(progress_fd, 65536)
                            if len(pending) > 131072:
                                raise RuntimeError('Slicer progress exceeded bounded record size')
                            while b'\n' in pending:
                                raw, pending = pending.split(b'\n', 1)
                                if not raw: continue
                                event = json.loads(raw)
                                count += 1
                                if count <= 2000:
                                    event = {key: event[key] for key in ('plate_index','plate_count','plate_percent','total_percent','message','warning') if key in event}
                                    job['progress'] = event
                                    _json(destination/'job.json', job)
                                    progress_log.write(json.dumps(event)+'\n'); progress_log.flush()
                                    print('PANDORA_SLICER_PROGRESS '+json.dumps(event), flush=True)
                        if process.poll() is not None:
                            break
                        if time.monotonic() > deadline:
                            raise TimeoutError('Slicer CPU job exceeded timeout_seconds')
                finally:
                    if process.poll() is None:
                        process.kill()
                    process.wait()
        finally:
            os.close(progress_fd)
            progress_pipe.unlink(missing_ok=True)
        job['exit_code'] = process.returncode
        outputs = sorted(destination.glob('*.gcode'))
        if process.returncode or not outputs:
            tail = (destination/'slicer.log').read_text('utf8', errors='replace')[-2000:]
            raise RuntimeError('Slicer failed or emitted no G-code: ' + tail)
        stage('validating_toolpaths')
        checks = []
        for gcode in outputs:
            checked = inspect_gcode(gcode, profiles['machine'], profiles['filament'])
            preview = gcode.with_suffix('.toolpath.svg')
            write_preview(preview, checked, profiles['machine'])
            checks.append({'path': gcode.relative_to(root).as_posix(), 'sha256': sha256(gcode),
                           'bytes': gcode.stat().st_size, 'preview': preview.relative_to(root).as_posix(), **checked})
        if sha256(model) != job['input']['sha256']:
            raise RuntimeError('Source geometry changed during slicing')
        job['toolpath_checks'] = checks
        job['toolpath_checks_passed'] = all(row['passed'] for row in checks)
        job['review_required'] = any(row['review_required'] for row in checks)
        previews = ''.join('<section><h2>'+html.escape(Path(row['path']).name)+'</h2><img style="width:min(100%,700px)" alt="XY deposition toolpaths" src="'+html.escape(Path(row['preview']).name)+'"><p><a href="'+html.escape(Path(row['path']).name)+'">G-code</a></p><pre>'+html.escape(json.dumps({key: row[key] for key in ('passed','review_required','errors','warnings','deposited_z_levels','heater_maxima')}, indent=2))+'</pre></section>' for row in checks)
        (destination/'index.html').write_text('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Slice evidence</title><body style="font-family:system-ui;max-width:900px;margin:2rem auto;padding:1rem"><h1>Slice evidence</h1><p>OrcaSlicer '+html.escape(job['slicer']['version'])+' · '+html.escape(profiles['machine']['name'])+'</p><p>Toolpath checks only. Firmware macros and service travel require review. No physical print verified or dispatched.</p><p><a href="job.json">Job manifest</a> · <a href="effective-settings.json">Effective settings</a> · <a href="progress.jsonl">Progress</a></p>'+previews+'</body></html>', encoding='utf8')
        job['artifacts'] = [{'path': item.relative_to(root).as_posix(), 'sha256': sha256(item), 'bytes': item.stat().st_size}
                            for item in sorted(destination.rglob('*')) if item.is_file() and item.name != 'job.json']
        stage('sliced' if job['toolpath_checks_passed'] else 'toolpath_rejected')
        return {'ok': job['toolpath_checks_passed'], 'state': job['state'],
                'job_path': (destination/'job.json').relative_to(root).as_posix(), 'job_sha256': sha256(destination/'job.json'),
                'input': job['input'], 'toolpath_checks': checks, 'review_required': job['review_required'],
                'artifacts': job['artifacts'], 'slicer_version': job['slicer']['version'],
                'physical_print_verified': False, 'printer_dispatched': False, 'dispatch_ready': False}
    except Exception as exc:
        job['error'] = str(exc)[-3000:]
        stage('failed')
        return {'ok': False, 'state': 'failed', 'error': job['error'],
                'job_path': (destination/'job.json').relative_to(root).as_posix(),
                'physical_print_verified': False, 'printer_dispatched': False}


def execute(params):
    library = ProfileLibrary()
    operation = params['operation']
    if operation == 'slicer_profiles':
        return {'ok': True, **library.list(**{key: params[key] for key in ('kind', 'query', 'machine', 'offset', 'limit') if key in params}),
                'slicer': json.loads((RUNTIME/'manifest.json').read_text('utf8'))}
    if operation == 'slice_model':
        return slice_model(params, library)
    if operation == 'validate_gcode':
        machine, provenance = library.resolve(params['machine_profile'], 'machine')
        filament = library.resolve(params['filament_profile'], 'filament')[0] if params.get('filament_profile') else None
        path = data_path(params['path'])
        if path.suffix.lower() != '.gcode' or path.stat().st_size > 512 * 1024**2:
            raise ValueError('Validation needs a bounded .gcode file')
        result = inspect_gcode(path, machine, filament)
        result.pop('preview_segments', None)
        return {'ok': result['passed'], 'path': path.relative_to('/data').as_posix(), 'sha256': sha256(path),
                'profile_sources': provenance, **result}
    raise ValueError('Unknown slicer operation')


def main():
    try:
        result = execute(json.loads(sys.argv[1]))
    except Exception as exc:
        result = {'ok': False, 'error': str(exc), 'physical_print_verified': False, 'printer_dispatched': False}
    print(PREFIX + json.dumps(result, separators=(',', ':')), flush=True)


if __name__ == '__main__':
    main()
