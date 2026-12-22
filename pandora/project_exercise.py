"""Guest broker for native visual tests. Never imports controller source.

A private child receives only pixel buffers plus clock/step information. The
broker validates each proposed input and owns the evidence and replay journal.
"""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
import json
import math
from pathlib import Path
import re
import socket
import struct
import subprocess
import sysconfig
import tempfile
import time

if __package__:
    from . import project_runtime as rt
    from .project_contract import MAX_TEST_STEPS, identifier
    from .project_display import WIDTH, HEIGHT, validate_actions, _png
else:
    import project_runtime as rt
    from project_contract import MAX_TEST_STEPS, identifier
    from project_display import WIDTH, HEIGHT, validate_actions, _png

MAX_TRACE = 1024 * 1024
KEEP_TRACES = 8
_FRAME_SIZE = WIDTH * HEIGHT * 4


@contextmanager
def input_lease(directory):
    """Only one input source per run. Operator takeover never waits for this lock."""
    import fcntl
    with (directory / 'visual.lock').open('ab') as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError('Another visual test is active. Observe or take control.') from exc
        yield


def sandbox_command(script, seed=0):
    root = Path(__file__).resolve().parent
    arch = sysconfig.get_config_var('MULTIARCH') or 'x86_64-linux-gnu'
    libraries = ':'.join('/usr/lib/' + arch + '/' + d for d in ('openblas-pthread', 'blas', 'lapack'))
    return ['/usr/bin/bwrap', '--unshare-all', '--die-with-parent', '--new-session', '--cap-drop', 'ALL',
            '--ro-bind', '/usr', '/usr', '--symlink', 'usr/bin', '/bin', '--symlink', 'usr/lib', '/lib',
            '--symlink', 'usr/lib64', '/lib64', '--proc', '/proc', '--dev', '/dev',
            '--size', str(32 * 1024**2), '--tmpfs', '/tmp',
            '--ro-bind', str(root / 'project_controller.py'), '/project_controller.py',
            '--ro-bind', str(root / 'project_runner.py'), '/project_runner.py',
            '--ro-bind', str(root / 'harley_cv.py'), '/skills/harley_cv.py',
            '--ro-bind', str(script), '/controller.py',
            '--remount-ro', '/proc', '--remount-ro', '/dev', '--remount-ro', '/',
            '--chdir', '/tmp', '--clearenv', '--setenv', 'PATH', '/usr/bin:/bin',
            '--setenv', 'HOME', '/tmp', '--setenv', 'LD_LIBRARY_PATH', libraries,
            '--setenv', 'OPENBLAS_NUM_THREADS', '1', '--setenv', 'OMP_NUM_THREADS', '1',
            '--setenv', 'OPENCV_FOR_THREADS_NUM', '1',
            '--', '/usr/bin/python3', '-I', '-u', '-B', '/project_controller.py', str(seed)]


def _receive(sock, size, check, deadline):
    buf = bytearray()
    while len(buf) < size:
        check()
        left = deadline - time.monotonic()
        if left <= 0:
            raise TimeoutError('Controller stopped responding.')
        sock.settimeout(min(.25, left))
        try:
            chunk = sock.recv(size - len(buf))
        except socket.timeout:
            continue
        if not chunk:
            raise ValueError('Controller stopped without a result. Check the script and VM image tools.')
        buf.extend(chunk)
    return bytes(buf)


@contextmanager
def _controller(script, check, seed):
    """Bound the untrusted command stream. No pickle, filesystem bridge or shell."""
    with tempfile.TemporaryDirectory() as work:
        path = Path(work) / 'controller.py'
        path.write_bytes(script)
        broker, child = socket.socketpair()
        with broker, child:
            proc = subprocess.Popen(sandbox_command(path, seed), stdin=child, stdout=child, stderr=subprocess.DEVNULL,
                                    close_fds=True, preexec_fn=rt._limits)
            child.close()
            def reply():
                deadline = time.monotonic() + 10  # Per message, independent of test length.
                size, = struct.unpack('!I', _receive(broker, 4, check, deadline))
                if not 0 < size <= 16384:
                    raise ValueError('Oversized controller reply.')
                return json.loads(_receive(broker, size, check, deadline))

            def decide(pixels, info):
                meta = json.dumps(info).encode()
                broker.settimeout(10)
                broker.sendall(struct.pack('!I', len(meta)) + meta)
                broker.sendall(pixels)
                return reply()
            try:
                # Load OpenCV and initialize the script before sampling a live display.
                ready = reply()
                if ready != {'ready': True}:
                    _decision(ready)  # Preserve script diagnostics.
                    raise ValueError('Expected controller readiness.')
                yield decide
            finally:
                if proc.poll() is None:
                    proc.kill()
                proc.wait()


def browser_channel(executor, session, options, reader, writer, check):
    """Guest half of a single duplex test. Only the host has a browser handle."""
    if __package__:
        from .project_contract import controller_options
    else:
        from project_contract import controller_options
    settings = controller_options(options)
    check()
    source = executor._files(session).get(settings['path'])
    if not isinstance(source, str):
        raise ValueError('Save the Python controller in /work before running it.')
    script = source.encode('utf8')
    if len(script) > rt.MAX_SOURCE_BYTES or rt._sha(script) != settings['expected_sha256']:
        raise ValueError('Controller changed. Check its /work path and file.sha256.')

    def send(value):
        writer.write(json.dumps(value, allow_nan=False, separators=(',', ':')).encode() + b'\n')
        writer.flush()

    with _controller(script, check, settings['seed']) as decide:
        send({'ready': True})
        started = time.monotonic()
        for step in range(settings['steps'] + 1):
            header = reader.read(4)
            if not header:
                return
            if len(header) != 4 or not 24 <= (size := int.from_bytes(header, 'big')) <= 5 * 1024**2:
                raise ValueError('Invalid browser frame size.')
            png = reader.read(size)
            if len(png) != size or not png.startswith(b'\x89PNG\r\n\x1a\n'):
                raise ValueError('Incomplete browser frame.')
            width, height = struct.unpack('!II', png[16:24])
            if not (0 < width <= WIDTH and 0 < height <= HEIGHT):
                raise ValueError('Browser frame exceeds the controller viewport.')
            check()
            value = decide(png, dict(png_size=size, seed=settings['seed'], step=step,
                                     elapsed=time.monotonic()-started, remaining=settings['steps']-step))
            check()
            if not isinstance(value, dict) or 'error' in value:
                # Never relay a child-selected transport envelope.
                send({'decision': {'error': str(value.get('error'))[:260] if isinstance(value, dict) else 'Invalid reply'}})
                return
            _decision(value)
            send({'decision': value})
            if value.get('stop'):
                return


def _decision(value):
    if isinstance(value, dict) and isinstance(value.get('error'), str):
        raise ValueError('Controller reported ' + value['error'][:280])
    if not isinstance(value, dict) or set(value) - {'actions', 'stop', 'boxes', 'mark', 'metrics'}:
        raise ValueError('Return actions, boxes, mark, metrics or stop from step.')
    actions = validate_actions(value.get('actions', []))
    stop = value.get('stop')
    if stop not in (None, 'observed', 'uncertain', 'failed') or (stop and actions):
        raise ValueError('Use stop=observed, uncertain or failed without actions.')
    if type(value.get('mark', False)) is not bool:
        raise ValueError('mark must be a boolean.')
    boxes = value.get('boxes', [])
    if not isinstance(boxes, list) or len(boxes) > 24:
        raise ValueError('Send at most 24 display boxes.')
    for box in boxes:
        if not isinstance(box, list) or len(box) != 4 or not all(type(n) is int for n in box):
            raise ValueError('Each box is [x,y,width,height] in whole pixels.')
        x, y, w, h = box
        if not (0 <= x < x + w <= WIDTH and 0 <= y < y + h <= HEIGHT):
            raise ValueError('Box outside preview.')
    metrics = value.get('metrics', {})
    if (not isinstance(metrics, dict) or len(metrics) > 16 or any(
            not re.fullmatch('[a-zA-Z][a-zA-Z0-9_]{0,39}', k) or type(n) not in (int, float)
            or abs(n) > 1e15 or not math.isfinite(n) for k, n in metrics.items())):
        raise ValueError('Use up to 16 short named finite numeric metrics.')
    return actions, stop, boxes, metrics


def _probe(raw):
    # Small, deterministic visual comparisons, never a pass/fail judgment.
    stride = WIDTH * 4
    return bytes(raw[y * stride + 4 * x + c] for y in range(10, HEIGHT, 20)
                 for x in range(10, WIDTH, 20) for c in range(3))


def _sample(transport, epoch, actions):
    reply = rt._control_request(transport, {'command': 'sample', 'epoch': epoch, 'actions': actions})
    if (reply.get('ok') is not True or reply.get('uncertain') or reply.get('executed') != len(actions)
            or len(reply.get('pixels', b'')) != _FRAME_SIZE):
        raise RuntimeError(str(reply.get('error') or 'Incomplete display response.')[:240])
    return reply['pixels']


def _save_trace(directory, trace):
    # The replay journal lives with the run. Durable test evidence is separate.
    rt._atomic_json(directory / (trace['id'] + '.json'), trace)
    old = sorted(directory.glob('*.json'), key=lambda path: path.stat().st_mtime_ns, reverse=True)
    for path in old[KEEP_TRACES:]:
        path.unlink(missing_ok=True)


def _trace_for(executor, session, payload, target):
    origin, record = rt._read_run(executor, session, payload['from_run_id'])
    if record.get('project_path') != target['project_path'] or not record.get('visual_controls'):
        raise PermissionError('Replay needs a recorded native run of the same project.')
    trace = rt._read_json(origin / 'visual-tests' / (payload['test_id'] + '.json'), limit=MAX_TRACE + 65536)
    if (trace.get('id') != payload['test_id'] or trace.get('run_id') != record['run_id']
            or trace.get('build_id') != record['build_id'] or trace.get('revision') != record['revision']
            or not 0 < len(trace['batches']) <= MAX_TEST_STEPS):
        raise ValueError('Incompatible input trace.')
    for batch in trace['batches']:
        validate_actions(batch['actions'])
        if type(batch['delay_ms']) is not int or not 0 <= batch['delay_ms'] <= 30000:
            raise ValueError('Invalid replay interval.')
    return trace


def _drive(transport, epoch, test, sampler, steps, fps, check, *, decide=None, replay=None):
    """Retain first, first/latest marked and last frame. No frame journal."""
    batches, selected = [], {}
    started = time.monotonic()
    trace_bytes, last_input = 0, None
    pixels = sampler(transport, epoch, [])
    for step in range(steps + 1):
        received = time.monotonic()
        check()
        meta = {'step': step}
        if last_input:
            meta['input'] = last_input
        if replay is not None:
            item = replay['batches'][step] if step < steps else {}
            command = {'actions': item.get('actions', []), 'mark': step in replay['marks']}
            delay = item.get('delay_ms', 0) / 1000
        else:
            command = decide(pixels, dict(seed=test['seed'], step=step, elapsed=received - started,
                                          remaining=steps - step))
            delay = 1 / fps
        actions, stop, boxes, metrics = _decision(command)
        if metrics:
            test['metrics'] = {**test['metrics'], **metrics}
            if len(test['metrics']) > 16:
                raise ValueError('Use at most 16 distinct metrics per test.')
        if boxes:
            meta['boxes'] = boxes
        if not step or command.get('mark') or stop or step == steps:
            if len(selected) == 3 and not (stop or step == steps):
                selected.pop(max(selected))
            selected[step] = (pixels, meta)
        if stop or step == steps:
            test['status'] = stop or ('replayed' if replay is not None else 'window_end')
            break
        # Drive at or below the requested rate, without a queue of stale frames.
        action_time = sum(i.get('duration_ms', 0) for i in actions) / 1000
        ready = received + (delay if replay is not None else max(0, delay - action_time))
        while (remaining := ready - time.monotonic()) > 0:
            check()
            time.sleep(min(.05, remaining))
        check()
        batch = dict(actions=actions, delay_ms=round((time.monotonic() - received) * 1000))
        trace_bytes += len(json.dumps(batch, separators=(',', ':'))) + 1
        if trace_bytes > MAX_TRACE:
            raise ValueError('Replay journal full. Split this test into smaller cases.')
        # Count only acknowledged batches. No retry when a reply is lost.
        test['input_pending'] = bool(actions)
        pixels = sampler(transport, epoch, actions)
        test.pop('input_pending')
        test['steps'] += 1
        test['executed'] += len(actions)
        test['inputs'] += sum(a['type'] != 'wait' for a in actions)
        batches.append(batch)
        last_input = next((a for a in reversed(actions) if a['type'] != 'wait'), None)
    return batches, selected


def _evidence(data, selected):
    frames = []
    for pixels, meta in selected.values():
        png = _png(WIDTH, HEIGHT, pixels)
        frame = rt._save_png(data, png, rt._sha(png))
        frames.append(dict(frame, **meta))
    return frame, frames


def _compare(selected, trace):
    """Screen difference samples indicate drift, never cause or correctness."""
    result = {}
    for name, key in (('initial', 0), ('final', max(selected))):
        a, b = bytes.fromhex(trace[name]), _probe(selected[key][0])
        if len(a) != len(b):
            raise ValueError('Invalid reference frame sample.')
        result[name + '_pixel_difference'] = round(sum(abs(x-y) for x, y in zip(a, b)) / (255 * len(b)), 4)
    return result


def execute(executor, session, payload, request_id, check):
    identifier(request_id)
    directory, record = rt._native_run(executor, session, payload['run_id'])
    data = executor._data_directory(session)
    if data is None:
        raise RuntimeError('The VM artifact volume is unavailable.')
    with input_lease(directory):
        check()
        transport = rt._transport(record)
        state = rt._control_request(transport, 'status')
        if state.get('input_owner') != 'agent' or not state['display'].get('ready'):
            raise PermissionError('Testing requires a ready preview under agent control.')
        epoch = state.get('input_epoch')
        if type(epoch) is not int:
            raise ValueError('This preview predates visual tests. Relaunch the application before testing.')
        run = dict(rt._public_run(record), input_owner='agent', display=state['display'])
        test = dict(id=request_id, steps=0, executed=0, inputs=0, metrics={})
        replay = None
        if payload['mode'] == 'replay':
            replay = _trace_for(executor, session, payload, record)
            steps, fps = len(replay['batches']), replay['fps']
            test.update(seed=replay['seed'], controller_sha256=replay['controller_sha256'],
                        from_run_id=replay['run_id'], test_id=replay['id'])
            worker = nullcontext()
        else:
            path = '/'.join(filter(None, (record['project_path'], payload['path'])))
            source = executor._files(session).get(path)
            if not isinstance(source, str):
                raise ValueError('Save the .py test controller in this project before testing.')
            script = source.encode('utf8')
            if len(script) > rt.MAX_SOURCE_BYTES or rt._sha(script) != payload['expected_sha256']:
                raise ValueError('Controller changed. Inspect its file.sha256 before testing.')
            test.update(seed=payload['seed'], controller_sha256=payload['expected_sha256'])
            steps, fps = payload['steps'], payload['fps']
            worker = _controller(script, check, test['seed'])
        marker = rt._private_directory(directory / 'input') / request_id
        try:
            marker.touch(exist_ok=False)
        except FileExistsError:
            return dict(ok=False, run=run, executed=0, uncertain=True,
                        message='Visual request already attempted. Observe before further input.')
        try:
            with worker as decide:
                batches, selected = _drive(transport, epoch, test, _sample, steps, fps, check,
                                           decide=decide, replay=replay)
            check()
            now = rt._control_request(transport, 'status')
            if now.get('input_owner') != 'agent' or now.get('input_epoch') != epoch:
                raise InterruptedError('Input ownership changed during the test.')
            frame, test['frames'] = _evidence(data, selected)
            if replay:
                test['comparison'] = _compare(selected, replay)
            elif batches and test['status'] in ('observed', 'window_end'):
                journal = dict(id=request_id, run_id=run['run_id'], build_id=run['build_id'],
                               revision=run['revision'], seed=test['seed'], fps=fps,
                               controller_sha256=test['controller_sha256'], batches=batches,
                               marks=list(selected), initial=_probe(selected[0][0]).hex(),
                               final=_probe(selected[max(selected)][0]).hex())
                _save_trace(rt._private_directory(directory / 'visual-tests'), journal)
                test['replay_available'] = True
            result = dict(ok=test['status'] not in ('failed', 'uncertain'), test=test, run=run,
                          frame=frame, executed=test.pop('executed'))
            if not result['ok']:
                result['message'] = 'Controller reported ' + test['status'] + '. Inspect the saved frames.'
            return result
        except (ValueError, RuntimeError, OSError, KeyError, RecursionError, OverflowError) as exc:
            executed = test.pop('executed')
            uncertain = bool(test.pop('input_pending', False) or executed)
            test.update(status='interrupted' if isinstance(exc, InterruptedError) else 'error')
            return dict(ok=False, run=run, test=test, executed=executed, uncertain=uncertain,
                        message=str(exc)[:300] + (' Observe before further input.' if uncertain else ''))
