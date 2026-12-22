"""Root-owned helper executed only inside the private project namespace.

Descriptors 3/4 are inherited preview/control listeners, 5 is a bounded export
pipe. No guest filesystem directory is writable from this namespace.
"""
from __future__ import annotations

import ctypes
import functools
import http.server
import json
import os
from pathlib import Path
import select
import shutil
import socket
import stat
import struct
import subprocess
import sys
import threading
import time

MAX_SOURCE_BYTES = 16 * 1024**2
MAX_FILES = 10000
APP_STATE = {'state': 'starting', 'exit_code': None}
ASSET_TARGETS = set()
DISPLAY = {'stage': 'starting', 'ready': False, 'viewers': 0}
CONTROL = threading.Lock()
TESTING = threading.Lock()
INPUT_OWNER = 'agent'
INPUT_EPOCH = 0
DISPLAY_TOOLS = None
PREVIEW_CHILDREN = []


def _display_status():
    with CONTROL:
        state = dict(DISPLAY)
        owner = INPUT_OWNER
        epoch = INPUT_EPOCH
    if DISPLAY_TOOLS and state['stage'] in ('window', 'ready'):
        state['ready'] = DISPLAY_TOOLS.display_window_ready()
        state['stage'] = 'ready' if state['ready'] else 'window'
        state['transport'] = all(p.poll() is None for p in PREVIEW_CHILDREN)
    return {'display': state, 'input_owner': owner, 'input_epoch': epoch}


def _display_command(command):
    global INPUT_OWNER, INPUT_EPOCH
    if DISPLAY_TOOLS is None:
        raise ValueError('No native display for this run.')
    if command.get('command') == 'takeover':
        if command.get('owner') not in ('user', 'agent'):
            raise ValueError('Unknown input owner.')
        with CONTROL:
            INPUT_OWNER = command['owner']
            INPUT_EPOCH += 1
        return _display_status()
    actions = command.get('actions', [])
    sample = command.get('command') == 'sample'
    with CONTROL:
        if DISPLAY.get('retiring'):
            raise ValueError('A newer native window has replaced this run.')
        if (actions or sample) and INPUT_OWNER != 'agent':
            raise ValueError('User has control. Observe only until control is returned.')
        if sample and command.get('epoch') != INPUT_EPOCH:
            raise ValueError('Input ownership changed. Start a new test explicitly.')
        epoch = INPUT_EPOCH
    state = _display_status()
    if not state['display']['ready']:
        raise ValueError('Application window is not visible yet. Check status and logs before testing.')
    options = {'raw': True} if sample else {}
    return DISPLAY_TOOLS.display_request({'actions': actions}, cancelled=lambda: epoch != INPUT_EPOCH, **options)


def restrict_syscalls():
    library = ctypes.CDLL('libseccomp.so.2', use_errno=True)
    library.seccomp_init.argtypes = [ctypes.c_uint32]
    library.seccomp_init.restype = ctypes.c_void_p
    library.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    library.seccomp_syscall_resolve_name.restype = ctypes.c_int
    library.seccomp_rule_add.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint]
    library.seccomp_load.argtypes = [ctypes.c_void_p]
    library.seccomp_release.argtypes = [ctypes.c_void_p]
    context = library.seccomp_init(0x7FFF0000)
    if not context:
        raise RuntimeError('Cannot initialize the project syscall boundary.')
    try:
        for name in ('mount', 'umount2', 'pivot_root', 'unshare', 'setns', 'ptrace', 'process_vm_readv',
                     'process_vm_writev', 'bpf', 'perf_event_open', 'keyctl', 'add_key', 'request_key',
                     'reboot', 'kexec_load', 'kexec_file_load', 'open_by_handle_at', 'userfaultfd'):
            number = library.seccomp_syscall_resolve_name(name.encode())
            if number >= 0 and library.seccomp_rule_add(context, 0x00050001, number, 0):
                raise RuntimeError('Cannot configure the project syscall boundary.')
        # libc can fall back to clone; deny clone3's opaque structure and each
        # namespace flag on clone while allowing ordinary process/thread work.
        number = library.seccomp_syscall_resolve_name(b'clone3')
        if number >= 0 and library.seccomp_rule_add(context, 0x00050026, number, 0):
            raise RuntimeError('Cannot restrict clone3.')
        class Comparison(ctypes.Structure):
            _fields_ = [('arg', ctypes.c_uint), ('op', ctypes.c_uint), ('mask', ctypes.c_uint64), ('value', ctypes.c_uint64)]
        library.seccomp_rule_add_array.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int,
                                                  ctypes.c_uint, ctypes.POINTER(Comparison)]
        clone = library.seccomp_syscall_resolve_name(b'clone')
        for flag in (0x80, 0x20000, 0x2000000, 0x4000000, 0x8000000, 0x10000000, 0x20000000, 0x40000000):
            compare = Comparison(0, 7, flag, flag)
            if clone >= 0 and library.seccomp_rule_add_array(context, 0x00050001, clone, 1, ctypes.byref(compare)):
                raise RuntimeError('Cannot restrict namespace creation.')
        if library.seccomp_load(context):
            raise RuntimeError('Cannot load the project syscall boundary.')
    finally:
        library.seccomp_release(context)


def checkout_snapshot(root=Path('/work')):
    """Return bounded plain text; filesystem entries remain untrusted input."""
    files, unsupported, total, count = {}, [], 0, 0
    for folder, directories, names in os.walk(root, followlinks=False):
        for name in list(directories):
            target = Path(folder) / name
            if target.is_symlink():
                directories.remove(name)
                unsupported.append(target.relative_to(root).as_posix())
            elif name in ('.git', '.godot', 'node_modules', '__pycache__'):
                directories.remove(name)
                unsupported.append(target.relative_to(root).as_posix())
        for name in names:
            count += 1
            if count > MAX_FILES:
                raise ValueError('Checkout has too many files to export safely.')
            target = Path(folder) / name
            relative = target.relative_to(root).as_posix()
            if relative in ASSET_TARGETS:
                unsupported.append(relative)
                continue
            info = target.lstat()
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > MAX_SOURCE_BYTES:
                unsupported.append(relative)
                continue
            # O_NOFOLLOW and descriptor metadata close the lstat/open race.
            descriptor = os.open(target, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            try:
                observed = os.fstat(descriptor)
                if not stat.S_ISREG(observed.st_mode) or observed.st_nlink != 1:
                    unsupported.append(relative)
                    continue
                with os.fdopen(descriptor, 'rb', closefd=False) as stream:
                    raw = stream.read(MAX_SOURCE_BYTES + 1)
            finally:
                os.close(descriptor)
            if len(raw) > MAX_SOURCE_BYTES:
                unsupported.append(relative)
                continue
            try:
                content = raw.decode('utf8')
            except UnicodeDecodeError:
                unsupported.append(relative)
                continue
            if '\0' in content:
                unsupported.append(relative)
                continue
            total += len(raw)
            if total > MAX_SOURCE_BYTES:
                raise ValueError('Checkout text exceeds the workspace limit.')
            files[relative] = content
    if len(unsupported) > 1000:
        raise ValueError('Checkout has too many unsupported files to review safely.')
    return {'files': files, 'unsupported_files': unsupported, 'app': dict(APP_STATE)}


def _send_json(connection, value):
    raw = json.dumps(value, ensure_ascii=False, separators=(',', ':')).encode('utf8')
    connection.sendall(struct.pack('!I', len(raw)) + raw)


def _control_client(connection):
    with connection:
        connection.settimeout(10)
        request = bytearray()
        while b'\n' not in request and len(request) <= 16384:
            chunk = connection.recv(4096)
            if not chunk:
                return
            request.extend(chunk)
        try:
            command = json.loads(bytes(request).split(b'\n', 1)[0])
            if command == {'command': 'snapshot'}:
                response = checkout_snapshot()
            elif command == {'command': 'status'}:
                response = {'app': dict(APP_STATE), **_display_status()}
            elif command == {'command': 'retire'}:
                with CONTROL:
                    allowed = (INPUT_OWNER == 'agent' and not TESTING.locked() and not DISPLAY['viewers'])
                    if allowed:
                        DISPLAY['retiring'] = True
                response = {'accepted': allowed}
            elif command.get('command') in ('display', 'sample'):
                if not TESTING.acquire(blocking=False):
                    raise ValueError('A visual test is already running.')
                try:
                    response = _display_command(command)
                finally:
                    TESTING.release()
            elif command.get('command') == 'takeover':
                response = _display_command(command)
            else:
                raise ValueError('Unknown project control command.')
            pixels = response.pop('pixels', None)
            if pixels is not None:
                response['pixel_bytes'] = len(pixels)
            _send_json(connection, response)
            if pixels is not None:
                connection.sendall(pixels)
        except Exception as exc:
            _send_json(connection, {'error': str(exc)[:500]})


def serve_control(listener):
    while True:
        connection, _ = listener.accept()
        # The authenticated guest worker bounds connection counts; process
        # limits also bound threads if a project connects to its own listener.
        threading.Thread(target=_control_client, args=(connection,), daemon=True).start()


def _proxy_connection(connection, port):
    upstream = None
    with CONTROL:
        if DISPLAY.get('retiring'):
            connection.close()
            return
        DISPLAY['viewers'] += 1
    try:
        deadline = time.monotonic() + 15
        while upstream is None:
            try:
                upstream = socket.create_connection(('127.0.0.1', port), timeout=1)
            except OSError:
                if time.monotonic() >= deadline:
                    body = b'Project server is not listening yet.\n'
                    connection.sendall(b'HTTP/1.1 503 Service Unavailable\r\nContent-Length: '
                        + str(len(body)).encode() + b'\r\nConnection: close\r\n\r\n' + body)
                    return
                time.sleep(.1)
        connection.settimeout(None)
        upstream.settimeout(None)
        peers = {connection: upstream, upstream: connection}
        while peers:
            readable, _, _ = select.select(list(peers), [], [], 30)
            for peer in readable:
                chunk = peer.recv(65536)
                if not chunk:
                    return
                peers[peer].sendall(chunk)
    except (OSError, ValueError):
        pass
    finally:
        with CONTROL:
            DISPLAY['viewers'] -= 1
        connection.close()
        if upstream is not None:
            upstream.close()


def serve_preview(listener, port):
    while True:
        connection, _ = listener.accept()
        threading.Thread(target=_proxy_connection, args=(connection, port), daemon=True).start()


def runtime_commands(config):
    runtime, executable = config['runtime'], config['executable']
    entry, args = '/work/' + config['entry'], config['args']
    if runtime in ('python', 'pygame'):
        return [], [executable, '-B', entry, *args]
    if runtime == 'node':
        return [], [executable, '--max-old-space-size=512', entry, *args]
    if runtime == 'godot':
        base = [executable, '--path', Path(entry).parent.as_posix(),
                '--rendering-method', 'gl_compatibility', '--audio-driver', 'Dummy']
        # A fresh immutable checkout has no .godot import cache. Prepare
        # textures/meshes before Play, entirely inside the private checkout.
        return [[*base, '--headless', '--editor', '--import']], [*base, *args]
    if runtime == 'cpp':
        return [[executable, '-std=c++17', '-O0', '-g', entry, '-o', '/runtime/app']], ['/runtime/app', *args]
    if runtime == 'cmake':
        return [[executable, '-S', '/work', '-B', '/runtime/build', '-DCMAKE_BUILD_TYPE=Debug'],
                [executable, '--build', '/runtime/build', '--parallel', '2']], ['/runtime/build/' + config['entry'], *args]
    if runtime == 'editor':
        # Keep workspace trust prompts for project-authored tasks. Neither the
        # host home nor an existing user extension installation is inherited.
        return [], [executable, '--bind-addr', '127.0.0.1:8765', '--auth', 'none', '--disable-telemetry',
                    '--disable-update-check', '--extensions-dir', '/runtime/extensions',
                    '--user-data-dir', '/runtime/editor', '/work']
    if runtime == 'web':
        return [], None
    raise ValueError('Unknown runtime profile.')


def _start_native(native, children):
    global DISPLAY_TOOLS
    # Import only the read-only helper next to this runner, never /work.
    sys.path.insert(0, '/')
    import project_display
    DISPLAY_TOOLS = project_display
    os.environ.update(DISPLAY=':99', SDL_AUDIODRIVER='dummy', XDG_RUNTIME_DIR='/runtime')
    Path('/tmp/.X11-unix').mkdir(mode=0o700, exist_ok=True)
    for stage, command, port in (
        ('display', [native['xvfb'], ':99', '-screen', '0', '1280x800x24', '-nolisten', 'tcp', '-noreset'], None),
        ('vnc', [native['x11vnc'], '-display', ':99', '-localhost', '-rfbport', '5900',
                 '-nopw', '-forever', '-shared', '-quiet'], 5900),
        ('preview', [native['websockify'], '--web', native['novnc'], '127.0.0.1:6080', '127.0.0.1:5900'], 6080)):
        DISPLAY.update(stage=stage)
        try:
            child = subprocess.Popen(command, close_fds=True)
        except BlockingIOError as exc:
            raise RuntimeError(f'{stage} could not start. Guest process capacity reached. Check open previews.') from exc
        children.append(child)
        PREVIEW_CHILDREN.append(child)
        deadline = time.monotonic() + 10
        while True:
            if child.poll() is not None or time.monotonic() >= deadline:
                raise RuntimeError(f'Private {stage} startup failed. Check the VM runtime and process capacity.')
            if port is None:
                if project_display.display_ready():
                    break
            else:
                try:
                    with socket.create_connection(('127.0.0.1', port), timeout=.25):
                        break
                except OSError:
                    pass
            time.sleep(.06)
    DISPLAY.update(stage='building')


def run(config):
    restrict_syscalls()
    ASSET_TARGETS.update(item['target'] for item in config.get('assets', []))
    Path('/runtime/home').mkdir()
    shutil.copytree('/input', '/work', dirs_exist_ok=True)
    # Snapshots are owner-read-only on disk, but each private checkout is editable.
    for folder, _, names in os.walk('/work'):
        os.chmod(folder, 0o700)
        for name in names:
            os.chmod(Path(folder) / name, 0o600)
    control = socket.socket(fileno=4)
    preview = socket.socket(fileno=3)
    threading.Thread(target=serve_control, args=(control,), daemon=True).start()
    port = 6080 if config['native'] else 8765
    if config['preview_kind'] != 'none':
        threading.Thread(target=serve_preview, args=(preview, port), daemon=True).start()
    children = []
    try:
        if config['native']:
            _start_native(config['native_tools'], children)
        commands, application = runtime_commands(config)
        for command in commands:
            print('Building project...', flush=True)
            result = subprocess.run(command, cwd='/work', close_fds=True, check=False)
            if result.returncode:
                APP_STATE.update(state='failed', exit_code=result.returncode)
                return result.returncode
        APP_STATE.update(state='running')
        if config['runtime'] == 'web':
            handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory='/work')
            server = http.server.ThreadingHTTPServer(('127.0.0.1', 8765), handler)
            print('Project web preview ready.', flush=True)
            server.serve_forever()
            return 0
        print('Starting ' + config['runtime'] + ' project.', flush=True)
        child = subprocess.Popen(application, cwd='/work', close_fds=True)
        children.append(child)
        DISPLAY.update(stage='window')
        code = child.wait()
        APP_STATE.update(state='exited' if code == 0 else 'failed', exit_code=code)
        return code
    finally:
        for child in reversed(children):
            if child.poll() is None:
                child.terminate()
        try:
            raw = json.dumps(checkout_snapshot(), ensure_ascii=False, separators=(',', ':')).encode('utf8')
            while raw:
                count = os.write(5, raw[:65536])
                raw = raw[count:]
        except (OSError, ValueError):
            pass


if __name__ == '__main__':
    if sys.platform != 'linux' or len(sys.argv) != 2 or sys.argv[1] != '/launch.json':
        raise SystemExit('The project helper requires its private Linux namespace.')
    raise SystemExit(run(json.loads(Path('/launch.json').read_text('utf8'))))
