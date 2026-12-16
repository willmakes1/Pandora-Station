"""Deterministic local websites: no model calls, task execution or live graph access."""
from __future__ import annotations
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
import os
from pathlib import Path, PurePosixPath
import re
import secrets
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import time
from urllib.parse import quote, unquote, urlsplit
from urllib.request import Request, HTTPRedirectHandler, ProxyHandler, build_opener, urlopen

INTERVAL = 60
MAX_DOCUMENT = 32 * 1024**2
ARTIFACT_TYPES = {'.png', '.jpg', '.jpeg', '.webp', '.gif', '.avif', '.mp4', '.webm', '.wav', '.mp3',
                  '.glb', '.gltf', '.stl', '.blend', '.obj', '.step', '.stp', '.3mf', '.gcode',
                  '.pdf', '.xlsx', '.ods', '.csv', '.docx', '.pptx', '.odt', '.odp', '.py', '.txt', '.md', '.json', '.zip'}
INLINE_TYPES = {'.png', '.jpg', '.jpeg', '.webp', '.gif', '.avif', '.mp4', '.webm', '.wav', '.mp3', '.glb'}
SITE_ROOTS = ('harley-status', 'harley-site')
VENDOR_FILES = {'three.module.js', 'three.core.js', 'loaders/GLTFLoader.js',
                'utils/BufferGeometryUtils.js', 'controls/OrbitControls.js', 'LICENSE'}
RUNTIME_FILES = ('website_publisher.py', 'website_renderer.py', 'website_sources.py',
                 'website_catalog.py', 'website_themes.py', 'website_assets/sites.css',
                 'website_assets/sites.js', 'website_assets/viewer.html')
_SERVICE_START_LOCK = threading.Lock()


def _runtime_identity(package=None):
    """Content identity of the renderer/collector, not a process or user setting."""
    package = Path(package) if package is not None else Path(__file__).resolve().parent
    digest = hashlib.sha256()
    for name in RUNTIME_FILES:
        digest.update(name.encode() + b'\0')
        digest.update((package / name).read_bytes())
    return digest.hexdigest()


def _now():
    return datetime.now(timezone.utc).isoformat()


def _relative(value):
    if not isinstance(value, str) or not value or '\\' in value or ':' in value or '?' in value or '#' in value:
        raise ValueError('Use a relative POSIX path')
    if value.startswith('/') or any(p in {'', '.', '..'} or p.startswith('.') for p in value.split('/')):
        raise ValueError('Path must stay inside its declared root')
    return value


def _host_path(root, relative):
    relative = _relative(relative)
    root = Path(root).absolute()
    current = root
    for part in ('', *PurePosixPath(relative).parts):
        if part:
            current = current / part
        if current.exists() or current.is_symlink():
            info = current.lstat()
            if stat.S_ISLNK(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400:
                raise ValueError('Website paths cannot contain links or reparse points')
    if not current.resolve().is_relative_to(root.resolve()):
        raise ValueError('Website path escaped its root')
    return current


def _json(path, default=None):
    try:
        if path.stat().st_size > MAX_DOCUMENT:
            raise ValueError('Website document exceeds its storage budget')
        return json.loads(path.read_text('utf8'))
    except FileNotFoundError:
        return default


def _atomic(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
            temporary = Path(f.name)
            f.write(json.dumps(value, ensure_ascii=False, allow_nan=False).encode('utf8'))
            f.flush()
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _settings(root):
    value = _json(_host_path(root, 'settings.json'), {})
    return {k: value[k] for k in ('persona_name', 'website_theme', 'website_auto_update') if k in value}


def _alive(pid):
    if not isinstance(pid, int) or pid < 1:
        return False
    if os.name == 'nt':
        import ctypes
        kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        kernel.OpenProcess.restype = ctypes.c_void_p
        kernel.OpenProcess.argtypes = [ctypes.c_ulong, ctypes.c_bool, ctypes.c_ulong]
        kernel.GetExitCodeProcess.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulong)]
        kernel.CloseHandle.argtypes = [ctypes.c_void_p]
        handle = kernel.OpenProcess(0x1000, False, pid)
        if not handle:
            return ctypes.get_last_error() == 5
        try:
            code = ctypes.c_ulong()
            return bool(kernel.GetExitCodeProcess(handle, ctypes.byref(code))) and code.value == 259
        finally:
            kernel.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


@contextmanager
def _singleton(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+b') as lock:
        if lock.tell() == 0:
            lock.write(b'0'); lock.flush()
        lock.seek(0)
        if os.name == 'nt':
            import msvcrt
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            lock.seek(0)
            if os.name == 'nt':
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


class VMReader:
    """Read-only channel; never opens/closes sessions or executes tasks."""
    def __init__(self, data_root):
        from .peer_work import configured_sandbox_client
        from .vm_file_client import VMFileClient
        sandbox = configured_sandbox_client(Path(data_root) / 'local_vm/config.json')
        sandbox.remote.timeout = 15
        self.client = VMFileClient(sandbox)
        self.session = self.client.default_workspace
        if not self.session:
            raise ValueError('No current workspace')

    def read_json(self, area, path, max_bytes=1024**2):
        return json.loads(self.read_file(area, path, max_bytes))

    def read_file(self, area, path, max_bytes=1024**2):
        if area not in {'work', 'data'}:
            raise ValueError('Website inputs must use work or data.')
        size, body = self.client.read(self.session, area, _relative(path), maximum=max_bytes)
        if size != len(body) or size > max_bytes:
            raise ValueError('Website manifest was incomplete')
        return body

    def list_entries(self, area, path):
        entries, offset = [], 0
        while True:
            result = self.client.entries(self.session, area, _relative(path), offset)
            entries.extend(result['entries'])
            next_offset = result.get('next_offset')
            if next_offset is None:
                return entries
            if type(next_offset) is not int or next_offset <= offset:
                raise ValueError('Invalid listing continuation')
            offset = next_offset


class WebsitePublisher:
    def __init__(self, data_root, *, vm_factory=VMReader):
        # Frozen for this publisher lifetime. An old process must not claim the
        # identity of newly edited files while still using imported old modules.
        self.runtime_id = _runtime_identity()
        self.root = Path(data_root).absolute()
        self.directory = _host_path(self.root, 'website_publisher')
        self.directory.mkdir(parents=True, exist_ok=True)
        self.path = _host_path(self.root, 'website_publisher/published.json')
        self.lock, self.refresh_lock = threading.RLock(), threading.Lock()
        self.vm_factory, self.vm = vm_factory, None
        self.last_error, self.last_checked = '', None
        saved = _json(self.path, {})
        self.published = saved if isinstance(saved, dict) and saved.get('schema_version') == 1 else {}

    def _check_artifact(self, artifact):
        expected = artifact.get('sha256')
        if not isinstance(expected, str) or not re.fullmatch('[0-9a-f]{64}', expected):
            return False
        digest = hashlib.sha256()
        class Sink:
            def write(self, chunk):
                digest.update(chunk)
        if artifact['area'] == 'host':
            with _host_path(self.root, artifact['path']).open('rb') as stream:
                shutil.copyfileobj(stream, Sink(), 256*1024)
        elif self.vm:
            self.vm.client.copy(self.vm.session, artifact['area'], artifact['path'], Sink())
        else:
            return False
        return digest.hexdigest() == expected

    def _assets(self, snapshot):
        assets = {}
        for project in snapshot.get('projects', []):
            checked = []
            verification = project.get('verification') or {}
            needs_check = verification.get('ready') is True and verification.get('requires_artifact_hash_check') is True
            for artifact in project.get('artifacts', []):
                artifact.pop('href', None)
                valid = False
                try:
                    area, path = artifact.get('area'), _relative(artifact.get('path'))
                    suffix = PurePosixPath(path).suffix.lower()
                    if suffix not in ARTIFACT_TYPES or area not in {'host', 'work', 'data'}:
                        continue
                    if area == 'host':
                        if not path.startswith(('design_history/', 'research_workspaces/', 'website_outbox/assets/')):
                            continue
                        local = _host_path(self.root, path)
                        if not local.is_file() or local.stat().st_nlink != 1:
                            continue
                    elif self.vm is None:
                        continue
                    identity = json.dumps([area, path, self.vm.session if area != 'host' else None])
                    identifier = hashlib.sha256(identity.encode()).hexdigest()[:24]
                    name = re.sub(r'[^A-Za-z0-9._-]', '_', PurePosixPath(path).name)
                    alias = f'{identifier}/{name}'
                    assets[alias] = {'area': area, 'path': path,
                                     'session': self.vm.session if area != 'host' else None}
                    artifact['href'] = 'artifacts/' + alias
                    if suffix == '.glb':
                        artifact['kind'] = 'model'
                    valid = self._check_artifact(artifact) if needs_check else False
                except (OSError, ValueError, TypeError, RuntimeError):
                    pass
                finally:
                    if needs_check:
                        checked.append(valid)
                        artifact['verified'] = valid
            if needs_check:
                verification['ready'] = bool(checked) and all(checked)
                verification['artifacts_hash_checked'] = verification['ready']
                if not verification['ready']:
                    verification['meaning'] = 'Saved checks exist, but current artifact bytes could not be verified.'
        return assets

    def refresh(self, *, force=False):
        if not self.refresh_lock.acquire(blocking=False):
            return False
        try:
            marker = _host_path(self.root, 'website_publisher/maintenance.json')
            epoch_path = _host_path(self.root, 'website_publisher/cleanup_epoch.json')
            epoch = _json(epoch_path)
            if marker.exists():
                return False
            if self.published and not self.path.exists():
                with self.lock:
                    self.published = {}
            settings = _settings(self.root)
            if not force and settings.get('website_auto_update', True) is False and self.published:
                return False
            if self.vm_factory:
                try:
                    self.vm = self.vm_factory(self.root)
                except (OSError, ValueError, RuntimeError, PermissionError):
                    self.vm = None
            from .website_sources import collect_snapshot
            from .website_renderer import render_sites
            from .website_themes import website_theme
            snapshot = collect_snapshot(self.root, settings, vm_reader=self.vm)
            assets = self._assets(snapshot)
            theme = website_theme(settings)
            stable = {k: v for k, v in snapshot.items() if k != 'generated_at'}
            package = Path(__file__).resolve().parent
            templates = [(name, (package/name).stat().st_mtime_ns, (package/name).stat().st_size)
                         for name in ('website_renderer.py', 'website_assets/sites.css', 'website_assets/sites.js')]
            digest = hashlib.sha256(json.dumps([stable, theme, assets, templates, self.runtime_id], sort_keys=True,
                                              ensure_ascii=False, allow_nan=False).encode()).hexdigest()
            self.last_checked, self.last_error = _now(), ''
            if self.published.get('digest') == digest:
                return False
            pages = render_sites(snapshot, theme)
            if set(pages) != {f'{root}/index.html' for root in SITE_ROOTS}:
                raise ValueError('Renderer returned unexpected website paths')
            value = {'schema_version': 1, 'digest': digest, 'updated_at': _now(),
                     'snapshot': snapshot, 'pages': pages, 'assets': assets}
            if marker.exists() or _json(epoch_path) != epoch:
                return False
            if self.published:
                _atomic(_host_path(self.root, 'website_publisher/previous.json'), self.published)
            _atomic(self.path, value)
            with self.lock:
                self.published = value
            return True
        except Exception as exc:
            self.last_error = type(exc).__name__ + ': ' + str(exc)[:300]
            return False
        finally:
            self.refresh_lock.release()


def _root_id(root):
    return hashlib.sha256(str(Path(root).resolve()).encode()).hexdigest()


def _handler(publisher, token, on_shutdown=None):
    prefix = '/' + token + '/'
    package = Path(__file__).resolve().parent
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass
        def _headers(self, size, content_type, *, name=None, frame=False):
            self.send_response(200)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(size))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.send_header('Referrer-Policy', 'no-referrer')
            self.send_header('Content-Security-Policy',
                "default-src 'none'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; "
                "img-src 'self' data: blob:; media-src 'self'; font-src 'self'; connect-src 'self'; "
                "frame-src 'self'; frame-ancestors " + ("'self'" if frame else "'none'") + "; "
                "object-src 'none'; base-uri 'none'; form-action 'none'")
            if name:
                self.send_header('Content-Disposition', "attachment; filename*=UTF-8''" + quote(name))
            self.end_headers()
            self._response_started = True
        def _bytes(self, body, content_type, **kwargs):
            if isinstance(body, str):
                body = body.encode('utf8')
            self._headers(len(body), content_type, **kwargs)
            self.wfile.write(body)
        def do_POST(self):
            if (self.headers.get('Host') != f'127.0.0.1:{self.server.server_port}'
                    or self.path != prefix + 'shutdown' or on_shutdown is None
                    or self.headers.get('X-Pandora-Service-Token') != token
                    or self.headers.get('Content-Type') != 'application/json'):
                self.send_error(404); return
            try:
                count = int(self.headers.get('Content-Length', '0'))
                if not 1 <= count <= 512: raise ValueError()
                request = json.loads(self.rfile.read(count))
                if request != {'root_id': _root_id(publisher.root), 'pid': os.getpid()}:
                    raise ValueError()
            except (ValueError, TypeError):
                self.send_error(400); return
            self._bytes('{"stopping":true}', 'application/json')
            threading.Thread(target=on_shutdown, name='website-stop', daemon=True).start()
        def do_GET(self):
            self._response_started = False
            if self.headers.get('Host') != f'127.0.0.1:{self.server.server_port}':
                self.send_error(404); return
            raw = urlsplit(self.path).path
            if not raw.startswith(prefix):
                self.send_error(404); return
            try:
                route = unquote(raw[len(prefix):]); _relative(route)
                if route == 'health.json':
                    self._bytes(json.dumps({'service': 'pandora-websites', 'pid': os.getpid(),
                        'runtime_id': publisher.runtime_id, 'controls': ['shutdown'] if on_shutdown is not None else [],
                        'root_id': _root_id(publisher.root), 'updated_at': publisher.published.get('updated_at'),
                        'last_checked': publisher.last_checked, 'error': publisher.last_error}), 'application/json'); return
                folder, _, leaf = route.partition('/')
                if folder not in SITE_ROOTS:
                    raise ValueError('Unknown website')
                with publisher.lock:
                    document = publisher.published if (publisher.path.exists() and
                        not (publisher.directory/'maintenance.json').exists()) else {}
                if leaf == 'index.html':
                    page = document.get('pages', {}).get(route)
                    if not page:
                        page = '<!doctype html><meta charset="utf-8"><meta http-equiv="refresh" content="5"><title>Project websites</title><h1>Preparing saved work…</h1><p>The local publisher is reading saved records. No model inference is needed.</p>'
                    self._bytes(page, 'text/html; charset=utf-8'); return
                if leaf == 'viewer.html':
                    self._bytes((package/'website_assets/viewer.html').read_bytes(), 'text/html; charset=utf-8', frame=True); return
                if leaf.startswith('vendor/') and leaf[7:] in VENDOR_FILES:
                    vendor = package.parent / 'assets/avatar_viewer/vendor' / leaf[7:]
                    self._bytes(vendor.read_bytes(), 'text/javascript' if vendor.suffix == '.js' else 'text/plain'); return
                if not leaf.startswith('artifacts/'):
                    raise ValueError('Unknown asset')
                self._artifact(document, leaf[len('artifacts/'):])
            except (OSError, ValueError, RuntimeError, KeyError):
                if not self._response_started:
                    try:
                        self.send_error(404)
                    except OSError:
                        pass
                self.close_connection = True
        def _artifact(self, document, alias):
            entry = document.get('assets', {}).get(alias)
            if not entry:
                raise ValueError('Artifact is not explicitly published')
            suffix = PurePosixPath(alias).suffix.lower()
            content_type = 'model/gltf-binary' if suffix == '.glb' else mimetypes.guess_type(alias)[0] or 'application/octet-stream'
            name = None if suffix in INLINE_TYPES else PurePosixPath(alias).name
            if name:
                content_type = 'application/octet-stream'
            if entry['area'] == 'host':
                path = _host_path(publisher.root, entry['path'])
                with path.open('rb') as stream:
                    info = os.fstat(stream.fileno())
                    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                        raise ValueError('Invalid artifact')
                    self._headers(info.st_size, content_type, name=name)
                    shutil.copyfileobj(stream, self.wfile, 256*1024)
            else:
                vm = publisher.vm
                if vm is None or vm.session != entry['session']:
                    raise ValueError('Artifact workspace unavailable')
                handler = self
                class Response:
                    def start(self, size, transferred):
                        if size != transferred:
                            raise ValueError('Incomplete artifact')
                        handler._headers(size, content_type, name=name)
                    def write(self, chunk):
                        handler.wfile.write(chunk)
                vm.client.copy(entry['session'], entry['area'], entry['path'], Response())
    return Handler


def run_service(data_root, owner_pid):
    root = Path(data_root).absolute()
    publisher = WebsitePublisher(root)
    stop = threading.Event()
    info_path = _host_path(root, 'website_publisher/service.json')
    with _singleton(_host_path(root, 'website_publisher/service.lock')):
        token = secrets.token_urlsafe(24)
        def shutdown():
            stop.set()
            server.shutdown()
        server = ThreadingHTTPServer(('127.0.0.1', 0), _handler(publisher, token, shutdown))
        server.daemon_threads = True
        base = f'http://127.0.0.1:{server.server_port}/{token}/'
        info = {'pid': os.getpid(), 'owner_pid': owner_pid, 'root_id': _root_id(root),
                'runtime_id': publisher.runtime_id,
                'health_url': base+'health.json', 'status_url': base+'harley-status/index.html',
                'portfolio_url': base+'harley-site/index.html'}
        _atomic(info_path, info)
        def refresh_loop():
            while not stop.is_set():
                current_owner = _json(info_path, info).get('owner_pid', owner_pid)
                if current_owner and not _alive(current_owner):
                    server.shutdown(); return
                publisher.refresh()
                stop.wait(INTERVAL)
        refresh_thread = threading.Thread(target=refresh_loop, name='website-saved-work', daemon=True)
        refresh_thread.start()
        try:
            server.serve_forever(poll_interval=.5)
        finally:
            stop.set(); server.server_close()
            # Keep service.lock until every possible publication writer ended.
            refresh_thread.join()
            if _json(info_path, {}).get('pid') == os.getpid():
                info_path.unlink(missing_ok=True)


class _NoServiceRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        raise ValueError('Website service control cannot follow redirects.')


class WebsiteServiceBusy(RuntimeError):
    """The authenticated publisher still holds its exclusive writer lock."""
    def __init__(self, message, *, shutdown_requested=False):
        super().__init__(message)
        self.shutdown_requested = shutdown_requested


def stop_website_service(data_root=None, *, timeout=20):
    """Stop only the authenticated publisher for this data root; never kill PIDs."""
    from .config import DATA
    root = Path(data_root or DATA).absolute()
    info_path = _host_path(root, 'website_publisher/service.json')
    lock_path = _host_path(root, 'website_publisher/service.lock')
    if not info_path.exists() and not lock_path.exists(): return True
    info = _json(info_path, {})
    shutdown_requested = False
    if info and _alive(info.get('pid')):
        url = urlsplit(info.get('health_url', ''))
        if (info.get('root_id') != _root_id(root) or url.scheme != 'http'
                or url.hostname != '127.0.0.1' or not url.port or url.username or url.password
                or url.query or url.fragment or not re.fullmatch(r'/[A-Za-z0-9_-]+/health.json', url.path)):
            raise RuntimeError('Website service identity is invalid; no shutdown was sent.')
        opener = build_opener(ProxyHandler({}), _NoServiceRedirect())
        with opener.open(info['health_url'], timeout=2) as response:
            health = json.loads(response.read(4096))
        if (health.get('service') != 'pandora-websites' or health.get('root_id') != _root_id(root)
                or health.get('pid') != info['pid']):
            raise RuntimeError('Website service identity changed; no shutdown was sent.')
        token = url.path.split('/')[1]
        control = f'http://127.0.0.1:{url.port}/{token}/shutdown'
        request = Request(control, data=json.dumps({'root_id':_root_id(root),'pid':info['pid']}).encode(),
            headers={'Content-Type':'application/json','X-Pandora-Service-Token':token}, method='POST')
        try:
            with opener.open(request, timeout=2) as response: response.read(1024)
            shutdown_requested = True
        except OSError:
            # An older publisher has no shutdown route. Its owner-exit monitor
            # may still finish naturally; never force-kill an unverified process.
            pass
    deadline = time.monotonic() + max(0, min(float(timeout), 60))
    while True:
        try:
            with _singleton(lock_path): return True
        except OSError:
            if time.monotonic() >= deadline:
                raise WebsiteServiceBusy('The website publisher is still finishing saved work. Wait a minute after closing the agent and retry backup.',
                                         shutdown_requested=shutdown_requested)
            time.sleep(.1)


@contextmanager
def website_archive_lock(data_root):
    """Exclude website writers throughout a profile snapshot."""
    root = Path(data_root).absolute()
    stop_website_service(root)
    with _singleton(_host_path(root, 'website_publisher/service.lock')):
        yield


def ensure_website_service(owner_pid=None, data_root=None):
    """Prepare off the GUI thread; never adopt an older loaded renderer.

The application startup and site buttons already call this on their workers.
The process-local lock prevents those two callers racing a service replacement.
"""
    with _SERVICE_START_LOCK:
        return _ensure_website_service(owner_pid, data_root)


def _ensure_website_service(owner_pid=None, data_root=None):
    from .config import DATA, ROOT
    root = Path(data_root or DATA).absolute()
    info_path = _host_path(root, 'website_publisher/service.json')
    expected_runtime = _runtime_identity()
    def running():
        try:
            info = _json(info_path, {})
            url = urlsplit(info.get('health_url', ''))
            if (info.get('root_id') != _root_id(root) or not _alive(info.get('pid'))
                    or url.scheme != 'http' or url.hostname != '127.0.0.1' or not url.port
                    or url.username or url.password or url.query or url.fragment
                    or not re.fullmatch(r'/[A-Za-z0-9_-]+/health.json', url.path)):
                return None
            with build_opener(ProxyHandler({}), _NoServiceRedirect()).open(info['health_url'], timeout=1) as response:
                health = json.loads(response.read(4096))
            if health.get('service') == 'pandora-websites' and health.get('root_id') == _root_id(root) and health.get('pid') == info['pid']:
                return info, health
        except (OSError, ValueError, KeyError, TypeError):
            return None
    observed = running()
    if observed and not (observed[0].get('runtime_id') == expected_runtime
                         and observed[1].get('runtime_id') == expected_runtime):
        info, health = observed
        # Do not overwrite owner_pid: legacy services only exit after their old
        # owner is gone. Adopting one here would keep its old renderer forever.
        try:
            stop_website_service(root, timeout=0)
        except WebsiteServiceBusy as exc:
            if not exc.shutdown_requested and _alive(info.get('owner_pid')):
                raise RuntimeError('An older website publisher still belongs to a running app. Close that app, then reopen the site; saved work is unchanged.') from exc
        deadline = time.monotonic() + INTERVAL + 20
        while True:
            try:
                with _singleton(_host_path(root, 'website_publisher/service.lock')):
                    break
            except OSError:
                if time.monotonic() >= deadline:
                    raise WebsiteServiceBusy('The older website publisher is finishing saved work. Reopen the site shortly; it was not adopted or force-stopped.')
                time.sleep(.2)
        observed = None
    if observed:
        info, _ = observed
        if owner_pid and info.get('owner_pid') != owner_pid:
            info['owner_pid'] = owner_pid
            _atomic(info_path, info)
        return info
    args = [sys.executable, '-m', 'pandora.website_publisher', '--data-root', str(root),
            '--owner-pid', str(owner_pid or os.getpid())]
    from .config import profile_environment
    subprocess.Popen(args, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                     stderr=subprocess.DEVNULL, env=profile_environment(),
                     creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    deadline = time.monotonic()+12
    while time.monotonic() < deadline:
        observed = running()
        if observed and observed[0].get('runtime_id') == expected_runtime and observed[1].get('runtime_id') == expected_runtime:
            return observed[0]
        time.sleep(.15)
    raise RuntimeError('Local website publisher did not start. Saved work is unchanged.')


def managed_site_url(key):
    if key not in {'status', 'portfolio'}:
        raise ValueError('Unknown project website')
    return ensure_website_service()[key+'_url']


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--owner-pid', type=int, default=0)
    args = parser.parse_args()
    run_service(args.data_root, args.owner_pid)
