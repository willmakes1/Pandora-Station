"""Read the configured VM workspace over its operator-owned transport."""
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import hashlib
import json
import mimetypes
from pathlib import PurePosixPath
import secrets
import subprocess
import threading
import time
from urllib.parse import quote, unquote, urlsplit

from .peer_work import configured_sandbox_client
from .mini_workspace_view import MAX_FILE_SIZE, workspace_path

PREVIEW_BYTES = 1024**2
SITE_ASSETS = {'.html', '.htm', '.css', '.js', '.png', '.jpg', '.jpeg', '.gif', '.webp',
               '.svg', '.ico', '.woff', '.woff2', '.avif', '.txt'}
SITE_DOWNLOADS = {'.blend', '.glb', '.gltf', '.stl', '.step', '.stp', '.obj', '.fbx', '.ply', '.zip', '.json', '.py', '.3mf', '.gcode', '.bgcode',
                  '.pdf', '.docx', '.xlsx', '.pptx', '.csv', '.ods', '.odt', '.odp'}


class VMFileClient:
    def __init__(self, sandbox=None):
        sandbox = sandbox if sandbox is not None else configured_sandbox_client()
        self.remote = sandbox.remote
        self.default_workspace = sandbox.session_id

    def sessions(self):
        return self.remote.request({'op': 'vm_file_sessions'})

    def entries(self, session, area, path='', offset=0):
        return self.remote.request({'op': 'vm_file_list', 'session_id': session,
                                    'area': area, 'path': path, 'offset': offset})

    def read(self, session, area, path, maximum=PREVIEW_BYTES):
        body = io.BytesIO()
        size = self.copy(session, area, path, body, maximum)
        return size, body.getvalue()

    def copy(self, session, area, path, target, maximum=MAX_FILE_SIZE):
        workspace_path(path)
        request = {'op': 'vm_file_stream', 'session_id': session, 'area': area, 'path': path, 'maximum': maximum}
        closed = threading.Event()
        last_io = time.monotonic()
        with subprocess.Popen(self.remote.argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0)) as process:
            def watchdog():
                while not closed.wait(1):
                    if time.monotonic() - last_io > 45 and process.poll() is None:
                        process.kill()
                        return
            threading.Thread(target=watchdog, daemon=True).start()
            try:
                process.stdin.write(json.dumps(request).encode('ascii') + b'\n')
                process.stdin.close()
                raw = process.stdout.readline(4096)
                try:
                    header = json.loads(raw)
                except ValueError:
                    raise OSError('The VM did not return a file response.') from None
                if header.get('ok') is not True:
                    raise OSError(header.get('error', 'The VM could not open the file.'))
                size, remaining = header['size'], header['bytes']
                if type(size) is not int or not 0 <= size <= MAX_FILE_SIZE or remaining != min(size, maximum):
                    raise OSError('The VM returned an invalid file length.')
                if callable(getattr(target, 'start', None)):
                    target.start(size, remaining)
                last_io = time.monotonic()
                while remaining:
                    chunk = process.stdout.read1(min(remaining, 256 * 1024))
                    if not chunk:
                        raise OSError('The file transfer stopped early.')
                    target.write(chunk)
                    remaining -= len(chunk)
                    last_io = time.monotonic()
                if process.stdout.read(1) or process.wait():
                    raise OSError('The file changed during transfer. Refresh and try again.')
                return size
            finally:
                closed.set()
                if process.poll() is None:
                    process.kill()

    def upload(self, session, source, *, name, size, sha256, request_id, cancel=None, check=None):
        """Stream a resolved host artifact to the fixed content-addressed import area."""
        from .mini_workspace_view import validate_import
        request = {'op': 'vm_file_import', 'session_id': session, 'request_id': request_id,
                   'name': name, 'size': size, 'sha256': sha256}
        expected_path = validate_import(request)
        closed = threading.Event()
        last_io = time.monotonic()
        def active():
            if cancel is not None and cancel.is_set():
                raise InterruptedError('Asset import was cancelled')
            if check is not None:
                check()
        active()
        with subprocess.Popen(self.remote.argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0)) as process:
            def watchdog():
                while not closed.wait(.2):
                    if ((cancel is not None and cancel.is_set()) or time.monotonic() - last_io > 45) and process.poll() is None:
                        process.kill()
                        return
            threading.Thread(target=watchdog, daemon=True).start()
            def response():
                raw = process.stdout.readline(8192)
                if not raw or not raw.endswith(b'\n'):
                    raise OSError('The VM did not return a complete import response')
                value = json.loads(raw)
                if not isinstance(value, dict) or value.get('ok') is not True:
                    raise OSError(value.get('error', 'The VM rejected the import') if isinstance(value, dict) else 'Invalid import response')
                return value
            try:
                process.stdin.write(json.dumps(request).encode('ascii') + b'\n')
                process.stdin.flush()
                first = response()
                last_io = time.monotonic()
                if first.get('ready') is True:
                    hasher, remaining = hashlib.sha256(), size
                    while remaining:
                        active()
                        chunk = source.read(min(remaining, 256 * 1024))
                        if not chunk:
                            raise OSError('Source asset ended early')
                        hasher.update(chunk)
                        process.stdin.write(chunk)
                        remaining -= len(chunk)
                        last_io = time.monotonic()
                    if hasher.hexdigest() != sha256 or source.read(1):
                        raise OSError('Source asset changed during import')
                    process.stdin.close()
                    final = response()
                else:
                    process.stdin.close()
                    final = first
                active()
                if process.stdout.read(1) or process.wait():
                    raise OSError('VM import did not complete cleanly')
                receipt = final.get('result')
                if (not isinstance(receipt, dict) or receipt.get('session_id') != session
                        or receipt.get('request_id') != request_id or receipt.get('operation') != 'import_asset'):
                    raise OSError('The VM returned a mismatched asset receipt')
                if receipt.get('ok') is True and (receipt.get('sha256') != sha256 or receipt.get('bytes') != size
                                                  or receipt.get('path') != expected_path or receipt.get('area') != '/data'):
                    raise OSError('Imported asset does not match its verified source')
                return receipt
            finally:
                closed.set()
                if process.poll() is None:
                    process.kill()


def site_asset_map(client, session, area, folder, filename):
    """Map explicit local URLs to this site's binary /data assets, never host paths."""
    if area != 'work':
        return {}
    manifest = f'{folder}/pandora-assets.json' if folder else 'pandora-assets.json'
    body = io.BytesIO()
    try:
        size = client.copy(session, area, manifest, body, 256*1024)
    except OSError:
        return {}  # Existing source-only sites need no asset manifest.
    if size != len(body.getvalue()) or size > 256*1024:
        raise ValueError('Site asset manifest exceeds its limit.')
    document = json.loads(body.getvalue())
    if (not isinstance(document, dict) or set(document) != {'version','files'}
            or document['version'] != 1 or not isinstance(document['files'],dict)
            or len(document['files']) > 256):
        raise ValueError('Invalid site asset manifest.')
    prefix = 'site_assets/' + (folder+'/' if folder else '')
    for alias, path in document['files'].items():
        workspace_path(alias); workspace_path(path)
        if (alias in {filename,'pandora-assets.json'} or not path.startswith(prefix)
                or any(part.startswith('.') for part in (alias+'/'+path).split('/'))
                or PurePosixPath(alias).suffix.lower() not in SITE_ASSETS | SITE_DOWNLOADS
                or PurePosixPath(alias).suffix.lower() != PurePosixPath(path).suffix.lower()):
            raise ValueError('Site assets must stay in this site\'s /data/site_assets folder.')
    return document['files']


@contextmanager
def site_preview(client, session, area, entry):
    """Serve one selected site's static assets to the PC browser."""
    folder, _, filename = workspace_path(entry).rpartition('/')
    assets = site_asset_map(client, session, area, folder, filename)
    token = secrets.token_urlsafe(24)
    prefix = '/' + token + '/'
    request_slots = threading.BoundedSemaphore(4)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_GET(self):
            host = '127.0.0.1:' + str(self.server.server_port)
            if self.headers.get('Host') != host:
                self.send_error(404)
                return
            raw_path = urlsplit(self.path).path
            if raw_path.startswith(prefix):
                asset = unquote(raw_path[len(prefix):])
            elif self.headers.get('Referer', '').startswith('http://' + host + prefix):
                asset = unquote(raw_path.lstrip('/'))
            else:
                self.send_error(404)
                return
            if not asset or asset.endswith('/'):
                asset += 'index.html'
            started = False
            try:
                workspace_path(asset)
                suffix = PurePosixPath(asset).suffix.lower()
                if suffix not in SITE_ASSETS | SITE_DOWNLOADS or any(part.startswith('.') for part in asset.split('/')):
                    raise ValueError('Unsupported preview asset')
                if not request_slots.acquire(blocking=False):
                    self.send_error(503)
                    return
                try:
                    path = assets.get(asset) or (f'{folder}/{asset}' if folder else asset)
                    source_area = 'data' if asset in assets else area
                    handler = self
                    class ResponseStream:
                        def start(self, size, transferred):
                            nonlocal started
                            if transferred != size:
                                raise OSError('Preview requires the complete artifact')
                            handler.send_response(200)
                            content_type = ('text/plain; charset=utf-8' if suffix in {'.py', '.json'} else
                                            mimetypes.guess_type(asset)[0] or 'application/octet-stream')
                            handler.send_header('Content-Type', content_type)
                            handler.send_header('Content-Length', str(size))
                            handler.send_header('X-Content-Type-Options', 'nosniff')
                            handler.send_header('Cache-Control', 'no-store')
                            handler.send_header('Referrer-Policy', 'same-origin')
                            if suffix in SITE_DOWNLOADS:
                                handler.send_header('Content-Disposition', "attachment; filename*=UTF-8''" + quote(PurePosixPath(asset).name))
                            handler.send_header('Content-Security-Policy',
                                "sandbox allow-scripts allow-downloads; default-src 'none'; "
                                "script-src 'self' 'unsafe-inline'; connect-src 'none'; style-src 'self' 'unsafe-inline'; "
                                "img-src 'self' data:; font-src 'self'; base-uri 'none'; frame-ancestors 'none'; form-action 'none'")
                            handler.end_headers()
                            started = True
                        def write(self, chunk):
                            handler.wfile.write(chunk)
                    client.copy(session, source_area, path, ResponseStream(), MAX_FILE_SIZE)
                finally:
                    request_slots.release()
            except (OSError, ValueError, RuntimeError):
                if not started:
                    self.send_error(404)
                self.close_connection = True

    with ThreadingHTTPServer(('127.0.0.1', 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f'http://127.0.0.1:{server.server_port}{prefix}{quote(filename)}'
        finally:
            server.shutdown()
