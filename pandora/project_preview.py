"""Private loopback bridge to one sandboxed project, including native noVNC.

There are no host-file routes, shell routes, or Pandora API bindings here. Each
preview has a separate origin, random access token and guest-approved run socket.
"""
from __future__ import annotations

from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import secrets
import re
import threading
from urllib.parse import urlsplit


MAX_BODY = 8 * 1024 * 1024
MAX_HEADERS = 65536


def _body_framing(headers, code, method):
    """Determine the end of one upstream response before forwarding its headers."""
    lengths = [value for key, value in headers if key.lower() == 'content-length']
    encodings = [value for key, value in headers if key.lower() == 'transfer-encoding']
    if len(lengths) > 1 or len(encodings) > 1 or (lengths and encodings):
        raise OSError('Ambiguous preview response framing')
    length = None
    if lengths:
        if re.fullmatch(r'[0-9]{1,19}', lengths[0]) is None:
            raise OSError('Invalid preview response length')
        length = int(lengths[0])
    if encodings and encodings[0].lower() != 'chunked':
        raise OSError('Unsupported preview transfer encoding')
    if code == 101:
        if lengths or encodings:
            raise OSError('Invalid WebSocket response framing')
        return 'upgrade', None
    if method == 'HEAD' or 100 <= code < 200 or code in (204, 304):
        return 'none', 0
    if encodings:
        return 'chunked', None
    return ('length', length) if length is not None else ('eof', None)


def _exact_chunks(source, size):
    read = getattr(source, 'read1', source.read)
    while size:
        chunk = read(min(size, 65536))
        if not chunk:
            raise OSError('Incomplete preview response body')
        size -= len(chunk)
        yield chunk


def _body_chunks(source, framing, length):
    if framing == 'none':
        return
    if framing == 'length':
        yield from _exact_chunks(source, length)
        return
    if framing == 'chunked':
        while True:
            line = source.readline(8193)
            if not line.endswith(b'\r\n') or len(line) > 8192:
                raise OSError('Invalid preview chunk header')
            size_text = line[:-2].split(b';', 1)[0]
            if re.fullmatch(rb'[0-9a-fA-F]{1,16}', size_text) is None:
                raise OSError('Invalid preview chunk length')
            size = int(size_text, 16)
            if not size:
                total = 0
                while True:
                    trailer = source.readline(MAX_HEADERS + 1)
                    total += len(trailer)
                    if not trailer.endswith(b'\r\n') or total > MAX_HEADERS:
                        raise OSError('Invalid preview response trailers')
                    if trailer == b'\r\n':
                        break
                    if b':' not in trailer or trailer[:1] in (b' ', b'\t'):
                        raise OSError('Invalid preview response trailer')
                # Trailer metadata cannot override the bridge's security headers.
                yield b'0\r\n\r\n'
                return
            yield line
            yield from _exact_chunks(source, size)
            ending = b''.join(_exact_chunks(source, 2))
            if ending != b'\r\n':
                raise OSError('Invalid preview chunk ending')
            yield ending
    else:
        read = getattr(source, 'read1', source.read)
        while chunk := read(65536):
            yield chunk


class ProjectPreview:
    def __init__(self, client, run_id, url_path='/'):
        self.client, self.run_id = client, run_id
        self.token = secrets.token_urlsafe(32)
        self.cookie = 'pandora_preview_' + secrets.token_hex(8)
        self.prefix = '/' + self.token + '/'
        self._closed = threading.Event()
        self._lock = threading.Lock()
        self._processes = set()
        self._slots = threading.BoundedSemaphore(12)
        bridge = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = 'HTTP/1.1'

            def log_message(self, *_):
                pass

            def setup(self):
                super().setup()
                self.connection.settimeout(45)

            def do_GET(self):
                self._proxy()

            do_HEAD = do_POST = do_PUT = do_PATCH = do_DELETE = do_OPTIONS = do_GET

            def _proxy(self):
                self.close_connection = True
                host = '127.0.0.1:' + str(self.server.server_port)
                origin = 'http://' + host
                target = urlsplit(self.path)
                if (self.headers.get('Host') != host or target.scheme or target.netloc or
                        self.headers.get('Origin', origin) != origin):
                    self.send_error(403)
                    return
                authorized = False
                try:
                    cookies = SimpleCookie(self.headers.get('Cookie', ''))
                    authorized = (bridge.cookie in cookies and
                                  secrets.compare_digest(cookies[bridge.cookie].value, bridge.token))
                except Exception:
                    pass
                if self.path.startswith(bridge.prefix):
                    path = '/' + self.path[len(bridge.prefix):]
                elif authorized:
                    path = self.path
                else:
                    self.send_error(404)
                    return
                if path.startswith('//') or any(ord(c) < 32 for c in path):
                    self.send_error(400)
                    return
                lengths = self.headers.get_all('Content-Length', [])
                try:
                    length = int(lengths[0]) if lengths else 0
                except ValueError:
                    length = -1
                if (len(lengths) > 1 or self.headers.get('Transfer-Encoding') or
                        not 0 <= length <= MAX_BODY):
                    self.send_error(413)
                    return
                if bridge._closed.is_set() or not bridge._slots.acquire(timeout=5):
                    self.send_error(503)
                    return
                started = False
                try:
                    with bridge.client.stream(bridge.run_id) as process:
                        with bridge._lock:
                            if bridge._closed.is_set():
                                return
                            bridge._processes.add(process)
                        deadline = threading.Timer(45, lambda: process.kill() if process.poll() is None else None)
                        deadline.daemon = True
                        deadline.start()
                        try:
                            websocket = self.headers.get('Upgrade', '').lower() == 'websocket'
                            headers = [f'{self.command} {path} HTTP/1.1', 'Host: 127.0.0.1',
                                       'Connection: Upgrade' if websocket else 'Connection: close']
                            for key, value in self.headers.items():
                                if key.lower() not in {'host', 'connection', 'cookie', 'proxy-authorization',
                                                       'proxy-connection', 'referer', 'origin'}:
                                    headers.append(f'{key}: {value}')
                            process.stdin.write(('\r\n'.join(headers) + '\r\n\r\n').encode('latin-1'))
                            remaining = length
                            while remaining:
                                chunk = self.rfile.read(min(65536, remaining))
                                if not chunk:
                                    raise OSError('Incomplete request')
                                process.stdin.write(chunk)
                                remaining -= len(chunk)
                            process.stdin.flush()
                            for interim in range(9):
                                response, size = [], 0
                                while True:
                                    line = process.stdout.readline(MAX_HEADERS + 1)
                                    size += len(line)
                                    if not line.endswith(b'\r\n') or size > MAX_HEADERS:
                                        raise OSError('Invalid preview response')
                                    if line == b'\r\n':
                                        break
                                    response.append(line[:-2])
                                status = response[0].decode('latin-1').split(' ', 2) if response else []
                                if len(status) < 2 or status[0] not in ('HTTP/1.0', 'HTTP/1.1'):
                                    raise OSError('Invalid preview status')
                                code = int(status[1])
                                if not 100 <= code <= 599:
                                    raise OSError('Invalid preview status code')
                                response_headers = []
                                for line in response[1:]:
                                    key, separator, value = line.decode('latin-1').partition(':')
                                    if not separator or re.fullmatch(r"[!#$%&'*+.^_`|~0-9A-Za-z-]+", key) is None:
                                        raise OSError('Invalid preview response header')
                                    response_headers.append((key, value.strip()))
                                framing, response_length = _body_framing(response_headers, code, self.command)
                                if code == 101 or code >= 200:
                                    break
                            else:
                                raise OSError('Too many interim preview responses')
                            self.send_response_only(code, status[2] if len(status) > 2 else '')
                            for key, value in response_headers:
                                if key.lower() in {
                                    'content-security-policy', 'content-security-policy-report-only',
                                    'set-cookie', 'connection', 'referrer-policy', 'clear-site-data',
                                    'service-worker-allowed', 'access-control-allow-origin', 'trailer',
                                }:
                                    continue
                                if key.lower() == 'location':
                                    redirect = urlsplit(value.strip())
                                    if redirect.scheme or redirect.netloc:
                                        continue
                                self.send_header(key, value.strip())
                            self.send_header('Connection', 'Upgrade' if code == 101 else 'close')
                            self.send_header('Set-Cookie', f'{bridge.cookie}={bridge.token}; Path=/; HttpOnly; SameSite=Strict')
                            self.send_header('Cache-Control', 'no-store')
                            self.send_header('Referrer-Policy', 'no-referrer')
                            self.send_header('X-Content-Type-Options', 'nosniff')
                            self.send_header('Content-Security-Policy',
                                "default-src 'self'; script-src 'self' 'unsafe-inline' 'unsafe-eval'; "
                                "style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; "
                                "font-src 'self' data:; media-src 'self' blob:; "
                                f"connect-src 'self' ws://{host}; "
                                "object-src 'none'; base-uri 'self'; frame-ancestors 'none'; "
                                "form-action 'self'; worker-src blob:")
                            self.end_headers()
                            started = True
                            if code == 101:
                                deadline.cancel()
                                # Watching a running app can be input-free indefinitely.
                                # The run or bridge closing terminates this relay.
                                self.connection.settimeout(None)
                                def upstream():
                                    try:
                                        while not bridge._closed.is_set():
                                            chunk = self.rfile.read1(65536)
                                            if not chunk:
                                                break
                                            process.stdin.write(chunk)
                                            process.stdin.flush()
                                    except (OSError, ValueError):
                                        pass
                                    finally:
                                        if process.poll() is None:
                                            process.kill()
                                threading.Thread(target=upstream, name='Project preview input', daemon=True).start()
                            for chunk in _body_chunks(process.stdout, framing, response_length):
                                if bridge._closed.is_set():
                                    break
                                self.wfile.write(chunk)
                                self.wfile.flush()
                        finally:
                            deadline.cancel()
                            with bridge._lock:
                                bridge._processes.discard(process)
                except (OSError, ValueError, RuntimeError):
                    if not started:
                        self.send_error(502, 'Preview unavailable; check the project output.')
                finally:
                    bridge._slots.release()

        self.server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        self.server.daemon_threads = True
        self.origin = 'http://127.0.0.1:' + str(self.server.server_port)
        self.url = self.origin + self.prefix + url_path.lstrip('/')
        self.thread = threading.Thread(target=self.server.serve_forever,
                                       name='Pandora project preview', daemon=True)
        self.thread.start()

    def close(self):
        if self._closed.is_set():
            return
        self._closed.set()
        with self._lock:
            for process in tuple(self._processes):
                if process.poll() is None:
                    process.kill()
        self.server.shutdown()
        self.server.server_close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
