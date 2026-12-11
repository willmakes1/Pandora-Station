"""Authenticated HTTPS-only browser proxy with public, pinned DNS destinations.

The browser never performs target DNS or direct connections. Permissions are
checked when a tunnel opens and while it is alive. TLS remains end-to-end;
Playwright separately gates HTTP methods and page interactions before requests.
"""
from base64 import b64encode
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hmac
import ipaddress
import secrets
import select
import socket
import threading
from urllib.parse import urlsplit

from .public_web import public_addresses, public_url, _public_ip


def _check_url(url):
    from .agent_web_policy import check_url
    return check_url(url)


def _require_access():
    from .agent_web_policy import require_access
    return require_access()


class BrowserNetworkError(PermissionError):
    pass


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    block_on_close = False
    allow_reuse_address = False


class PublicBrowserProxy:
    """One ephemeral proxy per browser session, never a public listening port."""

    def __init__(self, *, check_url=None, require_access=None, blocked=None,
                 resolver=None, connector=None):
        self.check_url = check_url or _check_url
        self.require_access = require_access or _require_access
        self.blocked = blocked or (lambda host: None)
        self.resolver = resolver or public_addresses
        self.connector = connector or socket.create_connection
        self.username, self.password = secrets.token_hex(16), secrets.token_hex(32)
        self._authorization = 'Basic ' + b64encode((self.username + ':' + self.password).encode()).decode()
        self._revoked = threading.Event()
        self._closed = threading.Event()
        self._lock = threading.Lock()
        self._tunnels = {}
        self.server = None
        self._thread = self._watcher = None

    def _permitted(self, url):
        if self._revoked.is_set() or self._closed.is_set():
            raise BrowserNetworkError('Browser network session was revoked.')
        self.require_access()
        clean, host = public_url(url)
        self.check_url(clean)
        return clean, host

    def start(self):
        self._permitted_access()
        if self.server is not None:
            return self
        proxy = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = 'HTTP/1.1'

            def setup(self):
                super().setup()
                self.connection.settimeout(10)

            def log_message(self, *_args):
                pass  # Never log credentials, full URLs or response bodies.

            def _reply(self, code):
                self.send_response(code)
                if code == 407:
                    self.send_header('Proxy-Authenticate', 'Basic realm="Pandora Station"')
                self.send_header('Content-Length', '0')
                self.send_header('Connection', 'close')
                self.end_headers()
                self.close_connection = True

            def do_CONNECT(self):
                if not hmac.compare_digest(self.headers.get('Proxy-Authorization', ''), proxy._authorization):
                    self._reply(407)
                    return
                upstream, host = None, ''
                try:
                    # Only a plain authority is valid in CONNECT; public_url
                    # also rejects credentials, private IPs and unusual ports.
                    parsed = urlsplit('https://' + self.path)
                    if parsed.path or parsed.query or parsed.fragment or parsed.port != 443:
                        raise BrowserNetworkError('Only HTTPS CONNECT on port 443 is supported.')
                    url, host = proxy._permitted('https://' + self.path + '/')
                    addresses = proxy.resolver(host)
                    if not addresses or any(not _public_ip(ipaddress.ip_address(ip)) for ip in addresses):
                        raise BrowserNetworkError('DNS returned a non-public destination.')
                    for address in addresses:
                        proxy._permitted(url)
                        try:
                            # IP literal: this never repeats the DNS lookup.
                            upstream = proxy.connector((address, 443), timeout=10)
                            break
                        except OSError:
                            continue
                    if upstream is None:
                        raise OSError('No approved address accepted the connection.')
                    proxy._permitted(url)
                    with proxy._lock:
                        proxy._tunnels[self.connection] = (upstream, url)
                    self.send_response(200, 'Connection Established')
                    self.end_headers()
                    self.wfile.flush()
                    self.connection.settimeout(None)
                    upstream.settimeout(None)
                    while not proxy._closed.is_set():
                        proxy._permitted(url)
                        readable, _, exceptional = select.select([self.connection, upstream], [],
                                                                  [self.connection, upstream], .1)
                        if exceptional:
                            break
                        for source in readable:
                            data = source.recv(65536)
                            if not data:
                                return
                            (upstream if source is self.connection else self.connection).sendall(data)
                except (OSError, ValueError, PermissionError):
                    if host:
                        proxy.blocked(host)
                    if upstream is None:
                        try:
                            self._reply(403)
                        except OSError:
                            pass
                finally:
                    with proxy._lock:
                        proxy._tunnels.pop(self.connection, None)
                    if upstream is not None:
                        proxy._shutdown(upstream)
                    self.close_connection = True

            def do_GET(self):
                self._reply(405)  # No cleartext HTTP or absolute-URL bypass.

            do_POST = do_PUT = do_DELETE = do_PATCH = do_HEAD = do_OPTIONS = do_GET

        self.server = _Server(('127.0.0.1', 0), Handler)
        self._thread = threading.Thread(target=self.server.serve_forever, kwargs={'poll_interval': .1},
                                        daemon=True, name='Pandora browser proxy')
        self._watcher = threading.Thread(target=self._watch, daemon=True, name='Pandora browser network guard')
        self._thread.start()
        self._watcher.start()
        return self

    def _permitted_access(self):
        if self._closed.is_set() or self._revoked.is_set():
            raise BrowserNetworkError('Browser network session was revoked.')
        self.require_access()

    @property
    def playwright_proxy(self):
        if self.server is None:
            raise RuntimeError('Start the browser proxy before configuring Chromium.')
        return {'server': f'http://127.0.0.1:{self.server.server_address[1]}',
                'username': self.username, 'password': self.password, 'bypass': '<-loopback>'}

    @staticmethod
    def _shutdown(sock):
        try:
            sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        try:
            sock.close()
        except OSError:
            pass

    def _watch(self):
        while not self._closed.wait(.1):
            with self._lock:
                tunnels = list(self._tunnels.items())
            for downstream, (upstream, url) in tunnels:
                try:
                    self._permitted(url)
                except (ValueError, PermissionError):
                    self.blocked(urlsplit(url).hostname or '')
                    self._shutdown(downstream)
                    self._shutdown(upstream)

    def revoke(self):
        """Immediately close all sockets; no Playwright thread is required."""
        self._revoked.set()
        with self._lock:
            sockets = list(self._tunnels.items())
        for downstream, (upstream, _) in sockets:
            self._shutdown(downstream)
            self._shutdown(upstream)

    def close(self):
        self.revoke()
        self._closed.set()
        if self.server is not None:
            self.server.shutdown()
            self.server.server_close()
            self.server = None
        for thread in (self._thread, self._watcher):
            if thread is not None and thread is not threading.current_thread():
                thread.join(timeout=1)
