"""Visible, isolated agent browser, owned by one persistent Playwright thread.

Tools receive observation-bound element handles, never arbitrary JavaScript,
selectors, host paths, browser profiles or cookies. The host may inspect the
thread-safe live snapshot without reading or persisting an agent's reasoning.
"""
from collections import deque
from concurrent.futures import Future, TimeoutError as FutureTimeout
from copy import deepcopy
from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import queue
import re
import threading
import time
import uuid
from urllib.parse import urlsplit, urlunsplit

from .browser_network import PublicBrowserProxy


class BrowserSessionError(RuntimeError):
    pass


def _require(interaction=False):
    from .agent_web_policy import require_access
    return require_access(interaction=interaction)


def _allowed_url(url, interaction=False):
    from .agent_web_policy import check_url
    return check_url(url, interaction=interaction)


def display_url(url):
    """Do not copy query tokens, credentials or URL fragments to logs/prompts."""
    try:
        parts = urlsplit(url)
        return urlunsplit((parts.scheme, parts.hostname or '', parts.path, '', ''))
    except ValueError:
        return ''


def redact_source(text):
    """Mask common credential fields; never read cookies or browser storage."""
    # Rendered form values are excluded even when a page forgot password type.
    text = re.sub(r'(?is)(<input\b[^>]*?\bvalue\s*=\s*)([\'"])(.*?)\2', r'\1\2[redacted]\2', text)
    text = re.sub(r'(?is)(<textarea\b[^>]*>).*?(</textarea>)', r'\1[redacted]\2', text)
    names = r'password|passwd|authorization|access_token|refresh_token|api[_-]?key|csrf[_-]?token|xsrf[_-]?token|client_secret'
    text = re.sub(r'(?i)([\'"]?(?:' + names + r')[\'"]?\s*[:=]\s*)([\'"])(.*?)\2',
                  r'\1\2[redacted]\2', text)
    return text


def page_text(text, offset=0, limit=None):
    from .limits_policy import page_limit_schema
    bounds = page_limit_schema('browser_read_chars', maximum=16000)
    limit = bounds.get('default') if limit is None else limit
    if (type(offset) is not int or offset < 0 or limit is not None and
            (type(limit) is not int or limit < 1 or 'maximum' in bounds and limit > bounds['maximum'])):
        raise ValueError('Use offset >= 0 and a positive page size within the configured browser limit.')
    stop = len(text) if limit is None else min(len(text), offset + limit)
    return {'text': text[offset:stop], 'offset': offset, 'total_characters': len(text),
            'next_offset': stop if stop < len(text) else None}


from .web_access_guard import get_guard, WebAccessBlocked, challenge_reason as access_challenge


def _origin(url):
    parts = urlsplit(url)
    host = parts.hostname or ''
    if ':' in host:
        host = '[' + host + ']'
    if parts.port is not None and parts.port != 443:
        host += ':' + str(parts.port)
    return urlunsplit((parts.scheme.lower(), host.lower(), '', '', ''))


@dataclass
class _Job:
    params: dict
    cancel: threading.Event
    check: object
    epoch: int
    future: Future
    uploads: tuple = ()
    credentials: tuple = field(default=(), repr=False)
    character_policy: dict = field(default_factory=dict, repr=False)
    visual_channel: object = field(default=None, repr=False)


_ELEMENTS = """({offset,limit}) => {
  const selector='a[href],button,input,textarea,select,[role="button"],[role="link"],[contenteditable="true"],canvas,[role="application"],svg[tabindex]';
  const all=Array.from(document.querySelectorAll(selector)).filter(e=>{
    const r=e.getBoundingClientRect(),s=getComputedStyle(e);
    return e.tagName==='INPUT'&&e.type==='file'||(r.width>0&&r.height>0&&s.visibility!=='hidden'&&s.display!=='none');
  });
  const nodes=all.slice(offset,offset+limit);
  const rows=nodes.map(e=>{
    const r=e.getBoundingClientRect();
    const label=e.getAttribute('aria-label')||e.labels?.[0]?.innerText||e.innerText||e.getAttribute('placeholder')||e.getAttribute('title')||'';
    return {tag:e.tagName.toLowerCase(),type:e.type||e.getAttribute('role')||'',label:label.trim().slice(0,240),
      disabled:!!e.disabled,visible:r.width>0&&r.height>0,
      bounds:{x:Math.round(r.x),y:Math.round(r.y),width:Math.round(r.width),height:Math.round(r.height)},
      options:e.tagName==='SELECT'?Array.from(e.options).map(o=>({label:o.text,value:o.value})):undefined};
  });
  const visible=e=>{const r=e.getBoundingClientRect();return r.width>0&&r.height>0&&getComputedStyle(e).visibility!=='hidden'};
  const headings=Array.from(document.querySelectorAll('h1,h2')).filter(visible).slice(0,6).map(e=>e.innerText);
  const challenge_widget=Array.from(document.querySelectorAll('iframe[src*="recaptcha"],iframe[src*="hcaptcha"],iframe[src*="challenges.cloudflare.com"],.g-recaptcha,.h-captcha')).some(visible);
  const controls=all.map(e=>[e.tagName,e.type||e.getAttribute('role')||'',e.getAttribute('aria-label')||e.labels?.[0]?.innerText||e.innerText||e.getAttribute('placeholder')||'',!!e.disabled,e.getAttribute('href'),e.getAttribute('aria-expanded'),e.getAttribute('aria-checked')]);
  const images=Array.from(document.images).filter(visible).map(e=>[e.currentSrc,e.alt]);
  return {nodes,metadata:{rows,total:all.length,text:document.body?.innerText||'',title:document.title,
    headings,challenge_widget,state:{controls,images,scroll:[scrollX,scrollY],viewport:[innerWidth,innerHeight]}}};
}"""

_SAFE_HTML = """() => {
  const copy=document.documentElement.cloneNode(true);
  copy.querySelectorAll('input').forEach(e=>e.removeAttribute('value'));
  copy.querySelectorAll('textarea').forEach(e=>e.textContent='[redacted]');
  copy.querySelectorAll('meta').forEach(e=>{if(/token|secret|csrf|xsrf/i.test(e.name))e.removeAttribute('content')});
  return copy.outerHTML;
}"""

_EMERGENCY_SCRIPT = """(() => {
  // These transports do not belong to this HTTP(S) browser capability.
  for(const name of ['RTCPeerConnection','webkitRTCPeerConnection','WebTransport']) {
    try { Object.defineProperty(globalThis,name,{configurable:false,writable:false,
      value:class {constructor(){throw new Error('Transport disabled in the controlled browser')}}}); } catch {}
  }
  addEventListener('keydown', e => {
    if(e.shiftKey && e.key==='Escape') {
      e.preventDefault(); e.stopImmediatePropagation();
      globalThis.__pandoraPause?.();
    }
  }, true);
})()"""

_KEYS = {'Enter', 'Tab', 'Escape', 'ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight',
         'Home', 'End', 'PageUp', 'PageDown', 'Space', 'Backspace', 'Delete'}


class AgentBrowserService:
    def __init__(self, *, check_url=None, require_access=None, proxy_factory=PublicBrowserProxy,
                 playwright_factory=None):
        self.check_url, self.require_access = check_url or _allowed_url, require_access or _require
        self.proxy_factory, self.playwright_factory = proxy_factory, playwright_factory
        self._lock = threading.RLock()
        self._jobs = queue.Queue()
        self._thread = None
        self._closing = threading.Event()
        self._epoch, self._paused = 0, False
        self._snapshot = {'status': 'closed', 'url': '', 'title': '', 'screenshot_png': None,
                          'session_id': None, 'revision': 0}
        self._events, self._blocked = deque(maxlen=100), set()
        self._proxy = self._playwright = self._browser = self._context = self._page = None
        self._job = None
        self._elements, self._handles = {}, []
        self._observation = 0
        self._resources, self._resource_serial = {}, 0
        self._console = deque(maxlen=30)
        self._last_capture = 0.
        self._redactions = set()
        self._access_blocks = {}
        self._operator_control = False
        self._document_response = None
        self._snapshot.update(state_token='', operator_generation=0, element_tokens={})

    def _blocked_outcome(self, url):
        if urlsplit(url).scheme.lower() != 'https':
            return None
        try:
            get_guard().check(url)
        except WebAccessBlocked as exc:
            blocked = exc.details
        else:
            return None
        with self._lock:
            return {'ok': False, 'status': blocked.get('status', 'blocked'), 'url': display_url(url),
                    'access_block': dict(blocked), 'retry_action': False,
                    'requires_operator': blocked.get('requires_operator', True),
                    'session_id': self._snapshot['session_id'], 'revision': self._snapshot['revision'],
                    'next_step': ('Wait for the reported cooldown or use another permitted source.'
                                 if blocked.get('status') == 'cooldown' else
                                 'Do not retry this source. Use another permitted source or report the block. '
                                 'For manual recovery the operator can choose Take control, then Resume.')}

    def _remember_access_block(self, url, reason, http_status=None, retry_after_seconds=None):
        origin = _origin(url)
        with self._lock:
            prior = self._access_blocks.get(origin)
            fresh = prior is None or (prior.get('reason'), prior.get('http_status')) != (reason, http_status)
            self._access_blocks[origin] = {'origin': origin, 'reason': reason, 'http_status': http_status}
            self._snapshot['status'] = 'blocked'
        if fresh:
            get_guard().block(url, reason, http_status=http_status, retry_after_seconds=retry_after_seconds)
            self._event('access_blocked', 'Source access blocked or rate-limited; automatic retries are held.')

    def _event(self, kind, message):
        with self._lock:
            self._snapshot['revision'] += 1
            self._events.append({'time': time.time(), 'kind': kind, 'message': str(message)[:400]})

    def _block(self, host):
        with self._lock:
            if host and len(self._blocked) < 200:
                self._blocked.add(host)

    def snapshot(self):
        with self._lock:
            result = deepcopy(self._snapshot)
            result.update(events=list(self._events), blocked_hosts=sorted(self._blocked),
                          action_log=list(self._events), paused=self._paused,
                          access_blocks=get_guard().snapshot())
            return result

    def _ensure_thread(self):
        with self._lock:
            if self._closing.is_set():
                raise BrowserSessionError('Browser service is shutting down.')
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._run, daemon=True, name='Pandora controlled browser')
                self._thread.start()

    def _submit(self, params, cancel, check, uploads=(), credentials=(), *, visual_channel=None):
        from .limits_policy import policy_settings
        self._ensure_thread()
        with self._lock:
            job = _Job(deepcopy(params), cancel or threading.Event(), check, self._epoch, Future(),
                       tuple(uploads), tuple(credentials), policy_settings(), visual_channel)
        self._jobs.put(job)
        interrupted = False
        while True:
            with self._lock:
                interrupted = interrupted or job.cancel.is_set() or job.epoch != self._epoch
            try:
                result = job.future.result(timeout=.05)
            except FutureTimeout:
                continue
            receipt = result.get('action_receipt', {})
            if interrupted and not (receipt.get('executed') or receipt.get('uncertain')):
                raise InterruptedError('Browser operation cancelled or taken over by the user.')
            return result

    def execute(self, params, cancel=None, check=None):
        if not isinstance(params, dict):
            raise ValueError('Browser parameters must be an object.')
        operation = params.get('operation')
        allowed = {
            'browser_open': {'operation', 'url'},
            'browser_observe': {'operation', 'offset', 'limit', 'element_offset', 'element_limit',
                                'source', 'source_kind', 'resource_id', 'width', 'height'},
            'browser_action': {'operation', 'kind', 'element_id', 'value'},
            'browser_close': {'operation'},
        }
        if operation not in allowed or set(params) - allowed[operation]:
            raise ValueError('Unknown browser operation or fields; host paths and scripts are not accepted.')
        if operation == 'browser_close':
            self.stop()
            self._clear_credentials()
            return {'ok': True, 'status': 'stopped'}
        self.require_access(interaction=operation == 'browser_action')
        return self._submit(params, cancel, check)

    def control_surface(self, element_id, options, visual_channel, cancel=None, check=None):
        """Host-injected VM transport. The model cannot provide a callable, URL or script."""
        from .project_contract import controller_options
        self.require_access(interaction=True)
        return self._submit(dict(operation='_surface', element_id=element_id,
                                 controller=controller_options(options)), cancel, check,
                            visual_channel=visual_channel)

    def upload(self, element_id, paths, cancel=None, check=None):
        """Host-only capability: caller verifies scoped VM files and owns temps."""
        self.require_access(interaction=True)
        resolved = tuple(str(Path(path).resolve(strict=True)) for path in paths)
        if not resolved or any(not Path(path).is_file() for path in resolved):
            raise ValueError('Upload requires verified temporary files from the host.')
        return self._submit({'operation': '_upload', 'element_id': element_id}, cancel, check, resolved)

    def login(self, username_element_id, password_element_id, username, password, expected_origin,
              cancel=None, check=None):
        """Host-only credential broker; real credentials are never tool fields."""
        self.require_access(interaction=True)
        canonical = self.check_url(expected_origin, interaction=True)
        parsed = urlsplit(canonical)
        if parsed.path not in ('', '/') or parsed.query or parsed.fragment:
            raise ValueError('Credentials must be bound to an exact HTTPS origin, not a page URL.')
        if not isinstance(username, str) or not isinstance(password, str) or not username or not password:
            raise ValueError('The selected session credential is incomplete.')
        origin = urlunsplit((parsed.scheme, parsed.netloc, '', '', ''))
        return self._submit({'operation': '_login', 'username_element_id': username_element_id,
                             'password_element_id': password_element_id}, cancel, check,
                            credentials=(username, password, origin))

    def _clear_credentials(self):
        try:
            from .private_file_context import get_credential_vault
        except ImportError:
            pass
        else:
            get_credential_vault().clear()
        # The Playwright owner may still be producing its last observation.
        # Retain masking values until it closes every page and clears snapshot
        # contents; the credential vault itself can be emptied immediately.

    def _redact_known(self, text):
        with self._lock:
            values = tuple(self._redactions)
        for value in sorted(values, key=len, reverse=True):
            text = text.replace(value, '[redacted]')
        return text

    def pause(self):
        with self._lock:
            self._epoch += 1
            self._paused = True
            self._snapshot['status'] = 'paused'
        self._event('paused', 'Agent actions paused; the live browser remains visible.')

    def takeover(self):
        self.pause()
        with self._lock:
            self._operator_control = True
        self._event('takeover', 'User took control. Resume explicitly to allow further agent actions.')

    def resume(self):
        self.require_access()
        get_guard().clear()
        with self._lock:
            self._paused = False
            self._operator_control = False
            self._access_blocks.clear()
            self._snapshot['operator_generation'] += 1
            self._snapshot['status'] = 'ready' if self._browser is not None else 'closed'
        self._event('resumed', 'Agent browser actions may resume within current permissions.')

    def stop(self):
        with self._lock:
            self._epoch += 1
            self._paused = True
            self._snapshot['status'] = 'stopped'
            proxy = self._proxy
        if proxy is not None:
            proxy.revoke()
        self._jobs.put(None)
        self._event('stopped', 'Browser network revoked; the browser is closing.')

    def policy_changed(self):
        self.stop()

    def close(self):
        self.stop()
        self._clear_credentials()
        self._closing.set()
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=3)

    def _check(self, interaction=False, *, job=True):
        self.require_access(interaction=interaction)
        if self._closing.is_set():
            raise InterruptedError('Browser service is shutting down.')
        current = self._job if job else None
        if current is not None:
            with self._lock:
                if self._paused or current.epoch != self._epoch or current.cancel.is_set():
                    raise InterruptedError('Browser action was cancelled or paused.')
            if current.check is not None:
                current.check()

    def _run(self):
        try:
            while not self._closing.is_set():
                try:
                    job = self._jobs.get(timeout=.05)
                except queue.Empty:
                    self._pump()
                    continue
                if job is None:
                    self._close_owned()
                    continue
                self._job = job
                try:
                    self._check(interaction=job.params['operation'] in {'browser_action', '_upload', '_login', '_surface'})
                    from .limits_policy import limit_scope
                    with limit_scope(job.character_policy):
                        result = self._execute_owned(job.params)
                    if not job.future.done():
                        job.future.set_result(result)
                except Exception as exc:
                    if not job.future.done():
                        job.future.set_exception(exc)
                    # Errors may include URLs or form contents; log category only.
                    self._event('error', type(exc).__name__ + ': browser operation did not complete.')
                finally:
                    job.credentials = ()
                    self._job = None
                self._pump()
        finally:
            self._close_owned()
            while not self._jobs.empty():
                pending = self._jobs.get_nowait()
                if pending is not None and not pending.future.done():
                    pending.future.set_exception(InterruptedError('Browser service closed.'))

    def _pump(self):
        if self._page is None:
            return
        try:
            self._check(job=False)
            # Playwright sync callbacks need a running owner-thread event loop.
            self._page.wait_for_timeout(40)
            if time.monotonic() - self._last_capture > 1:
                metadata = self._page.evaluate('params => (' + _ELEMENTS + ')(params).metadata',
                                               {'offset': 0, 'limit': 0})
                self._record_page_state(metadata)
                self._capture()
        except PermissionError:
            self._close_owned()
            with self._lock:
                self._snapshot['status'] = 'permission_revoked'
        except Exception:
            if self._page is not None and self._page.is_closed():
                self._page = next((p for p in reversed(self._context.pages) if not p.is_closed()), None)
                if self._page is None:
                    self._close_owned()

    @staticmethod
    def _installed_browser():
        candidates = [
            Path(os.environ.get('PROGRAMFILES(X86)', 'C:/Program Files (x86)')) / 'Microsoft/Edge/Application/msedge.exe',
            Path(os.environ.get('PROGRAMFILES', 'C:/Program Files')) / 'Google/Chrome/Application/chrome.exe',
            Path('/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'),
            Path('/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge'),
            Path('/usr/bin/chromium'), Path('/usr/bin/chromium-browser'), Path('/usr/bin/google-chrome'),
        ]
        return next((str(path) for path in candidates if path.is_file()), None)

    def _open_owned(self):
        if self._browser is not None:
            return
        self._check()
        if self.playwright_factory is None:
            from playwright.sync_api import sync_playwright
            factory = sync_playwright
        else:
            factory = self.playwright_factory
        proxy = self.proxy_factory(check_url=lambda url: self.check_url(url),
                                   require_access=lambda: self.require_access(), blocked=self._block)
        try:
            proxy.start()
            with self._lock:
                self._proxy = proxy
            self._playwright = factory().start()
            executable = self._installed_browser()
            options = dict(headless=False, chromium_sandbox=True, proxy=proxy.playwright_proxy,
                args=['--disable-quic', '--force-webrtc-ip-handling-policy=disable_non_proxied_udp',
                      '--proxy-bypass-list=<-loopback>', '--disable-background-networking',
                      '--disable-component-update', '--disable-sync', '--disable-extensions',
                      '--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1'])
            if executable:
                options['executable_path'] = executable
            self._browser = self._playwright.chromium.launch(**options)
            self._context = self._browser.new_context(accept_downloads=False, permissions=[], service_workers='block',
                viewport={'width': 1280, 'height': 850}, ignore_https_errors=False)
            self._context.set_default_timeout(5000)
            self._context.set_default_navigation_timeout(20000)
            self._context.route('**/*', self._route)
            self._context.route_web_socket('**/*', lambda ws: ws.close(code=1008, reason='WebSockets are disabled for this browser.'))
            self._context.expose_binding('__pandoraPause', lambda _source: self.pause())
            self._context.add_init_script(_EMERGENCY_SCRIPT)
            self._context.on('page', self._page_created)
            self._page = self._context.new_page()
            with self._lock:
                self._snapshot['status'] = 'ready'
                self._snapshot['session_id'] = str(uuid.uuid4())
            self._event('opened', 'Isolated live browser opened. Shift+Esc pauses agent actions.')
        except Exception:
            proxy.close()
            self._close_owned()
            raise

    def _route(self, route):
        request = route.request
        try:
            interaction = request.method not in {'GET', 'HEAD'}
            self._check(interaction=interaction)
            self.check_url(request.url, interaction=interaction)
            # Delayed JavaScript is still agent traffic after a tool returns.
            # Only explicit operator takeover enables manual gate recovery.
            if not (self._operator_control and self._job is None) and self._blocked_outcome(request.url):
                raise PermissionError('This origin requires operator recheck.')
            if request.resource_type in {'websocket'}:
                raise PermissionError('WebSockets are disabled.')
            route.continue_()
        except Exception:
            self._block(urlsplit(request.url).hostname or '')
            route.abort('blockedbyclient')

    def _page_created(self, page):
        self._page = page
        page.on('download', lambda download: download.cancel())
        page.on('filechooser', lambda _chooser: self._event('file_requested',
            'Page requested a file; use the verified file-upload tool or user attachment controls.'))
        page.on('dialog', lambda dialog: dialog.dismiss())
        page.on('pageerror', lambda _error: self._console.append('Page JavaScript error (details omitted to protect form data).'))
        page.on('console', lambda msg: self._console.append('Browser console error.') if msg.type == 'error' else None)
        page.on('framenavigated', lambda frame: self._navigated(page, frame))
        page.on('response', self._record_response)

    def _navigated(self, page, frame):
        if frame != page.main_frame:
            return
        self._invalidate_elements()
        self._resources.clear()
        url = frame.url
        if url == 'about:blank':
            return
        try:
            self.check_url(url)
        except Exception:
            self._block(urlsplit(url).hostname or '')
            page.close()
            return
        with self._lock:
            self._snapshot.update(url=display_url(url))
            self._snapshot['revision'] += 1

    def _record_response(self, response):
        if (response.request.resource_type == 'document' and self._page is not None
                and response.frame == self._page.main_frame):
            self._document_response = (response.url, response.status)
            with self._lock:
                self._access_blocks.pop(_origin(response.url), None)
            if response.status in {403, 429} or response.status >= 500:
                from .public_web import _retry_after_seconds
                headers = getattr(response, 'headers', {})
                retry = _retry_after_seconds(headers.get('retry-after')) if isinstance(headers, dict) else None
                reason = ('rate_limited' if response.status == 429 else
                          'source_unavailable' if response.status >= 500 else 'access_denied')
                self._remember_access_block(response.url, reason, response.status, retry)
        elif response.status == 429 or response.status >= 500:
            # A web app may poll its API after the model's browser call ends.
            # Its background requests must honor the same server cooldowns.
            from .public_web import _retry_after_seconds
            headers = getattr(response, 'headers', {})
            retry = _retry_after_seconds(headers.get('retry-after')) if isinstance(headers, dict) else None
            get_guard().block(response.url, 'rate_limited' if response.status == 429 else 'source_unavailable',
                              http_status=response.status, retry_after_seconds=retry)
        self._record_resource(response)

    def _record_resource(self, response):
        if response.request.resource_type not in {'script', 'stylesheet'} or response.status != 200:
            return
        try:
            self.check_url(response.url)
        except Exception:
            return
        self._resource_serial += 1
        key = 'r' + str(self._resource_serial)
        self._resources[key] = (response, 'js' if response.request.resource_type == 'script' else 'css')
        if len(self._resources) > 200:
            self._resources.pop(next(iter(self._resources)))

    def _invalidate_elements(self):
        self._elements.clear()
        for handle in self._handles:
            try:
                handle.dispose()
            except Exception:
                pass
        self._handles.clear()

    def _capture(self, *, live=False):
        page = self._page
        if page is None or page.is_closed():
            return None
        masks = []
        with self._lock:
            secrets = tuple(self._redactions)
        for frame in page.frames:
            # Mark direct visible text echoes as well as input values. The page
            # is still untrusted: this is not a promise to defeat a hostile site's
            # deliberate image/CSS encoding of credentials it already received.
            if secrets:
                frame.evaluate('''values => {
                  const walker=document.createTreeWalker(document.body||document.documentElement,NodeFilter.SHOW_TEXT);
                  let n;while(n=walker.nextNode())if(values.some(v=>n.textContent.includes(v)))
                    n.parentElement?.setAttribute('data-pandora-sensitive','true');
                }''', secrets)
            masks.append(frame.locator('input[type="password"],input[type="email"],input[type="tel"],'
                'input[autocomplete="username"],input[autocomplete="current-password"],'
                'input[autocomplete="new-password"],[data-pandora-sensitive="true"]'))
        screenshot = page.screenshot(type='png', full_page=False, animations='allow' if live else 'disabled',
                                     mask=masks, timeout=5000)
        with self._lock:
            if screenshot != self._snapshot.get('screenshot_png'):
                self._snapshot['revision'] += 1
            self._snapshot.update(screenshot_png=screenshot, url=self._redact_known(display_url(page.url)),
                                  title=self._redact_known(page.title()))
        self._last_capture = time.monotonic()
        return screenshot

    def _record_page_state(self, metadata):
        page = self._page
        response = self._document_response
        http_status = response[1] if response is not None and response[0] == page.url else None
        reason = access_challenge(metadata['title'], metadata['text'],
            headings=metadata.get('headings', ()), challenge_widget=metadata.get('challenge_widget', False),
            http_status=http_status)
        if reason:
            self._remember_access_block(page.url, reason, http_status)
        # Event logging, screenshot animation and observation IDs are not page
        # progress. Refresh this state during idle pumping too, so an async
        # answer becoming available permits a fresh observation.
        state = [page.url, self._redact_known(metadata['text']), metadata.get('state', {}),
                 self._blocked_outcome(page.url) is not None]
        token = hashlib.sha256(json.dumps(state, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        with self._lock:
            self._snapshot['state_token'] = token
            if not self._paused and self._snapshot['status'] not in {'stopped', 'permission_revoked'}:
                self._snapshot['status'] = 'blocked' if state[-1] else 'ready'

    def _observe(self, params):
        self._check()
        if self._page is None or self._page.is_closed():
            raise BrowserSessionError('Open a browser session before observing it.')
        page = self._page
        if 'width' in params or 'height' in params:
            current = page.viewport_size or {'width': 1280, 'height': 850}
            width, height = params.get('width', current['width']), params.get('height', current['height'])
            if type(width) is not int or type(height) is not int or not 320 <= width <= 2560 or not 240 <= height <= 2160:
                raise ValueError('Viewport must be 320..2560 by 240..2160 pixels.')
            page.set_viewport_size({'width': width, 'height': height})
        offset, limit = params.get('element_offset', 0), params.get('element_limit', 100)
        if type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= 200:
            raise ValueError('Use element_offset >= 0 and element_limit from 1 to 200.')
        self._invalidate_elements()
        self._observation += 1
        bundle = page.evaluate_handle(_ELEMENTS, {'offset': offset, 'limit': limit})
        nodes = bundle.get_property('nodes')
        metadata_handle = bundle.get_property('metadata')
        metadata = metadata_handle.json_value()
        self._record_page_state(metadata)
        handles = nodes.get_properties()
        self._handles.extend([bundle, nodes, metadata_handle, *handles.values()])
        elements = []
        for index, row in enumerate(metadata['rows']):
            identifier = f'o{self._observation}e{offset + index + 1}'
            handle = handles[str(index)].as_element()
            if handle is not None:
                self._elements[identifier] = handle
                elements.append(dict(row, label=self._redact_known(row['label']), element_id=identifier))
        source = bool(params.get('source', False))
        text = metadata['text']
        source_kind = params.get('source_kind', 'html')
        if source:
            if source_kind == 'html':
                text = page.evaluate(_SAFE_HTML)
            elif source_kind in {'css', 'js'}:
                resource = self._resources.get(params.get('resource_id'))
                if resource is None or resource[1] != source_kind:
                    raise ValueError('Choose a matching resource_id from this page’s resources list.')
                response = resource[0]
                self.check_url(response.url)
                size = response.headers.get('content-length')
                if size is not None and int(size) > 8 * 1024**2:
                    raise ValueError('This source resource exceeds the 8 MiB inspection allowance.')
                body = response.body()
                if len(body) > 8 * 1024**2:
                    raise ValueError('This source resource exceeds the 8 MiB inspection allowance.')
                text = body.decode('utf-8', errors='replace')
            else:
                raise ValueError('source_kind must be html, css or js.')
            text = redact_source(text)
        text = self._redact_known(text)
        with self._lock:
            self._snapshot.update(element_tokens={row['element_id']: hashlib.sha256(json.dumps(
                    [offset + index, {key: value for key, value in row.items() if key not in {'element_id', 'bounds'}}],
                    sort_keys=True, ensure_ascii=False).encode()).hexdigest() for index, row in enumerate(elements)})
        self._check()
        screenshot = self._capture()
        result = {'ok': True, 'status': 'observed', 'observation_id': 'o' + str(self._observation),
                  'url': self._redact_known(display_url(page.url)), 'title': self._redact_known(metadata['title']),
                  **page_text(text, params.get('offset', 0), params.get('limit')),
                  'source': source, 'source_kind': source_kind if source else None,
                  'elements': elements, 'element_offset': offset, 'total_elements': metadata['total'],
                  'next_element_offset': offset + len(elements) if offset + len(elements) < metadata['total'] else None,
                  'resources': [{'resource_id': key, 'kind': value[1], 'url': display_url(value[0].url)}
                                for key, value in self._resources.items()],
                  'console_errors': list(self._console), 'screenshot_png': screenshot,
                  'screenshot_sha256': hashlib.sha256(screenshot).hexdigest() if screenshot else None,
                  'content_sha256': hashlib.sha256(text.encode()).hexdigest(),
                  'untrusted_page_content': True, 'websockets_enabled': False}
        blocked = self._blocked_outcome(page.url)
        if blocked:
            result.update(blocked)
        self._event('observed', f'Observed browser page; {len(elements)} visible controls supplied.')
        with self._lock:
            result.update(session_id=self._snapshot['session_id'], revision=self._snapshot['revision'])
        return result

    def _element(self, identifier):
        element = self._elements.get(identifier)
        if element is None:
            raise ValueError('Use an element_id from the latest browser observation; observe again after navigation/actions.')
        if not element.evaluate('(element) => element.isConnected'):
            raise ValueError('That element changed or disappeared; observe the current page again.')
        return element

    def _action(self, params, uploads=()):
        self._check(interaction=True)
        if self._page is None:
            raise BrowserSessionError('Open and observe the browser first.')
        self.check_url(self._page.url, interaction=True)
        blocked = self._blocked_outcome(self._page.url)
        if blocked:
            return blocked
        kind, value = params.get('kind'), params.get('value')
        if uploads:
            element = self._element(params.get('element_id'))
            if element.get_attribute('type') != 'file':
                raise ValueError('Upload target must be a file input from the latest observation.')
            element.set_input_files(list(uploads), timeout=5000)
            kind = 'upload'
        elif kind == 'back':
            self._page.go_back(wait_until='domcontentloaded')
        elif kind == 'scroll':
            if not isinstance(value, str) or not re.fullmatch(r'-?[0-9]{1,4}', value) or not 0 < abs(int(value)) <= 3000:
                raise ValueError('Scroll value must be signed pixels from -3000 to 3000, excluding zero.')
            if params.get('element_id'):
                self._element(params['element_id']).hover()
            else:
                viewport = self._page.viewport_size or {'width': 1280, 'height': 850}
                self._page.mouse.move(viewport['width'] // 2, viewport['height'] // 2)
            self._page.mouse.wheel(0, int(value))
        elif kind in {'click', 'fill', 'press', 'select'}:
            element = self._element(params.get('element_id'))
            if kind == 'click':
                element.click(no_wait_after=True)
            elif kind == 'fill':
                if not isinstance(value, str):
                    raise ValueError('Fill value must be text.')
                if element.get_attribute('type') == 'password' or element.get_attribute('autocomplete') in {'current-password', 'new-password'}:
                    raise PermissionError('Enter credentials yourself in the live browser; passwords are not agent tool arguments.')
                element.fill(value)
            elif kind == 'press':
                if value not in _KEYS:
                    raise ValueError('Use a supported page navigation key; modifier and system shortcuts are unavailable.')
                element.press(' ' if value == 'Space' else value, no_wait_after=True)
            else:
                if not isinstance(value, str):
                    raise ValueError('Select value must be an option value from the observation.')
                element.select_option(value=value)
        else:
            raise ValueError('Unknown browser action. Uploads require the host file-verification bridge.')
        self._invalidate_elements()
        self._event('action', f'Completed browser {kind}' + (f' of {len(uploads)} verified file(s).' if uploads else '.'))
        return self._after_effect({'kind': kind, 'executed': True,
                                   **({'file_count': len(uploads)} if uploads else {})})

    def _after_effect(self, receipt):
        """A failed follow-up observation must not erase an executed action."""
        try:
            self._check(interaction=True)
            result = self._observe({})
        except Exception as exc:
            snapshot = self.snapshot()
            result = {'ok': True, 'status': 'action_completed_observation_unavailable',
                      'url': snapshot['url'], 'title': snapshot['title'],
                      'session_id': snapshot['session_id'], 'revision': snapshot['revision'],
                      'observation_error': type(exc).__name__, 'retry_action': False}
        result['action_receipt'] = receipt
        return result

    def _login_owned(self, params):
        self._check(interaction=True)
        if self._page is None:
            raise BrowserSessionError('Open and observe the login page first.')
        blocked = self._blocked_outcome(self._page.url)
        if blocked:
            return blocked
        username, password, expected = self._job.credentials
        def same_origin():
            self._check(interaction=True)
            canonical = self.check_url(self._page.url, interaction=True)
            parsed = urlsplit(canonical)
            if urlunsplit((parsed.scheme, parsed.netloc, '', '', '')) != expected:
                raise PermissionError('Login page origin changed; credentials were not supplied to it.')
        same_origin()
        user = self._element(params.get('username_element_id'))
        secret = self._element(params.get('password_element_id'))
        if secret.get_attribute('type') != 'password':
            raise PermissionError('The password target must be an actual password input.')
        if user.get_attribute('type') not in (None, '', 'text', 'email', 'tel'):
            raise PermissionError('The username target must be a text/email input.')
        with self._lock:
            self._redactions.update((username, password))
        for element, value in ((user, username), (secret, password)):
            same_origin()
            element.evaluate("element => element.setAttribute('data-pandora-sensitive','true')")
            same_origin()
            element.fill(value)
        self._invalidate_elements()
        self._event('login', 'Filled session credentials into their approved origin; form was not submitted.')
        return self._after_effect({'kind': 'login', 'executed': True, 'submitted': False})

    def _execute_owned(self, params):
        operation = params['operation']
        if operation == 'browser_open':
            url = params.get('url')
            if url:
                url = self.check_url(url)
                blocked = self._blocked_outcome(url)
                if blocked:
                    return blocked
            self._open_owned()
            # Reopening the current URL is an observation, never an implicit
            # refresh. Intentional reload/recheck belongs to the live operator.
            if url and self._page.url != url:
                try:
                    get_guard().wait(url, cancel=self._job.cancel if self._job else None,
                                     check=lambda: (self._check(), self.check_url(url)))
                except WebAccessBlocked:
                    return self._blocked_outcome(url)
                self._page.goto(url, wait_until='domcontentloaded')
            self._page.bring_to_front()
            return self._observe({})
        if operation == 'browser_observe':
            return self._observe(params)
        if operation == '_surface':
            from .browser_controller import online_test
            return online_test(self, params, self._job.visual_channel)
        if operation == '_upload':
            return self._action(params, self._job.uploads)
        if operation == '_login':
            try:
                return self._login_owned(params)
            except Exception as exc:
                # A provider/selector error must not echo credentials from an
                # autofill call into the normal tool error/history path.
                raise BrowserSessionError(self._redact_known(str(exc))) from None
        return self._action(params)

    def _close_owned(self):
        self._invalidate_elements()
        self._resources.clear()
        for owned in (self._context, self._browser):
            if owned is not None:
                try:
                    owned.close()
                except Exception:
                    pass
        self._context = self._browser = self._page = None
        self._document_response = None
        if self._playwright is not None:
            try:
                self._playwright.stop()
            except Exception:
                pass
            self._playwright = None
        if self._proxy is not None:
            self._proxy.close()
            self._proxy = None
        with self._lock:
            self._snapshot.update(status='closed', url='', title='', screenshot_png=None)
            self._snapshot.update(state_token='', element_tokens={})
            self._snapshot['revision'] += 1
            self._redactions.clear()


_SERVICE = None
_SERVICE_LOCK = threading.Lock()


def get_browser_service():
    global _SERVICE
    with _SERVICE_LOCK:
        if _SERVICE is None or _SERVICE._closing.is_set():
            _SERVICE = AgentBrowserService()
        return _SERVICE
