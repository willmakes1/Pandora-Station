"""Use the native visual loop with Playwright. No script executes on the host.

Local previews can record and replay actions. Online targets are individual
observed surfaces. Online pixels and action streams are never saved here.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from contextlib import contextmanager, nullcontext
import hashlib
import io
import json
import subprocess
import time
import uuid
from urllib.parse import urlsplit

from .project_contract import MAX_TEST_STEPS, controller_options
from .project_display import WIDTH, HEIGHT, validate_actions
from .project_exercise import MAX_TRACE, _drive

_KEYS = dict(left='ArrowLeft', right='ArrowRight', up='ArrowUp', down='ArrowDown',
             enter='Enter', **{'return': 'Enter'}, space='Space', escape='Escape', esc='Escape',
             pageup='PageUp', pagedown='PageDown', home='Home', end='End')
_LOCAL_KEYS = dict(_KEYS, tab='Tab', backspace='Backspace', delete='Delete',
                   **{k: k for k in 'abcdefghijklmnopqrstuvwxyz0123456789'})


@contextmanager
def controller_pipe(remote, session, options, check):
    """One worker per run. Closing the pipe revokes the controller's frame feed."""
    request = dict(op='browser_controller', session_id=session, controller=options)
    check()
    with subprocess.Popen(remote.argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                          creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0)) as proc:
        pool = ThreadPoolExecutor(max_workers=1)
        pending = None
        def transfer(data):
            proc.stdin.write(data)
            proc.stdin.flush()
            return proc.stdout.readline(32769)

        def exchange(data):
            nonlocal pending
            check()
            pending = pool.submit(transfer, data)
            end = time.monotonic() + 20
            while True:
                try:
                    raw = pending.result(timeout=.2)
                    break
                except FutureTimeout:
                    check()
                    if time.monotonic() >= end:
                        raise TimeoutError('The VM controller stopped responding.')
            check()
            if not raw.endswith(b'\n') or len(raw) > 32768:
                raise RuntimeError('Incomplete VM controller response.')
            answer = json.loads(raw)
            if not isinstance(answer, dict):
                raise ValueError('Invalid controller response.')
            if answer.get('ok') is False:
                raise ValueError(str(answer.get('error', 'VM controller rejected the request.'))[:280])
            return answer

        def decide(png, _meta):
            return exchange(len(png).to_bytes(4, 'big') + png)['decision']

        try:
            if exchange(json.dumps(request).encode() + b'\n') != {'ready': True}:
                raise ValueError('Update the VM visual tools before using a browser controller.')
            yield decide
        finally:
            if pending is None or pending.done():
                try:
                    proc.stdin.close()
                    proc.wait(timeout=2)
                except (OSError, subprocess.TimeoutExpired):
                    pass
            if proc.poll() is None:
                # Interrupt even a blocked pipe write. Normal EOF lets the guest clean up first.
                proc.kill()
            pool.shutdown(wait=True)
            proc.wait()


def _image(png, crop=None):
    """Return a bounded BGR-compatible PNG plus a CSS coordinate transform."""
    from PIL import Image
    with Image.open(io.BytesIO(png)) as im:
        x = y = 0
        w, h = im.size
        if crop:
            x, y, w, h = crop
            if x < 0 or y < 0 or x+w > im.width or y+h > im.height or min(w,h) < 1:
                raise ValueError('The target must be visible in the viewport.')
            im = im.crop((x, y, x+w, y+h))
        if crop or w > WIDTH or h > HEIGHT:
            im.thumbnail((WIDTH, HEIGHT), Image.Resampling.BILINEAR)
            buf = io.BytesIO()
            im.save(buf, format='PNG', compress_level=1)
            png = buf.getvalue()
        return png, (x, y, w/im.width, h/im.height, im.width, im.height)


def _wait(page, delay, guard):
    while delay > 0:
        guard()
        part = min(delay, 50)
        page.wait_for_timeout(part)
        delay -= part


def _send(page, actions, transform, guard, online):
    """Preflight the entire batch. Every down event gets a matching release."""
    x, y, sx, sy, width, height = transform
    def point(ax, ay):
        if not 0 <= ax < width or not 0 <= ay < height:
            raise ValueError('Use coordinates inside the current controller frame.')
        return x + int((ax+.5)*sx), y + int((ay+.5)*sy)
    keys = _KEYS if online else _LOCAL_KEYS
    for a in actions:
        if a.get('button', 1) != 1 or (a['type'] == 'key' and a['key'].lower() not in keys):
            raise ValueError('Unsupported browser key or mouse button. Use navigation keys or left button.')
        if 'x' in a:
            point(a['x'], a['y'])
        if a['type'] == 'drag':
            point(a['to_x'], a['to_y'])
        if online and a['type'] == 'scroll':
            raise ValueError('Use a separate observed scroll action on a live site.')
    for a in actions:
        kind, ms = a['type'], a.get('duration_ms', 0)
        guard()
        if kind == 'wait':
            _wait(page, ms, guard)
        elif kind == 'key':
            key = keys[a['key'].lower()]
            guard(key=True)
            page.keyboard.down(key)
            try:
                _wait(page, ms, guard)
            finally:
                page.keyboard.up(key)
        else:
            if 'x' in a:
                start = point(a['x'], a['y'])
                guard(point=start)
                page.mouse.move(*start)
            if kind in ('click', 'drag'):
                guard(point=start)
                page.mouse.down()
                try:
                    if kind == 'drag':
                        end = point(a['to_x'], a['to_y'])
                        parts = min(30, max(1, ms // 16))
                        for i in range(1, parts + 1):
                            here = tuple(round(p+(q-p)*i/parts) for p,q in zip(start,end))
                            guard(point=here)
                            page.mouse.move(*here)
                            _wait(page, ms/parts, guard)
                        guard(point=end)
                    else:
                        _wait(page, ms, guard)
                        guard(point=start)
                finally:
                    page.mouse.up()
            elif kind == 'scroll':
                guard()
                page.mouse.wheel(0, -100*a['delta'])


def _exercise(page, settings, check, guard, capture, *, pipe, replay=None, online=False):
    test = dict(id=str(uuid.uuid4()), steps=0, inputs=0, executed=0, metrics={}, seed=settings['seed'],
                controller_sha256=settings['expected_sha256'])
    transform = None
    def sample(_transport, _epoch, actions):
        nonlocal transform
        guard()
        if actions:
            _send(page, actions, transform, guard, online)
        guard()
        png, transform = capture()
        guard()
        return png

    def bounded(decide):
        def step(frame, meta):
            result = decide(frame, meta)
            if isinstance(result, dict) and isinstance(result.get('boxes'), list):
                for box in result['boxes']:
                    if (isinstance(box, list) and len(box) == 4 and all(type(n) is int for n in box)
                            and (box[0]+box[2] > transform[4] or box[1]+box[3] > transform[5])):
                        raise ValueError('Box outside the browser controller frame.')
            return result
        return step

    with pipe as decide:
        batches, selected = _drive(None, 0, test, sample, settings['steps'], settings['fps'], check,
                                   decide=bounded(decide), replay=replay)
    return test, batches, selected


def _save(files, session, content, name, cancel, check, upload):
    digest = hashlib.sha256(content).hexdigest()
    item = dict(sha256=digest, bytes=len(content))
    if upload:
        out = files.upload(session, io.BytesIO(content), name=name, size=len(content),
                           sha256=digest, request_id=str(uuid.uuid4()), cancel=cancel, check=check)
        item.update(path=out['path'], area='data')
    return item


def _load_trace(files, session, ref, scope):
    size, raw = files.read(session, 'data', ref['path'], maximum=MAX_TRACE+65536)
    if size != len(raw) or size > MAX_TRACE+65536 or hashlib.sha256(raw).hexdigest() != ref['sha256']:
        raise ValueError('Local browser trace changed or exceeds the replay limit.')
    trace = json.loads(raw)
    if (not isinstance(trace, dict) or trace.get('scope') != scope
            or any(not isinstance(trace.get(k), str) or len(trace[k]) != 64
                   or any(c not in '0123456789abcdef' for c in trace[k]) for k in ('first','last'))):
        raise ValueError('Use the original local entry, viewport and selector setup for this replay.')
    options = controller_options(trace.get('controller'))
    batches, marks = trace.get('batches'), trace.get('marks')
    if (not isinstance(batches, list) or not 0 < len(batches) <= options['steps'] <= MAX_TEST_STEPS
            or not isinstance(marks, list) or len(marks) > 4
            or not all(type(i) is int and 0 <= i <= len(batches) for i in marks)):
        raise ValueError('Invalid replay window.')
    for batch in batches:
        if (not isinstance(batch, dict) or type(batch.get('delay_ms')) is not int
                or not 0 <= batch['delay_ms'] <= 30000):
            raise ValueError('Invalid replay interval.')
        validate_actions(batch.get('actions'))
    return dict(options, steps=len(batches)), trace


def local_test(page, params, files, session, cancel, check, upload):
    url = page.url
    scope = dict(entry=params['path'], area=params.get('area','work'), viewport=page.viewport_size,
                 setup=hashlib.sha256(json.dumps(params.get('checks',[]), sort_keys=True).encode()).hexdigest())
    def guard(**_):
        check()
        if cancel.is_set():
            raise InterruptedError('Local preview stopped.')
        if page.is_closed() or page.url != url or urlsplit(url).scheme != 'http':
            raise ValueError('Local preview changed. Inspect its new entry before continuing.')

    def capture():
        return _image(page.screenshot(type='png', scale='css', animations='allow', timeout=5000))

    if 'replay' in params:
        options, replay = _load_trace(files, session, params['replay'], scope)
        pipe = nullcontext()
    else:
        options, replay = controller_options(params['controller']), None
        pipe = controller_pipe(files.remote, session, options, guard)
    test, batches, selected = _exercise(page, options, guard, guard, capture, pipe=pipe, replay=replay)
    test['frames'] = [dict(_save(files, session, png, 'browser-frame.png', cancel, check, upload), **meta)
                      for png,meta in selected.values()]
    if replay:
        test['same_pixels'] = [hashlib.sha256(selected[i][0]).hexdigest() == replay[key]
                               for i, key in ((0, 'first'), (max(selected), 'last'))]
    elif batches and test['status'] in ('observed','window_end'):
        raw = json.dumps(dict(scope=scope, controller=options, batches=batches, marks=list(selected),
                              first=test['frames'][0]['sha256'], last=test['frames'][-1]['sha256']),
                         separators=(',', ':')).encode()
        item = _save(files, session, raw, 'browser-trace.json', cancel, check, upload)
        if upload:
            test['replay'] = {key:item[key] for key in ('path','sha256')}
    return test


# Re-inspect the original handle, never an arbitrary selector from the script.
# Text fields, embedded documents and controls inside an app stay on DOM tools.
_SURFACE = """(el, {point,key}) => {
    const deny='input,textarea,select,button,a[href],iframe,object,embed,[contenteditable]:not([contenteditable=false]),[role=button],[role=link],[data-pandora-sensitive]';
    if (!el.isConnected || !el.matches('canvas,svg[tabindex],[role=application]') ||
        el.closest(deny) || el.querySelector(deny) || el.shadowRoot || el.closest('[inert],[aria-disabled=true]')) return null;
    const r=el.getBoundingClientRect(), x=Math.ceil(r.x), y=Math.ceil(r.y),
          w=Math.floor(r.right)-x, h=Math.floor(r.bottom)-y;
    if(x<0||y<0||w<1||h<1||x+w>innerWidth||y+h>innerHeight) return null;
    const hits=(a,b)=>{const target=document.elementFromPoint(a,b);
        return !!target && el.contains(target) && !target.closest(deny)};
    if (!hits(x+(w>>1),y+(h>>1)) || (point && !hits(...point))) return null;
    if (key && document.activeElement!==el) return null;
    const challenge_widget=Array.from(document.querySelectorAll('iframe[src*="recaptcha"],iframe[src*="hcaptcha"],iframe[src*="challenges.cloudflare.com"],.g-recaptcha,.h-captcha'))
        .some(t=>t.getClientRects().length>0 && getComputedStyle(t).visibility!=='hidden');
    return {rect:[x,y,w,h], title:document.title, challenge_widget,
            headings:Array.from(document.querySelectorAll('h1,h2')).slice(0,6).map(t=>t.innerText),
            text:(document.body?.innerText||'').slice(0,8100)};
}"""


def online_test(service, params, channel):
    """A live session can only act on one current, operator-permitted surface."""
    from .web_access_guard import challenge_reason
    service._check(interaction=True)
    page = service._page
    if page is None or page.is_closed():
        raise ValueError('Observe a visible canvas or interactive surface first.')
    url = page.url
    service.check_url(url, interaction=True)
    if blocked := service._blocked_outcome(url):
        return blocked
    target = params['element_id']
    element = service._element(target)
    if element.owner_frame() != page.main_frame:
        raise ValueError('Observe the current top-level page before selecting its surface.')
    rect = None
    attempts = 0

    def check():
        service._check(interaction=True)
        if (page is not service._page or page.is_closed() or page.url != url
                or service._elements.get(target) is not element):
            raise InterruptedError('The observed page changed.')
        service.check_url(url, interaction=True)
        if service._blocked_outcome(url):
            raise PermissionError('The site requires operator review.')

    def guard(*, key=False, point=None):
        nonlocal rect, attempts
        check()
        info = element.evaluate(_SURFACE, dict(key=key, point=point))
        if not info or (rect is not None and info['rect'] != rect):
            raise ValueError('Use a fully visible, unobstructed surface. Keys require focus on that element.')
        rect = info.pop('rect')
        reason = challenge_reason(**info)
        if reason:
            service._remember_access_block(url, reason)
            raise PermissionError('Site requires operator review.')
        check()
        if key or point is not None:
            attempts += 1

    def capture():
        return _image(service._capture(live=True), rect)

    guard()
    options = params['controller']
    service._event('action', 'Running a visual controller. Shift+Esc pauses input.')
    try:
        test, _, _ = _exercise(page, options, check, guard, capture,
                               pipe=channel(options, check), online=True)
        check()
    except Exception as exc:
        service._invalidate_elements()
        service._event('paused', 'Controller stopped. Observe the current page before further input.')
        # Exclude page contents, script exceptions, secret echoes and URLs from error receipts.
        return dict(ok=False, status='controller_interrupted', retry_action=False, uncertain=bool(attempts),
                    error=type(exc).__name__, action_receipt=dict(kind='controller', executed=False,
                    uncertain=bool(attempts)), next_step='Observe again. Check access, target focus and controller file. Do not retry blindly.')
    service._invalidate_elements()
    service._event('action', 'Visual controller finished.')
    receipt = dict(kind='controller', executed=test['inputs'] > 0, inputs=test['inputs'])
    result = service._after_effect(receipt)
    result.update(test=test, retry_action=False)
    if test['status'] in ('failed', 'uncertain'):
        result.update(ok=False, status='controller_' + test['status'])
    return result
