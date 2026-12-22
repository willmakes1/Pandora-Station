"""Isolated local-page testing of VM files using the installed browser.

Only the tokenized local preview origin is reachable; no user browser profile,
credentials, arbitrary JavaScript tool argument or public browsing is exposed.
"""
import hashlib
import io
import threading
import uuid
from urllib.parse import urlsplit

from .vm_file_client import site_preview


class ObservedFiles:
    def __init__(self, files):
        self.files = files
        self.evidence = {}
        self.lock = threading.Lock()

    def copy(self, session, area, path, target, maximum):
        digest = hashlib.sha256()
        class Stream:
            def start(self, size, transferred):
                if size > 64*1024**2: raise ValueError('Preview asset exceeds 64 MiB; use a smaller web preview.')
                if hasattr(target,'start'): target.start(size,transferred)
            def write(self, chunk): digest.update(chunk); return target.write(chunk)
        size = self.files.copy(session,area,path,Stream(),maximum)
        with self.lock: self.evidence[path] = {'area':area,'path':path,'bytes':size,'sha256':digest.hexdigest()}
        return size


def browser_test(params, *, files, session_id, cancel, check, upload=True):
    from playwright.sync_api import sync_playwright
    from .agent_browser import AgentBrowserService, _EMERGENCY_SCRIPT
    observed = ObservedFiles(files)
    errors, blocked, failed, steps = [], [], [], []
    def add(target, value):
        if len(target)<80: target.append(str(value)[:600])
    area = params.get('area','work')
    check()
    if cancel.is_set(): raise InterruptedError('Browser check cancelled.')
    with site_preview(observed,session_id,area,params['path']) as url, sync_playwright() as pw:
        executable = AgentBrowserService._installed_browser()
        if executable is None: raise RuntimeError('No installed browser found; no browser is downloaded during execution.')
        browser = pw.chromium.launch(executable_path=executable,headless=True,chromium_sandbox=True,
            args=['--disable-background-networking','--disable-component-update','--disable-sync',
                  '--disable-quic','--force-webrtc-ip-handling-policy=disable_non_proxied_udp',
                  '--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1'])
        try:
            context = browser.new_context(viewport={'width':params.get('width',1280),'height':params.get('height',800)},
                accept_downloads=False, service_workers='block', permissions=[])
            origin = urlsplit(url).netloc
            def route(request):
                parsed = urlsplit(request.request.url)
                if parsed.scheme=='http' and parsed.netloc==origin and request.request.method in {'GET','HEAD'}:
                    request.continue_()
                else:
                    add(blocked,parsed.scheme+'://'+parsed.netloc+parsed.path);request.abort()
            context.route('**/*',route)
            context.route_web_socket('**/*',lambda ws: ws.close())
            context.add_init_script(_EMERGENCY_SCRIPT)
            page=context.new_page();page.set_default_timeout(5000);page.set_default_navigation_timeout(15000)
            page.on('pageerror',lambda error:add(errors,error))
            page.on('console',lambda msg:add(errors,msg.text) if msg.type=='error' else None)
            page.on('response',lambda r:add(failed,str(r.status)+' '+urlsplit(r.url).path.split('/',2)[-1]) if r.status>=400 and not r.url.endswith('favicon.ico') else None)
            response=page.goto(url,wait_until='load')
            for step in params.get('checks',[]):
                check()
                if cancel.is_set(): raise InterruptedError('Browser check cancelled.')
                row=dict(step,passed=False)
                try:
                    locator=page.locator(step['selector'])
                    if step['action']=='click': locator.click()
                    elif step['action']=='fill': locator.fill(step['value'])
                    elif step['action']=='assert_visible':
                        from playwright.sync_api import expect
                        expect(locator).to_be_visible()
                    elif step['action']=='assert_text':
                        from playwright.sync_api import expect
                        expect(locator).to_contain_text(step['value'])
                    row['passed']=True
                except Exception as exc: row['error']=str(exc)[:800]
                steps.append(row)
                if not row['passed']: break
            test = None
            if ('controller' in params or 'replay' in params) and all(s['passed'] for s in steps):
                if not response or not response.ok or urlsplit(page.url).netloc != origin or blocked:
                    raise ValueError('The local page did not load safely. Check its assets before visual testing.')
                from .browser_controller import local_test
                test = local_test(page, params, files, session_id, cancel, check, upload)
            screenshot=page.screenshot(full_page=False,animations='allow' if test else 'disabled')
            metrics=page.evaluate('''() => ({title:document.title, width:innerWidth, height:innerHeight,
                horizontal_overflow:document.documentElement.scrollWidth>innerWidth+1,
                images:Array.from(document.images).map(i=>({src:i.getAttribute('src'),loaded:i.complete&&i.naturalWidth>0}))})''')
            passed=bool(response and response.ok and all(s['passed'] for s in steps) and len(steps)==len(params.get('checks',[]))
                and (not test or test['status'] in ('observed','replayed'))
                and not errors and not blocked and not failed and not metrics['horizontal_overflow'] and all(i['loaded'] for i in metrics['images']))
        finally: browser.close()
    check()
    digest=hashlib.sha256(screenshot).hexdigest()
    artifact={'sha256':digest,'bytes':len(screenshot),'format':'png','viewport_only':True}
    if upload:
        imported=files.upload(session_id,io.BytesIO(screenshot),name='browser-preview.png',size=len(screenshot),
                              sha256=digest,request_id=str(uuid.uuid4()),cancel=cancel,check=check)
        artifact.update(path=imported['path'],area='data')
    return {'operation':'browser_test','ok':True,'passed':passed,'scope':'actual_local_browser_check',
            **({'test':test} if test else {}),
            'area':area,'path':params['path'],'browser_executed':True,'checks':steps,'console_errors':errors,
            'blocked_requests':blocked,'failed_resources':failed,'page':metrics,'screenshot':artifact,
            'evidence':list(observed.evidence.values()),'correctness_verified':False,
            'limits':'Checks cover the supplied interactions and viewport only; a screenshot is not proof of visual quality or product usefulness.'}
