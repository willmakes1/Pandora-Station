"""Isolated Qt/WebGL2 diagnostics; no agent, profile, models or remote content.

A successful probe is not an avatar rendering pass. The normal application's
first-frame check remains required. --all runs each backend in a fresh process.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time


HTML = """<!doctype html><meta charset="utf-8"><canvas width="64" height="64"></canvas>
<script>
try {
  const canvas=document.querySelector('canvas'), gl=canvas.getContext('webgl2');
  if (!gl) throw Error('WebGL2 context unavailable');
  function shader(type, source) {
    const s=gl.createShader(type); gl.shaderSource(s,source); gl.compileShader(s);
    if(!gl.getShaderParameter(s,gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(s));
    return s;
  }
  const p=gl.createProgram();
  gl.attachShader(p,shader(gl.VERTEX_SHADER,`#version 300 es
  void main(){ vec2 v[3]=vec2[3](vec2(-1,-1),vec2(3,-1),vec2(-1,3));
  gl_Position=vec4(v[gl_VertexID],0,1); }`));
  gl.attachShader(p,shader(gl.FRAGMENT_SHADER,`#version 300 es
  precision highp float; out vec4 color; void main(){color=vec4(0,0.5,1,1);}`));
  gl.linkProgram(p);
  if(!gl.getProgramParameter(p,gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(p));
  gl.useProgram(p); gl.drawArrays(gl.TRIANGLES,0,3); gl.finish();
  const pixel=new Uint8Array(4); gl.readPixels(32,32,1,1,gl.RGBA,gl.UNSIGNED_BYTE,pixel);
  const errorCode=gl.getError();
  const info=gl.getExtension('WEBGL_debug_renderer_info');
  window.probeResult={webgl2:true, pixel:Array.from(pixel),
    success:errorCode===gl.NO_ERROR && pixel[0]===0 && Math.abs(pixel[1]-128)<=1 && pixel[2]===255 && pixel[3]===255,
    renderer:gl.getParameter(info?info.UNMASKED_RENDERER_WEBGL:gl.RENDERER),
    vendor:gl.getParameter(info?info.UNMASKED_VENDOR_WEBGL:gl.VENDOR),
    version:gl.getParameter(gl.VERSION), error_code:errorCode};
} catch(error) { window.probeResult={success:false,error:String(error)}; }
</script>"""


def probe_all(destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    results = []
    for backend in ('native', 'metal', 'opengl'):
        target = destination.with_name(destination.stem + '-' + backend + '.json')
        target.unlink(missing_ok=True)  # Do not mistake a previous probe for this process.
        try:
            process = subprocess.run([sys.executable, str(Path(__file__).resolve()),
                '--backend', backend, '--output', str(target)], timeout=75,
                capture_output=True, encoding='utf-8', errors='replace')
            print(process.stdout, end='', flush=True)
            print(process.stderr, end='', file=sys.stderr, flush=True)
            row = json.loads(target.read_text(encoding='utf-8')) if target.is_file() else {
                'backend': backend, 'success': False, 'error': 'Probe exited before producing a result.'}
            row['exit_code'] = process.returncode
        except subprocess.TimeoutExpired:
            row = {'backend': backend, 'success': False, 'error': 'Probe process exceeded 75 seconds.'}
        results.append(row)
    report = {'results': results, 'avatar_rendering_verified': False}
    destination.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report), flush=True)
    return 0 if any(row['success'] and row.get('exit_code') == 0 for row in results) else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=('native', 'metal', 'opengl'), default='native')
    parser.add_argument('--all', action='store_true')
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if args.all:
        return probe_all(args.output)
    # Never inherit the offscreen/widget-only CI setup for a Cocoa GPU probe.
    if sys.platform == 'darwin':
        os.environ['QT_QPA_PLATFORM'] = 'cocoa'
    for name in ('QT_QUICK_BACKEND', 'QSG_RHI_PREFER_SOFTWARE_RENDERER', 'QSG_RHI_BACKEND'):
        os.environ.pop(name, None)
    flags = ['--use-gl=angle']
    if args.backend != 'native':
        os.environ['QSG_RHI_BACKEND'] = args.backend
        flags.append('--use-angle=' + ('gl' if args.backend == 'opengl' else 'metal'))
    os.environ['QTWEBENGINE_CHROMIUM_FLAGS'] = ' '.join(flags)
    os.environ['QT_LOGGING_RULES'] = 'qt.webenginecontext.debug=true;qt.scenegraph.general=true;qt.rhi.general=true'
    from PyQt6.QtCore import QCoreApplication, Qt, QTimer, QUrl, QT_VERSION_STR
    from PyQt6.QtWidgets import QApplication
    from PyQt6.QtWebEngineCore import QWebEnginePage, QWebEngineProfile
    from PyQt6.QtWebEngineWidgets import QWebEngineView
    QCoreApplication.setAttribute(Qt.ApplicationAttribute.AA_ShareOpenGLContexts)
    # Chromium requires argv[0] even though the probe has no Qt CLI options.
    application = QApplication([sys.argv[0]])
    profile = QWebEngineProfile(application)  # unnamed/off-the-record
    page = QWebEnginePage(profile, application)
    view = QWebEngineView(); view.setPage(page); view.resize(200, 160); view.show()
    started = time.monotonic(); result = {'backend': args.backend, 'qt': QT_VERSION_STR,
        'success': False, 'error': 'WebGL2 probe deadline reached.'}
    state = {'finished': False, 'pending': False}

    def finish(value=None):
        if state['finished']:
            return
        state['finished'] = True; timer.stop()
        if isinstance(value, dict):
            result.pop('error', None); result.update(value)
        result['elapsed_ms'] = round((time.monotonic()-started)*1000)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2), encoding='utf-8')
        print(json.dumps(result), flush=True)
        view.close(); page.deleteLater()
        QTimer.singleShot(100, application.quit)

    def receive(value):
        state['pending'] = False
        if isinstance(value, dict):
            finish(value)

    def poll():
        if time.monotonic()-started >= 60:
            finish()
        elif not state['pending']:
            state['pending'] = True; page.runJavaScript('window.probeResult || null', receive)

    timer = QTimer(); timer.setInterval(250); timer.timeout.connect(poll); timer.start()
    page.setHtml(HTML, QUrl('about:blank'))
    application.exec()
    return 0 if result['success'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
