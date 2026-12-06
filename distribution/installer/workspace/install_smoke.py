"""Tiny real sandbox checks before enabling the app's local workspace tool."""
from __future__ import annotations
import json
import os
from pathlib import Path
import uuid

from mini_harley_worker import MiniHarleyWorker


def main():
    assert os.getuid() != 0
    # wsl.conf is applied before this check, independently of bubblewrap.
    assert not Path('/mnt/c/Windows').exists(), 'Windows automount is still active'
    config = json.loads(Path('/opt/mini-harley/config.json').read_text())
    worker = MiniHarleyWorker(config)
    session = str(uuid.uuid4())
    report = {'passed': False, 'session': session, 'checks': [], 'inference_calls': 0}
    try:
        status = worker.handle({'op': 'status'})
        for key in ('execution_available', 'blender_available', 'cad_available', 'slicer_available'):
            assert status.get(key) is True, key
        worker.handle({'op': 'work_open', 'session_id': session})
        sources = [
            ('python_boundary.py', '''from pathlib import Path
import os, socket
assert os.getuid() != 0
for name in ('/mnt/c','/opt/mini-harley/config.json','/var/lib/mini-harley'):
    assert not Path(name).exists(), name
try: socket.socket()
except OSError: pass
else: raise AssertionError('network socket was allowed')
print('python boundary passed')
'''),
            ('blender_smoke.py', '''import bpy
bpy.ops.mesh.primitive_cube_add(size=1)
bpy.ops.wm.save_as_mainfile(filepath='/data/installation-check.blend')
assert len(bpy.data.objects) > 0
print('blender save passed')
'''),
            ('cad_smoke.py', '''import cadquery as cq
part = cq.Workplane('XY').box(10,10,2)
assert part.val().isValid()
cq.exporters.export(part, '/data/installation-check.step')
print('cad export passed')
'''),
        ]
        for name, source in sources:
            result = worker.handle({'op': 'task_execute', 'actor': 'harley-pc', 'request': {
                'session_id': session, 'request_id': str(uuid.uuid4()),
                'operation': 'execute_code', 'path': name, 'content': source,
                'expected_sha256': 'new', 'timeout_seconds': 180,
            }})
            if result.get('ok') is not True:
                raise RuntimeError(name + ': ' + json.dumps(result)[:3000])
            report['checks'].append(name)
        report['passed'] = True
    finally:
        worker.handle({'op': 'work_close', 'session_id': session})
        worker.close()
        # The caller is an installer-created unprivileged account; this path
        # is never bind-mounted into agent-generated code.
        Path('/var/lib/pandora-install/checks/verification.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
