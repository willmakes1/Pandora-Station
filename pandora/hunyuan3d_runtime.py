"""Owned, offline Hunyuan3D shape worker process (one job at a time).

The worker keeps the model in RAM between jobs. Its identity is the model (2mv variant or
2.1), compute mode, dtype and physical GPU; any change restarts it. Cancellation kills the process.
"""
from __future__ import annotations

import json
import os
import queue
import subprocess
import threading
import time

from .hunyuan3d_contract import (CHECKPOINT, CONFIG, MV_SOURCE_ROOT, ROOT, SOURCE_ROOT, U2NET_DIR, VENV_PYTHON,
                                 WORKER, WORKER_LOG, mv_readiness, readiness)

START_TIMEOUT = 300       # interpreter + torch import
JOB_TIMEOUT = 4 * 3600    # CPU mode can be very slow


class MeshRuntimeError(RuntimeError):
    pass


class MeshRuntime:
    def __init__(self):
        self.lock = threading.Lock()
        self.process = self.job = self.identity = self._log = None
        self._events = None
        self.last_ready = {}

    def close(self):
        process, job, log = self.process, self.job, self._log
        self.process = self.job = self.identity = self._log = None
        if process is not None and process.poll() is None:
            try:
                process.stdin.write(b'{"cmd":"shutdown"}\n'); process.stdin.flush()
                process.wait(timeout=5)
            except (OSError, ValueError, subprocess.TimeoutExpired):
                process.kill()
                try: process.wait(timeout=8)
                except subprocess.TimeoutExpired: pass
        if job is not None:
            job.close()
        if log is not None:
            log.close()

    def _environment(self, plan, gpu_uuid):
        from .offline import offline_environment
        env = {k: v for k, v in offline_environment().items() if not k.startswith('PYTHON')}
        source = MV_SOURCE_ROOT if plan.get('family') == '2mv' else SOURCE_ROOT
        env.update(PYTHONPATH=os.pathsep.join((str(source), str(ROOT))), PYTHONUNBUFFERED='1',
                   PYTHONDONTWRITEBYTECODE='1', U2NET_HOME=str(U2NET_DIR),
                   OMP_NUM_THREADS=str(plan['cpu_threads']), CUDA_DEVICE_ORDER='PCI_BUS_ID',
                   CUDA_VISIBLE_DEVICES=gpu_uuid or '')
        return env

    def _start(self, plan, gpu_uuid, cancel=None, check=None, progress=None):
        self.close()
        config = json.dumps({'mode': plan['mode'], 'dtype': plan['dtype'],
                             'checkpoint': str(plan.get('checkpoint') or CHECKPOINT),
                             'config': str(plan.get('config') or CONFIG), 'threads': plan['cpu_threads'],
                             'family': plan.get('family', '2.1')})
        WORKER_LOG.parent.mkdir(parents=True, exist_ok=True)
        self._log = open(WORKER_LOG, 'ab')
        self._log.write(f'\n==== {time.strftime("%Y-%m-%d %H:%M:%S")} start {plan.get("family", "2.1")} '
                        f'{plan.get("variant") or ""} {plan["mode"]} {plan["dtype"]} {gpu_uuid or "cpu"}\n'.encode())
        self._log.flush()
        self.process = subprocess.Popen([str(VENV_PYTHON), '-u', str(WORKER), config], cwd=str(ROOT),
            env=self._environment(plan, gpu_uuid), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=self._log, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
            start_new_session=os.name != 'nt')
        try:
            from .owned_process import OwnedProcessJob
            self.job = OwnedProcessJob(self.process)
        except RuntimeError:
            self.job = None   # non-Windows test hosts; the process is still killed on close
        self._events = queue.Queue()
        stdout = self.process.stdout
        def read():
            for raw in iter(stdout.readline, b''):
                try:
                    self._events.put(json.loads(raw))
                except ValueError:
                    continue
            self._events.put({'event': 'exited'})
        threading.Thread(target=read, daemon=True, name='Hunyuan3D worker output').start()
        self.identity = self._identity(plan, gpu_uuid)
        ready = self._wait({'ready'}, START_TIMEOUT, cancel, check, progress)
        self.last_ready = ready

    def _wait(self, kinds, timeout, cancel, check, progress=None):
        deadline = time.monotonic() + timeout
        while True:
            if cancel is not None and cancel.is_set():
                self.close()
                raise InterruptedError('Mesh generation was cancelled; the worker was stopped.')
            if check is not None:
                try:
                    check()
                except BaseException:
                    self.close()
                    raise
            if time.monotonic() > deadline:
                self.close()
                raise MeshRuntimeError('The Hunyuan3D worker did not respond in time; see user_data/hunyuan3d_worker.log.')
            try:
                event = self._events.get(timeout=.2)
            except queue.Empty:
                continue
            kind = event.get('event')
            if kind == 'progress':
                if progress is not None:
                    progress(str(event.get('text', ''))[:200])
                continue
            if kind == 'error':
                message = event.get('message') or 'The Hunyuan3D worker failed.'
                if event.get('out_of_memory') or self.process is None or self.process.poll() is not None:
                    self.close()
                raise MeshRuntimeError(message + (' (out of GPU memory: try mesh_compute_mode=offload, '
                    'a lower octree_resolution, or free the GPU)' if event.get('out_of_memory') else ''))
            if kind == 'exited':
                self.close()
                raise MeshRuntimeError('The Hunyuan3D worker exited; see user_data/hunyuan3d_worker.log.')
            if kind in kinds:
                return event

    @staticmethod
    def _identity(plan, gpu_uuid):
        return (plan.get('family', '2.1'), plan.get('variant'), plan['mode'], plan['dtype'], gpu_uuid)

    def generate(self, image_path, output_dir, stem, params, *, plan, gpu_uuid, cancel=None, check=None, progress=None):
        """image_path is one image, or for the multi-view model a {view: path} dict with a front view."""
        status = mv_readiness(plan.get('variant') or 'standard') if plan.get('family') == '2mv' else readiness()
        if not status['ready']:
            raise MeshRuntimeError(status['reason'])
        with self.lock:
            identity = self._identity(plan, gpu_uuid)
            if self.process is None or self.process.poll() is not None or self.identity != identity:
                if progress: progress('Starting the Hunyuan3D worker')
                self._start(plan, gpu_uuid, cancel, check, progress)
            request = {'cmd': 'generate', 'output_dir': str(output_dir), 'stem': stem,
                       'params': params, 'num_chunks': plan['num_chunks']}
            if isinstance(image_path, dict):
                request['images'] = {view: str(path) for view, path in image_path.items()}
            else:
                request['image'] = str(image_path)
            try:
                self.process.stdin.write((json.dumps(request) + '\n').encode('utf8'))
                self.process.stdin.flush()
            except (OSError, ValueError) as exc:
                self.close()
                raise MeshRuntimeError('Could not reach the Hunyuan3D worker: ' + str(exc)) from exc
            result = self._wait({'result'}, JOB_TIMEOUT, cancel, check, progress)
            result.pop('event', None)
            return result | {'worker': dict(self.last_ready, mode=plan['mode'], dtype=plan['dtype'],
                                            family=plan.get('family', '2.1'), variant=plan.get('variant'))}
