"""Explicit model approval and local Strata preparation for clean installs."""
import json
import os
from pathlib import Path
import subprocess
import sys
import threading

from PyQt6.QtWidgets import QMessageBox

from .cache import CacheMissing, QWEN4_MODEL_ID, QWEN4_MODEL_IDS, SPECS
from .config import ROOT, profile_environment
from .owned_process import OwnedProcessJob
from .portable_setup import model_download_approval, model_download_entry

PAIR = (QWEN4_MODEL_ID, 'qwen4-projector-f16')
PROJECTORS = {'qwen35-9b-q4': 'qwen35-9b-projector-f16', **dict.fromkeys(QWEN4_MODEL_IDS, PAIR[1])}


def acquire(controller, model_ids, *, approved=False):
    identifiers = list(dict.fromkeys(model_ids))
    for model, projector in PROJECTORS.items():
        if model in identifiers and projector not in identifiers:
            identifiers.append(projector)
    missing = []
    def cached(identifier):
        try:
            controller.cache.resolve(identifier)
            return True
        except (CacheMissing, OSError, ValueError, KeyError):
            return False
    for identifier in identifiers:
        if not cached(identifier):
            missing.append(model_download_entry(identifier))
    if any(not row['bytes_complete'] for row in missing):
        QMessageBox.information(controller.window, 'Review model size',
            'This optional model needs a complete download-size review before acquisition. '
            'Use Models → Setup for the fully sized core packages.')
        return False
    reviewed = approved if isinstance(approved, dict) else {}
    expected = model_download_approval(missing)
    if missing and any(reviewed.get(key) != value for key, value in expected.items()):
        total = sum(row['bytes'] for row in missing)
        detail = '\n'.join(f"{row['name']}: {row['bytes']:,} bytes" for row in missing)
        answer = QMessageBox.question(controller.window, 'Approve model download',
            detail + f'\n\nTotal model files: {total:,} bytes ({total / 1e9:.3f} GB).\n'
            'Download and cache locally? Libraries and optional Strata preparation use additional space.',
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No)
        if answer != QMessageBox.StandardButton.Yes:
            return False
    prepare = []
    requested = [key for key in identifiers if key in QWEN4_MODEL_IDS]
    if PAIR[1] in identifiers and not requested:
        requested = [key for key in sorted(QWEN4_MODEL_IDS) if cached(key)]
    for model_id in requested if sys.platform != 'darwin' else ():
        # GUI readiness uses only a small pinned receipt and file sizes. Full
        # model hashing belongs to the worker/runtime, never the GUI thread.
        try:
            import hashlib
            from .strata_runtime import derived_directory, derived_pins
            directory = derived_directory(model_id)
            marker = directory / 'derived-receipt.json'
            if marker.stat().st_size > 1024 * 1024:
                raise ValueError('Oversized receipt')
            raw = marker.read_bytes()
            ready = hashlib.sha256(raw).hexdigest() in derived_pins(model_id)
            data = json.loads(raw)
            ready = ready and data.get('source_model') == model_id and all(
                (directory / name).is_file() and (directory / name).stat().st_size == row['size']
                for name, row in data['files'].items())
        except (OSError, ValueError, KeyError, TypeError):
            ready = False
        if not ready:
            answer = QMessageBox.question(controller.window, 'Prepare Strata locally',
                f'{SPECS[model_id].name}\n\n'
                'Allow 25 GB free for this model’s separate Strata cache.\n'
                'This CPU conversion may take several minutes. No extra model download or inference occurs.\n\n'
                'Prepare it after the approved downloads? Choose No to use native llama.cpp for Qwen4 instead.',
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No)
            if answer == QMessageBox.StandardButton.Yes:
                prepare.append(model_id)
            elif controller.settings.get('agent_model') == model_id:
                controller.window.apply_settings({'agent_qwen4_engine': 'llama_cpp_qwen4'})
                controller.save({'agent_qwen4_engine': 'llama_cpp_qwen4'})
    def task(cancel):
        # Cached packages were outside the byte review. Never turn their later
        # removal into an unapproved network download while this task runs.
        for row in missing:
            if cancel.is_set():
                return
            from .omni_cache import MODEL_ID as OMNI_ID
            if row['id'] == OMNI_ID:
                controller._download_model(row['id'], cancel, approved_bytes=row['bytes'])
            else:
                controller._download_model(row['id'], cancel)
        for model_id in prepare:
            if cancel.is_set():
                return
            prepare_local(controller, cancel, model_id)
        if sys.platform != 'darwin' and requested and not prepare:
            controller.emit('status', text='Qwen4 cache updated. If Strata is unprepared, choose native llama.cpp '
                'or click Download again to approve local Strata preparation.')
        controller.emit('refresh')
    return controller.run(task, 'Checking approved local model cache')


def prepare_local(controller, cancel, model_id=QWEN4_MODEL_ID):
    if sys.platform == 'darwin':
        raise RuntimeError('Strata preparation is not supported by the macOS package. Use native llama.cpp.')
    controller.emit('status', text='Preparing local Strata cache · CPU conversion · no inference')
    process = subprocess.Popen([sys.executable, '-u', str(ROOT / 'tools/prepare_strata.py'),
                                '--app-root', str(ROOT), '--model', model_id, '--yes'], cwd=ROOT, env=profile_environment(),
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding='utf8', errors='replace',
        creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0), start_new_session=os.name != 'nt')
    job = OwnedProcessJob(process)
    finished = threading.Event()
    def watch():
        while not finished.wait(.1):
            if cancel.is_set():
                job.close()
                return
    threading.Thread(target=watch, daemon=True, name='Strata preparation cancellation').start()
    tail = []
    try:
        for line in process.stdout:
            tail.append(line)
            tail[:] = tail[-24:]
            if line.strip():
                controller.emit('status', text=line.strip()[-250:])
        code = process.wait()
        if code and not cancel.is_set():
            raise RuntimeError('Local Strata preparation failed: ' + ''.join(tail)[-1800:])
    finally:
        finished.set()
        job.close()
        process.stdout.close()
