"""Explicit model approval and local Strata preparation for clean installs."""
import json
import os
from pathlib import Path
import subprocess
import sys
import threading

from PyQt6.QtWidgets import QMessageBox

from .cache import CacheMissing
from .config import ROOT, profile_environment
from .owned_process import OwnedProcessJob
from .portable_setup import model_download_approval, model_download_entry

DERIVED_BYTES = 23_890_489_831
PAIR = ('qwen4-35b-a3b-q4', 'qwen4-projector-f16')


def acquire(controller, model_ids, *, approved=False):
    identifiers = list(dict.fromkeys(model_ids))
    for model, projector in (PAIR, ('qwen35-9b-q4', 'qwen35-9b-projector-f16')):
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
    prepare = False
    if sys.platform != 'darwin' and any(key in identifiers for key in PAIR) and all(key in identifiers or cached(key) for key in PAIR):
        # GUI readiness uses only a small pinned receipt and file sizes. Full
        # model hashing belongs to the worker/runtime, never the GUI thread.
        try:
            import hashlib
            from .strata_runtime import DERIVED, DERIVED_RECEIPT_SHA256, PORTABLE_DERIVED_RECEIPT_SHA256
            marker = DERIVED / 'derived-receipt.json'
            if marker.stat().st_size > 1024 * 1024:
                raise ValueError('Oversized receipt')
            raw = marker.read_bytes()
            ready = hashlib.sha256(raw).hexdigest() in (DERIVED_RECEIPT_SHA256, PORTABLE_DERIVED_RECEIPT_SHA256)
            data = json.loads(raw)
            ready = ready and all((DERIVED / name).is_file() and (DERIVED / name).stat().st_size == row['size']
                                  for name, row in data['files'].items())
        except (OSError, ValueError, KeyError, TypeError):
            ready = False
        if not ready:
            answer = QMessageBox.question(controller.window, 'Prepare Strata locally',
                'Strata needs an additional local cache generated from these GGUF files.\n\n'
                f'Additional disk: {DERIVED_BYTES:,} bytes ({DERIVED_BYTES / 1e9:.3f} GB); allow 25 GB free.\n'
                'This CPU conversion may take several minutes. No extra model download or inference occurs.\n\n'
                'Prepare it after the approved downloads? Choose No to use native llama.cpp for Qwen4 instead.',
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No)
            prepare = answer == QMessageBox.StandardButton.Yes
            if not prepare:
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
        if prepare and not cancel.is_set():
            prepare_local(controller, cancel)
        elif sys.platform != 'darwin' and any(key in identifiers for key in PAIR):
            controller.emit('status', text='Qwen4 cache updated. If Strata is unprepared, choose native llama.cpp '
                'or click Download again to approve local Strata preparation.')
        controller.emit('refresh')
    return controller.run(task, 'Checking approved local model cache')


def prepare_local(controller, cancel):
    if sys.platform == 'darwin':
        raise RuntimeError('Strata preparation is not supported by the macOS package. Use native llama.cpp.')
    controller.emit('status', text='Preparing local Strata cache · CPU conversion · no inference')
    process = subprocess.Popen([sys.executable, '-u', str(ROOT / 'tools/prepare_strata.py'),
                                '--app-root', str(ROOT), '--yes'], cwd=ROOT, env=profile_environment(),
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
