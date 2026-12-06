"""One image worker with optional durable, idempotent local job snapshots."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import threading
import time
import uuid

ACTIVE = {'queued', 'preparing', 'running'}


class ImageQueue:
    def __init__(self, capacity=None, *, path=None, budget=None):
        # None: no limit on waiting images (the owner's choice, 2026-12-02); Stop images still cancels them all.
        self.capacity = capacity
        self._lock = threading.RLock()
        self._items = []
        self._cancelled_chains = set()
        self.path = Path(path) if path is not None else None
        self.budget = budget
        self._suspended = False
        self._unavailable_reason = None
        self._last_claim_failure = None
        if self.path is not None and self.path.exists():
            self._check_path()
            saved = json.loads(self.path.read_text('utf8'))
            if saved.get('version') != 1 or not isinstance(saved.get('jobs'), list):
                raise ValueError('Unrecognized image job store; the saved file was left intact.')
            cancelled = saved.get('cancelled_chains', [])
            if not isinstance(cancelled, list) or any(not isinstance(key, str) for key in cancelled):
                raise ValueError('Invalid saved image cancellation state.')
            self._cancelled_chains = set(cancelled)
            seen = set()
            for row in saved['jobs']:
                if (not isinstance(row, dict) or not isinstance(row.get('id'), str) or row['id'] in seen
                        or row.get('status') not in ACTIVE | {'completed', 'failed', 'cancelled'}
                        or not isinstance(row.get('prompt'), str)
                        or row['status'] in ACTIVE and not isinstance(row.get('settings'), dict)):
                    raise ValueError('Invalid saved image job; no job was dispatched.')
                seen.add(row['id'])
                if row['status'] in {'preparing', 'running'}:
                    row.update(status='queued', progress='Resuming interrupted image stage', recovered=True)
                self._items.append(row)

    def _check_path(self):
        for path in (self.path, self.path.parent, self.path.with_suffix(self.path.suffix + '.tmp')):
            if path.is_symlink() or (hasattr(path, 'is_junction') and path.is_junction()):
                raise ValueError('Image job storage cannot use linked paths.')

    def _save(self):
        if self.path is None:
            return
        from .config import atomic_json
        self._check_path()
        value = {'version': 1, 'jobs': self._items, 'cancelled_chains': sorted(self._cancelled_chains)}
        encoded = json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2).encode('utf8')
        old = self.path.stat().st_size if self.path.exists() else 0
        token = self.budget.reserve(len(encoded) + 4096) if self.budget else None
        try:
            atomic_json(self.path, value)
        except Exception:
            if token: self.budget.release(token)
            raise
        else:
            if token: self.budget.commit(token, max(0, self.path.stat().st_size - old))

    @staticmethod
    def design_key(design):
        if isinstance(design, dict) and isinstance(design.get('project'), str) and isinstance(design.get('key'), str):
            return 'design:' + design['project'] + ':' + design['key']
        return None

    @staticmethod
    def _reference_snapshot(settings):
        rows = []
        for name in settings.get('image_reference_paths') or []:
            path = Path(name)
            if not path.is_file():
                raise ValueError('Image reference is unavailable: ' + str(path))
            with path.open('rb') as stream:
                digest = hashlib.file_digest(stream, 'sha256').hexdigest()
            rows.append({'path': str(path.resolve()), 'sha256': digest})
        return rows

    def saved_items(self):
        with self._lock:
            return deepcopy(self._items)

    def chain_cancelled(self, project, root):
        with self._lock:
            return project + ':' + root in self._cancelled_chains

    def complete_saved(self, identifier, path):
        """Recovery-only: caller has checked the saved output's identity/hash."""
        with self._lock:
            row = next((r for r in self._items if r['id'] == identifier), None)
            if row is None or row['status'] in {'cancelled', 'completed'}:
                return
            old = deepcopy(row)
            row.update(status='completed', path=path, progress='Recovered saved image', updated=time.time())
            for key in ('settings', 'history', 'generated_result'):
                row.pop(key, None)
            try: self._save()
            except Exception:
                row.clear(); row.update(old)
                raise

    def record_result(self, identifier, result):
        """Journal the saved output before importing it or scheduling its children."""
        with self._lock:
            row = next((r for r in self._items if r['id'] == identifier), None)
            if row is None:
                return
            old = deepcopy(row)
            row['generated_result'] = deepcopy(result)
            try: self._save()
            except Exception:
                row.clear(); row.update(old)
                raise

    def suspend(self):
        """App shutdown preserves admitted work; Stop images uses cancel_all instead."""
        with self._lock:
            self._suspended = True
            if not any(row['status'] in {'preparing', 'running'} for row in self._items):
                # Queued and finished rows are already durable. An unnecessary
                # rewrite here can prevent shutdown when the quota is full.
                return
            before = deepcopy(self._items)
            for row in self._items:
                if row['status'] in {'preparing', 'running'}:
                    row.update(status='queued', progress='Saved for next launch', recovered=True)
            try: self._save()
            except Exception:
                self._items = before
                raise

    def enqueue(self, prompt, settings, *, follow_up=False, **metadata):
        """follow_up: an image a multi-view set adds as one of its images finishes. The set was admitted
        under the capacity when it started, and refusing a follow-up would drop that view for good."""
        with self._lock:
            if self._unavailable_reason:
                raise ValueError(self._unavailable_reason)
            key = self.design_key(metadata.get('design'))
            if key:
                prior = next((r for r in self._items if r.get('idempotency_key') == key), None)
                if prior:
                    # The first admitted snapshot wins. Never re-run a cancelled
                    # or completed stage because a completion callback repeated.
                    return self.public(prior)
            if (not follow_up and self.capacity is not None
                    and sum(row['status'] in ACTIVE for row in self._items) >= self.capacity):
                raise ValueError('Image queue is full; wait for a result or use Stop images.')
            item = dict(id='image-' + uuid.uuid4().hex[:12], status='queued', prompt=prompt,
                        created=time.time(), updated=time.time(), progress='Waiting for the image worker',
                        settings=deepcopy(settings), **deepcopy(metadata))
            if key: item['idempotency_key'] = key
            if self.path is not None:
                item['reference_files'] = self._reference_snapshot(settings)
                item['request_sha256'] = hashlib.sha256(json.dumps({
                    'prompt': prompt, 'settings': item['settings'], 'design': item.get('design'),
                    'references': item['reference_files']}, sort_keys=True, ensure_ascii=False,
                    allow_nan=False).encode('utf8')).hexdigest()
                item['settings']['_image_queue_receipt'] = {'id': item['id'],
                    'request_sha256': item['request_sha256'],
                    **({'design_project': metadata['design']['project'], 'design_key': metadata['design']['key']} if key else {})}
            before = list(self._items)
            self._items.append(item)
            # Only finished rows age out of the 32-row history; a waiting job is never forgotten.
            done = [row for row in self._items if row['status'] not in ACTIVE
                    and not (self.path is not None and row.get('idempotency_key'))][:max(0, len(self._items) - 32)]
            if done:
                dropped = {id(row) for row in done}
                self._items = [row for row in self._items if id(row) not in dropped]
            try: self._save()
            except Exception:
                self._items = before
                raise
            return self.public(item)

    @staticmethod
    def public(item):
        result = {key: deepcopy(value[:180] if key == 'prompt' else value) for key, value in item.items()
                if key not in {'settings', 'history', 'session_id', 'fullscreen', 'compose_prompt',
                               'generated_result', 'reference_files'}}
        design = result.get('design')
        if isinstance(design, dict):
            result['design'] = {k: design[k] for k in ('project', 'key', 'reference_id', 'purpose') if k in design}
            chain = design.get('view_chain') or {}
            result['design'].update({k: chain[k] for k in ('set', 'component', 'angle', 'stage') if k in chain})
        return result

    def snapshot(self, limit=10):
        with self._lock:
            active = [row for row in self._items if row['status'] in ACTIVE]
            finished = [row for row in reversed(self._items) if row['status'] not in ACTIVE]
            return {'active_count': len(active), 'capacity': self.capacity,
                    **({'storage_error': self._unavailable_reason} if self._unavailable_reason else {}),
                    'jobs': [self.public(row) for row in (active + finished)[:limit]]}

    def claim(self):
        with self._lock:
            if self._suspended or self._unavailable_reason:
                return None
            if any(row['status'] in {'preparing', 'running'} for row in self._items):
                return None
            row = next((r for r in self._items if r['status'] == 'queued'), None)
            if row:
                if self.path is not None:
                    try:
                        if self._reference_snapshot(row['settings']) != row.get('reference_files', []):
                            raise ValueError('Reference image changed; submit a new image request.')
                    except (OSError, ValueError) as exc:
                        self.update(row['id'], 'failed', progress=str(exc))
                        self._last_claim_failure = deepcopy(row)
                        return None
                old = deepcopy(row)
                row.update(status='preparing', updated=time.time(), progress='Preparing cached image runtime')
                try: self._save()
                except Exception:
                    row.clear(); row.update(old)
                    raise
                return deepcopy(row)

    def update(self, identifier, status=None, **values):
        with self._lock:
            row = next((r for r in self._items if r['id'] == identifier), None)
            if row is None or row['status'] not in ACTIVE:
                return
            old = deepcopy(row)
            row.update(values, updated=time.time())
            if status:
                row['status'] = status
            if row['status'] not in ACTIVE:
                row.pop('settings', None)
                row.pop('history', None)
                row.pop('generated_result', None)
            # Progress text changes can be frequent; only durable transitions
            # and completed-output changes write the journal.
            if row['status'] != old['status'] or any(k != 'progress' for k in values):
                try: self._save()
                except Exception:
                    row.clear(); row.update(old)
                    raise

    def cancel_all(self):
        with self._lock:
            if not any(row['status'] in ACTIVE for row in self._items):
                # Wipe calls this before deleting anything. A completed/empty
                # queue needs no journal write or free-space reservation.
                return
            before = deepcopy(self._items)
            old_chains = set(self._cancelled_chains)
            for row in self._items:
                if row['status'] in ACTIVE:
                    design = row.get('design') or {}
                    chain = design.get('view_chain') or {}
                    if design.get('project') and chain.get('root'):
                        self._cancelled_chains.add(design['project'] + ':' + chain['root'])
                    row.update(status='cancelled', progress='Cancelled by user', updated=time.time())
                    row.pop('settings', None)
                    row.pop('history', None)
            try: self._save()
            except Exception:
                self._items = before
                self._cancelled_chains = old_chains
                raise

    def forget_artifact(self, identifier):
        with self._lock:
            before = self._items
            self._items = [row for row in self._items if Path(str(row.get('path', ''))).stem != identifier]
            try: self._save()
            except Exception:
                self._items = before
                raise


class ImageQueueMixin:
    def initialize_image_queue(self):
        from PyQt6.QtCore import QTimer
        self.image_queue = ImageQueue()
        self._active_queued_image = None
        self._queued_image_ids = {}
        self._deleted_image_ids = set()
        self.image_queue_timer = QTimer(self.window)
        self.image_queue_timer.setInterval(100)
        self.image_queue_timer.timeout.connect(self._dispatch_image_queue)

    def restore_image_queue(self):
        """Called once after host memory/storage initialization, never on a model switch."""
        from .config import DATA
        if self.image_queue.path is not None:
            return
        try:
            queue = ImageQueue(path=DATA / 'image_jobs.json', budget=self.storage)
        except (OSError, ValueError, TypeError, AttributeError) as exc:
            # Keep the rest of Pandora usable, but never replace a bad journal
            # with an empty one or silently accept non-durable work.
            self.image_queue._unavailable_reason = (
                'Image jobs could not be restored. Saved image_jobs.json was left intact; '
                'repair or restore it before restarting image work. ' + str(exc)[:180])
            self.window.set_status(self.image_queue._unavailable_reason)
            self.image_queue_timer.stop()
            return
        if self.image_queue.saved_items():
            raise RuntimeError('Restore image jobs before accepting new image requests.')
        self.image_queue = queue
        self._image_queue_recovery_pending = True
        # Even an empty store must reconcile a stale durable request after an
        # explicit queue-file deletion. The timer stops when reconciliation ends.
        self.image_queue_timer.start()

    def suspend_image_queue(self):
        try:
            self.image_queue.suspend()
        except (OSError, ValueError, RuntimeError) as exc:
            # A save failure must not prevent model shutdown. The previous
            # journal still resumes in-flight jobs as queued on next launch.
            self.window.set_status('Image shutdown checkpoint unavailable: ' + str(exc)[:180])
        finally:
            self.image_queue_timer.stop()
            self._queued_image_ids.clear()
            self._active_queued_image = None

    def _image_queue_storage_error(self, exc):
        reason = 'Image queue paused because its journal could not be saved; existing work was preserved. ' + str(exc)[:180]
        self.image_queue._unavailable_reason = reason
        self.image_queue._suspended = True
        self.image_queue_timer.stop()
        self.window.set_status(reason)

    def generate_image(self, request, *, fullscreen=False, compose_prompt=None, session_id=None,
                       source='user', use_references=True):
        if self._recovery_blocked():
            return False
        request = str(request).strip()
        settings = self.current()
        if not use_references:
            settings['image_reference_paths'] = []
        if not request and self.history and settings.get('image_use_agent_prompt', True):
            request = 'Create an image reflecting the recent conversation.'
        if not request:
            self.window.set_status('Describe the image to add to the queue.')
            return False
        try:
            receipt = self.image_queue.enqueue(request, settings, fullscreen=fullscreen,
                history=deepcopy(self.history[-6:]), source=source,
                compose_prompt=compose_prompt,
                session_id=session_id if session_id is not None else self.memory_session_id)
        except ValueError as exc:
            self.window.set_status(str(exc))
            return False
        except (OSError, RuntimeError) as exc:
            self._image_queue_storage_error(exc)
            return False
        self._last_queued_image = receipt
        self.window.set_image_busy(True)
        self.window.set_image_progress('Image queued · conversation remains available')
        self.image_queue_timer.start()
        return True

    def _dispatch_image_queue(self):
        try:
            self._dispatch_image_queue_impl()
        except (OSError, ValueError, RuntimeError) as exc:
            self._image_queue_storage_error(exc)

    def _dispatch_image_queue_impl(self):
        if self._closed or self._deactivation is not None:
            self.suspend_image_queue()
            return
        if self._recovery is not None:
            self.cancel_image_queue()
            return
        if self.settings.get('operator_activity_hold'):
            return  # Retain every queued image; do not claim new background work.
        if getattr(self, '_image_queue_recovery_pending', False):
            if getattr(self, '_memory_startup_pending', False):
                return
            try:
                from .design_workflow import recover_design_jobs
                recover_design_jobs(self)
                self._image_queue_recovery_pending = False
            except (OSError, ValueError, RuntimeError) as exc:
                self.window.set_status('Saved image jobs need attention: ' + str(exc)[:240])
                self.image_queue_timer.stop()
                return
        if (self.recording or (self.job and self.job.is_alive())
                or (self.image_job and self.image_job.is_alive())):
            return
        if hasattr(self, 'idle') and self.idle.working():
            # A design operation hands work to this queue from its tool worker.
            # Let that short operation commit its receipt before dispatching.
            if any(row.get('source') == 'design_project' and row['status'] == 'queued'
                   for row in self.image_queue.snapshot()['jobs']):
                return
            self.idle.interrupt()
            return
        try:
            item = self.image_queue.claim()
        except (OSError, ValueError, RuntimeError) as exc:
            self._image_queue_storage_error(exc)
            return
        if item is None:
            failed = self.image_queue._last_claim_failure
            if failed is not None:
                self.image_queue._last_claim_failure = None
                try:
                    from .design_workflow import sync_failed_design_job
                    sync_failed_design_job(failed, budget=getattr(self, 'storage', None))
                except (OSError, ValueError, RuntimeError):
                    pass  # The journal retains failure; restart reconciles it.
                self.window.set_status(failed['progress'])
            if not self.image_queue.snapshot()['active_count']:
                self.image_queue_timer.stop()
                self.window.set_image_busy(False)
            return
        if item.get('source') == 'conversation_tool' and not self.current().get('conversation_tools_enabled', True):
            self.image_queue.update(item['id'], 'cancelled', progress='Conversation tools disabled')
            return
        self._active_queued_image = item['id']
        if self._start_image_request(item['prompt'], fullscreen=item['fullscreen'],
                compose_prompt=item['compose_prompt'], settings_override=item['settings'], history_override=item['history']):
            self._queued_image_ids[self.image_request_id] = item['id']
            self._conversation_image_receipts[self.image_request_id] = {
                'session_id': item['session_id'], 'queue_id': item['id']}
        else:
            self.image_queue.update(item['id'], 'failed', progress='Could not start image generation')
            self._active_queued_image = None

    def handle_image_queue_event(self, event):
        try:
            self._handle_image_queue_event(event)
        except (OSError, ValueError, RuntimeError) as exc:
            # Worker output remains recoverable from its sidecar. A failed
            # metadata commit must not escape the Qt slot or claim success.
            self._image_queue_storage_error(exc)

    def _handle_image_queue_event(self, event):
        identifier = self._queued_image_ids.get(event.get('image_request_id'))
        if not identifier:
            return
        kind = event['type']
        if kind == 'image_progress':
            self.image_queue.update(identifier, 'running', progress=str(event.get('text', ''))[:240])
        elif kind in {'image_complete', 'image_error'}:
            self.image_queue.update(identifier, 'completed' if kind == 'image_complete' else 'failed',
                progress='Image saved locally' if kind == 'image_complete' else str(event.get('text', ''))[:240],
                **({'path': event['path']} if kind == 'image_complete' else {}))
            self._queued_image_ids.pop(event.get('image_request_id'), None)
            self._active_queued_image = None
        elif kind == 'image_busy' and not event.get('busy'):
            if not self.image_queue._suspended:
                self.image_queue.update(identifier, 'cancelled', progress='Image generation stopped')

    def cancel_image_queue(self):
        try:
            self.image_queue.cancel_all()
        except (OSError, ValueError, RuntimeError) as exc:
            self._image_queue_storage_error(exc)
            self.window.set_status('Image cancellation could not be saved. Stop is effective for this session; '
                                   'repair journal storage before restarting. ' + str(exc)[:150])
            return False
        self.image_queue_timer.stop()
        self._queued_image_ids.clear()
        self._active_queued_image = None
        if hasattr(self.window, 'set_image_busy'):
            self.window.set_image_busy(False)
        if self.image_queue.path is not None:
            try:
                from .design_workflow import sync_cancelled_design_jobs
                sync_cancelled_design_jobs(self.image_queue, budget=getattr(self, 'storage', None))
            except (OSError, ValueError, RuntimeError) as exc:
                # Cancellation is already durable. Startup reconciles metadata
                # if the history file is temporarily unavailable.
                self.window.set_status('Images stopped; history update pending: ' + str(exc)[:180])
        return True
