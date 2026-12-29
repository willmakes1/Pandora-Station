"""Exclusive foreground trial orchestration with a durable project-admission hold."""
from __future__ import annotations

from contextlib import ExitStack
from dataclasses import replace
import os
import threading
import time
import uuid

from PyQt6.QtCore import QTimer

from .config import DATA, load_settings, save_settings
from .benchmark_manifest import PROFILE_KEYS, capture_benchmark_manifest

HOLD = 'visual_trials'


def _sync_trial_header(controller, *, starting=False):
    """Mirror the saved gate without opening the Trials dialog or reading a catalog."""
    strip = getattr(getattr(controller, 'window', None), 'trial_hold_strip', None)
    if strip is not None:
        strip.set_hold(getattr(controller, 'settings', {}).get('operator_activity_hold') == HOLD,
                       running=starting or getattr(controller, '_visual_trial_token', None) is not None)


def trial_settings(settings, model_id):
    """Trial model choice is scoped to the run; never persist the chosen model."""
    from .trial_models import selected_profile
    return selected_profile(settings, model_id)


def cached_visual_models():
    """Read the local cache inventory only; no download, hashing or model load."""
    from .cache import CacheMissing, SPECS
    from .cached_llama import cached_models, cached_projector
    rows = []
    for identifier in cached_models():
        try:
            if cached_projector(identifier) is None:
                continue
        except (CacheMissing, OSError):
            continue
        spec = SPECS.get(identifier)
        rows.append({'id': identifier, 'name': spec.name if spec else identifier})
    return rows


class VisualTrialsControllerMixin:
    def initialize_visual_trials(self):
        from .visual_interaction import VisualInteractionService
        from .rehearsal_preview_mailbox import PreviewMailbox
        self.visual_trials = VisualInteractionService(self)
        self._rehearsal_preview_mailbox = PreviewMailbox()
        self._visual_trial_preview_settings = None
        self.visual_trials_view = None
        self._visual_trial_pending = None
        self._visual_trial_token = None
        self._visual_trial_pause = threading.Event()
        self._visual_trial_started = 0.
        self._visual_catalog_loading = False
        self.visual_trial_timer = QTimer(self.window)
        self.visual_trial_timer.setInterval(250)
        self.visual_trial_timer.timeout.connect(self._poll_visual_trial_start)
        self.window.visual_trials_requested.connect(self.open_visual_trials)
        self.window.trial_hold_strip.resume_button.clicked.connect(self.resume_projects_after_trials)
        _sync_trial_header(self)

    def open_visual_trials(self):
        from .visual_trials_view import VisualTrialsView
        if self.visual_trials_view is None:
            self.visual_trials_view = VisualTrialsView(self.window, current_model=self.settings.get('agent_model'))
            self.visual_trials_view.run_requested.connect(self.start_visual_trials)
            self.visual_trials_view.pause_requested.connect(self.pause_visual_trials)
            self.visual_trials_view.stop_requested.connect(self.stop_visual_trials)
            self.visual_trials_view.resume_projects_requested.connect(self.resume_projects_after_trials)
            self.visual_trials_view.vision_defaults_changed.connect(self._save_trial_vision_defaults)
            self.visual_trials_view.workflow_changed.connect(self._save_trial_workflow)
            self.visual_trials_view.rehearsal_preview_changed.connect(self._save_trial_rehearsal_preview)
        self._sync_trial_rehearsal_preview()
        if self._visual_trial_token is None:
            self.visual_trials_view.set_vision_settings(self.current())
            self.visual_trials_view.set_workflow_settings(self.current())
        if not self._visual_catalog_loading and self._visual_trial_token is None:
            self._visual_catalog_loading = True
            def notice(**event):
                try:
                    if not self._closed:
                        self.emit('visual_trial_progress', **event)
                except RuntimeError:
                    pass  # The Qt window may have closed during inventory reading.
            def read_catalog():
                try:
                    from .trial_models import trial_model_catalog
                    from .gpu_devices import gpu_inventory
                    notice(model_catalog=trial_model_catalog(self.settings), observer_devices=gpu_inventory())
                except (OSError, ValueError, RuntimeError) as exc:
                    notice(model_catalog_error=str(exc))
                try:
                    from .arc_environment import catalog
                    notice(catalog=catalog())
                except (OSError, ValueError, RuntimeError) as exc:
                    notice(catalog_error=str(exc))
                finally:
                    notice(catalog_finished=True)
            threading.Thread(target=read_catalog, name='Pandora trial catalog', daemon=True).start()
        owner = self.settings.get('operator_activity_hold', '')
        from .agent_profiles import activity_hold_label
        other_hold = activity_hold_label(owner) if owner and owner != HOLD else ''
        self.visual_trials_view.set_hold(owner == HOLD, other_hold=other_hold)
        self.visual_trials_view.show()
        self.visual_trials_view.raise_()
        self.visual_trials_view.activateWindow()

    def _sync_trial_rehearsal_preview(self):
        view = self.visual_trials_view
        if view is None:
            return
        current = self.current()
        selected = self._visual_trial_preview_settings or current
        from .cache import SPECS
        model = selected.get('agent_fcm_model', '')
        label = getattr(SPECS.get(model), 'name', model)
        enabled = current.get('visual_trial_rehearsal_popup', True) is True
        fcm_enabled = selected.get('agent_fcm_enabled') is True
        view.set_rehearsal_preview_preferences(enabled=enabled, fcm_enabled=fcm_enabled, model_label=label,
            max_workers=selected.get('agent_fcm_max_workers', 2))
        self._rehearsal_preview_mailbox.set_enabled(enabled and fcm_enabled)

    def _save_trial_rehearsal_preview(self, enabled):
        """Display preference only; safe to change without touching a live run."""
        if type(enabled) is not bool:
            return
        try:
            save_settings(load_settings() | {'visual_trial_rehearsal_popup': enabled})
        except (OSError, ValueError) as exc:
            self._sync_trial_rehearsal_preview()
            if self.visual_trials_view is not None:
                self.visual_trials_view.status.setText('Could not save rehearsal display: ' + str(exc))
            return
        self.settings['visual_trial_rehearsal_popup'] = enabled
        self._sync_trial_rehearsal_preview()

    def _queue_trial_rehearsal_preview(self, token, frame):
        """At most one queued Qt notification; PNGs stay in the bounded mailbox."""
        if getattr(self, '_closed', False) or token != self._visual_trial_token:
            return
        mailbox = self._rehearsal_preview_mailbox
        if mailbox.offer(token, frame):
            try:
                self.emit('visual_trial_progress', token=token, rehearsal_preview_ready=True)
            except RuntimeError:
                mailbox.take(token)

    def _clear_trial_rehearsal_preview(self):
        mailbox = getattr(self, '_rehearsal_preview_mailbox', None)
        if mailbox is not None:
            mailbox.clear()
        self._visual_trial_preview_settings = None

    def _save_trial_workflow(self, workflow):
        """Persist the next trial's workflow without modifying an active batch."""
        if self._visual_trial_token is not None:
            return
        from .visual_workflow import validate_workflow
        try:
            value = validate_workflow(workflow)
            save_settings(load_settings() | {'visual_trial_workflow': value})
        except (OSError, ValueError) as exc:
            self.visual_trials_view.status.setText('Could not save trial workflow: ' + str(exc))
            return
        self.settings['visual_trial_workflow'] = value

    def _save_trial_vision_defaults(self, overrides):
        """Persist only editable per-model perception choices, never a live run."""
        if self._visual_trial_token is not None:
            return
        from .vision_defaults import copy_overrides
        try:
            values = copy_overrides(overrides)
            save_settings(load_settings() | {'visual_observer_overrides': values})
        except (OSError, ValueError) as exc:
            self.visual_trials_view.status.setText('Could not save vision preferences: ' + str(exc))
            return
        self.settings['visual_observer_overrides'] = values
        sync = getattr(self.window, 'set_vision_observer_overrides', None)
        if callable(sync):
            sync(values)

    def _set_trial_hold(self, held):
        value = HOLD if held else ''
        existing = self.settings.get('operator_activity_hold', '')
        saved = load_settings()
        if existing not in ('', HOLD) or saved.get('operator_activity_hold', '') not in ('', HOLD):
            raise ValueError('Another operator activity owns the project hold.')
        if not held and existing != HOLD:
            raise ValueError('There is no trial pause to release.')
        save_settings(saved | {'operator_activity_hold': value})
        self.settings['operator_activity_hold'] = value
        _sync_trial_header(self, starting=held)
        service = getattr(self, 'code_assist_service', None)
        if service is not None:
            service.set_admission_hold(held)
        if self.visual_trials_view is not None:
            self.visual_trials_view.set_hold(held)

    def start_visual_trials(self, values):
        if self._closed or self._recovery_blocked():
            return
        self.open_visual_trials()
        if self._visual_trial_token is not None:
            return
        if self._activation is not None or self.recording or (self.job and self.job.is_alive()):
            self.visual_trials_view.status.setText('Finish or stop the current foreground action first.')
            return
        reserved = False
        try:
            from .visual_trials import TrialConfig
            config = TrialConfig(**values)
            # Canonicalize new-run metadata as well as the runtime route. Old
            # recorded configurations remain unchanged evidence of their runs.
            from .vision_defaults import native_observer_is_redundant
            catalog = list(getattr(self.visual_trials_view, '_catalog_rows', {}).values())
            if native_observer_is_redundant(self.current(), config.model_ids, catalog,
                                           config.visual_observer_model):
                config = replace(config, visual_observer_model='')
            if config.competition_mode and not os.environ.get('ARC_API_KEY', '').strip():
                raise ValueError('Competition Mode needs ARC_API_KEY in Pandora\'s host environment. '
                                 'Set it before launching Pandora, then click Run trials again.')
            self.visual_trials.reserve_benchmark()
            reserved = True
            self._set_trial_hold(True)
        except (OSError, ValueError, TypeError, RuntimeError) as exc:
            if reserved:
                self.visual_trials.release_benchmark()
            self.visual_trials_view.status.setText(str(exc))
            return
        self._visual_trial_token = uuid.uuid4().hex
        self._visual_trial_pause.clear()
        self._visual_trial_pending = (config, self.current() | {'visual_trial_workflow': config.visual_workflow})
        self._visual_trial_preview_settings = {key: self._visual_trial_pending[1].get(key)
            for key in ('agent_fcm_enabled', 'agent_fcm_model', 'agent_fcm_max_workers')}
        self._rehearsal_preview_mailbox.bind(self._visual_trial_token)
        self._sync_trial_rehearsal_preview()
        self.visual_trials_view.clear_results()
        self.visual_trials_view.set_running(True, draining=True)
        self.visual_trials_view.status.setText('Pausing project work · waiting for active workers to finish')
        self.window.set_status('Starting trials · waiting for project workers to finish safely', ongoing=True)
        self.idle.interrupt('Operator started visual trials; project checkpoint retained.')
        if self.live_active:
            self.set_live_session(False, cancel_active=False)
        if getattr(self, '_desktop_mode', False):
            self.stop_desktop_control('Visual trials own foreground inference')
        self.visual_trial_timer.start()
        self._poll_visual_trial_start()

    def _poll_visual_trial_start(self):
        if self._closed or self._deactivation is not None or self._recovery is not None:
            self.stop_visual_trials()
            return
        if self._visual_trial_pending is None:
            if self._visual_trial_token and self.visual_trials_view and self._visual_trial_started:
                elapsed = time.monotonic() - self._visual_trial_started
                self.visual_trials_view.clock.setText(f'Trial wall time {int(elapsed // 60)}:{int(elapsed % 60):02d}')
            return
        if self.idle.working() or self.idle.busy():
            return
        service = getattr(self, 'code_assist_service', None)
        if service is not None and not service.admission_drained():
            return
        config, settings = self._visual_trial_pending
        token = self._visual_trial_token
        pause = self._visual_trial_pause

        def work(cancel):
            try:
                from .arc_environment import ArcEnvironment, checked_catalog
                from .visual_trials import TrialRunner
                from .visual_experience import publish_experiences
                from .trial_models import TrialPlannerFactory
                if not config.competition_mode:
                    self.emit('visual_trial_progress', token=token, stage='Checking ARC in the active workspace')
                    games = checked_catalog(() if config.competition_rehearsal else config.environment_ids)
                    if cancel.is_set():
                        self.emit('visual_trial_progress', token=token, terminal=True, summary={'status': 'stopped'})
                        return
                self.emit('visual_trial_progress', token=token,
                          stage='Checking cached trial models and vision routing')
                with ExitStack() as resources:
                    factory = TrialPlannerFactory(settings, config, resources,
                        reasoning_client=lambda selected: self.reasoning_client(selected),
                        progress=lambda row: self.emit('visual_trial_progress', token=token, generation=row))
                    run_config, arena = config, None
                    environment_factory = lambda game_id, seed: ArcEnvironment(game_id, seed)
                    if config.competition_mode:
                        from .arc_competition import CompetitionArena
                        arena = resources.enter_context(CompetitionArena())
                        game_ids = tuple(row['game_id'] for row in arena.catalog())
                        run_config = replace(config, environment_ids=game_ids)
                        environment_factory = arena.environment
                    elif config.competition_rehearsal:
                        game_ids = tuple(row['game_id'] for row in games)
                        run_config = replace(config, environment_ids=game_ids)
                        environment_factory = lambda game_id, seed: ArcEnvironment(
                            game_id, seed, competition_rehearsal=True)
                    runner = TrialRunner(run_config, DATA / 'visual_trials' / 'runs',
                        environment_factory=environment_factory,
                        planner_factory=factory, profile_factory=factory.profile, storage=getattr(self.idle, 'storage', None),
                        manifest_factory=lambda profiles: capture_benchmark_manifest(profiles, settings=settings),
                        experience_sink=lambda packets: publish_experiences(packets, memory=self.memory,
                            budget=getattr(self.idle, 'storage', None)))
                    preview = (lambda event: self._queue_trial_rehearsal_preview(token, event)) if settings.get('agent_fcm_enabled') else None
                    summary = runner.run(cancel, pause,
                        lambda event: self.emit('visual_trial_progress', token=token, trial_event=event),
                        on_rehearsal_preview=preview)
                    if arena is not None:
                        summary = runner.record_competition_scorecard(arena.close(), status=summary['status'])
                self.emit('visual_trial_progress', token=token, terminal=True, summary=summary)
            except Exception as exc:
                self.emit('visual_trial_progress', token=token, terminal=True,
                    summary={'status': 'stopped' if cancel.is_set() else 'error', 'error': str(exc)})
        self._visual_trial_pending = None
        self._visual_trial_started = time.monotonic()
        if self.run(work, 'Starting local visual trials', kind='visual_trials'):
            self.window.set_status('Starting local visual trials · checking runtime configuration', ongoing=True)
            self.visual_trials_view.set_running(True)
        else:
            self._visual_trial_token = None
            self._clear_trial_rehearsal_preview()
            self.visual_trials.release_benchmark()
            _sync_trial_header(self)
            self.visual_trial_timer.stop()
            self.visual_trials_view.set_running(False)
            self.visual_trials_view.status.setText('Trials did not start. Project work remains paused.')

    def pause_visual_trials(self, paused):
        if self._visual_trial_token is None:
            return
        if paused:
            self._visual_trial_pause.set()
            self.visual_trials_view.status.setText('Pause requested · finishing the current decision')
        else:
            self._visual_trial_pause.clear()
            self.visual_trials_view.status.setText('Continuing trial')

    def stop_visual_trials(self):
        if self._visual_trial_pending is not None:
            self._visual_trial_pending = None
            self._visual_trial_token = None
            self._clear_trial_rehearsal_preview()
            self.visual_trials.release_benchmark()
            _sync_trial_header(self)
            self.visual_trial_timer.stop()
            if self.visual_trials_view:
                self.visual_trials_view.set_running(False)
                self.visual_trials_view.status.setText('Stopped before the trial · project work remains paused')
        elif self._visual_trial_token and self.job_kind == 'visual_trials':
            self.cancel.set()
            self._visual_trial_pause.clear()
            if self.visual_trials_view:
                self.visual_trials_view.status.setText('Stopping trial · keeping completed results')

    def handle_visual_trial_event(self, event):
        if event.get('catalog_finished'):
            self._visual_catalog_loading = False
            return
        if 'model_catalog' in event:
            if self.visual_trials_view is not None:
                self.visual_trials_view.set_model_catalog(event['model_catalog'])
                self.visual_trials_view.set_observer_devices(event.get('observer_devices', []))
            return
        if 'model_catalog_error' in event:
            if self.visual_trials_view is not None:
                self.visual_trials_view.model.setToolTip('Cached vision inventory unavailable: ' + event['model_catalog_error'])
            return
        if 'catalog' in event:
            if self.visual_trials_view is not None:
                self.visual_trials_view.set_catalog(event['catalog'])
            return
        if 'catalog_error' in event:
            if self.visual_trials_view is not None:
                self.visual_trials_view.environment.setToolTip('Environment catalog unavailable: ' + event['catalog_error'])
            return
        if event.get('token') != self._visual_trial_token:
            return
        view = self.visual_trials_view
        if event.get('rehearsal_preview_ready'):
            frames = self._rehearsal_preview_mailbox.take_all(event['token'])
            if view is not None:
                for frame in frames:
                    view.observe_rehearsal_preview(frame)
            return
        generation = event.get('generation')
        if isinstance(generation, dict):
            if generation.get('stage'):
                self.window.set_status(generation['stage'], ongoing=True)
                if view is not None:
                    view.status.setText(generation['stage'])
            else:
                self.window.set_generation_progress(generation, show_status=True)
                if view is not None:
                    from .generation_diagnostics import progress_text
                    view.status.setText(progress_text(generation, generation.get('elapsed_seconds', 0)))
            return
        if event.get('stage'):
            self.window.set_status(event['stage'], ongoing=True)
            if view is not None:
                view.status.setText(event['stage'])
            return
        if event.get('trial_event') and view is not None:
            view.observe(event['trial_event'])
        trial_event = event.get('trial_event') or {}
        message = {
            'preparing': trial_event.get('message'),
            'deciding': 'Trial decision · preparing image, context and model response',
            'invalid_decision': 'Checking response format · game unchanged; requesting correction',
            'recovery_attempt': 'Retrying the response · same game state',
            'decision': 'Applying the selected actions · waiting for the next observation',
            'paused': 'Trial paused · game and model state preserved',
            'recovery_paused': 'Trial recovery paused · review the error in Trials',
        }.get(trial_event.get('type'))
        if message:
            self.window.set_status(message, ongoing=trial_event.get('type') not in ('paused', 'recovery_paused'))
        if event.get('terminal'):
            self.visual_trial_timer.stop()
            self._visual_trial_token = None
            self._clear_trial_rehearsal_preview()
            self.visual_trials.release_benchmark()
            _sync_trial_header(self)
            summary = event.get('summary') or {}
            if view is not None:
                view.observe(summary)
                view.set_running(False)
                error = summary.get('error')
                if not error and summary.get('status') == 'error':
                    # Runner failures live on their episode result. Do not hide
                    # that diagnostic behind the generic terminal status.
                    error = next((row.get('reason') for row in reversed(summary.get('results') or [])
                                  if row.get('outcome') == 'error' and row.get('reason')), None)
                view.status.setText(str(error or f"Trial {summary.get('status', 'finished')} · projects remain paused"))
            self.window.set_status('Trial ' + str(summary.get('status', 'finished')) + ' · review results in Trials')

    def resume_projects_after_trials(self):
        if self._recovery_blocked():
            return
        if self._visual_trial_token is not None or self._visual_trial_pending is not None or (self.job and self.job.is_alive()):
            message = 'Finish or stop the current action before resuming projects.'
            self.window.set_status(message)
            if self.visual_trials_view:
                self.visual_trials_view.status.setText(message)
            return
        try:
            self._set_trial_hold(False)
        except (OSError, ValueError) as exc:
            self.window.set_status(str(exc))
            return
        self.update_code_assist_policy()
        from .group_control import resume_configured_idle
        resumed = resume_configured_idle(self)
        self.image_queue_timer.start()
        message = ('Projects resumed · waiting for quiet time.' if resumed else
                   'Trial pause lifted · projects follow your Activity settings.')
        status = self.window.work_status_strip.snapshot
        if status.get('hold_reason') == HOLD:
            self.window.set_work_status({'state': 'waiting', 'summary': message,
                                         'last_success': status.get('last_success', ''),
                                         'action': '' if resumed else 'activity'})
        self.window.set_status(message)
        if self.visual_trials_view:
            self.visual_trials_view.status.setText(message)

    def request_visual_trials_shutdown(self):
        """Begin cancellation/guest cleanup without waiting on Qt's thread."""
        self.stop_visual_trials()
        self.visual_trial_timer.stop()
        self.visual_trials.close()

    def close_visual_trials(self):
        self.request_visual_trials_shutdown()
        if self.job_kind == 'visual_trials' and self.job is not None and self.job.is_alive():
            self.cancel.set()
            self.job.join()  # The trial owns a private environment; close it before shared runtimes.
