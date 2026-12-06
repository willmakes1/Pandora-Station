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


def trial_settings(settings, model_id):
    """Trial model choice is scoped to the run; never persist the chosen model."""
    return dict(settings, agent_provider='llama_cached', agent_model=model_id)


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
        self.visual_trials = VisualInteractionService(self)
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

    def open_visual_trials(self):
        from .visual_trials_view import VisualTrialsView
        if self.visual_trials_view is None:
            self.visual_trials_view = VisualTrialsView(self.window, current_model=self.settings.get('agent_model'))
            self.visual_trials_view.run_requested.connect(self.start_visual_trials)
            self.visual_trials_view.pause_requested.connect(self.pause_visual_trials)
            self.visual_trials_view.stop_requested.connect(self.stop_visual_trials)
            self.visual_trials_view.resume_projects_requested.connect(self.resume_projects_after_trials)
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
                    notice(model_catalog=cached_visual_models())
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
        self.visual_trials_view.set_hold(bool(self.settings.get('operator_activity_hold')))
        self.visual_trials_view.show()
        self.visual_trials_view.raise_()
        self.visual_trials_view.activateWindow()

    def _set_trial_hold(self, held):
        value = HOLD if held else ''
        existing = self.settings.get('operator_activity_hold', '')
        if existing not in ('', HOLD):
            raise ValueError('Another operator activity owns the project hold.')
        save_settings(load_settings() | {'operator_activity_hold': value})
        self.settings['operator_activity_hold'] = value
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
        self._visual_trial_pending = (config, self.current().copy())
        self.visual_trials_view.clear_results()
        self.visual_trials_view.set_running(True, draining=True)
        self.visual_trials_view.status.setText('Pausing project work · waiting for active workers to finish')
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
                from .arc_environment import ArcEnvironment, catalog
                from .visual_decision import CachedVisualDecisionAdapter
                from .visual_trials import TrialRunner
                from .visual_experience import publish_experiences
                from .cached_llama import cached_models, cached_projector, cached_runtime_options
                models = cached_models()
                for model in config.model_ids:
                    if model not in models or cached_projector(model) is None:
                        raise ValueError(f'{model}: cached model and matching vision projector are required. No download was started.')
                def planner(model_id):
                    return CachedVisualDecisionAdapter(self.reasoning_client(trial_settings(settings, model_id)), model_id)
                def profile(model_id):
                    selected = trial_settings(settings, model_id)
                    return {**{key: selected.get(key) for key in PROFILE_KEYS},
                            'cached_runtime_options': cached_runtime_options(selected)}
                with ExitStack() as resources:
                    run_config, arena = config, None
                    environment_factory = lambda game_id, seed: ArcEnvironment(game_id, seed)
                    if config.competition_mode:
                        from .arc_competition import CompetitionArena
                        arena = resources.enter_context(CompetitionArena())
                        game_ids = tuple(row['game_id'] for row in arena.catalog())
                        run_config = replace(config, environment_ids=game_ids)
                        environment_factory = arena.environment
                    elif config.competition_rehearsal:
                        game_ids = tuple(row['game_id'] for row in catalog())
                        run_config = replace(config, environment_ids=game_ids)
                        environment_factory = lambda game_id, seed: ArcEnvironment(
                            game_id, seed, competition_rehearsal=True)
                    runner = TrialRunner(run_config, DATA / 'visual_trials' / 'runs',
                        environment_factory=environment_factory,
                        planner_factory=planner, profile_factory=profile, storage=getattr(self.idle, 'storage', None),
                        manifest_factory=lambda profiles: capture_benchmark_manifest(profiles, settings=settings),
                        experience_sink=lambda packets: publish_experiences(packets, memory=self.memory,
                            budget=getattr(self.idle, 'storage', None)))
                    summary = runner.run(cancel, pause, lambda event: self.emit('visual_trial_progress', token=token, trial_event=event))
                    if arena is not None:
                        summary = runner.record_competition_scorecard(arena.close(), status=summary['status'])
                self.emit('visual_trial_progress', token=token, terminal=True, summary=summary)
            except Exception as exc:
                self.emit('visual_trial_progress', token=token, terminal=True,
                    summary={'status': 'stopped' if cancel.is_set() else 'error', 'error': str(exc)})
        self._visual_trial_pending = None
        self._visual_trial_started = time.monotonic()
        if self.run(work, 'Starting local visual trials', kind='visual_trials'):
            self.visual_trials_view.set_running(True)
        else:
            self._visual_trial_token = None
            self.visual_trials.release_benchmark()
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
            self.visual_trials.release_benchmark()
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
        if event.get('trial_event') and view is not None:
            view.observe(event['trial_event'])
        if event.get('terminal'):
            self.visual_trial_timer.stop()
            self._visual_trial_token = None
            self.visual_trials.release_benchmark()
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

    def resume_projects_after_trials(self):
        if self._visual_trial_token is not None or (self.job and self.job.is_alive()):
            if self.visual_trials_view:
                self.visual_trials_view.status.setText('Finish or stop the trial before resuming projects.')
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
        message = 'Project work resumed from its saved agenda.' if resumed else 'Trial hold released · project work follows your existing activity settings.'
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
