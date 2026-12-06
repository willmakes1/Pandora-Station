"""Explicit user-owned browser sessions, separate from autonomous idle activity."""
from __future__ import annotations

import threading

from PyQt6.QtCore import QTimer
from PyQt6.QtWidgets import QInputDialog

from .session_commands import desktop_control_command, is_create_image_command


class DesktopControllerMixin:
    def initialize_desktop_session(self):
        self.desktop_control = None
        self.desktop_agent = None
        self.desktop_job = None
        self.desktop_cleanup = None
        self.desktop_cancel = threading.Event()
        self._desktop_mode = False
        self._desktop_pending = None
        self._desktop_recorded = None
        self._desktop_task_id = 0
        self._speech_input_generation = 0
        self._pending_live_generation = None
        self.desktop_timer = QTimer(self.window)
        self.desktop_timer.setInterval(50)
        self.desktop_timer.timeout.connect(self._dispatch_desktop_task)

    def set_desktop_control(self, enabled):
        if not enabled:
            self.stop_desktop_control('Browser control stopped')
            return
        if self._recovery_blocked():
            self.window.set_desktop_control(False)
            return
        if self.desktop_cleanup is not None and self.desktop_cleanup.is_alive():
            self.window.set_desktop_control(False)
            self.window.set_status('Finishing the previous browser session · try again shortly')
            return
        if self._desktop_mode:
            return
        try:
            from .desktop_control import DesktopControl
            from .desktop_agent import DesktopAgent, CachedGemmaDesktopPlanner
            if self.desktop_control is None:
                self.desktop_control = DesktopControl()
                self.desktop_control.stopped.connect(self._desktop_stopped)
                self.desktop_control.statusChanged.connect(self.window.set_status)
            targets = self.desktop_control.list_targets()
            if not targets:
                raise RuntimeError('Open Chrome, Edge, or Firefox, then choose Control browser again.')
            labels = [f"{row['browser']} · {row['title'][:150]}  [{row['id']}]" for row in targets]
            chosen, accepted = QInputDialog.getItem(self.window, 'Control browser',
                'Choose the browser window · Shift+Esc always stops control', labels, 0, False)
            if not accepted:
                self.window.set_desktop_control(False)
                return
            target = targets[labels.index(chosen)]
            self.desktop_control.start('Waiting for a user instruction', target_id=target['id'])
            settings = self.current()
            if settings.get('agent_provider') == 'qwen3_omni':
                planner = CachedGemmaDesktopPlanner(client=self.client(settings),
                    model_id=settings['agent_model'], owns_client=False)
            else:
                planner = CachedGemmaDesktopPlanner(gpu=settings.get('image_gpu_device') != 'cpu',
                                                    gpu_device=settings.get('image_gpu_device', 'auto'))
            self.desktop_agent = DesktopAgent(self.desktop_control, planner=planner)
            self._desktop_mode = True
            self.window.set_desktop_control(True)
            self.window.set_status('Browser control ready · type or say the task · Shift+Esc stops')
            self.idle.user_activity()
        except Exception as exc:
            self.stop_desktop_control('Browser control unavailable')
            self.window.set_status(str(exc))

    def _desktop_stopped(self, reason):
        # A queued old-session stop must not revoke a newly granted session.
        if (self.desktop_control is None or not self.desktop_control.active) and (
                self._desktop_mode or self.desktop_agent is not None):
            self.stop_desktop_control(reason)

    def interrupt_desktop_task(self):
        self._desktop_pending = self._desktop_recorded = None
        self.desktop_timer.stop()
        self._desktop_task_id += 1
        self.desktop_cancel.set()
        if self.desktop_agent is not None:
            self.desktop_agent.cancel_current()

    def stop_desktop_control(self, reason='Browser control stopped'):
        # Revoke speech already captured for the old browser session, including
        # ASR results and onset notifications still queued across threads. Keep
        # the microphone open: a new utterance captures the new generation.
        self._speech_input_generation += 1
        self.live_pending = None
        self._pending_live_generation = None
        self._pending_live_metadata = self._turn_metadata = None
        self.live_revision = -1
        transcript, self._transcript_metadata = self._transcript_metadata, None
        if transcript and self.window.prompt.toPlainText() == transcript.get('text'):
            self.window.prompt.clear()
        self._pending_recorded_image_input = None
        self.image_dialog_timer.stop()
        if self.job_kind in {'asr', 'live_asr'}:
            self.cancel.set()
        self._desktop_mode = False
        self._desktop_pending = self._desktop_recorded = None
        self._desktop_task_id += 1
        self.desktop_timer.stop()
        self.interrupt_desktop_task()
        agent, self.desktop_agent = self.desktop_agent, None
        if self.desktop_control is not None and self.desktop_control.active:
            self.desktop_control.stop(reason)
        self.window.set_desktop_control(False)
        if agent is not None:
            def close_agent():
                try:
                    agent.close()
                except Exception as exc:
                    self.emit('desktop_notice', text='Browser vision cleanup: ' + str(exc))
            self.desktop_cleanup = threading.Thread(target=close_agent, daemon=True,
                                                     name='Pandora browser vision stop')
            self.desktop_cleanup.start()
        if not self._closed:
            self.window.set_status(reason)

    def close_desktop_session(self):
        self.stop_desktop_control('Browser control stopped')
        if self.desktop_cleanup is not None:
            self.desktop_cleanup.join(timeout=15)
            if self.desktop_cleanup.is_alive():
                raise RuntimeError('Browser vision worker is still shutting down.')

    def queue_recorded_desktop_input(self, event):
        if not (self._desktop_mode or desktop_control_command(event.get('text'))):
            return False
        # Stop is immediate; it does not wait for an ASR pipe to finish.
        if desktop_control_command(event.get('text')) == 'stop':
            self.stop_desktop_control()
            return True
        self.interrupt_desktop_task()
        self._desktop_recorded = dict(event)
        self.window.prompt.clear()
        self.desktop_timer.start()
        return True

    def route_desktop_input(self, text, *, speaker_id=None, speaker_source=None):
        command = desktop_control_command(text)
        if command:
            self.set_desktop_control(command == 'start')
            return True
        if not self._desktop_mode:
            return False
        if is_create_image_command(text) or self._awaiting_image_description:
            self.interrupt_desktop_task()
            return False
        text = str(text).strip()
        if not text:
            return True
        if len(text) > 2000:
            self.window.set_status('Keep a browser task under 2,000 characters')
            return True
        self.interrupt_desktop_task()
        self._desktop_task_id += 1
        self._desktop_pending = (text, speaker_id, speaker_source, self._desktop_task_id)
        self.interrupt_speech()
        self.desktop_timer.start()
        self.window.set_status('Browser instruction queued · stopping the previous action')
        self.idle.user_activity()
        return True

    def _dispatch_desktop_task(self):
        if self._closed or self._deactivation is not None or self._recovery is not None:
            self.stop_desktop_control()
            return
        if self.job is not None and self.job.is_alive():
            return
        if self._desktop_recorded is not None:
            event, self._desktop_recorded = self._desktop_recorded, None
            self.chat(event['text'], speaker_id=event.get('_manual_speaker_id', self.active_speaker_id),
                      speaker_source=event.get('_speaker_source', self.active_speaker_source), metadata=event)
        if not self._desktop_mode or self._desktop_pending is None:
            self.desktop_timer.stop()
            return
        if self.desktop_job is not None and self.desktop_job.is_alive():
            return
        if self.idle.working():
            self.idle.user_activity()
            return
        text, speaker, source, identifier = self._desktop_pending
        self._desktop_pending = None
        self.desktop_timer.stop()
        try:
            self.desktop_control.focus_target()
        except Exception as exc:
            self.stop_desktop_control(str(exc))
            return
        self.desktop_cancel = threading.Event()
        cancel, agent = self.desktop_cancel, self.desktop_agent
        self._remember_image_dialog_turn(text, None,
            self.active_speaker_id if speaker is None else speaker,
            self.active_speaker_source if source is None else source)
        self.window.set_status('Observing the selected browser · Shift+Esc stops')

        def task():
            try:
                # Vision owns its selected image GPU for this explicit browser
                # task. Speech on the other card remains resident.
                from .compute_policy import devices_share_gpu, native_resides_on_gpu
                settings = self.current()
                if settings.get('agent_provider') == 'qwen3_omni':
                    self._prepare_omni_compute(settings)
                elif settings.get('image_gpu_device') != 'cpu' and devices_share_gpu(settings, 'image', 'reasoning'):
                    self._release_cached_llama_gpu()
                    if native_resides_on_gpu(self.native_agent):
                        self.native_agent.close()
                        self.resident_reasoning = None
                agent.run(text, cancel, on_event=lambda event: self.emit(
                    'desktop_event', desktop_task_id=identifier, event=event))
            except Exception as exc:
                self.emit('desktop_event', desktop_task_id=identifier,
                          event={'type': 'desktop_finished', 'status': 'error', 'reason': str(exc)})

        self.desktop_job = threading.Thread(target=task, daemon=True, name='Pandora browser task')
        self.desktop_job.start()

    def handle_desktop_event(self, event):
        if event.get('desktop_task_id') != self._desktop_task_id or not self._desktop_mode:
            return
        detail = event.get('event') or {}
        kind = detail.get('type')
        if kind == 'desktop_finished':
            reason = str(detail.get('reason') or detail.get('status') or 'Browser task finished')[:1000]
            self.window.append_message('Harley · browser', reason)
            self.history = (self.history + [{'role': 'assistant', 'content': reason}])[-24:]
            if self.current().get('memory_history_enabled', True):
                self._memory_call(self.memory.add_message, self.memory_session_id, 'assistant', reason)
            self.window.set_status(reason + ' · Shift+Esc stops control')
        else:
            self.window.set_status(str(detail.get('text') or detail.get('reason') or 'Observing browser')[:300])
