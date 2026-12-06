"""Deterministic, two-turn image requests using the existing local image pipeline."""
from __future__ import annotations

import time

from PyQt6.QtCore import QTimer

from .session_commands import is_create_image_command


class ImageDialogMixin:
    def initialize_image_dialog(self):
        self._awaiting_image_description = False
        self._pending_recorded_image_input = None
        self.image_dialog_timer = QTimer(self.window)
        self.image_dialog_timer.setInterval(50)
        self.image_dialog_timer.timeout.connect(self._dispatch_recorded_image_input)

    def reset_image_dialog(self):
        if hasattr(self, 'cancel_image_queue'):
            self.cancel_image_queue()
        if hasattr(self, 'reset_conversation_tools'):
            self.reset_conversation_tools()
        self._awaiting_image_description = False
        self._pending_recorded_image_input = None
        self.image_dialog_timer.stop()

    def queue_recorded_image_input(self, event):
        """Only image commands/follow-ups bypass the ordinary Record→Send draft."""
        if not (self._awaiting_image_description or is_create_image_command(event.get('text'))):
            return False
        self._pending_recorded_image_input = dict(event)
        self.window.prompt.clear()
        self.window.set_status('Finishing transcription…')
        self.image_dialog_timer.start()
        return True

    def _dispatch_recorded_image_input(self):
        if self._closed or self._deactivation is not None or self._recovery is not None:
            self.reset_image_dialog()
            return
        # A transcript can arrive before its ASR worker releases the pipe.
        if self.job and self.job.is_alive():
            return
        event = self._pending_recorded_image_input
        self._pending_recorded_image_input = None
        self.image_dialog_timer.stop()
        if event:
            self.chat(event['text'], speaker_id=event.get('_manual_speaker_id', self.active_speaker_id),
                      speaker_source=event.get('_speaker_source', self.active_speaker_source), metadata=event)

    def _remember_image_dialog_turn(self, text, reply, speaker_id, speaker_source):
        self.window.append_message('You', text)
        messages = [{'role': 'user', 'content': text, 'speaker_id': speaker_id,
                     'speaker_source': speaker_source}]
        if self.current().get('memory_history_enabled', True):
            self._memory_call(self.memory.add_message, self.memory_session_id, 'user', text,
                              speaker_id=speaker_id, speaker_source=speaker_source or 'unknown')
        if reply:
            self.window.append_message('Harley', reply)
            messages.append({'role': 'assistant', 'content': reply})
            if self.current().get('memory_history_enabled', True):
                self._memory_call(self.memory.add_message, self.memory_session_id, 'assistant', reply)
        self.history = (self.history + messages)[-24:]
        self.update_character_state('user_message', text)

    def handle_image_dialog_input(self, text, *, speaker_id, speaker_source):
        command = is_create_image_command(text)
        if not (command or self._awaiting_image_description):
            return False
        if self._awaiting_image_description and text.casefold().strip(' .!?') in {
                'cancel', 'cancel image', 'cancel image request', 'never mind', 'nevermind'}:
            self.reset_image_dialog()
            self._remember_image_dialog_turn(text, 'Image request cancelled.', speaker_id, speaker_source)
            self.window.set_status('Image request cancelled')
            return True
        if self.image_job and self.image_job.is_alive():
            self.window.set_status('An image is already rendering · use Stop image before starting another')
            return True
        if command:
            self._awaiting_image_description = True
            reply = 'Okay, describe the image.'
            self._remember_image_dialog_turn(text, reply, speaker_id, speaker_source)
            self.window.set_status('Describe the image · your next turn is the image prompt')
            settings = self.current()
            if (self.live_active or settings.get('live_speak', True)) and not self.speech_muted:
                voice = self.response_voice_settings(settings)

                def acknowledge(cancel):
                    self.speak(reply, voice, cancel, time.perf_counter(), {}, buffered=True)
                    if not cancel.is_set():
                        self.emit('status', text='Describe the image · your next turn is the image prompt')

                # Use the normal conversational playback/cancellation path, with
                # fixed acknowledgement text and no reasoning inference.
                self.run(acknowledge, 'Preparing image request', kind='chat')
            return True
        self.window.image_request.setPlainText(text)
        if self.generate_image(text, fullscreen=True):
            self._awaiting_image_description = False
            self._remember_image_dialog_turn(text, None, speaker_id, speaker_source)
        return True
