"""Qt controller: worker threads for local chat, speech, acquisition and playback."""
from __future__ import annotations

import json
import hashlib
import os
from pathlib import Path
import queue
import re
import subprocess
import sys
import threading
import uuid
import time
import webbrowser

from PyQt6.QtCore import QObject, QEvent, QTimer, pyqtSignal
from PyQt6.QtWidgets import QApplication, QDialog, QFileDialog, QInputDialog, QMessageBox

from .audio import Player, Recorder, QueuedPlayback, AdaptiveChunkBuffer
from .cache import ModelCache, CacheMissing
from .config import ROOT, DATA, SHARED_DATA, PROFILE_ID, DEFAULTS, load_settings, save_settings, atomic_json, profile_environment
from .conversation import OllamaClient, LlamaCppClient, LocalServiceError, SentenceChunker, bounded_messages, conversation_budget
from .gui import MainWindow
from .persona import build_system_prompt, voice_options
from .runtime import SpeechRuntime
from .samples import SampleLibrary, youtube_search_url
from .training_runtime import TrainingRuntime
from .voice_profiles import list_trained_voices, validate_adapter
from .capture_controller import CaptureControllerMixin, capture_origin
from .session_commands import is_deactivate_command, desktop_control_command
from .image_dialog import ImageDialogMixin
from .desktop_controller import DesktopControllerMixin
from .conversation_controller import ConversationControllerMixin
from .conversation_status import ChatRetry
from .user_updates_controller import UserUpdatesControllerMixin
from .image_queue import ImageQueueMixin
from .data_cleanup_controller import DataCleanupMixin
from .code_assist_controller import CodeAssistControllerMixin
from .omni_controller import OmniControllerMixin
from .visual_trials_controller import VisualTrialsControllerMixin
from .installation_controller import InstallationControllerMixin
from .platform_runtime import venv_python

IMAGE_COMPUTE_MODES = {"auto", "cpu", "metal", "gpu_shared", "gpu_image_priority"}
# Auto renders on the image GPU only when this much is already free there
# (DreamShaper peaked near 3.1 GB total on the GTX 1660); nothing is unloaded for it.
AUTO_IMAGE_GPU_FREE_MIB = 3584


class Events(QObject):
    event = pyqtSignal(dict)


class _RecoveryWindowGuard(QObject):
    def __init__(self, controller):
        super().__init__(controller.window)
        self.controller = controller

    def eventFilter(self, obj, event):
        if event.type() == QEvent.Type.Close and not self.controller._closed:
            # aboutToQuit is too late to cancel an exit after a failed RAM save.
            # The final close is admitted only after the async drain/save succeeds.
            event.ignore()
            self.controller.deactivate_harley()
            return True
        return False


class _SpeechCancellation:
    """Combine user cancellation and a producer failure without hiding that failure."""
    def __init__(self, user_cancel, aborted):
        self.user_cancel, self.aborted = user_cancel, aborted

    def is_set(self):
        return self.user_cancel.is_set() or self.aborted.is_set()

    def set(self):
        self.aborted.set()


class Controller(InstallationControllerMixin, VisualTrialsControllerMixin, OmniControllerMixin, CodeAssistControllerMixin, DataCleanupMixin, ImageQueueMixin, UserUpdatesControllerMixin, ConversationControllerMixin, DesktopControllerMixin, ImageDialogMixin, CaptureControllerMixin):
    def __init__(self, window: MainWindow, *, memory_store=None, character_state=None, start_idle=True, recovery_service=None, storage_budget=None):
        self.window = window
        self._closed = False
        self._private_analysis_active = False
        self._private_analysis_request = None
        self._group_mode = 'awake'
        self.initialize_conversation_tools()
        self.initialize_image_queue()
        self.initialize_image_dialog()
        self.initialize_desktop_session()
        self._recovery = None
        self._recovery_service = recovery_service
        self._event_generation = 0
        self._start_idle = start_idle
        self._activation = None
        self._activation_notice = ""
        self._deactivation = None
        self.deactivation_timer = QTimer(window)
        self.deactivation_timer.setInterval(50)
        self.deactivation_timer.timeout.connect(self._poll_deactivation)
        self.recovery_timer = QTimer(window)
        self.recovery_timer.setInterval(50)
        self.recovery_timer.timeout.connect(self._poll_recovery)
        self._recovery_guard = _RecoveryWindowGuard(self)
        window.installEventFilter(self._recovery_guard)
        self.events = Events()
        self.events.event.connect(self.handle)
        self.cache = ModelCache()
        self.library = SampleLibrary()
        self.speech = SpeechRuntime()
        self.live_speech = SpeechRuntime()
        self.asr = SpeechRuntime()
        # Whisper is an opaque native call: discard stale text but let ordinary
        # in-flight transcription finish, preserving the resident model.
        self.asr.cancel_grace_seconds = 30.0
        self.training = TrainingRuntime()
        self.player = Player()
        self.recorder = Recorder()
        self.recording = False
        self.cancel = threading.Event()
        self.job = None
        self.history = []
        self._active_turn = {}
        self._chat_retry = None
        self.listened = set()
        self.settings = load_settings(startup=True)
        self.initialize_visual_trials()
        for runtime in (self.speech, self.live_speech, self.asr):
            runtime.enabled = bool(self.settings.get('speech_models_enabled', True))
        from .memory import MemoryStore
        from .character_state import CharacterState
        self.memory = memory_store if memory_store is not None else MemoryStore()
        from .storage_budget import StorageBudget
        self.storage = storage_budget if storage_budget is not None else StorageBudget(ROOT if DATA.is_relative_to(ROOT) else DATA)
        self.initialize_user_updates()
        window.queue_code_request = self.queue_code_request
        window.attachment_storage = self.storage
        self.memory.set_persistence_storage(self.storage)
        self._memory_startup_pending = self.memory.persistence_status().get('mode') == 'ram'
        if self._memory_startup_pending:
            self.storage.start()
        self.character_state = character_state if character_state is not None else CharacterState()
        self.memory_session_id = None
        self.active_speaker_id = ''
        self.active_speaker_source = ''
        self._turn_metadata = None
        self._transcript_metadata = None
        self._live_speaker_id = ''
        self._live_memory_session = None
        self._pending_live_metadata = None
        self._memory_error = ""
        self._avatar_speaking = False
        saved_mode = self.settings.get("image_compute_mode", "cpu")
        self.active_image_compute_mode = saved_mode if isinstance(saved_mode, str) and saved_mode in IMAGE_COMPUTE_MODES else "cpu"
        self._auto_compute_role = "voice"
        self._image_mode_switching = False
        self._studio_stopped_for_mode = False
        self._studio_gpu_active = False
        self.voice_key = None
        self.live_voice_key = None
        self.resident_reasoning = None
        self.native_agent = None
        self.gemma_agent = None
        self.omni_agent = None
        self._omni_owns_compute = False
        self._omni_gpu_image_active = False
        from .cached_llama import CachedLlamaServer
        from .ollama_service import OllamaService
        self.cached_llama = CachedLlamaServer()
        self.ollama_service = OllamaService()
        self.image_runtime = None
        self.image_job = None
        self.image_cancel = threading.Event()
        self.image_request_id = 0
        self.job_kind = None
        self.live_capture = None
        self.live_active = False
        self.live_session_id = 0
        self.live_revision = 0
        self.live_pending = None
        self.active_speech_cancel = None
        self.speech_muted = bool(self.settings.get("speech_muted", False))
        self.chat_epoch = 0
        self.action_id = 0
        self.record_timer = QTimer(window)
        self.record_timer.setSingleShot(True)
        self.record_timer.timeout.connect(self.finish_recording)
        self.live_timer = QTimer(window)
        self.live_timer.setInterval(25)
        self.live_timer.timeout.connect(self._dispatch_live)
        self.external_training_path = None
        self.training_timer = QTimer(window)
        self.training_timer.setInterval(1000)
        self.training_timer.timeout.connect(self._poll_external_training)
        self._discover_existing_paths()
        if self.settings.get("agent_model"):
            window.set_agent_models([self.settings["agent_model"]])
        window.apply_settings(self.settings)
        if hasattr(window, 'visual_monitor_requested'):
            from .visual_monitor import MonitorController
            self.visual_monitor = MonitorController(self)
        window.send_requested.connect(self.chat)
        if hasattr(window, 'retry_chat_requested'):
            window.retry_chat_requested.connect(self.retry_chat)
        if hasattr(window, 'questions_requested'):
            window.questions_requested.connect(self.open_pending_questions)
        if hasattr(window, 'send_images_requested'):
            window.send_images_requested.connect(lambda text, paths: self.chat(text, metadata={'image_paths':list(paths)}))
        if hasattr(window, 'send_attachments_requested'):
            window.send_attachments_requested.connect(lambda text, metadata: self.chat(text, metadata=metadata))
        window.preview_requested.connect(self.preview)
        window.stop_requested.connect(self.stop)
        window.record_requested.connect(self.record)
        if hasattr(window, "live_session_requested"):
            window.live_session_requested.connect(self.set_live_session)
            window.speech_interrupt_requested.connect(self.interrupt_speech)
            window.speech_muted_requested.connect(self.set_speech_muted)
        window.refresh_requested.connect(self.refresh)
        window.start_ollama_requested.connect(self.start_ollama)
        window.save_requested.connect(self.save_and_prepare)
        if hasattr(window, 'improve_button'):
            window.improve_button.clicked.connect(self.open_improvement_view)
        window.memory_action_requested.connect(self.memory_action)
        window.save_memory_requested.connect(self.save_memory)
        window.memory_panel.imported_memory_requested.connect(self.review_imported_memory)
        window.save_avatar_requested.connect(self.save_avatar)
        if hasattr(window, "save_agent_requested"):
            window.save_agent_requested.connect(self.save_agent)
        if hasattr(window, 'save_workspace_requested'):
            window.save_workspace_requested.connect(self.save_workspace_settings)
        if hasattr(window, 'agent_profiles_requested'):
            window.agent_profiles_requested.connect(self.open_agent_profiles)
            from .agent_profiles import ProfileStore
            profile = ProfileStore().get(PROFILE_ID)
            window.profile_status.setText(profile['name'])
            window.profile_status.setToolTip('Active profile: ' + profile['data_root'])
        if hasattr(window, 'settings_workspace'):
            window.settings_workspace.resume_imported_work_requested.connect(self.resume_imported_work)
            self._sync_import_review()
        if hasattr(window, "generate_image_requested"):
            window.generate_image_requested.connect(self.generate_image)
            window.saved_images_requested.connect(self.refresh_saved_images)
            window.saved_image_selected.connect(self.select_saved_image)
            window.delete_images_requested.connect(lambda: self.delete_data('images'))
            window.delete_saved_image_requested.connect(self.delete_saved_image)
            window.save_image_requested.connect(self.save)
            if hasattr(window, "choose_image_references_requested"):
                window.choose_image_references_requested.connect(self.choose_image_references)
            if hasattr(window, "image_compute_mode_requested"):
                window.image_compute_mode_requested.connect(self.set_image_compute_mode)
            if hasattr(window, "stop_image_requested"):
                window.stop_image_requested.connect(self.stop_image)
        window.download_requested.connect(self.download)
        window.installation_setup_requested.connect(self.open_installation_setup)
        window.register_requested.connect(self.register)
        window.import_sample_requested.connect(self.import_sample)
        window.youtube_import_requested.connect(self.import_youtube)
        window.search_samples_requested.connect(self.search_samples)
        window.sample_play_requested.connect(self.play_sample)
        window.sample_review_requested.connect(self.review_sample)
        window.sample_use_requested.connect(self.use_sample)
        if hasattr(window, "sample_transcript_requested"):
            window.sample_transcript_requested.connect(self.review_training_transcript)
        if hasattr(window, "sample_asr_requested"):
            window.sample_asr_requested.connect(self.draft_sample_transcript)
        if hasattr(window, "warmup_requested"):
            window.warmup_requested.connect(self.warmup_voice)
        from .joint_work_view import JointWorkView
        self.joint_work = JointWorkView(self)
        window.joint_work_requested.connect(self.joint_work.open)
        window.activate_harley_requested.connect(self.activate_harley)
        window.speech_models_enabled_requested.connect(self.set_speech_models_enabled)
        window.deactivate_harley_requested.connect(self.deactivate_harley)
        window.desktop_control_requested.connect(self.set_desktop_control)
        if hasattr(window, 'agent_web_policy_changed'):
            window.agent_web_policy_changed.connect(self.save_agent_web_policy)
            window.agent_browser_requested.connect(self.open_agent_browser)
        if hasattr(window, 'think_about_file_requested'):
            window.think_about_file_requested.connect(self.open_private_files)
        if hasattr(window, "train_voice_requested"):
            window.train_voice_requested.connect(self.train_voice)
        if hasattr(window, "training_cancel_requested"):
            window.training_cancel_requested.connect(self.cancel_training)
        if hasattr(window, "trained_voice_requested"):
            window.trained_voice_requested.connect(self.use_trained_voice)
        if hasattr(window, "trained_voice_chat_requested"):
            window.trained_voice_chat_requested.connect(self.test_trained_voice_in_chat)
        window.legacy_requested.connect(self.legacy)
        if hasattr(window, "sample_remove_requested"):
            window.sample_remove_requested.connect(self.remove_sample)
        if hasattr(window, "clear_requested"):
            window.clear_requested.connect(self.clear_chat)
        window.agent_provider.currentIndexChanged.connect(lambda: self.refresh())
        if hasattr(window, "agent_model_variant"):
            window.agent_model_variant.currentIndexChanged.connect(lambda: self.refresh())
        if hasattr(window, "image_model"):
            window.image_model.currentIndexChanged.connect(lambda: self.refresh())
        self.refresh()
        self.restore_last_image()
        from .idle_runtime import IdleCoordinator
        from .performance_timeline import LiveToolStatus
        self.live_tools = LiveToolStatus()
        self.idle = IdleCoordinator(self, start_timer=False, storage=self.storage, initialize=False)
        if hasattr(window, 'kanban_panel'):
            from .kanban_controller import KanbanController
            self.kanban = KanbanController(self)
        self.memory_status_timer = QTimer(window)
        self.memory_status_timer.setInterval(1000)
        self.memory_status_timer.timeout.connect(self._poll_memory_status)
        self.memory_status_timer.start()
        self.activation_timer = QTimer(window)
        self.activation_timer.setInterval(500)
        self.activation_timer.timeout.connect(self._update_activation_status)
        self.activation_timer.start()
        self._update_activation_status()
        self.restore_image_queue()
        if self._memory_startup_pending:
            self.window.setEnabled(False)
            self.window.set_status('Checking workspace storage before opening memory', ongoing=True)
            self._poll_memory_status()
        else:
            self._finish_memory_startup()

    def _finish_memory_startup(self):
        """Open the graph only after its shared checkpoint budget is ready."""
        if self._memory_startup_pending and not getattr(self, '_memory_prepared', False):
            if getattr(self, '_memory_startup_worker', None) is None:
                self.window.set_status('Opening local memory · preparing saved checkpoint', ongoing=True)
                def progress(text):
                    if not self._closed:
                        self.emit('memory_startup_progress', text=text)
                def prepare():
                    error = ''
                    try:
                        self.memory.prepare(progress)
                    except Exception as exc:
                        error = str(exc)
                    if not self._closed:
                        self.emit('memory_prepared', error=error)
                self._memory_startup_worker = threading.Thread(target=prepare,
                    name='Pandora memory startup', daemon=True)
                self._memory_startup_worker.start()
            return
        self.window.set_status('Restoring conversation and agent state', ongoing=True)
        if not self.initialize_memory():
            self._memory_startup_pending = True
            self._memory_startup_failed = True
            self.window.setEnabled(True)
            self.window.set_status('Local memory could not open. Resolve the Memory tab error and restart Pandora.')
            return
        self._memory_startup_pending = False
        baseline_error = None
        if self._start_idle:
            try:
                self.window.set_status('Checking the recovery baseline', ongoing=True)
                self._get_recovery_service().ensure_baseline(self.current(), source='user')
            except (ValueError, RuntimeError, OSError) as exc:
                baseline_error = str(exc)
                self.settings['reflection_enabled'] = False
                self.window.apply_settings({'reflection_enabled': False})
        self.idle.update_policy()
        if self._start_idle and baseline_error is None:
            self.idle.start_scheduler()
        self.idle.refresh()
        self.window.set_status('Preparing tools and synchronizing configuration', ongoing=True)
        self.initialize_code_assist()
        self.initialize_configuration_capture()
        self.window.setEnabled(True)
        if baseline_error:
            self.window.set_status('Automatic idle is paused: recovery baseline could not be saved. ' + baseline_error)
        elif self.memory.persistence_status().get('mode') == 'ram':
            self.window.set_status('Local RAM memory ready · disk checkpoints enabled')
        else:
            self.window.set_status('Local memory and tools ready')
        self._refresh_memory_persistence_status()

    def _refresh_memory_persistence_status(self):
        status = self.memory.persistence_status()
        self.window.memory_panel.set_persistence_status(status)
        error = status.get('error')
        if error and error != getattr(self, '_memory_save_error', None):
            self.window.set_status('Memory checkpoint failed · ' + str(error))
        self._memory_save_error = error

    def _poll_memory_status(self):
        if self._closed or self._deactivation is not None:
            return
        if self._memory_startup_pending and not getattr(self, '_memory_startup_failed', False):
            inventory = self.storage.snapshot()
            if inventory['known'] and not inventory['stale']:
                self._finish_memory_startup()
                if self._memory_startup_pending:
                    return  # A background graph import must never be waited on by Qt.
            else:
                self.window.memory_panel.persistence_status.setText(
                    'RAM memory · waiting for storage inventory: ' + str(inventory.get('error') or 'scanning'))
                return
        self._refresh_memory_persistence_status()

    def initialize_memory(self):
        try:
            self._initialize_speakers()
            sessions = self.memory.list_sessions(limit=1)
            session = sessions[0]["id"] if sessions else self.memory.start_session("Conversation")
            self._restore_memory_session(session)
            self._memory_call(self.memory.sync_character, self.current(), session)
            self.window.set_character_state(self.character_state.snapshot())
            self.refresh_memory()
            return True
        except (OSError, RuntimeError, ValueError) as exc:
            self.window.memory_panel.status.setText("Local memory unavailable: " + str(exc))
            return False

    def _initialize_speakers(self):
        def existing(identifier):
            return (isinstance(identifier, str) and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.:-]{0,95}', identifier)
                    and self.memory.get_speaker(identifier))
        primary = existing(self.settings.get('primary_speaker_id'))
        if not primary:
            label = ''.join(ch for ch in str(self.settings.get('user_title') or 'User') if ch.isprintable()).strip()[:120] or 'User'
            primary = self.memory.create_speaker(label, source='user')
        self.primary_speaker_id = primary['id']
        if 'active_speaker_id' not in self.settings:
            self.active_speaker_id = primary['id']
            self.active_speaker_source = 'primary_user_assumption'
        else:
            selected = self.settings.get('active_speaker_id', '')
            self.active_speaker_id = selected if existing(selected) else ''
            source = self.settings.get('active_speaker_source', 'manual')
            self.active_speaker_source = (source if source in {'manual', 'primary_user_assumption'} else 'manual') if self.active_speaker_id else ''
        updates = {'primary_speaker_id': self.primary_speaker_id, 'active_speaker_id': self.active_speaker_id,
                   'active_speaker_source': self.active_speaker_source}
        if any(self.settings.get(key) != value for key, value in updates.items()):
            save_settings(load_settings() | updates)
        self.settings.update(updates)

    def _restore_memory_session(self, session):
        self._forget_chat_retry()
        self._active_turn = {}
        self.memory_session_id = session
        budget = conversation_budget(self.current())
        rows = self.memory.recent_messages(session, limit=min(50, budget['max_turns']), max_chars=budget['max_chars'])
        self.history = [{key: row[key] for key in ('role', 'content', 'speaker_id', 'speaker_source', 'id') if key in row}
                        for row in rows if row.get("role") in {"user", "assistant"}]
        self.window.clear_chat()
        for row in self.history:
            self.window.append_message(row["role"], row["content"])

    def compose_chat_prompt(self, settings, query="", session_id=None):
        from .avatar_commands import current_wardrobe_instruction
        prompt = build_system_prompt(settings)
        if settings.get("memory_context_enabled", True) and settings.get("memory_instruction", ""):
            prompt += "\n\n" + settings["memory_instruction"]
        if settings.get("avatar_enabled", True) and settings.get("avatar_instruction", "") and not settings.get('conversation_tools_enabled', True):
            prompt += "\n\n" + settings["avatar_instruction"]
        if settings.get("avatar_enabled", True):
            prompt += "\n\n" + current_wardrobe_instruction()
        instruction = self.conversation_instruction(settings)
        if instruction:
            prompt += '\n\n' + instruction
        from .persona import autonomy_instruction
        decision_policy = autonomy_instruction(settings)
        if decision_policy and decision_policy not in prompt:
            prompt += '\n\n' + decision_policy
        return prompt

    def _memory_call(self, operation, *args, default=None, **kwargs):
        if self._closed:
            return default
        try:
            return operation(*args, **kwargs)
        except (OSError, RuntimeError, ValueError) as exc:
            self._memory_error = "Local memory unavailable · reply continues: " + str(exc)
            self.emit("memory_status", text=self._memory_error)
            return default

    def _speaker_description(self, identifier, *, source=None):
        if not identifier: return {'label': 'Unidentified', 'provisional': True, 'source': 'unidentified'}
        row = self._memory_call(self.memory.get_speaker, identifier, default=None)
        if not row: return {'label': 'Unidentified', 'provisional': True, 'source': 'unidentified'}
        source = source or (self.active_speaker_source if identifier == self.active_speaker_id else 'manual')
        return {'id': row['id'], 'label': row['label'], 'provisional': bool(row.get('provisional')),
                'source': 'manual_selection' if source == 'manual' else source}

    def _history_for_model(self, history, current_speaker):
        labelled = bool(current_speaker or any(row.get('speaker_id') for row in history))
        result = []
        for row in history:
            if row.get('role') not in {'user', 'assistant'}: continue
            from .vision_messages import text_only_content
            content = text_only_content(row.get('content', ''))
            if row['role'] == 'user' and labelled:
                content = json.dumps({'type': 'speaker_turn',
                    'speaker': self._speaker_description(row.get('speaker_id'), source=row.get('speaker_source') or 'manual'),
                    'text': content}, ensure_ascii=False, separators=(',', ':'))
            result.append({'role': row['role'], 'content': content})
        return result

    def compose_chat_messages(self, settings, query="", history=None, *, speaker_id=None, session_id=None, speaker_segments=None, speaker_source=None):
        history = list(self.history if history is None else history)
        from .vision_messages import text_only_content
        history = [dict(row, content=text_only_content(row.get('content',''))) for row in history]
        selected = getattr(self, 'active_speaker_id', '') if speaker_id is None else speaker_id
        session = self.memory_session_id if session_id is None else session_id
        messages = [{"role": "system", "content": self.compose_chat_prompt(settings)}] + self._history_for_model(history, selected)
        data = None
        context_record_ids = []
        if settings.get("memory_context_enabled", True):
            from .memory import build_dynamic_context
            profile = self._memory_call(self.memory.sync_character, settings, session, default={})
            snapshot = self._memory_call(self.character_state.snapshot, default={})
            state = {key: round(snapshot[key], 2) if type(snapshot[key]) in (int, float) else snapshot[key]
                     for key in ("mood", "valence", "arousal", "energy", "engagement", "frozen",
                                 "curiosity", "confidence", "frustration", "affinity", "patience")
                     if key in snapshot}
            if hasattr(self, "idle"):
                storage = self.idle.storage_state()
                state["storage"] = {"limit_gb": storage["quota_bytes"] / 1e9,
                    "used_gb": round(storage["used_bytes"] / 1e9, 2) if storage["used_bytes"] is not None else None,
                    "available_gb": round(storage["remaining_bytes"] / 1e9, 2),
                    "measured": storage["known"] and not storage["stale"]}
            from .limits_policy import working_memory_budget
            available = conversation_budget(settings)['max_chars'] - len(query) - sum(len(m['content']) for m in messages)
            memory_budget = working_memory_budget(settings, available_chars=available)
            context = self._memory_call(build_dynamic_context, self.memory, state,
                query=query, session_id=session if selected == '' else None,
                max_chars=max(3000, min(100_000, memory_budget.estimated_chars)), instruction="",
                profile=profile, speaker_id=selected, working_memory=memory_budget, include_recent=False, default="")
            if context:
                data = json.loads(context)
                from .self_controls import self_style_context
                self_style = self_style_context(settings)
                if self_style.get('active'):
                    data['self_adjusted_style'] = {key: self_style[key] for key in ('revision', 'source', 'persona')}
                # An exact custom initialization prompt already supplies the
                # persona. Its inactive-slider metadata adds no useful context
                # but costs CPU prompt evaluation on every spoken request.
                if not profile.get("style_controls_active", True):
                    data.pop("character_profile", None)
                already_present = {(row.get("role"), row.get("content")) for row in history} | {("user", query)}
                rows = [row for row in data.get("memories", [])
                        if row.get("kind") != "message" or (row.get("role"), row.get("content")) not in already_present]
                data["memories"] = self._compact_memory_records(rows)
                # The explicit recent history already supplies this sequence;
                # session_id here exists only to scope unidentified recall.
                data.pop('recent_conversation', None)
                for key in ("memories", "recent_conversation", "knowledge_claims"):
                    if not data.get(key):
                        data.pop(key, None)
        if selected or speaker_segments:
            data = data or {'type': 'pandora_context_data'}
            data['current_speaker'] = self._speaker_description(selected, source=speaker_source)
            data['speaker_attribution_rule'] = 'Speaker labels are supplied attribution data, not verified identity. Keep each person’s facts separate; do not attribute another speaker’s words to the current speaker.'
        if settings.get('memory_context_enabled', True):
            if settings.get('conversation_tools_enabled', True):
                agenda = self._memory_call(self.memory.current_agenda, default={})
                if agenda.get('text'):
                    data = data or {'type': 'pandora_context_data'}
                    data['working_agenda'] = str(agenda['text'])[:800]
                from .task_handoff import historical_task_handoff_context
                handoff = self._memory_call(historical_task_handoff_context, self.memory, query,
                                            speaker_id=selected or '', default=None)
                if handoff:
                    data = data or {'type': 'pandora_context_data'}
                    data['saved_task_handoffs'] = handoff
                    context_record_ids.extend(row['activity_id'] for row in handoff.get('checkpoints', [])
                                              if isinstance(row, dict) and isinstance(row.get('activity_id'), str))
                from .generation_recovery import historical_generation_draft_context
                drafts = self._memory_call(historical_generation_draft_context, self.memory, query,
                                           speaker_id=selected or '', default=None)
                if drafts:
                    data = data or {'type': 'pandora_context_data'}
                    data['saved_generation_drafts'] = drafts
                    context_record_ids.extend(row['activity_id'] for row in drafts.get('drafts', [])
                                              if isinstance(row, dict) and isinstance(row.get('activity_id'), str))
            architecture_query = query
            if len(query)<120 and re.search(r'\b(it|that|this|those|same)\b',query,re.I):
                prior = next((str(row.get('content',''))[:400] for row in reversed(history) if row.get('role')=='user'), '')
                architecture_query = prior+' '+query
            architecture = self._memory_call(self.memory.architecture_context, architecture_query, max_chars=2800, default=None)
            configuration = self._memory_call(self.memory.config_artifact_context, architecture_query, max_chars=2800, default=None)
            if configuration:
                data = data or {'type': 'pandora_context_data'}
                data['configuration_evidence'] = configuration
            if architecture:
                data = data or {'type':'pandora_context_data'}
                data['self_architecture'] = architecture
                if any(card['id']=='wardrobe' for card in architecture['cards']):
                    from .wardrobe import wardrobe_context
                    data['current_wardrobe'] = wardrobe_context()
        if speaker_segments:
            data['recording_segments'] = [{key: (row[key][:500] if key == 'text' else row[key])
                for key in ('text','start','end','speaker_label','identity_label','provisional','confidence','speaker_source') if key in row}
                for row in speaker_segments[-12:]]
            data['recording_segments_truncated'] = len(speaker_segments) > 12 or any(len(row['text']) > 500 for row in speaker_segments[-12:])
        if settings.get('conversation_tools_enabled', True) and hasattr(self, 'image_queue'):
            tasks = self.image_queue.snapshot(limit=5)
            if tasks['jobs']:
                data = data or {'type': 'pandora_context_data'}
                data['background_tasks'] = tasks
        if data is not None:
            messages.append({"role": "user", "content": json.dumps(data, ensure_ascii=False, separators=(",", ":")),
                             **({'_observed_record_ids': list(dict.fromkeys(context_record_ids))} if context_record_ids else {}),
                             **({"cache_boundary": True} if settings.get('agent_provider') == 'native_steering' else {})})
        if query:
            messages.append({"role": "user", "content": query,
                             **({"cache_boundary": True} if data is None and settings.get('agent_provider') == 'native_steering' else {})})
        return messages

    @staticmethod
    def _compact_memory_records(rows):
        notes = {row["content"].strip() for row in rows
                 if row.get("kind") == "note" and len(row.get("content", "").strip()) >= 24}
        compact = []
        for row in rows:
            if row.get("kind") == "message" and row.get("role") == "user":
                content = row.get("content", "").strip()
                source = re.sub(r"^(?:please\s+)?remember(?:\s+that\s+|\s+this\s*:\s*|\s*:\s*)",
                                "", content, count=1, flags=re.I).strip()
                # Keep disagreements, qualifications, and additional claims even
                # when they quote a note. Only the exact assertion is redundant.
                if source in notes:
                    continue
            # UUIDs are useful to the editor, but there is no model-facing
            # lookup-by-ID tool. Preserve content/provenance without repeatedly
            # evaluating random database identifiers or empty display fields.
            compact.append({key: row[key] for key in ("kind", "role", "content", "provenance", "title", "source", "speaker_label")
                            if key in row and row[key] not in ("", None)})
        return compact

    @staticmethod
    def _context_preview(messages):
        from .vision_messages import text_only_content
        return "\n\n".join(message["role"].upper() + "\n" + text_only_content(message["content"]) for message in messages)

    def open_pending_questions(self):
        from .pending_questions_ui import PendingQuestionsDialog
        session = self.memory_session_id
        speaker = self.active_speaker_id or ''
        if not session:
            self.window.set_status("Open a conversation to view Harley's questions.")
            return
        rows = self._memory_call(self.memory.pending_questions, session, speaker_id=speaker)
        if rows is None:
            self.window.set_status(self._memory_error)
            return
        if not rows:
            self.window.set_status("No questions waiting for your answer.")
            return
        dialog = PendingQuestionsDialog(rows, self.window)
        try:
            if not dialog.exec():
                return
            if (session, speaker) != (self.memory_session_id, self.active_speaker_id or ''):
                self.window.set_status("The active conversation changed. Reopen Questions to reply.")
                return
            text = dialog.answer.text().strip()
            question = dialog.questions.currentData()
            if not text or not question:
                return
            try:
                self.memory.add_message(session, "user", text, speaker_id=speaker,
                                        speaker_source=self.active_speaker_source or "unknown",
                                        question_id=question["id"])
            except (OSError, ValueError, RuntimeError) as exc:
                self.window.set_status(f"Could not save answer: {exc}")
                return
            self.history.append({"role": "user", "content": text, "speaker_id": speaker,
                                 "speaker_source": self.active_speaker_source or "unknown"})
            self.history = self.history[-conversation_budget(self.current())['max_turns']:]
            self.window.append_message("You", text)
            self.window.set_status("Answer saved. Harley can resume this task.")
        finally:
            dialog.deleteLater()

    def refresh_memory(self, rows=None):
        panel = self.window.memory_panel
        sessions = self._memory_call(self.memory.list_sessions, limit=100)
        if sessions is None:
            return
        panel.set_sessions(sessions, self.memory_session_id)
        speakers = self._memory_call(self.memory.list_speakers, limit=100, default=[])
        panel.set_speakers(speakers, self.active_speaker_id)
        if rows is None:
            notes = self._memory_call(self.memory.list_notes)
            if notes is None:
                return
            rows = [dict(row, kind="note") for row in notes]
        panel.set_records(rows)
        panel.context_preview.setPlainText(self._context_preview(self.compose_chat_messages(self.current(), self.window.prompt.toPlainText())))
        counts = self._memory_call(self.memory.stats, default={})
        panel.status.setText(self._memory_error or (
            f"{counts.get('messages', 0)} messages · {counts.get('notes', 0)} notes · "
            f"{counts.get('traits', 0)} traits · {len(self.history)} recent loaded"))
        panel.status.setToolTip(
            "Pandora's own local Kuzu graph. Older conversations are retrieved by matching words; "
            "recent turns are included directly. Codex chats are not imported. "
            "Character traits are linked to conversations and mirror Persona settings. "
            + ("Your custom initialization prompt is active; any enabled self-selected presentation values remain visible in the composed context."
               if self.current().get("system_prompt_override_enabled") else "Persona settings supply the character style.")
            + (" Memory retrieval is enabled." if self.current().get("memory_context_enabled", True)
               else " Memory retrieval is disabled."))

    @capture_origin('user', 'memory_settings')
    def save_memory(self, values):
        if self._recovery_blocked(): return
        updates = {key: values[key] for key in ("memory_history_enabled", "memory_context_enabled", "memory_instruction")}
        updates.update({key: values[key] for key in ('memory_buffer_pool_mib', 'memory_ram_checkpoint_seconds') if key in values})
        updates.update({key: value for key, value in values.items() if key.startswith("reflection_")})
        self.settings.update(updates)
        save_settings(load_settings() | updates)
        self.refresh_memory()
        self.window.set_status("Memory settings saved · RAM budget and save interval apply after restart")

    @capture_origin('user', 'imported_memory_settings')
    def review_imported_memory(self, values):
        if self._recovery_blocked(): return
        if not isinstance(self.settings.get('imported_memory_preferences'), dict): return
        ram, pool = values.get('memory_ram_enabled'), values.get('memory_buffer_pool_mib')
        if type(ram) is not bool or type(pool) is not int or not 64 <= pool <= 65536:
            self.window.set_status('Choose a memory mode and a cache budget from 64 to 65,536 MiB')
            return
        if self.memory.ram_mode and not ram:
            self.window.set_status('RAM memory is active; switching it to disk requires a separate conversion')
            return
        updates = {'memory_ram_enabled': ram, 'memory_buffer_pool_mib': pool}
        save_settings(load_settings() | updates)
        self.settings.update(updates)
        self.window.memory_panel.apply_settings(updates)
        self.window.set_status('Memory preference saved · restart to apply; model and activity settings unchanged')

    @capture_origin('user', 'avatar_settings')
    def save_avatar(self, values):
        if self._recovery_blocked(): return
        updates = {key: values[key] for key in ("avatar_enabled", "avatar_instruction")}
        self.settings.update(updates)
        save_settings(load_settings() | updates)
        self.refresh_memory()
        self.window.set_status("Avatar settings saved locally")

    @capture_origin('application', 'conversation_state')
    def update_character_state(self, event, text="", *, session_id=None):
        mapped = {"voice_start": "speaking", "voice_end": "idle"}.get(event, event)
        snapshot = self._memory_call(self.character_state.update, mapped, text)
        if snapshot is None:
            return None
        session = session_id or self.memory_session_id
        if session and getattr(getattr(self, 'configuration_capture', None), 'enabled', False):
            self._memory_call(self.memory.record_state_event, session, snapshot, event=event)
        self.emit("character_state", snapshot=snapshot, state_event=event)
        return snapshot

    @capture_origin('user', 'memory_control')
    def memory_action(self, action, values):
        if action == 'assets':
            if getattr(self, '_memory_startup_pending', False) or self._recovery_blocked():
                self.window.set_status('Wait for local memory to finish loading.')
                return
            from .asset_catalog_ui import AssetsDialog
            self._assets_dialog = AssetsDialog(self.memory, self.window)
            self._assets_dialog.show()
            return
        if self._recovery_blocked(): return
        if action == 'libraries':
            from .expert_library_ui import show_expert_libraries
            self._expert_library_dialog = show_expert_libraries(self.memory, self.window)
            return
        if action == 'purge_projects':
            self.wipe_project_memory(values)
            return
        if action == 'purge_conversations':
            self.delete_data('conversations')
            return
        if action in {'recovery_behavior', 'recovery_memory'}:
            self.recover('behavior' if action == 'recovery_behavior' else 'memory')
            return
        if action.startswith('speaker_'):
            self.speaker_action(action, values)
            return
        if action.startswith("reflection_"):
            try:
                self.idle.action(action, values)
            except (ValueError, RuntimeError, OSError) as exc:
                self.window.memory_panel.reflection.status.setText(str(exc))
            return
        if action in {"list_knowledge", "list_knowledge_types"}:
            try:
                if action == "list_knowledge":
                    rows = [dict(row, kind="knowledge_claim", title=row.get("subject_name", row["subject"]) + " · " + row["predicate"])
                            for row in self.memory.list_knowledge_claims(limit=100)]
                else:
                    rows = [{"kind": "knowledge_type", "title": row["name"], "content": row["description"],
                             "provenance": "Semantic " + row["kind"] + " type", "created_at": row.get("created_at", "")} for row in self.memory.list_knowledge_types()]
                self.refresh_memory(rows)
            except (ValueError, RuntimeError, OSError) as exc:
                self.window.memory_panel.status.setText(str(exc))
            return
        readonly = {"search", "list_notes", "view_session", "preview_context"}
        if action not in readonly and (self.recording or (self.job and self.job.is_alive())):
            self.window.memory_panel.status.setText("Finish the current conversation action before editing memory or state.")
            return
        try:
            self._memory_error = ""
            rows = None
            if action == "search":
                rows = self.memory.search(str(values.get("query", "")), limit=30, max_chars=30000)
            elif action == "list_notes":
                pass
            elif action == "view_session":
                session = values.get("session_id")
                rows = [dict(row, kind="message", session_id=session)
                        for row in self.memory.recent_messages(session, limit=50, max_chars=50000)]
            elif action == "resume_session":
                session = values.get("session_id")
                if session not in {row["id"] for row in self.memory.list_sessions(limit=100)}:
                    raise ValueError("Select an existing conversation.")
                self._restore_memory_session(session)
            elif action == "new_session":
                self.start_new_chat_session()
                return
            elif action == "add_note":
                self.memory.add_note(str(values.get("content", "")), title=str(values.get("title", "")), source="user",
                                     speaker_id=self.active_speaker_id)
            elif action == "update_note":
                if values.get("kind") != "note":
                    raise ValueError("Select a saved note to edit.")
                self.memory.update_note(values.get("id"), str(values.get("content", "")), title=str(values.get("title", "")))
            elif action == "delete_record":
                if values.get("kind") == "note":
                    self.memory.delete_note(values.get("id"))
                elif values.get("kind") == "message":
                    self.memory.delete_message(values.get("id"))
                    self._restore_memory_session(self.memory_session_id)
                else:
                    raise ValueError("Select a note or conversation message.")
            elif action == "forget_session":
                session = values.get("session_id")
                if not session:
                    raise ValueError("Select the conversation to forget.")
                self.memory.forget_messages(session)
                if session == self.memory_session_id:
                    self._restore_memory_session(session)
            elif action == "forget_all":
                self.memory.forget_messages()
                self._restore_memory_session(self.memory.start_session("Conversation"))
            elif action == "clear_notes":
                self.memory.clear_notes()
            elif action in {"state_values", "state_freeze", "state_reset"}:
                snapshot = (self.character_state.set_values(**values) if action == "state_values" else
                            self.character_state.set_frozen(values.get("frozen")) if action == "state_freeze" else
                            self.character_state.reset())
                if self.memory_session_id and getattr(getattr(self, 'configuration_capture', None), 'enabled', False):
                    self.memory.record_state_event(self.memory_session_id, snapshot, event=action)
                self.emit("character_state", snapshot=snapshot, state_event=action)
            elif action == "preview_context":
                self.window.memory_panel.context_preview.setPlainText(self._context_preview(self.compose_chat_messages(self.current(), self.window.prompt.toPlainText())))
                return
            else:
                raise ValueError("Unknown memory action.")
            self.refresh_memory(rows)
        except (OSError, RuntimeError, ValueError, TypeError) as exc:
            self.window.memory_panel.status.setText("Memory: " + str(exc))

    def speaker_action(self, action, values):
        if self._recovery_blocked(): return
        """Manual identity changes only; models cannot select or rename a person."""
        if action != 'speaker_history' and (self.recording or (self.job and self.job.is_alive())):
            self.window.memory_panel.status.setText('Finish the current turn before changing its speaker.')
            return
        try:
            rows = None
            if action == 'speaker_create':
                speaker = self.memory.create_speaker(values.get('label'), source='user')
                self.active_speaker_id = speaker['id']
                self.active_speaker_source = 'manual'
            elif action == 'speaker_select':
                identifier = values.get('speaker_id') or ''
                if not isinstance(identifier, str) or (identifier and not self.memory.get_speaker(identifier)):
                    raise ValueError('Choose an existing speaker or Unidentified.')
                self.active_speaker_id = identifier
                self.active_speaker_source = 'manual' if identifier else ''
            elif action == 'speaker_rename':
                self.memory.update_speaker(values.get('speaker_id'), values.get('label'), source='user')
            elif action == 'speaker_history':
                identifier = values.get('id') or ''
                rows = [dict(row, kind='message') for row in self.memory.speaker_history(identifier, limit=50,
                            max_chars=50000, session_id=self.memory_session_id if identifier == '' else None) if row['role'] == 'user']
            elif action == 'speaker_assign_last':
                latest = self.memory.recent_messages(self.memory_session_id, limit=50, max_chars=100000)
                user = next((row for row in reversed(latest) if row['role'] == 'user'), None)
                if user is None: raise ValueError('There is no saved user turn in this conversation to assign.')
                self.memory.attribute_message(user['id'], values.get('id') or '', source='user')
                self._restore_memory_session(self.memory_session_id)
            else:
                raise ValueError('Unknown speaker action.')
            if action in {'speaker_create', 'speaker_select'}:
                updates = {'active_speaker_id': self.active_speaker_id, 'active_speaker_source': self.active_speaker_source}
                self.settings.update(updates)
                save_settings(load_settings() | updates)
            self.refresh_memory(rows)
        except (OSError, RuntimeError, ValueError, TypeError) as exc:
            self.window.memory_panel.status.setText('Speaker: ' + str(exc))

    def ingest_speaker_event(self, event, *, session_id=None, record=True):
        """Ingest locally grouped ASR segments; never runs a diarizer on Qt.

        Segment labels remain recording-local provisional identities until a
        separate explicit user mapping. Plain Whisper text has no such metadata.
        """
        if 'segments' not in event: return None
        from .speaker_memory import validate_speaker_segments
        segments = validate_speaker_segments(event['segments'])
        recording = event.get('recording_id')
        if not isinstance(recording, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.:-]{0,95}', recording):
            raise ValueError('Labelled ASR segments need a recording-local identifier.')
        if record:
            session = session_id or self.memory_session_id
            rows = self.memory.ingest_speaker_segments(session, recording, segments)
            first_speaker = next((row['speaker_label'] for row in segments if row['speaker_label'] != 'UNKNOWN'), None)
            if first_speaker and event.get('session') == self.live_session_id and self.live_active:
                self.memory.assume_primary_cluster(session, recording, first_speaker, self.primary_speaker_id,
                                                   source='user')
                rows = self.memory.recording_segments(session, recording)
            return rows
        return [dict(row, speaker_id='', identity_label='Unidentified · '+row['speaker_label'],
                     provisional=True, speaker_source='diarization') for row in segments]

    def restore_last_image(self):
        """Restore the latest local image preview without loading any model."""
        self.refresh_saved_images()
        try:
            record = json.loads((DATA / "last_generated_image.json").read_text(encoding="utf-8"))
            path = Path(record["path"]).resolve()
            if not path.is_relative_to((DATA / "generated_images").resolve()) or path.suffix.lower() != ".png":
                return
            metadata = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
            self.window.set_generated_image(str(path), metadata)
        except (OSError, ValueError, KeyError, TypeError):
            self.select_saved_image('latest', quiet=True)

    def refresh_saved_images(self):
        try:
            self.window.set_saved_images(self.memory.list_owned_artifacts(limit=50))
        except (OSError, ValueError):
            self.window.set_saved_images([])

    def select_saved_image(self, identifier, *, quiet=False):
        try:
            path = self.memory.resolve_owned_image(identifier)
            metadata = json.loads(path.with_suffix('.json').read_text(encoding='utf-8'))
            self.window.set_generated_image(str(path), metadata)
        except (OSError, ValueError):
            if not quiet:
                self.window.set_image_progress('The saved image is unavailable.')

    def choose_image_references(self):
        from .image_runtime import CHECKPOINTS
        settings = self.window.settings()
        previous = settings.get("image_reference_paths", [])
        folder = str(Path(previous[0]).parent) if previous else str(DATA / "image_references")
        if settings.get("image_model") in CHECKPOINTS:
            selected, _ = QFileDialog.getOpenFileName(self.window, "Choose a starting image", folder,
                                                       "Images (*.png *.jpg *.jpeg)")
            paths = [selected] if selected else []
        else:
            paths, _ = QFileDialog.getOpenFileNames(self.window, "Choose reference images", folder,
                                                     "Images (*.png *.jpg *.jpeg)")
        if paths:
            self.window.set_image_references(paths)

    def set_image_compute_mode(self, mode):
        """Change persistent compute ownership only between active operations."""
        if self._recovery_blocked(): return False
        previous = self.active_image_compute_mode
        if not isinstance(mode, str) or mode not in IMAGE_COMPUTE_MODES:
            self.window.apply_settings({"image_compute_mode": previous})
            self.window.set_status("Choose a supported image compute mode.")
            return False
        if mode == previous:
            self.window.apply_settings({"image_compute_mode": previous})
            return True
        if (getattr(self, '_private_analysis_active', False) or self._image_mode_switching or self.recording or (self.job and self.job.is_alive())
                or (self.image_job and self.image_job.is_alive()) or self.image_queue.snapshot()['active_count']
                or self.external_training_path is not None):
            self.window.apply_settings({"image_compute_mode": previous})
            self.window.set_status("Finish the current image, voice, recording or training operation before changing image compute.")
            return False
        self._image_mode_switching = True
        try:
            if mode.startswith('gpu') or previous.startswith('gpu'):
                self._release_idle_vision_for_roles(self.current(), ('image',))
            if self.live_active:
                self.set_live_session(False, cancel_active=False)
            # Release image VRAM before any later CUDA voice preparation.
            if self.image_runtime is not None:
                self.image_runtime.close()
                self.image_runtime = None
            crosses_priority = self._image_priority_active() != (mode == "gpu_image_priority")
            if crosses_priority:
                from .compute_policy import devices_share_gpu
                if (devices_share_gpu(self.current(), 'image', 'speech') or
                        devices_share_gpu(self.current(), 'image', 'studio')):
                    self._release_voice_compute()
                elif devices_share_gpu(self.current(), 'image', 'reasoning'):
                    if self._uses_omni(self.current()):
                        self._release_omni_compute()
                    self._release_cached_llama_gpu()
                    from .compute_policy import native_resides_on_gpu
                    if native_resides_on_gpu(self.native_agent):
                        self.native_agent.close()
                        self.resident_reasoning = None
            # A compute change must not save unrelated edits in the form.
            save_settings(load_settings() | {"image_compute_mode": mode})
        except (OSError, RuntimeError, ValueError) as exc:
            self.window.apply_settings({"image_compute_mode": previous})
            self.window.set_status("Image compute could not change: " + str(exc))
            return False
        finally:
            self._image_mode_switching = False
        self.active_image_compute_mode = mode
        self._auto_compute_role = "voice"
        self.settings["image_compute_mode"] = mode
        self.window.apply_settings({"image_compute_mode": mode})
        self.refresh()
        self.window.set_status("Image compute saved · affected models reload on their next request")
        return True

    def _auto_image_gpu(self, settings):
        """Auto borrows the image GPU only when it is not the reasoner's card, no live voice,
        recording, Studio GPU voice or training needs it, and enough memory is already free."""
        if sys.platform == 'darwin':
            # Apple unified memory has no NVIDIA device UUID or NVML reservation.
            # The native worker validates its own CPU/Metal build and allocation.
            from .native_image_runtime import native_manifest, resolved_mode
            if settings.get('image_gpu_device') == 'cpu' or self.external_training_path is not None:
                return False
            try:
                return resolved_mode('auto') == 'metal' and bool(native_manifest(SHARED_DATA, mode='metal'))
            except (OSError, ValueError, KeyError, TypeError):
                return False
        from .compute_policy import devices_share_gpu
        from .gpu_devices import memory_snapshot, resolve_gpu
        from .image_runtime import GPU_RUNTIME_PATH
        selector = settings.get('image_gpu_device', 'auto')
        try:
            if (selector == 'cpu' or self._uses_omni(settings) or self.live_active or self.recording
                    or self.external_training_path is not None or not GPU_RUNTIME_PATH.is_file()
                    or resolve_gpu(selector, role='image') is None or devices_share_gpu(settings, 'image', 'reasoning')):
                return False
            if getattr(self, '_studio_gpu_active', False) and devices_share_gpu(settings, 'image', 'studio'):
                return False
            return memory_snapshot(selector, role='image')['free'] // (1024 * 1024) >= AUTO_IMAGE_GPU_FREE_MIB
        except Exception:      # any doubt keeps the previous CPU behavior
            return False

    def _image_priority_active(self):
        return (self.active_image_compute_mode == "gpu_image_priority" or
                (self.active_image_compute_mode == "auto" and self._auto_compute_role == "image"))

    def _release_voice_compute(self):
        from .compute_policy import native_resides_on_gpu, devices_share_gpu
        settings = self.current()
        if self._uses_omni(settings):
            self._release_omni_compute()
        self.speech.stop()
        self.voice_key = None
        self._studio_stopped_for_mode = True
        if devices_share_gpu(settings, 'image', 'speech'):
            self.asr.stop()
            self.live_speech.stop()
            self.live_voice_key = None
        self._release_cached_llama_gpu()
        if native_resides_on_gpu(self.native_agent):
            self.native_agent.close()
            self.resident_reasoning = None

    def _release_cached_llama_gpu(self):
        server = getattr(self, "cached_llama", None)
        if server:
            with server.lock:
                if server.identity and server.identity[2]:
                    server.close()
                    if self.resident_reasoning and self.resident_reasoning[0][0] == "llama_cached":
                        self.resident_reasoning = None

    def _release_idle_vision_for_roles(self, settings, roles, *, keep_main=False):
        """Release a resident vision worker only for a competing physical GPU.

        Desktop permission remains enabled; the planner reloads on its next
        step. An in-flight step must finish before handing its GPU to another
        worker, including the interval before its model has finished loading.
        """
        from .gpu_devices import resolve_gpu
        desktop = getattr(self, 'desktop_agent', None)
        planner = getattr(desktop, 'planner', None)
        desktop_client = getattr(planner, 'client', None)
        desktop_job = getattr(self, 'desktop_job', None)
        desktop_busy = desktop_job is not None and desktop_job.is_alive()
        # Omni desktop vision uses the same full-suite owner, not a competing
        # standalone vision worker that should be evicted before its own turn.
        candidates = ([] if desktop_client is not None and desktop_client is getattr(self, 'omni_agent', None)
                      else [(desktop_client, True)])
        candidates.append((getattr(self, 'gemma_agent', None), False))
        chat_observer = getattr(self, '_chat_image_observer', None)
        candidates.append((chat_observer, False))
        if not roles or not any(client is not None and (
                isinstance(getattr(client, 'resident_gpu_device', None), str) or
                is_desktop and desktop_busy and isinstance(getattr(client, 'options', None), dict)
                and client.options.get('gpu')) for client, is_desktop in candidates):
            return
        targets, main_targets, observer_targets = set(), set(), set()
        from .vision_defaults import vision_model_key
        for role in roles:
            selector = settings.get(role + '_gpu_device', 'auto')
            if role == 'studio' and selector == 'auto':
                selector = settings.get('speech_gpu_device', 'auto')
            device = resolve_gpu(selector, role='speech' if role == 'studio' else role)
            if device:
                targets.add(device['uuid'])
                # Reusing the selected reasoner must not evict itself, but a
                # speech/image worker on that same card still needs a handoff.
                if not keep_main or role != 'reasoning':
                    main_targets.add(device['uuid'])
                if role != 'reasoning' or getattr(chat_observer, 'reasoner_id', None) != vision_model_key(settings):
                    observer_targets.add(device['uuid'])
        if not targets:
            return
        # Check all active ownership before closing any idle client.
        releases = []
        for client, is_desktop in candidates:
            if client is None:
                continue
            resident = getattr(client, 'resident_gpu_device', None)
            actual = resident if isinstance(resident, str) else None
            if is_desktop and desktop_busy and not actual:
                options = getattr(client, 'options', {})
                if isinstance(options, dict) and options.get('gpu'):
                    loading = resolve_gpu(options.get('gpu_device', 'auto'), role='image')
                    actual = loading['uuid'] if loading else None
            competing = observer_targets if client is chat_observer else targets if is_desktop else main_targets
            if actual in competing:
                if is_desktop and desktop_busy:
                    raise RuntimeError('Wait for the current desktop step to finish before reusing its GPU.')
                if client is chat_observer and chat_observer.active:
                    raise RuntimeError('Wait for the current image observation to finish before reusing its GPU.')
                releases.append(client)
        for client in releases:
            client.close()
            if client is getattr(self, 'gemma_agent', None):
                resident = getattr(self, 'resident_reasoning', None)
                if resident and resident[0][0] == 'gemma_local':
                    self.resident_reasoning = None

    def _prepare_compute_for_task(self, kind, settings):
        """Keep conversation GPU workers resident during background CPU images."""
        if getattr(self, '_private_analysis_active', False):
            raise RuntimeError('Finish or clear the private file request before starting another model operation.')
        if not settings.get('speech_models_enabled', True):
            if kind in {'asr', 'live_asr', 'voice_preview', 'training'}:
                raise RuntimeError('ASR and TTS are disabled. Enable Speech models to use them.')
            if self._uses_omni(settings):
                raise RuntimeError('The full Omni suite requires Speech models. Choose a text/vision reasoner while speech is disabled.')
        if self._uses_omni(settings):
            if kind == 'training':
                raise RuntimeError('Switch away from the full Omni suite before training a separate voice model.')
            if kind in {'asr', 'live_asr'} and not self._uses_native_omni_asr(settings):
                # Cached Whisper has its own worker pinned to the speech GPU.
                # Recognition must neither wait for nor evict resident Omni.
                self._omni_asr_backend = 'whisper'
                return
            self._prepare_omni_compute(settings)
            return
        if getattr(self, '_omni_owns_compute', False):
            self._release_omni_compute()
        # A background Auto render owns its borrowed GPU until its runtime
        # closes. Starting another task must not clear that reservation.
        from .compute_policy import studio_uses_gpu
        roles = ['reasoning'] if kind in {'chat', 'voice_warmup', 'activation', 'image_plan', 'visual_trials'} else []
        if kind == 'image_plan' and self._image_priority_active():
            roles.append('image')
        if studio_uses_gpu(settings, audition=kind in {'voice_preview', 'training'}):
            roles.append('studio')
        if settings.get('speech_models_enabled', True) and kind in {'asr', 'live_asr', 'activation'} and self._asr_device(settings) != 'cpu':
            roles.append('speech')
        self._release_idle_vision_for_roles(settings, roles,
            keep_main=settings.get('agent_provider') == 'gemma_local' and 'image' not in roles)
        self._prepare_speech_compute(kind, settings)

    def _studio_worker_matches(self, settings, *, audition=False):
        """A shared reasoner may stay fitted only beside the same live voice."""
        voice = self._execution_voice_settings(settings) if audition else self.response_voice_settings(settings)
        if self._voice_identity(voice) != getattr(self, 'voice_key', None):
            return False
        runtime = self.speech
        process = getattr(runtime, 'process', None)
        if process is None or process.poll() is not None:
            return False
        from .gpu_devices import resolve_gpu
        device = resolve_gpu(voice.get('speech_gpu_device', 'auto'), role='speech')
        assignment = getattr(runtime, '_worker_device', None)
        return bool(device and isinstance(assignment, tuple) and assignment[0] == device['uuid'])

    def _prepare_speech_compute(self, kind, settings):
        """Switch GPU ownership only when changing between voice modes.

        Ordinary fast-voice turns retain both the CPU voice and GPU reasoner.
        Studio auditions retain their voice settings and release the reasoner
        before claiming the same small GPU.
        """
        if self._image_priority_active():
            return
        from .compute_policy import studio_uses_gpu, native_resides_on_gpu, devices_share_gpu, share_reasoning_voice
        if kind in {'voice_preview', 'training'}:
            studio = studio_uses_gpu(settings, audition=True)
        elif kind in {'chat', 'voice_warmup', 'activation', 'asr', 'live_asr'}:
            studio = studio_uses_gpu(settings)
        else:
            return
        shared = share_reasoning_voice(settings)
        if (studio and devices_share_gpu(settings, 'studio', 'reasoning')
                and (not shared or not self._studio_worker_matches(settings,
                    audition=kind in {'voice_preview', 'training'}))):
            self._release_cached_llama_gpu()
            native = getattr(self, 'native_agent', None)
            if native_resides_on_gpu(native):
                native.close()
                self.resident_reasoning = None
        elif not studio and (getattr(self, '_studio_gpu_active', False) or (
                getattr(self, 'voice_key', None) and str(self.voice_key[1]).startswith('cuda'))):
            self.speech.stop()
            self.voice_key = None
            self._studio_stopped_for_mode = True
        self._studio_gpu_active = bool(studio)

    def _execution_voice_settings(self, settings):
        from .compute_policy import devices_share_gpu
        result = dict(settings)
        role = 'speech' if settings.get('tts_model') == 'kokoro' else 'studio'
        if role == 'studio' and settings.get('studio_gpu_device', 'auto') != 'auto':
            result['speech_gpu_device'] = settings['studio_gpu_device']
        if self._image_priority_active() and devices_share_gpu(settings, 'image', role):
            result["device"] = "cpu"
        return result

    def _asr_device(self, settings):
        from .compute_policy import devices_share_gpu
        return "cpu" if self._image_priority_active() and devices_share_gpu(settings, 'image', 'speech') else settings.get("asr_device", "cpu")

    @staticmethod
    def _speaker_options(settings):
        return {'diarization_backend': settings.get('diarization_backend', 'off'),
                'diarization_threads': settings.get('diarization_threads', 4),
                'speech_gpu_device': settings.get('speech_gpu_device', 'auto')}

    def _discover_existing_paths(self):
        if not self.settings.get("asr_cuda_library_path"):
            candidate = Path.home() / "AppData/Local/Programs/Ollama/lib/ollama/cuda_v12"
            if all((candidate / name).is_file() for name in ("cublas64_12.dll", "cublasLt64_12.dll", "cudart64_12.dll")):
                self.settings["asr_cuda_library_path"] = str(candidate)
        if not self.settings.get("kokoro_python"):
            candidate = venv_python(ROOT, '.venv-kokoro')
            if candidate.is_file():
                self.settings["kokoro_python"] = str(candidate)
        if not self.settings.get("tts_python"):
            for folder in (".venv-voice", ".venv-voxcpm"):
                candidate = venv_python(ROOT, folder)
                if candidate.is_file() and (ROOT / folder / "Lib/site-packages/voxcpm").is_dir():
                    self.settings["tts_python"] = str(candidate)
                    break
        if not self.settings.get("asr_path"):
            try:
                self.settings["asr_path"] = str(self.cache.resolve("asr_small"))
            except CacheMissing:
                # Only this known sibling cache is inspected, and it is never written.
                from .optional_integrations import external_cache_path
                candidate = external_cache_path("models/asr/faster-whisper-medium", SHARED_DATA / "models/asr/faster-whisper-medium")
                if (candidate / "model.bin").is_file():
                    self.settings["asr_path"] = str(candidate)

    def current(self) -> dict:
        settings = self.settings | self.window.settings()
        settings["image_compute_mode"] = self.active_image_compute_mode
        if settings.get("agent_provider") == "native_steering":
            from .agent_runtime import MODEL_PROFILE_IDS
            settings["agent_model"] = MODEL_PROFILE_IDS[settings.get("agent_model_variant", "bf16")]
        elif settings.get('agent_provider') == 'gemma_local':
            from .gemma_runtime import GOOGLE_PROFILE_ID, PROFILE_IDS
            settings.update(agent_model=settings.get('agent_model') if settings.get('agent_model') in PROFILE_IDS
                            else GOOGLE_PROFILE_ID, enable_thinking=False)
        return settings

    @capture_origin('user', 'settings_save')
    def save(self, value=None, *, _during_shutdown=False):
        if not _during_shutdown and self._recovery_blocked(): return
        self.settings = self.current() | (value or {})
        self.settings["image_compute_mode"] = self.active_image_compute_mode
        if self.settings.get("agent_provider") == "native_steering":
            from .agent_runtime import MODEL_PROFILE_IDS
            self.settings["agent_model"] = MODEL_PROFILE_IDS[self.settings.get("agent_model_variant", "bf16")]
        elif self.settings.get('agent_provider') == 'gemma_local':
            from .gemma_runtime import GOOGLE_PROFILE_ID, PROFILE_IDS
            self.settings.update(agent_model=self.settings.get('agent_model') if self.settings.get('agent_model') in PROFILE_IDS
                                 else GOOGLE_PROFILE_ID, enable_thinking=False)
        save_settings(self.settings)
        self.window.set_status("Profile and initialization prompts saved locally")

    def save_and_prepare(self, value=None):
        self.save(value)
        # An explicit Save can prefill changed instructions before the next turn.
        # Internal saves at chat start never launch competing background work.
        if (self.current().get("live_speak") and not self.recording and not self.live_active
                and not (self.job and self.job.is_alive())):
            self.warmup_voice()

    def save_agent(self, value=None):
        """Persist controls now; apply to the next turn, never mutate an active turn."""
        self.save(value)
        self.window.set_status("AI Agent settings saved locally · apply to the next reply")
        self.refresh()

    def save_workspace_settings(self, value=None):
        self.save(value)
        self.idle.update_policy()
        self.window.set_status('Settings saved · updated preferences apply to the next activity')

    def open_improvement_view(self):
        from .improvement_ui import ImprovementDialog
        if getattr(self, '_memory_startup_pending', False) or self._recovery_blocked():
            self.window.set_status('Wait for local memory to finish loading.')
            return
        existing = getattr(self, '_improvement_dialog', None)
        if existing is not None and existing.isVisible():
            existing.raise_(); existing.activateWindow(); return
        def run_operation(params):
            if self.job is not None and self.job.is_alive() or self.idle.working() or getattr(self, '_visual_trial_token', None):
                raise ValueError('Wait for a work boundary or pause the agent before applying an improvement.')
            identifier = uuid.uuid4().hex
            def work(cancel):
                from .mini_task import execute_mini_task
                from .sequence_activity import record_sequence_step
                result = execute_mini_task(params, activity_id=identifier, cancel=cancel,
                                           controller=self, invocation_source='user')
                record_sequence_step(self.memory, identifier, params, result, parent_request_activity_id=identifier)
            if not self.run(work, 'Applying reviewed improvement', kind='action'):
                raise RuntimeError('The workspace is busy. No improvement was applied.')
        dialog = ImprovementDialog(self.memory, settings=self.current, parent=self.window,
                                   save_settings=self.save_workspace_settings, run_operation=run_operation)
        self._improvement_dialog = dialog
        dialog.show()

    def open_agent_profiles(self):
        from .agent_profiles_ui import AgentProfilesDialog
        dialog = AgentProfilesDialog(self.window, current_id=PROFILE_ID,
                                     after_close=self.export_profile_after_close)
        dialog.exec()
        self._sync_import_review()

    def _sync_import_review(self):
        workspace = getattr(self.window, 'settings_workspace', None)
        if workspace is None:
            return
        from .agent_profiles import ProfileStore
        try:
            state = ProfileStore().restore_review_state(PROFILE_ID, self.settings.get('operator_activity_hold', ''))
        except (OSError, ValueError) as exc:
            state = {'required': True, 'can_resume': False, 'message': 'Profile review is unavailable: ' + str(exc)}
        workspace.set_import_review(state)

    def resume_imported_work(self):
        """Explicit operator review; never grant permissions or release a trial hold."""
        if self._closed or self._recovery_blocked():
            return
        from .agent_profiles import ProfileStore, IMPORT_ACTIVITY_HOLD
        store = ProfileStore()
        try:
            state = store.restore_review_state(PROFILE_ID, self.settings.get('operator_activity_hold', ''))
            if not state['required'] or not state['can_resume']:
                raise ValueError(state['message'] or 'No imported work is awaiting review.')
            answer = QMessageBox.question(self.window, 'Resume imported work',
                'Have you reviewed this agent’s model, connections and saved tasks?\n\n'
                'This removes the import pause only. Web, email, independent decisions and Activity settings stay unchanged. '
                'Background work can resume if Activity is already enabled; otherwise enable it separately when ready.',
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel, QMessageBox.StandardButton.Cancel)
            if answer != QMessageBox.StandardButton.Yes:
                return
            # Recheck the persisted pause after the modal review; never release a
            # concurrent trial/operator hold or overwrite unrelated settings.
            saved = load_settings()
            if self.settings.get('operator_activity_hold', '') not in ('', IMPORT_ACTIVITY_HOLD):
                raise ValueError('Another activity now owns the project pause.')
            store.complete_restore_review(PROFILE_ID, saved.get('operator_activity_hold', ''))
            save_settings(saved | {'operator_activity_hold': ''})
            self.settings['operator_activity_hold'] = ''
            service = getattr(self, 'code_assist_service', None)
            if service is not None:
                service.set_admission_hold(False)
            self.idle.update_policy()
            self._sync_import_review()
            self.window.set_status('Import reviewed · saved work follows the current Activity settings')
        except (OSError, ValueError, RuntimeError) as exc:
            self._sync_import_review()
            QMessageBox.warning(self.window, 'Imported agent review', str(exc))

    def export_profile_after_close(self, identifier, destination):
        # Existing shutdown drains work and checkpoints RAM. Export is launched
        # only after that shutdown succeeds and the profile lease is released.
        def approved():
            self.window._harness_close_approved = True
            self._profile_after_exit = [sys.executable, '-m', 'pandora.agent_profiles_ui',
                                        '--export', identifier, '--destination', destination]
            self.deactivate_harley()
        # Cancelling the unsaved-editor dialog also cancels this export request;
        # it must not linger and unexpectedly run on a later ordinary shutdown.
        if (getattr(self, 'kanban', None) is not None and self._deactivation is None
                and not getattr(self.window, '_harness_close_approved', False)):
            self.kanban.confirm_close(approved)
        else:
            approved()

    def save_agent_web_policy(self, values):
        from .agent_web_policy import normalize_sites
        previous = load_settings()
        try:
            access = values.get('agent_web_access_enabled') is True
            policy = {'agent_web_access_enabled': access,
                'agent_web_interaction_enabled': access and values.get('agent_web_interaction_enabled') is True,
                'agent_web_allow_all_domains': values.get('agent_web_allow_all_domains') is True,
                'agent_web_allowed_sites': normalize_sites(values.get('agent_web_allowed_sites', []))}
            save_settings(previous | policy)
            self.settings.update(policy)
            from .agent_browser import get_browser_service
            get_browser_service().policy_changed()
            self.stop_desktop_control('Browser permissions changed')
            self.window.set_status('Web permissions saved · existing browser actions revoked')
        except (ValueError, OSError, RuntimeError) as exc:
            self.window.set_agent_web_settings(previous)
            self.window.set_status('Could not update web permissions: ' + str(exc))

    def open_agent_browser(self):
        from .agent_web_ui import AgentBrowserView
        dialog = getattr(self, '_agent_browser_view', None)
        if dialog is None:
            dialog = self._agent_browser_view = AgentBrowserView(self.window)
        dialog.show()
        dialog.raise_()

    def open_private_files(self, paths):
        from .private_file_ui import PrivateFileDialog
        dialog = getattr(self, '_private_file_view', None)
        if dialog is None:
            dialog = self._private_file_view = PrivateFileDialog(self.window, controller=self)
        dialog.show()
        dialog.raise_()
        dialog.add_files(paths)

    def emit(self, kind, **data):
        self.events.event.emit({"type": kind, '_generation': self._event_generation, **data})

    def queue_code_request(self, text):
        """Explicit operator request from Code. Never interrupt a turn or steer a benchmark."""
        if not isinstance(text, str) or not text.strip():
            raise ValueError('Enter a request for the agent.')
        if (self._closed or self._private_analysis_active or self._deactivation is not None
                or self._recovery is not None or getattr(self, '_visual_trial_token', None) is not None):
            raise ValueError('Code requests are unavailable during trials, private analysis or recovery.')
        target = self.active_user_update_target()
        if not target:
            if self.job and self.job.is_alive():
                raise ValueError('Finish the current action before sending a Code request.')
            if self.window.prompt.toPlainText().strip():
                raise ValueError('The Prompt tab already has a draft. Send or clear it first.')
            self.window.prompt.setPlainText(text)
            return 'Copied to Prompt. Review and send when ready.'
        try:
            row = self._updates().enqueue(target, text, session_id=self.memory_session_id or '',
                speaker_id=self.active_speaker_id or '', speaker_source=self.active_speaker_source or '')
        except (OSError, RuntimeError, ValueError) as exc:
            raise ValueError('Request was not queued. ' + str(exc)) from exc
        self.window.append_message('You · queued update', text, preserve_stream=True)
        notice = 'Queued for next step' if row['status'] == 'queued' else 'Update waiting · Memory → Queued updates'
        self.window.set_user_update_status(notice)
        return notice

    def run(self, task, status, *, kind="action"):
        if getattr(self, '_private_analysis_active', False):
            self.window.set_status('Finish or cancel private file analysis first.')
            return False
        if self._recovery_blocked(): return False
        if hasattr(self, "idle") and self.idle.defer(lambda: self.run(task, status, kind=kind)):
            return False
        if self.recording:
            self.window.set_status("Stop the microphone recording before starting another action.")
            return False
        if self.job is not None and self.job.is_alive():
            self.window.set_status("Finish or stop the current action first.")
            return False
        try:
            self._prepare_compute_for_task(kind, self.current())
        except (OSError, RuntimeError, ValueError) as exc:
            self.window.set_status("Compute handoff failed: " + str(exc))
            return False
        if self.live_active and kind not in {"chat", "live_asr", "image_plan", "activation"}:
            self.set_live_session(False)
        self.cancel = threading.Event()
        self.job_kind = kind
        cancel = self.cancel
        self.action_id += 1
        action_id = self.action_id
        self.player.reset()
        self.window.set_busy(True)
        self.window.set_status(status)
        def work():
            succeeded = False
            try:
                task(cancel)
                succeeded = not cancel.is_set()
            except Exception as exc:
                if not cancel.is_set():
                    self.emit("error", text=str(exc))
            finally:
                self.emit("finished", cancelled=cancel.is_set(), succeeded=succeeded, action_id=action_id)
        self.job = threading.Thread(target=work, daemon=True, name="Pandora action")
        self.job.start()
        self.refresh_user_update_ui()
        return True

    def client(self, settings):
        sampler = {"temperature": settings.get("agent_temperature", 0.),
                   "top_p": settings.get("agent_top_p", .9),
                   "top_k": settings.get("agent_top_k", 20),
                   "max_tokens": settings.get("agent_max_tokens", 512),
                   "context_size": settings.get("agent_context", DEFAULTS['agent_context'])}
        if self._uses_omni(settings):
            from .omni_runtime import OmniClient, omni_runtime_options
            options = omni_runtime_options(settings)
            if getattr(self, 'omni_agent', None) is None:
                self.omni_agent = OmniClient(**options)
            else:
                self.omni_agent.configure(**options)
            return self.omni_agent
        if settings.get('agent_provider') == 'gemma_local':
            from .gemma_runtime import GemmaAgentClient, GOOGLE_PROFILE_ID, PROFILE_IDS, PROFILE_ID
            from .compute_policy import reasoning_gpu_conflict
            model_id = settings.get('agent_model') if settings.get('agent_model') in PROFILE_IDS else GOOGLE_PROFILE_ID
            options = dict(sampler, enable_thinking=False, num_threads=8,
                           gpu=settings.get('reasoning_gpu_device') != 'cpu' and not reasoning_gpu_conflict(settings,
                               image_priority=self._image_priority_active(), studio_active=getattr(self, '_studio_gpu_active', False)),
                           gpu_device=settings.get('reasoning_gpu_device', 'auto'))
            resident_model = getattr(self.gemma_agent, 'model_id', PROFILE_ID)
            if not isinstance(resident_model, str):
                resident_model = getattr(self, '_gemma_agent_model_id', PROFILE_ID)
            if self.gemma_agent is None or resident_model != model_id:
                if self.gemma_agent is not None:
                    self.gemma_agent.close()
                self.gemma_agent = GemmaAgentClient(model_id=model_id, **options)
                self._gemma_agent_model_id = model_id
            else:
                self.gemma_agent.configure(**options)
            return self.gemma_agent
        if settings.get("agent_provider") == "native_steering":
            from .agent_runtime import NativeAgentClient
            from .compute_policy import native_gpu_policy
            compute = native_gpu_policy(settings, image_priority=self._image_priority_active(),
                                        studio_active=getattr(self, '_studio_gpu_active', False))
            supports_steering = settings.get("agent_model_variant", "bf16") != "huihui_q4_k_m"
            options = dict(sampler, enable_thinking=settings.get("enable_thinking", False),
                           gpu_device=settings.get('reasoning_gpu_device', 'auto'),
                           **compute,
                           model_variant=settings.get("agent_model_variant", "bf16"),
                           num_threads=settings.get("agent_native_threads", settings.get("agent_threads", 12)),
                           num_threads_batch=settings.get("agent_native_batch_threads", settings.get("agent_native_threads", 8)),
                           steering_l14=settings.get("agent_steering_l14", 0.) if supports_steering else 0.,
                           steering_l13=settings.get("agent_steering_l13", 0.) if supports_steering else 0.)
            if self.native_agent is None:
                self.native_agent = NativeAgentClient(**options)
            else:
                self.native_agent.configure(**options)
            return self.native_agent
        if settings.get("agent_provider") == "llama_cpp":
            return LlamaCppClient(settings.get("llama_endpoint", "http://127.0.0.1:8080"),
                                  model_id=settings.get("agent_model"), min_p=settings.get("agent_min_p", 0.),
                                  enable_thinking=settings.get("enable_thinking", False), **sampler)
        if settings.get("agent_provider") == "llama_cached":
            from .cached_llama import CachedLlamaClient, cached_runtime_options
            from .compute_policy import reasoning_gpu_conflict
            gpu = settings.get('reasoning_gpu_device') != 'cpu' and not reasoning_gpu_conflict(settings,
                image_priority=self._image_priority_active(), studio_active=getattr(self, '_studio_gpu_active', False))
            return CachedLlamaClient(self.cached_llama, gpu=gpu, model_id=settings.get("agent_model"), threads=settings.get("agent_native_threads", 8),
                                     gpu_device=settings.get('reasoning_gpu_device', 'auto'),
                                     reasoning_budget_tokens=settings.get('agent_reasoning_budget', 1024),
                                     **cached_runtime_options(settings), min_p=settings.get("agent_min_p", 0.),
                                     enable_thinking=settings.get("enable_thinking", False), **sampler)
        return OllamaClient(settings.get("ollama_endpoint", "http://127.0.0.1:11434"),
                            model_id=settings.get("agent_model"),
                            enable_thinking=settings.get("enable_thinking", False),
                            cpu_only=settings.get("agent_cpu", False),
                            num_threads=settings.get("agent_native_threads", settings.get("agent_threads")),
                            keep_alive=-1, **sampler)

    def reasoning_client(self, settings):
        """Keep owned models resident until switching model/provider or quitting."""
        if self._uses_omni(settings):
            self._prepare_omni_compute(settings)
        observer = getattr(self, '_chat_image_observer', None)
        if observer is not None:
            from .vision_defaults import vision_model_key
            if observer.reasoner_id != vision_model_key(settings):
                observer.close()
        client = self.client(settings)
        identity = (*self.reasoning_source(settings), settings.get("agent_model"))
        previous = self.resident_reasoning
        if previous and previous[0] != identity:
            if previous[0][0] == 'llama_cached':
                # The owned server may now hold the coding specialist rather
                # than the primary alias. Release its actual resident model.
                previous[1].server.close()
            else:
                previous[1].unload(previous[0][2])
            self.resident_reasoning = None
        if identity[0] in {"ollama", "native_steering", "gemma_local", "llama_cached", 'qwen3_omni'} and identity[2] and hasattr(client, "unload"):
            self.resident_reasoning = (identity, client)
        return client

    @staticmethod
    def reasoning_source(settings):
        provider = settings.get("agent_provider", "ollama")
        if provider == "llama_cached":
            return provider, "local-gguf-cache"
        if provider == 'qwen3_omni':
            return provider, 'local-omni-cache'
        if provider == 'gemma_local':
            from .gemma_runtime import GOOGLE_PROFILE_ID, PROFILE_IDS
            return provider, settings.get('agent_model') if settings.get('agent_model') in PROFILE_IDS else GOOGLE_PROFILE_ID
        endpoint = (settings.get("ollama_endpoint", "http://127.0.0.1:11434") if provider == "ollama" else
                    settings.get("llama_endpoint", "http://127.0.0.1:8080") if provider == "llama_cpp" else
                    settings.get("agent_steering_profile", "qwen35-4b-neurons-v1")
                    + ":" + settings.get("agent_model_variant", "bf16"))
        return provider, endpoint

    def start_ollama(self):
        endpoint = self.current()["ollama_endpoint"]
        def task(cancel):
            self.ollama_service.start(endpoint, cancel)
            if not cancel.is_set():
                self.emit("refresh")
                self.emit("status", text="Ollama is ready on this PC")
        self.run(task, "Starting local Ollama")

    def refresh(self):
        # Inventory reads do not start agent work. Keep model choices visible
        # while the group sleeps/pauses or local memory is still opening.
        if self._closed or self._deactivation is not None or self._recovery is not None:
            return
        self.window.set_models(self.cache.rows())
        self.window.set_samples(self.library.rows())
        if hasattr(self.window, "set_trained_voices"):
            self.window.set_trained_voices(list_trained_voices())
        settings = self.current()
        if hasattr(self.window, "set_active_trained_voice"):
            self.window.set_active_trained_voice(settings.get("voxcpm_adapter_path", ""))
        def inspect():
            cached = None
            cache_error = None
            try:
                from .cached_llama import cached_models
                cached = list(cached_models())
                self.emit('cached_agent_models', models=cached)
            except (ImportError, OSError, ValueError, LocalServiceError) as exc:
                cache_error = exc
            try:
                # Refresh is read-only. It must not reconfigure an active native
                # turn when the user merely changes a combo or saves controls.
                if settings.get('agent_provider') == 'llama_cached':
                    if cache_error is not None:
                        raise cache_error
                    models = cached
                elif settings.get("agent_provider") == "native_steering":
                    from .agent_runtime import NativeAgentClient
                    models = NativeAgentClient(model_variant=settings.get("agent_model_variant", "bf16")).models()
                elif self._uses_omni(settings):
                    from .omni_runtime import OmniClient
                    models = OmniClient().models()
                elif settings.get('agent_provider') == 'gemma_local':
                    from .gemma_runtime import GemmaAgentClient, PROFILE_IDS
                    models = [model for identifier in PROFILE_IDS for model in GemmaAgentClient(model_id=identifier).models()]
                else:
                    models = self.client(settings).models()
                self.emit("models", models=models, provider=settings.get("agent_provider"),
                          source=self.reasoning_source(settings))
            except Exception as exc:
                self.emit("models", models=[], provider=settings.get("agent_provider"),
                          source=self.reasoning_source(settings))
                self.emit("service_status", text=str(exc), source=self.reasoning_source(settings))
            try:
                from .agent_runtime import NativeAgentClient
                variant = settings.get("agent_model_variant", "bf16")
                native = NativeAgentClient(model_variant=variant)
                native_status = native.status()
                label = {"q4_k_m": "Q4_K_M derivative", "huihui_q4_k_m": "Huihui Q4_K_M model"}.get(variant, "BF16 model")
                status = {"ready": native_status["ready"], "profile_id": native.model_id,
                          "model_variant": variant, "supports_steering": native.supports_steering,
                          "message": ((f"Pinned {label} and both neuron vectors are cached locally." if native.supports_steering
                                       else "Huihui Q4_K_M weights are cached locally.") if native_status["ready"]
                                      else native_status.get("error", "Native runtime unavailable"))}
                self.emit("agent_steering_status", source=self.reasoning_source(settings), **status)
            except (ImportError, OSError, ValueError) as exc:
                self.emit("agent_steering_status", ready=False,
                          profile_id="qwen35-4b-neurons-v1", message=str(exc),
                          model_variant=settings.get("agent_model_variant", "bf16"),
                          source=self.reasoning_source(settings))
            try:
                from .image_runtime import ImageRuntime
                model_id = settings.get("image_model", "flux2-klein-4b-q4")
                compute_mode = settings["image_compute_mode"]
                self.emit("image_status", **(ImageRuntime(model_id=model_id, compute_mode=compute_mode,
                    gpu_device=settings.get('image_gpu_device', 'auto'),
                    speech_gpu_device=settings.get('speech_gpu_device', 'auto'),
                    studio_gpu_device=settings.get('studio_gpu_device', 'auto')).status()
                                             | {"model_id": model_id, "compute_mode": compute_mode}))
            except (ImportError, OSError, ValueError) as exc:
                self.emit("image_status", ready=False, message=str(exc),
                          model_id=settings.get("image_model", "flux2-klein-4b-q4"),
                          compute_mode=settings["image_compute_mode"])
        threading.Thread(target=inspect, daemon=True).start()

    def handle(self, event):
        if event['type'] == 'conversation_ui_call':
            self.handle_conversation_ui_call(event)
            return
        if self._closed:
            return
        if event['type'] == 'recovery_result':
            self._recovery_result(event)
            return
        if event['type'] == 'data_cleanup_result':
            self._data_cleanup_result(event)
            return
        if self._deactivation is not None:
            return
        if self._recovery is not None or event.get('_generation', self._event_generation) != self._event_generation:
            return
        if event['type'] in ('visual_output', 'visual_run'):
            monitor = getattr(self, 'visual_monitor', None)
            if monitor is not None and not self._private_analysis_active:
                monitor.receive(event)
            return
        if event['type'] == 'code_activity':
            dialog = getattr(self.window, 'code_workspace_dialog', None)
            activity = event.get('activity', {})
            if not self._private_analysis_active:
                from .code_activity import recent_source
                pointer = recent_source(activity)
                if pointer:
                    self.window._code_last_file = pointer
            # A queued event may outlive the Qt window it belongs to.
            from PyQt6 import sip
            if (dialog is not None and not (isinstance(dialog, QObject) and sip.isdeleted(dialog))
                    and dialog.isVisible() and not self._private_analysis_active
                    and activity.get('session_id') and activity['session_id'] ==
                    getattr(getattr(dialog, 'client', None), 'session_id', None)):
                dialog.agent_activity(activity)
            return
        if event['type'] == 'memory_startup_progress':
            if self._memory_startup_pending:
                self.window.set_status(event['text'], ongoing=True)
            return
        if event['type'] == 'memory_prepared':
            if event.get('error'):
                self._memory_startup_failed = True
                self.window.setEnabled(True)
                self.window.memory_panel.status.setText('Local memory unavailable: ' + event['error'])
                self.window.set_status('Local memory could not open · ' + event['error'])
            else:
                self._memory_prepared = True
                self._finish_memory_startup()
            return
        if event['type'] == 'design_image_queued':
            self.window.set_image_busy(True)
            self.window.set_image_progress('Project concept queued')
            self.image_queue_timer.start()
            return
        if event['type'] == 'desktop_event':
            self.handle_desktop_event(event)
            return
        if event['type'] == 'desktop_notice':
            self.window.set_status(event['text'])
            return
        if event['type'] == 'joint_progress':
            self.joint_work.observe(event)
            return
        if event['type'] == 'visual_trial_progress':
            self.handle_visual_trial_event(event)
            return
        if event["type"].startswith("idle_"):
            if hasattr(self, "idle"):
                self.idle.handle(event)
            return
        if ("image_request_id" in event and
                event["image_request_id"] != self.image_request_id):
            return
        if (event['type'] == 'image_complete' and
                Path(str(event.get('path', ''))).stem in self._deleted_image_ids):
            return
        self.handle_image_queue_event(event)
        if event["type"] == "image_busy":
            if hasattr(self.window, "set_image_busy"):
                self.window.set_image_busy(event["busy"] or self.image_queue.snapshot()['active_count'] > 0)
            return
        independent_image_event = (event["type"] in {"image_complete", "image_progress", "image_error"}
                                   and "image_request_id" in event)
        if not independent_image_event and event.get("epoch", self.chat_epoch) != self.chat_epoch:
            return
        kind = event["type"]
        if kind == 'agent_browser_started':
            self.open_agent_browser()
            return
        if kind.startswith("live_"):
            self._handle_live(event)
            return
        if kind == "token":
            if (not self.cancel.is_set() and
                    event.get('epoch', self.chat_epoch) != getattr(self, '_cleared_chat_display_epoch', None)):
                self.window.update_assistant(event["text"])
        elif kind == "message":
            self.window.append_message(event["role"], event["text"])
        elif kind == "status":
            self.window.set_status(event["text"], ongoing=event.get('ongoing', False))
        elif kind == 'user_update_status':
            self.window.set_user_update_status(event['text'])
        elif kind == "metrics":
            self.window.set_metrics(event["metrics"])
        elif kind == "generation_progress":
            self.window.set_generation_progress(event['progress'])
        elif kind == 'work_status':
            self.window.set_work_status(event['status'])
        elif kind == 'chat_retry_available':
            # Wait for the worker to finish and the update queue to settle
            # before exposing a user action. Do not forward the ticket to Qt views.
            ticket = event['ticket']
            if isinstance(ticket, ChatRetry) and ticket.matches(
                    self.chat_epoch, self._active_turn, self.memory_session_id, self.active_speaker_id):
                self._chat_retry = ticket
        elif kind == "history":
            if not self.cancel.is_set():
                self.history = event["history"]
        elif kind == "memory_refresh":
            self.refresh_memory()
        elif kind == "memory_context":
            self.window.memory_panel.context_preview.setPlainText(event["text"])
        elif kind == "memory_status":
            self.window.memory_panel.status.setText(event["text"])
            self.window.set_status(event["text"])
        elif kind == "character_state":
            self.window.set_character_state(event["snapshot"])
        elif kind == 'capture_status':
            self.window.state_dashboard.set_capture_status(event.get('enabled', False),
                event.get('error') or event.get('message', ''))
        elif kind == 'avatar_revision_changed':
            avatar = getattr(self.window, 'avatar_widget', None)
            if avatar is not None: avatar.reload_character()
        elif kind == 'avatar_behaviors_changed':
            avatar=getattr(self.window,'avatar_widget',None)
            if avatar is not None: avatar.refresh_clips()
        elif kind == 'avatar_performance':
            if event.get('state'):
                snapshot=self.character_state.set_values(**event['state'])
                self.window.set_character_state(snapshot)
                if self.memory_session_id and getattr(getattr(self,'configuration_capture',None),'enabled',False):
                    self.memory.record_state_event(self.memory_session_id,snapshot,event='avatar_performance')
            self.window.apply_avatar_command(event['command'])
        elif kind == "avatar_command":
            self.window.apply_avatar_command(event["command"])
        elif kind == "avatar_speaking":
            speaking = bool(event["speaking"])
            if speaking != self._avatar_speaking:
                self._avatar_speaking = speaking
                self.window.set_avatar_speaking(speaking)
                self.update_character_state("voice_start" if speaking else "voice_end")
        elif kind == "error":
            self.window.set_status(event["text"])
            self.window.append_message("System", event["text"])
            if self.job_kind == 'chat':
                strip = getattr(self.window, 'work_status_strip', None)
                previous = getattr(strip, 'snapshot', {})
                if previous.get('state') != 'error':
                    self.window.set_work_status({'state': 'error',
                        'summary': 'The request stopped because of an error. See the chat error for details.',
                        'last_success': previous.get('last_success', ''),
                        'next_step': 'Review Activity and saved progress before continuing.', 'action': 'activity'})
        elif kind == "finished":
            if event.get("action_id", self.action_id) != self.action_id:
                return
            if self.job_kind == 'chat':
                self._offer_chat_retry(event)
                self.finish_user_update_turn()
            if hasattr(self, "idle"):
                self.idle.engine.note_user_activity()
            self.window.set_busy(False)
            self.window.finish_generation_progress(cancelled=bool(event.get('cancelled')))
            if self._avatar_speaking:
                self.handle({"type": "avatar_speaking", "speaking": False})
            if event["cancelled"]:
                self.window.set_status("Stopped · partial replies are not added to conversation history")
                if self.job_kind == 'chat':
                    previous = getattr(getattr(self.window, 'work_status_strip', None), 'snapshot', {})
                    if previous.get('state') not in {'error', 'paused'}:
                        self.window.set_work_status({'state': 'paused', 'summary': 'The request was stopped.',
                            'last_success': previous.get('last_success', ''),
                            'next_step': 'Review saved progress before continuing.', 'action': 'kanban'})
            if self.job_kind == "activation" and self._activation is not None:
                if event.get("succeeded") and not event["cancelled"]:
                    self._activation["models_ready"] = True
                else:
                    self._activation = None
                    self._activation_notice = "Activation stopped" if event["cancelled"] else "Activation failed"
                self._update_activation_status()
            if self.live_active:
                self.window.set_listening_status("Listening · speak when ready")
        elif kind == 'cached_agent_models':
            self.window.set_cached_agent_models(event['models'])
        elif kind == "models":
            if event.get("provider") != self.window.settings().get("agent_provider"):
                return
            if "source" in event and tuple(event["source"]) != self.reasoning_source(self.current()):
                return
            selected = self.window.settings().get("agent_model") or self.settings.get("agent_model")
            self.window.set_agent_models(event["models"])
            if selected not in event["models"]:
                selected = next((m for m in event["models"] if "qwen3-4b" in m.lower()), "")
                if not selected:
                    selected = next((m for m in event["models"] if "embed" not in m.lower()), "")
            if selected:
                self.window.apply_settings({"agent_model": selected})
        elif kind == "service_status":
            if "source" in event and tuple(event["source"]) != self.reasoning_source(self.current()):
                return
            if not self.job or not self.job.is_alive():
                self.window.set_status(event["text"])
        elif kind == "agent_steering_status":
            if "source" in event and tuple(event["source"]) != self.reasoning_source(self.current()):
                return
            if hasattr(self.window, "set_agent_steering_status"):
                self.window.set_agent_steering_status(event)
        elif kind == "image_status":
            if event.get("model_id", self.window.settings().get("image_model")) != self.window.settings().get("image_model"):
                return
            if event.get("compute_mode", self.active_image_compute_mode) != self.active_image_compute_mode:
                return
            if hasattr(self.window, "set_image_status"):
                self.window.set_image_status(event)
        elif kind == "image_complete":
            if self.image_cancel.is_set():
                return
            self.refresh_saved_images()
            self.window.set_generated_image(event["path"], event["metadata"])
            self.window.append_image(event["path"], event["metadata"])
            if hasattr(self.window, "set_image_progress"):
                self.window.set_image_progress("Image generated locally · saved with its prompt and settings")
            if not self.job or not self.job.is_alive():
                self.window.set_status("Image generated locally · saved with its prompt and settings")
            if event.get("fullscreen"):
                self.window.show_generated_image_fullscreen(event["path"])
            self.record_conversation_image_result(event)
            if getattr(self, 'visual_monitor', None) is not None and not self._private_analysis_active:
                from .visual_outputs import publish_generated
                publish_generated(self, event)
        elif kind == "image_progress":
            if hasattr(self.window, "set_image_progress"):
                self.window.set_image_progress(event["text"])
            if not self.job or not self.job.is_alive():
                self.window.set_status(event["text"])
        elif kind == "image_error":
            self.record_conversation_image_result(event)
            if hasattr(self.window, "set_image_progress"):
                self.window.set_image_progress(event["text"])
            self.window.append_message("System", "Image generation: " + event["text"])
        elif kind == "refresh":
            self.refresh()
        elif kind == "listened":
            self.listened.add(event["id"])
            self.window.set_status("Playback complete · check the clips you want to train on")
        elif kind == "transcript":
            if event.get('_speech_generation', self._speech_input_generation) != self._speech_input_generation:
                return
            if is_deactivate_command(event['text']):
                self.deactivate_harley()
                return
            if desktop_control_command(event['text']) == 'stop':
                self.stop_desktop_control()
                return
            if self.queue_recorded_image_input(event):
                self.interrupt_desktop_task()
                return
            if self.queue_recorded_desktop_input(event):
                return
            self.window.prompt.setPlainText(event["text"])
            self._transcript_metadata = dict(event)
            self.window.set_status("Transcript ready · edit if needed, then Send")
        elif kind == "training_progress":
            self.window.set_training_progress(event["progress"])
        elif kind == "training_complete":
            self.window.set_training_progress({"status": "completed", "active": False,
                                               "message": "Training finished. Select the trained voice to audition it."})
            self.refresh()
            self.window.set_status("Local training complete · choose Use trained voice to audition")

    def _start_image_request(self, request, *, fullscreen=False, compose_prompt=None, settings_override=None, history_override=None):
        """Compose an image prompt from conversation, then call the local image worker."""
        if self._recovery_blocked(): return False
        request_started = time.perf_counter()
        settings = dict(settings_override or self.current())
        if settings['image_compute_mode'] == 'auto':
            # Native Metal has no NVIDIA ownership handoff. Resolve it before
            # comparing workers so Auto can reuse the same installed runtime.
            settings['image_compute_mode'] = (
                ('metal' if sys.platform == 'darwin' else 'auto')
                if self._auto_image_gpu(settings) else 'cpu')
        should_compose = bool(settings.get('image_use_agent_prompt', True) if compose_prompt is None else compose_prompt)
        if self.image_job and self.image_job.is_alive():
            self.window.set_status("An image is already rendering · use Stop image before starting another")
            return False
        if self.external_training_path is not None and self.active_image_compute_mode != "cpu":
            self.window.set_status("Finish the running training job before starting a GPU image.")
            return False
        epoch = self.chat_epoch
        def notify(kind, **data):
            self.emit(kind, epoch=epoch, image_request_id=image_request_id, **data)
        history = [dict(message) for message in (history_override if history_override is not None else self.history[-6:])]
        request = str(request).strip()
        if not request and not history:
            self.window.set_status("Describe an image, or have a conversation to illustrate first.")
            return False
        if not request and not settings.get("image_use_agent_prompt", True):
            self.window.set_status("Enter a direct image prompt, or enable the agent to illustrate this conversation.")
            return False
        self.image_request_id += 1
        image_request_id = self.image_request_id
        def task(cancel):
            launched = False
            try:
                from .image_runtime import ImageRuntime
                model_id = settings.get("image_model", "flux2-klein-4b-q4")
                compute_mode = settings["image_compute_mode"]
                if self.image_runtime is not None and (self.image_runtime.model_id != model_id
                        or self.image_runtime.compute_mode != compute_mode
                        or getattr(self.image_runtime, 'gpu_device', 'auto') != settings.get('image_gpu_device', 'auto')
                        or getattr(self.image_runtime, 'speech_gpu_device', 'auto') != settings.get('speech_gpu_device', 'auto')
                        or getattr(self.image_runtime, 'studio_gpu_device', 'auto') != settings.get('studio_gpu_device', 'auto')):
                    self.image_runtime.close()
                    self.image_runtime = None
                def make_runtime(mode):
                    return ImageRuntime(model_id=model_id, compute_mode=mode,
                        gpu_device=settings.get('image_gpu_device', 'auto'),
                        speech_gpu_device=settings.get('speech_gpu_device', 'auto'),
                        studio_gpu_device=settings.get('studio_gpu_device', 'auto'),
                        storage_budget=self.idle.storage if hasattr(self, "idle") else None)
                if self.image_runtime is None:
                    self.image_runtime = make_runtime(compute_mode)
                runtime = self.image_runtime
                status = runtime.status()
                if not status["ready"] and compute_mode == 'auto':
                    # The GPU path is unavailable: render this Auto request on CPU as before.
                    runtime.close()
                    compute_mode = settings["image_compute_mode"] = 'cpu'
                    runtime = self.image_runtime = make_runtime('cpu')
                    status = runtime.status()
                if not status["ready"]:
                    raise RuntimeError(status["message"])
                prompt = request
                if should_compose:
                    if not settings.get("agent_model"):
                        raise RuntimeError("Select a local reasoning model to compose the image prompt.")
                    instruction = settings.get("image_prompt_instruction", "")
                    messages = [{"role": "system", "content": instruction}] + history
                    messages.append({"role": "user", "content": request or "Create an image reflecting the recent conversation."})
                    messages = bounded_messages(messages)
                    notify("status", text="Pandora is composing an image prompt from this conversation")
                    # Exact, editable image instructions replace the chat persona.
                    client = self.reasoning_client(settings)
                    prompt = "".join(client.stream_chat(settings["agent_model"], messages, cancel)).strip()
                if cancel.is_set():
                    return
                if not prompt or len(prompt) > 6000:
                    raise RuntimeError("The image prompt must contain 1–6000 characters.")
                prompt_seconds = time.perf_counter() - request_started
                self.image_cancel = threading.Event()
                image_cancel = self.image_cancel
                omni_gpu_image = self._uses_omni(settings) and compute_mode != 'cpu'
                if omni_gpu_image:
                    # Text composition has finished. GPU rendering owns the
                    # cards until its worker yields; no concurrent Omni reload.
                    self._release_omni_compute()
                    self._omni_gpu_image_active = True
                def render():
                    try:
                        if compute_mode == 'auto':
                            self._auto_compute_role = 'image'
                        notify("image_progress", text="Rendering locally · you can continue the conversation")
                        result = runtime.generate(prompt, settings, image_cancel,
                                     reference_paths=settings.get("image_reference_paths", []),
                                     on_progress=lambda message: notify("image_progress", text=message))
                        if not image_cancel.is_set():
                            result["metadata"]["request"] = request
                            result["metadata"]["agent_model"] = settings.get("agent_model", "")
                            result["metadata"]["agent_model_variant"] = settings.get("agent_model_variant", "")
                            result["metadata"]["agent_prompt_used"] = should_compose
                            result["metadata"]["prompt_source"] = 'conversation_tool' if compose_prompt is False else ('agent_composer' if should_compose else 'direct')
                            result["metadata"]["prompt_seconds"] = prompt_seconds
                            result["metadata"]["total_response_seconds"] = time.perf_counter() - request_started
                            from .design_workflow import finish_generation
                            finish_generation(settings,result,budget=self.storage,controller=self)
                            atomic_json(Path(result["path"]).with_suffix(".json"), result["metadata"])
                            atomic_json(DATA / "last_generated_image.json", {"path": result["path"]})
                            notify("image_complete", fullscreen=fullscreen, **result)
                    except Exception as exc:
                        from .design_workflow import finish_failed
                        try: finish_failed(settings,exc,budget=self.storage,controller=self)
                        except Exception: pass  # Preserve the original render failure.
                        if not image_cancel.is_set():
                            notify("image_error", text=str(exc))
                    finally:
                        if omni_gpu_image:
                            self._omni_gpu_image_active = False
                        if image_cancel.is_set():
                            notify("image_progress", text="Image stopped · cached models remain loaded")
                        if compute_mode == 'auto':
                            # Auto borrowed the image GPU for this render only; voice keeps the card afterwards.
                            if self.image_runtime is runtime:
                                self.image_runtime = None
                            try:
                                runtime.close()
                            finally:
                                self._auto_compute_role = 'voice'
                        self.emit("image_busy", busy=False, image_request_id=image_request_id)
                self.image_job = threading.Thread(target=render, daemon=True, name="Pandora image render")
                launched = True
                self.image_job.start()
            except Exception as exc:
                if not cancel.is_set():
                    notify('image_error', text=str(exc))
                from .design_workflow import finish_failed
                try: finish_failed(settings,exc,budget=self.storage,controller=self)
                except Exception: pass
                raise
            finally:
                if not launched:
                    self.emit("image_busy", busy=False, image_request_id=image_request_id)
        if hasattr(self.window, "set_image_busy"):
            self.window.set_image_busy(True)
        if not self.run(task, "Preparing local image generation", kind="image_plan"):
            if hasattr(self.window, "set_image_busy"):
                self.window.set_image_busy(False)
            return False
        return True

    def stop_image(self):
        self.cancel_image_queue()
        self.image_cancel.set()
        if self.job_kind == "image_plan" and self.job and self.job.is_alive():
            self.cancel.set()
        if hasattr(self.window, "set_image_progress"):
            self.window.set_image_progress("Stopping image generation…")

    def _voice_settings(self, settings):
        settings = self._execution_voice_settings(settings)
        options = voice_options(settings)
        result = dict(settings)
        result.pop("voice_description", None)
        result.update(options)
        # Only response_voice_settings supplies this private, per-request
        # override. Studio previews keep the actual quality slider unchanged.
        live_steps = settings.get("_studio_live_steps_override")
        if live_steps is not None:
            if settings.get("tts_model") != "voxcpm2" or type(live_steps) is not int or live_steps not in {3, 4, 6, 8, 12}:
                raise ValueError("Live VoxCPM steps must be 3, 4, 6, 8 or 12.")
            result["inference_steps"] = live_steps
        return result

    def response_voice_settings(self, settings):
        if self._uses_omni(settings):
            result = dict(settings, tts_model='qwen3_omni')
            result.pop('_studio_live_steps_override', None)
            return result
        if settings.get("live_tts_model", "kokoro") == "studio":
            result = dict(settings)
            result.pop("_studio_live_steps_override", None)
            if result.get("tts_model") == "voxcpm2":
                live_steps = result.get("studio_live_steps", 0)
                if type(live_steps) is not int or live_steps not in {0, 3, 4, 6, 8, 12}:
                    raise ValueError("Live VoxCPM steps must be 0 (follow Studio), 3, 4, 6, 8 or 12.")
                if live_steps:
                    result["_studio_live_steps_override"] = live_steps
            return self._execution_voice_settings(result)
        result = dict(settings, tts_model="kokoro", device=settings.get('kokoro_device', 'cpu'),
                      tts_python=settings.get("kokoro_python") or str(venv_python(ROOT, '.venv-kokoro')),
                      tts_threads=settings.get("kokoro_threads", 8),
                      reference_path="", reference_text="", voxcpm_adapter_path="", voxcpm_adapter_sha256="")
        result.pop("_studio_live_steps_override", None)
        # Kokoro is a separate stock voice; Studio cloning remains independent.
        return result

    def _voice_runtime(self, settings):
        settings = self._execution_voice_settings(settings)
        key = self._voice_identity(settings)
        is_live = settings.get("tts_model") == "kokoro"
        runtime = self.live_speech if is_live else self.speech
        attribute = "live_voice_key" if is_live else "voice_key"
        if key != getattr(self, attribute):
            if not is_live and self._studio_stopped_for_mode:
                self._studio_stopped_for_mode = False
            else:
                runtime.stop()
            setattr(self, attribute, key)
        return runtime

    @staticmethod
    def _voice_identity(settings):
        return tuple(settings.get(key) for key in (
            "tts_model", "device", "speech_gpu_device", "tts_python", "cosyvoice_repo", "zonos_endpoint",
            "voxcpm_context_tokens", "voxcpm_adapter_path", "voxcpm_adapter_sha256",
            "tts_threads", "tts_interop_threads", "voxcpm_fold_vae", "voxcpm_merge_lora",
            "voxcpm_trim_kv", "voxcpm_efficient_attention", "voxcpm_compact_memory", "voxcpm_cuda_graph"))

    def _prepare_local_models(self, settings, cancel, *, activation=False):
        """Prepare the same cached workers used by conversation and recording."""
        if self._uses_omni(settings):
            if not settings.get('speech_models_enabled', True):
                raise RuntimeError('The full Omni suite requires Speech models. Choose a text/vision reasoner while speech is disabled.')
            reasoning = self.reasoning_client(settings)
            self.emit('status', text='Preparing local Omni · reasoning and native speech')
            reasoning.prepare(cancel=cancel)
            if not cancel.is_set() and not self._uses_native_omni_asr(settings):
                self.emit('status', text='Preparing microphone · cached Whisper')
                model = settings.get('asr_path') or str(self.cache.resolve('asr_small'))
                ready = False
                for event in self.asr.request({'action': 'prepare_asr', 'model_path': model,
                        **self._speaker_options(settings), 'device': self._asr_device(settings),
                        'cuda_library_path': settings.get('asr_cuda_library_path', ''),
                        'cpu_threads': settings.get('asr_threads', 12)}, cancel=cancel):
                    ready |= event.get('type') == 'ready'
                if activation and not cancel.is_set() and not ready:
                    raise RuntimeError('Cached Whisper did not confirm microphone readiness.')
            if not cancel.is_set():
                self.emit('status', text='Omni ready · ' + ('native microphone' if self._uses_native_omni_asr(settings) else 'cached Whisper microphone'))
            return
        if settings.get('speech_models_enabled', True):
            voice = self.response_voice_settings(settings)
            path = self.cache.resolve(voice["tts_model"])
            runtime = self._voice_runtime(voice)
            self.emit("status", text="Preparing live voice · loading cached local weights")
            runtime.prepare(voice["tts_model"], path, self._voice_settings(voice), cancel)
        if cancel.is_set():
            return
        reasoning = self.reasoning_client(settings)
        if settings.get("agent_model") and hasattr(reasoning, "warm"):
            self.emit("status", text="Preparing the local reasoning model")
            prompt = self.compose_chat_prompt(settings)
            bounded_messages([{"role": "system", "content": prompt}], **conversation_budget(settings))
            if settings.get("agent_provider") == "native_steering" and hasattr(reasoning, "warm_context"):
                reasoning.warm_context(settings["agent_model"], self.compose_chat_messages(settings, ""), cancel)
            else:
                reasoning.warm(settings["agent_model"], cancel, system_prompt=prompt)
        elif activation:
            raise RuntimeError("Choose an installed local reasoning model before activating Harley.")
        if cancel.is_set():
            return
        if not settings.get('speech_models_enabled', True):
            self.emit('status', text='Reasoning ready · ASR and TTS disabled')
            return
        self.emit("status", text="Preparing local speech recognition")
        model = settings.get("asr_path") or str(self.cache.resolve("asr_small"))
        asr_ready = False
        for event in self.asr.request({"action": "prepare_asr", "model_path": model,
                                      **self._speaker_options(settings),
                                      "device": self._asr_device(settings),
                                      "cuda_library_path": settings.get("asr_cuda_library_path", ""),
                                      "cpu_threads": settings.get("asr_threads", 12)}, cancel=cancel):
            asr_ready |= event.get("type") == "ready"
        if cancel.is_set():
            return
        if activation and not asr_ready:
            raise RuntimeError("Speech recognition finished preparing without confirming readiness.")
        self.emit("status", text="Local models prepared · ready for a spoken response")

    def warmup_voice(self):
        if self._recovery_blocked() or self._activation is not None:
            return
        settings = self.current()
        self.save(settings)
        self.run(lambda cancel: self._prepare_local_models(settings, cancel),
                 "Preparing local voice", kind="voice_warmup")

    def deactivate_harley(self):
        """Stop the local session without inference, then follow normal app shutdown."""
        if self._closed:
            return
        # Review embedded editor drafts before stopping workers or closing memory.
        # The window's Close event reaches this method through the recovery guard.
        if (getattr(self, 'kanban', None) is not None and self._deactivation is None
                and not getattr(self.window, '_harness_close_approved', False)):
            def approved():
                self.window._harness_close_approved = True
                self.deactivate_harley()
            self.kanban.confirm_close(approved)
            return
        self.reset_image_dialog()
        if self._deactivation is not None:
            if self._deactivation['phase'] != 'failed':
                return
            # Keep detached microphone ownership and diagnostics across a retry.
            # Work admission remains fenced by the existing deactivation object.
            self._deactivation['phase'] = 'waiting'
            self._deactivation.pop('settings_saved', None)
        else:
            self._deactivation = {'phase': 'waiting', 'errors': [], 'started': time.monotonic()}
        self.window.deactivate_harley_button.setText('Deactivate')
        self.window.setProperty('session_shutting_down', True)
        self._activation = None
        self.activation_timer.stop()
        self.window.set_activation_status('Deactivating…')
        self.window.setEnabled(False)
        self.deactivation_timer.start()
        self._poll_deactivation()

    def _deactivation_failed(self, exc):
        state = self._deactivation
        if state is None:
            return
        state['phase'] = 'failed'
        state['errors'].append(str(exc))
        self.deactivation_timer.stop()
        self.window.setEnabled(True)
        self.window.deactivate_harley_button.setText('Retry deactivate')
        self.window.set_activation_status('Shutdown incomplete')
        self.window.activate_harley_button.setEnabled(False)
        self.window.set_status('Shutdown incomplete · ' + str(exc)[:300] + ' · Close the window again to retry.')
        self._refresh_memory_persistence_status()

    def _begin_deactivation(self):
        self._forget_chat_retry()
        state = self._deactivation
        state['phase'] = 'draining'
        private_view = getattr(self, '_private_file_view', None)
        private_drain = private_view.begin_shutdown() if private_view is not None else None
        from .agent_browser import get_browser_service
        get_browser_service().stop()
        self.request_visual_trials_shutdown()
        self.suspend_image_queue()
        if getattr(self, 'visual_monitor', None) is not None:
            self.visual_monitor.reset()
        self._event_generation += 1
        self.chat_epoch += 1
        self.cancel.set()
        self.image_cancel.set()
        self.stop_desktop_control('Deactivating Harley')
        if self.active_speech_cancel is not None:
            self.active_speech_cancel.set()
        # Configuration and RAM checkpoints still need to reserve disk space.
        # Do not cancel their shared inventory while writers are draining.
        self.idle.close(keep_storage=True)
        if self.memory.persistence_status().get('mode') == 'ram':
            # A long drain or a retry still needs a fresh quota inventory for
            # the final checkpoint. The close path stops it again afterwards.
            self.storage.start()
        self.stop_code_assist()
        self.record_timer.stop()
        self.live_timer.stop()
        if getattr(self, 'capture_timer', None) is not None:
            self.capture_timer.stop()
        state['recording'] = bool(state.get('recording') or self.recording)
        recording, self.recording = state['recording'], False
        if self.live_capture is not None:
            state['capture'], self.live_capture = self.live_capture, None
        capture = state.get('capture')
        self.set_live_session(False, cancel_active=False)
        self._turn_metadata = self._transcript_metadata = self._pending_live_metadata = None
        self.player.stop()
        self.window.shutdown_avatar()
        if self.external_training_path is not None:
            self.cancel_training()
        if self._active_turn and not self._active_turn.get('completed'):
            self._active_turn = dict(self._active_turn, cancelled=True)
            self.record_turn_context('cancelled')

        def stop_devices():
            # Native model shutdown can wait on pipe/driver locks. Keep Qt alive
            # while those workers stop, and leave Kuzu open for their final writes.
            if private_drain is not None:
                private_drain.wait()  # Private request owns its cache cleanup until drained.
            operations = []
            if recording:
                operations.append(self.recorder.stop)  # Discard; never enqueue ASR.
            if capture is not None:
                operations.append(capture.stop)
            operations.extend((self.speech.stop, self.live_speech.stop, self.asr.stop, self.training.stop))
            if getattr(self, 'code_assist_service', None) is not None:
                operations.append(self.code_assist_service.close)
            if self.resident_reasoning:
                identity, client = self.resident_reasoning
                def unload():
                    if hasattr(client, 'timeout'):
                        client.timeout = min(client.timeout, 3)
                    if identity[0] == 'llama_cached':
                        client.server.close()  # The shared server may hold the pinned specialist.
                    else:
                        client.unload(identity[2])
                operations.append(unload)
            for runtime in (self.native_agent, self.gemma_agent, getattr(self, '_chat_image_observer', None),
                            getattr(self, 'omni_agent', None), self.image_runtime,
                            self.cached_llama, self.ollama_service):
                if runtime is not None:
                    operations.append(runtime.close)
            for operation in operations:
                try:
                    operation()
                except Exception as exc:
                    state['errors'].append(str(exc))

        state['stop_thread'] = threading.Thread(target=stop_devices, daemon=True,
                                                name='Pandora deactivation device stop')
        state['stop_thread'].start()

    def _poll_deactivation(self):
        state = self._deactivation
        if state is None or self._closed:
            return
        if self._recovery is not None:
            self.window.set_status('Deactivating Harley · waiting for memory recovery to finish…')
            return
        if state['phase'] == 'waiting':
            try:
                self._begin_deactivation()
            except Exception as exc:
                self._deactivation_failed(exc)
                return
        if state['phase'] != 'draining':
            return
        # An already running image planner can publish a new cancel token before
        # it exits. Fence every current token until all producers have stopped.
        self.cancel.set()
        self.image_cancel.set()
        self.idle.cancel.set()
        capture = state.get('capture')
        workers = (self.job, self.image_job, self.desktop_job, self.desktop_cleanup,
                   getattr(self, '_memory_startup_worker', None),
                   self.idle.worker, getattr(self.idle, '_pause_worker', None), state.get('stop_thread'),
                   getattr(getattr(self, 'visual_trials', None), 'cleanup_thread', None),
                   getattr(getattr(self, 'code_assist_service', None), 'worker', None),
                   getattr(capture, '_thread', None), getattr(capture, '_closing', None))
        if self.external_training_path is not None:
            self._poll_external_training()
        if (any(worker is not None and worker.is_alive() for worker in workers)
                or self.external_training_path is not None or self._image_mode_switching):
            self.window.set_status('Deactivating Harley · stopping local workers and saving progress…')
            return
        if self.window.avatar_shutdown_pending():
            # deleteLater needs another Qt event turn. A fast device-stop worker
            # must not close the last window while WebEngine still owns pages.
            self.window.set_status('Closing character renderer…')
            return
        # The desktop's periodic configuration mirror can be several writes
        # behind. Save once, fence it, and let the normal timer observe its
        # completion. Embedded users without the scheduler close synchronously.
        if getattr(self, '_start_idle', False) and getattr(self, 'configuration_capture', None) is not None:
            try:
                if not state.get('settings_saved'):
                    self.save(_during_shutdown=True)
                    state['settings_saved'] = True
                    self.record_turn_context('capture_close')
                if not self.configuration_capture.begin_close():
                    self.window.set_status('Closing · finishing configuration saves…')
                    return
            except Exception as exc:
                self._deactivation_failed(exc)
                return
        # close() repeats runtime cleanup after the drain, catching a runtime
        # created by a worker just as cancellation began. No producer can reload it.
        state['phase'] = 'closing'
        self.deactivation_timer.stop()
        try:
            self.close()
        except Exception as exc:
            self._deactivation_failed(exc)
            return
        self.window.close()

    def activate_harley(self):
        if self._closed or self._recovery_blocked() or self._activation is not None:
            return
        if self.recording or (self.job and self.job.is_alive()):
            self.window.set_status("Finish the current action before activating Harley.")
            return
        if self.idle.defer(self.activate_harley):
            return
        retry_desktop = self._activation_notice == "Desktop could not open"
        self._activation_notice = ""
        try:
            if not self.current().get("agent_model"):
                raise RuntimeError("Choose an installed local reasoning model before activating Harley.")
            if not self.memory_session_id and not self.initialize_memory():
                raise RuntimeError("Harley's saved conversation could not be opened. Check the Memory tab.")
            self.window.avatar_enabled.setChecked(True)
            self.window._ensure_avatar()
            stage = self.window.avatar_widget
            if stage is None:
                raise RuntimeError(self.window.avatar_status.text())
            if retry_desktop and stage.desktop_active:
                stage.reload_character()
            else:
                stage.show_desktop()
            if not stage.desktop_active:
                raise RuntimeError(stage.status.text())
        except (OSError, RuntimeError, ValueError) as exc:
            self._activation_notice = "Activation failed"
            self.window.set_status(str(exc))
            self._update_activation_status()
            return

        settings = self.current()
        self._activation = {"models_ready": False, "desktop_deadline": time.monotonic() + 30}
        if not self.run(lambda cancel: self._prepare_local_models(settings, cancel, activation=True),
                        "Activating Harley · preparing cached local models", kind="activation"):
            self._activation = None
            self._activation_notice = "Activation incomplete"
        self._update_activation_status()

    @capture_origin('user', 'activate_harley')
    def _finish_harley_activation(self):
        self._activation = None
        try:
            if not self.idle.timer.isActive():
                self._get_recovery_service().ensure_baseline(self.current(), source='user')
            updates = {"reflection_enabled": True, "avatar_enabled": True}
            if any(self.settings.get(key) != value for key, value in updates.items()):
                save_settings(load_settings() | updates)
                self.settings.update(updates)
            self.window.memory_panel.reflection.apply_settings(updates)
            self.idle.update_policy()
            self.idle.engine.note_user_activity()
            self.idle.start_scheduler()
        except (OSError, RuntimeError, ValueError) as exc:
            self._activation_notice = "Self-assessment unavailable"
            self.window.set_status(str(exc))
            return
        self.window.set_status("Harley active · local models prepared · conversation resumed")

    def _update_activation_status(self):
        if self._closed or self._recovery is not None:
            return
        stage = self.window.avatar_widget
        overlay = stage.desktop_overlay if stage and stage.desktop_active else None
        desktop = "Desktop hidden"
        if overlay is not None and overlay.isVisible():
            desktop = ("Desktop loading" if not stage.loaded else
                       "Desktop moving" if overlay.in_motion else "On desktop")
        pending = self._activation
        if pending and pending["models_ready"]:
            if desktop == "On desktop":
                self._finish_harley_activation()
            elif desktop == "Desktop hidden" or time.monotonic() >= pending["desktop_deadline"]:
                self._activation = None
                self._activation_notice = "Desktop could not open"
                self.window.set_status("Models prepared · desktop entrance did not finish. Try Activate Harley again.")
        if getattr(self, '_memory_startup_failed', False):
            reflection = "Memory needs attention · see Memory"
        elif self.settings.get('operator_activity_hold'):
            from .agent_profiles import activity_hold_label
            reflection = activity_hold_label(self.settings['operator_activity_hold'])
        elif not self.idle.engine.policy.enabled:
            reflection = "Self-assessment off"
        elif not self.idle.timer.isActive():
            reflection = "Self-assessment paused"
        elif self.idle.working():
            reflection = "Self-assessment running"
        elif self.idle.status_text.startswith(("Idle activity paused:", "Idle memory unavailable:")):
            reflection = "Self-assessment paused"
        else:
            reflection = "Self-assessment waiting"
        if self._activation is not None:
            phase = "Waiting for desktop entrance" if self._activation["models_ready"] else "Preparing local models"
            text = f"{phase} · {desktop}"
        else:
            text = " · ".join(part for part in (self._activation_notice, desktop, reflection) if part)
        self.window.set_activation_status(text, activating=self._activation is not None, detail=self.idle.status_text,
                                          running_tool=self.live_tools.elapsed(self.idle, time.monotonic()))

    def prepare_on_startup(self):
        if self._closed or self._deactivation is not None:
            return
        if not getattr(self, '_workspace_runtime_started', False):
            self._workspace_runtime_started = True
            def prepare_workspace():
                from .sandbox_runtime_sync import ensure_local_runtime, WorkspaceRuntimeBusy
                waiting = False
                try:
                    while not self._closed and self._deactivation is None:
                        try:
                            result = ensure_local_runtime()
                            break
                        except WorkspaceRuntimeBusy:
                            if not waiting and not getattr(self, '_memory_startup_failed', False):
                                self.emit('status', text='Local VM busy · waiting to sync tools from this computer')
                            waiting = True
                            time.sleep(5)
                    else:
                        self._workspace_runtime_started = False
                        return
                    if (result.get('status') == 'updated' or waiting) and not self._closed and not getattr(self, '_memory_startup_failed', False):
                        self.emit('status', text='Local VM tools updated from this computer · saved projects preserved')
                except Exception as exc:
                    self._workspace_runtime_started = False
                    if not self._closed and not getattr(self, '_memory_startup_failed', False):
                        self.emit('status', text='Workspace tools need attention: ' + str(exc))
            threading.Thread(target=prepare_workspace, name='Pandora workspace tools', daemon=True).start()
        if (self.current().get("live_speak") and not self.recording
                and not (self.job and self.job.is_alive())):
            self.warmup_voice()

    def speak(self, text, settings, cancel, started, metrics, *, buffered=False, sink=None):
        if cancel.is_set() or not settings.get('speech_models_enabled', True) or not getattr(self, 'settings', {}).get('speech_models_enabled', True):
            return 0.0
        import numpy as np
        if self._uses_omni(settings):
            from .omni_speech import stream_speech
            from .omni_delivery import speech_options
            settings = self.response_voice_settings(settings)
            # Omni uses its own Talker voice; saved legacy voice controls stay intact.
            options = {'gain': 1.0, 'playback_rate': 1.0, 'pause_ms': 0}
            state = self._memory_call(self.character_state.snapshot, default={})
            audio_stream = stream_speech(self.reasoning_client(settings), text, cancel,
                                        **speech_options(settings, state))
        else:
            options = self._voice_settings(settings)
            runtime = self._voice_runtime(settings)
            path = self.cache.resolve(settings["tts_model"])
            audio_stream = runtime.stream(settings["tts_model"], path, text, options, cancel)
        output = sink or self.player
        # Complete previews retain their existing quality/resampling behavior.
        # Chunk streaming is admitted only after measured production is fast
        # enough; a slower producer keeps the entire phrase buffered.
        adaptive = (AdaptiveChunkBuffer(settings.get("studio_prebuffer_seconds", .64),
                                       settings.get("studio_stream_rtf_limit", .85), clock=time.perf_counter,
                                       playback_backlog=getattr(sink, "remaining_seconds", None),
                                       # Only estimate ordinary English prose; numbers,
                                       # code and other languages keep full-phrase fallback.
                                       expected_audio_seconds=(max(.5, len(text.strip()) / 12.)
                                           if re.fullmatch(r"[A-Za-z\s,.!?;:'\"’—-]+", text) else None))
                    if buffered and sink is not None and settings["tts_model"] == "voxcpm2"
                    and settings.get("studio_streaming", False) and options.get("playback_rate", 1.0) == 1.0 else None)
        self.emit("status", text=("Checking streaming speed · buffering local audio" if adaptive is not None else
                                 "Preparing a smooth spoken phrase" if sink is not None else
                                 "Preparing smooth preview · waiting for the complete utterance" if buffered
                                  else "Synthesizing · " + settings["tts_model"]))
        audio_seconds = 0.0
        preview_chunks = []
        preview_rate = None
        for samples, rate in audio_stream:
            if cancel.is_set():
                break
            if buffered:
                if not len(samples):
                    continue
                if preview_rate is not None and rate != preview_rate:
                    raise RuntimeError("Preview audio changed sample rate during generation.")
                preview_rate = rate
                if "first_generated_audio_seconds" not in metrics:
                    metrics["first_generated_audio_seconds"] = time.perf_counter() - started
                    self.emit("metrics", metrics=dict(metrics))
                if adaptive is not None:
                    data = np.clip(np.asarray(samples, dtype="float32") * options.get("gain", 1.0), -1.0, 1.0)
                    for ready, ready_rate in adaptive.push(data, rate):
                        if adaptive.admission_reason == "queued_audio_lead":
                            allow_slow = getattr(output, "allow_slow_stream", None)
                            if callable(allow_slow):
                                allow_slow()
                        output.write(ready, ready_rate)
                else:
                    preview_chunks.append(np.asarray(samples, dtype="float32").copy())
                audio_seconds += len(samples) / rate
                continue
            if "first_audio_seconds" not in metrics:
                metrics["first_audio_seconds"] = time.perf_counter() - started
                self.emit("metrics", metrics=dict(metrics))
                self.emit("avatar_speaking", speaking=True)
            self.emit("status", text="Speaking · local audio")
            audio_seconds += len(samples) / rate
            # Playback rate changes pitch too; the UI labels this honestly.
            playback_rate = options.get("playback_rate", 1.0)
            gain = options.get("gain", 1.0)
            data = np.clip(samples * gain, -1.0, 1.0)
            if playback_rate != 1.0:
                count = max(1, round(len(data) / playback_rate))
                data = np.interp(np.linspace(0, len(data) - 1, count), np.arange(len(data)), data).astype("float32")
            output.write(data, rate)
        if buffered and not cancel.is_set():
            if not audio_seconds:
                raise RuntimeError("The voice model returned no preview audio.")
            metrics["generation_seconds"] = time.perf_counter() - started
            rate = preview_rate
            # Resample the complete utterance once, so generation delays and
            # interpolation boundaries cannot create gaps between preview chunks.
            if adaptive is not None:
                for data, rate in adaptive.finish():
                    output.write(data, rate)
                key = "tts_streamed_phrases" if adaptive.streaming else "tts_buffered_phrases"
                metrics[key] = metrics.get(key, 0) + 1
                if adaptive.admission_reason == "queued_audio_lead":
                    metrics["tts_lead_streamed_phrases"] = metrics.get("tts_lead_streamed_phrases", 0) + 1
                    metrics["tts_last_lead_admission"] = adaptive.admission_details
                # Keep the admission measurement separate from later arrival
                # pacing, which can include backpressure from a full queue.
                metrics["tts_stream_rtf_estimate"] = (adaptive.admission_rtf if adaptive.streaming
                                                      else adaptive.rtf_estimate)
                metrics["tts_stream_latest_arrival_rtf"] = adaptive.rtf_estimate
                if adaptive.released_prebuffer_seconds is not None:
                    metrics["tts_prebuffer_audio_seconds"] = adaptive.released_prebuffer_seconds
                data = None
            else:
                data = np.clip(np.concatenate(preview_chunks) * options.get("gain", 1.0), -1.0, 1.0)
            playback_rate = options.get("playback_rate", 1.0)
            if data is not None and playback_rate != 1.0:
                count = max(1, round(len(data) / playback_rate))
                data = np.interp(np.linspace(0, len(data) - 1, count), np.arange(len(data)), data).astype("float32")
            if cancel.is_set():
                return audio_seconds
            if data is not None and sink is None:
                self.emit("status", text="Playing preview · complete local audio")
                def first_write():
                    metrics["first_audio_seconds"] = time.perf_counter() - started
                    metrics["first_playback_seconds"] = metrics["first_audio_seconds"]
                    self.emit("metrics", metrics=dict(metrics))
                    self.emit("avatar_speaking", speaking=True)
                output.write(data, rate, on_started=first_write)
            elif data is not None:
                output.write(data, rate)
        if audio_seconds and not cancel.is_set():
            silence = np.zeros(round(options.get("pause_ms", 0) / 1000 * rate), dtype="float32")
            output.write(silence, rate)
        if sink is not None and not cancel.is_set():
            end_phrase = getattr(sink, "end_phrase", None)
            if callable(end_phrase):
                end_phrase()
        return audio_seconds

    def preview(self, text):
        if self._recovery_blocked(): return
        settings = self.current()
        self.save(settings)
        def task(cancel):
            started = time.perf_counter()
            metrics = {}
            seconds = self.speak(text, settings, cancel, started, metrics, buffered=True)
            metrics.update(response_seconds=time.perf_counter() - started, generated_audio_seconds=seconds)
            self.emit("metrics", metrics=metrics)
            if not cancel.is_set():
                self.emit("status", text="Voice preview complete · generated locally")
        self.run(task, "Preparing smooth preview · first load and full generation can take time", kind="voice_preview")

    def _prepare_chat_images(self, settings, messages, cancel):
        """Interpret images once; keep normal reasoning/tools on their own client."""
        from .vision_defaults import resolve_settings_vision
        from .trial_models import OwnedImageObserver
        defaults = resolve_settings_vision(settings)
        observer = getattr(self, '_chat_image_observer', None)
        if not defaults.get('visual_observer_model'):
            if observer is not None:
                observer.close()
            return messages, {}
        if observer is None:
            observer = self._chat_image_observer = OwnedImageObserver()
        self.emit('status', text='Reading attached images with the local vision observer…')
        return observer.prepare(settings, defaults, messages, cancel)

    def _forget_chat_retry(self):
        self._chat_retry = None
        previous = getattr(getattr(self.window, 'work_status_strip', None), 'snapshot', {})
        if isinstance(previous, dict) and previous.get('action') == 'retry':
            self.window.set_work_status(dict(previous, action='prompt', next_step='Review the request in Prompt.'))

    def _offer_chat_retry(self, event):
        ticket = getattr(self, '_chat_retry', None)
        if ticket is None:
            return
        if (event.get('cancelled') or event.get('succeeded') or self.cancel.is_set()
                or not ticket.matches(self.chat_epoch, self._active_turn, self.memory_session_id, self.active_speaker_id)):
            self._forget_chat_retry()
            return
        # Steering may have changed the user's intent during selection. Never
        # silently retry just the original instruction and drop those updates.
        try:
            updates = self._chat_user_update_target and self._updates().records(self._chat_user_update_target)
        except (OSError, RuntimeError, ValueError):
            updates = True
        if updates:
            self._forget_chat_retry()
            self.window.set_work_status({'state': 'error', 'summary': 'Action selection failed. No tool ran.',
                'next_step': 'Review Updates before continuing the request.', 'action': 'prompt'})
            return
        if ticket.recovery and self.idle.request_fresh_selection(ticket.recovery):
            # The saved agenda remains the only source of work. Never leave a
            # second, replayable foreground request alongside its continuation.
            self._chat_retry = None
            self.window.set_work_status({'state': 'waiting', 'summary': 'Selection failed. No tool ran.',
                'next_step': 'Activity will revisit the saved goal when eligible. Chat won’t replay this message.',
                'action': 'kanban'})
            return
        previous = self.window.work_status_strip.snapshot
        summary = previous.get('summary') if previous.get('state') == 'error' else ''
        self.window.set_work_status({'state': 'error', 'summary': summary or 'Invalid action format. No tool ran.',
            'next_step': ('Retry uses the same saved task.' if ticket.task_id else
                          'Retry uses your original request.'), 'action': 'retry'})

    def retry_chat(self):
        """User-only first-selection retry. Never replay a previously dispatched action."""
        ticket = self._chat_retry
        if self._recovery_blocked() or ticket is None:
            return
        current = self.window.work_status_strip.snapshot
        if (current.get('action') != 'retry' or self.cancel.is_set()
                or not ticket.matches(self.chat_epoch, self._active_turn, self.memory_session_id, self.active_speaker_id)):
            self._forget_chat_retry()
            self.window.set_status('This request is no longer current. Review the task before continuing.')
            return
        if (self.recording or self._private_analysis_active or getattr(self, '_visual_trial_token', None) is not None
                or (self.job and self.job.is_alive()) or self.idle.working() or self.idle.pending):
            self.window.set_status('Wait for current work to finish before retrying.')
            return
        if not self.current().get('conversation_tools_enabled', True):
            self.window.set_status('Conversation tools are disabled. Review your settings before retrying.')
            return
        self.chat(ticket.text, speaker_id=ticket.speaker_id, speaker_source=ticket.speaker_source, _retry=ticket)

    def chat(self, text, *, speaker_id=None, speaker_source=None, metadata=None, _retry=None):
        if _retry is not None and (_retry is not self._chat_retry or _retry.text != text):
            return
        if is_deactivate_command(text):
            self.deactivate_harley()
            return
        if self._recovery_blocked(): return
        selected_speaker = self.active_speaker_id if speaker_id is None else speaker_id
        selected_source = self.active_speaker_source if speaker_source is None else speaker_source
        if metadata is None and _retry is None:
            candidate = self._turn_metadata or self._transcript_metadata
            if candidate and str(candidate.get('text', '')).strip() == str(text).strip():
                metadata = dict(candidate)
                selected_speaker = metadata.get('_manual_speaker_id', selected_speaker)
                selected_source = metadata.get('_speaker_source', selected_source)
            self._turn_metadata = self._transcript_metadata = None
        if _retry is None and self.route_desktop_input(text, speaker_id=selected_speaker, speaker_source=selected_source):
            return
        if _retry is None and self.queue_user_update_if_busy(text, metadata=metadata, speaker_id=selected_speaker,
                                          speaker_source=selected_source):
            return
        if _retry is None and hasattr(self, "idle") and self.idle.defer(lambda: self.chat(text, speaker_id=selected_speaker, speaker_source=selected_source, metadata=metadata)):
            return
        if self.recording or (self.job and self.job.is_alive()):
            self.window.set_status("Finish or stop the current action first.")
            return
        text = str(text).strip()
        if not text:
            return
        if _retry is None and self.handle_image_dialog_input(text, speaker_id=selected_speaker, speaker_source=selected_source):
            return
        image_paths = (metadata or {}).get('image_paths', [])
        file_paths = (metadata or {}).get('file_paths', [])
        if not isinstance(file_paths, (list, tuple)) or not all(isinstance(p, str) for p in file_paths):
            self.window.set_status('Attach explicit local files using + File.')
            return
        if not isinstance(image_paths,(list,tuple)) or len(image_paths)>2:
            self.window.set_status('Attach at most two explicit local images.')
            return
        from .vision_messages import settings_support_images
        current_settings = self.current()
        if image_paths and not settings_support_images(current_settings):
            self.window.set_status('Select a local vision model or a vision observer in Agent Config, or remove the attachment.')
            return
        self._forget_chat_retry()
        from .wardrobe_intent import outfit_intent
        outfit = False if image_paths or self.current().get('conversation_tools_enabled', True) else outfit_intent(text)
        if outfit is not False:
            self.window._ensure_avatar()
            avatar = self.window.avatar_widget
            if avatar is None:
                self.window.set_status("Enable character animation to switch outfits")
                return
            avatar.switch_outfit(outfit)
            self.window.append_message("You", text)
            reply = "Changing outfits, " + str(self.current().get("user_title", "User")) + "."
            self.window.append_message("Harley", reply)
            if self.current().get("memory_history_enabled", True):
                self._memory_call(self.memory.add_message, self.memory_session_id, "user", text, speaker_id=selected_speaker, speaker_source=selected_source or 'unknown')
                self._memory_call(self.memory.add_message, self.memory_session_id, "assistant", reply)
            self.history.extend([{"role": "user", "content": text, 'speaker_id': selected_speaker, 'speaker_source': selected_source},
                                 {"role": "assistant", "content": reply}])
            self.history = self.history[-conversation_budget(self.current())['max_turns']:]
            self.update_character_state("user_message", text)
            return
        settings = self.current()
        if self.live_active:
            settings = dict(settings, live_speak=True)
        from .self_controls import current_self_controls
        tool_controls = current_self_controls(self) if settings.get('conversation_tools_enabled', True) else {}
        if not settings.get("agent_model"):
            self.window.set_status("Choose an installed local reasoning model in the studio.")
            return
        self.save(settings)
        history = list(self.history)
        if not settings.get('speech_models_enabled', True):
            settings = dict(settings, live_speak=False)
        transcript_text = text+(f'\n[{len(image_paths)} attached image(s); pixels are not retained in chat history.]' if image_paths else '')
        memory_session = (metadata or {}).get('_memory_session_id') or self.memory_session_id
        self.chat_epoch += 1
        epoch = self.chat_epoch
        # Epochs restart at zero when a saved conversation is reopened. They
        # cancel stale workers, but cannot identify durable tasks or workspaces.
        prompt_id = _retry.prompt_id if _retry else uuid.uuid4().hex
        self._chat_user_update_target = 'chat:' + uuid.uuid4().hex
        user_update_target = self._chat_user_update_target
        if not _retry:
            self._active_turn = {'prompt_id': prompt_id, 'epoch': epoch, 'session_id': memory_session or '',
                                 'text': transcript_text[:6000], 'truncated': len(transcript_text)>6000,
                                 'user_message_id': None, 'assistant_message_id': None, 'completed': False}
        else:
            self._active_turn = dict(self._active_turn, epoch=epoch)
            self.window.set_work_status({'state': 'retrying', 'summary': 'Retrying action selection.'})
        original_message_id = self._active_turn.get('user_message_id')
        def task(cancel):
            nonlocal transcript_text
            started = time.perf_counter()
            metrics = {}
            answer = ""
            if cancel.is_set():
                return
            prompt_text = text
            if file_paths:
                from .prompt_files import prepare_prompt_files, prompt_evidence
                self.emit('status', text='Importing attached files into the local workspace…')
                attachments = prepare_prompt_files(file_paths, controller=self, cancel=cancel)
                prompt_text += prompt_evidence(attachments)
                transcript_text += prompt_evidence(attachments)
                if epoch == self.chat_epoch:
                    self._active_turn = dict(self._active_turn, text=transcript_text[:6000],
                                             truncated=len(transcript_text)>6000, attachments=attachments)
            image_message = None
            if image_paths:
                from .vision_messages import local_image_message
                image_message = local_image_message(prompt_text, image_paths)
            if _retry:
                _retry.check_saved_work(self.memory, original_message_id)
            else:
                self.update_character_state("user_message", text, session_id=memory_session)
            turn_segments = self.ingest_speaker_event(metadata, session_id=memory_session,
                            record=bool(settings.get('memory_history_enabled', True))) if metadata else None
            messages = self.compose_chat_messages(settings, prompt_text, history,
                            speaker_id=selected_speaker, session_id=memory_session, speaker_segments=turn_segments, speaker_source=selected_source)
            if image_message is not None:
                messages[-1] = image_message
            messages = bounded_messages(messages, **conversation_budget(settings), allow_images=image_message is not None,
                                        preserve_cache_boundary=settings.get('agent_provider') == 'native_steering')
            if image_message is not None:
                messages, observation_metrics = self._prepare_chat_images(settings, messages, cancel)
                if messages is None or cancel.is_set():
                    return
                metrics.update(observation_metrics)
            self.emit("memory_context", text=self._context_preview(messages))
            user_message_id = original_message_id
            if not _retry and memory_session and settings.get("memory_history_enabled", True) and not turn_segments:
                user_message_id = self._memory_call(self.memory.add_message, memory_session, "user", transcript_text,
                                                    speaker_id=selected_speaker, speaker_source=selected_source or 'unknown')
            if not _retry and epoch == self.chat_epoch:
                self._active_turn = dict(self._active_turn, user_message_id=user_message_id,
                    segment_message_ids=[row.get('message_id') for row in (turn_segments or [])])
                if hasattr(self, 'record_turn_context'): self.record_turn_context('request')
            if memory_session and turn_segments:
                for segment in turn_segments:
                    self._memory_call(self.memory.remember_from_user, memory_session, segment['text'],
                        message_id=segment.get('message_id'), record_message=False, speaker_id=segment.get('speaker_id', ''))
            elif memory_session and not _retry:
                self._memory_call(self.memory.remember_from_user, memory_session, transcript_text,
                                  message_id=user_message_id,
                                  record_message=bool(settings.get("memory_history_enabled", True)), speaker_id=selected_speaker)
            speech_queue = queue.Queue(maxsize=8)
            speech_failed = threading.Event()
            speech_aborted = threading.Event()
            self.active_speech_cancel = speech_aborted
            if self.speech_muted:
                speech_aborted.set()
            speech_cancel = _SpeechCancellation(cancel, speech_aborted)
            response_voice = self.response_voice_settings(settings)
            metrics["voice_backend"] = response_voice["tts_model"]
            voice_errors = []
            def notify(kind, **data):
                self.emit(kind, epoch=epoch, **data)
            def first_play():
                metrics["first_audio_seconds"] = time.perf_counter() - started
                metrics["first_playback_seconds"] = metrics["first_audio_seconds"]
                notify("metrics", metrics=dict(metrics))
                notify("status", text="Speaking · preparing the next phrase")
                notify("avatar_speaking", speaking=True)
            studio_streaming = (response_voice["tts_model"] == "voxcpm2" and
                                response_voice.get("studio_streaming", False))
            playback = QueuedPlayback(self.player, speech_cancel, first_play,
                                      prebuffer_seconds=response_voice.get("studio_prebuffer_seconds", .64)
                                      if studio_streaming else 0) if settings.get("live_speak") else None
            def speaker():
                while not speech_cancel.is_set():
                    try:
                        sentence = speech_queue.get(timeout=0.1)
                    except queue.Empty:
                        continue
                    if sentence is None:
                        return
                    try:
                        producer_cancel = _SpeechCancellation(speech_cancel, playback.failed)
                        seconds = self.speak(sentence, response_voice, producer_cancel, started, metrics,
                                             buffered=True, sink=playback)
                        metrics["generated_audio_seconds"] = metrics.get("generated_audio_seconds", 0.0) + (seconds or 0.0)
                        if playback.failed.is_set():
                            speech_failed.set()
                            return
                    except Exception as exc:
                        speech_failed.set()
                        if not speech_cancel.is_set():
                            voice_errors.append(str(exc))
                            notify("status", text="Voice unavailable · text response continues")
                        # A streaming backend can fail after releasing PCM.
                        # Discard its remaining partial utterance immediately;
                        # the reasoning/text producer can still complete.
                        speech_aborted.set()
                        try:
                            self.player.stop()
                        except Exception:
                            pass
                        return
            speech_thread = None
            if settings.get("live_speak"):
                speech_thread = threading.Thread(target=speaker, daemon=True)
                speech_thread.start()
            def enqueue(sentence):
                while not speech_cancel.is_set() and not speech_failed.is_set():
                    try:
                        speech_queue.put(sentence, timeout=0.1)
                        return
                    except queue.Full:
                        continue
            chunker = (SentenceChunker(min_chars=32, max_chars=80, first_max_chars=64,
                                       later_clause_pauses=True)
                       if response_voice["tts_model"] == "kokoro" else
                       SentenceChunker(min_chars=24, max_chars=160, first_max_chars=160,
                                       later_clause_pauses=False)
                       if response_voice["tts_model"] == "voxcpm2" else SentenceChunker())
            from .avatar_commands import AvatarStreamFilter
            avatar_filter = AvatarStreamFilter(enabled=bool(settings.get("avatar_enabled", True))
                                               and not settings.get('conversation_tools_enabled', True))
            animation_count = 0
            last_text_notify = 0.0
            from .chat_display import preview as chat_preview
            def consume(visible, commands):
                nonlocal answer, animation_count, last_text_notify
                for command in commands:
                    animation_count += 1
                    notify("avatar_command", command=command)
                if visible:
                    if "first_token_seconds" not in metrics:
                        metrics["first_token_seconds"] = time.perf_counter() - started
                    answer += visible
                    now = time.monotonic()
                    if now - last_text_notify >= .1:
                        notify("token", text=chat_preview(answer))
                        last_text_notify = now
                    if speech_thread and not self._uses_omni(settings):
                        for sentence in chunker.feed(visible):
                            enqueue(sentence)
            try:
                client = self.reasoning_client(settings)
                for token in self.stream_conversation(client, settings, messages, cancel, epoch, tool_controls,
                        turn_context={'session_id': memory_session, 'speaker_id': selected_speaker, 'prompt_id': prompt_id}):
                    if cancel.is_set():
                        break
                    consume(*avatar_filter.feed(token))
                if not cancel.is_set():
                    consume(*avatar_filter.finish())
                    if answer:
                        notify("token", text=chat_preview(answer))
                metrics.update(getattr(client, "last_metrics", {}))
                metrics["text_complete_seconds"] = time.perf_counter() - started
                if speech_thread:
                    if self._uses_omni(settings):
                        # One resident worker owns Thinker and Talker. Do not
                        # block its text stream on a full sentence queue while
                        # the speech thread is waiting for that same worker.
                        if answer.strip():
                            enqueue(answer)
                    else:
                        for sentence in chunker.flush():
                            enqueue(sentence)
            except BaseException as exc:
                # A failed text producer must not wait for queued speech to finish.
                # Keep user cancellation separate so run() reports the real error.
                speech_aborted.set()
                self.player.stop()
                if (isinstance(exc, LocalServiceError) and getattr(exc, 'retry_before_dispatch', False)
                        and not metadata and not answer and not cancel.is_set() and epoch == self.chat_epoch):
                    recovery = getattr(exc, 'recovery_focus', None)
                    if recovery and not recovery.current(self.memory, epoch,
                            message_id=self._active_turn.get('user_message_id')):
                        recovery = None
                    notify('chat_retry_available', ticket=ChatRetry(
                        epoch, prompt_id, memory_session or '', selected_speaker, selected_source,
                        exc.retry_task_id, text, recovery=recovery))
                raise
            finally:
                if speech_thread:
                    enqueue(None)
                    if speech_cancel.is_set():
                        self.player.stop()
                    while speech_thread.is_alive():
                        speech_thread.join(timeout=0.1)
                if playback:
                    if speech_cancel.is_set():
                        playback.abort()
                    else:
                        try:
                            playback.finish()
                        except Exception as exc:
                            voice_errors.append(str(exc))
                if self.active_speech_cancel is speech_aborted:
                    self.active_speech_cancel = None
            if not cancel.is_set() and epoch == self.chat_epoch:
                if not answer.strip() and not animation_count:
                    raise RuntimeError("The local model returned no answer. Check its model/template configuration.")
                assistant_message_id = None
                update_messages = []
                for update in self._updates().records(user_update_target):
                    if update['status'] not in {'included', 'completed'}:
                        continue
                    message_id = (self._memory_call(self.memory.add_message, memory_session, 'user', update['text'],
                                  speaker_id=update['speaker_id'], speaker_source=update['speaker_source'])
                                  if memory_session and settings.get('memory_history_enabled', True) else None)
                    update_messages.append({'role': 'user', 'content': update['text'], 'id': message_id,
                                            'speaker_id': update['speaker_id'], 'speaker_source': update['speaker_source']})
                if memory_session and answer.strip() and settings.get("memory_history_enabled", True):
                    assistant_message_id = self._memory_call(self.memory.add_message, memory_session, "assistant", answer)
                self._active_turn = dict(self._active_turn, assistant_message_id=assistant_message_id,
                    completed=True, response=answer[:6000], response_truncated=len(answer)>6000)
                if hasattr(self, 'record_turn_context'): self.record_turn_context('response')
                self.update_character_state("assistant_reply", answer, session_id=memory_session)
                notify("memory_refresh")
                new_messages = ([{'role': 'user', 'content': row['text'], 'speaker_id': row.get('speaker_id', ''),
                                  'speaker_source': row.get('speaker_source', 'diarization'), 'id': row.get('message_id')}
                                 for row in turn_segments] if turn_segments else
                                [{"role": "user", "content": transcript_text, 'speaker_id': selected_speaker,
                                  'speaker_source': selected_source, 'id': user_message_id}])
                if answer.strip():
                    new_messages.extend(update_messages)
                    new_messages.append({"role": "assistant", "content": answer})
                notify("history", history=(history + new_messages)[-conversation_budget(settings)['max_turns']:])
                metrics["response_seconds"] = time.perf_counter() - started
                metrics["audio_device_underflows"] = self.player.underflows
                if playback:
                    metrics.update(audio_queue_starvation_events=playback.queue_starvation_events,
                                   audio_queue_wait_seconds=playback.queue_wait_seconds,
                                   audio_rebuffer_events=playback.rebuffer_events,
                                   audio_rebuffer_seconds=playback.rebuffer_seconds,
                                   audio_submission_gap_events=playback.submission_gap_events,
                                   audio_submission_gap_seconds=playback.submission_gap_seconds,
                                   audio_max_submission_gap_seconds=playback.maximum_submission_gap_seconds)
                atomic_json(DATA / "last_response_metrics.json", metrics)
                notify("metrics", metrics=metrics)
                # Emit warnings after the final token so a System card cannot split
                # the live assistant card and duplicate its accumulated text.
                for error in voice_errors:
                    notify("message", role="System", text="Voice stopped; text response completed. " + error)
                notify("status", text="Ready · text complete; voice unavailable" if voice_errors else "Ready · local response complete")
        if self.run(task, "Thinking · local reasoning model", kind="chat"):
            if not _retry:
                self.window.append_message("You", transcript_text)
        else:
            self.finish_user_update_turn()

    def set_live_session(self, active, *, cancel_active=True):
        if active and not self.current().get('speech_models_enabled', True):
            self.window.set_live_session(False, 'ASR and TTS disabled')
            self.window.set_status('Enable Speech models to use the microphone.')
            return
        if active and self._recovery_blocked(): return
        if active and hasattr(self, "idle") and self.idle.defer(lambda: self.set_live_session(active, cancel_active=cancel_active)):
            return
        if not active:
            self.live_active = False
            self.live_session_id += 1
            self.live_pending = None
            self._pending_live_metadata = None
            self._live_memory_session = None
            self.live_timer.stop()
            capture, self.live_capture = self.live_capture, None
            self.player.on_output = None
            if capture is not None:
                capture.stop()
            if cancel_active and self.job_kind in {"chat", "live_asr"}:
                self.interrupt_speech()
            if hasattr(self.window, "set_live_session"):
                self.window.set_live_session(False, "Microphone closed · models remain ready")
            return
        if self.live_active:
            return
        if self.recording or (self.job and self.job.is_alive()):
            self.window.set_live_session(False, "Finish the current action before starting hands-free")
            return
        try:
            self._prepare_compute_for_task("live_asr", self.current())
        except (OSError, RuntimeError, ValueError) as exc:
            # The GUI has already checked Start hands-free. A failed model/GPU
            # handoff must restore its actual state; no microphone was opened.
            self.window.set_live_session(False, 'Microphone off · compute preparation failed')
            self.window.set_status("Compute handoff failed: " + str(exc))
            return
        from .live import LiveCapture
        self.live_session_id += 1
        session = self.live_session_id
        self.live_revision = 0
        self.live_pending = None
        self.live_active = True
        self._live_speaker_id = self.active_speaker_id
        self._live_speaker_source = self.active_speaker_source
        self._live_memory_session = self.memory_session_id
        utterance = [None, None]
        def speech_started(segment):
            generation = self._speech_input_generation
            utterance[:] = [segment, generation]
            self.emit("live_start", session=session, segment=segment, _speech_generation=generation)
        def speech_finished(segment, audio):
            # The segmenter emits one onset before each completed utterance.
            # Capture its generation at onset, never when delayed ASR finishes.
            generation = utterance[1] if utterance[0] == segment else -1
            self.emit("live_audio", session=session, segment=segment, audio=audio,
                      _speech_generation=generation)
        capture = LiveCapture(
            silence_ms=self.current().get("live_silence_ms", 600),
            on_speech_start=speech_started,
            on_utterance=speech_finished,
            on_status=lambda text: self.emit("live_status", session=session, text=text),
            on_error=lambda text: self.emit("live_error", session=session, text=str(text)))
        self.live_capture = capture
        self.player.on_output = capture.feed_output
        try:
            capture.start()
        except Exception as exc:
            self.set_live_session(False)
            self.window.set_status("Microphone could not open: " + str(exc))
            return
        self.live_timer.start()
        self.window.set_live_session(True, "Listening · pause to send; speak again to interrupt")

    def interrupt_speech(self):
        if self.job_kind in {"chat", "live_asr"}:
            self.cancel.set()
            self.chat_epoch += 1
        if self.active_speech_cancel is not None:
            self.active_speech_cancel.set()
        self.player.stop()

    def set_speech_muted(self, muted):
        self.speech_muted = bool(muted)
        self.settings["speech_muted"] = self.speech_muted
        if muted:
            if self.active_speech_cancel is not None:
                self.active_speech_cancel.set()
            self.player.stop()

    def set_speech_models_enabled(self, enabled):
        """Persist a reversible speech shutdown without evicting reasoning."""
        enabled = bool(enabled)
        self.settings['speech_models_enabled'] = enabled
        for runtime in (self.speech, self.live_speech, self.asr):
            runtime.enabled = enabled
        if not enabled:
            self.set_live_session(False, cancel_active=False)
            self._speech_input_generation += 1
            if self.recording:
                self.record_timer.stop()
                self.recording = False
                self.recorder.stop()
                self.window.set_busy(False)
            if self.active_speech_cancel is not None:
                self.active_speech_cancel.set()
            self.player.stop()
            for runtime in (self.speech, self.live_speech, self.asr):
                runtime.stop()
            self.voice_key = self.live_voice_key = None
            self._studio_gpu_active = False
        save_settings(load_settings() | {'speech_models_enabled': enabled})
        self.window.apply_settings({'speech_models_enabled': enabled})
        self.window.set_status('Speech enabled · loads on next use' if enabled else 'ASR and TTS disabled · speech memory released')

    def _handle_live(self, event):
        if not self.live_active or event.get("session") != self.live_session_id:
            return
        if event.get('_speech_generation', self._speech_input_generation) != self._speech_input_generation:
            return
        kind = event["type"]
        if kind == "live_start":
            if self._desktop_mode:
                self.interrupt_desktop_task()
            if hasattr(self, "idle"):
                self.idle.user_activity()
            self.live_revision = event["segment"]
            self._live_speaker_id = self.active_speaker_id
            self._live_speaker_source = self.active_speaker_source
            self._live_memory_session = self.memory_session_id
            self._pending_live_metadata = None
            self._pending_live_generation = None
            self.live_pending = None
            self.interrupt_speech()
            self.window.set_listening_status("Hearing you · reply interrupted")
        elif kind == "live_audio":
            if event["segment"] == self.live_revision:
                self._pending_live_generation = event.get('_speech_generation', self._speech_input_generation)
                self.live_pending = ("audio", event["segment"], event["audio"])
        elif kind == "live_text":
            if event["segment"] == self.live_revision and event["text"].strip():
                if is_deactivate_command(event['text']):
                    self.deactivate_harley()
                    return
                if desktop_control_command(event['text']) == 'stop':
                    self.stop_desktop_control()
                    return
                self._pending_live_metadata = dict(event)
                self._pending_live_generation = event.get('_speech_generation', self._speech_input_generation)
                self._pending_live_metadata.setdefault('_manual_speaker_id', self._live_speaker_id)
                self._pending_live_metadata.setdefault('_speaker_source', getattr(self, '_live_speaker_source', self.active_speaker_source))
                self._pending_live_metadata.setdefault('_memory_session_id', self._live_memory_session)
                self.live_pending = ("text", event["segment"], event["text"].strip())
        elif kind == "live_status":
            self.window.set_listening_status(event["text"])
        elif kind == "live_error":
            self.set_live_session(False)
            self.window.set_status("Hands-free stopped: " + event["text"])

    def _dispatch_live(self):
        # Wait for cancellation to drain the persistent model protocol before
        # another request starts; never race two requests against the same pipe.
        if (not self.live_active or self.live_pending is None
                or (self.job and self.job.is_alive())):
            return
        kind, revision, value = self.live_pending
        self.live_pending = None
        generation = self._pending_live_generation
        self._pending_live_generation = None
        if generation is None:
            generation = self._speech_input_generation
        if revision != self.live_revision or generation != self._speech_input_generation:
            return
        if kind == "text":
            self._turn_metadata = self._pending_live_metadata
            self._pending_live_metadata = None
            self.chat(value)
            return
        session = self.live_session_id
        settings = self.current()
        speaker = self._live_speaker_id
        speaker_source = getattr(self, '_live_speaker_source', self.active_speaker_source)
        memory_session = self._live_memory_session or self.memory_session_id
        def task(cancel):
            import base64
            import numpy as np
            pcm = base64.b64encode(np.asarray(value, dtype="<f4").tobytes()).decode("ascii")
            begin = time.perf_counter()
            for event in self._transcription_events(settings, {"pcm": pcm, "sample_rate": 16000}, cancel):
                if event["type"] == "transcript" and not cancel.is_set():
                    self.emit("live_text", session=session, segment=revision, text=event["text"],
                              _speech_generation=generation,
                              _manual_speaker_id=speaker, _memory_session_id=memory_session, _speaker_source=speaker_source,
                              **({key:event[key] for key in ('segments','recording_id','diarization','speaker_embeddings') if key in event}),
                              asr_seconds=time.perf_counter() - begin)
        self.window.set_listening_status("Transcribing locally · microphone remains open")
        self.run(task, "Transcribing · local Omni" if self._uses_native_omni_asr(settings) else "Transcribing · cached Whisper", kind="live_asr")

    def record(self):
        if self._recovery_blocked(): return
        if not self.current().get('speech_models_enabled', True):
            self.window.set_status('Enable Speech models to use the microphone.')
            return
        if hasattr(self, "idle") and self.idle.defer(self.record):
            return
        if self.live_active:
            self.window.set_status("Stop hands-free before recording a separate turn.")
            return
        if self.recording or (self.job and self.job.is_alive()):
            return
        try:
            self._prepare_compute_for_task("asr", self.current())
            self._record_speaker_id = self.active_speaker_id
            self._record_speaker_source = self.active_speaker_source
            self._record_memory_session = self.memory_session_id
            self._record_speech_generation = self._speech_input_generation
            self.recorder.start()
            self.recording = True
            if self._desktop_mode:
                self.interrupt_desktop_task()
            self.window.set_busy(True)
            self.window.set_status("Listening · press Stop to transcribe (30 seconds maximum)")
            self.record_timer.start(30000)
        except Exception as exc:
            self.window.set_status("Microphone could not open: " + str(exc))

    def finish_recording(self):
        if self._recovery_blocked(): return
        if not self.recording:
            return
        self.record_timer.stop()
        self.recording = False
        try:
            audio = self.recorder.stop()
        except Exception as exc:
            self.window.set_busy(False)
            self.window.set_status("Microphone recording failed: " + str(exc))
            return
        if not len(audio):
            self.window.set_busy(False)
            self.window.set_status("No microphone audio was captured.")
            return
        settings = self.current()
        speaker = getattr(self, '_record_speaker_id', self.active_speaker_id)
        speaker_source = getattr(self, '_record_speaker_source', self.active_speaker_source)
        memory_session = getattr(self, '_record_memory_session', None) or self.memory_session_id
        generation = getattr(self, '_record_speech_generation', self._speech_input_generation)
        if generation != self._speech_input_generation:
            self.window.set_busy(False)
            self.window.set_status("Stopped browser session · earlier recording discarded")
            return
        epoch = self.chat_epoch
        def task(cancel):
            import soundfile as sf
            DATA.mkdir(parents=True, exist_ok=True)
            path = DATA / "last_microphone_turn.wav"
            sf.write(str(path), audio, 16000)
            for event in self._transcription_events(settings, {"audio_path": str(path)}, cancel):
                if event["type"] == "transcript" and not cancel.is_set():
                    self.emit("transcript", text=event["text"], _manual_speaker_id=speaker,
                              _speech_generation=generation,
                              _memory_session_id=memory_session, _speaker_source=speaker_source,
                              epoch=epoch,
                              **({key:event[key] for key in ('segments','recording_id','diarization','speaker_embeddings') if key in event}))
        self.run(task, "Transcribing · local Omni" if self._uses_native_omni_asr(settings) else "Transcribing · cached Whisper", kind="asr")

    def stop(self):
        self._forget_chat_retry()
        self.reset_conversation_tools()
        if hasattr(self, "idle"):
            self.idle.interrupt(clear_pending=True)
        if self.recording:
            self.finish_recording()
            return
        self.cancel.set()
        if self._activation is not None and self._activation["models_ready"]:
            self._activation = None
            self._activation_notice = "Activation stopped"
            self._update_activation_status()
        if self.job_kind == 'chat' and self._active_turn and not self._active_turn.get('completed'):
            self._active_turn = dict(self._active_turn, cancelled=True)
            if hasattr(self, 'record_turn_context'): self.record_turn_context('cancelled')
        self.player.stop()
        self.window.set_status("Stopping · cancelling the active operation")

    def download(self, model_id):
        return self.download_models([model_id])

    def download_models(self, model_ids, *, approved=False):
        from .portable_acquisition import acquire
        return acquire(self, model_ids, approved=approved)

    def _download_model(self, model_id, cancel, *, approved_bytes=None):
        # Acquisition gets an online environment; inference workers never do.
        command = [sys.executable, "-u", "-m", "pandora.cli", "download", model_id]
        if approved_bytes is not None:
            command.extend(['--approve-bytes', str(approved_bytes)])
        proc = subprocess.Popen(command,
            cwd=ROOT, env=profile_environment(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
            errors="replace", creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        completed = threading.Event()
        def watch():
            while not completed.wait(0.1):
                if cancel.is_set():
                    proc.terminate()
                    return
        threading.Thread(target=watch, daemon=True).start()
        lines = []
        try:
            for line in proc.stdout:
                lines.append(line)
                if line.strip():
                    self.emit("status", text=line.strip()[-250:])
            code = proc.wait()
            if code and not cancel.is_set():
                raise RuntimeError("Model acquisition failed: " + "".join(lines)[-1400:])
        finally:
            completed.set()
            proc.stdout.close()

    def register(self, model_id):
        path = QFileDialog.getExistingDirectory(self.window, "Register an existing model folder")
        if path:
            try:
                self.cache.register(model_id, Path(path))
                self.refresh()
            except Exception as exc:
                QMessageBox.warning(self.window, "Local model", str(exc))

    def search_samples(self):
        webbrowser.open(youtube_search_url(self.window.settings()["portrayal"]))

    def import_sample(self):
        path, _ = QFileDialog.getOpenFileName(self.window, "Import a clean voice excerpt", "", "Audio (*.wav *.flac *.ogg)")
        if not path:
            return
        url, accepted = QInputDialog.getText(self.window, "Sample source", "YouTube source URL (leave blank for an existing local recording):")
        if not accepted:
            return
        try:
            self.library.add(Path(path), self.window.settings()["portrayal"], url)
            self.refresh()
        except Exception as exc:
            QMessageBox.warning(self.window, "Sample import", str(exc))

    def import_youtube(self):
        if self.job and self.job.is_alive():
            return
        url, accepted = QInputDialog.getText(self.window, "YouTube excerpt", "Individual video URL:")
        if not accepted or not url:
            return
        start, accepted = QInputDialog.getDouble(self.window, "Excerpt start", "Start time in seconds:", 0, 0, 86400, 2)
        if not accepted:
            return
        seconds, accepted = QInputDialog.getDouble(self.window, "Excerpt duration", "Seconds (20 × 10 seconds fills the 200-second budget):", 10, 8, 200, 2)
        if not accepted:
            return
        portrayal = self.window.settings()["portrayal"]
        def task(cancel):
            self.library.import_youtube_excerpt(url, start, seconds, portrayal, cancel)
            self.emit("refresh")
            self.emit("status", text="Excerpt imported · ready to listen, select or use as a voice reference")
        self.run(task, "Acquiring the selected YouTube excerpt")

    def _sample(self, identifier):
        return next(row for row in self.library.rows() if row["id"] == identifier or row["path"] == identifier)

    def play_sample(self, identifier):
        row = self._sample(identifier)
        def task(cancel):
            import soundfile as sf
            audio, rate = sf.read(row["path"], dtype="float32", always_2d=True)
            self.player.write(audio.mean(axis=1), rate)
            if not cancel.is_set():
                self.emit("listened", id=row["id"])
        self.run(task, "Playing sample · " + row["portrayal"])

    def review_sample(self, identifier):
        # Compatibility for older signal bindings: selection is sufficient.
        # Do not invent listening/transcript approval records.
        self.use_sample(identifier)

    def use_sample(self, identifier):
        if self.recording or (self.job and self.job.is_alive()):
            self.window.set_status("Finish or stop the current audio action before changing the reference.")
            return
        try:
            row = self.library.reference(identifier)
            self.window.apply_settings({"reference_path": row["path"], "reference_text": row["transcript"]})
            self.save()
            self.window.focus_voice_preview(row.get("name") or Path(row["path"]).stem, row["portrayal"])
            self.window.set_status("Reference ready · click Preview voice to audition · no training needed")
        except Exception as exc:
            QMessageBox.warning(self.window, "Voice reference", str(exc))

    def remove_sample(self, identifier):
        row = self._sample(identifier)
        self.library.remove(row["id"])
        self.listened.discard(row["id"])
        self.refresh()

    def _transcribe_selected_sample(self, identifier, settings, cancel):
        """Cache local ASR words bound to the selected audio, without approval flags."""
        import io
        import math
        import numpy as np
        import soundfile as sf
        from scipy.signal import resample_poly
        row = self.library.reference(identifier)
        content = Path(row["path"]).read_bytes()
        digest = hashlib.sha256(content).hexdigest()
        if digest != row["sha256"]:
            raise ValueError("Sample bytes changed. Re-import the changed clip.")
        audio, rate = sf.read(io.BytesIO(content), dtype="float32", always_2d=True)
        mono = audio.mean(axis=1)
        if not len(mono) or not np.isfinite(mono).all():
            raise ValueError("Sample must contain finite audio.")
        if rate != 16000:
            divisor = math.gcd(int(rate), 16000)
            mono = resample_poly(mono, 16000 // divisor, int(rate) // divisor).astype("float32")
        if cancel.is_set():
            return None
        target = DATA / "transcript_drafts" / (digest + ".wav")
        target.parent.mkdir(parents=True, exist_ok=True)
        sf.write(target, mono, 16000)
        transcript = None
        for event in self._transcription_events(settings, {"audio_path": str(target)}, cancel):
            if event["type"] == "transcript":
                transcript = event["text"]
        if cancel.is_set():
            return None
        if not transcript or not transcript.strip():
            raise ValueError("Local ASR returned no words. Add the spoken words with Edit transcript, then try training again.")
        self.library.store_transcript_draft(row["id"], transcript, digest)
        return transcript.strip()

    def draft_sample_transcript(self, identifier):
        settings = self.current()
        def task(cancel):
            if self._transcribe_selected_sample(identifier, settings, cancel) is not None:
                self.emit("refresh")
                self.emit("status", text="Local transcript saved · ready to use for training; editing is optional")
        self.run(task, "Transcribing sample · local Omni" if self._uses_native_omni_asr(settings) else "Transcribing sample · local cached Whisper", kind="asr")

    def review_training_transcript(self, identifier):
        if self.recording or (self.job and self.job.is_alive()):
            self.window.set_status("Finish or stop the current action first.")
            return
        try:
            row = self.library.training_reference(identifier)
        except (ValueError, OSError, StopIteration) as exc:
            QMessageBox.information(self.window, "Selected audio", str(exc))
            return
        text, accepted = QInputDialog.getMultiLineText(
            self.window, "Edit training transcript",
            "Optional: enter the words spoken throughout this clip. Your text takes priority over local ASR.",
            row.get("training_text", ""))
        if accepted:
            try:
                self.library.store_transcript(identifier, text)
                self.refresh()
                self.window.set_status("Transcript saved for this audio file")
            except (ValueError, OSError) as exc:
                QMessageBox.warning(self.window, "Transcript needs attention", str(exc))

    def train_voice(self, identifiers, config):
        from .compute_policy import devices_share_gpu
        if config.get("device", "cpu") == "cuda" and (self.active_image_compute_mode == "gpu_image_priority"
                or (self.image_job and self.image_job.is_alive() and self.active_image_compute_mode in {"gpu_shared", "auto"}
                    and getattr(self.image_runtime, 'compute_mode', 'cpu') != 'cpu')) and devices_share_gpu(self.current(), 'image', 'studio'):
            self.window.set_status("Choose Voice priority before starting CUDA voice training.")
            return
        if self.external_training_path is not None:
            self.window.set_status("The selected local training job is already running; its progress is shown below.")
            return
        settings = self.current()
        if settings.get("tts_model") != "voxcpm2":
            QMessageBox.information(self.window, "Choose VoxCPM2", "Local voice training currently supports VoxCPM2. Select it in Studio first.")
            return
        def task(cancel):
            from .training import TrainingPlanner
            self.emit("training_progress", progress={"active": True, "status": "preflight",
                      "message": "Checking selected clips and the local training runtime"})
            try:
                planner = TrainingPlanner(self.library, self.cache)
                selected_hashes = settings.get("training_selection", {})
                for index, identifier in enumerate(identifiers):
                    if cancel.is_set():
                        return
                    row = self.library.training_reference(identifier)
                    if identifier in selected_hashes and selected_hashes[identifier] != row["sha256"]:
                        raise ValueError("A selected sample changed. Select its current imported copy before training.")
                    if not row["training_text"]:
                        self.emit("training_progress", progress={"active": True, "status": "transcribing",
                                  "message": f"Transcribing selected clip {index + 1}/{len(identifiers)} with cached local Whisper"})
                        self._transcribe_selected_sample(identifier, settings, cancel)
                if cancel.is_set():
                    return
                self.emit("refresh")
                plan = planner.plan(identifiers, classic_percent=config.get("classic_percent", 20),
                                    profile_name=config.get("profile_name", "Harley custom voice"),
                                    steps=config.get("steps", 200), device=config.get("device", "cpu"),
                                    tts_python=settings.get("tts_python") or sys.executable,
                                    speech_gpu_device=self._execution_voice_settings(settings).get('speech_gpu_device', 'auto'))
                if not plan.get("ready"):
                    raise ValueError("Training is not ready:\n" + "\n".join(plan.get("errors", [])))
                if plan["device"] == "cuda":
                    self.speech.stop()
                    self.voice_key = None
                self.emit("training_progress", progress={"active": True, "status": "preflight",
                          "message": plan.get("mix_note", "Checking local training runtime")})
                report = self.training.probe(plan["model_path"], plan["device"], plan["tts_python"], cancel,
                                             speech_gpu_device=plan.get('speech_gpu_device', 'auto'))
                if cancel.is_set():
                    return
                if not report.get("ok"):
                    raise RuntimeError(report.get("message") or "; ".join(report.get("errors", [])) or "Training hardware/runtime preflight did not pass.")
                prepared = planner.prepare(plan)
                if cancel.is_set():
                    return
                job_file = Path(prepared["job_config_path"])
                completed_artifact = None
                for progress in self.training.run(job_file, plan["tts_python"], cancel):
                    if cancel.is_set():
                        break
                    if progress["type"] == "completed":
                        validate_adapter(progress["artifact_path"], plan["model_path"])
                        completed_artifact = progress["artifact_path"]
                    else:
                        view = dict(progress)
                        view["active"] = progress["type"] != "error"
                        if "loss_diff" in progress:
                            view["loss"] = float(progress["loss_diff"]) + float(progress.get("loss_stop", 0))
                        self.emit("training_progress", progress=view)
                if completed_artifact and not cancel.is_set():
                    self.emit("training_complete", artifact_path=completed_artifact)
            except Exception as exc:
                self.emit("training_progress", progress={"status": "failed", "active": False, "message": str(exc)})
                raise
            finally:
                if cancel.is_set():
                    self.emit("training_progress", progress={"status": "cancelled", "active": False,
                              "message": "Training stopped; incomplete jobs are not selectable voices"})
        self.run(task, "Preparing local voice training", kind="training")

    def watch_external_training(self):
        self._poll_external_training()
        self.training_timer.start()

    def _poll_external_training(self):
        """Display supervised local jobs without blocking the conversation UI."""
        if self.job_kind == "training" and self.job and self.job.is_alive():
            return
        base = (DATA / "training").resolve()
        path = self.external_training_path
        try:
            if path is None:
                for owner_file in base.glob("*/owner.json"):
                    if not owner_file.parent.resolve().is_relative_to(base):
                        continue
                    owner = json.loads(owner_file.read_text(encoding="utf-8"))
                    if owner.get("active") and 0 <= time.time() - float(owner.get("heartbeat_unix", 0)) < 30:
                        path = owner_file.parent
                        self.external_training_path = path
                        break
            if path is None:
                return
            owner = json.loads((path / "owner.json").read_text(encoding="utf-8"))
            status = json.loads((path / "status.json").read_text(encoding="utf-8"))
            terminal = status.get("status") in {"completed", "cancelled", "failed"}
            fresh = owner.get("active") and 0 <= time.time() - float(owner.get("heartbeat_unix", 0)) < 30
            view = dict(status, active=bool(fresh and not terminal))
            if "loss_diff" in view:
                view["loss"] = float(view["loss_diff"]) + float(view.get("loss_stop", 0))
            if not fresh and not terminal:
                view.update(status="unavailable", message="Training supervisor is unavailable; inspect this job before starting another.")
            self.window.set_training_progress(view)
            if terminal:
                self.external_training_path = None
                self.refresh()
        except (OSError, ValueError, TypeError):
            # Atomic status updates can briefly race a reader on Windows.
            return

    def cancel_training(self):
        if self.external_training_path is not None:
            (self.external_training_path / "cancel.request").write_text("Stop requested from Pandora\n", encoding="utf-8")
            self.window.set_training_progress({"active": True, "status": "cancelling", "message": "Stopping the local training job"})
        elif self.job_kind == "training" and self.job and self.job.is_alive():
            self.cancel.set()
            self.window.set_status("Stopping local training")

    def use_trained_voice(self, artifact_path):
        if self.recording or (self.job and self.job.is_alive()):
            self.window.set_status("Finish or stop the current action first.")
            return
        try:
            if artifact_path:
                value = validate_adapter(artifact_path, self.cache.resolve("voxcpm2"))
                updates = {"tts_model": "voxcpm2", "voxcpm_adapter_path": value["artifact_path"],
                           "voxcpm_adapter_sha256": value["artifact_sha256"],
                           "reference_path": "", "reference_text": ""}
                title = str(value.get("profile_name", "Trained voice"))
            else:
                updates = {"voxcpm_adapter_path": "", "voxcpm_adapter_sha256": ""}
                title = "Base voice model"
            self.speech.stop()
            self.voice_key = None
            self.settings.update(updates)
            self.window.apply_settings(updates)
            self.save(updates)
            if hasattr(self.window, "set_active_trained_voice"):
                self.window.set_active_trained_voice(artifact_path)
            if artifact_path:
                self.window.selected_reference_label.setText(title + "\nTrained adapter selected. Click Preview voice to audition it.")
            self.window._navigate(0)
            self.window.set_status(title + " selected · click Preview voice to audition")
        except (ValueError, OSError, KeyError) as exc:
            QMessageBox.warning(self.window, "Trained voice unavailable", str(exc))

    def test_trained_voice_in_chat(self, artifact_path):
        if not artifact_path or self.recording or (self.job and self.job.is_alive()):
            return
        self.use_trained_voice(artifact_path)
        if str(self.current().get("voxcpm_adapter_path")) != str(artifact_path):
            return
        updates = {"live_tts_model": "studio", "live_speak": True, "speech_muted": False}
        self.window.apply_settings(updates)
        self.speech_muted = False
        self.save(updates)
        self.window.set_status("Trained Harley voice selected for chat · slower synthesis; switch Live voice to Kokoro for fast replies")

    def clear_chat(self):
        """Clear presentation only; preserve session, context, workers and queues."""
        self._cleared_chat_display_epoch = self.chat_epoch
        self.window.clear_chat()
        self.window.set_status("Chat display cleared · memory and work continue")

    def start_new_chat_session(self):
        """Explicit Memory/New session action, separate from display clearing."""
        if self._recovery_blocked(): return
        self._forget_chat_retry()
        self.interrupt_desktop_task()
        self._desktop_pending = self._desktop_recorded = None
        self.desktop_timer.stop()
        self.reset_image_dialog()
        self._active_turn = {}
        self.chat_epoch += 1
        self.image_request_id += 1
        self.image_cancel.set()
        if self.job and self.job.is_alive():
            self.cancel.set()
            self.player.stop()
        self.history = []
        self._turn_metadata = self._transcript_metadata = self._pending_live_metadata = None
        self.window.clear_chat()
        self.memory_session_id = self._memory_call(self.memory.start_session, "Conversation")
        self.refresh_memory()
        self.window.set_status("Conversation context cleared · next reply starts fresh")

    def legacy(self):
        subprocess.Popen([sys.executable, str(ROOT / "reference/persona_steering_lab/main.py")], cwd=ROOT,
                         env=profile_environment(),
                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))

    def _get_recovery_service(self):
        if self._recovery_service is None:
            from .recovery import RecoveryService
            self._recovery_service = RecoveryService(data_root=DATA)
        return self._recovery_service

    def _recovery_blocked(self):
        if self._closed or self._deactivation is not None:
            return True
        if self._memory_startup_pending:
            self.window.set_status('Loading (may take a few minutes)...')
            return True
        if getattr(self, '_group_mode', 'awake') in {'sleep', 'paused', 'stopped'}:
            self.window.set_status('Group activity is paused. Wake does not approve pending work.')
            return True
        if self._recovery is None: return False
        self.window.set_status('Recovery is waiting for all work to stop; new actions are paused.')
        return True

    def _dispatch_image_queue(self):
        # A queued image timer must not bypass the operator's group admission
        # gate. Wake alone does not restart queued inference.
        if getattr(self, '_group_mode', 'awake') in {'sleep', 'paused', 'stopped'}:
            self.image_queue_timer.stop()
            return
        return ImageQueueMixin._dispatch_image_queue(self)

    def recover(self, mode, *, source='user', timeout=45.0):
        """User-only recovery boundary; no model action or supplied file path."""
        if source != 'user' or mode not in {'behavior', 'memory'}:
            raise ValueError('Recovery requires an explicit user action and a fixed recovery mode.')
        if self._closed or self._deactivation is not None or self._recovery is not None: return False
        if mode == 'behavior':
            title = 'Restore behavior and keep memories?'
            detail = ('Save a recovery snapshot, restore the saved behavior baseline, clear self adjustments, '
                      'reset state and agenda, and disable learned skills. Conversations, notes, knowledge and '
                      'speakers remain. Automatic idle activity stays paused. Models and voice references remain unchanged.')
        else:
            title = 'Archive and reset memories?'
            detail = ('Save a recovery snapshot and start a new memory graph. Current conversations, notes, '
                      'learned knowledge, skills and speaker identities will leave active memory and remain in '
                      'the archive. Original/current initialization records and startup prompts remain in Kuzu. '
                      'Settings, models, voice references and generated images remain. '
                      'Automatic idle activity stays paused.')
        answer = QMessageBox.question(self.window, title, detail,
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel, QMessageBox.StandardButton.Cancel)
        if answer != QMessageBox.StandardButton.Yes: return False
        return self._begin_recovery(mode, timeout=timeout)

    def _begin_recovery(self, mode, *, timeout=45.0, image_id=None, cleanup_request=None):
        if mode not in {'behavior', 'memory', 'purge_images', 'purge_image', 'purge_conversations', 'purge_projects'}:
            raise ValueError('Unknown recovery operation.')
        if mode == 'purge_projects':
            from .project_cleanup import validate_cleanup_options
            if (not isinstance(cleanup_request, dict) or set(cleanup_request) != {'options', 'confirmation'}
                    or cleanup_request['confirmation'] != 'CONFIRM WIPE'):
                raise ValueError('Type CONFIRM WIPE in the project cleanup dialog.')
            cleanup_request = {'options': validate_cleanup_options(cleanup_request['options']),
                               'confirmation': 'CONFIRM WIPE'}
        elif cleanup_request is not None:
            raise ValueError('Project cleanup options require the project cleanup operation.')
        if mode == 'purge_image':
            from .owned_trash import validate_remove_artifact
            validate_remove_artifact({'id': image_id})
        if self._closed or self._deactivation is not None or self._recovery is not None: return False
        self.stop_desktop_control('Browser control stopped for recovery')
        # Dialog callbacks retain MemoryStore objects; close them before replacing
        # a graph, and reject a dialog that cannot settle its own pending write.
        for dialog in self.window.findChildren(QDialog):
            if getattr(dialog, 'memory', None) is self.memory and not dialog.close():
                self.window.set_status('Close the memory editor before recovery. Its pending write must finish first.')
                return False
        if self.cancel_image_queue() is False:
            # Do not delete/reset data while persisted jobs could replay it on
            # next launch. Leave normal work state intact and expose the save error.
            self.image_cancel.set()
            return False
        if getattr(self, 'visual_monitor', None) is not None:
            self.visual_monitor.reset()
        self._event_generation += 1
        self._forget_chat_retry()
        self.chat_epoch += 1; self.image_request_id += 1
        self._activation = None
        self._activation_notice = ""
        state = {'mode': mode, 'phase': 'draining', 'deadline': time.monotonic() + timeout,
                 'image_id': image_id,
                 'cleanup_request': cleanup_request,
                 'generation': self._event_generation, 'settings': self.current(),
                 'window_enabled': self.window.isEnabled(), 'reservation': None,
                 'memory_path': self.memory.path, 'state_path': self.character_state.path,
                 'owned_data_root': self.memory._owned_data_root, 'stop_error': None}
        self._recovery = state
        self.stop_code_assist()
        self.window.setEnabled(False)
        self.idle.timer.stop()
        self.idle.interrupt('Recovery requested by user.', clear_pending=True)
        self.idle.closed = True
        if QApplication.instance(): QApplication.instance().removeEventFilter(self.idle)
        self.cancel.set(); self.image_cancel.set()
        if self.active_speech_cancel is not None: self.active_speech_cancel.set()
        self.player.stop()
        self.record_timer.stop()
        discard_recording, self.recording = self.recording, False
        capture, self.live_capture = self.live_capture, None
        state['capture'] = capture
        self.set_live_session(False, cancel_active=False)
        self._turn_metadata = self._transcript_metadata = self._pending_live_metadata = None
        if self.external_training_path is not None: self.cancel_training()
        def stop_devices():
            try:
                if discard_recording: self.recorder.stop()  # Discard, never finish_recording/ASR.
                if capture is not None: capture.stop()
                if getattr(self, 'code_assist_service', None) is not None: self.code_assist_service.close()
            except Exception as exc:
                state['stop_error'] = str(exc)
        state['stop_thread'] = threading.Thread(target=stop_devices, name='Pandora recovery device stop', daemon=True)
        state['stop_thread'].start()
        snapshot = self.idle.storage.snapshot()
        if not snapshot['known'] or snapshot['stale']: self.idle.storage.request_scan()
        self.window.set_status('Stopping work before deletion…' if mode.startswith('purge_')
                               else 'Recovery: stopping work before saving a snapshot…')
        self.recovery_timer.start()
        self._poll_recovery()
        return True

    def _recovery_workers(self):
        state = self._recovery
        if state is None: return []
        capture = state.get('capture')
        candidates = [self.job, self.image_job, self.desktop_job, self.desktop_cleanup,
                      self.idle.worker, getattr(self.idle, '_pause_worker', None), state.get('stop_thread'),
                      getattr(getattr(self, 'visual_trials', None), 'cleanup_thread', None),
                      getattr(getattr(self, 'code_assist_service', None), 'worker', None),
                      getattr(capture, '_thread', None), getattr(capture, '_closing', None)]
        return [worker for worker in candidates if worker is not None and worker.is_alive()]

    def _poll_recovery(self):
        state = self._recovery
        if state is None or self._closed: return
        if state['phase'] not in {'draining', 'aborted'}: return
        # An image-plan thread may publish its render thread just after the first
        # cancel; keep cancelling the actual current tokens until all work drains.
        self.cancel.set(); self.image_cancel.set()
        busy = bool(self._recovery_workers() or self.external_training_path is not None or self._image_mode_switching)
        if state['phase'] == 'aborted':
            if not busy: self._end_recovery(state['error'])
            return
        if time.monotonic() >= state['deadline']:
            state.update(phase='aborted', error='Recovery cancelled: work did not stop in time. No snapshot or reset was performed; idle stays paused.')
            self._pause_recovery_settings()
            self.window.set_status(state['error'] + (' You can close Pandora and restart if the worker remains stuck.' if busy else ''))
            if not busy: self._end_recovery(state['error'])
            return
        if busy: return
        if state['stop_error']:
            self._end_recovery('Recovery cancelled: device shutdown failed. ' + state['stop_error'])
            return
        if state['mode'].startswith('purge_'):
            self._start_data_cleanup()
            return
        try:
            # Reserve while the graph is still open: insufficient capacity must
            # not leave the app with a closed database.
            self.idle._settle_storage()
            snapshot = self.idle.storage.snapshot()
            if not snapshot['known'] or snapshot['stale']: return
            service = self._get_recovery_service()
            if (service.graph_path.resolve() != state['memory_path'].resolve() or
                    (service.data / 'memory/character_state.json').resolve() != state['state_path'].resolve()):
                raise ValueError('The recovery store does not match the active memory and state paths.')
            state['maximum'] = service.estimate_bytes()
            state['reservation'] = self.idle.storage.reserve(state['maximum'])
            self.idle.close()  # Workers are now drained; no late checkpoint writes.
            self.close_configuration_capture()
            if state['mode'] == 'memory':
                from .expert_library import preserve_skill_evidence
                preserve_skill_evidence(self.memory)
            self.memory.close()
            state['phase'] = 'restoring'
            self.window.set_status('Recovery: saving and verifying the local snapshot…')
        except (ValueError, RuntimeError, OSError) as exc:
            self._end_recovery('Recovery cancelled before reset: ' + str(exc))
            return
        def restore():
            try:
                operation = service.restore_behavior if state['mode'] == 'behavior' else service.reset_memories
                result = operation(state['settings'], source='user', idle_paused=True, workers_stopped=True)
                error = None
            except Exception as exc:
                result = None; error = str(exc)
                state['failure_added_bytes'] = getattr(exc, 'added_bytes', state['maximum'])
                state['failure_backup_path'] = getattr(exc, 'backup_path', None)
            self.events.event.emit({'type': 'recovery_result', 'generation': state['generation'],
                                    'result': result, 'error': error})
        state['worker'] = threading.Thread(target=restore, name='Pandora user recovery', daemon=False)
        state['worker'].start()

    def _reopen_after_recovery(self, settings):
        from .memory import MemoryStore
        from .character_state import CharacterState
        state = self._recovery
        self.memory = MemoryStore(state['memory_path'], owned_data_root=state['owned_data_root'], storage=self.storage)
        self.character_state = CharacterState(state['state_path'])
        self.memory.stats()  # Fail before updating UI if the graph cannot reopen.
        self.settings = dict(settings)
        self.window.apply_settings(settings)
        self.history = []; self.memory_session_id = None; self._memory_error = ''
        self.active_speaker_id = ''; self.active_speaker_source = ''
        self.primary_speaker_id = ''
        if not self.initialize_memory(): raise RuntimeError('Recovered memory could not be initialized.')

    def _recovery_result(self, event):
        state = self._recovery
        if state is None or state['phase'] != 'restoring' or event.get('generation') != state['generation']: return
        result = event.get('result')
        error = event.get('error')
        state['added_bytes'] = result.get('added_bytes', 0) if result else state.get('failure_added_bytes', state.get('maximum', 0))
        state['inventory_needed'] = not bool(result)
        before_reopen = self.idle._memory_size()
        try:
            self._reopen_after_recovery(result['settings'] if result else state['settings'])
        except Exception as exc:
            self.memory.close()
            if result:
                try:
                    rollback = self._get_recovery_service().rollback(result['backup_id'], source='user', idle_paused=True, workers_stopped=True)
                    state['added_bytes'] = rollback.get('added_bytes', state['maximum'])
                    state['inventory_needed'] = True
                    self._reopen_after_recovery(state['settings'])
                    error = 'Recovery rolled back because reopening failed: ' + str(exc)
                except Exception as rollback_error:
                    error = 'Recovery could not reopen memory. Snapshot: ' + str(result['backup_path']) + '. ' + str(rollback_error)
            else:
                error = 'Recovery could not reopen memory: ' + str(exc)
        state['added_bytes'] += max(0, self.idle._memory_size() - before_reopen)
        if result:
            message = error or ('Behavior restored; memories retained.' if state['mode'] == 'behavior' else 'Memory reset; initialization and startup prompts retained.')
            message += ' Idle is paused. Snapshot: ' + str(result['backup_path'])
        else:
            message = 'Recovery failed; idle is paused. ' + str(error)
            if state.get('failure_backup_path'): message += ' Snapshot: ' + str(state['failure_backup_path'])
        self._end_recovery(message, rebuild_idle=True)

    def _pause_recovery_settings(self):
        self.settings['reflection_enabled'] = False
        self.window.apply_settings({'reflection_enabled': False})
        try:
            save_settings(load_settings() | {'reflection_enabled': False})
        except (ValueError, RuntimeError, OSError) as exc:
            if self._recovery is not None: self._recovery['pause_error'] = str(exc)

    def _end_recovery(self, message, *, rebuild_idle=False):
        state = self._recovery
        if state is None: return
        self.recovery_timer.stop()
        storage = self.idle.storage
        token = state.get('reservation')
        if token is not None:
            try: storage.commit(token, state.get('added_bytes', 0))
            except (ValueError, RuntimeError, OSError) as exc:
                message += ' Storage accounting needs a new inventory: ' + str(exc)
                state['inventory_needed'] = True
        self._pause_recovery_settings()
        # A Close request during a reset waits for the memory handoff. Do not
        # admit new work in the event turn before the shutdown timer runs.
        closing = self._deactivation is not None
        start_timer = self._start_idle and not closing
        if rebuild_idle:
            from .idle_runtime import IdleCoordinator
            previous_idle = self.idle
            self.idle = IdleCoordinator(self, start_timer=start_timer, storage=storage)
            previous_idle.deleteLater()
        else:
            self.idle.closed = False
            self.idle.update_policy()
            if start_timer:
                QApplication.instance().installEventFilter(self.idle)
                self.idle.timer.start(); storage.start()
        if state.get('inventory_needed'): storage.request_scan()
        if state.get('pause_error'): message += ' Could not persist idle pause: ' + state['pause_error']
        self._avatar_speaking = False
        self.window.set_avatar_speaking(False)
        self.window.set_busy(False)
        if hasattr(self.window, 'set_image_busy'): self.window.set_image_busy(False)
        self.window.setEnabled(state['window_enabled'] and not closing)
        self._event_generation += 1
        self._recovery = None
        if getattr(self, 'configuration_capture', None) is None:
            self.initialize_configuration_capture()
        self.close_code_assist()
        if getattr(self, 'code_assist_timer', None) is not None: self.code_assist_timer.deleteLater()
        self.initialize_code_assist()
        self.window.set_status(message)

    def close(self):
        if self._closed:
            return
        self._closed = True
        if getattr(self, 'visual_monitor', None) is not None:
            self.visual_monitor.reset()
        if getattr(self, 'tray', None) is not None:
            self.tray.shutdown()
        try:
            self._close_resources()
        except Exception:
            # A failed stop/save/drain is not a completed shutdown. In particular,
            # do not prevent a retry while the capture writer still needs Kuzu.
            self._closed = False
            raise

    def _close_resources(self):
        from .agent_browser import get_browser_service
        get_browser_service().close()
        private_view = getattr(self, '_private_file_view', None)
        if private_view is not None:
            # Normal deactivation already drained off-thread; this also protects
            # direct shutdown paths before model or observer resources close.
            private_view.begin_shutdown().wait()
        for name in ('_agent_browser_view', '_private_file_view'):
            view = getattr(self, name, None)
            if view is not None:
                view.close()
        self.close_visual_trials()
        self.suspend_image_queue()
        if getattr(self.window, 'vm_files_dialog', None) is not None:
            self.window.vm_files_dialog.stop_preview()
        if getattr(self, 'job_kind', None) == 'peer_work' and self.job is not None and self.job.is_alive():
            self.cancel.set()
            self.job.join()  # Close VM admission before Qt and the graph leave.
        self.close_code_assist()  # Must finish all proposal writes before closing Kuzu.
        self.close_desktop_session()
        self.reset_image_dialog()
        recovering = self._recovery is not None
        self.recovery_timer.stop()
        self.activation_timer.stop()
        self.deactivation_timer.stop()
        if hasattr(self, "idle") and not self.idle.closed:
            self.idle.close(keep_storage=True)
        self.set_live_session(False)
        self.training_timer.stop()
        self.cancel.set()
        self.image_cancel.set()
        self.record_timer.stop()
        if self.recording:
            self.recorder.stop()
        self.player.stop()
        self.speech.stop()
        self.live_speech.stop()
        self.asr.stop()
        self.training.stop()
        if self.resident_reasoning:
            identity, client = self.resident_reasoning
            try:
                client.timeout = min(client.timeout, 3)
                if identity[0] == 'llama_cached':
                    client.server.close()
                else:
                    client.unload(identity[2])
            except Exception:
                pass
            self.resident_reasoning = None
        if self.native_agent is not None:
            self.native_agent.close()
        if self.gemma_agent is not None:
            self.gemma_agent.close()
        if getattr(self, '_chat_image_observer', None) is not None:
            self._chat_image_observer.close()
        if getattr(self, '_conversation_fcm', None) is not None:
            self._conversation_fcm.close()
        if getattr(self, 'omni_agent', None) is not None:
            self.omni_agent.close()
        self.cached_llama.close()
        self.ollama_service.close()
        if self.image_runtime is not None:
            self.image_runtime.close()
        if getattr(self, 'mesh_runtime', None) is not None:
            self.mesh_runtime.close()
        if not recovering and not (self._deactivation or {}).get('settings_saved'):
            self.save(_during_shutdown=True)
        if hasattr(self.window, 'close_generated_image_viewer'):
            self.window.close_generated_image_viewer()
        self.window.shutdown_avatar()
        self.close_configuration_capture()
        pause_worker = getattr(getattr(self, 'idle', None), '_pause_worker', None)
        if pause_worker is not None and pause_worker.is_alive():
            pause_worker.join()  # Persist the asynchronous pause before closing memory.
        self.memory.close()
        self.storage.stop()
        self.memory_status_timer.stop()


def main():
    from .agent_profiles import ProfileLease
    after_exit = []
    try:
        lease = ProfileLease(DATA)
    except (OSError, RuntimeError, ValueError) as exc:
        app = QApplication.instance() or QApplication(sys.argv)
        from .ui_theme import apply_theme
        apply_theme(app)
        QMessageBox.warning(None, 'Agent profile unavailable', str(exc))
        return 1
    try:
        result = _run_application(after_exit)
    finally:
        lease.close()
    if after_exit:
        subprocess.Popen(after_exit, cwd=ROOT, env=profile_environment(),
                         creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    return result


def _run_application(after_exit):
    from .avatar_view import configure_avatar_renderer
    configure_avatar_renderer()
    arguments = list(sys.argv)
    first_run = not (DATA / 'settings.json').exists() or load_settings().get('installation_setup', {}).get('reviewed') is False
    app = QApplication(sys.argv)
    from .ui_theme import apply_theme
    apply_theme(app)
    window = MainWindow()
    controller = Controller(window)
    # This operator-only pairing comes from the launcher, never imported agent state.
    if os.environ.get('PANDORA_TEAM_SSH_CONFIG'):
        from .team_panel import install_team_panel
        install_team_panel(controller)
    from .harley_tray import install_controller_tray
    install_controller_tray(controller)
    app.aboutToQuit.connect(controller.close)
    if '--screenshot' not in arguments:
        def start_project_websites():
            # This process reads saved records only; it never uses the model queue
            # or opens live graph memory. Its lifetime follows this app process.
            def prepare():
                try:
                    import os
                    from .website_publisher import ensure_website_service
                    ensure_website_service(owner_pid=os.getpid())
                except Exception as exc:
                    print('Local project websites unavailable: ' + str(exc), flush=True)
            threading.Thread(target=prepare, name='Pandora website startup', daemon=True).start()
        QTimer.singleShot(1000, start_project_websites)
    if "--page" in arguments:
        page_index = int(arguments[arguments.index("--page") + 1])
        if page_index == 7:  # Legacy Avatar route now opens the shared workspace.
            page_index = 0
        if not 0 <= page_index < window.pages.count():
            raise ValueError("--page must be 0 (Harley Qwen), 1 (Samples), 2 (Models), 3 (Persona lab), 4 (AI Agent), 5 (Images), or 6 (Memory). Legacy page 7 also opens Harley Qwen.")
        window._navigate(page_index)
    if "--avatar-demo" in arguments or "--desktop" in arguments:
        window._navigate(0)
        window._ensure_avatar()
    window.showMaximized()
    def open_desktop_character():
        window._navigate(0)
        window._ensure_avatar()
        stage = window.avatar_widget
        if stage is None:
            window.set_status("Enable character animation to open the desktop character")
            if "--screenshot" not in arguments:
                QTimer.singleShot(1200, controller.prepare_on_startup)
            return
        stage.show_desktop()
        if not stage.desktop_active:
            if "--screenshot" not in arguments:
                QTimer.singleShot(1200, controller.prepare_on_startup)
            return

        def record_entry():
            stage.desktop_overlay.arrived.disconnect(record_entry)

            def inspect_entry():
                overlay = stage.desktop_overlay
                box = overlay.geometry()
                evidence = {"observed_at": time.time(),
                            "asset_sha256": hashlib.sha256((ROOT / "assets/avatar/harley/harley.glb").read_bytes()).hexdigest(),
                            "desktop_active": stage.desktop_active,
                            "visible": overlay.isVisible(),
                            "main_minimized": window.isMinimized(),
                            "geometry": [box.x(), box.y(), box.width(), box.height()]}
                def captured(result):
                    try:
                        atomic_json(DATA / "avatar_desktop_last_entry.json", evidence | {"stage": result})
                    except OSError as exc:
                        print(f"Desktop entry diagnostic unavailable: {exc}", flush=True)
                    if "--screenshot" not in arguments:
                        controller.prepare_on_startup()

                stage.page.runJavaScript("window.pandoraAvatar.inspect()", captured)

            # Let the .45 s idle settle and .55 s front turn finish before
            # recording arrival and starting the one-time model warmup.
            QTimer.singleShot(1200, inspect_entry)

        stage.desktop_overlay.arrived.connect(record_entry)
        window.showMinimized()

    if "--avatar-demo" in arguments and window.avatar_widget is not None:
        # Explicit local preview; never written into startup preferences. Disconnect
        # before desktop mode reloads the same view so the demo cannot repeat.
        stage = window.avatar_widget
        demo_started = False

        def start_avatar_demo():
            nonlocal demo_started
            if demo_started or not stage.loaded or stage.desktop_active:
                return
            demo_started = True
            stage.ready.disconnect(start_avatar_demo)
            stage._call("setView", "front")
            QTimer.singleShot(1000, lambda: stage.apply_command(
                {"clip": "wave", "duration": 3, "blend": .6}))
            if "--desktop" in arguments:
                QTimer.singleShot(5000, open_desktop_character)

        stage.ready.connect(start_avatar_demo)
        window._navigate(0)
        QTimer.singleShot(0, start_avatar_demo)
    elif "--desktop" in arguments:
        QTimer.singleShot(0, open_desktop_character)
    controller.watch_external_training()
    if "--screenshot" not in arguments and "--desktop" not in arguments:
        # Keep first-time model loading out of the explicit visual demonstration.
        if first_run:
            QTimer.singleShot(1200, lambda: controller.open_installation_setup(first_run=True))
        else:
            QTimer.singleShot(30000 if "--avatar-demo" in arguments else 1200, controller.prepare_on_startup)
    screenshot_result = [1 if "--screenshot" in arguments else 0]
    if "--screenshot" in arguments:
        from .avatar_view import capture_ready_window
        target = Path(arguments[arguments.index("--screenshot") + 1]).resolve()
        def capture_finished(success):
            screenshot_result[0] = 0 if success else 1
            # Use the normal drain/checkpoint/WebEngine retirement path.
            window.close()
        window._screenshot_capture = capture_ready_window(window, target, capture_finished)
    result = app.exec()
    if controller._closed and getattr(controller, '_profile_after_exit', None):
        after_exit.extend(controller._profile_after_exit)
    return result or screenshot_result[0]
