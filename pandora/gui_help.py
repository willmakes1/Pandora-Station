"""Presentation-only help for the main workspace and its lazy avatar controls.

Keep control-specific descriptions together, without changing existing help,
settings, model selection, or signal connections.
"""

from PyQt6.QtCore import QEvent, QObject
from PyQt6.QtWidgets import QAbstractButton, QLabel, QSlider, QWidget


TOOLTIP_DURATION_MS = 18_000

# Attribute -> (accessible name, help). Existing authored tips take precedence.
_MAIN_HELP = {
    "speech_muted": ("Mute voice", "Silence spoken playback while keeping text responses available. This does not turn off microphone input or unload speech models."),
    "prompt": ("Message to agent", "Write a request or edit a recorded transcript, then Send. Use the attachment buttons to include images or local files."),
    "record_button": ("Record a microphone turn", "Record one microphone turn. Press Stop to transcribe, review the text, then Send. Use Hands-free for continuous conversation."),
    "stop_button": ("Stop current operation", "While recording, finish the recording and transcribe it. Otherwise request cancellation of the current operation and stop voice playback; the app stays open."),
    "send_button": ("Send message", "Send the current message and attachments to the agent. Recording alone does not send a turn."),
    "persona_name": ("Agent name", "Name shown in navigation and new chat replies, and used in the generated persona prompt. Save settings to retain it; an exact system prompt keeps its own wording."),
    "user_title": ("How the agent addresses you", "How the agent should address you in the generated persona prompt. Save settings to retain it; an exact system prompt keeps its own wording."),
    "tts_model": ("Studio speech model", "Speech model for Studio voice previews. The Live voice selector chooses what speaks during conversation; some models support reference cloning or style instructions and others do not."),
    "agent_model": ("Reasoning model", "Reasoning model used for conversation and agent work. Choose a locally available model; Agent Config has its provider, thinking, context and compute settings."),
    "device": ("Studio voice compute", "Compute device for the Studio speech model. GPU may be faster but uses video memory; CPU leaves GPU memory available to other models."),
    "live_speak": ("Speak agent responses", "Read conversational replies aloud using the selected live voice. Voice previews remain available separately."),
    "trained_voice_combo": ("Trained voice profile", "Select a saved local voice-training result. Use trained voice applies the selection; choosing an entry alone does not train a model."),
    "use_trained_voice_button": ("Use trained voice", "Apply the selected trained voice profile to the Studio voice. Preview voice auditions it; Live voice must use Studio for it to speak in chat."),
    "preview_button": ("Preview voice", "Generate an audition from Preview text with the selected Studio model, reference or trained profile and voice controls."),
    "sample_tools_button": ("Voice sample collection tools", "Show or hide the source label, online search and URL import controls in Advanced. Local import and checked clips remain available in Basic."),
    "save_samples_button": ("Save voice sample settings", "Save the voice source label and checked training selection with your user settings. Imported clips are saved separately by their import operation."),
    "portrayal": ("Voice source", "Name or describe the source used for sample search and import labeling. Keep recordings of one speaker together when building a consistent reference voice."),
    "sample_details": ("Selected voice sample details", "Source, duration and preparation details for the highlighted clip. The Train checkboxes select the clips used together for local training."),
    "clear_training_button": ("Clear training selection", "Uncheck all training clips. The audio files and sample library remain available."),
    "training_cancel_button": ("Stop voice training", "Request that the active local training job stops. Previously saved voice profiles remain available."),
    "ollama_endpoint": ("Ollama server address", "Address of your Ollama server. The usual local address is http://127.0.0.1:11434. The selected provider determines whether this endpoint is used."),
    "llama_endpoint": ("llama.cpp server address", "Address of the llama.cpp server for the server provider, usually http://127.0.0.1:8080. Other providers use their own runtime settings."),
    "cosyvoice_repo": ("Local CosyVoice source directory", "Folder containing the local CosyVoice source checkout. This is the runtime source, separate from the cached model weights."),
    "asr_path": ("Local speech recognition model", "Folder containing a cached faster-whisper model. Speech recognition reads this local copy; use Models to configure installed models."),
    "asr_device": ("Speech recognition compute", "Run speech recognition on CPU or CUDA GPU. GPU uses the speech GPU selection; CPU avoids using its video memory."),
    "reset_system_prompt_button": ("Reset persona prompt", "Turn off the exact system-prompt override and regenerate the prompt from persona controls. Save persona settings to retain this change."),
    "save_prompts_button": ("Save persona settings", "Save identity, persona and voice controls, initialization prompts and tool guidance from both Basic and Advanced for future turns and sessions."),
    "voice_prompt_editor": ("Full voice style instruction", "Voice direction sent to supported speech models. Enable the exact TTS instruction option to edit it, then Save persona settings. This describes delivery, not the words to speak."),
    "cosyvoice_prompt_prefix": ("CosyVoice instruction prefix", "Instruction prefix used by the CosyVoice adapter. The Effective TTS input preview below shows how it combines with voice direction and reference text."),
    "reset_voice_prompt_button": ("Reset voice direction", "Turn off the exact TTS instruction override and regenerate direction from voice controls. Save persona settings to retain this change."),
    "save_agent_button": ("Save agent settings", "Save provider, model and generation settings. The thinking preference applies on the next turn; use Refresh installed models to update the available-model list."),
    "agent_tab_model": ("Reasoning model", "Choose the primary reasoning model for this provider. Available vision, tool and generation features depend on the selected model and runtime."),
    "agent_steering_profile": ("Experimental steering profile", "Choose the published steering profile that matches the supported model. Steering is model-specific and may change accuracy as well as behavior; unavailable controls stay disabled."),
    "save_image_button": ("Save image and mesh settings", "Save image and mesh model, compute, generation defaults, references and prompt instructions from both Basic and Advanced. No generation starts."),
    "image_request": ("Image request", "Describe the subject, composition and style you want. Leave blank to illustrate the current conversation. Selected references are controlled separately below."),
    "open_image_button": ("Open image fullscreen", "Display the current image fullscreen for closer inspection."),
    "reset_image_prompt_button": ("Reset image instruction", "Restore the default instruction used to turn requests into image prompts. Save settings on Images to retain the change."),
    "mesh_compute_mode": ("Mesh compute", "Exclusive mode releases the reasoning model's GPU memory for mesh generation and reloads it afterwards. Offload keeps the reasoner loaded but is slower; CPU is the slowest option."),
    "mesh_remove_background": ("Mesh background handling", "Remove background before reconstructing the mesh. Auto keeps an existing transparent background; Keep is useful for already isolated transparent subjects."),
}

# Unique main-workspace button captions; no blanket help for ambiguous actions
# such as Delete, Refresh or Save in secondary dialogs.
_BUTTON_HELP = {
    "◉   Agent": "Chat, voice, avatar and current activity in one workspace.",
    "♫   Voice samples": "Basic contains the clip library, local import, listening and reference selection. Advanced contains online collection, training and library cleanup.",
    "▦   Models": "Manage cached local models and speech runtime settings. Downloads and inference are separate operations.",
    "◇   Persona Lab": "Basic contains identity and everyday persona controls. Advanced contains exact prompts, tool guidance and detailed voice instructions.",
    "◎   Agent Config": "Choose the reasoning provider and model, thinking behavior, context and compute settings.",
    "▧   Images": "Basic contains image requests, previews and image or mesh model choices. Advanced contains compute, sampling, mesh detail, prompt instructions and cleanup.",
    "▤   Memory": "Browse conversations, notes and knowledge. Advanced contains storage, saved skills and cleanup. Activity and connections are in Settings.",
    "⚙   Settings": "Activity, connections and workspace preferences. Each category keeps everyday controls in Basic and detailed options in Advanced.",
    "Agent Browser": "Open the dedicated agent browser. Web access and interactions require permissions and allowed sites in Settings → Connections.",
    "+ Import local sample": "Add an audio file from this computer to the voice sample collection.",
    "Import from YouTube URL…": "Open the clip-import dialog for a YouTube URL and choose the excerpt to keep locally.",
    "Remove from library": "Remove the highlighted clip from the voice sample library.",
    "▷ Listen": "Play the highlighted original voice sample for review.",
    "Edit transcript": "Edit the words spoken in the highlighted sample. Accurate transcripts help local voice training.",
    "Refresh installed models": "Rescan the configured runtime and local model registrations to update the model choices.",
    "↻  Refresh local models": "Refresh cached model availability and configured local model registrations.",
    "Use local folder…": "Register an already downloaded model folder instead of downloading another copy.",
    "Save and refresh local models": "Save runtime settings and refresh the model availability list.",
    "Save voice performance": "Save voice streaming and performance settings for subsequent speech requests.",
    "Open Agent Config  →": "Open reasoning model, provider, thinking and generation settings.",
    "Edit full initialization prompt  →": "Open the Persona Lab with the complete editable persona prompt and separate tool guidance.",
    "Edit initialization prompts →": "Open the Persona Lab to inspect or edit the full persona, tool and voice instructions.",
    "Edit full prompts": "Open Persona Lab → Advanced at the full system prompt. Enable exact editing to replace its generated wording; Save persona settings retains your changes.",
    "Tool guidance and protocol": "Open Advanced at editable tool guidance and the read-only runtime contract. Opening this view does not change tool permissions.",
    "Full voice prompt": "Open Advanced at the speech-style instruction and effective preview input. Supported options depend on the selected speech model.",
    "Save initialization prompts": _MAIN_HELP["save_prompts_button"][1],
    "Save persona and voice controls": "Save persona and voice sliders and their generated prompt settings for future sessions.",
    "Save image settings": _MAIN_HELP["save_image_button"][1],
    "Save mesh settings": "Save mesh model, compute, detail and background defaults. A design task can supply its own values.",
    "Save character": "Save character animation preferences and the editable animation instruction.",
}

_AVATAR_HELP = {
    "Play": "Play the selected saved animation on the character.",
    "Stop": "Stop the current animation and return the character to idle. Agent work and speech continue independently.",
    "Walk left": "Move the character toward the left side of the stage.",
    "Center": "Move the character back to the center of the stage.",
    "Walk right": "Move the character toward the right side of the stage.",
    "Asset folder": "Open the local avatar asset folder containing the editable character and exported files.",
}


def _fill_help(widget, text, name=""):
    if not widget.toolTip().strip():
        widget.setToolTip(text)
    if name and not widget.accessibleName():
        widget.setAccessibleName(name)
    widget.setToolTipDuration(TOOLTIP_DURATION_MS)


def _fill_button_help(root, descriptions):
    for widget in root.findChildren(QAbstractButton):
        text = descriptions.get(widget.text())
        if text:
            _fill_help(widget, text)


class _SliderLabelHelp(QObject):
    """Keep otherwise unlabeled numeric values in sync with dynamic model help."""

    def __init__(self, slider, labels):
        super().__init__(slider)
        self.labels = labels
        self.last_tip = slider.toolTip()
        for label in labels:
            _fill_help(label, self.last_tip)
        slider.installEventFilter(self)

    def eventFilter(self, watched, event):
        if event.type() == QEvent.Type.ToolTipChange:
            text = watched.toolTip()
            for label in self.labels:
                # A subsequently authored label explanation still wins.
                if label.toolTip() == self.last_tip:
                    label.setToolTip(text)
            self.last_tip = text
        return False


def _share_slider_heading_help(layout):
    """Recognize the existing heading/value row directly before each slider."""
    if layout is None:
        return
    for index in range(layout.count()):
        item = layout.itemAt(index)
        nested = item.layout()
        if nested:
            _share_slider_heading_help(nested)
        slider = item.widget()
        if not isinstance(slider, QSlider) or not slider.toolTip() or index == 0:
            continue
        heading = layout.itemAt(index - 1).layout()
        if heading is None:
            continue
        labels = [heading.itemAt(i).widget() for i in range(heading.count())]
        targets = [label for label in labels if isinstance(label, QLabel) and not label.toolTip()]
        if targets:
            # Python keeps the filter wrapper alive, Qt owns its lifetime.
            relays = getattr(slider, "_label_help_relays", [])
            relays.append(_SliderLabelHelp(slider, targets))
            slider._label_help_relays = relays


def _finish_help(root):
    for widget in (root, *root.findChildren(QWidget)):
        if widget.toolTip():
            widget.setToolTipDuration(TOOLTIP_DURATION_MS)
        if widget.layout() is not None:
            _share_slider_heading_help(widget.layout())


def apply_main_window_help(window):
    """Fill missing help after main-window construction; safe to call again."""
    for attr, (name, text) in _MAIN_HELP.items():
        widget = getattr(window, attr, None)
        if isinstance(widget, QWidget):
            _fill_help(widget, text, name)
    _fill_button_help(window, _BUTTON_HELP)
    # This Save settings button belongs to the Voice controls. Scope the match
    # so future dialogs with the same caption do not inherit its explanation.
    voice_parent = getattr(window, "persona_name", None)
    if voice_parent is not None:
        _fill_button_help(voice_parent.parentWidget(), {
            "Save settings": "Save the selected persona, speech model and voice settings for future sessions."
        })
    _finish_help(window)
    avatar = getattr(window, "avatar_widget", None)
    if avatar is not None:
        apply_avatar_help(avatar)


def apply_avatar_help(avatar):
    """Apply after the lazy avatar is created, including detached controls."""
    controls = getattr(avatar, "controls_widget", avatar)
    _fill_button_help(controls, _AVATAR_HELP)
    _finish_help(controls)
