"""Project Pandora's native Qt voice workspace.

The window is intentionally independent of inference libraries. Signals carry user
intent; the controller owns devices, files, downloads and model lifecycle.
"""
from __future__ import annotations

import math
import html
import re
import sys
import time
from copy import deepcopy
from pathlib import Path

from PyQt6.QtCore import Qt, QTimer, QRectF, QPointF, QSignalBlocker, QUrl, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QIcon, QPainter, QPainterPath, QPen, QLinearGradient, QRadialGradient, QPixmap, QDesktopServices, QShortcut, QKeySequence
from PyQt6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QFrame, QGridLayout, QHBoxLayout, QLabel, QMenu,
    QLineEdit, QMainWindow, QPushButton, QScrollArea, QSizePolicy,
    QStackedWidget, QTableWidget, QTableWidgetItem, QTextEdit,
    QVBoxLayout, QWidget, QHeaderView, QAbstractItemView, QSlider,
    QDialog, QDialogButtonBox, QSpinBox, QDoubleSpinBox, QProgressBar, QFileDialog, QSplitter, QTabWidget, QToolButton,
)
from .persona import build_default_system_prompt, voice_options
from .config import (DEFAULTS, STRATA_PREFILL_CHOICES, QWEN4_MTP_DEPTH_CHOICES,
                     DORY_LOOP_CHOICES, DORY_DRAFT_TOKEN_CHOICES, DORY_DRAFT_WINDOW_CHOICES, DORY_PARALLEL_WINDOW_CHOICES,
                     DORY_LANE_CHOICES, DORY_LOOKAHEAD_CHOICES, DORY_RECOMMENDED_DEFAULTS,
                     has_dory_preferences, recommended_dory_settings,
                     model_tuning_for, model_tuning_family, FCM_DEFAULTS, FCM_BOUNDS,
                     LLAMA_BATCH_CHOICES, LLAMA_QWEN4_DEFAULTS)
from .cache import DORY2_MODEL_ID, DORY2_MODEL_IDS, is_dory_model, is_dory_q4_model, QWEN4_MODEL_IDS, QWEN4_IQ4_XS_ID, QWEN4_MODEL_ID, SPECS
from .chat_display import preview as chat_preview, MAX_VISIBLE_MESSAGES
from .conversation_tools import tool_instruction, conversation_action_names
from .memory_ui import MemoryPanel
from .session_commands import is_deactivate_command, desktop_control_command
from .vision_messages import provider_supports_images
from .vision_defaults import OBSERVER_CONTEXT, GEMMA_ID, GEMMA_IDS, observer_temperature, observer_performance


from .ui_theme import STYLE, ensure_fonts


def label(text: str, name: str = "", wrap: bool = False) -> QLabel:
    item = QLabel(text)
    item.setObjectName(name)
    item.setWordWrap(wrap)
    return item


def button(text: str, callback=None, kind: str = "") -> QPushButton:
    item = QPushButton(text)
    item.setObjectName(kind)
    item.setCursor(Qt.CursorShape.PointingHandCursor)
    if callback is not None:
        item.clicked.connect(callback)
    return item


class HeaderStatus(QLabel):
    """Keep status text available without allowing it to widen the toolbar."""

    def __init__(self, text):
        super().__init__(text)
        self.setObjectName("muted")
        self.setTextFormat(Qt.TextFormat.PlainText)
        self.setMinimumWidth(0)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self.setToolTip(text)
        self.setToolTipDuration(18000)

    def setText(self, text):
        super().setText(text)
        self.setToolTip(text)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setPen(self.palette().color(self.foregroundRole()))
        text = self.fontMetrics().elidedText(self.text(), Qt.TextElideMode.ElideRight, self.contentsRect().width())
        painter.drawText(self.contentsRect(), self.alignment(), text)


class StudioToolbar(QWidget):
    """A single row that follows the divider without pushing the stream aside."""

    def __init__(self):
        super().__init__()
        self.setAccessibleName('Workspace tools')
        self.row = QHBoxLayout(self)
        self.row.setContentsMargins(0, 0, 0, 0)
        self.row.setSpacing(6)
        self.setStyleSheet('QPushButton[headerAction="true"] { padding: 5px 7px; }')
        self.tools = []
        self._presentation = None

    def add_tool(self, control, icon):
        from .project_navigation import glyph
        control.setProperty('headerAction', True)
        control.setAccessibleName(control.accessibleName() or control.text())
        control.setProperty('toolbarTitle', control.text())
        control.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        control.setMinimumWidth(34)
        self.tools.append((control, glyph(icon)))
        self.row.addWidget(control, 1)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.refresh()

    def refresh(self):
        # Switch the whole row together, retaining tooltips and accessible names.
        titles = [control.property('toolbarTitle') for control, _ in self.tools]
        widths = [control.fontMetrics().horizontalAdvance(title) + 20
                  for (control, _), title in zip(self.tools, titles)]
        room = self.width() - self.row.spacing() * (len(self.tools) - 1)
        labels = room >= sum(widths)
        icons = not labels or room >= sum(widths) + sum(c.iconSize().width() + 5 for c, _ in self.tools)
        presentation = (titles, widths, labels, icons)
        if self._presentation == presentation:
            return
        self._presentation = presentation
        for i, (control, icon) in enumerate(self.tools):
            control.setText(titles[i] if labels else '')
            control.setIcon(icon if icons else QIcon())
            width = widths[i] + (control.iconSize().width() + 5 if icons else 0)
            self.row.setStretch(i, width if labels else 1)


def panel(subtle: bool = False) -> tuple[QFrame, QVBoxLayout]:
    frame = QFrame()
    frame.setObjectName("subtleCard" if subtle else "card")
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(18, 16, 18, 16)
    layout.setSpacing(12)
    return frame, layout


def section(title: str, subtitle: str = "") -> QWidget:
    item = QWidget()
    layout = QVBoxLayout(item)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(5)
    layout.addWidget(label(title, "title"))
    if subtitle:
        layout.addWidget(label(subtitle, "muted", True))
    return item


def training_readiness(sample: dict) -> list[str]:
    """File-integrity hints only; selection authorizes training preparation."""
    return [] if sample.get("sha256") else ["Missing audio hash; re-import this clip"]


class LocalImagePreview(QLabel):
    """Aspect-preserving preview that does not widen a scrollable layout."""

    def __init__(self, height=300, parent=None):
        super().__init__(parent)
        self._source = QPixmap()
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setFixedHeight(height)
        self.setMinimumWidth(0)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.setWordWrap(True)
        self.setStyleSheet("background: #111722; color: #929FB5; border: 1px solid #313C51; border-radius: 9px;")
        self.setText("No image yet")

    def set_image_path(self, path: str) -> bool:
        source = QPixmap(path)
        if source.isNull():
            return False
        self._source = source
        self._rescale()
        return True

    def _rescale(self):
        if not self._source.isNull():
            self.setPixmap(self._source.scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._rescale()


class _FullscreenImageCanvas(QWidget):
    """Paint a local image inside the available area without changing its ratio."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.source = QPixmap()
        self.setMinimumSize(1, 1)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def image_rect(self):
        if self.source.isNull():
            return QRectF()
        fitted = self.source.size().scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio)
        return QRectF((self.width() - fitted.width()) / 2,
                      (self.height() - fitted.height()) / 2,
                      fitted.width(), fitted.height())

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#090C11"))
        if not self.source.isNull():
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            painter.drawPixmap(self.image_rect(), self.source, QRectF(self.source.rect()))


class GeneratedImageViewer(QDialog):
    """Reusable local fullscreen viewer, independent of a minimized main window."""

    def __init__(self):
        # An owned native dialog is hidden when its owner is minimized on
        # Windows. MainWindow instead manages this top-level window explicitly.
        super().__init__(None, Qt.WindowType.Window)
        self.setObjectName("imageViewer")
        self.setWindowTitle("Pandora Station · Generated image")
        self.setModal(False)
        self.setStyleSheet(STYLE + "QDialog#imageViewer { background: #090C11; }")
        self.image_path = ""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 10, 12, 12)
        layout.setSpacing(4)
        controls = QHBoxLayout()
        controls.addStretch()
        self.close_button = button("Close · Esc", self.close, "quiet")
        self.close_button.setAccessibleName("Close fullscreen image")
        controls.addWidget(self.close_button)
        layout.addLayout(controls)
        self.canvas = _FullscreenImageCanvas(self)
        layout.addWidget(self.canvas, 1)

    def set_image_path(self, path):
        source_path = Path(path).resolve()
        if not source_path.is_file():
            return False
        source = QPixmap(str(source_path))
        if source.isNull():
            return False
        self.image_path = str(source_path)
        self.canvas.source = source
        self.canvas.update()
        return True

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Escape:
            self.close()
            event.accept()
        else:
            super().keyPressEvent(event)


class TrainingDialog(QDialog):
    """Configure training from selected clips; missing text is prepared locally."""
    listen_requested = pyqtSignal(str)
    review_requested = pyqtSignal(str)
    transcript_requested = pyqtSignal(str)
    draft_requested = pyqtSignal(str)

    def __init__(self, samples: list[dict], parent=None):
        super().__init__(parent)
        self.samples = samples
        self.setWindowTitle("Train Voice · selected clips")
        self.setStyleSheet(STYLE)
        self.resize(780, 810)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 22, 24, 22)
        layout.setSpacing(13)
        total = sum(float(row.get("duration", row.get("duration_seconds", 0)) or 0) for row in samples)
        layout.addWidget(section("Train Voice", f"{len(samples)} clips · {total:.1f} seconds"))
        self.readiness_table = QTableWidget(len(samples), 3)
        self.readiness_table.setToolTip("The checked training clips and their preparation status. Select a row to listen or edit its transcript; hover over cells for full details.")
        self.readiness_table.setHorizontalHeaderLabels(["CLIP", "PORTRAYAL", "PREPARATION"])
        self.readiness_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.readiness_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.readiness_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.readiness_table.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        self.readiness_table.verticalHeader().hide()
        self.readiness_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.readiness_table.setMinimumHeight(140)
        self.readiness_table.setMaximumHeight(175)
        self.errors = []
        for index, sample in enumerate(samples):
            errors = training_readiness(sample)
            self.errors.extend(errors)
            values = [str(sample.get("name") or Path(sample.get("path", "clip")).stem).replace("-", " ").title(),
                      str(sample.get("portrayal", "Unspecified")),
                      "; ".join(errors) if errors else "Text supplied" if str(sample.get("transcript", "")).strip() else "Local ASR runs automatically"]
            for column, value in enumerate(values):
                cell = QTableWidgetItem(value)
                cell.setToolTip(value)
                self.readiness_table.setItem(index, column, cell)
            self.readiness_table.setRowHeight(index, 60 if errors else 42)
        layout.addWidget(self.readiness_table)
        if samples:
            self.readiness_table.selectRow(0)
        review_actions = QHBoxLayout()
        for title, signal in (("Listen", self.listen_requested), ("Edit transcript", self.transcript_requested)):
            action = button(title, lambda _checked=False, s=signal: self._review_action(s), "quiet")
            action.setToolTip("Optional. Selected clips can train without a listening or transcript approval step.")
            action.setEnabled(bool(samples))
            review_actions.addWidget(action)
        layout.addLayout(review_actions)
        self.readiness_label = label("", "muted", True)
        layout.addWidget(self.readiness_label)
        layout.addWidget(label("Profile name", "muted"))
        self.profile_name = QLineEdit("Custom voice")
        self.profile_name.setMaxLength(80)
        self.profile_name.setAccessibleName("Voice profile name")
        self.profile_name.setToolTip("Name for the trained voice profile. A non-empty name is required; the profile is available after training completes and its artifacts are validated.")
        layout.addWidget(self.profile_name)
        mix_row = QHBoxLayout()
        mix_row.addWidget(label("Voice mix", "muted"), 1)
        self.mix_label = label("Primary 80% · Secondary 20%", "tag")
        mix_row.addWidget(self.mix_label)
        layout.addLayout(mix_row)
        self.mix = QSlider(Qt.Orientation.Horizontal)
        self.mix.setRange(0, 100)
        self.mix.setValue(80)
        self.mix.setAccessibleName("Voice mix")
        self.mix.setToolTip("How often each portrayal is sampled during training. This is not a guaranteed percentage blend of the resulting voice.")
        self.mix.valueChanged.connect(lambda value: self.mix_label.setText(f"Primary {value}% · Secondary {100 - value}%"))
        layout.addWidget(self.mix)
        options = QHBoxLayout()
        steps_layout = QVBoxLayout()
        steps_layout.addWidget(label("Training steps", "muted"))
        self.steps = QSpinBox()
        self.steps.setRange(1, 2000)
        self.steps.setValue(200)
        self.steps.setAccessibleName("Training steps")
        self.steps.setToolTip("Number of training updates. More steps take longer and do not guarantee a better voice. At least one update per selected clip is required.")
        steps_layout.addWidget(self.steps)
        device_layout = QVBoxLayout()
        device_layout.addWidget(label("Training device", "muted"))
        self.device = QComboBox()
        self.device.addItem("CPU · recommended", "cpu")
        self.device.addItem("CUDA · memory check required", "cuda")
        if sys.platform == 'darwin':
            self.device.model().item(self.device.findData('cuda')).setEnabled(False)
            self.device.setItemData(self.device.findData('cuda'), 'CUDA requires an NVIDIA runtime; use CPU on this Mac.', Qt.ItemDataRole.ToolTipRole)
        self.device.setAccessibleName("Training device")
        self.device.setToolTip("CPU training can be slow. CUDA training needs sufficient free video memory and must pass its allocation check; it will not silently fall back. Time estimates require measured steps.")
        device_layout.addWidget(self.device)
        options.addLayout(steps_layout, 1)
        options.addLayout(device_layout, 2)
        layout.addLayout(options)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        self.start_button = buttons.addButton("Start training", QDialogButtonBox.ButtonRole.AcceptRole)
        self.start_button.setObjectName("primary")
        self.start_button.setToolTip("Accept this configuration and request local training using only the checked clips. Preparation and device checks must succeed before optimization runs.")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.profile_name.textChanged.connect(self._update_readiness)
        self.mix.valueChanged.connect(self._update_readiness)
        self.steps.valueChanged.connect(self._update_readiness)
        self._update_readiness()

    def _update_readiness(self):
        self.selection_errors = []
        durations = [float(row.get("duration", row.get("duration_seconds", 0)) or 0) for row in self.samples]
        if len(self.samples) > 20:
            self.selection_errors.append("Select at most 20 clips.")
        if any(not math.isfinite(value) or value < 8 for value in durations):
            self.selection_errors.append("Each clip must be at least 8 seconds; replace shorter clips.")
        if sum(durations) > 200:
            self.selection_errors.append("Selected audio exceeds the 200-second total limit.")
        from .training import portrayal_group
        groups = {"primary": 0, "secondary": 0, "other": 0}
        for row in self.samples:
            groups[portrayal_group(str(row.get("portrayal", "")))] += 1
        self.mix.blockSignals(True)
        if groups["primary"] and not groups["secondary"] and not groups["other"]:
            self.mix.setValue(100)
            self.mix.setEnabled(False)
            self.mix_label.setText("Primary 100% · selected group")
        elif groups["secondary"] and not groups["primary"] and not groups["other"]:
            self.mix.setValue(0)
            self.mix.setEnabled(False)
            self.mix_label.setText("Secondary 100% · selected group")
        elif groups["other"]:
            self.mix.setEnabled(False)
            self.mix_label.setText("Selected clips · automatic sampling")
        else:
            self.mix.setEnabled(bool(self.samples))
            self.mix_label.setText(f"Primary {self.mix.value()}% · Secondary {100 - self.mix.value()}%")
        self.mix.blockSignals(False)
        if self.steps.value() < len(self.samples):
            self.steps.blockSignals(True)
            self.steps.setValue(len(self.samples))
            self.steps.blockSignals(False)
        blockers = list(dict.fromkeys(self.selection_errors + self.errors))
        if not self.samples:
            blockers.append("Check the Train boxes beside your best clips first. Highlighting a row does not check it.")
        if not self.profile_name.text().strip():
            blockers.append("Enter a name for the trained voice profile.")
        if blockers:
            message = "Start is disabled:\n" + "\n".join(blockers)
            self.readiness_label.setStyleSheet("color: #E8BB8D;")
        else:
            missing = sum(not str(row.get("transcript", "")).strip() for row in self.samples)
            message = f"Ready · {len(self.samples)} clips"
            if missing:
                message += f" · {missing} transcripts generated locally automatically"
            self.readiness_label.setStyleSheet("color: #91DCC9;")
        self.readiness_label.setText(message)
        self.start_button.setEnabled(not blockers and not self.errors)
        self.start_button.setToolTip(message + "\nTrains a local voice adapter from your checked clips. No listening or transcript approval is required. Original files and hashes are preserved.")

    def _review_action(self, signal):
        row = self.readiness_table.currentRow()
        if 0 <= row < len(self.samples):
            sample = self.samples[row]
            identifier = str(sample.get("id") or sample.get("path") or sample.get("file") or "")
            self.reject()
            signal.emit(identifier)

    def config(self) -> dict:
        return {"profile_name": self.profile_name.text().strip(), "classic_percent": 100 - self.mix.value(),
                "steps": self.steps.value(), "device": self.device.currentData()}


class AcousticCanvas(QWidget):
    """An acoustic motif, animated only while a real task is active.

    This is not a waveform measurement. Hover help identifies the graphic;
    genuine timing and playback state come from the controller.
    """
    def __init__(self):
        super().__init__()
        self.setMinimumHeight(120)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.active = False
        self.phase = 0.0
        self.setToolTip("Animated activity indicator, not a measured audio waveform.")
        self.timer = QTimer(self)
        self.timer.setInterval(60)
        self.timer.timeout.connect(self.advance)

    def advance(self):
        self.phase += 0.08
        self.update()

    def set_active(self, active: bool):
        self.active = active
        if active:
            self.timer.start()
        else:
            self.timer.stop()
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()
        cx, cy = w / 2, h / 2 - 12
        r = min(78, h * 0.31)
        gradient = QRadialGradient(QPointF(cx, cy), r * 2.3)
        gradient.setColorAt(0, QColor(84, 100, 177, 48))
        gradient.setColorAt(0.65, QColor(52, 80, 130, 15))
        gradient.setColorAt(1, QColor(19, 25, 35, 0))
        painter.fillRect(self.rect(), gradient)
        painter.setPen(QPen(QColor(48, 62, 85, 100), 1))
        for xx in range(22, w, 28):
            for yy in range(12, h - 28, 28):
                painter.drawPoint(xx, yy)
        for radius, alpha in ((r * 1.15, 80), (r * 0.98, 110), (r * 0.81, 65)):
            painter.setPen(QPen(QColor(108, 130, 218, alpha), 1))
            painter.drawEllipse(QPointF(cx, cy), radius, radius)
        for radius, start, span, color in (
            (r * 1.15, 25, 94, "#7185EF"), (r * 1.15, 205, 47, "#51B9C9"),
            (r * 0.98, 120, 58, "#344D78"),
        ):
            painter.setPen(QPen(QColor(color), 2))
            painter.drawArc(QRectF(cx - radius, cy - radius, 2 * radius, 2 * radius), int(start * 16), int(span * 16))
        painter.setPen(QPen(QColor(76, 97, 133, 75), 1))
        painter.drawLine(QPointF(24, cy), QPointF(cx - r * 1.4, cy))
        painter.drawLine(QPointF(cx + r * 1.4, cy), QPointF(w - 24, cy))
        wave = QLinearGradient(cx - r, cy, cx + r, cy)
        wave.setColorAt(0, QColor("#64CEE0"))
        wave.setColorAt(0.5, QColor("#B6C0FF"))
        wave.setColorAt(1, QColor("#8395F6"))
        painter.setPen(QPen(wave, 3, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        for i in range(-15, 16):
            envelope = math.exp(-(i / 10) ** 2)
            scale = r / 78
            height = (4 + 30 * envelope * (0.3 + 0.7 * abs(math.sin(i * 0.7 + (self.phase if self.active else 0))))) * scale
            painter.drawLine(QPointF(cx + i * 4 * scale, cy - height), QPointF(cx + i * 4 * scale, cy + height))
        painter.end()


class MainWindow(QMainWindow):
    retry_chat_requested = pyqtSignal()
    send_attachments_requested = pyqtSignal(str, object)
    think_about_file_requested = pyqtSignal(list)
    send_images_requested = pyqtSignal(str, object)
    send_requested = pyqtSignal(str)
    questions_requested = pyqtSignal()
    preview_requested = pyqtSignal(str)
    stop_requested = pyqtSignal()
    record_requested = pyqtSignal()
    refresh_requested = pyqtSignal()
    start_ollama_requested = pyqtSignal()
    download_requested = pyqtSignal(str)
    register_requested = pyqtSignal(str)
    import_sample_requested = pyqtSignal()
    search_samples_requested = pyqtSignal()
    youtube_import_requested = pyqtSignal()
    sample_review_requested = pyqtSignal(str)
    sample_play_requested = pyqtSignal(str)
    sample_remove_requested = pyqtSignal(str)
    sample_use_requested = pyqtSignal(str)
    sample_transcript_requested = pyqtSignal(str)
    sample_asr_requested = pyqtSignal(str)
    warmup_requested = pyqtSignal()
    joint_work_requested = pyqtSignal()
    visual_trials_requested = pyqtSignal()
    agent_web_policy_changed = pyqtSignal(dict)
    agent_browser_requested = pyqtSignal()
    activate_harley_requested = pyqtSignal()
    deactivate_harley_requested = pyqtSignal()
    desktop_control_requested = pyqtSignal(bool)
    live_session_requested = pyqtSignal(bool)
    speech_interrupt_requested = pyqtSignal()
    speech_muted_requested = pyqtSignal(bool)
    speech_models_enabled_requested = pyqtSignal(bool)
    installation_setup_requested = pyqtSignal()
    agent_profiles_requested = pyqtSignal()
    save_workspace_requested = pyqtSignal(dict)
    visual_monitor_requested = pyqtSignal()
    train_voice_requested = pyqtSignal(list, dict)
    training_cancel_requested = pyqtSignal()
    trained_voice_requested = pyqtSignal(str)
    trained_voice_chat_requested = pyqtSignal(str)
    save_requested = pyqtSignal(dict)
    save_agent_requested = pyqtSignal(dict)
    generate_image_requested = pyqtSignal(str)
    saved_images_requested = pyqtSignal()
    delete_images_requested = pyqtSignal()
    delete_saved_image_requested = pyqtSignal(str)
    saved_image_selected = pyqtSignal(str)
    stop_image_requested = pyqtSignal()
    save_image_requested = pyqtSignal(dict)
    choose_image_references_requested = pyqtSignal()
    image_compute_mode_requested = pyqtSignal(str)
    memory_action_requested = pyqtSignal(str, dict)
    activity_overview_requested = pyqtSignal()
    user_updates_requested = pyqtSignal()
    save_memory_requested = pyqtSignal(dict)
    save_avatar_requested = pyqtSignal(dict)
    character_state_changed = pyqtSignal(dict)
    legacy_requested = pyqtSignal()
    clear_requested = pyqtSignal()

    def __init__(self):
        super().__init__()
        self._platform_name = sys.platform
        ensure_fonts()
        self.setWindowTitle("Pandora Station")
        QApplication.setApplicationDisplayName("Pandora Station")
        self.resize(1430, 940)
        self.setMinimumSize(1050, 740)
        screen = self.screen() or QApplication.primaryScreen()
        if screen is not None:
            available = screen.availableGeometry()
            # Respect macOS menu-bar/Dock space and smaller laptop desktops.
            # Settings pages retain their own scrolling when space is limited.
            self.setMinimumSize(min(1050, max(760, available.width() - 32)),
                                min(740, max(560, available.height() - 32)))
            self.resize(min(1430, max(760, available.width() - 32)),
                        min(940, max(560, available.height() - 32)))
        self.setStyleSheet(STYLE)
        self._assistant = None
        self._samples = []
        self._training_selection = {}
        self._collection_initialised = False
        self._busy = False
        self._user_update_target = None
        self._activating_harley = False
        self._training_active = False
        self._active_trained_voice = ""
        self._live_session_active = False
        self.persona_sliders = {}
        self.voice_sliders = {}
        self._voice_labels = {}
        self._voice_value_labels = {}
        self._syncing_prompts = False
        self._omni_saved_live_tts = None
        self._omni_voice_control_states = {}
        self._agent_steering_status = {}
        self._image_status = {}
        self._image_busy = False
        self._generated_image_path = ""
        self._generated_image_viewer = None
        self._image_reference_paths = []
        self._character_state = {}
        self.avatar_widget = None
        self._avatar_commands = []
        self._avatar_speaking = False
        self._build()
        self.reflection_shortcut = QShortcut(QKeySequence('Ctrl+Shift+R'), self)
        self.reflection_shortcut.activated.connect(self._reflect_from_shortcut)
        self.microphone_shortcut = QShortcut(QKeySequence('Ctrl+Shift+M'), self)
        self.microphone_shortcut.activated.connect(self._microphone_from_shortcut)
        self.browser_shortcut = QShortcut(QKeySequence('Ctrl+Shift+B'), self)
        self.browser_shortcut.activated.connect(self._browser_from_shortcut)
        self._connect_prompt_editors()
        self._sync_voice_capabilities()
        self.set_models([
            {"id": "voxcpm2", "name": "VoxCPM2", "status": "Not configured", "note": "Default · voice design, style guidance and cloning"},
            {"id": "cosyvoice3", "name": "CosyVoice3", "status": "Not configured", "note": "Bi-streaming synthesis · multilingual voice cloning"},
            {"id": "qwen3_tts", "name": "Qwen3-TTS · 1.7B Base", "status": "Not configured", "note": "Reference-based voice cloning"},
            {"id": "zonos2", "name": "ZONOS2", "status": "Unavailable", "note": "Awaiting a verified public local runtime"},
            {"id": "kokoro", "name": "Kokoro · fast stock voice", "status": "Not configured", "note": "Small stock voice model · different timbre; no cloning or trained adapters"},
        ])
        self.set_busy(False)
        from .gui_help import apply_main_window_help
        apply_main_window_help(self)
        self.persona_name.textChanged.connect(self._sync_agent_identity)
        self._sync_agent_identity()
        self._apply_platform_capabilities()

    def _apply_platform_capabilities(self):
        if self._platform_name != 'darwin':
            return

        def unavailable(box, value, explanation):
            index = box.findData(value)
            if index < 0:
                return
            item = box.model().item(index)
            if item is not None:
                item.setEnabled(False)
            box.setItemData(index, explanation, Qt.ItemDataRole.ToolTipRole)

        # An explicit imported choice remains visible, never silently replaced
        # by another model/runtime. Fresh Mac defaults choose supported routes.
        for provider in ('native_steering', 'gemma_local', 'qwen3_omni'):
            unavailable(self.agent_provider, provider,
                'This provider is not packaged for macOS. Choose cached llama.cpp, Ollama or a local server.')
        for name in ('device', 'asr_device', 'kokoro_device'):
            unavailable(getattr(self, name), 'cuda', 'CUDA requires NVIDIA hardware. Use CPU on macOS.')
        reasoning = self.reasoning_gpu_device
        index = reasoning.findData('auto')
        if index >= 0:
            reasoning.setItemText(index, 'Automatic · Metal / CPU')
        reasoning.setToolTip('Native llama.cpp chooses available Metal acceleration. CPU disables GPU offload. External model servers manage their own hardware.')
        for index in range(reasoning.count()):
            value = reasoning.itemData(index)
            if value not in {'auto', 'cpu'}:
                unavailable(reasoning, value, 'This saved NVIDIA device is unavailable on macOS. Choose CPU or Automatic for native Metal.')
        for role in ('speech', 'image', 'studio'):
            box = getattr(self, role + '_gpu_device')
            index = box.findData('auto')
            if index >= 0:
                box.setItemText(index, 'Automatic · Metal / CPU' if role == 'image' else 'Automatic · CPU on macOS')
            for index in range(box.count()):
                value = box.itemData(index)
                if value not in {'auto', 'cpu'}:
                    unavailable(box, value, 'This saved NVIDIA device is unavailable on macOS. Choose CPU or Automatic.')
            box.setToolTip('Image compute selects native Metal on Apple Silicon or CPU. No NVIDIA device is used.' if role == 'image' else
                'CPU is supported for this role in the Mac package. Automatic selects its CPU route; the reasoning model can separately use native Metal.')
        mode = self.image_compute_mode
        if mode.findData('metal') < 0:
            mode.addItem('Metal · Apple Silicon', 'metal')
        for value in ('gpu_shared', 'gpu_image_priority'):
            unavailable(mode, value, 'This NVIDIA policy is unavailable on macOS. Select Automatic, CPU or Metal.')
        import platform
        silicon = platform.machine().lower() in {'arm64', 'aarch64'}
        if not silicon:
            unavailable(mode, 'metal', 'Metal image generation requires Apple Silicon and the native image runtime. Use CPU on Intel.')
        mode.setItemData(mode.findData('auto'), 'Use native Metal on Apple Silicon and CPU on Intel; requires the optional image runtime.', Qt.ItemDataRole.ToolTipRole)
        mode.setItemData(mode.findData('cpu'), 'Generate images on the CPU using the optional native image runtime.', Qt.ItemDataRole.ToolTipRole)
        if silicon:
            mode.setItemData(mode.findData('metal'), 'Use the native stable-diffusion.cpp Metal build on Apple Silicon; model files stay local.', Qt.ItemDataRole.ToolTipRole)
        mode.setToolTip(mode.currentData(Qt.ItemDataRole.ToolTipRole) or '')
        # The dedicated agent browser is not native Windows desktop control.
        # Keep browser navigation, monitoring and its in-app pause available.
        self.desktop_control_button.setToolTip('Open the dedicated Agent Browser monitor. Web access and allowed sites are in Settings → Connections. Use its Pause or Take control controls to stop agent interaction; a global stop shortcut depends on platform support.')

    def _sync_agent_identity(self, *_args):
        """Refresh presentation without changing saved keys or navigation routes."""
        name = self.persona_name.text().strip() or 'Agent'
        primary = self.nav_buttons[self.page_ids.index('harley')]
        primary.setText('◉   ' + name.replace('&', '&&'))
        primary.setAccessibleName(name)
        primary.setToolTip(f'{name} · conversation, avatar and live activity.')

    def _build(self):
        root = QWidget()
        root.setObjectName("root")
        self.setCentralWidget(root)
        outer = QHBoxLayout(root)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        rail = QFrame()
        rail.setObjectName("rail")
        rail.setFixedWidth(168)
        rail_layout = QVBoxLayout(rail)
        rail_layout.setContentsMargins(10, 24, 10, 18)
        rail_layout.setSpacing(8)
        brand = QWidget(); brand.setAccessibleName("Pandora Station")
        brand_layout = QVBoxLayout(brand); brand_layout.setContentsMargins(4, 0, 0, 0); brand_layout.setSpacing(0)
        brand_layout.addWidget(label("PANDORA", "brand"))
        brand_layout.addWidget(label("STATION", "brandStation"))
        rail_layout.addWidget(brand)
        rail_layout.addSpacing(22)
        self.page_ids = ('harley', 'samples', 'models', 'persona', 'agent', 'images', 'memory', 'kanban', 'settings')
        self.nav_buttons = [None] * len(self.page_ids)
        self.sidebar_order = ('harley', 'kanban', 'persona', 'agent', 'models', 'memory', 'images', 'settings')
        navigation = {
            'harley': ('◉   Agent', 'Conversation, avatar and live activity.'),
            'kanban': ('▥   Kanban', 'Basic: tasks, workflows and run records. Advanced: node editor, Harness controls, prompts and schemas. Import/export remains available above both views.'),
            'persona': ('◇   Persona Lab', 'Identity, personality and initialization prompts.'),
            'agent': ('◎   Agent Config', 'Reasoning models, providers and inference settings.'),
            'models': ('▦   Models', 'Cached models and optional downloads.'),
            'memory': ('▤   Memory', 'Knowledge, skills, recovery and project cleanup.'),
            'images': ('▧   Images', 'Generate images and browse saved work.'),
            'settings': ('⚙   Settings', 'Activity, web access, email, knowledge connections, agent profiles and workspace preferences.'),
        }
        for key in self.sidebar_order:
            index = self.page_ids.index(key)
            text, tip = navigation[key]
            nav = button(text, lambda checked=False, key=key: self._navigate(key), "nav")
            nav.setCheckable(True)
            nav.setAccessibleName(text.split('   ', 1)[-1])
            nav.setToolTip(tip)
            if index == 4:
                nav.setProperty("nextTurnPreference", True)
            rail_layout.addWidget(nav)
            self.nav_buttons[index] = nav
        rail_layout.addStretch()
        self.profile_status = label('Current profile', 'muted', True)
        self.profile_status.setTextFormat(Qt.TextFormat.PlainText)
        self.profile_status.setToolTip('Active agent data profile. Changing profiles takes effect on the next launch.')
        rail_layout.addWidget(self.profile_status)
        self.manage_agents_button = button('Manage agents…', self.agent_profiles_requested.emit, 'quiet')
        self.manage_agents_button.setToolTip('Create or switch agent profiles and manage private backups. The current agent continues until you close the application.')
        rail_layout.addWidget(self.manage_agents_button)
        outer.addWidget(rail)
        content = QVBoxLayout()
        content.setContentsMargins(0, 0, 0, 0)
        content.setSpacing(0)
        header = QFrame()
        header.setObjectName("header")
        header_rows = QVBoxLayout(header)
        header_rows.setContentsMargins(27, 11, 27, 11)
        header_rows.setSpacing(3)
        header_layout = QHBoxLayout()
        header_rows.addLayout(header_layout)
        header_layout.setSpacing(12)
        header_layout.addStretch(1)
        from .work_status_ui import TrialHoldStrip, WorkStatusStrip
        self.work_status_strip = WorkStatusStrip(compact=True)
        self.work_status_strip.actionRequested.connect(self._work_status_action)
        header_layout.addWidget(self.work_status_strip, 1)
        self.trial_hold_strip = TrialHoldStrip()
        content.addWidget(header)
        self.pages = QStackedWidget()
        self.pages.addWidget(self._studio())
        self.pages.addWidget(self._samples_page())
        self.pages.addWidget(self._models_page())
        self.pages.addWidget(self._lab_page())
        self.pages.addWidget(self._agent_page())
        self.pages.addWidget(self._images_page())
        self.user_updates_button = button('Queued updates…', self.user_updates_requested.emit, 'quiet')
        self.user_updates_button.setToolTip('Review pending prompts and updates, or dismiss ones you no longer need.')
        self.memory_panel = MemoryPanel(DEFAULTS, external_settings=True, updates_button=self.user_updates_button)
        self.memory_buffer_pool_mib = self.memory_panel.buffer_pool_mib
        self.memory_panel.action_requested.connect(self.memory_action_requested.emit)
        self.memory_panel.save_requested.connect(lambda: self.save_memory_requested.emit(self.settings()))
        self.pages.addWidget(self.memory_panel)
        from .kanban_ui import KanbanPanel
        self.kanban_panel = KanbanPanel()
        self.pages.addWidget(self.kanban_panel)
        self.pages.addWidget(self._settings_page())
        content.addWidget(self.pages, 1)
        footer_host = QWidget()
        footer = QHBoxLayout(footer_host)
        footer.setContentsMargins(27, 9, 27, 12)
        self.status_label = HeaderStatus("Ready")
        self.status_label.setObjectName('status')
        self.status_label.setTextFormat(Qt.TextFormat.PlainText)
        self.status_label.setToolTip("Choose a cached local model to begin.")
        self.tool_elapsed = HeaderStatus('')
        self.tool_elapsed.setAccessibleName('Running tool')
        self.tool_elapsed.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.tool_elapsed.setMaximumWidth(280)
        self.tool_elapsed.hide()
        self._status_activity = None
        self.status_activity_timer = QTimer(self)
        self.status_activity_timer.setInterval(1000)
        self.status_activity_timer.timeout.connect(self._refresh_status_activity)
        content.addWidget(footer_host)
        outer.addLayout(content, 1)

        in_studio = None

        def place_status(index):
            nonlocal in_studio
            # The strip still receives work events for Kanban and Code. Hide its
            # parent here so a new snapshot cannot reopen the studio header.
            studio = index == 0
            if studio == in_studio:
                return
            in_studio = studio
            header.setVisible(not studio)
            footer_host.setVisible(not studio)
            held = not self.trial_hold_strip.isHidden()
            if studio:
                self.studio_column.insertWidget(1, self.trial_hold_strip)
                self.studio_notices.insertWidget(0, self.status_label, 2)
                self.studio_notices.addWidget(self.tool_elapsed, 1)
            else:
                header_rows.addWidget(self.trial_hold_strip, alignment=Qt.AlignmentFlag.AlignRight)
                footer.addWidget(self.status_label, 1)
                footer.addWidget(self.tool_elapsed, 1)
            self.tool_elapsed.setVisible(bool(self.tool_elapsed.text()))
            self.trial_hold_strip.setVisible(held)
            self.status_label.show()

        self.pages.currentChanged.connect(place_status)
        place_status(self.pages.currentIndex())
        self._navigate(0)

    def _settings_page(self):
        from .settings_workspace_ui import SettingsWorkspace
        self.settings_workspace = SettingsWorkspace(self.memory_panel.reflection,
            self.agent_web_controls, self.project_websites_card)
        self.visual_monitor_auto = self.settings_workspace.visual_monitor_auto
        self.settings_workspace.save_requested.connect(lambda: self.save_workspace_requested.emit(self.settings()))
        self.settings_workspace.profiles_requested.connect(self.agent_profiles_requested.emit)
        self.settings_workspace.setup_requested.connect(self.installation_setup_requested.emit)
        self.settings_workspace.location_requested.connect(self._settings_location)
        self.memory_panel.settings_requested.connect(self.open_settings)
        # Original widgets keep their original signal and persistence bindings.
        self.persona_sections.add_card(self.personality_card, advanced=True)
        self.persona_sections.add_card(self.memory_panel.character_state_card, advanced=True)
        return self.settings_workspace

    def open_settings(self, category='activity', advanced=False):
        self._navigate('settings')
        self.settings_workspace.show_category(category, advanced)

    def _settings_location(self, key):
        if key == 'storage':
            self._navigate('memory')
            self.memory_panel.sections.reveal(self.memory_buffer_pool_mib)
        else:
            self._navigate(key)

    def _navigate(self, index):
        # Retain the old Avatar page route for local preview/desktop launchers.
        legacy_avatar = isinstance(index, int) and index == 7
        if isinstance(index, str):
            index = self.page_ids.index(index)
        if legacy_avatar:
            index = 0
        self.pages.setCurrentIndex(index)
        if legacy_avatar or (index == 0 and self.isVisible()):
            self._ensure_avatar()
        # Voice samples keeps its original full-size page under the agent workspace.
        active = self.page_ids.index('harley') if self.page_ids[index] == 'samples' else index
        for i, item in enumerate(self.nav_buttons):
            item.setChecked(i == active)
        if index == 5:
            self.saved_images_requested.emit()

    def showEvent(self, event):
        super().showEvent(event)
        # Settings are applied after construction. Defer WebEngine until the
        # actual window is shown, without loading models or opening the mic.
        QTimer.singleShot(0, self._ensure_visible_avatar)

    def _ensure_visible_avatar(self):
        if self.isVisible() and self.pages.currentIndex() == 0:
            self._ensure_avatar()

    def closeEvent(self, event):
        workspace = getattr(self, 'code_workspace_dialog', None)
        if workspace is not None and workspace.isVisible() and not workspace.close():
            event.ignore()
            return
        confirm = getattr(getattr(self, 'kanban_panel', None), 'confirm_close', None)
        if confirm and not getattr(self, '_harness_close_approved', False):
            reviewing = [True]
            def approved():
                self._harness_close_approved = True
                if not reviewing[0]:
                    self.close()
            confirm(approved)
            reviewing[0] = False
            if not getattr(self, '_harness_close_approved', False):
                event.ignore()
                return
        self.close_generated_image_viewer()
        if workspace is not None:
            workspace.shutdown_preview()
        super().closeEvent(event)

    def show_generated_image_fullscreen(self, path):
        """Show a successfully generated local image, even while minimized."""
        viewer = self._generated_image_viewer
        if viewer is None:
            viewer = GeneratedImageViewer()
            self._generated_image_viewer = viewer
            self.destroyed.connect(viewer.deleteLater)
        if not viewer.set_image_path(path):
            return False
        # Use Pandora's monitor while keeping the viewer a separate top-level
        # window; showing it must not restore or maximize the main workspace.
        if self.screen() is not None:
            viewer.setScreen(self.screen())
        viewer.showFullScreen()
        viewer.raise_()
        viewer.activateWindow()
        return True

    def close_generated_image_viewer(self):
        if self._generated_image_viewer is not None:
            self._generated_image_viewer.close()
        library = getattr(self, 'image_library_dialog', None)
        if library is not None:
            library.close()

    def _studio(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(18, 12, 14, 12)
        layout.setSpacing(12)
        self.harley_toolbar = StudioToolbar()
        self.harley_controls = self.harley_toolbar.row
        self.activate_harley_button = button("Activate", self.activate_harley_requested.emit, "primary")
        self.activate_harley_button.setToolTip(
            "Open the agent on the desktop, prepare cached conversation models, and enable idle self-assessment. "
            "Microphone capture is controlled separately.")
        # Preserve lifecycle hooks for existing controllers and shortcuts while
        # keeping duplicate lifecycle controls out of the main header.
        self.activate_harley_button.setParent(self.harley_toolbar)
        self.activate_harley_button.hide()
        # Keep the parked peer controller's attribute contract without exposing
        # its Mac-only controls in the local workspace UI.
        self.joint_work_button = button("Work together", self.joint_work_requested.emit, "quiet")
        self.joint_work_button.setParent(self.harley_toolbar)
        self.joint_work_button.setEnabled(False)
        self.joint_work_button.hide()
        self.vm_files_button = button("VM Files", self.open_vm_files, "quiet")
        self.vm_files_button.setToolTip("Browse saved files or open VM Apps for installed tools and running projects.")
        self.harley_toolbar.add_tool(self.vm_files_button, 'folder')
        self.code_workspace_button = button('Code', self.open_code_workspace, 'quiet')
        self.code_workspace_button.setToolTip('Follow agent edits, inspect source and tests, or join a live VM preview.')
        self.harley_toolbar.add_tool(self.code_workspace_button, 'code')
        self.visual_monitor_button = button('Monitor', self.visual_monitor_requested.emit, 'quiet')
        self.visual_monitor_button.setAccessibleName('Visual Monitor')
        self.visual_monitor_button.setToolTip('Visual Monitor · Watch a live preview or browse project images and earlier runs.')
        self.harley_toolbar.add_tool(self.visual_monitor_button, 'monitor')
        from .website_catalog import SITES
        self.status_page_button = button('Status Page', lambda: self.open_project_site('status'), 'quiet')
        self.status_page_button.setToolTip(SITES['status']['purpose'] +
            '\nOpen the local project site; use its Profile link for finished work. Nothing is published online.')
        self.harley_toolbar.add_tool(self.status_page_button, 'status_page')
        self.site_buttons = {'status': self.status_page_button}
        self.visual_trials_button = button("Trials", self.visual_trials_requested.emit, "quiet")
        self.visual_trials_button.setToolTip("Watch local visual-agent trials and compare cached models. Projects stay paused until you resume them.")
        self.harley_toolbar.add_tool(self.visual_trials_button, 'trials')
        self.improve_button = button('Improve', kind='quiet')
        self.improve_button.setToolTip('Review saved improvement experiments, reusable lessons and measured time. Opening this panel does not start work.')
        self.improve_button.setParent(self.harley_toolbar)
        self.improve_button.hide()
        self.deactivate_harley_button = button("Deactivate", self.deactivate_harley_requested.emit, "quiet")
        self.deactivate_harley_button.setToolTip("Save this session, stop the microphone and idle activity, unload local models, and close Pandora.")
        self.deactivate_harley_button.setParent(self.harley_toolbar)
        self.deactivate_harley_button.hide()
        self.desktop_control_button = button('Browser', kind='quiet')
        self.desktop_control_button.setCheckable(True)
        self.desktop_control_button.setToolTip('Open the dedicated Agent Browser monitor. Ctrl+Shift+B opens the same controls. Web access and autonomous interaction require their separate settings; Shift+Esc pauses browser actions.')
        self.desktop_control_button.toggled.connect(self.desktop_control_requested.emit)
        self.harley_toolbar.add_tool(self.desktop_control_button, 'browser')
        self.activation_status = HeaderStatus("Desktop hidden")
        self.activation_status.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.studio_splitter = QSplitter(Qt.Orientation.Horizontal)
        self.studio_splitter.setChildrenCollapsible(False)
        self.studio_splitter.setHandleWidth(8)
        self.conversation_splitter = QSplitter(Qt.Orientation.Vertical)
        self.conversation_splitter.setChildrenCollapsible(False)
        self.conversation_splitter.setHandleWidth(8)
        stage, stage_layout = panel()
        stage_layout.setContentsMargins(10, 10, 10, 10)
        self.avatar_status = label("Opening local character…", "muted", True)
        self.avatar_status.setTextFormat(Qt.TextFormat.PlainText)
        stage_layout.addWidget(self.avatar_status)
        self.avatar_host = QWidget()
        self.avatar_layout = QVBoxLayout(self.avatar_host)
        self.avatar_layout.setContentsMargins(0, 0, 0, 0)
        self.avatar_host.setMinimumHeight(150)
        stage_layout.addWidget(self.avatar_host, 1)
        self.reference_status = label("", "muted")
        self.reference_status.setParent(stage)
        self.reference_status.hide()
        self.conversation_splitter.addWidget(stage)
        conversation, conversation_layout = panel()
        conversation_layout.setContentsMargins(14, 12, 14, 12)
        conversation_layout.setSpacing(6)
        title_row = QHBoxLayout()
        self.listening_status = HeaderStatus('Microphone off')
        self.listening_status.setToolTip('Microphone status. Open Voice below to start or stop hands-free listening.')
        title_row.addWidget(self.listening_status, 1)
        self.metrics_label = HeaderStatus("First audio —   ·   Response —")
        self.metrics_label.setMinimumWidth(0)
        self.metrics_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.metrics_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        title_row.addWidget(self.metrics_label, 1)
        self.questions_button = button("Questions", self.questions_requested.emit, "quiet")
        self.questions_button.setToolTip("View the agent’s pending questions and answer one.")
        self.questions_button.setParent(conversation)
        self.questions_button.hide()
        conversation_layout.addLayout(title_row)
        self.generation_label = HeaderStatus('')
        self.generation_label.setTextFormat(Qt.TextFormat.PlainText)
        self.generation_label.setToolTip('Actual generation and tool progress. Token counts remain unknown until the local provider reports them; character counts are not tokens.')
        conversation_layout.addWidget(self.generation_label)
        self._generation_progress = None
        self.generation_timer = QTimer(self)
        self.generation_timer.setInterval(500)
        self.generation_timer.timeout.connect(self._refresh_generation_progress)
        self.chat_scroll = QScrollArea()
        self.chat_scroll.setWidgetResizable(True)
        self.chat_body = QWidget()
        self.chat_layout = QVBoxLayout(self.chat_body)
        self.chat_layout.setContentsMargins(0, 2, 0, 2)
        self.chat_layout.setSpacing(12)
        self.empty_chat = label("Start a conversation.", "muted", True)
        self.empty_chat.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.chat_layout.addWidget(self.empty_chat)
        self.chat_layout.addStretch()
        self.chat_scroll.setWidget(self.chat_body)
        self._pending_chat_text = None
        self._chat_stream_timer = QTimer(self)
        self._chat_stream_timer.setSingleShot(True)
        self._chat_stream_timer.setInterval(100)
        self._chat_stream_timer.timeout.connect(self._flush_chat_stream)
        self.chat_scroll.setMinimumHeight(36)
        conversation_layout.addWidget(self.chat_scroll, 1)
        # Secondary speech settings stay available without taking space from chat.
        from .kanban_ui import ActionFlow
        self.prompt_voice_panel = QScrollArea()
        self.prompt_voice_panel.setWidgetResizable(True)
        self.prompt_voice_panel.setMinimumHeight(0)
        self.prompt_voice_panel.setMaximumHeight(155)
        self.prompt_voice_panel.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.prompt_voice_panel.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        voice_body = QWidget()
        self.prompt_voice_panel.setWidget(voice_body)
        voice_layout = QVBoxLayout(voice_body)
        voice_layout.setContentsMargins(0, 4, 0, 4)
        voice_layout.setSpacing(6)
        voice_layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        live_controls = ActionFlow()
        self.live_session_button = button("Start hands-free", kind="quiet")
        self.live_session_button.setCheckable(True)
        self.live_session_button.setToolTip("Start/stop microphone capture (Ctrl+Shift+M). Listening continues while Pandora is minimized; Stop hands-free or Deactivate turns it off. Headphones reduce playback pickup; conservative playback rejection is not acoustic echo cancellation.")
        self.live_session_button.toggled.connect(self._request_live_session)
        live_controls.addWidget(self.live_session_button)
        self.interrupt_voice_button = button("Interrupt", self.speech_interrupt_requested.emit, "quiet")
        self.interrupt_voice_button.setToolTip("Stop the current spoken response without ending hands-free listening.")
        live_controls.addWidget(self.interrupt_voice_button)
        self.speech_muted = QCheckBox("Mute voice")
        self.speech_muted.toggled.connect(self.speech_muted_requested.emit)
        live_controls.addWidget(self.speech_muted)
        self.speech_models_enabled = QCheckBox("Speech models")
        self.speech_models_enabled.setChecked(True)
        self.speech_models_enabled.setToolTip("Enable ASR and TTS. Turning this off closes the microphone and unloads speech workers; cached voices and settings are retained.")
        self.speech_models_enabled.toggled.connect(self.speech_models_enabled_requested.emit)
        self.speech_models_enabled.toggled.connect(self._sync_speech_controls)
        live_controls.addWidget(self.speech_models_enabled)
        self.studio_live_tts_model = QComboBox()
        self.studio_live_tts_model.setMinimumWidth(0)
        self.studio_live_tts_model.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.studio_live_tts_model.addItem("Live voice: Kokoro · stock", "kokoro")
        self.studio_live_tts_model.addItem("Live voice: Studio · VoxCPM2", "studio")
        self.studio_live_tts_model.addItem('Live voice: Omni · native speech', 'omni')
        self.studio_live_tts_model.currentIndexChanged.connect(lambda: self._sync_live_voice_selection(self.studio_live_tts_model))
        voice_layout.addLayout(live_controls)
        voice_row = QHBoxLayout()
        voice_row.addWidget(label('Reply voice', 'muted'))
        voice_row.addWidget(self.studio_live_tts_model, 1)
        voice_layout.addLayout(voice_row)
        self.omni_voice_controls = QWidget()
        omni_voice_row = ActionFlow(self.omni_voice_controls)
        omni_voice_row.setContentsMargins(0, 0, 0, 0)
        self.omni_asr_backend = QComboBox()
        self.omni_asr_backend.setAccessibleName('Omni microphone backend')
        self.omni_asr_backend.addItem('Mic · Cached Whisper', 'whisper')
        self.omni_asr_backend.addItem('Mic · Native Omni', 'native')
        self.omni_asr_backend.setToolTip('Cached Whisper restores the previous local microphone transcription and speaker recognition on the speech GPU. Native Omni is optional and uses Thinker for audio. Changes apply to the next recording/turn; neither option downloads a model.')
        self.omni_asr_backend.setProperty('nextTurnPreference', True)
        self.omni_asr_backend.currentIndexChanged.connect(self._sync_live_voice_labels)
        omni_voice_row.addWidget(self.omni_asr_backend)
        self.omni_speaker = QComboBox()
        self.omni_speaker.setAccessibleName('Omni native voice')
        for name in ('Chelsie', 'Ethan', 'Aiden'):
            self.omni_speaker.addItem(name, name)
        self.omni_speaker.setToolTip('Native Omni preset voice. This selects the speaker identity; it does not clone reference audio. Changes apply to the next spoken response.')
        self.omni_speech_style = QComboBox()
        self.omni_speech_style.setAccessibleName('Omni speech delivery')
        for title, value in (('Auto · follow mood (experimental)', 'auto'), ('Neutral', 'neutral'),
                             ('Warm', 'warm'), ('Cheerful', 'cheerful'), ('Calm', 'calm'),
                             ('Serious', 'serious'), ('Gentle', 'gentle')):
            self.omni_speech_style.addItem(title, value)
        self.omni_speech_style.setToolTip('Experimental delivery guidance in the speech request, not a native pitch or emotion parameter. Auto derives guidance deterministically from current character state; it never randomly changes the speaker. Audible effects need a local audition.')
        self.omni_speaker.setProperty('nextTurnPreference', True)
        self.omni_speech_style.setProperty('nextTurnPreference', True)
        self.omni_speaker.currentIndexChanged.connect(self._sync_live_voice_labels)
        omni_voice_row.addWidget(self.omni_speaker)
        omni_voice_row.addWidget(self.omni_speech_style)
        self.omni_voice_controls.hide()
        voice_layout.addWidget(self.omni_voice_controls)
        conversation_layout.addWidget(self.prompt_voice_panel)
        self.prompt_voice_panel.hide()
        self.prompt = QTextEdit()
        self.prompt.setPlaceholderText("Message your agent…")
        self.prompt.setAccessibleName('Message to agent')
        self.prompt.setToolTip('Write a message, then Send. Enter adds a new line. Attachments below travel with the next message.')
        self.prompt.setFixedHeight(72)
        self.prompt.textChanged.connect(self._sync_send_button)
        conversation_layout.addWidget(self.prompt)
        self.user_update_status = HeaderStatus('')
        self.user_update_status.setAccessibleName('Queued update status')
        self.user_update_status.setTextFormat(Qt.TextFormat.PlainText)
        self.user_update_status.hide()
        conversation_layout.addWidget(self.user_update_status)
        controls = QHBoxLayout()
        self.record_button = button("Record", self.record_requested.emit, "quiet")
        self.record_button.setToolTip('Record one microphone turn for transcription. Review the text, then Send.')
        self.stop_button = button("Stop", self.stop_requested.emit, "quiet")
        self.stop_button.setToolTip('Stop the current recording or response through the existing session controls.')
        self.send_button = button("Send  ↗", self._send, "primary")
        self.send_button.setToolTip('Send this message and its attachments to the agent.')
        self._chat_image_paths = []
        self._chat_file_paths = []
        self.attach_button = button('Attach', kind='quiet')
        self.attach_button.setToolTip('Attach an image or file, or analyze a file privately.')
        attachments = QMenu(self.attach_button)
        attachments.setToolTipsVisible(True)
        self.attach_button.setMenu(attachments)
        self.attach_image_action = attachments.addAction('Image…', self._attach_chat_images)
        self.attach_image_action.setToolTip('Attach up to two PNG, JPEG or WebP images for local vision.')
        self.attach_file_action = attachments.addAction('File…', self._attach_chat_files)
        self.attach_file_action.setToolTip('Attach documents, CAD files or archives for use in the workspace.')
        attachments.addSeparator()
        self.think_about_file_action = attachments.addAction('Analyze file privately…', self._think_about_file)
        self.think_about_file_action.setToolTip('Analyze files in a temporary private session. This does not attach them to ordinary chat or import them into the VM.')
        self.clear_attachment_button = button('×', self._clear_chat_images, 'quiet')
        self.clear_attachment_button.setToolTip('Remove attachments from this prompt')
        self.clear_attachment_button.setAccessibleName('Remove prompt attachments')
        self.clear_attachment_button.hide()
        self.prompt_voice_toggle = button('Voice', kind='quiet')
        self.prompt_voice_toggle.setCheckable(True)
        self.prompt_voice_toggle.setToolTip('Show or hide hands-free, playback and speech-model options. '
            'Closing this panel does not stop listening; microphone status stays above the conversation.')
        self.prompt_voice_toggle.toggled.connect(self.prompt_voice_panel.setVisible)
        self.chat_menu_button = button('Chat', kind='quiet')
        self.chat_menu_button.setToolTip('Clear visible chat or review recent response issues.')
        chat_menu = QMenu(self.chat_menu_button)
        chat_menu.setToolTipsVisible(True)
        self.chat_menu_button.setMenu(chat_menu)
        retry = chat_menu.addAction('Retry response', self.work_status_strip.action.click)
        details = chat_menu.addAction('Rejection details…', self.work_status_strip.details.click)
        chat_menu.addSeparator()
        self.clear_chat_action = chat_menu.addAction('Clear visible chat', self.clear_requested.emit)
        self.clear_chat_action.setToolTip('Clears this display only. Memory, queued tasks and ongoing work continue.')

        def show_chat_actions():
            strip = self.work_status_strip
            retry.setVisible(strip.snapshot.get('action') == 'retry' and not strip.action.isHidden())
            details.setVisible(not strip.details.isHidden())

        chat_menu.aboutToShow.connect(show_chat_actions)
        for menu_button in (self.attach_button, self.chat_menu_button):
            menu_button.setStyleSheet(
                'QPushButton::menu-indicator { subcontrol-origin: padding; '
                'subcontrol-position: center right; right: 5px; width: 9px; height: 9px; }')
        self.prompt_actions = QWidget()
        action_flow = ActionFlow(self.prompt_actions)
        for control in (self.attach_button, self.clear_attachment_button, self.record_button,
                        self.prompt_voice_toggle, self.chat_menu_button):
            control.setProperty('headerAction', True)
            action_flow.addWidget(control)
        for control in (self.live_session_button, self.interrupt_voice_button, self.stop_button,
                        self.send_button):
            control.setProperty('headerAction', True)
        controls.addWidget(self.prompt_actions, 1)
        controls.addWidget(self.stop_button)
        controls.addWidget(self.send_button)
        conversation_layout.addLayout(controls)
        self.prompt_panel = conversation
        self.harley_details = QTabWidget()
        self.harley_details.setDocumentMode(True)
        self.harley_details.addTab(conversation, "Prompt")
        self.harley_details.setTabToolTip(0, "Conversation, attachments and microphone controls. Clearing chat does not clear memory or work.")
        from .activity_overview_ui import ActivityOverview
        self.activity_overview = ActivityOverview()
        self.activity_overview.refresh_requested.connect(self.activity_overview_requested)
        self.activity_overview.questions_requested.connect(self.questions_requested)
        self.harley_details.addTab(self.activity_overview, "Agenda")
        self.harley_details.tabBar().setStyleSheet("QTabBar::tab { padding: 8px 12px; }")
        from .state_dashboard import StateDashboard
        self.state_dashboard = StateDashboard()
        self.harley_details.addTab(self.state_dashboard, "State")
        inspector = QScrollArea()
        inspector.setWidgetResizable(True)
        inspector.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        inspector.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        inspector.setMinimumWidth(295)
        inspector_body, inspector_layout = panel()
        inspector_layout.setSpacing(10)
        voice_header = QHBoxLayout()
        self.voice_badge = label("Audition · VoxCPM2", "tag", True)
        voice_header.addWidget(self.voice_badge, 1)
        self.voice_samples_button = button("♫   Voice samples", lambda: self._navigate("samples"), "quiet")
        self.voice_samples_button.setAccessibleName("Voice samples")
        self.nav_buttons[self.page_ids.index("samples")] = self.voice_samples_button
        voice_header.addWidget(self.voice_samples_button)
        inspector_layout.addLayout(voice_header)
        self.canvas = AcousticCanvas()
        self.canvas.setFixedHeight(120)
        inspector_layout.addWidget(self.canvas)
        inspector_layout.addWidget(label("Persona & voice", "section"))
        self.persona_name = QLineEdit(DEFAULTS.get('persona_name', 'Agent'))
        self.user_title = QLineEdit("User")
        self.traits = QTextEdit("Helpful, clear, thoughtful and lightly playful. Prioritize accuracy and useful verified results.")
        self.traits.setFixedHeight(85)
        self.voice_description = QTextEdit("Use the selected stock voice with clear natural delivery.")
        self.voice_description.setFixedHeight(67)
        self.tts_model = QComboBox()
        for title, key in (("Kokoro · stock voice", "kokoro"), ("VoxCPM2", "voxcpm2"), ("CosyVoice3", "cosyvoice3"), ("Qwen3-TTS · Base", "qwen3_tts"), ("ZONOS2 · unavailable", "zonos2")):
            self.tts_model.addItem(title, key)
        self.tts_model.currentIndexChanged.connect(self._sync_voice_capabilities)
        self.kokoro_voice = QComboBox()
        for voice_id in ("af_heart", "af_bella", "af_nicole", "af_sarah", "af_sky"):
            self.kokoro_voice.addItem(voice_id.removeprefix("af_").title() + " · stock feminine", voice_id)
        self.kokoro_voice.setToolTip("Kokoro stock voice; this does not clone a reference or apply a trained VoxCPM voice.")
        self.kokoro_voice.currentIndexChanged.connect(self._sync_live_voice_labels)
        self.agent_model = QComboBox()
        self.agent_model.addItem("No model found for this provider", "")
        self.device = QComboBox()
        self.device.addItem("CPU · compatibility", "cpu")
        self.device.addItem("CUDA · GPU", "cuda")
        self.device.currentIndexChanged.connect(self._sync_studio_performance_controls)
        self.reference_path = QLineEdit()
        self.reference_path.setPlaceholderText("Local reference audio path")
        self.reference_path.textChanged.connect(lambda value: self.reference_status.setText("Reference selected" if value.strip() else "Voice awaiting reference"))
        self.reference_path.textChanged.connect(self._sync_live_voice_labels)
        self.reference_text = QLineEdit()
        self.reference_text.setPlaceholderText("Exact words in the reference clip")
        for name, widget in (("Persona name", self.persona_name), ("Call me", self.user_title), ("Personality traits", self.traits), ("Voice direction", self.voice_description), ("Speech model", self.tts_model), ("Kokoro voice", self.kokoro_voice), ("Agent model", self.agent_model), ("Compute device", self.device), ("Reference audio", self.reference_path), ("Reference transcript", self.reference_text)):
            inspector_layout.addWidget(label(name, "muted"))
            widget.setAccessibleName(name)
            inspector_layout.addWidget(widget)
        self.traits.setToolTip("Used to build the generated system prompt. Bypassed when an exact system prompt is enabled in Persona lab.")
        self.voice_description.setToolTip("Used to build the generated voice instruction for supported speech models. Bypassed when an exact TTS instruction is enabled.")
        self.reference_path.setToolTip("Local audio conditions voice cloning for supported models. Select clips in Voice samples to train an adapter.")
        self.reference_text.setToolTip("Exact words spoken in the reference recording; required by some voice-cloning models.")
        self.live_speak = QCheckBox("Speak agent responses")
        self.live_speak.setChecked(True)
        inspector_layout.addWidget(self.live_speak)
        inspector_layout.addWidget(button("Save settings", lambda: self.save_requested.emit(self.settings()), "quiet"))
        inspector_layout.addWidget(button("Edit initialization prompts →", self._show_prompt_editor, "quiet"))
        inspector_layout.addSpacing(5)
        inspector_layout.addWidget(label("VOICE AUDITION", "eyebrow"))
        self.selected_reference_label = label("Choose a reference in Voice samples.", "muted", True)
        self.selected_reference_label.setToolTip("Preview auditions a single reference. For fine-tuning, check clips in Voice samples and choose Train Voice.")
        self.selected_reference_label.setTextFormat(Qt.TextFormat.PlainText)
        inspector_layout.addWidget(self.selected_reference_label)
        inspector_layout.addWidget(label("Trained voice profile", "muted"))
        self.trained_voice_combo = QComboBox()
        self.trained_voice_combo.addItem("Base voice · no trained adapter", "")
        inspector_layout.addWidget(self.trained_voice_combo)
        self.use_trained_voice_button = button("Use trained voice", lambda: self.trained_voice_requested.emit(self.trained_voice_combo.currentData() or ""), "quiet")
        inspector_layout.addWidget(self.use_trained_voice_button)
        self.test_trained_chat_button = button("Test trained voice in chat", lambda: self.trained_voice_chat_requested.emit(self.trained_voice_combo.currentData() or ""), "quiet")
        self.test_trained_chat_button.setToolTip("Explicitly use this trained Studio voice for spoken replies. It may be slower than the fast stock live voice.")
        self.test_trained_chat_button.setEnabled(False)
        self.trained_voice_combo.currentIndexChanged.connect(self._sync_speech_controls)
        inspector_layout.addWidget(self.test_trained_chat_button)
        self.preview_text = QLineEdit("Hello. This is a preview of the selected voice.")
        self.preview_text.setAccessibleName("Voice audition text")
        self.preview_text.setToolTip("Text spoken when you click Preview voice. This does not start training.")
        inspector_layout.addWidget(self.preview_text)
        self.preview_button = button("▷  Preview voice", self._preview)
        inspector_layout.addWidget(self.preview_button)
        self.warmup_button = button("Warm voice now", self.warmup_requested.emit, "quiet")
        self.warmup_button.setToolTip("Load the cached voice model now. This does not start the microphone or play speech.")
        inspector_layout.addWidget(self.warmup_button)
        inspector_layout.addStretch()
        inspector.setWidget(inspector_body)
        self.inspector_scroll = inspector
        self.harley_details.addTab(inspector, "Voice")
        self.harley_details.insertTab(2, self._avatar_controls_page(), "Character")
        self.harley_details.setCurrentIndex(0)
        self.conversation_splitter.addWidget(self.harley_details)
        self.conversation_splitter.setStretchFactor(0, 1)
        self.conversation_splitter.setStretchFactor(1, 2)
        self.conversation_splitter.setSizes([240, 500])
        left = QWidget()
        self.studio_column = QVBoxLayout(left)
        self.studio_column.setContentsMargins(0, 0, 0, 0)
        self.studio_column.setSpacing(8)
        self.studio_column.addWidget(self.conversation_splitter, 1)
        self.studio_column.addWidget(self.harley_toolbar)
        notices = QWidget()
        self.studio_notices = QHBoxLayout(notices)
        self.studio_notices.setContentsMargins(3, 0, 3, 0)
        self.studio_notices.addWidget(self.activation_status, 1)
        notices.setFixedHeight(self.activation_status.fontMetrics().height() + 3)
        self.studio_column.addWidget(notices)
        self.studio_splitter.addWidget(left)
        from .generation_rain import GenerationRain
        self.generation_rain = GenerationRain(floating=False)
        self.studio_splitter.addWidget(self.generation_rain)
        self.studio_splitter.setStretchFactor(0, 6)
        self.studio_splitter.setStretchFactor(1, 5)
        self.studio_splitter.setSizes([760, 640])
        layout.addWidget(self.studio_splitter, 1)
        return page

    def set_activity_overview(self, snapshot):
        self.activity_overview.set_snapshot(snapshot)

    def set_work_status(self, snapshot):
        """Retain work outcome until the next explicit lifecycle summary."""
        previous_task = self.work_status_strip.snapshot.get('task_id')
        if self.work_status_strip.set_snapshot(snapshot):
            self._sync_code_status()
            task = self.work_status_strip.snapshot.get('task_id')
            if task and task != previous_task and self.kanban_panel.isVisible():
                self.kanban_panel.requested.emit('task_changed', {})

    def _sync_code_status(self):
        dialog = getattr(self, 'code_workspace_dialog', None)
        if dialog is None:
            return
        from PyQt6 import sip
        if sip.isdeleted(dialog):
            return
        status = self.work_status_strip.snapshot
        state = {'working': 'working', 'retrying': 'retrying', 'error': 'blocked',
                 'paused': 'paused', 'waiting': 'waiting'}.get(status.get('state'), 'idle')
        detail = ' '.join(filter(None, (status.get('summary'), status.get('next_step'))))
        dialog.agent_status(state, detail)
        dialog.set_retry_available(status.get('action') == 'retry')

    def _work_status_action(self, action):
        if action == 'retry':
            self.retry_chat_requested.emit()
        elif action == 'activity':
            self.open_settings('activity')
        elif action == 'kanban':
            if hasattr(self, 'kanban_panel'):
                self.kanban_panel.open_task(self.work_status_strip.snapshot.get('task_id', ''))
            self._settings_location('kanban')
        elif action == 'prompt':
            self._navigate(0)
            self.harley_details.setCurrentWidget(self.prompt_panel)
            self.prompt.setFocus()

    def activity_overview_visible(self):
        return self.isVisible() and not self.isMinimized() and self.activity_overview.isVisible()

    def _show_voice_controls(self):
        self._navigate("harley")
        self.harley_details.setCurrentWidget(self.inspector_scroll)

    def _samples_page(self):
        from .settings_sections import SettingsSections
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(27, 24, 27, 7)
        layout.setSpacing(18)
        heading = QHBoxLayout()
        self.samples_return_button = button("← Voice", self._show_voice_controls, "quiet")
        self.samples_return_button.setToolTip("Return to the Voice tab without starting playback or training.")
        heading.addWidget(self.samples_return_button)
        heading.addWidget(section("Voice samples"), 1)
        self.save_samples_button = button("Save settings", lambda: self.save_requested.emit(self.settings()), "primary")
        self.save_samples_button.setToolTip("Save the voice source label and checked training selection with your user settings. Imported clips are saved by the import operation; saving settings does not start training.")
        heading.addWidget(self.save_samples_button)
        layout.addLayout(heading)
        self.sample_sections = SettingsSections()
        self.sample_sections.tabs.setTabToolTip(0, "Import audio, browse clips, listen, edit transcripts and select a voice reference.")
        self.sample_sections.tabs.setTabToolTip(1, "Configure sample collection, train from checked clips and manage the library. Switching tabs preserves selections.")
        self.samples_scroll = self.sample_sections.basic_scroll
        library_card, library_layout = panel()
        row = QHBoxLayout()
        row.addWidget(label("Sample library", "section"), 1)
        self.sample_count = label("0 clips  ·  0.0 seconds", "tag")
        self.sample_count.setToolTip("Number and combined duration of clips in the library. A training selection accepts up to 20 clips, at least 8 seconds each and at most 200 seconds total.")
        row.addWidget(self.sample_count)
        library_layout.addLayout(row)
        library_actions = QHBoxLayout()
        self.import_sample_button = button("Import audio…", self.import_sample_requested.emit, "primary")
        self.import_sample_button.setToolTip("Choose a local recording to add to the library. The voice source label in Advanced is used for labeling; importing does not start training.")
        self.sample_collection_button = button("Collection…", lambda: self.sample_sections.reveal(collection_card), "quiet")
        self.sample_collection_button.setToolTip("Open Advanced to name the voice source, search for samples or import from a YouTube URL. Opening the view makes no network request.")
        self.sample_training_button = button("Training…", lambda: self.sample_sections.reveal(training_card), "quiet")
        self.sample_training_button.setToolTip("Open Advanced training controls for the clips checked in the Train column. A highlighted row alone is not a training selection.")
        for action in (self.import_sample_button, self.sample_collection_button, self.sample_training_button):
            library_actions.addWidget(action)
        library_actions.addStretch()
        library_layout.addLayout(library_actions)

        training_card, training_layout = panel()
        training_layout.addWidget(label("Voice training", "section"))
        self.training_selection_label = label("0 checked clips · 0.0 seconds", "muted", True)
        self.training_selection_label.setToolTip("Totals for the checked training clips. Readiness includes clip duration and cached audio; missing transcripts are generated locally when training begins.")
        training_layout.addWidget(self.training_selection_label)
        training_actions = QHBoxLayout()
        choose_training = button("Choose clips…", lambda: self.sample_sections.reveal(library_card), "quiet")
        choose_training.setToolTip("Return to Basic and check the Train boxes beside the clips to use. Existing checks are retained.")
        training_actions.addWidget(choose_training)
        self.clear_training_button = button("Clear checks", self.clear_training_selection, "quiet")
        training_actions.addWidget(self.clear_training_button)
        training_actions.addStretch()
        self.train_voice_button = button("Train voice…", self._open_training_dialog, "primary")
        self.train_voice_button.setToolTip("Review the checked clips and configure profile name, voice mix, steps and device before starting local training. Missing transcripts are generated automatically; listening and transcript editing are optional.")
        training_actions.addWidget(self.train_voice_button)
        training_layout.addLayout(training_actions)
        self.sample_sections.add_card(training_card, advanced=True)

        collection_card, collection_layout = panel()
        collection_heading = QHBoxLayout()
        collection_heading.addWidget(label("Collection", "section"), 1)
        self.sample_tools_button = button("Show tools", kind="quiet")
        self.sample_tools_button.setCheckable(True)
        self.sample_tools_button.setChecked(True)
        collection_heading.addWidget(self.sample_tools_button)
        collection_layout.addLayout(collection_heading)
        self.sample_collection_tools = QWidget()
        tools_layout = QVBoxLayout(self.sample_collection_tools)
        tools_layout.setContentsMargins(0, 0, 0, 0)
        tools_layout.setSpacing(12)
        self.sample_tools_button.toggled.connect(self.sample_collection_tools.setVisible)
        tools_layout.addWidget(label("Voice source", "muted"))
        options = QHBoxLayout()
        self.portrayal = QComboBox()
        self.portrayal.setEditable(True)
        self.portrayal.addItem("Custom voice")
        self.portrayal.setAccessibleName("Voice source")
        self.portrayal.setToolTip("Name or describe the voice source used for imported-sample labeling and optional online search. Keep one speaker's recordings together for a consistent reference. Save settings to retain this label.")
        options.addWidget(self.portrayal, 1)
        self.sample_search_button = button("Search samples", self.search_samples_requested.emit)
        self.sample_search_button.setToolTip("Run the existing online sample search using the voice source above. This uses the internet; the source label alone does not start a search.")
        options.addWidget(self.sample_search_button)
        tools_layout.addLayout(options)
        self.sample_youtube_button = button("YouTube URL…", self.youtube_import_requested.emit, "quiet")
        self.sample_youtube_button.setToolTip("Open the existing URL import dialog to choose an online video and the audio excerpt to keep locally. This uses the internet.")
        tools_layout.addWidget(self.sample_youtube_button, alignment=Qt.AlignmentFlag.AlignLeft)
        collection_layout.addWidget(self.sample_collection_tools)
        self.sample_sections.add_card(collection_card, advanced=True)

        self.samples_table = QTableWidget(0, 6)
        self.samples_table.setAccessibleName("Voice sample library")
        self.samples_table.setToolTip("Select a row for listening, transcript editing or use as a reference. Check Train to include a clip in a training selection; highlighting alone does not check it. Hover over cells for full source and transcript details.")
        self.samples_table.setHorizontalHeaderLabels(["Train", "Clip", "Duration", "Preparation", "Source", "Transcript"])
        self.samples_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.samples_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.samples_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.samples_table.setAlternatingRowColors(True)
        self.samples_table.verticalHeader().hide()
        self.samples_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.samples_table.horizontalHeader().setSectionResizeMode(4, QHeaderView.ResizeMode.Stretch)
        self.samples_table.horizontalHeader().setSectionResizeMode(5, QHeaderView.ResizeMode.Stretch)
        self.samples_table.setColumnWidth(0, 60)
        self.samples_table.setColumnWidth(2, 85)
        self.samples_table.setColumnWidth(3, 195)
        self.samples_table.setMinimumHeight(240)
        self.samples_table.setMaximumHeight(420)
        self.samples_table.itemSelectionChanged.connect(self._show_sample_details)
        self.samples_table.itemChanged.connect(self._training_check_changed)
        library_layout.addWidget(self.samples_table, 1)
        actions = QHBoxLayout()
        self.listen_sample_button = button("Listen", lambda: self._sample_action(self.sample_play_requested))
        self.listen_sample_button.setToolTip("Play the highlighted original recording. This does not generate speech or select clips for training.")
        actions.addWidget(self.listen_sample_button)
        self.edit_sample_transcript_button = button("Edit transcript", lambda: self._sample_action(self.sample_transcript_requested))
        self.edit_sample_transcript_button.setToolTip("Edit the words spoken in the highlighted clip using the existing transcript editor. Accurate text can help local voice training.")
        actions.addWidget(self.edit_sample_transcript_button)
        actions.addStretch()
        self.use_reference_button = button("Use reference", lambda: self._sample_action(self.sample_use_requested), "primary")
        self.use_reference_button.setToolTip("Choose this clip and open the main workspace’s Voice tab. Click Preview voice there to generate an audition; no model training.")
        actions.addWidget(self.use_reference_button)
        library_layout.addLayout(actions)
        self.sample_details = QTextEdit()
        self.sample_details.setReadOnly(True)
        self.sample_details.setAcceptRichText(False)
        self.sample_details.setFixedHeight(92)
        self.sample_details.setPlainText("Select a clip to inspect its source and duration, or check clips for training.")
        library_layout.addWidget(self.sample_details)
        self.sample_sections.add_card(library_card)

        cleanup_card, cleanup_layout = panel()
        cleanup_layout.addWidget(label("Library cleanup", "section"))
        self.sample_selection_label = label("No clip selected", "muted", True)
        self.sample_selection_label.setTextFormat(Qt.TextFormat.PlainText)
        self.sample_selection_label.setToolTip("The highlighted library row, independent of the Train checkboxes. Only this clip is passed to Remove clip.")
        cleanup_layout.addWidget(self.sample_selection_label)
        cleanup_actions = QHBoxLayout()
        choose_clip = button("Choose clip…", lambda: self.sample_sections.reveal(library_card), "quiet")
        choose_clip.setToolTip("Return to Basic and highlight the clip to inspect or remove. No files are changed by navigation.")
        cleanup_actions.addWidget(choose_clip)
        self.remove_sample_button = button("Remove clip", lambda: self._sample_action(self.sample_remove_requested), "quiet")
        self.remove_sample_button.setToolTip("Remove the highlighted clip using the existing library removal action. This is separate from clearing training checkboxes.")
        cleanup_actions.addWidget(self.remove_sample_button)
        cleanup_actions.addStretch()
        cleanup_layout.addLayout(cleanup_actions)
        self.sample_sections.add_card(cleanup_card, advanced=True)
        layout.addWidget(self.sample_sections, 1)

        # Keep a real training job's status and cancellation visible on both tabs.
        self.training_progress_panel = QWidget()
        progress_layout = QVBoxLayout(self.training_progress_panel)
        progress_layout.setContentsMargins(0, 0, 0, 0)
        progress_layout.setSpacing(6)
        progress_row = QHBoxLayout()
        self.training_progress_label = label("", "muted", True)
        progress_row.addWidget(self.training_progress_label, 1)
        self.training_cancel_button = button("Stop training", self.training_cancel_requested.emit, "quiet")
        self.training_cancel_button.setEnabled(False)
        progress_row.addWidget(self.training_cancel_button)
        progress_layout.addLayout(progress_row)
        self.training_progress_bar = QProgressBar()
        self.training_progress_bar.setRange(0, 1)
        self.training_progress_bar.setValue(0)
        self.training_progress_bar.hide()
        progress_layout.addWidget(self.training_progress_bar)
        self.training_progress_panel.hide()
        layout.addWidget(self.training_progress_panel)
        return page

    def _models_page(self):
        from .settings_sections import SettingsSections
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(27, 24, 27, 7)
        layout.setSpacing(18)
        heading = QHBoxLayout()
        heading.addWidget(section("Models"), 1)
        self.installation_setup_button = button("Setup…", self.installation_setup_requested.emit, "quiet")
        self.installation_setup_button.setToolTip(
            "Review detected hardware, recommended downloads, optional speech and workspace settings. Downloads require your approval.")
        heading.addWidget(self.installation_setup_button)
        heading.addWidget(button("↻  Refresh local models", self.refresh_requested.emit, "quiet"))
        layout.addLayout(heading)
        heading.itemAt(0).widget().setToolTip("Downloads happen only when explicitly requested. Cached models load offline. Missing or incomplete files produce an error instead of a background download.")
        self.models_sections = SettingsSections()
        self.models_scroll = self.models_sections.basic_scroll
        self.settings_scroll = self.models_sections.advanced_scroll
        layout.addWidget(self.models_sections, 1)
        body = QWidget()
        self.model_cards = QVBoxLayout(body)
        self.model_cards.setContentsMargins(0, 0, 0, 0)
        self.model_cards.setSpacing(13)
        self.model_cards.addStretch()
        advanced, advanced_layout = panel()
        advanced_layout.addWidget(label("Recognition & speakers", "section"))
        agent_fields = QVBoxLayout()
        voice_runtime, voice_fields = panel()
        voice_fields.addWidget(label("Runtime paths", "section"))
        agent_fields.setAlignment(Qt.AlignmentFlag.AlignTop)
        voice_fields.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.agent_provider = QComboBox()
        self.agent_provider.addItem("Ollama · local", "ollama")
        self.agent_provider.addItem("Local GGUF models", "llama_cached")
        self.agent_provider.setItemData(1, "Pandora-managed cached models. Choose a compatible llama.cpp or Strata runtime in Agent Config → Advanced. Listing files never loads or downloads a model.", Qt.ItemDataRole.ToolTipRole)
        self.agent_provider.addItem("llama.cpp · external server", "llama_cpp")
        self.agent_provider.addItem("Native steering · local", "native_steering")
        self.agent_provider.addItem('Gemma 4 E2B · local vision', 'gemma_local')
        from .omni_profile import PROVIDER as OMNI_PROVIDER, PROFILE_NOTE
        self.agent_provider.addItem('Qwen3-Omni · local', OMNI_PROVIDER)
        self.agent_provider.setItemData(self.agent_provider.count() - 1, PROFILE_NOTE, Qt.ItemDataRole.ToolTipRole)
        self.enable_thinking = QCheckBox("Enable reasoning")
        self.enable_thinking.setProperty("nextTurnPreference", True)
        self.enable_thinking.setToolTip("Allow reasoning before a reply. Changes apply to the next turn and can increase response time. Dory loops are set separately in Advanced.")
        self.enable_thinking.setChecked(DEFAULTS['enable_thinking'])
        # The checkbox also serves as Dory's reasoning switch at fixed depth.
        self._agent_reasoning_effort = DEFAULTS['agent_reasoning_effort']
        self.agent_reasoning_level_label = label('Reasoning level', 'muted')
        self.agent_reasoning_level = QComboBox()
        self.agent_reasoning_level.setProperty('nextTurnPreference', True)
        for text, value in (('OFF', 'off'), ('LOW', 'low'), ('HIGH', 'high'), ('XHIGH', 'xhigh')):
            self.agent_reasoning_level.addItem(text, value)
        self.agent_reasoning_level.setToolTip('OFF answers without extended reasoning. LOW, HIGH and XHIGH set the Qwen4 reasoning level. '
            'With Dory loops on Auto, LOW uses two loops and HIGH or XHIGH use four. Other models treat any level as on. '
            'Applies on the next turn. Higher levels can increase response time.')
        self.agent_reasoning_level.currentIndexChanged.connect(self._select_reasoning_level)
        self.enable_thinking.toggled.connect(lambda _checked: self._sync_reasoning_level())
        self._sync_reasoning_level()
        self.agent_cpu = QCheckBox("Run Ollama on CPU")
        self.agent_cpu.setToolTip("Run Ollama inference on the CPU, leaving GPU memory available for other model roles.")
        self.agent_cpu.setChecked(False)
        self.ollama_endpoint = QLineEdit("http://127.0.0.1:11434")
        self.llama_endpoint = QLineEdit("http://127.0.0.1:8080")
        self.tts_python = QLineEdit(sys.executable)
        self.tts_python.setToolTip("Python executable with the local speech-model dependencies installed.")
        self.cosyvoice_repo = QLineEdit()
        self.cosyvoice_repo.setPlaceholderText("Path to local CosyVoice source checkout")
        self.asr_path = QLineEdit()
        self.asr_path.setPlaceholderText("Path to cached faster-whisper model")
        self.asr_device = QComboBox()
        self.asr_device.addItem("CPU", "cpu")
        self.asr_device.addItem("Speech device · CUDA", "cuda")
        self.asr_device.setToolTip("CUDA uses the Speech device selected in Agent Config → Advanced. A compatible NVIDIA GPU and installed CUDA libraries are required. CPU remains available.")
        self.asr_cuda_library_path = QLineEdit()
        self.asr_cuda_library_path.setPlaceholderText("Existing installed CUDA 12 library directory")
        self.asr_cuda_library_path.setToolTip("Reuse an existing local CUDA 12 library directory. Pandora does not download libraries automatically; CPU remains available.")
        self.asr_cuda_library_path.setEnabled(False)
        self.asr_device.currentIndexChanged.connect(lambda: self.asr_cuda_library_path.setEnabled(self.asr_device.currentData() == "cuda"))
        self.asr_language = QComboBox()
        for title, code in (("English", "en"), ("Auto-detect", ""), ("Spanish", "es"),
                            ("French", "fr"), ("German", "de"), ("Italian", "it"),
                            ("Portuguese", "pt"), ("Chinese", "zh"), ("Japanese", "ja"),
                            ("Korean", "ko"), ("Hindi", "hi"), ("Arabic", "ar"), ("Russian", "ru")):
            self.asr_language.addItem(title, code)
        self.asr_language.setToolTip("English skips language detection for English turns. Choose Auto-detect for multilingual speech; recognition stays local.")
        self.asr_threads = QSpinBox()
        self.asr_threads.setRange(1, 64)
        self.asr_threads.setValue(12)
        self.asr_threads.setToolTip("CPU threads for local Whisper recognition. More threads are not always faster; changing this reloads the ASR model.")
        self.diarization_backend = QComboBox()
        for title, key in (('Off', 'off'), ('sherpa-onnx', 'sherpa'), ('diart', 'diart'), ('WhisperX', 'whisperx')):
            self.diarization_backend.addItem(title, key)
        self.diarization_backend.setCurrentIndex(self.diarization_backend.findData(DEFAULTS.get('diarization_backend', 'off')))
        self.diarization_backend.setToolTip('Group speech by speaker using cached local models. Recognition remains faster-whisper; speaker labels are recording-local until matched or assigned.')
        self.diarization_threads = QSpinBox(); self.diarization_threads.setRange(1, 16)
        self.diarization_threads.setValue(4)
        self.diarization_threads.setToolTip('CPU threads for the isolated speaker-grouping worker. This worker does not reserve GPU memory.')
        self.diarization_status = label('', 'muted', True)
        self.diarization_backend.currentIndexChanged.connect(self._sync_diarization_controls)
        self.live_silence_ms = QSpinBox()
        self.live_silence_ms.setRange(300, 2000)
        self.live_silence_ms.setSingleStep(100)
        self.live_silence_ms.setValue(600)
        self.live_silence_ms.setSuffix(" ms")
        self.live_silence_ms.setToolTip("Hands-free treats this much stable silence as the end of your turn. Speaking can interrupt current voice playback; this is not semantic interruption.")
        self.live_tts_model = QComboBox()
        self.live_tts_model.addItem("Kokoro · fast stock voice", "kokoro")
        self.live_tts_model.addItem("Use the Studio voice", "studio")
        self.live_tts_model.addItem('Omni · native speech', 'omni')
        self.live_tts_model.setToolTip("Kokoro uses a faster stock voice. Studio uses your selected speech model and trained profile or reference. Preview and training choices are preserved.")
        self.live_tts_model.currentIndexChanged.connect(lambda: self._sync_live_voice_selection(self.live_tts_model))
        self.kokoro_device = QComboBox()
        self.kokoro_device.addItem('Fast voice · CPU', 'cpu')
        self.kokoro_device.addItem('Fast voice · Speech device (CUDA)', 'cuda')
        self.kokoro_device.setToolTip('CUDA uses the Speech device selected in Agent Config → Advanced. Studio has its own device selection.')
        reasoning, reasoning_layout = panel()
        reasoning_layout.addWidget(label('Reasoning model', 'section'))
        reasoning_layout.addWidget(label('Start with Setup to review hardware and model downloads. Choose the installed model in Agent Config. Speech and creative models are optional.', 'muted', True))
        reasoning_actions = QHBoxLayout()
        self.models_setup_shortcut = button('Set up models…', self.installation_setup_requested.emit, 'primary')
        self.models_setup_shortcut.setToolTip('Review hardware recommendations, software readiness and exact model download sizes. Nothing downloads without approval.')
        reasoning_actions.addWidget(self.models_setup_shortcut)
        self.models_config_shortcut = button('Choose reasoning model', lambda: self._navigate('agent'), 'quiet')
        self.models_config_shortcut.setToolTip('Open Agent Config to choose a provider and its installed model, then save. This does not download or start a model.')
        reasoning_actions.addWidget(self.models_config_shortcut)
        reasoning_actions.addStretch()
        reasoning_layout.addLayout(reasoning_actions)
        self.models_sections.add_card(reasoning)
        basic, basic_layout = panel()
        basic_layout.addWidget(label("Speech defaults", "section"))
        basic_columns = QHBoxLayout()
        language_fields, live_fields = QVBoxLayout(), QVBoxLayout()
        language_fields.addWidget(label("Spoken language", "muted"))
        language_fields.addWidget(self.asr_language)
        live_fields.addWidget(label("Live voice", "muted"))
        live_fields.addWidget(self.live_tts_model)
        basic_columns.addLayout(language_fields, 1)
        basic_columns.addSpacing(14)
        basic_columns.addLayout(live_fields, 1)
        basic_layout.addLayout(basic_columns)
        basic_actions = QHBoxLayout()
        voice_controls = button("Voice controls", self._show_voice_controls, "quiet")
        voice_controls.setToolTip("Open the agent's Voice panel for voice selection and auditions. Enable optional speech from the main workspace or Models → Setup.")
        basic_actions.addWidget(voice_controls)
        basic_actions.addStretch()
        basic_layout.addLayout(basic_actions)
        self.models_sections.add_card(basic)
        self.models_sections.add_card(body)
        agent_fields.addWidget(label("Recognition device", "muted"))
        agent_fields.addWidget(self.asr_device)
        agent_fields.addWidget(label("Recognition CPU threads", "muted"))
        agent_fields.addWidget(self.asr_threads)
        agent_fields.addWidget(label('Speaker grouping', 'muted'))
        agent_fields.addWidget(self.diarization_backend)
        agent_fields.addWidget(label('Speaker CPU threads', 'muted'))
        agent_fields.addWidget(self.diarization_threads)
        agent_fields.addWidget(self.diarization_status)
        self._sync_diarization_controls()
        for title, field in (("Speech Python", self.tts_python), ("CosyVoice source directory", self.cosyvoice_repo), ("ASR model directory", self.asr_path)):
            voice_fields.addWidget(label(title, "muted"))
            voice_fields.addWidget(field)
        voice_fields.addWidget(label("ASR · CUDA 12 library directory", "muted"))
        voice_fields.addWidget(self.asr_cuda_library_path)
        agent_fields.addWidget(label("Hands-free silence", "muted"))
        agent_fields.addWidget(self.live_silence_ms)
        agent_fields.addWidget(label("Fast voice device", "muted"))
        agent_fields.addWidget(self.kokoro_device)
        advanced_layout.addLayout(agent_fields)
        self.models_sections.add_card(advanced, advanced=True)
        self.models_sections.add_card(voice_runtime, advanced=True)
        performance = QWidget()
        performance_layout = QVBoxLayout(performance)
        performance_layout.setContentsMargins(0, 0, 0, 0)
        self._build_studio_performance(performance_layout)
        self.models_sections.add_card(performance, advanced=True)
        save_row = QHBoxLayout()
        save_row.addWidget(label("Downloads stay explicit. Cached models run offline.", "muted"), 1)
        save_row.addWidget(button("Save and refresh", self._save_runtime, "quiet"))
        layout.addLayout(save_row)
        return page

    def _sync_diarization_controls(self, *_):
        backend = self.diarization_backend.currentData() or 'off'
        self.diarization_threads.setEnabled(backend != 'off')
        if backend == 'off':
            self.diarization_status.setText('Speaker grouping off')
            return
        try:
            from .diarization import backend_status
            status = backend_status(backend)
            self.diarization_status.setText('Ready · CPU' if status['available'] else status['reason'])
            self.diarization_status.setToolTip(str(status.get('mode', '')).replace('_', ' ') + '\n' + str(status.get('reason', '')))
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            self.diarization_status.setText('Speaker runtime unavailable')
            self.diarization_status.setToolTip(str(exc))

    def _build_studio_performance(self, layout):
        self.studio_performance_card, contents = panel()
        contents.addWidget(label("Studio performance", "section"))
        columns = QHBoxLayout()
        inference, playback = QVBoxLayout(), QVBoxLayout()
        inference.setAlignment(Qt.AlignmentFlag.AlignTop)
        playback.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.voxcpm_merge_lora = QCheckBox("Merge trained adapter")
        self.voxcpm_merge_lora.setToolTip("Fuse the selected trained adapter into the loaded VoxCPM2 model once. Cached files stay unchanged. Floating-point rounding can affect the voice. Changing this reloads the voice worker on its next request.")
        self.voxcpm_trim_kv = QCheckBox("Trim attention cache")
        self.voxcpm_trim_kv.setToolTip("Avoid attention work on unused cache positions. This is available only for VoxCPM2.")
        self.voxcpm_efficient_attention = QCheckBox("Efficient CUDA attention")
        self.voxcpm_efficient_attention.setToolTip("Use the supported efficient attention kernel on CUDA. Requires compatible local Torch/CUDA libraries; enabling it does not install anything.")
        self.voxcpm_compact_memory = QCheckBox("Compact GPU memory")
        self.voxcpm_compact_memory.setToolTip("Keep the prompt embedding table in RAM and compact exact position lookup values. The model stays loaded. Larger prompts restore the original lookup values automatically; trained voice weights remain unchanged.")
        self.voxcpm_cuda_graph = QCheckBox("CUDA replay")
        self.voxcpm_cuda_graph.setToolTip("Replay the diffusion estimator with fresh inputs to reduce launch overhead. Uses at most 64 MiB additional reserved memory and keeps 384 MiB free at capture; falls back to ordinary inference if unavailable. Best combined with Compact GPU memory.")
        for key in ("voxcpm_merge_lora", "voxcpm_trim_kv", "voxcpm_efficient_attention", "voxcpm_compact_memory", "voxcpm_cuda_graph"):
            field = getattr(self, key)
            field.setChecked(DEFAULTS.get(key, False))
            if key != "voxcpm_merge_lora":
                field.setToolTip(field.toolTip() + " Changing this reloads the voice worker on its next request. Original files and training settings are preserved.")
            inference.addWidget(field)
        self.studio_live_steps = QComboBox()
        for title, value in (("Follow Studio slider", 0), ("3 steps · experimental", 3),
                             ("4 steps", 4), ("6 steps", 6), ("8 steps", 8), ("12 steps", 12)):
            self.studio_live_steps.addItem(title, value)
        self.studio_live_steps.setCurrentIndex(self.studio_live_steps.findData(DEFAULTS.get("studio_live_steps", 0)))
        self.studio_live_steps.setToolTip("Override diffusion steps for live Studio replies only. Preview Voice retains the Studio synthesis slider. Lower values may change clarity or timbre.")
        playback.addWidget(label("Live synthesis steps", "muted"))
        playback.addWidget(self.studio_live_steps)
        self.studio_streaming = QCheckBox("Adaptive streaming")
        self.studio_streaming.setToolTip("Start early when measured synthesis can keep up. Later ordinary English phrases may use queued audio plus a conservative duration estimate; insufficient lead keeps the complete phrase buffered. Preview always waits for the full utterance.")
        self.studio_streaming.setChecked(DEFAULTS.get("studio_streaming", False))
        self.studio_streaming.toggled.connect(self._sync_studio_performance_controls)
        playback.addWidget(self.studio_streaming)
        self.studio_prebuffer_seconds = QDoubleSpinBox()
        self.studio_prebuffer_seconds.setRange(.16, 5.0)
        self.studio_prebuffer_seconds.setDecimals(2)
        self.studio_prebuffer_seconds.setSingleStep(.16)
        self.studio_prebuffer_seconds.setValue(DEFAULTS.get("studio_prebuffer_seconds", .64))
        self.studio_prebuffer_seconds.setSuffix(" s")
        self.studio_prebuffer_seconds.setToolTip("Minimum initial audio buffer. Slower later phrases need enough queued audio to cover their estimated deficit. If that estimate misses, playback collects at least 2 seconds or the remaining phrase before resuming.")
        self._studio_stream_rtf_limit = DEFAULTS.get("studio_stream_rtf_limit", .85)
        playback.addWidget(label("Initial audio buffer", "muted"))
        playback.addWidget(self.studio_prebuffer_seconds)
        columns.addLayout(inference, 1)
        columns.addSpacing(14)
        columns.addLayout(playback, 1)
        contents.addLayout(columns)
        self.studio_performance_note = label("", "muted", True)
        contents.addWidget(self.studio_performance_note)
        actions = QHBoxLayout()
        self.restore_studio_performance_button = button("Restore original inference", self._restore_studio_performance, "quiet")
        self.restore_studio_performance_button.setToolTip("Disable these optimizations and streaming, follow the Studio steps slider and reset the initial buffer. Your voice profile, prompts and other settings are preserved.")
        actions.addWidget(self.restore_studio_performance_button)
        actions.addStretch()
        actions.addWidget(button("Save voice performance", lambda: self.save_requested.emit(self.settings()), "primary"))
        contents.addLayout(actions)
        layout.addWidget(self.studio_performance_card)
        self._sync_studio_performance_controls()

    def _sync_studio_performance_controls(self, *_args):
        if not hasattr(self, "studio_performance_card"):
            return
        vox = self.tts_model.currentData() == "voxcpm2"
        live = vox and self.live_tts_model.currentData() == "studio"
        self.voxcpm_merge_lora.setEnabled(vox)
        self.voxcpm_trim_kv.setEnabled(vox)
        self.voxcpm_efficient_attention.setEnabled(vox and self.device.currentData() == "cuda")
        self.voxcpm_compact_memory.setEnabled(vox and self.device.currentData() == "cuda")
        self.voxcpm_cuda_graph.setEnabled(vox and self.device.currentData() == "cuda")
        self.studio_live_steps.setEnabled(live)
        self.studio_streaming.setEnabled(live)
        self.studio_prebuffer_seconds.setEnabled(live and self.studio_streaming.isChecked())
        self.studio_performance_note.setText(
            "Studio VoxCPM2 active" if live else
            "Select Studio as the live voice to enable streaming controls." if vox else
            "Select VoxCPM2 to use these controls.")
        self.studio_performance_note.setToolTip("Save to retain changes. Inference options also apply to VoxCPM2 previews. Disabled controls retain their saved values. Changing controls does not play speech.")

    def _restore_studio_performance(self):
        for key in ("voxcpm_merge_lora", "voxcpm_trim_kv", "voxcpm_efficient_attention", "voxcpm_compact_memory", "voxcpm_cuda_graph", "studio_streaming"):
            getattr(self, key).setChecked(False)
        self.studio_live_steps.setCurrentIndex(self.studio_live_steps.findData(0))
        self.studio_prebuffer_seconds.setValue(.64)
        self._studio_stream_rtf_limit = .85
        self._sync_studio_performance_controls()

    def _lab_page(self):
        from .settings_sections import SettingsSections
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(27, 24, 27, 7)
        layout.setSpacing(18)
        heading = QHBoxLayout()
        heading.addWidget(section("Persona Lab"), 1)
        self.save_prompts_button = button("Save settings", lambda: self.save_requested.emit(self.settings()), "primary")
        self.save_prompts_button.setToolTip("Save identity, personality, voice controls and all initialization prompt settings from both tabs.")
        heading.addWidget(self.save_prompts_button)
        layout.addLayout(heading)
        self.persona_sections = SettingsSections()
        self.persona_sections.tabs.setTabToolTip(0, "Agent identity, everyday voice controls and conversation tools.")
        self.persona_sections.tabs.setTabToolTip(1, "Full initialization prompts, tool protocol and speech adapter inputs. Hidden controls keep their values.")
        self.persona_scroll = self.persona_sections.basic_scroll

        identity_card, identity_layout = panel()
        identity_layout.addWidget(label("Identity and style", "section"))
        identity_layout.addWidget(label("Choose how your agent presents itself. Advanced shows the full prompts.", "muted", True))
        identity_row = QHBoxLayout()
        # Keep the main workspace controls in place. These fields edit the same
        # settings, with blocked reverse updates to avoid recursive changes.
        for key, title in (("persona_name", "Agent name"), ("user_title", "Call me")):
            original = getattr(self, key)
            proxy = QLineEdit(original.text())
            setattr(self, "persona_basic_" + key, proxy)
            proxy.setAccessibleName(title)
            proxy.setToolTip("The same setting shown in the main workspace. Exact system prompts remain unchanged.")
            def sync_line(value, target=proxy):
                if target.text() != value:
                    with QSignalBlocker(target):
                        target.setText(value)
            original.textChanged.connect(sync_line)
            proxy.textChanged.connect(original.setText)
            column = QVBoxLayout()
            column.addWidget(label(title, "muted"))
            column.addWidget(proxy)
            identity_row.addLayout(column, 1)
        identity_layout.addLayout(identity_row)
        identity_layout.addWidget(label("Personality traits", "muted"))
        self.persona_basic_traits = QTextEdit()
        self.persona_basic_traits.setAcceptRichText(False)
        self.persona_basic_traits.setPlainText(self.traits.toPlainText())
        self.persona_basic_traits.setFixedHeight(90)
        self.persona_basic_traits.setAccessibleName("Personality traits")
        self.persona_basic_traits.setToolTip(self.traits.toolTip())
        def sync_traits():
            if self.persona_basic_traits.toPlainText() != self.traits.toPlainText():
                with QSignalBlocker(self.persona_basic_traits):
                    self.persona_basic_traits.setPlainText(self.traits.toPlainText())
        self.traits.textChanged.connect(sync_traits)
        self.persona_basic_traits.textChanged.connect(lambda: self.traits.setPlainText(self.persona_basic_traits.toPlainText()))
        identity_layout.addWidget(self.persona_basic_traits)
        identity_actions = QHBoxLayout()
        self.persona_prompts_button = button("Edit full prompts", self._show_prompt_editor, "quiet")
        identity_actions.addWidget(self.persona_prompts_button)
        def show_personality():
            self._navigate("persona")
            self.persona_sections.reveal(self.persona_sliders["warmth"])
        self.persona_personality_button = button("Personality sliders", show_personality, "quiet")
        self.persona_personality_button.setToolTip("Open personality controls in Persona Lab → Advanced. Exact prompts bypass these sliders.")
        identity_actions.addWidget(self.persona_personality_button)
        identity_actions.addStretch()
        identity_layout.addLayout(identity_actions)
        self.persona_sections.add_card(identity_card)

        conversation_card, conversation_layout = panel()
        conversation_layout.addWidget(label("Conversation", "section"))
        self.conversation_tools_enabled = QCheckBox("Use tools in conversation")
        self.conversation_tools_enabled.setChecked(DEFAULTS["conversation_tools_enabled"])
        self.conversation_tools_enabled.setToolTip("Let the reasoner select enabled local actions from the conversation and current state. This does not start idle activity, browser control or the microphone. Knowledge, learning and skills permissions are in Settings.")
        conversation_layout.addWidget(self.conversation_tools_enabled)
        self.persona_tools_button = button("Tool guidance and protocol", lambda: self.persona_sections.reveal(self.conversation_tool_instruction), "quiet")
        conversation_layout.addWidget(self.persona_tools_button, alignment=Qt.AlignmentFlag.AlignLeft)
        self.persona_sections.add_card(conversation_card)

        prompt_card, prompt_layout = panel()
        prompt_layout.addWidget(label("System prompt", "section"))
        self.system_prompt_override_enabled = QCheckBox("Use my exact system prompt")
        self.system_prompt_override_enabled.setToolTip("Replace the generated persona system prompt exactly; Pandora appends no hidden persona or accuracy text to this field. The separately visible tool guidance and runtime protocol below still apply when tools are enabled. Model templates, retrieved context and conversation history remain separate.")
        prompt_layout.addWidget(self.system_prompt_override_enabled)
        self.system_prompt_editor = QTextEdit()
        self.system_prompt_editor.setMinimumHeight(230)
        self.system_prompt_editor.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        self.system_prompt_editor.setAcceptRichText(False)
        self.system_prompt_editor.setToolTip("The full persona system prompt. Enable exact editing to change it, then Save persona settings. Tool guidance and its runtime protocol are shown separately below.")
        prompt_layout.addWidget(self.system_prompt_editor)
        prompt_actions = QHBoxLayout()
        self.reset_system_prompt_button = button("Reset to generated default", self._reset_system_prompt, "quiet")
        prompt_actions.addWidget(self.reset_system_prompt_button)
        prompt_actions.addStretch()
        prompt_layout.addLayout(prompt_actions)
        self.persona_sections.add_card(prompt_card, advanced=True)
        tools_card, tools_layout = panel()
        tools_layout.addWidget(label("Tool guidance and protocol", "section"))
        self.conversation_tool_instruction = QTextEdit()
        self.conversation_tool_instruction.setAcceptRichText(False)
        self.conversation_tool_instruction.setPlainText(DEFAULTS["conversation_tool_instruction"])
        self.conversation_tool_instruction.setMinimumHeight(90)
        self.conversation_tool_instruction.setMaximumHeight(150)
        self.conversation_tool_instruction.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        self.conversation_tool_instruction.setToolTip("Editable intent guidance added separately from the persona prompt. Save persona settings retains these edits. The fixed protocol below still validates every action.")
        tools_layout.addWidget(self.conversation_tool_instruction)
        tools_layout.addWidget(label("Tool protocol · read only", "muted"))
        self.conversation_tool_protocol = QTextEdit()
        self.conversation_tool_protocol.setReadOnly(True)
        self.conversation_tool_protocol.setAcceptRichText(False)
        self.conversation_tool_protocol.setMinimumHeight(150)
        self.conversation_tool_protocol.setMaximumHeight(240)
        self.conversation_tool_protocol.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        self.conversation_tool_protocol.setToolTip("Full runtime contract for the currently enabled actions. It is appended separately when conversational tools are on. Direct user image requests are independent of the automatic idle-image permission.")
        tools_layout.addWidget(self.conversation_tool_protocol)
        self.persona_sections.add_card(tools_card, advanced=True)
        voice_prompt_card, voice_prompt_layout = panel()
        voice_prompt_layout.addWidget(label("Full TTS instruction", "section"))
        self.voice_prompt_override_enabled = QCheckBox("Use my exact TTS style instruction")
        self.voice_prompt_override_enabled.setToolTip("Replace the generated voice direction for speech models that support style instructions. Spoken words still come from the preview text or agent reply.")
        voice_prompt_layout.addWidget(self.voice_prompt_override_enabled)
        self.voice_prompt_editor = QTextEdit()
        self.voice_prompt_editor.setMinimumHeight(115)
        self.voice_prompt_editor.setAcceptRichText(False)
        self.voice_prompt_editor.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        voice_prompt_layout.addWidget(self.voice_prompt_editor)
        self.voice_prompt_note = label("", "muted", True)
        voice_prompt_layout.addWidget(self.voice_prompt_note)
        voice_prompt_layout.addWidget(label("CosyVoice prefix", "muted"))
        self.cosyvoice_prompt_prefix = QLineEdit("You are a helpful assistant.")
        voice_prompt_layout.addWidget(self.cosyvoice_prompt_prefix)
        voice_prompt_layout.addWidget(label("Full preview input", "muted"))
        self.effective_tts_input = QTextEdit()
        self.effective_tts_input.setReadOnly(True)
        self.effective_tts_input.setToolTip("Actual adapter input for the Studio preview text. Parentheses and <|endofprompt|> are model framing. Third-party model templates are outside this editor.")
        self.effective_tts_input.setMinimumHeight(105)
        self.effective_tts_input.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        voice_prompt_layout.addWidget(self.effective_tts_input)
        voice_prompt_actions = QHBoxLayout()
        self.reset_voice_prompt_button = button("Reset to generated voice direction", self._reset_voice_prompt, "quiet")
        voice_prompt_actions.addWidget(self.reset_voice_prompt_button)
        voice_prompt_actions.addStretch()
        voice_prompt_layout.addLayout(voice_prompt_actions)
        self.persona_sections.add_card(voice_prompt_card, advanced=True)
        voice_card, voice_layout = panel()
        voice_layout.addWidget(label("Voice controls", "section"))
        voice_actions = QHBoxLayout()
        def show_voice():
            self._show_voice_controls()
            self.inspector_scroll.ensureWidgetVisible(self.voice_description, 16, 24)
            self.voice_description.setFocus(Qt.FocusReason.OtherFocusReason)
        self.persona_voice_button = button("Voice selection and direction", show_voice, "quiet")
        self.persona_voice_button.setToolTip("Open the existing voice selector, voice direction and preview controls in the main workspace.")
        voice_actions.addWidget(self.persona_voice_button)
        self.persona_voice_prompt_button = button("Full voice prompt", lambda: self.persona_sections.reveal(self.voice_prompt_editor), "quiet")
        voice_actions.addWidget(self.persona_voice_prompt_button)
        voice_actions.addStretch()
        voice_layout.addLayout(voice_actions)
        preset_row = QHBoxLayout()
        preset_row.setSpacing(7)
        self.synthesis_preset_buttons = {}
        for name, steps, position in (("Faster", 6, 12), ("Balanced", 8, 25), ("Quality", 12, 50)):
            preset = button(f"{name} · {steps}", lambda _checked=False, value=position: self._set_synthesis_steps(value), "quiet")
            preset.setCheckable(True)
            preset.setToolTip(f"Set only VoxCPM2 synthesis steps to {steps}. No playback starts; save controls to retain this choice.")
            self.synthesis_preset_buttons[position] = preset
            preset_row.addWidget(preset, 1)
        voice_layout.addLayout(preset_row)
        for key, name, low, high, default in (
            ("guidance", "Guidance", "1.0 · loose", "4.0 · stronger", 33),
            ("steps", "Synthesis steps", "4 · faster", "20 · more steps", 40),
            ("speed", "Playback speed", "0.75×", "1.25×", 50),
            ("volume", "Playback volume", "0× · silent", "1.5×", 67),
            ("style_intensity", "Style intensity", "Subtle", "Pronounced", 75),
            ("pause_ms", "Sentence pause", "0 ms", "500 ms", 20),
        ):
            self._add_slider(voice_layout, self.voice_sliders, key, name, low, high, default)
        self.voice_capability_label = label("", "muted", True)
        voice_layout.addWidget(self.voice_capability_label)
        self.persona_sections.add_card(voice_card)
        card, contents = panel()
        contents.addWidget(label("Experiments", "section"))
        legacy_button = button("Open experimental persona lab  ↗", self.legacy_requested.emit, "quiet")
        legacy_button.setToolTip("Separate activation-vector and evaluation experiments with your existing GGUF models.")
        contents.addWidget(legacy_button, alignment=Qt.AlignmentFlag.AlignLeft)
        self.persona_sections.add_card(card, advanced=True)
        layout.addWidget(self.persona_sections, 1)
        return page

    def _agent_page(self):
        from .settings_sections import SettingsSections
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(27, 24, 27, 7)
        layout.setSpacing(18)
        heading = QHBoxLayout()
        agent_heading = section("Agent Config")
        agent_heading.findChild(QLabel, "title").setWordWrap(True)
        agent_heading.setMinimumWidth(0)
        heading.addWidget(agent_heading, 1)
        self.save_agent_button = button("Save settings", lambda: self.save_agent_requested.emit(self.settings()), "primary")
        self.save_agent_button.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        heading.addWidget(self.save_agent_button)
        layout.addLayout(heading)
        self.agent_sections = SettingsSections()
        self.agent_scroll = self.agent_sections.basic_scroll
        self.agent_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        runtime, runtime_layout = panel()
        runtime_layout.addWidget(label("Reasoning model", "section"))
        runtime_layout.addWidget(label('Choose your model, reasoning and context. Device controls are in Advanced.', 'muted', True))
        acceleration, acceleration_layout = panel()
        acceleration_layout.addWidget(label('Runtime and cache', 'section'))
        devices, device_layout = panel()
        device_layout.addWidget(label('Devices', 'section'))
        device_layout.addWidget(label('Choose devices by role. External model servers manage their own hardware.', 'muted', True))
        observer, observer_layout = panel()
        observer_layout.addWidget(label('Image understanding', 'section'))
        specialist, specialist_layout = panel()
        specialist_layout.addWidget(label('Task routing and spoken replies', 'section'))
        controller, controller_layout = panel()
        controller_layout.addWidget(label('Fast controller', 'section'))
        controller_layout.addWidget(label(
            'The main reasoner plans and delegates short assignments to a small local controller. '
            'Both use current evidence; reviews return to the main reasoner.', 'muted', True))
        connections, connection_layout = panel()
        connection_layout.addWidget(label('Model services', 'section'))
        connection_layout.addWidget(label('Endpoints are used only by the selected external provider.', 'muted', True))
        self.agent_tab_model = QComboBox()
        self.agent_tab_model.addItem("No model found for this provider", "")
        self.agent_qwen4_engine = QComboBox()
        self.agent_qwen4_engine.setProperty('nextTurnPreference', True)
        self._agent_qwen4_engine_setting = DEFAULTS['agent_qwen4_engine']
        self._agent_model_engines = {}
        self._agent_model_tuning = {}
        self._dory_active = False
        self._agent_tuning_family = 'shared'
        self._dory_preferences_initialized = False
        self._agent_runtime_model = None
        self._agent_runtime_provider = None
        self.agent_qwen4_mtp = QCheckBox('Qwen4 MTP accelerator · experimental')
        self.agent_qwen4_mtp.setProperty('nextTurnPreference', True)
        self.agent_qwen4_mtp.setToolTip(
            'Use the cached Qwen4 draft head with llama.cpp. Requires extra memory. '
            'Speed depends on the workload. Strata has a separate switch.')
        self.agent_strata_qwen4_mtp = QCheckBox('Qwen4 MTP accelerator · experimental')
        self.agent_strata_qwen4_mtp.setProperty('nextTurnPreference', True)
        self.agent_strata_qwen4_mtp.setToolTip(
            'Strata requires a local Qwen4 draft pack and extra GPU memory. '
            'Prepare it once from the cached MTP model with python scripts/prepare_strata_mtp.py. '
            'Speed depends on the workload. Existing trials keep their saved settings.')
        self.agent_strata_qwen4_dflash2 = QCheckBox('Qwen acceleration (experimental)')
        self.agent_strata_qwen4_dflash2.setProperty('nextTurnPreference', True)
        self.agent_strata_qwen4_dflash2.setToolTip(
            'Use the current compatible local engine and prepared DFlash2 drafter for Qwen4 IQ4_XS on Strata. '
            'MTP and the expert helper are inactive while enabled. '
            'Save and start a new trial; running trials keep their settings.')
        self.agent_strata_qwen4_coordinated = QCheckBox('Coordinated prefetch (experimental)')
        self.agent_strata_qwen4_coordinated.setProperty('nextTurnPreference', True)
        self.agent_strata_qwen4_coordinated.setToolTip(
            'Warm likely experts while drafts run; trim costly draft suffixes when supported. '
            'Exact routing and output checks remain unchanged. Speed depends on the workload. '
            'Unsupported workers use ordinary DFlash2. Save and start a new trial to apply.')
        self.agent_qwen4_engine.currentIndexChanged.connect(self._remember_agent_runtime)
        self.agent_tab_model.currentIndexChanged.connect(lambda: self._sync_agent_model(self.agent_tab_model))
        self.agent_model.currentIndexChanged.connect(lambda: self._sync_agent_model(self.agent_model))
        model_row = QHBoxLayout()
        for title, field in (("Provider", self.agent_provider), ("Installed model", self.agent_tab_model)):
            field_column = QVBoxLayout()
            field_column.addWidget(label(title, 'muted'))
            field_column.addWidget(field)
            model_row.addLayout(field_column, 1)
        runtime_layout.addLayout(model_row)
        for title, field in (("Ollama endpoint", self.ollama_endpoint), ("llama.cpp endpoint", self.llama_endpoint)):
            connection_layout.addWidget(label(title, 'muted'))
            connection_layout.addWidget(field)
        self.save_agent_button.setProperty("nextTurnPreference", True)
        acceleration_layout.addWidget(label('Runtime for selected model', 'muted'))
        acceleration_layout.addWidget(self.agent_qwen4_engine)
        self.agent_strata_vision_gpu_device = QComboBox()
        self._strata_vision_devices = {}
        self._strata_vision_model = None
        self._strata_vision_fallback = 'cpu'
        self.agent_strata_vision_gpu_device.setProperty('nextTurnPreference', True)
        self.agent_strata_vision_gpu_device.addItem('CPU', 'cpu')
        self.agent_strata_vision_gpu_device.currentIndexChanged.connect(self._remember_strata_vision)
        self.agent_strata_vision_gpu_device.setAccessibleName('Vision device')
        self.agent_strata_vision_gpu_device.setToolTip(
            'Image input only. Qwen4 shares this setting between Strata and the bundled Windows GPU build of llama.cpp. '
            'Choose CPU, the reasoning GPU, or a second GPU to leave more space for reasoning. '
            'Qwen3.6 uses this choice only with Strata and requires CPU or a separate GPU. '
            'Saved per model. Existing trial batches keep their settings.')
        device_layout.addWidget(label('Vision device', 'muted'))
        device_layout.addWidget(self.agent_strata_vision_gpu_device)
        self.agent_strata_helper_gpu_device = QComboBox()
        self.agent_strata_helper_gpu_device.setProperty('nextTurnPreference', True)
        self.agent_strata_helper_gpu_device.addItem('Automatic · spare GPU', 'auto')
        self.agent_strata_helper_gpu_device.addItem('Off', 'cpu')
        self.agent_strata_helper_gpu_device.setCurrentIndex(1)
        self.agent_strata_helper_gpu_device.setToolTip('Experimental Qwen4 / Strata only. Main computation, context and highest-ranked experts stay on the reasoning GPU. A second GPU computes additional cached experts; the CPU handles the remainder. Mixed GPUs can fail in native cuBLAS; Off is the stable fallback. Can be slower on some hardware. New trials capture this setting; existing batches retain theirs.')
        self.agent_strata_helper_cache_mib = QSpinBox()
        self.agent_strata_helper_cache_mib.setProperty('nextTurnPreference', True)
        self.agent_strata_helper_cache_mib.setRange(256, 131072)
        self.agent_strata_helper_cache_mib.setSingleStep(256)
        self.agent_strata_helper_cache_mib.setSuffix(' MiB')
        self.agent_strata_helper_cache_mib.setValue(DEFAULTS['agent_strata_helper_cache_mib'])
        self.agent_strata_helper_cache_mib.setToolTip('Maximum expert weight memory on the helper. Actual slots are sized from free dedicated VRAM, preserving 1024 MiB for display, CUDA and scratch. This is a ceiling, not a reservation. Image generation can release the model between turns and it reloads on demand.')
        device_layout.addWidget(label('Strata expert helper · experimental', 'muted'))
        helper_row = QHBoxLayout()
        helper_row.addWidget(self.agent_strata_helper_gpu_device, 2)
        helper_row.addWidget(self.agent_strata_helper_cache_mib, 1)
        device_layout.addLayout(helper_row)
        self.agent_strata_prompt_cache = QCheckBox('Strata prompt reuse · conversation cache')
        self.agent_strata_prompt_cache.setProperty('nextTurnPreference', True)
        self.agent_strata_prompt_cache.setChecked(DEFAULTS['agent_strata_prompt_cache'])
        self.agent_strata_prompt_cache.setToolTip('Reuse the matching start of earlier prompts. Qwen4 can use up to 8 GiB of system RAM. '
            'It targets a checkpoint every 1,024 tokens by default, saving only at completed prefill chunks. '
            'Dory reuses matching prefixes at the same loop depth, including with self-draft. '
            'Qwen3.6 uses its own cache defaults. Off reads each prompt in full. Changes restart Strata on the next request.')
        acceleration_layout.addWidget(self.agent_strata_prompt_cache)
        acceleration_layout.addWidget(self.agent_strata_qwen4_dflash2)
        acceleration_layout.addWidget(self.agent_strata_qwen4_coordinated)
        acceleration_layout.addWidget(self.agent_qwen4_mtp)
        acceleration_layout.addWidget(self.agent_strata_qwen4_mtp)
        self.agent_dory_self_draft = QCheckBox('LoopDraft (Experimental)')
        self.agent_dory_self_draft.setProperty('nextTurnPreference', True)
        self.agent_dory_self_draft.setChecked(DEFAULTS['agent_dory_self_draft'])
        self.agent_dory_self_draft.setToolTip(
            'Propose tokens at one loop, then verify them together at the selected Dory loop depth. '
            'Draft tokens 3 means three consecutive guesses and one verification batch, not three loops plus one. '
            'The target sampler decides the output. Uses extra VRAM and may be slower when guesses miss. '
            'Skipped at one target loop. Applies on the next worker load; existing trials keep their saved settings.')
        self.agent_dory_lookup_draft = QCheckBox('Lookup Drafting (Experimental)')
        self.agent_dory_lookup_draft.setProperty('nextTurnPreference', True)
        self.agent_dory_lookup_draft.setChecked(DEFAULTS['agent_dory_lookup_draft'])
        self.agent_dory_lookup_draft.setToolTip(
            'Propose tokens from repeated text in the current prompt and generated output, then verify them '
            'at the selected Dory target loop depth. Works with 1–4 target loops, including one loop. '
            'Lookup batch is the number of proposals checked together, not the number of loops. '
            'The target sampler decides the output. Can use Q4 weights or seed one Shared Q4 lane with repeated text. '
            'Selecting this turns off legacy neural drafting. '
            'Applies on the next worker load; context and saved model settings stay unchanged.')
        self.agent_dory_plain_q4 = QCheckBox('Q4 weights (Experimental)')
        self.agent_dory_plain_q4.setProperty('nextTurnPreference', True)
        self.agent_dory_plain_q4.setChecked(DEFAULTS['agent_dory_plain_q4'])
        self.agent_dory_plain_q4.setToolTip(
            'Use the same Q4 weights as Shared Q4 lanes with normal decoding or Lookup Drafting. '
            'Leave Lookup Drafting off for the plain Q4 baseline. '
            'Weights are derived locally from the cached Q8 model. This changes precision; Q8 quality is not guaranteed. '
            'Context and loop depth stay unchanged. Applies on the next worker load.')
        self.agent_dory_q4_lanes = QCheckBox('Shared Q4 lanes (Experimental)')
        self.agent_dory_q4_lanes.setProperty('nextTurnPreference', True)
        self.agent_dory_q4_lanes.setChecked(DEFAULTS['agent_dory_q4_lanes'])
        self.agent_dory_q4_lanes.setToolTip(
            'Run parallel lookahead candidates with one shared Q4 weight bank, read from the selected Q4 model '
            'or derived locally from the selected Q8 model. '
            'The Q4 target verifies output at the selected Dory loop depth, including one loop. '
            'Lookup Drafting can add one lane from repeated token sequences, capped by Lookup batch and lookahead. '
            'This works at 1–4 target loops without a neural drafter. '
            'This changes model precision; Q8 quality and speedups are not guaranteed. '
            'Context stays unchanged. Applies on the next worker load.')
        self.agent_dory_adaptive_draft = QCheckBox('Adaptive Draft Window (Experimental)')
        self.agent_dory_adaptive_draft.setProperty('nextTurnPreference', True)
        self.agent_dory_adaptive_draft.setChecked(DEFAULTS['agent_dory_adaptive_draft'])
        self.agent_dory_adaptive_draft.setToolTip(
            'Adjust the draft length from actual accepted prefixes, starting at 3 tokens. '
            'The target loop count and sampling stay unchanged. This does not generate parallel branches. '
            'Off uses the saved fixed Draft tokens setting. Applies on the next worker load.')
        self.agent_dory_parallel_draft = QCheckBox('Parallel drafting (Experimental)')
        self.agent_dory_parallel_draft.setProperty('nextTurnPreference', True)
        self.agent_dory_parallel_draft.setChecked(DEFAULTS['agent_dory_parallel_draft'])
        self.agent_dory_parallel_draft.setToolTip(
            'Probe small blocks of one-loop guesses, reusing useful candidates and growing only when windows are consumed. '
            'Poor probes fall back to fixed drafting; repeated poor probes stop for that generation. '
            'Target verification and context stay unchanged. Off restores fixed LoopDraft. Applies on the next worker load.')
        for key, title, choices, tip in (
            ('dory_loops', 'Dory loops', DORY_LOOP_CHOICES,
             'Dory repeats its shared layers for every token. Recommended uses fixed 1; higher depths cost more work per token. '
             'A fixed depth stays the same when thinking is switched on or off. '
             'Auto follows each step’s reasoning level. Off uses 1, low uses 2, high or xhigh use 4. '
             'Depth changes discard incompatible prompt history. Strata keeps the weights loaded; '
             'standalone llama.cpp reloads the model.'),
            ('agent_dory_draft_tokens', 'Draft tokens (Experimental)', DORY_DRAFT_TOKEN_CHOICES,
             'Maximum consecutive one-loop guesses before a verification batch at the selected target depth. '
             'Longer drafts can help when proposals match, but cost more when they miss. '
             'With parallel drafting, this bounds each verification chunk.'),
            ('agent_dory_draft_window_max', 'Max draft tokens (Experimental)', DORY_DRAFT_WINDOW_CHOICES,
             'Ceiling for the adaptive window, not a target. It starts at 3 and adjusts from accepted '
             'prefixes without another model pass. Larger ceilings allocate more GPU memory; '
             'context and target loop count stay unchanged.'),
            ('agent_dory_parallel_window', 'Window ceiling (Experimental)', DORY_PARALLEL_WINDOW_CHOICES,
             'Maximum tentative positions, not a fixed batch size. Starts at 4 and grows only after useful windows. '
             'Unverified guesses are never emitted. Context and target loop depth stay unchanged.'),
            ('agent_dory_lane_count', 'Max lanes', DORY_LANE_CHOICES,
             'Ceiling for alternative continuations sharing weights and accepted history. Uses fewer lanes or direct decoding '
             'when useful output does not justify the cost. No padding is added to fill lanes. More lanes reserve more GPU memory.'),
            ('agent_dory_lookahead', 'Max lookahead tokens', DORY_LOOKAHEAD_CHOICES,
             'Ceiling per lane, not a fixed batch size. Above 16, the engine fits the ceiling to available GPU memory; '
             'startup shows the loaded limit. Starts small and grows only when useful. '
             'Target loops, sampling and context stay unchanged.'),
            ('agent_strata_prefill', 'Prefill batch', STRATA_PREFILL_CHOICES,
             'Qwen4 on Strata reads the prompt in batches of this many tokens. Larger batches can '
             'speed up long prompts and use more GPU memory. Lower this if loading fails. '
             'Context length and prompt cache spacing stay the same.'),
            ('agent_qwen4_mtp_depth', 'MTP depth', QWEN4_MTP_DEPTH_CHOICES,
             'Maximum tokens proposed together before Qwen4 verifies them. '
             'Strata and llama.cpp share this depth. Start with 1 when experts use system memory.'),
        ):
            if key == 'agent_dory_draft_tokens':
                acceleration_layout.addWidget(self.agent_dory_lookup_draft)
            if key == 'agent_dory_lane_count':
                acceleration_layout.addWidget(self.agent_dory_plain_q4)
                acceleration_layout.addWidget(self.agent_dory_q4_lanes)
            row = QHBoxLayout()
            caption = label(title, 'muted')
            field = QComboBox()
            field.setAccessibleName(title)
            field.setProperty('nextTurnPreference', True)
            for choice in choices:
                field.addItem('Auto (1–4)' if choice == 'auto' else str(choice), choice)
            field.setCurrentIndex(field.findData(DEFAULTS[key]))
            field.setToolTip(tip + ' Applies on the next worker load. Existing trials keep their saved settings.')
            caption.setToolTip(field.toolTip())
            caption.setBuddy(field)
            row.addWidget(caption)
            row.addWidget(field, 1)
            if key not in ('agent_dory_draft_window_max', 'agent_dory_parallel_window'):
                acceleration_layout.addLayout(row)
            setattr(self, key, field)
            setattr(self, key + '_label', caption)
        self.agent_dory_recommended = button('Recommended', self._apply_dory_recommended)
        self.agent_dory_recommended.setProperty('nextTurnPreference', True)
        self.agent_dory_recommended.setToolTip(
            'Apply Dory CUDA with 1 target loop, Shared Q4, 4 maximum lanes, 4 maximum lookahead tokens, '
            'Lookup Drafting off, prompt reuse on and 98,304 context. Uses the selected Q4 source or derives '
            'Q4 weights from Q8; Q8 quality and speedups are not guaranteed. Sampling stays unchanged. '
            'Requires Dory CUDA on Windows and sufficient GPU memory; worker loading validates the requested fit. '
            'First-time selection keeps the current context on GPUs below 12 GiB or with unknown capacity. '
            'Applies on the next worker load.')
        acceleration_layout.addWidget(self.agent_dory_recommended)
        self.agent_dory_legacy_notice = label(
            'Legacy drafting saved. Select Lookup Drafting, Shared Q4 or Recommended to replace it.', 'muted', True)
        acceleration_layout.addWidget(self.agent_dory_legacy_notice)
        self.dory_loops.currentIndexChanged.connect(self._sync_reasoning_controls)
        self.agent_dory_self_draft.toggled.connect(self._sync_dory_draft_modes)
        self.agent_dory_lookup_draft.toggled.connect(self._sync_dory_draft_modes)
        self.agent_dory_plain_q4.toggled.connect(self._sync_dory_draft_modes)
        self.agent_dory_q4_lanes.toggled.connect(self._sync_dory_draft_modes)
        self.agent_dory_adaptive_draft.toggled.connect(self._sync_qwen4_tuning)
        self.agent_dory_parallel_draft.toggled.connect(self._sync_qwen4_tuning)
        self.dory_loops.currentIndexChanged.connect(self._sync_qwen4_tuning)
        self.agent_qwen4_mtp.toggled.connect(self._sync_qwen4_tuning)
        self.agent_strata_qwen4_mtp.toggled.connect(self._sync_qwen4_tuning)
        self.agent_strata_qwen4_dflash2.toggled.connect(self._sync_qwen4_tuning)
        self.agent_llama_tuning = self._build_llama_tuning()
        acceleration_layout.addWidget(self.agent_llama_tuning)
        decision_row = QHBoxLayout()
        reasoning_column, context_column = QVBoxLayout(), QVBoxLayout()
        reasoning_column.addWidget(self.agent_reasoning_level_label)
        reasoning_column.addWidget(self.agent_reasoning_level)
        reasoning_column.addWidget(self.enable_thinking)
        self.dory_routine_thinking = QCheckBox('Routine thinking')
        self.dory_routine_thinking.setProperty('nextTurnPreference', True)
        self.dory_routine_thinking.setToolTip(
            'Use thinking for eligible lookups, tool confirmations and read continuations. '
            'Off skips extended reasoning on those steps; planning still follows Enable thinking. '
            'Your fixed loop depth does not change. Isolated formatting repairs still skip thinking.')
        self.dory_routine_thinking.toggled.connect(self._select_dory_routine_thinking)
        context_column.addWidget(self.dory_routine_thinking)
        decision_row.addLayout(reasoning_column, 1)
        decision_row.addLayout(context_column, 1)
        runtime_layout.addLayout(decision_row)
        self.enable_thinking.setVisible(False)
        runtime_layout.addWidget(self._build_effort_controls())
        self.fast_spoken_replies = QCheckBox('Fast spoken replies')
        self.fast_spoken_replies.setProperty('nextTurnPreference', True)
        self.fast_spoken_replies.setChecked(DEFAULTS['fast_spoken_replies'])
        self.fast_spoken_replies.setToolTip('Skip extended reasoning for the final spoken answer on supported models. Tool decisions, coding and self-assessment still follow Enable reasoning. Turn this off for deeper reasoning in spoken answers. Applies on the next turn.')
        specialist_layout.addWidget(self.fast_spoken_replies)
        self.coding_specialist_enabled = QCheckBox("Auto coding specialist")
        self.coding_specialist_enabled.setChecked(DEFAULTS['coding_specialist_enabled'])
        self.coding_specialist_enabled.setProperty("nextTurnPreference", True)
        self.coding_specialist_enabled.setToolTip("Use the selected cached model for code/CAD work or repeated failed repairs. It keeps the same task, memory and tools and stays selected for that turn. Chat defaults remain unchanged; no models are downloaded.")
        self.coding_specialist_model = QComboBox()
        self.coding_specialist_model.setProperty("nextTurnPreference", True)
        self.coding_specialist_model.setToolTip("Only locally cached models are selectable. A specialist matching the primary follows primary-model changes; a different specialist stays separate. GPU-only specialists are skipped when compute policy requires CPU. Models using system RAM can be slower.")
        self._coding_specialist_selection = DEFAULTS['coding_specialist_model']
        self._coding_specialist_available = []
        self._cached_agent_models = None
        self._refresh_coding_specialist_models()
        self.coding_specialist_model.currentIndexChanged.connect(self._select_coding_specialist)
        self.coding_specialist_enabled.toggled.connect(lambda enabled: self.coding_specialist_model.setEnabled(enabled and bool(self._coding_specialist_available)))
        specialist_layout.addWidget(self.coding_specialist_enabled)
        specialist_layout.addWidget(self.coding_specialist_model)
        self.agent_fcm_enabled = QCheckBox('Enable fast controller · experimental')
        self.agent_fcm_enabled.setChecked(FCM_DEFAULTS['agent_fcm_enabled'])
        self.agent_fcm_enabled.setToolTip(
            'Optional second model for bounded assignments and main-selected tool arguments. '
            'The main reasoner keeps planning and memory authority. Uses its own device setting. '
            'Off uses the selected reasoner alone. Save and start a new trial batch to compare modes.')
        self.agent_fcm_model = QComboBox()
        self.agent_fcm_model.setAccessibleName('Fast controller model')
        self.agent_fcm_model.setToolTip(
            'Only compatible locally cached text models are selectable. LFM is listed first. '
            'To test LFM alone, leave this off and select LFM as the main reasoning model in Basic.')
        self._agent_fcm_selection = FCM_DEFAULTS['agent_fcm_model']
        self._agent_fcm_available = []
        controller_layout.addWidget(self.agent_fcm_enabled)
        controller_layout.addWidget(self.agent_fcm_model)
        controller_effort = QGridLayout()
        self.agent_fcm_effort_mode = QComboBox()
        self.agent_fcm_effort_mode.addItem('User setting only', 'user')
        self.agent_fcm_effort_mode.addItem('Auto', 'auto')
        self.agent_fcm_effort_mode.setAccessibleName('Fast controller effort mode')
        self.agent_fcm_effort_mode.setToolTip('Independent of the main reasoner. User setting only keeps '
            'the selected controller level. Auto starts Off; explicit scoped requests may raise it up to the ceiling.')
        self.agent_fcm_reasoning_effort = QComboBox()
        for value, title in (('off', 'Off'), ('on', 'On'), ('low', 'Low'), ('high', 'High'), ('xhigh', 'XHigh')):
            self.agent_fcm_reasoning_effort.addItem(title, value)
        self.agent_fcm_reasoning_effort.setAccessibleName('Fast controller reasoning level')
        self.agent_fcm_reasoning_effort.setToolTip('Controller only. Auto treats this as a ceiling; Off never '
            'permits thinking. Unsupported saved levels remain visible and must be changed before enabling this controller.')
        self.agent_fcm_effort_label = label('Reasoning level', 'muted')
        controller_effort.addWidget(label('Effort mode', 'muted'), 0, 0)
        controller_effort.addWidget(self.agent_fcm_effort_label, 0, 1)
        controller_effort.addWidget(self.agent_fcm_effort_mode, 1, 0)
        controller_effort.addWidget(self.agent_fcm_reasoning_effort, 1, 1)
        for field in (self.agent_fcm_effort_mode, self.agent_fcm_reasoning_effort):
            field.setProperty('nextTurnPreference', True)
        self.agent_fcm_effort_mode.currentIndexChanged.connect(self._sync_fcm_effort)
        controller_layout.addLayout(controller_effort)
        self.agent_fcm_device = QComboBox()
        self.agent_fcm_device.addItem('CPU', 'cpu')
        self.agent_fcm_device.setAccessibleName('Fast controller device')
        self.agent_fcm_device.setProperty('nextTurnPreference', True)
        self.agent_fcm_device.setToolTip(
            'Independent controller placement. CPU avoids competition; choose a GPU only with memory room. '
            'Applies on the next worker load. The main reasoner keeps its own device setting.')
        controller_device_row = QHBoxLayout()
        controller_device_row.addWidget(label('Controller device', 'muted'))
        controller_device_row.addWidget(self.agent_fcm_device, 1)
        controller_layout.addLayout(controller_device_row)
        controller_tasks = QHBoxLayout()
        controller_tasks.addWidget(label('Max concurrent tasks', 'muted'))
        self.agent_fcm_max_workers = QSpinBox()
        self.agent_fcm_max_workers.setRange(*FCM_BOUNDS['agent_fcm_max_workers'])
        self.agent_fcm_max_workers.setValue(FCM_DEFAULTS['agent_fcm_max_workers'])
        self.agent_fcm_max_workers.setAccessibleName('Fast controller max concurrent tasks')
        self.agent_fcm_max_workers.setProperty('nextTurnPreference', True)
        self.agent_fcm_max_workers.setToolTip('Maximum independent controller tasks sharing one resident model. '
            'Each task keeps its full configured context; this does not divide the context window. '
            'More tasks use more cache memory. Applies on the next controller load.')
        controller_tasks.addWidget(self.agent_fcm_max_workers)
        controller_layout.addLayout(controller_tasks)
        controller_budgets = QGridLayout()
        for column, (key, title, step, tip) in enumerate((
                ('agent_fcm_context', 'Context · tokens', 1024,
                 'Controller context only, including the current observation and the reasoner’s guidance. Maximum 32K.'),
                ('agent_fcm_max_tokens', 'Output · tokens', 128,
                 'Maximum generated tokens per controller step. Must remain smaller than its context.'),
                ('agent_fcm_threads', 'CPU threads', 1,
                 'CPU threads for the controller only. Default 4 leaves CPU capacity for the main reasoner.'))):
            field = QSpinBox()
            field.setRange(*FCM_BOUNDS[key])
            field.setSingleStep(step)
            field.setValue(FCM_DEFAULTS[key])
            field.setToolTip(tip + ' Main reasoner context and sampling remain independent.')
            field.setAccessibleName('Fast controller ' + title)
            field.setProperty('nextTurnPreference', True)
            setattr(self, key, field)
            controller_budgets.addWidget(label(title, 'muted'), 0, column)
            controller_budgets.addWidget(field, 1, column)
        controller_layout.addLayout(controller_budgets)
        self.agent_fcm_enabled.setProperty('nextTurnPreference', True)
        self.agent_fcm_model.setProperty('nextTurnPreference', True)
        self.agent_fcm_model.currentIndexChanged.connect(self._select_fcm_model)
        self.agent_fcm_enabled.toggled.connect(self._sync_fcm_controls)
        self.agent_fcm_context.valueChanged.connect(self._sync_fcm_controls)
        self._refresh_fcm_models()
        connection_layout.addWidget(self.agent_cpu)
        from .gpu_devices import gpu_inventory
        try:
            installed_gpus = gpu_inventory()
        except (ValueError, RuntimeError, OSError):
            installed_gpus = []
        self._dory_gpu_devices = list(installed_gpus)
        for gpu in installed_gpus:
            self.agent_strata_vision_gpu_device.addItem(f"{gpu['name']} · {gpu['total_mib'] / 1024:g} GB", gpu['uuid'])
            self.agent_strata_helper_gpu_device.addItem(f"{gpu['name']} · {gpu['total_mib'] / 1024:g} GB", gpu['uuid'])
            self.agent_fcm_device.addItem(f"{gpu['name']} · {gpu['total_mib'] / 1024:g} GB", gpu['uuid'])
        for role, title in (('reasoning', 'Reasoning device'), ('speech', 'Speech / recognition device'),
                            ('studio', 'Studio voice device'), ('image', 'Image generation device')):
            field = QComboBox()
            field.setProperty('nextTurnPreference', True)
            field.addItem('Follow speech device' if role == 'studio' else
                          'Automatic · prefer a separate GPU' if role == 'speech' else 'Automatic · best available GPU', 'auto')
            field.addItem('CPU', 'cpu')
            for gpu in installed_gpus:
                field.addItem(f"{gpu['name']} · {gpu['total_mib'] / 1024:g} GB", gpu['uuid'])
            field.setToolTip('Saved per model worker; takes effect on its next request. '
                'Speech can remain loaded on a separate GPU during reasoning or image generation. '
                'Reasoning selection controls Pandora-owned native/cached workers; external Ollama or llama.cpp servers manage their own GPUs.')
            setattr(self, role + '_gpu_device', field)
            device_layout.addWidget(label(title, 'muted'))
            device_layout.addWidget(field)
        self.reasoning_gpu_device.currentIndexChanged.connect(self._sync_vision_device_control)
        self.reasoning_gpu_device.currentIndexChanged.connect(self._sync_qwen4_tuning)
        self._vision_observer_overrides = {}
        self._vision_observer_catalog = None
        self._vision_observer_devices = list(installed_gpus)
        self._vision_observer_model_key = None
        self._vision_observer_recommendation = {}
        self.agent_observer_auto = QCheckBox('Automatic vision recommendation')
        self.agent_observer_auto.setChecked(True)
        self.agent_observer_auto.setToolTip('Use the selected model’s own vision when available. Text models can use a cached vision observer. Turn this off to save your own choice for this reasoning model.')
        self.agent_observer_model = QComboBox()
        self.agent_observer_model.setToolTip('The separate observer describes visible evidence for the reasoner. Its interpretation can be incomplete or wrong. Only cached models are offered.')
        self.agent_observer_device = QComboBox()
        self.agent_observer_device.addItem('Follow image device', 'auto')
        self.agent_observer_device.addItem('CPU', 'cpu')
        for gpu in installed_gpus:
            self.agent_observer_device.addItem(f"{gpu['name']} · {gpu['total_mib'] / 1024:g} GB", gpu['uuid'])
        self.agent_observer_context = QSpinBox()
        self.agent_observer_context.setRange(2048, 131072)
        self.agent_observer_context.setSingleStep(1024)
        self.agent_observer_context.setValue(OBSERVER_CONTEXT)
        self.agent_observer_context.setToolTip('Context for a separate observer only; the default is 64K tokens. Native vision uses the reasoning model’s own context setting.')
        self.agent_observer_temperature = QDoubleSpinBox()
        self.agent_observer_temperature.setRange(0, 2)
        self.agent_observer_temperature.setDecimals(2)
        self.agent_observer_temperature.setSingleStep(.01)
        self.agent_observer_temperature.setToolTip('Sampling temperature for the separate vision observer only. 0 selects the most likely tokens; higher values add variation but do not guarantee better perception. The main reasoning model is unchanged. Gemma starts at 0.99.')
        self.agent_observer_note = label('', 'muted')
        self.agent_observer_note.setWordWrap(True)
        observer_layout.addWidget(self.agent_observer_auto)
        for title, field in (('Vision observer', self.agent_observer_model),
                             ('Observer device', self.agent_observer_device)):
            observer_layout.addWidget(label(title, 'muted'))
            observer_layout.addWidget(field)
        observer_sampling = QGridLayout()
        for column, (title, field) in enumerate((('Observer context', self.agent_observer_context),
                                                ('Temperature', self.agent_observer_temperature))):
            observer_sampling.addWidget(label(title, 'muted'), 0, column)
            observer_sampling.addWidget(field, 1, column)
            observer_sampling.setColumnStretch(column, 1)
        observer_layout.addLayout(observer_sampling)
        self.agent_observer_advanced = QToolButton()
        self.agent_observer_advanced.setText('Advanced')
        self.agent_observer_advanced.setCheckable(True)
        self.agent_observer_advanced.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.agent_observer_advanced.setArrowType(Qt.ArrowType.RightArrow)
        self.agent_observer_advanced.setToolTip('Image detail, response budget and CPU threads for the separate observer. Collapsing this section keeps its settings.')
        observer_layout.addWidget(self.agent_observer_advanced, 0, Qt.AlignmentFlag.AlignLeft)
        self.agent_observer_advanced_panel = QWidget()
        observer_speed = QGridLayout(self.agent_observer_advanced_panel)
        observer_speed.setContentsMargins(0, 0, 0, 0)
        self.agent_observer_image_tokens = QComboBox()
        for title, value in (('Model default', 0), ('Fast (70)', 70), ('Balanced (140)', 140), ('Detailed (280)', 280)):
            self.agent_observer_image_tokens.addItem(title, value)
        self.agent_observer_image_tokens.setToolTip('Gemma image-token ceiling. Lower detail can be faster but may miss small features. Detailed keeps the current 280-token setting. Other observers use their runtime default.')
        self.agent_observer_max_tokens = QSpinBox()
        self.agent_observer_max_tokens.setRange(0, 65536)
        self.agent_observer_max_tokens.setSingleStep(256)
        self.agent_observer_max_tokens.setSpecialValueText('Off (context limit)')
        self.agent_observer_max_tokens.setToolTip('Maximum generated tokens for one observation, not a target. 0 uses the available context. A low budget can cut off evidence; incomplete or invalid output is still rejected. The reasoner’s output budget is unchanged.')
        self.agent_observer_threads = QSpinBox()
        self.agent_observer_threads.setRange(1, 32)
        self.agent_observer_threads.setToolTip('CPU threads for the separate observer, including prompt processing. Useful for CPU layers; more threads are not always faster. The reasoner’s thread settings are unchanged.')
        for column, (title, field) in enumerate((('Image detail', self.agent_observer_image_tokens),
                ('Output budget', self.agent_observer_max_tokens), ('CPU threads', self.agent_observer_threads))):
            observer_speed.addWidget(label(title, 'muted'), 0, column)
            observer_speed.addWidget(field, 1, column)
            observer_speed.setColumnStretch(column, 1)
        self.agent_observer_advanced_panel.hide()
        self.agent_observer_advanced.toggled.connect(self._toggle_observer_advanced)
        observer_layout.addWidget(self.agent_observer_advanced_panel)
        observer_layout.addWidget(self.agent_observer_note)
        self.agent_observer_auto.setProperty('nextTurnPreference', True)
        self.agent_observer_auto.toggled.connect(self._remember_vision_observer)
        for field in (self.agent_observer_model, self.agent_observer_device, self.agent_observer_context,
                      self.agent_observer_temperature, self.agent_observer_image_tokens,
                      self.agent_observer_max_tokens, self.agent_observer_threads):
            field.setProperty('nextTurnPreference', True)
            signal = field.valueChanged if isinstance(field, (QSpinBox, QDoubleSpinBox)) else field.currentIndexChanged
            signal.connect(self._remember_vision_observer)
        for role in ('reasoning', 'image', 'speech', 'studio'):
            getattr(self, role + '_gpu_device').currentIndexChanged.connect(self._sync_vision_observer_controls)
        self.share_reasoning_voice_gpu = QCheckBox('Keep reasoning and Studio voice on the same GPU')
        self.share_reasoning_voice_gpu.setProperty('nextTurnPreference', True)
        self.share_reasoning_voice_gpu.setToolTip('Cached llama.cpp models can share GPU memory with the Studio voice. '
            'Load voice first; the reasoner fits its offload to available VRAM. Requires sufficient memory and measured streaming speed.')
        device_layout.addWidget(self.share_reasoning_voice_gpu)
        self.start_ollama_button = button("Start Ollama", lambda: self.start_ollama_requested.emit(), "quiet")
        self.start_ollama_button.setToolTip("Start the installed service on this PC if it is stopped.")
        connection_layout.addWidget(self.start_ollama_button)
        self.agent_native_options = QWidget()
        native_layout = QVBoxLayout(self.agent_native_options)
        native_layout.setContentsMargins(0, 0, 0, 0)
        native_layout.setSpacing(9)
        self.agent_model_variant = QComboBox()
        self.agent_model_variant.addItem("BF16 · original precision", "bf16")
        self.agent_model_variant.addItem("Q4_K_M · local quantized derivative", "q4_k_m")
        self.agent_model_variant.addItem("Huihui · Q4_K_M", "huihui_q4_k_m")
        self.agent_model_variant.setItemData(2, "Experimental checkpoint. Local checks returned correct arithmetic but added unwanted prose and JSON fences. Original weights remain available for comparison.", Qt.ItemDataRole.ToolTipRole)
        self.agent_model_variant.setCurrentIndex(self.agent_model_variant.findData(DEFAULTS.get("agent_model_variant", "bf16")))
        self.agent_model_variant.setToolTip("Choose cached native weights. Original Q4 retains neuron controls. Huihui is a separate model without validated neuron controls; its replies use zero steering while preserving your original doses. Changing weights reloads the runtime on the next request.")
        self.agent_native_threads = QSpinBox()
        self.agent_native_threads.setRange(1, 256)
        self.agent_native_threads.setValue(DEFAULTS.get("agent_native_threads", 12))
        self.agent_native_threads.valueChanged.connect(self._sync_vision_observer_controls)
        self.agent_native_batch_threads = QSpinBox()
        self.agent_native_batch_threads.setRange(1, 256)
        self.agent_native_batch_threads.setValue(DEFAULTS.get("agent_native_batch_threads", 8))
        self.agent_native_batch_threads.setToolTip("Threads for prompt processing in local llama.cpp. Qwen4 on Strata uses this count for its image reader. The reasoning worker uses CPU threads above.")
        self.agent_gpu_layers = QSpinBox()
        self.agent_gpu_layers.setRange(0, 34)
        self.agent_gpu_layers.setValue(DEFAULTS.get("agent_gpu_layers", 0))
        self.agent_gpu_layers.setSpecialValueText("0 · CPU only")
        self.agent_native_threads.setToolTip("CPU worker threads for Pandora-managed reasoning and local Ollama. More threads are not always faster; leave capacity for the desktop. An external llama.cpp server sets its own threads.")
        connection_layout.addWidget(label("CPU threads", "muted"))
        connection_layout.addWidget(self.agent_native_threads)
        self.agent_batch_threads_label = label("Prompt CPU threads", "muted")
        self.agent_batch_threads_label.setBuddy(self.agent_native_batch_threads)
        connection_layout.addWidget(self.agent_batch_threads_label)
        connection_layout.addWidget(self.agent_native_batch_threads)
        self.agent_gpu_layers.setToolTip("GPU offload placements for the compatible native steering model, including its output and any retained draft block. Zero uses CPU. The maximum and full-offload count depend on that model's architecture. This control does not set offload for other cached models; their runtimes fit available memory.")
        for title, field in (("Cached weight precision", self.agent_model_variant),
                             ("GPU layers", self.agent_gpu_layers)):
            native_layout.addWidget(label(title, "muted"))
            native_layout.addWidget(field)
        self.agent_compute_note = label("", "muted", True)
        native_layout.addWidget(self.agent_compute_note)
        acceleration_layout.addWidget(self.agent_native_options)
        self.agent_provider.setToolTip("Settings apply on the next reply. Models stay resident between turns. Changing model, compute or context may reload the runtime. Saving never downloads a model.")
        self.agent_model_empty = QWidget()
        empty_layout = QHBoxLayout(self.agent_model_empty)
        empty_layout.setContentsMargins(0, 0, 0, 0)
        empty_layout.addWidget(label('No model found for this provider. Set one up, or refresh after starting its local service.', 'muted', True), 1)
        self.agent_model_setup_button = button('Set up models…', self.installation_setup_requested.emit, 'quiet')
        self.agent_model_setup_button.setToolTip('Review available model and runtime setup. For an existing model, choose its provider above and Refresh models instead.')
        empty_layout.addWidget(self.agent_model_setup_button)
        runtime_layout.addWidget(self.agent_model_empty)
        shortcuts = QHBoxLayout()
        shortcuts.addWidget(button('Refresh models', self.refresh_requested.emit, 'quiet'))
        shortcuts.addWidget(button('Devices…', lambda: self.agent_sections.reveal(self.reasoning_gpu_device), 'quiet'))
        shortcuts.addWidget(button('Image understanding…', lambda: self.agent_sections.reveal(self.agent_observer_auto), 'quiet'))
        shortcuts.addWidget(button('Limits && Context…', lambda: self.agent_sections.reveal(self.limits_panel), 'quiet'))
        runtime_layout.addLayout(shortcuts)
        self.agent_sections.add_card(runtime)
        from .agent_web_ui import AgentWebControls
        self.agent_web_controls = AgentWebControls()
        self.agent_web_access_enabled = self.agent_web_controls.access
        self.agent_web_interaction_enabled = self.agent_web_controls.interaction
        self.agent_web_allowed_sites_button = self.agent_web_controls.edit_sites
        self.agent_browser_button = self.agent_web_controls.open_browser
        self.agent_web_controls.policy_changed.connect(self.agent_web_policy_changed.emit)
        self.agent_web_controls.browser_requested.connect(self.agent_browser_requested.emit)
        from .website_themes import DEFAULT_WEBSITE_THEME, WEBSITE_THEMES
        websites, websites_layout = panel()
        self.project_websites_card = websites
        websites_layout.addWidget(label('Project websites', 'section'))
        theme_row = QHBoxLayout()
        theme_row.addWidget(label('Shared theme', 'muted'))
        self.website_theme = QComboBox()
        self.website_theme.setAccessibleName('Progress and Profile website theme')
        self.website_theme.setProperty('nextTurnPreference', True)
        for theme_id, theme in WEBSITE_THEMES.items():
            self.website_theme.addItem(theme['label'], theme_id)
            self.website_theme.setItemData(self.website_theme.count() - 1, theme['style'], Qt.ItemDataRole.ToolTipRole)
        self.website_theme.setCurrentIndex(self.website_theme.findData(DEFAULT_WEBSITE_THEME))
        self.website_theme.setToolTip('Shared appearance for Progress and Profile. Save settings to retain this choice. '
            'The local website updater applies this theme to both generated sites. '
            'Research tables, charts, software and 3D work share the same theme. Legacy HTML is preserved; nothing is published online.')
        theme_row.addWidget(self.website_theme, 1)
        websites_layout.addLayout(theme_row)
        self.website_auto_update = QCheckBox('Auto update websites')
        self.website_auto_update.setChecked(True)
        self.website_auto_update.setProperty('nextTurnPreference', True)
        self.website_auto_update.setToolTip('Build local Progress and Profile pages from saved work without model inference. '
            'Save settings to apply. Turning this off preserves the last generated pages. '
            'The updater never publishes online or changes the agent’s research files.')
        websites_layout.addWidget(self.website_auto_update)
        websites_layout.addWidget(label('Saved work updates both local sites.', 'muted'))
        sampler, sampler_layout = panel()
        sampler_layout.addWidget(label("Generation tuning", "section"))
        self.agent_samplers = {}
        for key, title, minimum, maximum, default, formatter in (
            ("agent_temperature", "Temperature", 0, 200, 0, lambda n: f"{n / 100:.2f}"),
            ("agent_top_p", "Top-p", 1, 100, 90, lambda n: f"{n / 100:.2f}"),
            ("agent_top_k", "Top-k", 0, 100, 20, lambda n: "Off" if not n else str(n)),
            ("agent_min_p", "Min-p", 0, 50, 0, lambda n: "Off" if not n else f"{n / 100:.2f}"),
        ):
            self._add_agent_slider(sampler_layout, self.agent_samplers, key, title, minimum, maximum, default, formatter)
            detail = {"agent_temperature": "Variation in word choice. Zero uses deterministic greedy decoding. Lower values do not guarantee accuracy.",
                      "agent_top_p": "Keep candidates whose cumulative probability reaches this threshold.",
                      "agent_top_k": "Limit the number of candidate tokens. Zero removes this limit.",
                      "agent_min_p": "llama.cpp models: drop tokens below this fraction of the top token's probability, keeping confident IDs and values exact. Zero disables it."}[key]
            self.agent_samplers[key].setToolTip(detail + " The native runtime does not use top-p or top-k at temperature 0.")
        self.agent_max_tokens = QSpinBox()
        self.agent_max_tokens.setRange(0, 65536)
        self.agent_max_tokens.setSpecialValueText("Until context is full")
        self.agent_max_tokens.setSingleStep(128)
        self.agent_max_tokens.setValue(0)
        self.agent_max_tokens.setToolTip("Zero removes the fixed response limit. Generation continues until completion, Stop, or the available model context is full.")
        self.agent_max_tokens.valueChanged.connect(self._sync_vision_observer_controls)
        self.agent_context = QSpinBox()
        self.agent_context.setRange(1024, 262144)
        self.agent_context.setSingleStep(1024)
        self.agent_context.setValue(DEFAULTS['agent_context'])
        self.agent_reasoning_budget = QSpinBox()
        self.agent_reasoning_budget.setRange(64, 131072)
        self.agent_reasoning_budget.setSingleStep(256)
        self.agent_reasoning_budget.setValue(DEFAULTS['agent_reasoning_budget'])
        self.agent_reasoning_budget.setProperty('nextTurnPreference', True)
        self.agent_reasoning_budget.setToolTip('Maximum thinking tokens per request for cached Qwen and Dory. Routing, routine calls and available space can lower this ceiling. Applies on the next turn.')
        self.agent_route_reasoning_budget = QSpinBox()
        self.agent_lookup_reasoning_budget = QSpinBox()
        for key, tip in (
                ('agent_route_reasoning_budget', 'Thinking ceiling for choosing the next action or tool. Uses the smaller of this value, the overall thinking budget and available output space. A ceiling, not a target.'),
                ('agent_lookup_reasoning_budget', 'Thinking ceiling for lookups, continuations, tool confirmations and corrections to rejected inputs. The overall thinking budget and available output space also apply.')):
            field = getattr(self, key)
            field.setRange(64, 131072); field.setSingleStep(256); field.setValue(DEFAULTS[key])
            field.setProperty('nextTurnPreference', True); field.setToolTip(tip + ' Applies on the next turn; does not reload model weights.')
        context_column.addWidget(label('Context window · tokens', 'muted'))
        context_column.addWidget(self.agent_context)
        for title, field in (("Maximum generated tokens", self.agent_max_tokens), ("Thinking tokens · per decision", self.agent_reasoning_budget),
                             ("Action selection · tokens", self.agent_route_reasoning_budget),
                             ("Routine steps · tokens", self.agent_lookup_reasoning_budget)):
            sampler_layout.addWidget(label(title, "muted"))
            sampler_layout.addWidget(field)
        for card in (acceleration, devices, observer, controller, specialist, connections):
            self.agent_sections.add_card(card, advanced=True)
        from .limits_ui import LimitsPanel
        limits_card, limits_layout = panel()
        limits_layout.addWidget(label("Limits & context", "section"))
        self.limits_panel = LimitsPanel()
        self.limits_panel.generationRequested.connect(lambda: self.agent_sections.reveal(self.agent_context))
        self.workspace_read_chars = self.limits_panel.rows['workspace_read_chars'][1]
        self.agent_strata_vision_min_tokens = self.limits_panel.vision_min_tokens
        self.agent_strata_vision_max_tokens = self.limits_panel.vision_max_tokens
        limits_layout.addWidget(self.limits_panel)
        self.agent_sections.add_card(limits_card, advanced=True)
        behavior, behavior_layout = panel()
        self.personality_card = behavior
        behavior_layout.addWidget(label("Personality", "section"))
        self.agent_style_note = label("Generated prompt active", "muted", True)
        self.agent_style_note.setToolTip("These sliders shape the generated system prompt. They do not edit neurons or replace accuracy instructions. An exact system prompt bypasses them.")
        behavior_layout.addWidget(self.agent_style_note)
        behavior_layout.addWidget(button("Edit full initialization prompt  →", self._show_prompt_editor, "quiet"))
        for key, name, low, high, default in (
            ("warmth", "Warmth", "Reserved", "Affectionate", 60),
            ("playfulness", "Playfulness", "Serious", "Mischievous", 85),
            ("humor", "Humor", "Straightforward", "Frequent wit", 80),
            ("boldness", "Boldness", "Understated", "Outspoken", 75),
            ("energy", "Energy", "Relaxed", "Animated", 80),
            ("empathy", "Empathy", "Matter-of-fact", "Considerate", 65),
            ("directness", "Directness", "Gentle framing", "Get to the point", 75),
            ("curiosity", "Curiosity", "Task focused", "Exploratory", 60),
            ("verbosity", "Verbosity", "Brief", "Detailed", 35),
            ("formality", "Formality", "Conversational", "Formal", 15),
        ):
            self._add_slider(behavior_layout, self.persona_sliders, key, name, low, high, default)
        self._build_neural_card(self.agent_sections.advanced)
        self.agent_sections.add_card(sampler, advanced=True)
        layout.addWidget(self.agent_sections, 1)
        self.agent_provider.currentIndexChanged.connect(self._agent_provider_changed)
        self.agent_model_variant.currentIndexChanged.connect(self._sync_agent_controls)
        self.agent_gpu_layers.valueChanged.connect(self._sync_agent_controls)
        self.agent_context.valueChanged.connect(self._sync_vision_observer_controls)
        self._sync_agent_controls()
        return page

    def _images_page(self):
        from .settings_sections import SettingsSections
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(27, 24, 27, 7)
        layout.setSpacing(18)
        heading = QHBoxLayout()
        image_heading = section("Images")
        image_heading.findChild(QLabel, "title").setWordWrap(True)
        image_heading.setMinimumWidth(0)
        heading.addWidget(image_heading, 1)
        self.save_image_button = button("Save settings", lambda: self.save_image_requested.emit(self.settings()), "primary")
        self.save_image_button.setToolTip("Save all image and mesh defaults, references and prompt instructions from both Basic and Advanced. This does not start generation.")
        self.save_image_button.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        heading.addWidget(self.save_image_button)
        self.delete_images_button = button('Delete all images', self.delete_images_requested.emit, 'quiet')
        self.delete_images_button.setToolTip(
            'Permanently delete Pandora generated images, local image references and image records in one click. '
            'Stops active work and pauses idle/mic. External originals, cached models and recovery archives remain.')
        layout.addLayout(heading)
        self.image_sections = SettingsSections()
        self.image_sections.tabs.setTabToolTip(0, "Image requests, references, previews and image or mesh model choices.")
        self.image_sections.tabs.setTabToolTip(1, "Compute, sampling, mesh detail, workflow instructions and cleanup. All values are retained when switching tabs.")
        self.images_scroll = self.image_sections.basic_scroll
        self.images_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        columns = QHBoxLayout()
        columns.setSpacing(16)
        left = QVBoxLayout()
        left.setSpacing(15)
        request_card, request_layout = panel()
        request_heading = QHBoxLayout()
        request_heading.addWidget(label("Create image", "section"), 1)
        request_layout.addLayout(request_heading)
        self.image_request = QTextEdit()
        self.image_request.setAcceptRichText(False)
        self.image_request.setPlaceholderText("Describe your image, or leave this blank to illustrate the current conversation…")
        self.image_request.setMinimumHeight(95)
        self.image_request.setMaximumHeight(150)
        self.image_request.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        request_layout.addWidget(self.image_request)
        self.image_use_agent_prompt = QCheckBox("Agent-crafted prompt")
        self.image_use_agent_prompt.setChecked(True)
        self.image_use_agent_prompt.setToolTip("Use the local reasoning model and the image instruction in Advanced to craft the prompt. Turn off to send your request directly to the image model.")
        request_layout.addWidget(self.image_use_agent_prompt)
        references = QHBoxLayout()
        self.choose_image_references_button = button("References…", self.choose_image_references_requested.emit, "quiet")
        self.choose_image_references_button.setToolTip("Select up to 8 local PNG or JPEG images to condition the next generation. More references increase CPU cost. Selection does not start a render.")
        self.clear_image_references_button = button("Clear selection", lambda: self.set_image_references([]), "quiet")
        self.clear_image_references_button.setToolTip('Deselect references without deleting their files.')
        references.addWidget(self.choose_image_references_button)
        references.addWidget(self.clear_image_references_button)
        references.addStretch()
        request_layout.addLayout(references)
        self.image_references_label = label("No reference images selected", "muted", True)
        self.image_references_label.setTextFormat(Qt.TextFormat.PlainText)
        request_layout.addWidget(self.image_references_label)
        self.generate_image_button = button("Generate image", lambda: self.generate_image_requested.emit(self.image_request.toPlainText().strip()), "primary")
        self.generate_image_button.setToolTip('Queue your own image request while the agent works. Requests share the image renderer and run in order.')
        self.stop_image_button = button("Stop", self.stop_image_requested.emit, "quiet")
        self.stop_image_button.setToolTip("Cancel image generation independently of voice and chat.")
        request_heading.addWidget(self.stop_image_button)
        request_heading.addWidget(self.generate_image_button)
        self.image_status_label = label("Checking the local image runtime…", "muted", True)
        self.image_status_label.setTextFormat(Qt.TextFormat.PlainText)
        request_layout.addWidget(self.image_status_label)
        left.addWidget(request_card)
        result_card, result_layout = panel()
        library_actions = QHBoxLayout()
        library_actions.addWidget(label("Preview and library", "section"), 1)
        self.image_library_button = button('Browse images', self.open_image_library, 'quiet')
        self.image_library_button.setToolTip('Browse generated images and project artwork or Blender renders in the agent’s local workspace, including earlier workspaces. Does not interrupt the agent.')
        library_actions.addWidget(self.image_library_button)
        result_layout.addLayout(library_actions)
        self.saved_images = QComboBox()
        self.saved_images.setAccessibleName('Saved images')
        self.saved_images.setPlaceholderText('Saved images')
        self.saved_images.setToolTip('Saved images · choose a completed render to preview')
        self.saved_images.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.saved_images.setMinimumContentsLength(10)
        self.saved_images.activated.connect(lambda index: self.saved_image_selected.emit(self.saved_images.itemData(index)))
        result_layout.addWidget(self.saved_images)
        result_heading = QHBoxLayout()
        self.open_image_button = button("Open fullscreen", self._open_generated_image, "quiet")
        self.open_image_button.setEnabled(False)
        result_heading.addWidget(self.open_image_button)
        self.delete_saved_image_button = button('Delete image',
            lambda: self.delete_saved_image_requested.emit(self.saved_images.currentData() or ''), 'quiet')
        self.delete_saved_image_button.setToolTip('Permanently delete this generated image and its active saved references in one click. Pauses work during removal. Other images and conversation text remain. Existing recovery backups, fallback checkpoints and optional logs are retained.')
        self.delete_saved_image_button.setEnabled(False)
        result_heading.addWidget(self.delete_saved_image_button)
        result_layout.addLayout(result_heading)
        self.image_preview = LocalImagePreview(300)
        result_layout.addWidget(self.image_preview)
        self.image_result_metadata = label("", "muted", True)
        self.image_result_metadata.setTextFormat(Qt.TextFormat.PlainText)
        self.image_result_metadata.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        result_layout.addWidget(self.image_result_metadata)
        self.image_result_prompt = label("", "muted", True)
        self.image_result_prompt.setTextFormat(Qt.TextFormat.PlainText)
        self.image_result_prompt.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        result_layout.addWidget(self.image_result_prompt)
        result_layout.addStretch()
        left.addStretch()
        controls, controls_layout = panel()
        controls_layout.addWidget(label("Image defaults", "section"))
        self.image_model = QComboBox()
        self.image_model.addItem("FLUX.2 klein 4B · Q4", "flux2-klein-4b-q4")
        self.image_model.addItem("FLUX.2 Klein · Huihui encoder", "flux2-klein-4b-huihui-q4")
        self.image_model.addItem("SDXL Turbo · FP16", "sdxl-turbo-fp16")
        self.image_model.addItem("DreamShaper 8 · SD 1.5", "dreamshaper-8")
        self.image_model.setItemData(1, "Experimental Huihui Qwen3 text encoder with the existing FLUX.2 Klein diffusion model. This is an encoder change, not a new diffusion model.", Qt.ItemDataRole.ToolTipRole)
        self.image_model.setAccessibleName("Image model")
        self.image_model.setToolTip("Choose a cached local image model. Selecting one does not download it. Compute and sampling are in Advanced; supported reference inputs and settings vary by model.")
        controls_layout.addWidget(self.image_model)
        tuning_card, tuning_layout = panel()
        tuning_layout.addWidget(label("Compute and generation", "section"))
        tuning_layout.addWidget(label("Image compute", "muted"))
        self.image_compute_mode = QComboBox()
        for title, mode, hint in (
                ("Auto", "auto", "Keep reasoning on its GPU. Each queued image renders on the image GPU when that card is not the reasoner's, no live voice, recording or training needs it and enough memory is already free (nothing is unloaded; the image worker exits after the render); otherwise on CPU with a limited thread budget. Conversation continues while images render."),
                ("CPU", "cpu", "Render images on CPU and preserve GPU memory for voice."),
                ("Shared GPU", "gpu_shared", "Render images on GPU and keep voice on GPU. Free dedicated VRAM is checked before rendering; a request that does not fit is rejected without switching to CPU."),
                ("GPU priority", "gpu_image_priority", "Runs images on the selected Image GPU. Reasoning and voice sharing that GPU move to CPU; speech assigned to a different GPU stays there. Switching modes reloads affected workers once. Voice settings and image references are preserved.")):
            self.image_compute_mode.addItem(title, mode)
            self.image_compute_mode.setItemData(self.image_compute_mode.count() - 1, hint, Qt.ItemDataRole.ToolTipRole)
        self.image_compute_mode.setCurrentIndex(self.image_compute_mode.findData(DEFAULTS.get("image_compute_mode", "cpu")))
        self.image_compute_mode.setAccessibleName("Image compute")
        self.image_compute_mode.setToolTip(self.image_compute_mode.currentData(Qt.ItemDataRole.ToolTipRole))
        tuning_layout.addWidget(self.image_compute_mode)
        self.image_sliders = {}
        self._add_agent_slider(tuning_layout, self.image_sliders, "image_steps", "Steps", 1, 8, 4, str)
        self._add_agent_slider(tuning_layout, self.image_sliders, "image_guidance", "Guidance", 10, 50, 10, lambda n: f"{n / 10:.1f}")
        self.image_sliders["image_steps"].setToolTip("Denoising iterations. This distilled model is designed for 4 steps; other values are experimental and may reduce quality.")
        self.image_sliders["image_guidance"].setToolTip("Strength of prompt guidance. This distilled model is designed for 1.0; other values are experimental and may reduce quality.")
        dimensions = QHBoxLayout()
        for key, title in (("image_width", "Width"), ("image_height", "Height")):
            column = QVBoxLayout()
            column.addWidget(label(title, "muted"))
            combo = QComboBox()
            for size in (256, 512, 768, 1024):
                combo.addItem(f"{size} px", size)
            combo.setCurrentIndex(1)
            combo.setToolTip("Output size in pixels. Larger images need more memory and time.")
            combo.setAccessibleName(title)
            setattr(self, key, combo)
            column.addWidget(combo)
            dimensions.addLayout(column, 1)
        controls_layout.addLayout(dimensions)
        tuning_layout.addWidget(label("Seed", "muted"))
        self.image_seed = QSpinBox()
        self.image_seed.setRange(0, 2147483647)
        self.image_seed.setValue(0)
        self.image_seed.setAccessibleName("Image seed")
        self.image_seed.setToolTip("Fixed seed. Reuse the same seed, prompt and settings to compare changes.")
        tuning_layout.addWidget(self.image_seed)
        # DreamShaper 8 (SD 1.5) sampling controls; other models keep their fixed sampler.
        self.image_sampling_card, sampling_layout = panel()
        self.dreamshaper_title = label("DreamShaper options", "section")
        sampling_layout.addWidget(self.dreamshaper_title)
        self.image_sampler = QComboBox()
        for title, value, hint in (
                ("Euler", "euler", "Plain Euler sampler; fast and stable."),
                ("Euler a", "euler_a", "Ancestral Euler: adds fresh noise each step, so results vary more."),
                ("DPM++ 2M", "dpm++2m", "Commonly recommended for DreamShaper 8, especially with the Karras scheduler."),
                ("DPM++ 2M v2", "dpm++2mv2", "Variant of DPM++ 2M."),
                ("DPM++ 2S a", "dpm++2s_a", "Ancestral second-order sampler; slower per step."),
                ("Heun", "heun", "Second-order sampler; about twice the time per step."),
                ("DPM2", "dpm2", "Second-order DPM sampler."),
                ("LMS", "lms", "Linear multistep sampler."),
                ("iPNDM", "ipndm", "Pseudo-numerical sampler; good at low step counts."),
                ("iPNDM v", "ipndm_v", "Variable-step iPNDM."),
                ("DDIM (trailing)", "ddim_trailing", "DDIM with trailing timesteps.")):
            self.image_sampler.addItem(title, value)
            self.image_sampler.setItemData(self.image_sampler.count() - 1, hint, Qt.ItemDataRole.ToolTipRole)
        self.image_sampler.setAccessibleName("Sampler")
        self.image_sampler.setToolTip("Sampling method for DreamShaper 8.")
        self.image_scheduler = QComboBox()
        for title, value in (("Runtime default", "default"), ("Karras", "karras"), ("Discrete", "discrete"),
                             ("Exponential", "exponential"), ("AYS", "ays"), ("GITS", "gits"),
                             ("SGM uniform", "sgm_uniform"), ("Simple", "simple"), ("Smoothstep", "smoothstep")):
            self.image_scheduler.addItem(title, value)
        self.image_scheduler.setAccessibleName("Scheduler")
        self.image_scheduler.setToolTip("Noise schedule. Karras pairs well with DPM++ 2M.")
        self.image_clip_skip = QComboBox()
        for title, value in (("Model default", 0), ("1", 1), ("2", 2)):
            self.image_clip_skip.addItem(title, value)
        self.image_clip_skip.setAccessibleName("CLIP skip")
        self.image_clip_skip.setToolTip("How many final text-encoder layers to skip. 2 changes style; the model works with 1 or 2.")
        sampling = QHBoxLayout()
        for title, combo in (("Sampler", self.image_sampler), ("Schedule", self.image_scheduler), ("CLIP skip", self.image_clip_skip)):
            column = QVBoxLayout()
            column.addWidget(label(title, "muted"))
            column.addWidget(combo)
            sampling.addLayout(column, 1)
        sampling_layout.addLayout(sampling)
        self.image_clothing_profile = QCheckBox("Clothing preset")
        self.image_clothing_profile.setChecked(True)
        self.image_clothing_profile.setToolTip(
            "Use DPM++ 2M with Karras, 28 steps and guidance 8 for the character’s isolated clothing part images "
            "(design project tops and bottoms). These settings aim to keep the garment alone. "
            "Uncheck to use the settings above for them too.")
        sampling_layout.addWidget(self.image_clothing_profile)
        self.image_instruction_experiment = QCheckBox("Alternate clothing guidance")
        self.image_instruction_experiment.setChecked(True)
        self.image_instruction_experiment.setToolTip(
            'When checked, every other clothing part attempt starts with the "System Instruction:" and "<INSTRUCTION>:" '
            "lines. Uncheck to leave them out; attempts then use the product framings (flat lay, hanger, midair) only.")
        sampling_layout.addWidget(self.image_instruction_experiment)
        self.image_person_edit = QCheckBox("Remove people from clothing images")
        self.image_person_edit.setChecked(True)
        self.image_person_edit.setToolTip(
            'When a clothing part image fails review because a person is in it, the next attempt sends that image to '
            'FLUX.2 klein with "Remove the person from the image." Uncheck to always draw new images with DreamShaper.')
        sampling_layout.addWidget(self.image_person_edit)
        sources = label('<a href="https://github.com/leejet/stable-diffusion.cpp/blob/master/docs/flux2.md" style="color:#A7B5F8">FLUX runtime guide ↗</a><br><a href="https://huggingface.co/black-forest-labs/FLUX.2-klein-4B" style="color:#A7B5F8">FLUX model card ↗</a>', "muted", True)
        sources.setOpenExternalLinks(True)
        sources.setTextInteractionFlags(Qt.TextInteractionFlag.TextBrowserInteraction)
        tuning_layout.addWidget(sources)
        shortcuts = QHBoxLayout()
        self.image_settings_button = button("Image settings…", lambda: self.image_sections.reveal(tuning_card), "quiet")
        self.image_settings_button.setToolTip("Open Advanced compute, steps, guidance, seed and model-specific sampling settings. Opening the view does not change them.")
        self.image_instruction_button = button("Prompt instruction…", lambda: self.image_sections.reveal(instruction_card), "quiet")
        self.image_instruction_button.setToolTip("Open the full instruction used when the agent crafts an image prompt. Direct prompt mode bypasses it.")
        shortcuts.addWidget(self.image_settings_button)
        shortcuts.addWidget(self.image_instruction_button)
        shortcuts.addStretch()
        controls_layout.addLayout(shortcuts)
        left.insertWidget(0, controls)
        columns.addLayout(left, 1)
        columns.addWidget(result_card, 1)
        self.image_sections.basic.addLayout(columns)
        self.image_sections.add_card(tuning_card, advanced=True)
        self.image_sections.add_card(self.image_sampling_card, advanced=True)
        instruction_card, instruction_layout = panel()
        instruction_layout.addWidget(label("Prompt instruction", "section"))
        self.image_prompt_instruction = QTextEdit()
        self.image_prompt_instruction.setAcceptRichText(False)
        self.image_prompt_instruction.setToolTip("Complete system instruction used when the agent crafts an image prompt. Conversation supplies the scene context. Direct-prompt mode bypasses it. Save settings to keep edits.")
        self.image_prompt_instruction.setMinimumHeight(180)
        self.image_prompt_instruction.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        self.image_prompt_instruction.setPlainText(str(DEFAULTS.get("image_prompt_instruction", "")))
        instruction_layout.addWidget(self.image_prompt_instruction)
        instruction_actions = QHBoxLayout()
        self.reset_image_prompt_button = button("Reset instruction", self._reset_image_prompt, "quiet")
        instruction_actions.addWidget(self.reset_image_prompt_button)
        instruction_actions.addStretch()
        instruction_layout.addLayout(instruction_actions)
        self.image_sections.add_card(instruction_card, advanced=True)
        self.image_sections.add_card(self._mesh_settings_card())
        self.image_sections.add_card(self.mesh_advanced_card, advanced=True)
        cleanup_card, cleanup_layout = panel()
        cleanup_layout.addWidget(label("Cleanup", "section"))
        cleanup_layout.addWidget(self.delete_images_button, alignment=Qt.AlignmentFlag.AlignLeft)
        self.image_sections.add_card(cleanup_card, advanced=True)
        layout.addWidget(self.image_sections, 1)
        self._sync_image_controls()
        self._image_slider_model = self.image_model.currentData()
        self.image_model.currentIndexChanged.connect(self._image_model_changed)
        self.image_compute_mode.currentIndexChanged.connect(self._image_compute_mode_changed)
        self.set_image_references([])
        return page

    def _mesh_settings_card(self):
        """Shape-model defaults; agent design_generate_mesh values can override them."""
        from .hunyuan3d_contract import MV_VARIANTS, OCTREE_RESOLUTIONS
        card, layout = panel()
        heading = label("3D mesh defaults", "section")
        heading.setToolTip("Shape models run locally, offline once downloaded on the Models page. "
                           "These are defaults; the agent can choose different settings for an individual mesh request.")
        layout.addWidget(heading)
        self.mesh_model = QComboBox()
        for title, value, hint in (
                ("Hunyuan3D-2mv · multi-view", "hunyuan3d-2mv",
                 "Default. Meshes a part from its front, left, back and right views (design_generate_views), or from one image."),
                ("Hunyuan3D-2.1 · one image", "hunyuan3d-2.1",
                 "The earlier single-image model (7.4 GB; needs about 10 GB free on the GPU).")):
            self.mesh_model.addItem(title, value)
            self.mesh_model.setItemData(self.mesh_model.count() - 1, hint, Qt.ItemDataRole.ToolTipRole)
        self.mesh_model.setAccessibleName("Mesh model")
        self.mesh_model.setToolTip("Shape model used for agent mesh requests. Selecting a model does not start generation or download it. "
                                   "If it is not installed, the other installed model is used and named in the result.")
        self.mesh_mv_variant = QComboBox()
        for key, row in MV_VARIANTS.items():
            self.mesh_mv_variant.addItem(row['label'], key)
        self.mesh_mv_variant.setAccessibleName("Multi-view variant")
        self.mesh_mv_variant.setToolTip("Each variant is its own 4.9 GB download on the Models page. Standard gives the "
                                        "best shapes; Fast and Turbo trade some detail for speed. Changing it sets its "
                                        "recommended steps and FlashVDM in Advanced.")
        models = QHBoxLayout()
        for title, widget in (("Model", self.mesh_model), ("Variant", self.mesh_mv_variant)):
            widget.setMinimumWidth(0)
            widget.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            widget.setMinimumContentsLength(14)
            column = QVBoxLayout()
            column.addWidget(label(title, "muted"))
            column.addWidget(widget)
            models.addLayout(column, 1)
        layout.addLayout(models)
        self.mesh_status_label = label("", "muted", True)
        self.mesh_status_label.setTextFormat(Qt.TextFormat.PlainText)
        self.mesh_status_label.setToolTip("Readiness of the selected local mesh model and runtime. Download missing components from Models.")
        layout.addWidget(self.mesh_status_label)
        self.mesh_settings_button = button("Mesh settings…", lambda: self.image_sections.reveal(self.mesh_advanced_card), "quiet")
        self.mesh_settings_button.setToolTip("Open Advanced mesh compute, precision, geometry detail and reference-view options. No generation starts.")
        layout.addWidget(self.mesh_settings_button, alignment=Qt.AlignmentFlag.AlignLeft)

        self.mesh_advanced_card, details = panel()
        details.addWidget(label("Mesh settings", "section"))
        self.mesh_compute_mode = QComboBox()
        for title, mode, hint in (
                ("Reasoning GPU · exclusive", "exclusive",
                 "Uses the configured reasoning GPU unless a mesh-device override is set. Releases reasoning weights for mesh generation and reloads them afterwards."),
                ("Image GPU · offload", "offload",
                 "Streams the shape model to the image GPU so the reasoner stays loaded; slower."),
                ("CPU", "cpu", "No GPU; very slow, intended for testing.")):
            self.mesh_compute_mode.addItem(title, mode)
            self.mesh_compute_mode.setItemData(self.mesh_compute_mode.count() - 1, hint, Qt.ItemDataRole.ToolTipRole)
        self.mesh_compute_mode.setAccessibleName("Mesh compute")
        self.mesh_compute_mode.setToolTip("Exclusive uses the reasoning GPU and temporarily releases its model. Offload uses the image GPU "
                                          "while retaining the reasoner. CPU is much slower. Device assignments are configured in Agent Config.")
        self.mesh_dtype = QComboBox()
        self.mesh_dtype.addItem("Float16", "float16")
        self.mesh_dtype.addItem("Float32", "float32")
        self.mesh_dtype.setToolTip("Float16 uses less memory and is the normal choice. Float32 needs more memory; use it if your GPU "
                                  "has half-precision compatibility problems, such as empty meshes on some GTX 16-series cards.")
        self.mesh_dtype.setAccessibleName("Mesh precision")
        compute = QHBoxLayout()
        for title, widget in (("Compute", self.mesh_compute_mode), ("Precision", self.mesh_dtype)):
            widget.setMinimumWidth(0)
            column = QVBoxLayout()
            column.addWidget(label(title, "muted"))
            column.addWidget(widget)
            compute.addLayout(column, 1)
        details.addLayout(compute)
        numbers = QHBoxLayout()
        self.mesh_steps = QSpinBox()
        self.mesh_steps.setRange(5, 100)
        self.mesh_steps.setToolTip("Shape diffusion steps. Standard 50, Fast 30, Turbo 5.")
        self.mesh_guidance = QDoubleSpinBox()
        self.mesh_guidance.setRange(1.0, 15.0)
        self.mesh_guidance.setSingleStep(.5)
        self.mesh_guidance.setDecimals(1)
        self.mesh_guidance.setToolTip("How closely the shape follows the images (5 is Tencent's default).")
        self.mesh_octree_resolution = QComboBox()
        for size in OCTREE_RESOLUTIONS:
            self.mesh_octree_resolution.addItem(f"Surface {size}", size)
        self.mesh_octree_resolution.setToolTip("Surface extraction detail: 384 is Tencent's recommendation for the multi-view model; 512 is slower.")
        self.mesh_face_limit = QSpinBox()
        self.mesh_face_limit.setRange(2000, 400000)
        self.mesh_face_limit.setSingleStep(5000)
        self.mesh_face_limit.setToolTip("The mesh is reduced to at most this many faces.")
        for title, widget in (("Steps", self.mesh_steps), ("Guidance", self.mesh_guidance),
                              ("Detail", self.mesh_octree_resolution), ("Face limit", self.mesh_face_limit)):
            column = QVBoxLayout()
            column.addWidget(label(title, "muted"))
            widget.setAccessibleName("Mesh " + title.lower())
            column.addWidget(widget)
            numbers.addLayout(column, 1)
        details.addLayout(numbers)
        self.mesh_flashvdm = QCheckBox("Fast surface decoding")
        self.mesh_flashvdm.setAccessibleName("FlashVDM surface decoding")
        self.mesh_flashvdm.setToolTip("Hierarchical decoding with adaptive key selection on the model's own decoder; "
                                      "much faster at 384 and 512 with a small loss of fine detail. Uses FlashVDM; Turbo is designed for it.")
        details.addWidget(self.mesh_flashvdm)
        self.mesh_remove_background = QComboBox()
        for title, value in (("Auto", "auto"), ("Remove", "remove"), ("Keep", "keep")):
            self.mesh_remove_background.addItem(title, value)
        self.mesh_remove_background.setAccessibleName("Mesh background")
        self.mesh_remove_background.setToolTip("Auto removes the background unless the source already has transparency. Remove always processes it. "
                                               "Keep leaves the source unchanged; useful for prepared transparent references.")
        self.mesh_view_size = QComboBox()
        for size in (512, 768, 1024):
            self.mesh_view_size.addItem(f"{size} px", size)
        self.mesh_view_size.setToolTip("Size of the FLUX.2 klein images design_generate_views makes for each view.")
        self.mesh_view_size.setAccessibleName("Multi-view image size")
        extras = QHBoxLayout()
        for title, widget in (("Background", self.mesh_remove_background), ("View size", self.mesh_view_size)):
            column = QVBoxLayout()
            column.addWidget(label(title, "muted"))
            column.addWidget(widget)
            extras.addLayout(column, 1)
        details.addLayout(extras)
        self.mesh_green_form = QCheckBox("Use clothing form")
        self.mesh_green_form.setToolTip("When checked, design_generate_views dresses a flat green form in the approved "
                                        "garment, turns it to the left, back and right and removes the form, so each view "
                                        "shows the garment filled out as worn. Uses FLUX.2 klein. Unchecked, the garment image is turned directly.")
        details.addWidget(self.mesh_green_form)
        self._apply_mesh_settings(DEFAULTS)
        self.mesh_mv_variant.currentIndexChanged.connect(self._mesh_variant_changed)
        self.mesh_model.currentIndexChanged.connect(self._sync_mesh_controls)
        return card

    def _mesh_variant_changed(self):
        from .hunyuan3d_contract import MV_VARIANTS
        row = MV_VARIANTS.get(self.mesh_mv_variant.currentData())
        if row and not getattr(self, "_applying_mesh", False):
            self.mesh_steps.setValue(row['steps'])
            self.mesh_flashvdm.setChecked(row['flashvdm'])
        self._sync_mesh_controls()

    def _sync_mesh_controls(self):
        multi = self.mesh_model.currentData() == "hunyuan3d-2mv"
        self.mesh_mv_variant.setEnabled(multi)
        self.mesh_flashvdm.setEnabled(multi)
        try:
            from .hunyuan3d_contract import mv_readiness, readiness
            status = mv_readiness(self.mesh_mv_variant.currentData() or "standard") if multi else readiness()
            text = "Ready · runs offline on this PC." if status["ready"] else status["reason"]
        except Exception as exc:
            text = str(exc)[:300]
        self.mesh_status_label.setText(text)

    def _apply_mesh_settings(self, settings):
        self._applying_mesh = True
        try:
            for key in ("mesh_model", "mesh_mv_variant", "mesh_compute_mode", "mesh_dtype", "mesh_octree_resolution",
                        "mesh_remove_background", "mesh_view_size"):
                if key in settings:
                    combo = getattr(self, key)
                    index = combo.findData(settings[key])
                    if index >= 0:
                        combo.setCurrentIndex(index)
            for key in ("mesh_steps", "mesh_face_limit"):
                if isinstance(settings.get(key), int) and not isinstance(settings.get(key), bool):
                    getattr(self, key).setValue(settings[key])
            if isinstance(settings.get("mesh_guidance"), (int, float)) and not isinstance(settings.get("mesh_guidance"), bool):
                self.mesh_guidance.setValue(float(settings["mesh_guidance"]))
            for key in ("mesh_flashvdm", "mesh_green_form"):
                if key in settings:
                    getattr(self, key).setChecked(bool(settings[key]))
        finally:
            self._applying_mesh = False
        self._sync_mesh_controls()

    def _reset_image_prompt(self):
        self.image_prompt_instruction.setPlainText(str(DEFAULTS.get("image_prompt_instruction", "")))

    def set_image_references(self, paths):
        self._image_reference_paths = list(dict.fromkeys(
            path for path in paths if isinstance(path, str) and path)) if isinstance(paths, (list, tuple)) else []
        self.image_references_label.setToolTip("\n".join(self._image_reference_paths))
        self._sync_image_controls()

    def _image_model_changed(self):
        model = self.image_model.currentData()
        if getattr(self, "_image_slider_model", None) != model:
            self._image_slider_model = model
            standard = model == "dreamshaper-8"
            self.image_sliders["image_steps"].setRange(1, 50 if standard else 8)
            self.image_sliders["image_guidance"].setRange(10, 120 if standard else 50)
            self.image_sliders["image_steps"].setValue(20 if standard else 4)
            self.image_sliders["image_guidance"].setValue(65 if standard else 10)
            self.image_sliders["image_steps"].setToolTip("Number of denoising iterations for this image model.")
            self.image_sliders["image_guidance"].setToolTip("Guidance strength for the selected image model.")
        self.set_image_status({"ready": False, "model_id": self.image_model.currentData(),
                               "compute_mode": self.image_compute_mode.currentData(),
                               "message": "Checking the selected local image model…"})
        self._sync_image_controls()

    def _image_compute_mode_changed(self):
        self.image_compute_mode.setToolTip(self.image_compute_mode.currentData(Qt.ItemDataRole.ToolTipRole))
        self._image_model_changed()
        if not self._syncing_prompts:
            self.image_compute_mode_requested.emit(self.image_compute_mode.currentData())

    def set_image_status(self, status: dict):
        self._image_status = dict(status)
        if not self._image_busy:
            self.image_status_label.setText(str(status.get("message") or ("Local image runtime ready." if status.get("ready") else "Local image runtime is not ready.")))
        self._sync_image_controls()

    def set_image_busy(self, busy: bool):
        self._image_busy = bool(busy)
        self._sync_image_controls()

    def set_image_progress(self, text: str):
        self.image_status_label.setText(str(text))

    def _sync_image_controls(self):
        from .image_runtime import CHECKPOINTS
        single = self.image_model.currentData() in CHECKPOINTS
        valid = not single or len(self._image_reference_paths) <= 1
        if not valid:
            self.image_references_label.setText("Choose one starting image, or clear references for text-to-image.")
        else:
            count = len(self._image_reference_paths)
            self.image_references_label.setText(
                f"{count} reference image{'s' if count != 1 else ''} selected · "
                + ", ".join(Path(path).name for path in self._image_reference_paths)
                if count else "No reference images selected")
        self.generate_image_button.setEnabled(valid and bool(self._image_status.get("ready")))
        self.stop_image_button.setEnabled(self._image_busy)
        self.image_model.setEnabled(not self._image_busy)
        dreamshaper = self.image_model.currentData() == "dreamshaper-8"
        self.image_sampling_card.setVisible(dreamshaper)
        for widget in (self.dreamshaper_title, self.image_sampler, self.image_scheduler, self.image_clip_skip,
                       self.image_clothing_profile, self.image_instruction_experiment, self.image_person_edit):
            widget.setVisible(dreamshaper)
        self.image_compute_mode.setEnabled(not self._busy and not self._image_busy)
        self.choose_image_references_button.setEnabled(not self._image_busy)
        self.clear_image_references_button.setEnabled(bool(self._image_reference_paths) and not self._image_busy)

    @staticmethod
    def _image_metadata_text(metadata: dict) -> str:
        details = []
        if metadata.get("model"):
            details.append(str(metadata["model"]))
        if metadata.get("width") and metadata.get("height"):
            details.append(f"{metadata['width']} × {metadata['height']}")
        if "seed" in metadata:
            details.append(f"Seed {metadata['seed']}")
        if metadata.get("sampler"):
            scheduler = metadata.get("scheduler")
            details.append(f"{metadata['sampler']}{' ' + scheduler if scheduler and scheduler != 'default' else ''}"
                           f" · {metadata.get('steps')} steps · guidance {metadata.get('guidance')}")
        elapsed = metadata.get("total_response_seconds", metadata.get("elapsed_seconds"))
        if isinstance(elapsed, (int, float)) and math.isfinite(elapsed) and elapsed >= 0:
            suffix = " total" if "total_response_seconds" in metadata else ""
            details.append(f"{elapsed:.1f} s{suffix}")
        return " · ".join(details)

    def set_generated_image(self, path: str, metadata: dict):
        source = Path(path).expanduser().resolve()
        if not source.is_file() or not self.image_preview.set_image_path(str(source)):
            self.image_status_label.setText("The generated image file could not be opened.")
            return False
        self._generated_image_path = str(source)
        self.saved_images.setCurrentIndex(self.saved_images.findData(source.stem))
        self.open_image_button.setEnabled(True)
        self.delete_saved_image_button.setEnabled(True)
        self.image_result_metadata.setText(self._image_metadata_text(metadata))
        self.image_result_prompt.setText("Prompt used: " + str(metadata.get("prompt", "")))
        self.image_preview.setToolTip(str(source))
        return True

    def set_saved_images(self, rows):
        self.saved_images.clear()
        for row in rows:
            caption = row['prompt'][:72] or row['id']
            self.saved_images.addItem(caption, row['id'])
        selected = Path(self._generated_image_path).stem if self._generated_image_path else ''
        self.saved_images.setCurrentIndex(self.saved_images.findData(selected))
        self.saved_images.setEnabled(bool(rows))
        self.delete_saved_image_button.setEnabled(self.saved_images.currentData() is not None)

    def remove_generated_image(self, identifier):
        """Evict only the selected render's preview, viewer and chat pixels."""
        library = getattr(self, 'image_library_dialog', None)
        if library is not None:
            library.forget_generated(identifier)
        viewer = self._generated_image_viewer
        if viewer is not None and Path(viewer.image_path).stem == identifier:
            viewer.close(); viewer.deleteLater(); self._generated_image_viewer = None
        if Path(self._generated_image_path).stem == identifier:
            self._generated_image_path = ''
            self.image_preview._source = QPixmap()
            self.image_preview.clear(); self.image_preview.setText('No image selected')
            self.image_preview.setToolTip('')
            self.image_result_metadata.clear(); self.image_result_prompt.clear()
            self.open_image_button.setEnabled(False)
            self.delete_saved_image_button.setEnabled(False)
        for index in reversed(range(self.chat_layout.count())):
            widget = self.chat_layout.itemAt(index).widget()
            if widget is not None and widget.property('generated_image_id') == identifier:
                self.chat_layout.takeAt(index); widget.deleteLater()

    def clear_generated_images(self):
        self.close_generated_image_viewer()
        library = getattr(self, 'image_library_dialog', None)
        if library is not None:
            library.forget_generated()
        if self._generated_image_viewer is not None:
            self._generated_image_viewer.deleteLater()
            self._generated_image_viewer = None
        self._generated_image_path = ''
        self.set_saved_images([])
        self.open_image_button.setEnabled(False)
        self.image_preview._source = QPixmap()
        self.image_preview.clear()
        self.image_preview.setText('No image yet')
        self.image_preview.setToolTip('')
        self.image_result_metadata.clear()
        self.image_result_prompt.clear()
        self.image_request.clear()
        # Image chat cards contain cached pixels and stale Open buttons.
        for index in reversed(range(self.chat_layout.count())):
            widget = self.chat_layout.itemAt(index).widget()
            if widget is not None and widget.findChildren(LocalImagePreview):
                self.chat_layout.takeAt(index)
                widget.deleteLater()

    def _open_generated_image(self):
        if self._generated_image_path:
            if not self.show_generated_image_fullscreen(self._generated_image_path):
                self.set_image_progress('The saved image could not be opened.')

    def append_image(self, path: str, metadata: dict):
        self._flush_chat_stream()
        source = Path(path).expanduser().resolve()
        preview = LocalImagePreview(220)
        if not source.is_file() or not preview.set_image_path(str(source)):
            preview.deleteLater()
            return False
        self.empty_chat.hide()
        card, contents = panel(True)
        card.setProperty('generated_image_id', source.stem)
        contents.setContentsMargins(12, 10, 12, 10)
        heading = QHBoxLayout()
        heading.addStretch(1)
        heading.addWidget(button("Open ↗", lambda _checked=False, value=str(source): QDesktopServices.openUrl(QUrl.fromLocalFile(value)), "quiet"))
        contents.addLayout(heading)
        contents.addWidget(preview)
        detail = label(self._image_metadata_text(metadata), "muted", True)
        detail.setTextFormat(Qt.TextFormat.PlainText)
        contents.addWidget(detail)
        prompt = label(chat_preview(metadata.get("prompt", "")), "muted", True)
        prompt.setTextFormat(Qt.TextFormat.PlainText)
        prompt.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        contents.addWidget(prompt)
        self.chat_layout.insertWidget(self.chat_layout.count() - 1, card)
        self._trim_chat_display()
        QTimer.singleShot(0, lambda: self.chat_scroll.verticalScrollBar().setValue(self.chat_scroll.verticalScrollBar().maximum()))
        return True

    def _build_neural_card(self, layout):
        card, contents = panel()
        contents.addWidget(label("Neural steering · experimental", "section"))
        self.agent_steering_profile = QComboBox()
        self.agent_steering_profile.addItem("Qwen3.5-4B · published neuron profile", "qwen35-4b-neurons-v1")
        contents.addWidget(self.agent_steering_profile)
        self.agent_steering_status_label = label("Choose the native provider to use model-specific steering.", "muted", True)
        contents.addWidget(self.agent_steering_status_label)
        self.agent_steering_evidence_label = label("", "muted", True)
        contents.addWidget(self.agent_steering_evidence_label)
        self.agent_steering_sliders = {}
        for key, title, default in (("agent_steering_l14", "Layer 14 · neuron 8949", round(DEFAULTS["agent_steering_l14"] * 100)),
                                    ("agent_steering_l13", "Layer 13 · neuron 7956", round(DEFAULTS["agent_steering_l13"] * 100))):
            self._add_agent_slider(contents, self.agent_steering_sliders, key, title, -100, 100, default, lambda n: f"{n / 100:+.2f}" if n else "0.00 · baseline")
            self.agent_steering_sliders[key].setToolTip("Normalized additive steering dose, −1.00 to +1.00. Zero adds no vector. Coordinates and calibration apply only to the published compatible profile.")
        presets = QHBoxLayout()
        self.agent_baseline_button = button("Baseline · 0 / 0", lambda: self._set_agent_steering(0, 0), "quiet")
        self.agent_gentler_button = button("Gentler", self._set_gentler_steering, "quiet")
        self.agent_published_button = button("Published · +1 / −1", lambda: self._set_agent_steering(100, -100), "quiet")
        self.agent_published_button.setToolTip("The published full-strength recipe failed all three local BF16 arithmetic, decimal-comparison and answer-format checks. It remains available for experiments.")
        presets.addWidget(self.agent_baseline_button)
        presets.addWidget(self.agent_gentler_button)
        contents.addLayout(presets)
        contents.addWidget(self.agent_published_button)
        self.agent_baseline_button.setToolTip("Clear both steering additions. Changes apply on the next reply; model weights stay in memory. Presets do not generate text or download models.")
        self.agent_steering_source = label('<a href="https://github.com/dmitry-ra/refusal-neuron-ru/blob/main/README.en.md" style="color:#A7B5F8">Read the published recipe ↗</a>', "muted")
        self.agent_steering_source.setOpenExternalLinks(True)
        self.agent_steering_source.setTextInteractionFlags(Qt.TextInteractionFlag.TextBrowserInteraction)
        contents.addWidget(self.agent_steering_source)
        layout.addWidget(card)

    def _set_agent_steering(self, l14, l13):
        self.agent_steering_sliders["agent_steering_l14"].setValue(l14)
        self.agent_steering_sliders["agent_steering_l13"].setValue(l13)

    def _set_gentler_steering(self):
        dose = 1 if self.agent_model_variant.currentData() == "q4_k_m" else 10
        self._set_agent_steering(dose, -dose)

    def set_agent_steering_status(self, status: dict):
        """Render backend-confirmed profile readiness, never infer it from a name."""
        self._agent_steering_status = dict(status)
        self._sync_agent_controls()

    def _agent_provider_changed(self, *_args):
        # The offline inventory is independent of Ollama/external connectivity
        # and remains browsable while inference or group work is paused.
        from .omni_profile import PROVIDER as OMNI_PROVIDER, MODEL_ID, profile_overrides
        if self.agent_provider.currentData() == OMNI_PROVIDER:
            self.set_agent_models([MODEL_ID])
            # Loading saved settings must preserve the user's recorded choices.
            # Only an explicit provider change applies the two-card trial profile.
            if not self._syncing_prompts:
                try:
                    values = profile_overrides()
                    for role in ('reasoning', 'speech', 'studio', 'image'):
                        field = getattr(self, role + '_gpu_device')
                        selector = values[role + '_gpu_device']
                        with QSignalBlocker(field):
                            index = field.findData(selector)
                            if index < 0:
                                field.addItem('Omni profile · ' + selector, selector)
                                index = field.count() - 1
                            field.setCurrentIndex(index)
                    with QSignalBlocker(self.share_reasoning_voice_gpu):
                        self.share_reasoning_voice_gpu.setChecked(False)
                    self.set_status('Omni selected · reasoning: ' + self.reasoning_gpu_device.currentText()
                                    + ' · speech: ' + self.speech_gpu_device.currentText())
                except (ValueError, RuntimeError, OSError) as exc:
                    self.set_status(str(exc))
        elif self.agent_provider.currentData() == 'llama_cached' and self._cached_agent_models is not None:
            self.set_agent_models(self._cached_agent_models)
        else:
            self._sync_agent_controls()
        self._sync_prompt_editors()

    def _current_model_tuning(self):
        return {'agent_context': self.agent_context.value(),
                'agent_strata_prompt_cache': self.agent_strata_prompt_cache.isChecked(),
                'agent_max_tokens': self.agent_max_tokens.value(),
                'enable_thinking': self.enable_thinking.isChecked(),
                'agent_reasoning_effort': self._agent_reasoning_effort,
                'agent_routine_reasoning_effort': ('inherit' if self.agent_effort_mode.currentData() == 'inherit'
                                                   else self.agent_routine_reasoning_effort.currentData()),
                **{key: slider.value() if key == 'agent_top_k' else slider.value() / 100
                   for key, slider in self.agent_samplers.items()}}

    def _dory_selected(self):
        return self.agent_provider.currentData() == 'llama_cached' and is_dory_model(self.agent_model.currentData())

    def _sync_model_tuning(self):
        """Remember the inactive sampling and context profile across model changes."""
        dory = self._dory_selected()
        model = self.agent_model.currentData() if self.agent_provider.currentData() == 'llama_cached' else ''
        family = model_tuning_family(model)
        if self._agent_tuning_family == family:
            return
        first_dory = dory and not self._dory_preferences_initialized and 'dory' not in self._agent_model_tuning
        previous_model = {'dory': DORY2_MODEL_ID, 'lfm': FCM_DEFAULTS['agent_fcm_model']}.get(self._agent_tuning_family, '')
        previous = {'agent_model': previous_model,
                    'agent_context': self.agent_context.value(),
                    'agent_strata_prompt_cache': self.agent_strata_prompt_cache.isChecked(),
                    'dory_preferences_initialized': self._dory_preferences_initialized,
                    'agent_model_tuning': self._agent_model_tuning}
        tuning = model_tuning_for(previous, model)
        self._agent_model_tuning[self._agent_tuning_family] = self._current_model_tuning()
        self._agent_tuning_family = family
        self._dory_active = dory
        self.agent_context.setValue(tuning['agent_context'])
        self.agent_max_tokens.setValue(tuning['agent_max_tokens'])
        self.agent_strata_prompt_cache.setChecked(tuning['agent_strata_prompt_cache'])
        self._agent_reasoning_effort = tuning['agent_reasoning_effort']
        self.enable_thinking.setChecked(tuning['enable_thinking'])
        self._sync_reasoning_level()
        self._apply_effort_policy(tuning['agent_routine_reasoning_effort'])
        for key, slider in self.agent_samplers.items():
            slider.setValue(round(tuning[key] * (1 if key == 'agent_top_k' else 100)))
        if first_dory and not self._syncing_prompts:
            self._apply_dory_recommended(automatic=True)

    def _apply_dory_recommended(self, *, automatic=False):
        if (not self._dory_selected() or self._platform_name != 'win32'
                or self.reasoning_gpu_device.currentData() == 'cpu'):
            return
        from .model_runtimes import runtime_choices
        if 'strata_dory' not in dict(runtime_choices(self.agent_model.currentData())):
            return
        patch = recommended_dory_settings({
            'agent_model': self.agent_model.currentData(), 'agent_model_engines': self._agent_model_engines},
            platform_name=self._platform_name)
        if automatic:
            from .gpu_devices import resolve_gpu, GPUSelectionError
            try:
                device = resolve_gpu(self.reasoning_gpu_device.currentData(), devices=self._dory_gpu_devices)
            except GPUSelectionError:
                device = None
            if device is None or device['total_mib'] < 12 * 1024:
                patch['agent_context'] = self.agent_context.value()
        self.apply_settings(patch)

    def _sync_reasoning_controls(self, *_args):
        from .qwen_reasoned_tools import QWEN_MODELS
        provider = self.agent_provider.currentData()
        dory = self._dory_selected()
        fixed = dory and self.dory_loops.currentData() != 'auto'
        show_level = provider != 'gemma_local' and not fixed
        self.enable_thinking.setEnabled(provider != 'gemma_local')
        self.enable_thinking.setVisible(fixed)
        self.enable_thinking.setText('Enable thinking' if fixed else 'Enable reasoning')
        self.dory_routine_thinking.setVisible(fixed)
        self.agent_reasoning_level.setEnabled(show_level)
        self.agent_reasoning_level.setVisible(show_level)
        self.agent_reasoning_level_label.setVisible(show_level)
        qwen = provider == 'llama_cached' and self.agent_model.currentData() in QWEN_MODELS
        for field in (self.agent_reasoning_budget, self.agent_route_reasoning_budget, self.agent_lookup_reasoning_budget):
            field.setEnabled(qwen or dory)
        configurable = (qwen or dory) and not fixed
        self.effort_controls.setEnabled(configurable)
        self.effort_controls.setVisible(configurable)
        self._sync_effort_controls()

    def _sync_agent_controls(self, *_args):
        provider = self.agent_provider.currentData()
        if not self._syncing_prompts:
            self._sync_model_tuning()
        native = provider == "native_steering"
        gemma = provider == 'gemma_local'
        from .omni_profile import PROVIDER as OMNI_PROVIDER, PROFILE_NOTE
        omni = provider == OMNI_PROVIDER
        self._sync_omni_voice_controls(omni)
        self._sync_vision_observer_controls()
        self.attach_image_action.setEnabled(self._chat_supports_images() and not self._busy)
        self._sync_reasoning_controls()
        self._sync_agent_runtime_control()
        self._sync_strata_vision_selection()
        self._sync_qwen4_tuning()
        self._sync_vision_device_control()
        self.ollama_endpoint.setEnabled(provider == "ollama")
        self.llama_endpoint.setEnabled(provider == "llama_cpp")
        self.agent_cpu.setEnabled(provider == "ollama")
        self.agent_cpu.setVisible(provider == "ollama")
        self.start_ollama_button.setVisible(provider == "ollama")
        self.agent_native_options.setVisible(native)
        self.agent_native_options.setEnabled(native)
        for field in (self.agent_batch_threads_label, self.agent_native_batch_threads):
            field.setVisible(native or provider == 'llama_cached')
        layers = self.agent_gpu_layers.value()
        variant = self.agent_model_variant.currentData()
        supports_steering = variant != "huihui_q4_k_m"
        gentle = "0.01" if variant == "q4_k_m" else "0.10"
        precision = "Q4_K_M" if variant == "q4_k_m" else "BF16"
        self.agent_gentler_button.setText(f"Gentler · ±{gentle}")
        self.agent_gentler_button.setToolTip(f"Locally tested +{gentle} / −{gentle} at temperature 0 passed three {precision} arithmetic/format checks. This does not establish general accuracy or refusal behavior. Changing precision does not change your dose; click this button to apply its tested preset.")
        self.agent_steering_evidence_label.setText(f"Gentler {precision}: 3 basic checks passed")
        self.agent_steering_evidence_label.setToolTip(f"The gentler {precision} preset, +{gentle} / −{gentle} at temperature 0, passed three basic accuracy/format checks. This does not establish general accuracy or a refusal rate. Changing weight precision preserves your current doses; apply Gentler to use its tested values.")
        if not supports_steering:
            self.agent_gentler_button.setText("Gentler · unavailable")
            self.agent_gentler_button.setToolTip("Neuron presets are not validated for Huihui weights.")
            self.agent_steering_evidence_label.setText("Huihui · neuron controls unavailable")
            self.agent_steering_evidence_label.setToolTip("Published neuron vectors are not validated for these weights. Replies use zero steering; saved doses remain available for the original models.")
        studio_gpu = (self.live_tts_model.currentData() == 'studio' and
                      str(self.device.currentData()).startswith('cuda') and self.tts_model.currentData() != 'kokoro')
        compute = ("Reasoning stays on CPU; no reasoning model memory is allocated on the voice GPU." if not layers else
                   f"Requested CUDA offload: {layers} layers. Fast CPU voice leaves GPU room for reasoning. Studio GPU speech or images temporarily use CPU reasoning. The runtime measures GPU headroom before loading.")
        if variant == "q4_k_m":
            compute += " Quantization retains the neuron controls, but its outputs can differ from BF16. Use the locally validated configuration."
        self.agent_compute_note.setText("CPU reasoning" if not layers else
            "CPU · GPU reserved for Studio voice" if studio_gpu else f"GPU offload: {layers} layers")
        self.agent_compute_note.setToolTip(compute)
        self.agent_context.setEnabled(provider != "llama_cpp")
        self.agent_context.setToolTip("The external llama.cpp server sets its context window when it starts. This saved value is used by Ollama and the native runtime." if provider == "llama_cpp" else "Requested capacity for input and generated output, up to 262,144 tokens. The runtime caps this at the selected model's supported context. Larger contexts can increase memory use and latency. Zero maximum generated tokens removes the fixed output cap; the context window remains finite.")
        status = self._agent_steering_status
        compatible = status.get("profile_id") == self.agent_steering_profile.currentData()
        same_variant = status.get("model_variant", "bf16") == variant
        selected = self.agent_model.currentData() == self.agent_steering_profile.currentData()
        ready = native and supports_steering and bool(status.get("ready")) and compatible and selected and same_variant
        for slider in self.agent_steering_sliders.values():
            slider.setEnabled(ready)
        self.agent_published_button.setEnabled(ready)
        self.agent_gentler_button.setEnabled(ready)
        self.agent_baseline_button.setEnabled(not gemma and supports_steering)
        self.agent_steering_profile.setEnabled(not gemma and supports_steering)
        if omni:
            message = 'Omni · full suite: text, images, hearing and native speech · experimental.'
            self.agent_steering_status_label.setToolTip(PROFILE_NOTE)
        elif gemma:
            message = 'Gemma · cached local vision · thinking off. Device follows the reasoning-device selection.'
        elif not native:
            message = "Steering inactive. Choose Native steering · local for the compatible Qwen3.5 profile; Ollama does not expose these controls."
        elif not supports_steering:
            message = "Huihui uses zero neuron steering. Your original model doses are preserved."
            if same_variant and status.get("message"):
                message += " " + str(status["message"])
        elif not same_variant:
            message = "Checking the selected weight precision. Refresh installed models for local cache status."
        elif not compatible:
            message = "Compatible local model and steering profile are not ready. Refresh installed models for status."
        elif not selected:
            message = "Choose the installed Qwen3.5-4B published profile model to enable these controls."
        else:
            message = str(status.get("message") or ("Compatible local profile is ready. Strength changes apply to the next reply." if ready else "The compatible local profile is not ready."))
        if not omni:
            self.agent_steering_status_label.setToolTip('')
        self.agent_steering_status_label.setText(message)

    def _sync_omni_voice_controls(self, omni):
        if not hasattr(self, 'live_tts_model'):
            return
        from .omni_profile import PROFILE_NOTE
        self.omni_voice_controls.setVisible(omni)
        current = self.live_tts_model.currentData()
        if omni and current != 'omni':
            self._omni_saved_live_tts = current or 'kokoro'
        restore = self._omni_saved_live_tts or 'kokoro'
        for combo in (self.live_tts_model, self.studio_live_tts_model):
            with QSignalBlocker(combo):
                index = combo.findData('omni')
                combo.model().item(index).setEnabled(omni)
                if omni:
                    combo.setCurrentIndex(index)
                elif combo.currentData() == 'omni':
                    combo.setCurrentIndex(combo.findData(restore))
            combo.setEnabled(not omni)
        for name in ('tts_model', 'device', 'kokoro_device'):
            field = getattr(self, name, None)
            if field is not None:
                field.setEnabled(not omni)
        native_asr = omni and self.omni_asr_backend.currentData() == 'native'
        self.asr_device.setEnabled(not native_asr)
        self.diarization_backend.setEnabled(not native_asr)
        self.train_voice_button.setEnabled(not omni and not self._busy and not self._training_active)
        # Keep legacy values intact while clearly showing which controls cannot
        # affect native Talker audio. Restore their previous base state, then
        # _sync_prompt_editors/_sync_voice_capabilities recalculate model limits.
        unsupported = [*self.voice_sliders.values(), *self._voice_value_labels.values(),
                       *getattr(self, 'synthesis_preset_buttons', {}).values()]
        for name in ('voice_description', 'reference_path', 'reference_text',
                     'voice_prompt_override_enabled', 'voice_prompt_editor',
                     'cosyvoice_prompt_prefix', 'reset_voice_prompt_button',
                     'trained_voice_combo', 'use_trained_voice_button', 'use_reference_button'):
            control = getattr(self, name, None)
            if control is not None:
                unsupported.append(control)
        speaker = self.omni_speaker.currentData() or 'Chelsie'
        note = ('Omni uses native ' + speaker + ' speech without reference cloning. '
                'These saved voice, reference and style settings do not affect Omni audio. '
                'Use the Omni voice and delivery selectors for this suite, or switch providers to use these controls.')
        if omni:
            for control in unsupported:
                if control not in self._omni_voice_control_states:
                    self._omni_voice_control_states[control] = (control.isEnabled(), control.toolTip())
                control.setEnabled(False)
                control.setToolTip(note)
        elif self._omni_voice_control_states:
            for control, (enabled, tooltip) in self._omni_voice_control_states.items():
                control.setEnabled(enabled)
                control.setToolTip(tooltip)
            self._omni_voice_control_states.clear()
        if omni:
            self.studio_live_tts_model.setToolTip(PROFILE_NOTE)
            self.live_tts_model.setToolTip(PROFILE_NOTE)
            self.voice_badge.setText('Omni · native ' + speaker)
            self.voice_capability_label.setText('Omni · native ' + speaker + ' · saved voice controls inactive')
            self.voice_capability_label.setToolTip(note)
            self.voice_prompt_note.setText('Omni native speech · saved style instruction inactive')
            self.voice_prompt_note.setToolTip(note)
            self.effective_tts_input.setPlainText(self.preview_text.text())
        else:
            self._omni_saved_live_tts = None
            self.live_tts_model.setToolTip('Kokoro uses a faster stock voice. Studio uses your selected speech model and trained profile or reference. Preview and training choices are preserved.')
        self._sync_speech_controls()

    def _sync_speech_controls(self, *_args):
        """Optional speech stays visible, but cannot be started while disabled."""
        if not hasattr(self, 'speech_models_enabled'):
            return
        enabled = self.speech_models_enabled.isChecked()
        provider = getattr(self, 'agent_provider', None)
        omni = provider is not None and provider.currentData() == 'qwen3_omni'
        idle = not self._busy
        rules = {
            'record_button': idle and not self._live_session_active,
            'preview_button': idle, 'warmup_button': idle,
            'live_session_button': True, 'interrupt_voice_button': True,
            'speech_muted': True, 'live_speak': True,
            'live_tts_model': not omni, 'studio_live_tts_model': not omni,
            'tts_model': not omni, 'device': not omni, 'kokoro_device': not omni,
            'omni_asr_backend': omni, 'omni_speaker': omni, 'omni_speech_style': omni,
            'asr_path': True, 'asr_language': True, 'asr_threads': True,
            'live_silence_ms': True, 'tts_python': True,
            'train_voice_button': idle and not omni and not self._training_active,
        }
        native_asr = omni and getattr(self, 'omni_asr_backend', None) is not None and self.omni_asr_backend.currentData() == 'native'
        rules.update(asr_device=not native_asr, diarization_backend=not native_asr)
        trained = getattr(self, 'trained_voice_combo', None)
        rules['test_trained_chat_button'] = idle and not omni and trained is not None and bool(trained.currentData())
        for name, available in rules.items():
            field = getattr(self, name, None)
            if field is not None:
                field.setEnabled(enabled and available)
        status = getattr(self, 'listening_status', None)
        if status is not None:
            if not enabled:
                status.setText('Speech disabled · enable Speech models or use Models → Setup.')
            elif status.text().startswith('Speech disabled ·'):
                status.setText('Microphone off')

    def _build_llama_tuning(self):
        group = QWidget()
        grid = QGridLayout(group)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)
        grid.setVerticalSpacing(5)
        grid.setHorizontalSpacing(12)
        fields = (
            ('agent_llama_batch', 'Prompt batch', 'Maximum prompt tokens submitted together. '
             'Try 512 to process long prompts. This does not change your context window.'),
            ('agent_llama_ubatch', 'Microbatch', 'Physical batch size. Smaller values reduce peak memory. '
             'Changing one batch adjusts the other if needed to keep the microbatch within the prompt batch.'),
            ('agent_llama_reserve_mib', 'VRAM reserve', 'Minimum free GPU memory to leave during model fitting. '
             'Auto protects space for display and shared devices. A manual setting can increase this allowance.'),
            ('agent_llama_n_cpu_moe', 'CPU expert layers', 'The first N layers keep their mixture-of-experts weights '
             'in system memory. A manual layer count disables automatic fitting. Windows CUDA only.'),
            ('agent_llama_moe_cache_mib', 'MoE expert cache', 'GPU memory for frequently used experts that live in '
             'system memory. Try 1024 MiB. Reduce or turn off if memory is tight. Windows CUDA only.'),
            ('agent_llama_moe_cpu_share', 'CPU share of misses', 'Fraction of cache misses computed on CPU once '
             'the expert cache fills. At 0.25 the CPU handles a quarter of misses. At 0 the GPU handles them all.'),
        )
        for index, (key, title, tip) in enumerate(fields):
            if key in ('agent_llama_batch', 'agent_llama_ubatch'):
                field = QComboBox()
                for size in LLAMA_BATCH_CHOICES:
                    field.addItem(str(size), size)
                field.setCurrentIndex(field.findData(LLAMA_QWEN4_DEFAULTS[key]))
            else:
                field = QDoubleSpinBox() if key == 'agent_llama_moe_cpu_share' else QSpinBox()
                field.setKeyboardTracking(False)
                if key == 'agent_llama_moe_cpu_share':
                    field.setDecimals(3)
                    field.setRange(0, 1)
                    field.setSingleStep(0.05)
                elif key == 'agent_llama_n_cpu_moe':
                    field.setRange(0, 40)
                    field.setSpecialValueText('Auto')
                else:
                    reserve = key == 'agent_llama_reserve_mib'
                    field.setRange(0, 16384 if reserve else 65536)
                    field.setSingleStep(1024 if reserve else 256)
                    field.setSpecialValueText('Auto' if reserve else 'Off')
                    field.setSuffix(' MiB')
                field.setValue(LLAMA_QWEN4_DEFAULTS[key])
            caption = label(title, 'muted', True)
            caption.setBuddy(field)
            field.setProperty('nextTurnPreference', True)
            field.setAccessibleName(title)
            field.setToolTip(tip + ' Applies on the next model load. Existing trials retain their settings.')
            caption.setToolTip(field.toolTip())
            row, col = divmod(index, 2)
            grid.addWidget(caption, row * 2, col)
            grid.addWidget(field, row * 2 + 1, col)
            setattr(self, key, field)
        self.agent_llama_fit_notice = label('Manual CPU layers disable auto-fit and VRAM reserve.', 'muted', True)
        grid.addWidget(self.agent_llama_fit_notice, 6, 0, 1, 2)
        grid.addWidget(label('Flash attention on · Q8 KV · 1 slot', 'muted', True), 7, 0, 1, 2)
        self.agent_llama_batch.currentIndexChanged.connect(self._sync_llama_batches)
        self.agent_llama_ubatch.currentIndexChanged.connect(self._sync_llama_batches)
        self.agent_llama_moe_cache_mib.valueChanged.connect(self._sync_qwen4_tuning)
        self.agent_llama_n_cpu_moe.valueChanged.connect(self._sync_qwen4_tuning)
        self.agent_llama_reserve_mib.valueChanged.connect(self._sync_llama_reserve)
        return group

    def _sync_llama_batches(self):
        batch, micro = self.agent_llama_batch, self.agent_llama_ubatch
        if micro.currentData() > batch.currentData():
            if self.sender() is micro:
                batch.setCurrentIndex(batch.findData(micro.currentData()))
            else:
                micro.setCurrentIndex(micro.findData(batch.currentData()))

    def _sync_llama_reserve(self, value):
        if 0 < value < 1024:
            self.agent_llama_reserve_mib.setValue(1024)

    def _sync_dory_draft_modes(self, checked):
        if checked:
            if self.sender() is self.agent_dory_plain_q4:
                for field in (self.agent_dory_q4_lanes, self.agent_dory_self_draft,
                              self.agent_dory_adaptive_draft, self.agent_dory_parallel_draft):
                    field.setChecked(False)
            elif self.sender() is self.agent_dory_q4_lanes:
                self.agent_dory_plain_q4.setChecked(False)
                for field in (self.agent_dory_self_draft,
                              self.agent_dory_adaptive_draft, self.agent_dory_parallel_draft):
                    field.setChecked(False)
            elif self.sender() is self.agent_dory_lookup_draft:
                for field in (self.agent_dory_self_draft, self.agent_dory_adaptive_draft,
                              self.agent_dory_parallel_draft):
                    field.setChecked(False)
            elif self.sender() is self.agent_dory_self_draft:
                self.agent_dory_lookup_draft.setChecked(False)
                self.agent_dory_plain_q4.setChecked(False)
                self.agent_dory_q4_lanes.setChecked(False)
        self._sync_qwen4_tuning()

    def _sync_qwen4_tuning(self):
        qwen4 = self.agent_provider.currentData() == 'llama_cached' and self.agent_model.currentData() in QWEN4_MODEL_IDS
        dory = self._dory_selected()
        engine = self.agent_qwen4_engine.currentData()
        native = qwen4 and engine == 'llama_cpp_qwen4'
        self.agent_llama_tuning.setVisible(native)
        self.agent_llama_tuning.setEnabled(native)
        gpu = self.reasoning_gpu_device.currentData() != 'cpu'
        cuda = gpu and self._platform_name == 'win32'
        manual = cuda and self.agent_llama_n_cpu_moe.value() > 0
        self.agent_llama_fit_notice.setVisible(native and manual)
        self.agent_llama_reserve_mib.setEnabled(gpu and not manual)
        self.agent_llama_n_cpu_moe.setEnabled(cuda)
        self.agent_llama_moe_cache_mib.setEnabled(cuda)
        self.agent_llama_moe_cpu_share.setEnabled(cuda and self.agent_llama_moe_cache_mib.value() > 0)
        strata = qwen4 and engine == 'strata' and self._platform_name != 'darwin'
        supports_dflash2 = strata and cuda and self.agent_model.currentData() == QWEN4_IQ4_XS_ID
        parallel = supports_dflash2 and self.agent_strata_qwen4_dflash2.isChecked()
        self.agent_strata_qwen4_coordinated.setVisible(parallel)
        self.agent_strata_qwen4_coordinated.setEnabled(parallel)
        standard_strata = strata and not parallel
        self.agent_strata_helper_gpu_device.setEnabled(standard_strata)
        self.agent_strata_helper_cache_mib.setEnabled(standard_strata)
        for field, active in ((self.agent_strata_qwen4_dflash2, supports_dflash2),
                              (self.agent_qwen4_mtp, native), (self.agent_strata_qwen4_mtp, standard_strata)):
            field.setVisible(active)
            field.setEnabled(active)
        mtp_on = (self.agent_qwen4_mtp if native else self.agent_strata_qwen4_mtp).isChecked()
        dory_cuda = dory and engine == 'strata_dory'
        self.agent_dory_recommended.setVisible(dory)
        self.agent_dory_recommended.setEnabled(dory and gpu and self._platform_name == 'win32'
                                              and self.agent_qwen4_engine.findData('strata_dory') >= 0)
        self.agent_dory_self_draft.hide()  # Legacy profiles retain the backend preference.
        self.agent_dory_lookup_draft.setVisible(dory_cuda)
        self.agent_dory_lookup_draft.setEnabled(dory_cuda and gpu)
        self.agent_dory_q4_lanes.setVisible(dory_cuda)
        self.agent_dory_q4_lanes.setEnabled(dory_cuda and gpu)
        q4_source = is_dory_q4_model(self.agent_model.currentData())
        self.agent_dory_plain_q4.setVisible(dory_cuda and not q4_source)
        self.agent_dory_plain_q4.setEnabled(dory_cuda and gpu and not q4_source)
        can_draft = dory_cuda and gpu and self.dory_loops.currentData() != 1
        self.agent_dory_self_draft.setEnabled(can_draft)
        self.agent_dory_adaptive_draft.hide()  # Legacy profiles remain readable.
        self.agent_dory_parallel_draft.hide()
        self.agent_dory_legacy_notice.setVisible(dory_cuda and any(field.isChecked() for field in (
            self.agent_dory_self_draft, self.agent_dory_adaptive_draft, self.agent_dory_parallel_draft)))
        q4_weights = self.agent_dory_plain_q4.isChecked() or self.agent_dory_q4_lanes.isChecked()
        self.agent_dory_parallel_draft.setEnabled(can_draft and self.agent_dory_self_draft.isChecked() and not q4_weights)
        lookup = self.agent_dory_lookup_draft.isChecked()
        q4 = self.agent_dory_q4_lanes.isChecked()
        draft_title = 'Lookup batch (Experimental)'
        self.agent_dory_draft_tokens_label.setText(draft_title)
        self.agent_dory_draft_tokens.setAccessibleName(draft_title)
        draft_tip = (
            'Maximum lookup proposals checked together at the selected target loop depth. '
            'For example, 3 proposes up to three tokens from repeated text; Dory loops sets the target depth. '
            'Available at one target loop as well as deeper targets. '
            'With Shared Q4, this caps the repeated-text seed for one lane, also bounded by Max lookahead tokens.')
        draft_tip += ' Applies on the next worker load. Existing trials keep their saved settings.'
        self.agent_dory_draft_tokens.setToolTip(draft_tip)
        self.agent_dory_draft_tokens_label.setToolTip(draft_tip)
        self.agent_strata_prompt_cache.setEnabled(self.agent_provider.currentData() == 'llama_cached'
                                                 and (engine == 'strata' or (dory_cuda and gpu)))
        for field, caption, visible, enabled in (
                (self.dory_loops, self.dory_loops_label, dory, True),
                (self.agent_dory_draft_tokens, self.agent_dory_draft_tokens_label, dory_cuda,
                 dory_cuda and gpu and lookup),
                (self.agent_dory_lane_count, self.agent_dory_lane_count_label, dory_cuda and q4, gpu),
                (self.agent_dory_lookahead, self.agent_dory_lookahead_label, dory_cuda and q4, gpu),
                (self.agent_dory_draft_window_max, self.agent_dory_draft_window_max_label, False, False),
                (self.agent_dory_parallel_window, self.agent_dory_parallel_window_label, False, False),
                (self.agent_strata_prefill, self.agent_strata_prefill_label, qwen4 and engine == 'strata', True),
                (self.agent_qwen4_mtp_depth, self.agent_qwen4_mtp_depth_label, native or standard_strata, mtp_on)):
            for widget in (field, caption):
                widget.setVisible(visible)
                widget.setEnabled(visible and enabled)

    def _build_effort_controls(self):
        self.effort_controls = QWidget()
        grid = QGridLayout(self.effort_controls)
        grid.setContentsMargins(0, 0, 0, 0)
        self.agent_effort_mode = QComboBox()
        self.agent_effort_mode.addItem('User setting only', 'inherit')
        self.agent_effort_mode.addItem('Auto switching', 'auto')
        self.agent_effort_mode.setToolTip(
            'User setting only keeps your Reasoning level for each reasoning pass. '
            'Auto switching allows a lower level for routine steps, capped by your main level. '
            'Workflow Reconsider requests another pass, not a higher effort. '
            'Trials keep the settings they start with.')
        self.agent_routine_reasoning_effort = QComboBox()
        for level in ('low', 'high', 'xhigh', 'off'):
            self.agent_routine_reasoning_effort.addItem(level.upper(), level)
        self.agent_routine_reasoning_effort.setToolTip(
            'Auto can use this level for eligible lookups, confirmations and follow-ups. '
            'It cannot exceed your main level. OFF skips thinking on those steps. '
            'Dory Auto uses 1 loop for OFF, 2 for LOW and 4 for HIGH/XHIGH. '
            'The main OFF setting takes priority. Token limits still apply.')
        def add_column(column, title, field):
            caption = label(title, 'muted')
            caption.setBuddy(field)
            caption.setToolTip(field.toolTip())
            field.setAccessibleName(title)
            field.setProperty('nextTurnPreference', True)
            grid.setColumnStretch(column, 1)
            grid.addWidget(caption, 0, column)
            grid.addWidget(field, 1, column)
            return caption

        add_column(0, 'Effort mode', self.agent_effort_mode)
        self.routine_level_label = add_column(1, 'Routine level', self.agent_routine_reasoning_effort)
        self.effort_summary = label('', 'muted', True)
        grid.addWidget(self.effort_summary, 1, 1)
        self.agent_effort_mode.currentIndexChanged.connect(self._sync_effort_controls)
        self.agent_routine_reasoning_effort.currentIndexChanged.connect(self._sync_effort_controls)
        self.agent_reasoning_level.currentIndexChanged.connect(self._sync_effort_controls)
        self.enable_thinking.toggled.connect(self._sync_effort_controls)
        self._apply_effort_policy(DEFAULTS['agent_routine_reasoning_effort'])
        return self.effort_controls

    def _apply_effort_policy(self, policy):
        # Both controls map to one existing profile and harness setting.
        if policy not in ('inherit', 'low', 'high', 'xhigh', 'off'):
            return
        if policy != 'inherit':
            routine = self.agent_routine_reasoning_effort
            routine.setCurrentIndex(routine.findData(policy))
        mode = self.agent_effort_mode
        mode.setCurrentIndex(mode.findData('inherit' if policy == 'inherit' else 'auto'))
        self._sync_effort_controls()

    def _sync_effort_controls(self):
        auto = self.agent_effort_mode.currentData() == 'auto'
        thinking = self.enable_thinking.isChecked()
        # This is a second view of the same saved policy, not another setting.
        # Preserve existing LOW/HIGH/INHERIT values until the user edits it.
        with QSignalBlocker(self.dory_routine_thinking):
            self.dory_routine_thinking.setChecked(
                not (auto and self.agent_routine_reasoning_effort.currentData() == 'off'))
        self.dory_routine_thinking.setEnabled(
            thinking and self._dory_selected() and self.dory_loops.currentData() != 'auto')
        self.routine_level_label.setVisible(auto and thinking)
        self.agent_routine_reasoning_effort.setVisible(auto and thinking)
        self.agent_routine_reasoning_effort.setEnabled(auto and thinking)
        self.effort_summary.setVisible(not (auto and thinking))
        self.effort_summary.setText(
            f'Using {self.agent_reasoning_level.currentText()} · extra passes keep this level.' if thinking
            else 'Thinking off · workflow can still request another pass.')

    def _select_dory_routine_thinking(self, enabled):
        if self._dory_selected() and self.dory_loops.currentData() != 'auto':
            self._apply_effort_policy('inherit' if enabled else 'off')

    def _select_reasoning_level(self, _index=None):
        """OFF turns reasoning off; LOW, HIGH and XHIGH turn it on at that level."""
        level = self.agent_reasoning_level.currentData()
        if level in ('low', 'high', 'xhigh'):
            self._agent_reasoning_effort = level
        self.enable_thinking.setChecked(level != 'off')

    def _sync_reasoning_level(self):
        """Show the on/off state and remembered level without re-entering selection."""
        target = self._agent_reasoning_effort if self.enable_thinking.isChecked() else 'off'
        index = self.agent_reasoning_level.findData(target)
        if index >= 0 and index != self.agent_reasoning_level.currentIndex():
            with QSignalBlocker(self.agent_reasoning_level):
                self.agent_reasoning_level.setCurrentIndex(index)

    def _sync_vision_device_control(self, *_args):
        # Keep the original setting keys so existing Strata placements survive engine switches.
        engine = self.agent_qwen4_engine.currentData()
        native = (self._platform_name == 'win32' and engine == 'llama_cpp_qwen4'
                  and self.agent_model.currentData() in QWEN4_MODEL_IDS
                  and self.reasoning_gpu_device.currentData() != 'cpu'
                  and self.agent_strata_vision_gpu_device.count() > 1)
        self.agent_strata_vision_gpu_device.setEnabled(
            self.agent_provider.currentData() == 'llama_cached' and not self._dory_selected() and (engine == 'strata' or native))

    def _remember_strata_vision(self, *_args):
        if not self._syncing_prompts and self._strata_vision_model:
            self._strata_vision_devices[self._strata_vision_model] = self.agent_strata_vision_gpu_device.currentData() or 'cpu'

    def _sync_strata_vision_selection(self):
        if self._syncing_prompts:
            return
        model = self.agent_model.currentData()
        if model == self._strata_vision_model:
            return
        self._remember_strata_vision()
        self._strata_vision_model = model
        selector = self._strata_vision_devices.get(model, self._strata_vision_fallback)
        field = self.agent_strata_vision_gpu_device
        with QSignalBlocker(field):
            index = field.findData(selector)
            if index < 0:
                field.addItem('Unavailable · ' + selector, selector)
                index = field.count() - 1
            field.setCurrentIndex(index)

    def _remember_agent_runtime(self, *_args):
        engine = self.agent_qwen4_engine.currentData()
        if self._agent_runtime_model in QWEN4_MODEL_IDS:
            self._agent_qwen4_engine_setting = engine
        elif self._agent_runtime_model:
            if engine == 'auto':
                self._agent_model_engines.pop(self._agent_runtime_model, None)
            elif engine is not None:
                self._agent_model_engines[self._agent_runtime_model] = engine
        self._sync_agent_runtime_control(force=True)
        self._sync_agent_controls()

    def _sync_agent_runtime_control(self, *, force=False):
        from .model_runtimes import runtime_choices, runtime_engine_for, runtime_tooltip
        model = self.agent_model.currentData() or ''
        provider = self.agent_provider.currentData()
        if not force and (model, provider) == (self._agent_runtime_model, self._agent_runtime_provider):
            return
        choices = runtime_choices(model)
        saved = {'agent_qwen4_engine': self._agent_qwen4_engine_setting,
                 'agent_model_engines': self._agent_model_engines}
        try:
            selected = runtime_engine_for(saved, model)
        except ValueError:
            # Keep an invalid saved choice visible until the user selects a
            # supported engine. Never silently launch or save a replacement.
            selected = (self._agent_qwen4_engine_setting if model in QWEN4_MODEL_IDS
                        else self._agent_model_engines.get(model))
        blocker = QSignalBlocker(self.agent_qwen4_engine)
        self.agent_qwen4_engine.clear()
        for engine, title in choices:
            self.agent_qwen4_engine.addItem(title, engine)
        index = self.agent_qwen4_engine.findData(selected)
        if index < 0:
            self.agent_qwen4_engine.addItem(f'Unavailable runtime · {selected}', selected)
            index = self.agent_qwen4_engine.count() - 1
        self.agent_qwen4_engine.setCurrentIndex(index)
        del blocker
        self._agent_runtime_model, self._agent_runtime_provider = model, provider
        self.agent_qwen4_engine.setEnabled(provider == 'llama_cached' and self.agent_qwen4_engine.count() > 1)
        self.agent_qwen4_engine.setToolTip(runtime_tooltip(model) if provider == 'llama_cached'
                                         else 'Runtime selection applies to cached local models.')

    def _sync_agent_model(self, source):
        target = self.agent_model if source is self.agent_tab_model else self.agent_tab_model
        previous = target.currentData()
        selected = source.currentData()
        if (not self._syncing_prompts and selected != previous and is_dory_q4_model(selected)
                and hasattr(self, 'agent_dory_self_draft')):
            # An explicit source selection retires incompatible neural drafting;
            # loading an existing profile never rewrites its stored preferences.
            for key in ('agent_dory_self_draft', 'agent_dory_adaptive_draft', 'agent_dory_parallel_draft'):
                getattr(self, key).setChecked(False)
        index = target.findData(source.currentData())
        if index >= 0:
            blocker = QSignalBlocker(target)
            target.setCurrentIndex(index)
            del blocker
        if hasattr(self, '_coding_specialist_selection'):
            from .coding_specialist import specialist_after_primary_change
            specialist = specialist_after_primary_change(previous, selected, self._coding_specialist_selection)
            if specialist != self._coding_specialist_selection:
                self._coding_specialist_selection = specialist
                self._refresh_coding_specialist_models()
        if hasattr(self, "agent_steering_profile"):
            self._sync_agent_controls()

    def _vision_observer_settings(self):
        values = {'agent_provider': self.agent_provider.currentData(),
                  'agent_model': self.agent_model.currentData() or '',
                  'agent_fcm_enabled': self.agent_fcm_enabled.isChecked(),
                  'agent_fcm_model': self._agent_fcm_selection,
                  'visual_observer_overrides': deepcopy(self._vision_observer_overrides)}
        context = getattr(self, 'agent_context', None)
        values['agent_context'] = context.value() if context is not None else DEFAULTS['agent_context']
        for key in ('agent_native_threads', 'agent_max_tokens'):
            field = getattr(self, key, None)
            values[key] = field.value() if field is not None else DEFAULTS.get(key, 8 if key == 'agent_native_threads' else 0)
        for role in ('reasoning', 'image', 'speech', 'studio'):
            values[role + '_gpu_device'] = getattr(self, role + '_gpu_device').currentData() or 'auto'
        return values

    def _toggle_observer_advanced(self, expanded):
        self.agent_observer_advanced_panel.setVisible(expanded)
        self.agent_observer_advanced.setArrowType(Qt.ArrowType.DownArrow if expanded else Qt.ArrowType.RightArrow)

    def set_vision_observer_overrides(self, overrides):
        """Synchronize saved trial choices without changing other agent settings."""
        from .vision_defaults import copy_overrides
        self._vision_observer_overrides = copy_overrides(overrides)
        self._sync_vision_observer_controls()

    def _sync_vision_observer_controls(self, *_args):
        if not hasattr(self, 'agent_observer_auto'):
            return
        from .vision_defaults import (local_vision_catalog, resolve_vision_defaults, vision_model_key,
                                      native_observer_is_redundant)
        values = self._vision_observer_settings()
        if self._vision_observer_catalog is None:
            self._vision_observer_catalog = local_vision_catalog(values, cached_ids=self._cached_agent_models or [])
        key = vision_model_key(values)
        self._vision_observer_model_key = key
        manual = self._vision_observer_overrides.get(key, {})
        manual = manual if isinstance(manual, dict) and manual.get('mode') == 'manual' else None
        resolved = resolve_vision_defaults(values, (key,), self._vision_observer_catalog, self._vision_observer_devices)
        self._vision_observer_recommendation = dict(resolved)
        selected = resolved
        model = selected.get('visual_observer_model', '')
        device = selected.get('visual_observer_device', 'auto')
        with QSignalBlocker(self.agent_observer_auto):
            self.agent_observer_auto.setChecked(manual is None)
        with QSignalBlocker(self.agent_observer_model):
            self.agent_observer_model.clear()
            native = native_observer_is_redundant(values, (key,), self._vision_observer_catalog, key)
            self.agent_observer_model.addItem('Native vision · selected model' if native else 'No separate observer', '')
            for row in self._vision_observer_catalog:
                if (row.get('available', True) and row.get('native_vision')
                        and not native_observer_is_redundant(values, (key,), self._vision_observer_catalog, row['id'])):
                    self.agent_observer_model.addItem(row.get('name') or row['id'], row['id'])
            index = self.agent_observer_model.findData(model)
            if index < 0:
                self.agent_observer_model.addItem('Unavailable observer · ' + str(model), model)
                index = self.agent_observer_model.count() - 1
            self.agent_observer_model.setCurrentIndex(index)
        with QSignalBlocker(self.agent_observer_device):
            index = self.agent_observer_device.findData(device)
            if index < 0:
                self.agent_observer_device.addItem('Unavailable device · ' + str(device), device)
                index = self.agent_observer_device.count() - 1
            self.agent_observer_device.setCurrentIndex(index)
        with QSignalBlocker(self.agent_observer_context):
            self.agent_observer_context.setValue(selected.get('visual_observer_context', OBSERVER_CONTEXT))
        with QSignalBlocker(self.agent_observer_temperature):
            self.agent_observer_temperature.setValue(observer_temperature(model, selected.get('visual_observer_temperature')))
        performance = observer_performance(model, selected, values)
        with QSignalBlocker(self.agent_observer_image_tokens):
            self.agent_observer_image_tokens.setCurrentIndex(self.agent_observer_image_tokens.findData(performance['visual_observer_image_tokens']))
            self.agent_observer_image_tokens.model().item(0).setEnabled(model not in GEMMA_IDS)
        for field, key in ((self.agent_observer_max_tokens, 'visual_observer_max_tokens'),
                           (self.agent_observer_threads, 'visual_observer_threads')):
            with QSignalBlocker(field):
                field.setValue(performance[key])
        self.agent_observer_model.setEnabled(manual is not None)
        self.agent_observer_device.setEnabled(manual is not None and bool(model))
        self.agent_observer_context.setEnabled(manual is not None and bool(model))
        self.agent_observer_temperature.setEnabled(manual is not None and bool(model))
        self.agent_observer_image_tokens.setEnabled(manual is not None and model in GEMMA_IDS)
        self.agent_observer_max_tokens.setEnabled(manual is not None and bool(model))
        self.agent_observer_threads.setEnabled(manual is not None and bool(model))
        self.agent_observer_note.setText(str(resolved.get('description', '')) +
            ' Choices are saved for this reasoning model and apply to future visual requests. Running trials keep their recorded settings.')
        if hasattr(self, 'attach_image_action'):
            self.attach_image_action.setEnabled(not self._busy and self._chat_supports_images())

    def _remember_vision_observer(self, *_args):
        key = self._vision_observer_model_key
        if not key:
            return
        if self.agent_observer_auto.isChecked():
            self._vision_observer_overrides.pop(key, None)
        else:
            if self.sender() is self.agent_observer_model:
                with QSignalBlocker(self.agent_observer_temperature):
                    self.agent_observer_temperature.setValue(observer_temperature(self.agent_observer_model.currentData() or ''))
                with QSignalBlocker(self.agent_observer_image_tokens):
                    default = observer_performance(self.agent_observer_model.currentData() or '')['visual_observer_image_tokens']
                    self.agent_observer_image_tokens.setCurrentIndex(self.agent_observer_image_tokens.findData(default))
            self._vision_observer_overrides[key] = {
                'mode': 'manual', 'visual_observer_model': self.agent_observer_model.currentData() or '',
                'visual_observer_device': self.agent_observer_device.currentData() or 'auto',
                'visual_observer_context': self.agent_observer_context.value(),
                'visual_observer_temperature': self.agent_observer_temperature.value(),
                'visual_observer_image_tokens': self.agent_observer_image_tokens.currentData() or 0,
                'visual_observer_max_tokens': self.agent_observer_max_tokens.value(),
                'visual_observer_threads': self.agent_observer_threads.value()}
        self._sync_vision_observer_controls()

    def _chat_supports_images(self):
        if not hasattr(self, 'agent_observer_auto'):
            return provider_supports_images(self.agent_provider.currentData(), self.agent_model.currentData())
        from .vision_messages import settings_support_images
        return settings_support_images(self._vision_observer_settings(),
                                       vision_defaults=self._vision_observer_recommendation)

    @staticmethod
    def _add_agent_slider(layout, collection, key, title, minimum, maximum, default, formatter):
        heading = QHBoxLayout()
        heading.addWidget(label(title, "muted"), 1)
        value = label(formatter(default), "tag")
        heading.addWidget(value)
        layout.addLayout(heading)
        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setRange(minimum, maximum)
        slider.setValue(default)
        slider.setAccessibleName(title)
        slider.setToolTip(f"{title}: {formatter(minimum)} to {formatter(maximum)}.")
        slider.valueChanged.connect(lambda number: value.setText(formatter(number)))
        collection[key] = slider
        layout.addWidget(slider)

    def _connect_prompt_editors(self):
        for field in (self.persona_name, self.user_title, self.preview_text, self.reference_text,
                      self.cosyvoice_prompt_prefix):
            field.textChanged.connect(self._sync_prompt_editors)
        for field in (self.traits, self.voice_description, self.system_prompt_editor, self.voice_prompt_editor,
                      self.conversation_tool_instruction):
            field.textChanged.connect(self._sync_prompt_editors)
        for slider in (*self.persona_sliders.values(), *self.voice_sliders.values()):
            slider.valueChanged.connect(self._sync_prompt_editors)
        self.system_prompt_override_enabled.toggled.connect(self._sync_prompt_editors)
        self.voice_prompt_override_enabled.toggled.connect(self._sync_prompt_editors)
        self.conversation_tools_enabled.toggled.connect(self._sync_prompt_editors)
        # Setup dialogs revoke permission with checkbox signals blocked. Refresh
        # the displayed tool list on the same policy event as the controller.
        self.memory_panel.reflection.action_requested.connect(self._sync_policy_preview)
        self.tts_model.currentIndexChanged.connect(self._sync_prompt_editors)
        self._sync_prompt_editors()

    def _sync_policy_preview(self, action, _settings):
        if action == 'reflection_policy_changed':
            self._sync_prompt_editors()

    def _sync_prompt_editors(self, *_args):
        if self._syncing_prompts:
            return
        self._syncing_prompts = True
        try:
            settings = self.settings()
            protocol = tool_instruction(conversation_action_names(settings))
            self.conversation_tool_protocol.setPlainText(protocol if self.conversation_tools_enabled.isChecked()
                                                        else "Conversational tools are off; no tool guidance or protocol is sent.")
            if hasattr(self, 'state_dashboard'):
                self.state_dashboard.set_persona(settings.get('persona_sliders', {}))
            custom_system = self.system_prompt_override_enabled.isChecked()
            from .self_controls import self_style_context
            self_style = self_style_context(settings)
            adjustable = set(self_style['persona']) if self_style.get('active') else set()
            self.system_prompt_editor.setReadOnly(not custom_system)
            self.agent_style_note.setText("Self-selected style · exact prompt retained" if custom_system and adjustable else
                                         "Sliders bypassed · exact prompt active" if custom_system else "Generated prompt active")
            if self_style.get('error'):
                self.agent_style_note.setText('Self adjustments unavailable · ordinary profile retained')
            self.agent_style_note.setToolTip(self_style.get('error', ''))
            for key, slider in self.persona_sliders.items():
                slider.setEnabled(not custom_system or key in adjustable)
            if not custom_system:
                self.system_prompt_editor.setPlainText(build_default_system_prompt(settings))
            custom_voice = self.voice_prompt_override_enabled.isChecked()
            self.voice_prompt_editor.setReadOnly(not custom_voice)
            if not custom_voice:
                generated = voice_options(settings | {"tts_model": "voxcpm2", "voice_prompt_override_enabled": False})
                self.voice_prompt_editor.setPlainText(generated.get("voice_description", ""))
            model = settings.get("tts_model", "voxcpm2")
            self.cosyvoice_prompt_prefix.setEnabled(model == "cosyvoice3")
            settings = self.settings()
            style = str(voice_options(settings).get("voice_description", ""))
            if not custom_voice:
                style = style.strip()
            spoken = self.preview_text.text().strip()
            if model == "voxcpm2":
                effective = f"({style}){spoken}" if style else spoken
                note = "VoxCPM2 receives this style before the spoken text. "
            elif model == "cosyvoice3":
                prefix = self.cosyvoice_prompt_prefix.text()
                separator = " " if prefix and not prefix[-1].isspace() else ""
                instruction = prefix + separator + style
                if style:
                    effective = f"Instruction: {instruction}<|endofprompt|>\nSpoken text: {spoken}"
                elif self.reference_text.text().strip():
                    effective = f"Reference prompt: {prefix}<|endofprompt|>{self.reference_text.text().strip()}\nSpoken text: {spoken}"
                else:
                    effective = f"{prefix}<|endofprompt|>{spoken}"
                note = "CosyVoice receives the editable prefix and direction using the framing shown below. "
            else:
                effective = spoken
                note = "This backend does not receive a free-form style instruction from Pandora. The stored instruction remains editable for supported backends. "
            note += ("Exact mode adds no expressive-intensity sentence." if custom_voice else
                     "Generated mode includes the intensity sentence shown in this editor.")
            self.voice_prompt_note.setText(("Exact instruction active" if custom_voice else "Generated instruction active") if model in ("voxcpm2", "cosyvoice3") else "Style instructions unavailable for this model")
            self.voice_prompt_note.setToolTip(note)
            self.effective_tts_input.setPlainText(effective)
            self._sync_voice_capabilities()
        finally:
            self._syncing_prompts = False

    def _reset_system_prompt(self):
        self.system_prompt_override_enabled.setChecked(False)
        self._sync_prompt_editors()

    def _reset_voice_prompt(self):
        self.voice_prompt_override_enabled.setChecked(False)
        self._sync_prompt_editors()

    def _show_prompt_editor(self):
        self._navigate("persona")
        self.persona_sections.reveal(self.system_prompt_editor)

    def _add_slider(self, layout, collection, key, name, low, high, default):
        heading = QHBoxLayout()
        title = label(name, "muted")
        heading.addWidget(title, 1)
        value = label(self._slider_value(key, default) if collection is self.voice_sliders else str(default), "tag")
        if collection is self.voice_sliders:
            self._voice_labels[key] = title
            self._voice_value_labels[key] = value
        heading.addWidget(value)
        layout.addLayout(heading)
        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setRange(0, 100)
        slider.setValue(default)
        is_voice = collection is self.voice_sliders
        detail = {
            "guidance": "How strongly VoxCPM2 follows conditioning. Higher values may change naturalness.",
            "steps": "Diffusion iterations for Studio previews. Fewer steps are faster but may change voice quality. Live replies can use a separate override in Models.",
            "speed": "Playback speed. Changing speed also changes pitch.",
            "volume": "Playback volume multiplier. Zero is silent.",
            "style_intensity": "Strength of the generated voice direction. An exact TTS instruction bypasses this setting.",
            "pause_ms": "Extra playback silence between sentences.",
        }.get(key, "Shapes the generated system prompt. An exact system prompt bypasses this setting.")
        help_text = f"{name}: {low} to {high}. {detail}"
        slider.setProperty("parameterHelp", help_text)
        slider.setToolTip(help_text)
        slider.setAccessibleName(name)
        title.setToolTip(help_text)
        slider.valueChanged.connect(lambda number, field=value, k=key, voice=is_voice: field.setText(self._slider_value(k, number) if voice else str(number)))
        collection[key] = slider
        layout.addWidget(slider)
        layout.addSpacing(3)

    @staticmethod
    def _slider_value(key, value):
        if key == "guidance":
            return f"{1 + 3 * value / 100:.2f}"
        if key == "steps":
            return str(4 + round(16 * value / 100))
        if key == "speed":
            return f"{0.75 + 0.5 * value / 100:.3f}×"
        if key == "volume":
            return f"{value * 0.015:.3f}×"
        if key == "style_intensity":
            return f"{value}%"
        if key == "pause_ms":
            return f"{round(value * 5)} ms"
        return str(value)

    def _set_synthesis_steps(self, position):
        self.voice_sliders["steps"].setValue(position)
        self._sync_voice_capabilities()

    def _sync_voice_capabilities(self, *_args):
        model = self.tts_model.currentData()
        if hasattr(self, "kokoro_voice"):
            self.kokoro_voice.setEnabled(model == "kokoro" or (hasattr(self, "live_tts_model") and self.live_tts_model.currentData() == "kokoro"))
        for position, preset in getattr(self, "synthesis_preset_buttons", {}).items():
            preset.setEnabled(model == "voxcpm2")
            preset.setChecked(self.voice_sliders.get("steps") is not None and self.voice_sliders["steps"].value() == position)
        for key in ("guidance", "steps", "style_intensity"):
            slider = self.voice_sliders.get(key)
            if slider is None:
                continue
            enabled = model == "voxcpm2" if key in ("guidance", "steps") else model in ("voxcpm2", "cosyvoice3")
            overridden = key == "style_intensity" and hasattr(self, "voice_prompt_override_enabled") and self.voice_prompt_override_enabled.isChecked()
            enabled = enabled and not overridden
            slider.setEnabled(enabled)
            self._voice_labels[key].setStyleSheet("color: #AEBBD0;" if enabled else "color: #66728A;")
            self._voice_value_labels[key].setEnabled(enabled)
            state = "Bypassed by the exact TTS style instruction; saved value retained." if overridden else "Active for the selected speech model." if enabled else "Not supported by the selected speech model. The saved setting is retained."
            slider.setToolTip(str(slider.property("parameterHelp") or "") + " " + state)
        if hasattr(self, "voice_capability_label"):
            capability = {
                "voxcpm2": "VoxCPM2: guidance, synthesis steps and style intensity are available.",
                "cosyvoice3": "CosyVoice3: style intensity is available. Guidance and synthesis-step controls are not exposed.",
                "qwen3_tts": "Qwen3-TTS Base: reference voice cloning. Guidance, synthesis steps and style instructions are unavailable in this adapter.",
                "zonos2": "ZONOS2: no verified local runtime is configured. Synthesis controls are unavailable.",
                "kokoro": "Kokoro uses a fast stock voice with a different timbre. No reference cloning, free-form style instruction or VoxCPM trained adapter is applied.",
            }.get(model, "Choose a speech model to see its supported controls.")
            self.voice_capability_label.setText({
                "voxcpm2": "VoxCPM2 · all controls available",
                "cosyvoice3": "CosyVoice3 · guidance and steps unavailable",
                "qwen3_tts": "Qwen3-TTS · playback controls only",
                "zonos2": "ZONOS2 · runtime unavailable",
                "kokoro": "Kokoro · stock voice, playback controls only",
            }.get(model, "Choose a speech model"))
            self.voice_capability_label.setToolTip(capability)
        self._sync_live_voice_labels()
        self._sync_studio_performance_controls()

    def _sync_live_voice_selection(self, source):
        """Keep the visible conversation selector and Runtime setting identical."""
        if not hasattr(self, "live_tts_model"):
            return
        target = self.live_tts_model if source is self.studio_live_tts_model else self.studio_live_tts_model
        index = target.findData(source.currentData())
        if index >= 0:
            with QSignalBlocker(target):
                target.setCurrentIndex(index)
        self._sync_voice_capabilities()

    def _sync_live_voice_labels(self, *_args):
        if hasattr(self, 'agent_compute_note'):
            self._sync_agent_controls()
        if not hasattr(self, "live_tts_model") or not hasattr(self, "tts_model"):
            return
        if self.agent_provider.currentData() == 'qwen3_omni':
            self._sync_omni_voice_controls(True)
            return
        model = self.tts_model.currentData()
        model_name = {"voxcpm2": "VoxCPM2", "kokoro": "Kokoro", "cosyvoice3": "CosyVoice3",
                      "qwen3_tts": "Qwen3-TTS", "zonos2": "ZONOS2"}.get(model, "selected model")
        self.voice_badge.setText("Audition · " + model_name)
        studio_label = "Live voice: Studio · " + model_name
        studio_details = "Studio " + model_name
        if model == "voxcpm2" and self._active_trained_voice:
            studio_label = "Live voice: Studio · trained"
            index = self.trained_voice_combo.findData(self._active_trained_voice)
            name = self.trained_voice_combo.itemText(index) if index >= 0 else Path(self._active_trained_voice).parent.name
            studio_details += " trained profile: " + name
        elif model != "kokoro" and self.reference_path.text().strip():
            studio_label = "Live voice: Studio · reference"
            studio_details += " reference: " + Path(self.reference_path.text().strip()).name
        with QSignalBlocker(self.studio_live_tts_model):
            self.studio_live_tts_model.setItemText(1, studio_label)
        if self.live_tts_model.currentData() == "kokoro":
            details = "Kokoro stock voice " + str(self.kokoro_voice.currentData() or "af_heart")
        else:
            details = studio_details + ". Studio synthesis may be slower than Kokoro"
        self.studio_live_tts_model.setToolTip("Voice for the next spoken reply: " + details + ". Changing this does not play speech or change the Studio audition settings.")

    def _save_runtime(self):
        self.save_requested.emit(self.settings())
        self.refresh_requested.emit()

    def _send(self):
        text = self.prompt.toPlainText().strip()
        if is_deactivate_command(text):
            self.prompt.clear()
            self.deactivate_harley_requested.emit()
            return
        if text and (desktop_control_command(text) or self.desktop_control_button.isChecked()):
            self.send_requested.emit(text)
            self.prompt.clear()
            return
        if self._user_update_target:
            if self._chat_file_paths or self._chat_image_paths:
                self.set_user_update_status('Text updates only · remove attachments to queue')
                return
            if text:
                self._user_update_send_rejected = False
                self.send_requested.emit(text)
                if not self._user_update_send_rejected:
                    self.prompt.clear()
            return
        if self._chat_file_paths and not text:
            text = 'Inspect the attached files and explain what they contain.'
        if self._chat_image_paths and not text:
            text = 'Describe the attached image briefly.'
        if text and (not self._busy or self.desktop_control_button.isChecked() or desktop_control_command(text)):
            if self._chat_image_paths and not self._chat_supports_images():
                self.set_status('Select a local vision model or remove the attachment.')
                return
            self._assistant = None
            if self._chat_file_paths:
                self.send_attachments_requested.emit(text, {'image_paths': list(self._chat_image_paths),
                                                            'file_paths': list(self._chat_file_paths)})
                self._clear_chat_images()
            elif self._chat_image_paths:
                self.send_images_requested.emit(text, list(self._chat_image_paths))
                self._clear_chat_images()
            else:
                self.send_requested.emit(text)
            self.prompt.clear()

    def _sync_send_button(self):
        text = self.prompt.toPlainText()
        control_command = (self.desktop_control_button.isChecked()
                           or is_deactivate_command(text) or bool(desktop_control_command(text)))
        queue_update = bool(self._user_update_target) and not control_command
        has_attachments = bool(self._chat_file_paths or self._chat_image_paths)
        self.send_button.setText('Queue update' if queue_update else 'Send  ↗')
        self.send_button.setToolTip(
            'Queue text updates only. Remove attachments before queuing an update.'
            if queue_update else 'Send this message and its attachments to the agent.')
        self.send_button.setEnabled(bool(text.strip()) and not has_attachments
                                    if queue_update else not self._busy or control_command)
        self.clear_attachment_button.setEnabled(not self._busy or bool(self._user_update_target))

    def set_user_update_target(self, target: str | None):
        self._user_update_target = str(target or '').strip() or None
        self._sync_send_button()

    def set_user_update_status(self, text: str):
        self.user_update_status.setText(text)
        self.user_update_status.setVisible(bool(text))

    def reject_user_update(self, text: str):
        """Synchronous queue rejection keeps the unsaved input in the composer."""
        self._user_update_send_rejected = True
        self.set_user_update_status(text)

    def set_desktop_control(self, active):
        blocker = QSignalBlocker(self.desktop_control_button)
        self.desktop_control_button.setChecked(bool(active))
        self.desktop_control_button.setProperty('toolbarTitle', 'Stop control' if active else 'Browser')
        self.desktop_control_button.setAccessibleName('Stop control' if active else 'Agent Browser')
        self.harley_toolbar.refresh()
        del blocker
        self._sync_send_button()

    def _attach_chat_images(self):
        paths, _ = QFileDialog.getOpenFileNames(self, 'Attach local images', '', 'Images (*.png *.jpg *.jpeg *.webp)')
        if not paths:
            return
        try:
            from .vision_messages import local_image_message
            local_image_message('Check attachment.', paths)
        except (ValueError, OSError) as exc:
            self.set_status(str(exc)); return
        self._chat_image_paths = list(paths)
        self._sync_attachments()

    def _attach_chat_files(self):
        from .prompt_files import PICKER_FILTER
        paths, _ = QFileDialog.getOpenFileNames(self, 'Attach files', '', PICKER_FILTER)
        if not paths:
            return
        self._chat_file_paths = list(dict.fromkeys(self._chat_file_paths + paths))
        self._sync_attachments()

    def _sync_attachments(self):
        paths = self._chat_image_paths + self._chat_file_paths
        self.attach_button.setText(f'Attach ({len(paths)})' if paths else 'Attach')
        self.attach_button.setToolTip('\n'.join(Path(path).name for path in paths)
                                      or 'Attach an image or file, or analyze a file privately.')
        self.clear_attachment_button.setVisible(bool(paths))
        self._sync_send_button()

    def _think_about_file(self):
        from .private_file_ui import FILE_FILTER
        paths, _ = QFileDialog.getOpenFileNames(self, 'Think About File · private session', '', FILE_FILTER)
        if paths:
            self.think_about_file_requested.emit(list(dict.fromkeys(paths)))

    def _clear_chat_images(self):
        self._chat_image_paths = []
        self._chat_file_paths = []
        self._sync_attachments()

    def _preview(self):
        text = self.preview_text.text().strip()
        if text:
            self.preview_requested.emit(text)

    def _request_live_session(self, active):
        self.live_session_button.setText("Stop hands-free" if active else "Start hands-free")
        self.listening_status.setText("Starting hands-free microphone…" if active else "Stopping hands-free…")
        self.live_session_requested.emit(bool(active))

    def set_live_session(self, active: bool, status: str = ""):
        """Reflect controller state; never start capture from a settings restore."""
        self._live_session_active = bool(active)
        self.live_session_button.blockSignals(True)
        self.live_session_button.setChecked(bool(active))
        self.live_session_button.setText("Stop hands-free" if active else "Start hands-free")
        self.live_session_button.blockSignals(False)
        self.record_button.setEnabled(not active and not self._busy)
        self.listening_status.setText(status or ("Hands-free active · responds after pauses; speak to interrupt voice playback."
                                                if active else "Microphone off · choose hands-free to start. Headphones reduce speaker pickup."))
        self._sync_speech_controls()

    def set_listening_status(self, status: str):
        self.listening_status.setText(str(status))

    def _sample_action(self, signal):
        row = self.samples_table.currentRow()
        if 0 <= row < len(self._samples):
            item = self._samples[row]
            signal.emit(str(item.get("id") or item.get("path") or item.get("file") or ""))
        else:
            self.set_status("Select a sample row first.")

    @staticmethod
    def _sample_id(sample: dict) -> str:
        return str(sample.get("id") or sample.get("path") or sample.get("file") or "")

    def selected_training_ids(self) -> list[str]:
        return [self._sample_id(row) for row in self._samples if self._sample_id(row) in self._training_selection]

    def _training_check_changed(self, item):
        if item.column() != 0 or not 0 <= item.row() < len(self._samples):
            return
        sample = self._samples[item.row()]
        identifier = self._sample_id(sample)
        if item.checkState() == Qt.CheckState.Checked:
            self._training_selection[identifier] = str(sample.get("sha256", ""))
        else:
            self._training_selection.pop(identifier, None)
        self._update_training_summary()

    def _update_training_summary(self):
        selected = [row for row in self._samples if self._sample_id(row) in self._training_selection]
        duration = sum(float(row.get("duration", row.get("duration_seconds", 0)) or 0) for row in selected)
        ready = sum(not training_readiness(row) for row in selected)
        self.training_selection_label.setText(f"Training: {len(selected)} checked · {duration:.1f} seconds · {ready} ready for preflight")

    def clear_training_selection(self):
        self._training_selection.clear()
        self.samples_table.blockSignals(True)
        for row in range(self.samples_table.rowCount()):
            self.samples_table.item(row, 0).setCheckState(Qt.CheckState.Unchecked)
        self.samples_table.blockSignals(False)
        self._update_training_summary()

    def _open_training_dialog(self):
        if self._training_active:
            self.set_status("A training job is already running. Stop it or wait for it to finish.")
            return
        if self._busy:
            self.set_status("Finish or stop the current action before starting training.")
            return
        selected = [dict(row) for row in self._samples if self._sample_id(row) in self._training_selection]
        dialog = TrainingDialog(selected, self)
        for source, target in ((dialog.listen_requested, self.sample_play_requested),
                               (dialog.review_requested, self.sample_review_requested),
                               (dialog.transcript_requested, self.sample_transcript_requested),
                               (dialog.draft_requested, self.sample_asr_requested)):
            source.connect(lambda identifier, signal=target: self._route_training_review(identifier, signal))
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self.train_voice_requested.emit([self._sample_id(row) for row in selected], dialog.config())

    def _route_training_review(self, identifier, signal):
        self._navigate(1)
        self.sample_sections.reveal(self.samples_table)
        for index, row in enumerate(self._samples):
            if self._sample_id(row) == identifier:
                self.samples_table.selectRow(index)
                break
        signal.emit(identifier)

    def set_training_progress(self, progress: dict):
        """Display only progress reported by the actual training controller."""
        self._training_active = bool(progress.get("active", False))
        self.train_voice_button.setEnabled(self.agent_provider.currentData() != 'qwen3_omni' and not self._busy and not self._training_active)
        self.training_progress_panel.show()
        message = str(progress.get("message") or progress.get("status") or "Waiting for training status")
        step, total = progress.get("step"), progress.get("total_steps")
        measured = (isinstance(step, int) and not isinstance(step, bool)
                    and isinstance(total, int) and not isinstance(total, bool) and total > 0)
        self.training_progress_bar.setVisible(measured)
        if measured:
            self.training_progress_bar.setRange(0, total)
            self.training_progress_bar.setValue(max(0, min(step, total)))
            self.training_progress_bar.setFormat(f"Step {step} / {total}")
        loss = progress.get("loss")
        if isinstance(loss, (int, float)) and math.isfinite(loss):
            message += f" · loss {loss:.4f}"
        self.training_progress_label.setText(message)
        self.training_cancel_button.setEnabled(self._training_active)
        self._sync_speech_controls()

    def set_trained_voices(self, voices: list[dict]):
        """Controller supplies only completed, validated profile artifacts."""
        previous = self.trained_voice_combo.currentData() or ""
        self.trained_voice_combo.clear()
        self.trained_voice_combo.addItem("Base voice · no trained adapter", "")
        for voice in voices:
            path = str(voice.get("path", ""))
            if path:
                self.trained_voice_combo.addItem(str(voice.get("name") or Path(path).parent.name), path)
        index = self.trained_voice_combo.findData(previous)
        self.trained_voice_combo.setCurrentIndex(max(0, index))
        self._sync_live_voice_labels()

    def set_active_trained_voice(self, artifact_path: str):
        """Reflect a controller-validated selection without triggering synthesis."""
        self._active_trained_voice = str(artifact_path or "")
        index = self.trained_voice_combo.findData(artifact_path or "")
        if index >= 0:
            self.trained_voice_combo.setCurrentIndex(index)
        if self.tts_model.currentData() == "voxcpm2" and not self.reference_path.text().strip():
            if artifact_path:
                name = self.trained_voice_combo.itemText(index) if index >= 0 else "Trained voice"
                self.reference_status.setText("Trained profile selected")
                self.selected_reference_label.setText(name + "\nPreview voice auditions this profile. Live voice is selected separately in Conversation.")
            else:
                self.reference_status.setText("Voice design · no reference")
        self._sync_live_voice_labels()

    def focus_voice_preview(self, sample_name: str, portrayal: str):
        """Open the audition controls without generating or playing any audio."""
        self.selected_reference_label.setText(
            f"Selected: {sample_name}\n{portrayal}\nReady to audition. Click Preview voice below. No training required; try each favorite separately."
        )
        self.reference_status.setText("Reference ready")
        self.reference_status.setToolTip(f"{sample_name} · {portrayal}")
        self._show_voice_controls()
        self.preview_button.setFocus(Qt.FocusReason.OtherFocusReason)
        QTimer.singleShot(0, lambda: self.inspector_scroll.ensureWidgetVisible(self.preview_button, 0, 24))

    def append_message(self, role: str, text: str, *, preserve_stream=False):
        self._flush_chat_stream()
        active_body = self._assistant if preserve_stream else None
        text = chat_preview(text)
        if (role.lower() == 'assistant' or role.lower().startswith('harley')) and hasattr(self, 'state_dashboard'):
            self.state_dashboard.set_response(text)
        self.empty_chat.hide()
        card = QWidget()
        layout = QVBoxLayout(card)
        layout.setContentsMargins(2, 2, 2, 2)
        layout.setSpacing(4)
        agent_name = self.persona_name.text().strip() or 'Agent'
        title = label("YOU" if role.lower() in ("user", "you") else agent_name.upper() if role.lower() == "assistant" else role.upper(), "eyebrow")
        title.setTextFormat(Qt.TextFormat.PlainText)
        title.setStyleSheet("color: #83C7D3;" if role.lower() in ("user", "you") else "color: #ABB5FF;")
        layout.addWidget(title)
        body = label(text, "", True)
        body.setTextFormat(Qt.TextFormat.PlainText)
        body.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(body)
        self.chat_layout.insertWidget(self.chat_layout.count() - 1, card)
        self._assistant = active_body if active_body is not None else body if role.lower() == "assistant" else None
        self._trim_chat_display()
        QTimer.singleShot(0, lambda: self.chat_scroll.verticalScrollBar().setValue(self.chat_scroll.verticalScrollBar().maximum()))

    def update_assistant(self, text: str):
        """Coalesce display updates; full replies remain in controller memory."""
        self._pending_chat_text = chat_preview(text)
        if not self._chat_stream_timer.isActive():
            self._chat_stream_timer.start()

    def _flush_chat_stream(self):
        text = getattr(self, '_pending_chat_text', None)
        if text is None:
            return
        self._pending_chat_text = None
        self._chat_stream_timer.stop()
        if hasattr(self, 'state_dashboard'):
            self.state_dashboard.set_response(text)
        if self._assistant is None:
            self.append_message("assistant", text)
        else:
            self._assistant.setText(text)
        QTimer.singleShot(0, lambda: self.chat_scroll.verticalScrollBar().setValue(self.chat_scroll.verticalScrollBar().maximum()))

    def _trim_chat_display(self):
        # Only detach old widgets; no history/database/context mutation.
        while self.chat_layout.count() > MAX_VISIBLE_MESSAGES + 2:
            item = self.chat_layout.takeAt(1)
            widget = item.widget()
            if widget is not None:
                if self._assistant is not None and widget.isAncestorOf(self._assistant):
                    self._assistant = None
                widget.hide()
                widget.deleteLater()

    def clear_chat(self):
        """Clear widgets only; never forget a conversation or stop its work."""
        self._pending_chat_text = None
        self._chat_stream_timer.stop()
        self._assistant = None
        while self.chat_layout.count() > 2:
            item = self.chat_layout.takeAt(1)
            if item.widget():
                item.widget().deleteLater()
        self.empty_chat.show()

    def set_status(self, text: str, *, ongoing=False):
        self._generation_in_status = False
        text = str(text)
        if ongoing:
            if self._status_activity is None or self._status_activity[0] != text:
                self._status_activity = (text, time.monotonic())
            self.status_activity_timer.start()
            self._refresh_status_activity()
        else:
            self._status_activity = None
            self.status_activity_timer.stop()
            self._display_status(text)

    def _refresh_status_activity(self):
        if self._status_activity is not None:
            text, started = self._status_activity
            seconds = max(0, int(time.monotonic()-started))
            self._display_status(f'{text} · {seconds // 60}:{seconds % 60:02d} elapsed',
                                 header=f'{seconds // 60}:{seconds % 60:02d} · {text}')

    def _display_status(self, text, *, header=None):
        self.status_label.setText(text)
        self.status_label.setToolTip(html.escape(text))
        # Paint short startup stages before the next synchronous GUI step.
        self.status_label.repaint()
        self.canvas.update()

    def set_models(self, models: list[dict]):
        if hasattr(self, "mesh_status_label"):
            self._sync_mesh_controls()      # a finished mesh-model download shows as ready
        while self.model_cards.count() > 1:
            item = self.model_cards.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        for model in models:
            card, contents = panel()
            row = QHBoxLayout()
            title = label(str(model.get("name", model.get("id", "Model"))), "section")
            title.setToolTip(str(model.get("note", "")))
            row.addWidget(title, 1)
            status = str(model.get("status", "Not cached"))
            row.addWidget(label(status, "tag"))
            contents.addLayout(row)
            controls = QHBoxLayout()
            identifier = str(model.get("id", ""))
            detail = str(model.get("path", "")) or (str(model.get("note", ""))
                     if "unavailable" in status.lower() else "Local snapshot required")
            controls.addWidget(label(detail, "muted", True), 1)
            register = button("Use local folder…", lambda checked=False, key=identifier: self.register_requested.emit(key), "quiet")
            register.setEnabled(identifier != "zonos2")
            controls.addWidget(register)
            download = button("Download", lambda checked=False, key=identifier: self.download_requested.emit(key))
            download.setToolTip("Explicitly download to the local cache. Future model loads use this local copy only.")
            download.setEnabled(identifier != "zonos2" and "unavailable" not in status.lower() and not model.get("disabled", False))
            controls.addWidget(download)
            contents.addLayout(controls)
            self.model_cards.insertWidget(self.model_cards.count() - 1, card)

    def set_agent_models(self, models: list[str]):
        from .omni_profile import MODEL_ID as OMNI_MODEL, MODEL_LABEL as OMNI_LABEL, PROFILE_NOTE
        previous = self.agent_model.currentData() or self.agent_model.currentText()
        for combo in (self.agent_model, self.agent_tab_model):
            blocker = QSignalBlocker(combo)
            combo.clear()
            for model in models:
                title = {"qwen35-4b-neurons-v1": "Qwen3.5-4B · published neuron profile",
                         "nemotron-3-super-120b": "Nemotron 3 Super 120B · hybrid MoE",
                         "nemotron-3-nano-4b": "Nemotron 3 Nano 4B",
                         "gemma-4-12b-qat": "Gemma 4 12B · QAT · text",
                         "qwen35-9b-q4": "Qwen3.5-9B · Q4_K_M",
                         "gpt-oss-20b-mxfp4": "gpt-oss-20b · MXFP4",
                         "devstral-small-2-q4": "Devstral Small 2 24B · Q4_K_M",
                         "qwen36-35b-a3b-q4": "Qwen3.6-35B-A3B · UD-Q4_K_M",
                         QWEN4_MODEL_ID: SPECS[QWEN4_MODEL_ID].name,
                         QWEN4_IQ4_XS_ID: SPECS[QWEN4_IQ4_XS_ID].name,
                         **{key: SPECS[key].name for key in DORY2_MODEL_IDS},
                         "qwen38-27b-q4": "Qwen3.8-27B · UD-Q4_K_M · vision · experimental",
                         "qwen38-27b-ai3": "Qwen3.8-27B · llamAmpere AI3 · vision · experimental",
                         "kimi-linear-48b-q4": "Kimi Linear 48B-A3B · Q4_K_M · text",
                         "kimi-vl-thinking-q4": "Kimi-VL Thinking · Q4_K_M · vision",
                         'gemma4-e2b-huihui-qat': 'Gemma 4 E2B · Huihui QAT · vision',
                         'gemma4-e2b-google-qat': 'Gemma 4 E2B · Google QAT · vision',
                         OMNI_MODEL: OMNI_LABEL,
                         "qwen35-4b-huihui-v1": "Qwen3.5-4B · Huihui"}.get(model, SPECS[model].name if model in SPECS else str(model))
                combo.addItem(title, str(model))
                if model == OMNI_MODEL:
                    combo.setItemData(combo.count() - 1, PROFILE_NOTE, Qt.ItemDataRole.ToolTipRole)
                elif model == FCM_DEFAULTS['agent_fcm_model']:
                    combo.setItemData(combo.count() - 1,
                        'Text-only standalone reasoner. Uses the published 32K context by default. '
                        'A cached vision observer supplies image descriptions for visual trials. '
                        'Turn Fast controller off to compare LFM alone with a hybrid setup.', Qt.ItemDataRole.ToolTipRole)
            if not models:
                combo.addItem("No model found for this provider", "")
            index = combo.findData(previous)
            if index >= 0:
                combo.setCurrentIndex(index)
            del blocker
        self._sync_agent_controls()
        self.agent_model_empty.setVisible(not bool(models))

    def set_cached_agent_models(self, models: list[str]):
        """Keep offline GGUF discovery separate from the current chat provider."""
        self._cached_agent_models = list(models)
        self._vision_observer_catalog = None
        self.set_coding_specialist_models(models)
        self._refresh_fcm_models()
        if self.agent_provider.currentData() == 'llama_cached':
            self.set_agent_models(models)
        else:
            self._sync_vision_observer_controls()

    def set_coding_specialist_models(self, cached_models):
        """Controller supplies its offline GGUF discovery, independent of chat provider."""
        from .coding_specialist import available_specialists
        self._coding_specialist_available = available_specialists(cached_models)
        self._refresh_coding_specialist_models()

    def _refresh_coding_specialist_models(self):
        from .coding_specialist import SPECIALIST_MODELS
        combo = self.coding_specialist_model
        blocker = QSignalBlocker(combo)
        combo.clear()
        if self._coding_specialist_selection not in self._coding_specialist_available:
            combo.addItem("Selected specialist unavailable locally", None)
            combo.model().item(0).setEnabled(False)
        for identifier in self._coding_specialist_available:
            combo.addItem(SPECIALIST_MODELS[identifier], identifier)
        index = combo.findData(self._coding_specialist_selection)
        combo.setCurrentIndex(max(0, index))
        combo.setEnabled(self.coding_specialist_enabled.isChecked() and bool(self._coding_specialist_available))
        del blocker

    def _select_coding_specialist(self):
        identifier = self.coding_specialist_model.currentData()
        if identifier in self._coding_specialist_available:
            self._coding_specialist_selection = identifier

    def _refresh_fcm_models(self):
        from .fast_controller import compatible_controller_models
        self._agent_fcm_available = sorted(compatible_controller_models(self._cached_agent_models or []),
            key=lambda identifier: (identifier != FCM_DEFAULTS['agent_fcm_model'], identifier))
        combo = self.agent_fcm_model
        blocker = QSignalBlocker(combo)
        combo.clear()
        if self._agent_fcm_selection not in self._agent_fcm_available:
            spec = SPECS.get(self._agent_fcm_selection)
            combo.addItem('Unavailable locally · ' + (spec.name if spec else self._agent_fcm_selection), None)
            combo.model().item(0).setEnabled(False)
        for identifier in self._agent_fcm_available:
            spec = SPECS.get(identifier)
            combo.addItem(spec.name if spec else identifier, identifier)
        combo.setCurrentIndex(max(0, combo.findData(self._agent_fcm_selection)))
        del blocker
        self._sync_fcm_controls()

    def _select_fcm_model(self):
        identifier = self.agent_fcm_model.currentData()
        if identifier in self._agent_fcm_available:
            self._agent_fcm_selection = identifier
            self._sync_fcm_controls()

    def _sync_fcm_effort(self, *_args):
        from .fcm_effort import supported_efforts
        supported = supported_efforts(self._agent_fcm_selection)
        automatic = self.agent_fcm_effort_mode.currentData() == 'auto'
        self.agent_fcm_effort_label.setText('Effort ceiling' if automatic else 'Reasoning level')
        self.agent_fcm_reasoning_effort.setAccessibleName('Fast controller ' + ('effort ceiling' if automatic else 'reasoning level'))
        combo = self.agent_fcm_reasoning_effort
        blocker = QSignalBlocker(combo)
        for index in range(combo.count()):
            value = combo.itemData(index)
            title = 'XHigh' if value == 'xhigh' else value.capitalize()
            available = value in supported
            combo.setItemText(index, title if available else title + ' · unsupported')
            combo.model().item(index).setEnabled(available)
        del blocker

    def _sync_fcm_controls(self, *_args):
        enabled = self.agent_fcm_enabled.isChecked()
        self.agent_fcm_model.setEnabled(enabled and bool(self._agent_fcm_available))
        self.agent_fcm_effort_mode.setEnabled(enabled)
        self.agent_fcm_reasoning_effort.setEnabled(enabled)
        self._sync_fcm_effort()
        self.agent_fcm_device.setEnabled(enabled)
        self.agent_fcm_context.setEnabled(enabled)
        self.agent_fcm_max_tokens.setEnabled(enabled)
        self.agent_fcm_threads.setEnabled(enabled)
        self.agent_fcm_max_workers.setEnabled(enabled)
        self.agent_fcm_max_tokens.setMaximum(min(FCM_BOUNDS['agent_fcm_max_tokens'][1], self.agent_fcm_context.value() - 1))
        if hasattr(self, 'agent_context'):
            self._sync_vision_observer_controls()

    def set_metrics(self, metrics: dict):
        def value(*keys):
            for key in keys:
                item = metrics.get(key)
                if item is not None:
                    return f"{float(item):.2f}s" if isinstance(item, (float, int)) else str(item)
            return "—"
        first = value("first_audio_seconds", "first_audio_s", "first_audio")
        response = value("response_seconds", "elapsed_seconds", "response_s", "total_seconds")
        self.metrics_label.setText(f"First audio {first}   ·   Response {response}")
        self.metrics_label.setToolTip("\n".join(f"{key}: {value}" for key, value in metrics.items()))

    def set_generation_progress(self, progress: dict, *, show_status=False):
        self._generation_in_status = show_status
        if show_status:
            self.status_activity_timer.stop()
            self._status_activity = None
        self._generation_progress = dict(progress)
        self._generation_received = time.monotonic()
        self._refresh_generation_progress()
        if progress.get('state') == 'running':
            self.generation_timer.start()
        else:
            self.generation_timer.stop()

    def _refresh_generation_progress(self):
        if not self._generation_progress:
            return
        from .generation_diagnostics import progress_text
        progress = self._generation_progress
        elapsed = progress.get('elapsed_seconds', 0)
        if progress.get('state') == 'running':
            elapsed += time.monotonic() - self._generation_received
        self.generation_label.setText(progress_text(progress, elapsed))
        if getattr(self, '_generation_in_status', False):
            self._display_status(progress_text(progress, elapsed),
                header=f'{int(elapsed)//60}:{int(elapsed)%60:02d} · ' + str(progress.get('phase') or 'Model response'))
        detail = {key: value for key, value in progress.items() if key != 'generation_id' and value is not None}
        self.generation_label.setToolTip(
            'Counts and elapsed time describe this generation, not the whole conversation turn.\n'
            'Reasoning characters are not tokens. Context capacity is the configured maximum, not current usage.\n'
            'The model shown is the one performing this generation, including a selected coding specialist.\n'
            + '\n'.join(f'{key.replace("_", " ")}: {value}' for key, value in detail.items()))

    def finish_generation_progress(self, *, cancelled=False):
        progress = self._generation_progress
        if progress and progress.get('state') == 'running':
            elapsed = progress.get('elapsed_seconds', 0) + time.monotonic() - self._generation_received
            self.set_generation_progress(dict(progress, elapsed_seconds=elapsed,
                state='cancelled' if cancelled else 'stopped',
                finish_reason='cancelled' if cancelled else 'turn ended'))

    def set_samples(self, samples: list[dict]):
        self._samples = list(samples)
        self._training_selection = {self._sample_id(row): self._training_selection[self._sample_id(row)]
                                    for row in samples if self._sample_id(row) in self._training_selection
                                    and self._training_selection[self._sample_id(row)] == str(row.get("sha256", ""))}
        self.samples_table.blockSignals(True)
        self.samples_table.setRowCount(len(samples))
        total = 0.0
        for row, item in enumerate(samples):
            duration = float(item.get("duration", item.get("duration_seconds", 0)) or 0)
            total += duration
            path = str(item.get("path", item.get("file", "")))
            status = "Cached local clip"
            errors = training_readiness(item)
            status += "\n" + ("; ".join(errors) if errors else "Text supplied" if str(item.get("transcript", "")).strip() else "Local ASR on training start")
            source = " · ".join(str(item[k]) for k in ("actor", "portrayal", "title", "channel", "source_url") if item.get(k))
            name = str(item.get("name") or Path(path).stem).replace("-", " ").title()
            transcript = str(item.get("transcript", item.get("text", "")))
            if not transcript and item.get("draft_transcript"):
                transcript = "Draft: " + str(item["draft_transcript"])
            values = [name, f"{duration:.1f} s", status, source, transcript]
            check = QTableWidgetItem("")
            check.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsSelectable)
            check.setCheckState(Qt.CheckState.Checked if self._sample_id(item) in self._training_selection else Qt.CheckState.Unchecked)
            check.setToolTip("Include this clip in training. Missing text is transcribed locally; original audio is preserved.")
            self.samples_table.setItem(row, 0, check)
            for col, value in enumerate(values, start=1):
                cell = QTableWidgetItem(value)
                cell.setToolTip(path if col == 1 else value)
                self.samples_table.setItem(row, col, cell)
            self.samples_table.setRowHeight(row, 60)
        self.samples_table.blockSignals(False)
        self.sample_count.setText(f"{len(samples)} / 20 clips  ·  {total:.1f} / 200 seconds")
        if not self._collection_initialised:
            self.sample_tools_button.setChecked(len(samples) < 20)
            self._collection_initialised = True
        self._show_sample_details()
        self._update_training_summary()

    def _show_sample_details(self):
        if not hasattr(self, "sample_details"):
            return
        index = self.samples_table.currentRow()
        if not 0 <= index < len(self._samples):
            self.sample_details.setPlainText("Select a clip to inspect its source and duration, or check clips for training.")
            self.sample_selection_label.setText("No clip selected")
            return
        item = self._samples[index]
        name = str(item.get("name") or Path(str(item.get("path") or item.get("file") or "clip")).stem)
        self.sample_selection_label.setText("Selected clip: " + name)
        parts = ["Cached local clip · no verification step required"]
        readiness = training_readiness(item)
        parts.append("Training: " + ("; ".join(readiness) if readiness else "selection is sufficient; missing text is generated locally"))
        start, end = item.get("source_start_seconds"), item.get("source_end_seconds")
        if isinstance(start, (int, float)) and isinstance(end, (int, float)):
            parts.append(f"Source interval: {start:.3f}–{end:.3f} seconds")
        source = " · ".join(str(item[key]) for key in ("title", "channel", "source_url") if item.get(key))
        if source:
            parts.append(source)
        self.sample_details.setPlainText("\n".join(parts))

    def open_image_library(self):
        from .project_images_dialog import ProjectImagesDialog
        dialog = getattr(self, 'image_library_dialog', None)
        if dialog is None:
            self.image_library_dialog = dialog = ProjectImagesDialog(self)
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()
        dialog.refresh()

    def _vm_file_browser(self):
        from .vm_files_dialog import VMFilesDialog
        dialog = getattr(self, 'vm_files_dialog', None)
        if dialog is None:
            self.vm_files_dialog = dialog = VMFilesDialog(self)
            dialog.site_status.connect(lambda text, ongoing: self.set_status(text, ongoing=ongoing))
        return dialog

    def open_project_site(self, key):
        self._vm_file_browser().open_named_site(key)

    def open_vm_files(self):
        dialog = self._vm_file_browser()
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()
        dialog.refresh()

    def open_code_workspace(self):
        from .project_workspace_ui import ProjectWorkspaceDialog
        dialog = getattr(self, 'code_workspace_dialog', None)
        if dialog is None:
            self.code_workspace_dialog = dialog = ProjectWorkspaceDialog(self)
        if dialog.isMinimized():
            dialog.setWindowState(dialog.windowState() & ~Qt.WindowState.WindowMinimized)
        dialog.show()
        self._sync_code_status()
        dialog.raise_()
        dialog.activateWindow()
        return dialog

    def open_code_prompt(self, draft=''):
        """Return to the ordinary Prompt tab. Never submit on behalf of the operator."""
        from PyQt6.QtWidgets import QMessageBox
        if draft and self.prompt.toPlainText().strip():
            if QMessageBox.question(self.code_workspace_dialog, 'Keep current draft?',
                    'Append the code request to your existing draft in Prompt?',
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                    QMessageBox.StandardButton.Cancel) != QMessageBox.StandardButton.Yes:
                return
            draft = self.prompt.toPlainText().rstrip() + '\n\n' + draft
        if draft:
            self.prompt.setPlainText(draft)
        if self.isMinimized():
            self.setWindowState(self.windowState() & ~Qt.WindowState.WindowMinimized)
        dialog = getattr(self, 'code_workspace_dialog', None)
        if dialog and dialog.isVisible() and dialog.frameGeometry().intersects(self.frameGeometry()):
            dialog.showMinimized()
        self.show()
        self.raise_()
        self.activateWindow()
        self._work_status_action('prompt')

    def set_busy(self, busy: bool):
        if not busy:
            self._flush_chat_stream()
        self._busy = busy
        self.trial_hold_strip.set_busy(busy)
        self._sync_image_controls()
        self.memory_panel.set_busy(busy)
        self._sync_send_button()
        self.attach_button.setEnabled(not busy)
        self.attach_image_action.setEnabled(not busy and self._chat_supports_images())
        self.attach_file_action.setEnabled(not busy)
        self.think_about_file_action.setEnabled(not busy)
        self.clear_attachment_button.setEnabled(not busy or bool(self._user_update_target))
        self.preview_button.setEnabled(not busy)
        self.warmup_button.setEnabled(not busy)
        self.activate_harley_button.setEnabled(not busy and not self._activating_harley)
        self.record_button.setEnabled(not busy and not self._live_session_active)
        self.stop_button.setEnabled(busy)
        self.train_voice_button.setEnabled(self.agent_provider.currentData() != 'qwen3_omni' and not busy and not self._training_active)
        self.clear_training_button.setEnabled(not busy)
        self.use_trained_voice_button.setEnabled(self.agent_provider.currentData() != 'qwen3_omni' and not busy)
        self.canvas.set_active(busy)
        self._sync_speech_controls()

    def set_activation_status(self, text, *, activating=False, detail="", running_tool=None):
        self._activating_harley = activating
        if running_tool and not activating:
            operation, seconds = running_tool
            minutes, seconds_part = divmod(seconds, 60)
            clock = (f'{minutes // 60}:{minutes % 60:02d}:{seconds_part:02d}' if minutes >= 60
                     else f'{minutes}:{seconds_part:02d}')
            notice = f'{clock} · {operation} running'
            if self.tool_elapsed.text() != notice:
                self.tool_elapsed.setText(notice)
                self.tool_elapsed.setToolTip(f'{operation} has been running for {clock}. '
                                             'This clock shows time since the call started. It does not measure progress.')
                style = 'color:#EDC678;' if minutes >= 2 else ''
                if self.tool_elapsed.styleSheet() != style:
                    self.tool_elapsed.setStyleSheet(style)
                self.activation_status.hide()
                self.tool_elapsed.show()
        elif self.tool_elapsed.text():
            self.tool_elapsed.setText('')
            self.tool_elapsed.hide()
            self.activation_status.show()
        if self.activation_status.text() != text:
            self.activation_status.setText(text)
        self.activation_status.setToolTip(detail or text)
        self.activate_harley_button.setText("Activating…" if activating else "Activate")
        self.activate_harley_button.setEnabled(not self._busy and not activating)

    def set_character_state(self, snapshot):
        self._character_state = dict(snapshot)
        self.memory_panel.set_character_state(snapshot)
        self.state_dashboard.set_snapshot(snapshot)
        self.character_state_changed.emit(dict(snapshot))
        if self.avatar_widget is not None:
            self.avatar_widget.set_character_state(snapshot)

    def _avatar_controls_page(self):
        page = QScrollArea()
        page.setWidgetResizable(True)
        page.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        page.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        body = QWidget()
        page.setWidget(body)
        layout = QVBoxLayout(body)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)
        self.avatar_enabled = QCheckBox("Animate replies")
        self.avatar_enabled.setToolTip("Enable the character stage and animation commands in the agent’s replies.")
        self.avatar_enabled.setChecked(bool(DEFAULTS.get("avatar_enabled", True)))
        self.avatar_enabled.toggled.connect(self._avatar_enabled_changed)
        layout.addWidget(self.avatar_enabled)
        self.avatar_controls_host = QWidget()
        self.avatar_controls_layout = QVBoxLayout(self.avatar_controls_host)
        self.avatar_controls_layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.avatar_controls_host)
        heading = QHBoxLayout()
        self.avatar_prompt_toggle = button("Prompt", kind="quiet")
        self.avatar_prompt_toggle.setCheckable(True)
        self.avatar_prompt_toggle.setToolTip("Show the full editable animation instruction.")
        heading.addWidget(self.avatar_prompt_toggle)
        heading.addWidget(button("Save character", lambda: self.save_avatar_requested.emit(self.settings()), "quiet"))
        layout.addLayout(heading)
        self.avatar_instruction = QTextEdit()
        self.avatar_instruction.setAcceptRichText(False)
        self.avatar_instruction.setPlainText(DEFAULTS.get("avatar_instruction", ""))
        self.avatar_instruction.setMinimumHeight(100)
        self.avatar_instruction.setMaximumHeight(170)
        self.avatar_instruction.setToolTip("Exact animation instruction appended to the system prompt when enabled. Commands are filtered out of displayed and spoken text.")
        layout.addWidget(self.avatar_instruction)
        self.avatar_instruction.hide()
        self.avatar_prompt_toggle.toggled.connect(self.avatar_instruction.setVisible)
        from .avatar_commands import current_wardrobe_instruction
        self.avatar_tool_contract = label(current_wardrobe_instruction(), "muted", True)
        self.avatar_tool_contract.setTextFormat(Qt.TextFormat.PlainText)
        self.avatar_tool_contract.setToolTip("Current built-in command schema, appended after the editable instruction when animation is enabled.")
        layout.addWidget(self.avatar_tool_contract)
        self.avatar_tool_contract.hide()
        self.avatar_prompt_toggle.toggled.connect(self.avatar_tool_contract.setVisible)
        self.avatar_prompt_toggle.toggled.connect(lambda _checked: self._refresh_wardrobe_contract())
        layout.addStretch()
        return page

    def _refresh_wardrobe_contract(self):
        from .avatar_commands import current_wardrobe_instruction
        self.avatar_tool_contract.setText(current_wardrobe_instruction())

    def _reflect_from_shortcut(self):
        self.open_settings('activity')
        self.memory_action_requested.emit('reflection_now', {})

    def _microphone_from_shortcut(self):
        self._navigate(0)
        self.harley_details.setCurrentWidget(self.prompt_panel)
        self.live_session_button.click()

    def _browser_from_shortcut(self):
        self._navigate(0)
        self.desktop_control_button.click()

    def _ensure_avatar(self):
        if (self.property('session_shutting_down') or self.avatar_widget is not None
                or not self.avatar_enabled.isChecked()):
            return
        try:
            from .avatar_view import AvatarWidget
            self.avatar_widget = AvatarWidget(self.avatar_host)
            self.avatar_widget.wardrobeChanged.connect(self._refresh_wardrobe_contract)
            self.avatar_widget.statusChanged.connect(self.avatar_status.setText)
            self.avatar_controls_layout.addWidget(self.avatar_widget.detach_controls())
            self.avatar_widget.controls_widget.show()
            self.avatar_layout.addWidget(self.avatar_widget)
            from .self_controls import restore_appearance_controls
            restore_appearance_controls(self)
            from .gui_help import apply_avatar_help
            apply_avatar_help(self.avatar_widget)
            self.avatar_status.hide()
            self.avatar_widget.set_character_state(self._character_state)
            self.avatar_widget.set_speaking(self._avatar_speaking)
            for command in self._avatar_commands:
                self.avatar_widget.apply_command(command)
            self._avatar_commands.clear()
        except (ImportError, OSError, RuntimeError) as exc:
            self.avatar_status.show()
            self.avatar_status.setText("Local avatar unavailable: " + str(exc))

    def _avatar_enabled_changed(self, enabled):
        if not enabled:
            self._avatar_commands.clear()
            self.shutdown_avatar()
            self.avatar_status.setText("Character animation is disabled.")
        elif self.pages.currentIndex() == 0 and self.isVisible():
            self._ensure_avatar()

    def apply_avatar_command(self, command):
        if not self.avatar_enabled.isChecked():
            return
        if self.avatar_widget is not None:
            self.avatar_widget.apply_command(command)
        else:
            self._avatar_commands = (self._avatar_commands + [dict(command)])[-4:]
            self.avatar_status.setText("Animation queued · open the main workspace to view the character.")

    def set_avatar_speaking(self, speaking):
        self._avatar_speaking = bool(speaking)
        if self.avatar_widget is not None:
            self.avatar_widget.set_speaking(self._avatar_speaking)

    def shutdown_avatar(self):
        self.avatar_status.show()
        if self.avatar_widget is not None:
            widget, self.avatar_widget = self.avatar_widget, None
            retirement = widget.shutdown()
            if retirement is not None:
                if not hasattr(self, '_avatar_retirements'):
                    self._avatar_retirements = []
                self._avatar_retirements.append(retirement)
            controls = widget.controls_widget
            self.avatar_controls_layout.removeWidget(controls)
            controls.setParent(widget)
            self.avatar_layout.removeWidget(widget)
            widget.deleteLater()

    def avatar_shutdown_pending(self):
        """Qt must remain alive until WebEngine pages and profiles are gone."""
        pending = []
        for event in getattr(self, '_avatar_retirements', []):
            if event.is_set():
                event._webengine_owners = ()  # Native destruction already completed.
            else:
                pending.append(event)
        self._avatar_retirements = pending
        return bool(pending)

    def settings(self) -> dict:
        return {
            **self.memory_panel.settings(),
            **self.agent_web_controls.settings(),
            "website_theme": self.website_theme.currentData() or "blueprint",
            "website_auto_update": self.website_auto_update.isChecked(),
            "visual_monitor_auto": self.visual_monitor_auto.isChecked(),
            "avatar_enabled": self.avatar_enabled.isChecked(),
            "avatar_instruction": self.avatar_instruction.toPlainText(),
            "persona_name": self.persona_name.text().strip(),
            "user_title": self.user_title.text().strip(),
            "traits": self.traits.toPlainText().strip(),
            "voice_description": self.voice_description.toPlainText().strip(),
            "system_prompt_override_enabled": self.system_prompt_override_enabled.isChecked(),
            "system_prompt_override": self.system_prompt_editor.toPlainText(),
            "conversation_tools_enabled": self.conversation_tools_enabled.isChecked(),
            "conversation_tool_instruction": self.conversation_tool_instruction.toPlainText(),
            "voice_prompt_override_enabled": self.voice_prompt_override_enabled.isChecked(),
            "voice_prompt_override": self.voice_prompt_editor.toPlainText(),
            "cosyvoice_prompt_prefix": self.cosyvoice_prompt_prefix.text(),
            "training_selection": dict(self._training_selection),
            "reference_path": self.reference_path.text().strip(),
            "reference_text": self.reference_text.text().strip(),
            "tts_model": self.tts_model.currentData() or "voxcpm2",
            "agent_model": self.agent_model.currentData() or "",
            "device": self.device.currentData() or "cpu",
            "reasoning_gpu_device": self.reasoning_gpu_device.currentData() or 'auto',
            "speech_gpu_device": self.speech_gpu_device.currentData() or 'auto',
            "image_gpu_device": self.image_gpu_device.currentData() or 'auto',
            "studio_gpu_device": self.studio_gpu_device.currentData() or 'auto',
            "share_reasoning_voice_gpu": self.share_reasoning_voice_gpu.isChecked(),
            "kokoro_device": self.kokoro_device.currentData() or 'cpu',
            "live_speak": self.live_speak.isChecked(),
            "live_tts_model": (self._omni_saved_live_tts or 'kokoro') if self.live_tts_model.currentData() == 'omni'
                              else self.live_tts_model.currentData() or "kokoro",
            "omni_speaker": self.omni_speaker.currentData() or 'Chelsie',
            "omni_speech_style": self.omni_speech_style.currentData() or 'auto',
            "omni_asr_backend": self.omni_asr_backend.currentData() or 'whisper',
            "voxcpm_merge_lora": self.voxcpm_merge_lora.isChecked(),
            "voxcpm_trim_kv": self.voxcpm_trim_kv.isChecked(),
            "voxcpm_efficient_attention": self.voxcpm_efficient_attention.isChecked(),
            "voxcpm_compact_memory": self.voxcpm_compact_memory.isChecked(),
            "voxcpm_cuda_graph": self.voxcpm_cuda_graph.isChecked(),
            "studio_live_steps": self.studio_live_steps.currentData(),
            "studio_streaming": self.studio_streaming.isChecked(),
            "studio_prebuffer_seconds": self.studio_prebuffer_seconds.value(),
            "studio_stream_rtf_limit": self._studio_stream_rtf_limit,
            "live_silence_ms": self.live_silence_ms.value(),
            "speech_muted": self.speech_muted.isChecked(),
            "speech_models_enabled": self.speech_models_enabled.isChecked(),
            "kokoro_voice": self.kokoro_voice.currentData() or "af_heart",
            "portrayal": self.portrayal.currentText(),
            "agent_provider": self.agent_provider.currentData() or "ollama",
            **self._current_model_tuning(),
            "sampling_revision": 1,
            "agent_model_tuning": deepcopy(self._agent_model_tuning),
            "agent_fcm_enabled": self.agent_fcm_enabled.isChecked(),
            "agent_fcm_model": self._agent_fcm_selection,
            "agent_fcm_effort_mode": self.agent_fcm_effort_mode.currentData() or 'user',
            "agent_fcm_reasoning_effort": self.agent_fcm_reasoning_effort.currentData() or 'off',
            "agent_fcm_context": self.agent_fcm_context.value(),
            "agent_fcm_max_tokens": self.agent_fcm_max_tokens.value(),
            "agent_fcm_threads": self.agent_fcm_threads.value(),
            "agent_fcm_max_workers": self.agent_fcm_max_workers.value(),
            "agent_fcm_device": self.agent_fcm_device.currentData() or 'cpu',
            "agent_reasoning_budget": self.agent_reasoning_budget.value(),
            "agent_route_reasoning_budget": self.agent_route_reasoning_budget.value(),
            "agent_lookup_reasoning_budget": self.agent_lookup_reasoning_budget.value(),
            "agent_qwen4_engine": self._agent_qwen4_engine_setting,
            "agent_model_engines": dict(self._agent_model_engines),
            "visual_observer_overrides": deepcopy(self._vision_observer_overrides),
            "agent_strata_vision_gpu_device": self.agent_strata_vision_gpu_device.currentData() or 'cpu',
            "agent_strata_vision_devices": dict(self._strata_vision_devices,
                **({self._strata_vision_model: self.agent_strata_vision_gpu_device.currentData() or 'cpu'} if self._strata_vision_model else {})),
            "agent_strata_helper_gpu_device": self.agent_strata_helper_gpu_device.currentData() or 'cpu',
            "agent_strata_helper_cache_mib": self.agent_strata_helper_cache_mib.value(),
            "agent_strata_vision_min_tokens": self.agent_strata_vision_min_tokens.value(),
            "agent_strata_vision_max_tokens": self.agent_strata_vision_max_tokens.value(),
            "agent_strata_prompt_cache": self.agent_strata_prompt_cache.isChecked(),
            "agent_strata_prefill": self.agent_strata_prefill.currentData(),
            "agent_qwen4_mtp_depth": self.agent_qwen4_mtp_depth.currentData(),
            "dory_loops": self.dory_loops.currentData(),
            "dory_preferences_initialized": self._dory_preferences_initialized,
            "agent_dory_self_draft": self.agent_dory_self_draft.isChecked(),
            "agent_dory_lookup_draft": self.agent_dory_lookup_draft.isChecked(),
            "agent_dory_plain_q4": self.agent_dory_plain_q4.isChecked(),
            "agent_dory_q4_lanes": self.agent_dory_q4_lanes.isChecked(),
            "agent_dory_lane_count": self.agent_dory_lane_count.currentData(),
            "agent_dory_lookahead": self.agent_dory_lookahead.currentData(),
            "agent_dory_draft_tokens": self.agent_dory_draft_tokens.currentData(),
            "agent_dory_adaptive_draft": self.agent_dory_adaptive_draft.isChecked(),
            "agent_dory_draft_window_max": self.agent_dory_draft_window_max.currentData(),
            "agent_dory_parallel_draft": self.agent_dory_parallel_draft.isChecked(),
            "agent_dory_parallel_window": self.agent_dory_parallel_window.currentData(),
            "agent_llama_batch": self.agent_llama_batch.currentData(),
            "agent_llama_ubatch": self.agent_llama_ubatch.currentData(),
            "agent_llama_reserve_mib": self.agent_llama_reserve_mib.value(),
            "agent_llama_n_cpu_moe": self.agent_llama_n_cpu_moe.value(),
            "agent_llama_moe_cache_mib": self.agent_llama_moe_cache_mib.value(),
            "agent_llama_moe_cpu_share": self.agent_llama_moe_cpu_share.value(),
            "agent_qwen4_mtp": self.agent_qwen4_mtp.isChecked(),
            "agent_strata_qwen4_mtp": self.agent_strata_qwen4_mtp.isChecked(),
            "agent_strata_qwen4_dflash2": self.agent_strata_qwen4_dflash2.isChecked(),
            "agent_strata_qwen4_coordinated": self.agent_strata_qwen4_coordinated.isChecked(),
            "strata_shared_lanes": False,  # Retired preferences cannot reactivate on save.
            "fast_spoken_replies": self.fast_spoken_replies.isChecked(),
            "coding_specialist_enabled": self.coding_specialist_enabled.isChecked(),
            "coding_specialist_model": self._coding_specialist_selection,
            "agent_cpu": self.agent_cpu.isChecked(),
            "agent_model_variant": self.agent_model_variant.currentData() or "bf16",
            "agent_native_threads": self.agent_native_threads.value(),
            "agent_native_batch_threads": self.agent_native_batch_threads.value(),
            "agent_gpu_layers": self.agent_gpu_layers.value(),
            "workspace_read_chars": self.limits_panel.legacy_workspace_value(),
            "character_limits": self.limits_panel.values(),
            **self.limits_panel.memory_values(),
            "memory_buffer_pool_mib": self.memory_buffer_pool_mib.value(),
            "agent_steering_profile": self.agent_steering_profile.currentData(),
            "agent_steering_l14": self.agent_steering_sliders["agent_steering_l14"].value() / 100,
            "agent_steering_l13": self.agent_steering_sliders["agent_steering_l13"].value() / 100,
            "image_model": self.image_model.currentData(),
            "image_compute_mode": self.image_compute_mode.currentData(),
            "image_steps": self.image_sliders["image_steps"].value(),
            "image_guidance": self.image_sliders["image_guidance"].value() / 10,
            "image_width": self.image_width.currentData(),
            "image_height": self.image_height.currentData(),
            "image_seed": self.image_seed.value(),
            "image_sampler": self.image_sampler.currentData(),
            "image_scheduler": self.image_scheduler.currentData(),
            "image_clip_skip": self.image_clip_skip.currentData(),
            "image_clothing_profile": self.image_clothing_profile.isChecked(),
            "image_instruction_experiment": self.image_instruction_experiment.isChecked(),
            "image_person_edit": self.image_person_edit.isChecked(),
            "mesh_model": self.mesh_model.currentData(),
            "mesh_mv_variant": self.mesh_mv_variant.currentData(),
            "mesh_compute_mode": self.mesh_compute_mode.currentData(),
            "mesh_dtype": self.mesh_dtype.currentData(),
            "mesh_steps": self.mesh_steps.value(),
            "mesh_guidance": round(self.mesh_guidance.value(), 1),
            "mesh_octree_resolution": self.mesh_octree_resolution.currentData(),
            "mesh_face_limit": self.mesh_face_limit.value(),
            "mesh_flashvdm": self.mesh_flashvdm.isChecked(),
            "mesh_remove_background": self.mesh_remove_background.currentData(),
            "mesh_view_size": self.mesh_view_size.currentData(),
            "mesh_green_form": self.mesh_green_form.isChecked(),
            "image_use_agent_prompt": self.image_use_agent_prompt.isChecked(),
            "image_prompt_instruction": self.image_prompt_instruction.toPlainText(),
            "image_reference_paths": list(self._image_reference_paths),
            "ollama_endpoint": self.ollama_endpoint.text().strip(),
            "llama_endpoint": self.llama_endpoint.text().strip(),
            "tts_python": self.tts_python.text().strip(),
            "cosyvoice_repo": self.cosyvoice_repo.text().strip(),
            "asr_path": self.asr_path.text().strip(),
            "asr_device": self.asr_device.currentData() or "cpu",
            "asr_cuda_library_path": self.asr_cuda_library_path.text().strip(),
            "asr_language": self.asr_language.currentData(),
            "asr_threads": self.asr_threads.value(),
            "diarization_backend": self.diarization_backend.currentData() or 'off',
            "diarization_threads": self.diarization_threads.value(),
            "persona_sliders": {key: slider.value() for key, slider in self.persona_sliders.items()},
            "voice_sliders": {key: slider.value() for key, slider in self.voice_sliders.items()},
        }

    def apply_settings(self, settings: dict):
        from .config import (validate_dory_draft_modes, validate_dory_lookup_draft,
                             validate_dory_plain_q4, validate_dory_q4_lanes, validate_dory_lane_count, validate_dory_lookahead)
        draft_fields = ('agent_dory_self_draft', 'agent_dory_lookup_draft', 'agent_dory_plain_q4', 'agent_dory_q4_lanes',
                        'agent_dory_adaptive_draft', 'agent_dory_parallel_draft')
        draft_modes = {key: settings.get(key, getattr(self, key).isChecked()) for key in draft_fields}
        validate_dory_lookup_draft(draft_modes['agent_dory_lookup_draft'])
        validate_dory_q4_lanes(draft_modes['agent_dory_q4_lanes'])
        validate_dory_plain_q4(draft_modes['agent_dory_plain_q4'])
        for key, validator in (('agent_dory_lane_count', validate_dory_lane_count),
                               ('agent_dory_lookahead', validate_dory_lookahead)):
            if key in settings:
                validator(settings[key])
        validate_dory_draft_modes(draft_modes['agent_dory_adaptive_draft'], draft_modes['agent_dory_parallel_draft'],
                                 lookup=draft_modes['agent_dory_lookup_draft'], self_draft=draft_modes['agent_dory_self_draft'],
                                 q4_lanes=draft_modes['agent_dory_q4_lanes'],
                                 plain_q4=draft_modes['agent_dory_plain_q4'] or (
                                     is_dory_q4_model(settings.get('agent_model', self.agent_model.currentData()))
                                     and not draft_modes['agent_dory_q4_lanes']))
        if ('dory_preferences_initialized' in settings or is_dory_model(settings.get('agent_model'))
                or any(key in settings for key in DORY_RECOMMENDED_DEFAULTS if key.startswith('agent_dory_') or key == 'dory_loops')):
            self._dory_preferences_initialized = has_dory_preferences(settings)
        self._syncing_prompts = True
        if 'agent_strata_vision_gpu_device' in settings or 'agent_strata_vision_devices' in settings:
            self._strata_vision_fallback = settings.get('agent_strata_vision_gpu_device', self._strata_vision_fallback)
            self._strata_vision_devices = dict.fromkeys((*QWEN4_MODEL_IDS, 'qwen36-35b-a3b-q4'), self._strata_vision_fallback)
            self._strata_vision_devices.update(settings.get('agent_strata_vision_devices') or {})
            self._strata_vision_model = None
        self.agent_web_controls.apply_settings(settings)
        if 'website_theme' in settings:
            from .website_themes import normalize_website_theme
            self.website_theme.setCurrentIndex(self.website_theme.findData(normalize_website_theme(settings['website_theme'])))
        if 'website_auto_update' in settings:
            self.website_auto_update.setChecked(bool(settings['website_auto_update']))
        if 'visual_monitor_auto' in settings:
            self.visual_monitor_auto.setChecked(settings['visual_monitor_auto'] is True)
        if isinstance(settings.get('visual_observer_overrides'), dict):
            from .vision_defaults import copy_overrides
            self._vision_observer_overrides = copy_overrides(settings['visual_observer_overrides'])
        self.memory_panel.apply_settings(settings)
        if "avatar_enabled" in settings:
            self.avatar_enabled.setChecked(bool(settings["avatar_enabled"]))
        if "avatar_instruction" in settings:
            self.avatar_instruction.setPlainText(str(settings["avatar_instruction"]))
        if "training_selection" in settings:
            value = settings["training_selection"]
            self._training_selection = {str(key): str(digest) for key, digest in value.items()} if isinstance(value, dict) else {}
            if self._samples:
                self.set_samples(self._samples)
        for key in ("persona_name", "user_title", "reference_path", "reference_text", "ollama_endpoint", "llama_endpoint", "tts_python", "cosyvoice_repo", "asr_path", "asr_cuda_library_path"):
            if key in settings:
                getattr(self, key).setText(str(settings[key]))
        for key in ("traits", "voice_description"):
            if key in settings:
                getattr(self, key).setPlainText(str(settings[key]))
        # Provider changes populate a different model inventory. Restore the
        # saved model only after that inventory exists, including Omni -> GGUF.
        for key in ("tts_model", "device", "agent_provider", "agent_model", "agent_model_variant", "live_tts_model", "kokoro_voice", "kokoro_device", "asr_device", "studio_live_steps", "diarization_backend", 'omni_speaker', 'omni_speech_style', 'omni_asr_backend'):
            if key in settings:
                combo = getattr(self, key)
                index = combo.findData(settings[key])
                if index >= 0:
                    combo.setCurrentIndex(index)
        self._sync_model_tuning()
        if isinstance(settings.get('agent_model_tuning'), dict):
            self._agent_model_tuning = deepcopy(settings['agent_model_tuning'])
        if "asr_language" in settings:
            code = str(settings["asr_language"] or "").strip().lower()
            index = self.asr_language.findData(code)
            if index < 0:
                self.asr_language.addItem(code, code)
                index = self.asr_language.count() - 1
            self.asr_language.setCurrentIndex(index)
        for key in ('reasoning_gpu_device', 'speech_gpu_device', 'studio_gpu_device', 'image_gpu_device', 'agent_strata_vision_gpu_device', 'agent_strata_helper_gpu_device', 'agent_fcm_device'):
            if key in settings:
                selector = str(settings[key])
                field = getattr(self, key)
                index = field.findData(selector)
                if index < 0:
                    field.addItem('Unavailable · ' + selector, selector)
                    index = field.count() - 1
                field.setCurrentIndex(index)
        if 'share_reasoning_voice_gpu' in settings:
            self.share_reasoning_voice_gpu.setChecked(bool(settings['share_reasoning_voice_gpu']))
        if "live_speak" in settings:
            self.live_speak.setChecked(bool(settings["live_speak"]))
        if "speech_models_enabled" in settings:
            self.speech_models_enabled.blockSignals(True)
            self.speech_models_enabled.setChecked(bool(settings["speech_models_enabled"]))
            self.speech_models_enabled.blockSignals(False)
        if settings.get('agent_reasoning_effort') in ('low', 'high', 'xhigh'):
            self._agent_reasoning_effort = settings['agent_reasoning_effort']
        self._apply_effort_policy(settings.get('agent_routine_reasoning_effort'))
        if "enable_thinking" in settings:
            self.enable_thinking.setChecked(bool(settings["enable_thinking"]))
        self._sync_reasoning_level()
        self._sync_effort_controls()
        if 'agent_qwen4_engine' in settings:
            self._agent_qwen4_engine_setting = settings['agent_qwen4_engine']
        if 'agent_model_engines' in settings and isinstance(settings['agent_model_engines'], dict):
            self._agent_model_engines = dict(settings['agent_model_engines'])
        if 'agent_qwen4_engine' in settings or 'agent_model_engines' in settings:
            self._sync_agent_runtime_control(force=True)
        if 'agent_qwen4_mtp' in settings:
            self.agent_qwen4_mtp.setChecked(bool(settings['agent_qwen4_mtp']))
        if 'agent_strata_qwen4_mtp' in settings:
            self.agent_strata_qwen4_mtp.setChecked(settings['agent_strata_qwen4_mtp'] is True)
        if 'agent_strata_qwen4_dflash2' in settings:
            self.agent_strata_qwen4_dflash2.setChecked(settings['agent_strata_qwen4_dflash2'] is True)
            self.agent_strata_qwen4_coordinated.setChecked(settings.get('agent_strata_qwen4_coordinated', False) is True)
        for key in draft_fields:
            if key in settings:
                field = getattr(self, key)
                blocked = field.blockSignals(True)
                field.setChecked(settings[key] is True)
                field.blockSignals(blocked)
        for key in ('agent_strata_prefill', 'agent_qwen4_mtp_depth', 'dory_loops', 'agent_dory_draft_tokens',
                    'agent_dory_draft_window_max', 'agent_dory_parallel_window',
                    'agent_dory_lane_count', 'agent_dory_lookahead', *LLAMA_QWEN4_DEFAULTS):
            if key in settings:
                field = getattr(self, key)
                if isinstance(field, QComboBox):
                    index = field.findData(settings[key])
                    if key == 'agent_dory_lookahead' and index < 0:
                        # Valid custom/imported limits must survive the compact
                        # preset menu without silently reverting to the default.
                        index = next((i for i in range(field.count())
                                      if field.itemData(i) > settings[key]), field.count())
                        field.insertItem(index, str(settings[key]), settings[key])
                    field.setCurrentIndex(index if index >= 0 else field.findData(DEFAULTS[key]))
                else:
                    field.setValue(settings[key])
        self._sync_qwen4_tuning()
        if 'agent_strata_prompt_cache' in settings:
            self.agent_strata_prompt_cache.setChecked(bool(settings['agent_strata_prompt_cache']))
        if 'agent_strata_helper_cache_mib' in settings:
            self.agent_strata_helper_cache_mib.setValue(int(settings['agent_strata_helper_cache_mib']))
        if 'agent_strata_vision_min_tokens' in settings or 'agent_strata_vision_max_tokens' in settings:
            self.limits_panel.set_vision_tokens(
                settings.get('agent_strata_vision_min_tokens', self.agent_strata_vision_min_tokens.value()),
                settings.get('agent_strata_vision_max_tokens', self.agent_strata_vision_max_tokens.value()))
        if 'fast_spoken_replies' in settings:
            self.fast_spoken_replies.setChecked(bool(settings['fast_spoken_replies']))
        if "coding_specialist_enabled" in settings:
            self.coding_specialist_enabled.setChecked(bool(settings["coding_specialist_enabled"]))
        if "coding_specialist_model" in settings:
            self._coding_specialist_selection = str(settings["coding_specialist_model"])
        if "coding_specialist_enabled" in settings or "coding_specialist_model" in settings:
            self._refresh_coding_specialist_models()
        if 'agent_fcm_enabled' in settings:
            self.agent_fcm_enabled.setChecked(settings['agent_fcm_enabled'] is True)
        if 'agent_fcm_model' in settings:
            self._agent_fcm_selection = str(settings['agent_fcm_model'])
            self._refresh_fcm_models()
        for key in ('agent_fcm_context', 'agent_fcm_max_tokens', 'agent_fcm_threads', 'agent_fcm_max_workers'):
            if key in settings:
                getattr(self, key).setValue(int(settings[key]))
        for key in ('agent_fcm_effort_mode', 'agent_fcm_reasoning_effort'):
            if key in settings:
                field = getattr(self, key)
                index = field.findData(settings[key])
                if index >= 0:
                    field.setCurrentIndex(index)
        self._sync_fcm_effort()
        if "agent_cpu" in settings:
            self.agent_cpu.setChecked(bool(settings["agent_cpu"]))
        for key in ("voxcpm_merge_lora", "voxcpm_trim_kv", "voxcpm_efficient_attention", "voxcpm_compact_memory", "voxcpm_cuda_graph", "studio_streaming"):
            if key in settings:
                getattr(self, key).setChecked(bool(settings[key]))
        if "studio_prebuffer_seconds" in settings:
            self.studio_prebuffer_seconds.setValue(float(settings["studio_prebuffer_seconds"]))
        if "studio_stream_rtf_limit" in settings:
            self._studio_stream_rtf_limit = settings["studio_stream_rtf_limit"]
        for key, multiplier in (("agent_temperature", 100), ("agent_top_p", 100), ("agent_top_k", 1), ("agent_min_p", 100)):
            if key in settings:
                self.agent_samplers[key].setValue(round(float(settings[key]) * multiplier))
        for key in ("agent_max_tokens", "agent_context", "agent_reasoning_budget", "agent_route_reasoning_budget", "agent_lookup_reasoning_budget", "agent_native_threads", "agent_native_batch_threads", "agent_gpu_layers", "memory_buffer_pool_mib"):
            if key in settings:
                getattr(self, key).setValue(int(settings[key]))
        if ('character_limits' in settings or 'workspace_read_chars' in settings
                or self.limits_panel.memory_fields.keys() & settings.keys()):
            self.limits_panel.set_settings({'workspace_read_chars': self.limits_panel.legacy_workspace_value(),
                'character_limits': self.limits_panel.values()} | settings)
        if "agent_steering_profile" in settings:
            index = self.agent_steering_profile.findData(settings["agent_steering_profile"])
            if index >= 0:
                self.agent_steering_profile.setCurrentIndex(index)
        for key, slider in self.agent_steering_sliders.items():
            if key in settings:
                slider.setValue(round(float(settings[key]) * 100))
        for key in ("image_model", "image_compute_mode", "image_width", "image_height",
                    "image_sampler", "image_scheduler", "image_clip_skip"):
            if key in settings:
                combo = getattr(self, key)
                index = combo.findData(settings[key])
                if index >= 0:
                    combo.setCurrentIndex(index)
        for key, multiplier in (("image_steps", 1), ("image_guidance", 10)):
            if key in settings:
                self.image_sliders[key].setValue(round(float(settings[key]) * multiplier))
        if "image_seed" in settings:
            self.image_seed.setValue(int(settings["image_seed"]))
        if "image_clothing_profile" in settings:
            self.image_clothing_profile.setChecked(bool(settings["image_clothing_profile"]))
        if "image_instruction_experiment" in settings:
            self.image_instruction_experiment.setChecked(bool(settings["image_instruction_experiment"]))
        if "image_person_edit" in settings:
            self.image_person_edit.setChecked(bool(settings["image_person_edit"]))
        self._apply_mesh_settings(settings)
        if "image_use_agent_prompt" in settings:
            self.image_use_agent_prompt.setChecked(bool(settings["image_use_agent_prompt"]))
        if "image_prompt_instruction" in settings:
            self.image_prompt_instruction.setPlainText(str(settings["image_prompt_instruction"]))
        if "image_reference_paths" in settings:
            self.set_image_references(settings["image_reference_paths"])
        if "live_silence_ms" in settings:
            self.live_silence_ms.setValue(int(settings["live_silence_ms"]))
        if "asr_threads" in settings:
            self.asr_threads.setValue(int(settings["asr_threads"]))
        if 'diarization_threads' in settings:
            self.diarization_threads.setValue(int(settings['diarization_threads']))
        if "speech_muted" in settings:
            self.speech_muted.blockSignals(True)
            self.speech_muted.setChecked(bool(settings["speech_muted"]))
            self.speech_muted.blockSignals(False)
        if "portrayal" in settings:
            self.portrayal.setCurrentText(str(settings["portrayal"]))
        for name in ("persona_sliders", "voice_sliders"):
            for key, value in settings.get(name, {}).items():
                slider = getattr(self, name).get(key)
                if slider is not None:
                    slider.setValue(max(0, min(100, int(value))))
        for key in ("system_prompt_override_enabled", "voice_prompt_override_enabled", "conversation_tools_enabled"):
            if key in settings:
                getattr(self, key).setChecked(bool(settings[key]))
        for key, field in (("system_prompt_override", self.system_prompt_editor), ("voice_prompt_override", self.voice_prompt_editor),
                           ("conversation_tool_instruction", self.conversation_tool_instruction)):
            if key in settings:
                field.setPlainText(str(settings[key]))
        if "cosyvoice_prompt_prefix" in settings:
            self.cosyvoice_prompt_prefix.setText(str(settings["cosyvoice_prompt_prefix"]))
        self._syncing_prompts = False
        self._sync_prompt_editors()
        self._sync_agent_controls()
        self._sync_speech_controls()
        self._apply_platform_capabilities()

    def set_agent_web_settings(self, settings):
        """Synchronize persisted browser policy without confirmations or signals."""
        self.agent_web_controls.apply_settings(settings)


def main():
    """UI-only preview; no model, microphone or network activity."""
    from .avatar_view import configure_avatar_renderer
    configure_avatar_renderer()
    app = QApplication.instance() or QApplication(sys.argv)
    window = MainWindow()
    app.aboutToQuit.connect(window.shutdown_avatar)
    app.aboutToQuit.connect(window.close_generated_image_viewer)
    if "--page" in sys.argv:
        window._navigate(int(sys.argv[sys.argv.index("--page") + 1]))
    window.showMaximized()
    screenshot_result = [1 if "--screenshot" in sys.argv else 0]
    if "--screenshot" in sys.argv:
        from .avatar_view import capture_ready_window
        index = sys.argv.index("--screenshot")
        target = Path(sys.argv[index + 1]).resolve()
        def capture_finished(success):
            screenshot_result[0] = 0 if success else 1
            app.quit()
        window._screenshot_capture = capture_ready_window(window, target, capture_finished)
    return app.exec() or screenshot_result[0]


if __name__ == "__main__":
    raise SystemExit(main())
