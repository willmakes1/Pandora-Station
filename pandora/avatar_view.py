"""Offline character stage. Browser receives only bounded presentation data."""
from __future__ import annotations
from .config import DATA

import json
import mimetypes
import os
import secrets
import sys
import threading
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlencode, urlsplit

from PyQt6.QtCore import QObject, QUrl, Qt, QTimer, QElapsedTimer, pyqtSignal, pyqtSlot
from PyQt6.QtGui import QColor, QDesktopServices
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QComboBox,
    QDoubleSpinBox, QDialog, QSlider, QSpinBox, QColorDialog, QSizePolicy,
)

from .avatar_commands import OUTFITS, RETIRED_BUILTIN_CLIPS, available_clips, validate_command
from .avatar_overlay import DesktopOverlay, DesktopPreferences
from .wardrobe import (DEFAULT_OUTFIT, BUILTIN_OUTFIT_IDS, GUI_OUTFIT_IDS, selection_parts, selection_token, validate_palette, load_wardrobe,
                       record_selection, record_palette, record_defaults)
from .modification_log import provenance, modification_context
from .wardrobe_provenance import read_manifest, outfit_tooltip

ROOT = Path(__file__).resolve().parents[1]
WEB_ROOT = ROOT / "assets/avatar_viewer"
MODEL_ROOT = ROOT / "assets/avatar/harley"


def appearance_provenance(source, widget=None):
    """Capture the last slider edit's origin before its debounce timer runs."""
    context = provenance()
    if context.get('source') == 'unspecified':
        context.update(actor='user', source=source)
        parent = widget
        while parent is not None:
            provider = getattr(parent, 'modification_provenance', None)
            if callable(provider):
                context.update(provider('user', source))
                break
            parent = parent.parentWidget() if hasattr(parent, 'parentWidget') else None
    return context


def configure_avatar_renderer() -> None:
    """Call before QApplication; reserve the primary GPU for reasoning."""
    from .avatar_rendering import configure_environment
    configure_environment()
    from PyQt6.QtCore import QCoreApplication
    QCoreApplication.setAttribute(Qt.ApplicationAttribute.AA_ShareOpenGLContexts)


def capture_ready_window(window, target, finished, *, timeout_ms=60_000):
    """Capture only after the visible avatar's first rendered frame, or fail.

    This belongs to explicit screenshot mode, never ordinary application startup.
    A timeout still saves a diagnostic image and receipt, but reports failure to
    the launcher. The caller closes through its normal drain/retirement path.
    """
    target = Path(target)
    timer = QTimer(window)
    timer.setInterval(100)
    elapsed = QElapsedTimer(); elapsed.start()
    state = {'ready_since': None, 'finished': False}

    def poll():
        if state['finished']:
            return
        expected = window.pages.currentIndex() == 0 and window.avatar_enabled.isChecked()
        stage = window.avatar_widget
        ready = bool(stage is not None and stage.loaded and not stage.closed
                     and stage.view is not None and stage.view.isVisible()) if expected else None
        now = elapsed.elapsed()
        if not expected or ready:
            if state['ready_since'] is None:
                state['ready_since'] = now
            # Let WebEngine's rendered frame reach Qt's compositor before grab.
            # This short settle interval applies only after actual readiness.
            settled = now - state['ready_since'] >= 200
        else:
            state['ready_since'] = None
            settled = False
        if not settled and now < timeout_ms:
            return
        state['finished'] = True
        timer.stop()
        success = settled
        receipt = {'avatar_expected': expected, 'avatar_ready': ready,
                   'elapsed_ms': now, 'success': success}
        if not success:
            receipt['error'] = 'Avatar did not present a ready frame before the screenshot deadline.'
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            if not window.grab().save(str(target)):
                raise OSError('Could not save screenshot image.')
            target.with_suffix('.status.json').write_text(
                json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
        except (OSError, RuntimeError, ValueError) as exc:
            success = False
            receipt.update(success=False, error=str(exc))
        print('Pandora screenshot: ' + json.dumps(receipt),
              file=sys.stdout if success else sys.stderr, flush=True)
        timer.deleteLater()
        finished(success)

    timer.timeout.connect(poll)
    timer.start()
    return timer


def retire_webengine_view(view, page, profile):
    """Retire native objects in order and report their completed destruction."""
    completed = threading.Event()
    # Reparenting transfers ownership back to Python; retain the wrappers until
    # the GUI observes completion, even if the avatar parent is deleted first.
    completed._webengine_owners = (view, page, profile)
    if profile is not None:
        profile.setParent(None)
        (page or view).destroyed.connect(profile.deleteLater)
        profile.destroyed.connect(lambda *_: completed.set())
    else:
        view.destroyed.connect(lambda *_: completed.set())
    view.deleteLater()
    return completed


class AssetServer:
    """Token-scoped, read-only loopback server exposing approved visual assets only."""
    def __init__(self, web_root: Path = WEB_ROOT, model_root: Path | None = None):
        self.roots = {"web": web_root.resolve(), "model": (model_root or MODEL_ROOT).resolve()}
        from .wardrobe_design import root
        root().mkdir(parents=True, exist_ok=True)
        self.roots['wardrobe'] = root().resolve()
        self.selected_revision = 'original'
        self.token = secrets.token_urlsafe(24)
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args):
                pass

            def do_HEAD(self):
                self._serve(False)

            def do_GET(self):
                self._serve(True)

            def _serve(self, body):
                if self.headers.get("Host", "") != owner.host:
                    self.send_error(403)
                    return
                target = owner.resolve(self.path)
                if target is None:
                    self.send_error(404)
                    return
                try:
                    data = target.read_bytes()
                except OSError:
                    self.send_error(404)
                    return
                mime = {".js": "text/javascript", ".glb": "model/gltf-binary"}.get(
                    target.suffix.lower(), mimetypes.guess_type(target.name)[0] or "application/octet-stream")
                self.send_response(200)
                self.send_header("Content-Type", mime)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("Referrer-Policy", "no-referrer")
                # GLTFLoader decodes embedded PNGs with fetch(blob:...) before
                # createImageBitmap. LocalRequests still rejects foreign blobs.
                self.send_header("Content-Security-Policy", "default-src 'none'; script-src 'self' 'unsafe-inline' qrc:; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; connect-src 'self' blob:; worker-src 'none'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'")
                self.end_headers()
                if body:
                    try:
                        self.wfile.write(data)
                    except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                        pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.host = f"127.0.0.1:{self.server.server_port}"
        self.origin = f"http://{self.host}"
        self.base = f"{self.origin}/{self.token}/"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True, name="AvatarAssets")
        self.thread.start()

    def resolve(self, request: str) -> Path | None:
        path = unquote(urlsplit(request).path)
        prefix = f"/{self.token}/"
        if not path.startswith(prefix) or "\\" in path or "\x00" in path or ":" in path:
            return None
        bits = path[len(prefix):].split("/")
        if len(bits) < 2 or bits[0] not in self.roots or any(p in ("", ".", "..") for p in bits):
            return None
        root = self.roots[bits[0]]
        if bits == ['model', 'harley.glb'] and root == MODEL_ROOT.resolve():
            from .avatar_revision import current
            target, self.selected_revision = current()
            return target
        target = root.joinpath(*bits[1:]).resolve()
        if not target.is_relative_to(root) or not target.is_file():
            return None
        try:
            if target.stat().st_size > 64 * 1024 * 1024:
                return None
        except OSError:
            return None
        if bits[0] == "wardrobe":
            allowed = target.suffix.lower() == ".glb" or target.name == "manifest.json"
        elif bits[0] == "model":
            allowed = target.suffix.lower() in {".glb", ".png", ".jpg", ".jpeg", ".webp"}
        else:
            allowed = target.suffix.lower() in {".html", ".js", ".css", ".json"}
        return target if allowed else None

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)


class _Bridge(QObject):
    reported = pyqtSignal(str)

    @pyqtSlot(str)
    def report(self, message: str):
        if len(message) <= 4000:
            self.reported.emit(message)


class AvatarWidget(QWidget):
    wardrobeChanged = pyqtSignal()
    statusChanged = pyqtSignal(str)
    ready = pyqtSignal()

    def __init__(self, parent=None, appearance_path=None):
        super().__init__(parent)
        self.server = None
        self.view = None
        self.profile = None
        self.loaded = False
        self.closed = False
        self.pending_command = None
        self.popout = None
        self.desktop_overlay = None
        self.desktop_active = False
        self.desktop_preferences = DesktopPreferences.load(DATA / "avatar_desktop.json")
        self.last_state = {}
        self.speaking = False
        self.outfit = DEFAULT_OUTFIT
        self.designed_revision = None
        self.wardrobe_path = Path(appearance_path) if appearance_path is not None else DATA / 'avatar_wardrobe.json'
        wardrobe = load_wardrobe(self.wardrobe_path)
        self.requested_outfit = selection_token(wardrobe['items'])
        self.palette_defaults = wardrobe['defaults']
        self.current_palettes = {}
        self.available_outfits = {DEFAULT_OUTFIT}
        self.avatar_family = 'legacy-v1'
        self._motion_save_timer = QTimer(self)
        self._motion_save_timer.setSingleShot(True)
        self._motion_save_timer.timeout.connect(self._save_motion_strength)
        self._desktop_save_timer = QTimer(self)
        self._desktop_save_timer.setSingleShot(True)
        self._desktop_save_timer.timeout.connect(self._save_desktop_preferences)
        self._desktop_framing_timer = QTimer(self)
        self._desktop_framing_timer.setSingleShot(True)
        self._desktop_framing_timer.timeout.connect(self._read_desktop_framing)
        self.layout_ = QVBoxLayout(self)
        self.layout_.setContentsMargins(0, 0, 0, 0)
        self._controls_detached = False
        self.controls_widget = QWidget(self)
        self.controls_widget.setObjectName("avatarControls")
        self.controls_layout = QVBoxLayout(self.controls_widget)
        self.controls_layout.setContentsMargins(0, 0, 0, 0)
        self.controls_layout.setSpacing(8)
        self.layout_.addWidget(self.controls_widget)
        # These controls can be reparented into the workspace inspector without
        # replacing the stage or its WebEngine view.
        self.destroyed.connect(self.controls_widget.deleteLater)
        self.clips = QComboBox()
        for name in available_clips():
            self.clips.addItem(name.replace("_", " ").title(), name)
        self.clips.setToolTip("Choose a locally authored animation. Add clips in Blender and re-export the GLB to expand this list.")
        self.speed = QDoubleSpinBox(); self.speed.setRange(.25, 2); self.speed.setSingleStep(.1); self.speed.setValue(1)
        self.speed.setPrefix("Speed "); self.speed.setToolTip("Playback speed; does not change the reasoning or voice models.")
        self.speed.setMinimumWidth(125)
        self.blend = QDoubleSpinBox(); self.blend.setRange(.05, 2); self.blend.setSingleStep(.05); self.blend.setValue(.4)
        self.blend.setPrefix("Blend "); self.blend.setSuffix(" s"); self.blend.setToolTip("Time to crossfade between animations.")
        self.blend.setMinimumWidth(135)
        play = QPushButton("Play"); play.clicked.connect(lambda: self.apply_command({"clip": self.clips.currentData(), "speed": self.speed.value(), "blend": self.blend.value(), "duration": self.clip_duration(), "loop": False}))
        idle = QPushButton("Stop"); idle.clicked.connect(lambda: self.apply_command({"clip": "idle"}))
        physics_label = QLabel("Secondary motion")
        self.physics = QSlider(Qt.Orientation.Horizontal)
        self.physics.setRange(0, 100)
        self.physics.setMaximumWidth(200)
        self.physics.setValue(self._load_motion_strength())
        self.physics.setToolTip("Damped hair and soft-tissue motion driven by body movement. Zero disables it. Changes save locally; this does not alter the voice or model settings.")
        self.physics.valueChanged.connect(self._set_motion_strength)
        self.physics_value = QLabel(f"{self.physics.value()}%")
        self.outfits = QComboBox(); self.bottom_outfits = QComboBox()
        self.palette_buttons = {}
        wardrobe_rows = []
        compact_wardrobe_rows = []
        for piece, selector in (('top', self.outfits), ('bottom', self.bottom_outfits)):
            piece_label = QLabel(piece.title())
            colors = []
            for name in BUILTIN_OUTFIT_IDS:
                if name in GUI_OUTFIT_IDS: selector.addItem(name.title(), name)
            selector.setToolTip('Choose clothing; Harley changes offscreen.')
            selector.activated.connect(lambda _index: self.switch_outfit({'top': self.outfits.currentData(), 'bottom': self.bottom_outfits.currentData()}))
            for slot in ('primary', 'secondary'):
                color = QPushButton('●'); color.setFixedWidth(38); color.setEnabled(False)
                color.clicked.connect(lambda _checked=False, p=piece, s=slot: self._choose_color(p, s))
                self.palette_buttons[(piece, slot)] = color; colors.append(color)
            reset = QPushButton('↺'); reset.setFixedWidth(38); reset.setToolTip('Restore this clothing item’s original colors.')
            reset.clicked.connect(lambda _checked=False, p=piece: self._reset_palette(p))
            wardrobe_rows.append((piece_label, selector, *colors, reset))
            compact_wardrobe_rows.extend(((piece_label, selector), (*colors, reset)))
        self._show_selected_items(self.requested_outfit)
        self.desktop_button = QPushButton("Desktop")
        self.desktop_button.setCheckable(True)
        self.desktop_button.setToolTip("Show a click-through character above the taskbar. The main app can be minimized; return here to resize or close her.")
        self.desktop_button.toggled.connect(self._toggle_desktop)
        self.desktop_replay = QPushButton("↦")
        self.desktop_replay.setAccessibleName("Replay desktop entrance")
        self.desktop_replay.setMaximumWidth(45)
        self.desktop_replay.setEnabled(False)
        self.desktop_replay.setToolTip("Walk in again from the right edge of the screen.")
        self.desktop_replay.clicked.connect(self._replay_desktop)
        self.desktop_size = QSlider(Qt.Orientation.Horizontal)
        self.desktop_size.setRange(180, 720)
        self.desktop_size.setMaximumWidth(150)
        self.desktop_size.setValue(self.desktop_preferences.height)
        self.desktop_size.setAccessibleName("Desktop character size")
        self.desktop_size.setToolTip("Overlay height in screen pixels. Changes save locally.")
        self.desktop_size_value = QLabel(f"{self.desktop_preferences.height} px")
        self.desktop_position = QSpinBox()
        self.desktop_position.setRange(0, 5000)
        self.desktop_position.setValue(self.desktop_preferences.right_offset)
        self.desktop_position.setPrefix("Right ")
        self.desktop_position.setSuffix(" px")
        self.desktop_position.setAccessibleName("Desktop distance from right")
        self.desktop_position.setToolTip("Horizontal distance from the work area's right edge. Adjust this to place her above your Wi-Fi icon; the initial position is approximate.")
        self.desktop_position.setMinimumWidth(150)
        self.desktop_lift = QSpinBox()
        self.desktop_lift.setRange(-100, 300)
        self.desktop_lift.setValue(self.desktop_preferences.lift)
        self.desktop_lift.setPrefix("Lift ")
        self.desktop_lift.setSuffix(" px")
        self.desktop_lift.setAccessibleName("Desktop vertical adjustment")
        self.desktop_lift.setToolTip("Raise or lower her feet relative to the taskbar. Zero uses the screen's available work area.")
        self.desktop_lift.setMinimumWidth(125)
        size_label = QLabel("Size")
        self.desktop_size.valueChanged.connect(self._desktop_preferences_changed)
        self.desktop_position.valueChanged.connect(self._desktop_preferences_changed)
        self.desktop_lift.valueChanged.connect(self._desktop_preferences_changed)
        walking = []
        for label, x in (("Walk left", -1.2), ("Center", 0), ("Walk right", 1.2)):
            button = QPushButton(label)
            button.clicked.connect(partial(self._walk, x))
            walking.append(button)
        pop = QPushButton("Pop out")
        pop.setToolTip("Keep the character visible in a separate window while you chat.")
        pop.clicked.connect(self._pop_out)
        reload_button = QPushButton("↻")
        reload_button.setAccessibleName("Reload character")
        reload_button.setMaximumWidth(45)
        reload_button.setToolTip("Reload the locally exported character. Voice and reasoning models stay loaded.")
        reload_button.clicked.connect(self.reload_character)
        restore = QPushButton('Original avatar')
        restore.setToolTip('Restore the original face, hair, body and rig. Saved designs remain available.')
        restore.clicked.connect(self.restore_original)
        source = QPushButton("Blender source")
        source.setToolTip("Open the editable rig, materials, meshes and animation actions in Blender.")
        source.clicked.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(MODEL_ROOT / "harley.blend"))))
        assets = QPushButton("Asset folder")
        assets.clicked.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(MODEL_ROOT))))
        self._wide_control_rows = (
            (self.clips, play, idle, self.speed, self.blend),
            (physics_label, self.physics, self.physics_value),
            *wardrobe_rows,
            (self.desktop_button, self.desktop_replay, size_label, self.desktop_size,
             self.desktop_size_value, self.desktop_position, self.desktop_lift),
            (*walking, pop, reload_button, restore, source, assets),
        )
        self._compact_control_rows = (
            (self.clips,), (play, idle), (self.speed, self.blend),
            (physics_label, self.physics_value), (self.physics,),
            *compact_wardrobe_rows,
            (self.desktop_button, self.desktop_replay),
            (size_label, self.desktop_size, self.desktop_size_value),
            (self.desktop_position,), (self.desktop_lift,),
            (walking[0], walking[2]), (walking[1], pop, reload_button),
            (restore,), (source, assets),
        )
        self._arrange_controls(compact=False)
        self.stage_placeholder = QLabel("")
        self.stage_placeholder.setObjectName("muted")
        self.stage_placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.stage_placeholder.setWordWrap(True)
        self.layout_.addWidget(self.stage_placeholder, 1)
        self.stage_placeholder.hide()
        self.status = QLabel("Opening local stage…")
        self.status.setWordWrap(True)
        self.layout_.addWidget(self.status)
        self.setMinimumHeight(420)

    def _arrange_controls(self, *, compact):
        while self.controls_layout.count():
            item = self.controls_layout.takeAt(0)
            row = item.layout()
            if row is not None:
                while row.count():
                    row.takeAt(0)
        for widgets in self._compact_control_rows if compact else self._wide_control_rows:
            row = QHBoxLayout()
            row.setSpacing(6)
            for widget in widgets:
                row.addWidget(widget)
            if not compact:
                row.addStretch(1)
            self.controls_layout.addLayout(row)
        if compact:
            self.clips.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            self.clips.setMinimumContentsLength(12)
            for selector in (self.clips, self.outfits, self.bottom_outfits):
                selector.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            self.physics.setMaximumWidth(16777215)

    def detach_controls(self):
        """Return controls for a scrollable sidebar; the caller reparents/shows them."""
        if not self._controls_detached:
            self._controls_detached = True
            self.layout_.removeWidget(self.controls_widget)
            self.controls_widget.setParent(None)
            self._arrange_controls(compact=True)
            self.setMinimumHeight(190)
            if self.view is not None:
                if self.desktop_active:
                    self._stage_minimum_size.setHeight(160)
                else:
                    self.view.setMinimumHeight(160)
        return self.controls_widget

    def _insert_stage_view(self):
        self.layout_.insertWidget(0 if self._controls_detached else 1, self.view, 1)
        self.stage_placeholder.hide()

    @staticmethod
    def _load_motion_strength():
        try:
            value = json.loads((DATA / "avatar_motion.json").read_text()).get("strength", .55)
            return round(max(0, min(1, float(value))) * 100)
        except (OSError, ValueError, TypeError, OverflowError):
            return 55

    def _set_motion_strength(self, value):
        self._motion_save_context = appearance_provenance('avatar_motion_slider', self)
        self.physics_value.setText(f"{value}%")
        self._call("setPhysics", value / 100)
        self._motion_save_timer.start(180)

    def _save_motion_strength(self):
        from .config import atomic_json
        context = getattr(self, '_motion_save_context', None) or appearance_provenance('avatar_motion_slider', self)
        with modification_context(**context):
            atomic_json(DATA / "avatar_motion.json", {"strength": self.physics.value() / 100})

    def _desktop_preferences_changed(self, *_args):
        self._desktop_save_context = appearance_provenance('avatar_desktop_slider', self)
        self.desktop_preferences.height = self.desktop_size.value()
        self.desktop_preferences.right_offset = self.desktop_position.value()
        self.desktop_preferences.lift = self.desktop_lift.value()
        self.desktop_size_value.setText(f"{self.desktop_preferences.height} px")
        if self.desktop_overlay:
            self.desktop_overlay.apply_preferences(self.desktop_preferences)
        self._desktop_save_timer.start(200)

    def _save_desktop_preferences(self):
        context = getattr(self, '_desktop_save_context', None) or appearance_provenance('avatar_desktop_slider', self)
        with modification_context(**context):
            self.desktop_preferences.save(DATA / "avatar_desktop.json")

    def _toggle_desktop(self, enabled):
        if enabled:
            self.show_desktop()
        else:
            self.hide_desktop()

    def show_desktop(self):
        if self.closed or self.desktop_active:
            return
        if self.popout and self.popout.isVisible():
            self.popout.close()
        if not self.view:
            self._start()
        if not self.view:
            self.desktop_button.blockSignals(True)
            self.desktop_button.setChecked(False)
            self.desktop_button.blockSignals(False)
            return
        self.desktop_active = True
        self._stage_minimum_size = self.view.minimumSize()
        self._stage_focus_policy = self.view.focusPolicy()
        self.desktop_button.blockSignals(True)
        self.desktop_button.setChecked(True)
        self.desktop_button.setText("Back to stage")
        self.desktop_button.blockSignals(False)
        self.desktop_replay.setEnabled(True)
        if self.desktop_overlay is None:
            self.desktop_overlay = DesktopOverlay(self.desktop_preferences)
            self.destroyed.connect(self.desktop_overlay.close)
            self.desktop_overlay.motion.connect(lambda value: self._call("setDesktopMotion", value))
            self.desktop_overlay.dismissed.connect(self._desktop_dismissed)
            self.desktop_overlay.framingRequested.connect(self._refresh_desktop_framing)
            self.desktop_overlay.outfitRequested.connect(self._apply_hidden_outfit)
        self.loaded = False
        self.status.setText("Preparing desktop character…")
        self.desktop_overlay.attach_view(self.view)
        self.stage_placeholder.setText("Harley is on your desktop.")
        self.stage_placeholder.show()
        self.desktop_overlay.present()
        self.view.load(self._stage_url(overlay=True))

    def hide_desktop(self):
        if not self.desktop_active:
            return
        self.desktop_active = False
        self.desktop_overlay.stop_motion()
        self.desktop_overlay.hide()
        self.desktop_overlay.take_view()
        self.desktop_button.blockSignals(True)
        self.desktop_button.setChecked(False)
        self.desktop_button.setText("Desktop")
        self.desktop_button.blockSignals(False)
        self.desktop_replay.setEnabled(False)
        if self.closed:
            return
        self._insert_stage_view()
        self.view.setMinimumSize(self._stage_minimum_size)
        self.view.setFocusPolicy(self._stage_focus_policy)
        self.view.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, False)
        self.view.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, False)
        self.page.setBackgroundColor(QColor("#10151e"))
        self.loaded = False
        self.status.setText("Opening local stage…")
        self.view.show()
        self.view.load(self._stage_url())

    def _desktop_dismissed(self):
        if not self.closed:
            self.hide_desktop()

    def _replay_desktop(self):
        if self.desktop_active and self.loaded:
            self.desktop_overlay.enter_from_right()

    def _refresh_desktop_framing(self):
        self._desktop_framing_timer.start(80)

    def _read_desktop_framing(self):
        if not self.closed and self.desktop_active and self.loaded:
            self.page.runJavaScript("window.pandoraAvatar.inspect().overlayFraming",
                                    lambda value: self.desktop_overlay.update_framing(value) if not self.closed and self.desktop_overlay else None)

    def _stage_visible(self):
        if self.closed:
            return False
        return (self.isVisible() or bool(self.popout and self.popout.isVisible())
                or bool(self.desktop_active and self.desktop_overlay and self.desktop_overlay.isVisible()))

    def _walk(self, x, _checked=False):
        self.apply_command({"clip": "walk", "x": x, "z": 0, "duration": 3.5, "blend": self.blend.value(), "speed": self.speed.value()})

    def showEvent(self, event):
        super().showEvent(event)
        if not self.view and not self.closed:
            self._start()
        self._call("setActive", True)

    def hideEvent(self, event):
        if not self.closed:
            self._call("setActive", bool(self.popout and self.popout.isVisible())
                       or bool(self.desktop_active and self.desktop_overlay and self.desktop_overlay.isVisible()))
        super().hideEvent(event)

    def _pop_out(self):
        if self.desktop_active:
            self.hide_desktop()
        if not self.view:
            self._start()
        if not self.view:
            return
        if self.popout and self.popout.isVisible():
            self.popout.raise_()
            return
        if self.popout is None:
            self.popout = QDialog(self)
            self.popout.setWindowTitle("Harley · Pandora Station")
            self.popout.resize(650, 800)
            layout = QVBoxLayout(self.popout)
            layout.setContentsMargins(0, 0, 0, 0)
            self.popout.finished.connect(self._dock_stage)
        self.popout.layout().addWidget(self.view)
        self.stage_placeholder.setText("Harley is in the separate character window.")
        self.stage_placeholder.show()
        self.popout.show()
        self._call("setActive", True)

    def _dock_stage(self, _result=0):
        if self.view and not self.closed:
            self._insert_stage_view()
            self.view.show()
            self._call("setActive", self.isVisible())

    def restore_original(self):
        from .avatar_revision import activate
        activate('original')
        self.reload_character()

    def _stage_url(self, overlay=False):
        # Supply the saved selection before the viewer renders its first frame.
        query = {'outfit': self.requested_outfit}
        if overlay:
            query['overlay'] = '1'
        return QUrl(self.server.base + 'web/index.html?' + urlencode(query))

    def reload_character(self):
        if self.closed:
            return
        if not self.view:
            self._start()
            return
        self.loaded = False
        self.status.setText("Reloading character…")
        if self.desktop_active:
            self.desktop_overlay.present()
        self.view.load(self._stage_url(overlay=self.desktop_active))

    def _start(self):
        if not (MODEL_ROOT / "harley.glb").is_file():
            self.status.setText("Character assets are not installed yet.")
            return
        try:
            from PyQt6.QtWebEngineCore import QWebEnginePage, QWebEngineProfile, QWebEngineSettings, QWebEngineUrlRequestInterceptor
            from PyQt6.QtWebEngineWidgets import QWebEngineView
            from PyQt6.QtWebChannel import QWebChannel
        except ImportError:
            self.status.setText("Install the cached PyQt6-WebEngine wheels to open the character stage.")
            return
        self.server = AssetServer()
        origin, base = self.server.origin, self.server.base

        class LocalRequests(QWebEngineUrlRequestInterceptor):
            def interceptRequest(self, info):
                url = info.requestUrl().toString()
                allowed = url.startswith(base) or url == "qrc:///qtwebchannel/qwebchannel.js" or url.startswith(("data:image/", "blob:" + origin + "/"))
                info.block(not allowed)

        class Page(QWebEnginePage):
            def acceptNavigationRequest(self, url, kind, is_main):
                return url.toString().startswith(base)

            def javaScriptConsoleMessage(page_self, level, message, line, source):
                if not self.closed and level == QWebEnginePage.JavaScriptConsoleMessageLevel.ErrorMessageLevel:
                    self.status.setText("Stage: " + message[:250])

        self.profile = QWebEngineProfile(self)
        self.interceptor = LocalRequests(self.profile)
        self.profile.setUrlRequestInterceptor(self.interceptor)
        self.profile.downloadRequested.connect(lambda item: item.cancel())
        self.view = QWebEngineView(self)
        self.page = Page(self.profile, self.view)
        # Paint the initial blank document like the stage while Chromium loads.
        # Desktop mode still changes this page to transparent when attaching it.
        self.page.setBackgroundColor(QColor("#10151e"))
        self.view.setPage(self.page)
        settings = self.page.settings()
        for option in (QWebEngineSettings.WebAttribute.LocalContentCanAccessRemoteUrls,
                       QWebEngineSettings.WebAttribute.LocalContentCanAccessFileUrls,
                       QWebEngineSettings.WebAttribute.JavascriptCanOpenWindows,
                       QWebEngineSettings.WebAttribute.JavascriptCanAccessClipboard,
                       QWebEngineSettings.WebAttribute.PluginsEnabled):
            settings.setAttribute(option, False)
        settings.setAttribute(QWebEngineSettings.WebAttribute.WebGLEnabled, True)
        self.page.permissionRequested.connect(lambda permission: permission.deny())
        self.bridge = _Bridge(self)
        self.bridge.reported.connect(self._report)
        self.channel = QWebChannel(self.page)
        self.channel.registerObject("bridge", self.bridge)
        self.page.setWebChannel(self.channel)
        self._insert_stage_view()
        self.view.setMinimumHeight(160 if self._controls_detached else 330)
        self.view.load(self._stage_url())

    def _report(self, text):
        if self.closed:
            return
        try:
            event = json.loads(text)
        except ValueError:
            return
        if not isinstance(event, dict):
            return
        if event.get("type") == "ready":
            if bool(event.get("isOverlay", False)) != self.desktop_active:
                return  # Ignore a ready event from the page being replaced.
            self.loaded = True
            self.avatar_family = str(event.get('avatarFamily') or 'legacy-v1')
            from .wardrobe_design import root
            try: self.designed_revision = self._compatible_designed_manifest().get('sha256')
            except (OSError, ValueError): self.designed_revision = None
            self.available_outfits = {name for name in event.get("availableOutfits", [DEFAULT_OUTFIT]) if name in OUTFITS}
            self.outfit = event.get("outfit", DEFAULT_OUTFIT)
            if not all(name in self.available_outfits for name in selection_parts(self.requested_outfit).values()):
                self.requested_outfit = self.outfit
                record_selection(self.outfit, self.wardrobe_path)
            self._refresh_available_outfits()
            self._show_selected_items(self.requested_outfit)
            try:
                self.palette_defaults = record_defaults(event.get('defaults', {}), self.wardrobe_path)['defaults']
            except ValueError: self.palette_defaults = {}
            self.current_palettes = event.get('palettes', {})
            self.wardrobeChanged.emit()
            for name, pieces in load_wardrobe(self.wardrobe_path)['palettes'].items():
                for piece, colors in pieces.items(): self._call('setPalette', {'outfit': name, 'piece': piece, **colors})
            self._refresh_palette_buttons()
            if all(name in self.available_outfits for name in selection_parts(self.requested_outfit).values()):
                self._call("setOutfit", {"outfit": self.requested_outfit, "transition": False})
            clips = event.get("clips", [])
            self.refresh_clips()
            renderer = str(event.get("renderer", ""))
            software = any(word in renderer.casefold() for word in ("swiftshader", "llvmpipe", "warp", "basic render", "software"))
            self.status.setText(f"Local stage · {len(clips)} animations · {'CPU' if software else 'GPU'} rendering")
            self.set_character_state(self.last_state)
            self.set_speaking(self.speaking)
            self._call("setPhysics", self.physics.value() / 100)
            self._call("setActive", self._stage_visible())
            if self.desktop_active:
                self.desktop_overlay.scene_ready(event.get("overlayFraming"))
            if self.pending_command:
                self.apply_command(self.pending_command)
                self.pending_command = None
            self.ready.emit()
        elif event.get('type') == 'palette':
            self.current_palettes = event.get('palettes', {})
            self._refresh_palette_buttons()
        elif event.get("type") == "outfit":
            try: self.outfit = selection_token(event.get('outfit'))
            except (ValueError, TypeError): return
            self._show_selected_items(self.outfit)
            self.status.setText(f"Outfit · {self.outfit.title()}")
        elif event.get("type") == "outfit_request":
            self.switch_outfit(event["outfit"])
        elif event.get('type') == 'avatar_load_failed':
            from .avatar_revision import rollback_failed
            if rollback_failed(self.server.selected_revision):
                self.status.setText('Avatar revision could not load; restoring original.')
                self.reload_character()
            else:
                self.status.setText('Could not load local character.')
        elif event.get("type") in {"error", "action"}:
            self.status.setText(str(event.get("message", ""))[:250])
        self.statusChanged.emit(self.status.text())

    def _call(self, method, value):
        if self.loaded and self.view and not self.closed:
            self.page.runJavaScript(f"window.pandoraAvatar.{method}({json.dumps(value, allow_nan=False)});")

    def refresh_clips(self):
        selected=self.clips.currentData()
        self.clips.blockSignals(True);self.clips.clear()
        for name in available_clips(): self.clips.addItem(name.replace('_',' ').title(),name)
        index=self.clips.findData(selected)
        if index<0:index=self.clips.findData('idle')
        if index>=0:self.clips.setCurrentIndex(index)
        self.clips.blockSignals(False)

    def clip_duration(self):
        from .avatar_behaviors import asset_catalog
        return asset_catalog()['clips'].get(self.clips.currentData(),4)/self.speed.value()

    def apply_command(self, command: dict):
        if isinstance(command, dict) and isinstance(command.get('clip'), str) and command['clip'] in RETIRED_BUILTIN_CLIPS:
            command = {**command, 'clip': 'idle'}
        clean = validate_command(command)
        if clean:
            if 'palette' in clean:
                self.apply_palette(clean['palette'], source='avatar'); return
            if 'wardrobe' in clean:
                self.switch_outfit(clean['wardrobe'], source='avatar'); return
            if "outfit" in clean:
                self.switch_outfit(clean["outfit"], source='avatar')
                return
            if self.loaded:
                if self.desktop_active:
                    if clean.get("clip") == "idle":
                        self.desktop_overlay.stop_motion()
                    elif "clip" in clean and self.desktop_overlay.travel(clean):
                        return
                self._call("command", clean)
            else:
                self.pending_command = clean

    def switch_outfit(self, outfit=None, source='user'):
        """A deterministic controller entry point; no model inference is needed."""
        if outfit is None:
            choices = [name for name in GUI_OUTFIT_IDS if not self.loaded or name in self.available_outfits]
            if not choices:
                return False
            current = choices.index(self.requested_outfit) if self.requested_outfit in choices else -1
            outfit = choices[(current + 1) % len(choices)]
        try: outfit = selection_token(outfit)
        except (ValueError, TypeError): return False
        if self.closed:
            return False
        if self.loaded and 'designed' in selection_parts(outfit).values():
            from .wardrobe_design import root
            try:
                revision = self._compatible_designed_manifest().get('sha256')
                if revision != self.designed_revision:
                    self.available_outfits.discard('designed')
            except (OSError, ValueError): self.available_outfits.discard('designed')
        if self.loaded and any(name not in self.available_outfits for name in selection_parts(outfit).values()):
            if 'designed' in selection_parts(outfit).values():
                from .wardrobe_design import root
                try:
                    manifest = self._compatible_designed_manifest()
                    if all(name != 'designed' or piece in manifest['pieces'] for piece, name in selection_parts(outfit).items()):
                        self.requested_outfit = outfit
                        record_selection(outfit, self.wardrobe_path, source=source)
                        self.reload_character()
                        return True
                except (OSError, ValueError, KeyError): pass
            self.status.setText("This character export does not contain that outfit yet.")
            return False
        self.requested_outfit = outfit
        if hasattr(self, 'wardrobe_path'):
            record_selection(outfit, self.wardrobe_path, source=source)
            self.wardrobeChanged.emit()
        if not self.loaded:
            return True
        if outfit == self.outfit and not (self.desktop_overlay and self.desktop_overlay.in_motion):
            return True
        if self.desktop_active:
            return self.desktop_overlay.switch_outfit(outfit)
        self._call("setOutfit", {"outfit": outfit, "transition": True})
        return True

    def _compatible_designed_manifest(self):
        from .wardrobe_design import root
        manifest = read_manifest(root())
        if manifest.get('avatar_family', 'legacy-v1') != self.avatar_family:
            raise ValueError('Designed clothing belongs to a different avatar body. Refit and install it for the current body.')
        return manifest

    def _refresh_available_outfits(self):
        """Only installed, compatible pieces are offered in the wardrobe."""
        try: designed = self._compatible_designed_manifest().get('pieces', [])
        except (OSError, ValueError): designed = []
        for piece, selector in (('top', self.outfits), ('bottom', self.bottom_outfits)):
            selected = selector.currentData()
            selector.clear()
            for name in GUI_OUTFIT_IDS:
                if name in self.available_outfits and (name != 'designed' or piece in designed):
                    selector.addItem(name.title(), name)
            selector.setCurrentIndex(max(0, selector.findData(selected)))
            selector.setEnabled(selector.count() > 1)

    def _show_selected_items(self, value):
        pieces = selection_parts(value)
        for piece, selector in (('top', self.outfits), ('bottom', self.bottom_outfits)):
            selector.setCurrentIndex(selector.findData(pieces[piece]))
        self._refresh_palette_buttons()
        self._refresh_outfit_tooltips()

    def _refresh_outfit_tooltips(self):
        from .wardrobe_design import root
        try: manifest = read_manifest(root())
        except (OSError, ValueError): manifest = None
        detail = outfit_tooltip(manifest)
        for selector in (self.outfits, self.bottom_outfits):
            index = selector.findData('designed')
            if index >= 0:
                selector.setItemData(index, detail, Qt.ItemDataRole.ToolTipRole)
            selector.setToolTip(detail if selector.currentData() == 'designed'
                                else 'Choose clothing; Harley changes offscreen.')

    def _refresh_palette_buttons(self):
        for (piece, slot), button in self.palette_buttons.items():
            selector = self.outfits if piece == 'top' else self.bottom_outfits
            name = selector.currentData()
            defaults = self.palette_defaults.get(name, {}).get(piece, {})
            color = self.current_palettes.get(name, {}).get(piece, {}).get(slot, defaults.get(slot, '#888888'))
            button.setEnabled(self.loaded and slot in defaults)
            button.setToolTip(f'{slot.title()} · {color} · choose any RGB color')
            button.setStyleSheet(f'color: {color}; font-size: 24px;')

    def _choose_color(self, piece, slot):
        name = (self.outfits if piece == 'top' else self.bottom_outfits).currentData()
        swatches = ('#e53935','#ff7f32','#ffd54f','#7cb342','#2e7d32','#26a69a','#26c6da','#1565c0',
                    '#283593','#7b1fa2','#d81b60','#f48fb1','#ffffff','#9e9e9e','#212121','#101c42')
        for i, color in enumerate(swatches): QColorDialog.setCustomColor(i, QColor(color))
        current = self.current_palettes.get(name, {}).get(piece, {}).get(slot, self.palette_defaults.get(name, {}).get(piece, {}).get(slot, '#ffffff'))
        chosen = QColorDialog.getColor(QColor(current), self, f'{piece.title()} · {slot.title()}')
        if chosen.isValid(): self.apply_palette({'outfit': name, 'piece': piece, slot: chosen.name()})

    def _reset_palette(self, piece):
        name = (self.outfits if piece == 'top' else self.bottom_outfits).currentData()
        self.apply_palette({'outfit': name, 'piece': piece, 'reset': True})

    def apply_palette(self, value, source='user'):
        try: clean = validate_palette(value)
        except (ValueError, TypeError): return False
        slots = self.palette_defaults.get(clean['outfit'], {}).get(clean['piece'], {})
        if not self.loaded or not slots or any(key not in slots for key in ('primary', 'secondary') if key in clean): return False
        record_palette(clean, self.wardrobe_path, source=source)
        self._call('setPalette', clean)
        self.wardrobeChanged.emit()
        return True

    def _apply_hidden_outfit(self, outfit):
        if not self.loaded or not self.desktop_active or self.closed:
            return
        payload = json.dumps({"outfit": outfit, "transition": False})
        self.page.runJavaScript(f"window.pandoraAvatar.setOutfit({payload});",
            lambda applied: self.desktop_overlay.outfit_applied(outfit, applied is True)
            if self.desktop_active and not self.closed and self.desktop_overlay else None)

    def set_character_state(self, state: dict):
        self.last_state = {key: value for key, value in state.items()
                           if key in {"mood", "valence", "arousal", "energy", "engagement", "frozen"}
                           and isinstance(value, (int, float, str, bool))}
        self._call("setState", self.last_state)

    def set_speaking(self, speaking: bool):
        self.speaking = bool(speaking)
        self._call("setSpeaking", self.speaking)

    def shutdown(self):
        if self.closed:
            return getattr(self, '_retirement', None)
        if self._motion_save_timer.isActive():
            self._motion_save_timer.stop()
            self._save_motion_strength()
        if self._desktop_save_timer.isActive():
            self._desktop_save_timer.stop()
            self._save_desktop_preferences()
        self.closed = True
        self.loaded = False
        self.desktop_active = False
        self._desktop_framing_timer.stop()
        if self.view:
            self.view.stop()
            self.view.hide()
        if self.desktop_overlay:
            # The view is reparented into a top-level transparent overlay while
            # active. Return ownership before retiring that native window, so
            # overlay and view are not destroyed through competing parent paths.
            detached = self.desktop_overlay.take_view()
            if detached:
                detached.setParent(self)
            try: self.destroyed.disconnect(self.desktop_overlay.close)
            except (TypeError, RuntimeError): pass
            self.desktop_overlay.close()
            self.desktop_overlay.deleteLater()
        if self.popout:
            self.popout.close()
        if self.view:
            # The explicit WebEngine profile outlives its page during normal
            # use. Retire it after the page, before QApplication's WebEngine
            # shutdown hook tears down the transparent native compositor.
            profile = getattr(self, 'profile', None)
            page = getattr(self, 'page', None)
            self._retirement = retire_webengine_view(self.view, page, profile)
        if self.server:
            self.server.close()
            self.server = None
        return getattr(self, '_retirement', None)
