"""Click-through desktop placement for the existing local character view.

This module moves only Pandora's own transparent window. It does not inspect
other applications, inject input, install hooks, or execute model commands.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path

from PyQt6.QtCore import QPoint, QRect, Qt, QTimer, QVariantAnimation, pyqtSignal
from PyQt6.QtGui import QColor, QGuiApplication
from PyQt6.QtWidgets import QVBoxLayout, QWidget
from .avatar_commands import OUTFITS
from .wardrobe import selection_token

MAX_DESKTOP_SPEED_MPS = 2.0
PREPARE_HEADING_MS = 400
CRUISE_RAMP_SECONDS = .35


@dataclass(frozen=True)
class TravelProfile:
    """Integrated half-cosine velocity ramps joined by constant cruise.

    Position, velocity and acceleration are continuous at all joins. Duration
    is quantized to Qt's milliseconds before deriving the final cruise speed.
    """
    distance_m: float
    duration_ms: int
    ramp_seconds: float
    cruise_mps: float

    @classmethod
    def create(cls, distance_m: float, nominal_mps: float, requested_ms=None):
        distance_m = max(0., float(distance_m))
        if distance_m == 0:
            return cls(0., 0, 0., 0.)
        nominal_mps = max(.01, min(MAX_DESKTOP_SPEED_MPS, float(nominal_mps)))
        minimum = nominal_mps * .65
        maximum = min(MAX_DESKTOP_SPEED_MPS, nominal_mps * 1.25)
        speed = nominal_mps
        if requested_ms is not None:
            requested = max(.001, float(requested_ms) / 1000)
            speed = distance_m / (requested - min(CRUISE_RAMP_SECONDS, requested / 2))
        speed = max(minimum, min(maximum, speed))

        def duration_for(value):
            travel = distance_m / value
            return travel + min(CRUISE_RAMP_SECONDS, travel)

        lower_ms = max(1, math.ceil(duration_for(maximum) * 1000))
        upper_ms = max(lower_ms, math.floor(duration_for(minimum) * 1000))
        duration_ms = max(lower_ms, min(upper_ms, round(duration_for(speed) * 1000)))
        duration = duration_ms / 1000
        ramp = min(CRUISE_RAMP_SECONDS, duration / 2)
        return cls(distance_m, duration_ms, ramp, distance_m / (duration-ramp))

    def sample(self, seconds: float):
        """Return distance travelled in metres and its analytical derivative."""
        duration, ramp, speed = self.duration_ms / 1000, self.ramp_seconds, self.cruise_mps
        if seconds <= 0 or duration == 0:
            return 0., 0.
        if seconds >= duration:
            return self.distance_m, 0.
        if seconds < ramp:
            phase = math.pi * seconds / ramp
            return (.5 * speed * (seconds-ramp/math.pi*math.sin(phase)),
                    .5 * speed * (1-math.cos(phase)))
        if seconds <= duration-ramp:
            return speed * (seconds-ramp/2), speed
        remaining = duration-seconds
        phase = math.pi * remaining / ramp
        return (self.distance_m-.5*speed*(remaining-ramp/math.pi*math.sin(phase)),
                .5*speed*(1-math.cos(phase)))


@dataclass
class DesktopPreferences:
    height: int = 360
    right_offset: int = 160
    lift: int = 0
    screen_name: str = ""

    @classmethod
    def from_mapping(cls, value):
        value = value if isinstance(value, dict) else {}

        def integer(key, default, minimum, maximum):
            try:
                number = float(value.get(key, default))
                return max(minimum, min(maximum, round(number))) if math.isfinite(number) else default
            except (TypeError, ValueError, OverflowError):
                return default

        name = value.get("screen_name", "")
        return cls(integer("height", 360, 180, 720),
                   integer("right_offset", 160, 0, 5000),
                   integer("lift", 0, -100, 300),
                   name[:200] if isinstance(name, str) else "")

    @classmethod
    def load(cls, path: Path):
        try:
            return cls.from_mapping(json.loads(path.read_text(encoding="utf-8-sig")))
        except (OSError, ValueError, TypeError):
            return cls()

    def save(self, path: Path):
        from .config import atomic_json
        atomic_json(path, {"version": 1, **asdict(self)})


def desktop_geometry(screen: QRect, work: QRect, preferences: DesktopPreferences,
                     floor_fraction: float = .02) -> QRect:
    """Qt logical-pixel geometry; default feet rest on the work area's bottom.

    Work-area geometry respects taskbar height/DPI. The transparent inset can
    extend into the taskbar while the visible soles remain above it.
    """
    height = min(preferences.height, max(120, work.height() - 8))
    width = min(round(height * .70), work.width())
    inset = round(height * max(0., min(.15, floor_fraction)))
    center = work.right() + 1 - preferences.right_offset
    x = round(center - width / 2)
    x = max(work.left(), min(work.right() + 1 - width, x))
    y = work.bottom() + 1 - preferences.lift - height + inset
    y = max(screen.top(), min(screen.bottom() + 1 - height, y))
    return QRect(x, y, width, height)


class DesktopOverlay(QWidget):
    """Independent top-level window, so minimizing Pandora does not hide it."""

    motion = pyqtSignal(dict)
    arrived = pyqtSignal()
    dismissed = pyqtSignal()
    framingRequested = pyqtSignal()
    outfitRequested = pyqtSignal(str)
    outfitFinished = pyqtSignal(str)

    def __init__(self, preferences: DesktopPreferences):
        flags = (Qt.WindowType.Tool | Qt.WindowType.FramelessWindowHint
                 | Qt.WindowType.WindowStaysOnTopHint | Qt.WindowType.WindowDoesNotAcceptFocus
                 | Qt.WindowType.WindowTransparentForInput | Qt.WindowType.NoDropShadowWindowHint)
        super().__init__(None, flags)
        self.setWindowTitle("Harley · Desktop overlay")
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setAutoFillBackground(False)
        self.preferences = preferences
        self.view = None
        self.framing = {}
        self.floor_fraction = .02
        self._awaiting_scene = False
        self._closing = False
        self._duration_ms = 1
        self._profile = TravelProfile.create(0, .48)
        self._motion_id = 0
        self._clip = "walk"
        self._preparing = False
        self._travelling = False
        self._motion_pixels_per_meter = 1.
        self._distance_m = 0.
        self._facing = 0
        self._start_point = QPoint()
        self._target_point = QPoint()
        self._last_send_progress = -1.
        self._bound_screen = None
        self._wardrobe = None
        self._wardrobe_generation = 0
        self.animation = QVariantAnimation(self)
        self.animation.setStartValue(0.)
        self.animation.setEndValue(1.)
        self.animation.valueChanged.connect(self._animation_frame)
        self.animation.finished.connect(self._arrived)
        self.prepare_timer = QTimer(self)
        self.prepare_timer.setSingleShot(True)
        self.prepare_timer.timeout.connect(self._begin_motion)
        self.layout_ = QVBoxLayout(self)
        self.layout_.setContentsMargins(0, 0, 0, 0)
        self.layout_.setSpacing(0)

    @property
    def in_motion(self):
        return self._wardrobe is not None or self._awaiting_scene or self._preparing or self.animation.state() == QVariantAnimation.State.Running

    def switch_outfit(self, outfit):
        """Move the native window completely beyond every monitor before swapping."""
        try: outfit = selection_token(outfit)
        except (ValueError, TypeError): return False
        if self._closing or not self.isVisible():
            return False
        if self._wardrobe:
            # Coalesce requests during departure, but don't race an acknowledged swap.
            if self._wardrobe["phase"] == "leaving":
                self._wardrobe["outfit"] = outfit
            else:
                self._wardrobe["queued"] = outfit
            return True
        self.stop_motion()
        origin = self.pos()
        right = max((screen.geometry().right() for screen in QGuiApplication.screens()),
                    default=self._screen().geometry().right()) + 1
        self._wardrobe = {"outfit": outfit, "origin": origin, "phase": "leaving"}
        self._animate_to(QPoint(right, self.y()), clip="walk")
        return True

    def outfit_applied(self, outfit, success=True):
        """Called only after the renderer acknowledges its hidden visibility update."""
        if not self._wardrobe or self._wardrobe["phase"] != "hidden" or self._wardrobe["outfit"] != outfit:
            return
        self._wardrobe["phase"] = "returning"
        self._wardrobe["applied"] = bool(success)
        # Heading preparation gives the newly visible materials several warm frames.
        self._animate_to(self._wardrobe["origin"], clip="walk")

    def _screen(self):
        screens = QGuiApplication.screens()
        if not screens:
            raise RuntimeError("No screen is available for the desktop character.")
        return next((screen for screen in screens if screen.name() == self.preferences.screen_name),
                    QGuiApplication.primaryScreen() or screens[0])

    def _target_geometry(self):
        screen = self._screen()
        return desktop_geometry(screen.geometry(), screen.availableGeometry(),
                                self.preferences, self.floor_fraction)

    def attach_view(self, view):
        self.view = view
        self.layout_.addWidget(view)
        view.setMinimumSize(0, 0)
        view.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        view.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        view.setAutoFillBackground(False)
        view.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        view.page().setBackgroundColor(QColor(0, 0, 0, 0))
        view.show()

    def take_view(self):
        view, self.view = self.view, None
        if view:
            self.layout_.removeWidget(view)
        return view

    def present(self):
        self.stop_motion()
        self._closing = False
        self._awaiting_scene = True
        screen = self._screen()
        if self._bound_screen is not screen:
            if self._bound_screen is not None:
                try:
                    self._bound_screen.availableGeometryChanged.disconnect(self._screen_changed)
                except (TypeError, RuntimeError):
                    pass
            screen.availableGeometryChanged.connect(self._screen_changed)
            self._bound_screen = screen
        target = self._target_geometry()
        target.moveLeft(screen.geometry().right() + 1)
        self.setGeometry(target)
        self.show()
        if self.view:
            self.view.page().setVisible(True)

    def scene_ready(self, framing=None):
        self.update_framing(framing)
        if self.isVisible() and self._awaiting_scene:
            # The JS ready event is sent after the first actual shader render.
            QTimer.singleShot(80, lambda: self.enter_from_right() if self._awaiting_scene else None)

    def update_framing(self, framing):
        if not isinstance(framing, dict):
            return
        self.framing = framing
        try:
            fraction = float(framing.get("floorPaddingFraction", .02))
            if math.isfinite(fraction):
                self.floor_fraction = max(0., min(.15, fraction))
        except (TypeError, ValueError):
            pass

    def _pixels_per_meter(self):
        try:
            result = float(self.framing.get("pixelsPerMeter", self.height() * .90 / 1.8))
            if math.isfinite(result) and result > 1:
                return result
        except (ValueError, TypeError):
            pass
        return max(1., self.height() * .90 / 1.8)

    def _nominal_speed(self, clip):
        def positive(value, fallback):
            try:
                value = float(value)
                return value if math.isfinite(value) and value > 0 else fallback
            except (ValueError, TypeError):
                return fallback

        scale = positive(self.framing.get("locomotionScale", self.framing.get("scale", 1.)), 1.)
        walk = positive(self.framing.get("walkSpeedMps"), .48 * scale)
        locomotion = self.framing.get("locomotion", {})
        if not isinstance(locomotion, dict):
            locomotion = {}

        def entry(name, fallback):
            value = locomotion.get(name)
            if isinstance(value, dict):
                value = value.get("speedMps")
            return positive(value, fallback)

        walk = entry("walk", walk)
        return entry(clip, walk if clip == "walk" else walk * .34 / .48)

    def _motion_payload(self, *, walking=False, preparing=False, speed=0., facing=None, **extra):
        return {"motionId": self._motion_id, "clip": self._clip,
                "walking": walking, "preparing": preparing,
                "facing": self._facing if facing is None else facing, "speed": speed,
                "distanceMeters": self._distance_m, "totalDistanceMeters": self._profile.distance_m,
                **extra}

    def enter_from_right(self):
        if self._closing or not self.isVisible():
            return
        self.stop_motion()
        self._awaiting_scene = False
        target = self._target_geometry()
        self.resize(target.size())
        self.move(self._screen().geometry().right() + 1, target.y())
        self._animate_to(target.topLeft(), None, snap_facing=True)

    def _animate_to(self, target: QPoint, duration=None, *, clip="walk", snap_facing=False):
        if self._preparing or self.animation.state() == QVariantAnimation.State.Running:
            self.stop_motion()
        self.animation.stop()
        self.prepare_timer.stop()
        self._travelling = False
        self._awaiting_scene = False
        self._motion_id += 1
        self._clip = clip if clip in {"walk", "playful_strut"} else "walk"
        self._start_point = self.pos()
        # Only the horizontal position changes during a walk; preference/screen
        # changes reposition the floor separately after cancelling this motion.
        self._target_point = QPoint(target.x(), self.y())
        dx = target.x() - self._start_point.x()
        self._facing = -1 if dx < 0 else 1 if dx > 0 else 0
        self._motion_pixels_per_meter = self._pixels_per_meter()
        self._distance_m = 0.
        self._profile = TravelProfile.create(abs(dx) / self._motion_pixels_per_meter,
                                             self._nominal_speed(self._clip), duration)
        self._duration_ms = self._profile.duration_ms
        self._last_send_progress = -1.
        if not dx:
            self._preparing = False
            self._arrived()
            return
        self.animation.setDuration(self._duration_ms)
        self._preparing = True
        self.motion.emit(self._motion_payload(preparing=True, snapFacing=bool(snap_facing)))
        self.prepare_timer.start(PREPARE_HEADING_MS)

    def _begin_motion(self):
        if not self._preparing or self._closing:
            return
        self.prepare_timer.stop()
        self._preparing = False
        self._travelling = True
        self.motion.emit(self._motion_payload(walking=True))
        self.animation.start()

    def _animation_frame(self, value):
        if not self._travelling:
            return
        progress = float(value)
        distance, speed = self._profile.sample(progress * self._duration_ms / 1000)
        self.move(round(self._start_point.x() + self._facing * distance * self._motion_pixels_per_meter),
                  self._start_point.y())
        # Phase follows actual native displacement, so dropped WebEngine frames
        # cannot accumulate gait drift. Speed remains the smooth derivative.
        self._distance_m = min(self._profile.distance_m,
                               abs(self.x()-self._start_point.x()) / self._motion_pixels_per_meter)
        if progress - self._last_send_progress >= 25 / self._duration_ms or progress >= 1:
            self.motion.emit(self._motion_payload(walking=True, speed=speed))
            self._last_send_progress = progress

    def _arrived(self):
        self._preparing = False
        self._travelling = False
        self.move(self._target_point)
        self._distance_m = self._profile.distance_m
        self.motion.emit(self._motion_payload(facing=0, arrived=True))
        if self._wardrobe:
            if self._wardrobe["phase"] == "leaving":
                self._wardrobe["phase"] = "hidden"
                self.outfitRequested.emit(self._wardrobe["outfit"])
                return
            if self._wardrobe["phase"] == "returning":
                finished, self._wardrobe = self._wardrobe, None
                if finished.get("applied"):
                    self.outfitFinished.emit(finished["outfit"])
                if finished.get("queued") and finished["queued"] != finished["outfit"]:
                    generation = self._wardrobe_generation
                    QTimer.singleShot(800, lambda name=finished["queued"], token=generation:
                        self.switch_outfit(name) if token == self._wardrobe_generation else None)
        self.arrived.emit()

    def stop_motion(self):
        self._wardrobe_generation += 1
        if self._wardrobe:
            self.move(self._wardrobe["origin"])
        self._wardrobe = None
        self._awaiting_scene = False
        self._preparing = False
        self._travelling = False
        self.prepare_timer.stop()
        self.animation.stop()
        self.motion.emit(self._motion_payload(facing=0, cancelled=True))

    def travel(self, command):
        if command.get("clip") not in {"walk", "playful_strut"} or "x" not in command:
            return False
        self._awaiting_scene = False
        target = self._target_geometry()
        screen = self._screen().availableGeometry()
        x = target.x() + round(float(command["x"]) * self._pixels_per_meter())
        x = max(screen.left(), min(screen.right() + 1 - self.width(), x))
        self._animate_to(QPoint(x, target.y()), round(float(command.get("duration", 3.5)) * 1000),
                         clip=command["clip"])
        return True

    def apply_preferences(self, preferences):
        self.preferences = preferences
        if self.isVisible():
            self.stop_motion()
            geometry = self._target_geometry()
            self.setGeometry(geometry)
            try:
                model_height = float(self.framing.get("modelHeightM", 1.8))
                if math.isfinite(model_height) and model_height > .1:
                    self.framing["pixelsPerMeter"] = geometry.height() * .90 / model_height
            except (TypeError, ValueError):
                pass
            self.framingRequested.emit()

    def _screen_changed(self, *_args):
        self.apply_preferences(self.preferences)

    def closeEvent(self, event):
        self._closing = True
        self.stop_motion()
        self.dismissed.emit()
        super().closeEvent(event)
