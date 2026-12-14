"""Small Qt tray surface for public status and explicit operator controls.

No models, command interpreters, startup registration or network calls live here.
The host supplies cached status and control callbacks; model text is never code.
"""
from collections import deque
from datetime import datetime
from html import escape
import threading
import time

from PyQt6.QtCore import QObject, QPoint, QPointF, QRect, QRectF, QSize, Qt, QTimer, QUrl, pyqtSignal
from PyQt6.QtGui import QAction, QColor, QDesktopServices, QFont, QIcon, QKeySequence, QPainter, QPen, QPixmap, QPolygonF, QShortcut
from PyQt6.QtWidgets import (QApplication, QFrame, QHBoxLayout, QLabel, QMenu, QPushButton,
                            QScrollArea, QSystemTrayIcon, QToolButton, QVBoxLayout, QWidget)


CONTROL_TIPS = {
    "pause": "Pause agent activity and keep saved progress. Owner policy stays unchanged.",
    "sleep": "Stop inference and microphone activity. Keep already loaded models in memory.",
    "wake": "Wake the controls. Resume configured local activity only when owner policy permits; no new tools are granted.",
    "stop": "Deactivate the agent, stop its owned services and close Pandora Station. Saved work is retained.",
}
CONTROL_LABELS = {"pause": "Pause", "sleep": "Sleep", "wake": "Wake", "stop": "Stop"}
MODES = {"awake": "Awake", "sleep": "Sleeping", "sleeping": "Sleeping", "paused": "Paused",
         "stopped": "Stopped", "disabled": "Disabled", "unknown": "Unknown"}


def merge_pc_observation(local, headless, *, now=None):
    """Combine owned PC workers without treating an old heartbeat as live data."""
    result = dict(local)
    if not isinstance(headless, dict) or headless.get("running") is not True:
        return result, ""
    stamp = headless.get("heartbeat_epoch")
    now = time.time() if now is None else now
    age = now - stamp if type(stamp) in (int, float) else float("inf")
    if not 0 <= age <= 10:
        if result.get("resident") is not True:
            result["resident"] = None
        result["pending"] = True
        if not result.get("inference"):
            result["state"] = "Runner status stale"
        return result, "Planning runner heartbeat is stale; its current residency is unknown."
    for field in ("resident", "inference", "pending"):
        result[field] = result.get(field) is True or headless.get(field) is True
    state = str(headless.get("state") or "Running")[:100]
    if not local.get("inference"):
        result["state"] = state
    return result, "Planning runner: " + state + ". Observed " + str(int(age)) + "s ago."


def diamond_icon():
    """A tall, solid playing-card diamond; sharp and readable at tray sizes."""
    icon = QIcon()
    for size in (16, 24, 32, 48, 64):
        pixmap = QPixmap(size, size)
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(QColor("#951B2B"), max(0.8, size / 32)))
        painter.setBrush(QColor("#EF3340"))
        painter.drawPolygon(QPolygonF([QPointF(size * .5, size * .055), QPointF(size * .79, size * .5),
                                       QPointF(size * .5, size * .945), QPointF(size * .21, size * .5)]))
        painter.end()
        icon.addPixmap(pixmap)
    return icon


def panel_position(available, size, anchor=None, margin=12):
    """Clamp to the chosen monitor, including negative desktop coordinates."""
    left, top = available.left() + margin, available.top() + margin
    right = max(left, available.right() - size.width() - margin + 1)
    bottom = max(top, available.bottom() - size.height() - margin + 1)
    x, y = right, bottom
    if anchor is not None and anchor.isValid():
        x, y = anchor.right() - size.width() + margin, anchor.top() - size.height() - margin
    return QPoint(max(left, min(right, x)), max(top, min(bottom, y)))


def public_snapshot(value):
    """Allow only display data; ignore prompts, reasoning, commands and credentials."""
    value = value if isinstance(value, dict) else {}
    def text(item, limit=180):
        return str(item or "").replace("\x00", "")[:limit]
    mode = value.get("mode", "unknown")
    mode = mode if mode in MODES else "unknown"
    nodes = []
    for raw in (value.get("nodes") or [])[:2]:
        if not isinstance(raw, dict):
            continue
        nodes.append({"label": text(raw.get("label") or raw.get("id"), 30),
                      "state": text(raw.get("state", "Unknown"), 80), "model": text(raw.get("model"), 100),
                      "resident": raw.get("resident") if type(raw.get("resident")) is bool else None,
                      "reachable": raw.get("reachable") if type(raw.get("reachable")) is bool else None,
                      "inference": raw.get("inference") is True})
    logs = []
    for raw in (value.get("logs") or [])[-20:]:
        if isinstance(raw, dict):
            stamp = raw.get("time")
            if type(stamp) in (int, float):
                try:
                    stamp = datetime.fromtimestamp(stamp).strftime("%H:%M")
                except (ValueError, OverflowError, OSError):
                    stamp = ""
            logs.append({"time": text(stamp, 24), "text": text(raw.get("text"), 240)})
    pending = value.get("pending")
    return {"mode": mode, "phase": text(value.get("phase") or MODES[mode]),
            "review_required": value.get("review_required") is True,
            "pending": pending if type(pending) is int and pending >= 0 else None,
            "nodes": nodes, "logs": logs, "busy": value.get("busy") is True,
            "avatar_visible": value.get("avatar_visible") is True,
            "detail": text(value.get("detail"), 400)}


class NodeDiagram(QWidget):
    """State diagram only: no fabricated utilization or performance animation."""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.nodes = []
        self.setMinimumHeight(126)
        self.setAccessibleName("Observed local worker state")

    def update_nodes(self, nodes):
        self.nodes = nodes
        lines = []
        for node in nodes:
            loaded = {True: "Worker resident", False: "Worker not resident", None: "Residency unknown"}[node["resident"]]
            lines.append(" · ".join(part for part in (node["label"], node["state"], loaded, node["model"]) if part))
        self.setToolTip("<qt>" + escape("\n".join(lines) or "No node observations yet.").replace("\n", "<br>") + "</qt>")
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        width = self.width()
        nodes = self.nodes or [{"label": "Local agent", "state": "Not observed",
                                "resident": None, "reachable": None, "inference": False}]
        centers = ((QPointF(width * .5, 39),) if len(nodes) == 1 else
                   (QPointF(width * .27, 39), QPointF(width * .73, 39)))
        connected = len(self.nodes) == 2 and all(row["reachable"] is True for row in self.nodes)
        painter.setPen(QPen(QColor("#446D78" if connected else "#384351"), 1.5,
                            Qt.PenStyle.SolidLine if connected else Qt.PenStyle.DashLine))
        if len(centers) == 2:
            painter.drawLine(centers[0] + QPointF(29, 0), centers[1] - QPointF(29, 0))
        for index, center in enumerate(centers):
            node = nodes[index]
            color = QColor("#F37E87" if node["reachable"] is False else "#67D5DF" if node["inference"] else
                           "#91AFCA" if node["resident"] else "#65758B")
            painter.setBrush(QColor(24, 34, 46, 210))
            painter.setPen(QPen(color, 2.5 if node["inference"] else 1.3))
            painter.drawEllipse(center, 27, 27)
            painter.setPen(QPen(QColor("#CFDCE7"), 1.6))
            if index == 0:
                painter.drawRoundedRect(QRectF(center.x() - 12, center.y() - 9, 24, 16), 2, 2)
                painter.drawLine(center + QPointF(0, 7), center + QPointF(0, 12))
                painter.drawLine(center + QPointF(-7, 12), center + QPointF(7, 12))
            else:
                painter.setBrush(QColor("#EF3340"))
                painter.setPen(Qt.PenStyle.NoPen)
                painter.drawPolygon(QPolygonF([center + QPointF(0, -15), center + QPointF(9, 0),
                                               center + QPointF(0, 15), center + QPointF(-9, 0)]))
            painter.setPen(QColor("#E0E8F0"))
            painter.drawText(QRectF(center.x() - 80, 76, 160, 20), Qt.AlignmentFlag.AlignCenter, node["label"])
            painter.setPen(QColor("#98A9BD"))
            caption = "Generating" if node["inference"] else node["state"]
            painter.drawText(QRectF(center.x() - 84, 98, 168, 20), Qt.AlignmentFlag.AlignCenter,
                             painter.fontMetrics().elidedText(caption, Qt.TextElideMode.ElideRight, 160))
        painter.end()


class HarleyStatusPanel(QWidget):
    def __init__(self, menu, actions, parent=None):
        super().__init__(parent, Qt.WindowType.Tool | Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint)
        self.setObjectName("HarleyTrayPanel")
        self.setWindowTitle("Agent status · Pandora Station")
        font = QFont(QApplication.font()); font.setPointSize(10)
        self.setFont(font)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_QuitOnClose, False)
        self.resize(420, 470)
        self.setStyleSheet("""
            QWidget#HarleyTrayPanel, QWidget#HarleyTrayContent { background: transparent; color: #DDE7F1; }
            QLabel { color: #DDE7F1; background: transparent; font-size: 12px; }
            QLabel#HarleyTrayTitle { font-size: 20px; font-weight: 650; }
            QLabel#HarleyTrayMuted { color: #99ACBF; font-size: 11px; }
            QLabel#HarleyTrayMode { color: #7EDAE1; padding: 4px 9px; background: #243641; border-radius: 9px; }
            QPushButton,QToolButton { color: #DDE7F1; background: #25313E; border: 1px solid #3D5262;
                border-radius: 7px; padding: 8px 12px; font-size: 12px; }
            QPushButton:hover,QToolButton:hover { background: #324957; border-color: #65BCCA; }
            QPushButton:disabled { color: #6F7D8B; border-color: #2C3742; }
            QScrollArea { background: transparent; border: none; }
            QScrollBar:vertical { width: 10px; background: #1B2632; margin: 0; }
            QScrollBar::handle:vertical { background: #516A7D; min-height: 25px; border-radius: 4px; }
            QScrollBar::add-line:vertical,QScrollBar::sub-line:vertical { height: 0; }
        """)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(19, 17, 19, 17)
        header = QHBoxLayout()
        emblem = QLabel()
        emblem.setPixmap(diamond_icon().pixmap(22, 26))
        header.addWidget(emblem)
        title = self.title = QLabel("Agent")
        title.setTextFormat(Qt.TextFormat.PlainText)
        title.setObjectName("HarleyTrayTitle")
        header.addWidget(title)
        header.addStretch()
        self.mode = QLabel("Unknown")
        self.mode.setObjectName("HarleyTrayMode")
        header.addWidget(self.mode)
        options = QToolButton()
        options.setText("•••")
        options.setAccessibleName("Agent controls menu")
        options.setToolTip("Open Pandora Station and agent activity controls")
        options.setMenu(menu)
        options.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        header.addWidget(options)
        close = QToolButton()
        close.setText("×")
        close.setAccessibleName("Hide status panel")
        close.setToolTip("Hide this panel without changing agent activity.")
        close.clicked.connect(self.hide)
        header.addWidget(close)
        outer.addLayout(header)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        content = QWidget()
        content.setObjectName("HarleyTrayContent")
        layout = QVBoxLayout(content)
        layout.setContentsMargins(0, 8, 0, 0)
        layout.setSpacing(11)
        self.phase = QLabel("Status unavailable")
        self.phase.setTextFormat(Qt.TextFormat.PlainText)
        self.phase.setWordWrap(True)
        layout.addWidget(self.phase)
        self.diagram = NodeDiagram()
        layout.addWidget(self.diagram)
        self.review = QLabel()
        self.review.setObjectName("HarleyTrayMuted")
        self.review.setToolTip("The owner's saved policy determines whether review is required. Pause, Sleep and Stop remain separate.")
        layout.addWidget(self.review)
        self.pending = QLabel()
        self.pending.setObjectName("HarleyTrayMuted")
        layout.addWidget(self.pending)
        controls = QHBoxLayout()
        self.buttons = {}
        for name in ("pause", "sleep", "wake"):
            button = QPushButton(CONTROL_LABELS[name])
            button.setToolTip(CONTROL_TIPS[name])
            button.setAccessibleName(CONTROL_LABELS[name])
            button.clicked.connect(actions[name].trigger)
            controls.addWidget(button)
            self.buttons[name] = button
        layout.addLayout(controls)
        separator = QFrame()
        separator.setFrameShape(QFrame.Shape.HLine)
        separator.setStyleSheet("color:#344656;")
        layout.addWidget(separator)
        self.log = QLabel()
        self.log.setTextFormat(Qt.TextFormat.PlainText)
        self.log.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.log.setWordWrap(True)
        self.log.setObjectName("HarleyTrayMuted")
        self.log.setAccessibleName("Recent public status changes")
        self.log.setToolTip("Observed status and control results only.")
        layout.addWidget(self.log)
        layout.addStretch()
        scroll.setWidget(content)
        outer.addWidget(scroll, 1)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setBrush(QColor(16, 23, 33, 228))
        painter.setPen(QPen(QColor(94, 153, 169, 150), 1))
        painter.drawRoundedRect(QRectF(self.rect()).adjusted(.5, .5, -.5, -.5), 17, 17)
        painter.end()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Escape:
            self.hide()
            event.accept()
        else:
            super().keyPressEvent(event)

    def display(self, state, logs):
        self.mode.setText(MODES[state["mode"]])
        self.phase.setText(state["phase"])
        self.phase.setToolTip("<qt>" + escape(state["detail"]) + "</qt>")
        self.diagram.update_nodes(state["nodes"])
        self.review.setText("Owner review pending" if state["review_required"] else "")
        self.review.setVisible(state["review_required"])
        self.pending.setText("Pending controls: " + str(state["pending"]) if state["pending"] is not None else "")
        self.pending.setVisible(state["pending"] is not None)
        self.log.setText("\n".join((row["time"] + "  " + row["text"]).strip() for row in logs[-8:]) or "No status changes yet.")


class HarleyTray:
    """Window-owned tray lifetime; all callbacks run on the GUI thread."""
    def __init__(self, window, snapshot, callbacks, *, start_timer=True, show_tray=True):
        self.window, self.snapshot, self.callbacks = window, snapshot, dict(callbacks)
        self.closed = False
        self.history = deque(maxlen=30)
        self._last_phase = None
        self.icon = diamond_icon()
        window.setWindowIcon(self.icon)
        if QApplication.instance() is not None:
            QApplication.instance().setWindowIcon(self.icon)
        self.tray = QSystemTrayIcon(self.icon, window)
        self.tray.setToolTip("Agent · Pandora Station")
        self.menu = QMenu(window)
        self.menu.setToolTipsVisible(True)
        font = QFont(QApplication.font()); font.setPointSize(10)
        self.menu.setFont(font)
        self.menu.setStyleSheet("QMenu { background:#17212D; color:#DBE6EF; border:1px solid #455C70; padding:5px; }"
                               "QMenu::item { padding:8px 22px; border-radius:5px; }"
                               "QMenu::item:selected { background:#304754; }"
                               "QMenu::item:disabled { color:#78899A; }")
        self.actions = {}
        self._action("open", "Open Pandora Station", "Return to Pandora Station.")
        self._action("status", "Show status", "Open the local status panel. Available from the macOS menu bar or system tray.")
        self._action("avatar", "Show character", "Show or hide the agent character on the desktop.", checkable=True)
        self.menu.addSeparator()
        for name in ("pause", "sleep", "wake"):
            self._action(name, CONTROL_LABELS[name], CONTROL_TIPS[name])
        self.menu.addSeparator()
        self._action("stop", CONTROL_LABELS["stop"], CONTROL_TIPS["stop"])
        self.panel = HarleyStatusPanel(self.menu, self.actions, window)
        # On macOS a tray with a menu may consume the ordinary click event.
        # A real menu action keeps the status panel reachable on every platform.
        self.callbacks['status'] = self.toggle_panel
        self.shortcut = QShortcut(QKeySequence("Ctrl+Shift+H"), window)
        self.shortcut.setContext(Qt.ShortcutContext.ApplicationShortcut)
        self.shortcut.activated.connect(self.toggle_panel)
        self.shortcut_label = self.shortcut.key().toString(QKeySequence.SequenceFormat.NativeText)
        self.actions["open"].setToolTip("Return to Pandora Station. " + self.shortcut_label + " toggles this status panel while Pandora Station is focused.")
        self.tray.setContextMenu(self.menu)
        self.tray.activated.connect(self._activated)
        self.timer = QTimer(window)
        self.timer.setInterval(2000)
        self.timer.timeout.connect(self.refresh)
        app = QApplication.instance()
        if app is not None:
            app.aboutToQuit.connect(self.shutdown)
        window.destroyed.connect(self.shutdown)
        self.refresh()
        if start_timer:
            self.timer.start()
        if show_tray and QSystemTrayIcon.isSystemTrayAvailable():
            self.tray.show()

    def _action(self, name, label, tooltip, checkable=False):
        action = QAction(label, self.menu)
        action.setToolTip(tooltip)
        action.setCheckable(checkable)
        action.triggered.connect(lambda checked=False, key=name: self._invoke(key, checked))
        self.actions[name] = action
        self.menu.addAction(action)

    def _invoke(self, name, checked=False):
        if self.closed:
            return
        callback = self.callbacks.get(name)
        if callback is None:
            return
        try:
            callback(checked) if name == "avatar" else callback()
        except Exception:
            self.history.append({"time": datetime.now().strftime("%H:%M"), "text": CONTROL_LABELS.get(name, name.title()) + " unavailable"})
        self.refresh()

    def _activated(self, reason):
        if reason == QSystemTrayIcon.ActivationReason.Trigger:
            self.toggle_panel()
        elif reason == QSystemTrayIcon.ActivationReason.DoubleClick:
            self._invoke("open")

    def toggle_panel(self):
        if self.closed:
            return
        if self.panel.isVisible():
            self.panel.hide()
            return
        self.refresh()
        anchor = self.tray.geometry()
        app = QApplication.instance()
        screen = app.screenAt(anchor.center()) if anchor.isValid() else self.window.screen()
        screen = screen or app.primaryScreen()
        if screen is not None:
            available = screen.availableGeometry()
            self.panel.resize(min(420, max(280, available.width() - 24)), min(470, max(220, available.height() - 24)))
            self.panel.move(panel_position(available, self.panel.size(), anchor))
        self.panel.show()
        self.panel.raise_()
        self.panel.activateWindow()

    def refresh(self):
        if self.closed:
            return
        try:
            state = public_snapshot(self.snapshot())
        except Exception:
            state = public_snapshot({"phase": "Status unavailable"})
        phase = (state["mode"], state["phase"])
        if phase != self._last_phase:
            self.history.append({"time": datetime.now().strftime("%H:%M"), "text": state["phase"]})
            self._last_phase = phase
        field = getattr(self.window, 'persona_name', None)
        name = field.text().strip() if field is not None else 'Agent'
        name = name or 'Agent'
        self.panel.title.setText(name)
        self.panel.setWindowTitle(name + ' status · Pandora Station')
        self.tray.setToolTip(name + " · Pandora Station\n" + state["phase"][:65] + "\n" + self.shortcut_label + ": status")
        for name, action in self.actions.items():
            action.setEnabled(name in self.callbacks and (not state["busy"] or name in {"open", "status", "review", "avatar", "stop"}))
        self.actions["avatar"].setChecked(state["avatar_visible"])
        for name, button in self.panel.buttons.items():
            button.setEnabled(self.actions[name].isEnabled())
        self.panel.display(state, state["logs"] or list(self.history))

    def shutdown(self, *args):
        if self.closed:
            return
        self.closed = True
        self.shortcut.setEnabled(False)
        self.timer.stop()
        self.tray.hide()
        self.panel.hide()
        self.menu.close()


class ControllerTrayBridge(QObject):
    """Keep Qt transitions on the GUI thread and remote controls off it.

    Only fixed operator actions reach the service. The snapshot reads cached
    receipts and local process handles; it does not contact or start a model.
    """
    finished = pyqtSignal(object)
    changed = pyqtSignal()

    def __init__(self, controller, store, service, *, local_action=None, local_status=None):
        super().__init__(controller.window)
        from .group_control import apply_local_action, local_status as observe_local
        self.controller, self.store, self.service = controller, store, service
        self.local_action = local_action or apply_local_action
        self.local_status = local_status or observe_local
        self.inflight = {}
        self.closed = False
        self.finished.connect(self._finished)
        app = QApplication.instance()
        if app is not None:
            app.aboutToQuit.connect(self.shutdown)
        controller.window.destroyed.connect(self.shutdown)

    def restore_mode(self):
        state = self.store.status()
        self._refresh_review_policy(state, resume=False)
        action = {"sleep": "sleep", "paused": "pause", "stopped": "stop"}.get(state["mode"])
        if action:
            local = self.local_action(self.controller, action)
        else:
            local = self.local_status(self.controller)
        revision = state.get("revision", 0)
        if not state.get("valid") or revision <= 0:
            return
        self.store.record_result(revision, "pc", local)
        action = state.get("action")
        retryable_modes = {"pause": "paused", "sleep": "sleep", "wake": "awake"}
        acknowledged = any(node.get("id") == "mini" and node.get("result_revision") == revision
                           for node in state.get("nodes", []))
        if retryable_modes.get(action) == state["mode"] and not acknowledged:
            # Resume this already-authorized idempotent control, not a new
            # request/revision. Its Qt completion is queued until the event loop
            # starts. A recorded failure remains visible for explicit retry.
            self._apply_request({"revision": revision, "action": action, "mode": state["mode"]}, None)
        # A persisted Stop fences admission but never auto-closes a newly
        # opened UI. The owner can explicitly select Stop group to finish it.

    def _refresh_review_policy(self, state, *, resume=True):
        required = state.get("review_required") is not False
        previous = getattr(self.controller, "_group_review_required", True)
        self.controller._group_review_required = required
        idle = getattr(self.controller, "idle", None)
        if required and idle is not None:
            idle.timer.stop()
            if previous is False and idle.working():
                idle.interrupt("Owner policy now requires review; progress retained.")
            idle.status_text = "Owner review pending · saved progress"
        elif resume and previous is not False and state.get("mode") == "awake":
            from .group_control import resume_configured_idle
            resume_configured_idle(self.controller)
        elif not required and previous is not False and idle is not None and state.get("mode") != "awake":
            idle.status_text = "Group paused · saved progress"

    def request(self, action):
        if self.closed or (action == "stop" and "stop" in self.inflight.values()):
            return
        request = self.store.request(action)
        self._refresh_review_policy(self.store.status(), resume=False)
        try:
            local = self.local_action(self.controller, action)
        except Exception as exc:
            # Persistence already fences the other participant; surface a local
            # failure without exposing traceback text or pretending success.
            local = {"ok": False, "state": "Local control failed", "pending": False,
                     "error_type": type(exc).__name__[:64]}
        self._apply_request(request, local)

    def _apply_request(self, request, local):
        revision = request["revision"]
        self.inflight[revision] = request["action"]
        def apply():
            try:
                result = self.service.apply(request, local_result=local)
            except Exception as exc:
                result = {"error": type(exc).__name__[:64]}
                try:
                    self.store.record_result(revision, "mini", {"ok": False, "pending": False,
                        "state": "Control failed", "error_type": result["error"]})
                except Exception:
                    pass
            try:
                self.finished.emit({"request": request, "result": result})
            except RuntimeError:
                pass  # The application closed while the fixed remote call drained.

        threading.Thread(target=apply, name="Pandora group operator control", daemon=True).start()
        self.changed.emit()

    def _finished(self, receipt):
        request = receipt["request"]
        self.inflight.pop(request["revision"], None)
        if self.closed:
            return
        state = self.store.status()
        if request["action"] == "stop" and state["revision"] == request["revision"]:
            # The remote success/failure receipt must exist before Qt can quit
            # and tear down this process. A missing receipt leaves Stop pending.
            remote_recorded = any(node.get("id") == "mini" and
                                  node.get("result_revision") == request["revision"] for node in state["nodes"])
            if remote_recorded:
                self.store.record_result(request["revision"], "pc", {
                    "ok": True, "state": "Deactivation requested", "pending": True})
                self.controller.deactivate_harley()
        self.changed.emit()

    def snapshot(self):
        state = self.store.status()
        self._refresh_review_policy(state)
        observed, headless_detail = merge_pc_observation(self.local_status(self.controller), state.get("headless"))
        # The Mac peer is parked. Its historical receipts stay in the control
        # store, but must not appear as a missing worker or pending local work.
        nodes = [dict(node) for node in state.get("nodes", []) if node.get("id") == "pc"]
        for node in nodes:
            if node.get("id") != "pc":
                continue
            node['label'] = 'Local agent'
            # Settle an existing PC pause/sleep receipt only after it actually
            # drains. Do not replace errors or the deferred Stop receipt.
            if (state["mode"] in {"sleep", "paused"} and node.get("ok") is True and
                    node.get("pending") is True and observed.get("pending") is False and
                    node.get("result_revision") == state["revision"]):
                self.store.record_result(state["revision"], "pc", observed)
                state = self.store.status()
            node.update({key: observed[key] for key in ("resident", "inference", "model", "reachable") if key in observed})
            if node.get("ok") is not False and state["mode"] != "stopped":
                node["state"] = observed["state"]
        stage = getattr(self.controller.window, "avatar_widget", None)
        overlay = getattr(stage, "desktop_overlay", None)
        visible = bool(stage and getattr(stage, "desktop_active", False) and overlay and overlay.isVisible())
        local_pending = sum(bool(node.get("pending")) or bool(state.get("action") and
                            node.get("result_revision") != state.get("revision")) for node in nodes)
        phase = state.get("phase")
        if state.get("valid", True) and nodes:
            phase = nodes[0].get("state") or phase
        logs = [row for row in state.get("logs", [])
                if not str(row.get("text", "")).lower().startswith("mini:")]
        return dict(state, nodes=nodes, logs=logs, phase=phase, pending=local_pending,
                    busy=bool(self.inflight), avatar_visible=visible,
                    detail="Observed local worker state. No background model queries. " + headless_detail)

    def open_window(self):
        window = self.controller.window
        window.showMaximized()
        window.raise_()
        window.activateWindow()

    def show_avatar(self, visible):
        window = self.controller.window
        if visible:
            window._ensure_avatar()
        stage = getattr(window, "avatar_widget", None)
        if stage is not None:
            stage.show_desktop() if visible else stage.hide_desktop()

    def open_review(self):
        from .config import DATA
        path = DATA / 'collaboration/latest_review.html'
        if path.is_file():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(path.resolve())))
        else:
            self.controller.window.set_status('No collaboration review has been saved yet.')

    def shutdown(self, *args):
        self.closed = True


def install_controller_tray(controller):
    from .group_control import GroupControlStore, configured_service, default_path
    store = GroupControlStore(default_path())
    bridge = ControllerTrayBridge(controller, store, configured_service(store))
    bridge.restore_mode()
    callbacks = {name: (lambda name=name: bridge.request(name)) for name in CONTROL_LABELS}
    callbacks.update(open=bridge.open_window, avatar=bridge.show_avatar, review=bridge.open_review)
    tray = HarleyTray(controller.window, bridge.snapshot, callbacks)
    bridge.changed.connect(tray.refresh)
    controller.group_tray_bridge = bridge
    controller.tray = tray
    return tray
