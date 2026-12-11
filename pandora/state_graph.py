"""Interactive 3D radial telemetry, painted locally without a GPU context or timer."""
from dataclasses import dataclass
import math

from PyQt6.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QPainter, QPen
from PyQt6.QtWidgets import QWidget, QSizePolicy, QToolTip


@dataclass(frozen=True)
class TraitReading:
    key: str
    label: str
    group: str
    value: float | None  # Normalized radius; None is unknown, never zero.
    display: str


class TraitGraph3D(QWidget):
    """Each property has an independent radial axis. Depth is layout, not another value."""
    focused = pyqtSignal(str)
    GROUP_COLORS = {'State': '#91B5FF', 'Persona': '#E5A2CC'}

    def __init__(self, parent=None):
        super().__init__(parent)
        self.traits = ()
        self._directions = []
        self._edges = []
        self._hits = []
        self._drag = None
        self._selected = None
        self.yaw, self.pitch, self.zoom = .25, -.18, 1.
        self.labels_visible = True
        self.setMinimumSize(200, 170)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.OpenHandCursor)
        self.setAccessibleName('3D state and persona graph')
        self.setToolTip('Drag to rotate; wheel or +/− to zoom; double-click or R to reset. '
                        'Arrow keys rotate. Hover a point or axis label for its exact value. '
                        'Each spoke is a separate property, from 0% at the center to 100% at the shell. '
                        'Depth and connecting lines arrange the properties, not causes or correlations. '
                        'Missing values have no filled point. All values are also available in Values.')

    def set_traits(self, traits):
        traits = tuple(traits)
        keys = tuple(item.key for item in traits)
        if keys != tuple(item.key for item in self.traits):
            n = len(traits)
            # Fibonacci directions spread arbitrarily many properties across the sphere.
            self._directions = []
            for i in range(n):
                y = 1 - 2 * (i + .5) / n
                a = i * math.pi * (3 - math.sqrt(5))
                r = math.sqrt(1 - y * y)
                self._directions.append((r * math.cos(a), y, r * math.sin(a)))
            edges = set()
            for i, point in enumerate(self._directions):
                neighbours = sorted((j for j in range(n) if j != i),
                                    key=lambda j: sum((a-b)**2 for a, b in zip(point, self._directions[j])))
                edges.update(tuple(sorted((i, j))) for j in neighbours[:3])
            self._edges = sorted(edges)
            self._hits = []
            if self._selected not in keys:
                self._selected = None
        if traits != self.traits:
            self.traits = traits
            self.update()

    def reset_view(self):
        self.yaw, self.pitch, self.zoom = .25, -.18, 1.
        self.update()

    def set_labels_visible(self, visible):
        self.labels_visible = bool(visible)
        self.update()

    def project(self, vector, scale=1.):
        x, y, z = vector
        x, z = x*math.cos(self.yaw) + z*math.sin(self.yaw), -x*math.sin(self.yaw) + z*math.cos(self.yaw)
        y, z = y*math.cos(self.pitch) - z*math.sin(self.pitch), y*math.sin(self.pitch) + z*math.cos(self.pitch)
        radius = max(20., min(self.width()*.35, (self.height()-40)*.43)) * self.zoom
        return QPointF(self.width()/2 + x*scale*radius, self.height()/2 - y*scale*radius), z

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(QPen(QColor('#29364C'), 1))
        p.setBrush(QColor('#121A28'))
        p.drawRoundedRect(QRectF(self.rect()).adjusted(1, 1, -1, -1), 12, 12)
        self._hits = []
        if not self.traits:
            p.setPen(QColor('#929FB5'))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, 'No values available')
            return
        center = QPointF(self.width()/2, self.height()/2)
        shell = [self.project(v) for v in self._directions]
        for level in (.25, .5, .75, 1.):
            points = [self.project(v, level)[0] for v in self._directions]
            for a, b in self._edges:
                shade = 65 if (shell[a][1]+shell[b][1])/2 < 0 else 125
                p.setPen(QPen(QColor(68, 87, 118, shade if level == 1. else shade//2), .8))
                p.drawLine(points[a], points[b])
        data = [None if trait.value is None else self.project(v, trait.value)[0]
                for trait, v in zip(self.traits, self._directions)]
        for i in sorted(range(len(shell)), key=lambda k: shell[k][1]):
            end, depth = shell[i]
            color = QColor(self.GROUP_COLORS.get(self.traits[i].group, '#7ED9CB'))
            p.setPen(QPen(QColor(100, 123, 160, 75), .7))
            p.drawLine(center, end)
            p.setPen(QPen(color, 1.))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawEllipse(end, 2.4, 2.4)
            self._hits.append((QRectF(end.x()-7, end.y()-7, 14, 14), i))
        for a, b in sorted(self._edges, key=lambda e: shell[e[0]][1]+shell[e[1]][1]):
            if data[a] is not None and data[b] is not None:
                p.setPen(QPen(QColor(154, 165, 240, 65 if shell[a][1]+shell[b][1] < 0 else 165), 1.4))
                p.drawLine(data[a], data[b])
        for i in sorted(range(len(shell)), key=lambda k: shell[k][1]):
            if data[i] is not None:
                color = QColor(self.GROUP_COLORS.get(self.traits[i].group, '#7ED9CB'))
                p.setPen(QPen(QColor('#EDF2FF'), 1. if self.traits[i].key == self._selected else .4))
                p.setBrush(color)
                p.drawEllipse(data[i], 4., 4.)
                self._hits.append((QRectF(data[i].x()-7, data[i].y()-7, 14, 14), i))
        occupied = []
        font = p.font(); font.setPointSizeF(9.); p.setFont(font)
        for i in sorted(range(len(shell)), key=lambda k: (self.traits[k].key != self._selected, -shell[k][1])):
            trait = self.traits[i]
            if not self.labels_visible and trait.key != self._selected:
                continue
            pos, _ = self.project(self._directions[i], 1.16)
            text = trait.label
            if sum(item.label == text for item in self.traits) > 1:
                text += ' · ' + trait.group.lower()
            width = min(self.width()-12, p.fontMetrics().horizontalAdvance(text) + 12)
            rect = QRectF(max(6., min(self.width()-width-6, pos.x()-width/2)),
                          max(6., min(self.height()-44, pos.y()-10)), width, 20)
            if any(rect.intersects(other) for other in occupied) and trait.key != self._selected:
                continue
            occupied.append(rect)
            p.setPen(Qt.PenStyle.NoPen); p.setBrush(QColor(18, 26, 40, 225))
            p.drawRoundedRect(rect, 5, 5)
            p.setPen(QColor(self.GROUP_COLORS.get(trait.group, '#7ED9CB')))
            p.drawText(rect, Qt.AlignmentFlag.AlignCenter, text)
            self._hits.append((rect, i))
        p.setPen(QColor('#75869F'))
        p.drawText(QRectF(10, self.height()-22, self.width()-20, 18), Qt.AlignmentFlag.AlignLeft,
                   f'{len(self.traits)} properties · center 0% → shell 100%')

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag = event.position()
            self.setFocus(Qt.FocusReason.MouseFocusReason)
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
        else:
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._drag is not None:
            delta = event.position()-self._drag
            self.yaw += delta.x()*.009
            self.pitch = max(-math.pi/2, min(math.pi/2, self.pitch + delta.y()*.009))
            self._drag = event.position()
            QToolTip.hideText(); self.update()
            return
        for rect, i in reversed(self._hits):
            if rect.contains(event.position()):
                trait = self.traits[i]
                self._selected = trait.key
                text = f'{trait.group} · {trait.label}: {trait.display}'
                self.focused.emit(text)
                QToolTip.showText(event.globalPosition().toPoint(), text, self)
                self.update()
                return
        QToolTip.hideText()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag = None
            self.setCursor(Qt.CursorShape.OpenHandCursor)
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event):
        self._drag = None
        self.setCursor(Qt.CursorShape.OpenHandCursor)
        self.reset_view()

    def wheelEvent(self, event):
        self.zoom = max(.55, min(1.65, self.zoom * (1.12 ** (event.angleDelta().y()/120))))
        self.update(); event.accept()

    def keyPressEvent(self, event):
        key = event.key()
        if key in (Qt.Key.Key_R, Qt.Key.Key_Home): self.reset_view()
        elif key == Qt.Key.Key_Left: self.yaw -= .13
        elif key == Qt.Key.Key_Right: self.yaw += .13
        elif key in (Qt.Key.Key_Up, Qt.Key.Key_Down):
            self.pitch = max(-math.pi/2, min(math.pi/2, self.pitch + (.13 if key == Qt.Key.Key_Down else -.13)))
        elif key in (Qt.Key.Key_Plus, Qt.Key.Key_Equal): self.zoom = min(1.65, self.zoom*1.12)
        elif key == Qt.Key.Key_Minus: self.zoom = max(.55, self.zoom/1.12)
        else:
            super().keyPressEvent(event); return
        self.update(); event.accept()
