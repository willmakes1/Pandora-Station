"""Code navigation over the open workspace. No model calls or guest file scans."""
from pathlib import PurePosixPath
import re

from PyQt6.QtCore import QEvent, Qt, QSize, QRectF, QPointF
from PyQt6.QtGui import QColor, QPainter, QPen, QPixmap, QIcon, QFont
from PyQt6.QtWidgets import QDialog, QLineEdit, QListWidget, QListWidgetItem, QVBoxLayout

_TYPES = {
    'py': ('Python', 'py', '#86ccff'), 'gd': ('GDScript', 'gd', '#91baff'),
    'tscn': ('Scene', 'sc', '#83e5bc'), 'tres': ('Resource', 'rs', '#74cbbc'),
    'godot': ('Godot', 'G', '#a8beff'), 'html': ('HTML', '<>', '#ffac8d'),
    'css': ('CSS', '#', '#80d4eb'), 'js': ('JavaScript', 'js', '#f3d28d'),
    'ts': ('TypeScript', 'ts', '#8abaff'), 'md': ('Markdown', 'M', '#a5bfd5'),
    'json': ('JSON', '{}', '#e7c87a'), 'cpp': ('C++', 'C+', '#cfafff'),
    'c': ('C', 'C', '#cfafff'), 'h': ('Header', 'h', '#b9a0f1'),
    'rs': ('Rust', 'rs', '#ffa776'), 'sh': ('Shell', '$_', '#8adebb'),
    'svg': ('SVG', 'S', '#e79aca'), 'toml': ('TOML', 'T', '#b0c7de'),
}


def source_type(path):
    suffix = PurePosixPath(path or '').suffix.lower().lstrip('.')
    return _TYPES.get(suffix, (suffix.upper() or 'Text', '–', '#93abc3'))


def file_icon(owner, path):
    _, symbol, color = source_type(path)
    if not hasattr(owner, '_file_icons'):
        owner._file_icons = {}
    key = symbol, color
    if key not in owner._file_icons:
        pix = QPixmap(40, 40)
        pix.setDevicePixelRatio(2.)
        pix.fill(Qt.GlobalColor.transparent)
        p = QPainter(pix)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        tint = QColor(color)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(tint.red(), tint.green(), tint.blue(), 24))
        p.drawRoundedRect(QRectF(1, 1, 18, 18), 4, 4)
        font = QFont(owner.font())
        font.setPixelSize(10)
        font.setBold(True)
        p.setFont(font)
        p.setPen(tint)
        p.drawText(QRectF(0, 0, 20, 20), Qt.AlignmentFlag.AlignCenter, symbol)
        p.end()
        owner._file_icons[key] = QIcon(pix)
    return owner._file_icons[key]


def glyph(kind, color='#a9c6de'):
    """Small line icons drawn at double density for the desktop controls."""
    pix = QPixmap(40, 40)
    pix.setDevicePixelRatio(2.)
    pix.fill(Qt.GlobalColor.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    ink = QColor(color)
    p.setPen(QPen(ink, 1.6, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
    def path(*pairs):
        p.drawPolyline(*[QPointF(*pair) for pair in pairs])
    if kind == 'files':
        p.drawRoundedRect(QRectF(2, 3, 16, 14), 2, 2)
        p.drawLine(7, 3, 7, 17)
    elif kind == 'folder':
        p.setBrush(QColor(119, 178, 225, 44))
        p.drawPolygon(*[QPointF(x, y) for x, y in ((2,4),(8,4),(10,6),(18,6),(18,16),(2,16))])
        p.drawLine(2, 8, 18, 8)
    elif kind == 'console':
        p.drawRoundedRect(QRectF(2, 3, 16, 14), 2, 2)
        p.drawLine(2, 12, 18, 12)
    elif kind == 'monitor':
        p.drawRoundedRect(QRectF(1, 3, 18, 12), 2, 2)
        p.drawLine(10, 15, 10, 18)
        p.drawLine(7, 18, 13, 18)
    elif kind == 'status_page':
        p.drawRoundedRect(QRectF(2, 2, 16, 16), 2, 2)
        p.drawLine(2, 6, 18, 6)
        path((5, 14), (8, 11), (11, 13), (15, 9))
    elif kind == 'trials':
        for x in (2, 12):
            for y in (2, 12):
                p.drawRoundedRect(QRectF(x, y, 6, 6), 1, 1)
    elif kind == 'browser':
        p.drawEllipse(QRectF(1.5, 1.5, 17, 17))
        p.drawEllipse(QRectF(6, 1.5, 8, 17))
        p.drawLine(2, 10, 18, 10)
    elif kind == 'search':
        p.drawEllipse(QRectF(3, 3, 10, 10))
        p.drawLine(12, 12, 17, 17)
    elif kind == 'code':
        path((6, 5), (1.5, 10), (6, 15))
        path((14, 5), (18.5, 10), (14, 15))
        p.drawLine(12, 3, 8, 17)
    elif kind == 'prompt':
        path((3, 5), (3, 15), (6, 15), (6, 18), (10, 15), (17, 15), (17, 4), (3, 4))
        p.drawLine(6, 8, 14, 8)
        p.drawLine(6, 11, 11, 11)
    elif kind == 'run':
        p.setBrush(ink)
        p.drawPolygon(QPointF(5, 4), QPointF(16, 10), QPointF(5, 16))
    elif kind == 'stop':
        p.setBrush(ink)
        p.drawRoundedRect(QRectF(4, 4, 12, 12), 2, 2)
    p.end()
    return QIcon(pix)


class QuickOpen(QDialog):
    """Small keyboard file picker. Match names and paths from this project's manifest."""
    def __init__(self, workspace):
        super().__init__(workspace, Qt.WindowType.Popup)
        self.workspace = workspace
        self.setObjectName('quickOpen')
        self.setWindowTitle('Open project file')
        self.resize(min(workspace.width() - 60, 590), min(workspace.height() - 120, 350))
        layout = QVBoxLayout(self)
        layout.setContentsMargins(7, 7, 7, 7)
        self.query = QLineEdit()
        self.query.setAccessibleName('Open file by name or path')
        self.query.setPlaceholderText('Type a filename or path   ·   add :line to jump')
        self.query.setClearButtonEnabled(True)
        self.results = QListWidget()
        self.results.setAccessibleName('Matching project files')
        self.results.setUniformItemSizes(True)
        self.results.setIconSize(QSize(19, 19))
        layout.addWidget(self.query)
        layout.addWidget(self.results)
        self.query.installEventFilter(self)
        self.query.textChanged.connect(self._filter)
        self.query.returnPressed.connect(self._open)
        self.results.itemClicked.connect(self._open)
        self.results.itemActivated.connect(self._open)

    def pick(self):
        self.query.clear()
        self._filter('')
        top = self.workspace.mapToGlobal(self.workspace.rect().topLeft())
        self.move(top.x() + (self.workspace.width() - self.width()) // 2, top.y() + 48)
        self.show()
        self.query.setFocus()

    def _filter(self, text):
        match = re.fullmatch(r'(.*?):([0-9]{1,8})', text.strip())
        self.line = max(1, int(match[2])) if match else None
        parts = (match[1] if match else text).casefold().replace('\\', '/').split()
        paths = self.workspace.manifest
        recent = dict.fromkeys([self.workspace.file_path, *reversed(self.workspace._markers)])
        candidates = (path for path in paths if all(part in path.casefold() for part in parts))
        def order(path):
            name = path.rsplit('/', 1)[-1].casefold()
            return (not all(p in name for p in parts), path not in recent, len(path), path)
        self.results.clear()
        for path in sorted(candidates, key=order)[:80]:
            item = QListWidgetItem(file_icon(self.workspace, path), path, self.results)
            item.setToolTip(path)
        if self.results.count():
            self.results.setCurrentRow(0)
        else:
            item = QListWidgetItem('No matching saved files', self.results)
            item.setFlags(Qt.ItemFlag.NoItemFlags)

    def eventFilter(self, obj, event):
        if obj is self.query and event.type() == QEvent.Type.KeyPress:
            if event.key() in (Qt.Key.Key_Up, Qt.Key.Key_Down):
                delta = -1 if event.key() == Qt.Key.Key_Up else 1
                self.results.setCurrentRow(max(0, min(self.results.count() - 1, self.results.currentRow() + delta)))
                return True
        return super().eventFilter(obj, event)

    def _open(self, *_):
        item = self.results.currentItem()
        if not self.isVisible() or not item or not (item.flags() & Qt.ItemFlag.ItemIsEnabled):
            return
        path = item.text()
        self.hide()
        row = self.workspace.manifest.get(path)
        if row is not None:
            location = (path, self.line, 1, 0, row['sha256']) if self.line else None
            self.workspace._select_path(path, location=location)
