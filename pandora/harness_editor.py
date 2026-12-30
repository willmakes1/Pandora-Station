"""Graphical, execution-free editor for versioned Harness definitions.

The dialog edits a copy. Its caller owns persistence, revision checks, activation
and permissions. Profile graphs expose declared attributes but never permit
rewiring the Python control flow represented by those stages.
"""
from copy import deepcopy
import json
import math

from PyQt6.QtCore import Qt, QPointF, QRectF, QMimeData, pyqtSignal, QTimer
from PyQt6.QtGui import (QColor, QPen, QBrush, QPainter, QPainterPath, QPolygonF,
                         QFont, QDrag, QKeySequence, QShortcut)
from PyQt6.QtWidgets import (QDialog, QVBoxLayout, QHBoxLayout, QSplitter, QWidget,
    QLabel, QLineEdit, QPlainTextEdit, QPushButton, QToolButton, QListWidget,
    QListWidgetItem, QScrollArea, QFormLayout, QCheckBox, QComboBox, QSpinBox,
    QDoubleSpinBox, QGraphicsView, QGraphicsScene, QGraphicsObject,
    QGraphicsEllipseItem, QGraphicsPathItem, QGraphicsItem, QDialogButtonBox, QSizePolicy,
    QTableWidget, QTableWidgetItem, QHeaderView, QAbstractItemView)

MIME = 'application/x-pandora-harness-node'
COLORS = {'core': '#EA6B83', 'settings': '#79BB8C', 'prompt': '#B299F0', 'schema': '#65C8CC',
          'tool': '#61A9ED', 'checkpoint': '#E8B960', 'branch': '#D789C8',
          'operation': '#61A9ED', 'stage': '#EA6B83'}
STYLE = '''QDialog, QWidget#harnessEditor { background:#10141D; color:#DFE8F7; }
QLabel { color:#CED8E8; } QLineEdit, QPlainTextEdit, QSpinBox, QDoubleSpinBox, QComboBox {
 background:#111A27; color:#E1EAF7; border:1px solid #34445B; border-radius:5px; padding:6px; }
QPushButton,QToolButton { background:#233149; color:#E2EAF8; border:1px solid #41516B;
 border-radius:5px; padding:6px 10px; } QPushButton:hover,QToolButton:hover { background:#334766; }
QPushButton:disabled,QToolButton:disabled { color:#6D7A8D; background:#1C2330; }
QListWidget { background:#151E2B; color:#DFE8F7; border:0; outline:0; }
QListWidget::item { padding:7px 5px; } QListWidget::item:selected { background:#344B70; }
QTableWidget { background:#151E2B; color:#DFE8F7; gridline-color:#34445B; }
QTableWidget::item:selected { background:#344B70; }
QHeaderView::section { background:#233149; color:#DFE8F7; padding:5px; border:0; }
QScrollArea { background:#151E2B; border:0; } QScrollArea>QWidget>QWidget { background:#151E2B; }
QCheckBox { color:#CAD6E8; spacing:5px; } QSplitter::handle { background:#273348; }
QToolTip { color:#EEF3FA; background:#24334A; border:1px solid #596B88; padding:6px; }
'''


def _label(value):
    return str(value).replace('_', ' ').strip().capitalize()


def _node_title(data):
    if data.get('title'):
        return data['title']
    parameters = data.get('parameters', {})
    if parameters.get('operation') == 'controller_task':
        from .controller_workflows import task_label
        return task_label(parameters)
    return _label(parameters.get('operation', data['kind']))


class _WrappedLabel(QLabel):
    """Keep scroll-pane prose tall enough after the inspector changes width."""
    def _fit_text(self):
        if self.wordWrap() and self.width() > 0:
            height = max(0, self.heightForWidth(self.width()))
            if self.minimumHeight() != height:
                self.setMinimumHeight(height)

    def setText(self, text):
        super().setText(text)
        self._fit_text()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._fit_text()


def node_category(data):
    """Presentation roles only; never add UI metadata to a stored graph."""
    if data['kind'] != 'stage':
        return 'tool' if data['kind'] == 'operation' else data['kind']
    from .harness_profiles import GROUPS, STAGE_TEMPLATES
    ident = data['id']
    if ident in {group[0] for group in GROUPS}:
        if ident == 'visual_actions':
            return 'checkpoint'
        if ident == 'tools':
            return 'tool'
        if ident == 'visual_validation':
            return 'schema'
        if ident in {'runtime', 'reasoning'}:
            return 'settings'
        if ident == 'visual_frame':
            return 'core'
        if ident in STAGE_TEMPLATES:
            return 'prompt'
    return 'settings' if data.get('attribute_schema') else 'core'


class _ValueForm(QWidget):
    """Schema fields become normal controls; structured values use JSON only."""
    def __init__(self, schema, values, *, readonly=False, declared_only=False, parent=None):
        super().__init__(parent)
        self.fields = {}
        self.schema = schema
        form = QFormLayout(self)
        form.setContentsMargins(0, 4, 0, 4)
        form.setFormAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        form.setVerticalSpacing(12)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        required = schema.get('required', [])
        props = schema.get('properties', {})
        keys = list(dict.fromkeys([*required, *props, *values]))
        for key in keys:
            if key == 'operation':
                continue
            rule = props.get(key, {})
            present = key in values
            default = rule.get('default')
            if default is None:
                default = {'boolean': False, 'integer': rule.get('minimum', 0), 'number': rule.get('minimum', 0.),
                           'object': {}, 'array': []}.get(rule.get('type'), '')
            value = values.get(key, default)
            kind = rule.get('type')
            if kind is None:
                kind = ('boolean' if type(value) is bool else 'integer' if type(value) is int else
                        'number' if type(value) is float else 'object' if isinstance(value, dict) else
                        'array' if isinstance(value, list) else 'string')
            if 'enum' in rule:
                widget = QComboBox()
                for choice in rule['enum']:
                    titles = rule.get('enum_titles', {})
                    widget.addItem(str(titles.get(str(choice), choice)), deepcopy(choice))
                index = next((i for i in range(widget.count()) if widget.itemData(i) == value), -1)
                if present and index < 0:
                    widget.addItem(str(value) + ' (unrecognized)', deepcopy(value)); index = widget.count() - 1
                widget.setCurrentIndex(max(0, index))
                getter = widget.currentData
            elif kind == 'boolean':
                widget = QCheckBox('Enabled'); widget.setChecked(bool(value)); getter = widget.isChecked
            elif kind == 'integer' and -2147483648 <= rule.get('minimum', -2147483648) <= rule.get('maximum', 2147483647) <= 2147483647 and type(value) is int and -2147483648 <= value <= 2147483647:
                widget = QSpinBox(); widget.setRange(rule.get('minimum', -2147483648), rule.get('maximum', 2147483647))
                widget.setValue(value); getter = widget.value
            elif kind == 'number' and type(value) in (int, float):
                widget = QDoubleSpinBox(); widget.setDecimals(8)
                widget.setRange(rule.get('minimum', -1e100), rule.get('maximum', 1e100)); widget.setValue(value)
                getter = widget.value
            elif kind in ('object', 'array') or rule.get('format') == 'json':
                widget = QPlainTextEdit(json.dumps(value, ensure_ascii=False, indent=2))
                widget.setMinimumHeight(90); widget.setMaximumHeight(200)
                widget.setFont(QFont('Consolas', 9))
                getter = lambda w=widget: json.loads(w.toPlainText())
            elif '\n' in str(value) or key in {'content', 'code', 'prompt', 'system_prompt', 'description', 'text'} or len(str(value)) > 160:
                widget = QPlainTextEdit(str(value)); widget.setMinimumHeight(90); widget.setMaximumHeight(210)
                getter = widget.toPlainText
            else:
                widget = QLineEdit(str(value))
                getter = (lambda w=widget: int(w.text())) if kind == 'integer' else widget.text
            field_title = rule.get('title') or _label(key)
            widget.setAccessibleName(field_title)
            if isinstance(widget, QPlainTextEdit):
                widget.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
                widget.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
                widget.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
            detail = rule.get('description', '') or ('Structured data. Edit valid JSON.' if kind in {'object', 'array'} else _label(key))
            widget.setToolTip(detail)
            title = QLabel(field_title + (' *' if key in required else ''))
            title.setToolTip(detail + (' Required.' if key in required else ' Optional; unchecked uses the tool default.'))
            flag = None
            locked = readonly or bool(rule.get('readonly') or rule.get('readOnly')) or (declared_only and key not in props)
            if key not in required:
                flag = QCheckBox(); flag.setChecked(present); flag.setEnabled(not locked)
                flag.setToolTip('Include this optional field. Unchecked leaves it out without inventing a value.')
                flag.setAccessibleName('Include ' + _label(key))
                row = QWidget(); layout = QHBoxLayout(row); layout.setContentsMargins(0, 0, 0, 0)
                layout.addWidget(flag); layout.addWidget(widget, 1)
                flag.toggled.connect(lambda checked, w=widget, lock=locked: w.setEnabled(checked and not lock))
                widget.setEnabled(present and not locked)
            else:
                row = widget; widget.setEnabled(not locked)
            self.fields[key] = (widget, getter, flag, locked, deepcopy(value))
            form.addRow(title, row)

    def values(self):
        result = {}
        for key, (_widget, getter, flag, locked, original) in self.fields.items():
            if flag is None or flag.isChecked():
                try:
                    result[key] = deepcopy(original) if locked else getter()
                except (ValueError, TypeError) as exc:
                    raise ValueError(f'{_label(key)}: enter a valid value ({exc}).') from None
        return result


class _Port(QGraphicsEllipseItem):
    def __init__(self, node, name, output, y):
        super().__init__(-6, -6, 12, 12, node)
        self.node, self.name, self.output = node, name, output
        self.setPos(node.WIDTH if output else 0, y)
        color = '#7EC89B' if name == 'true' else '#EA8797' if name == 'false' else COLORS[node_category(node.data)]
        self.setBrush(QBrush(QColor(color))); self.setPen(QPen(QColor('#111723'), 2))
        self.setZValue(3)
        self.setToolTip((('Drag to an input to connect: ' + name) if output else 'Input: release a connection here')
                       if node.editor.can_rewire else 'Core connection defined in application code.' if node.editor.mode == 'profile'
                       else 'Connection in a read-only snapshot.')
        if node.editor.can_rewire:
            self.setCursor(Qt.CursorShape.CrossCursor)


class _Node(QGraphicsObject):
    WIDTH, HEIGHT = 234, 122

    def __init__(self, data, editor):
        super().__init__()
        self.data, self.editor, self.ports, self.edges = data, editor, {}, []
        self.setFlags(QGraphicsItem.GraphicsItemFlag.ItemIsSelectable |
                      QGraphicsItem.GraphicsItemFlag.ItemIsMovable |
                      QGraphicsItem.GraphicsItemFlag.ItemSendsGeometryChanges)
        self.setCacheMode(QGraphicsItem.CacheMode.DeviceCoordinateCache)
        self.ports['input'] = _Port(self, 'input', False, 85)
        outputs = ('true', 'false') if data['kind'] == 'branch' else ('next',)
        for i, port in enumerate(outputs):
            self.ports[port] = _Port(self, port, True, 77 + 27 * i if len(outputs) > 1 else 85)
        self.setToolTip(data.get('description', '') or 'Select to edit properties. Drag the card to arrange the graph.')
        self.setPos(*data.get('position', [0, 0]))

    def boundingRect(self):
        return QRectF(-8, -3, self.WIDTH + 16, self.HEIGHT + 8)

    def paint(self, painter, option, widget=None):
        category = node_category(self.data)
        color = QColor(COLORS[category])
        selected = self.isSelected()
        painter.setPen(QPen(color if selected else QColor('#3A4860'), 2 if selected else 1))
        painter.setBrush(QColor('#1B2637'))
        painter.drawRoundedRect(QRectF(0, 0, self.WIDTH, self.HEIGHT), 9, 9)
        painter.setPen(Qt.PenStyle.NoPen); painter.setBrush(color)
        painter.drawRoundedRect(QRectF(0, 0, 5, self.HEIGHT), 2, 2)
        title = _node_title(self.data)
        font = QFont('Segoe UI', 10); font.setBold(True); painter.setFont(font); painter.setPen(QColor('#F0F4FB'))
        painter.drawText(QRectF(14, 11, self.WIDTH-25, 26), Qt.AlignmentFlag.AlignLeft,
                         painter.fontMetrics().elidedText(title, Qt.TextElideMode.ElideRight, self.WIDTH-25))
        font.setBold(False); font.setPointSize(8); painter.setFont(font); painter.setPen(color)
        start = self.editor.graph.get('start') == self.data['id']
        role = ('Core · ' if self.editor.mode == 'profile' else '') + _label(category)
        painter.drawText(QRectF(14, 39, 205, 20), role + ('  ·  START' if start else ''))
        painter.setPen(QColor('#9EADC4'))
        painter.drawText(QRectF(14, 61, self.WIDTH-47, 40), Qt.TextFlag.TextWordWrap,
                         str(self.data.get('parameters', {}).get('path', self.data.get('description', self.data['id'])))[:100])
        for name, port in self.ports.items():
            if name != 'input':
                painter.drawText(QRectF(self.WIDTH-55, port.pos().y()-10, 43, 20), Qt.AlignmentFlag.AlignRight, name)

    def itemChange(self, change, value):
        if change == QGraphicsItem.GraphicsItemChange.ItemPositionHasChanged:
            self.data['position'] = [self.pos().x(), self.pos().y()]
            for edge in self.edges:
                edge.update_path()
        return super().itemChange(change, value)


class _Edge(QGraphicsPathItem):
    def __init__(self, source, target, port, data):
        super().__init__()
        self.source, self.target, self.port, self.data = source, target, port, data
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsSelectable)
        # Wider selection hit area; paint keeps the visible wire thin.
        self.setPen(QPen(QColor('#7395C0'), 10))
        self.setZValue(-1)
        edit_hint = ('Select and press Delete to disconnect.' if source.editor.can_rewire else
                     'Core connection defined in application code.' if source.editor.mode == 'profile' else
                     'Connection in a read-only snapshot.')
        self.setToolTip(f"{source.data['id']} · {port} → {target.data['id']}\n{edit_hint}")
        if data.get('condition'):
            self.setToolTip(self.toolTip() + '\nConditional: ' + data['condition'])
        source.edges.append(self); target.edges.append(self)
        self.update_path()

    def update_path(self):
        a, b = self.source.ports[self.port].scenePos(), self.target.ports['input'].scenePos()
        self.setPath(_curve(a, b))

    def paint(self, painter, option, widget=None):
        color = QColor('#E6B877' if self.isSelected() else '#7395C0')
        style = Qt.PenStyle.DashLine if self.data.get('condition') else Qt.PenStyle.SolidLine
        painter.setPen(QPen(color, 3 if self.isSelected() else 2, style)); painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPath(self.path())
        end, before = self.path().pointAtPercent(1.), self.path().pointAtPercent(.97)
        angle = math.atan2(end.y()-before.y(), end.x()-before.x())
        left = end - QPointF(math.cos(angle-.45)*12, math.sin(angle-.45)*12)
        right = end - QPointF(math.cos(angle+.45)*12, math.sin(angle+.45)*12)
        painter.setBrush(color); painter.drawPolygon(QPolygonF([end, left, right]))


def _curve(a, b):
    path = QPainterPath(a)
    if b.x() <= a.x():
        # Feedback wires use a bounded lower arc. Large backwards control arms
        # otherwise inflate Qt's bounds and make Fit shrink every node to dots.
        drop = max(100., min(180., abs(b.y() - a.y()) * .3))
        path.cubicTo(a + QPointF(70., drop), b + QPointF(-70., drop), b)
        return path
    distance = max(60., abs(b.x()-a.x())*.5)
    path.cubicTo(a+QPointF(distance, 0), b-QPointF(distance, 0), b)
    return path


class _Scene(QGraphicsScene):
    def __init__(self, editor):
        super().__init__(editor)
        self.editor, self.pending, self.rubber = editor, None, None

    def mousePressEvent(self, event):
        item = self.itemAt(event.scenePos(), self.views()[0].transform())
        if isinstance(item, _Port) and item.output and self.editor.can_rewire:
            self.pending = item
            self.rubber = self.addPath(QPainterPath(), QPen(QColor('#91C3F2'), 2, Qt.PenStyle.DashLine))
            event.accept(); return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self.pending:
            self.rubber.setPath(_curve(self.pending.scenePos(), event.scenePos())); event.accept(); return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self.pending:
            source = self.pending
            self.removeItem(self.rubber); self.rubber = self.pending = None
            target = self.itemAt(event.scenePos(), self.views()[0].transform())
            if isinstance(target, _Port) and not target.output:
                self.editor.connect_nodes(source.node.data['id'], target.node.data['id'], source.name)
            event.accept(); return
        super().mouseReleaseEvent(event)


class _Canvas(QGraphicsView):
    def __init__(self, scene, editor):
        super().__init__(scene)
        self.editor, self.pan = editor, None
        self.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.setBackgroundBrush(QColor('#101722'))
        self.setAcceptDrops(editor.can_rewire)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setDragMode(QGraphicsView.DragMode.RubberBandDrag)
        self.setViewportUpdateMode(QGraphicsView.ViewportUpdateMode.BoundingRectViewportUpdate)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        self.setAccessibleName('Harness graph canvas')
        self.setToolTip('Drag cards to arrange. ' + ('Drag an output dot to an input dot to connect. ' if editor.can_rewire else
                       'Connections are fixed. ') + 'Wheel zooms; middle mouse pans.')
        self.setMinimumWidth(180 if editor.embedded else 240)
        self.setSceneRect(-1400, -1400, 6000, 4400)

    def drawBackground(self, painter, rect):
        super().drawBackground(painter, rect)
        painter.setPen(QPen(QColor('#1B2636'), 0))
        step = 28
        for x in range(math.floor(rect.left()/step)*step, math.ceil(rect.right()), step):
            painter.drawLine(QPointF(x, rect.top()), QPointF(x, rect.bottom()))
        for y in range(math.floor(rect.top()/step)*step, math.ceil(rect.bottom()), step):
            painter.drawLine(QPointF(rect.left(), y), QPointF(rect.right(), y))

    def zoom(self, factor):
        scale = self.transform().m11()*factor
        if .15 <= scale <= 2.5:
            self.scale(factor, factor)

    def wheelEvent(self, event):
        self.zoom(1.15 if event.angleDelta().y() > 0 else 1/1.15); event.accept()

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.MiddleButton:
            self.pan = event.position(); self.setCursor(Qt.CursorShape.ClosedHandCursor); event.accept(); return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self.pan is not None:
            delta = event.position()-self.pan; self.pan = event.position()
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value()-int(delta.x()))
            self.verticalScrollBar().setValue(self.verticalScrollBar().value()-int(delta.y()))
            event.accept(); return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.MiddleButton:
            self.pan = None; self.unsetCursor(); event.accept(); return
        super().mouseReleaseEvent(event)

    def dragEnterEvent(self, event):
        if self.editor.can_rewire and event.mimeData().hasFormat(MIME):
            event.acceptProposedAction()
        else:
            event.ignore()

    dragMoveEvent = dragEnterEvent

    def dropEvent(self, event):
        if event.mimeData().hasFormat(MIME) and self.editor.can_rewire:
            operation = bytes(event.mimeData().data(MIME)).decode('utf8')
            self.editor.add_node(operation, self.mapToScene(event.position().toPoint()))
            event.acceptProposedAction()


class _Palette(QListWidget):
    def startDrag(self, actions):
        item = self.currentItem()
        if item is None:
            return
        mime = QMimeData(); mime.setData(MIME, item.data(Qt.ItemDataRole.UserRole).encode('utf8'))
        drag = QDrag(self); drag.setMimeData(mime); drag.exec(Qt.DropAction.CopyAction)


class HarnessEditor(QDialog):
    """Edit a copy; Accepted means validated, never executed or persisted."""
    templates_requested = pyqtSignal(str)
    saved = pyqtSignal(object)

    def __init__(self, definition=None, parent=None, readonly=False, mode='workflow', embedded=False):
        super().__init__(parent)
        if mode not in {'workflow', 'profile'}:
            raise ValueError('Choose workflow or profile editor mode.')
        self.mode, self.readonly, self.embedded = mode, bool(readonly), bool(embedded)
        if self.embedded:
            self.setWindowFlags(Qt.WindowType.Widget)
        self.setObjectName('harnessEditor')
        self.can_rewire = mode == 'workflow' and not readonly
        self._definition = deepcopy(definition or {'title': 'New workflow', 'description': '',
                                                  'graph': {'nodes': [], 'edges': []}})
        self.graph = self._definition.setdefault('graph', {'nodes': [], 'edges': []})
        self.nodes, self.edges, self.selected, self.form = {}, [], None, None
        self.bindings_form = None
        self._changing = False
        self.setWindowTitle('Harness editor' if mode == 'workflow' else 'Harness controls')
        self.setStyleSheet(STYLE); self.resize(1320, 820)
        self.setMinimumSize(600, 320) if embedded else self.setMinimumSize(780, 520)
        self.setSizeGripEnabled(not embedded)
        layout = QVBoxLayout(self); layout.setContentsMargins(8, 6, 8, 6) if embedded else layout.setContentsMargins(14, 12, 14, 12)
        if embedded:
            layout.setSpacing(5)
        top = QHBoxLayout()
        self.title = QLineEdit(self._definition.get('title', 'Workflow'))
        self.title.setMinimumWidth(80)
        self.title.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.title.setAccessibleName('Workflow title'); self.title.setToolTip('A short name for this saved workflow or harness profile.')
        self.title.setReadOnly(readonly or mode == 'profile'); top.addWidget(self.title, 1)
        if mode == 'workflow':
            phase_button = QPushButton('Phase…')
            phase_button.setToolTip('Edit optional reusable phase guidance and completion criteria. Included in Harness exports; no automatic routing or model calls.')
            phase_button.clicked.connect(self._edit_phase); top.addWidget(phase_button)
            details_button = QPushButton('Settings…')
            details_button.setToolTip('Management, lifecycle and resource files. Changes stay in this draft until Save; permissions and running revisions are unchanged.')
            details_button.clicked.connect(self._edit_management); top.addWidget(details_button)
        if mode == 'profile' and self._definition.get('id') == 'core-harness':
            templates = QPushButton('Prompts…')
            self.templates_button = templates
            templates.setToolTip('Select the Prompts & Schemas pane for this stage. This graph draft stays open.')
            templates.clicked.connect(self._request_templates)
            top.addWidget(templates)
        for label, callback, tip in (
            ('−', lambda: self.canvas.zoom(1/1.2), 'Zoom out'),
            ('+', lambda: self.canvas.zoom(1.2), 'Zoom in'),
            ('Fit', self.fit_graph, 'Fit the visible nodes in the canvas'),
            ('Arrange', self.arrange, 'Arrange the current nodes; connections and values stay unchanged'),
            ('Delete', self.delete_selection, 'Delete selected nodes or connections. Saving does not execute the workflow.')):
            button = QPushButton(label); button.setToolTip(tip); button.clicked.connect(callback)
            if label == 'Delete':
                button.setEnabled(self.can_rewire)
                button.setVisible(mode == 'workflow')
            if embedded and label in {'−', '+'}:
                button.setFixedWidth(30)
            top.addWidget(button)
        self.palette_toggle = QToolButton(); self.palette_toggle.setText('Blocks')
        self.palette_toggle.setCheckable(True); self.palette_toggle.setChecked(True)
        self.palette_toggle.setVisible(mode == 'workflow')
        self.palette_toggle.setToolTip('Show or hide the block library to give the canvas more room. Existing nodes and draft edits stay intact.')
        top.addWidget(self.palette_toggle)
        self.inspector_toggle = QToolButton(); self.inspector_toggle.setText('Details')
        self.inspector_toggle.setCheckable(True); self.inspector_toggle.setChecked(True)
        self.inspector_toggle.setToolTip('Show or hide the selected node’s editable properties. Hidden values and unsaved edits are retained.')
        top.addWidget(self.inspector_toggle)
        layout.addLayout(top)
        self.focus = None
        if mode == 'profile' and self._definition.get('id') == 'core-harness':
            focus_row = QHBoxLayout()
            self.focus = QComboBox()
            self.focus.addItem('All flows', 'all'); self.focus.addItem('Visual trials', 'visual')
            self.focus.setAccessibleName('Harness view')
            self.focus.setToolTip('Focus the view without changing the Harness. Visual trials shows observation, memory, decision, validation and checkpoints; dashed paths are conditional.')
            self.focus.currentIndexChanged.connect(self._focus_changed)
            focus_row.addWidget(self.focus)
            self.workflow_scope = QLabel(); self.workflow_scope.setWordWrap(True)
            self.workflow_scope.setMinimumWidth(0)
            scope_policy = QSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
            scope_policy.setHeightForWidth(True)
            self.workflow_scope.setSizePolicy(scope_policy)
            self.workflow_scope.setToolTip('The Visual decision node edits the workflow for new trial batches. Existing batches retain their snapshot. Model, reasoning, scoring and other agent workflows stay unchanged.')
            focus_row.addWidget(self.workflow_scope, 1)
            layout.addLayout(focus_row)
        self.description = QLineEdit(self._definition.get('description', ''))
        self.description.setPlaceholderText('What does this workflow accomplish?')
        self.description.setToolTip('Optional purpose or usage note saved with this workflow revision.')
        self.description.setReadOnly(readonly or mode == 'profile')
        self.description.setCursorPosition(0)
        self.description.setAccessibleName('Workflow description')
        layout.addWidget(self.description)
        self.description.setVisible(not embedded or mode == 'workflow')
        hint = ('Drag a block onto the canvas. Connect output → input. Select a node to edit its properties.'
                if mode == 'workflow' else 'Select a stage to inspect or edit its declared controls. Connections show the core flow and cannot be rewired here.')
        if readonly:
            hint = 'Read-only snapshot. Select a node to inspect its saved properties.'
        short_hint = ('Read-only snapshot.' if readonly else 'Connect blocks; select a node to edit.' if mode == 'workflow'
                      else 'Select a stage to inspect its controls. Core connections are fixed.')
        self._default_hint = short_hint
        self.hint = QLabel(short_hint); self.hint.setToolTip(hint); self.hint.setWordWrap(True); layout.addWidget(self.hint)
        self.legend = QLabel('  '.join(f'<span style="color:{COLORS[category]}">● {_label(category)}</span>'
                                      for category in ('core', 'settings', 'prompt', 'schema', 'tool', 'checkpoint', 'branch')))
        self.legend.setWordWrap(True)
        self.legend.setToolTip('Colors describe each node’s role. Core connections are fixed application code. '
                               'Editable settings appear in the inspector; prompts and schemas have separate template controls. '
                               'Solid lines show the main route; dashed lines are conditional branches, not mandatory extra model calls.')
        if mode == 'profile' and self._definition.get('id') == 'core-harness':
            self.legend.setText(self.legend.text() + '  ·  Dashed = conditional')
        layout.addWidget(self.legend)
        split = self.splitter = QSplitter(); split.setHandleWidth(8); split.setChildrenCollapsible(False)
        layout.addWidget(split, 1)
        palette_box = QWidget(); palette_layout = QVBoxLayout(palette_box); palette_layout.setContentsMargins(0, 0, 8, 0)
        palette_layout.addWidget(QLabel('Blocks'))
        search = QLineEdit(); search.setPlaceholderText('Find a tool…'); search.setClearButtonEnabled(True)
        search.setToolTip('Filter available sandbox operations. Double-click or drag an item to add it.')
        palette_layout.addWidget(search)
        self.palette = _Palette(); self.palette.setDragEnabled(self.can_rewire)
        self.palette.setToolTip('Available operations and control blocks. Double-click or drag a block onto an editable workflow; hover over an entry for its purpose.')
        self.palette.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        self.palette.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        self.palette.setAccessibleName('Workflow block library'); palette_layout.addWidget(self.palette, 1)
        self._populate_palette(); search.textChanged.connect(self._filter_palette)
        self.palette.itemDoubleClicked.connect(lambda item: self.add_node(item.data(Qt.ItemDataRole.UserRole)))
        palette_box.setVisible(mode == 'workflow'); palette_box.setMinimumWidth(120 if embedded else 160); palette_box.setMaximumWidth(300)
        self.palette_toggle.toggled.connect(palette_box.setVisible)
        split.addWidget(palette_box)
        self.scene = _Scene(self); self.canvas = _Canvas(self.scene, self); split.addWidget(self.canvas)
        inspector = QWidget(); ins_layout = QVBoxLayout(inspector); ins_layout.setContentsMargins(12, 0, 0, 0)
        self.node_title = QLabel('Select a node'); self.node_title.setStyleSheet('font-size:17px;font-weight:600;')
        self.node_title.setWordWrap(True); ins_layout.addWidget(self.node_title)
        self.node_description = _WrappedLabel('Properties and connections appear here.'); self.node_description.setWordWrap(True)
        self.node_description.setTextFormat(Qt.TextFormat.PlainText)
        self.node_scope = _WrappedLabel(); self.node_scope.setWordWrap(True); self.node_scope.setTextFormat(Qt.TextFormat.PlainText)
        for help_label in (self.node_scope, self.node_description):
            help_label.setMinimumWidth(0)
            help_policy = QSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
            help_policy.setHeightForWidth(True)
            help_label.setSizePolicy(help_policy)
        self.entry = QCheckBox('Start here'); self.entry.setToolTip('Choose the first node of this workflow.')
        self.entry.toggled.connect(self._set_start); self.entry.hide(); ins_layout.addWidget(self.entry)
        self.scroll = QScrollArea(); self.scroll.setWidgetResizable(True); ins_layout.addWidget(self.scroll, 1)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        self.scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        self.details = QWidget(); self.details_layout = QVBoxLayout(self.details)
        self.details_layout.setContentsMargins(0, 0, 4, 0)
        self.details_layout.addWidget(self.node_scope); self.details_layout.addWidget(self.node_description)
        self.details_layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.scroll.setWidget(self.details)
        self.apply = QPushButton('Apply to node'); self.apply.setToolTip('Keep these draft property values. No inference or tool runs.')
        self.apply.clicked.connect(self._apply_form); self.apply.setEnabled(not readonly); ins_layout.addWidget(self.apply)
        self.apply.setVisible(not embedded)
        inspector.setMinimumWidth(220 if embedded else 270); split.addWidget(inspector)
        self.inspector_toggle.toggled.connect(inspector.setVisible)
        split.setToolTip('Drag the dividers to resize the block library, graph and properties. Blocks and Details can hide the side panes without changing the draft.')
        split.setStretchFactor(1, 1); split.setSizes([210, 730, 330])
        self.status = QLabel('Changes are drafts until saved.'); self.status.setWordWrap(True)
        self.status.setTextFormat(Qt.TextFormat.PlainText); layout.addWidget(self.status)
        choices = (QDialogButtonBox.StandardButton.NoButton if embedded else QDialogButtonBox.StandardButton.Close) if readonly else (
            QDialogButtonBox.StandardButton.Save | (QDialogButtonBox.StandardButton.Reset if embedded else QDialogButtonBox.StandardButton.Cancel))
        buttons = self.buttons = QDialogButtonBox(choices)
        buttons.accepted.connect(self.accept); buttons.rejected.connect(self.reject)
        if embedded and not readonly:
            reset = buttons.button(QDialogButtonBox.StandardButton.Reset)
            reset.setText('Reset draft'); reset.setToolTip('Restore the last saved definition and discard this draft’s edits.')
            reset.clicked.connect(self.reset_draft)
        if not readonly:
            buttons.button(QDialogButtonBox.StandardButton.Save).setToolTip('Validate and return this draft to Kanban for versioned saving. Nothing executes.')
        layout.addWidget(buttons)
        self.scene.selectionChanged.connect(self._selection_changed)
        shortcut = QShortcut(QKeySequence(Qt.Key.Key_Delete), self.canvas)
        shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut); shortcut.activated.connect(self.delete_selection)
        self._render_graph()
        self._baseline = self._draft_definition()
        QTimer.singleShot(0, self._initial_view)

    def _populate_palette(self):
        from .workspace_registry import WORKSPACE_REGISTRY
        entries = [('checkpoint', 'Checkpoint', 'Yield control and save progress before continuing.'),
                   ('branch', 'Branch', 'Choose true or false from an existing operation receipt.')]
        entries.extend((name, _label(name), row.get('purpose', '')) for name, row in sorted(WORKSPACE_REGISTRY.items())
                       if name not in {'harness', 'action_sequence', 'controller_task'})
        if 'controller_task' in WORKSPACE_REGISTRY:
            from .controller_workflows import TASK_PRESETS
            entries.extend(('controller_task:' + role, title, purpose + ' Uses the local controller task operation.')
                           for role, (title, purpose) in TASK_PRESETS.items())
        for name, title, purpose in entries:
            item = QListWidgetItem(title); item.setData(Qt.ItemDataRole.UserRole, name)
            item.setData(Qt.ItemDataRole.UserRole+1, purpose); item.setToolTip(purpose)
            item.setForeground(QColor(COLORS.get(name, COLORS['operation'])))
            self.palette.addItem(item)
        self.palette.setEnabled(self.can_rewire)

    def _filter_palette(self, text):
        text = text.casefold()
        for i in range(self.palette.count()):
            item = self.palette.item(i)
            item.setHidden(text not in (item.text()+' '+item.data(Qt.ItemDataRole.UserRole)+' '+item.toolTip()).casefold())

    def _render_graph(self):
        self._changing = True
        self.scene.clear(); self.nodes, self.edges, self.selected = {}, [], None
        for row in self.graph['nodes']:
            item = _Node(row, self); self.nodes[row['id']] = item; self.scene.addItem(item)
        for row in self.graph['edges']:
            if row.get('source') in self.nodes and row.get('target') in self.nodes:
                source = self.nodes[row['source']]
                port = row.get('port', 'next')
                if port in source.ports:
                    item = _Edge(source, self.nodes[row['target']], port, row)
                    self.scene.addItem(item); self.edges.append(item)
        if hasattr(self, 'scroll'):
            self._clear_form()
            self.entry.hide()
            self.node_title.setText('Select a node')
            self.node_scope.clear()
            self.node_description.setText('Select a card to inspect its properties.' +
                                          (' Select a connection to remove it.' if self.can_rewire else ''))
        self._changing = False
        self._filter_graph()
        self._update_workflow_scope()

    def _request_templates(self):
        if self.selected is None:
            self.templates_requested.emit(''); return
        data = self.selected.data
        stage = data.get('template_filter', data['id'])
        if data['id'] == 'visual':
            values = self.form.values() if self.form is not None else data.get('attributes', {})
            if values.get('visual_trial_workflow') == 'compact':
                stage = 'visual_workflow'
        self.templates_requested.emit(stage)

    def _update_workflow_scope(self):
        if self.focus is None:
            return
        from .visual_workflow import WORKFLOW_LABELS
        node = self.nodes.get('visual')
        values = node.data.get('attributes', {}) if node else {}
        if self.selected is node and self.form is not None:
            values = self.form.values()
        workflow = values.get('visual_trial_workflow')
        title = WORKFLOW_LABELS.get(workflow, 'Saved trial workflow')
        self.workflow_scope.setText(title + ' · new trial batches')

    def _filter_graph(self):
        visual_only = self.focus is not None and self.focus.currentData() == 'visual'
        if self.focus is not None:
            self.hint.setText('Observe → relevant memory → decide → validate → act / checkpoint → observe.'
                              if visual_only else self._default_hint)
        for ident, node in self.nodes.items():
            node.setVisible(not visual_only or ident == 'runtime' or ident.startswith('visual'))
        for edge in self.edges:
            edge.setVisible(edge.source.isVisible() and edge.target.isVisible())

    def _focus_changed(self):
        if not self.nodes:
            return
        self._filter_graph()
        if self.selected is None or not self.selected.isVisible():
            self.scene.clearSelection()
            target = self.nodes.get('visual' if self.focus.currentData() == 'visual' else self.graph.get('start'))
            if target:
                target.setSelected(True)
        self.fit_graph()

    def _clear_form(self):
        if self.bindings_form is not None:
            self.details_layout.removeWidget(self.bindings_form)
            self.bindings_form.deleteLater(); self.bindings_form = None
        if self.form is not None:
            self.details_layout.removeWidget(self.form)
            self.form.deleteLater()
            self.form = None

    def _edit_management(self):
        from .kanban_ui import provenance_text, manager_value
        class SettingsDialog(QDialog):
            def accept(self): accept_settings()
        dialog = SettingsDialog(self); dialog.setWindowTitle('Workflow settings'); dialog.resize(590, 490)
        layout = QVBoxLayout(dialog); form = QFormLayout()
        owner = self.parentWidget()
        while owner is not None and not hasattr(owner, 'agent_name'):
            owner = owner.parentWidget()
        agent_name = getattr(owner, 'agent_name', 'Agent')
        provenance = QLabel(provenance_text(self._definition, agent_name, workflow=True)); provenance.setWordWrap(True)
        provenance.setTextFormat(Qt.TextFormat.PlainText)
        provenance.setToolTip('Origin is assigned by the store and stays unchanged when you edit a definition. Older records have unknown origin.')
        layout.addWidget(provenance)
        managed = QComboBox()
        for title, value in (('Shared', 'shared'), ('User', 'user'), (agent_name, 'agent')):
            managed.addItem(title, value)
        managed.setCurrentIndex(max(0, managed.findData(manager_value(self._definition, workflow=True))))
        managed.setToolTip('User: the agent cannot edit this workflow. Shared or Agent: you grant the agent edit access to this workflow. You can always edit or take over. No tool permissions or core code changes are granted.')
        lifecycle = QComboBox()
        for value in ('draft', 'active', 'archived'):
            lifecycle.addItem(value.capitalize(), value)
        lifecycle.setCurrentIndex(max(0, lifecycle.findData(self._definition.get('lifecycle', 'active'))))
        lifecycle.setToolTip('Only Active definitions can start new runs. Drafts and archives stay editable. Archiving does not cancel an existing run, which keeps its saved revision.')
        managed.setEnabled(not self.readonly); lifecycle.setEnabled(not self.readonly)
        form.addRow('Managed by', managed); form.addRow('Lifecycle', lifecycle); layout.addLayout(form)
        resource_bar = QHBoxLayout(); resource_bar.addWidget(QLabel('Resources')); resource_bar.addStretch()
        add = QPushButton('Add'); remove = QPushButton('Remove')
        add.setObjectName('resourceAdd'); remove.setObjectName('resourceRemove')
        add.setToolTip('Add a sandbox file or folder needed by this workflow.')
        remove.setToolTip('Remove the selected declarations. Files are not deleted.')
        add.setEnabled(not self.readonly); remove.setEnabled(not self.readonly)
        resource_bar.addWidget(add); resource_bar.addWidget(remove); layout.addLayout(resource_bar)
        resources = QTableWidget(0, 2); resources.setObjectName('workflowResources')
        resources.setHorizontalHeaderLabels(['Path', 'Description (optional)'])
        resources.setToolTip('Extra files or folders bundled on export. Use /work/… or /data/…; this grants no permissions.')
        resources.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        resources.verticalHeader().hide(); resources.setMinimumHeight(130)
        resources.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        if self.readonly: resources.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        def add_resource(value=None):
            value = value if isinstance(value, dict) else {}
            row = resources.rowCount(); resources.insertRow(row)
            resources.setItem(row, 0, QTableWidgetItem(value.get('path', '')))
            description = QTableWidgetItem(value.get('description', ''))
            description.setData(Qt.ItemDataRole.UserRole, 'description' in value)
            resources.setItem(row, 1, description)
            resources.setCurrentCell(row, 0)
        for value in self.graph.get('resources', []): add_resource(value)
        add.clicked.connect(add_resource)
        remove.clicked.connect(lambda: [resources.removeRow(row) for row in
            sorted({item.row() for item in resources.selectedItems()}, reverse=True)])
        layout.addWidget(resources, 1)
        error = QLabel(); error.setObjectName('resourceError'); error.setWordWrap(True)
        error.setStyleSheet('color:#F294A3'); layout.addWidget(error)
        accepted_resources = None
        def accept_settings():
            nonlocal accepted_resources
            from .workflow_portability import validate_resources
            values = []
            for row in range(resources.rowCount()):
                value = {'path': resources.item(row, 0).text()}
                description = resources.item(row, 1)
                if description.text() or description.data(Qt.ItemDataRole.UserRole):
                    value['description'] = description.text()
                values.append(value)
            try: accepted_resources = validate_resources(values)
            except ValueError as exc: error.setText(str(exc)); return
            QDialog.accept(dialog)
        hint = QLabel('Saving does not start work. Existing runs keep their saved revision.'); hint.setWordWrap(True); layout.addWidget(hint)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close if self.readonly else
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(dialog.accept); buttons.rejected.connect(dialog.reject); layout.addWidget(buttons)
        if dialog.exec() == QDialog.DialogCode.Accepted and not self.readonly:
            if accepted_resources is None: return
            self._definition.update(managed_by=managed.currentData(), lifecycle=lifecycle.currentData())
            if accepted_resources or 'resources' in self.graph: self.graph['resources'] = accepted_resources
            self.status.setText('Settings updated in this draft. Save to persist.')

    def _edit_phase(self):
        from .phase_workflow_ui import PhaseDefinitionDialog
        dialog = PhaseDefinitionDialog(self.graph.get('phase'), self, readonly=self.readonly)
        if dialog.exec() == QDialog.DialogCode.Accepted and not self.readonly:
            phase = dialog.value()
            if phase is None: self.graph.pop('phase', None)
            else: self.graph['phase'] = phase
            self.status.setText('Phase guidance updated in this draft. Save to persist or export it.')

    def add_node(self, operation, position=None):
        from .workspace_registry import WORKSPACE_REGISTRY
        preset = None
        if operation.startswith('controller_task:'):
            from .controller_workflows import TASK_PRESETS, task_payload
            role = operation.partition(':')[2]
            if role not in TASK_PRESETS:
                return
            operation, preset = 'controller_task', task_payload(role)
        if not self.can_rewire or operation not in {'checkpoint', 'branch', *WORKSPACE_REGISTRY} or operation in {'harness', 'action_sequence'}:
            return
        if not self._apply_form():
            return
        number = 1
        while f'n{number}' in self.nodes:
            number += 1
        pos = position if position is not None else self.canvas.mapToScene(self.canvas.viewport().rect().center())
        row = {'id': f'n{number}', 'kind': operation if operation in {'checkpoint', 'branch'} else 'operation',
               'parameters': {} if operation in {'checkpoint', 'branch'} else {'operation': operation},
               'position': [pos.x(), pos.y()]}
        if operation == 'controller_task':
            from .controller_workflows import task_payload
            row['parameters']['payload'] = json.dumps(preset or task_payload())
        if operation == 'branch':
            source = next((node['id'] for node in self.graph['nodes'] if node['kind'] == 'operation'), '')
            row['condition'] = {'source': source, 'pointer': '/result/ok', 'operator': 'truthy'}
        self.graph['nodes'].append(row)
        if self.graph.get('start') not in {node['id'] for node in self.graph['nodes']}:
            self.graph['start'] = row['id']
        item = _Node(row, self); self.nodes[row['id']] = item; self.scene.addItem(item)
        self.scene.clearSelection(); item.setSelected(True)
        self.status.setText('Node added. Set its properties and connect its ports.')

    def connect_nodes(self, source, target, port='next'):
        if not self.can_rewire or source not in self.nodes or target not in self.nodes:
            return False
        if port not in self.nodes[source].ports or port == 'input':
            return False
        if not self._apply_form():
            return False
        self.graph['edges'] = [row for row in self.graph['edges'] if (row['source'], row.get('port', 'next')) != (source, port)]
        self.graph['edges'].append({'source': source, 'target': target, 'port': port})
        self._render_graph()
        self.status.setText(f'Connected {source} · {port} → {target}.')
        return True

    def _selection_changed(self):
        if self._changing:
            return
        item = next((item for item in self.scene.selectedItems() if isinstance(item, _Node)), None)
        if item is self.selected:
            return
        if not self._apply_form():
            self._changing = True
            if item:
                item.setSelected(False)
            if self.selected:
                self.selected.setSelected(True)
            self._changing = False
            return
        self.selected = item
        if item is None:
            self.node_title.setText('Select a node'); self.entry.hide()
            self.node_description.setText('Select a card to inspect its properties.')
            self.node_scope.clear()
            self._clear_form()
            return
        data = item.data
        self.node_title.setText(_node_title(data))
        self._changing = True; self.entry.setChecked(self.graph.get('start') == data['id']); self._changing = False
        self.entry.setVisible(self.mode == 'workflow'); self.entry.setEnabled(self.can_rewire)
        description = data.get('description', '')
        if data['kind'] == 'stage':
            values = data.get('attributes', {})
            declared = data.get('attribute_schema', {})
            schema = declared if 'properties' in declared else {'type': 'object', 'properties': declared,
                                                               'required': list(values)}
        elif data['kind'] == 'branch':
            values = data.get('condition', {})
            schema = {'properties': {
                'source': {'enum': [n['id'] for n in self.graph['nodes'] if n['kind'] == 'operation'],
                           'description': 'Operation receipt to compare. The operation must run before this branch.'},
                'pointer': {'type': 'string', 'description': 'JSON pointer into that receipt, such as /result/ok.'},
                'operator': {'enum': ['equals', 'not_equals', 'exists', 'truthy']},
                'value': {'format': 'json', 'description': 'Comparison value as JSON; needed for equals/not equals.'}},
                'required': ['source', 'pointer', 'operator']}
            description = description or 'Select the next path by inspecting a saved operation result.'
        elif data['kind'] == 'operation':
            from .workspace_registry import operation_schema, WORKSPACE_REGISTRY
            values = data.get('parameters', {})
            operation = values.get('operation', '')
            try:
                schema = operation_schema(operation)
            except (KeyError, ValueError):
                schema = {'properties': {}, 'required': list(values)}
            description = description or WORKSPACE_REGISTRY.get(operation, {}).get('purpose', '')
        else:
            values = {'description': data.get('description', '')}
            schema = {'properties': {'description': {'type': 'string', 'description': 'Explain why this checkpoint exists.'}},
                      'required': ['description']}
            description = description or 'Save a durable cursor and yield control. Continuing resumes after this checkpoint.'
        self.node_description.setText(description)
        category = node_category(data)
        if self.readonly:
            scope = 'Read-only snapshot.'
        elif self.mode == 'profile':
            scope = 'Core flow · fixed application code. '
            editable = any(not (rule.get('readonly') or rule.get('readOnly')) for rule in schema.get('properties', {}).values())
            scope += ('Edit declared settings below.' if editable else 'No settings are editable on this stage.')
            if self._definition.get('id') == 'core-harness':
                scope += ' Stage prompts & schemas opens its related templates.'
        else:
            scope = _label(category) + ' · editable workflow block and connections.'
        self.node_scope.setText(scope)
        self.node_scope.setStyleSheet(f'color:{COLORS[category]};')
        self._clear_form()
        if data['kind'] == 'operation' and values.get('operation') in {'research', 'market_research', 'controller_task'}:
            from .phase_workflow_ui import PayloadForm
            try:
                self.form = PayloadForm(values['operation'], values, readonly=self.readonly)
            except (ValueError, TypeError, KeyError):
                self.form = _ValueForm(schema, values, readonly=self.readonly)
        else:
            self.form = _ValueForm(schema, values, readonly=self.readonly, declared_only=self.mode == 'profile')
        self.details_layout.addWidget(self.form)
        if data['kind'] == 'operation':
            from .phase_workflow_ui import BindingEditor
            from .harness_bindings import payload_binding_names
            names = [key for key in schema.get('properties', {}) if key != 'operation']
            nested = payload_binding_names(values)
            self.bindings_form = BindingEditor(data.get('bindings', {}),
                names + nested,
                [row['id'] for row in self.graph['nodes'] if row['kind'] == 'operation' and row['id'] != data['id']],
                readonly=self.readonly)
            if nested:
                self.bindings_form.table.setToolTip(
                    'Use Value for typed payload fields. Keep the mode fixed. '
                    'Fresh controller sources and tasks come from run inputs; collect IDs can link an earlier receipt.'
                    if operation == 'controller_task' else
                    'Use Value for individual payload fields. Keep the mode fixed. '
                    'A whole payload or ranking policy can only come from a run input.')
            self.details_layout.addWidget(self.bindings_form)
            if values.get('operation') == 'controller_task' and hasattr(self.form, 'mode'):
                self.form.mode.currentIndexChanged.connect(self._controller_mode_changed)
        if data['id'] == 'visual' and 'visual_trial_workflow' in self.form.fields:
            self.form.fields['visual_trial_workflow'][0].currentIndexChanged.connect(self._update_workflow_scope)
        self._update_workflow_scope()
        # Initial selection is deferred until the pane has a viewport width.
        # Apply its height-for-width immediately, before the first paint/capture.
        self.details_layout.activate()

    def _controller_mode_changed(self, *_):
        from .harness_bindings import payload_binding_names
        if self.selected is None or self.form is None or self.bindings_form is None:
            return
        try:
            parameters = {'operation': 'controller_task', **self.form.values()}
        except (ValueError, TypeError):
            return
        self.bindings_form.set_parameter_names(['payload', *payload_binding_names(parameters)])

    def _apply_form(self):
        if self.selected is None or self.form is None or self.readonly:
            return True
        try:
            values = self.form.values()
            bindings = self.bindings_form.values() if self.bindings_form is not None else {}
            data = self.selected.data
            if data['kind'] == 'stage':
                data['attributes'] = values
            elif data['kind'] == 'branch':
                data['condition'] = values
            elif data['kind'] == 'operation':
                data['parameters'] = {'operation': data['parameters']['operation'], **values}
                if bindings: data['bindings'] = bindings
                else: data.pop('bindings', None)
            elif values['description'] or 'description' in data:
                data['description'] = values['description']
            self.selected.update()
            self._update_workflow_scope()
            self.status.setText('Draft properties updated. No tool has run.')
            return True
        except (ValueError, TypeError) as exc:
            self.status.setText(str(exc)); return False

    def _set_start(self, checked):
        if checked and self.can_rewire and self.selected and not self._changing:
            self.graph['start'] = self.selected.data['id']
            for node in self.nodes.values():
                node.update()
        elif not checked and self.selected and not self._changing and self.graph.get('start') == self.selected.data['id']:
            self.entry.blockSignals(True); self.entry.setChecked(True); self.entry.blockSignals(False)

    def delete_selection(self):
        if not self.can_rewire or not self._apply_form():
            return
        selected = self.scene.selectedItems()
        nodes = {item.data['id'] for item in selected if isinstance(item, _Node)}
        edges = [item.data for item in selected if isinstance(item, _Edge)]
        self.graph['nodes'] = [row for row in self.graph['nodes'] if row['id'] not in nodes]
        self.graph['edges'] = [row for row in self.graph['edges'] if row['source'] not in nodes and row['target'] not in nodes and row not in edges]
        if self.graph.get('start') in nodes:
            self.graph['start'] = self.graph['nodes'][0]['id'] if self.graph['nodes'] else ''
        self._render_graph(); self.status.setText('Selection removed from this draft.')

    def arrange(self):
        if not self.nodes:
            return
        outgoing = {}
        for edge in self.graph['edges']:
            outgoing.setdefault(edge['source'], []).append(edge['target'])
        levels, queue = {}, [(self.graph.get('start', next(iter(self.nodes))), 0)]
        while queue:
            node, level = queue.pop(0)
            if node in levels or node not in self.nodes:
                continue
            levels[node] = level
            queue.extend((child, level+1) for child in outgoing.get(node, []))
        rows = {}
        for ident, item in self.nodes.items():
            col = levels.get(ident, 0); row = rows.get(col, 0); rows[col] = row+1
            item.setPos(col*320, row*185)
        self.fit_graph()

    def fit_graph(self):
        visible = [item for item in [*self.nodes.values(), *self.edges] if item.isVisible()]
        if visible:
            bounds = QRectF()
            for item in visible:
                bounds = bounds.united(item.sceneBoundingRect())
            self.canvas.fitInView(bounds.adjusted(-60, -55, 60, 55), Qt.AspectRatioMode.KeepAspectRatio)
            scale = self.canvas.transform().m11()
            if scale > 1.25:
                self.canvas.scale(1.25/scale, 1.25/scale)
        else:
            self.canvas.resetTransform(); self.canvas.centerOn(200, 150)

    def _initial_view(self):
        self.fit_graph()
        if self.embedded and self.nodes:
            scale = self.canvas.transform().m11()
            if scale < .65:
                self.canvas.scale(.65 / scale, .65 / scale)
            start = 'visual' if self.focus is not None and self.focus.currentData() == 'visual' else self.graph.get('start')
            item = self.nodes.get(start) or next(iter(self.nodes.values()))
            self.canvas.centerOn(item)
            item.setSelected(True)

    def _draft_definition(self):
        """Read the draft, including the current form, without changing the UI."""
        result = deepcopy(self._definition)
        result['title'] = self.title.text().strip()
        result['description'] = self.description.text()
        result['graph'] = deepcopy(self.graph)
        if self.selected is not None and self.form is not None and not self.readonly:
            values = self.form.values()
            data = next(node for node in result['graph']['nodes'] if node['id'] == self.selected.data['id'])
            if data['kind'] == 'stage':
                data['attributes'] = values
            elif data['kind'] == 'branch':
                data['condition'] = values
            elif data['kind'] == 'operation':
                data['parameters'] = {'operation': data['parameters']['operation'], **values}
                bindings = self.bindings_form.values() if self.bindings_form is not None else {}
                if bindings: data['bindings'] = bindings
                else: data.pop('bindings', None)
            elif values['description'] or 'description' in data:
                data['description'] = values['description']
        return result

    @property
    def dirty(self):
        if self.readonly:
            return False
        try:
            return self._draft_definition() != self._baseline
        except (ValueError, TypeError):
            # Invalid JSON or a half-entered number is still an unsaved edit.
            return True

    def definition(self):
        if not self._apply_form():
            raise ValueError(self.status.text())
        return self._draft_definition()

    def _load_definition(self, definition):
        self._definition = deepcopy(definition)
        self.graph = self._definition['graph']
        self.title.setText(self._definition.get('title', 'Workflow'))
        self.description.setText(self._definition.get('description', ''))
        self.description.setCursorPosition(0)
        self._render_graph()

    def mark_saved(self, definition=None):
        """Called only after the owner confirms persistence succeeded."""
        self._load_definition(self.definition() if definition is None else definition)
        self._baseline = self._draft_definition()
        self.status.setText('Saved. New edits remain drafts until saved again.')

    def reset_draft(self):
        self._load_definition(self._baseline)
        self.status.setText('Draft reset to the last saved definition.')
        self._initial_view()

    def reject(self):
        # Escape must not close an editor that lives inside the Kanban pane.
        if not self.embedded:
            super().reject()

    def accept(self):
        try:
            result = self.definition()
            if not result['title']:
                raise ValueError('Give this workflow a title.')
            if self.mode == 'workflow':
                from .harness_store import validate_workflow
                result['graph'] = validate_workflow(result['graph'])
            if not self.embedded:
                self._definition = result; self.graph = result['graph']
        except (ValueError, TypeError, KeyError) as exc:
            self.status.setText(str(exc)); return
        if self.embedded:
            self.status.setText('Validated draft submitted for saving.')
            self.saved.emit(deepcopy(result))
        else:
            super().accept()
