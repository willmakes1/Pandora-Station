"""Local, read-only navigation for the source currently shown in Code."""
from __future__ import annotations

from bisect import bisect_right
from html import escape
from io import StringIO
from pathlib import PurePosixPath
import re
from time import monotonic
from typing import NamedTuple

from PyQt6.QtCore import Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import (QHeaderView, QHBoxLayout, QLabel, QLineEdit, QSizePolicy,
                             QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget)


class Symbol(NamedTuple):
    name: str
    kind: str
    line: int
    column: int


# This intentionally tolerates half-written files. No language server, compiler,
# imports from the selected file, or extra reads against the guest are involved.
_SCRIPT = {'py', 'pyw', 'pyi', 'gd'}
_WEB = {'js', 'mjs', 'cjs', 'jsx', 'ts', 'tsx'}
_BRACES = _WEB | {'c', 'cc', 'cpp', 'cxx', 'h', 'hpp', 'hxx', 'cs', 'java', 'gdshader', 'glsl'}
_TAGS = {
    'Class': ('C', '#c4adff'), 'Function': ('fn', '#85cdff'), 'Signal': ('S', '#efbd7f'),
    'Type': ('T', '#c4adff'), 'Node': ('N', '#82e0bd'), 'Section': ('#', '#82e0bd'),
}
_SCRIPT_DECL = re.compile(r'^\s*(?:(?:async|static)\s+)?(class_name|class|def|func|signal|enum)\s+([^\W\d]\w*)')
_WEB_DECL = re.compile(
    r'^(?:(?:export|default|declare|abstract|async)\s+)*(function|interface|class|type|enum)\b(?:\s*\*)?\s*([\w$]+)')
_ARROW = re.compile(r'^(?:export\s+)?(?:var|const|let)\s+([\w$]+)\s*(?::[^=]*)?=\s*(?:async\s+)?'
                    r'(?:function\b|(?:\([^)]*\)|[\w$]+)\s*=>)')
_TYPE = re.compile(r'^(?:(?:public|private|protected|abstract|static|sealed)\s+)*'
                   r'(class|struct|interface|namespace|enum(?:\s+class)?)\s+([\w$]+)')
_FUNCTION = re.compile(r'(?<![~$:\w])([~$:\w]+)$')
_NODE = re.compile(r'^\s*\[node\s+name="([^"]+)"')
_HEADING = re.compile(r'^\s*#{1,6}\s+(\S.*)$')
_SECTION = re.compile(r'^\s*\[([\w./ -]+)\]')
_REJECT = re.compile(r'^(?:return|else|if|while|for|switch|catch|break|continue|throw|new|delete|'
                     r'using|case|sizeof|await|do|try|yield|super|assert|static_assert)\b')

_QUOTED = r'''"(?:\\.|[^"\\])*"?|'(?:\\.|[^'\\])*'?'''
_MARKERS = {
    'script': re.compile(r'''"""|''' + "'''|#|" + _QUOTED),
    'braces': re.compile(r'/\*|//|\x60|' + _QUOTED),
}


def _block_end(raw, end, markers):
    """Skip declarations inside block comments, docstrings and template text."""
    start = 0
    while True:
        if end:
            pos = raw.find(end, start)
            if pos < 0:
                return end
            start, end = pos + len(end), ''
        token = markers.search(raw, start)
        if not token or token.group() in ('#', '//'):
            return ''
        start = token.end()
        if token.group() in ('"""', "'''", '\x60', '/*'):
            end = '*/' if token.group() == '/*' else token.group()


def _declaration(raw, ext, number):
    def symbol(match, kind, offset=0):
        return Symbol(match.group(1), kind, number, offset + match.start(1) + 1)

    if ext in _SCRIPT:
        if match := _SCRIPT_DECL.match(raw):
            kind = {'class_name': 'Class', 'class': 'Class', 'signal': 'Signal', 'enum': 'Type'}
            return Symbol(match[2], kind.get(match[1], 'Function'), number, match.start(2) + 1)
    elif ext in _BRACES:
        line = raw.lstrip()
        offset = len(raw) - len(line)
        match = (_WEB_DECL if ext in _WEB else _TYPE).match(line)
        if match:
            kind = {'class': 'Class', 'function': 'Function'}.get(match[1], 'Type')
            return Symbol(match[2], kind, number, offset + match.start(2) + 1)
        if ext in _WEB and (match := _ARROW.match(line)):
            return symbol(match, 'Function', offset)
        # For brace languages, skip call sites, assignments and control flow.
        head, sep, tail = line.partition('(')
        if sep and not _REJECT.match(line) and not any(c in head for c in '=.#{};[]/\'"'):
            head = head.rstrip()
            match = _FUNCTION.search(head)
            if match and (match.start() or ('{' in tail and ')' in tail)):
                if not head[:match.start()].rstrip().endswith(('->', ':')):
                    return symbol(match, 'Function', offset)
    elif ext == 'tscn' and (match := _NODE.match(raw)):
        return symbol(match, 'Node')
    elif ext in ('md', 'markdown') and (match := _HEADING.match(raw.rstrip())):
        return symbol(match, 'Section')
    elif ext in ('ini', 'cfg', 'godot', 'toml') and (match := _SECTION.match(raw)):
        return symbol(match, 'Section')


def _scan(path, text):
    """Yield once per line so large files can be scanned across UI ticks."""
    ext = PurePosixPath(path).suffix[1:].lower()
    markers = _MARKERS.get('script' if ext in _SCRIPT else 'braces' if ext in _BRACES else '')
    if not markers and ext not in ('tscn', 'md', 'markdown', 'ini', 'cfg', 'godot', 'toml'):
        return
    end = ''
    for number, raw in enumerate(StringIO(text, newline=None), 1):
        # Bound work on minified bundles. These limits affect navigation only.
        if len(raw) > 4096:
            yield None
            continue
        inside = bool(end)
        if markers:
            end = _block_end(raw, end, markers)
        yield None if inside else _declaration(raw, ext, number)


class ProjectOutline(QWidget):
    """Debounced outline. Activation is explicit, cursor tracking is passive."""
    activated = pyqtSignal(int, int)
    MAX_SYMBOLS = 500

    def __init__(self, parent=None):
        super().__init__(parent)
        self._path, self._source, self._line = '', '', 1
        self._scan = None
        self._symbols, self._lines = [], []
        self._pending = False
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._refresh)
        self.setObjectName('projectOutline')
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self.setStyleSheet("""
            QWidget#projectOutline { background:#162332; }
            QTreeWidget#symbols { background:#131e2c; border:0; padding-right:6px; color:#dbe7f5; }
            QTreeWidget#symbols::item { padding:3px 0; }
            QLineEdit#filterSymbols { padding:2px 6px; background:#101b29; border-radius:4px; }
        """)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        row = QHBoxLayout()
        row.setSpacing(8)
        row.setContentsMargins(8, 5, 6, 5)
        self.title = QLabel('Outline')
        self.title.setProperty('role', 'title')
        self.title.setToolTip('Detected declarations in the current file. Select one to jump to it.')
        row.addWidget(self.title)
        self.filter = QLineEdit()
        self.filter.setObjectName('filterSymbols')
        self.filter.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.filter.setPlaceholderText('Filter…')
        self.filter.setAccessibleName('Filter symbols')
        self.filter.setToolTip('Filter by name. Enter jumps to the first match.')
        self.filter.setClearButtonEnabled(True)
        self.filter.textChanged.connect(self._filter)
        self.filter.returnPressed.connect(self._first_match)
        row.addWidget(self.filter, 1)
        layout.addLayout(row)
        self.tree = QTreeWidget()
        self.tree.setObjectName('symbols')
        self.tree.setAccessibleName('Current file symbols')
        self.tree.setHeaderLabels(['Kind', 'Name', 'Line'])
        self.tree.setHeaderHidden(True)
        self.tree.setUniformRowHeights(True)
        self.tree.setRootIsDecorated(False)
        self.tree.header().setStretchLastSection(False)
        self.tree.header().setMinimumSectionSize(16)
        self.tree.header().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.tree.header().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.tree.header().setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self.tree.itemClicked.connect(self._jump)
        self.tree.itemActivated.connect(self._jump)
        self.tree.hide()
        layout.addWidget(self.tree, 1)
        self.empty = QLabel('Select a source file')
        self.empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty.setProperty('role', 'sub')
        layout.addWidget(self.empty, 1)

    def set_source(self, path, text):
        """Accept a string or a lazy reader such as editor.toPlainText."""
        path = str(path or '')
        if not callable(text) and path == self._path and self._source == text:
            return
        if path != self._path:
            self.filter.clear()
            self._line = 1
            self.tree.clear()
        self._path, self._source = path, text
        if self._scan is not None:
            self._timer.stop()  # New document version starts on the normal debounce interval.
        self._scan = None
        self._pending = True
        self._schedule()

    def _schedule(self):
        if not self.isVisible() or self.width() < 1 or self.height() < 1:
            self._timer.stop()
        elif self._pending and not self._timer.isActive():
            self._timer.start(100)

    def showEvent(self, event):
        super().showEvent(event)
        self._schedule()
        self.set_line(self._line)

    def hideEvent(self, event):
        self._timer.stop()
        super().hideEvent(event)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._schedule()

    def _refresh(self):
        if self._scan is None:
            try:
                text = self._source() if callable(self._source) else self._source
            except RuntimeError:  # Editor closed between scheduling and painting.
                text = ''
            self._scan = _scan(self._path, text)
            self._symbols = []
        deadline = monotonic() + .005
        for symbol in self._scan:
            if symbol:
                if len(self._symbols) == self.MAX_SYMBOLS:
                    self.title.setText(f'First {self.MAX_SYMBOLS}')
                    break
                self._symbols.append(symbol)
            if monotonic() >= deadline:
                self._timer.start(5)
                return
        else:
            self.title.setText('Outline')
        self._scan = None
        self._pending = False
        self._lines = [item.line for item in self._symbols]
        self.tree.clear()
        rows = []
        for symbol in self._symbols:
            tag, color = _TAGS[symbol.kind]
            row = QTreeWidgetItem([tag, symbol.name, str(symbol.line)])
            row.setForeground(0, QColor(color))
            row.setForeground(2, QColor('#8faac5'))
            row.setTextAlignment(0, Qt.AlignmentFlag.AlignCenter)
            row.setData(0, Qt.ItemDataRole.UserRole, (symbol.line, symbol.column))
            row.setToolTip(0, symbol.kind)
            row.setToolTip(1, f'<qt>{symbol.kind} · {escape(symbol.name)} · line {symbol.line}</qt>')
            row.setTextAlignment(2, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            rows.append(row)
        self.tree.addTopLevelItems(rows)
        self._filter()

    def _filter(self):
        if self._pending:
            return
        query = self.filter.text().casefold()
        found = False
        for i, symbol in enumerate(self._symbols):
            match = query in symbol.name.casefold()
            self.tree.topLevelItem(i).setHidden(not match)
            found |= match
        self.empty.setText('Select a source file' if not self._path else
                           'No matching symbols' if query else 'No symbols found')
        self.empty.setVisible(not found)
        self.tree.setVisible(found)
        self.set_line(self._line)

    def set_line(self, line):
        self._line = line
        if self._pending or not self.isVisible():
            return
        index = bisect_right(self._lines, line) - 1
        item = self.tree.topLevelItem(index) if index >= 0 else None
        if item and item.isHidden():
            item = None
        if self.tree.currentItem() is not item:
            self.tree.setCurrentItem(item)

    def _first_match(self):
        for i in range(self.tree.topLevelItemCount()):
            row = self.tree.topLevelItem(i)
            if not row.isHidden():
                self._jump(row)
                return

    def _jump(self, item):
        if not self._pending and item:
            self.activated.emit(*item.data(0, Qt.ItemDataRole.UserRole))
