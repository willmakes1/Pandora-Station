"""Source navigation and a read-only project search over the workspace client."""
from __future__ import annotations

from bisect import bisect_right
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import PurePosixPath
import re
import sys

from PyQt6.QtCore import QEvent, QRect, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import (QColor, QFontDatabase, QKeySequence, QPainter, QShortcut,
                         QSyntaxHighlighter, QTextCursor, QTextDocument)
from PyQt6.QtWidgets import (QFrame, QHBoxLayout, QLabel, QLineEdit, QPlainTextEdit,
                             QToolButton, QWidget)

from .project_client import ProjectError


def search_project(client, project_path, query, *, manifest=None, limit=200, case_sensitive=False,
                   cancelled=None):
    """Search saved, editor-readable sources in a worker. Positions are 1-based.

    Each hit carries the digest actually read, so a later navigation can detect
    edits by another worker. No host path, shell command or guest code is used.
    """
    if not query or '\r' in query or '\n' in query:
        raise ValueError('Enter a single line of text to find.')
    if type(limit) is not int or limit < 1:
        raise ValueError('The search result count must be positive.')
    pattern = re.compile(re.escape(query), 0 if case_sensitive else re.IGNORECASE)
    matches = []
    result = dict(matches=matches, scanned=0, skipped=0, truncated=False, cancelled=False)
    stopped = getattr(cancelled, 'is_set', cancelled)
    if stopped and stopped():
        return dict(result, cancelled=True)
    if manifest is None:
        manifest = client.files(project_path)['project']['files']
    rows = manifest.values() if isinstance(manifest, dict) else manifest
    for row in rows:
        if stopped and stopped():
            return dict(result, cancelled=True)
        path = row['path']
        # Mirror ProjectClient.read's editor boundary. Large sources are
        # reported as skipped rather than searched through a truncated prefix.
        if row.get('bytes', 0) > 1024 * 1024:
            result['skipped'] += 1
            continue
        try:
            item = client.read(project_path, path)['file']
        except PermissionError:
            raise
        except (FileNotFoundError, ProjectError, ValueError):
            result['skipped'] += 1
            continue
        result['scanned'] += 1
        for number, line in enumerate(_normalize(item['content']).split('\n'), 1):
            if stopped and (number == 1 or number % 256 == 0) and stopped():
                return dict(result, cancelled=True)
            for hit in pattern.finditer(line):
                if len(matches) == limit:
                    return dict(result, truncated=True)
                start = max(0, hit.start() - 60)
                end = start + 180
                preview = ('…' if start else '') + line[start:end].strip() + ('…' if end < len(line) else '')
                matches.append(dict(path=path, line=number, column=hit.start() + 1,
                                    length=hit.end() - hit.start(), preview=preview, sha256=item['sha256']))
    return result


def _normalize(text):
    return text.replace('\r\n', '\n').replace('\r', '\n').replace('\u2029', '\n')


def _units(text):
    """QTextCursor and QSyntaxHighlighter use UTF-16 positions."""
    return len(text) if text.isascii() else len(text.encode('utf-16-le', 'surrogatepass')) // 2


def _changes(before, after):
    """Sorted spans (first, exclusive end, kind) in the new zero-based text."""
    if before == after:
        return []
    old, new = before.split('\n'), after.split('\n')
    first = 0
    while first < min(len(old), len(new)) and old[first] == new[first]:
        first += 1
    a, b = len(old), len(new)
    while a > first and b > first and old[a - 1] == new[b - 1]:
        a -= 1
        b -= 1
    # Limit quadratic comparisons on generated files. The common outer text
    # stays unmarked even for a large replacement. No document edits here.
    if (a - first) * (b - first) > 4_000_000:
        if a != b:
            return [(first, b, 'replace')]
        spans = []
        i = first
        while i < b:
            start = i
            while i < b and old[i] != new[i]:
                i += 1
            if i > start:
                spans.append((start, i, 'replace'))
            i += 1
        return spans
    spans = []
    for tag, _, _, start, end in SequenceMatcher(None, old[first:a], new[first:b]).get_opcodes():
        if tag == 'equal':
            continue
        if tag == 'delete':
            line = min(first + start, len(new) - 1)
            spans.append((line, line + 1, tag))
        else:
            spans.append((first + start, first + end, tag))
    return spans


_PALETTE = {
    'keyword': '#c7adff', 'constant': '#f7bf87', 'number': '#f7bf87',
    'call': '#86ceff', 'name': '#86ceff', 'string': '#81dfbd', 'comment': '#8b9fb8',
}
_MARKS = {'insert': '#63dfb6', 'replace': '#72c5ff', 'delete': '#fb9f96'}
_WORDS = {
    'script': 'and as assert async await break case class class_name const continue def elif else enum '
              'except export extends finally for from func global if import in is lambda match nonlocal '
              'not onready or pass raise return self signal static super try var while with yield',
    'c': 'abstract as async auto await bool break case catch char class const constexpr continue default '
         'delete do double else enum export extends extern final float fn for from function if implements '
         'import in inline int interface let long match mut namespace new of override private protected '
         'public ref return short signed sizeof static string struct switch template this throw try type '
         'typedef typename uint uniform union unsigned use using var virtual void while yield',
    'sql': 'select distinct from where insert into update delete create drop table join left right outer '
           'inner on as group by order desc asc limit offset having and or not is in values',
    'shell': 'case do done elif else esac export fi for function if in local return then until while',
}


@lru_cache(maxsize=12)
def _syntax(language):
    # Mutually exclusive string/escape branches avoid exponential retries on
    # incomplete lines. The first matching token owns its entire span.
    patterns = []
    if language in ('script', 'shell', 'data'):
        patterns.append(('comment', r'#.*' if language != 'data' else r'[#;].*'))
    if language == 'script':
        patterns += [('triple', r'"""|' + "'''"), ('name', r'@\w+')]
    if language in ('c', 'css', 'json'):
        patterns += [('block', r'/\*'), ('comment', r'//.*')]
    if language == 'html':
        patterns += [('block', r'<!--'), ('keyword', r'</?[\w:-]+'), ('name', r'\b[\w:-]+(?=\s*=)')]
    if language == 'sql':
        patterns += [('block', r'/\*'), ('comment', r'--.*')]
    if language in ('data', 'css'):
        patterns += [('name', r'^\s*\[[^\]]+\]|\b[\w.-]+(?=\s*[:=])')]
    if language == 'markdown':
        patterns += [('keyword', r'^#{1,6}\s+.*'), ('string', r'\x60[^\x60]+\x60'),
                     ('name', r'\[[^\]]+\]\([^)]+\)')]
    else:
        patterns += [('string', r'''"(?:\\.|[^"\\])*"?|'(?:\\.|[^'\\])*'?|\x60(?:\\.|[^\x60\\])*\x60?'''),
                     ('number', r'\b(?:0x[\da-fA-F]+|\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\b'),
                     ('constant', r'\b(?:true|false|True|False|None|null|nullptr|undefined|NULL)\b')]
    if language in _WORDS:
        patterns += [('keyword', r'\b(?:' + '|'.join(_WORDS[language].split()) + r')\b'),
                     ('call', r'\b[A-Za-z_]\w*(?=\s*\()')]
    return re.compile('|'.join(f'(?P<{name}>{expr})' for name, expr in patterns),
                      re.IGNORECASE if language == 'sql' else 0)


def _language(path):
    path = PurePosixPath(path or '')
    if path.name.lower() in ('cmakelists.txt', 'makefile'):
        return 'shell'
    extension = path.suffix.lower().lstrip('.')
    for name, kinds in (
        ('script', 'py pyw pyi gd'), ('c', 'c cc cpp cxx h hpp js jsx mjs ts tsx cs rs java go gdshader glsl'),
        ('data', 'cfg ini toml yaml yml godot tscn tres'), ('html', 'html htm xml svg'),
        ('css', 'css scss'), ('json', 'json jsonc'), ('markdown', 'md markdown'),
        ('shell', 'sh bash zsh ps1 cmake'), ('sql', 'sql'),
    ):
        if extension in kinds.split():
            return name
    return ''


class _Highlighter(QSyntaxHighlighter):
    _ends = ('', '*/', '-->', '"""', "'''")
    language = ''

    def highlightBlock(self, text):
        if not self.language or not text:
            self.setCurrentBlockState(max(0, self.previousBlockState()))
            return
        state, pos, units = max(0, self.previousBlockState()), 0, 0
        self.setCurrentBlockState(0)
        # Keep minified/generated single lines responsive; only color is omitted.
        if len(text) > 16384:
            if state and self._ends[state] not in text:
                self.setCurrentBlockState(state)
            return
        syntax = _syntax(self.language)
        while pos < len(text):
            if state:
                start = search = pos
            else:
                token = syntax.search(text, pos)
                if not token:
                    return
                start, end = token.span()
                kind = token.lastgroup
                search = end
                if kind == 'block':
                    state = 2 if self.language == 'html' else 1
                elif kind == 'triple':
                    state = self._ends.index(token.group())
            if state:
                kind = 'string' if state >= 3 else 'comment'
                stop = text.find(self._ends[state], search)
                if stop < 0:
                    end = len(text)
                    self.setCurrentBlockState(state)
                else:
                    end = stop + len(self._ends[state])
                    state = 0
            units += _units(text[pos:start])
            length = _units(text[start:end])
            self.setFormat(units, length, QColor(_PALETTE[kind]))
            units += length
            pos = end


class _Gutter(QWidget):
    def paintEvent(self, event):
        editor = self.parentWidget()
        painter = QPainter(self)
        painter.fillRect(event.rect(), QColor('#0d1623'))
        painter.setFont(editor.font())
        current = editor.textCursor().blockNumber()
        for number, y, height, kind in editor._visible_lines(event.rect()):
            if kind:
                painter.fillRect(0, y, 3, height, QColor(_MARKS[kind]))
            painter.setPen(QColor('#c4deff' if current == number else '#7e92ab'))
            painter.drawText(QRect(3, y, self.width() - 13, height),
                             Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, str(number + 1))
        painter.end()


class SourceEditor(QPlainTextEdit):
    """A plain-text editor. Decorations never enter the source or the undo stack."""
    collaborationRequested = pyqtSignal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName('sourceEditor')
        self.setAccessibleName('Shared source editor')
        font = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
        if 0 < font.pointSizeF() < 10:
            font.setPointSize(10)
        self.setFont(font)
        self.setLineWrapMode(self.LineWrapMode.NoWrap)
        self.setTabStopDistance(self.fontMetrics().horizontalAdvance(' ') * 4)
        self.setStyleSheet('''
            QPlainTextEdit#sourceEditor { background:#101925; color:#e2eaf5; border:1px solid #293c52;
                selection-background-color:#315b81; selection-color:white; }
            QFrame#sourceNavigation {background:#162438; border:0;}
            QFrame#sourceNavigation QLineEdit {background:#0f1926; color:#e2eaf5;
                padding:3px; border:1px solid #456481; border-radius:3px;}
            QFrame#sourceNavigation QLabel {color:#a6c8df;}
            QFrame#sourceNavigation QToolButton {background:#1e3249; color:#d9eafa; border:0;
                padding:3px 8px; border-radius:3px;}
            QFrame#sourceNavigation QToolButton:hover {background:#305579;}
        ''')
        self._gutter = _Gutter(self)
        self._gutter.setToolTip('Green · added   Blue · edited   Coral · deletion nearby')
        self._highlighter = _Highlighter(self.document())
        self._baseline = ''
        self._markers = []
        self._diff_timer = QTimer(self)
        self._diff_timer.setSingleShot(True)
        self._diff_timer.setInterval(220)
        self._diff_timer.timeout.connect(self._refresh_markers)
        self.textChanged.connect(self._diff_timer.start)
        self._make_navigation()
        self.blockCountChanged.connect(self._layout_panels)
        self.cursorPositionChanged.connect(self._gutter.update)
        self.updateRequest.connect(self._update_gutter)
        self._layout_panels()

    def set_source(self, path, text, previous=None):
        """Load a file and optionally compare against an earlier revision."""
        self._nav.hide()
        self._highlighter.language = _language(path)
        self.setPlainText(text)
        self.set_baseline(text if previous is None else previous)
        self._layout_panels()

    def set_baseline(self, text):
        self._baseline = _normalize(text)
        self._refresh_markers()

    def _refresh_markers(self):
        self._diff_timer.stop()
        self._markers = _changes(self._baseline, self.toPlainText())
        self._gutter.update()
        self.viewport().update()

    def _layout_panels(self):
        width = max(2, len(str(self.blockCount()))) * self.fontMetrics().horizontalAdvance('9') + 20
        height = self._nav.sizeHint().height() if not self._nav.isHidden() else 0
        if self.viewportMargins().left() != width or self.viewportMargins().top() != height:
            self.setViewportMargins(width, height, 0, 0)
        frame = self.frameWidth()
        self._nav.setGeometry(frame, frame, max(0, self.width() - 2 * frame), height)
        self._gutter.setGeometry(frame, frame + height, width, self.viewport().height())

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, '_nav'):
            self._layout_panels()

    def changeEvent(self, event):
        super().changeEvent(event)
        if event.type() == QEvent.Type.FontChange and hasattr(self, '_nav'):
            self.setTabStopDistance(self.fontMetrics().horizontalAdvance(' ') * 4)
            self._layout_panels()

    def _update_gutter(self, rect, dy):
        if dy:
            self._gutter.scroll(0, dy)
        else:
            self._gutter.update(0, rect.y(), self._gutter.width(), rect.height())

    def _visible_lines(self, rect):
        block = self.firstVisibleBlock()
        top = self.blockBoundingGeometry(block).translated(self.contentOffset()).top()
        while block.isValid() and top <= rect.bottom():
            height = self.blockBoundingRect(block).height()
            if block.isVisible() and top + height >= rect.top():
                number = block.blockNumber()
                i = bisect_right(self._markers, (number + 1,)) - 1
                kind = self._markers[i][2] if i >= 0 and number < self._markers[i][1] else None
                yield number, round(top), round(height), kind
            top += height
            block = block.next()

    def paintEvent(self, event):
        super().paintEvent(event)
        if not self._markers:
            return
        painter = QPainter(self.viewport())
        for _, y, height, kind in self._visible_lines(event.rect()):
            if kind:
                tint = QColor(_MARKS[kind])
                tint.setAlpha(19)
                painter.fillRect(0, y, self.viewport().width(), height, tint)
        painter.end()

    def go_to_line(self, line, column=1, length=0):
        block = self.document().findBlockByNumber(max(1, min(line, self.blockCount())) - 1)
        start = max(0, column - 1)
        text = block.text()
        cursor = QTextCursor(block)
        cursor.setPosition(block.position() + _units(text[:start]))
        if length > 0:
            cursor.setPosition(block.position() + _units(text[:start + length]), QTextCursor.MoveMode.KeepAnchor)
        self.setTextCursor(cursor)
        self.centerCursor()
        self.setFocus()

    def selection_info(self):
        cursor = self.textCursor()
        start, end = cursor.selectionStart(), cursor.selectionEnd()
        return dict(text=cursor.selectedText().replace('\u2029', '\n'),
                    start_line=self.document().findBlock(start).blockNumber() + 1,
                    end_line=self.document().findBlock(max(start, end - 1)).blockNumber() + 1)

    def contextMenuEvent(self, event):
        menu = self.createStandardContextMenu()
        menu.setStyleSheet('QMenu {background:#162438; color:#e2eaf5; border:1px solid #39516a;}'
                           'QMenu::item {padding:6px 18px;} QMenu::item:selected {background:#305579;}'
                           'QMenu::item:disabled {color:#7789a0;}')
        if self.textCursor().hasSelection() and self.receivers(self.collaborationRequested):
            menu.addSeparator()
            for action, title in (('explain', 'Explain selection'), ('review', 'Review selection'),
                                  ('edit', 'Request a change…')):
                menu.addAction(title).triggered.connect(
                    lambda checked=False, key=action: self.collaborationRequested.emit(key))
        menu.addSeparator()
        if self.receivers(self.collaborationRequested):
            menu.addAction('Show changes').triggered.connect(lambda: self.collaborationRequested.emit('changes'))
        menu.addAction('Find in file…').triggered.connect(self.show_find)
        menu.addAction('Go to line…').triggered.connect(self.show_go_to_line)
        menu.exec(event.globalPos())
        menu.deleteLater()

    def _make_navigation(self):
        self._nav = QFrame(self)
        self._nav.setObjectName('sourceNavigation')
        self._nav.hide()
        layout = QHBoxLayout(self._nav)
        layout.setContentsMargins(5, 4, 5, 4)
        layout.setSpacing(4)
        self._input = QLineEdit()
        self._input.setMinimumWidth(40)
        self._input.installEventFilter(self)
        self._input.textEdited.connect(self._input_changed)
        layout.addWidget(self._input, 1)
        self._hint = QLabel()
        layout.addWidget(self._hint)
        def button(label, tooltip, callback):
            item = QToolButton()
            item.setText(label)
            item.setToolTip(tooltip)
            item.setAccessibleName(tooltip)
            item.clicked.connect(callback)
            layout.addWidget(item)
            return item
        self._prev = button('↑', 'Previous match', lambda: self._find(backward=True))
        self._next = button('↓', 'Next match', self._submit)
        button('×', 'Close navigation', self._close_nav)
        self._goto = False
        self._query = ''
        for key, action in (
            (QKeySequence.StandardKey.Find, self.show_find),
            (QKeySequence.StandardKey.FindNext, self._find),
            (QKeySequence.StandardKey.FindPrevious, lambda: self._find(backward=True)),
            ('Meta+G' if sys.platform == 'darwin' else 'Ctrl+G', self.show_go_to_line),
        ):
            shortcut = QShortcut(QKeySequence(key), self)
            shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
            shortcut.activated.connect(action)

    def _show_nav(self, goto):
        self._goto = goto
        self._hint.clear()
        self._prev.setVisible(not goto)
        self._next.setText('Go' if goto else '↓')
        self._next.setToolTip('Go to line' if goto else 'Next match')
        self._next.setAccessibleName(self._next.toolTip())
        title = f'Line 1–{self.blockCount()}' if goto else 'Find in file'
        self._input.setPlaceholderText(title)
        self._input.setAccessibleName(title)
        self._input.setText('' if goto else self._query)
        self._nav.show()
        self._layout_panels()
        self._input.selectAll()
        self._input.setFocus()

    def show_find(self):
        selected = self.textCursor().selectedText()
        if selected and '\u2029' not in selected and _units(selected) <= self._input.maxLength():
            self._query = selected
        self._show_nav(False)

    def show_go_to_line(self):
        self._show_nav(True)

    def _close_nav(self):
        self._nav.hide()
        self._layout_panels()
        self.setFocus()

    def _submit(self):
        if self._goto:
            text = self._input.text().strip()
            if text.isdecimal() and len(text) <= 10 and 1 <= int(text) <= self.blockCount():
                self._close_nav()
                self.go_to_line(int(text))
            else:
                self._hint.setText(f'1–{self.blockCount()}')
            return
        self._find()

    def _input_changed(self, text):
        self._hint.clear()
        if not self._goto:
            self._query = text
            if text:
                self._find(incremental=True)

    def _find(self, *, backward=False, incremental=False):
        if not self._query or self._goto and not self._nav.isHidden():
            self.show_find()
            return
        cursor = self.textCursor()
        position = cursor.selectionStart() if backward or incremental else cursor.selectionEnd()
        flags = QTextDocument.FindFlag.FindBackward if backward else QTextDocument.FindFlag(0)
        match = self.document().find(self._query, position, flags)
        wrapped = match.isNull()
        if wrapped:
            position = self.document().characterCount() - 1 if backward else 0
            match = self.document().find(self._query, position, flags)
        if match.isNull():
            if self._nav.isHidden():
                self.show_find()
            self._hint.setText('No match')
            return
        self._hint.setText('Wrapped' if wrapped else '')
        self.setTextCursor(match)
        self.ensureCursorVisible()

    def eventFilter(self, obj, event):
        if event.type() == QEvent.Type.KeyPress and obj is getattr(self, '_input', None):
            if event.key() == Qt.Key.Key_Escape:
                self._close_nav()
                return True
            if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
                if not self._goto and event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
                    self._find(backward=True)
                else:
                    self._submit()
                return True
        return super().eventFilter(obj, event)
