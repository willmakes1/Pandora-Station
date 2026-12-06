"""Observe stalled Python source generation without limiting productive output.

This is deliberately narrow: only verified tool source strings, and only long
runs of identical executable call statements (or short cycles of statements).
It neither rewrites code nor inspects reasoning, prose, comments or quoted data.
All observation buffers are bounded; exceeding one disables observation, not
generation. The full received output remains the generation tracker's concern.
"""
from collections import deque
import ast


class SourceRepetitionGuard:
    MIN_LINES = 48
    MIN_CYCLES = 8
    MIN_CHARACTERS = 1536
    MAX_PERIOD = 8
    MAX_HEADER = 16384
    MAX_HEADER_STRINGS = 32
    MAX_LINE = 4096
    OPERATIONS = frozenset({'write', 'append', 'edit', 'replace_lines',
                            'execute_code', 'replace_lines_and_run'})

    def __init__(self, context):
        self.operation = context.get('operation')
        foreground = (context.get('phase') == 'arguments' and context.get('action') == 'mini_task'
                      and self.operation in self.OPERATIONS)
        idle = (context.get('phase') in {'idle_planning', 'idle_agenda_arguments', 'idle_capability_planning'}
                and context.get('action') in (None, 'mini_task')
                and (self.operation is None or self.operation in self.OPERATIONS))
        self.disabled = not (foreground or idle)
        self.header = []
        self.header_strings = 0
        self.in_string = False
        self.escape = False
        self.unicode = None
        self.active = False
        self.source_field = None
        self.line = []
        self.quote = None
        self.brackets = 0
        self.continuation = False
        self.recent = deque(maxlen=self.MAX_PERIOD)
        self.matches = [0] * (self.MAX_PERIOD + 1)

    def feed(self, chunk, cancel=None):
        if self.disabled:
            return None
        for index, char in enumerate(chunk):
            if index % 256 == 0 and cancel is not None and cancel.is_set():
                return None
            if self.active:
                finding = self._source_character(char)
                if finding:
                    return finding
            else:
                self._header_character(char)
            if self.disabled:
                break
        return None

    def _header_character(self, char):
        # Strict prefix parsing is done only at a bounded number of string
        # openings, never again after entering source. Even unusually ordered
        # or huge headers cannot make per-token work grow with output length.
        self.header.append(char)
        if len(self.header) > self.MAX_HEADER:
            self.disabled = True
            return
        if self.in_string:
            if self.escape:
                self.escape = False
            elif char == '\\':
                self.escape = True
            elif char == '"':
                self.in_string = False
        elif char == '"':
            self.header_strings += 1
            if self.header_strings > self.MAX_HEADER_STRINGS:
                self.disabled = True
                return
            from .generation_recovery import partial_fields
            header = ''.join(self.header)
            # Ollama's structured stream is bare JSON; its outer adapter adds
            # [tool] only after completion. This is observation-only framing:
            # the tracker always preserves the exact actual received bytes.
            fields = partial_fields('[tool]' + header if header.lstrip().startswith('{') else header,
                                    self.operation)
            if (fields.get('code_prefix') == '' and fields.get('field_complete') is False
                    and str(fields.get('path', '')).lower().endswith('.py')):
                self.active = True
                self.operation = fields['operation']
                self.source_field = fields['source_field']
                self.header.clear()
            else:
                self.in_string = True

    def _source_character(self, char):
        if self.unicode is not None:
            if char not in '0123456789abcdefABCDEF':
                self.disabled = True
                return None
            self.unicode += char
            if len(self.unicode) < 4:
                return None
            decoded = chr(int(self.unicode, 16))
            self.unicode = None
            # Surrogates are irrelevant to matching ordinary Python calls.
            # Leave their validation to the actual JSON/tool parser.
            if 0xD800 <= ord(decoded) <= 0xDFFF:
                self.disabled = True
                return None
            return self._decoded_character(decoded)
        if self.escape:
            self.escape = False
            if char == 'u':
                self.unicode = ''
                return None
            escapes = {'"': '"', '\\': '\\', '/': '/', 'b': '\b', 'f': '\f',
                       'n': '\n', 'r': '\r', 't': '\t'}
            if char not in escapes:
                self.disabled = True
                return None
            return self._decoded_character(escapes[char])
        if char == '\\':
            self.escape = True
        elif char == '"':
            self.disabled = True
            return self._decoded_character('\n') if self.line else None
        elif ord(char) < 32:
            self.disabled = True
        else:
            return self._decoded_character(char)
        return None

    def _decoded_character(self, char):
        if char != '\n':
            self.line.append(char)
            if len(self.line) > self.MAX_LINE:
                self.disabled = True
                self.line.clear()
            return None
        line = ''.join(self.line).rstrip('\r')
        self.line.clear()
        eligible = self._ordinary_statement(line)
        if not eligible:
            self.recent.clear()
            self.matches = [0] * (self.MAX_PERIOD + 1)
            return None
        for period in range(1, self.MAX_PERIOD + 1):
            if len(self.recent) >= period and line == self.recent[-period]:
                self.matches[period] += 1
            else:
                self.matches[period] = 0
            cycles = 1 + self.matches[period] // period
            repeated_lines = cycles * period
            if repeated_lines < self.MIN_LINES or cycles < self.MIN_CYCLES:
                continue
            pattern_characters = sum(len(value) + 1 for value in list(self.recent)[-period:])
            characters = pattern_characters * cycles
            if characters >= self.MIN_CHARACTERS:
                return {'agent_repetition_rule': 'exact_python_statement_cycle',
                        'agent_repetition_source_field': self.source_field,
                        'agent_repetition_pattern_lines': period,
                        'agent_repetition_cycles': cycles,
                        'agent_repetition_repeated_lines': repeated_lines,
                        'agent_repetition_source_characters': characters,
                        'agent_repetition_min_lines': self.MIN_LINES,
                        'agent_repetition_min_cycles': self.MIN_CYCLES,
                        'agent_repetition_min_characters': self.MIN_CHARACTERS}
        self.recent.append(line)
        return None

    def _ordinary_statement(self, line):
        # Keep Python string/bracket state across physical lines. A repeated
        # example inside a docstring or multiline data literal is not code.
        eligible = self.quote is None and self.brackets == 0 and not self.continuation
        index = 0
        while index < len(line):
            char = line[index]
            if self.quote is not None:
                if char == '\\':
                    index += 2
                    continue
                if line.startswith(self.quote, index):
                    index += len(self.quote)
                    self.quote = None
                    continue
            elif char == '#':
                break
            elif char in "\"'":
                self.quote = char * 3 if line.startswith(char * 3, index) else char
                index += len(self.quote)
                continue
            elif char in '([{':
                self.brackets += 1
            elif char in ')]}':
                self.brackets = max(0, self.brackets - 1)
            index += 1
        self.continuation = self.quote is None and line.rstrip().endswith('\\')
        if not eligible or self.quote is not None or self.brackets or self.continuation:
            return False
        try:
            body = ast.parse(line.lstrip()).body
        except (SyntaxError, ValueError, RecursionError):
            return False
        if len(body) != 1 or not isinstance(body[0], (ast.Expr, ast.Assign, ast.AnnAssign)):
            return False
        return isinstance(body[0].value, ast.Call)
