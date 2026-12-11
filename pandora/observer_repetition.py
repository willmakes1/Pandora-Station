"""Conservative detection of exact, unproductive structured-output cycles.

This is not a length budget. Different records, repeated labels, numeric arrays
and ordinary short phrases are allowed. A match rejects the whole generation;
it never edits or accepts an incomplete JSON document.
"""
import hashlib
import json
import re


class RepetitionDetector:
    def __init__(self):
        self._text = ''
        self._stack = []
        self._in_string = self._escape = False
        self._last_record = None
        self._record_run = 0
        self._last_scan = 0

    @staticmethod
    def _diagnostic(kind, value, repetitions):
        return {'kind': kind, 'repetitions': repetitions, 'unit_characters': len(value),
                'unit_sha256': hashlib.sha256(value.encode('utf8')).hexdigest()}

    def feed(self, text):
        if not text:
            return None
        offset = len(self._text)
        self._text += text
        for index, char in enumerate(text, offset):
            if self._in_string:
                if self._escape:
                    self._escape = False
                elif char == '\\':
                    self._escape = True
                elif char == '"':
                    self._in_string = False
                continue
            if char == '"':
                self._in_string = True
            elif char in '{[':
                self._stack.append((char, index))
            elif char in '}]' and self._stack:
                opening, start = self._stack.pop()
                if (opening, char) != ('{', '}') or not self._stack or self._stack[-1][0] != '[':
                    continue
                try:
                    record = json.loads(self._text[start:index + 1])
                except (ValueError, RecursionError):
                    continue
                # Identical numeric geometry records can be intentional. Only
                # sufficiently descriptive objects count as repeated evidence.
                if (not isinstance(record, dict) or len(record) < 2
                        or sum(len(v) for v in record.values() if isinstance(v, str)) < 24):
                    self._last_record, self._record_run = None, 0
                    continue
                canonical = json.dumps(record, sort_keys=True, ensure_ascii=False, separators=(',', ':'))
                key = (len(self._stack), self._stack[-1][1], canonical)
                self._record_run = self._record_run + 1 if key == self._last_record else 1
                self._last_record = key
                if self._record_run >= 8:
                    return self._diagnostic('repeated_record', canonical, self._record_run)
        if len(self._text) - self._last_scan < 256:
            return None
        self._last_scan = len(self._text)
        # A bounded comparison window limits detection cost, not output length.
        tail = self._text[-16384:]
        anchor = tail[-48:]
        location = tail.rfind(anchor, max(0, len(tail) - 1072), len(tail) - 48)
        while location >= 0:
            period = len(tail) - 48 - location
            if 48 <= period <= 1024 and len(tail) >= period * 8:
                unit = tail[-period:]
                words = re.findall(r'[A-Za-z]{3,}', unit)
                if len(words) >= 8 and len(set(words)) >= 6 and tail[-period * 8:] == unit * 8:
                    return self._diagnostic('repeated_prose_cycle', unit, 8)
            location = tail.rfind(anchor, max(0, len(tail) - 1072), location)
        return None
