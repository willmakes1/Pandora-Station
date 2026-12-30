"""A bounded mask grammar over one or two equally sized public RGBA arrays.

Comparisons bind first, then ~, &, |. The only result is a single reduction.
Parsing builds literal tuples without accessing pixels or resolving host names.
"""
from __future__ import annotations

import re

from .vision_messages import MAX_EDGE


COLOR_EXAMPLE = "count(a=='#123456')"
MEASURE_EXPRESSION_GUIDANCE = (
    "Frame operands are only a (first frame) and b (second frame). "
    "Compare with == or !=; each comparison includes a frame. "
    "Colors are quoted '#' plus exactly 6 or 8 hexadecimal digits (0-9, a-f). "
    "Syntax examples only: `count(a!=b)`, `box(a==a)`, `any(a==a)`, `all(a==a)`, "
    "`count(a=='#123456')`, `count(a=='#12345678')`, `count(shift(a!=b,1,-1))`. "
    "Parentheses required. Combine conditions with ~ & | and parentheses. "
    "Choose the condition from evidence; these examples do not select a test.")


def parse_measure_field(expr, path):
    """Keep the precise field and bounded token diagnostic in the correction receipt."""
    try:
        return parse_measure(expr)
    except ValueError as exc:
        from .structured_response import json_pointer
        pointer, parser_message = json_pointer(path), str(exc)
        exc.diagnostic = {**getattr(exc, 'diagnostic', {}),
            'category': 'schema_violation', 'phase': 'semantic', 'validator': 'measure_expression',
            'path': list(path), 'pointer': pointer, 'parser_message': parser_message,
            'row_guidance': MEASURE_EXPRESSION_GUIDANCE +
                ' Preserve the intended test; do not invent a pixel condition or substitute a different measurement.'}
        exc.args = (f'Measure {pointer}: {parser_message}',)
        raise


# The final alternative captures every unrecognized character for rejection.
_TOKEN = re.compile(r"""[a-z]+|[+-]?[0-9]+|==|!=|'[^']*'|"[^"]*"|[^ \t\r\n]""")


def parse_measure(expr):
    """Return the required frame count and a validated (reduction, mask) pair."""
    if type(expr) is not str or not 1 <= len(expr) <= 256 or not expr.isascii():
        raise ValueError('Measure expr requires 1-256 ASCII characters.')
    tokens = _TOKEN.findall(expr)
    token_count = len(tokens)
    if token_count > 64:
        raise ValueError('Measure expr exceeds 64 tokens.')
    arity = 2 if 'b' in tokens else 1
    tokens.reverse()

    def accept(token):
        if tokens and tokens[-1] == token:
            tokens.pop()
            return True
        return False

    def failure(message, *, index=None, **detail):
        # Rescan only on failure. Successful parsing keeps its bounded token list.
        index = token_count - len(tokens) if index is None else index
        offset = next((match.start() for i, match in enumerate(_TOKEN.finditer(expr)) if i == index), len(expr))
        error = ValueError(message)
        error.diagnostic = {'token_index': index, 'character_offset': offset, **detail}
        return error

    def take(*choices):
        if not tokens or (choices and tokens[-1] not in choices):
            raise failure('Expected ' + (' or '.join(choices) if choices else 'a measurement operand') + '.',
                          **({'expected_tokens': list(choices)} if choices else {}))
        return tokens.pop()

    def operand():
        index = token_count - len(tokens)
        token = take()
        if token in ('a', 'b'):
            return token
        if len(token) < 2 or token[0] not in "'\"" or token[-1] != token[0]:
            raise failure(f'Invalid measurement operand {token!r}. Only a or b name frames; '
                          'hexadecimal color literals must be quoted.', index=index,
                          syntax_issue='invalid_operand', received_token=token)
        if not re.fullmatch(r'#[0-9a-fA-F]{6}(?:[0-9a-fA-F]{2})?', token[1:-1]):
            raise failure(f'Invalid measurement color {token}. Use a quoted # followed by exactly '
                          '6 or 8 hexadecimal digits (0-9, a-f).', index=index,
                          syntax_issue='invalid_color', received_token=token)
        rgba = bytes.fromhex(token[2:-1])
        return int.from_bytes(rgba if len(rgba) == 4 else rgba + b'\xff', 'little')

    def displacement():
        take(',')
        value = take()
        if not re.fullmatch(r'[+-]?[0-9]+', value) or abs(int(value)) > MAX_EDGE:
            raise ValueError(f'Shift requires integer dx and dy from {-MAX_EDGE} to {MAX_EDGE}.')
        return int(value)

    def primary(depth):
        if depth > 8:
            raise ValueError('Measure expr exceeds 8 nesting levels.')
        if accept('~'):
            return '~', primary(depth + 1)
        if accept('shift'):
            take('(')
            node = 'shift', mask(depth + 1), displacement(), displacement()
            take(')')
            return node
        if accept('('):
            node = mask(depth + 1)
            take(')')
            return node
        left, op, right = operand(), take('==', '!='), operand()
        if type(left) is int and type(right) is int:
            raise ValueError('Each comparison must include a frame.')
        return op, left, right

    def conjunction(depth):
        node = primary(depth)
        while accept('&'):
            node = '&', node, primary(depth)
        return node

    def mask(depth):
        node = conjunction(depth)
        while accept('|'):
            node = '|', node, conjunction(depth)
        return node

    reduction = take('count', 'box', 'any', 'all')
    take('(')
    tree = mask(0)
    take(')')
    if tokens:
        raise ValueError('Expected only one measurement.')
    return arity, (reduction, tree)


def measure(plan, frames, x, y):
    """Apply an already parsed plan to the cropped arrays, keeping global coordinates."""
    import numpy as np
    from .visual_changes import _box

    def pixels(value):
        return value if type(value) is int else frames[0 if value == 'a' else 1]

    def mask(node):
        op = node[0]
        if op in ('==', '!='):
            left, right = pixels(node[1]), pixels(node[2])
            return left == right if op == '==' else left != right
        a = mask(node[1])
        if op == '~':
            return ~a
        if op == 'shift':
            dx, dy = node[2:]
            h, w = a.shape
            result = np.zeros_like(a)
            if abs(dx) < w and abs(dy) < h:
                left, top, right, bottom = max(-dx, 0), max(-dy, 0), max(dx, 0), max(dy, 0)
                result[bottom:h-top, right:w-left] = a[top:h-bottom, left:w-right]
            return result
        b = mask(node[2])
        return a & b if op == '&' else a | b

    reduction, tree = plan
    selected = mask(tree)
    if reduction == 'count':
        return int(np.count_nonzero(selected))
    if reduction == 'box':
        return list(_box(selected, x, y)) if selected.any() else None
    return bool(selected.any() if reduction == 'any' else selected.all())
