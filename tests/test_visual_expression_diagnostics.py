"""Measurement syntax stays strict; failures explain only the rejected field."""
import re

import pytest

from pandora import visual_expression
from pandora.visual_expression import MEASURE_EXPRESSION_GUIDANCE, parse_measure, parse_measure_field


@pytest.mark.parametrize('expr,expected_tokens,token_index,character_offset', [
    ('count', ['('], 1, 5),
    ('  count  a==b', ['('], 1, 9),
    ('count(a!=b', [')'], 5, 10),
    ('count(a b)', ['==', '!='], 3, 8),
])
def test_missing_syntax_identifies_expected_tokens_without_inventing_a_condition(
        expr, expected_tokens, token_index, character_offset):
    path = ('rehearsal', 2, 'measure', 'expr')
    with pytest.raises(ValueError) as failure:
        parse_measure_field(expr, path)
    detail = failure.value.diagnostic
    assert detail['category'] == 'schema_violation' and detail['phase'] == 'semantic'
    assert detail['validator'] == 'measure_expression'
    assert detail['path'] == list(path) and detail['pointer'] == '/rehearsal/2/measure/expr'
    assert detail['parser_message'] == 'Expected ' + ' or '.join(expected_tokens) + '.'
    assert str(failure.value) == f'Measure /rehearsal/2/measure/expr: {detail["parser_message"]}'
    assert detail['expected_tokens'] == expected_tokens
    assert detail['token_index'] == token_index and detail['character_offset'] == character_offset
    assert MEASURE_EXPRESSION_GUIDANCE in detail['row_guidance']
    assert 'do not invent a pixel condition' in detail['row_guidance']
    assert 'these examples do not select a test' in detail['row_guidance']


@pytest.mark.parametrize('expr,issue,token,index,offset', [
    ("count(mask=='#rrrrbbrr')", 'invalid_operand', 'mask', 2, 6),
    ("count(a=='#rrrrbbrr')", 'invalid_color', "'#rrrrbbrr'", 4, 9),
    ('  box(c==a)', 'invalid_operand', 'c', 2, 6),
    ('any(a==#123456)', 'invalid_operand', '#', 4, 7),
    ('all(a=="#12345")', 'invalid_color', '"#12345"', 4, 7),
    ("count(a=='123456')", 'invalid_color', "'123456'", 4, 9),
])
def test_operand_and_color_failures_identify_the_actual_token(expr, issue, token, index, offset):
    with pytest.raises(ValueError) as failure:
        parse_measure_field(expr, ('rehearsal', 'measure', 'expr'))
    detail = failure.value.diagnostic
    assert detail['pointer'] == '/rehearsal/measure/expr'
    assert detail['syntax_issue'] == issue and detail['received_token'] == token
    assert (detail['token_index'], detail['character_offset']) == (index, offset)
    if issue == 'invalid_operand':
        assert repr(token) in detail['parser_message']
        assert 'Only a or b name frames' in detail['parser_message']
    else:
        assert token in detail['parser_message']
        assert '6 or 8 hexadecimal digits (0-9, a-f)' in detail['parser_message']
    assert 'needs a function call' not in str(failure.value)
    assert 'expected_tokens' not in detail  # Do not propose a replacement color/test.


def test_expression_pointer_escapes_path_segments():
    with pytest.raises(ValueError) as failure:
        parse_measure_field('count', ('rehearsal/~', 0, 'expr'))
    assert failure.value.diagnostic['pointer'] == '/rehearsal~1~0/0/expr'


@pytest.mark.parametrize('expr,arity,plan', [
    ('count(a!=b)', 2, ('count', ('!=', 'a', 'b'))),
    ("box(a=='#000000')", 1, ('box', ('==', 'a', 0xff000000))),
    ('any("#00000000"==b)', 2, ('any', ('==', 0, 'b'))),
    ("count(a=='#A1b2C3')", 1, ('count', ('==', 'a', 0xffc3b2a1))),
    ('all((a==b) | ~(a!=b))', 2, ('all', ('|', ('==', 'a', 'b'), ('~', ('!=', 'a', 'b'))))),
    ('count(shift(a!=b,-1,+2) & a==a)', 2,
     ('count', ('&', ('shift', ('!=', 'a', 'b'), -1, 2), ('==', 'a', 'a')))),
])
def test_valid_grammar_retains_exact_plans_without_diagnostic_rescan(monkeypatch, expr, arity, plan):
    tokenizer = visual_expression._TOKEN
    class Tokens:
        findall = tokenizer.findall
        def finditer(self, value):
            pytest.fail('successful parsing must not rescan for diagnostics')
    monkeypatch.setattr(visual_expression, '_TOKEN', Tokens())
    assert parse_measure_field(expr, ('prediction', 'measure', 'expr')) == (arity, plan)


@pytest.mark.parametrize('expr', [
    'count', 'box', 'any', 'all', 'count()', 'count(mask)', 'count(a)', 'count a!=b',
    'count(a==#123456)', 'count(a!=b);', "all('#000000'=='#000000')", 'any(a==c)',
    'count(a==b and a==a)', 'count(a==b) any(a!=b)', 'count(' + '~' * 9 + 'a==b)',
])
def test_incomplete_or_non_grammar_expressions_are_still_rejected(expr):
    with pytest.raises(ValueError):
        parse_measure(expr)


def test_schema_and_compact_guidance_share_explicit_complete_calls():
    from pandora.decision_contract import _visual_contract
    from pandora.visual_inspection import INSPECTION_SCHEMA
    from pandora.visual_measurements import MEASURE_SCHEMA, REPLAY_SCHEMA

    for schema in (INSPECTION_SCHEMA, MEASURE_SCHEMA, REPLAY_SCHEMA):
        assert MEASURE_EXPRESSION_GUIDANCE in schema['properties']['expr']['description']
    _, prompt = _visual_contract((), (), False)
    assert MEASURE_EXPRESSION_GUIDANCE in prompt
    assert 'count|box|any|all(mask)' not in prompt
    examples = re.findall(r'`([^`]+)`', MEASURE_EXPRESSION_GUIDANCE)
    assert len(examples) >= 6
    assert {parse_measure(expr)[1][0] for expr in examples} == {'count', 'box', 'any', 'all'}
    assert any('shift(' in expr for expr in examples)
    assert any('#' in expr for expr in examples)
    for placeholder in ('count(mask)', 'shift(mask', '#rrggbb'):
        assert placeholder not in MEASURE_EXPRESSION_GUIDANCE
    assert 'Parentheses required' in MEASURE_EXPRESSION_GUIDANCE
    assert 'Frame operands are only a' in MEASURE_EXPRESSION_GUIDANCE
