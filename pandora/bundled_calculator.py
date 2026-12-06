"""Reviewed exact-arithmetic skill; installed explicitly, never at startup.

Authored by Codex to address observed model arithmetic failures. No model code
was promoted. Results are data from the bounded VM, with no tool dispatch.
"""
import json


EXACT_CALCULATOR_CODE = r'''
// Exact rational arithmetic: no eval, host bindings, floats or side effects.
function run(context) {
    const input = context.input;
    if (input === null || typeof input !== "object" || Array.isArray(input) ||
        Object.keys(input).length !== 1 || typeof input.expression !== "string")
        throw new Error('input requires only expression: a string');
    const source = input.expression.trim();
    if (!source.length || source.length > 240)
        throw new Error('expression must contain 1 to 240 characters');
    const tokens = [];
    const scanner = /\s*([0-9]+(?:\.[0-9]+)?|\.[0-9]+|[()+\-*/])/y;
    let position = 0;
    while (position < source.length) {
        scanner.lastIndex = position;
        const match = scanner.exec(source);
        if (!match) throw new Error('Use decimal numbers, + - * / and parentheses only');
        tokens.push(match[1]); position = scanner.lastIndex;
        if (tokens.length > 128) throw new Error('expression exceeds 128 tokens');
    }
    const abs = x => x < 0n ? -x : x;
    function fraction(n, d) {
        if (d === 0n) throw new Error('division by zero');
        if (d < 0n) { n = -n; d = -d; }
        if (abs(n).toString().length > 256 || d.toString().length > 256)
            throw new Error('intermediate result exceeds 256 digits');
        let a = abs(n), b = d;
        while (b !== 0n) { const remainder = a % b; a = b; b = remainder; }
        return {n: n / a, d: d / a};
    }
    function number(token) {
        const parts = token.split('.'), whole = parts[0] || '0', decimal = parts[1] || '';
        if (whole.length > 30 || decimal.length > 18)
            throw new Error('number literals allow 30 whole and 18 fractional digits');
        return fraction(BigInt(whole + decimal), 10n ** BigInt(decimal.length));
    }
    function operate(left, operator, right) {
        if (operator === '+') return fraction(left.n * right.d + right.n * left.d, left.d * right.d);
        if (operator === '-') return fraction(left.n * right.d - right.n * left.d, left.d * right.d);
        if (operator === '*') return fraction(left.n * right.n, left.d * right.d);
        return fraction(left.n * right.d, left.d * right.n);
    }
    let index = 0;
    function unary(depth) {
        let sign = 1n;
        while (tokens[index] === '+' || tokens[index] === '-') {
            if (tokens[index++] === '-') sign = -sign;
        }
        let result;
        const token = tokens[index++];
        if (token === '(') {
            if (depth >= 16) throw new Error('parentheses exceed depth 16');
            result = expression(depth + 1);
            if (tokens[index++] !== ')') throw new Error('unclosed parentheses');
        } else if (token !== undefined && /^[0-9.]/.test(token)) {
            result = number(token);
        } else throw new Error('expected a number or parenthesized expression');
        return {n: sign * result.n, d: result.d};
    }
    function term(depth) {
        let result = unary(depth);
        while (tokens[index] === '*' || tokens[index] === '/') {
            const operator = tokens[index++]; result = operate(result, operator, unary(depth));
        }
        return result;
    }
    function expression(depth) {
        let result = term(depth);
        while (tokens[index] === '+' || tokens[index] === '-') {
            const operator = tokens[index++]; result = operate(result, operator, term(depth));
        }
        return result;
    }
    const value = expression(0);
    if (index !== tokens.length) throw new Error('unexpected token or missing operator');
    let denominator = value.d, twos = 0, fives = 0;
    while (denominator % 2n === 0n) { denominator /= 2n; twos++; }
    while (denominator % 5n === 0n) { denominator /= 5n; fives++; }
    const places = Math.max(twos, fives);
    let result, format;
    if (denominator === 1n && places <= 18) {
        const scaled = abs(value.n) * 2n ** BigInt(places - twos) * 5n ** BigInt(places - fives);
        const digits = scaled.toString().padStart(places + 1, '0');
        result = (value.n < 0n ? '-' : '') + (places ? digits.slice(0, -places) + '.' + digits.slice(-places) : digits);
        format = 'decimal';
    } else {
        result = value.n.toString() + '/' + value.d.toString(); format = 'fraction';
    }
    return {text: JSON.stringify({expression: source, result: result, exact: true, format: format})};
}
'''.strip()


LEGACY_CALCULATOR_INPUT = 'run_skill input: {"expression":"(7*13-28)/9"}.'
CALCULATOR_INPUT_CONTRACT = 'run_skill input.expression is the complete arithmetic expression requested by the user (string).'


def exact_calculator_definition():
    return {'id': 'exact_calculator', 'name': 'Exact arithmetic calculator', 'expected_revision': 0,
        'description': 'Codex-authored deterministic calculator. ' + CALCULATOR_INPUT_CONTRACT + ' '
        'Supports decimal numbers, + - * /, parentheses and unary signs. Uses exact rational arithmetic, never eval. '
        'Returns JSON text containing expression, result (string), exact:true and format (decimal or fraction). '
        'Nonterminating decimals or more than 18 decimal places remain an exact fraction; no implicit rounding. '
        'Bounds: 240 characters,128 tokens,16 parentheses levels; literals at most30 whole/18fractional digits; '
        'intermediates256digits. No powers,percent,scientific notation,units,variables,files or network. '
        'Use to verify multi-step arithmetic; translating a word problem remains the reasoner\'s responsibility. '
        'Test a modified revision before trusting it.', 'code': EXACT_CALCULATOR_CODE}


def exact_result(expression, result, format='decimal'):
    return {'text': json.dumps({'expression': expression.strip(), 'result': result, 'exact': True, 'format': format},
                              separators=(',', ':'))}


def exact_calculator_test_cases():
    return [
        {'context': {'input': {'expression': '(7*13-28)/9'}}, 'expected': exact_result('(7*13-28)/9', '7')},
        {'context': {'input': {'expression': '0.1+0.2'}}, 'expected': exact_result('0.1+0.2', '0.3')},
        {'context': {'input': {'expression': '-(1/3)+1/7'}}, 'expected': exact_result('-(1/3)+1/7', '-4/21', 'fraction')},
        {'context': {'input': {'expression': '(' * 16 + '2' + ')' * 16}},
         'expected': exact_result('(' * 16 + '2' + ')' * 16, '2')},
        {'context': {'input': {'expression': '123456789012345678901234567890+2'}},
         'expected': exact_result('123456789012345678901234567890+2', '123456789012345678901234567892')},
        {'context': {'input': {'expression': '20/5/2-3-1'}}, 'expected': exact_result('20/5/2-3-1', '-2')},
        {'context': {'input': {'expression': ' - - +2 * -(3 + -4) '}},
         'expected': exact_result(' - - +2 * -(3 + -4) ', '2')},
        {'context': {'input': {'expression': '0.000000000000000001/3'}},
         'expected': exact_result('0.000000000000000001/3', '1/3000000000000000000', 'fraction')},
    ]
