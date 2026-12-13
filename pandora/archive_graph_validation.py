"""Validate portable Kuzu exports before an imported archive opens any graph.

Kuzu 0.11.3 executes schema/index scripts as queries and accepts external COPY
paths. This deliberately accepts export grammar, not general Cypher. Trusted
live checkpoint creation/loading is unaffected. Unknown forms fail closed.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re

from .agent_profiles import _unlinked, _write

_SCALARS = set(('BOOL BOOLEAN INT8 INT16 INT32 INT64 INT128 UINT8 UINT16 UINT32 UINT64 '
    'SERIAL FLOAT DOUBLE STRING BLOB UUID DATE INTERVAL TIMESTAMP TIMESTAMP_NS '
    'TIMESTAMP_MS TIMESTAMP_SEC TIMESTAMP_TZ INTERNAL_ID').split())
_PURE = set(('CAST STRING_SPLIT LOWER UPPER REGEXP_REPLACE TRIM LTRIM RTRIM LENGTH SIZE '
    'ABS CEIL FLOOR ROUND SQRT COALESCE NULLIF TO_STRING CONCAT REPLACE SUBSTRING '
    'SPLIT_PART GREATEST LEAST LIST_VALUE').split())
_KEYWORDS = set('AS AND OR XOR NOT IS NULL TRUE FALSE CASE WHEN THEN ELSE END IN DISTINCT'.split())
_LEX = re.compile(r'''\s+|`(?:``|[^`])*`|'(?:\\.|''|[^'\\])*'|"(?:\\.|""|[^"\\])*"|[A-Za-z_][A-Za-z_0-9]*|[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?|:=|<=|>=|<>|!=|[(),\[\];.+*/%<>=!-]''', re.S)
_MAX_SCRIPT = 16 * 1024**2


def _fail(detail):
    raise ValueError('Unsafe or unsupported imported graph checkpoint: ' + detail)


def _tokens(source):
    result = []; position = 0
    while position < len(source):
        match = _LEX.match(source, position)
        if not match: _fail('unrecognized script syntax')
        token = match.group(); position = match.end()
        if token.isspace(): continue
        if token.startswith('`'): kind = 'id'
        elif token[0] in "'\"": kind = 'string'
        elif token[0].isdigit(): kind = 'number'
        elif token[0].isalpha() or token[0] == '_': kind = 'word'
        else: kind = 'symbol'
        result.append((kind, token))
    for first, second in zip(result, result[1:]):
        if first[0] == second[0] == 'symbol' and first[1] + second[1] in {'//','/*','*/','--'}:
            _fail('comments are not part of portable export grammar')
    return result


def _text(token):
    kind, raw = token
    if kind == 'id': return raw[1:-1].replace('``', '`')
    if kind != 'string': return raw
    quote = raw[0]; body = raw[1:-1].replace(quote + quote, quote)
    if re.search(r'\\(?![\\\'\"])', body): _fail('escaped path or index argument')
    return re.sub(r'\\([\\\'\"])', r'\1', body)


def _identifier(value):
    # Kuzu's IMPORT binder reconstructs identifiers/options without escaping
    # them. Reject quoting characters that could change that reconstructed query.
    if not value or any(c in value for c in "`'\";\\") or any(ord(c) < 32 for c in value):
        _fail('identifier cannot be reconstructed safely by Kuzu')
    return value


class _Reader:
    def __init__(self, tokens): self.tokens, self.at = tokens, 0
    def has(self, word):
        return self.at < len(self.tokens) and self.tokens[self.at][0] in {'word','symbol'} and self.tokens[self.at][1].upper() == word
    def take(self, word):
        if not self.has(word): _fail('expected ' + word)
        self.at += 1
    def optional(self, word):
        if self.has(word): self.at += 1; return True
        return False
    def token(self, kind):
        if self.at >= len(self.tokens) or self.tokens[self.at][0] != kind: _fail('expected ' + kind)
        result = self.tokens[self.at]; self.at += 1
        return _text(result)
    def name(self):
        if self.at >= len(self.tokens) or self.tokens[self.at][0] not in {'id','word'}: _fail('expected identifier')
        result = self.tokens[self.at]; self.at += 1
        return _identifier(_text(result))
    def number(self):
        sign = '-' if self.optional('-') else '+' if self.optional('+') else ''
        return sign + self.token('number')
    def end(self):
        if self.at != len(self.tokens): _fail('extra statement content')


def _statements(source):
    current = []
    for token in _tokens(source):
        if token == ('symbol',';'):
            if not current: _fail('empty statement')
            yield current; current = []
        else: current.append(token)
    if current: _fail('unterminated statement')


def _datatype(reader, depth=0):
    if depth > 32: _fail('nested type depth')
    name = reader.token('word').upper()
    if name == 'DECIMAL':
        reader.take('('); reader.token('number'); reader.take(','); reader.token('number'); reader.take(')')
    elif name == 'MAP':
        reader.take('('); _datatype(reader, depth+1); reader.take(','); _datatype(reader, depth+1); reader.take(')')
    elif name in {'STRUCT','UNION'}:
        reader.take('(')
        while True:
            reader.name(); _datatype(reader, depth+1)
            if not reader.optional(','): break
        reader.take(')')
    elif name not in _SCALARS: _fail('unknown data type')
    while reader.optional('['):
        if not reader.has(']'): reader.token('number')
        reader.take(']')


def _macro(reader):
    reader.name(); reader.take('('); params = set()
    if not reader.has(')'):
        while True:
            params.add(reader.name().upper())
            if not reader.optional(','): break
    reader.take(')'); reader.take('AS')
    body = reader.tokens[reader.at:]
    if not body: _fail('empty macro')
    balance = []
    for i, (kind, raw) in enumerate(body):
        if kind in {'string','number'}: continue
        if kind in {'word','id'}:
            word = _text((kind,raw)).upper()
            call = i+1 < len(body) and body[i+1] == ('symbol','(')
            if call and word not in _PURE: _fail('macro function is not a known pure scalar')
            if not call and word not in params | _KEYWORDS | _SCALARS: _fail('macro references undeclared data')
        elif raw in {'(', '['}: balance.append(raw)
        elif raw in {')', ']'}:
            if not balance or balance.pop() != {')':'(',']':'['}[raw]: _fail('unbalanced macro')
        elif raw not in {',','+','-','*','/','%','<','>','=','!','<=','>=','<>','!='}: _fail('unsupported macro expression')
    if balance: _fail('unbalanced macro')
    reader.at = len(reader.tokens)


def _schema(source):
    tables = {}; sequences = set()
    for tokens in _statements(source):
        reader = _Reader(tokens)
        if reader.optional('LOAD'):
            reader.take('EXTENSION')
            if reader.token('word').lower() not in {'algo','fts','json','vector'}:
                _fail('extension is not bundled with the supported Kuzu runtime')
        elif reader.optional('DROP'):
            reader.take('SEQUENCE'); reader.take('IF'); reader.take('EXISTS'); reader.name()
        elif reader.optional('RETURN'):
            reader.take('NEXTVAL'); reader.take('(')
            if reader.token('string') not in sequences: _fail('sequence was not declared')
            reader.take(')')
        else:
            reader.take('CREATE')
            if reader.optional('MACRO'): _macro(reader)
            elif reader.optional('SEQUENCE'):
                reader.take('IF'); reader.take('NOT'); reader.take('EXISTS'); sequences.add(reader.name())
                for option in ('START','INCREMENT','MINVALUE','MAXVALUE'):
                    reader.take(option); reader.number()
                reader.optional('NO'); reader.take('CYCLE')
            else:
                node = reader.optional('NODE')
                if not node: reader.take('REL')
                reader.take('TABLE'); reader.optional('GROUP'); name = reader.name(); reader.take('(')
                columns = set()
                while True:
                    if reader.optional('PRIMARY'):
                        reader.take('KEY'); reader.take('('); reader.name(); reader.take(')')
                    elif reader.optional('FROM'):
                        if node: _fail('node table has relationship endpoints')
                        reader.name(); reader.take('TO'); reader.name()
                    elif any(reader.has(word) for word in ('MANY_MANY','ONE_MANY','MANY_ONE','ONE_ONE')):
                        reader.token('word')
                    else:
                        columns.add(reader.name()); _datatype(reader)
                    if not reader.optional(','): break
                reader.take(')')
                if name in tables: _fail('duplicate table')
                tables[name] = columns
        reader.end()
    return tables


def _local_file(name, folder, files):
    if (not name or '/' in name or '\\' in name or ':' in name or name in {'.','..'}
            or any(c in name for c in '*?\0') or Path(name).suffix.lower() not in {'.parquet','.csv'}
            or name not in files): _fail('COPY must use a declared local data file')
    path = _unlinked(folder / name)
    if not path.is_file(): _fail('declared data file is missing')
    return path


def _copy(source, tables, folder, files):
    for tokens in _statements(source):
        reader = _Reader(tokens); reader.take('COPY'); table = reader.name()
        if table not in tables: _fail('COPY table was not declared')
        if reader.optional('('):
            while True:
                if reader.name() not in tables[table]: _fail('COPY column was not declared')
                if not reader.optional(','): break
            reader.take(')')
        reader.take('FROM'); _local_file(reader.token('string'), folder, files)
        if reader.optional('('):
            seen = set()
            while True:
                option = reader.token('word').lower(); reader.take('=')
                if option in seen: _fail('duplicate COPY option')
                seen.add(option)
                if option in {'parallel','header','auto_detect','ignore_errors'}:
                    if reader.token('word').upper() not in {'TRUE','FALSE'}: _fail('COPY boolean expected')
                elif option in {'from','to'}:
                    if reader.token('string') not in tables: _fail('COPY endpoint was not declared')
                elif option in {'delim','quote','escape'}:
                    if len(reader.token('string')) != 1: _fail('COPY delimiter must be one character')
                else: _fail('unsupported COPY option')
                if not reader.optional(','): break
            reader.take(')')
        reader.end()


def _index(source, tables, folder, files):
    rewrites = {}
    for tokens in _statements(source):
        reader = _Reader(tokens); reader.take('CALL'); function = reader.token('word').upper()
        if function not in {'CREATE_VECTOR_INDEX','CREATE_FTS_INDEX'}: _fail('unsupported index procedure')
        reader.take('('); table = reader.token('string'); reader.take(','); _identifier(reader.token('string')); reader.take(',')
        if table not in tables: _fail('index table was not declared')
        if function == 'CREATE_FTS_INDEX':
            reader.take('[')
            while True:
                if reader.token('string') not in tables[table]: _fail('index column was not declared')
                if not reader.optional(','): break
            reader.take(']')
        elif reader.token('string') not in tables[table]: _fail('index column was not declared')
        seen = set()
        while reader.optional(','):
            option = reader.token('word').lower(); reader.take(':=')
            if option in seen: _fail('duplicate index option')
            seen.add(option)
            if function == 'CREATE_VECTOR_INDEX' and option in {'mu','ml','pu','alpha','efc'}:
                reader.number()
            elif function == 'CREATE_VECTOR_INDEX' and option == 'metric':
                if reader.token('string').lower() not in {'cosine','l2','l2sq','ip'}: _fail('unsupported vector metric')
            elif function == 'CREATE_FTS_INDEX' and option == 'stemmer':
                if not re.fullmatch('[a-z_]+', reader.token('string')): _fail('invalid stemmer')
            elif function == 'CREATE_FTS_INDEX' and option == 'stopwords':
                token = reader.tokens[reader.at]; value = reader.token('string')
                if value == 'default': continue
                name = value.replace('\\','/').rsplit('/',1)[-1]
                local = _local_file(name, folder, files)
                rewrites[token[1]] = "'" + local.as_posix().replace('\\','\\\\').replace("'", "\\'") + "'"
            else: _fail('unsupported index option')
        reader.take(')'); reader.end()
    if not rewrites: return source
    return ' '.join(rewrites.get(raw, raw) if kind == 'string' else raw for kind, raw in _tokens(source)) + '\n'


def validate_imported_graph(root):
    """Validate both possible checkpoint generations before Kuzu opens the copy.

    Native-only graphs first need a portable checkpoint from the trusted source.
    """
    root = _unlinked(root); checkpoint = root / 'memory/ram_checkpoints/pandora.kuzu'
    pointer = _unlinked(checkpoint / 'current.json')
    if not pointer.exists():
        if (root / 'memory/pandora.kuzu').exists(): _fail('native-only graph needs a portable checkpoint from its trusted source')
        return
    if pointer.stat().st_size > 4 * 1024**2: _fail('checkpoint pointer is oversized')
    document = json.loads(pointer.read_text('utf8')); changed = False
    if document.get('schema_version') != 1 or document.get('database') != 'pandora.kuzu': _fail('checkpoint identity')
    for generation in (document.get('active'), document.get('previous')):
        if generation is None: continue
        if not isinstance(generation, dict) or not re.fullmatch('[a-f0-9]{32}', str(generation.get('id',''))): _fail('generation identity')
        files = generation.get('files')
        if not isinstance(files, dict): _fail('generation inventory')
        folder = _unlinked(checkpoint / generation['id']); scripts = {}
        for name in ('schema.cypher','copy.cypher','index.cypher'):
            path = _unlinked(folder / name); row = files.get(name)
            if not isinstance(row, dict) or not path.is_file() or path.stat().st_size > _MAX_SCRIPT: _fail('missing or oversized script')
            body = path.read_bytes()
            if len(body) != row.get('bytes') or hashlib.sha256(body).hexdigest() != row.get('sha256'): _fail('script checksum mismatch')
            scripts[name] = body.decode('utf8')
        tables = _schema(scripts['schema.cypher'])
        _copy(scripts['copy.cypher'], tables, folder, files)
        adapted = _index(scripts['index.cypher'], tables, folder, files)
        if adapted != scripts['index.cypher']:
            body = adapted.encode('utf8'); (folder / 'index.cypher').write_bytes(body)
            generation['total_bytes'] += len(body) - files['index.cypher']['bytes']
            files['index.cypher'] = {'bytes': len(body), 'sha256': hashlib.sha256(body).hexdigest()}
            changed = True
    if changed: _write(pointer, document)
