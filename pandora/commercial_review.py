"""Compare customer-facing commercial claims with the owner's local public facts."""
import hashlib
import json
import re
import unicodedata


_SECTIONS = {
    'payment_methods': r'payment(?: methods?| options?)?|billing|subscriptions?|how to pay',
    'contacts': r'contacts?|contact (?:details|information|us)|get in touch',
    'testimonials': r'testimonials?|client reviews?|customer (?:reviews?|stories)|endorsements?',
    'prices': r'pricing|prices?|rates?|fees?',
    'services': r'services?(?: offered)?|offerings?',
    'scheduling': r'scheduling|appointments?|booking',
}
_LABEL = re.compile(r'^\s*(?:#{1,6}\s+(.+?)\s*#*|\*\*(.+?)\*\*|__(.+?)__)\s*$')
_TOC_ITEM = re.compile(r'^\s*\d+[.)]\s+(.+?)\s*$')
_LIST = re.compile(r'^\s*[-*+•]\s+')
_URL = re.compile(r'https?://[^\s<>\]\)]+', re.I)
_EMAIL = re.compile(r'\b[\w.+-]+@[\w.-]+\.[a-z]{2,}\b', re.I)
_PHONE = re.compile(r'(?<![\w])\+?\d[\d ().\u202f-]{6,}\d(?![\w])')
_CONTACT_FIELD = re.compile(r'^(?:email|e-mail|phone|telephone|address|contact)\s*:\s*(.+)', re.I)
_PAYMENT = re.compile(r'\b(?:pay(?:ment|ments|pal)?|checkout|bill(?:ing)?|donat(?:e|ions?))\b', re.I)
_MONEY = re.compile(r'(?:[$€£]\s*\d|\b\d+(?:\.\d\d)?\s*(?:USD|EUR|GBP|dollars?)\b)', re.I)
_ATTRIBUTION = re.compile(r'[”"’]\s*(?:[-–—]|by\b)\s*\S', re.I)
_OFFERED = re.compile(r'\b(?:(?:we|I)\s+(?:also\s+)?accept|(?:you|customers) can pay (?:via|by|with)|'
                      r'(?:payment (?:options|methods)|accepted payments?) (?:are|include))\s+(.+)', re.I)
_TENDER = re.compile(r'\b(?:payment|pay|visa|mastercard|amex|cards?|cash|checks?|cheques?|coins?|wire|'
                     r'bank transfer|crypto\w*|bitcoin|ethereum|paypal|stripe|subscriptions?)\b', re.I)
_COMMERCIAL_GOAL = re.compile(r'\b(?:payments?|billing|pricing|testimonials?|checkout|paid offer|creator (?:bio|profile)|'
                              r'(?:client|customer|sales) (?:page|guide|pitch|FAQ)|business profile)\b', re.I)
_CLAUSE = re.compile(r'(?<=[.!?])\s+|;\s+|(?:,\s*|\s+(?:and|but)\s+)(?=(?:we\b|I\b|'
                     r'contact\b|email\b|phone\b|call\b|pricing\b|pay(?:ment)?\b|our\b))', re.I)
_UNKNOWN = re.compile(r"\b(?:not (?:yet |currently )?(?:available|set|listed|provided|confirmed|offered|approved|specified|published|established)|"
                      r"not (?:yet )?been (?:set|confirmed|approved|published)|"
                      r"(?:unconfirmed|unavailable|unspecified|undetermined|pending|TBD)|"
                      r"no (?:[\w-]+ ){0,4}(?:approved|confirmed|published|available)|"
                      r"(?:haven[’']t|hasn[’']t) been (?:set|confirmed|approved))\b", re.I)
_ORDER = re.compile(r"[‘’'\"“]([^‘’'\"“”\n]{1,100})[’'\"”]\s+before\s+[‘’'\"“]([^‘’'\"“”\n]{1,100})[’'\"”]", re.I)


def _norm(value):
    return ' '.join(unicodedata.normalize('NFKC', value).casefold().split()).strip(' .')


def _name(value):
    return _norm(re.sub(r'^\[([^\]]+)\]\(#[^)]+\)$', r'\1', value))


def _section(label):
    return next((key for key, pattern in _SECTIONS.items() if re.fullmatch(pattern, label, re.I)), '')


def _same_value(kind, value, entries):
    if kind == 'payment_links' or _URL.fullmatch(value):
        return value in entries  # URI paths, query strings and signatures can be case-sensitive.
    if any(_norm(value) == _norm(entry) for entry in entries):
        return True
    if kind == 'payment_methods':
        options = [x for x in re.split(r',\s*|\s+(?:and|or)\s+', value, flags=re.I) if x]
        approved = {_norm(entry) for entry in entries}
        if len(options) > 1 and all(_norm(x) in approved for x in options):
            return True
    if _PHONE.fullmatch(value):
        return any(_PHONE.fullmatch(entry) and re.sub(r'\D', '', entry) == re.sub(r'\D', '', value)
                   for entry in entries)
    return False


def _claims(line, section, bullet):
    """Check each assertion independently, including several facts that share a line."""
    if _ATTRIBUTION.search(line):
        yield 'testimonials', line
        return
    for clause in _CLAUSE.split(line):
        clause = clause.strip()
        if clause:
            yield from _clause_claims(clause, section, bullet)


def _clause_claims(line, section, bullet):
    links = [url.rstrip('.,;!') for url in _URL.findall(line)]
    for url in links:
        if section == 'payment_methods' or _PAYMENT.search(line):
            yield 'payment_links', url
        elif section in ('contacts', 'scheduling'):
            yield 'contacts', url
    emails = _EMAIL.findall(line)
    for email in emails:
        yield 'contacts', email
    contact = _CONTACT_FIELD.match(line)
    if contact and not emails and not links:
        value = contact.group(1).strip()
        if not _UNKNOWN.search(value):
            yield 'contacts', value
    elif not contact and (section == 'contacts' or re.search(r'\b(?:call|phone|telephone)\b', line, re.I)):
        for number in _PHONE.findall(line):
            yield 'contacts', number
    if line.endswith('?') or _UNKNOWN.search(line):
        return
    offered = _OFFERED.search(line)
    if offered and (section == 'payment_methods' or _TENDER.search(line)):
        method = re.split(r'\s+(?:at|through|via)\s+(?=https?://|[\w.+-]+@)|\s*\[', offered.group(1),
                          maxsplit=1, flags=re.I)[0].strip(' .')
        if method:
            yield 'payment_methods', method
    elif links or emails or contact:
        return
    elif section in ('testimonials', 'prices', 'services', 'payment_methods') and bullet:
        yield section, line
    elif section == 'scheduling' and re.search(r'\b(?:choose|select|confirm|reserve|book|log in|sign in)\b', line, re.I):
        yield 'services', line
    elif _MONEY.search(line):
        yield 'prices', line


def local_outline(text):
    lines = text.splitlines()
    labels, toc, sections, code_lines = [], [], {}, set()
    fence = ''
    in_comment = False
    for i, line in enumerate(lines, 1):
        if fence:
            code_lines.add(i)
            if line.strip().startswith(fence) and not line.strip().strip(fence[0]):
                fence = ''
            continue
        if in_comment:
            end = line.find('-->')
            if end < 0:
                code_lines.add(i)
                continue
            line, in_comment = line[end + 3:], False
        line = re.sub(r'<!--.*?-->', '', line)
        if '<!--' in line:
            line, in_comment = line.split('<!--', 1)[0], True
        if not line.strip():
            code_lines.add(i)
            continue
        marker = re.match(r'^\s*(`{3,}|~{3,})', line)
        if marker:
            fence = marker.group(1)
            code_lines.add(i)
            continue
        if line.startswith(('    ', '\t')):
            continue  # Indented examples are not document headings or contents entries.
        label = _LABEL.match(line)
        item = _TOC_ITEM.match(line)
        if label or _section(_name(line.strip().rstrip(':'))):
            name = _name(label.group(1) or label.group(2) or label.group(3)) if label else _name(line.strip().rstrip(':'))
            labels.append((name, i))
            sections[i] = _section(name)
        elif item:
            toc.append((_name(item.group(1)), i))
    return lines, labels, toc, sections, code_lines


def audit_draft(text, goal, *, data_root=None, settings=None, title=''):
    from .owner_facts import approved_facts
    lines, labels, toc, sections, code_lines = local_outline(text)
    order = []
    for before, after in _ORDER.findall(goal):
        pair = [_name(before), _name(after)]
        def locations(rows):
            return [[n for name, n in rows if name == label] for label in pair]
        header_positions, entry_positions = locations(labels), locations(toc)
        headers = [group[0] if group else None for group in header_positions]
        entries = [group[0] if group else None for group in entry_positions]
        ambiguous = any(left and right and max(left) >= min(right) and max(right) >= min(left)
                        for left, right in (header_positions, entry_positions))
        row = {'before': before, 'after': after, 'section_lines': headers, 'list_lines': entries,
               'satisfied': bool(not ambiguous and all(headers) and headers[0] < headers[1]
                                 and (not any(entries) or all(entries) and entries[0] < entries[1]))}
        if ambiguous:
            row['ambiguous'] = True
        order.append(row)
    commercial = (any(sections.values()) or _COMMERCIAL_GOAL.search(title + ' ' + goal)
                  or any(_OFFERED.search(line) and _TENDER.search(line)
                         for i, line in enumerate(lines, 1) if i not in code_lines))
    if not commercial:
        return {'applies': False, 'order': order, 'findings': [], 'approved_lines': []}
    catalog = approved_facts(settings, data_root=data_root)
    facts = catalog['facts']
    authority = {key: catalog[key] for key in ('schema_version', 'revision', 'availability', 'facts')}
    fingerprint = hashlib.sha256(json.dumps(authority, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    findings, approved_lines = [], set()
    section = ''
    label_names = {name for name, _ in labels}
    for i, raw in enumerate(lines, 1):
        if i in code_lines:
            continue
        if i in sections:
            section = sections[i]
            continue
        item = _TOC_ITEM.match(raw)
        if not raw.strip() or item and _name(item.group(1)) in label_names:
            continue
        line = (item.group(1) if item else _LIST.sub('', raw.strip())).strip()
        bullet = line != raw.strip()
        for kind, value in _claims(line, section, bullet):
            if _same_value(kind, value, facts.get(kind, [])):
                approved_lines.add(i)
                continue
            identity = value if kind == 'payment_links' or _URL.fullmatch(value) else _norm(value)
            claim_key = hashlib.sha256((kind + '\x00' + identity).encode()).hexdigest()
            findings.append({'line': i, 'text': raw, 'kind': kind, 'claim_key': claim_key,
                             'reason': 'No matching owner approval for this ' + kind.replace('_', ' ') + ' claim.'})
    # Keep prompt size bounded even when the catalog is full. Validation above uses every entry.
    # The read_self catalog remains paged and authoritative for composing new text.
    normalized_text = _norm(text)
    excerpt = {key: [s for s in values if _norm(s) in normalized_text][:3] for key, values in facts.items()}
    return {'applies': True, 'catalog_sha256': fingerprint, 'revision': catalog['revision'],
            'availability': catalog['availability'], 'facts': excerpt, 'order': order, 'findings': findings,
            'approved_lines': sorted(approved_lines)}
